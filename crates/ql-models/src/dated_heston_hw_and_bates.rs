//! Dated hybrid Heston–Hull–White European option engines (`AnalyticHestonHullWhiteEngine`
//! and `AnalyticH1HWEngine` over arbitrary `YieldTermStructure`s and constant or
//! piecewise-constant Hull–White volatility) and extended Bates jump-diffusion models
//! (`BatesDoubleExpModel`, `BatesDetJumpModel`, `BatesDoubleExpDetJumpModel`).

use crate::short_rate::decay_integral_ratio;
use crate::{BatesParams, Complex, CosHestonEngine, HestonParams, ModelsError};
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::quadrature::gauss_legendre;
use ql_time::{Date, DayCounter};

/// Lanczos log-gamma $\ln \Gamma(z)$ valid for all $z > 0$ and generic over `T: Real`.
fn ln_gamma_pos<T: Real>(z: T) -> T {
    const COEFF: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    // Shift z < 1 upward via Gamma(z) = Gamma(z + k) / (z * (z+1) * ... * (z+k-1))
    let mut zz = z;
    let mut shift_ln = T::zero();
    while zz.val() < 1.0 {
        shift_ln += zz.ln();
        zz += T::one();
    }
    let mut x = T::from_f64(COEFF[0]);
    for (i, &c) in COEFF.iter().enumerate().skip(1) {
        x += T::from_f64(c) / (zz + T::from_f64((i - 1) as f64));
    }
    let t = zz + T::from_f64(6.5);
    T::from_f64(0.5 * (2.0 * std::f64::consts::PI).ln()) + (zz - T::from_f64(0.5)) * t.ln() - t
        + x.ln()
        - shift_ln
}

/// Dimensionless decay integral $\frac{1 - e^{-x}}{x}$, analytic at $x = 0$ ($\to 1$).
#[inline]
pub fn hw_decay_ratio<T: Real>(x: T) -> T {
    decay_integral_ratio(x)
}

/// Dimensionless integral $\frac{1}{T^2}\int_0^T B(a, s)\, ds = \frac{x - 1 + e^{-x}}{x^2}$,
/// analytic at $x = 0$ ($\to \frac{1}{2}$).
#[inline]
pub fn hw_b_integral_ratio<T: Real>(x: T) -> T {
    if x.val().abs() < 1.0 {
        let mut term = T::from_f64(0.5);
        let mut sum = term;
        for n in 1..=24 {
            term *= -x / (n + 2) as f64;
            sum += term;
        }
        sum
    } else {
        (x - T::one() + (-x).exp()) / (x * x)
    }
}

/// Dimensionless integral $\frac{1}{T^3} \int_0^T B(a, s)^2 ds = \frac{2x + 4e^{-x} - e^{-2x} - 3}{2x^3}$,
/// analytic at $x = 0$ ($b_{\text{sq}}(0) = \frac{1}{3}$).
#[inline]
pub fn hw_b_squared_ratio<T: Real>(x: T) -> T {
    if x.val().abs() < 1.0 {
        let mut term = T::from_f64(1.0 / 6.0);
        let mut two_power = 4.0;
        let mut sum = term * (two_power - 2.0);
        for n in 1..=24 {
            term *= -x / (n + 3) as f64;
            two_power *= 2.0;
            sum += term * (two_power - 2.0);
        }
        sum
    } else {
        let e = (-x).exp();
        (x * 2.0 + e * 4.0 - e * e - 3.0) / (x * x * x * 2.0)
    }
}

/// Divided-difference integral $\int_0^t e^{-c v} B(a, t - v)\, dv$, smooth across
/// $a = 0$, $c = 0$, and $a = c$.
fn hw_exp_b_integral<T: Real>(a: T, c: T, t: T) -> T {
    let (x, y) = (a * t, c * t);
    let ratio = if x.val().abs().max(y.val().abs()) < 1.0 {
        let (mut previous, mut current) = (T::zero(), T::one());
        let mut coefficient = 0.5;
        let mut sum = current * coefficient;
        for n in 1..=24 {
            let next = (x + y) * current - x * y * previous;
            previous = current;
            current = next;
            coefficient /= -((n + 2) as f64);
            sum += current * coefficient;
        }
        sum
    } else if (x - y).val().abs() < 0.5 {
        let (anchor, diff) = if x.val().abs() >= y.val().abs() {
            (x, y - x)
        } else {
            (y, x - y)
        };
        let e = (-anchor).exp();
        let mut moment = decay_integral_ratio(anchor);
        let mut term = T::one();
        let mut sum = T::zero();
        for n in 0..=24 {
            moment = (moment * (n + 1) as f64 - e) / anchor;
            sum += term * moment;
            term *= -diff / (n + 2) as f64;
        }
        sum
    } else {
        (decay_integral_ratio(y) - decay_integral_ratio(x)) / (x - y)
    };
    t * t * ratio
}

/// Short-rate volatility term structure $\sigma_r(t)$ for Hull–White 1F models.
#[derive(Clone, Debug, PartialEq)]
pub enum HullWhiteShortRateVol<T: Real = f64> {
    /// Constant Hull–White short-rate volatility $\sigma_r \ge 0$.
    Constant(T),
    /// Piecewise-constant volatility: `knot_times` holds strictly increasing positive
    /// interior step end times $0 < t_1 < \dots < t_K$, and `volatilities` holds $K + 1$
    /// values on $[0, t_1), [t_1, t_2), \dots, [t_K, \infty)$ (or $K$ values with flat
    /// right-extrapolation of the last segment).
    PiecewiseConstant {
        knot_times: Vec<f64>,
        volatilities: Vec<T>,
    },
}

impl<T: Real> HullWhiteShortRateVol<T> {
    pub fn constant(sigma: T) -> Self {
        Self::Constant(sigma)
    }

    pub fn try_piecewise(knot_times: Vec<f64>, volatilities: Vec<T>) -> Result<Self, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if volatilities.is_empty()
                || !(volatilities.len() == knot_times.len()
                    || volatilities.len() == knot_times.len() + 1)
            {
                return Err(ModelsError::InvalidInput(
                    "PiecewiseConstant Hull-White vol requires volatilities.len() in {knot_times.len(), knot_times.len() + 1}",
                ));
            }
            if knot_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
                || knot_times.windows(2).any(|w| w[1] <= w[0])
            {
                return Err(ModelsError::InvalidInput(
                    "Hull-White volatility knot_times must be finite, positive, and strictly increasing",
                ));
            }
            if volatilities
                .iter()
                .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
            {
                return Err(ModelsError::InvalidInput(
                    "Hull-White volatilities must be finite and nonnegative",
                ));
            }
            Ok(Self::PiecewiseConstant {
                knot_times,
                volatilities,
            })
        })
    }

    pub fn try_dated_piecewise(
        reference_date: Date,
        day_counter: DayCounter,
        knot_dates: &[Date],
        volatilities: Vec<T>,
    ) -> Result<Self, ModelsError> {
        let times: Vec<f64> = knot_dates
            .iter()
            .map(|&d| day_counter.year_fraction(reference_date, d, None, None))
            .collect();
        Self::try_piecewise(times, volatilities)
    }

    pub fn validate(&self) -> Result<(), ModelsError> {
        match self {
            Self::Constant(s) => {
                if !s.all_lanes_finite() || s.val() < 0.0 {
                    return Err(ModelsError::InvalidInput(
                        "Hull-White constant sigma must be finite and nonnegative",
                    ));
                }
                Ok(())
            }
            Self::PiecewiseConstant {
                knot_times,
                volatilities,
            } => {
                if volatilities.is_empty()
                    || !(volatilities.len() == knot_times.len()
                        || volatilities.len() == knot_times.len() + 1)
                    || knot_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
                    || knot_times.windows(2).any(|w| w[1] <= w[0])
                    || volatilities
                        .iter()
                        .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
                {
                    return Err(ModelsError::InvalidInput(
                        "invalid PiecewiseConstant Hull-White volatility specification",
                    ));
                }
                Ok(())
            }
        }
    }

    pub fn knot_times(&self) -> &[f64] {
        match self {
            Self::Constant(_) => &[],
            Self::PiecewiseConstant { knot_times, .. } => knot_times,
        }
    }

    pub fn vol_at(&self, t: f64) -> T {
        match self {
            Self::Constant(s) => *s,
            Self::PiecewiseConstant {
                knot_times,
                volatilities,
            } => {
                let idx = knot_times
                    .partition_point(|&kt| kt <= t)
                    .min(volatilities.len() - 1);
                volatilities[idx]
            }
        }
    }

    /// Partition `[0, horizon]` into `(s0, s1, sigma)` constant-volatility slabs.
    pub fn slabs_up_to(&self, horizon: f64) -> Vec<(f64, f64, T)> {
        if horizon <= 0.0 || !horizon.is_finite() {
            return Vec::new();
        }
        match self {
            Self::Constant(s) => vec![(0.0, horizon, *s)],
            Self::PiecewiseConstant {
                knot_times,
                volatilities,
            } => {
                let mut slabs = Vec::with_capacity(knot_times.len() + 1);
                let mut start = 0.0;
                for (i, &kt) in knot_times.iter().enumerate() {
                    let end = kt.min(horizon);
                    if end > start {
                        let sig = volatilities[i.min(volatilities.len() - 1)];
                        slabs.push((start, end, sig));
                    }
                    start = end;
                    if start >= horizon {
                        break;
                    }
                }
                if start < horizon {
                    let sig = *volatilities.last().unwrap();
                    slabs.push((start, horizon, sig));
                }
                slabs
            }
        }
    }

    /// Exact integrated zero-coupon bond variance $\int_0^T \sigma_r(s)^2 B(s, T)^2\, ds$
    /// for horizon `T`, smooth across $a \to 0$.
    pub fn integrated_bond_variance(&self, a: T, horizon: f64) -> T {
        if horizon <= 0.0 {
            return T::zero();
        }
        let mut total = T::zero();
        for (s0, s1, sig) in self.slabs_up_to(horizon) {
            let ds = T::from_f64(s1 - s0);
            let tau1 = T::from_f64(horizon - s1);
            let b_tau1 = tau1 * decay_integral_ratio(a * tau1);
            let e_tau1 = (-a * tau1).exp();
            let int_b2 = b_tau1 * b_tau1 * ds
                + b_tau1 * e_tau1 * ds * ds * hw_b_integral_ratio(a * ds) * T::from_f64(2.0)
                + e_tau1 * e_tau1 * ds * ds * ds * hw_b_squared_ratio(a * ds);
            total += sig * sig * int_b2;
        }
        total
    }
}

/// Grzelak–Oosterlee $(a, b, c)$ square-root variance moment approximation
/// $\mathbb{E}[\sqrt{V_s}] \approx a + b e^{-c s}$ matching `QuantLib::AnalyticH1HWEngine`.
fn grzelak_oosterlee_sqrt_v_params<T: Real>(h: &HestonParams<T>) -> (T, T, T) {
    let v0 = h.v0.max_val(T::zero());
    let kappa = h.kappa;
    let theta = h.theta.max_val(T::zero());
    let gamma = h.sigma_v;
    let gamma2 = gamma * gamma;

    if gamma.val().abs() <= 1e-7 || kappa.val() <= 1e-10 {
        if v0.val() == 0.0
            && theta.val() == 0.0
            && !v0.has_nonzero_derivative_lanes()
            && !theta.has_nonzero_derivative_lanes()
        {
            return (T::zero(), T::zero(), T::one());
        }
        let a = theta.sqrt();
        let sv0 = v0.sqrt();
        let b = sv0 - a;
        if (sv0 + a).val() <= 1e-15 {
            return (a, b, kappa);
        }
        let v1 = (theta + (v0 - theta) * (-kappa).exp())
            .max_val(T::zero())
            .sqrt();
        // Exact rationalized identity:
        // (v1 - a) / b == exp(-kappa) * (sqrt(v0) + a) / (v1 + a),
        // singularity-free across both v0 == theta and kappa == 0 with exact AD tangents.
        let c = kappa + (v1 + a).ln() - (sv0 + a).ln();
        return (a, b, c);
    }

    let d = kappa * theta * T::from_f64(4.0) / gamma2;
    if d.val() * 2.0 > 1.0 {
        // 8 * kappa * theta / gamma^2 > 1
        let a = (theta - gamma2 / (kappa * T::from_f64(8.0)))
            .max_val(T::zero())
            .sqrt();
        let b = v0.sqrt() - a;
        let exp_m_k = (-kappa).exp();
        let one_m_exp = decay_integral_ratio(kappa) * kappa;
        let c_1 = gamma2 * one_m_exp / (kappa * T::from_f64(4.0));
        let lam_1 = kappa * v0 * exp_m_k * T::from_f64(4.0) / (gamma2 * one_m_exp);
        let lam_approx = (c_1 * (lam_1 - T::one())
            + c_1 * d * (T::one() + T::one() / ((d + lam_1) * T::from_f64(2.0))))
        .max_val(T::zero())
        .sqrt();
        let c = if b.val().abs() <= 1e-11 || ((lam_approx - a) / b).val() <= 1e-11 {
            kappa
        } else {
            -((lam_approx - a) / b).ln()
        };
        (a, b, c)
    } else {
        // 8 * kappa * theta / gamma^2 <= 1: exact noncentral chi-square series at t2 = 1/kappa.
        // Factor Gamma(d/2 + 1) = (d/2) * Gamma(d/2) so d == 0 (theta == 0) is C^infty with no 0/0.
        let half_d = d * T::from_f64(0.5);
        let half_dp1 = (d + T::one()) * T::from_f64(0.5);
        let r0 = (ln_gamma_pos(half_dp1) - ln_gamma_pos(half_d + T::one())).exp();
        let ratio_gamma = half_d * r0;
        let a = (gamma2 / (kappa * T::from_f64(2.0))).sqrt() * ratio_gamma;

        let e_m1 = (-1.0_f64).exp();
        let one_m_em1 = 1.0 - e_m1;
        let c_t2 = gamma2 * T::from_f64(one_m_em1 / 4.0) / kappa;
        let lam_t2 = kappa * v0 * T::from_f64(4.0 * e_m1 / one_m_em1) / gamma2;
        let half_lam = lam_t2 * T::from_f64(0.5);

        let mut sum = ratio_gamma;
        let mut s_term = r0 * half_lam * half_dp1;
        for k in 1..1000 {
            sum += s_term;
            if s_term.val().abs() <= (f32::EPSILON as f64) * sum.val().abs().max(1.0) {
                break;
            }
            let kf = T::from_f64(k as f64);
            s_term =
                s_term * half_lam * (half_dp1 + kf) / (T::from_f64((k + 1) as f64) * (half_d + kf));
        }
        let lambda_t2 = sum * (c_t2 * T::from_f64(2.0)).sqrt() * (-half_lam).exp();
        let b = v0.sqrt() - a;
        let c = if b.val().abs() <= 1e-11 || ((lambda_t2 - a) / b).val() <= 1e-11 {
            kappa
        } else {
            -kappa * ((lambda_t2 - a) / b).ln()
        };
        (a, b, c)
    }
}

/// Dated hybrid Heston–Hull–White European option pricer supporting both exact
/// uncorrelated $\rho_{xr} = 0$ (`QuantLib::AnalyticHestonHullWhiteEngine`) and
/// correlated $\rho_{xr} \ne 0$ H1–HW (`QuantLib::AnalyticH1HWEngine`) over arbitrary
/// `YieldTermStructure`s and constant or piecewise-constant Hull–White volatility.
#[derive(Clone, Debug, PartialEq)]
pub struct DatedAnalyticHestonHullWhite<T: Real = f64> {
    pub reference_date: Date,
    pub day_counter: DayCounter,
    pub heston: HestonParams<T>,
    pub hw_a: T,
    pub hw_vol: HullWhiteShortRateVol<T>,
    pub rho_xr: T,
    pub quadrature_order: usize,
}

impl<T: Real> DatedAnalyticHestonHullWhite<T> {
    /// Construct an uncorrelated ($\rho_{xr} = 0$) hybrid engine matching
    /// `QuantLib::AnalyticHestonHullWhiteEngine`.
    pub fn new_uncorrelated(
        reference_date: Date,
        day_counter: DayCounter,
        heston: HestonParams<T>,
        hw_a: T,
        hw_sigma: T,
    ) -> Self {
        Self {
            reference_date,
            day_counter,
            heston,
            hw_a,
            hw_vol: HullWhiteShortRateVol::Constant(hw_sigma),
            rho_xr: T::zero(),
            quadrature_order: 144,
        }
    }

    /// Construct a correlated H1–HW hybrid engine matching `QuantLib::AnalyticH1HWEngine`.
    pub fn new_h1hw(
        reference_date: Date,
        day_counter: DayCounter,
        heston: HestonParams<T>,
        hw_a: T,
        hw_sigma: T,
        rho_xr: T,
    ) -> Self {
        Self {
            reference_date,
            day_counter,
            heston,
            hw_a,
            hw_vol: HullWhiteShortRateVol::Constant(hw_sigma),
            rho_xr,
            quadrature_order: 144,
        }
    }

    /// Construct with general piecewise-constant Hull–White short-rate volatility.
    pub fn with_hw_vol(
        reference_date: Date,
        day_counter: DayCounter,
        heston: HestonParams<T>,
        hw_a: T,
        hw_vol: HullWhiteShortRateVol<T>,
        rho_xr: T,
    ) -> Self {
        Self {
            reference_date,
            day_counter,
            heston,
            hw_a,
            hw_vol,
            rho_xr,
            quadrature_order: 144,
        }
    }

    pub fn with_quadrature_order(mut self, order: usize) -> Self {
        self.quadrature_order = order.max(32);
        self
    }

    pub fn validate(&self) -> Result<(), ModelsError> {
        if [
            self.heston.v0,
            self.heston.kappa,
            self.heston.theta,
            self.heston.sigma_v,
            self.heston.rho,
            self.hw_a,
            self.rho_xr,
        ]
        .iter()
        .any(|v| !v.all_lanes_finite())
            || self.heston.v0.val() < 0.0
            || self.heston.kappa.val() < 0.0
            || self.heston.theta.val() < 0.0
            || self.heston.sigma_v.val() < 0.0
            || self.heston.rho.val().abs() > 1.0
            || self.hw_a.val() < 0.0
            || self.rho_xr.val().abs() > 1.0
            || (self.heston.rho.val().powi(2) + self.rho_xr.val().powi(2) > 1.0 + 1e-12)
        {
            return Err(ModelsError::InvalidInput(
                "invalid DatedAnalyticHestonHullWhite parameters or non-PSD correlation",
            ));
        }
        self.hw_vol.validate()
    }

    /// Total Gaussian-Heston hybrid variance add-on $\Sigma_{\text{hyb}}^2(T)$ such that
    /// $\Phi_{\text{hyb}}(z, T) = \Phi_{\text{Heston}}(z, T) \exp\!\left(-\frac{1}{2}\Sigma_{\text{hyb}}^2(T)(z^2 + i z)\right)$.
    pub fn try_hybrid_variance_addon(&self, expiry_time: f64) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !expiry_time.is_finite() || expiry_time < 0.0 {
                return Err(ModelsError::InvalidInput(
                    "expiry_time must be finite and nonnegative",
                ));
            }
            if expiry_time == 0.0 {
                return Ok(T::zero());
            }
            let bond_var = self.hw_vol.integrated_bond_variance(self.hw_a, expiry_time);
            if self.rho_xr.val() == 0.0 && !self.rho_xr.has_nonzero_derivative_lanes() {
                return Ok(bond_var);
            }
            let (a_go, b_go, c_go) = grzelak_oosterlee_sqrt_v_params(&self.heston);
            let mut cross = T::zero();
            for (s0, s1, sig_r) in self.hw_vol.slabs_up_to(expiry_time) {
                let ds = T::from_f64(s1 - s0);
                let tau1 = T::from_f64(expiry_time - s1);
                let b_tau1 = tau1 * decay_integral_ratio(self.hw_a * tau1);
                let e_tau1 = (-self.hw_a * tau1).exp();
                // Integral over [s0, s1] of 1 * B(s, T) ds
                let int_const = b_tau1 * ds + e_tau1 * hw_exp_b_integral(self.hw_a, T::zero(), ds);
                // Integral over [s0, s1] of exp(-c_go * s) * B(s, T) ds
                let e_cs0 = (-c_go * T::from_f64(s0)).exp();
                let int_exp = e_cs0
                    * (b_tau1 * ds * decay_integral_ratio(c_go * ds)
                        + e_tau1 * hw_exp_b_integral(self.hw_a, c_go, ds));
                cross += sig_r * (a_go * int_const + b_go * int_exp);
            }
            Ok(bond_var + self.rho_xr * cross * T::from_f64(2.0))
        })
    }

    /// Unit-forward characteristic function $\Phi(z, T)$ under the $T$-forward measure.
    pub fn try_char_func_unit_forward(
        &self,
        z: Complex<T>,
        expiry_time: f64,
    ) -> Result<Complex<T>, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !z.re.all_lanes_finite() || !z.im.all_lanes_finite() {
                return Err(ModelsError::InvalidInput(
                    "DatedAnalyticHestonHullWhite characteristic frequency z must be finite",
                ));
            }
            let hyb_var = self.try_hybrid_variance_addon(expiry_time)?;
            if expiry_time == 0.0 {
                return Ok(Complex::one());
            }
            let t_t = T::from_f64(expiry_time);
            let psi = z * z + Complex::i() * z;
            if self.heston.sigma_v.val() == 0.0
                && !self.heston.sigma_v.has_nonzero_derivative_lanes()
            {
                let mean_heston_var = self.heston.theta * t_t
                    + (self.heston.v0 - self.heston.theta)
                        * t_t
                        * decay_integral_ratio(self.heston.kappa * t_t);
                let tot_var = mean_heston_var + hyb_var;
                if tot_var.val() < 0.0 {
                    return Err(ModelsError::InvalidInput(
                        "negative total BSM-Hull-White variance",
                    ));
                }
                let out = (-psi * (tot_var * T::from_f64(0.5))).exp();
                if !out.re.all_lanes_finite() || !out.im.all_lanes_finite() {
                    return Err(ModelsError::InvalidInput(
                        "non-finite DatedAnalyticHestonHullWhite characteristic function",
                    ));
                }
                return Ok(out);
            }
            if hyb_var.val() < 0.0 {
                return Err(ModelsError::InvalidInput(
                    "H1-HW Fourier integration is unstable when negative rho_xr makes hybrid variance negative",
                ));
            }
            let phi_h = self
                .heston
                .char_func_unit_spot(z, T::zero(), T::zero(), t_t);
            let out = phi_h * (-psi * (hyb_var * T::from_f64(0.5))).exp();
            if !out.re.all_lanes_finite() || !out.im.all_lanes_finite() {
                return Err(ModelsError::InvalidInput(
                    "non-finite DatedAnalyticHestonHullWhite characteristic function",
                ));
            }
            Ok(out)
        })
    }

    /// Price a European Call or Put at continuous maturity `expiry_time` over general
    /// risk-free and dividend `YieldTermStructure`s.
    pub fn try_price_at_time(
        &self,
        spot: T,
        strike: T,
        expiry_time: f64,
        r_curve: &impl YieldTermStructure<T>,
        q_curve: &impl YieldTermStructure<T>,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !spot.all_lanes_finite()
                || !strike.all_lanes_finite()
                || spot.val() <= 0.0
                || strike.val() <= 0.0
                || !expiry_time.is_finite()
                || expiry_time < 0.0
            {
                return Err(ModelsError::InvalidInput(
                    "DatedAnalyticHestonHullWhite requires positive spot/strike and expiry_time >= 0",
                ));
            }
            if expiry_time == 0.0 {
                return Ok(if is_call {
                    (spot - strike).max_val(T::zero())
                } else {
                    (strike - spot).max_val(T::zero())
                });
            }
            let df_r = r_curve.discount_factor(expiry_time);
            let df_q = q_curve.discount_factor(expiry_time);
            if !df_r.all_lanes_finite()
                || !df_q.all_lanes_finite()
                || df_r.val() <= 0.0
                || df_q.val() <= 0.0
            {
                return Err(ModelsError::InvalidInput(
                    "DatedAnalyticHestonHullWhite curves returned non-positive discount factor",
                ));
            }
            let fwd = spot * df_q / df_r;
            let t_t = T::from_f64(expiry_time);
            let mean_heston_var = self.heston.theta * t_t
                + (self.heston.v0 - self.heston.theta)
                    * t_t
                    * decay_integral_ratio(self.heston.kappa * t_t);
            let hyb_var = self.try_hybrid_variance_addon(expiry_time)?;
            if self.heston.sigma_v.val() == 0.0
                && !self.heston.sigma_v.has_nonzero_derivative_lanes()
            {
                let tot_var = mean_heston_var + hyb_var;
                if tot_var.val() < 0.0 {
                    return Err(ModelsError::InvalidInput(
                        "negative total BSM-Hull-White variance",
                    ));
                }
                let call = if tot_var.val() == 0.0 && !tot_var.has_nonzero_derivative_lanes() {
                    df_r * (fwd - strike).max_val(T::zero())
                } else {
                    let bs_vol = (tot_var / t_t).sqrt();
                    df_r * ql_vol::black76_undiscounted(fwd, strike, bs_vol, t_t, true)
                };
                let out = if is_call {
                    call
                } else {
                    call - df_r * (fwd - strike)
                };
                if !out.all_lanes_finite() {
                    return Err(ModelsError::InvalidInput(
                        "non-finite BSM-Hull-White option price",
                    ));
                }
                return Ok(out);
            }
            if hyb_var.val() < 0.0 {
                return Err(ModelsError::InvalidInput(
                    "H1-HW Fourier integration is unstable when negative rho_xr makes hybrid variance negative",
                ));
            }
            let total_cv_var = (mean_heston_var + hyb_var).max_val(T::from_f64(1e-12));
            let bs_vol = (total_cv_var / t_t).sqrt();
            let bs_call = df_r * ql_vol::black76_undiscounted(fwd, strike, bs_vol, t_t, true);

            let log_fk = (fwd / strike).ln();
            let rule = gauss_legendre(self.quadrature_order.max(32));
            let scale = 12.0 / total_cv_var.val().sqrt().max(0.05);
            let mut integral = T::zero();
            for (&node, &weight) in rule.nodes().iter().zip(rule.weights().iter()) {
                let one_minus = 1.0 - node;
                if one_minus <= 1e-15 {
                    continue;
                }
                let u_val = scale * (1.0 + node) / one_minus;
                let jac = 2.0 * scale / (one_minus * one_minus);
                let u = T::from_f64(u_val);
                let z = Complex::new(u, T::from_f64(-0.5));
                let u2_qtr = u_val * u_val + 0.25;
                let phi_bs = (-total_cv_var * T::from_f64(0.5 * u2_qtr)).exp();
                let phi_h = self
                    .heston
                    .char_func_unit_spot(z, T::zero(), T::zero(), t_t);
                let phi_hyb = phi_h * (-hyb_var * T::from_f64(0.5 * u2_qtr)).exp();
                let diff = Complex::from_real(phi_bs) - phi_hyb;
                let phase = Complex::new(T::zero(), u * log_fk).exp();
                let integrand = (phase * diff).re / T::from_f64(u2_qtr);
                integral += integrand * T::from_f64(weight * jac);
            }

            let call = bs_call
                + (fwd * strike).sqrt() * df_r * integral / T::from_f64(std::f64::consts::PI);
            let out = if is_call {
                call
            } else {
                call - df_r * (fwd - strike)
            };
            if !out.all_lanes_finite() {
                return Err(ModelsError::InvalidInput(
                    "non-finite DatedAnalyticHestonHullWhite option price",
                ));
            }
            Ok(out)
        })
    }

    /// Dated European vanilla option pricing at `expiry_date` over `r_curve` and `q_curve`.
    pub fn try_price_dated(
        &self,
        spot: T,
        strike: T,
        expiry_date: Date,
        r_curve: &impl YieldTermStructure<T>,
        q_curve: &impl YieldTermStructure<T>,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let t = self
                .day_counter
                .year_fraction(self.reference_date, expiry_date, None, None);
            if t < 0.0 {
                return Err(ModelsError::InvalidInput(
                    "DatedAnalyticHestonHullWhite expiry_date precedes reference_date",
                ));
            }
            self.try_price_at_time(spot, strike, t, r_curve, q_curve, is_call)
        })
    }

    pub fn price_dated(
        &self,
        spot: T,
        strike: T,
        expiry_date: Date,
        r_curve: &impl YieldTermStructure<T>,
        q_curve: &impl YieldTermStructure<T>,
        is_call: bool,
    ) -> T {
        self.try_price_dated(spot, strike, expiry_date, r_curve, q_curve, is_call)
            .expect("valid DatedAnalyticHestonHullWhite pricing inputs")
    }

    /// Dated COS strip pricer across multiple strikes on a single `expiry_date`.
    pub fn try_price_strip_dated(
        &self,
        spot: T,
        strikes: &[T],
        expiry_date: Date,
        r_curve: &impl YieldTermStructure<T>,
        q_curve: &impl YieldTermStructure<T>,
        is_call: bool,
    ) -> Result<Vec<T>, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            let t = self
                .day_counter
                .year_fraction(self.reference_date, expiry_date, None, None);
            if t < 0.0 || !spot.all_lanes_finite() || spot.val() <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "invalid inputs to DatedAnalyticHestonHullWhite::try_price_strip_dated",
                ));
            }
            if strikes.is_empty() {
                return Ok(Vec::new());
            }
            if strikes
                .iter()
                .any(|k| !k.all_lanes_finite() || k.val() <= 0.0)
            {
                return Err(ModelsError::InvalidInput(
                    "all strikes must be finite and positive",
                ));
            }
            if t == 0.0 {
                return Ok(strikes
                    .iter()
                    .map(|&k| {
                        if is_call {
                            (spot - k).max_val(T::zero())
                        } else {
                            (k - spot).max_val(T::zero())
                        }
                    })
                    .collect());
            }
            let r = r_curve.zero_rate(t);
            let q = q_curve.zero_rate(t);
            if !r.all_lanes_finite() || !q.all_lanes_finite() {
                return Err(ModelsError::InvalidInput(
                    "DatedAnalyticHestonHullWhite curves returned non-finite zero rate",
                ));
            }
            let t_t = T::from_f64(t);
            let hyb = self.try_hybrid_variance_addon(t)?;
            if self.heston.sigma_v.val() == 0.0
                && !self.heston.sigma_v.has_nonzero_derivative_lanes()
            {
                return strikes
                    .iter()
                    .map(|&k| self.try_price_at_time(spot, k, t, r_curve, q_curve, is_call))
                    .collect();
            }
            if hyb.val() < 0.0 {
                return Err(ModelsError::InvalidInput(
                    "H1-HW COS integration is unstable when negative rho_xr makes hybrid variance negative",
                ));
            }
            let prices = CosHestonEngine::default().price_impl_extra(
                |u| {
                    let z = self.heston.char_func_unit_spot(u, r, q, t_t);
                    let psi = u * u + Complex::i() * u;
                    z * (-psi * Complex::from_real(hyb * T::from_f64(0.5))).exp()
                },
                self.heston.v0,
                self.heston.theta,
                self.heston.sigma_v,
                self.heston.kappa,
                self.heston.rho,
                spot,
                r,
                q,
                t_t,
                strikes,
                is_call,
                hyb,
                -hyb * T::from_f64(0.5),
            );
            if prices.iter().any(|p| !p.all_lanes_finite()) {
                return Err(ModelsError::InvalidInput(
                    "non-finite DatedAnalyticHestonHullWhite strip price",
                ));
            }
            Ok(prices)
        })
    }

    /// Equivalent Black–Scholes–Merton implied volatility at `expiry_date` with exact
    /// AD implicit-function differentiation.
    pub fn try_implied_vol_dated(
        &self,
        spot: T,
        strike: T,
        expiry_date: Date,
        r_curve: &impl YieldTermStructure<T>,
        q_curve: &impl YieldTermStructure<T>,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let t = self
                .day_counter
                .year_fraction(self.reference_date, expiry_date, None, None);
            if t <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "implied_vol_dated requires strictly positive expiry time",
                ));
            }
            let price = self.try_price_at_time(spot, strike, t, r_curve, q_curve, is_call)?;
            let df_r = r_curve.discount_factor(t);
            let df_q = q_curve.discount_factor(t);
            let fwd = spot * df_q / df_r;
            let undisc = price / df_r;
            let iv0 = ql_vol::implied_black_vol(fwd.val(), strike.val(), t, undisc.val(), is_call)
                .map_err(|_| ModelsError::CalibrationFailed("Black IV inversion failed"))?;
            let t_t = T::from_f64(t);
            let (_, _, _, vega_t, _, _, _, volga_t) =
                ql_vol::black76_greeks(fwd, strike, T::from_f64(iv0), t_t, T::one(), is_call);
            if vega_t.val() > 1e-14 {
                Ok(ql_ad::ift_lift_1d(
                    iv0,
                    |v| ql_vol::black76_undiscounted(fwd, strike, v, t_t, is_call) - undisc,
                    vega_t,
                    volga_t.val(),
                ))
            } else {
                Ok(T::from_f64(iv0))
            }
        })
    }
}

// ============================================================================
// Extended Bates Models: Kou Double-Exponential & Deterministic Jump Intensity
// ============================================================================

/// Deterministic time-dependent jump intensity $\lambda(t)$ for extended Bates models.
#[derive(Clone, Debug, PartialEq)]
pub enum DeterministicJumpIntensity<T: Real = f64> {
    /// Mean-reverting deterministic intensity $d\lambda_t = \kappa_\lambda(\theta_\lambda - \lambda_t)dt$
    /// starting at $\lambda_0$, matching `QuantLib::BatesDetJumpModel`.
    MeanReverting {
        lambda0: T,
        kappa_lambda: T,
        theta_lambda: T,
    },
    /// Piecewise-constant deterministic jump intensity schedule on `[0, t_1), [t_1, t_2), ...`.
    PiecewiseConstant {
        knot_times: Vec<f64>,
        intensities: Vec<T>,
    },
}

impl<T: Real> DeterministicJumpIntensity<T> {
    pub fn validate(&self) -> Result<(), ModelsError> {
        match self {
            Self::MeanReverting {
                lambda0,
                kappa_lambda,
                theta_lambda,
            } => {
                if [lambda0, kappa_lambda, theta_lambda]
                    .iter()
                    .any(|x| !x.all_lanes_finite())
                    || lambda0.val() < 0.0
                    || kappa_lambda.val() < 0.0
                    || theta_lambda.val() < 0.0
                {
                    return Err(ModelsError::InvalidInput(
                        "invalid MeanReverting jump intensity parameters",
                    ));
                }
                Ok(())
            }
            Self::PiecewiseConstant {
                knot_times,
                intensities,
            } => {
                if intensities.is_empty()
                    || !(intensities.len() == knot_times.len()
                        || intensities.len() == knot_times.len() + 1)
                    || knot_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
                    || knot_times.windows(2).any(|w| w[1] <= w[0])
                    || intensities
                        .iter()
                        .any(|l| !l.all_lanes_finite() || l.val() < 0.0)
                {
                    return Err(ModelsError::InvalidInput(
                        "invalid PiecewiseConstant jump intensity parameters",
                    ));
                }
                Ok(())
            }
        }
    }

    /// Integrated jump arrival count $\Lambda(\tau) = \int_0^\tau \lambda(s)\, ds$.
    pub fn integrated_intensity(&self, tau: T) -> T {
        if tau.val() <= 0.0 {
            return T::zero();
        }
        match self {
            Self::MeanReverting {
                lambda0,
                kappa_lambda,
                theta_lambda,
            } => {
                tau * (*theta_lambda
                    + (*lambda0 - *theta_lambda) * decay_integral_ratio(*kappa_lambda * tau))
            }
            Self::PiecewiseConstant {
                knot_times,
                intensities,
            } => {
                let t_val = tau.val();
                let mut acc = T::zero();
                let mut start = T::zero();
                let mut start_f = 0.0;
                for (i, &kt) in knot_times.iter().enumerate() {
                    if kt <= start_f {
                        continue;
                    }
                    let lam = intensities[i.min(intensities.len() - 1)];
                    if t_val <= kt {
                        acc += lam * (tau - start);
                        return acc;
                    }
                    let end_t = T::from_f64(kt);
                    acc += lam * (end_t - start);
                    start = end_t;
                    start_f = kt;
                }
                let lam_last = *intensities.last().unwrap();
                acc + lam_last * (tau - start)
            }
        }
    }
}

/// Shared Lewis Black–Scholes control-variate Fourier pricer for Heston + jump-exponent models.
#[allow(clippy::too_many_arguments)]
fn price_heston_jump_lewis<T: Real, F: Fn(Complex<T>) -> Complex<T>>(
    heston: &HestonParams<T>,
    jump_ln_cf: F,
    extra_var: T,
    spot: T,
    strike: T,
    df_r: T,
    df_q: T,
    expiry: T,
    quadrature_order: usize,
    is_call: bool,
) -> T {
    let fwd = spot * df_q / df_r;
    let mean_h_var = heston.theta * expiry
        + (heston.v0 - heston.theta) * expiry * decay_integral_ratio(heston.kappa * expiry);
    let total_cv_var = (mean_h_var + extra_var).max_val(T::from_f64(1e-12));
    let bs_vol = (total_cv_var / expiry).sqrt();
    let bs_call = df_r * ql_vol::black76_undiscounted(fwd, strike, bs_vol, expiry, true);

    let log_fk = (fwd / strike).ln();
    let rule = gauss_legendre(quadrature_order.max(32));
    let scale = 12.0 / total_cv_var.val().sqrt().max(0.05);
    let mut integral = T::zero();
    for (&node, &weight) in rule.nodes().iter().zip(rule.weights().iter()) {
        let one_minus = 1.0 - node;
        if one_minus <= 1e-15 {
            continue;
        }
        let u_val = scale * (1.0 + node) / one_minus;
        let jac = 2.0 * scale / (one_minus * one_minus);
        let u = T::from_f64(u_val);
        let z = Complex::new(u, T::from_f64(-0.5));
        let u2_qtr = u_val * u_val + 0.25;
        let phi_bs = (-total_cv_var * T::from_f64(0.5 * u2_qtr)).exp();
        let phi_h = heston.char_func_unit_spot(z, T::zero(), T::zero(), expiry);
        let phi_total = phi_h * jump_ln_cf(z).exp();
        let diff = Complex::from_real(phi_bs) - phi_total;
        let phase = Complex::new(T::zero(), u * log_fk).exp();
        let integrand = (phase * diff).re / T::from_f64(u2_qtr);
        integral += integrand * T::from_f64(weight * jac);
    }

    let call =
        bs_call + (fwd * strike).sqrt() * df_r * integral / T::from_f64(std::f64::consts::PI);
    if is_call {
        call
    } else {
        call - df_r * (fwd - strike)
    }
}

/// Heston stochastic volatility + asymmetric Kou double-exponential jumps
/// (`QuantLib::BatesDoubleExpModel` & `QuantLib::BatesDoubleExpEngine`).
///
/// Upward log-jumps are $\text{Exp}(\eta_{\text{up}})$ ($\eta_{\text{up}} > 1$, mean $1/\eta_{\text{up}}$)
/// with probability `p_up`, and downward log-jump magnitudes are $\text{Exp}(\eta_{\text{down}})$
/// ($\eta_{\text{down}} > 0$, mean $1/\eta_{\text{down}}$) with probability `1 - p_up`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BatesDoubleExpModel<T: Real = f64> {
    pub heston: HestonParams<T>,
    pub lambda: T,
    pub p_up: T,
    pub eta_up: T,
    pub eta_down: T,
}

impl<T: Real> BatesDoubleExpModel<T> {
    pub fn try_new(
        heston: HestonParams<T>,
        lambda: T,
        p_up: T,
        eta_up: T,
        eta_down: T,
    ) -> Result<Self, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let model = Self {
                heston,
                lambda,
                p_up,
                eta_up,
                eta_down,
            };
            model.validate()?;
            Ok(model)
        })
    }

    pub fn new(heston: HestonParams<T>, lambda: T, p_up: T, eta_up: T, eta_down: T) -> Self {
        Self::try_new(heston, lambda, p_up, eta_up, eta_down)
            .expect("valid BatesDoubleExpModel parameters")
    }

    /// Construct from QuantLib's mean-jump-size parameterization `(lambda, nu_up, nu_down, p)`,
    /// where `eta_up = 1 / nu_up` (`0 < nu_up < 1`) and `eta_down = 1 / nu_down` (`nu_down > 0`).
    pub fn try_from_quantlib_nu(
        heston: HestonParams<T>,
        lambda: T,
        nu_up: T,
        nu_down: T,
        p_up: T,
    ) -> Result<Self, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !nu_up.all_lanes_finite()
                || !nu_down.all_lanes_finite()
                || nu_up.val() <= 0.0
                || nu_up.val() >= 1.0
                || nu_down.val() <= 0.0
            {
                return Err(ModelsError::InvalidInput(
                    "QuantLib BatesDoubleExp requires 0 < nu_up < 1 and nu_down > 0",
                ));
            }
            Self::try_new(heston, lambda, p_up, T::one() / nu_up, T::one() / nu_down)
        })
    }

    pub fn validate(&self) -> Result<(), ModelsError> {
        if [
            self.heston.v0,
            self.heston.kappa,
            self.heston.theta,
            self.heston.sigma_v,
            self.heston.rho,
            self.lambda,
            self.p_up,
            self.eta_up,
            self.eta_down,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || self.heston.v0.val() < 0.0
            || self.heston.kappa.val() < 0.0
            || self.heston.theta.val() < 0.0
            || self.heston.sigma_v.val() < 0.0
            || self.heston.rho.val().abs() > 1.0
            || self.lambda.val() < 0.0
            || !(0.0..=1.0).contains(&self.p_up.val())
            || self.eta_up.val() <= 1.0
            || self.eta_down.val() <= 0.0
        {
            return Err(ModelsError::InvalidInput(
                "BatesDoubleExpModel requires valid Heston params, lambda >= 0, p_up in [0,1], eta_up > 1, eta_down > 0",
            ));
        }
        Ok(())
    }

    /// Martingale-compensated Kou log-characteristic exponent per unit integrated intensity
    /// evaluated at Fourier argument `z` (where $g = i z$).
    #[inline]
    pub(crate) fn kou_unit_intensity_ln_cf(&self, z: Complex<T>) -> Complex<T> {
        let g = Complex::i() * z;
        let q_down = T::one() - self.p_up;
        let up_cf =
            Complex::from_real(self.p_up * self.eta_up) / (Complex::from_real(self.eta_up) - g);
        let down_cf =
            Complex::from_real(q_down * self.eta_down) / (Complex::from_real(self.eta_down) + g);
        let comp = self.p_up * self.eta_up / (self.eta_up - T::one())
            + q_down * self.eta_down / (self.eta_down + T::one())
            - T::one();
        up_cf + down_cf - Complex::one() - g * comp
    }

    #[inline]
    pub(crate) fn kou_cumulants(&self, int_lambda: T) -> (T, T) {
        let q_down = T::one() - self.p_up;
        let mean_y = self.p_up / self.eta_up - q_down / self.eta_down;
        let comp = self.p_up * self.eta_up / (self.eta_up - T::one())
            + q_down * self.eta_down / (self.eta_down + T::one())
            - T::one();
        let e_y2 = T::from_f64(2.0)
            * (self.p_up / (self.eta_up * self.eta_up) + q_down / (self.eta_down * self.eta_down));
        (int_lambda * e_y2, int_lambda * (mean_y - comp))
    }

    pub fn char_func_unit_spot(&self, u: Complex<T>, rate: T, div: T, tau: T) -> Complex<T> {
        let int_lam = self.lambda * tau;
        self.heston.char_func_unit_spot(u, rate, div, tau)
            * (self.kou_unit_intensity_ln_cf(u) * int_lam).exp()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_price_fourier(
        &self,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        quadrature_order: usize,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if [spot, strike, rate, div, expiry]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || spot.val() <= 0.0
                || strike.val() <= 0.0
                || expiry.val() < 0.0
            {
                return Err(ModelsError::InvalidInput(
                    "invalid option inputs in BatesDoubleExpModel::try_price_fourier",
                ));
            }
            if expiry.val() == 0.0 {
                return Ok(if is_call {
                    (spot - strike).max_val(T::zero())
                } else {
                    (strike - spot).max_val(T::zero())
                });
            }
            let int_lam = self.lambda * expiry;
            let (jump_var, _) = self.kou_cumulants(int_lam);
            let df_r = (-rate * expiry).exp();
            let df_q = (-div * expiry).exp();
            Ok(price_heston_jump_lewis(
                &self.heston,
                |z| self.kou_unit_intensity_ln_cf(z) * int_lam,
                jump_var,
                spot,
                strike,
                df_r,
                df_q,
                expiry,
                quadrature_order,
                is_call,
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_fourier(
        &self,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        quadrature_order: usize,
        is_call: bool,
    ) -> T {
        self.try_price_fourier(spot, strike, rate, div, expiry, quadrature_order, is_call)
            .expect("valid BatesDoubleExpModel Fourier inputs")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_price_cos(
        &self,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        engine: CosHestonEngine,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if [spot, strike, rate, div, expiry]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || spot.val() <= 0.0
                || strike.val() <= 0.0
                || expiry.val() < 0.0
            {
                return Err(ModelsError::InvalidInput(
                    "invalid option inputs in BatesDoubleExpModel::try_price_cos",
                ));
            }
            if expiry.val() == 0.0 {
                return Ok(if is_call {
                    (spot - strike).max_val(T::zero())
                } else {
                    (strike - spot).max_val(T::zero())
                });
            }
            let (jump_var, jump_drift) = self.kou_cumulants(self.lambda * expiry);
            Ok(engine.price_single_impl_extra(
                |u| self.char_func_unit_spot(u, rate, div, expiry),
                self.heston.v0,
                self.heston.theta,
                self.heston.sigma_v,
                self.heston.kappa,
                self.heston.rho,
                spot,
                rate,
                div,
                expiry,
                strike,
                is_call,
                jump_var,
                jump_drift,
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_cos(&self, spot: T, strike: T, rate: T, div: T, expiry: T, is_call: bool) -> T {
        self.try_price_cos(
            spot,
            strike,
            rate,
            div,
            expiry,
            CosHestonEngine::default(),
            is_call,
        )
        .expect("valid BatesDoubleExpModel COS inputs")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_price_dated(
        &self,
        spot: T,
        strike: T,
        reference_date: Date,
        expiry_date: Date,
        day_counter: DayCounter,
        r_curve: &impl YieldTermStructure<T>,
        q_curve: &impl YieldTermStructure<T>,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let t = day_counter.year_fraction(reference_date, expiry_date, None, None);
            if t < 0.0 {
                return Err(ModelsError::InvalidInput(
                    "expiry_date precedes reference_date",
                ));
            }
            if t == 0.0 {
                return Ok(if is_call {
                    (spot - strike).max_val(T::zero())
                } else {
                    (strike - spot).max_val(T::zero())
                });
            }
            let r = r_curve.zero_rate(t);
            let q = q_curve.zero_rate(t);
            self.try_price_fourier(spot, strike, r, q, T::from_f64(t), 128, is_call)
        })
    }
}

/// Bates model with deterministic time-dependent jump intensity
/// (`QuantLib::BatesDetJumpModel` & `QuantLib::BatesDetJumpEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct BatesDetJumpModel<T: Real = f64> {
    pub heston: HestonParams<T>,
    pub mu_j: T,
    pub sigma_j: T,
    pub intensity: DeterministicJumpIntensity<T>,
}

impl<T: Real> BatesDetJumpModel<T> {
    pub fn try_new(
        bates: BatesParams<T>,
        kappa_lambda: T,
        theta_lambda: T,
    ) -> Result<Self, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let model = Self {
                heston: bates.heston,
                mu_j: bates.mu_j,
                sigma_j: bates.sigma_j,
                intensity: DeterministicJumpIntensity::MeanReverting {
                    lambda0: bates.lambda,
                    kappa_lambda,
                    theta_lambda,
                },
            };
            model.validate()?;
            Ok(model)
        })
    }

    pub fn new(bates: BatesParams<T>, kappa_lambda: T, theta_lambda: T) -> Self {
        Self::try_new(bates, kappa_lambda, theta_lambda)
            .expect("valid BatesDetJumpModel parameters")
    }

    pub fn try_with_intensity(
        heston: HestonParams<T>,
        mu_j: T,
        sigma_j: T,
        intensity: DeterministicJumpIntensity<T>,
    ) -> Result<Self, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let model = Self {
                heston,
                mu_j,
                sigma_j,
                intensity,
            };
            model.validate()?;
            Ok(model)
        })
    }

    pub fn validate(&self) -> Result<(), ModelsError> {
        if [
            self.heston.v0,
            self.heston.kappa,
            self.heston.theta,
            self.heston.sigma_v,
            self.heston.rho,
            self.mu_j,
            self.sigma_j,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
            || self.heston.v0.val() < 0.0
            || self.heston.kappa.val() < 0.0
            || self.heston.theta.val() < 0.0
            || self.heston.sigma_v.val() < 0.0
            || self.heston.rho.val().abs() > 1.0
            || self.sigma_j.val() < 0.0
        {
            return Err(ModelsError::InvalidInput(
                "invalid parameters in BatesDetJumpModel",
            ));
        }
        self.intensity.validate()
    }

    #[inline]
    fn merton_unit_intensity_ln_cf(&self, z: Complex<T>) -> Complex<T> {
        let i = Complex::i();
        let g = i * z;
        let half_sig2 = self.sigma_j * self.sigma_j * T::from_f64(0.5);
        let jump = (g * self.mu_j + g * g * half_sig2).exp();
        let comp = (self.mu_j + half_sig2).exp() - T::one();
        jump - Complex::one() - g * comp
    }

    pub fn char_func_unit_spot(&self, u: Complex<T>, rate: T, div: T, tau: T) -> Complex<T> {
        let int_lam = self.intensity.integrated_intensity(tau);
        self.heston.char_func_unit_spot(u, rate, div, tau)
            * (self.merton_unit_intensity_ln_cf(u) * int_lam).exp()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_price_fourier(
        &self,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        quadrature_order: usize,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if [spot, strike, rate, div, expiry]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || spot.val() <= 0.0
                || strike.val() <= 0.0
                || expiry.val() < 0.0
            {
                return Err(ModelsError::InvalidInput(
                    "invalid option inputs in BatesDetJumpModel::try_price_fourier",
                ));
            }
            if expiry.val() == 0.0 {
                return Ok(if is_call {
                    (spot - strike).max_val(T::zero())
                } else {
                    (strike - spot).max_val(T::zero())
                });
            }
            let int_lam = self.intensity.integrated_intensity(expiry);
            let jump_var = int_lam * (self.mu_j * self.mu_j + self.sigma_j * self.sigma_j);
            let df_r = (-rate * expiry).exp();
            let df_q = (-div * expiry).exp();
            Ok(price_heston_jump_lewis(
                &self.heston,
                |z| self.merton_unit_intensity_ln_cf(z) * int_lam,
                jump_var,
                spot,
                strike,
                df_r,
                df_q,
                expiry,
                quadrature_order,
                is_call,
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_fourier(
        &self,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        quadrature_order: usize,
        is_call: bool,
    ) -> T {
        self.try_price_fourier(spot, strike, rate, div, expiry, quadrature_order, is_call)
            .expect("valid BatesDetJumpModel Fourier inputs")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_price_cos(
        &self,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        engine: CosHestonEngine,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.validate()?;
            if [spot, strike, rate, div, expiry]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || spot.val() <= 0.0
                || strike.val() <= 0.0
                || expiry.val() < 0.0
            {
                return Err(ModelsError::InvalidInput(
                    "invalid option inputs in BatesDetJumpModel::try_price_cos",
                ));
            }
            if expiry.val() == 0.0 {
                return Ok(if is_call {
                    (spot - strike).max_val(T::zero())
                } else {
                    (strike - spot).max_val(T::zero())
                });
            }
            let int_lam = self.intensity.integrated_intensity(expiry);
            let jump_var = int_lam * (self.mu_j * self.mu_j + self.sigma_j * self.sigma_j);
            let jump_drift = int_lam
                * (self.mu_j + T::one()
                    - (self.mu_j + self.sigma_j * self.sigma_j * T::from_f64(0.5)).exp());
            Ok(engine.price_single_impl_extra(
                |u| self.char_func_unit_spot(u, rate, div, expiry),
                self.heston.v0,
                self.heston.theta,
                self.heston.sigma_v,
                self.heston.kappa,
                self.heston.rho,
                spot,
                rate,
                div,
                expiry,
                strike,
                is_call,
                jump_var,
                jump_drift,
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_cos(&self, spot: T, strike: T, rate: T, div: T, expiry: T, is_call: bool) -> T {
        self.try_price_cos(
            spot,
            strike,
            rate,
            div,
            expiry,
            CosHestonEngine::default(),
            is_call,
        )
        .expect("valid BatesDetJumpModel COS inputs")
    }
}

/// Kou double-exponential Bates model with deterministic time-dependent jump intensity
/// (`QuantLib::BatesDoubleExpDetJumpModel` & `QuantLib::BatesDoubleExpDetJumpEngine`).
#[derive(Clone, Debug, PartialEq)]
pub struct BatesDoubleExpDetJumpModel<T: Real = f64> {
    pub base: BatesDoubleExpModel<T>,
    pub intensity: DeterministicJumpIntensity<T>,
}

impl<T: Real> BatesDoubleExpDetJumpModel<T> {
    pub fn try_new(
        base: BatesDoubleExpModel<T>,
        kappa_lambda: T,
        theta_lambda: T,
    ) -> Result<Self, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            base.validate()?;
            let intensity = DeterministicJumpIntensity::MeanReverting {
                lambda0: base.lambda,
                kappa_lambda,
                theta_lambda,
            };
            intensity.validate()?;
            Ok(Self { base, intensity })
        })
    }

    pub fn new(base: BatesDoubleExpModel<T>, kappa_lambda: T, theta_lambda: T) -> Self {
        Self::try_new(base, kappa_lambda, theta_lambda)
            .expect("valid BatesDoubleExpDetJumpModel parameters")
    }

    pub fn char_func_unit_spot(&self, u: Complex<T>, rate: T, div: T, tau: T) -> Complex<T> {
        let int_lam = self.intensity.integrated_intensity(tau);
        self.base.heston.char_func_unit_spot(u, rate, div, tau)
            * (self.base.kou_unit_intensity_ln_cf(u) * int_lam).exp()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_price_fourier(
        &self,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        quadrature_order: usize,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.base.validate()?;
            self.intensity.validate()?;
            if [spot, strike, rate, div, expiry]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || spot.val() <= 0.0
                || strike.val() <= 0.0
                || expiry.val() < 0.0
            {
                return Err(ModelsError::InvalidInput(
                    "invalid option inputs in BatesDoubleExpDetJumpModel::try_price_fourier",
                ));
            }
            if expiry.val() == 0.0 {
                return Ok(if is_call {
                    (spot - strike).max_val(T::zero())
                } else {
                    (strike - spot).max_val(T::zero())
                });
            }
            let int_lam = self.intensity.integrated_intensity(expiry);
            let (jump_var, _) = self.base.kou_cumulants(int_lam);
            let df_r = (-rate * expiry).exp();
            let df_q = (-div * expiry).exp();
            Ok(price_heston_jump_lewis(
                &self.base.heston,
                |z| self.base.kou_unit_intensity_ln_cf(z) * int_lam,
                jump_var,
                spot,
                strike,
                df_r,
                df_q,
                expiry,
                quadrature_order,
                is_call,
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn try_price_cos(
        &self,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        engine: CosHestonEngine,
        is_call: bool,
    ) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.base.validate()?;
            self.intensity.validate()?;
            if [spot, strike, rate, div, expiry]
                .iter()
                .any(|x| !x.all_lanes_finite())
                || spot.val() <= 0.0
                || strike.val() <= 0.0
                || expiry.val() < 0.0
            {
                return Err(ModelsError::InvalidInput(
                    "invalid option inputs in BatesDoubleExpDetJumpModel::try_price_cos",
                ));
            }
            if expiry.val() == 0.0 {
                return Ok(if is_call {
                    (spot - strike).max_val(T::zero())
                } else {
                    (strike - spot).max_val(T::zero())
                });
            }
            let int_lam = self.intensity.integrated_intensity(expiry);
            let (jump_var, jump_drift) = self.base.kou_cumulants(int_lam);
            Ok(engine.price_single_impl_extra(
                |u| self.char_func_unit_spot(u, rate, div, expiry),
                self.base.heston.v0,
                self.base.heston.theta,
                self.base.heston.sigma_v,
                self.base.heston.kappa,
                self.base.heston.rho,
                spot,
                rate,
                div,
                expiry,
                strike,
                is_call,
                jump_var,
                jump_drift,
            ))
        })
    }
}
