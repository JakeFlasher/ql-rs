//! Dated hybrid Heston–Hull–White European option engines (`AnalyticHestonHullWhiteEngine`
//! and `AnalyticH1HWEngine` over arbitrary `YieldTermStructure`s and constant or
//! piecewise-constant Hull–White volatility) and extended Bates jump-diffusion models
//! (`BatesDoubleExpModel`, `BatesDetJumpModel`, `BatesDoubleExpDetJumpModel`).

use crate::cos::{CosMarket, gaussian_at_variance};
use crate::heston_small_sigma::{checked_heston_rule, lewis_price};
use crate::hybrid::{AnalyticBsmHullWhiteEngine, HybridVariance, gaussian_base, go_sqrt_v_fit};
use crate::short_rate::decay_integral_ratio;
use crate::{BatesParams, Complex, CosHestonEngine, HestonParams, ModelsError};
use ql_ad::Real;
use ql_curves::{YieldTermStructure, curve_time};
use ql_math::quadrature::gauss_legendre;
use ql_time::{Date, DayCounter};

/// Dimensionless decay integral $\frac{1 - e^{-x}}{x}$, analytic at $x = 0$ ($\to 1$).
#[inline]
pub fn hw_decay_ratio<T: Real>(x: T) -> T {
    decay_integral_ratio(x)
}

/// Dimensionless integral $\frac{1}{T^2}\int_0^T B(a, s)\, ds = \frac{x - 1 + e^{-x}}{x^2}$,
/// analytic at $x = 0$ ($\to \frac{1}{2}$).
#[inline]
pub fn hw_b_integral_ratio<T: Real>(x: T) -> T {
    ql_math::ou_moments::decay_moment2(x)
}

/// Dimensionless integral $\frac{1}{T^3} \int_0^T B(a, s)^2 ds = \frac{2x + 4e^{-x} - e^{-2x} - 3}{2x^3}$,
/// analytic at $x = 0$ ($b_{\text{sq}}(0) = \frac{1}{3}$).
#[inline]
pub fn hw_b_squared_ratio<T: Real>(x: T) -> T {
    ql_math::ou_moments::integrated_decay_square(x)
}

/// Divided-difference integral $\int_0^t e^{-c v} B(a, t - v)\, dv$, smooth across
/// $a = 0$, $c = 0$, and $a = c$.
pub(crate) fn hw_exp_b_integral<T: Real>(a: T, c: T, t: T) -> T {
    let (x, y) = (a * t, c * t);
    let (base, gap) = if x.val() <= y.val() {
        (x, y - x)
    } else {
        (y, x - y)
    };
    // [D(x)-D(y)]/(y-x) = integral exp(-x u) B(y-x,u) du.
    ql_math::ou_moments::exponential_b(base, gap, 1.) * t * t
}

// For X = V / E[V], E[sqrt(X)] = integral (1 - E[exp(-u² X)]) / (sqrt(pi) u²) du.
// Put u = y/(1-y)^3 to cover the full half-line, using the exact CIR Laplace law.
fn cir_half_moment<T: Real>(h: &HestonParams<T>, t: f64) -> T {
    let kt = h.kappa * t;
    let initial = h.v0 * (-kt).exp();
    let mean = initial - h.theta * (-kt).exp_m1();
    if mean.val() <= 0. || h.sigma_v.val() == 0. {
        return mean.sqrt();
    }
    let scale = h.sigma_v * h.sigma_v * decay_integral_ratio(kt) * (0.5 * t) / mean;
    let p = initial / mean;
    let shape = h.feller_ratio();
    let rule = gauss_legendre(24);
    let mut sum = T::zero();
    for center in [0.25, 0.75] {
        for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
            let y = center + 0.25 * node;
            let rem = (1. - y).powi(3);
            let u2 = (y / rem).powi(2);
            let z = scale * u2;
            let log_laplace = -shape * z.ln_1p() - p * u2 / (T::one() + z);
            sum -= log_laplace.exp_m1() * (w * 0.25 * (1. + 2. * y) * (1. - y).powi(2) / (y * y));
        }
    }
    (mean / std::f64::consts::PI).sqrt() * sum
}

fn cir_bond_cross_moment<T: Real>(
    h: &HestonParams<T>,
    a: T,
    expiry: f64,
    start: f64,
    end: f64,
) -> T {
    let rule = gauss_legendre(64);
    let mut sum = T::zero();
    for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
        // Concentrate time nodes near the initial CIR transient.
        let x = 0.5 * (1. + node);
        let t = start + (end - start) * x.powi(3);
        let b = decay_integral_ratio(a * (expiry - t)) * (expiry - t);
        sum += b * cir_half_moment(h, t) * (w * x * x);
    }
    sum * (1.5 * (end - start))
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
        if knot_dates.first().is_some_and(|&d| d <= reference_date)
            || knot_dates.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(ModelsError::InvalidInput(
                "Hull-White volatility dates must increase strictly after reference_date",
            ));
        }
        let times: Vec<f64> = knot_dates
            .iter()
            .map(|&d| curve_time(&day_counter, reference_date, d))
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
        self.integrated_variance(a, horizon, T::zero(), T::zero())
    }

    fn integrated_variance(&self, a: T, horizon: f64, base: T, rho: T) -> T {
        let variance = AnalyticBsmHullWhiteEngine::effective_variance;
        if let Self::Constant(sigma) = *self {
            return variance(base, a, sigma, rho, T::from_f64(horizon));
        }
        // On each slab write B(t,T)=B(end,T)+exp(-a*(T-end)) B(t,end).
        let mut total = T::zero();
        for (start, end, sig) in self.slabs_up_to(horizon) {
            let dt = T::from_f64(end - start);
            let delay = horizon - end;
            let x = a * delay;
            let decay = (-x).exp();
            if a.val() * dt.val() > 2. {
                total += AnalyticBsmHullWhiteEngine::long_slab(base, a, sig, rho, dt, decay);
                continue;
            }
            let projected = if x.val() > 2. {
                AnalyticBsmHullWhiteEngine::long_loading(base, a, sig, rho) - (sig / a) * decay
            } else {
                rho.mul_add(base, sig * (decay_integral_ratio(x) * delay))
            };
            total += variance(projected, a, sig * decay, T::one(), dt)
                + T::sum_products(&[(
                    ql_ad::ScaledJetCoeff::from_f64(1.),
                    [base, base, T::one() - rho, T::one() + rho, dt],
                )]);
        }
        total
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
        if [self.hw_a, self.rho_xr]
            .iter()
            .any(|v| !v.all_lanes_finite())
            || !self.heston.is_valid()
            || self.hw_a.val() < 0.0
            || !ql_math::is_psd_correlation3(self.heston.rho.val(), self.rho_xr.val(), 0.)
        {
            return Err(ModelsError::InvalidInput(
                "invalid DatedAnalyticHestonHullWhite parameters or non-PSD correlation",
            ));
        }
        self.hw_vol.validate()
    }

    /// Total Gaussian-Heston hybrid variance add-on $\Sigma_{\text{hyb}}^2(T)$ such that
    /// $\Phi_{\text{hyb}}(z, T) = \Phi_{\text{Heston}}(z, T) \exp\!\left(-\frac{1}{2}\Sigma_{\text{hyb}}^2(T)(z^2 + i z)\right)$.
    /// The Grzelak–Oosterlee exponential fit is used when it decays. If the fit
    /// grows or is undefined, the cross moment transitions to numerical integration
    /// of the CIR law (64 time nodes × 48 Laplace nodes per rate-volatility slab).
    /// Replacing random spot volatility by its mean remains an H1–HW approximation.
    /// As the positive fit ratio approaches zero the fitted rate tends to infinity.
    /// The integral then uses the stationary level. The ratio sensitivity is
    /// singular at that limit, so use care when calibrating near a zero ratio.
    pub fn try_hybrid_variance_addon(&self, expiry_time: f64) -> Result<T, ModelsError> {
        ql_ad::TapeScope::rollback_on_err(|| self.variance_adjustment(expiry_time, T::zero()))
    }

    fn hybrid_variance(&self, t: f64) -> Result<HybridVariance<T>, ModelsError> {
        let base = gaussian_base(&self.heston, self.rho_xr);
        let adjustment = self.variance_adjustment(t, base)?;
        HybridVariance::new(&self.heston, adjustment, T::from_f64(t), base)
    }

    fn variance_adjustment(&self, expiry_time: f64, base: T) -> Result<T, ModelsError> {
        self.validate()?;
        if !expiry_time.is_finite() || expiry_time < 0.0 {
            return Err(ModelsError::InvalidInput(
                "expiry_time must be finite and nonnegative",
            ));
        }
        if expiry_time == 0.0 {
            return Ok(T::zero());
        }
        let checked = |variance: T| {
            variance
                .all_lanes_finite()
                .then_some(variance)
                .ok_or(ModelsError::InvalidInput(
                    "non-finite Heston-Hull-White variance adjustment",
                ))
        };
        let bond_var = self
            .hw_vol
            .integrated_variance(self.hw_a, expiry_time, base, self.rho_xr);
        if crate::cos::passive_zero(self.rho_xr) {
            return checked(bond_var);
        }
        let h = self.heston;
        let ((a_go, b_go, c_go), weight) =
            go_sqrt_v_fit(h.v0, h.kappa, h.theta, h.sigma_v, Some(expiry_time));
        let mut cross = T::zero();
        for (s0, s1, sig_r) in self.hw_vol.slabs_up_to(expiry_time) {
            if weight.val() == 1. && !weight.has_nonzero_derivative_lanes() {
                cross += sig_r * cir_bond_cross_moment(&h, self.hw_a, expiry_time, s0, s1);
                continue;
            }
            let ds = T::from_f64(s1 - s0);
            let tau1 = T::from_f64(expiry_time - s1);
            let b_tau1 = tau1 * decay_integral_ratio(self.hw_a * tau1);
            let e_tau1 = (-self.hw_a * tau1).exp();
            // Integral over [s0, s1] of 1 * B(s, T) ds
            let int_const = b_tau1 * ds + e_tau1 * hw_exp_b_integral(self.hw_a, T::zero(), ds);
            let int_exp = |c: T| {
                (-c * s0).exp()
                    * (b_tau1 * ds * decay_integral_ratio(c * ds)
                        + e_tau1 * hw_exp_b_integral(self.hw_a, c, ds))
            };
            let tilted = int_exp(c_go);
            let mut moment = (a_go - base) * int_const + b_go * tilted;
            // At the joint flat limit b=0. Initial variance risk decays
            // at kappa, while the σv² coefficient decays at twice kappa.
            if h.v0.val() == h.theta.val()
                && h.theta.val() > 0.
                && h.kappa.val() > 0.
                && h.sigma_v.val() == 0.
                && h.sigma_v.has_nonzero_derivative_lanes()
            {
                let shift = h.sigma_v * h.sigma_v / (h.kappa * h.theta.sqrt() * 16.);
                moment += shift * (int_exp(h.kappa * 2.) - tilted);
            }
            if weight.val() > 0. {
                let exact = cir_bond_cross_moment(&h, self.hw_a, expiry_time, s0, s1);
                moment = exact * weight + moment * (T::one() - weight);
            }
            cross += sig_r * moment;
        }
        checked(bond_var + self.rho_xr * cross * T::from_f64(2.0))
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
            let variance = self.hybrid_variance(expiry_time)?;
            if expiry_time == 0.0 {
                return Ok(Complex::one());
            }
            let t_t = T::from_f64(expiry_time);
            let out = variance.transform(&self.heston, z, t_t, T::zero());
            if !out.re.all_lanes_finite() || !out.im.all_lanes_finite() {
                return Err(ModelsError::InvalidInput(
                    "non-finite DatedAnalyticHestonHullWhite characteristic function",
                ));
            }
            Ok(out)
        })
    }

    fn market(
        spot: T,
        t: f64,
        r_curve: &impl YieldTermStructure<T>,
        q_curve: &impl YieldTermStructure<T>,
        call: bool,
    ) -> Result<CosMarket<T>, ModelsError> {
        let yield_at = |curve: &dyn YieldTermStructure<T>| {
            let df = curve.discount_factor(t);
            if !df.all_lanes_finite() || df.val() <= 0. {
                return Err(ModelsError::InvalidInput(
                    "DatedAnalyticHestonHullWhite curves returned non-positive discount factor",
                ));
            }
            Ok(ql_curves::log_discount_ratio(curve, 0., T::one(), t, df) / t)
        };
        Ok(CosMarket::new(
            spot,
            yield_at(r_curve)?,
            yield_at(q_curve)?,
            T::from_f64(t),
            call,
        ))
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
            let market = Self::market(spot, expiry_time, r_curve, q_curve, is_call)?;
            let t_t = T::from_f64(expiry_time);
            let variance = self.hybrid_variance(expiry_time)?;
            let hyb_var =
                match variance {
                    HybridVariance::Fourier(extra) => extra,
                    HybridVariance::Gaussian(total) => {
                        let out = gaussian_at_variance(self.heston, total, market)(strike);
                        return out.all_lanes_finite().then_some(out).ok_or(
                            ModelsError::InvalidInput("non-finite BSM-Hull-White option price"),
                        );
                    }
                };
            let total_cv_var = self.heston.average_variance(t_t) * t_t + hyb_var;
            let rule = checked_heston_rule(self.quadrature_order.max(32))?;
            let out = lewis_price(market, strike, total_cv_var, &rule, |z| {
                variance.transform(&self.heston, z, t_t, T::zero())
            });
            if !out.all_lanes_finite() {
                return Err(ModelsError::InvalidInput(
                    "non-finite DatedAnalyticHestonHullWhite option price",
                ));
            }
            Ok(out)
        })
    }

    fn expiry_time(&self, date: Date) -> Result<f64, ModelsError> {
        if date < self.reference_date {
            return Err(ModelsError::InvalidInput(
                "DatedAnalyticHestonHullWhite expiry_date precedes reference_date",
            ));
        }
        let t = curve_time(&self.day_counter, self.reference_date, date);
        (t.is_finite() && t >= 0.)
            .then_some(t)
            .ok_or(ModelsError::InvalidInput(
                "invalid Heston-Hull-White expiry time",
            ))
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
        self.try_price_at_time(
            spot,
            strike,
            self.expiry_time(expiry_date)?,
            r_curve,
            q_curve,
            is_call,
        )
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
            let t = self.expiry_time(expiry_date)?;
            if !spot.all_lanes_finite() || spot.val() <= 0.0 {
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
            let market = Self::market(spot, t, r_curve, q_curve, is_call)?;
            let t_t = T::from_f64(t);
            let variance = self.hybrid_variance(t)?;
            let prices = match variance {
                HybridVariance::Gaussian(total) => {
                    let price = gaussian_at_variance(self.heston, total, market);
                    strikes.iter().copied().map(price).collect()
                }
                HybridVariance::Fourier(hyb) => CosHestonEngine::default()
                    .expansion(market, &self.heston, (-hyb * 0.5, hyb, T::zero()))
                    .strip(
                        strikes,
                        |u| variance.transform(&self.heston, u, t_t, T::zero()),
                        crate::cos::CosStripTermLimit::STANDARD,
                    ),
            };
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
            let t = self.expiry_time(expiry_date)?;
            if t <= 0.0 {
                return Err(ModelsError::InvalidInput(
                    "implied_vol_dated requires strictly positive expiry time",
                ));
            }
            let price = self.try_price_at_time(spot, strike, t, r_curve, q_curve, is_call)?;
            let market = Self::market(spot, t, r_curve, q_curve, is_call)?;
            let (asset, cash, gap) = market.prepaid(strike);
            ql_vol::implied_black_with_difference(asset, cash, gap, T::from_f64(t), price, is_call)
                .map_err(|_| ModelsError::CalibrationFailed("Black IV inversion failed"))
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
        if tau.val() < 0.0 || crate::cos::passive_zero(tau) {
            return T::zero();
        }
        match self {
            Self::MeanReverting {
                lambda0,
                kappa_lambda,
                theta_lambda,
            } => {
                tau * crate::heston::mean_reverting_average(
                    *lambda0,
                    *theta_lambda,
                    *kappa_lambda * tau,
                )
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

enum BatesMethod {
    Fourier(usize),
    Cos(CosHestonEngine),
}

struct BatesJumps<T: Real, F> {
    variance: T,
    drift: T,
    fourth: T,
    log_cf: F,
    normal: Option<BatesParams<T>>,
}

impl BatesMethod {
    // All extended Bates models differ only in the integrated jump law.
    #[allow(clippy::too_many_arguments)]
    fn price<T: Real, F: Fn(Complex<T>) -> Complex<T>>(
        self,
        heston: &HestonParams<T>,
        spot: T,
        strike: T,
        rate: T,
        div: T,
        expiry: T,
        is_call: bool,
        jumps: impl FnOnce() -> Option<BatesJumps<T, F>>,
    ) -> Result<T, ModelsError> {
        if [spot, strike, rate, div, expiry]
            .iter()
            .any(|x| !x.all_lanes_finite())
            || spot.val() <= 0.
            || strike.val() <= 0.
            || expiry.val() < 0.
        {
            return Err(ModelsError::InvalidInput("invalid Bates option inputs"));
        }
        // The two checked methods share the same admissible market. In
        // particular a zero call at the edge cannot mask an infinite leg.
        if expiry.val() > 0.
            && [(spot, div), (strike, rate)]
                .iter()
                .any(|&(level, yield_)| {
                    !(level.val() * (-yield_.val() * expiry.val()).exp()).is_finite()
                })
        {
            return Err(ModelsError::InvalidInput("non-finite prepaid Bates cash"));
        }
        if expiry.val() > 0.
            && let Self::Cos(engine) = self
            && (!(1..=65_536).contains(&engine.n_terms)
                || !engine.l_trunc.is_finite()
                || engine.l_trunc <= 0.)
        {
            return Err(ModelsError::InvalidInput("invalid Bates COS grid"));
        }
        let price = if expiry.val() == 0. {
            let gap = if is_call {
                spot - strike
            } else {
                strike - spot
            };
            gap.max_val(T::zero())
        } else if let Some(jumps) = jumps() {
            if !jumps.variance.all_lanes_finite() || !jumps.drift.all_lanes_finite() {
                return Err(ModelsError::InvalidInput("non-finite Bates jump cumulants"));
            }
            if let Some(p) = &jumps.normal
                && let Some(price) =
                    crate::cos::bates_analytic_payoff(p, spot, rate, div, expiry, is_call)
            {
                price(strike)
            } else {
                match self {
                    Self::Fourier(order) => {
                        let rule = checked_heston_rule(order.max(32))?;
                        let variance = heston.average_variance(expiry) * expiry + jumps.variance;
                        lewis_price(
                            CosMarket::new(spot, rate, div, expiry, is_call),
                            strike,
                            variance,
                            &rule,
                            |z| {
                                heston.char_func_unit_spot(z, T::zero(), T::zero(), expiry)
                                    * (jumps.log_cf)(z).exp()
                            },
                        )
                    }
                    Self::Cos(engine) => {
                        let market = crate::cos::CosMarket::new(spot, rate, div, expiry, is_call);
                        engine
                            .jump_expansion(
                                market,
                                heston,
                                (jumps.drift, jumps.variance, jumps.fourth),
                                jumps.normal.is_none(),
                            )
                            .single(
                                strike,
                                |u| {
                                    heston.char_func_unit_spot(u, T::zero(), T::zero(), expiry)
                                        * (jumps.log_cf)(u).exp()
                                },
                                None,
                            )
                    }
                }
            }
        } else {
            match self {
                Self::Cos(engine) => engine.price(heston, spot, strike, rate, div, expiry, is_call),
                Self::Fourier(order) => crate::AnalyticHestonEngine::new(order)
                    .try_price(heston, spot, strike, rate, div, expiry, is_call)?,
            }
        };
        price
            .all_lanes_finite()
            .then_some(price)
            .ok_or(ModelsError::InvalidInput(
                "non-finite Bates price or sensitivity",
            ))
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
        if [self.lambda, self.p_up, self.eta_up, self.eta_down]
            .iter()
            .any(|x| !x.all_lanes_finite())
            || !self.heston.is_valid()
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

    // E[exp(g J)] − 1 − g E[exp(J) − 1] has roots at g = 0 and 1.
    // Apply the count before dividing twice by a large tail parameter.
    fn kou_jump_ln_cf(&self, z: Complex<T>, count: T) -> Complex<T> {
        let g = Complex::i() * z;
        let up = ql_math::scaled_math::mul_ratio(count, self.p_up, self.eta_up - 1.);
        let down = ql_math::scaled_math::mul_ratio(count, T::one() - self.p_up, self.eta_down + 1.);
        let term = g / (Complex::from_real(self.eta_up) - g) * up
            + g / (Complex::from_real(self.eta_down) + g) * down;
        term * (g - T::one())
    }

    fn jumps(&self, intensity: T) -> Option<BatesJumps<T, impl Fn(Complex<T>) -> Complex<T> + '_>> {
        if crate::cos::passive_zero(intensity) {
            return None;
        }
        let up = ql_math::scaled_math::mul_ratio(intensity, self.p_up, self.eta_up);
        let down = ql_math::scaled_math::mul_ratio(intensity, T::one() - self.p_up, self.eta_down);
        let (up2, down2) = (up / self.eta_up, down / self.eta_down);
        let var = (up2 + down2) * 2.;
        let fourth =
            (up2 / self.eta_up / self.eta_up + down2 / self.eta_down / self.eta_down) * 24.;
        let drift = -up / (self.eta_up - 1.) - down / (self.eta_down + 1.);
        Some(BatesJumps {
            variance: var,
            drift,
            fourth,
            log_cf: move |z| self.kou_jump_ln_cf(z, intensity),
            normal: None,
        })
    }

    pub fn char_func_unit_spot(&self, u: Complex<T>, rate: T, div: T, tau: T) -> Complex<T> {
        let int_lam = self.lambda * tau;
        self.heston.char_func_unit_spot(u, rate, div, tau) * self.kou_jump_ln_cf(u, int_lam).exp()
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
            BatesMethod::Fourier(quadrature_order).price(
                &self.heston,
                spot,
                strike,
                rate,
                div,
                expiry,
                is_call,
                || self.jumps(self.lambda * expiry),
            )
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

    /// The term count sets the initial frequency resolution. A wider Kou
    /// fourth-cumulant window increases it proportionally up to 65,536.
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
            BatesMethod::Cos(engine).price(
                &self.heston,
                spot,
                strike,
                rate,
                div,
                expiry,
                is_call,
                || self.jumps(self.lambda * expiry),
            )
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
            if expiry_date < reference_date {
                return Err(ModelsError::InvalidInput(
                    "expiry_date precedes reference_date",
                ));
            }
            let t = curve_time(&day_counter, reference_date, expiry_date);
            if !t.is_finite() || t < 0. {
                return Err(ModelsError::InvalidInput("invalid Bates expiry time"));
            }
            if t == 0.0 {
                return self.try_price_fourier(
                    spot,
                    strike,
                    T::zero(),
                    T::zero(),
                    T::zero(),
                    128,
                    is_call,
                );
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
        if [self.mu_j, self.sigma_j]
            .iter()
            .any(|x| !x.all_lanes_finite())
            || !self.heston.is_valid()
            || self.sigma_j.val() < 0.0
        {
            return Err(ModelsError::InvalidInput(
                "invalid parameters in BatesDetJumpModel",
            ));
        }
        self.intensity.validate()
    }

    fn jumps(&self, expiry: T) -> Option<BatesJumps<T, impl Fn(Complex<T>) -> Complex<T> + '_>> {
        use crate::cos::passive_zero;
        let intensity = self.intensity.integrated_intensity(expiry);
        if passive_zero(intensity) || (passive_zero(self.mu_j) && passive_zero(self.sigma_j)) {
            return None;
        }
        let [drift, var, _, fourth] =
            crate::heston::merton_jump_cumulants(self.mu_j, self.sigma_j, intensity);
        Some(BatesJumps {
            variance: var,
            drift,
            fourth,
            normal: Some(BatesParams {
                heston: self.heston,
                lambda: intensity / expiry,
                mu_j: self.mu_j,
                sigma_j: self.sigma_j,
            }),
            log_cf: move |z| {
                crate::heston::merton_jump_ln_cf(self.mu_j, self.sigma_j, intensity, z)
            },
        })
    }

    pub fn char_func_unit_spot(&self, u: Complex<T>, rate: T, div: T, tau: T) -> Complex<T> {
        let int_lam = self.intensity.integrated_intensity(tau);
        self.heston.char_func_unit_spot(u, rate, div, tau)
            * crate::heston::merton_jump_ln_cf(self.mu_j, self.sigma_j, int_lam, u).exp()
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
            BatesMethod::Fourier(quadrature_order).price(
                &self.heston,
                spot,
                strike,
                rate,
                div,
                expiry,
                is_call,
                || self.jumps(expiry),
            )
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
            BatesMethod::Cos(engine).price(
                &self.heston,
                spot,
                strike,
                rate,
                div,
                expiry,
                is_call,
                || self.jumps(expiry),
            )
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
            * self.base.kou_jump_ln_cf(u, int_lam).exp()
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
            BatesMethod::Fourier(quadrature_order).price(
                &self.base.heston,
                spot,
                strike,
                rate,
                div,
                expiry,
                is_call,
                || self.base.jumps(self.intensity.integrated_intensity(expiry)),
            )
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
            BatesMethod::Cos(engine).price(
                &self.base.heston,
                spot,
                strike,
                rate,
                div,
                expiry,
                is_call,
                || self.base.jumps(self.intensity.integrated_intensity(expiry)),
            )
        })
    }
}
