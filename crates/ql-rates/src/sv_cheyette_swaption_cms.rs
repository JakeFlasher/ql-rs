//! Displaced-skew Stochastic-Volatility Cheyette (`SV-Cheyette` / `Cheyette-Heston`)
//! swaption smile, calibration, Bermudan HV-ADI PDE, CMS / CMS-spread, and
//! Andersen-QE Monte Carlo / LSMC engines (Andersen & Piterbarg 2010, Vol. II Ch. 13–14).
//!
//! State dynamics under the risk-neutral measure `Q` with initial state `(x_0, y_0, V_0) = (0, 0, v0)`:
//! - `dx_t = (y_t - kappa * x_t) dt + sqrt(V_t) * sigma_r(t) * (1 + b_r(t) * x_t) dW_t^x`
//! - `dy_t = (V_t * sigma_r(t)^2 * (1 + b_r(t) * x_t)^2 - 2 * kappa * y_t) dt`
//! - `dV_t = theta_v * (1 - V_t) dt + epsilon_v * sqrt(V_t) dW_t^V`, `Corr(dW^x, dW^V) = rho_xv`
//!
//! Exact affine zero-coupon bond reconstruction:
//! - `P(t, T; x_t, y_t) = (P(0, T) / P(0, t)) * exp(-G(t, T) * x_t - 0.5 * G(t, T)^2 * y_t)`
//!
//! where `G(t, T) = (1 - exp(-kappa * (T - t))) / kappa`.

use crate::capfloor::RatesError;
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::quadrature::gauss_legendre;
use ql_math::{levenberg_marquardt, solve_tridiagonal};
use ql_vol::bachelier_price;

mod qe_mc;
pub use qe_mc::*;

type Jet1<T> = crate::jet::Jet1<T, false>;

// ---------------------------------------------------------------------------
// Internal complex & smooth special-function helpers over generic `T: Real`
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct Cplx<T: Real> {
    pub(crate) re: T,
    pub(crate) im: T,
}

impl<T: Real> Cplx<T> {
    #[inline]
    pub(crate) fn zero() -> Self {
        Self {
            re: T::zero(),
            im: T::zero(),
        }
    }

    #[inline]
    pub(crate) fn one() -> Self {
        Self {
            re: T::one(),
            im: T::zero(),
        }
    }

    #[inline]
    pub(crate) fn from_real(re: T) -> Self {
        Self { re, im: T::zero() }
    }

    #[inline]
    pub(crate) fn new(re: T, im: T) -> Self {
        Self { re, im }
    }

    #[inline]
    pub(crate) fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    pub(crate) fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    pub(crate) fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    pub(crate) fn scale(self, s: T) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub(crate) fn scale_f64(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub(crate) fn norm_sq(self) -> T {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub(crate) fn primal_norm_sq(self) -> f64 {
        let r = self.re.val();
        let i = self.im.val();
        r * r + i * i
    }

    #[inline]
    pub(crate) fn div(self, rhs: Self) -> Self {
        let den = rhs.norm_sq();
        Self {
            re: (self.re * rhs.re + self.im * rhs.im) / den,
            im: (self.im * rhs.re - self.re * rhs.im) / den,
        }
    }

    #[inline]
    pub(crate) fn exp(self) -> Self {
        let r = self.re.exp();
        Self {
            re: r * self.im.cos(),
            im: r * self.im.sin(),
        }
    }

    /// Evaluates `exp(self) - 1` without cancellation near `0`.
    #[inline]
    pub(crate) fn expm1(self) -> Self {
        if self.primal_norm_sq() <= 0.04 {
            let mut p = Self::one();
            for k in (2..=18).rev() {
                p = Self::one().add(self.mul(p).scale_f64(1.0 / k as f64));
            }
            self.mul(p)
        } else {
            self.exp().sub(Self::one())
        }
    }

    /// Principal square root on `C \ (-inf, 0]` (`re > 0` or `im != 0`), smooth across `im = 0`.
    #[inline]
    pub(crate) fn sqrt_cut_plane(self) -> Self {
        self.sqrt_right_half()
    }

    /// Principal square root with `Re >= 0` across `C \ {0}`, avoiding cancellation for `Re < 0`.
    #[inline]
    pub(crate) fn sqrt_right_half(self) -> Self {
        let r = self.norm_sq().sqrt();
        if self.re.val() >= 0.0 {
            let w_re = ((r + self.re) * 0.5).sqrt();
            let w_im = if w_re.val() == 0.0 && self.im.val() == 0.0 {
                T::zero()
            } else {
                self.im / (w_re * 2.0)
            };
            Self { re: w_re, im: w_im }
        } else {
            let sgn = if self.im.val() >= 0.0 { 1.0 } else { -1.0 };
            let w_im = ((r - self.re) * 0.5).sqrt() * sgn;
            let w_re = if w_im.val() == 0.0 && self.im.val() == 0.0 {
                T::zero()
            } else {
                self.im / (w_im * 2.0)
            };
            Self { re: w_re, im: w_im }
        }
    }

    /// Principal logarithm on `C \ (-inf, 0]` via half-angle `atan`.
    #[inline]
    pub(crate) fn ln_cut_plane(self) -> Self {
        let r2 = self.norm_sq();
        let r = r2.sqrt();
        let arg = (self.im / (r + self.re)).atan() * 2.0;
        Self {
            re: r2.ln() * 0.5,
            im: arg,
        }
    }
}

/// Evaluates `(1 - exp(-z)) / z` on `C` with an 18-term Maclaurin series near `z = 0`.
#[inline]
pub(crate) fn cplx_decay_ratio<T: Real>(z: Cplx<T>) -> Cplx<T> {
    if z.primal_norm_sq() <= 0.04 {
        let mut p = Cplx::one();
        for k in (2..=18).rev() {
            p = Cplx::one().sub(z.mul(p).scale_f64(1.0 / k as f64));
        }
        p
    } else {
        Cplx::one().sub(Cplx::new(-z.re, -z.im).exp()).div(z)
    }
}

/// Evaluates `ln(1 + w) / w` on `C \ (-inf, -1]` with a 16-term Maclaurin series near `w = 0`.
#[inline]
pub(crate) fn cplx_log1p_over_x<T: Real>(w: Cplx<T>) -> Cplx<T> {
    if w.primal_norm_sq() <= 1e-4 {
        let mut p = Cplx::from_real(T::from_f64(-1.0 / 16.0));
        for k in (1..16).rev() {
            let c = if k % 2 == 0 {
                -1.0 / k as f64
            } else {
                1.0 / k as f64
            };
            p = w.mul(p).add(Cplx::from_real(T::from_f64(c)));
        }
        p
    } else {
        Cplx::one().add(w).ln_cut_plane().div(w)
    }
}

/// Evaluates `ln(1 + x) / x` smoothly across `x = 0` for real AD scalars.
#[inline]
pub(crate) fn real_log1p_over_x<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.01 {
        let mut p = T::from_f64(-1.0 / 16.0);
        for k in (1..16).rev() {
            let c = if k % 2 == 0 {
                -1.0 / k as f64
            } else {
                1.0 / k as f64
            };
            p = x * p + c;
        }
        p
    } else {
        x.ln_1p() / x
    }
}

/// Smoothly evaluates the undisplaced/displaced-Black payer (`E[(S - K)_+]`) or receiver
/// (`E[(K - S)_+]`) option for `dS = sigma * (1 + alpha * (S - S0)) dW` with total normal
/// standard deviation `sig_tot` across ALL `alpha in R`, avoiding deep-OTM put-call cancellation.
pub(crate) fn displaced_black_option<T: Real>(
    s0: T,
    strike: T,
    sig_tot: T,
    alpha: T,
    is_payer: bool,
) -> T {
    let diff = s0 - strike;
    if sig_tot.val() <= 1e-15 {
        return if is_payer {
            diff.max_val(T::zero())
        } else {
            (-diff).max_val(T::zero())
        };
    }
    let dk = strike - s0;
    let kf = T::one() + alpha * dk;
    if kf.val() <= 0.0 {
        return if is_payer {
            if alpha.val() >= 0.0 {
                diff.max_val(T::zero())
            } else {
                T::zero()
            }
        } else if alpha.val() >= 0.0 {
            T::zero()
        } else {
            (-diff).max_val(T::zero())
        };
    }

    let ell = dk * real_log1p_over_x(alpha * dk);
    let d_mid = -ell / sig_tot;
    let a_sig = alpha * sig_tot;
    let d_plus = d_mid + a_sig * 0.5;
    let d_minus = d_mid - a_sig * 0.5;

    let ratio_term = if a_sig.val().abs() <= 0.05 {
        // Exact integral (Phi(d+) - Phi(d-)) / alpha = sig_tot * int_{-1/2}^{1/2} phi(d_mid + s*alpha*sig_tot) ds
        // via 8-point Gauss-Legendre on [-1/2, 1/2] (error < 1e-22 for |alpha * sig_tot| <= 0.05).
        const GL8_S: [f64; 8] = [
            -0.480_144_928_248_768_1,
            -0.398_333_238_706_813_4,
            -0.262_766_204_958_164_5,
            -0.091_717_321_247_825,
            0.091_717_321_247_825,
            0.262_766_204_958_164_5,
            0.398_333_238_706_813_4,
            0.480_144_928_248_768_1,
        ];
        const GL8_W: [f64; 8] = [
            0.050_614_268_145_188_13,
            0.111_190_517_226_687_23,
            0.156_853_322_938_943_64,
            0.181_341_891_689_181,
            0.181_341_891_689_181,
            0.156_853_322_938_943_64,
            0.111_190_517_226_687_23,
            0.050_614_268_145_188_13,
        ];
        let mut integral = T::zero();
        for (&s_node, &wt) in GL8_S.iter().zip(GL8_W.iter()) {
            let arg = d_mid + a_sig * s_node;
            integral += arg.norm_pdf() * wt;
        }
        sig_tot * integral
    } else if d_mid.val() <= 0.0 {
        (d_plus.norm_cdf() - d_minus.norm_cdf()) / alpha
    } else {
        ((-d_minus).norm_cdf() - (-d_plus).norm_cdf()) / alpha
    };

    if is_payer {
        ratio_term + diff * d_minus.norm_cdf()
    } else {
        ratio_term + (-diff) * (-d_minus).norm_cdf()
    }
}

/// Evaluates `(1 - exp(-x)) / x` via direct Horner arithmetic in `T: Real` so nested
/// jets (`Jet1<Dual2>`) retain exact higher-order derivatives across `x = 0`.
#[inline]
pub(crate) fn real_decay_ratio<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.5 {
        let mut p = T::one();
        for n in (2..=25).rev() {
            p = T::one() - x * p / n as f64;
        }
        p
    } else {
        -(-x).exp_m1() / x
    }
}

/// Evaluates `(x - 1 + exp(-x)) / x^2` via direct Horner arithmetic in `T: Real`.
#[inline]
pub(crate) fn real_decay_moment2<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.5 {
        let mut p = T::one();
        for n in (3..=26).rev() {
            p = T::one() - x * p / n as f64;
        }
        p * 0.5
    } else {
        (T::one() + (-x).exp_m1() / x) / x
    }
}

/// Evaluates `G(t, T) = (1 - exp(-kappa * (T - t))) / kappa` with smooth Taylor expansion at `kappa -> 0`.
#[inline]
fn cheyette_g<T: Real>(kappa: T, tau: f64) -> T {
    if tau <= 0.0 {
        return T::zero();
    }
    real_decay_ratio(kappa * tau) * tau
}

/// Wrapper lifting a primal `f64` yield curve into any constant AD scalar `S: Real`.
pub(crate) struct PrimalCurveRef<'a, C: YieldTermStructure<T> + ?Sized, T: Real> {
    pub(crate) curve: &'a C,
    pub(crate) _marker: std::marker::PhantomData<T>,
}

impl<S: Real, T: Real, C: YieldTermStructure<T> + ?Sized> YieldTermStructure<S>
    for PrimalCurveRef<'_, C, T>
{
    fn reference_date(&self) -> ql_time::Date {
        self.curve.reference_date()
    }
    fn discount_factor(&self, t: f64) -> S {
        S::from_f64(self.curve.discount_factor(t).val())
    }
    fn zero_rate(&self, t: f64) -> S {
        S::from_f64(self.curve.zero_rate(t).val())
    }
    fn instantaneous_forward(&self, t: f64) -> S {
        S::from_f64(self.curve.instantaneous_forward(t).val())
    }
}

/// Curve adapter lifting a `<T: Real>` yield curve into constant `Jet1<T>` discount factors
/// while keeping all outer `<T: Real>` derivative lanes live.
pub(crate) struct JetCurve<'a, T: Real, C: YieldTermStructure<T> + ?Sized> {
    pub(crate) inner: &'a C,
    pub(crate) _marker: std::marker::PhantomData<T>,
}

impl<T: Real, C: YieldTermStructure<T> + ?Sized> YieldTermStructure<Jet1<T>>
    for JetCurve<'_, T, C>
{
    fn reference_date(&self) -> ql_time::Date {
        self.inner.reference_date()
    }
    fn discount_factor(&self, t: f64) -> Jet1<T> {
        Jet1::constant(self.inner.discount_factor(t))
    }
    fn zero_rate(&self, t: f64) -> Jet1<T> {
        Jet1::constant(self.inner.zero_rate(t))
    }
    fn instantaneous_forward(&self, t: f64) -> Jet1<T> {
        Jet1::constant(self.inner.instantaneous_forward(t))
    }
}

// ---------------------------------------------------------------------------
// 1. SV-Cheyette Model Specification & Exact Affine Bond Reconstruction
// ---------------------------------------------------------------------------

/// Piecewise-constant volatility and linear skew pillar active on `(t_{k-1}, t_k]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyettePillar<T: Real = f64> {
    pub time: f64,
    pub sigma: T,
    pub skew_b: T,
}

/// Displaced-skew Stochastic-Volatility Cheyette (`SV-Cheyette` / `Cheyette-Heston`) model.
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteModel<T: Real = f64> {
    /// Short-rate mean reversion `kappa >= 0`.
    pub kappa: T,
    /// CIR variance mean-reversion speed `theta_v > 0`.
    pub theta_v: T,
    /// CIR vol-of-vol `epsilon_v >= 0` (`epsilon_v == 0` reduces to deterministic local-vol Cheyette / Hull-White).
    pub epsilon_v: T,
    /// Correlation `rho_xv in (-1, 1)` between short-rate and variance Brownian motions.
    pub rho_xv: T,
    /// Initial stochastic variance level `V_0 > 0` (typically `1.0`).
    pub v0: T,
    /// Strictly increasing piecewise-constant `(time, sigma, skew_b)` pillars.
    pub pillars: Vec<SvCheyettePillar<T>>,
}

impl<T: Real> SvCheyetteModel<T> {
    /// Constructs an `SvCheyetteModel` with default initial variance `V_0 = 1.0`.
    pub fn new(
        kappa: T,
        theta_v: T,
        epsilon_v: T,
        rho_xv: T,
        pillars: Vec<SvCheyettePillar<T>>,
    ) -> Self {
        Self {
            kappa,
            theta_v,
            epsilon_v,
            rho_xv,
            v0: T::one(),
            pillars,
        }
    }

    /// Constructs a single-pillar constant-parameter `SvCheyetteModel` with `V_0 = 1.0`.
    pub fn new_constant(
        kappa: T,
        sigma: T,
        skew_b: T,
        theta_v: T,
        epsilon_v: T,
        rho_xv: T,
        horizon: f64,
    ) -> Self {
        Self::new(
            kappa,
            theta_v,
            epsilon_v,
            rho_xv,
            vec![SvCheyettePillar {
                time: horizon.max(1.0),
                sigma,
                skew_b,
            }],
        )
    }

    /// Overrides the initial stochastic variance `V_0 > 0`.
    pub fn with_initial_variance(mut self, v0: T) -> Self {
        self.v0 = v0;
        self
    }

    /// Validates parameter finiteness, positivity, correlation bounds, and strictly increasing pillars.
    pub fn validate(&self) -> Result<(), RatesError> {
        if ![
            self.kappa,
            self.theta_v,
            self.epsilon_v,
            self.rho_xv,
            self.v0,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(RatesError::InvalidInput(
                "non-finite scalar parameter in SvCheyetteModel".into(),
            ));
        }
        if self.kappa.val() < 0.0 {
            return Err(RatesError::InvalidInput(
                "SvCheyetteModel requires kappa >= 0".into(),
            ));
        }
        if self.theta_v.val() <= 0.0 {
            return Err(RatesError::InvalidInput(
                "SvCheyetteModel requires theta_v > 0".into(),
            ));
        }
        if self.epsilon_v.val() < 0.0 {
            return Err(RatesError::InvalidInput(
                "SvCheyetteModel requires epsilon_v >= 0".into(),
            ));
        }
        if self.rho_xv.val() <= -1.0 || self.rho_xv.val() >= 1.0 {
            return Err(RatesError::InvalidInput(
                "SvCheyetteModel requires rho_xv in (-1, 1)".into(),
            ));
        }
        if self.v0.val() <= 0.0 {
            return Err(RatesError::InvalidInput(
                "SvCheyetteModel requires initial variance v0 > 0".into(),
            ));
        }
        if self.pillars.is_empty()
            || self.pillars.iter().any(|p| {
                !p.time.is_finite()
                    || p.time <= 0.0
                    || !p.sigma.all_lanes_finite()
                    || p.sigma.val() <= 0.0
                    || !p.skew_b.all_lanes_finite()
            })
            || self.pillars.windows(2).any(|w| w[1].time <= w[0].time)
        {
            return Err(RatesError::InvalidInput(
                "SvCheyetteModel pillars must be non-empty, strictly increasing in time, with sigma > 0 and finite skew_b".into(),
            ));
        }
        Ok(())
    }

    /// Evaluates `G(t, T) = (1 - exp(-kappa * (T - t))) / kappa` smoothly at `kappa -> 0`.
    #[inline]
    pub fn g_factor(&self, t: f64, maturity: f64) -> T {
        cheyette_g(self.kappa, (maturity - t).max(0.0))
    }

    /// Evaluates piecewise-constant `(sigma_r(t), b_r(t))` on `(t_{k-1}, t_k]`, extrapolating flat beyond the last pillar.
    pub fn sigma_and_skew_at(&self, t: f64) -> (T, T) {
        for p in &self.pillars {
            if t <= p.time {
                return (p.sigma, p.skew_b);
            }
        }
        let last = self.pillars.last().expect("validated non-empty pillars");
        (last.sigma, last.skew_b)
    }

    /// Exact deterministic expected auxiliary variance under `Q`:
    /// `y_bar(t) = int_0^t exp(-2*kappa*(t-s)) * sigma_r(s)^2 * (1 + (V_0 - 1) * exp(-theta_v * s)) ds`.
    pub fn deterministic_y_bar(&self, t: f64) -> T {
        if t <= 0.0 {
            return T::zero();
        }
        let dv0 = self.v0 - T::one();
        let diff_rate = self.kappa * 2.0 - self.theta_v;
        let mut y = T::zero();
        let mut prev_t = 0.0;
        let mut add_seg = |ta: f64, tb: f64, sigma: T| {
            let dt = tb - ta;
            if dt <= 0.0 {
                return;
            }
            let sig2 = sigma * sigma;
            let decay = (-self.kappa * (2.0 * dt)).exp();
            let base_seg = sig2 * cheyette_g(self.kappa * 2.0, dt);
            let trans_seg =
                sig2 * dv0 * (-self.theta_v * tb).exp() * (real_decay_ratio(diff_rate * dt) * dt);
            y = y * decay + base_seg + trans_seg;
        };
        for p in &self.pillars {
            if prev_t >= t {
                break;
            }
            let seg_end = t.min(p.time);
            add_seg(prev_t, seg_end, p.sigma);
            prev_t = seg_end;
        }
        if prev_t < t {
            let last_sig = self.pillars.last().expect("validated non-empty").sigma;
            add_seg(prev_t, t, last_sig);
        }
        y
    }

    /// Exact affine zero-coupon bond reconstruction
    /// `P(t, T; x, y) = (P(0, T) / P(0, t)) * exp(-G(t, T) * x - 0.5 * G(t, T)^2 * y)`.
    pub fn zero_coupon_bond<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        t: f64,
        maturity: f64,
        x: T,
        y: T,
    ) -> Result<T, RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !t.is_finite()
                || !maturity.is_finite()
                || t < 0.0
                || maturity < t - 1e-12
                || !x.all_lanes_finite()
                || !y.all_lanes_finite()
            {
                return Err(RatesError::InvalidInput(
                    "invalid arguments to SvCheyetteModel::zero_coupon_bond".into(),
                ));
            }
            if (maturity - t).abs() <= 1e-14 {
                return Ok(T::one());
            }
            let p_t = curve.discount_factor(t);
            let p_u = curve.discount_factor(maturity);
            if !p_t.all_lanes_finite()
                || !p_u.all_lanes_finite()
                || p_t.val() <= 0.0
                || p_u.val() <= 0.0
            {
                return Err(RatesError::InvalidInput(
                    "non-positive discount factor in SvCheyetteModel::zero_coupon_bond".into(),
                ));
            }
            let g = self.g_factor(t, maturity);
            Ok((p_u / p_t) * (-g * x - g * g * y * 0.5).exp())
        })
    }

    /// Evaluates the time-`t` forward swap rate `S(t, x, y)` and time-`t` annuity `A(t, x, y)`
    /// for a swap with schedule `swap_times` (`swap_times[0] >= t`).
    pub fn swap_rate_and_annuity<C: YieldTermStructure<T>>(
        &self,
        curve: &C,
        t: f64,
        swap_times: &[f64],
        x: T,
        y: T,
    ) -> Result<(T, T), RatesError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            validate_swap_schedule(t, swap_times)?;
            if !x.all_lanes_finite() || !y.all_lanes_finite() {
                return Err(RatesError::InvalidInput(
                    "non-finite state (x, y) in swap_rate_and_annuity".into(),
                ));
            }
            let p0 = self.zero_coupon_bond(curve, t, swap_times[0], x, y)?;
            let mut ann = T::zero();
            let mut p_last = p0;
            for w in swap_times.windows(2) {
                let tau = w[1] - w[0];
                let pj = self.zero_coupon_bond(curve, t, w[1], x, y)?;
                ann += pj * tau;
                p_last = pj;
            }
            if !ann.all_lanes_finite() || ann.val() <= 1e-15 {
                return Err(RatesError::InvalidInput(
                    "non-positive swap annuity in swap_rate_and_annuity".into(),
                ));
            }
            Ok(((p0 - p_last) / ann, ann))
        })
    }
}

fn validate_swap_schedule(min_time: f64, swap_times: &[f64]) -> Result<(), RatesError> {
    if !min_time.is_finite()
        || min_time < 0.0
        || swap_times.len() < 2
        || swap_times.iter().any(|t| !t.is_finite())
        || swap_times.windows(2).any(|w| w[1] <= w[0])
        || swap_times[0] < min_time - 1e-12
    {
        return Err(RatesError::InvalidInput(
            "swap_times must be finite, strictly increasing, with at least 2 dates and swap_times[0] >= expiry".into(),
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Piterbarg Markovian Projection + Complex Riccati Lewis Swaption Engine
// ---------------------------------------------------------------------------

/// Piecewise-constant projected displaced-Heston segment over `(t_start, t_end]`.
#[derive(Copy, Clone, Debug)]
struct ProjectedSegment<T: Real> {
    dt: f64,
    sigma_s: T,
    tilde_theta_v: T,
}

/// Piterbarg Markovian projection parameters mapping a European swaption under
/// `SvCheyetteModel` onto an effective time-dependent displaced-Heston swap-rate SDE
/// `dS_t = sqrt(V_t) * sigma_S(t) * (1 + alpha_eff * (S_t - S_0)) dW_t^A`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyetteSwapProjection<T: Real = f64> {
    pub forward_swap_rate: T,
    pub annuity: T,
    /// First swap-rate loading `q(T_0) = dS/dx|_{x=0,y=0}` at swap start `T_0`.
    pub swap_rate_slope_q0: T,
    /// Second swap-rate convexity `q_2(T_0) = d^2 S/dx^2|_{x=0,y=0}` at swap start `T_0`.
    pub swap_rate_convexity_q2: T,
    /// Pure bond-convexity linear skew `q_2(T_0) / q(T_0)^2`.
    pub bond_convexity_skew: T,
    /// Piterbarg variance-averaged effective linear swap-rate skew `alpha_bar`.
    pub effective_skew_alpha: T,
    /// Equivalent displaced-Heston beta `beta_bar = alpha_bar * S_0`.
    pub effective_beta: T,
    /// Equivalent ATM normal volatility `sqrt(total_normal_variance / T_e)`.
    pub effective_normal_vol: T,
    /// Equivalent ATM lognormal volatility `effective_normal_vol / S_0` (0 when `S_0 <= 0`).
    pub effective_lognormal_vol: T,
    /// Integrated annuity-measure swap-rate normal variance `w_tot = int_0^{T_e} E^A[V_t] sigma_S(t)^2 dt`.
    pub total_normal_variance: T,
}

struct BuiltProjection<T: Real> {
    projection: SvCheyetteSwapProjection<T>,
    segments: Vec<ProjectedSegment<T>>,
}

/// Builds the Piterbarg Markovian projection and piecewise-constant Riccati segments over `[0, expiry]`.
fn build_swap_projection<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    expiry: f64,
    swap_times: &[f64],
) -> Result<BuiltProjection<T>, RatesError> {
    model.validate()?;
    if !expiry.is_finite() || expiry <= 0.0 {
        return Err(RatesError::InvalidInput(
            "swaption expiry must be finite and strictly positive".into(),
        ));
    }
    validate_swap_schedule(expiry, swap_times)?;

    let t0 = swap_times[0];
    let p_t0 = curve.discount_factor(t0);
    if !p_t0.all_lanes_finite() || p_t0.val() <= 0.0 {
        return Err(RatesError::InvalidInput(
            "non-positive discount factor at swap start".into(),
        ));
    }

    let m = swap_times.len() - 1;
    let mut ann = T::zero();
    let mut p_dates = Vec::with_capacity(m);
    let mut taus = Vec::with_capacity(m);
    let mut delta_g = Vec::with_capacity(m);
    for j in 0..m {
        let tau = swap_times[j + 1] - swap_times[j];
        let pj = curve.discount_factor(swap_times[j + 1]);
        if !pj.all_lanes_finite() || pj.val() <= 0.0 {
            return Err(RatesError::InvalidInput(
                "non-positive discount factor on swap schedule".into(),
            ));
        }
        ann += pj * tau;
        p_dates.push(pj);
        taus.push(tau);
        delta_g.push(model.g_factor(t0, swap_times[j + 1]));
    }
    if !ann.all_lanes_finite() || ann.val() <= 1e-15 {
        return Err(RatesError::InvalidInput(
            "non-positive initial swap annuity".into(),
        ));
    }

    let p_tm = p_dates[m - 1];
    let s0 = (p_t0 - p_tm) / ann;

    let mut d1_bar = T::zero();
    let mut d2_bar = T::zero();
    for j in 0..m {
        let wj = (p_dates[j] * taus[j]) / ann;
        let dg = delta_g[j];
        d1_bar += wj * dg;
        d2_bar += wj * dg * dg;
    }

    let dm = delta_g[m - 1];
    // Exact derivatives of S(T_0, x, 0) at x = 0:
    //   q(T_0)   = (G(T_0, T_m) * P(0, T_m)) / A_0 + S_0 * sum_j w_j G(T_0, T_j)
    //   q_2(T_0) = -(G(T_0, T_m)^2 * P(0, T_m)) / A_0 - S_0 * sum_j w_j G(T_0, T_j)^2 + 2 q(T_0) d1_bar
    // For any t <= T_0, q(t) = exp(-kappa*(T_0 - t)) * q(T_0) and q_2(t)/q(t)^2 = q_2(T_0)/q(T_0)^2.
    let q0 = (dm * p_tm) / ann + s0 * d1_bar;
    if !q0.all_lanes_finite() || q0.val() <= 1e-14 {
        return Err(RatesError::InvalidInput(
            "degenerate non-positive swap-rate slope q(T_0)".into(),
        ));
    }
    let q2 = -(dm * dm * p_tm) / ann - s0 * d2_bar + q0 * d1_bar * 2.0;
    let gamma_bond = q2 / (q0 * q0);

    // Build piecewise-constant time partition of [0, expiry] respecting all model pillars
    // and sub-stepping any long interval to <= 0.25 yr so exp(-kappa*(T_0 - t)) and G_bar(t)
    // are accurately resolved.
    let mut knots = Vec::with_capacity(model.pillars.len() + 2);
    knots.push(0.0);
    for p in &model.pillars {
        if p.time > 1e-12 && p.time < expiry - 1e-12 {
            knots.push(p.time);
        }
    }
    knots.push(expiry);

    const MAX_DT: f64 = 0.25;
    let mut segments = Vec::new();
    let mut v_mean = model.v0;
    let mut c_var = T::zero();
    let mut w_cum = T::zero();
    let mut i_cov = T::zero();
    let mut skew_num = T::zero();
    let mut skew_den = T::zero();

    for seg in knots.windows(2) {
        let seg_start = seg[0];
        let seg_end = seg[1];
        let span = seg_end - seg_start;
        if span <= 1e-14 {
            continue;
        }
        let n_sub = ((span / MAX_DT) - 1e-11).ceil().max(1.0) as usize;
        let dt = span / n_sub as f64;
        let (sig_r, b_r) = model.sigma_and_skew_at(0.5 * (seg_start + seg_end));

        for sub in 0..n_sub {
            let ta = seg_start + sub as f64 * dt;
            let tb = seg_start + (sub + 1) as f64 * dt;
            let tm = 0.5 * (ta + tb);

            // Exact RMS swap-rate volatility on [ta, tb]:
            //   int_{ta}^{tb} sigma_r^2 * q(T_0)^2 * exp(-2*kappa*(T_0 - s)) ds
            //   = sigma_r^2 * q(T_0)^2 * exp(-2*kappa*(T_0 - tb)) * dt * decay_ratio(2*kappa*dt).
            let decay_end = (-model.kappa * (t0 - tb)).exp();
            let rms_factor = real_decay_ratio(model.kappa * (2.0 * dt)).sqrt();
            let sigma_s = sig_r * q0 * decay_end * rms_factor;

            // Midpoint annuity-measure drift shift on CIR variance V_t:
            //   tilde_theta_v(t) = theta_v + rho_xv * epsilon_v * G_bar_1(t) * sigma_r(t).
            let decay_mid = (-model.kappa * (t0 - tm)).exp();
            let g_bar_mid = model.g_factor(tm, t0) + decay_mid * d1_bar;
            let tilde_theta = model.theta_v + model.rho_xv * model.epsilon_v * g_bar_mid * sig_r;

            // Exact linear ODE propagation and interval average for E^A[V_t] and Var^A(V_t) across [ta, tb].
            let th_dt = tilde_theta * dt;
            let exp_th = (-th_dt).exp();
            let v_next = v_mean * exp_th + model.theta_v * cheyette_g(tilde_theta, dt);
            let v_avg =
                v_mean * real_decay_ratio(th_dt) + model.theta_v * dt * real_decay_moment2(th_dt);

            let exp_2th = exp_th * exp_th;
            let c_next = c_var * exp_2th
                + model.epsilon_v * model.epsilon_v * v_avg * cheyette_g(tilde_theta * 2.0, dt);
            let c_mid = (c_var + c_next) * 0.5;

            let sig_s_sq_dt = sigma_s * sigma_s * dt;
            let dw_seg = v_avg * sig_s_sq_dt;
            let w_mid = w_cum + dw_seg * 0.5;

            // Covariance-weighted Piterbarg skew projection (Andersen & Piterbarg Vol. II Prop. 14.3.2).
            let i_cov_next = i_cov * exp_th + c_mid * sig_s_sq_dt;
            let i_cov_mid = (i_cov + i_cov_next) * 0.5;
            let q_mid = q0 * decay_mid;
            let alpha_mid = b_r / q_mid + gamma_bond;
            let weight_k = sig_s_sq_dt * (v_avg * w_mid + i_cov_mid);

            skew_num += alpha_mid * weight_k;
            skew_den += weight_k;
            w_cum += dw_seg;
            v_mean = v_next;
            c_var = c_next;
            i_cov = i_cov_next;

            segments.push(ProjectedSegment {
                dt,
                sigma_s,
                tilde_theta_v: tilde_theta,
            });
        }
    }

    if !w_cum.all_lanes_finite() || w_cum.val() <= 0.0 || !skew_den.all_lanes_finite() {
        return Err(RatesError::InvalidInput(
            "degenerate projected swap-rate variance in SV-Cheyette projection".into(),
        ));
    }
    let effective_skew_alpha = if skew_den.val().abs() > 1e-30 {
        skew_num / skew_den
    } else {
        gamma_bond
    };
    let effective_normal_vol = (w_cum / expiry).sqrt();
    let effective_beta = effective_skew_alpha * s0;
    let effective_lognormal_vol = if s0.val() > 1e-10 {
        effective_normal_vol / s0
    } else {
        T::zero()
    };

    Ok(BuiltProjection {
        projection: SvCheyetteSwapProjection {
            forward_swap_rate: s0,
            annuity: ann,
            swap_rate_slope_q0: q0,
            swap_rate_convexity_q2: q2,
            bond_convexity_skew: gamma_bond,
            effective_skew_alpha,
            effective_beta,
            effective_normal_vol,
            effective_lognormal_vol,
            total_normal_variance: w_cum,
        },
        segments,
    })
}

/// Evaluates the exact piecewise-analytic complex Heston Riccati exponent
/// `E(u; eta) = C(0) + D(0) * V_0` along either the mid-strip Lewis contour (`eta = None`,
/// i.e. `w = 0.5 * alpha + i * u`) or a shifted deep-wing contour (`eta = Some(eta_shift)`).
fn eval_piecewise_riccati_exponent<T: Real>(
    model: &SvCheyetteModel<T>,
    segments: &[ProjectedSegment<T>],
    alpha: T,
    eta_opt: Option<f64>,
    u: f64,
) -> Result<Cplx<T>, RatesError> {
    let eps = model.epsilon_v;
    let eps2 = eps * eps;
    let rho_eps = model.rho_xv * eps;
    let (eta_re, w_prod, mid_strip) = if let Some(eta) = eta_opt {
        let e_t = T::from_f64(eta);
        let u_t = T::from_f64(u);
        (
            e_t,
            Cplx::new(e_t, u_t).mul(Cplx::new(e_t - alpha, u_t)),
            false,
        )
    } else {
        (
            alpha * 0.5,
            Cplx::from_real(-(alpha * alpha * 0.25 + u * u)),
            true,
        )
    };

    let mut c_acc = Cplx::<T>::zero();
    let mut d_cur = Cplx::<T>::zero();

    for seg in segments.iter().rev() {
        let dt = seg.dt;
        let sig = seg.sigma_s;
        let rho_eps_sig = rho_eps * sig;
        let beta = Cplx::new(seg.tilde_theta_v - rho_eps_sig * eta_re, -rho_eps_sig * u);
        let gamma = w_prod.scale(sig * sig * 0.5);
        let (d_next, int_d) =
            step_sv_cheyette_riccati_segment(d_cur, beta, gamma, eps2, dt, mid_strip)
                .map_err(|msg| RatesError::InvalidInput(msg.into()))?;
        c_acc = c_acc.add(int_d.scale(model.theta_v));
        d_cur = d_next;
    }

    Ok(c_acc.add(d_cur.scale(model.v0)))
}

/// Exact branch-cut-free Riccati step over length `dt` for
/// $D'(\tau) = \gamma - \beta D + \frac{1}{2}\varepsilon_v^2 D^2$, returning
/// $(D(\Delta t), \int_0^{\Delta t} D(\tau)\,d\tau)$ smoothly across both
/// $\varepsilon_v \to 0^+$ and $\mathrm{disc} = \beta^2 - 2\varepsilon_v^2\gamma \to 0$.
pub(crate) fn step_sv_cheyette_riccati_segment<T: Real>(
    d_cur: Cplx<T>,
    beta: Cplx<T>,
    gamma: Cplx<T>,
    eps2: T,
    dt: f64,
    mid_strip: bool,
) -> Result<(Cplx<T>, Cplx<T>), &'static str> {
    if dt <= 0.0 {
        return Ok((d_cur, Cplx::zero()));
    }
    let c = eps2 * 0.5;
    let c_val = c.val();
    let disc = beta.mul(beta).sub(gamma.scale(eps2 * 2.0));
    let d_norm = disc.primal_norm_sq().sqrt().sqrt();
    let b_norm = beta.primal_norm_sq().sqrt();
    let c_d_norm = c_val * d_cur.primal_norm_sq().sqrt();
    let rate = d_norm.max(b_norm).max(c_d_norm);

    // Tier 1: Analytic 18-term ODE Taylor series when `rate * dt <= 0.16`
    // (sqrt-free and 1/eps^2-free; exact across disc = 0, beta = 0, and eps_v = 0).
    if rate * dt <= 0.16 {
        let mut coeffs = [Cplx::zero(); 18];
        coeffs[0] = d_cur;
        let mut sum_d = d_cur;
        let mut sum_int = d_cur.scale_f64(dt);
        let mut h_pow = dt;
        for n in 0..17 {
            let mut sq = Cplx::zero();
            for j in 0..=n {
                sq = sq.add(coeffs[j].mul(coeffs[n - j]));
            }
            let rhs = if n == 0 {
                gamma.sub(beta.mul(coeffs[0])).add(sq.scale(c))
            } else {
                sq.scale(c).sub(beta.mul(coeffs[n]))
            };
            let cn1 = rhs.scale_f64(1.0 / ((n + 1) as f64));
            coeffs[n + 1] = cn1;
            sum_d = sum_d.add(cn1.scale_f64(h_pow));
            h_pow *= dt;
            sum_int = sum_int.add(cn1.scale_f64(h_pow / ((n + 2) as f64)));
        }
        return Ok((sum_d, sum_int));
    }

    // Tier 2: Analytic 8-term even cosh/sinhc series in z = disc * dt^2 / 4 when
    // `d_norm * dt <= 0.08` (avoids conical sqrt(0) singularity in Dual/Dual2/TapeVar).
    if d_norm * dt <= 0.08 {
        const COSH_COEFFS: [f64; 8] = [
            1.0,
            1.0 / 2.0,
            1.0 / 24.0,
            1.0 / 720.0,
            1.0 / 40_320.0,
            1.0 / 3_628_800.0,
            1.0 / 479_001_600.0,
            1.0 / 87_178_291_200.0,
        ];
        const SINHC_COEFFS: [f64; 8] = [
            1.0,
            1.0 / 6.0,
            1.0 / 120.0,
            1.0 / 5_040.0,
            1.0 / 362_880.0,
            1.0 / 39_916_800.0,
            1.0 / 6_227_020_800.0,
            1.0 / 1_307_674_368_000.0,
        ];
        if c_val <= 1e-24 {
            return Err("degenerate Riccati step with vanishing epsilon_v");
        }
        let z = disc.scale_f64(0.25 * dt * dt);
        let mut c0 = Cplx::zero();
        for &ck in COSH_COEFFS.iter().rev() {
            c0 = c0.mul(z);
            c0.re += T::from_f64(ck);
        }
        let mut sh0 = Cplx::zero();
        for &sk in SINHC_COEFFS.iter().rev() {
            sh0 = sh0.mul(z);
            sh0.re += T::from_f64(sk);
        }
        let s = sh0.scale_f64(dt);
        let half_b_s = beta.scale_f64(0.5).mul(s);
        let p_even = c0.sub(half_b_s).mul(d_cur).add(gamma.mul(s));
        let q_even = c0.add(half_b_s).sub(s.mul(d_cur).scale(c));
        let q_abs = q_even.primal_norm_sq().sqrt();
        if !q_abs.is_finite() || (q_abs + q_even.re.val()) <= 1e-14 {
            return Err("singular Riccati denominator in SV-Cheyette characteristic function");
        }
        let d_next = p_even.div(q_even);
        let int_d = beta
            .scale_f64(0.5 * dt)
            .sub(q_even.ln_cut_plane())
            .scale(T::one() / c);
        return Ok((d_next, int_d));
    }

    // Tier 3: Standard AMS branch (d_norm * dt > 0.08 => disc bounded away from 0).
    let d_root = disc.sqrt_right_half();
    let d_dt = d_root.scale_f64(dt);
    let exp_neg_d = Cplx::new(-d_dt.re, -d_dt.im).exp();
    let s_d = cplx_decay_ratio(d_dt).scale_f64(dt);

    // Compute fixed point r_- = (beta - d) / eps^2 = 2 * gamma / (beta + d)
    // without cancellation in either half-plane and smoothly as eps -> 0.
    let beta_plus_d = beta.add(d_root);
    let beta_minus_d = beta.sub(d_root);
    let use_plus =
        beta_plus_d.primal_norm_sq() >= beta_minus_d.primal_norm_sq() || eps2.val() <= 1e-16;
    let r_minus = if use_plus {
        gamma.scale_f64(2.0).div(beta_plus_d)
    } else {
        beta_minus_d.scale(T::one() / eps2)
    };

    let eta_r = r_minus.sub(d_cur).scale_f64(0.5);
    let w = eta_r.mul(s_d).scale(eps2);
    let denom = Cplx::one().add(w);
    if denom.primal_norm_sq() <= if mid_strip { 1e-28 } else { 1e-24 } {
        return Err("singular Riccati denominator in SV-Cheyette characteristic function");
    }

    let c_tilde = gamma.sub(r_minus.mul(d_cur).scale(c));
    let num_d = d_cur.mul(exp_neg_d).add(c_tilde.mul(s_d));
    let d_next = num_d.div(denom);

    let log_term = eta_r.mul(s_d).scale_f64(2.0).mul(cplx_log1p_over_x(w));
    let int_d = r_minus.scale_f64(dt).sub(log_term);
    Ok((d_next, int_d))
}

/// Builds prefix-nested geometric panels `[0, u0], [u0, 2*u0], ...` up to `u_max` with a
/// detached power-of-2 quantized phase step limit `max_du` capped at 512 total sub-panels.
fn build_phase_aware_u_panels(u0: f64, u_max: f64, max_ell_abs: f64) -> (Vec<(f64, f64)>, f64) {
    let max_ell_q = if max_ell_abs > 1e-12 {
        2.0_f64.powi(max_ell_abs.log2().ceil() as i32)
    } else {
        0.0
    };
    let mut max_du = if max_ell_q > 0.0 {
        (6.0 * std::f64::consts::PI) / max_ell_q
    } else {
        f64::INFINITY
    };
    let mut panels: Vec<(f64, f64)> = Vec::with_capacity(20);
    panels.push((0.0, u0));
    let mut u_lo = u0;
    while u_lo < u_max - 1e-12 * u0 {
        let u_hi = (u_lo * 2.0).min(u_max);
        panels.push((u_lo, u_hi));
        u_lo = u_hi;
    }
    const MAX_SUB_PANELS: usize = 512;
    let total_sub: usize = panels
        .iter()
        .map(|&(a, b)| {
            if max_du.is_finite() {
                ((b - a) / max_du).ceil().max(1.0) as usize
            } else {
                1
            }
        })
        .sum();
    if total_sub > MAX_SUB_PANELS {
        let budget = MAX_SUB_PANELS.saturating_sub(panels.len()).max(1) as f64;
        max_du = (u_max / budget).max(max_du);
    }
    (panels, max_du)
}

/// Exact real-axis Riccati moment-existence test at `u = 0` for a shifted contour `eta`.
/// Returns `Some(E_SV(0; eta))` iff the Riccati trajectory stays strictly bounded away from
/// explosion poles across every piecewise segment (handling both `disc >= 0` and `disc < 0`).
fn eval_real_shifted_exponent(
    model: &SvCheyetteModel<f64>,
    segments: &[ProjectedSegment<f64>],
    alpha: f64,
    eta: f64,
) -> Option<f64> {
    let eps2 = model.epsilon_v * model.epsilon_v;
    let rho_eps = model.rho_xv * model.epsilon_v;
    let mut c_acc = 0.0;
    let mut d_cur = 0.0;

    for seg in segments.iter().rev() {
        let dt = seg.dt;
        let sig = seg.sigma_s;
        let beta = seg.tilde_theta_v - rho_eps * sig * eta;
        let gamma = 0.5 * sig * sig * eta * (eta - alpha);
        let disc = beta * beta - 2.0 * eps2 * gamma;
        if disc >= 0.0 {
            let d = disc.sqrt();
            let s_d = real_decay_ratio(d * dt) * dt;
            let r_m = if beta >= 0.0 || eps2 <= 1e-16 {
                let bp = beta + d;
                if bp.abs() <= 1e-24 {
                    if eps2 <= 1e-16 {
                        c_acc += model.theta_v * (d_cur * dt + 0.5 * gamma * dt * dt);
                        d_cur += gamma * dt;
                        continue;
                    }
                    0.0
                } else {
                    2.0 * gamma / bp
                }
            } else {
                (beta - d) / eps2
            };
            let eta_r = 0.5 * (r_m - d_cur);
            let w = eta_r * s_d * eps2;
            let denom = 1.0 + w;
            if !denom.is_finite() || denom <= 0.15 {
                return None;
            }
            let c_tilde = gamma - 0.5 * eps2 * r_m * d_cur;
            let d_next = (d_cur * (-d * dt).exp() + c_tilde * s_d) / denom;
            let log_term = 2.0 * eta_r * s_d * real_log1p_over_x(w);
            c_acc += model.theta_v * (r_m * dt - log_term);
            d_cur = d_next;
        } else {
            let delta = (-disc).sqrt();
            let th0 = ((eps2 * d_cur - beta) / delta).atan();
            let th1 = th0 + 0.5 * delta * dt;
            if !th1.is_finite() || th1 >= std::f64::consts::FRAC_PI_2 - 0.20 {
                return None;
            }
            let d_next = (beta + delta * th1.tan()) / eps2;
            let ratio_cos = th1.cos() / th0.cos();
            if !ratio_cos.is_finite() || ratio_cos <= 0.0 {
                return None;
            }
            c_acc += model.theta_v * ((beta / eps2) * dt - (2.0 / eps2) * ratio_cos.ln());
            d_cur = d_next;
        }
        if !c_acc.is_finite() || !d_cur.is_finite() {
            return None;
        }
    }
    let e0 = c_acc + d_cur * model.v0;
    e0.is_finite().then_some(e0)
}

/// Selects a detached quantized shifted contour `eta` (and its primal `u = 0` exponent `e0`)
/// minimizing the deep-OTM saddlepoint bound along a coarse `2^{1/2}` ladder so nodes and
/// contour shifts stay locally constant under AD and FD bumps.
fn choose_shifted_contour_eta(
    primal_model: &SvCheyetteModel<f64>,
    primal_segments: &[ProjectedSegment<f64>],
    alpha_p: f64,
    sig_tot_p: f64,
    ell_max_abs: f64,
    is_right_wing: bool,
) -> Option<(f64, f64)> {
    let sign = if is_right_wing { 1.0 } else { -1.0 };
    let base = if is_right_wing {
        alpha_p.max(0.0)
    } else {
        alpha_p.min(0.0)
    };
    let step0 = 2.0_f64.powi((0.5 / sig_tot_p.max(1e-10)).log2().floor() as i32);

    // Find a valid starting offset on the ladder (halving if step0 already exceeds the pole).
    let mut offset = step0;
    let mut best: Option<(f64, f64, f64)> = None;
    for _ in 0..20 {
        let eta = base + sign * offset;
        if let Some(e0) = eval_real_shifted_exponent(primal_model, primal_segments, alpha_p, eta) {
            let obj = e0 - offset * ell_max_abs - (eta * (eta - alpha_p)).abs().max(1e-30).ln();
            best = Some((eta, e0, obj));
            break;
        }
        offset *= 0.5;
    }
    let (_, _, _) = best?;

    // Advance along a coarse 2^{1/2} geometric ladder until past the saddlepoint minimum or pole.
    let step_factor = std::f64::consts::SQRT_2;
    let mut cur_off = offset * step_factor;
    for _ in 0..48 {
        let eta = base + sign * cur_off;
        if !eta.is_finite() {
            break;
        }
        let Some(e0) = eval_real_shifted_exponent(primal_model, primal_segments, alpha_p, eta)
        else {
            break;
        };
        let obj = e0 - cur_off * ell_max_abs - (eta * (eta - alpha_p)).abs().max(1e-30).ln();
        if obj < best.unwrap().2 {
            best = Some((eta, e0, obj));
        } else {
            break;
        }
        cur_off *= step_factor;
    }
    best.map(|(eta, e0, _)| (eta, e0))
}

/// Computes the Piterbarg Markovian projection diagnostics for a European swaption without pricing.
pub fn project_sv_cheyette_swaption<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    expiry: f64,
    swap_times: &[f64],
) -> Result<SvCheyetteSwapProjection<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        let built = build_swap_projection(model, curve, expiry, swap_times)?;
        Ok(built.projection)
    })
}

/// European swaption specification for the SV-Cheyette Riccati-Lewis engine.
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteEuropeanSwaptionSpec<T: Real = f64> {
    pub notional: T,
    pub expiry: f64,
    pub swap_times: Vec<f64>,
    pub strike: T,
    pub is_payer: bool,
}

/// Valuation report from [`price_sv_cheyette_european_swaption`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyetteEuropeanSwaptionReport<T: Real = f64> {
    pub price: T,
    pub displaced_black_price: T,
    pub projection: SvCheyetteSwapProjection<T>,
}

/// Prices a strike strip of European swaptions sharing `(expiry, swap_times)` under
/// [`SvCheyetteModel`] via Piterbarg Markovian projection and strike-shared complex
/// Riccati-Lewis quadrature generically over `T: Real` (`f64`, `Dual`, `Dual2`, `TapeVar`).
#[allow(clippy::too_many_arguments)]
pub fn price_sv_cheyette_european_swaption_strip<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    notional: T,
    expiry: f64,
    swap_times: &[f64],
    strikes: &[T],
    is_payer: bool,
) -> Result<(SvCheyetteSwapProjection<T>, Vec<T>), RatesError> {
    TapeScope::rollback_on_err(|| {
        if !notional.all_lanes_finite() || notional.val() <= 0.0 {
            return Err(RatesError::InvalidInput(
                "swaption notional must be finite and strictly positive".into(),
            ));
        }
        if strikes.is_empty() || strikes.iter().any(|k| !k.all_lanes_finite()) {
            return Err(RatesError::InvalidInput(
                "strikes must be non-empty and finite".into(),
            ));
        }
        let built = build_swap_projection(model, curve, expiry, swap_times)?;
        let proj = built.projection;
        let s0 = proj.forward_swap_rate;
        let ann = proj.annuity;
        let alpha = proj.effective_skew_alpha;
        let w_tot = proj.total_normal_variance;
        let sig_tot = w_tot.sqrt();

        // Compute displaced-Black control variate options and per-strike log-moneyness ell(K).
        let mut base_options = Vec::with_capacity(strikes.len());
        let mut ell_k = Vec::with_capacity(strikes.len());
        let mut sqrt_kf = Vec::with_capacity(strikes.len());
        let mut active_mask = Vec::with_capacity(strikes.len());

        for &strike in strikes {
            let dk = strike - s0;
            let kf = T::one() + alpha * dk;
            let opt_cv = displaced_black_option(s0, strike, sig_tot, alpha, is_payer);
            base_options.push(opt_cv);
            if kf.val() > 1e-14 && sig_tot.val() > 1e-14 {
                ell_k.push(dk * real_log1p_over_x(alpha * dk));
                sqrt_kf.push(kf.sqrt());
                active_mask.push(true);
            } else {
                ell_k.push(T::zero());
                sqrt_kf.push(T::zero());
                active_mask.push(false);
            }
        }

        let mut sv_adjustments = vec![T::zero(); strikes.len()];
        let mut shifted_units: Vec<Option<T>> = vec![None; strikes.len()];
        let mut in_blend = vec![false; strikes.len()];
        let any_active = active_mask.iter().any(|&a| a);

        // When epsilon_v == 0 and has no derivative lanes, Phi_SV == Phi_disp_BS identically,
        // so the Lewis correction integral is strictly zero and displaced_black_option is exact.
        let need_integral = any_active
            && (model.epsilon_v.val() > 0.0 || model.epsilon_v.has_nonzero_derivative_lanes());

        if need_integral {
            // Detached power-of-2 frequency scale u0 keeps quadrature nodes locally constant
            // under both AD and finite-difference perturbations.
            let u0_raw = (1.5 / sig_tot.val().max(1e-10)).clamp(0.5, 1e8);
            let u0 = 2.0_f64.powi(u0_raw.log2().round() as i32);

            let primal_model = SvCheyetteModel {
                kappa: model.kappa.val(),
                theta_v: model.theta_v.val(),
                epsilon_v: model.epsilon_v.val(),
                rho_xv: model.rho_xv.val(),
                v0: model.v0.val(),
                pillars: Vec::new(),
            };
            let primal_segments: Vec<ProjectedSegment<f64>> = built
                .segments
                .iter()
                .map(|s| ProjectedSegment {
                    dt: s.dt,
                    sigma_s: s.sigma_s.val(),
                    tilde_theta_v: s.tilde_theta_v.val(),
                })
                .collect();
            let alpha_p = alpha.val();
            let w_tot_p = w_tot.val();
            let sig_tot_p = sig_tot.val();
            let u_cap = u0 * 65_536.0;
            let gl32 = gauss_legendre(32);
            let gl_x = gl32.nodes();
            let gl_w = gl32.weights();
            let inv_pi = std::f64::consts::FRAC_1_PI;

            // Partition active strikes across three moneyness regions:
            // - |ell| / sig_tot <= 1.75: pure mid-strip Lewis contour,
            // - 1.75 < |ell| / sig_tot < 2.25: C^2 quintic smootherstep blend of both contours,
            // - |ell| / sig_tot >= 2.25: pure per-strike bucketed shifted saddlepoint contour.
            let mut mid_indices: Vec<usize> = Vec::with_capacity(strikes.len());
            let mut wing_right: Vec<usize> = Vec::new();
            let mut wing_left: Vec<usize> = Vec::new();
            for idx in 0..strikes.len() {
                if !active_mask[idx] {
                    continue;
                }
                let lv = ell_k[idx].val();
                let ratio_p = lv.abs() / sig_tot_p;
                if ratio_p <= 1.75 {
                    mid_indices.push(idx);
                } else {
                    if ratio_p < 2.25 {
                        mid_indices.push(idx);
                        in_blend[idx] = true;
                    }
                    if lv > 0.0 {
                        wing_right.push(idx);
                    } else {
                        wing_left.push(idx);
                    }
                }
            }

            // Bucket wing strikes by their individual quantized saddlepoint shift `eta_shift`
            // so strikes sharing a ladder level share one Riccati quadrature pass while separated
            // strikes use their own contour without cross-strike exponential cancellation.
            for (wing_candidates, is_right_wing) in [(&wing_right, true), (&wing_left, false)] {
                if wing_candidates.is_empty() {
                    continue;
                }
                let base_eta = if is_right_wing {
                    alpha_p.max(0.0)
                } else {
                    alpha_p.min(0.0)
                };
                let mut buckets: std::collections::BTreeMap<(u64, i32), (f64, f64, Vec<usize>)> =
                    std::collections::BTreeMap::new();
                for &idx in wing_candidates {
                    let ell_abs = ell_k[idx].val().abs();
                    if let Some((eta_shift, e0_p)) = choose_shifted_contour_eta(
                        &primal_model,
                        &primal_segments,
                        alpha_p,
                        sig_tot_p,
                        ell_abs,
                        is_right_wing,
                    ) {
                        let ell_q_exp = if ell_abs > 1e-12 {
                            ell_abs.log2().ceil() as i32
                        } else {
                            i32::MIN
                        };
                        buckets
                            .entry((eta_shift.to_bits(), ell_q_exp))
                            .or_insert_with(|| (eta_shift, e0_p, Vec::new()))
                            .2
                            .push(idx);
                    } else if !in_blend[idx] {
                        mid_indices.push(idx);
                    }
                }

                for (eta_shift, e0_p, wing_indices) in buckets.into_values() {
                    let max_ell_w = wing_indices
                        .iter()
                        .map(|&idx| ell_k[idx].val().abs())
                        .fold(0.0_f64, f64::max);
                    let offset = (eta_shift - base_eta).abs();
                    let u0_floor = u0 / 65_536.0;
                    let mut u0_w =
                        u0.min(2.0_f64.powi((2.0 * offset).max(u0_floor).log2().round() as i32));
                    while u0_w > u0_floor {
                        let e_sv_p = eval_piecewise_riccati_exponent(
                            &primal_model,
                            &primal_segments,
                            alpha_p,
                            Some(eta_shift),
                            u0_w,
                        )?;
                        if e_sv_p.re - e0_p >= -4.0 {
                            break;
                        }
                        u0_w *= 0.5;
                    }

                    let mut u_max_w = u0_w * 4.0;
                    while u_max_w < u_cap {
                        let e_sv_p = eval_piecewise_riccati_exponent(
                            &primal_model,
                            &primal_segments,
                            alpha_p,
                            Some(eta_shift),
                            u_max_w,
                        )?;
                        if e_sv_p.re - e0_p < -48.0 {
                            break;
                        }
                        u_max_w *= 2.0;
                    }
                    u_max_w = u_max_w.min(u_cap);
                    let (w_panels, max_du_w) = build_phase_aware_u_panels(u0_w, u_max_w, max_ell_w);

                    let mut wing_acc = vec![T::zero(); wing_indices.len()];
                    let eta_t = T::from_f64(eta_shift);
                    let eta_ma_t = eta_t - alpha;
                    for &(panel_lo, panel_hi) in &w_panels {
                        let span = panel_hi - panel_lo;
                        let n_sub = if max_du_w.is_finite() {
                            (span / max_du_w).ceil().max(1.0) as usize
                        } else {
                            1
                        };
                        let sub_du = span / n_sub as f64;
                        let half_span = 0.5 * sub_du;
                        for sub in 0..n_sub {
                            let mid = panel_lo + (sub as f64 + 0.5) * sub_du;
                            for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
                                let u = mid + half_span * xi;
                                let quad_w = wi * half_span * inv_pi;
                                let e_sv = eval_piecewise_riccati_exponent(
                                    model,
                                    &built.segments,
                                    alpha,
                                    Some(eta_shift),
                                    u,
                                )?;
                                if e_sv.re.val() - e0_p < -700.0 {
                                    continue;
                                }
                                let e_norm = Cplx::new(e_sv.re - e0_p, e_sv.im).exp();
                                let u_t = T::from_f64(u);
                                let denom_w = Cplx::new(eta_t, u_t).mul(Cplx::new(eta_ma_t, u_t));
                                let coeff = e_norm.div(denom_w).scale_f64(quad_w);
                                for (loc, &idx) in wing_indices.iter().enumerate() {
                                    let phase = -ell_k[idx] * u;
                                    wing_acc[loc] +=
                                        phase.cos() * coeff.re - phase.sin() * coeff.im;
                                }
                            }
                        }
                    }
                    for (loc, &idx) in wing_indices.iter().enumerate() {
                        let prefactor = ((alpha - eta_shift) * ell_k[idx] + e0_p).exp();
                        let otm_unit = (prefactor * wing_acc[loc]).max_val(T::zero());
                        let unit = if is_payer == is_right_wing {
                            otm_unit
                        } else if is_payer {
                            (s0 - strikes[idx]) + otm_unit
                        } else {
                            (strikes[idx] - s0) + otm_unit
                        };
                        shifted_units[idx] = Some(unit);
                    }
                }
            }

            if !mid_indices.is_empty() {
                // Probe u_max on a detached power-of-2 ladder in f64 until both the Gaussian control
                // variate and linear-decay Heston SV exponent are below -48 (< 1.5e-21).
                let mut u_max = u0 * 4.0;
                while u_max < u_cap {
                    let e_bs_p = -0.5 * w_tot_p * (0.25 * alpha_p * alpha_p + u_max * u_max);
                    let e_sv_p = eval_piecewise_riccati_exponent(
                        &primal_model,
                        &primal_segments,
                        alpha_p,
                        None,
                        u_max,
                    )?;
                    if e_bs_p < -48.0 && e_sv_p.re < -48.0 {
                        break;
                    }
                    u_max *= 2.0;
                }
                u_max = u_max.min(u_cap);

                let max_ell_raw = mid_indices
                    .iter()
                    .map(|&idx| ell_k[idx].val().abs())
                    .fold(0.0_f64, f64::max);
                let (base_panels, max_du) = build_phase_aware_u_panels(u0, u_max, max_ell_raw);
                let quarter_alpha_sq = alpha * alpha * 0.25;

                for &(panel_lo, panel_hi) in &base_panels {
                    let span = panel_hi - panel_lo;
                    let n_sub = if max_du.is_finite() {
                        (span / max_du).ceil().max(1.0) as usize
                    } else {
                        1
                    };
                    let sub_du = span / n_sub as f64;
                    let half_span = 0.5 * sub_du;
                    for sub in 0..n_sub {
                        let mid = panel_lo + (sub as f64 + 0.5) * sub_du;
                        for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
                            let u = mid + half_span * xi;
                            let quad_w = wi * half_span * inv_pi;

                            let u2_plus_qa2 = quarter_alpha_sq + u * u;
                            let e_bs = -(w_tot * u2_plus_qa2) * 0.5;
                            let e_sv = eval_piecewise_riccati_exponent(
                                model,
                                &built.segments,
                                alpha,
                                None,
                                u,
                            )?;
                            let diff_exp = Cplx::new(e_sv.re - e_bs, e_sv.im);
                            // Guard deep-tail underflow while keeping smooth finite AD lanes.
                            let phi_diff = if e_bs.val() < -700.0 && e_sv.re.val() < -700.0 {
                                continue;
                            } else if e_bs.val() < -750.0 {
                                e_sv.exp()
                            } else if e_bs.val() < -500.0 {
                                e_sv.exp().sub(Cplx::from_real(e_bs.exp()))
                            } else {
                                diff_exp.expm1().scale(e_bs.exp())
                            };
                            let coeff = phi_diff.scale(T::from_f64(quad_w) / u2_plus_qa2);

                            for &idx in &mid_indices {
                                let phase = -ell_k[idx] * u;
                                // Re[ (cos(phase) + i*sin(phase)) * (coeff.re + i*coeff.im) ]
                                let re_part = phase.cos() * coeff.re - phase.sin() * coeff.im;
                                sv_adjustments[idx] += re_part;
                            }
                        }
                    }
                }
                for &idx in &mid_indices {
                    sv_adjustments[idx] *= sqrt_kf[idx];
                }
            }
        }

        let mut prices = Vec::with_capacity(strikes.len());
        for (idx, &strike) in strikes.iter().enumerate() {
            let intrinsic = if is_payer {
                (s0 - strike).max_val(T::zero())
            } else {
                (strike - s0).max_val(T::zero())
            };
            let mid_unit = base_options[idx] - sv_adjustments[idx];
            let unit = match shifted_units[idx] {
                Some(u_sh) if in_blend[idx] => {
                    let ell_abs = if ell_k[idx].val() >= 0.0 {
                        ell_k[idx]
                    } else {
                        -ell_k[idx]
                    };
                    let s = (ell_abs / sig_tot - T::from_f64(1.75)) * T::from_f64(2.0);
                    let s2 = s * s;
                    let w = s2
                        * s
                        * (T::from_f64(10.0) - T::from_f64(15.0) * s + T::from_f64(6.0) * s2);
                    ((T::one() - w) * mid_unit + w * u_sh).max_val(intrinsic)
                }
                Some(u_sh) => u_sh.max_val(intrinsic),
                None => mid_unit.max_val(intrinsic),
            };
            let pv = notional * ann * unit;
            if !pv.all_lanes_finite() {
                return Err(RatesError::InvalidInput(
                    "non-finite SV-Cheyette European swaption price".into(),
                ));
            }
            prices.push(pv);
        }

        Ok((proj, prices))
    })
}

/// Prices a single European payer/receiver swaption under [`SvCheyetteModel`] via
/// Piterbarg Markovian projection and piecewise-analytic complex Heston Riccati-Lewis quadrature.
pub fn price_sv_cheyette_european_swaption<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    spec: &SvCheyetteEuropeanSwaptionSpec<T>,
) -> Result<SvCheyetteEuropeanSwaptionReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        let (proj, prices) = price_sv_cheyette_european_swaption_strip(
            model,
            curve,
            spec.notional,
            spec.expiry,
            &spec.swap_times,
            &[spec.strike],
            spec.is_payer,
        )?;
        let base_unit = displaced_black_option(
            proj.forward_swap_rate,
            spec.strike,
            proj.total_normal_variance.sqrt(),
            proj.effective_skew_alpha,
            spec.is_payer,
        );
        Ok(SvCheyetteEuropeanSwaptionReport {
            price: prices[0],
            displaced_black_price: spec.notional * proj.annuity * base_unit,
            projection: proj,
        })
    })
}

// ---------------------------------------------------------------------------
// 3. Sequential / Joint Swaption Smile Calibration with SVD-Guarded 1-/2-Pass IFT
// ---------------------------------------------------------------------------

/// Market European swaption smile calibration quote.
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteSmileQuote<T: Real = f64> {
    pub notional: T,
    pub expiry: f64,
    pub swap_times: Vec<f64>,
    pub strike: T,
    pub market_price: T,
    pub weight: f64,
    pub is_payer: bool,
}

impl<T: Real> SvCheyetteSmileQuote<T> {
    /// Builds a market price quote from an annual Bachelier normal volatility on `curve`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bachelier_vol<C: YieldTermStructure<T>>(
        curve: &C,
        notional: T,
        expiry: f64,
        swap_times: Vec<f64>,
        strike: T,
        normal_vol: T,
        weight: f64,
        is_payer: bool,
    ) -> Result<Self, RatesError> {
        TapeScope::rollback_on_err(|| {
            if !notional.all_lanes_finite()
                || notional.val() <= 0.0
                || !expiry.is_finite()
                || expiry <= 0.0
                || !strike.all_lanes_finite()
                || !normal_vol.all_lanes_finite()
                || normal_vol.val() < 0.0
                || !weight.is_finite()
                || weight <= 0.0
            {
                return Err(RatesError::InvalidInput(
                    "invalid inputs in SvCheyetteSmileQuote::from_bachelier_vol".into(),
                ));
            }
            validate_swap_schedule(expiry, &swap_times)?;
            let mut ann = T::zero();
            for w in swap_times.windows(2) {
                ann += curve.discount_factor(w[1]) * (w[1] - w[0]);
            }
            let s0 = (curve.discount_factor(swap_times[0])
                - curve.discount_factor(*swap_times.last().unwrap()))
                / ann;
            let market_price = notional
                * ann
                * bachelier_price(
                    s0,
                    strike,
                    normal_vol,
                    T::from_f64(expiry),
                    T::one(),
                    is_payer,
                );
            Ok(Self {
                notional,
                expiry,
                swap_times,
                strike,
                market_price,
                weight,
                is_payer,
            })
        })
    }
}

/// Calibration strategy for [`calibrate_sv_cheyette_swaption_smile`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SvCheyetteCalibrationMode {
    /// Joint safeguarded Levenberg-Marquardt over all active parameters simultaneously.
    Joint,
    /// Sequential per-expiry bootstrap of `(sigma_k, b_k)` followed by global joint LM polish.
    SequentialThenJoint,
}

/// Configuration for [`calibrate_sv_cheyette_swaption_smile`].
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteCalibrationConfig<T: Real = f64> {
    pub kappa: T,
    pub theta_v: T,
    pub pillar_times: Vec<f64>,
    pub initial_sigmas: Vec<f64>,
    pub initial_skews: Vec<f64>,
    pub initial_epsilon_v: f64,
    pub initial_rho_xv: f64,
    pub calibrate_skews: bool,
    pub calibrate_epsilon_v: bool,
    pub calibrate_rho_xv: bool,
    pub mode: SvCheyetteCalibrationMode,
    pub tol: f64,
    pub max_iter: usize,
}

impl<T: Real> SvCheyetteCalibrationConfig<T> {
    /// Creates a standard configuration calibrating piecewise `(sigma_k, b_k)` and global `(epsilon_v, rho_xv)`.
    pub fn new(kappa: T, theta_v: T, pillar_times: Vec<f64>) -> Self {
        let n = pillar_times.len();
        Self {
            kappa,
            theta_v,
            pillar_times,
            initial_sigmas: vec![0.01; n],
            initial_skews: vec![0.0; n],
            initial_epsilon_v: 0.40,
            initial_rho_xv: -0.25,
            calibrate_skews: true,
            calibrate_epsilon_v: true,
            calibrate_rho_xv: true,
            mode: SvCheyetteCalibrationMode::SequentialThenJoint,
            tol: 1e-11,
            max_iter: 120,
        }
    }
}

/// Calibrated [`SvCheyetteModel`] lifted into generic `T: Real` via SVD-guarded 1-/2-pass IFT,
/// together with residual diagnostics and [`IftSystemSensitivity`].
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteCalibrationResult<T: Real = f64> {
    pub model: SvCheyetteModel<T>,
    pub rmse: f64,
    pub max_abs_error: f64,
    pub residuals: Vec<T>,
    pub sensitivity: IftSystemSensitivity,
    pub condition_number: f64,
}

/// Parameter layout mapping packed optimization vector `theta` <-> `SvCheyetteModel`.
struct CalibLayout {
    n_pillars: usize,
    calibrate_skews: bool,
    calibrate_epsilon_v: bool,
    calibrate_rho_xv: bool,
}

impl CalibLayout {
    fn dim(&self) -> usize {
        self.n_pillars
            + usize::from(self.calibrate_skews) * self.n_pillars
            + usize::from(self.calibrate_epsilon_v)
            + usize::from(self.calibrate_rho_xv)
    }

    fn skew_offset(&self) -> usize {
        self.n_pillars
    }

    fn eps_index(&self) -> Option<usize> {
        self.calibrate_epsilon_v
            .then_some(self.n_pillars + usize::from(self.calibrate_skews) * self.n_pillars)
    }

    fn rho_index(&self) -> Option<usize> {
        self.calibrate_rho_xv.then_some(
            self.n_pillars
                + usize::from(self.calibrate_skews) * self.n_pillars
                + usize::from(self.calibrate_epsilon_v),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build_model<S: Real>(
        &self,
        kappa: S,
        theta_v: S,
        pillar_times: &[f64],
        fixed_skews: &[f64],
        fixed_eps: f64,
        fixed_rho: f64,
        theta: &[S],
    ) -> SvCheyetteModel<S> {
        let mut pillars = Vec::with_capacity(self.n_pillars);
        for k in 0..self.n_pillars {
            let sigma = theta[k];
            let skew_b = if self.calibrate_skews {
                theta[self.skew_offset() + k]
            } else {
                S::from_f64(fixed_skews[k])
            };
            pillars.push(SvCheyettePillar {
                time: pillar_times[k],
                sigma,
                skew_b,
            });
        }
        let epsilon_v = self
            .eps_index()
            .map(|idx| theta[idx])
            .unwrap_or_else(|| S::from_f64(fixed_eps));
        let rho_xv = self
            .rho_index()
            .map(|idx| theta[idx])
            .unwrap_or_else(|| S::from_f64(fixed_rho));
        SvCheyetteModel::new(kappa, theta_v, epsilon_v, rho_xv, pillars)
    }
}

/// Groups quotes sharing identical `(expiry, swap_times, is_payer)` to evaluate each expiry smile strip
/// in a single Riccati-Lewis pass.
struct QuoteGroup {
    expiry: f64,
    swap_times: Vec<f64>,
    is_payer: bool,
    indices: Vec<usize>,
}

fn group_quotes<T: Real>(quotes: &[SvCheyetteSmileQuote<T>]) -> Vec<QuoteGroup> {
    let mut groups: Vec<QuoteGroup> = Vec::new();
    for (idx, q) in quotes.iter().enumerate() {
        if let Some(g) = groups.iter_mut().find(|g| {
            g.is_payer == q.is_payer
                && (g.expiry - q.expiry).abs() <= 1e-13
                && g.swap_times.len() == q.swap_times.len()
                && g.swap_times
                    .iter()
                    .zip(&q.swap_times)
                    .all(|(a, b)| (a - b).abs() <= 1e-13)
        }) {
            g.indices.push(idx);
        } else {
            groups.push(QuoteGroup {
                expiry: q.expiry,
                swap_times: q.swap_times.clone(),
                is_payer: q.is_payer,
                indices: vec![idx],
            });
        }
    }
    groups
}

fn eval_grouped_model_prices<S: Real, C: YieldTermStructure<S>>(
    model: &SvCheyetteModel<S>,
    curve: &C,
    groups: &[QuoteGroup],
    notionals: &[S],
    strikes: &[S],
) -> Result<Vec<S>, RatesError> {
    let mut out = vec![S::zero(); strikes.len()];
    for g in groups {
        let g_strikes: Vec<S> = g.indices.iter().map(|&i| strikes[i]).collect();
        let (_, unit_prices) = price_sv_cheyette_european_swaption_strip(
            model,
            curve,
            S::one(),
            g.expiry,
            &g.swap_times,
            &g_strikes,
            g.is_payer,
        )?;
        for (&quote_idx, unit_p) in g.indices.iter().zip(unit_prices) {
            out[quote_idx] = notionals[quote_idx] * unit_p;
        }
    }
    Ok(out)
}

/// Equilibrated SVD-guarded matrix inverse returning `(A^{-1}, cond_number)` using
/// diagonal scaling (`A = D_r * A_tilde * D_c`) so multi-scale parameter Jacobians
/// (e.g., `sigma ~ 1e-2` alongside `skew_b ~ 1e1`) maintain O(1) column/row norms.
pub(crate) fn svd_guarded_inverse(mat: &DMatrix<f64>) -> Result<(DMatrix<f64>, f64), RatesError> {
    let n = mat.nrows();
    if n == 0 || mat.ncols() != n || mat.iter().any(|v| !v.is_finite()) {
        return Err(RatesError::InvalidInput(
            "invalid or non-finite IFT Jacobian matrix".into(),
        ));
    }
    let mut row_scale = vec![1.0; n];
    let mut col_scale = vec![1.0; n];
    let mut scaled = mat.clone();

    let is_sym = (0..n).all(|i| {
        (i + 1..n).all(|j| {
            (mat[(i, j)] - mat[(j, i)]).abs()
                <= 1e-10 * (mat[(i, j)].abs() + mat[(j, i)].abs() + 1e-30)
        })
    });
    if is_sym {
        let max_entry = mat.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if !max_entry.is_finite() || max_entry <= 1e-30 {
            return Err(RatesError::InvalidInput(
                "singular or ill-conditioned SV-Cheyette calibration optimality Jacobian".into(),
            ));
        }
        for i in 0..n {
            let rn = mat.row(i).norm();
            if !rn.is_finite() || rn <= 1e-24 * max_entry {
                return Err(RatesError::InvalidInput(
                    "singular or ill-conditioned SV-Cheyette calibration optimality Jacobian"
                        .into(),
                ));
            }
            let d = mat[(i, i)].abs().sqrt();
            let s = if d > 1e-30 && d.is_finite() {
                d
            } else {
                rn.sqrt().max(1e-30)
            };
            row_scale[i] = s;
            col_scale[i] = s;
        }
        for i in 0..n {
            for j in 0..n {
                scaled[(i, j)] = mat[(i, j)] / (row_scale[i] * col_scale[j]);
            }
        }
    } else {
        // Ruiz row/column equilibration: 4 passes normalize every row and column norm to 1.
        for _ in 0..4 {
            for i in 0..n {
                let rn = scaled.row(i).norm();
                if rn > 1e-30 && rn.is_finite() {
                    row_scale[i] *= rn;
                    for j in 0..n {
                        scaled[(i, j)] /= rn;
                    }
                }
            }
            for j in 0..n {
                let cn = scaled.column(j).norm();
                if cn > 1e-30 && cn.is_finite() {
                    col_scale[j] *= cn;
                    for i in 0..n {
                        scaled[(i, j)] /= cn;
                    }
                }
            }
        }
    }

    let svd = scaled.svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    if !s_max.is_finite() || s_max <= 1e-18 {
        return Err(RatesError::InvalidInput(
            "singular SV-Cheyette calibration optimality Jacobian".into(),
        ));
    }
    let s_min = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let tol = 1e-12 * s_max;
    if !s_min.is_finite() || s_min <= tol {
        return Err(RatesError::InvalidInput(
            "singular or ill-conditioned SV-Cheyette calibration optimality Jacobian".into(),
        ));
    }
    let cond = s_max / s_min;
    let inv_scaled = svd.pseudo_inverse(tol).map_err(|_| {
        RatesError::InvalidInput("SVD pseudo-inverse failed in SV-Cheyette IFT".into())
    })?;
    let mut inv = DMatrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            inv[(i, j)] = inv_scaled[(i, j)] / (col_scale[i] * row_scale[j]);
        }
    }
    if inv.iter().any(|v| !v.is_finite()) {
        return Err(RatesError::InvalidInput(
            "non-finite SVD inverse in SV-Cheyette IFT".into(),
        ));
    }
    Ok((inv, cond))
}

/// Calibrates an [`SvCheyetteModel`] (`sigma_r(t_k)`, `b_r(t_k)`, `epsilon_v`, `rho_xv`) to
/// European swaption smile quotes using safeguarded Levenberg-Marquardt (optionally warm-started
/// by sequential per-expiry bootstrapping), and lifts exact 1st- and 2nd-order `<T: Real>`
/// sensitivities (`f64`, `Dual`, `Dual2`, `TapeVar`) through the converged optimality Jacobian
/// via SVD-guarded 1-/2-pass IFT wrapped in [`TapeScope::rollback_on_err`].
pub fn calibrate_sv_cheyette_swaption_smile<T: Real, C: YieldTermStructure<T>>(
    curve: &C,
    quotes: &[SvCheyetteSmileQuote<T>],
    cfg: &SvCheyetteCalibrationConfig<T>,
) -> Result<SvCheyetteCalibrationResult<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        // 1. Validate configuration and quotes before touching the solver.
        if !cfg.kappa.all_lanes_finite()
            || cfg.kappa.val() < 0.0
            || !cfg.theta_v.all_lanes_finite()
            || cfg.theta_v.val() <= 0.0
            || cfg.pillar_times.is_empty()
            || cfg.pillar_times.iter().any(|t| !t.is_finite() || *t <= 0.0)
            || cfg.pillar_times.windows(2).any(|w| w[1] <= w[0])
            || cfg.initial_sigmas.len() != cfg.pillar_times.len()
            || cfg.initial_skews.len() != cfg.pillar_times.len()
            || cfg
                .initial_sigmas
                .iter()
                .any(|s| !s.is_finite() || *s <= 0.0)
            || cfg.initial_skews.iter().any(|b| !b.is_finite())
            || !cfg.initial_epsilon_v.is_finite()
            || cfg.initial_epsilon_v < 0.0
            || !cfg.initial_rho_xv.is_finite()
            || cfg.initial_rho_xv <= -1.0
            || cfg.initial_rho_xv >= 1.0
            || !cfg.tol.is_finite()
            || cfg.tol <= 0.0
            || cfg.max_iter == 0
        {
            return Err(RatesError::InvalidInput(
                "invalid SvCheyetteCalibrationConfig".into(),
            ));
        }

        let layout = CalibLayout {
            n_pillars: cfg.pillar_times.len(),
            calibrate_skews: cfg.calibrate_skews,
            calibrate_epsilon_v: cfg.calibrate_epsilon_v,
            calibrate_rho_xv: cfg.calibrate_rho_xv,
        };
        let p_dim = layout.dim();
        let m_quotes = quotes.len();
        if m_quotes < p_dim {
            return Err(RatesError::InvalidInput(format!(
                "calibrate_sv_cheyette_swaption_smile requires at least {p_dim} quotes, got {m_quotes}"
            )));
        }
        for q in quotes {
            if !q.notional.all_lanes_finite()
                || q.notional.val() <= 0.0
                || !q.expiry.is_finite()
                || q.expiry <= 0.0
                || !q.strike.all_lanes_finite()
                || !q.market_price.all_lanes_finite()
                || !q.weight.is_finite()
                || q.weight <= 0.0
            {
                return Err(RatesError::InvalidInput(
                    "invalid quote in calibrate_sv_cheyette_swaption_smile".into(),
                ));
            }
            validate_swap_schedule(q.expiry, &q.swap_times)?;
        }

        let groups = group_quotes(quotes);
        let primal_curve = PrimalCurveRef {
            curve,
            _marker: std::marker::PhantomData,
        };
        let kappa0 = cfg.kappa.val();
        let theta_v0 = cfg.theta_v.val();
        let notionals0: Vec<f64> = quotes.iter().map(|q| q.notional.val()).collect();
        let strikes0: Vec<f64> = quotes.iter().map(|q| q.strike.val()).collect();
        let prices0: Vec<f64> = quotes.iter().map(|q| q.market_price.val()).collect();
        let weights: Vec<f64> = quotes.iter().map(|q| q.weight).collect();

        // Smooth interior parameter transforms for safeguarded LM:
        //   sigma_k   = SIGMA_FLOOR + exp(u)          in (1e-7, +inf)
        //   skew_b_k  = SKEW_BOUND * tanh(u / 50.0)   in (-250, +250)
        //   epsilon_v = EPS_FLOOR + exp(u)            in (1e-6, +inf)
        //   rho_xv    = RHO_BOUND * tanh(u)           in (-0.995, +0.995)
        const SIGMA_FLOOR: f64 = 1e-7;
        const EPS_FLOOR: f64 = 1e-6;
        const SKEW_BOUND: f64 = 250.0;
        const SKEW_SCALE: f64 = 50.0;
        const RHO_BOUND: f64 = 0.995;

        let map_u_to_phys_dual = |u: Dual<8>, idx: usize| -> Dual<8> {
            if idx < layout.n_pillars {
                u.max_val(Dual::from_value(-20.0))
                    .min_val(Dual::from_value(2.0))
                    .exp()
                    + SIGMA_FLOOR
            } else if layout.calibrate_skews && idx < 2 * layout.n_pillars {
                let s = (u / SKEW_SCALE)
                    .max_val(Dual::from_value(-8.0))
                    .min_val(Dual::from_value(8.0));
                let e2 = (s * 2.0).exp();
                ((e2 - 1.0) / (e2 + 1.0)) * SKEW_BOUND
            } else if layout.eps_index() == Some(idx) {
                u.max_val(Dual::from_value(-18.0))
                    .min_val(Dual::from_value(3.0))
                    .exp()
                    + EPS_FLOOR
            } else {
                let s = u
                    .max_val(Dual::from_value(-8.0))
                    .min_val(Dual::from_value(8.0));
                let e2 = (s * 2.0).exp();
                ((e2 - 1.0) / (e2 + 1.0)) * RHO_BOUND
            }
        };

        let map_u_to_phys_f64 = |u: f64, idx: usize| -> f64 {
            if idx < layout.n_pillars {
                u.clamp(-20.0, 2.0).exp() + SIGMA_FLOOR
            } else if layout.calibrate_skews && idx < 2 * layout.n_pillars {
                SKEW_BOUND * (u / SKEW_SCALE).clamp(-8.0, 8.0).tanh()
            } else if layout.eps_index() == Some(idx) {
                u.clamp(-18.0, 3.0).exp() + EPS_FLOOR
            } else {
                RHO_BOUND * u.clamp(-8.0, 8.0).tanh()
            }
        };

        let phys_to_u = |val: f64, idx: usize| -> f64 {
            if idx < layout.n_pillars {
                (val - SIGMA_FLOOR).max(1e-7).ln().clamp(-18.0, 1.5)
            } else if layout.calibrate_skews && idx < 2 * layout.n_pillars {
                let ratio = (val / SKEW_BOUND).clamp(-0.999, 0.999);
                SKEW_SCALE * ratio.atanh()
            } else if layout.eps_index() == Some(idx) {
                (val - EPS_FLOOR).max(1e-6).ln().clamp(-16.0, 2.5)
            } else {
                (val / RHO_BOUND).clamp(-0.999, 0.999).atanh()
            }
        };

        let mut cur_sigmas = cfg.initial_sigmas.clone();
        let mut cur_skews = cfg.initial_skews.clone();
        let cur_eps = cfg.initial_epsilon_v;
        let cur_rho = cfg.initial_rho_xv;

        // 2. Optional sequential per-expiry bootstrap for multi-pillar term structures.
        if cfg.mode == SvCheyetteCalibrationMode::SequentialThenJoint && layout.n_pillars > 1 {
            for k in 0..layout.n_pillars {
                let t_lo = if k == 0 { 0.0 } else { cfg.pillar_times[k - 1] };
                let t_hi = cfg.pillar_times[k];
                let bucket_indices: Vec<usize> = quotes
                    .iter()
                    .enumerate()
                    .filter(|(_, q)| q.expiry > t_lo + 1e-12 && q.expiry <= t_hi + 1e-12)
                    .map(|(i, _)| i)
                    .collect();
                let local_dim = if layout.calibrate_skews && bucket_indices.len() >= 2 {
                    2
                } else {
                    1
                };
                if bucket_indices.len() < local_dim {
                    continue;
                }
                let sub_quotes: Vec<SvCheyetteSmileQuote<f64>> = bucket_indices
                    .iter()
                    .map(|&i| SvCheyetteSmileQuote {
                        notional: notionals0[i],
                        expiry: quotes[i].expiry,
                        swap_times: quotes[i].swap_times.clone(),
                        strike: strikes0[i],
                        market_price: prices0[i],
                        weight: weights[i],
                        is_payer: quotes[i].is_payer,
                    })
                    .collect();
                let sub_groups = group_quotes(&sub_quotes);
                let sub_not: Vec<Dual<8>> = sub_quotes
                    .iter()
                    .map(|q| Dual::from_value(q.notional))
                    .collect();
                let sub_str: Vec<Dual<8>> = sub_quotes
                    .iter()
                    .map(|q| Dual::from_value(q.strike))
                    .collect();

                let mut u_loc = Vec::with_capacity(local_dim);
                u_loc.push(
                    (cur_sigmas[k] - SIGMA_FLOOR)
                        .max(1e-7)
                        .ln()
                        .clamp(-18.0, 1.5),
                );
                if local_dim == 2 {
                    u_loc.push(
                        SKEW_SCALE * (cur_skews[k] / SKEW_BOUND).clamp(-0.999, 0.999).atanh(),
                    );
                }

                if let Ok(u_fit) = levenberg_marquardt(
                    DVector::from_vec(u_loc),
                    |u_vec| {
                        let m_sub = sub_quotes.len();
                        let mut r_vec = DVector::zeros(m_sub);
                        let mut j_mat = DMatrix::zeros(m_sub, local_dim);
                        let sig_k = Dual::<8>::variable(u_vec[0], 0)
                            .max_val(Dual::from_value(-20.0))
                            .min_val(Dual::from_value(2.0))
                            .exp()
                            + SIGMA_FLOOR;
                        let skew_k = if local_dim == 2 {
                            let s = (Dual::<8>::variable(u_vec[1], 1) / SKEW_SCALE)
                                .max_val(Dual::from_value(-8.0))
                                .min_val(Dual::from_value(8.0));
                            let e2 = (s * 2.0).exp();
                            ((e2 - 1.0) / (e2 + 1.0)) * SKEW_BOUND
                        } else {
                            Dual::from_value(cur_skews[k])
                        };
                        let pillars: Vec<SvCheyettePillar<Dual<8>>> = (0..layout.n_pillars)
                            .map(|j| {
                                let (sig, b) = if j == k {
                                    (sig_k, skew_k)
                                } else {
                                    (
                                        Dual::from_value(cur_sigmas[j]),
                                        Dual::from_value(cur_skews[j]),
                                    )
                                };
                                SvCheyettePillar {
                                    time: cfg.pillar_times[j],
                                    sigma: sig,
                                    skew_b: b,
                                }
                            })
                            .collect();
                        let mdl = SvCheyetteModel::new(
                            Dual::from_value(kappa0),
                            Dual::from_value(theta_v0),
                            Dual::from_value(cur_eps),
                            Dual::from_value(cur_rho),
                            pillars,
                        );
                        match eval_grouped_model_prices(
                            &mdl,
                            &primal_curve,
                            &sub_groups,
                            &sub_not,
                            &sub_str,
                        ) {
                            Ok(pvs) => {
                                for i in 0..m_sub {
                                    r_vec[i] = sub_quotes[i].weight
                                        * (pvs[i].val - sub_quotes[i].market_price);
                                    for c in 0..local_dim {
                                        j_mat[(i, c)] = sub_quotes[i].weight * pvs[i].d[c];
                                    }
                                }
                            }
                            Err(_) => r_vec.fill(f64::NAN),
                        }
                        (r_vec, j_mat)
                    },
                    cfg.tol.max(1e-8),
                    35,
                ) {
                    cur_sigmas[k] = u_fit[0].clamp(-20.0, 2.0).exp() + SIGMA_FLOOR;
                    if local_dim == 2 {
                        cur_skews[k] = SKEW_BOUND * (u_fit[1] / SKEW_SCALE).clamp(-8.0, 8.0).tanh();
                    }
                }
            }
        }

        // 3. Joint safeguarded Levenberg-Marquardt across all active parameters.
        let mut init_u = Vec::with_capacity(p_dim);
        for &sig in &cur_sigmas {
            init_u.push(phys_to_u(sig, init_u.len()));
        }
        if layout.calibrate_skews {
            for &b in &cur_skews {
                init_u.push(phys_to_u(b, init_u.len()));
            }
        }
        if layout.calibrate_epsilon_v {
            init_u.push(phys_to_u(cur_eps, init_u.len()));
        }
        if layout.calibrate_rho_xv {
            init_u.push(phys_to_u(cur_rho, init_u.len()));
        }

        let notionals_d8: Vec<Dual<8>> = notionals0.iter().map(|&v| Dual::from_value(v)).collect();
        let strikes_d8: Vec<Dual<8>> = strikes0.iter().map(|&v| Dual::from_value(v)).collect();

        let sol_u = levenberg_marquardt(
            DVector::from_vec(init_u),
            |u_vec| {
                let mut r_vec = DVector::zeros(m_quotes);
                let mut j_mat = DMatrix::zeros(m_quotes, p_dim);
                for chunk_start in (0..p_dim).step_by(8) {
                    let chunk_len = (p_dim - chunk_start).min(8);
                    let params: Vec<Dual<8>> = (0..p_dim)
                        .map(|idx| {
                            let d = if idx >= chunk_start && idx < chunk_start + chunk_len {
                                Dual::<8>::variable(u_vec[idx], idx - chunk_start)
                            } else {
                                Dual::<8>::from_value(u_vec[idx])
                            };
                            map_u_to_phys_dual(d, idx)
                        })
                        .collect();
                    let mdl = layout.build_model(
                        Dual::from_value(kappa0),
                        Dual::from_value(theta_v0),
                        &cfg.pillar_times,
                        &cfg.initial_skews,
                        cfg.initial_epsilon_v,
                        cfg.initial_rho_xv,
                        &params,
                    );
                    match eval_grouped_model_prices(
                        &mdl,
                        &primal_curve,
                        &groups,
                        &notionals_d8,
                        &strikes_d8,
                    ) {
                        Ok(pvs) => {
                            for i in 0..m_quotes {
                                if chunk_start == 0 {
                                    r_vec[i] = weights[i] * (pvs[i].val - prices0[i]);
                                }
                                for c in 0..chunk_len {
                                    j_mat[(i, chunk_start + c)] = weights[i] * pvs[i].d[c];
                                }
                            }
                        }
                        Err(_) => {
                            r_vec.fill(f64::NAN);
                            break;
                        }
                    }
                }
                (r_vec, j_mat)
            },
            cfg.tol,
            cfg.max_iter,
        )
        .map_err(|e| RatesError::InvalidInput(format!("SV-Cheyette LM calibration failed: {e}")))?;

        let mut theta_star: Vec<f64> = (0..p_dim)
            .map(|idx| map_u_to_phys_f64(sol_u[idx], idx))
            .collect();

        // 4. Physical-coordinate Gauss-Newton polish (up to 12 damped steps) tracking the
        //    equilibrated optimality residual ||D^{-1} J^T r|| so non-zero-residual overdetermined
        //    fits converge past the floating-point flat bottom of ||r||^2 to machine precision.
        let eval_phys_primal_and_jac =
            |th: &[f64]| -> Result<(Vec<f64>, DMatrix<f64>), RatesError> {
                let mut r = vec![0.0; m_quotes];
                let mut jac = DMatrix::zeros(m_quotes, p_dim);
                for chunk_start in (0..p_dim).step_by(8) {
                    let chunk_len = (p_dim - chunk_start).min(8);
                    let params: Vec<Dual<8>> = (0..p_dim)
                        .map(|idx| {
                            if idx >= chunk_start && idx < chunk_start + chunk_len {
                                Dual::<8>::variable(th[idx], idx - chunk_start)
                            } else {
                                Dual::<8>::from_value(th[idx])
                            }
                        })
                        .collect();
                    let mdl = layout.build_model(
                        Dual::from_value(kappa0),
                        Dual::from_value(theta_v0),
                        &cfg.pillar_times,
                        &cfg.initial_skews,
                        cfg.initial_epsilon_v,
                        cfg.initial_rho_xv,
                        &params,
                    );
                    let pvs = eval_grouped_model_prices(
                        &mdl,
                        &primal_curve,
                        &groups,
                        &notionals_d8,
                        &strikes_d8,
                    )?;
                    for i in 0..m_quotes {
                        if chunk_start == 0 {
                            r[i] = weights[i] * (pvs[i].val - prices0[i]);
                        }
                        for c in 0..chunk_len {
                            jac[(i, chunk_start + c)] = weights[i] * pvs[i].d[c];
                        }
                    }
                }
                Ok((r, jac))
            };

        let is_feasible_phys = |th: &[f64]| -> bool {
            for &sig in th.iter().take(layout.n_pillars) {
                if !sig.is_finite() || sig <= 1e-8 {
                    return false;
                }
            }
            if let Some(idx) = layout.eps_index()
                && (!th[idx].is_finite() || th[idx] < 0.0)
            {
                return false;
            }
            if let Some(idx) = layout.rho_index()
                && (!th[idx].is_finite() || th[idx].abs() >= 0.999)
            {
                return false;
            }
            th.iter().all(|v| v.is_finite())
        };

        let equilibrated_grad_norm = |jac: &DMatrix<f64>, r: &[f64]| -> f64 {
            let jt_r = jac.transpose() * DVector::from_column_slice(r);
            let mut acc = 0.0;
            for a in 0..p_dim {
                let col_n = jac.column(a).norm().max(1e-30);
                let g = jt_r[a] / col_n;
                acc += g * g;
            }
            acc.sqrt()
        };

        for _ in 0..12 {
            let (r_cur, jac_cur) = eval_phys_primal_and_jac(&theta_star)?;
            let cost_cur: f64 = r_cur.iter().map(|v| v * v).sum();
            let g_cur = equilibrated_grad_norm(&jac_cur, &r_cur);
            if g_cur <= 1e-14 * (1.0 + cost_cur.sqrt()) {
                break;
            }
            let jt_r = jac_cur.transpose() * DVector::from_column_slice(&r_cur);
            let jtj = jac_cur.transpose() * &jac_cur;
            if let Ok((inv_jtj, _)) = svd_guarded_inverse(&jtj) {
                let step = -inv_jtj * jt_r;
                if step.norm() <= 1e-15 * (1.0 + DVector::from_column_slice(&theta_star).norm()) {
                    break;
                }
                let mut accepted = false;
                let mut alpha_ls = 1.0;
                for _ in 0..6 {
                    let cand: Vec<f64> = theta_star
                        .iter()
                        .enumerate()
                        .map(|(idx, &v)| v + alpha_ls * step[idx])
                        .collect();
                    if is_feasible_phys(&cand)
                        && let Ok((r_cand, jac_cand)) = eval_phys_primal_and_jac(&cand)
                    {
                        let cost_cand: f64 = r_cand.iter().map(|v| v * v).sum();
                        let g_cand = equilibrated_grad_norm(&jac_cand, &r_cand);
                        if cost_cand < cost_cur
                            || (cost_cand <= cost_cur * (1.0 + 1e-10) + 1e-28 && g_cand < g_cur)
                        {
                            theta_star = cand;
                            accepted = true;
                            break;
                        }
                    }
                    alpha_ls *= 0.5;
                }
                if !accepted {
                    break;
                }
            } else {
                break;
            }
        }

        // 5. Evaluate exact physical Jacobian J and second derivatives H^(i) at theta_star,
        //    taking up to 2 full-Newton polish steps when an overdetermined non-zero-residual
        //    fit has residual optimality gradient > 1e-13.
        struct SecondOrderEval {
            res: Vec<f64>,
            jac: Vec<f64>,
            h_opt: Vec<f64>,
            j_q: Vec<f64>,
        }
        let notionals_d2: Vec<Dual2<2>> =
            notionals0.iter().map(|&v| Dual2::from_value(v)).collect();
        let strikes_d2: Vec<Dual2<2>> = strikes0.iter().map(|&v| Dual2::from_value(v)).collect();
        let eval_second_order_at = |th: &[f64]| -> Result<SecondOrderEval, RatesError> {
            let eval_dual2_pair = |a_idx: usize,
                                   b_idx: usize|
             -> Result<Vec<Dual2<2>>, RatesError> {
                let params: Vec<Dual2<2>> = (0..p_dim)
                    .map(|idx| {
                        if idx == a_idx {
                            Dual2::<2>::variable(th[idx], 0)
                        } else if idx == b_idx {
                            Dual2::<2>::variable(th[idx], 1)
                        } else {
                            Dual2::<2>::from_value(th[idx])
                        }
                    })
                    .collect();
                let mdl = layout.build_model(
                    Dual2::from_value(kappa0),
                    Dual2::from_value(theta_v0),
                    &cfg.pillar_times,
                    &cfg.initial_skews,
                    cfg.initial_epsilon_v,
                    cfg.initial_rho_xv,
                    &params,
                );
                eval_grouped_model_prices(&mdl, &primal_curve, &groups, &notionals_d2, &strikes_d2)
            };

            let mut res_p = vec![0.0; m_quotes];
            let mut j_p = vec![0.0; m_quotes * p_dim];
            let mut d2_p = vec![0.0; m_quotes * p_dim * p_dim];
            for a in 0..p_dim {
                let diag_pvs = eval_dual2_pair(a, a)?;
                for i in 0..m_quotes {
                    if a == 0 {
                        res_p[i] = weights[i] * (diag_pvs[i].val - prices0[i]);
                    }
                    j_p[i * p_dim + a] = weights[i] * diag_pvs[i].d1[0];
                    d2_p[(i * p_dim + a) * p_dim + a] = weights[i] * diag_pvs[i].d2[0][0];
                }
                for b in (a + 1)..p_dim {
                    let pair_pvs = eval_dual2_pair(a, b)?;
                    for i in 0..m_quotes {
                        let h_ab = weights[i] * pair_pvs[i].d2[0][1];
                        d2_p[(i * p_dim + a) * p_dim + b] = h_ab;
                        d2_p[(i * p_dim + b) * p_dim + a] = h_ab;
                    }
                }
            }
            let mut h_opt_s = vec![0.0; p_dim * p_dim];
            let mut j_q_s = vec![0.0; p_dim * m_quotes];
            for a in 0..p_dim {
                for i in 0..m_quotes {
                    j_q_s[a * m_quotes + i] = -weights[i] * j_p[i * p_dim + a];
                }
                for b in 0..p_dim {
                    let mut acc = 0.0;
                    for i in 0..m_quotes {
                        acc += j_p[i * p_dim + a] * j_p[i * p_dim + b]
                            + res_p[i] * d2_p[(i * p_dim + a) * p_dim + b];
                    }
                    h_opt_s[a * p_dim + b] = acc;
                }
            }
            Ok(SecondOrderEval {
                res: res_p,
                jac: j_p,
                h_opt: h_opt_s,
                j_q: j_q_s,
            })
        };

        let mut so = eval_second_order_at(&theta_star)?;
        for _ in 0..6 {
            let jac_mat = DMatrix::from_row_slice(m_quotes, p_dim, &so.jac);
            let g_norm = equilibrated_grad_norm(&jac_mat, &so.res);
            let cost_cur: f64 = so.res.iter().map(|v| v * v).sum();
            let h_mat = DMatrix::from_row_slice(p_dim, p_dim, &so.h_opt);
            let jt_r = jac_mat.transpose() * DVector::from_column_slice(&so.res);
            if let Ok((inv_h, _)) = svd_guarded_inverse(&h_mat) {
                let step = -inv_h * jt_r;
                let th_scale = 1.0 + DVector::from_column_slice(&theta_star).norm();
                if step.norm() <= 1e-14 * th_scale {
                    break;
                }
                let mut accepted = false;
                let mut alpha_ls = 1.0;
                for _ in 0..4 {
                    let cand: Vec<f64> = theta_star
                        .iter()
                        .enumerate()
                        .map(|(idx, &v)| v + alpha_ls * step[idx])
                        .collect();
                    if is_feasible_phys(&cand)
                        && let Ok(next_so) = eval_second_order_at(&cand)
                    {
                        let jac_next = DMatrix::from_row_slice(m_quotes, p_dim, &next_so.jac);
                        let g_next = equilibrated_grad_norm(&jac_next, &next_so.res);
                        let cost_next: f64 = next_so.res.iter().map(|v| v * v).sum();
                        if g_next < g_norm && cost_next <= cost_cur * (1.0 + 1e-8) + 1e-24 {
                            theta_star = cand;
                            so = next_so;
                            accepted = true;
                            break;
                        }
                    }
                    alpha_ls *= 0.5;
                }
                if accepted {
                    continue;
                }
            }
            break;
        }
        let res_primal = so.res;
        let j_phys = so.jac;
        let h_opt_slice = so.h_opt;
        let j_q_slice = so.j_q;
        let h_opt_mat = DMatrix::from_row_slice(p_dim, p_dim, &h_opt_slice);
        let (inv_h_opt, cond_h) = svd_guarded_inverse(&h_opt_mat)?;

        // Verify physical stationarity (J_phys^T r = 0) so boundary-clamped or non-stationary
        // LM terminations are rejected before lifting IFT sensitivities.
        let r_norm = res_primal.iter().map(|v| v * v).sum::<f64>().sqrt();
        let mkt_norm = (0..m_quotes)
            .map(|i| (weights[i] * prices0[i]).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-12);
        let stat_tol = (cfg.tol * 1e4).clamp(1e-6, 1e-4);
        if r_norm > 1e-9 * mkt_norm {
            for a in 0..p_dim {
                let mut col_sq = 0.0;
                let mut grad = 0.0;
                for i in 0..m_quotes {
                    let j_ia = j_phys[i * p_dim + a];
                    col_sq += j_ia * j_ia;
                    grad += j_ia * res_primal[i];
                }
                let col_norm = col_sq.sqrt();
                if !col_norm.is_finite() || col_norm <= 1e-30 {
                    return Err(RatesError::InvalidInput(
                        "unidentifiable parameter in SV-Cheyette calibration".into(),
                    ));
                }
                let rel_grad = grad.abs() / (col_norm * r_norm);
                if !rel_grad.is_finite() || rel_grad > stat_tol {
                    return Err(RatesError::InvalidInput(
                        "SV-Cheyette calibration did not reach a physical stationary point".into(),
                    ));
                }
            }
        }
        // Left-equilibrate (H_opt, J_q) by row scale D^{-1} so IftSystemSensitivity
        // preserves exact JVP/VJP while keeping both LU and SVD fallback well-conditioned.
        let mut h_opt_eq = h_opt_slice.clone();
        let mut j_q_eq = j_q_slice.clone();
        for a in 0..p_dim {
            let scale_a = h_opt_slice[a * p_dim + a].abs().sqrt().max(1e-30);
            for b in 0..p_dim {
                h_opt_eq[a * p_dim + b] /= scale_a;
            }
            for i in 0..m_quotes {
                j_q_eq[a * m_quotes + i] /= scale_a;
            }
        }
        let sensitivity =
            IftSystemSensitivity::from_matrices(&h_opt_eq, p_dim, p_dim, &j_q_eq, m_quotes);

        let sq_sum: f64 = res_primal.iter().map(|r| r * r).sum();
        let rmse = (sq_sum / m_quotes as f64).sqrt();
        let max_abs_error = res_primal.iter().map(|r| r.abs()).fold(0.0_f64, f64::max);

        // 6. Generic <T: Real> 1-/2-pass IFT lift onto converged theta_star.
        let notionals_t: Vec<T> = quotes.iter().map(|q| q.notional).collect();
        let strikes_t: Vec<T> = quotes.iter().map(|q| q.strike).collect();
        let any_curve_deriv = groups.iter().any(|g| {
            g.swap_times
                .iter()
                .any(|&ts| curve.discount_factor(ts).has_nonzero_derivative_lanes())
        });
        let any_input_deriv = cfg.kappa.has_nonzero_derivative_lanes()
            || cfg.theta_v.has_nonzero_derivative_lanes()
            || any_curve_deriv
            || quotes.iter().any(|q| {
                q.market_price.has_nonzero_derivative_lanes()
                    || q.strike.has_nonzero_derivative_lanes()
                    || q.notional.has_nonzero_derivative_lanes()
            });

        let mut theta_t: Vec<T> = theta_star.iter().map(|&v| T::from_f64(v)).collect();
        if any_input_deriv {
            let n_passes = if T::needs_second_order() { 2 } else { 1 };
            let use_square_exact = m_quotes == p_dim
                && max_abs_error
                    <= 1e-7 * (1.0 + prices0.iter().map(|v| v.abs()).fold(0.0_f64, f64::max));

            if use_square_exact {
                let j_sq = DMatrix::from_row_slice(p_dim, p_dim, &j_phys);
                let (inv_j_sq, _) = svd_guarded_inverse(&j_sq)?;
                for _ in 0..n_passes {
                    let mdl_t = layout.build_model(
                        cfg.kappa,
                        cfg.theta_v,
                        &cfg.pillar_times,
                        &cfg.initial_skews,
                        cfg.initial_epsilon_v,
                        cfg.initial_rho_xv,
                        &theta_t,
                    );
                    let pvs_t = eval_grouped_model_prices(
                        &mdl_t,
                        curve,
                        &groups,
                        &notionals_t,
                        &strikes_t,
                    )?;
                    let r_t: Vec<T> = (0..m_quotes)
                        .map(|i| (pvs_t[i] - quotes[i].market_price) * weights[i])
                        .collect();
                    for a in 0..p_dim {
                        let mut corr = T::zero();
                        for i in 0..p_dim {
                            let c = inv_j_sq[(a, i)];
                            if c != 0.0 {
                                corr += (r_t[i] - r_t[i].val()) * c;
                            }
                        }
                        theta_t[a] -= corr;
                    }
                }
            } else {
                // Evaluate G_a(theta_t, xi) = sum_i (d r_i / d theta_a) * r_i via Jet1<T> so both
                // factors carry live <T: Real> derivative lanes across 1st- and 2nd-order passes.
                let curve_j1 = JetCurve {
                    inner: curve,
                    _marker: std::marker::PhantomData,
                };
                let kappa_j1 = Jet1::constant(cfg.kappa);
                let theta_v_j1 = Jet1::constant(cfg.theta_v);
                let notionals_j1: Vec<Jet1<T>> =
                    notionals_t.iter().map(|&v| Jet1::constant(v)).collect();
                let strikes_j1: Vec<Jet1<T>> =
                    strikes_t.iter().map(|&v| Jet1::constant(v)).collect();
                for _ in 0..n_passes {
                    let mut g_t = Vec::with_capacity(p_dim);
                    for a in 0..p_dim {
                        let theta_j1: Vec<Jet1<T>> = theta_t
                            .iter()
                            .enumerate()
                            .map(|(b, &v)| {
                                if b == a {
                                    Jet1::variable(v)
                                } else {
                                    Jet1::constant(v)
                                }
                            })
                            .collect();
                        let mdl_j1 = layout.build_model(
                            kappa_j1,
                            theta_v_j1,
                            &cfg.pillar_times,
                            &cfg.initial_skews,
                            cfg.initial_epsilon_v,
                            cfg.initial_rho_xv,
                            &theta_j1,
                        );
                        let pvs_j1 = eval_grouped_model_prices(
                            &mdl_j1,
                            &curve_j1,
                            &groups,
                            &notionals_j1,
                            &strikes_j1,
                        )?;
                        let mut acc = T::zero();
                        for i in 0..m_quotes {
                            let r_i = (pvs_j1[i].v - quotes[i].market_price) * weights[i];
                            let dr_ia = pvs_j1[i].dv * weights[i];
                            acc += dr_ia * r_i;
                        }
                        g_t.push(acc);
                    }
                    for a in 0..p_dim {
                        let mut corr = T::zero();
                        for b in 0..p_dim {
                            let c = inv_h_opt[(a, b)];
                            if c != 0.0 {
                                corr += (g_t[b] - g_t[b].val()) * c;
                            }
                        }
                        theta_t[a] -= corr;
                    }
                }
            }
        }

        if theta_t.iter().any(|v| !v.all_lanes_finite()) {
            return Err(RatesError::InvalidInput(
                "non-finite lifted parameter in SV-Cheyette IFT calibration".into(),
            ));
        }

        let final_model = layout.build_model(
            cfg.kappa,
            cfg.theta_v,
            &cfg.pillar_times,
            &cfg.initial_skews,
            cfg.initial_epsilon_v,
            cfg.initial_rho_xv,
            &theta_t,
        );
        let final_pvs =
            eval_grouped_model_prices(&final_model, curve, &groups, &notionals_t, &strikes_t)?;
        let residuals: Vec<T> = (0..m_quotes)
            .map(|i| (final_pvs[i] - quotes[i].market_price) * weights[i])
            .collect();

        Ok(SvCheyetteCalibrationResult {
            model: final_model,
            rmse,
            max_abs_error,
            residuals,
            sensitivity,
            condition_number: cond_h,
        })
    })
}

// ---------------------------------------------------------------------------
// 4. 2D (x, V) Hundsdorfer-Verwer ADI PDE Engine for Bermudan Swaptions & CMS
// ---------------------------------------------------------------------------

/// Configuration for the 2D `(x, V)` Hundsdorfer-Verwer ADI PDE solver with
/// sinh-clustered non-uniform grids and Rannacher implicit-Euler damping.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyetteAdiConfig {
    /// Number of spatial nodes in the short-rate state `x` (odd recommended so `x = 0` is an exact node).
    pub n_x: usize,
    /// Number of spatial nodes in the CIR variance state `V`.
    pub n_v: usize,
    /// Target backward time steps per year.
    pub time_steps_per_year: usize,
    /// Minimum total time steps across the pricing horizon.
    pub min_time_steps: usize,
    /// Number of Rannacher implicit-Euler half-steps at terminal maturity and each Bermudan exercise date.
    pub rannacher_steps: usize,
    /// Half-width of the `x`-grid in terminal standard deviations.
    pub x_std_width: f64,
    /// Relative sinh clustering parameter in `x` around `0`.
    pub x_clustering: f64,
    /// Absolute sinh clustering parameter in `V` around `V_0`.
    pub v_clustering: f64,
    /// Hundsdorfer-Verwer implicit parameter `theta` (default `0.5 + sqrt(3)/6`).
    pub hv_theta: f64,
    /// Hundsdorfer-Verwer corrector weight `mu` (default `0.5`).
    pub hv_mu: f64,
}

impl Default for SvCheyetteAdiConfig {
    fn default() -> Self {
        Self {
            n_x: 51,
            n_v: 25,
            time_steps_per_year: 24,
            min_time_steps: 24,
            rannacher_steps: 2,
            x_std_width: 6.0,
            x_clustering: 0.25,
            v_clustering: 0.35,
            hv_theta: 0.5 + 3.0_f64.sqrt() / 6.0,
            hv_mu: 0.5,
        }
    }
}

impl SvCheyetteAdiConfig {
    fn validate(&self) -> Result<(), RatesError> {
        if self.n_x < 5
            || self.n_v < 5
            || self.time_steps_per_year == 0
            || self.min_time_steps == 0
            || !self.x_std_width.is_finite()
            || self.x_std_width <= 1.0
            || !self.x_clustering.is_finite()
            || self.x_clustering <= 0.0
            || !self.v_clustering.is_finite()
            || self.v_clustering <= 0.0
            || !self.hv_theta.is_finite()
            || self.hv_theta <= 0.0
            || self.hv_theta > 1.0
            || !self.hv_mu.is_finite()
            || !(0.0..=1.0).contains(&self.hv_mu)
        {
            return Err(RatesError::InvalidInput(
                "invalid SvCheyetteAdiConfig".into(),
            ));
        }
        Ok(())
    }
}

/// Precomputed 1D non-uniform finite-difference stencils (central 1st/2nd and upwind/downwind 1st).
struct NonUniformGrid1D {
    nodes: Vec<f64>,
    d1_lo: Vec<f64>,
    d1_di: Vec<f64>,
    d1_up: Vec<f64>,
    d2_lo: Vec<f64>,
    d2_di: Vec<f64>,
    d2_up: Vec<f64>,
}

impl NonUniformGrid1D {
    fn from_nodes(nodes: Vec<f64>) -> Self {
        let n = nodes.len();
        let mut d1_lo = vec![0.0; n];
        let mut d1_di = vec![0.0; n];
        let mut d1_up = vec![0.0; n];
        let mut d2_lo = vec![0.0; n];
        let mut d2_di = vec![0.0; n];
        let mut d2_up = vec![0.0; n];

        let h0 = nodes[1] - nodes[0];
        d1_di[0] = -1.0 / h0;
        d1_up[0] = 1.0 / h0;

        let hn = nodes[n - 1] - nodes[n - 2];
        d1_lo[n - 1] = -1.0 / hn;
        d1_di[n - 1] = 1.0 / hn;

        for i in 1..n - 1 {
            let hm = nodes[i] - nodes[i - 1];
            let hp = nodes[i + 1] - nodes[i];
            let zm = hm * (hm + hp);
            let z0 = hm * hp;
            let zp = hp * (hm + hp);
            d1_lo[i] = -hp / zm;
            d1_di[i] = (hp - hm) / z0;
            d1_up[i] = hm / zp;
            d2_lo[i] = 2.0 / zm;
            d2_di[i] = -2.0 / z0;
            d2_up[i] = 2.0 / zp;
        }

        Self {
            nodes,
            d1_lo,
            d1_di,
            d1_up,
            d2_lo,
            d2_di,
            d2_up,
        }
    }

    fn build_sinh_x(n_x: usize, x_max: f64, rel_clustering: f64) -> Self {
        let c = (rel_clustering * x_max).max(1e-6);
        let xi_max = (x_max / c).asinh();
        let mut nodes = Vec::with_capacity(n_x);
        for i in 0..n_x {
            let frac = -1.0 + 2.0 * (i as f64) / (n_x - 1) as f64;
            let val = if n_x % 2 == 1 && i == n_x / 2 {
                0.0
            } else {
                c * (frac * xi_max).sinh()
            };
            nodes.push(val);
        }
        Self::from_nodes(nodes)
    }

    fn build_sinh_v(n_v: usize, v_center: f64, v_max: f64, clustering: f64) -> Self {
        let c = clustering.max(1e-4);
        let eta_min = ((0.0 - v_center) / c).asinh();
        let eta_max = ((v_max - v_center) / c).asinh();
        let mut nodes = Vec::with_capacity(n_v);
        for j in 0..n_v {
            let frac = j as f64 / (n_v - 1) as f64;
            let val = if j == 0 {
                0.0
            } else if j + 1 == n_v {
                v_max
            } else {
                let eta = eta_min + frac * (eta_max - eta_min);
                (v_center + c * eta.sinh()).max(0.0)
            };
            nodes.push(val);
        }
        Self::from_nodes(nodes)
    }
}

/// 1D quadratic Lagrange interpolation weights on a sorted strictly increasing grid,
/// preserving full `<T: Real>` derivative lanes with respect to `target`.
fn interp_weights_1d_ad<T: Real>(nodes: &[f64], target: T) -> [(usize, T); 3] {
    let n = nodes.len();
    let t_val = target.val();
    let idx = nodes.partition_point(|&v| v <= t_val).saturating_sub(1);
    let i0 = if idx == 0 {
        0
    } else if idx + 2 >= n {
        n - 3
    } else if (t_val - nodes[idx]).abs() <= (nodes[idx + 1] - t_val).abs() {
        idx - 1
    } else {
        idx
    };
    let x0 = nodes[i0];
    let x1 = nodes[i0 + 1];
    let x2 = nodes[i0 + 2];
    let l0 = ((target - x1) * (target - x2)) / ((x0 - x1) * (x0 - x2));
    let l1 = ((target - x0) * (target - x2)) / ((x1 - x0) * (x1 - x2));
    let l2 = ((target - x0) * (target - x1)) / ((x2 - x0) * (x2 - x1));
    [(i0, l0), (i0 + 1, l1), (i0 + 2, l2)]
}

/// Tridiagonal operator rows `(lo[i], di[i], up[i])` along a 1D slice.
struct TridiagOp<T: Real> {
    lo: Vec<T>,
    di: Vec<T>,
    up: Vec<T>,
}

/// Reusable 2D `(x, V)` Hundsdorfer-Verwer ADI PDE solver workspace generic in `<T: Real>`.
struct SvCheyetteAdiSolver<T: Real> {
    x_grid: NonUniformGrid1D,
    v_grid: NonUniformGrid1D,
    /// Time-independent V-direction tridiagonal operator `A_2`.
    a2: TridiagOp<T>,
    hv_theta: f64,
    hv_mu: f64,
    rannacher_steps: usize,
}

impl<T: Real> SvCheyetteAdiSolver<T> {
    fn new(
        model: &SvCheyetteModel<T>,
        horizon: f64,
        cfg: &SvCheyetteAdiConfig,
    ) -> Result<Self, RatesError> {
        cfg.validate()?;
        let y_max = model.deterministic_y_bar(horizon).val().max(1e-12);
        let sig_x = y_max.sqrt();
        let th_v = model.theta_v.val();
        let eps_v = model.epsilon_v.val();
        let v0 = model.v0.val();

        // Quantize grid bounds onto a coarse geometric ladder (powers of 2^{1/4}) so spatial
        // meshes remain locally constant under both AD and finite-difference perturbations.
        let quantize_bound = |raw: f64| -> f64 { 2.0_f64.powf((raw.log2() * 4.0).round() * 0.25) };

        // Inflate x-range slightly for stochastic-volatility kurtosis and skew.
        let kurt_boost = (1.0 + 0.5 * eps_v * eps_v / th_v.max(0.25)).sqrt();
        let x_max = quantize_bound((cfg.x_std_width * sig_x * kurt_boost).max(0.02));
        let x_grid = NonUniformGrid1D::build_sinh_x(cfg.n_x, x_max, cfg.x_clustering);

        let v_var_h = if th_v > 1e-8 {
            eps_v * eps_v * (1.0 - (-2.0 * th_v * horizon).exp()) / (2.0 * th_v)
        } else {
            eps_v * eps_v * horizon
        };
        let v_max = quantize_bound(
            (v0 + 6.0 * v_var_h.sqrt() + 2.0 * eps_v * eps_v / th_v.max(0.25))
                .clamp(3.0 * v0.max(1.0), 25.0_f64.max(4.0 * v0)),
        );
        let v_center = quantize_bound(v0.max(0.05)).min(0.5 * v_max);
        let v_grid = NonUniformGrid1D::build_sinh_v(
            cfg.n_v,
            v_center,
            v_max,
            cfg.v_clustering * (v_max / 5.0).max(1.0),
        );

        // Precompute time-independent V-operator A_2 = theta_v*(1 - V)*d_V + 0.5*eps_v^2*V*d_VV.
        let nv = v_grid.nodes.len();
        let mut a2_lo = vec![T::zero(); nv];
        let mut a2_di = vec![T::zero(); nv];
        let mut a2_up = vec![T::zero(); nv];
        let eps2 = model.epsilon_v * model.epsilon_v;

        // j = 0 (V = 0): exact Fichera inflow boundary (diffusion = 0, drift = +theta_v > 0 -> forward diff).
        let h0 = v_grid.nodes[1] - v_grid.nodes[0];
        a2_di[0] = -model.theta_v / h0;
        a2_up[0] = model.theta_v / h0;

        // Interior j = 1..nv-1 with Peclet-guarded upwinding to maintain strict M-matrix stability.
        for j in 1..nv - 1 {
            let vj = v_grid.nodes[j];
            let drift = model.theta_v * (1.0 - vj);
            let diff = eps2 * (0.5 * vj);
            let hm = v_grid.nodes[j] - v_grid.nodes[j - 1];
            let hp = v_grid.nodes[j + 1] - v_grid.nodes[j];
            let h_eff = 0.5 * (hm + hp);
            let use_upwind = diff.val() <= 0.5 * drift.val().abs() * h_eff;
            if use_upwind {
                if drift.val() >= 0.0 {
                    a2_lo[j] = diff * v_grid.d2_lo[j];
                    a2_di[j] = diff * v_grid.d2_di[j] - drift / hp;
                    a2_up[j] = diff * v_grid.d2_up[j] + drift / hp;
                } else {
                    a2_lo[j] = diff * v_grid.d2_lo[j] - drift / hm;
                    a2_di[j] = diff * v_grid.d2_di[j] + drift / hm;
                    a2_up[j] = diff * v_grid.d2_up[j];
                }
            } else {
                a2_lo[j] = drift * v_grid.d1_lo[j] + diff * v_grid.d2_lo[j];
                a2_di[j] = drift * v_grid.d1_di[j] + diff * v_grid.d2_di[j];
                a2_up[j] = drift * v_grid.d1_up[j] + diff * v_grid.d2_up[j];
            }
        }

        // j = nv - 1 (V = V_max > 1): linear boundary (d_VV = 0, drift = theta_v*(1 - V_max) < 0 -> backward upwind).
        let hn = v_grid.nodes[nv - 1] - v_grid.nodes[nv - 2];
        let drift_top = model.theta_v * (1.0 - v_grid.nodes[nv - 1]);
        a2_lo[nv - 1] = -drift_top / hn;
        a2_di[nv - 1] = drift_top / hn;

        Ok(Self {
            x_grid,
            v_grid,
            a2: TridiagOp {
                lo: a2_lo,
                di: a2_di,
                up: a2_up,
            },
            hv_theta: cfg.hv_theta,
            hv_mu: cfg.hv_mu,
            rannacher_steps: cfg.rannacher_steps,
        })
    }

    #[inline]
    fn idx(&self, i: usize, j: usize) -> usize {
        j * self.x_grid.nodes.len() + i
    }

    /// Builds the `x`-operator `A_1(t, V_j)` for every `V_j` slice at midpoint time `t_mid`.
    fn build_a1_slices(
        &self,
        model: &SvCheyetteModel<T>,
        t_mid: f64,
    ) -> (Vec<TridiagOp<T>>, Vec<T>) {
        let nx = self.x_grid.nodes.len();
        let nv = self.v_grid.nodes.len();
        let (sig_r, b_r) = model.sigma_and_skew_at(t_mid);
        let y_bar = model.deterministic_y_bar(t_mid);

        // Local-vol factor g_i = sigma_r * max(1 + b_r * x_i, 0) at each x_i.
        let mut loc_vol = Vec::with_capacity(nx);
        let mut loc_var = Vec::with_capacity(nx);
        for &xi in &self.x_grid.nodes {
            let lin = T::one() + b_r * xi;
            let gv = if lin.val() > 0.0 {
                sig_r * lin
            } else {
                T::zero()
            };
            loc_vol.push(gv);
            loc_var.push(gv * gv);
        }

        let mut a1_per_v = Vec::with_capacity(nv);
        for &vj in &self.v_grid.nodes {
            let mut lo = vec![T::zero(); nx];
            let mut di = vec![T::zero(); nx];
            let mut up = vec![T::zero(); nx];

            // Boundary i = 0 (linear boundary: d_xx = 0, one-sided d_x, reaction -x_0).
            let x0 = self.x_grid.nodes[0];
            let drift0 = y_bar - model.kappa * x0;
            di[0] = drift0 * self.x_grid.d1_di[0] - x0;
            up[0] = drift0 * self.x_grid.d1_up[0];

            for i in 1..nx - 1 {
                let xi = self.x_grid.nodes[i];
                let drift = y_bar - model.kappa * xi;
                let diff = loc_var[i] * (0.5 * vj);
                let hm = self.x_grid.nodes[i] - self.x_grid.nodes[i - 1];
                let hp = self.x_grid.nodes[i + 1] - self.x_grid.nodes[i];
                let h_eff = 0.5 * (hm + hp);
                // Upwind first derivative only when diffusion is small (e.g. V = 0 or 1 + b_r*x = 0).
                if diff.val() <= 0.5 * drift.val().abs() * h_eff {
                    if drift.val() >= 0.0 {
                        lo[i] = diff * self.x_grid.d2_lo[i];
                        di[i] = diff * self.x_grid.d2_di[i] - drift / hp - xi;
                        up[i] = diff * self.x_grid.d2_up[i] + drift / hp;
                    } else {
                        lo[i] = diff * self.x_grid.d2_lo[i] - drift / hm;
                        di[i] = diff * self.x_grid.d2_di[i] + drift / hm - xi;
                        up[i] = diff * self.x_grid.d2_up[i];
                    }
                } else {
                    lo[i] = drift * self.x_grid.d1_lo[i] + diff * self.x_grid.d2_lo[i];
                    di[i] = drift * self.x_grid.d1_di[i] + diff * self.x_grid.d2_di[i] - xi;
                    up[i] = drift * self.x_grid.d1_up[i] + diff * self.x_grid.d2_up[i];
                }
            }

            // Boundary i = nx - 1 (linear boundary: d_xx = 0, one-sided d_x, reaction -x_{nx-1}).
            let xn = self.x_grid.nodes[nx - 1];
            let driftn = y_bar - model.kappa * xn;
            lo[nx - 1] = driftn * self.x_grid.d1_lo[nx - 1];
            di[nx - 1] = driftn * self.x_grid.d1_di[nx - 1] - xn;

            a1_per_v.push(TridiagOp { lo, di, up });
        }

        (a1_per_v, loc_vol)
    }

    /// Applies `out = A_1 u`.
    fn apply_a1(&self, a1_per_v: &[TridiagOp<T>], u: &[T], out: &mut [T]) {
        let nx = self.x_grid.nodes.len();
        let nv = self.v_grid.nodes.len();
        for (j, op) in a1_per_v.iter().enumerate().take(nv) {
            let base = j * nx;
            out[base] = op.di[0] * u[base] + op.up[0] * u[base + 1];
            for i in 1..nx - 1 {
                out[base + i] = op.lo[i] * u[base + i - 1]
                    + op.di[i] * u[base + i]
                    + op.up[i] * u[base + i + 1];
            }
            out[base + nx - 1] =
                op.lo[nx - 1] * u[base + nx - 2] + op.di[nx - 1] * u[base + nx - 1];
        }
    }

    /// Applies `out = A_2 u`.
    fn apply_a2(&self, u: &[T], out: &mut [T]) {
        let nx = self.x_grid.nodes.len();
        let nv = self.v_grid.nodes.len();
        for i in 0..nx {
            out[i] = self.a2.di[0] * u[i] + self.a2.up[0] * u[nx + i];
        }
        for j in 1..nv - 1 {
            let base = j * nx;
            let lo_j = self.a2.lo[j];
            let di_j = self.a2.di[j];
            let up_j = self.a2.up[j];
            for i in 0..nx {
                out[base + i] =
                    lo_j * u[base - nx + i] + di_j * u[base + i] + up_j * u[base + nx + i];
            }
        }
        let top = (nv - 1) * nx;
        let lo_n = self.a2.lo[nv - 1];
        let di_n = self.a2.di[nv - 1];
        for i in 0..nx {
            out[top + i] = lo_n * u[top - nx + i] + di_n * u[top + i];
        }
    }

    /// Applies `out = A_0 u = rho_xv * eps_v * V * loc_vol(x) * d^2 u / (dx dV)` on interior nodes.
    fn apply_a0(&self, model: &SvCheyetteModel<T>, loc_vol: &[T], u: &[T], out: &mut [T]) {
        let nx = self.x_grid.nodes.len();
        let nv = self.v_grid.nodes.len();
        out.fill(T::zero());
        let rho_eps = model.rho_xv * model.epsilon_v;
        if rho_eps.val().abs() <= 1e-18 && !rho_eps.has_nonzero_derivative_lanes() {
            return;
        }
        for j in 1..nv - 1 {
            let vj = self.v_grid.nodes[j];
            let dv_lo = self.v_grid.d1_lo[j];
            let dv_di = self.v_grid.d1_di[j];
            let dv_up = self.v_grid.d1_up[j];
            let row_m = (j - 1) * nx;
            let row_0 = j * nx;
            let row_p = (j + 1) * nx;
            let rho_eps_v = rho_eps * vj;
            for i in 1..nx - 1 {
                let coeff = rho_eps_v * loc_vol[i];
                let dx_lo = self.x_grid.d1_lo[i];
                let dx_di = self.x_grid.d1_di[i];
                let dx_up = self.x_grid.d1_up[i];

                let du_dx_m =
                    u[row_m + i - 1] * dx_lo + u[row_m + i] * dx_di + u[row_m + i + 1] * dx_up;
                let du_dx_0 =
                    u[row_0 + i - 1] * dx_lo + u[row_0 + i] * dx_di + u[row_0 + i + 1] * dx_up;
                let du_dx_p =
                    u[row_p + i - 1] * dx_lo + u[row_p + i] * dx_di + u[row_p + i + 1] * dx_up;

                out[row_0 + i] = coeff * (du_dx_m * dv_lo + du_dx_0 * dv_di + du_dx_p * dv_up);
            }
        }
    }

    /// Solves `(I - alpha * A_1) out = rhs` along every `V_j` slice via Thomas tridiagonal solver.
    fn solve_x_sweeps(&self, a1_per_v: &[TridiagOp<T>], alpha: f64, rhs: &[T], out: &mut [T]) {
        let nx = self.x_grid.nodes.len();
        let nv = self.v_grid.nodes.len();
        let mut sub = vec![T::zero(); nx - 1];
        let mut diag = vec![T::zero(); nx];
        let mut sup = vec![T::zero(); nx - 1];
        let mut scratch = vec![T::zero(); nx];

        for (j, op) in a1_per_v.iter().enumerate().take(nv) {
            for i in 0..nx {
                diag[i] = T::one() - op.di[i] * alpha;
            }
            for i in 0..nx - 1 {
                sup[i] = -op.up[i] * alpha;
                sub[i] = -op.lo[i + 1] * alpha;
            }
            let base = j * nx;
            solve_tridiagonal(
                &sub,
                &diag,
                &sup,
                &rhs[base..base + nx],
                &mut out[base..base + nx],
                &mut scratch,
            );
        }
    }

    /// Solves `(I - alpha * A_2) out = rhs` along every `x_i` column via Thomas tridiagonal solver.
    fn solve_v_sweeps(&self, alpha: f64, rhs: &[T], out: &mut [T]) {
        let nx = self.x_grid.nodes.len();
        let nv = self.v_grid.nodes.len();
        let mut sub = vec![T::zero(); nv - 1];
        let mut diag = vec![T::zero(); nv];
        let mut sup = vec![T::zero(); nv - 1];
        for j in 0..nv {
            diag[j] = T::one() - self.a2.di[j] * alpha;
        }
        for j in 0..nv - 1 {
            sup[j] = -self.a2.up[j] * alpha;
            sub[j] = -self.a2.lo[j + 1] * alpha;
        }
        let mut col_rhs = vec![T::zero(); nv];
        let mut col_out = vec![T::zero(); nv];
        let mut scratch = vec![T::zero(); nv];
        for i in 0..nx {
            for j in 0..nv {
                col_rhs[j] = rhs[j * nx + i];
            }
            solve_tridiagonal(&sub, &diag, &sup, &col_rhs, &mut col_out, &mut scratch);
            for j in 0..nv {
                out[j * nx + i] = col_out[j];
            }
        }
    }

    /// Advances `u` backward by one Douglas implicit-Euler Rannacher step (`theta = 1.0`).
    fn step_rannacher(&self, model: &SvCheyetteModel<T>, t_mid: f64, dt: f64, u: &mut [T]) {
        let n = u.len();
        let (a1_per_v, loc_vol) = self.build_a1_slices(model, t_mid);
        let mut a0_u = vec![T::zero(); n];
        let mut a1_u = vec![T::zero(); n];
        let mut a2_u = vec![T::zero(); n];
        self.apply_a0(model, &loc_vol, u, &mut a0_u);
        self.apply_a1(&a1_per_v, u, &mut a1_u);
        self.apply_a2(u, &mut a2_u);

        let mut rhs1 = vec![T::zero(); n];
        for k in 0..n {
            // Y_0 - dt * A_1 u = u + dt * (A_0 u + A_2 u)
            rhs1[k] = u[k] + (a0_u[k] + a2_u[k]) * dt;
        }
        let mut y1 = vec![T::zero(); n];
        self.solve_x_sweeps(&a1_per_v, dt, &rhs1, &mut y1);

        let mut rhs2 = vec![T::zero(); n];
        for k in 0..n {
            rhs2[k] = y1[k] - a2_u[k] * dt;
        }
        self.solve_v_sweeps(dt, &rhs2, u);
    }

    /// Advances `u` backward by one full Hundsdorfer-Verwer ADI step `(hv_theta, hv_mu)`.
    fn step_hv(&self, model: &SvCheyetteModel<T>, t_mid: f64, dt: f64, u: &mut [T]) {
        let n = u.len();
        let (a1_per_v, loc_vol) = self.build_a1_slices(model, t_mid);
        let mut a0_u = vec![T::zero(); n];
        let mut a1_u = vec![T::zero(); n];
        let mut a2_u = vec![T::zero(); n];
        self.apply_a0(model, &loc_vol, u, &mut a0_u);
        self.apply_a1(&a1_per_v, u, &mut a1_u);
        self.apply_a2(u, &mut a2_u);

        let theta_dt = self.hv_theta * dt;
        let mut y0 = vec![T::zero(); n];
        let mut rhs1 = vec![T::zero(); n];
        for k in 0..n {
            y0[k] = u[k] + (a0_u[k] + a1_u[k] + a2_u[k]) * dt;
            rhs1[k] = y0[k] - a1_u[k] * theta_dt;
        }
        let mut y1 = vec![T::zero(); n];
        self.solve_x_sweeps(&a1_per_v, theta_dt, &rhs1, &mut y1);

        let mut rhs2 = vec![T::zero(); n];
        for k in 0..n {
            rhs2[k] = y1[k] - a2_u[k] * theta_dt;
        }
        let mut y2 = vec![T::zero(); n];
        self.solve_v_sweeps(theta_dt, &rhs2, &mut y2);

        // Corrector stage (mu = 0.5).
        let mut diff = vec![T::zero(); n];
        for k in 0..n {
            diff[k] = y2[k] - u[k];
        }
        let mut a0_d = vec![T::zero(); n];
        let mut a1_d = vec![T::zero(); n];
        let mut a2_d = vec![T::zero(); n];
        self.apply_a0(model, &loc_vol, &diff, &mut a0_d);
        self.apply_a1(&a1_per_v, &diff, &mut a1_d);
        self.apply_a2(&diff, &mut a2_d);

        let mu_dt = self.hv_mu * dt;
        let mut rhs3 = vec![T::zero(); n];
        for k in 0..n {
            let y0_tilde = y0[k] + (a0_d[k] + a1_d[k] + a2_d[k]) * mu_dt;
            let a1_y2 = a1_u[k] + a1_d[k];
            rhs3[k] = y0_tilde - a1_y2 * theta_dt;
        }
        let mut y1_tilde = vec![T::zero(); n];
        self.solve_x_sweeps(&a1_per_v, theta_dt, &rhs3, &mut y1_tilde);

        let mut rhs4 = vec![T::zero(); n];
        for k in 0..n {
            let a2_y2 = a2_u[k] + a2_d[k];
            rhs4[k] = y1_tilde[k] - a2_y2 * theta_dt;
        }
        self.solve_v_sweeps(theta_dt, &rhs4, u);
    }

    /// Interpolates the 2D grid at `(x = 0, V = v0)` using 3-point Lagrange interpolation in both axes,
    /// keeping `<T: Real>` derivative lanes with respect to `v0` live.
    fn eval_at_origin(&self, u: &[T], v0: T) -> T {
        let wx = interp_weights_1d_ad(&self.x_grid.nodes, T::zero());
        let wv = interp_weights_1d_ad(&self.v_grid.nodes, v0);
        let mut acc = T::zero();
        for &(j, wj) in &wv {
            for &(i, wi) in &wx {
                acc += u[self.idx(i, j)] * (wi * wj);
            }
        }
        acc
    }

    /// Evolves a single terminal grid backward across `[0, horizon]` without intermediate exercise.
    fn evolve_european(&self, model: &SvCheyetteModel<T>, time_grid: &[f64], u: &mut [T]) {
        let mut damping_left = self.rannacher_steps;
        for step in (0..time_grid.len() - 1).rev() {
            let t0 = time_grid[step];
            let t1 = time_grid[step + 1];
            let dt = t1 - t0;
            if dt <= 1e-14 {
                continue;
            }
            if damping_left > 0 {
                let half_dt = 0.5 * dt;
                self.step_rannacher(model, t1 - 0.5 * half_dt, half_dt, u);
                self.step_rannacher(model, t0 + 0.5 * half_dt, half_dt, u);
                damping_left -= 1;
            } else {
                self.step_hv(model, 0.5 * (t0 + t1), dt, u);
            }
        }
    }
}

/// Builds a time grid on `[0, end_time]` containing all mandatory knots (exercise dates + model pillars).
fn build_time_grid(
    end_time: f64,
    mandatory: &[f64],
    steps_per_year: usize,
    min_steps: usize,
) -> Vec<f64> {
    let mut knots = Vec::with_capacity(mandatory.len() + 2);
    knots.push(0.0);
    for &t in mandatory {
        if t.is_finite() && t > 1e-12 && t < end_time - 1e-12 {
            knots.push(t);
        }
    }
    knots.push(end_time);
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * end_time.max(1.0));

    let target_steps = ((end_time * steps_per_year as f64).ceil() as usize).max(min_steps);
    let dt_max = end_time / target_steps as f64;
    let mut grid = Vec::with_capacity(target_steps + knots.len() + 1);
    grid.push(0.0);
    for w in knots.windows(2) {
        let span = w[1] - w[0];
        if span <= 1e-14 {
            continue;
        }
        let n_sub = ((span / dt_max) - 1e-11).ceil().max(1.0) as usize;
        let sub_dt = span / n_sub as f64;
        for s in 1..n_sub {
            grid.push(w[0] + s as f64 * sub_dt);
        }
        grid.push(w[1]);
    }
    grid
}

/// Co-terminal Bermudan swaption specification (also supports single-exercise European swaptions).
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteBermudanSpec<T: Real = f64> {
    pub notional: T,
    /// Strictly increasing positive exercise times `0 < T_{e,1} < ... < T_{e,L}`.
    pub exercise_times: Vec<f64>,
    /// Underlying swap schedule `T_0 < T_1 < ... < T_m`; exercising at `T_{e,l}` enters the
    /// remaining swap tail starting at the first `T_s >= T_{e,l} - 1e-12`.
    pub swap_times: Vec<f64>,
    pub strike: T,
    pub is_payer: bool,
}

impl<T: Real> SvCheyetteBermudanSpec<T> {
    fn validate(&self) -> Result<Vec<usize>, RatesError> {
        if !self.notional.all_lanes_finite()
            || self.notional.val() <= 0.0
            || !self.strike.all_lanes_finite()
            || self.exercise_times.is_empty()
            || self
                .exercise_times
                .iter()
                .any(|t| !t.is_finite() || *t <= 0.0)
            || self.exercise_times.windows(2).any(|w| w[1] <= w[0])
            || self.swap_times.len() < 2
            || self.swap_times.iter().any(|t| !t.is_finite())
            || self.swap_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(RatesError::InvalidInput(
                "invalid SvCheyetteBermudanSpec".into(),
            ));
        }
        let mut start_indices = Vec::with_capacity(self.exercise_times.len());
        let last_swap = *self.swap_times.last().unwrap();
        for &te in &self.exercise_times {
            let s_idx = self
                .swap_times
                .iter()
                .position(|&ts| ts >= te - 1e-12)
                .ok_or_else(|| {
                    RatesError::InvalidInput(
                        "exercise time occurs after final swap payment date".into(),
                    )
                })?;
            if s_idx + 1 >= self.swap_times.len() || self.swap_times[s_idx] >= last_swap - 1e-12 {
                return Err(RatesError::InvalidInput(
                    "exercise time leaves no remaining swap accrual periods".into(),
                ));
            }
            start_indices.push(s_idx);
        }
        Ok(start_indices)
    }
}

/// Valuation report from [`price_sv_cheyette_bermudan_adi`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyetteBermudanAdiReport<T: Real = f64> {
    pub price: T,
    pub n_x: usize,
    pub n_v: usize,
    pub n_time_steps: usize,
}

/// Evaluates curve-deflated immediate exercise payoff `P(0, t_ex) * E_l(x)` at `(t_ex, x, y_bar)`.
#[allow(clippy::too_many_arguments)]
fn deflated_swap_exercise_payoff<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    t_ex: f64,
    swap_tail: &[f64],
    notional: T,
    strike: T,
    is_payer: bool,
    x: f64,
    y_bar: T,
) -> T {
    let g0 = model.g_factor(t_ex, swap_tail[0]);
    let p_tilde_0 = curve.discount_factor(swap_tail[0]) * (-g0 * x - g0 * g0 * y_bar * 0.5).exp();
    let mut ann_tilde = T::zero();
    let mut p_tilde_m = p_tilde_0;
    for w in swap_tail.windows(2) {
        let tau = w[1] - w[0];
        let gj = model.g_factor(t_ex, w[1]);
        let pt = curve.discount_factor(w[1]) * (-gj * x - gj * gj * y_bar * 0.5).exp();
        ann_tilde += pt * tau;
        p_tilde_m = pt;
    }
    let raw = p_tilde_0 - p_tilde_m - strike * ann_tilde;
    let signed = if is_payer { raw } else { -raw };
    notional * signed.max_val(T::zero())
}

/// Prices a European or co-terminal Bermudan swaption under [`SvCheyetteModel`] via the
/// 2D `(x, V)` Hundsdorfer-Verwer ADI PDE solver with Rannacher damping and deterministic
/// `y_bar(t)` closure, generically over `T: Real`.
pub fn price_sv_cheyette_bermudan_adi<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    spec: &SvCheyetteBermudanSpec<T>,
    cfg: &SvCheyetteAdiConfig,
) -> Result<SvCheyetteBermudanAdiReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        let start_indices = spec.validate()?;
        let horizon = *spec.exercise_times.last().unwrap();

        let mut mandatory: Vec<f64> = spec.exercise_times.clone();
        for p in &model.pillars {
            if p.time < horizon {
                mandatory.push(p.time);
            }
        }
        let time_grid = build_time_grid(
            horizon,
            &mandatory,
            cfg.time_steps_per_year,
            cfg.min_time_steps,
        );
        let solver = SvCheyetteAdiSolver::new(model, horizon, cfg)?;
        let nx = solver.x_grid.nodes.len();
        let nv = solver.v_grid.nodes.len();
        let mut u = vec![T::zero(); nx * nv];

        // Map each exercise date onto its exact time-grid index.
        let mut ex_at_step: Vec<Option<usize>> = vec![None; time_grid.len()];
        for (ex_idx, &te) in spec.exercise_times.iter().enumerate() {
            let grid_idx = time_grid
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| (*a - te).abs().total_cmp(&(*b - te).abs()))
                .map(|(idx, _)| idx)
                .unwrap();
            ex_at_step[grid_idx] = Some(ex_idx);
        }

        // Terminal payoff at final exercise date T_{e,L}.
        let last_ex = spec.exercise_times.len() - 1;
        let last_tail = &spec.swap_times[start_indices[last_ex]..];
        let y_last = model.deterministic_y_bar(horizon);
        for i in 0..nx {
            let pay_i = deflated_swap_exercise_payoff(
                model,
                curve,
                horizon,
                last_tail,
                spec.notional,
                spec.strike,
                spec.is_payer,
                solver.x_grid.nodes[i],
                y_last,
            );
            for j in 0..nv {
                u[solver.idx(i, j)] = pay_i;
            }
        }

        let mut damping_left = solver.rannacher_steps;
        for step in (0..time_grid.len() - 1).rev() {
            let t0 = time_grid[step];
            let t1 = time_grid[step + 1];
            let dt = t1 - t0;
            if dt > 1e-14 {
                if damping_left > 0 {
                    let half_dt = 0.5 * dt;
                    solver.step_rannacher(model, t1 - 0.5 * half_dt, half_dt, &mut u);
                    solver.step_rannacher(model, t0 + 0.5 * half_dt, half_dt, &mut u);
                    damping_left -= 1;
                } else {
                    solver.step_hv(model, 0.5 * (t0 + t1), dt, &mut u);
                }
            }

            if let Some(ex_idx) = ex_at_step[step]
                && ex_idx < last_ex
            {
                let te = spec.exercise_times[ex_idx];
                let tail = &spec.swap_times[start_indices[ex_idx]..];
                let y_ex = model.deterministic_y_bar(te);
                for i in 0..nx {
                    let pay_i = deflated_swap_exercise_payoff(
                        model,
                        curve,
                        te,
                        tail,
                        spec.notional,
                        spec.strike,
                        spec.is_payer,
                        solver.x_grid.nodes[i],
                        y_ex,
                    );
                    for j in 0..nv {
                        let idx = solver.idx(i, j);
                        u[idx] = u[idx].max_val(pay_i);
                    }
                }
                damping_left = solver.rannacher_steps;
            }
        }

        let price = solver.eval_at_origin(&u, model.v0);
        if !price.all_lanes_finite() {
            return Err(RatesError::InvalidInput(
                "non-finite SV-Cheyette 2D HV-ADI Bermudan swaption price".into(),
            ));
        }
        Ok(SvCheyetteBermudanAdiReport {
            price,
            n_x: nx,
            n_v: nv,
            n_time_steps: time_grid.len() - 1,
        })
    })
}

// ---------------------------------------------------------------------------
// 5. Live Forward-Smile CMS Convexity Adjustment & CMS-Spread Option Engine
// ---------------------------------------------------------------------------

/// Specification for a live forward-smile single-rate CMS or CMS-spread coupon & option
/// paying at `payment_time >= fixing_time` on `Z = gearing_1 * S_1 - gearing_2 * S_2 + margin`.
#[derive(Clone, Debug, PartialEq)]
pub struct SvCheyetteCmsSpec<T: Real = f64> {
    pub notional: T,
    pub fixing_time: f64,
    pub payment_time: f64,
    pub accrual_factor: f64,
    pub swap_times_1: Vec<f64>,
    pub swap_times_2: Option<Vec<f64>>,
    pub gearing_1: T,
    pub gearing_2: T,
    pub margin: T,
    pub strike: T,
    pub is_cap: bool,
}

impl<T: Real> SvCheyetteCmsSpec<T> {
    /// Convenience constructor for a single-rate CMS coupon / caplet / floorlet.
    pub fn single_rate(
        notional: T,
        fixing_time: f64,
        payment_time: f64,
        accrual_factor: f64,
        swap_times: Vec<f64>,
        strike: T,
        is_cap: bool,
    ) -> Self {
        Self {
            notional,
            fixing_time,
            payment_time,
            accrual_factor,
            swap_times_1: swap_times,
            swap_times_2: None,
            gearing_1: T::one(),
            gearing_2: T::zero(),
            margin: T::zero(),
            strike,
            is_cap,
        }
    }

    fn validate(&self) -> Result<(), RatesError> {
        if ![
            self.notional,
            self.gearing_1,
            self.gearing_2,
            self.margin,
            self.strike,
        ]
        .iter()
        .all(Real::all_lanes_finite)
            || self.notional.val() <= 0.0
            || !self.fixing_time.is_finite()
            || self.fixing_time <= 0.0
            || !self.payment_time.is_finite()
            || self.payment_time < self.fixing_time - 1e-12
            || !self.accrual_factor.is_finite()
            || self.accrual_factor <= 0.0
        {
            return Err(RatesError::InvalidInput(
                "invalid SvCheyetteCmsSpec scalar or date inputs".into(),
            ));
        }
        validate_swap_schedule(self.fixing_time, &self.swap_times_1)?;
        if let Some(ref st2) = self.swap_times_2 {
            validate_swap_schedule(self.fixing_time, st2)?;
        }
        Ok(())
    }
}

/// Valuation report from [`price_sv_cheyette_cms_and_spread`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SvCheyetteCmsReport<T: Real = f64> {
    pub forward_swap_rate_1: T,
    pub forward_swap_rate_2: Option<T>,
    pub cms_expected_rate_1: T,
    pub cms_expected_rate_2: Option<T>,
    pub convexity_adjustment_1: T,
    pub convexity_adjustment_2: Option<T>,
    pub cms_coupon_pv: T,
    pub option_pv: T,
    pub caplet_pv: T,
    pub floorlet_pv: T,
    pub discount_factor_pay: T,
}

/// Prices a live forward-smile single-rate CMS coupon/option or CMS-spread coupon/option
/// (`gearing_1 * S_1 - gearing_2 * S_2 + margin`) under [`SvCheyetteModel`] via the 2D `(x, V)`
/// Hundsdorfer-Verwer ADI PDE solver with payment-bond martingale normalization, generically over `T: Real`.
pub fn price_sv_cheyette_cms_and_spread<T: Real, C: YieldTermStructure<T>>(
    model: &SvCheyetteModel<T>,
    curve: &C,
    spec: &SvCheyetteCmsSpec<T>,
    cfg: &SvCheyetteAdiConfig,
) -> Result<SvCheyetteCmsReport<T>, RatesError> {
    TapeScope::rollback_on_err(|| {
        model.validate()?;
        spec.validate()?;

        let tf = spec.fixing_time;
        let tp = spec.payment_time;
        let p0_tp = curve.discount_factor(tp);
        if !p0_tp.all_lanes_finite() || p0_tp.val() <= 0.0 {
            return Err(RatesError::InvalidInput(
                "non-positive payment discount factor in CMS pricing".into(),
            ));
        }
        let (s0_1, _) =
            model.swap_rate_and_annuity(curve, 0.0, &spec.swap_times_1, T::zero(), T::zero())?;
        let s0_2 = if let Some(ref st2) = spec.swap_times_2 {
            Some(
                model
                    .swap_rate_and_annuity(curve, 0.0, st2, T::zero(), T::zero())?
                    .0,
            )
        } else {
            None
        };

        let mut mandatory: Vec<f64> = model
            .pillars
            .iter()
            .map(|p| p.time)
            .filter(|&t| t < tf)
            .collect();
        mandatory.push(tf);
        let time_grid =
            build_time_grid(tf, &mandatory, cfg.time_steps_per_year, cfg.min_time_steps);
        let solver = SvCheyetteAdiSolver::new(model, tf, cfg)?;
        let nx = solver.x_grid.nodes.len();
        let nv = solver.v_grid.nodes.len();
        let n_tot = nx * nv;

        let y_tf = model.deterministic_y_bar(tf);
        let g_pay = model.g_factor(tf, tp);

        // Precompute terminal curve-deflated payment bond P_tilde(tf, tp; x, y_bar) and swap rates S_1, S_2 on x_grid.
        let mut u_bond = vec![T::zero(); n_tot];
        let mut u_s1 = vec![T::zero(); n_tot];
        let mut u_s2 = spec.swap_times_2.as_ref().map(|_| vec![T::zero(); n_tot]);
        let mut u_cap = vec![T::zero(); n_tot];
        let mut u_flr = vec![T::zero(); n_tot];

        let eval_swap_at_x = |swap_times: &[f64], xi: f64| -> T {
            let g0 = model.g_factor(tf, swap_times[0]);
            let p0 = curve.discount_factor(swap_times[0]) * (-g0 * xi - g0 * g0 * y_tf * 0.5).exp();
            let mut ann = T::zero();
            let mut pm = p0;
            for w in swap_times.windows(2) {
                let tau = w[1] - w[0];
                let gj = model.g_factor(tf, w[1]);
                let pj = curve.discount_factor(w[1]) * (-gj * xi - gj * gj * y_tf * 0.5).exp();
                ann += pj * tau;
                pm = pj;
            }
            (p0 - pm) / ann
        };

        for i in 0..nx {
            let xi = solver.x_grid.nodes[i];
            let p_pay_tilde = p0_tp * (-g_pay * xi - g_pay * g_pay * y_tf * 0.5).exp();
            let r1 = eval_swap_at_x(&spec.swap_times_1, xi);
            let r2 = spec
                .swap_times_2
                .as_ref()
                .map(|st2| eval_swap_at_x(st2, xi));
            let index_rate = match r2 {
                Some(v2) => spec.gearing_1 * r1 - spec.gearing_2 * v2 + spec.margin,
                None => spec.gearing_1 * r1 + spec.margin,
            };
            let cap_pay = p_pay_tilde * (index_rate - spec.strike).max_val(T::zero());
            let flr_pay = p_pay_tilde * (spec.strike - index_rate).max_val(T::zero());

            for j in 0..nv {
                let idx = solver.idx(i, j);
                u_bond[idx] = p_pay_tilde;
                u_s1[idx] = p_pay_tilde * r1;
                if let (Some(buf2), Some(v2)) = (u_s2.as_mut(), r2) {
                    buf2[idx] = p_pay_tilde * v2;
                }
                u_cap[idx] = cap_pay;
                u_flr[idx] = flr_pay;
            }
        }

        solver.evolve_european(model, &time_grid, &mut u_bond);
        solver.evolve_european(model, &time_grid, &mut u_s1);
        if let Some(buf2) = u_s2.as_mut() {
            solver.evolve_european(model, &time_grid, buf2);
        }
        solver.evolve_european(model, &time_grid, &mut u_cap);
        solver.evolve_european(model, &time_grid, &mut u_flr);

        let v0 = model.v0;
        let pde_bond = solver.eval_at_origin(&u_bond, v0);
        if !pde_bond.all_lanes_finite() || pde_bond.val() <= 1e-15 {
            return Err(RatesError::InvalidInput(
                "degenerate payment bond PV in SV-Cheyette CMS PDE".into(),
            ));
        }
        // Payment-bond martingale normalization enforces E^{T_p}[1] == 1 and exact put-call parity.
        let norm_scale = p0_tp / pde_bond;
        let cms_expected_rate_1 = solver.eval_at_origin(&u_s1, v0) / pde_bond;
        let cms_expected_rate_2 = u_s2
            .as_ref()
            .map(|buf2| solver.eval_at_origin(buf2, v0) / pde_bond);
        let convexity_adjustment_1 = cms_expected_rate_1 - s0_1;
        let convexity_adjustment_2 = cms_expected_rate_2.zip(s0_2).map(|(e2, f2)| e2 - f2);

        let expected_index = match cms_expected_rate_2 {
            Some(e2) => spec.gearing_1 * cms_expected_rate_1 - spec.gearing_2 * e2 + spec.margin,
            None => spec.gearing_1 * cms_expected_rate_1 + spec.margin,
        };
        let scale = spec.notional * spec.accrual_factor;
        let cms_coupon_pv = scale * p0_tp * expected_index;
        let caplet_pv = scale * solver.eval_at_origin(&u_cap, v0) * norm_scale;
        let floorlet_pv = scale * solver.eval_at_origin(&u_flr, v0) * norm_scale;
        let option_pv = if spec.is_cap { caplet_pv } else { floorlet_pv };

        if ![
            cms_expected_rate_1,
            convexity_adjustment_1,
            cms_coupon_pv,
            caplet_pv,
            floorlet_pv,
        ]
        .iter()
        .all(Real::all_lanes_finite)
        {
            return Err(RatesError::InvalidInput(
                "non-finite output in price_sv_cheyette_cms_and_spread".into(),
            ));
        }

        Ok(SvCheyetteCmsReport {
            forward_swap_rate_1: s0_1,
            forward_swap_rate_2: s0_2,
            cms_expected_rate_1,
            cms_expected_rate_2,
            convexity_adjustment_1,
            convexity_adjustment_2,
            cms_coupon_pv,
            option_pv,
            caplet_pv,
            floorlet_pv,
            discount_factor_pay: p0_tp,
        })
    })
}
