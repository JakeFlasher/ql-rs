//! 2-Factor Displaced-Skew Stochastic-Volatility Quasi-Gaussian (`2F-SV-Cheyette`)
//! engine for European swaption smiles, CMS-spread options, Bermudan callable CMS
//! steepeners, and co-terminal / mid-curve Bermudan swaptions
//! (Andersen & Piterbarg 2010, Vol. II Ch. 13–14 & Vol. III Ch. 19–20).
//!
//! # State Dynamics (Dual-Curve OIS Measure $\mathbb{Q}^d$)
//! With OIS short rate $r^d(t) = f^d(0, t) + x_{1,t} + x_{2,t}$, two distinct mean
//! reversions $0 < \kappa_1 < \kappa_2$, symmetric $2 \times 2$ auxiliary state
//! $Y_t = \begin{pmatrix} y_{11,t} & y_{12,t} \\ y_{12,t} & y_{22,t} \end{pmatrix}$,
//! and CIR stochastic variance $V_t$ ($V_0 = v_0 > 0$):
//! - $dx_{i,t} = \left(\sum_{j=1}^2 Y_{ij,t} - \kappa_i x_{i,t}\right) dt + \sqrt{V_t}\,\Sigma_i(t, \mathbf{x}_t)\,dW_t^{(i)}$,
//!   $\Sigma_i(t, \mathbf{x}) = \sigma_i(t)\left(1 + b_{i1}(t) x_1 + b_{i2}(t) x_2\right)$,
//! - $dY_{ij,t} = \left(V_t \rho_{ij} \Sigma_i \Sigma_j - (\kappa_i + \kappa_j) Y_{ij,t}\right) dt$,
//! - $dV_t = \theta_v (1 - V_t)\,dt + \varepsilon_v \sqrt{V_t}\,dW_t^V$,
//! - $3 \times 3$ PSD correlation matrix $(\rho_{12}, \rho_{1V}, \rho_{2V})$.
//!
//! # Exact Affine Bond Reconstruction & Deterministic Dual-Curve Basis
//! $$P^d(t, T; \mathbf{x}_t, Y_t) = \frac{P^d(0, T)}{P^d(0, t)}
//! \exp\!\left(-\mathbf{G}(t, T)^\top \mathbf{x}_t - \frac{1}{2}\mathbf{G}(t, T)^\top Y_t \mathbf{G}(t, T)\right),$$
//!
//! where $G_i(t, T) = (1 - e^{-\kappa_i (T - t)}) / \kappa_i$, and forward-curve
//! bonds preserve deterministic multiplicative basis ratios
//! $\beta_j = \frac{P^f(0, T_{j-1}) P^d(0, T_j)}{P^f(0, T_j) P^d(0, T_{j-1})}$.

use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use thiserror::Error;

pub mod adi_and_lsmc;
pub mod calibration_ift;
pub mod projection_riccati;
pub mod simd_aad;
pub mod simd_qe_mc;
pub use adi_and_lsmc::*;
pub use calibration_ift::*;
pub use projection_riccati::*;
pub use simd_aad::*;
pub use simd_qe_mc::*;

pub(super) type Jet1<T> = crate::jet::Jet1<T, false>;

/// Typed error contract for all `2F-SV-Cheyette` valuation, calibration, ADI, and MC APIs.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum Qg2fSvError {
    #[error("invalid 2F-SV-Cheyette parameter: {0}")]
    InvalidParameter(&'static str),
    #[error(
        "non-PSD 3x3 correlation matrix (rho_12={rho_12:.6}, rho_1v={rho_1v:.6}, rho_2v={rho_2v:.6}, det={determinant:.3e})"
    )]
    NonPsdCorrelation {
        rho_12: f64,
        rho_1v: f64,
        rho_2v: f64,
        determinant: f64,
    },
    #[error("invalid schedule: {0}")]
    InvalidSchedule(&'static str),
    #[error("invalid discount factor: {0}")]
    InvalidDiscountFactor(&'static str),
    #[error("work safety limit exceeded: {0}")]
    WorkLimitExceeded(String),
    #[error("numerical failure: {0}")]
    NumericalFailure(String),
    #[error("calibration failed: {0}")]
    CalibrationFailed(String),
}

// ---------------------------------------------------------------------------
// Internal complex & smooth special-function helpers over generic `T: Real`
// ---------------------------------------------------------------------------

#[derive(Copy, Clone, Debug, PartialEq)]
pub(super) struct Cplx<T: Real> {
    pub(super) re: T,
    pub(super) im: T,
}

impl<T: Real> Cplx<T> {
    #[inline]
    pub(super) fn zero() -> Self {
        Self {
            re: T::zero(),
            im: T::zero(),
        }
    }

    #[inline]
    pub(super) fn one() -> Self {
        Self {
            re: T::one(),
            im: T::zero(),
        }
    }

    #[inline]
    pub(super) fn from_real(re: T) -> Self {
        Self { re, im: T::zero() }
    }

    #[inline]
    pub(super) fn new(re: T, im: T) -> Self {
        Self { re, im }
    }

    #[inline]
    pub(super) fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    #[inline]
    pub(super) fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    #[inline]
    pub(super) fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    #[inline]
    pub(super) fn scale(self, s: T) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub(super) fn scale_f64(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    fn norm_sq(self) -> T {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub(super) fn primal_norm_sq(self) -> f64 {
        let r = self.re.val();
        let i = self.im.val();
        r * r + i * i
    }

    #[inline]
    pub(super) fn div(self, rhs: Self) -> Self {
        let den = rhs.norm_sq();
        Self {
            re: (self.re * rhs.re + self.im * rhs.im) / den,
            im: (self.im * rhs.re - self.re * rhs.im) / den,
        }
    }

    #[inline]
    pub(super) fn exp(self) -> Self {
        let r = self.re.exp();
        Self {
            re: r * self.im.cos(),
            im: r * self.im.sin(),
        }
    }

    #[inline]
    pub(super) fn expm1(self) -> Self {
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

    #[inline]
    pub(super) fn sqrt_cut_plane(self) -> Self {
        let r = self.norm_sq().sqrt();
        let w_re = ((r + self.re) * 0.5).sqrt();
        let w_im = self.im / (w_re * 2.0);
        Self { re: w_re, im: w_im }
    }

    #[inline]
    pub(super) fn sqrt_right_half(self) -> Self {
        let r = self.norm_sq().sqrt();
        if self.re.val() >= 0.0 {
            let w_re = ((r + self.re) * 0.5).sqrt();
            let w_im = self.im / (w_re * 2.0);
            Self { re: w_re, im: w_im }
        } else {
            let sgn = if self.im.val() >= 0.0 { 1.0 } else { -1.0 };
            let w_im = ((r - self.re) * 0.5).sqrt() * sgn;
            let w_re = self.im / (w_im * 2.0);
            Self { re: w_re, im: w_im }
        }
    }

    #[inline]
    fn ln_cut_plane(self) -> Self {
        let r2 = self.norm_sq();
        let r = r2.sqrt();
        let arg = (self.im / (r + self.re)).atan() * 2.0;
        Self {
            re: r2.ln() * 0.5,
            im: arg,
        }
    }
}

#[inline]
pub(super) fn cplx_decay_ratio<T: Real>(z: Cplx<T>) -> Cplx<T> {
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

#[inline]
pub(super) fn cplx_log1p_over_x<T: Real>(w: Cplx<T>) -> Cplx<T> {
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

/// Evaluates `(x - 1 + exp(-x)) / x^2` smoothly across `x = 0`.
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

/// Evaluates `G(t, T) = (1 - exp(-kappa * tau)) / kappa` smoothly at `kappa * tau -> 0`.
#[inline]
pub(crate) fn qg_g<T: Real>(kappa: T, tau: f64) -> T {
    if tau <= 0.0 {
        return T::zero();
    }
    real_decay_ratio(kappa * tau) * tau
}

/// Smoothly evaluates the displaced-Black call (`E[(S - K)_+]`) or put (`E[(K - S)_+]`)
/// for `dS = sigma * (1 + alpha * (S - S0)) dW` with total normal std `sig_tot` across all `alpha in R`.
pub(super) fn displaced_black_option<T: Real>(
    s0: T,
    strike: T,
    sig_tot: T,
    alpha: T,
    is_call: bool,
) -> T {
    let diff = s0 - strike;
    if sig_tot.val() <= 1e-15 {
        return if is_call {
            diff.max_val(T::zero())
        } else {
            (-diff).max_val(T::zero())
        };
    }
    let dk = strike - s0;
    let kf = T::one() + alpha * dk;
    if kf.val() <= 0.0 {
        return if is_call {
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

    if is_call {
        ratio_term + diff * d_minus.norm_cdf()
    } else {
        ratio_term + (-diff) * (-d_minus).norm_cdf()
    }
}

/// 7-point probabilists' Gauss-Hermite nodes and weights for standard normal `Z ~ N(0, 1)`.
pub(super) const GH7_Z: [f64; 7] = [
    -3.750_439_717_725_742_3,
    -2.366_759_410_734_541,
    -1.154_405_394_739_968_1,
    0.0,
    1.154_405_394_739_968_1,
    2.366_759_410_734_541,
    3.750_439_717_725_742_3,
];
pub(super) const GH7_W: [f64; 7] = [
    5.482_688_559_722_285e-4,
    3.075_712_396_758_589e-2,
    2.401_231_786_050_128_5e-1,
    4.571_428_571_428_571_3e-1,
    2.401_231_786_050_128_5e-1,
    3.075_712_396_758_589e-2,
    5.482_688_559_722_285e-4,
];

/// Wrapper lifting a primal `f64` yield curve into any constant AD scalar `S: Real`.
pub(super) struct PrimalCurveRef<'a, C: YieldTermStructure<T> + ?Sized, T: Real> {
    pub(super) curve: &'a C,
    pub(super) _marker: std::marker::PhantomData<T>,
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

/// Curve adapter lifting a `<T: Real>` yield curve into constant `Jet1<T>` discount factors.
pub(super) struct JetCurve<'a, T: Real, C: YieldTermStructure<T> + ?Sized> {
    pub(super) inner: &'a C,
    pub(super) _marker: std::marker::PhantomData<T>,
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

#[inline]
pub(crate) fn checked_df<T: Real, C: YieldTermStructure<T> + ?Sized>(
    curve: &C,
    t: f64,
    label: &'static str,
) -> Result<T, Qg2fSvError> {
    if !t.is_finite() || t < 0.0 {
        return Err(Qg2fSvError::InvalidSchedule(label));
    }
    let df = curve.discount_factor(t);
    if !df.all_lanes_finite() || df.val() <= 0.0 {
        return Err(Qg2fSvError::InvalidDiscountFactor(label));
    }
    Ok(df)
}

pub(crate) fn validate_swap_schedule(min_time: f64, swap_times: &[f64]) -> Result<(), Qg2fSvError> {
    if !min_time.is_finite()
        || min_time < 0.0
        || swap_times.len() < 2
        || swap_times.iter().any(|t| !t.is_finite())
        || swap_times.windows(2).any(|w| w[1] <= w[0])
        || swap_times[0] < min_time - 1e-12
    {
        return Err(Qg2fSvError::InvalidSchedule(
            "swap_times must be finite, strictly increasing, length >= 2, and start >= fixing/expiry",
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. 2F-SV-Cheyette Model Specification, Lyapunov Closure & Affine Bonds
// ---------------------------------------------------------------------------

/// Piecewise-constant volatility & displaced-skew pillar active on `(t_{k-1}, t_k]`.
///
/// Local volatilities are
/// $\Sigma_1(t, \mathbf{x}) = \sigma_1(t)(1 + b_{11} x_1 + b_{12} x_2)$ and
/// $\Sigma_2(t, \mathbf{x}) = \sigma_2(t)(1 + b_{21} x_1 + b_{22} x_2)$.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvPillar<T: Real = f64> {
    pub time: f64,
    pub sigma_1: T,
    pub sigma_2: T,
    pub b_11: T,
    pub b_12: T,
    pub b_21: T,
    pub b_22: T,
}

impl<T: Real> Qg2fSvPillar<T> {
    /// Creates a pillar with diagonal skews `(b_11, b_22)` and zero cross-skews.
    pub fn diagonal(time: f64, sigma_1: T, sigma_2: T, b_11: T, b_22: T) -> Self {
        Self {
            time,
            sigma_1,
            sigma_2,
            b_11,
            b_12: T::zero(),
            b_21: T::zero(),
            b_22,
        }
    }

    /// Creates a pure Gaussian (zero-skew) pillar.
    pub fn gaussian(time: f64, sigma_1: T, sigma_2: T) -> Self {
        Self::diagonal(time, sigma_1, sigma_2, T::zero(), T::zero())
    }
}

/// 2-Factor Displaced-Skew Stochastic-Volatility Quasi-Gaussian (`2F-SV-Cheyette`) model.
#[derive(Clone, Debug, PartialEq)]
pub struct Qg2fSvModel<T: Real = f64> {
    /// Slow factor mean reversion `kappa_1 > 0` (`0 < kappa_1 < kappa_2`).
    pub kappa_1: T,
    /// Fast factor mean reversion `kappa_2 > kappa_1`.
    pub kappa_2: T,
    /// CIR stochastic variance mean-reversion speed `theta_v > 0`.
    pub theta_v: T,
    /// CIR vol-of-vol `epsilon_v >= 0` (`0` recovers deterministic 2F local-vol / G2++).
    pub epsilon_v: T,
    /// Instantaneous correlation between factor-1 and factor-2 Brownian motions.
    pub rho_12: T,
    /// Instantaneous correlation between factor-1 and CIR variance Brownian motions.
    pub rho_1v: T,
    /// Instantaneous correlation between factor-2 and CIR variance Brownian motions.
    pub rho_2v: T,
    /// Initial stochastic variance level `V_0 = v0 > 0` (typically `1.0`).
    pub v0: T,
    /// Strictly increasing piecewise-constant volatility & displaced-skew pillars.
    pub pillars: Vec<Qg2fSvPillar<T>>,
}

/// Exact swap rate, annuity, 2D gradient $\mathbf{q}_a = \nabla_{\mathbf{x}} S_a(\mathbf{0})$,
/// 2D Hessian $H_a = \nabla_{\mathbf{x}}^2 S_a(\mathbf{0})$, and annuity loading vector.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Qg2fSvSwapDerivatives<T: Real = f64> {
    pub forward_swap_rate: T,
    pub annuity: T,
    pub gradient_q: [T; 2],
    pub hessian_h: [[T; 2]; 2],
    pub annuity_loading_g_bar: [T; 2],
}

/// Deterministic dual-curve floating leg & annuity representation for a swap schedule.
pub(crate) struct DualCurveSwapLegs<T: Real> {
    /// Floating-leg bond weights `c_k^fl` on `swap_times[0..=m]`.
    pub(crate) float_coeffs: Vec<T>,
    /// Fixed-leg accrual weights `a_k` (`a_0 = 0`, `a_k = swap_times[k] - swap_times[k-1]`).
    pub(crate) annuity_weights: Vec<f64>,
    /// Initial OIS discount factors `P^d(0, T_k)`.
    pub(crate) p0_d: Vec<T>,
}

impl<T: Real> DualCurveSwapLegs<T> {
    pub(crate) fn build<D: YieldTermStructure<T> + ?Sized, F: YieldTermStructure<T> + ?Sized>(
        discount_curve: &D,
        forward_curve: &F,
        swap_times: &[f64],
    ) -> Result<Self, Qg2fSvError> {
        let n_nodes = swap_times.len();
        let m = n_nodes - 1;
        let mut p0_d = Vec::with_capacity(n_nodes);
        let mut p0_f = Vec::with_capacity(n_nodes);
        for &ts in swap_times {
            p0_d.push(checked_df(discount_curve, ts, "swap OIS discount factor")?);
            p0_f.push(checked_df(
                forward_curve,
                ts,
                "swap forward discount factor",
            )?);
        }
        let mut float_coeffs = vec![T::zero(); n_nodes];
        let mut annuity_weights = vec![0.0; n_nodes];
        for j in 0..m {
            let tau = swap_times[j + 1] - swap_times[j];
            annuity_weights[j + 1] = tau;
            // Deterministic multiplicative tenor basis ratio:
            //   beta_{j+1} = (P^f(0, T_j) / P^f(0, T_{j+1})) / (P^d(0, T_j) / P^d(0, T_{j+1})).
            let beta = (p0_f[j] * p0_d[j + 1]) / (p0_f[j + 1] * p0_d[j]);
            float_coeffs[j] += beta;
            float_coeffs[j + 1] -= T::one();
        }
        Ok(Self {
            float_coeffs,
            annuity_weights,
            p0_d,
        })
    }
}

impl<T: Real> Qg2fSvModel<T> {
    /// Constructs a `Qg2fSvModel` with default initial variance `v0 = 1.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kappa_1: T,
        kappa_2: T,
        theta_v: T,
        epsilon_v: T,
        rho_12: T,
        rho_1v: T,
        rho_2v: T,
        pillars: Vec<Qg2fSvPillar<T>>,
    ) -> Self {
        Self {
            kappa_1,
            kappa_2,
            theta_v,
            epsilon_v,
            rho_12,
            rho_1v,
            rho_2v,
            v0: T::one(),
            pillars,
        }
    }

    /// Constructs a single-pillar constant-parameter `Qg2fSvModel` with `v0 = 1.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_constant(
        kappa_1: T,
        kappa_2: T,
        sigma_1: T,
        sigma_2: T,
        b_11: T,
        b_12: T,
        b_21: T,
        b_22: T,
        theta_v: T,
        epsilon_v: T,
        rho_12: T,
        rho_1v: T,
        rho_2v: T,
        horizon: f64,
    ) -> Self {
        Self::new(
            kappa_1,
            kappa_2,
            theta_v,
            epsilon_v,
            rho_12,
            rho_1v,
            rho_2v,
            vec![Qg2fSvPillar {
                time: horizon.max(1.0),
                sigma_1,
                sigma_2,
                b_11,
                b_12,
                b_21,
                b_22,
            }],
        )
    }

    /// Overrides the initial CIR variance `V_0 = v0 > 0`.
    pub fn with_initial_variance(mut self, v0: T) -> Self {
        self.v0 = v0;
        self
    }

    /// Determinant of the $3 \times 3$ correlation matrix `(W^(1), W^(2), W^V)`.
    #[inline]
    pub fn correlation_determinant(&self) -> T {
        T::one() + self.rho_12 * self.rho_1v * self.rho_2v * 2.0
            - self.rho_12 * self.rho_12
            - self.rho_1v * self.rho_1v
            - self.rho_2v * self.rho_2v
    }

    /// Validates parameter finiteness, `0 < kappa_1 < kappa_2`, `theta_v > 0`, `epsilon_v >= 0`,
    /// `v0 > 0`, strict $3 \times 3$ PSD correlation matrix, and strictly increasing pillars.
    pub fn validate(&self) -> Result<(), Qg2fSvError> {
        TapeScope::rollback_on_err(|| {
            if ![
                self.kappa_1,
                self.kappa_2,
                self.theta_v,
                self.epsilon_v,
                self.rho_12,
                self.rho_1v,
                self.rho_2v,
                self.v0,
            ]
            .iter()
            .all(Real::all_lanes_finite)
            {
                return Err(Qg2fSvError::InvalidParameter(
                    "non-finite scalar parameter in Qg2fSvModel",
                ));
            }
            if self.kappa_1.val() <= 0.0 || self.kappa_2.val() <= self.kappa_1.val() {
                return Err(Qg2fSvError::InvalidParameter(
                    "Qg2fSvModel requires 0 < kappa_1 < kappa_2",
                ));
            }
            if self.theta_v.val() <= 0.0 {
                return Err(Qg2fSvError::InvalidParameter(
                    "Qg2fSvModel requires theta_v > 0",
                ));
            }
            if self.epsilon_v.val() < 0.0 {
                return Err(Qg2fSvError::InvalidParameter(
                    "Qg2fSvModel requires epsilon_v >= 0",
                ));
            }
            if self.v0.val() <= 0.0 {
                return Err(Qg2fSvError::InvalidParameter(
                    "Qg2fSvModel requires initial variance v0 > 0",
                ));
            }
            let r12 = self.rho_12.val();
            let r1v = self.rho_1v.val();
            let r2v = self.rho_2v.val();
            let det = 1.0 + 2.0 * r12 * r1v * r2v - r12 * r12 - r1v * r1v - r2v * r2v;
            if r12.abs() > 1.0
                || r1v.abs() > 1.0
                || r2v.abs() > 1.0
                || !det.is_finite()
                || det < -1e-12
            {
                return Err(Qg2fSvError::NonPsdCorrelation {
                    rho_12: r12,
                    rho_1v: r1v,
                    rho_2v: r2v,
                    determinant: det,
                });
            }
            if self.pillars.is_empty()
                || self.pillars.iter().any(|p| {
                    !p.time.is_finite()
                        || p.time <= 0.0
                        || ![p.sigma_1, p.sigma_2, p.b_11, p.b_12, p.b_21, p.b_22]
                            .iter()
                            .all(Real::all_lanes_finite)
                        || p.sigma_1.val() < 0.0
                        || p.sigma_2.val() < 0.0
                        || (p.sigma_1.val() <= 0.0 && p.sigma_2.val() <= 0.0)
                })
                || self.pillars.windows(2).any(|w| w[1].time <= w[0].time)
            {
                return Err(Qg2fSvError::InvalidParameter(
                    "Qg2fSvModel pillars must be non-empty, strictly increasing in time, with sigma_i >= 0 and max(sigma_1, sigma_2) > 0",
                ));
            }
            Ok(())
        })
    }

    /// Evaluates `[G_1(t, maturity), G_2(t, maturity)]` where `G_i(t, T) = (1 - exp(-kappa_i*(T-t))) / kappa_i`.
    #[inline]
    pub fn g_factors(&self, t: f64, maturity: f64) -> [T; 2] {
        let tau = (maturity - t).max(0.0);
        [qg_g(self.kappa_1, tau), qg_g(self.kappa_2, tau)]
    }

    /// Evaluates the active piecewise-constant pillar on `(t_{k-1}, t_k]`, extrapolating flat beyond the last pillar.
    pub fn pillar_at(&self, t: f64) -> Qg2fSvPillar<T> {
        for &p in &self.pillars {
            if t <= p.time {
                return p;
            }
        }
        *self.pillars.last().expect("validated non-empty pillars")
    }

    /// Exact analytical $2 \times 2$ Lyapunov closure $\bar Y(t) = [\bar y_{11}(t), \bar y_{12}(t), \bar y_{22}(t)]$
    /// solving $\frac{d\bar Y_{ij}}{dt} = \rho_{ij}\sigma_i(t)\sigma_j(t)\mathbb{E}\[V_t\] - (\kappa_i + \kappa_j)\bar Y_{ij}$.
    pub fn lyapunov_y_bar(&self, t: f64) -> [T; 3] {
        if t <= 0.0 {
            return [T::zero(), T::zero(), T::zero()];
        }
        let dv0 = self.v0 - T::one();
        let l11 = self.kappa_1 * 2.0;
        let l12 = self.kappa_1 + self.kappa_2;
        let l22 = self.kappa_2 * 2.0;
        let d11 = l11 - self.theta_v;
        let d12 = l12 - self.theta_v;
        let d22 = l22 - self.theta_v;

        let mut y11 = T::zero();
        let mut y12 = T::zero();
        let mut y22 = T::zero();
        let mut prev_t = 0.0;

        let mut add_seg = |ta: f64, tb: f64, s1: T, s2: T| {
            let dt = tb - ta;
            if dt <= 0.0 {
                return;
            }
            let exp_th = (-self.theta_v * tb).exp();
            let c11 = s1 * s1;
            let c12 = self.rho_12 * s1 * s2;
            let c22 = s2 * s2;

            y11 = y11 * (-l11 * dt).exp()
                + c11 * (qg_g(l11, dt) + dv0 * exp_th * (real_decay_ratio(d11 * dt) * dt));
            y12 = y12 * (-l12 * dt).exp()
                + c12 * (qg_g(l12, dt) + dv0 * exp_th * (real_decay_ratio(d12 * dt) * dt));
            y22 = y22 * (-l22 * dt).exp()
                + c22 * (qg_g(l22, dt) + dv0 * exp_th * (real_decay_ratio(d22 * dt) * dt));
        };

        for p in &self.pillars {
            if prev_t >= t {
                break;
            }
            let seg_end = t.min(p.time);
            add_seg(prev_t, seg_end, p.sigma_1, p.sigma_2);
            prev_t = seg_end;
        }
        if prev_t < t {
            let last = self.pillars.last().expect("validated non-empty");
            add_seg(prev_t, t, last.sigma_1, last.sigma_2);
        }
        [y11, y12, y22]
    }

    /// Exact affine OIS zero-coupon bond reconstruction:
    /// $P^d(t, T; \mathbf{x}, Y) = \frac{P^d(0, T)}{P^d(0, t)} \exp(-\mathbf{G}^\top \mathbf{x} - \frac{1}{2}\mathbf{G}^\top Y \mathbf{G})$.
    pub fn zero_coupon_bond<D: YieldTermStructure<T> + ?Sized>(
        &self,
        discount_curve: &D,
        t: f64,
        maturity: f64,
        x: [T; 2],
        y: [T; 3],
    ) -> Result<T, Qg2fSvError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            if !t.is_finite()
                || !maturity.is_finite()
                || t < 0.0
                || maturity < t - 1e-12
                || !x.iter().all(Real::all_lanes_finite)
                || !y.iter().all(Real::all_lanes_finite)
            {
                return Err(Qg2fSvError::InvalidParameter(
                    "invalid time or state arguments in zero_coupon_bond",
                ));
            }
            if (maturity - t).abs() <= 1e-14 {
                return Ok(T::one());
            }
            let p_t = checked_df(discount_curve, t, "zero_coupon_bond t")?;
            let p_u = checked_df(discount_curve, maturity, "zero_coupon_bond maturity")?;
            let [g1, g2] = self.g_factors(t, maturity);
            let lin = g1 * x[0] + g2 * x[1];
            let quad = g1 * g1 * y[0] + g1 * g2 * y[1] * 2.0 + g2 * g2 * y[2];
            Ok((p_u / p_t) * (-lin - quad * 0.5).exp())
        })
    }

    /// Forwarding-curve zero-coupon bond $P^f(t, T; \mathbf{x}, Y)$ under deterministic basis ratio
    /// $P^f(t, T) / P^d(t, T) = [P^f(0, T) / P^d(0, T)] / [P^f(0, t) / P^d(0, t)]$.
    pub fn forward_zero_coupon_bond<
        D: YieldTermStructure<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        discount_curve: &D,
        forward_curve: &F,
        t: f64,
        maturity: f64,
        x: [T; 2],
        y: [T; 3],
    ) -> Result<T, Qg2fSvError> {
        TapeScope::rollback_on_err(|| {
            let p_d = self.zero_coupon_bond(discount_curve, t, maturity, x, y)?;
            if (maturity - t).abs() <= 1e-14 {
                return Ok(T::one());
            }
            let pd_t = checked_df(discount_curve, t, "forward_zcb OIS t")?;
            let pd_u = checked_df(discount_curve, maturity, "forward_zcb OIS maturity")?;
            let pf_t = checked_df(forward_curve, t, "forward_zcb fwd t")?;
            let pf_u = checked_df(forward_curve, maturity, "forward_zcb fwd maturity")?;
            let basis_ratio = (pf_u * pd_t) / (pf_t * pd_u);
            Ok(p_d * basis_ratio)
        })
    }

    /// Evaluates the dual-curve par swap rate $S(t; \mathbf{x}, Y)$ and OIS annuity $A(t; \mathbf{x}, Y)$
    /// for schedule `swap_times` (`swap_times[0] >= t`).
    pub fn swap_rate_and_annuity<
        D: YieldTermStructure<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        discount_curve: &D,
        forward_curve: &F,
        t: f64,
        swap_times: &[f64],
        x: [T; 2],
        y: [T; 3],
    ) -> Result<(T, T), Qg2fSvError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            validate_swap_schedule(t, swap_times)?;
            if !x.iter().all(Real::all_lanes_finite) || !y.iter().all(Real::all_lanes_finite) {
                return Err(Qg2fSvError::InvalidParameter(
                    "non-finite state (x, y) in swap_rate_and_annuity",
                ));
            }
            let legs = DualCurveSwapLegs::build(discount_curve, forward_curve, swap_times)?;
            let p_t = checked_df(discount_curve, t, "swap_rate_and_annuity t")?;
            let mut float_pv = T::zero();
            let mut annuity = T::zero();
            for (k, &tk) in swap_times.iter().enumerate() {
                let [g1, g2] = self.g_factors(t, tk);
                let lin = g1 * x[0] + g2 * x[1];
                let quad = g1 * g1 * y[0] + g1 * g2 * y[1] * 2.0 + g2 * g2 * y[2];
                let pk = (legs.p0_d[k] / p_t) * (-lin - quad * 0.5).exp();
                float_pv += legs.float_coeffs[k] * pk;
                if legs.annuity_weights[k] > 0.0 {
                    annuity += pk * legs.annuity_weights[k];
                }
            }
            if !annuity.all_lanes_finite() || annuity.val() <= 1e-15 {
                return Err(Qg2fSvError::NumericalFailure(
                    "non-positive swap annuity".into(),
                ));
            }
            Ok((float_pv / annuity, annuity))
        })
    }

    /// Evaluates the exact 2D swap gradient $\mathbf{q}_a = \nabla_{\mathbf{x}} S_a(t; \mathbf{0}, \mathbf{0})$
    /// and 2D Hessian $H_a = \nabla_{\mathbf{x}}^2 S_a(t; \mathbf{0}, \mathbf{0})$ for any dual-curve swap.
    pub fn swap_gradient_and_hessian<
        D: YieldTermStructure<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        discount_curve: &D,
        forward_curve: &F,
        t: f64,
        swap_times: &[f64],
    ) -> Result<Qg2fSvSwapDerivatives<T>, Qg2fSvError> {
        TapeScope::rollback_on_err(|| {
            self.validate()?;
            validate_swap_schedule(t, swap_times)?;
            self.swap_derivatives_at(discount_curve, forward_curve, t, swap_times)
        })
    }

    pub(crate) fn swap_derivatives_at<
        D: YieldTermStructure<T> + ?Sized,
        F: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        discount_curve: &D,
        forward_curve: &F,
        t: f64,
        swap_times: &[f64],
    ) -> Result<Qg2fSvSwapDerivatives<T>, Qg2fSvError> {
        let legs = DualCurveSwapLegs::build(discount_curve, forward_curve, swap_times)?;
        let mut n0 = T::zero();
        let mut a0 = T::zero();
        let mut g_nodes = Vec::with_capacity(swap_times.len());
        for (k, &tk) in swap_times.iter().enumerate() {
            n0 += legs.float_coeffs[k] * legs.p0_d[k];
            if legs.annuity_weights[k] > 0.0 {
                a0 += legs.p0_d[k] * legs.annuity_weights[k];
            }
            g_nodes.push(self.g_factors(t, tk));
        }
        if !a0.all_lanes_finite() || a0.val() <= 1e-15 {
            return Err(Qg2fSvError::NumericalFailure(
                "non-positive initial swap annuity".into(),
            ));
        }
        let s0 = n0 / a0;

        let mut g_bar = [T::zero(), T::zero()];
        let mut q = [T::zero(), T::zero()];
        for k in 0..swap_times.len() {
            let pk = legs.p0_d[k];
            let ak = T::from_f64(legs.annuity_weights[k]);
            let weight_a = (pk * ak) / a0;
            let coeff_q = ((s0 * ak - legs.float_coeffs[k]) * pk) / a0;
            let gk = g_nodes[k];
            g_bar[0] += weight_a * gk[0];
            g_bar[1] += weight_a * gk[1];
            q[0] += coeff_q * gk[0];
            q[1] += coeff_q * gk[1];
        }

        let mut h = [[T::zero(); 2]; 2];
        for k in 0..swap_times.len() {
            let pk = legs.p0_d[k];
            let ak = T::from_f64(legs.annuity_weights[k]);
            let coeff_h = ((legs.float_coeffs[k] - s0 * ak) * pk) / a0;
            let gk = g_nodes[k];
            h[0][0] += coeff_h * gk[0] * gk[0];
            h[0][1] += coeff_h * gk[0] * gk[1];
            h[1][1] += coeff_h * gk[1] * gk[1];
        }
        h[0][0] += q[0] * g_bar[0] * 2.0;
        h[0][1] += q[0] * g_bar[1] + q[1] * g_bar[0];
        h[1][0] = h[0][1];
        h[1][1] += q[1] * g_bar[1] * 2.0;

        Ok(Qg2fSvSwapDerivatives {
            forward_swap_rate: s0,
            annuity: a0,
            gradient_q: q,
            hessian_h: h,
            annuity_loading_g_bar: g_bar,
        })
    }
}
