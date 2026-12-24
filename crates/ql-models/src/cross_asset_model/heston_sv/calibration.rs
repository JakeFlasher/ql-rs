//! Levenberg–Marquardt smile calibration with exact `<T: Real>` (`Dual`, `Dual2`, `TapeVar`)
//! optimality IFT lifting (`calibrate_cam_fx_heston_smile`, `calibrate_cam_eq_heston_smile`).

use super::analytic::{
    AnalyticCrossAssetLgmEqHestonEngine, CamHybridHestonCharFunc, DEFAULT_SLABS, HybridRiccatiSlab,
    HybridSvFactor, build_slab_panels, default_cam_heston_cos_config, price_strip_from_hybrid_cf,
};
use super::{
    CamEqComponent, CamFxComponent, CamResult, CrossAssetHestonModel, EqHestonComponent,
    FxHestonComponent, bounded_quanto_lin_and_const, cfin, cir_mean_variance, cnneg, cpos, cwin,
    decay_ratio_exact, eval_go_sqrt_v_exact, grzelak_oosterlee_sqrt_v_params, passive_zero, req,
    smooth_quintic, smooth_sqrt_pos, sqrt_v_pair_covariance,
};
use crate::contour_and_certified_cos::CertifiedCosConfig;
use crate::cross_asset_model::implied_ts_and_lgm_eq::CrossAssetLgmEqPayoffMode;
use crate::cross_asset_model::lgm1f::{IrLgm1fParametrization, merge_sorted_knots};
use crate::cross_asset_model::{
    CrossAssetCurveProvider, CrossAssetError, integrate_piecewise_1d, validate_correlation_matrix,
};
use crate::{Complex, HestonParams};
use nalgebra::{DMatrix, DVector, SymmetricEigen};
use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_math::levenberg_marquardt;
use ql_vol::black76_price;
use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

// =============================================================================
// 5. Generic Forward-Jet Type Over `<T: Real>` for Exact Optimality IFT Lifts
// =============================================================================

/// First-order forward-mode AD jet over an arbitrary base scalar `T: Real` (`f64`, `Dual`,
/// `Dual2`, `TapeVar`), computing exact model prices AND exact parameter partials
/// $\partial P_i / \partial u_a \in T$ in a single pass so the optimality gradient
/// $G(u, q) = \nabla_u \mathcal{L}(u, q) \in T^p$ propagates exact 1st- and 2nd-order AD lanes.
#[derive(Copy, Clone, Debug)]
struct ForwardJet<T: Real, const P: usize> {
    val: T,
    d: [T; P],
}

impl<T: Real, const P: usize> ForwardJet<T, P> {
    #[inline]
    fn from_const(v: T) -> Self {
        Self {
            val: v,
            d: [T::zero(); P],
        }
    }

    #[inline]
    fn variable(v: T, idx: usize) -> Self {
        let mut d = [T::zero(); P];
        d[idx] = T::one();
        Self { val: v, d }
    }

    #[inline]
    fn chain(val: T, deriv: T, src: &Self) -> Self {
        let mut d = [T::zero(); P];
        for i in 0..P {
            d[i] = src.d[i] * deriv;
        }
        Self { val, d }
    }
}

impl<T: Real, const P: usize> Default for ForwardJet<T, P> {
    fn default() -> Self {
        Self::from_const(T::zero())
    }
}

impl<T: Real, const P: usize> PartialEq for ForwardJet<T, P> {
    fn eq(&self, other: &Self) -> bool {
        self.val.val() == other.val.val()
    }
}

impl<T: Real, const P: usize> PartialOrd for ForwardJet<T, P> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        self.val.val().partial_cmp(&other.val.val())
    }
}

impl<T: Real, const P: usize> fmt::Display for ForwardJet<T, P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.val)
    }
}

impl<T: Real, const P: usize> Neg for ForwardJet<T, P> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            val: -self.val,
            d: self.d.map(|x| -x),
        }
    }
}

impl<T: Real, const P: usize> Add for ForwardJet<T, P> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self {
            val: self.val + rhs.val,
            d: std::array::from_fn(|i| self.d[i] + rhs.d[i]),
        }
    }
}

impl<T: Real, const P: usize> Sub for ForwardJet<T, P> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self {
            val: self.val - rhs.val,
            d: std::array::from_fn(|i| self.d[i] - rhs.d[i]),
        }
    }
}

impl<T: Real, const P: usize> Mul for ForwardJet<T, P> {
    type Output = Self;
    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            val: self.val * rhs.val,
            d: std::array::from_fn(|i| self.d[i] * rhs.val + self.val * rhs.d[i]),
        }
    }
}

impl<T: Real, const P: usize> Div for ForwardJet<T, P> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = T::one() / rhs.val;
        let q = self.val * inv;
        Self {
            val: q,
            d: std::array::from_fn(|i| (self.d[i] - q * rhs.d[i]) * inv),
        }
    }
}

impl<T: Real, const P: usize> Add<f64> for ForwardJet<T, P> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self {
            val: self.val + rhs,
            d: self.d,
        }
    }
}

impl<T: Real, const P: usize> Sub<f64> for ForwardJet<T, P> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Self {
            val: self.val - rhs,
            d: self.d,
        }
    }
}

impl<T: Real, const P: usize> Mul<f64> for ForwardJet<T, P> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self {
            val: self.val * rhs,
            d: self.d.map(|x| x * rhs),
        }
    }
}

impl<T: Real, const P: usize> Div<f64> for ForwardJet<T, P> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        Self {
            val: self.val / rhs,
            d: self.d.map(|x| x / rhs),
        }
    }
}

impl<T: Real, const P: usize> AddAssign for ForwardJet<T, P> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}
impl<T: Real, const P: usize> SubAssign for ForwardJet<T, P> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}
impl<T: Real, const P: usize> MulAssign for ForwardJet<T, P> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}
impl<T: Real, const P: usize> DivAssign for ForwardJet<T, P> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<T: Real, const P: usize> Real for ForwardJet<T, P> {
    #[inline]
    fn needs_second_order() -> bool {
        true
    }

    #[inline]
    fn from_f64(v: f64) -> Self {
        Self::from_const(T::from_f64(v))
    }

    #[inline]
    fn val(self) -> f64 {
        self.val.val()
    }

    #[inline]
    fn all_lanes_finite(&self) -> bool {
        self.val.all_lanes_finite() && self.d.iter().all(Real::all_lanes_finite)
    }

    #[inline]
    fn has_nonzero_derivative_lanes(&self) -> bool {
        self.val.has_nonzero_derivative_lanes()
            || self
                .d
                .iter()
                .any(|x| x.val() != 0.0 || x.has_nonzero_derivative_lanes())
    }

    #[inline]
    fn abs(self) -> Self {
        if self.val.val() >= 0.0 { self } else { -self }
    }

    #[inline]
    fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        let deriv = if s.val() == 0.0 {
            T::zero()
        } else {
            T::from_f64(0.5) / s
        };
        Self::chain(s, deriv, &self)
    }

    #[inline]
    fn exp(self) -> Self {
        let e = self.val.exp();
        Self::chain(e, e, &self)
    }

    #[inline]
    fn exp_m1(self) -> Self {
        Self::chain(self.val.exp_m1(), self.val.exp(), &self)
    }

    #[inline]
    fn ln(self) -> Self {
        Self::chain(self.val.ln(), T::one() / self.val, &self)
    }

    #[inline]
    fn ln_1p(self) -> Self {
        Self::chain(self.val.ln_1p(), T::one() / (T::one() + self.val), &self)
    }

    #[inline]
    fn sin(self) -> Self {
        Self::chain(self.val.sin(), self.val.cos(), &self)
    }

    #[inline]
    fn cos(self) -> Self {
        Self::chain(self.val.cos(), -self.val.sin(), &self)
    }

    #[inline]
    fn tan(self) -> Self {
        let c = self.val.cos();
        Self::chain(self.val.tan(), T::one() / (c * c), &self)
    }

    #[inline]
    fn atan(self) -> Self {
        Self::chain(
            self.val.atan(),
            T::one() / (T::one() + self.val * self.val),
            &self,
        )
    }

    #[inline]
    fn sinh(self) -> Self {
        Self::chain(self.val.sinh(), self.val.cosh(), &self)
    }

    #[inline]
    fn cosh(self) -> Self {
        Self::chain(self.val.cosh(), self.val.sinh(), &self)
    }

    #[inline]
    fn tanh(self) -> Self {
        let th = self.val.tanh();
        Self::chain(th, T::one() - th * th, &self)
    }

    #[inline]
    fn powf(self, p: f64) -> Self {
        let v = self.val.powf(p);
        let deriv = if p == 0.0 {
            T::zero()
        } else {
            self.val.powf(p - 1.0) * p
        };
        Self::chain(v, deriv, &self)
    }

    #[inline]
    fn pow(self, p: Self) -> Self {
        let v = self.val.pow(p.val);
        let ln_s = self.val.ln();
        let inv_s = T::one() / self.val;
        Self {
            val: v,
            d: std::array::from_fn(|i| v * (p.d[i] * ln_s + p.val * self.d[i] * inv_s)),
        }
    }

    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        self * a + b
    }

    #[inline]
    fn erf(self) -> Self {
        let deriv = (-self.val * self.val).exp() * (2.0 / std::f64::consts::PI.sqrt());
        Self::chain(self.val.erf(), deriv, &self)
    }

    #[inline]
    fn norm_cdf(self) -> Self {
        Self::chain(self.val.norm_cdf(), self.val.norm_pdf(), &self)
    }

    #[inline]
    fn norm_pdf(self) -> Self {
        let p = self.val.norm_pdf();
        Self::chain(p, -self.val * p, &self)
    }

    #[inline]
    fn min_val(self, other: Self) -> Self {
        if self.val.val() <= other.val.val() {
            self
        } else {
            other
        }
    }

    #[inline]
    fn max_val(self, other: Self) -> Self {
        if self.val.val() >= other.val.val() {
            self
        } else {
            other
        }
    }
}

// =============================================================================
// 6. Smile Calibration with Levenberg–Marquardt + Optimality IFT Lift
// =============================================================================

/// Quote value convention for cross-asset Heston smile calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CamHestonSmileQuoteKind<T: Real = f64> {
    /// Direct discounted option present value.
    Price(T),
    /// Black76 implied volatility $\sigma_B > 0$ (mapped to smooth target price via Black76).
    BlackVol(T),
}

/// Market option quote for [`calibrate_cam_fx_heston_smile`] and [`calibrate_cam_eq_heston_smile`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CamHestonSmileQuote<T: Real = f64> {
    pub expiry: f64,
    pub strike: T,
    pub is_call: bool,
    pub quote: CamHestonSmileQuoteKind<T>,
    pub weight: f64,
}

impl<T: Real> CamHestonSmileQuote<T> {
    pub fn price(expiry: f64, strike: T, is_call: bool, price: T) -> Self {
        Self {
            expiry,
            strike,
            is_call,
            quote: CamHestonSmileQuoteKind::Price(price),
            weight: 1.0,
        }
    }

    pub fn black_vol(expiry: f64, strike: T, is_call: bool, vol: T) -> Self {
        Self {
            expiry,
            strike,
            is_call,
            quote: CamHestonSmileQuoteKind::BlackVol(vol),
            weight: 1.0,
        }
    }

    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }
}

/// Configuration for [`calibrate_cam_fx_heston_smile`] and [`calibrate_cam_eq_heston_smile`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CamHestonCalibrationConfig {
    /// Maximum Levenberg–Marquardt iterations (default `100`).
    pub max_iter: usize,
    /// Primal LM convergence tolerance (default `1e-11`).
    pub tol: f64,
    /// Optional $L^2$ ridge regularization in unconstrained coordinates around initial guess (default `0.0`).
    pub ridge_lambda: f64,
    /// Calibrate mean-reversion speed `kappa` jointly with `(v0, theta, sigma_v, rho)` (default `true`).
    /// Set `false` for single-expiry smiles where `kappa` is not separately identifiable.
    pub calibrate_kappa: bool,
    /// Maximum acceptable SVD condition number of the optimality Hessian $H_0$ (default `1e10`).
    pub max_condition_number: f64,
    /// Strict interior stationarity threshold $\|G(u^*, q_0)\|_\infty$ (default `1e-8`).
    pub stationarity_tol: f64,
    /// Certified COS configuration used inside calibration and IFT lifting.
    pub cos_config: CertifiedCosConfig,
}

impl Default for CamHestonCalibrationConfig {
    fn default() -> Self {
        Self {
            max_iter: 100,
            tol: 1e-11,
            ridge_lambda: 0.0,
            calibrate_kappa: true,
            max_condition_number: 1e10,
            stationarity_tol: 1e-8,
            cos_config: default_cam_heston_cos_config(),
        }
    }
}

/// Calibrated FX Heston smile result with exact `<T: Real>` optimality IFT-lifted parameters.
#[derive(Clone, Debug)]
pub struct CamFxHestonCalibrationResult<T: Real = f64> {
    pub fx: FxHestonComponent<T>,
    pub rho_fx_var: T,
    pub rmse: T,
    pub max_abs_error: T,
    pub gradient_norm: f64,
    pub hessian_condition_number: f64,
    pub model_prices: Vec<T>,
    /// Primal physical-parameter Jacobian $\partial \theta^* / \partial q$ (`rows = p`, `cols = quotes.len()`),
    /// with row ordering `[v0, theta, sigma_v, rho_fx_var (, kappa)]`.
    pub ift_jacobian_dtheta_dq: DMatrix<f64>,
}

/// Calibrated Equity Heston smile result with exact `<T: Real>` optimality IFT-lifted parameters.
#[derive(Clone, Debug)]
pub struct CamEqHestonCalibrationResult<T: Real = f64> {
    pub model: CrossAssetHestonModel<T>,
    pub eq: EqHestonComponent<T>,
    pub rho_eq_var: T,
    pub rmse: T,
    pub max_abs_error: T,
    pub gradient_norm: f64,
    pub hessian_condition_number: f64,
    pub model_prices: Vec<T>,
    /// Primal physical-parameter Jacobian $\partial \theta^* / \partial q$ (`rows = p`, `cols = quotes.len()`),
    /// with row ordering `[v0, theta, sigma_v, rho_eq_var (, kappa)]`.
    pub ift_jacobian_dtheta_dq: DMatrix<f64>,
}

/// Computes the exact Schur-complement PSD feasible interval `(rho_center, rho_radius)` for the
/// correlation entry `corr[idx_a][idx_b]` holding all other entries fixed.
fn psd_feasible_rho_interval<T: Real>(
    corr: &[Vec<T>],
    idx_a: usize,
    idx_b: usize,
) -> CamResult<(f64, f64)> {
    let dim = corr.len();
    let others: Vec<usize> = (0..dim).filter(|&i| i != idx_a && i != idx_b).collect();
    if others.is_empty() {
        return Ok((0.0, 1.0));
    }
    let m = others.len();
    let r_oo = DMatrix::from_fn(m, m, |r, c| corr[others[r]][others[c]].val());
    let a = DVector::from_fn(m, |r, _| corr[others[r]][idx_a].val());
    let b = DVector::from_fn(m, |r, _| corr[others[r]][idx_b].val());

    let svd = r_oo.svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let tol = 1e-12 * s_max.max(1.0);
    let pinv_a = svd
        .solve(&a, tol)
        .map_err(|_| CrossAssetError::NonPsdCorrelation)?;
    let pinv_b = svd
        .solve(&b, tol)
        .map_err(|_| CrossAssetError::NonPsdCorrelation)?;

    let center = a.dot(&pinv_b);
    let rem_a = (1.0 - a.dot(&pinv_a)).max(0.0);
    let rem_b = (1.0 - b.dot(&pinv_b)).max(0.0);
    let radius = (rem_a * rem_b).sqrt();
    if !center.is_finite() || !radius.is_finite() || radius <= 1e-4 {
        return Err(CrossAssetError::CalibrationFailed {
            step: 0,
            reason: "degenerate PSD correlation corridor for calibrated spot-vol rho",
        });
    }
    Ok((center, radius))
}

fn invert_hessian_svd_strict(h: &DMatrix<f64>, max_cond: f64) -> CamResult<(DMatrix<f64>, f64)> {
    let p = h.nrows();
    if h.iter().any(|x| !x.is_finite()) {
        return Err(CrossAssetError::CalibrationFailed {
            step: 0,
            reason: "non-finite optimality Hessian in Heston smile calibration",
        });
    }
    let h_sym = (h + h.transpose()) * 0.5;
    let eig = SymmetricEigen::new(h_sym.clone());
    let min_ev = eig
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_ev = eig
        .eigenvalues
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if !min_ev.is_finite() || !max_ev.is_finite() || max_ev <= 1e-15 || min_ev <= 0.0 {
        return Err(CrossAssetError::CalibrationFailed {
            step: 0,
            reason: "optimality Hessian is not strictly positive definite",
        });
    }

    let svd = h_sym.clone().svd(true, true);
    let s_max = svd.singular_values.iter().copied().fold(0.0_f64, f64::max);
    let s_min = svd
        .singular_values
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let cond = if s_min > 0.0 {
        s_max / s_min
    } else {
        f64::INFINITY
    };
    if !cond.is_finite() || cond > max_cond || s_min <= 1e-12 * s_max {
        return Err(CrossAssetError::CalibrationFailed {
            step: 0,
            reason: "optimality Hessian failed SVD conditioning check",
        });
    }

    let eye = DMatrix::<f64>::identity(p, p);
    let h_inv = h_sym
        .clone()
        .lu()
        .solve(&eye)
        .or_else(|| svd.solve(&eye, 1e-12 * s_max).ok())
        .ok_or(CrossAssetError::CalibrationFailed {
            step: 0,
            reason: "SVD Hessian inversion failed",
        })?;
    if h_inv.iter().any(|x| !x.is_finite()) {
        return Err(CrossAssetError::CalibrationFailed {
            step: 0,
            reason: "non-finite Hessian inverse",
        });
    }
    Ok((h_inv, cond))
}

fn apply_f64_mat_to_t_vec<T: Real>(mat: &DMatrix<f64>, vec: &[T]) -> Vec<T> {
    let rows = mat.nrows();
    let cols = mat.ncols();
    let mut out = vec![T::zero(); rows];
    for (i, slot) in out.iter_mut().enumerate().take(rows) {
        let mut acc = T::zero();
        for (j, &vj) in vec.iter().enumerate().take(cols) {
            acc = vj.mul_add(T::from_f64(mat[(i, j)]), acc);
        }
        *slot = acc;
    }
    out
}

/// Precomputed per-expiry panel data independent of the calibrated Heston parameters `(v0, kappa, theta, sigma_v, rho)`.
#[derive(Clone, Debug)]
struct CalibPanelPoint<T: Real> {
    u: f64,
    eta: T,
    vg: T,
    bgx: T,
    bgv: T,
    muv: T,
    qs: T,
    /// Optional Heston-FX pair covariance weights `(kappa_fx, sigma_v_fx, signed_rho_s_fx * rho_vv * eta_eq * eta_fx)`.
    fx_cov_terms: Vec<(T, T, T)>,
}

const CALIB_GL4_X: [f64; 4] = [
    -0.861_136_311_594_052_6,
    -0.339_981_043_584_856_26,
    0.339_981_043_584_856_26,
    0.861_136_311_594_052_6,
];
const CALIB_GL4_W_HALF: [f64; 4] = [
    0.173_927_422_568_726_93,
    0.326_072_577_431_273_07,
    0.326_072_577_431_273_07,
    0.173_927_422_568_726_93,
];

#[derive(Clone, Debug)]
struct CalibSlabData<T: Real> {
    dt: f64,
    mid: f64,
    pts: [CalibPanelPoint<T>; 4],
}

#[derive(Clone, Debug)]
struct CalibExpiryGroup<T: Real> {
    expiry: f64,
    eff_fwd_base: T,
    df: T,
    scale: T,
    extra_quanto_log: T,
    has_quanto_drift: bool,
    is_pure_constant_heston: bool,
    slabs: Vec<CalibSlabData<T>>,
    quote_indices: Vec<usize>,
    strikes: Vec<T>,
    is_calls: Vec<bool>,
    quotes: Vec<CamHestonSmileQuoteKind<T>>,
    weights: Vec<f64>,
}

struct CalibGroupEval<U: Real> {
    eff_fwd: U,
    model_prices: Vec<U>,
    target_prices: Vec<U>,
}

/// Unconstrained-to-physical parameter transform:
/// `u = [ln(v0), ln(theta), ln(sigma_v), atanh((rho - center)/rad_max) (, ln(kappa))]`.
#[inline]
fn unpack_unconstrained_heston<U: Real>(
    u: &[U],
    fixed_kappa: U,
    calibrate_kappa: bool,
    rho_center: f64,
    rho_rad_max: f64,
) -> (U, U, U, U, U) {
    let v0 = u[0].exp();
    let theta = u[1].exp();
    let sigma_v = u[2].exp();
    let rho = U::from_f64(rho_center) + u[3].tanh() * rho_rad_max;
    let kappa = if calibrate_kappa {
        u[4].exp()
    } else {
        fixed_kappa
    };
    (v0, kappa, theta, sigma_v, rho)
}

#[allow(clippy::too_many_arguments)]
fn check_interior_optimum(
    v0: f64,
    kappa: f64,
    theta: f64,
    sigma_v: f64,
    rho: f64,
    rho_center: f64,
    rho_radius: f64,
    calibrate_kappa: bool,
) -> CamResult<()> {
    let ok = v0.is_finite()
        && theta.is_finite()
        && sigma_v.is_finite()
        && rho.is_finite()
        && kappa.is_finite()
        && (1e-6..=10.0).contains(&v0)
        && (1e-6..=10.0).contains(&theta)
        && (1e-5..=10.0).contains(&sigma_v)
        && (!calibrate_kappa || (1e-4..=50.0).contains(&kappa))
        && (rho - rho_center).abs() < 0.99 * rho_radius;
    req(
        ok,
        CrossAssetError::CalibrationFailed {
            step: 0,
            reason: "calibrated Heston parameter reached non-interior boundary",
        },
    )
}

/// Evaluates model and target prices for one expiry group in arbitrary scalar `U: Real`
/// (used identically for `Dual<P>`, `Dual2<P>`, `ForwardJet<T, P>`, and `T`).
///
/// For `BlackVol` quotes, target prices are evaluated at the trial effective forward `eff_fwd(u)`
/// so `Quanto` smile calibration has zero dependence on optimizer initial guesses and respects
/// put-call parity at every trial point.
#[allow(clippy::too_many_arguments)]
fn eval_group_prices_and_targets<U: Real, M: Real>(
    group: &CalibExpiryGroup<M>,
    lift_m: impl Fn(M) -> U,
    v0: U,
    kappa: U,
    theta: U,
    sigma_v: U,
    rho: U,
    cos_config: &CertifiedCosConfig,
) -> CamResult<CalibGroupEval<U>> {
    let tau = group.expiry;
    let cf_and_q = if group.is_pure_constant_heston && !group.has_quanto_drift {
        let hp = HestonParams {
            v0,
            kappa,
            theta,
            sigma_v,
            rho,
        };
        let factor = HybridSvFactor {
            v_start: v0,
            kappa,
            theta,
            sigma_v,
            cumulant_heston: hp,
            pure_single_heston: Some(hp),
            slabs: Vec::new(),
        };
        (
            CamHybridHestonCharFunc {
                tau,
                factors: vec![factor],
                gauss_var_addon: U::zero(),
                quanto_log_shift: U::zero(),
                passive_gaussian_var: None,
            },
            U::zero(),
        )
    } else {
        let go_abc = grzelak_oosterlee_sqrt_v_params(v0, kappa, theta, sigma_v);
        let mut slabs = Vec::with_capacity(group.slabs.len());
        let mut total_gauss_var = U::zero();
        let mut total_eta_eff_sq_dt = U::zero();
        let mut total_rho_eta_dt = U::zero();
        let mut quanto_const_integral = U::zero();
        let mut fx_cov_integral = U::zero();

        for s in &group.slabs {
            let dt = s.dt;
            let (
                mut eta_sq_avg,
                mut eta_avg,
                mut vg_avg,
                mut bgx_avg,
                mut bgv_avg,
                mut muv_avg,
                mut qs_avg,
            ) = (
                U::zero(),
                U::zero(),
                U::zero(),
                U::zero(),
                U::zero(),
                U::zero(),
                U::zero(),
            );
            for (pt, &qw) in s.pts.iter().zip(&CALIB_GL4_W_HALF) {
                let eta = lift_m(pt.eta);
                eta_sq_avg += eta * eta * qw;
                eta_avg += eta * qw;
                vg_avg += lift_m(pt.vg) * qw;
                bgx_avg += lift_m(pt.bgx) * qw;
                bgv_avg += lift_m(pt.bgv) * qw;
                muv_avg += lift_m(pt.muv) * qw;
                qs_avg += lift_m(pt.qs) * qw;
                for &(kf, svf, weight_cov) in &pt.fx_cov_terms {
                    fx_cov_integral += lift_m(weight_cov)
                        * sqrt_v_pair_covariance(
                            kappa,
                            sigma_v,
                            lift_m(kf),
                            lift_m(svf),
                            U::one(),
                            pt.u,
                        )
                        * (qw * dt);
                }
            }
            let u_rel = s.mid;
            let v_bar_0 = cir_mean_variance(v0, kappa, theta, u_rel);
            let lam0 = eval_go_sqrt_v_exact(v0, kappa, theta, sigma_v, go_abc, u_rel);
            let (v_bar, lam) = if (muv_avg.val() != 0.0 || muv_avg.has_nonzero_derivative_lanes())
                && (sigma_v.val() != 0.0 || sigma_v.has_nonzero_derivative_lanes())
                && u_rel > 0.0
            {
                let shift_v =
                    -sigma_v * muv_avg * lam0 * (decay_ratio_exact(kappa * u_rel) * u_rel);
                let vb_raw = v_bar_0 + shift_v;
                let vb = if vb_raw.val() > 1e-18 {
                    vb_raw
                } else {
                    v_bar_0
                };
                let l2 = lam0 * lam0 + shift_v;
                let lm = if l2.val() > 1e-18 { l2.sqrt() } else { lam0 };
                (vb, lm)
            } else {
                (v_bar_0, lam0)
            };

            let s_sv = eta_sq_avg * v_bar;
            let v_hyb = vg_avg + eta_avg * bgx_avg * lam * 2.0;
            let v_tot = (s_sv + v_hyb).max_val(U::zero());

            let (eta_eff_sq, v_gauss) = if v_bar.val() <= 1e-16 || v_tot.val() <= 1e-16 {
                (eta_sq_avg, v_hyb.max_val(U::zero()))
            } else {
                let s_tan = eta_sq_avg * v_bar + eta_avg * bgx_avg * lam;
                let v_tan = vg_avg + eta_avg * bgx_avg * lam;
                let eps_s = 0.05 * v_tot.val();
                let w_v = smooth_quintic(-v_tan, -eps_s, 0.0);
                let w_e = smooth_quintic(-s_tan, -eps_s, 0.0);
                let s_eff = s_tan * (U::one() - w_v - w_e) + v_tot * w_v;
                let v_g = v_tan * (U::one() - w_v - w_e) + v_tot * w_e;
                ((s_eff / v_bar).max_val(U::zero()), v_g.max_val(U::zero()))
            };

            let eta_eff = smooth_sqrt_pos(eta_eff_sq);
            let rho_eta_eff = if v_bar.val() > 1e-18 && eta_eff.val() > 1e-14 {
                let raw = rho * eta_avg + bgv_avg * (lam / v_bar);
                let cap = eta_eff * 0.999;
                raw.max_val(-cap).min_val(cap)
            } else {
                rho * eta_eff
            };

            let kappa_eff = if v_bar.val() > 1e-16 {
                kappa + sigma_v * muv_avg * (lam / v_bar)
            } else {
                kappa
            };

            let quanto_lin = if group.has_quanto_drift {
                let (q_lin, c0_rate) = bounded_quanto_lin_and_const(
                    eta_avg,
                    qs_avg,
                    lam,
                    kappa_eff,
                    rho_eta_eff,
                    sigma_v,
                );
                quanto_const_integral += c0_rate * dt;
                q_lin
            } else {
                U::zero()
            };

            total_gauss_var += v_gauss * dt;
            total_eta_eff_sq_dt += eta_eff_sq * dt;
            total_rho_eta_dt += rho_eta_eff * dt;

            slabs.push(HybridRiccatiSlab {
                dt,
                kappa_eff,
                kappa_theta: kappa * theta,
                eta_eff_sq,
                rho_eta_eff,
                quanto_lin,
            });
        }

        let avg_eta2 = (total_eta_eff_sq_dt / tau).max_val(U::zero());
        let avg_eta = smooth_sqrt_pos(avg_eta2);
        let avg_rho = if avg_eta.val() > 1e-12 {
            (total_rho_eta_dt / (avg_eta * tau))
                .max_val(U::from_f64(-0.999))
                .min_val(U::from_f64(0.999))
        } else {
            rho
        };
        let factor = HybridSvFactor {
            v_start: v0,
            kappa,
            theta,
            sigma_v,
            cumulant_heston: HestonParams {
                v0: v0 * avg_eta2,
                kappa,
                theta: theta * avg_eta2,
                sigma_v: sigma_v * avg_eta,
                rho: avg_rho,
            },
            pure_single_heston: None,
            slabs,
        };
        let mut cf = CamHybridHestonCharFunc {
            tau,
            factors: vec![factor],
            gauss_var_addon: total_gauss_var.max_val(U::zero()),
            quanto_log_shift: U::zero(),
            passive_gaussian_var: None,
        };
        let q_log = if group.has_quanto_drift {
            let ln_neg_i = cf.ln_cf_raw(Complex::new(U::zero(), -U::one()), U::from_f64(tau));
            cf.quanto_log_shift = ln_neg_i.re;
            ln_neg_i.re - quanto_const_integral - fx_cov_integral
        } else {
            U::zero()
        };
        (cf, q_log)
    };

    let (cf, sv_q_log) = cf_and_q;
    let eff_fwd = if group.has_quanto_drift {
        lift_m(group.eff_fwd_base) * (sv_q_log + lift_m(group.extra_quanto_log)).exp()
    } else {
        lift_m(group.eff_fwd_base)
    };
    let df = lift_m(group.df);
    let scale = lift_m(group.scale);
    let strikes_u: Vec<U> = group.strikes.iter().copied().map(&lift_m).collect();

    // Price calls via shared strip, then convert any put quotes via exact put-call parity!
    let (calls, _) =
        price_strip_from_hybrid_cf(&cf, eff_fwd, df, &strikes_u, true, cos_config, false)?;
    let exp_u = U::from_f64(tau);
    let mut model_prices = Vec::with_capacity(calls.len());
    let mut target_prices = Vec::with_capacity(calls.len());
    for (((&c_px, &k), &is_call), &q_kind) in calls
        .iter()
        .zip(&strikes_u)
        .zip(&group.is_calls)
        .zip(&group.quotes)
    {
        let raw = if is_call {
            c_px
        } else {
            c_px - df * (eff_fwd - k)
        };
        model_prices.push(scale * raw);
        let tp = match q_kind {
            CamHestonSmileQuoteKind::Price(p) => lift_m(p),
            CamHestonSmileQuoteKind::BlackVol(v) => {
                scale * black76_price(eff_fwd, k, lift_m(v), exp_u, df, is_call)
            }
        };
        target_prices.push(tp);
    }
    Ok(CalibGroupEval {
        eff_fwd,
        model_prices,
        target_prices,
    })
}

struct SmileCalibrationCoreOutput<T: Real> {
    v0: T,
    kappa: T,
    theta: T,
    sigma_v: T,
    rho: T,
    rmse: T,
    max_abs_error: T,
    gradient_norm: f64,
    hessian_condition_number: f64,
    model_prices: Vec<T>,
    ift_jacobian_dtheta_dq: DMatrix<f64>,
}

/// Core Levenberg–Marquardt + damped Newton optimality polish + SVD conditioning check +
/// exact 1st- & 2nd-order `<T: Real>` optimality IFT lift shared by FX and EQ smile calibrators.
#[allow(clippy::too_many_arguments)]
fn run_smile_calibration_core<T: Real, const P: usize>(
    groups: &[CalibExpiryGroup<T>],
    m_quotes: usize,
    init_v0: T,
    init_kappa: T,
    init_theta: T,
    init_sigma_v: T,
    init_rho: T,
    rho_center: f64,
    rho_radius: f64,
    config: &CamHestonCalibrationConfig,
) -> CamResult<SmileCalibrationCoreOutput<T>> {
    let p_dim = if config.calibrate_kappa { 5 } else { 4 };
    debug_assert_eq!(p_dim, P);
    let rho_rad_max = 0.995 * rho_radius;

    let init_rho_clamped = ((init_rho.val() - rho_center) / rho_rad_max).clamp(-0.98, 0.98);
    let mut u_prior = [0.0_f64; P];
    u_prior[0] = init_v0.val().clamp(1e-5, 5.0).ln();
    u_prior[1] = init_theta.val().clamp(1e-5, 5.0).ln();
    u_prior[2] = init_sigma_v.val().clamp(1e-4, 5.0).ln();
    u_prior[3] = init_rho_clamped.atanh();
    if config.calibrate_kappa {
        u_prior[4] = init_kappa.val().clamp(1e-3, 25.0).ln();
    }

    let x0 = DVector::from_column_slice(&u_prior);
    let fixed_kappa0 = init_kappa.val();
    let n_res = m_quotes + if config.ridge_lambda > 0.0 { p_dim } else { 0 };
    let sqrt_ridge = config.ridge_lambda.sqrt();

    let eval_lm = |x: &DVector<f64>| -> (DVector<f64>, DMatrix<f64>) {
        let mut r = DVector::zeros(n_res);
        let mut j = DMatrix::zeros(n_res, p_dim);
        let u_d: [Dual<P>; P] = std::array::from_fn(|a| Dual::<P>::variable(x[a], a));
        let (v0, kappa, theta, sigma_v, rho) = unpack_unconstrained_heston(
            &u_d,
            Dual::from_value(fixed_kappa0),
            config.calibrate_kappa,
            rho_center,
            rho_rad_max,
        );
        for g in groups {
            let Ok(ev) = eval_group_prices_and_targets(
                g,
                |m: T| Dual::<P>::from_value(m.val()),
                v0,
                kappa,
                theta,
                sigma_v,
                rho,
                &config.cos_config,
            ) else {
                r.fill(1e6);
                return (r, j);
            };
            for (local_i, &q_idx) in g.quote_indices.iter().enumerate() {
                let sw = g.weights[local_i].sqrt();
                let diff = ev.model_prices[local_i] - ev.target_prices[local_i];
                r[q_idx] = sw * diff.val;
                for a in 0..p_dim {
                    j[(q_idx, a)] = sw * diff.d[a];
                }
            }
        }
        if config.ridge_lambda > 0.0 {
            for a in 0..p_dim {
                r[m_quotes + a] = sqrt_ridge * (x[a] - u_prior[a]);
                j[(m_quotes + a, a)] = sqrt_ridge;
            }
        }
        (r, j)
    };

    let sol = levenberg_marquardt(x0, eval_lm, config.tol, config.max_iter).map_err(|_| {
        CrossAssetError::CalibrationFailed {
            step: 0,
            reason: "Levenberg-Marquardt solver failed to converge",
        }
    })?;
    let mut u_star: [f64; P] = std::array::from_fn(|a| sol[a]);

    // Exact primal optimality gradient G(u, q_0) and exact full second-order Hessian H(u, q_0)
    // via a single Dual2<P> pass over all quotes (including residual * d^2 (P - P_target) / du^2!).
    let eval_gh = |u_arr: &[f64; P]| -> CamResult<(DVector<f64>, DMatrix<f64>)> {
        let u_d2: [Dual2<P>; P] = std::array::from_fn(|a| Dual2::<P>::variable(u_arr[a], a));
        let (v0, kappa, theta, sigma_v, rho) = unpack_unconstrained_heston(
            &u_d2,
            Dual2::from_value(fixed_kappa0),
            config.calibrate_kappa,
            rho_center,
            rho_rad_max,
        );
        let mut grad = DVector::<f64>::zeros(p_dim);
        let mut hess = DMatrix::<f64>::zeros(p_dim, p_dim);
        for g in groups {
            let ev = eval_group_prices_and_targets(
                g,
                |m: T| Dual2::<P>::from_value(m.val()),
                v0,
                kappa,
                theta,
                sigma_v,
                rho,
                &config.cos_config,
            )?;
            for (local_i, (&pm, &pt)) in ev.model_prices.iter().zip(&ev.target_prices).enumerate() {
                let w = g.weights[local_i];
                let diff = pm - pt;
                for a in 0..p_dim {
                    grad[a] += w * diff.val * diff.d1[a];
                    for b in a..p_dim {
                        let hij = w * (diff.d1[a] * diff.d1[b] + diff.val * diff.d2[a][b]);
                        hess[(a, b)] += hij;
                        if b != a {
                            hess[(b, a)] += hij;
                        }
                    }
                }
            }
        }
        if config.ridge_lambda > 0.0 {
            for a in 0..p_dim {
                grad[a] += config.ridge_lambda * (u_arr[a] - u_prior[a]);
                hess[(a, a)] += config.ridge_lambda;
            }
        }
        Ok((grad, hess))
    };

    // Exact damped Newton polish driving ||G(u*, q_0)||_inf -> machine precision so
    // Dual2 IFT matches 2nd-order central FD tightly even at nonzero calibration residual.
    let (mut g_primal, mut h_primal) = eval_gh(&u_star)?;
    let mut grad_inf = g_primal.amax();
    for _ in 0..10 {
        if grad_inf <= 1e-13 {
            break;
        }
        let Some(step) = h_primal.clone().lu().solve(&(-&g_primal)) else {
            break;
        };
        if step.iter().any(|v| !v.is_finite()) {
            break;
        }
        let mut alpha = 1.0_f64;
        let mut improved = false;
        for _ in 0..8 {
            let cand: [f64; P] = std::array::from_fn(|a| u_star[a] + alpha * step[a]);
            if let Ok((gc, hc)) = eval_gh(&cand) {
                let gi = gc.amax();
                if gi.is_finite() && gi < grad_inf {
                    u_star = cand;
                    g_primal = gc;
                    h_primal = hc;
                    grad_inf = gi;
                    improved = true;
                    break;
                }
            }
            alpha *= 0.5;
        }
        if !improved {
            break;
        }
    }

    // Strict interior & stationarity & SVD conditioning checks:
    let (v0_0, kappa_0, theta_0, sigma_v_0, rho_0) = unpack_unconstrained_heston(
        &u_star,
        fixed_kappa0,
        config.calibrate_kappa,
        rho_center,
        rho_rad_max,
    );
    check_interior_optimum(
        v0_0,
        kappa_0,
        theta_0,
        sigma_v_0,
        rho_0,
        rho_center,
        rho_radius,
        config.calibrate_kappa,
    )?;
    req(
        grad_inf.is_finite() && grad_inf <= config.stationarity_tol,
        CrossAssetError::CalibrationFailed {
            step: 0,
            reason: "calibration failed interior stationarity check",
        },
    )?;

    let (h_inv, hessian_condition_number) =
        invert_hessian_svd_strict(&h_primal, config.max_condition_number)?;

    // Primal physical-coordinate sensitivity matrix d theta_phys* / d q = J_phys * (-H_0^{-1} G_q),
    // accounting for discounted Black76 Vega (and Vanna in Quanto mode) on BlackVol quotes:
    let u_star_d: [Dual<P>; P] = std::array::from_fn(|a| Dual::<P>::variable(u_star[a], a));
    let (v0_d, kappa_d, theta_d, sigma_v_d, rho_d) = unpack_unconstrained_heston(
        &u_star_d,
        Dual::from_value(fixed_kappa0),
        config.calibrate_kappa,
        rho_center,
        rho_rad_max,
    );
    let mut g_q = DMatrix::<f64>::zeros(p_dim, m_quotes);
    for g in groups {
        let ev = eval_group_prices_and_targets(
            g,
            |m: T| Dual::<P>::from_value(m.val()),
            v0_d,
            kappa_d,
            theta_d,
            sigma_v_d,
            rho_d,
            &config.cos_config,
        )?;
        for (local_i, &q_idx) in g.quote_indices.iter().enumerate() {
            let w = g.weights[local_i];
            let diff = ev.model_prices[local_i] - ev.target_prices[local_i];
            match g.quotes[local_i] {
                CamHestonSmileQuoteKind::Price(_) => {
                    for a in 0..p_dim {
                        g_q[(a, q_idx)] = -w * diff.d[a];
                    }
                }
                CamHestonSmileQuoteKind::BlackVol(v) => {
                    let p_bs = black76_price(
                        Dual2::<2>::variable(ev.eff_fwd.val, 0),
                        Dual2::from_value(g.strikes[local_i].val()),
                        Dual2::<2>::variable(v.val(), 1),
                        Dual2::from_value(g.expiry),
                        Dual2::from_value(g.df.val()),
                        g.is_calls[local_i],
                    ) * g.scale.val();
                    let dp_dv = p_bs.d1[1];
                    let d2p_df_dv = p_bs.d2[0][1];
                    for a in 0..p_dim {
                        g_q[(a, q_idx)] =
                            -w * (dp_dv * diff.d[a] + diff.val * d2p_df_dv * ev.eff_fwd.d[a]);
                    }
                }
            }
        }
    }
    let mut ift_jac = -&h_inv * g_q;
    let th_rho = u_star[3].tanh();
    let dphys_du = [
        v0_0,
        theta_0,
        sigma_v_0,
        rho_rad_max * (1.0 - th_rho * th_rho),
        kappa_0,
    ];
    for a in 0..p_dim {
        for col in 0..m_quotes {
            ift_jac[(a, col)] *= dphys_du[a];
        }
    }

    // Active-AD unconstrained prior (constructed only when ridge_lambda > 0 so zero tape nodes
    // are allocated on unregularized calibrations and exact prior AD lanes propagate when active):
    let u_prior_t: Option<[T; P]> = if config.ridge_lambda > 0.0 {
        let mut up = [T::zero(); P];
        up[0] = init_v0
            .max_val(T::from_f64(1e-5))
            .min_val(T::from_f64(5.0))
            .ln();
        up[1] = init_theta
            .max_val(T::from_f64(1e-5))
            .min_val(T::from_f64(5.0))
            .ln();
        up[2] = init_sigma_v
            .max_val(T::from_f64(1e-4))
            .min_val(T::from_f64(5.0))
            .ln();
        let rho_scaled = ((init_rho - T::from_f64(rho_center)) / rho_rad_max)
            .max_val(T::from_f64(-0.98))
            .min_val(T::from_f64(0.98));
        up[3] = ((T::one() + rho_scaled) / (T::one() - rho_scaled)).ln() * 0.5;
        if config.calibrate_kappa {
            up[4] = init_kappa
                .max_val(T::from_f64(1e-3))
                .min_val(T::from_f64(25.0))
                .ln();
        }
        Some(up)
    } else {
        None
    };

    // Exact 1st- and 2nd-order <T: Real> IFT lift via residual-centering Newton passes
    // on the exact optimality gradient G(u_t, q_t) = 0 evaluated via ForwardJet<T, P>!
    let mut u_t: [T; P] = std::array::from_fn(|a| T::from_f64(u_star[a]));
    let passes = if T::needs_second_order() { 2 } else { 1 };
    for _ in 0..passes {
        let u_jet: [ForwardJet<T, P>; P] =
            std::array::from_fn(|a| ForwardJet::<T, P>::variable(u_t[a], a));
        let (v0_j, kappa_j, theta_j, sigma_v_j, rho_j) = unpack_unconstrained_heston(
            &u_jet,
            ForwardJet::from_const(init_kappa),
            config.calibrate_kappa,
            rho_center,
            rho_rad_max,
        );
        let mut grad_t = vec![T::zero(); p_dim];
        for g in groups {
            let ev_j = eval_group_prices_and_targets(
                g,
                ForwardJet::<T, P>::from_const,
                v0_j,
                kappa_j,
                theta_j,
                sigma_v_j,
                rho_j,
                &config.cos_config,
            )?;
            for (local_i, (&pm, &pt)) in ev_j
                .model_prices
                .iter()
                .zip(&ev_j.target_prices)
                .enumerate()
            {
                let w = g.weights[local_i];
                let diff = pm - pt;
                for a in 0..p_dim {
                    grad_t[a] += diff.val * diff.d[a] * w;
                }
            }
        }
        if let Some(ref up) = u_prior_t {
            for a in 0..p_dim {
                grad_t[a] += (u_t[a] - up[a]) * config.ridge_lambda;
            }
        }

        let mut active = T::needs_second_order();
        let mut g_centered = Vec::with_capacity(p_dim);
        for gv in grad_t {
            cfin(gv, "optimality gradient during IFT lift")?;
            let c = gv - T::from_f64(gv.val());
            active |= c.has_nonzero_derivative_lanes();
            g_centered.push(c);
        }
        if !active {
            break;
        }
        let delta = apply_f64_mat_to_t_vec(&h_inv, &g_centered);
        for a in 0..p_dim {
            u_t[a] -= delta[a];
            cfin(u_t[a], "IFT-lifted unconstrained Heston parameter")?;
        }
    }

    let (v0_l, kappa_l, theta_l, sigma_v_l, rho_l) = unpack_unconstrained_heston(
        &u_t,
        init_kappa,
        config.calibrate_kappa,
        rho_center,
        rho_rad_max,
    );

    // Evaluate final fitted prices and error metrics in T:
    let mut model_prices = vec![T::zero(); m_quotes];
    let mut sq_sum = T::zero();
    let mut max_abs = T::zero();
    for g in groups {
        let ev = eval_group_prices_and_targets(
            g,
            |m: T| m,
            v0_l,
            kappa_l,
            theta_l,
            sigma_v_l,
            rho_l,
            &config.cos_config,
        )?;
        for (local_i, &q_idx) in g.quote_indices.iter().enumerate() {
            let p = ev.model_prices[local_i];
            model_prices[q_idx] = p;
            let err = p - ev.target_prices[local_i];
            sq_sum += err * err;
            max_abs = max_abs.max_val(err.abs());
        }
    }
    let rmse = smooth_sqrt_pos(sq_sum / (m_quotes as f64));

    Ok(SmileCalibrationCoreOutput {
        v0: v0_l,
        kappa: kappa_l,
        theta: theta_l,
        sigma_v: sigma_v_l,
        rho: rho_l,
        rmse,
        max_abs_error: max_abs,
        gradient_norm: grad_inf,
        hessian_condition_number,
        model_prices,
        ift_jacobian_dtheta_dq: ift_jac,
    })
}

fn validate_smile_quotes<T: Real>(
    quotes: &[CamHestonSmileQuote<T>],
    p_dim: usize,
    config: &CamHestonCalibrationConfig,
) -> CamResult<()> {
    req(
        config.max_iter >= 1,
        CrossAssetError::NonFiniteInput("calibration max_iter >= 1"),
    )?;
    req(
        config.tol.is_finite() && config.tol > 0.0,
        CrossAssetError::NonFiniteInput("calibration tol > 0"),
    )?;
    req(
        config.ridge_lambda.is_finite() && config.ridge_lambda >= 0.0,
        CrossAssetError::NonFiniteInput("calibration ridge_lambda >= 0"),
    )?;
    req(
        config.max_condition_number.is_finite() && config.max_condition_number > 1.0,
        CrossAssetError::NonFiniteInput("calibration max_condition_number > 1"),
    )?;
    req(
        config.stationarity_tol.is_finite() && config.stationarity_tol > 0.0,
        CrossAssetError::NonFiniteInput("calibration stationarity_tol > 0"),
    )?;
    req(
        !quotes.is_empty(),
        CrossAssetError::ParameterLengthMismatch("smile calibration requires at least one quote"),
    )?;
    if config.ridge_lambda == 0.0 {
        req(
            quotes.len() >= p_dim,
            CrossAssetError::ParameterLengthMismatch(
                "unregularized smile calibration requires at least as many quotes as parameters",
            ),
        )?;
    }
    for q in quotes {
        cwin(0.0, q.expiry, true, "calibration quote expiry > 0")?;
        cpos(q.strike, "calibration quote strike > 0")?;
        req(
            q.weight.is_finite() && q.weight > 0.0,
            CrossAssetError::NonFiniteInput("calibration quote weight > 0"),
        )?;
        match q.quote {
            CamHestonSmileQuoteKind::Price(p) => {
                cnneg(p, "calibration quote price >= 0")?;
            }
            CamHestonSmileQuoteKind::BlackVol(v) => {
                cpos(v, "calibration quote Black vol > 0")?;
            }
        }
    }
    Ok(())
}

/// Groups quotes by identical `expiry` (within `1e-13`) while preserving original quote indices.
fn group_quote_expiries<T: Real>(quotes: &[CamHestonSmileQuote<T>]) -> Vec<(f64, Vec<usize>)> {
    let mut groups: Vec<(f64, Vec<usize>)> = Vec::new();
    for (idx, q) in quotes.iter().enumerate() {
        if let Some((_, list)) = groups
            .iter_mut()
            .find(|(exp, _)| (*exp - q.expiry).abs() <= 1e-13)
        {
            list.push(idx);
        } else {
            groups.push((q.expiry, vec![idx]));
        }
    }
    groups
}

/// Calibrates an [`FxHestonComponent`] `(v0, theta, sigma_v, rho_fx_var [, kappa])` to FX option
/// smile quotes under coupled domestic & foreign `LGM1F` interest rates via Levenberg–Marquardt,
/// damped Newton optimality polish, strict interior-stationarity & SVD conditioning checks, and
/// exact `<T: Real>` (`Dual`, `Dual2`, `TapeVar`) optimality IFT lifting.
#[allow(clippy::too_many_arguments)]
pub fn calibrate_cam_fx_heston_smile<T: Real>(
    ir_dom: &IrLgm1fParametrization<T>,
    ir_for: &IrLgm1fParametrization<T>,
    dom_curve: &impl YieldTermStructure<T>,
    for_curve: &impl YieldTermStructure<T>,
    initial_fx: &FxHestonComponent<T>,
    rho_dom_for: T,
    rho_dom_fx: T,
    rho_for_fx: T,
    initial_rho_fx_var: T,
    rho_dom_var: T,
    rho_for_var: T,
    quotes: &[CamHestonSmileQuote<T>],
    config: &CamHestonCalibrationConfig,
) -> CamResult<CamFxHestonCalibrationResult<T>> {
    TapeScope::rollback_on_err(|| {
        let p_dim = if config.calibrate_kappa { 5 } else { 4 };
        validate_smile_quotes(quotes, p_dim, config)?;

        let o = T::one();
        let corr4 = vec![
            vec![o, rho_dom_for, rho_dom_fx, rho_dom_var],
            vec![rho_dom_for, o, rho_for_fx, rho_for_var],
            vec![rho_dom_fx, rho_for_fx, o, initial_rho_fx_var],
            vec![rho_dom_var, rho_for_var, initial_rho_fx_var, o],
        ];
        validate_correlation_matrix(&corr4, 4)?;
        let (rho_center, rho_radius) = psd_feasible_rho_interval(&corr4, 2, 3)?;

        let knots = merge_sorted_knots(
            &merge_sorted_knots(ir_dom.knot_times(), ir_for.knot_times()),
            initial_fx.knot_times(),
        );

        let grouped = group_quote_expiries(quotes);
        let mut calib_groups = Vec::with_capacity(grouped.len());
        for (expiry, indices) in grouped {
            let pd = cpos(dom_curve.discount_factor(expiry), "dom DF > 0")?;
            let pf = cpos(for_curve.discount_factor(expiry), "for DF > 0")?;
            let fwd = cpos(initial_fx.spot0() * pf / pd, "FX forward > 0")?;

            let ir_zero = passive_zero(ir_dom.zeta(expiry)) && passive_zero(ir_for.zeta(expiry));
            let is_pure = ir_zero && initial_fx.has_unit_vol_scale();
            let h0_t = ir_dom.h(expiry);
            let hc_t = ir_for.h(expiry);

            let panels = if is_pure {
                Vec::new()
            } else {
                build_slab_panels(0.0, expiry, &knots, DEFAULT_SLABS)
            };
            let slabs = panels
                .into_iter()
                .map(|(a, b)| {
                    let dt = b - a;
                    let mid = 0.5 * (a + b);
                    let half = 0.5 * dt;
                    let pts = std::array::from_fn(|idx| {
                        let u = mid + half * CALIB_GL4_X[idx];
                        let g0 = (h0_t - ir_dom.h(u)) * ir_dom.alpha(u);
                        let gc = (hc_t - ir_for.h(u)) * ir_for.alpha(u);
                        CalibPanelPoint {
                            u,
                            eta: initial_fx.vol_scale(u),
                            vg: g0 * g0 + gc * gc - rho_dom_for * g0 * gc * 2.0,
                            bgx: rho_dom_fx * g0 - rho_for_fx * gc,
                            bgv: rho_dom_var * g0 - rho_for_var * gc,
                            muv: rho_dom_var * g0,
                            qs: T::zero(),
                            fx_cov_terms: Vec::new(),
                        }
                    });
                    CalibSlabData { dt, mid, pts }
                })
                .collect();

            let mut strikes = Vec::with_capacity(indices.len());
            let mut is_calls = Vec::with_capacity(indices.len());
            let mut quote_kinds = Vec::with_capacity(indices.len());
            let mut weights = Vec::with_capacity(indices.len());
            for &idx in &indices {
                let q = &quotes[idx];
                strikes.push(q.strike);
                is_calls.push(q.is_call);
                quote_kinds.push(q.quote);
                weights.push(q.weight);
            }

            calib_groups.push(CalibExpiryGroup {
                expiry,
                eff_fwd_base: fwd,
                df: pd,
                scale: T::one(),
                extra_quanto_log: T::zero(),
                has_quanto_drift: false,
                is_pure_constant_heston: is_pure,
                slabs,
                quote_indices: indices,
                strikes,
                is_calls,
                quotes: quote_kinds,
                weights,
            });
        }

        let out = if config.calibrate_kappa {
            run_smile_calibration_core::<T, 5>(
                &calib_groups,
                quotes.len(),
                initial_fx.v0(),
                initial_fx.kappa(),
                initial_fx.theta(),
                initial_fx.sigma_v(),
                initial_rho_fx_var,
                rho_center,
                rho_radius,
                config,
            )?
        } else {
            run_smile_calibration_core::<T, 4>(
                &calib_groups,
                quotes.len(),
                initial_fx.v0(),
                initial_fx.kappa(),
                initial_fx.theta(),
                initial_fx.sigma_v(),
                initial_rho_fx_var,
                rho_center,
                rho_radius,
                config,
            )?
        };

        let fx = FxHestonComponent::try_with_vol_scale(
            initial_fx.spot0(),
            out.v0,
            out.kappa,
            out.theta,
            out.sigma_v,
            initial_fx.knot_times().to_vec(),
            initial_fx.vol_scales().to_vec(),
        )?;

        Ok(CamFxHestonCalibrationResult {
            fx,
            rho_fx_var: out.rho,
            rmse: out.rmse,
            max_abs_error: out.max_abs_error,
            gradient_norm: out.gradient_norm,
            hessian_condition_number: out.hessian_condition_number,
            model_prices: out.model_prices,
            ift_jacobian_dtheta_dq: out.ift_jacobian_dtheta_dq,
        })
    })
}

/// Calibrates an [`EqHestonComponent`] `(v0, theta, sigma_v, rho_eq_var [, kappa])` inside a
/// [`CrossAssetHestonModel`] to equity option smile quotes (`Native`, `Composite` with BS FX, or
/// `Quanto` against BS or Heston FX) via Levenberg–Marquardt, damped Newton optimality polish,
/// strict interior-stationarity & SVD conditioning checks, and exact `<T: Real>` (`Dual`, `Dual2`,
/// `TapeVar`) optimality IFT lifting.
pub fn calibrate_cam_eq_heston_smile<T: Real>(
    model: &CrossAssetHestonModel<T>,
    eq_idx: usize,
    settlement_ccy_idx: usize,
    curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
    mode: CrossAssetLgmEqPayoffMode<T>,
    quotes: &[CamHestonSmileQuote<T>],
    config: &CamHestonCalibrationConfig,
) -> CamResult<CamEqHestonCalibrationResult<T>> {
    TapeScope::rollback_on_err(|| {
        let eng = AnalyticCrossAssetLgmEqHestonEngine::try_new(model, eq_idx, settlement_ccy_idx)?
            .with_cos_config(config.cos_config);
        req(
            curves.num_ir_curves() == model.num_currencies(),
            CrossAssetError::ComponentCountMismatch("curves count must equal num_currencies"),
        )?;
        let p_dim = if config.calibrate_kappa { 5 } else { 4 };
        validate_smile_quotes(quotes, p_dim, config)?;

        let eq = eng.eq_heston();
        let (c, d) = (eq.currency_idx(), settlement_ccy_idx);
        let f_s = model.eq_spot_factor_idx(eq_idx);
        let f_v = model.eq_var_factor_idx(eq_idx).unwrap();
        let (rho_center, rho_radius) = psd_feasible_rho_interval(&model.corr, f_s, f_v)?;

        if matches!(mode, CrossAssetLgmEqPayoffMode::Composite)
            && c != d
            && ((c > 0 && model.fx[c - 1].is_heston()) || (d > 0 && model.fx[d - 1].is_heston()))
        {
            return Err(CrossAssetError::CalibrationFailed {
                step: 0,
                reason: "calibrate_cam_eq_heston_smile Composite mode requires BS FX legs; calibrate equity smile in Native or Quanto mode when FX is Heston",
            });
        }

        let x0 = model.initial_state();
        let fx_spot_c_to_d = eng.fx_spot_c_to_d(&x0)?;
        let knots = model.collect_all_knots();
        let rate = model.max_rate_scale();

        let mut fx_go_cache = Vec::new();
        for &ccy in &[c, d] {
            if ccy > 0 {
                let fx_idx = ccy - 1;
                if let CamFxComponent::Heston(fh) = &model.fx[fx_idx]
                    && !fx_go_cache.iter().any(|&(j, _)| j == fx_idx)
                {
                    fx_go_cache.push((
                        fx_idx,
                        grzelak_oosterlee_sqrt_v_params(
                            fh.v0(),
                            fh.kappa(),
                            fh.theta(),
                            fh.sigma_v(),
                        ),
                    ));
                }
            }
        }

        let grouped = group_quote_expiries(quotes);
        let mut calib_groups = Vec::with_capacity(grouped.len());
        for (expiry, indices) in grouped {
            let p_c = cpos(curves.ir_discount_factor(c, expiry), "eq-ccy DF > 0")?;
            let p_d = if d == c {
                p_c
            } else {
                cpos(curves.ir_discount_factor(d, expiry), "settle-ccy DF > 0")?
            };
            let q_div = cpos(eq.dividend_discount(expiry), "eq Q(0, T) > 0")?;

            let (eff_fwd_base, df, scale, has_quanto_drift) = match mode {
                CrossAssetLgmEqPayoffMode::Native => {
                    (eq.spot0() * q_div / p_c, p_c, fx_spot_c_to_d, false)
                }
                CrossAssetLgmEqPayoffMode::Composite => (
                    fx_spot_c_to_d * eq.spot0() * q_div / p_d,
                    p_d,
                    T::one(),
                    false,
                ),
                CrossAssetLgmEqPayoffMode::Quanto { fx_conversion_rate } => {
                    cpos(fx_conversion_rate, "quanto fx_conversion_rate > 0")?;
                    (eq.spot0() * q_div / p_c, p_d, fx_conversion_rate, c != d)
                }
            };

            let ir_c = &model.ir[c];
            let ir_d = &model.ir[d];
            let hc_t = ir_c.h(expiry);
            let hd_t = ir_d.h(expiry);
            let f_zc = model.ir_factor_idx(c);
            let f_zd = model.ir_factor_idx(d);
            let rho_zc_s = model.corr[f_zc][f_s];
            let rho_zc_v = model.corr[f_zc][f_v];
            let rho_zd_s = model.corr[f_zd][f_s];
            let rho_zd_v = model.corr[f_zd][f_v];
            let rho_zc_zd = model.corr[f_zc][f_zd];

            let is_pure = matches!(mode, CrossAssetLgmEqPayoffMode::Native)
                || (c == d && !matches!(mode, CrossAssetLgmEqPayoffMode::Quanto { .. }));
            let is_pure = is_pure && passive_zero(ir_c.zeta(expiry)) && eq.has_unit_vol_scale();

            let extra_quanto_log = if has_quanto_drift {
                integrate_piecewise_1d(0.0, expiry, &knots, rate, |u| {
                    let gc = (hc_t - ir_c.h(u)) * ir_c.alpha(u);
                    let gd = (hd_t - ir_d.h(u)) * ir_d.alpha(u);
                    let mut q_zc = rho_zc_zd * gd - gc;
                    if c > 0 {
                        let fx_c = c - 1;
                        let f_xc = model.fx_spot_factor_idx(fx_c);
                        let (sig_fx, _) =
                            eng.fx_vol_proxy_at(fx_c, 0.0, expiry, u, &x0, &fx_go_cache);
                        q_zc += model.corr[f_zc][f_xc] * sig_fx;
                    }
                    if d > 0 {
                        let fx_d = d - 1;
                        let f_xd = model.fx_spot_factor_idx(fx_d);
                        let (sig_fx, _) =
                            eng.fx_vol_proxy_at(fx_d, 0.0, expiry, u, &x0, &fx_go_cache);
                        q_zc -= model.corr[f_zc][f_xd] * sig_fx;
                    }
                    -(gc * q_zc)
                })
            } else {
                T::zero()
            };

            let panels = if is_pure {
                Vec::new()
            } else {
                build_slab_panels(0.0, expiry, &knots, DEFAULT_SLABS)
            };
            let slabs = panels
                .into_iter()
                .map(|(a, b)| {
                    let dt = b - a;
                    let mid = 0.5 * (a + b);
                    let half = 0.5 * dt;
                    let pts = std::array::from_fn(|idx| {
                        let u = mid + half * CALIB_GL4_X[idx];
                        let eta = eq.vol_scale(u);
                        if matches!(mode, CrossAssetLgmEqPayoffMode::Composite) && c != d {
                            let gd = (hd_t - ir_d.h(u)) * ir_d.alpha(u);
                            let mut g_loads = [(0usize, T::zero()); 3];
                            g_loads[0] = (f_zd, gd);
                            let mut g_len = 1;
                            if c > 0 {
                                g_loads[g_len] = (
                                    model.fx_spot_factor_idx(c - 1),
                                    model.fx[c - 1].as_bs().unwrap().sigma(u),
                                );
                                g_len += 1;
                            }
                            if d > 0 {
                                g_loads[g_len] = (
                                    model.fx_spot_factor_idx(d - 1),
                                    -model.fx[d - 1].as_bs().unwrap().sigma(u),
                                );
                                g_len += 1;
                            }
                            let vg = eng.sparse_inner(&g_loads[..g_len], &g_loads[..g_len]);
                            let bgx = eng.sparse_inner(&g_loads[..g_len], &[(f_s, T::one())]);
                            let bgv = eng.sparse_inner(&g_loads[..g_len], &[(f_v, T::one())]);
                            CalibPanelPoint {
                                u,
                                eta,
                                vg,
                                bgx,
                                bgv,
                                muv: bgv,
                                qs: T::zero(),
                                fx_cov_terms: Vec::new(),
                            }
                        } else if has_quanto_drift {
                            let gc = (hc_t - ir_c.h(u)) * ir_c.alpha(u);
                            let gd = (hd_t - ir_d.h(u)) * ir_d.alpha(u);
                            let mut qs = rho_zd_s * gd - rho_zc_s * gc;
                            let mut muv = rho_zd_v * gd;
                            let mut fx_cov_terms = Vec::new();
                            if c > 0 {
                                let fx_c = c - 1;
                                let f_xc = model.fx_spot_factor_idx(fx_c);
                                let (sig_fx, sv_info) =
                                    eng.fx_vol_proxy_at(fx_c, 0.0, expiry, u, &x0, &fx_go_cache);
                                qs += model.corr[f_s][f_xc] * sig_fx;
                                muv += model.corr[f_v][f_xc] * sig_fx;
                                if let Some((kf, svf, f_vf, eta_f)) = sv_info {
                                    let rho_vv = model.corr[f_v][f_vf];
                                    fx_cov_terms.push((
                                        kf,
                                        svf,
                                        model.corr[f_s][f_xc] * eta * eta_f * rho_vv,
                                    ));
                                }
                            }
                            if d > 0 {
                                let fx_d = d - 1;
                                let f_xd = model.fx_spot_factor_idx(fx_d);
                                let (sig_fx, sv_info) =
                                    eng.fx_vol_proxy_at(fx_d, 0.0, expiry, u, &x0, &fx_go_cache);
                                qs -= model.corr[f_s][f_xd] * sig_fx;
                                muv -= model.corr[f_v][f_xd] * sig_fx;
                                if let Some((kf, svf, f_vf, eta_f)) = sv_info {
                                    let rho_vv = model.corr[f_v][f_vf];
                                    fx_cov_terms.push((
                                        kf,
                                        svf,
                                        -model.corr[f_s][f_xd] * eta * eta_f * rho_vv,
                                    ));
                                }
                            }
                            CalibPanelPoint {
                                u,
                                eta,
                                vg: gc * gc,
                                bgx: rho_zc_s * gc,
                                bgv: rho_zc_v * gc,
                                muv,
                                qs,
                                fx_cov_terms,
                            }
                        } else {
                            let gc = (hc_t - ir_c.h(u)) * ir_c.alpha(u);
                            CalibPanelPoint {
                                u,
                                eta,
                                vg: gc * gc,
                                bgx: rho_zc_s * gc,
                                bgv: rho_zc_v * gc,
                                muv: rho_zc_v * gc,
                                qs: T::zero(),
                                fx_cov_terms: Vec::new(),
                            }
                        }
                    });
                    CalibSlabData { dt, mid, pts }
                })
                .collect();

            let mut strikes = Vec::with_capacity(indices.len());
            let mut is_calls = Vec::with_capacity(indices.len());
            let mut quote_kinds = Vec::with_capacity(indices.len());
            let mut weights = Vec::with_capacity(indices.len());
            for &idx in &indices {
                let q = &quotes[idx];
                strikes.push(q.strike);
                is_calls.push(q.is_call);
                quote_kinds.push(q.quote);
                weights.push(q.weight);
            }

            calib_groups.push(CalibExpiryGroup {
                expiry,
                eff_fwd_base,
                df,
                scale,
                extra_quanto_log,
                has_quanto_drift,
                is_pure_constant_heston: is_pure,
                slabs,
                quote_indices: indices,
                strikes,
                is_calls,
                quotes: quote_kinds,
                weights,
            });
        }

        let init_rho = model.corr[f_s][f_v];
        let out = if config.calibrate_kappa {
            run_smile_calibration_core::<T, 5>(
                &calib_groups,
                quotes.len(),
                eq.v0(),
                eq.kappa(),
                eq.theta(),
                eq.sigma_v(),
                init_rho,
                rho_center,
                rho_radius,
                config,
            )?
        } else {
            run_smile_calibration_core::<T, 4>(
                &calib_groups,
                quotes.len(),
                eq.v0(),
                eq.kappa(),
                eq.theta(),
                eq.sigma_v(),
                init_rho,
                rho_center,
                rho_radius,
                config,
            )?
        };

        let eq_cal = EqHestonComponent::try_with_curves_and_scale(
            eq.currency_idx(),
            eq.spot0(),
            eq.dividend_curve().clone(),
            eq.repo_curve().cloned(),
            out.v0,
            out.kappa,
            out.theta,
            out.sigma_v,
            eq.knot_times().to_vec(),
            eq.vol_scales().to_vec(),
        )?;

        let mut updated_eq = model.eq.clone();
        updated_eq[eq_idx] = CamEqComponent::Heston(eq_cal.clone());
        let mut updated_corr = model.corr.clone();
        CrossAssetHestonModel::set_corr(&mut updated_corr, f_s, f_v, out.rho);
        let updated_model = CrossAssetHestonModel::try_new(
            model.ir.clone(),
            model.fx.clone(),
            updated_eq,
            updated_corr,
        )?;

        Ok(CamEqHestonCalibrationResult {
            model: updated_model,
            eq: eq_cal,
            rho_eq_var: out.rho,
            rmse: out.rmse,
            max_abs_error: out.max_abs_error,
            gradient_norm: out.gradient_norm,
            hessian_condition_number: out.hessian_condition_number,
            model_prices: out.model_prices,
            ift_jacobian_dtheta_dq: out.ift_jacobian_dtheta_dq,
        })
    })
}
