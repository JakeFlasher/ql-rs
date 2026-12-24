//! Multi-currency ORE-style Cross-Asset Model (`CrossAssetModel`) under the domestic
//! `LGM1F` numeraire measure $\mathbb{Q}^{N_0}$ and exact integration-by-parts Gaussian
//! step propagator (`CrossAssetStepPropagator`).

pub mod calibration;
pub mod com_implied_and_engine;
pub mod fx_eq_com;
mod fx_vega_par;
pub mod heston_sv;
pub mod implied_ts_and_lgm_eq;
pub mod inf_cr;
pub mod jy_and_cirpp;
pub mod lgm1f;
mod lgm_swaption_vega_par;

pub use calibration::*;
pub use com_implied_and_engine::*;
pub use fx_eq_com::*;
pub use fx_vega_par::*;
pub use heston_sv::*;
pub use implied_ts_and_lgm_eq::*;
pub use inf_cr::*;
pub use jy_and_cirpp::*;
pub use lgm_swaption_vega_par::*;
pub use lgm1f::*;

use crate::HwBondOptionError;
use nalgebra::{DMatrix, SymmetricEigen};
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::MathError;
use ql_math::quadrature::gauss_legendre;
use thiserror::Error;

/// Errors returned by [`CrossAssetModel`], [`IrLgm1fParametrization`], [`CrossAssetStepPropagator`],
/// and cross-asset calibration routines.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum CrossAssetError {
    #[error("invalid knot times: {0}")]
    InvalidKnotTimes(&'static str),
    #[error("parameter length mismatch: {0}")]
    ParameterLengthMismatch(&'static str),
    #[error("non-finite or out-of-domain input: {0}")]
    NonFiniteInput(&'static str),
    #[error("negative volatility parameter: {0}")]
    NegativeVolatility(&'static str),
    #[error("LGM H(t) must be strictly increasing: {0}")]
    NonIncreasingH(&'static str),
    #[error("invalid time window: {0}")]
    InvalidTimeWindow(&'static str),
    #[error("currency index {index} out of range for {count} currencies")]
    InvalidCurrencyIndex { index: usize, count: usize },
    #[error("component index {index} out of range for {count} components")]
    InvalidComponentIndex { index: usize, count: usize },
    #[error("cross-asset component count mismatch: {0}")]
    ComponentCountMismatch(&'static str),
    #[error("invalid correlation matrix: {0}")]
    InvalidCorrelationMatrix(&'static str),
    #[error("correlation or covariance matrix is not positive semi-definite")]
    NonPsdCorrelation,
    #[error("calendar or variance-floor arbitrage at calibration step {step} (expiry = {expiry})")]
    CalendarArbitrage { step: usize, expiry: f64 },
    #[error("calibration failed at step {step}: {reason}")]
    CalibrationFailed { step: usize, reason: &'static str },
    #[error(transparent)]
    BondOption(#[from] HwBondOptionError),
    #[error(transparent)]
    Math(#[from] MathError),
}

pub(crate) fn validate_correlation_matrix<T: Real>(
    corr: &[Vec<T>],
    expected_dim: usize,
) -> Result<(), CrossAssetError> {
    if corr.len() != expected_dim || corr.iter().any(|row| row.len() != expected_dim) {
        return Err(CrossAssetError::InvalidCorrelationMatrix(
            "correlation matrix dimensions must equal num_brownians x num_brownians",
        ));
    }
    if expected_dim == 0 {
        return Ok(());
    }
    for (i, row) in corr.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            if !val.all_lanes_finite() {
                return Err(CrossAssetError::NonFiniteInput("correlation entry"));
            }
            if i == j {
                if (val.val() - 1.0).abs() > 1e-12 {
                    return Err(CrossAssetError::InvalidCorrelationMatrix(
                        "correlation matrix must have unit diagonal",
                    ));
                }
            } else {
                if val.val().abs() > 1.0 + 1e-12 {
                    return Err(CrossAssetError::InvalidCorrelationMatrix(
                        "off-diagonal correlations must lie in [-1, 1]",
                    ));
                }
                if (val.val() - corr[j][i].val()).abs() > 1e-12 {
                    return Err(CrossAssetError::InvalidCorrelationMatrix(
                        "correlation matrix must be symmetric",
                    ));
                }
            }
        }
    }

    let sym = DMatrix::from_fn(expected_dim, expected_dim, |i, j| {
        if i == j {
            1.0
        } else {
            0.5 * (corr[i][j].val() + corr[j][i].val())
        }
    });
    let eig = SymmetricEigen::new(sym);
    let tol = -1e-11 * (expected_dim as f64);
    if eig
        .eigenvalues
        .iter()
        .any(|&ev| !ev.is_finite() || ev < tol)
    {
        return Err(CrossAssetError::NonPsdCorrelation);
    }
    Ok(())
}

/// Complete-pivoting Cholesky factorization $L L^\top = C$ for symmetric PSD matrices over `T: Real`.
///
/// Returns `(row_major_l, active_rank)`, where columns `0..active_rank` of `L` are active
/// and columns `active_rank..dim` are zero. Rejects indefinite matrices with [`CrossAssetError::NonPsdCorrelation`].
pub(crate) fn pivoted_cholesky_psd<T: Real>(
    cov: &[T],
    dim: usize,
) -> Result<(Vec<T>, usize), CrossAssetError> {
    if dim == 0 {
        return Ok((Vec::new(), 0));
    }
    let mut trace = 0.0;
    for i in 0..dim {
        let d = cov[i * dim + i];
        if !d.all_lanes_finite() {
            return Err(CrossAssetError::NonFiniteInput("step covariance diagonal"));
        }
        trace += d.val().max(0.0);
    }
    let neg_tol = -1e-10 * trace.max(1.0);
    for i in 0..dim {
        if cov[i * dim + i].val() < neg_tol {
            return Err(CrossAssetError::NonPsdCorrelation);
        }
    }
    if trace == 0.0 {
        return Ok((vec![T::zero(); dim * dim], 0));
    }

    let zero_tol = 1e-28 * trace;
    let mut work = cov.to_vec();
    let mut perm: Vec<usize> = (0..dim).collect();
    let mut l_mat = vec![T::zero(); dim * dim];
    let mut active_rank = 0;

    for k in 0..dim {
        let mut best_pos = k;
        let mut best_diag = work[perm[k] * dim + perm[k]].val();
        for (pos, &row_idx) in perm.iter().enumerate().skip(k) {
            let d = work[row_idx * dim + row_idx].val();
            if d < neg_tol {
                return Err(CrossAssetError::NonPsdCorrelation);
            }
            if d > best_diag {
                best_diag = d;
                best_pos = pos;
            }
        }
        if best_diag <= zero_tol {
            break;
        }
        perm.swap(k, best_pos);
        let piv = perm[k];
        let l_kk = work[piv * dim + piv].sqrt();
        l_mat[piv * dim + k] = l_kk;

        for &r in &perm[(k + 1)..dim] {
            l_mat[r * dim + k] = work[r * dim + piv] / l_kk;
        }
        for a in (k + 1)..dim {
            let ra = perm[a];
            let l_ak = l_mat[ra * dim + k];
            for &rb in &perm[a..dim] {
                let updated = work[ra * dim + rb] - l_ak * l_mat[rb * dim + k];
                work[ra * dim + rb] = updated;
                work[rb * dim + ra] = updated;
            }
        }
        active_rank = k + 1;
    }

    Ok((l_mat, active_rank))
}

/// Collects sorted deduplicated interior knot times strictly inside `(t0, t1)` and
/// integrates `integrand` on each smooth sub-interval via 16-point Gauss-Legendre quadrature.
pub(crate) fn integrate_piecewise_1d<T: Real>(
    t0: f64,
    t1: f64,
    interior_knots: &[f64],
    max_rate_scale: f64,
    mut integrand: impl FnMut(f64) -> T,
) -> T {
    if t1 <= t0 {
        return T::zero();
    }
    let rule = gauss_legendre(16);
    let nodes = rule.nodes();
    let weights = rule.weights();
    let rate = max_rate_scale.max(1.0);

    let mut bounds = Vec::with_capacity(interior_knots.len() + 2);
    bounds.push(t0);
    for &k in interior_knots {
        if k > t0 + 1e-13 && k < t1 - 1e-13 && k - *bounds.last().unwrap() > 1e-13 {
            bounds.push(k);
        }
    }
    bounds.push(t1);

    let mut total = T::zero();
    for pair in bounds.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let span = b - a;
        if span <= 0.0 {
            continue;
        }
        let n_sub = ((span * rate).ceil() as usize).clamp(1, 64);
        let sub_dt = span / (n_sub as f64);
        for s_idx in 0..n_sub {
            let sa = a + (s_idx as f64) * sub_dt;
            let sb = if s_idx + 1 == n_sub { b } else { sa + sub_dt };
            let mid = 0.5 * (sa + sb);
            let half = 0.5 * (sb - sa);
            let mut sub_sum = T::zero();
            for (&x, &w) in nodes.iter().zip(weights.iter()) {
                let u = mid + half * x;
                sub_sum += integrand(u) * w;
            }
            total += sub_sum * half;
        }
    }
    total
}

pub(crate) fn ir_rate_scale<T: Real>(ir: &IrLgm1fParametrization<T>) -> f64 {
    ir.segments.iter().fold(1.0_f64, |m, s| {
        m.max(s.kappa.val().abs() * 2.0)
            .max(s.alpha_rate.val().abs() * 2.0)
    })
}

/// Time-averaged 16-point Gauss-Legendre integral on `[t0, t1]` split at `knots`,
/// clamping nodes strictly inside each panel `[start, end)`.
pub(crate) fn integrate_avg_clamped_1d<T: Real>(
    t0: f64,
    t1: f64,
    knots: &[f64],
    rate_scale: f64,
    mut f: impl FnMut(f64) -> T,
) -> T {
    let dt_tot = t1 - t0;
    if dt_tot <= 0.0 {
        return f(t0);
    }
    let (rule, rate) = (gauss_legendre(16), rate_scale.max(1.0));
    let mut total = T::zero();
    let mut start = t0;
    let first = knots.partition_point(|&k| k <= t0);
    for end in knots[first..]
        .iter()
        .copied()
        .take_while(|&k| k < t1)
        .chain([t1])
    {
        let span = end - start;
        let n_sub = ((span * rate).ceil() as usize).clamp(1, 64);
        let h = span / (n_sub as f64);
        for s in 0..n_sub {
            let sa = start + (s as f64) * h;
            let sb = if s + 1 == n_sub { end } else { sa + h };
            let (mid, half, mut sub) = (0.5 * (sa + sb), 0.5 * (sb - sa), T::zero());
            for (&qx, &qw) in rule.nodes().iter().zip(rule.weights()) {
                sub += f((mid + half * qx).clamp(start, end.next_down())) * qw;
            }
            total += sub * (half / dt_tot);
        }
        start = end;
    }
    total
}

/// Piecewise 16-point Gauss-Legendre integral on `[t0, t1]` with strict interior node clamping.
pub(crate) fn integrate_clamped_1d<T: Real>(
    t0: f64,
    t1: f64,
    knots: &[f64],
    rate_scale: f64,
    f: impl FnMut(f64) -> T,
) -> T {
    if t1 <= t0 {
        T::zero()
    } else {
        integrate_avg_clamped_1d(t0, t1, knots, rate_scale, f) * (t1 - t0)
    }
}

/// Provider of currency discount curves for [`CrossAssetStepPropagator`].
pub trait CrossAssetCurveProvider<T: Real> {
    fn num_ir_curves(&self) -> usize;
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T;
}

impl<T: Real> CrossAssetCurveProvider<T> for [&dyn YieldTermStructure<T>] {
    #[inline]
    fn num_ir_curves(&self) -> usize {
        self.len()
    }

    #[inline]
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T {
        self[ccy_idx].discount_factor(t)
    }
}

impl<T: Real, const N: usize> CrossAssetCurveProvider<T> for [&dyn YieldTermStructure<T>; N] {
    #[inline]
    fn num_ir_curves(&self) -> usize {
        N
    }

    #[inline]
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T {
        self[ccy_idx].discount_factor(t)
    }
}

impl<T: Real> CrossAssetCurveProvider<T> for Vec<&dyn YieldTermStructure<T>> {
    #[inline]
    fn num_ir_curves(&self) -> usize {
        self.len()
    }

    #[inline]
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T {
        self[ccy_idx].discount_factor(t)
    }
}

impl<T: Real, C: YieldTermStructure<T>> CrossAssetCurveProvider<T> for [&C] {
    #[inline]
    fn num_ir_curves(&self) -> usize {
        self.len()
    }

    #[inline]
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T {
        self[ccy_idx].discount_factor(t)
    }
}

impl<T: Real, C: YieldTermStructure<T>, const N: usize> CrossAssetCurveProvider<T> for [&C; N] {
    #[inline]
    fn num_ir_curves(&self) -> usize {
        N
    }

    #[inline]
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T {
        self[ccy_idx].discount_factor(t)
    }
}

/// Bundle of initial market yield curves for [`CrossAssetStepPropagator`].
pub struct CrossAssetCurves<'a, T: Real = f64> {
    pub ir_curves: Vec<&'a dyn YieldTermStructure<T>>,
}

impl<'a, T: Real> CrossAssetCurves<'a, T> {
    pub fn new(ir_curves: Vec<&'a dyn YieldTermStructure<T>>) -> Self {
        Self { ir_curves }
    }
}

impl<T: Real> CrossAssetCurveProvider<T> for CrossAssetCurves<'_, T> {
    #[inline]
    fn num_ir_curves(&self) -> usize {
        self.ir_curves.len()
    }

    #[inline]
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T {
        self.ir_curves[ccy_idx].discount_factor(t)
    }
}

/// Initial commodity forward/futures price term structure $F_{\mathrm{com}}(0, T) > 0$.
pub trait CommodityForwardCurve<T: Real = f64> {
    /// Forward/futures price $F_{\mathrm{com}}(0, T)$ for delivery maturity $T \ge 0$.
    fn forward(&self, maturity: f64) -> T;
}

impl<T: Real, C: CommodityForwardCurve<T> + ?Sized> CommodityForwardCurve<T> for &C {
    #[inline]
    fn forward(&self, maturity: f64) -> T {
        (**self).forward(maturity)
    }
}

/// Flat initial commodity forward curve $F_{\mathrm{com}}(0, T) \equiv F_0 > 0$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlatComForwardCurve<T: Real = f64> {
    level: T,
}

impl<T: Real> FlatComForwardCurve<T> {
    /// Constructs a validated flat commodity forward curve requiring finite `level > 0`.
    pub fn try_new(level: T) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !level.all_lanes_finite() || level.val() <= 0.0 {
                return Err(CrossAssetError::NonFiniteInput("flat com forward > 0"));
            }
            Ok(Self { level })
        })
    }

    #[inline]
    pub fn level(&self) -> T {
        self.level
    }
}

impl<T: Real> CommodityForwardCurve<T> for FlatComForwardCurve<T> {
    #[inline]
    fn forward(&self, _maturity: f64) -> T {
        self.level
    }
}

/// Piecewise log-linear commodity forward curve with flat endpoint extrapolation.
#[derive(Clone, Debug, PartialEq)]
pub struct PiecewiseComForwardCurve<T: Real = f64> {
    times: Vec<f64>,
    forwards: Vec<T>,
}

impl<T: Real> PiecewiseComForwardCurve<T> {
    /// Constructs a validated piecewise log-linear commodity forward curve on strictly increasing
    /// pillar times `0 <= t_0 < t_1 < ... < t_m` with strictly positive forwards.
    pub fn try_new(times: Vec<f64>, forwards: Vec<T>) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if times.is_empty() || times.len() != forwards.len() {
                return Err(CrossAssetError::ParameterLengthMismatch(
                    "commodity forward curve length mismatch",
                ));
            }
            if times.iter().any(|&t| !t.is_finite() || t < 0.0)
                || times.windows(2).any(|w| w[1] <= w[0])
            {
                return Err(CrossAssetError::InvalidKnotTimes(
                    "commodity forward pillar times must be >= 0 and strictly increasing",
                ));
            }
            if forwards
                .iter()
                .any(|f| !f.all_lanes_finite() || f.val() <= 0.0)
            {
                return Err(CrossAssetError::NonFiniteInput("com forward pillar > 0"));
            }
            Ok(Self { times, forwards })
        })
    }

    #[inline]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    #[inline]
    pub fn forwards(&self) -> &[T] {
        &self.forwards
    }
}

impl<T: Real> CommodityForwardCurve<T> for PiecewiseComForwardCurve<T> {
    fn forward(&self, maturity: f64) -> T {
        if maturity.is_nan() {
            return T::from_f64(f64::NAN);
        }
        let n = self.times.len();
        if n == 1 || maturity <= self.times[0] {
            return self.forwards[0];
        }
        if maturity >= self.times[n - 1] {
            return self.forwards[n - 1];
        }
        let hi = self.times.partition_point(|&t| t < maturity);
        let lo = hi - 1;
        let w = (maturity - self.times[lo]) / (self.times[hi] - self.times[lo]);
        let (f_lo, f_hi) = (self.forwards[lo], self.forwards[hi]);
        f_lo * ((f_hi / f_lo).ln() * w).exp()
    }
}

/// Multi-currency Cross-Asset Model (`CAM`) under the domestic `LGM1F` numeraire $N_0(t)$.
///
/// Factor ordering in `corr`:
/// `[ir[0..C], fx[0..C-1], inf[0..N_inf], cr[0..N_cr], eq[0..N_eq], com[0..N_com]]`.
///
/// State vector ordering:
/// `[z_ir[0..C], x_fx[0..C-1], (z_inf, y_inf)[0..N_inf], (z_cr, y_cr)[0..N_cr], s_eq[0..N_eq], z_com[0..N_com]]`.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetModel<T: Real = f64> {
    pub ir: Vec<IrLgm1fParametrization<T>>,
    pub fx: Vec<FxBsComponent<T>>,
    pub inf: Vec<InfDkComponent<T>>,
    pub cr: Vec<CrLgm1fComponent<T>>,
    pub eq: Vec<EqBsComponent<T>>,
    pub com: Vec<ComSchwartzComponent<T>>,
    pub corr: Vec<Vec<T>>,
}

impl<T: Real> CrossAssetModel<T> {
    /// Constructs an identity correlation matrix of dimension `dim x dim`.
    pub fn identity_correlation(dim: usize) -> Vec<Vec<T>> {
        (0..dim)
            .map(|i| {
                (0..dim)
                    .map(|j| if i == j { T::one() } else { T::zero() })
                    .collect()
            })
            .collect()
    }

    /// Validated full Cross-Asset Model constructor across IR, FX, Inflation, Credit, Equity, and Commodity.
    pub fn try_new(
        ir: Vec<IrLgm1fParametrization<T>>,
        fx: Vec<FxBsComponent<T>>,
        inf: Vec<InfDkComponent<T>>,
        cr: Vec<CrLgm1fComponent<T>>,
        eq: Vec<EqBsComponent<T>>,
        com: Vec<ComSchwartzComponent<T>>,
        corr: Vec<Vec<T>>,
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let cam = Self {
                ir,
                fx,
                inf,
                cr,
                eq,
                com,
                corr,
            };
            cam.validate()?;
            Ok(cam)
        })
    }

    /// Convenience validated constructor for multi-currency IR + FX models.
    pub fn try_ir_fx(
        ir: Vec<IrLgm1fParametrization<T>>,
        fx: Vec<FxBsComponent<T>>,
        corr: Vec<Vec<T>>,
    ) -> Result<Self, CrossAssetError> {
        Self::try_new(ir, fx, Vec::new(), Vec::new(), Vec::new(), Vec::new(), corr)
    }

    /// Validates component counts, currency references, and PSD correlation invariants.
    pub fn validate(&self) -> Result<(), CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let n_ccy = self.ir.len();
            if n_ccy == 0 {
                return Err(CrossAssetError::ComponentCountMismatch(
                    "CrossAssetModel requires at least one IR currency (ir[0] = domestic)",
                ));
            }
            if self.fx.len() != n_ccy - 1 {
                return Err(CrossAssetError::ComponentCountMismatch(
                    "fx.len() must equal ir.len() - 1",
                ));
            }
            for comp in &self.inf {
                if comp.currency_idx() >= n_ccy {
                    return Err(CrossAssetError::InvalidCurrencyIndex {
                        index: comp.currency_idx(),
                        count: n_ccy,
                    });
                }
            }
            for comp in &self.cr {
                if comp.currency_idx() >= n_ccy {
                    return Err(CrossAssetError::InvalidCurrencyIndex {
                        index: comp.currency_idx(),
                        count: n_ccy,
                    });
                }
            }
            for comp in &self.eq {
                if comp.currency_idx() >= n_ccy {
                    return Err(CrossAssetError::InvalidCurrencyIndex {
                        index: comp.currency_idx(),
                        count: n_ccy,
                    });
                }
            }
            for comp in &self.com {
                if comp.currency_idx() >= n_ccy {
                    return Err(CrossAssetError::InvalidCurrencyIndex {
                        index: comp.currency_idx(),
                        count: n_ccy,
                    });
                }
            }
            validate_correlation_matrix(&self.corr, self.num_brownians())
        })
    }

    /// Number of currencies $C \ge 1$ (`0` = domestic, `1..C` = foreign).
    #[inline]
    pub fn num_currencies(&self) -> usize {
        self.ir.len()
    }

    /// Total number of correlated Brownian motions (dimension of `corr`).
    #[inline]
    pub fn num_brownians(&self) -> usize {
        self.ir.len()
            + self.fx.len()
            + self.inf.len()
            + self.cr.len()
            + self.eq.len()
            + self.com.len()
    }

    /// Total number of Gaussian state variables propagated in [`CrossAssetStepPropagator`].
    #[inline]
    pub fn state_dim(&self) -> usize {
        self.ir.len()
            + self.fx.len()
            + 2 * self.inf.len()
            + 2 * self.cr.len()
            + self.eq.len()
            + self.com.len()
    }

    /// Correlation matrix index for IR currency `ccy`.
    #[inline]
    pub fn ir_factor_idx(&self, ccy: usize) -> usize {
        debug_assert!(ccy < self.ir.len());
        ccy
    }

    /// Correlation matrix index for FX component `fx_idx` (foreign currency `fx_idx + 1`).
    #[inline]
    pub fn fx_factor_idx(&self, fx_idx: usize) -> usize {
        debug_assert!(fx_idx < self.fx.len());
        self.ir.len() + fx_idx
    }

    /// Correlation matrix index for inflation component `inf_idx`.
    #[inline]
    pub fn inf_factor_idx(&self, inf_idx: usize) -> usize {
        debug_assert!(inf_idx < self.inf.len());
        self.ir.len() + self.fx.len() + inf_idx
    }

    /// Correlation matrix index for credit component `cr_idx`.
    #[inline]
    pub fn cr_factor_idx(&self, cr_idx: usize) -> usize {
        debug_assert!(cr_idx < self.cr.len());
        self.ir.len() + self.fx.len() + self.inf.len() + cr_idx
    }

    /// Correlation matrix index for equity component `eq_idx`.
    #[inline]
    pub fn eq_factor_idx(&self, eq_idx: usize) -> usize {
        debug_assert!(eq_idx < self.eq.len());
        self.ir.len() + self.fx.len() + self.inf.len() + self.cr.len() + eq_idx
    }

    /// Correlation matrix index for commodity component `com_idx`.
    #[inline]
    pub fn com_factor_idx(&self, com_idx: usize) -> usize {
        debug_assert!(com_idx < self.com.len());
        self.ir.len() + self.fx.len() + self.inf.len() + self.cr.len() + self.eq.len() + com_idx
    }

    /// State vector index for IR state $z_{\mathrm{ccy}}(t)$.
    #[inline]
    pub fn ir_state_idx(&self, ccy: usize) -> usize {
        debug_assert!(ccy < self.ir.len());
        ccy
    }

    /// State vector index for log FX spot $x_{\mathrm{fx\_idx}}(t) = \ln S_{\mathrm{FX}, \mathrm{fx\_idx}}(t)$.
    #[inline]
    pub fn fx_state_idx(&self, fx_idx: usize) -> usize {
        debug_assert!(fx_idx < self.fx.len());
        self.ir.len() + fx_idx
    }

    /// State vector indices `(z_inf_idx, y_inf_idx)` for Dodgson-Kainth inflation `inf_idx`.
    #[inline]
    pub fn inf_state_indices(&self, inf_idx: usize) -> (usize, usize) {
        debug_assert!(inf_idx < self.inf.len());
        let base = self.ir.len() + self.fx.len() + 2 * inf_idx;
        (base, base + 1)
    }

    /// State vector indices `(z_cr_idx, y_cr_idx)` for LGM1F credit `cr_idx`.
    #[inline]
    pub fn cr_state_indices(&self, cr_idx: usize) -> (usize, usize) {
        debug_assert!(cr_idx < self.cr.len());
        let base = self.ir.len() + self.fx.len() + 2 * self.inf.len() + 2 * cr_idx;
        (base, base + 1)
    }

    /// State vector index for log equity spot $s_{\mathrm{eq\_idx}}(t) = \ln S_{\mathrm{eq}, \mathrm{eq\_idx}}(t)$.
    #[inline]
    pub fn eq_state_idx(&self, eq_idx: usize) -> usize {
        debug_assert!(eq_idx < self.eq.len());
        self.ir.len() + self.fx.len() + 2 * self.inf.len() + 2 * self.cr.len() + eq_idx
    }

    /// State vector index for Schwartz commodity state $z_{\mathrm{com}, \mathrm{com\_idx}}(t)$.
    #[inline]
    pub fn com_state_idx(&self, com_idx: usize) -> usize {
        debug_assert!(com_idx < self.com.len());
        self.ir.len()
            + self.fx.len()
            + 2 * self.inf.len()
            + 2 * self.cr.len()
            + self.eq.len()
            + com_idx
    }

    /// Initial state vector $X(0)$ at $t = 0$.
    pub fn initial_state(&self) -> Vec<T> {
        let mut x0 = vec![T::zero(); self.state_dim()];
        for (j, fx_comp) in self.fx.iter().enumerate() {
            x0[self.fx_state_idx(j)] = fx_comp.spot0().ln();
        }
        for (k, eq_comp) in self.eq.iter().enumerate() {
            x0[self.eq_state_idx(k)] = eq_comp.spot0().ln();
        }
        x0
    }

    pub(crate) fn collect_all_knots(&self) -> Vec<f64> {
        let mut knots = Vec::new();
        for comp in &self.ir {
            knots.extend_from_slice(comp.knot_times());
        }
        for comp in &self.fx {
            knots.extend_from_slice(comp.knot_times());
        }
        for comp in &self.inf {
            knots.extend_from_slice(comp.lgm().knot_times());
        }
        for comp in &self.cr {
            knots.extend_from_slice(comp.lgm().knot_times());
        }
        for comp in &self.eq {
            knots.extend_from_slice(comp.knot_times());
        }
        for comp in &self.com {
            knots.extend_from_slice(comp.knot_times());
        }
        knots.sort_by(f64::total_cmp);
        knots.dedup_by(|a, b| (*a - *b).abs() <= 1e-13 * (1.0 + a.abs().max(b.abs())));
        knots
    }

    pub(crate) fn max_rate_scale(&self) -> f64 {
        let mut max_rate = 1.0_f64;
        for comp in &self.ir {
            for seg in &comp.segments {
                max_rate = max_rate
                    .max(seg.kappa.val().abs() * 2.0)
                    .max(seg.alpha_rate.val().abs() * 2.0);
            }
        }
        for comp in &self.inf {
            for seg in &comp.lgm().segments {
                max_rate = max_rate
                    .max(seg.kappa.val().abs() * 2.0)
                    .max(seg.alpha_rate.val().abs() * 2.0);
            }
        }
        for comp in &self.cr {
            for seg in &comp.lgm().segments {
                max_rate = max_rate
                    .max(seg.kappa.val().abs() * 2.0)
                    .max(seg.alpha_rate.val().abs() * 2.0);
            }
        }
        for comp in &self.com {
            max_rate = max_rate.max(comp.kappa().val().abs() * 2.0);
        }
        max_rate
    }

    /// Instantaneous deterministic drift $\gamma_i(u)$ of foreign IR state $z_i(u)$ ($i \ge 1$) under $\mathbb{Q}^{N_0}$:
    /// $$\gamma_i(u) = -H_i(u)\alpha_i(u)^2 + \rho_{z_0, z_i} H_0(u)\alpha_0(u)\alpha_i(u) - \rho_{z_i, x_{i-1}}\alpha_i(u)\sigma_{x_{i-1}}(u).$$
    #[inline]
    pub fn foreign_ir_drift(&self, ccy: usize, u: f64) -> T {
        if ccy == 0 {
            return T::zero();
        }
        let fx_idx = ccy - 1;
        let h0 = self.ir[0].h(u);
        let a0 = self.ir[0].alpha(u);
        let hi = self.ir[ccy].h(u);
        let ai = self.ir[ccy].alpha(u);
        let sx = self.fx[fx_idx].sigma(u);
        let rho_z0_zi = self.corr[self.ir_factor_idx(0)][self.ir_factor_idx(ccy)];
        let rho_zi_xi = self.corr[self.ir_factor_idx(ccy)][self.fx_factor_idx(fx_idx)];
        -hi * ai * ai + rho_z0_zi * h0 * a0 * ai - rho_zi_xi * ai * sx
    }

    fn inf_v(&self, inf_idx: usize, t: f64, big_t: f64) -> T {
        if (big_t - t).abs() <= 1e-15 {
            return T::zero();
        }
        let comp = &self.inf[inf_idx];
        let ccy = comp.currency_idx();
        let f_inf = self.inf_factor_idx(inf_idx);
        let rho_d_y = self.corr[self.ir_factor_idx(0)][f_inf];
        let rho_c_y = self.corr[self.ir_factor_idx(ccy)][f_inf];
        let rho_x_y = if ccy > 0 {
            self.corr[self.fx_factor_idx(ccy - 1)][f_inf]
        } else {
            T::zero()
        };
        let hy_big_t = comp.h(big_t);
        let hc_big_t = self.ir[ccy].h(big_t);
        let knots = self.collect_all_knots();
        let rate = self.max_rate_scale();

        integrate_piecewise_1d(t, big_t, &knots, rate, |u| {
            let dhy = hy_big_t - comp.h(u);
            let ay = comp.alpha(u);
            let y_load = dhy * ay;
            let mut acc = T::from_f64(0.5) * y_load * y_load;
            acc -= rho_d_y * self.ir[0].h(u) * self.ir[0].alpha(u) * y_load;
            acc -= rho_c_y * (hc_big_t - self.ir[ccy].h(u)) * self.ir[ccy].alpha(u) * y_load;
            if ccy > 0 {
                acc += rho_x_y * self.fx[ccy - 1].sigma(u) * y_load;
            }
            acc
        })
    }

    /// Dodgson-Kainth conditional inflation index ratio $I(t)/I(0)$ and forward CPI ratio $\tilde{I}(t, T)$,
    /// where initial CPI growth is $G_I(0, \tau) = 1 / \text{inflation\_curve.discount\_factor}(\tau)$.
    pub fn inf_dk_index_and_forward_ratio(
        &self,
        inf_idx: usize,
        inflation_curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        z_inf: T,
        y_inf: T,
    ) -> Result<(T, T), CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if inf_idx >= self.inf.len() {
                return Err(CrossAssetError::InvalidComponentIndex {
                    index: inf_idx,
                    count: self.inf.len(),
                });
            }
            if !t.is_finite() || !big_t.is_finite() || t < 0.0 || big_t < t {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "inf_dk_index_and_forward_ratio requires 0 <= t <= T",
                ));
            }
            if !z_inf.all_lanes_finite() || !y_inf.all_lanes_finite() {
                return Err(CrossAssetError::NonFiniteInput(
                    "inflation state (z_inf, y_inf)",
                ));
            }
            let comp = &self.inf[inf_idx];
            let v0 = self.inf_v(inf_idx, 0.0, t);
            let v_tilde = self.inf_v(inf_idx, t, big_t) - self.inf_v(inf_idx, 0.0, big_t) + v0;
            let hy_t = comp.h(t);
            let hy_big_t = comp.h(big_t);
            let growth_t = T::one() / inflation_curve.discount_factor(t);
            let growth_big_t = T::one() / inflation_curve.discount_factor(big_t);
            let index_ratio = growth_t * (hy_t * z_inf - y_inf - v0).exp();
            let forward_ratio =
                (growth_big_t / growth_t) * ((hy_big_t - hy_t) * z_inf + v_tilde).exp();
            Ok((index_ratio, forward_ratio))
        })
    }

    /// Real zero-coupon bond $P_{\mathrm{real}}(t, T; z_I, z_{\mathrm{ccy}}) = \tilde{I}(t, T; z_I)\,P_{\mathrm{ccy}}(t, T; z_{\mathrm{ccy}})$.
    #[allow(clippy::too_many_arguments)]
    pub fn inf_dk_real_zero_bond(
        &self,
        inf_idx: usize,
        ccy_curve: &impl YieldTermStructure<T>,
        inflation_curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        z_inf: T,
        z_ccy: T,
    ) -> Result<T, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !z_ccy.all_lanes_finite() {
                return Err(CrossAssetError::NonFiniteInput("nominal state z_ccy"));
            }
            let (_, forward_ratio) = self.inf_dk_index_and_forward_ratio(
                inf_idx,
                inflation_curve,
                t,
                big_t,
                z_inf,
                T::zero(),
            )?;
            let ccy = self.inf[inf_idx].currency_idx();
            let nom_bond = self.ir[ccy].try_discount_bond(ccy_curve, t, big_t, z_ccy)?;
            Ok(forward_ratio * nom_bond)
        })
    }

    /// Nominal CPI-linked zero-coupon bond $P_I(t, T; z_I, y_I, z_{\mathrm{ccy}}) = \frac{I(t)}{I(0)}\,P_{\mathrm{real}}(t, T; z_I, z_{\mathrm{ccy}})$
    /// paying $I(T)/I(0)$ units of currency `ccy` at maturity $T$.
    #[allow(clippy::too_many_arguments)]
    pub fn inf_dk_cpi_zero_bond(
        &self,
        inf_idx: usize,
        ccy_curve: &impl YieldTermStructure<T>,
        inflation_curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        z_inf: T,
        y_inf: T,
        z_ccy: T,
    ) -> Result<T, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !z_ccy.all_lanes_finite() {
                return Err(CrossAssetError::NonFiniteInput("nominal state z_ccy"));
            }
            let (index_ratio, forward_ratio) = self.inf_dk_index_and_forward_ratio(
                inf_idx,
                inflation_curve,
                t,
                big_t,
                z_inf,
                y_inf,
            )?;
            let ccy = self.inf[inf_idx].currency_idx();
            let nom_bond = self.ir[ccy].try_discount_bond(ccy_curve, t, big_t, z_ccy)?;
            Ok(index_ratio * forward_ratio * nom_bond)
        })
    }

    fn cr_v(&self, cr_idx: usize, t: f64, big_t: f64) -> T {
        if (big_t - t).abs() <= 1e-15 {
            return T::zero();
        }
        let comp = &self.cr[cr_idx];
        let ccy = comp.currency_idx();
        let f_cr = self.cr_factor_idx(cr_idx);
        let rho_d_l = self.corr[self.ir_factor_idx(0)][f_cr];
        let rho_c_l = self.corr[self.ir_factor_idx(ccy)][f_cr];
        let rho_x_l = if ccy > 0 {
            self.corr[self.fx_factor_idx(ccy - 1)][f_cr]
        } else {
            T::zero()
        };
        let hl_big_t = comp.h(big_t);
        let hc_big_t = self.ir[ccy].h(big_t);
        let knots = self.collect_all_knots();
        let rate = self.max_rate_scale();

        integrate_piecewise_1d(t, big_t, &knots, rate, |u| {
            let dhl = hl_big_t - comp.h(u);
            let al = comp.alpha(u);
            let l_load = dhl * al;
            let mut acc = T::from_f64(0.5) * l_load * l_load;
            acc += rho_d_l * self.ir[0].h(u) * self.ir[0].alpha(u) * l_load;
            acc += rho_c_l * (hc_big_t - self.ir[ccy].h(u)) * self.ir[ccy].alpha(u) * l_load;
            if ccy > 0 {
                acc -= rho_x_l * self.fx[ccy - 1].sigma(u) * l_load;
            }
            acc
        })
    }

    /// Coupled LGM1F credit survival pair `(S(t), S_tilde(t, T))` matching ORE `crlgm1fS`,
    /// where initial survival probability is $S(0, \tau) = \text{survival\_curve.discount\_factor}(\tau)$.
    pub fn cr_lgm1f_survival(
        &self,
        cr_idx: usize,
        survival_curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        z_cr: T,
        y_cr: T,
    ) -> Result<(T, T), CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if cr_idx >= self.cr.len() {
                return Err(CrossAssetError::InvalidComponentIndex {
                    index: cr_idx,
                    count: self.cr.len(),
                });
            }
            if !t.is_finite() || !big_t.is_finite() || t < 0.0 || big_t < t {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "cr_lgm1f_survival requires 0 <= t <= T",
                ));
            }
            if !z_cr.all_lanes_finite() || !y_cr.all_lanes_finite() {
                return Err(CrossAssetError::NonFiniteInput("credit state (z_cr, y_cr)"));
            }
            let comp = &self.cr[cr_idx];
            let v0 = self.cr_v(cr_idx, 0.0, t);
            let v_tilde = self.cr_v(cr_idx, t, big_t) - self.cr_v(cr_idx, 0.0, big_t) + v0;
            let hl_t = comp.h(t);
            let hl_big_t = comp.h(big_t);
            let s0_t = survival_curve.discount_factor(t);
            let s0_big_t = survival_curve.discount_factor(big_t);
            let s_t = s0_t * (-hl_t * z_cr + y_cr - v0).exp();
            let s_tilde = (s0_big_t / s0_t) * (-(hl_big_t - hl_t) * z_cr + v_tilde).exp();
            Ok((s_t, s_tilde))
        })
    }

    /// Zero-recovery defaultable zero-coupon bond $P_{\mathrm{def}}(t, T) = S(t)\,\tilde{S}(t, T)\,P_{\mathrm{ccy}}(t, T; z_{\mathrm{ccy}})$.
    #[allow(clippy::too_many_arguments)]
    pub fn cr_lgm1f_defaultable_zero_bond(
        &self,
        cr_idx: usize,
        ccy_curve: &impl YieldTermStructure<T>,
        survival_curve: &impl YieldTermStructure<T>,
        t: f64,
        big_t: f64,
        z_cr: T,
        y_cr: T,
        z_ccy: T,
    ) -> Result<T, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !z_ccy.all_lanes_finite() {
                return Err(CrossAssetError::NonFiniteInput("nominal state z_ccy"));
            }
            let (s_t, s_tilde) =
                self.cr_lgm1f_survival(cr_idx, survival_curve, t, big_t, z_cr, y_cr)?;
            let ccy = self.cr[cr_idx].currency_idx();
            let nom_bond = self.ir[ccy].try_discount_bond(ccy_curve, t, big_t, z_ccy)?;
            Ok(s_t * s_tilde * nom_bond)
        })
    }

    /// Coupled 1F Schwartz commodity forward price $F_{\mathrm{com}}(t, T; z_{\mathrm{com}})$ consistent
    /// with initial forward price $F_{\mathrm{com}}(0, T)$ under stochastic interest rates.
    pub fn commodity_forward_price(
        &self,
        com_idx: usize,
        initial_forward_big_t: T,
        t: f64,
        big_t: f64,
        z_com: T,
    ) -> Result<T, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if com_idx >= self.com.len() {
                return Err(CrossAssetError::InvalidComponentIndex {
                    index: com_idx,
                    count: self.com.len(),
                });
            }
            let comp = &self.com[com_idx];
            let base =
                comp.try_conditional_forward_price(initial_forward_big_t, t, big_t, z_com)?;
            if t <= 0.0 {
                return Ok(base);
            }
            let ccy = comp.currency_idx();
            let rho_zc = self.corr[self.ir_factor_idx(ccy)][self.com_factor_idx(com_idx)];
            if rho_zc.val() == 0.0 && !rho_zc.has_nonzero_derivative_lanes() {
                return Ok(base);
            }
            let hc_big_t = self.ir[ccy].h(big_t);
            let knots = self.collect_all_knots();
            let rate = self.max_rate_scale();
            let kappa_c = comp.kappa();
            let conv = rho_zc
                * integrate_piecewise_1d(0.0, t, &knots, rate, |u| {
                    (hc_big_t - self.ir[ccy].h(u))
                        * self.ir[ccy].alpha(u)
                        * (-kappa_c * (big_t - u)).exp()
                        * comp.sigma(u)
                });
            Ok(base * conv.exp())
        })
    }
}

/// Exact Gaussian transition kernel $X(t_{k+1}) = A_k X(t_k) + m_k + L_k \xi_k$ on a single time step $[t_k, t_{k+1}]$.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetStep<T: Real = f64> {
    pub t_start: f64,
    pub t_end: f64,
    pub state_dim: usize,
    pub active_rank: usize,
    /// Row-major `state_dim x state_dim` linear state transition matrix $A_k$.
    pub a_matrix: Vec<T>,
    /// Deterministic conditional mean shift vector $m_k$ of length `state_dim`.
    pub drift: Vec<T>,
    /// Row-major `state_dim x state_dim` exact step covariance matrix $C_k$.
    pub covariance: Vec<T>,
    /// Row-major `state_dim x state_dim` pivoted Cholesky factor $L_k$ ($L_k L_k^\top = C_k$).
    pub diffusion_sqrt: Vec<T>,
}

impl<T: Real> CrossAssetStep<T> {
    /// Advances `current_state` across $[t_k, t_{k+1}]$ into `next_state` using standard normal draws
    /// `normal_draws` (of length at least `active_rank`, up to `state_dim`).
    pub fn advance(&self, current_state: &[T], normal_draws: &[T], next_state: &mut [T]) {
        let d = self.state_dim;
        assert_eq!(current_state.len(), d);
        assert_eq!(next_state.len(), d);
        assert!(normal_draws.len() >= self.active_rank);
        let cols = self.active_rank.min(normal_draws.len());

        for r in 0..d {
            let row_off = r * d;
            let mut acc = self.drift[r];
            for c in 0..d {
                acc += self.a_matrix[row_off + c] * current_state[c];
            }
            for c in 0..cols {
                acc += self.diffusion_sqrt[row_off + c] * normal_draws[c];
            }
            next_state[r] = acc;
        }
    }

    /// Allocating convenience wrapper around [`Self::advance`].
    pub fn advance_vec(&self, current_state: &[T], normal_draws: &[T]) -> Vec<T> {
        let mut next = vec![T::zero(); self.state_dim];
        self.advance(current_state, normal_draws, &mut next);
        next
    }
}

/// Precomputed exact integration-by-parts Gaussian path propagator across a simulation grid
/// $t_0 < t_1 < \dots < t_N$ under the domestic `LGM1F` measure $\mathbb{Q}^{N_0}$.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossAssetStepPropagator<T: Real = f64> {
    grid: Vec<f64>,
    state_dim: usize,
    initial_state: Vec<T>,
    steps: Vec<CrossAssetStep<T>>,
}

impl<T: Real> CrossAssetStepPropagator<T> {
    /// Precomputes exact step transition matrices, drifts, covariances, and Cholesky factors
    /// across `grid` ($0 \le t_0 < t_1 < \dots < t_N$).
    pub fn new(
        cam: &CrossAssetModel<T>,
        curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
        grid: &[f64],
    ) -> Result<Self, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            cam.validate()?;
            if curves.num_ir_curves() != cam.num_currencies() {
                return Err(CrossAssetError::ComponentCountMismatch(
                    "curves.num_ir_curves() must equal cam.num_currencies()",
                ));
            }
            if grid.len() < 2 {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "simulation grid requires at least two time points",
                ));
            }
            if grid.iter().any(|&t| !t.is_finite() || t < 0.0)
                || grid.windows(2).any(|w| w[1] <= w[0])
            {
                return Err(CrossAssetError::InvalidTimeWindow(
                    "simulation grid times must be finite, non-negative, and strictly increasing",
                ));
            }

            let d = cam.state_dim();
            let knots = cam.collect_all_knots();
            let rate = cam.max_rate_scale();
            let mut steps = Vec::with_capacity(grid.len() - 1);

            for w in grid.windows(2) {
                let (s, t) = (w[0], w[1]);
                steps.push(build_exact_step(cam, curves, s, t, d, &knots, rate)?);
            }

            Ok(Self {
                grid: grid.to_vec(),
                state_dim: d,
                initial_state: cam.initial_state(),
                steps,
            })
        })
    }

    /// Simulation time grid $t_0 < t_1 < \dots < t_N$.
    #[inline]
    pub fn grid(&self) -> &[f64] {
        &self.grid
    }

    /// Dimension of the propagated state vector.
    #[inline]
    pub fn state_dim(&self) -> usize {
        self.state_dim
    }

    /// Number of time steps `grid.len() - 1`.
    #[inline]
    pub fn num_steps(&self) -> usize {
        self.steps.len()
    }

    /// Initial state vector $X(0)$.
    #[inline]
    pub fn initial_state(&self) -> &[T] {
        &self.initial_state
    }

    /// Precomputed transition kernel for `step_idx` ($[t_k, t_{k+1}]$).
    #[inline]
    pub fn step(&self, step_idx: usize) -> &CrossAssetStep<T> {
        &self.steps[step_idx]
    }

    /// Slice of all precomputed step transitions.
    #[inline]
    pub fn steps(&self) -> &[CrossAssetStep<T>] {
        &self.steps
    }

    /// Advances a single step `step_idx` in place.
    #[inline]
    pub fn advance_step(
        &self,
        step_idx: usize,
        current_state: &[T],
        normal_draws: &[T],
        next_state: &mut [T],
    ) {
        self.steps[step_idx].advance(current_state, normal_draws, next_state);
    }

    /// Propagates a full path `[X(t_0), X(t_1), ..., X(t_N)]` from `initial_state` across `grid`.
    pub fn propagate_path(&self, step_normals: &[Vec<T>]) -> Result<Vec<Vec<T>>, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if step_normals.len() != self.steps.len() {
                return Err(CrossAssetError::ParameterLengthMismatch(
                    "step_normals.len() must equal num_steps()",
                ));
            }
            for (k, draws) in step_normals.iter().enumerate() {
                if draws.len() < self.steps[k].active_rank {
                    return Err(CrossAssetError::ParameterLengthMismatch(
                        "insufficient normal draws for step active_rank",
                    ));
                }
            }
            let mut path = Vec::with_capacity(self.steps.len() + 1);
            path.push(self.initial_state.clone());
            for (k, step) in self.steps.iter().enumerate() {
                let next = step.advance_vec(&path[k], &step_normals[k]);
                path.push(next);
            }
            Ok(path)
        })
    }

    /// Propagates from `initial_state` to $X(t_N)$ using a flat slice of `num_steps() * state_dim` normals.
    pub fn propagate_terminal(&self, flat_normals: &[T]) -> Result<Vec<T>, CrossAssetError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let d = self.state_dim;
            if flat_normals.len() != self.steps.len() * d {
                return Err(CrossAssetError::ParameterLengthMismatch(
                    "flat_normals.len() must equal num_steps() * state_dim()",
                ));
            }
            let mut curr = self.initial_state.clone();
            let mut next = vec![T::zero(); d];
            for (k, step) in self.steps.iter().enumerate() {
                let draws = &flat_normals[(k * d)..((k + 1) * d)];
                step.advance(&curr, draws, &mut next);
                std::mem::swap(&mut curr, &mut next);
            }
            Ok(curr)
        })
    }

    /// Analytically propagates the unconditional mean $\mu_N$ and covariance $\Sigma_N$ across all steps.
    pub fn terminal_mean_and_covariance(&self) -> (Vec<T>, Vec<T>) {
        let d = self.state_dim;
        let mut mean = self.initial_state.clone();
        let mut cov = vec![T::zero(); d * d];
        let mut next_mean = vec![T::zero(); d];
        let mut temp_mat = vec![T::zero(); d * d];
        let mut next_cov = vec![T::zero(); d * d];

        for step in &self.steps {
            for r in 0..d {
                let mut m_acc = step.drift[r];
                for c in 0..d {
                    m_acc += step.a_matrix[r * d + c] * mean[c];
                }
                next_mean[r] = m_acc;
            }
            // temp = A * cov
            for r in 0..d {
                for c in 0..d {
                    let mut s = T::zero();
                    for k in 0..d {
                        s += step.a_matrix[r * d + k] * cov[k * d + c];
                    }
                    temp_mat[r * d + c] = s;
                }
            }
            // next_cov = temp * A^T + step.covariance
            for r in 0..d {
                for c in r..d {
                    let mut s = step.covariance[r * d + c];
                    for k in 0..d {
                        s += temp_mat[r * d + k] * step.a_matrix[c * d + k];
                    }
                    next_cov[r * d + c] = s;
                    next_cov[c * d + r] = s;
                }
            }
            std::mem::swap(&mut mean, &mut next_mean);
            std::mem::swap(&mut cov, &mut next_cov);
        }

        (mean, cov)
    }
}

fn build_exact_step<T: Real>(
    cam: &CrossAssetModel<T>,
    curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
    s: f64,
    t: f64,
    d: usize,
    knots: &[f64],
    rate: f64,
) -> Result<CrossAssetStep<T>, CrossAssetError> {
    let n_ccy = cam.num_currencies();
    let mut a_mat = vec![T::zero(); d * d];
    let mut drift = vec![T::zero(); d];

    // 1. State-dependent linear transition matrix A_k:
    for c in 0..n_ccy {
        let p = cam.ir_state_idx(c);
        a_mat[p * d + p] = T::one();
    }
    let dh0 = cam.ir[0].h(t) - cam.ir[0].h(s);
    for j in 0..cam.fx.len() {
        let ccy = j + 1;
        let p_fx = cam.fx_state_idx(j);
        let dhi = cam.ir[ccy].h(t) - cam.ir[ccy].h(s);
        a_mat[p_fx * d + p_fx] = T::one();
        a_mat[p_fx * d + cam.ir_state_idx(0)] = dh0;
        a_mat[p_fx * d + cam.ir_state_idx(ccy)] = -dhi;
    }
    for i in 0..cam.inf.len() {
        let (pz, py) = cam.inf_state_indices(i);
        a_mat[pz * d + pz] = T::one();
        a_mat[py * d + py] = T::one();
    }
    for i in 0..cam.cr.len() {
        let (pz, py) = cam.cr_state_indices(i);
        a_mat[pz * d + pz] = T::one();
        a_mat[py * d + py] = T::one();
    }
    for k in 0..cam.eq.len() {
        let ccy = cam.eq[k].currency_idx();
        let p_eq = cam.eq_state_idx(k);
        let dhc = cam.ir[ccy].h(t) - cam.ir[ccy].h(s);
        a_mat[p_eq * d + p_eq] = T::one();
        a_mat[p_eq * d + cam.ir_state_idx(ccy)] = dhc;
    }
    for k in 0..cam.com.len() {
        let p_com = cam.com_state_idx(k);
        a_mat[p_com * d + p_com] = (-cam.com[k].kappa() * (t - s)).exp();
    }

    // 2. Deterministic shift vector m_k:
    // 2a. Foreign IR drifts:
    for ccy in 1..n_ccy {
        let p = cam.ir_state_idx(ccy);
        drift[p] = integrate_piecewise_1d(s, t, knots, rate, |u| cam.foreign_ir_drift(ccy, u));
    }

    // Helper for 0.5 * (H_c(t)^2 zeta_c(t) - H_c(s)^2 zeta_c(s) - int_s^t H_c(u)^2 alpha_c(u)^2 du)
    // written without O(1) subtraction cancellation:
    let ir_convexity_half = |ccy: usize| -> T {
        let hc_s = cam.ir[ccy].h(s);
        let hc_t = cam.ir[ccy].h(t);
        let zc_s = cam.ir[ccy].zeta(s);
        let base = (hc_t - hc_s) * (hc_t + hc_s) * zc_s;
        let rem = integrate_piecewise_1d(s, t, knots, rate, |u| {
            let hc_u = cam.ir[ccy].h(u);
            let ac_u = cam.ir[ccy].alpha(u);
            (hc_t - hc_u) * (hc_t + hc_u) * ac_u * ac_u
        });
        T::from_f64(0.5) * (base + rem)
    };

    let conv0 = ir_convexity_half(0);
    let p0_s = curves.ir_discount_factor(0, s);
    let p0_t = curves.ir_discount_factor(0, t);
    if !p0_s.all_lanes_finite()
        || p0_s.val() <= 0.0
        || !p0_t.all_lanes_finite()
        || p0_t.val() <= 0.0
    {
        return Err(CrossAssetError::NonFiniteInput("domestic discount factor"));
    }

    // 2b. FX log-spot deterministic shifts:
    for j in 0..cam.fx.len() {
        let ccy = j + 1;
        let pi_s = curves.ir_discount_factor(ccy, s);
        let pi_t = curves.ir_discount_factor(ccy, t);
        if !pi_s.all_lanes_finite()
            || pi_s.val() <= 0.0
            || !pi_t.all_lanes_finite()
            || pi_t.val() <= 0.0
        {
            return Err(CrossAssetError::NonFiniteInput("foreign discount factor"));
        }
        let carry = ((p0_s / p0_t) * (pi_t / pi_s)).ln();
        let fx_var_half = T::from_f64(0.5) * (cam.fx[j].variance(t) - cam.fx[j].variance(s));
        let convi = ir_convexity_half(ccy);
        let hi_t = cam.ir[ccy].h(t);
        let rho_z0_xj = cam.corr[cam.ir_factor_idx(0)][cam.fx_factor_idx(j)];
        let cross_int = integrate_piecewise_1d(s, t, knots, rate, |u| {
            let dom_fx = rho_z0_xj * cam.ir[0].h(u) * cam.ir[0].alpha(u) * cam.fx[j].sigma(u);
            let for_gamma = (hi_t - cam.ir[ccy].h(u)) * cam.foreign_ir_drift(ccy, u);
            dom_fx - for_gamma
        });
        drift[cam.fx_state_idx(j)] = carry - fx_var_half + conv0 - convi + cross_int;
    }

    // 2c. Equity log-spot deterministic shifts (with automatic foreign quanto adjustment):
    for k in 0..cam.eq.len() {
        let eq = &cam.eq[k];
        let ccy = eq.currency_idx();
        let pc_s = curves.ir_discount_factor(ccy, s);
        let pc_t = curves.ir_discount_factor(ccy, t);
        let q_s = eq.dividend_discount(s);
        let q_t = eq.dividend_discount(t);
        if !pc_s.all_lanes_finite()
            || pc_s.val() <= 0.0
            || !pc_t.all_lanes_finite()
            || pc_t.val() <= 0.0
            || !q_s.all_lanes_finite()
            || q_s.val() <= 0.0
            || !q_t.all_lanes_finite()
            || q_t.val() <= 0.0
        {
            return Err(CrossAssetError::NonFiniteInput(
                "equity rate or dividend factor",
            ));
        }
        let carry = ((q_t / q_s) * (pc_s / pc_t)).ln();
        let eq_var_half = T::from_f64(0.5) * (eq.variance(t) - eq.variance(s));
        let convc = ir_convexity_half(ccy);
        let hc_t = cam.ir[ccy].h(t);
        let f_eq = cam.eq_factor_idx(k);
        let rho_z0_eq = cam.corr[cam.ir_factor_idx(0)][f_eq];
        let rho_fx_eq = if ccy > 0 {
            cam.corr[cam.fx_factor_idx(ccy - 1)][f_eq]
        } else {
            T::zero()
        };
        let cross_int = integrate_piecewise_1d(s, t, knots, rate, |u| {
            let sig_eq = eq.sigma(u);
            let mut acc = rho_z0_eq * cam.ir[0].h(u) * cam.ir[0].alpha(u) * sig_eq;
            if ccy > 0 {
                acc -= rho_fx_eq * cam.fx[ccy - 1].sigma(u) * sig_eq;
                acc += (hc_t - cam.ir[ccy].h(u)) * cam.foreign_ir_drift(ccy, u);
            }
            acc
        });
        drift[cam.eq_state_idx(k)] = carry - eq_var_half + convc + cross_int;
    }

    // 2d. Commodity Schwartz deterministic shifts (with automatic foreign quanto adjustment):
    for k in 0..cam.com.len() {
        let com = &cam.com[k];
        let ccy = com.currency_idx();
        let f_com = cam.com_factor_idx(k);
        let rho_z0_com = cam.corr[cam.ir_factor_idx(0)][f_com];
        let rho_fx_com = if ccy > 0 {
            cam.corr[cam.fx_factor_idx(ccy - 1)][f_com]
        } else {
            T::zero()
        };
        let kappa_c = com.kappa();
        drift[cam.com_state_idx(k)] = integrate_piecewise_1d(s, t, knots, rate, |u| {
            let g_com = (-kappa_c * (t - u)).exp() * com.sigma(u);
            let mut measure_shift = rho_z0_com * cam.ir[0].h(u) * cam.ir[0].alpha(u);
            if ccy > 0 {
                measure_shift -= rho_fx_com * cam.fx[ccy - 1].sigma(u);
            }
            g_com * measure_shift
        });
    }

    // 3. Exact step covariance matrix C_k = int_s^t G(u; t) * Corr * G(u; t)^T du:
    // Each state row has at most 3 non-zero Brownian loadings in G(u; t).
    let mut cov = vec![T::zero(); d * d];
    let h_ir_t: Vec<T> = (0..n_ccy).map(|c| cam.ir[c].h(t)).collect();
    let rule = gauss_legendre(16);
    let gl_nodes = rule.nodes();
    let gl_weights = rule.weights();

    let mut bounds = Vec::with_capacity(knots.len() + 2);
    bounds.push(s);
    for &k in knots {
        if k > s + 1e-13 && k < t - 1e-13 && k - *bounds.last().unwrap() > 1e-13 {
            bounds.push(k);
        }
    }
    bounds.push(t);

    // Sparse row storage: (len <= 3, [(factor_idx, loading); 3])
    let mut sparse_rows = vec![(0_usize, [(0_usize, T::zero()); 3]); d];

    for pair in bounds.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let span = b - a;
        if span <= 0.0 {
            continue;
        }
        let n_sub = ((span * rate).ceil() as usize).clamp(1, 64);
        let sub_dt = span / (n_sub as f64);
        for s_idx in 0..n_sub {
            let sa = a + (s_idx as f64) * sub_dt;
            let sb = if s_idx + 1 == n_sub { b } else { sa + sub_dt };
            let mid = 0.5 * (sa + sb);
            let half = 0.5 * (sb - sa);

            for (&qx, &qw) in gl_nodes.iter().zip(gl_weights.iter()) {
                let u = mid + half * qx;
                let w_eff = half * qw;

                // Populate sparse stochastic kernel rows G(u; t):
                for c in 0..n_ccy {
                    let row = cam.ir_state_idx(c);
                    sparse_rows[row] = (
                        1,
                        [
                            (cam.ir_factor_idx(c), cam.ir[c].alpha(u)),
                            (0, T::zero()),
                            (0, T::zero()),
                        ],
                    );
                }
                let g_dom_z0 = (h_ir_t[0] - cam.ir[0].h(u)) * cam.ir[0].alpha(u);
                for j in 0..cam.fx.len() {
                    let ccy = j + 1;
                    let row = cam.fx_state_idx(j);
                    let g_for_zi = -(h_ir_t[ccy] - cam.ir[ccy].h(u)) * cam.ir[ccy].alpha(u);
                    sparse_rows[row] = (
                        3,
                        [
                            (cam.ir_factor_idx(0), g_dom_z0),
                            (cam.ir_factor_idx(ccy), g_for_zi),
                            (cam.fx_factor_idx(j), cam.fx[j].sigma(u)),
                        ],
                    );
                }
                for i in 0..cam.inf.len() {
                    let (rz, ry) = cam.inf_state_indices(i);
                    let f_idx = cam.inf_factor_idx(i);
                    let ay = cam.inf[i].alpha(u);
                    sparse_rows[rz] = (1, [(f_idx, ay), (0, T::zero()), (0, T::zero())]);
                    sparse_rows[ry] = (
                        1,
                        [
                            (f_idx, cam.inf[i].h(u) * ay),
                            (0, T::zero()),
                            (0, T::zero()),
                        ],
                    );
                }
                for i in 0..cam.cr.len() {
                    let (rz, ry) = cam.cr_state_indices(i);
                    let f_idx = cam.cr_factor_idx(i);
                    let al = cam.cr[i].alpha(u);
                    sparse_rows[rz] = (1, [(f_idx, al), (0, T::zero()), (0, T::zero())]);
                    sparse_rows[ry] = (
                        1,
                        [(f_idx, cam.cr[i].h(u) * al), (0, T::zero()), (0, T::zero())],
                    );
                }
                for k in 0..cam.eq.len() {
                    let ccy = cam.eq[k].currency_idx();
                    let row = cam.eq_state_idx(k);
                    let g_ir = (h_ir_t[ccy] - cam.ir[ccy].h(u)) * cam.ir[ccy].alpha(u);
                    sparse_rows[row] = (
                        2,
                        [
                            (cam.ir_factor_idx(ccy), g_ir),
                            (cam.eq_factor_idx(k), cam.eq[k].sigma(u)),
                            (0, T::zero()),
                        ],
                    );
                }
                for k in 0..cam.com.len() {
                    let row = cam.com_state_idx(k);
                    let g_com = (-cam.com[k].kappa() * (t - u)).exp() * cam.com[k].sigma(u);
                    sparse_rows[row] = (
                        1,
                        [
                            (cam.com_factor_idx(k), g_com),
                            (0, T::zero()),
                            (0, T::zero()),
                        ],
                    );
                }

                // Accumulate symmetric outer product w_eff * G(u; t) * Corr * G(u; t)^T:
                for p in 0..d {
                    let (len_p, ref entries_p) = sparse_rows[p];
                    for q in p..d {
                        let (len_q, ref entries_q) = sparse_rows[q];
                        let mut quad = T::zero();
                        for &(fp, vp) in &entries_p[..len_p] {
                            for &(fq, vq) in &entries_q[..len_q] {
                                quad += vp * cam.corr[fp][fq] * vq;
                            }
                        }
                        cov[p * d + q] += quad * w_eff;
                    }
                }
            }
        }
    }

    for p in 0..d {
        for q in (p + 1)..d {
            cov[q * d + p] = cov[p * d + q];
        }
    }

    let (diffusion_sqrt, active_rank) = pivoted_cholesky_psd(&cov, d)?;

    Ok(CrossAssetStep {
        t_start: s,
        t_end: t,
        state_dim: d,
        active_rank,
        a_matrix: a_mat,
        drift,
        covariance: cov,
        diffusion_sqrt,
    })
}
