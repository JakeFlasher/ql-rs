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

pub(crate) type CamResult<R> = Result<R, CrossAssetError>;

#[inline]
pub(crate) fn req(ok: bool, err: CrossAssetError) -> CamResult<()> {
    if ok { Ok(()) } else { Err(err) }
}

#[inline]
pub(crate) fn cfin<T: Real>(x: T, label: &'static str) -> CamResult<T> {
    req(x.all_lanes_finite(), CrossAssetError::NonFiniteInput(label)).map(|()| x)
}

#[inline]
pub(crate) fn cpos<T: Real>(x: T, label: &'static str) -> CamResult<T> {
    req(
        x.all_lanes_finite() && x.val() > 0.0,
        CrossAssetError::NonFiniteInput(label),
    )
    .map(|()| x)
}

#[inline]
pub(crate) fn cnneg<T: Real>(x: T, label: &'static str) -> CamResult<T> {
    req(
        x.all_lanes_finite() && x.val() >= 0.0,
        CrossAssetError::NonFiniteInput(label),
    )
    .map(|()| x)
}

#[inline]
pub(crate) fn cwin(t0: f64, t1: f64, strict: bool, msg: &'static str) -> CamResult<()> {
    let ok =
        t0.is_finite() && t1.is_finite() && t0 >= 0.0 && if strict { t1 > t0 } else { t1 >= t0 };
    req(ok, CrossAssetError::InvalidTimeWindow(msg))
}

#[inline]
pub(crate) fn check_ccy<T: Real>(m: &CrossAssetModel<T>, index: usize) -> CamResult<()> {
    let count = m.num_currencies();
    let e = CrossAssetError::InvalidCurrencyIndex { index, count };
    req(index < count, e)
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
                if val.val().abs() > 1.0 {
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

    req(
        ql_math::consistent_correlation_loadings(expected_dim, |i, j| corr[i][j].val()),
        CrossAssetError::NonPsdCorrelation,
    )?;
    let symmetric = |i: usize, j: usize| {
        if i == j {
            1.0
        } else {
            0.5 * (corr[i][j].val() + corr[j][i].val())
        }
    };
    if expected_dim == 3 {
        return req(
            ql_math::is_psd_correlation3(symmetric(0, 1), symmetric(0, 2), symmetric(1, 2)),
            CrossAssetError::NonPsdCorrelation,
        );
    }
    let sym = DMatrix::from_fn(expected_dim, expected_dim, symmetric);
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
    if !cov.iter().all(Real::all_lanes_finite) {
        return Err(CrossAssetError::NonFiniteInput("step covariance"));
    }
    let mut trace = 0.0;
    for i in 0..dim {
        let d = cov[i * dim + i];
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

    // A rate state may be many orders larger than the FX return or
    // integrated rate. Preserve raw pivot order, but check each remaining
    // variance in its own units before discarding a residual direction.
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
        if best_diag <= zero_tol
            && perm[k..]
                .iter()
                .all(|&r| work[r * dim + r].val() <= 1e-28 * cov[r * dim + r].val().max(0.))
        {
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

    if !l_mat.iter().all(Real::all_lanes_finite) {
        return Err(CrossAssetError::NonFiniteInput("step diffusion factor"));
    }
    Ok((l_mat, active_rank))
}

impl<T: Real> IrLgm1fParametrization<T> {
    /// Returns `true` iff every segment overlapping `(t0, t1)` has zero primal `alpha_start`
    /// and no active AD derivative lanes (unlike `zeta`, which squares `alpha_start` and loses
    /// first-order `Dual` derivatives at `alpha = 0`).
    #[inline]
    pub(crate) fn is_passive_zero_on(&self, t0: f64, t1: f64) -> bool {
        self.segments
            .iter()
            .filter(|s| s.end > t0 && s.start < t1)
            .all(|s| s.alpha_start.val() == 0.0 && !s.alpha_start.has_nonzero_derivative_lanes())
    }

    fn rate_loading(&self, start: f64, end: f64) -> Option<RateLoading<T>> {
        if self.is_passive_zero_on(start, end) {
            return Some(RateLoading::zero());
        }
        let seg = &self.segments[self.knot_times().partition_point(|&t| t <= start)];
        if seg.end < end || seg.kappa.val() < 0. {
            return None;
        }
        let fixed_alpha =
            seg.alpha_rate.val() == 0. && !seg.alpha_rate.has_nonzero_derivative_lanes();
        Some(RateLoading {
            rate: seg.kappa,
            scale: seg.hprime_start * seg.alpha_start,
            origin: fixed_alpha.then_some(seg.start),
        })
    }
}

// In the HW adaptor the rate load is η B(a,T-u). At fixed LGM
// alpha it also decays from the start of the parameter segment.
#[derive(Clone, Copy)]
struct RateLoading<T: Real> {
    rate: T,
    scale: T,
    origin: Option<f64>,
}

impl<T: Real> RateLoading<T> {
    fn zero() -> Self {
        Self {
            rate: T::zero(),
            scale: T::zero(),
            origin: None,
        }
    }

    fn at(self, start: f64, elapsed: f64, tenor: f64) -> T {
        let x = self.rate * tenor;
        let load = if x.val() > 2. {
            -(self.scale / self.rate) * (-x).exp_m1()
        } else {
            self.scale * (ql_math::ou_moments::decay_ratio(x) * tenor)
        };
        match self.origin {
            Some(origin) => load * (-self.rate * ((start - origin) + elapsed)).exp(),
            None => load,
        }
    }

    fn long_level(self, tenor: f64, level: T) -> ql_ad::ScaledJetCoeff {
        let w = ql_ad::ScaledJetCoeff::from_f64;
        if self.origin.is_none() && self.rate.val() * tenor > 40. {
            w(self.scale.val()) / self.rate.val()
        } else {
            w(level.val())
        }
    }
}

// A single Hull–White segment with a constant spot loading has a
// closed form. Its fast transient may be narrower than any GL node.
fn hw_asset_variance<T: Real>(
    ir: &IrLgm1fParametrization<T>,
    rho: T,
    start: f64,
    end: f64,
    spot_knots: &[f64],
    sigma: T,
) -> Option<T> {
    if spot_knots.partition_point(|&t| t <= start) != spot_knots.partition_point(|&t| t < end) {
        return None;
    }
    let projection = HwProjection::equity(ir, rho, T::zero(), start, end)?;
    let dt = end - start;
    let rate = projection.dom;
    if rate.origin.is_some() {
        Some(projection.moments(start, end).total(sigma, dt))
    } else {
        Some(crate::AnalyticBsmHullWhiteEngine::effective_variance(
            sigma,
            rate.rate,
            rate.scale,
            rho,
            T::from_f64(dt),
        ))
    }
}

// Orthogonal Gaussian variance after projection on the FX spot factor.
fn fx_residual<T: Real>(d: T, f: T, rho: T, dx: T, fx: T) -> T {
    let v = rate_spread_variance(d, f, rho);
    let g = dx * d - fx * f;
    let r = v - g * g;
    if v.val() > 0. && r.val() < 1e-8 * v.val() {
        let w = ql_ad::ScaledJetCoeff::from_f64;
        let o = T::one();
        return T::sum_products(&[
            (w(1.), [d, d, o, o]),
            (w(1.), [f, f, o, o]),
            (w(-2.), [d, f, rho, o]),
            (w(-1.), [d, d, dx, dx]),
            (w(-1.), [f, f, fx, fx]),
            (w(2.), [d, f, dx, fx]),
        ]);
    }
    r
}

// Project the Gaussian drivers on spot, retaining the variance of the
// projection within each slab. At perfect offset this is the entire risk.
#[derive(Clone, Copy)]
struct HwProjection<T: Real> {
    dom: RateLoading<T>,
    foreign: RateLoading<T>,
    rho: T,
    spot: (T, T),
    var: (T, T),
    expiry: f64,
}

struct HwMoments<T: Real> {
    spot: T,
    spot_low: f64,
    var: T,
    drift: T,
    residual: T,
}

impl<T: Real> HwMoments<T> {
    fn total(&self, sigma: T, dt: f64) -> T {
        let projected = sigma + self.spot + self.spot_low;
        (projected * projected + self.residual) * dt
    }

    fn fit(&self, dt: f64, prior: T, target: T, step: usize, expiry: f64) -> CamResult<T> {
        let shift = self.spot + self.spot_low;
        if shift.val() < 0. {
            // Complete the square at the variance minimum. Select the same
            // upper root as the standard strip solver.
            let d = prior + self.residual * dt - target;
            let x = calibration::solve_strip_quad(dt, T::zero(), d, target.val(), step, expiry)?;
            cfin(x - self.spot - self.spot_low, "calibrated volatility")
        } else {
            let d = prior + self.total(T::zero(), dt) - target;
            calibration::solve_strip_quad(dt, shift * dt, d, target.val(), step, expiry)
        }
    }
}

impl<T: Real> HwProjection<T> {
    fn equity(
        ir: &IrLgm1fParametrization<T>,
        dx: T,
        dv: T,
        start: f64,
        expiry: f64,
    ) -> Option<Self> {
        let dom = ir.rate_loading(start, expiry)?;
        let z = T::zero();
        (dom.rate.val() * (expiry - start) > 2.).then_some(Self {
            dom,
            foreign: RateLoading::zero(),
            rho: z,
            spot: (dx, z),
            var: (dv, z),
            expiry,
        })
    }

    fn fx(
        (dom, dx, dv): (&IrLgm1fParametrization<T>, T, T),
        (foreign, fx, fv): (&IrLgm1fParametrization<T>, T, T),
        rho: T,
        start: f64,
        expiry: f64,
    ) -> Option<Self> {
        let dom = dom.rate_loading(start, expiry)?;
        let foreign = foreign.rate_loading(start, expiry)?;
        (dom.rate.val().max(foreign.rate.val()) * (expiry - start) > 2.).then_some(Self {
            dom,
            foreign,
            rho,
            spot: (dx, fx),
            var: (dv, fv),
            expiry,
        })
    }

    fn loadings(self, start: f64, elapsed: f64, tenor: f64) -> (T, T) {
        (
            self.dom.at(start, elapsed, tenor),
            self.foreign.at(start, elapsed, tenor),
        )
    }

    fn integrate(self, dt: f64, mut add: impl FnMut(f64, f64, f64)) {
        // Keep elapsed and remaining durations separately. A short
        // transient can be narrower than an ulp of the endpoint.
        use ql_math::ou_moments::integrate_loadings;
        let (a, b) = (self.dom.rate.val(), self.foreign.rate.val());
        let (da, db) = (self.dom.origin.is_some(), self.foreign.origin.is_some());
        if da != db && a > 0. && b > 0. {
            // Fixed alpha on one side and HW on the other. Resolve
            // both ends, retaining the smooth contribution in between.
            for (front, k) in [
                (true, if da { a } else { b }),
                (false, if da { b } else { a }),
            ] {
                let mut node = |u: f64, w| {
                    if front {
                        add(u, dt - u, w)
                    } else {
                        add(dt - u, u, w)
                    }
                };
                let half = 0.5 * dt;
                let cut = half.min(40. / k);
                integrate_loadings(k, cut, &mut node);
                if cut < half {
                    integrate_loadings(0., half - cut, |u, w| node(cut + u, w));
                }
            }
        } else {
            let front = if a > b { da } else { db };
            let mut node = |u: f64, w| {
                if front {
                    add(u, dt - u, w)
                } else {
                    add(dt - u, u, w)
                }
            };
            let fast = a.max(b);
            let split = dt.min(40. / fast);
            integrate_loadings(fast, split, &mut node);
            if split < dt {
                integrate_loadings(a.min(b), dt - split, |u, w| node(split + u, w));
            }
        }
    }

    fn delayed_loadings(self, fixing: f64, delay: f64) -> (T, T) {
        let shifted = |leg: RateLoading<T>| {
            let at_fixing = leg.at(fixing, 0., self.expiry - fixing);
            // The change from alpha(u) to alpha(S) is unity for fixed alpha.
            if leg.origin.is_some() {
                at_fixing
            } else {
                at_fixing * (-leg.rate * delay).exp()
            }
        };
        (shifted(self.dom), shifted(self.foreign))
    }

    fn variance_change(self, a: f64, b: f64, prev: f64, sigma: T) -> T {
        let mut total = T::zero();
        self.integrate(b - a, |u, v, w| {
            let remaining = (prev - b) + v;
            let (d, f) = self.loadings(a, u, remaining);
            let (dd, df) = self.delayed_loadings(prev, remaining);
            let (sd, sf) = (d * 2. + dd, f * 2. + df);
            total += (dd * (sd - self.rho * sf)
                + df * (sf - self.rho * sd)
                + sigma * (self.spot.0 * dd - self.spot.1 * df) * 2.)
                * w;
        });
        total
    }

    fn moments(self, start: f64, end: f64) -> HwMoments<T> {
        let (dt, delay) = (end - start, self.expiry - end);
        let ((dx, fx), (dv, fv)) = (self.spot, self.var);
        let mid = dt * 0.5;
        let (d0, f0) = self.loadings(start, mid, delay + mid);
        let x0 = dx * d0 - fx * f0;
        let (mut x, mut v, mut mu, mut residual) = (T::zero(), T::zero(), T::zero(), T::zero());
        self.integrate(dt, |u, remaining, w| {
            let (d, f) = self.loadings(start, u, delay + remaining);
            let delta = dx * d - fx * f - x0;
            let weight = w / dt;
            x += delta * weight;
            v += (dv * d - fv * f) * weight;
            mu += dv * d * weight;
            residual += (fx_residual(d, f, self.rho, dx, fx) + delta * delta) * weight;
        });
        // Keep the low part of each stationary ratio when the transient
        // is smaller than the roundoff in the individual spot loadings.
        let w = ql_ad::ScaledJetCoeff::from_f64;
        let spot = x0 + x;
        let spot_low = (self.dom.long_level(delay + mid, d0) * dx.val()
            - self.foreign.long_level(delay + mid, f0) * fx.val()
            - w(spot.val())
            + w(x.val()))
        .to_f64();
        HwMoments {
            spot,
            spot_low,
            var: v,
            drift: mu,
            residual: residual - x * x,
        }
    }
}

fn hw_fx_variance<T: Real>(
    engine: &AnalyticCcLgmFxOptionEngine<'_, T>,
    start: f64,
    end: f64,
) -> Option<T> {
    let d = engine.ir_dom;
    let f = engine.ir_for;
    let spot = engine.fx;
    let knots = spot.knot_times();
    let (dx, fx) = (engine.rho_dom_fx, engine.rho_for_fx);
    let z = T::zero();
    let hw = HwProjection::fx((d, dx, z), (f, fx, z), engine.rho_dom_for, start, end)?;
    if f.is_passive_zero_on(start, end)
        && let Some(v) = hw_asset_variance(d, dx, start, end, knots, spot.sigma(start))
    {
        return Some(v);
    }
    if d.is_passive_zero_on(start, end)
        && let Some(v) = hw_asset_variance(f, -fx, start, end, knots, spot.sigma(start))
    {
        return Some(v);
    }
    let mut total = z;
    let mut a = start;
    for b in knots
        .iter()
        .copied()
        .filter(|&t| t > start && t < end)
        .chain([end])
    {
        total += hw.moments(a, b).total(spot.sigma(a), b - a);
        a = b;
    }
    Some(total)
}

/// Time used for locating right-continuous parameters, plus the sub-ulp
/// displacement needed for a short remaining tenor on a late panel.
#[derive(Clone, Copy)]
struct IntegrationNode {
    time: f64,
    offset: f64,
}

impl IntegrationNode {
    fn exact(time: f64) -> Self {
        Self { time, offset: 0. }
    }

    #[inline]
    fn new(a: f64, b: f64, x: f64) -> Self {
        let half = (b - a) * 0.5;
        let mid = 0.5 * (a + b);
        let time = (mid + half * x).clamp(a, b.next_down());
        let offset = if (b - a) < 0.01 * b {
            (a - time) + half * (1. + x)
        } else {
            0.
        };
        Self { time, offset }
    }

    #[inline]
    fn until(self, t: f64) -> f64 {
        (t - self.time) - self.offset
    }

    #[inline]
    fn since(self, t: f64) -> f64 {
        (self.time - t) + self.offset
    }
}

/// Partition at every distinct knot. Generate shared endpoints once, so
/// subdivision of a narrow panel cannot create gaps or overlapping cells.
fn for_each_panel(
    t0: f64,
    t1: f64,
    knots: &[f64],
    count: impl Fn(f64) -> usize,
    mut f: impl FnMut(f64, f64),
) {
    if t1 <= t0 {
        return;
    }
    let mut start = t0;
    let first = knots.partition_point(|&k| k <= t0);
    for end in knots[first..]
        .iter()
        .copied()
        .take_while(|&k| k < t1)
        .chain([t1])
    {
        let span = end - start;
        let n = count(span);
        let h = span / n as f64;
        let mut a = start;
        for i in 1..=n {
            let b = if i == n {
                end
            } else {
                (start + (i as f64) * h).min(end)
            };
            if b > a {
                f(a, b);
            }
            a = b;
        }
        start = end;
    }
}

fn for_each_piecewise_gl16_node(
    t0: f64,
    t1: f64,
    knots: &[f64],
    rate_scale: f64,
    mut f: impl FnMut(IntegrationNode, f64),
) {
    let rule = gauss_legendre(16);
    let rate = rate_scale.max(1.0);
    for_each_panel(
        t0,
        t1,
        knots,
        |span| ((span * rate).ceil() as usize).clamp(1, 64),
        |a, b| {
            let half = (b - a) * 0.5;
            for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
                f(IntegrationNode::new(a, b, x), half * w);
            }
        },
    );
}

fn integrate_piecewise_1d<T: Real>(
    t0: f64,
    t1: f64,
    knots: &[f64],
    rate_scale: f64,
    mut f: impl FnMut(IntegrationNode) -> T,
) -> T {
    let mut total = T::zero();
    for_each_piecewise_gl16_node(t0, t1, knots, rate_scale, |u, w_eff| {
        total += f(u) * w_eff;
    });
    total
}

// Discount-bond exponent over a single step, before applying the state.
struct RateInterval<T: Real> {
    h_end: T,
    dh: T,
    convexity: T,
}

impl<T: Real> IrLgm1fParametrization<T> {
    fn interval(&self, s: f64, t: f64) -> RateInterval<T> {
        let (hs, ht) = (self.h(s), self.h(t));
        let dh = self.h_difference(s, t, hs, ht);
        RateInterval {
            h_end: ht,
            dh,
            convexity: dh * (ht + hs) * self.zeta(s) * 0.5,
        }
    }
}

// The conditional Gaussian log moment of X/N0 fixes the FX (or CPI)
// drift. This avoids separately subtracting the foreign convexity and
// measure-change integrals, whose leading terms cancel.
fn fx_step_drift<T: Real>(
    carry: T,
    domestic: &RateInterval<T>,
    foreign: &RateInterval<T>,
    domestic_covariance: T,
    variance: T,
) -> T {
    carry + domestic.convexity - foreign.convexity + domestic.h_end * domestic_covariance
        - variance * 0.5
}

pub(crate) fn ir_rate_scale<T: Real>(ir: &IrLgm1fParametrization<T>) -> f64 {
    ir.segments.iter().fold(1.0_f64, |m, s| {
        m.max(s.kappa.val().abs() * 2.0)
            .max(s.alpha_rate.val().abs() * 2.0)
    })
}

/// Panel-wise sums for simultaneous moments or a time average. Keeping the
/// final scale outside the Gauss sum also preserves the short-time limit.
fn integrate_arr<T: Real, const N: usize>(
    t0: f64,
    t1: f64,
    knots: &[f64],
    rate_scale: f64,
    divisor: f64,
    mut f: impl FnMut(IntegrationNode) -> [T; N],
) -> [T; N] {
    let (rule, rate) = (gauss_legendre(16), rate_scale.max(1.));
    let mut total = [T::zero(); N];
    for_each_panel(
        t0,
        t1,
        knots,
        |span| ((span * rate).ceil() as usize).clamp(1, 64),
        |a, b| {
            let mut sub = [T::zero(); N];
            for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
                let v = f(IntegrationNode::new(a, b, x));
                for i in 0..N {
                    sub[i] += v[i] * w;
                }
            }
            let scale = ((b - a) * 0.5) / divisor;
            for i in 0..N {
                total[i] += sub[i] * scale;
            }
        },
    );
    total
}

fn integrate_avg_clamped_1d<T: Real>(
    t0: f64,
    t1: f64,
    knots: &[f64],
    rate_scale: f64,
    mut f: impl FnMut(IntegrationNode) -> T,
) -> T {
    if t1 <= t0 {
        return f(IntegrationNode::exact(t0));
    }
    integrate_arr(t0, t1, knots, rate_scale, t1 - t0, |node| [f(node)])[0]
}

/// Piecewise 16-point Gauss-Legendre integral on `[t0, t1]` with strict interior node clamping.
fn integrate_clamped_1d<T: Real>(
    t0: f64,
    t1: f64,
    knots: &[f64],
    rate_scale: f64,
    f: impl FnMut(IntegrationNode) -> T,
) -> T {
    if t1 <= t0 {
        T::zero()
    } else {
        integrate_avg_clamped_1d(t0, t1, knots, rate_scale, f) * (t1 - t0)
    }
}

/// Multiply by exp(growth) without rounding the growth factor first.
pub(crate) fn apply_log_growth<T: Real>(spot: T, growth: T) -> T {
    if growth.val().abs() < 700. {
        spot * growth.exp()
    } else {
        let weight = ql_ad::ScaledJetCoeff::from_log_product(1., growth.val());
        T::sum_products(&[(weight, [spot, (growth - growth.val()).exp()])])
    }
}

// A rounded level alone can discard the entire deterministic option payoff.
#[derive(Clone, Copy)]
struct CamForward<T: Real> {
    spot: T,
    growth: T,
    level: T,
}

impl<T: Real> From<T> for CamForward<T> {
    fn from(level: T) -> Self {
        Self {
            spot: level,
            growth: T::zero(),
            level,
        }
    }
}

impl<T: Real> CamForward<T> {
    fn new(spot: T, growth: T) -> CamResult<Self> {
        let level = apply_log_growth(spot, growth);
        cpos(level, "effective forward > 0")?;
        Ok(Self {
            spot,
            growth,
            level,
        })
    }

    fn gap(self, strike: T) -> T {
        ql_math::scaled_math::forward_gap(self.spot, strike, self.growth, self.level)
    }

    fn black(self, strike: T, vol: T, expiry: T, df: T, is_call: bool) -> T {
        ql_vol::black76_price_with_difference(
            self.level,
            strike,
            self.gap(strike),
            vol,
            expiry,
            df,
            is_call,
        )
    }
}

// Use the original level when the state is initialized at ln(S0). Freeze
// only the numeric anchor, so independent state sensitivities are preserved.
fn conditional_spot<T: Real>(initial: f64, state: T) -> CamResult<T> {
    let spot = if initial > 0. && initial.is_finite() && state.val() == initial.ln() {
        (state - T::from_f64(state.val())).exp() * initial
    } else {
        state.exp()
    };
    cpos(spot, "conditional spot > 0")
}

fn cross_fx_spot<T: Real>(i: usize, d: usize, fx: impl Fn(usize) -> (T, T)) -> CamResult<T> {
    if i == d {
        return Ok(T::one());
    }
    let leg = |ccy| {
        if ccy == 0 {
            (T::one(), T::zero())
        } else {
            fx(ccy - 1)
        }
    };
    let (a, x) = leg(i);
    let (b, y) = leg(d);
    let initial = a.val() / b.val();
    if initial.is_finite() && initial > 0. && x.val() == a.val().ln() && y.val() == b.val().ln() {
        let shift = (x - T::from_f64(x.val())) - (y - T::from_f64(y.val()));
        cpos(shift.exp() * initial, "FX spot > 0")
    } else {
        cpos((x - y).exp(), "FX spot > 0")
    }
}

fn conditional_bond<T: Real>(
    ir: &IrLgm1fParametrization<T>,
    curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
    ccy: usize,
    start: f64,
    maturity: f64,
    state: T,
) -> CamResult<(T, T)> {
    let pt = cpos(curves.ir_discount_factor(ccy, start), "P(0, t) > 0")?;
    let pm = cpos(curves.ir_discount_factor(ccy, maturity), "P(0, T) > 0")?;
    let interval = ir.interval(start, maturity);
    let growth = curves.ir_log_discount_ratio(ccy, start, pt, maturity, pm)
        + interval.dh * state
        + interval.convexity;
    Ok((
        cpos((-growth).exp(), "conditional discount factor > 0")?,
        growth,
    ))
}

fn conditional_fx_forward<T: Real>(
    dom: (&IrLgm1fParametrization<T>, &impl YieldTermStructure<T>, T),
    foreign: (&IrLgm1fParametrization<T>, &impl YieldTermStructure<T>, T),
    start: f64,
    maturity: f64,
    spot0: T,
    log_spot: T,
) -> CamResult<(CamForward<T>, T)> {
    cwin(
        start,
        maturity,
        false,
        "conditional FX requires 0 <= t <= T",
    )?;
    cfin(dom.2, "domestic state")?;
    cfin(foreign.2, "foreign state")?;
    let gd = dom
        .0
        .conditional_log_growth(dom.1, start, dom.2, start, maturity)?;
    let gf = foreign
        .0
        .conditional_log_growth(foreign.1, start, foreign.2, start, maturity)?;
    let df = cpos((-gd).exp(), "domestic conditional discount > 0")?;
    cpos((-gf).exp(), "foreign conditional discount > 0")?;
    let spot = conditional_spot(spot0.val(), log_spot)?;
    Ok((CamForward::new(spot, gd - gf)?, df))
}

fn equity_forward<T: Real>(
    spot: T,
    fx: T,
    (pi, gi): (T, T),
    (pd, gd): (T, T),
    dividend_growth: T,
    quanto_log: T,
    mode: CrossAssetLgmEqPayoffMode<T>,
) -> CamResult<(CamForward<T>, T, T, T)> {
    let (base, growth, df, scale) = match mode {
        CrossAssetLgmEqPayoffMode::Native => (spot, gi - dividend_growth, pi, fx),
        CrossAssetLgmEqPayoffMode::Composite => (spot * fx, gd - dividend_growth, pd, T::one()),
        CrossAssetLgmEqPayoffMode::Quanto { fx_conversion_rate } => (
            spot,
            gi - dividend_growth + quanto_log,
            pd,
            fx_conversion_rate,
        ),
    };
    let fwd = CamForward::new(base, growth)?;
    Ok((
        fwd,
        df,
        cpos(quanto_log.exp(), "quanto adjustment > 0")?,
        scale,
    ))
}

// Variance of the domestic minus foreign rate exposure. At rho close
// to one a small residual may be the entire FX or CPI option variance.
#[inline]
fn rate_spread_variance<T: Real>(d: T, f: T, rho: T) -> T {
    if rho.val() > 0.9 {
        let residual = d - f;
        residual * residual + (T::one() - rho) * d * f * 2.
    } else {
        d * d + f * f - rho * d * f * 2.
    }
}

#[inline]
fn sparse_inner<T: Real>(corr: &[Vec<T>], a: &[(usize, T)], b: &[(usize, T)]) -> T {
    let (mut value, mut scale) = (T::zero(), 0.);
    for &(i, x) in a {
        for &(j, y) in b {
            let term = x * corr[i][j] * y;
            value += term;
            scale += term.val().abs();
        }
    }
    if scale > 0. && value.val().abs() < 1e-8 * scale {
        // Preserve the residual of nearly identical factors and its AD
        // sensitivities before rounding each of the cancelling products.
        let one = ql_ad::ScaledJetCoeff::from_f64(1.);
        let mut terms = Vec::with_capacity(a.len() * b.len());
        for &(i, x) in a {
            for &(j, y) in b {
                terms.push((one, [x, corr[i][j], y]));
            }
        }
        return ql_ad::sum_products(&terms);
    }
    value
}

fn checked_variance<T: Real>(v: T) -> CamResult<T> {
    req(
        v.all_lanes_finite() && v.val() > -1e-14,
        CrossAssetError::NonFiniteInput("invalid forward variance"),
    )?;
    Ok(if v.val() < 0.0 { T::zero() } else { v })
}

/// Provider of currency discount curves for [`CrossAssetStepPropagator`].
pub trait CrossAssetCurveProvider<T: Real> {
    fn num_ir_curves(&self) -> usize;
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T;

    /// ln(D(start)/D(end)) on the provider's model clock, using the two
    /// already validated discounts from ir_discount_factor. Providers with
    /// explicit rates can preserve carry lost to rounding in those discounts.
    #[doc(hidden)]
    fn ir_log_discount_ratio(&self, _ccy_idx: usize, _start: f64, ds: T, _end: f64, dt: T) -> T {
        ql_math::scaled_math::log_ratio(ds, dt)
    }
}

impl<T: Real, C: YieldTermStructure<T> + ?Sized> CrossAssetCurveProvider<T> for [&C] {
    #[inline]
    fn num_ir_curves(&self) -> usize {
        self.len()
    }

    #[inline]
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T {
        self[ccy_idx].discount_factor(t)
    }

    fn ir_log_discount_ratio(&self, ccy_idx: usize, start: f64, ds: T, end: f64, dt: T) -> T {
        ql_curves::log_discount_ratio(self[ccy_idx], start, ds, end, dt)
    }
}

impl<T: Real, C: YieldTermStructure<T> + ?Sized, const N: usize> CrossAssetCurveProvider<T>
    for [&C; N]
{
    #[inline]
    fn num_ir_curves(&self) -> usize {
        N
    }

    #[inline]
    fn ir_discount_factor(&self, ccy_idx: usize, t: f64) -> T {
        self[ccy_idx].discount_factor(t)
    }

    fn ir_log_discount_ratio(&self, ccy_idx: usize, start: f64, ds: T, end: f64, dt: T) -> T {
        self.as_slice()
            .ir_log_discount_ratio(ccy_idx, start, ds, end, dt)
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

    fn ir_log_discount_ratio(&self, ccy_idx: usize, start: f64, ds: T, end: f64, dt: T) -> T {
        self.as_slice()
            .ir_log_discount_ratio(ccy_idx, start, ds, end, dt)
    }
}

fn currency_carries<T: Real>(
    curves: &(impl CrossAssetCurveProvider<T> + ?Sized),
    n_ccy: usize,
    start: f64,
    end: f64,
) -> CamResult<Vec<T>> {
    (0..n_ccy)
        .map(|ccy| {
            let ds = cpos(curves.ir_discount_factor(ccy, start), "IR discount factor")?;
            let dt = cpos(curves.ir_discount_factor(ccy, end), "IR discount factor")?;
            cfin(
                curves.ir_log_discount_ratio(ccy, start, ds, end, dt),
                "IR carry",
            )
        })
        .collect()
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

    fn ir_log_discount_ratio(&self, ccy_idx: usize, start: f64, ds: T, end: f64, dt: T) -> T {
        self.ir_curves
            .ir_log_discount_ratio(ccy_idx, start, ds, end, dt)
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
        knots.dedup();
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

    // V(0,t) and V(t,T) - V(0,T) + V(0,t). The entire interval (t,T)
    // cancels in the latter. Factor the loading differences on [0,t].
    fn auxiliary_adjustments(
        &self,
        ccy: usize,
        factor: usize,
        aux: &IrLgm1fParametrization<T>,
        t: f64,
        maturity: f64,
        sign: f64,
    ) -> (T, T) {
        if t == 0. {
            return (T::zero(), T::zero());
        }
        let rho_d = self.corr[self.ir_factor_idx(0)][factor];
        let rho_c = self.corr[self.ir_factor_idx(ccy)][factor];
        let aux_t = aux.bond_loading(t);
        let ir_t = self.ir[ccy].bond_loading(t);
        let d_aux = aux.h_increment(t, maturity);
        let d_ir = self.ir[ccy].h_increment(t, maturity);
        let mut v0 = T::zero();
        let mut adjustment = T::zero();
        for_each_piecewise_gl16_node(
            0.,
            t,
            &self.collect_all_knots(),
            self.max_rate_scale(),
            |node, w| {
                let u = node.time;
                let load = aux_t(node);
                let d_load = d_aux * aux.alpha(u);
                let mut measure =
                    rho_d * self.ir[0].h(u) * self.ir[0].alpha(u) + rho_c * ir_t(node);
                if ccy > 0 {
                    measure -=
                        self.corr[self.fx_factor_idx(ccy - 1)][factor] * self.fx[ccy - 1].sigma(u);
                }
                let d_measure = rho_c * d_ir * self.ir[ccy].alpha(u);
                v0 += (load * load * 0.5 + measure * load * sign) * w;
                adjustment -= (d_load * (load + d_load * 0.5)
                    + (measure * d_load + d_measure * (load + d_load)) * sign)
                    * w;
            },
        );
        (v0, adjustment)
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
            let df_t = cpos(inflation_curve.discount_factor(t), "inflation discount")?;
            let df_m = cpos(inflation_curve.discount_factor(big_t), "inflation discount")?;
            let (v0, v_tilde) = self.auxiliary_adjustments(
                comp.currency_idx(),
                self.inf_factor_idx(inf_idx),
                comp.lgm(),
                t,
                big_t,
                -1.,
            );
            let index_ratio = (comp.h(t) * z_inf - y_inf - v0).exp() / df_t;
            let forward_ratio =
                (df_t / df_m) * (comp.lgm().h_increment(t, big_t) * z_inf + v_tilde).exp();
            Ok((
                cpos(index_ratio, "inflation index ratio")?,
                cpos(forward_ratio, "inflation forward ratio")?,
            ))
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
            cpos(forward_ratio * nom_bond, "real zero bond")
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
            cpos(index_ratio * forward_ratio * nom_bond, "CPI zero bond")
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
            let s0_t = cpos(survival_curve.discount_factor(t), "survival at horizon")?;
            let s0_big_t = cnneg(
                survival_curve.discount_factor(big_t),
                "survival at maturity",
            )?;
            let (v0, v_tilde) = self.auxiliary_adjustments(
                comp.currency_idx(),
                self.cr_factor_idx(cr_idx),
                comp.lgm(),
                t,
                big_t,
                1.,
            );
            let s_t = s0_t * (-comp.h(t) * z_cr + y_cr - v0).exp();
            let s_tilde =
                (s0_big_t / s0_t) * (-comp.lgm().h_increment(t, big_t) * z_cr + v_tilde).exp();
            Ok((
                cnneg(s_t, "survival")?,
                cnneg(s_tilde, "conditional survival")?,
            ))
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
            cnneg(s_t * s_tilde * nom_bond, "defaultable zero bond")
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
            let ir_loading = self.ir[ccy].bond_loading(big_t);
            let knots = self.collect_all_knots();
            let rate = self.max_rate_scale();
            let kappa_c = comp.kappa();
            let conv = rho_zc
                * integrate_piecewise_1d(0.0, t, &knots, rate, |u| {
                    ir_loading(u) * (-kappa_c * u.until(big_t)).exp() * comp.sigma(u.time)
                });
            cpos(base * conv.exp(), "commodity forward price")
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
        let cols = self.active_rank;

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
                if !draws.iter().all(|z| z.all_lanes_finite()) {
                    return Err(CrossAssetError::NonFiniteInput("normal draw"));
                }
            }
            let mut path = Vec::with_capacity(self.steps.len() + 1);
            path.push(self.initial_state.clone());
            for (k, step) in self.steps.iter().enumerate() {
                let next = step.advance_vec(&path[k], &step_normals[k]);
                if !next.iter().all(|x| x.all_lanes_finite()) {
                    return Err(CrossAssetError::NonFiniteInput(
                        "propagated next_state entry",
                    ));
                }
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
            if !flat_normals.iter().all(|z| z.all_lanes_finite()) {
                return Err(CrossAssetError::NonFiniteInput("normal draw"));
            }
            let mut curr = self.initial_state.clone();
            let mut next = vec![T::zero(); d];
            for (k, step) in self.steps.iter().enumerate() {
                let draws = &flat_normals[(k * d)..((k + 1) * d)];
                step.advance(&curr, draws, &mut next);
                if !next.iter().all(|x| x.all_lanes_finite()) {
                    return Err(CrossAssetError::NonFiniteInput(
                        "propagated next_state entry",
                    ));
                }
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

    let carries = currency_carries(curves, n_ccy, s, t)?;
    let rates: Vec<_> = cam.ir.iter().map(|ir| ir.interval(s, t)).collect();

    // Only the commodities revert. FX and equities also carry the
    // currency rate states observed at the beginning of the step.
    for i in 0..d {
        a_mat[i * d + i] = T::one();
    }
    for j in 0..cam.fx.len() {
        let p = cam.fx_state_idx(j);
        a_mat[p * d + cam.ir_state_idx(0)] = rates[0].dh;
        a_mat[p * d + cam.ir_state_idx(j + 1)] = -rates[j + 1].dh;
    }
    for (k, eq) in cam.eq.iter().enumerate() {
        let c = eq.currency_idx();
        a_mat[cam.eq_state_idx(k) * d + cam.ir_state_idx(c)] = rates[c].dh;
    }
    for (k, com) in cam.com.iter().enumerate() {
        let p = cam.com_state_idx(k);
        a_mat[p * d + p] = (-com.kappa() * (t - s)).exp();
    }

    // One traversal for every drift and covariance. Each row has at most
    // three non-zero Brownian loadings. Keep the strips' individual sums.
    let mut cov = vec![T::zero(); d * d];
    let loadings: Vec<_> = cam.ir.iter().map(|ir| ir.bond_loading(t)).collect();
    let mut g = vec![T::zero(); n_ccy];
    let mut sparse_rows = vec![(0_usize, [(0_usize, T::zero()); 3]); d];
    let zero = (0, T::zero());
    let f0 = cam.ir_factor_idx(0);
    for_each_piecewise_gl16_node(s, t, knots, rate, |node, w_eff| {
        let u = node.time;
        for (c, ir) in cam.ir.iter().enumerate() {
            g[c] = loadings[c](node);
            sparse_rows[cam.ir_state_idx(c)] =
                (1, [(cam.ir_factor_idx(c), ir.alpha(u)), zero, zero]);
        }
        for (j, fx) in cam.fx.iter().enumerate() {
            sparse_rows[cam.fx_state_idx(j)] = (
                3,
                [
                    (f0, g[0]),
                    (cam.ir_factor_idx(j + 1), -g[j + 1]),
                    (cam.fx_factor_idx(j), fx.sigma(u)),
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
        for (k, eq) in cam.eq.iter().enumerate() {
            let c = eq.currency_idx();
            let row = cam.eq_state_idx(k);
            let f = cam.eq_factor_idx(k);
            let sigma = eq.sigma(u);
            sparse_rows[row] = (2, [(cam.ir_factor_idx(c), g[c]), (f, sigma), zero]);
        }
        for (k, com) in cam.com.iter().enumerate() {
            let c = com.currency_idx();
            let row = cam.com_state_idx(k);
            let f = cam.com_factor_idx(k);
            let g_com = (-com.kappa() * node.until(t)).exp() * com.sigma(u);
            let mut shift = cam.corr[f0][f] * cam.ir[0].h(u) * cam.ir[0].alpha(u);
            if c > 0 {
                shift -= cam.corr[cam.fx_factor_idx(c - 1)][f] * cam.fx[c - 1].sigma(u);
            }
            drift[row] += g_com * shift * w_eff;
            sparse_rows[row] = (1, [(f, g_com), zero, zero]);
        }

        // Accumulate symmetric outer product w_eff * G(u; t) * Corr * G(u; t)^T:
        for p in 0..d {
            let (len_p, ref entries_p) = sparse_rows[p];
            for q in p..d {
                let (len_q, ref entries_q) = sparse_rows[q];
                let quad = sparse_inner(&cam.corr, &entries_p[..len_p], &entries_q[..len_q]);
                cov[p * d + q] += quad * w_eff;
            }
        }
    });

    for p in 0..d {
        for q in (p + 1)..d {
            cov[q * d + p] = cov[p * d + q];
        }
    }

    let covariance = |i: usize, j: usize| cov[i * d + j];
    let z0 = cam.ir_state_idx(0);
    for j in 0..cam.fx.len() {
        let c = j + 1;
        let z = cam.ir_state_idx(c);
        let x = cam.fx_state_idx(j);
        drift[z] = rates[0].h_end * covariance(z0, z)
            - rates[c].h_end * covariance(z, z)
            - covariance(x, z);
        drift[x] = fx_step_drift(
            carries[0] - carries[c],
            &rates[0],
            &rates[c],
            covariance(z0, x),
            covariance(x, x),
        );
    }
    for (k, eq) in cam.eq.iter().enumerate() {
        let c = eq.currency_idx();
        let row = cam.eq_state_idx(k);
        // The financed foreign equity is converted to domestic using X.
        let quanto = if c > 0 {
            covariance(cam.fx_state_idx(c - 1), row)
        } else {
            T::zero()
        };
        drift[row] = carries[c] - eq.dividend_curve().log_growth(s, t)?
            + rates[c].convexity
            + rates[0].h_end * covariance(z0, row)
            - quanto
            - covariance(row, row) * 0.5;
    }

    if !a_mat.iter().chain(&drift).all(Real::all_lanes_finite) {
        return Err(CrossAssetError::NonFiniteInput("step transition or drift"));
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
