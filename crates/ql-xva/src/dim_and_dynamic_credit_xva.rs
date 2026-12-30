//! Regression and Delta-Gamma-Normal VaR Dynamic Initial Margin calculators,
//! stochastic-credit wrong-way-risk XVA aggregation, and multi-rating Gaussian-copula
//! credit migration simulation.

use crate::cube::{CubeError, NpvCube};
use crate::metrics::{ExposureSum, exposure_mean, path_std_dev, sum_three, valid_survival_step};
use ql_ad::{Real, TapeScope};
use ql_math::sample_moments::OrderedSum;
use ql_math::{PhiloxRng, inv_norm_cdf, try_inv_norm_cdf_f64};
use thiserror::Error;

mod causal;
pub use causal::CausalCvaBounds;

/// Errors returned by DIM, dynamic-credit XVA, and credit migration engines.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum DimDynamicCreditError {
    #[error(transparent)]
    Cube(#[from] CubeError),
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("non-finite value encountered: {0}")]
    NonFiniteValue(String),
    #[error("numerical failure: {0}")]
    NumericalFailure(String),
}

use DimDynamicCreditError as E;
type Res<T> = Result<T, DimDynamicCreditError>;
type DimOutput<T> = (NpvCube<T>, Vec<T>, Vec<T>, T, T);
type ScaledTransition<T> = (Vec<Vec<T>>, Option<Vec<Vec<T>>>);

fn req_cfg(ok: bool, m: &str) -> Res<()> {
    ok.then_some(()).ok_or_else(|| E::InvalidConfig(m.into()))
}
fn req_inp(ok: bool, m: &str) -> Res<()> {
    ok.then_some(()).ok_or_else(|| E::InvalidInput(m.into()))
}
fn req_fin(ok: bool, m: &str) -> Res<()> {
    ok.then_some(()).ok_or_else(|| E::NonFiniteValue(m.into()))
}
fn req_num(ok: bool, m: &str) -> Res<()> {
    ok.then_some(())
        .ok_or_else(|| E::NumericalFailure(m.into()))
}
fn all_fin<T: Real>(xs: &[T]) -> bool {
    xs.iter().all(Real::all_lanes_finite)
}
fn inv_z(a: f64) -> Res<f64> {
    try_inv_norm_cdf_f64(a).map_err(|e| E::NumericalFailure(e.to_string()))
}

/// Smooth strictly positive variance floor:
/// $v_{\text{pos}} = \tfrac{1}{2}(v + \sqrt{v^2 + \epsilon^2}) + \epsilon_{\min}$.
#[inline]
pub fn smooth_positive_variance<T: Real>(v: T, smooth_eps: f64, min_floor: f64) -> T {
    if smooth_eps == 0. && v.val() > 0. {
        return v + min_floor;
    }
    let e2 = smooth_eps * smooth_eps;
    let scale = v.val().abs().max(smooth_eps.abs());
    let lost_square =
        !(v.val() * v.val() + e2).is_normal() || (smooth_eps != 0. && !e2.is_normal());
    if lost_square && scale > 0. && scale.is_finite() {
        // The value and its derivatives can fit even when v² or epsilon²
        // cannot. Scale the norm and differentiate the original function.
        use ql_ad::ScaledJetCoeff as Coeff;
        let x = v.val() / scale;
        let r = x.hypot(smooth_eps / scale);
        let half = if x >= 0. {
            scale * (0.5 * (x + r))
        } else {
            smooth_eps * (0.5 * (smooth_eps / scale) / (r - x))
        };
        let e = Coeff::from_f64(smooth_eps) / scale;
        let slope = if x >= 0. {
            Coeff::from_f64(0.5 * (1. + x / r))
        } else {
            e * e / (2. * r * (r - x))
        };
        let second = e * e / (2. * r * r * r) / scale;
        if T::derivative_order() <= 2 {
            return T::lift_jet2_fn(&[v], half + min_floor, |_| slope, |_, _| second);
        }
        // For f(v) = (v + hypot(v, ε))/2, (v² + ε²) f''' + 3v f'' = 0.
        let dv = v - v.val();
        let mut terms = vec![(slope, vec![dv]), (second * 0.5, vec![dv; 2])];
        let norm = Coeff::from_f64(r) * scale;
        for n in 3..=T::derivative_order() {
            let a = terms[n - 2].0 * v.val() * (2 * n - 3) as f64;
            let b = terms[n - 3].0 * (n - 3) as f64;
            terms.push((-(a + b) / (norm * norm * n as f64), vec![dv; n]));
        }
        return T::from_f64(half + min_floor) + T::sum_product_terms(&terms);
    }
    let e2 = T::from_f64(e2);
    let s = (v * v + e2).sqrt();
    let half = if v.val() >= 0.0 {
        (v + s) * 0.5
    } else {
        e2 * 0.5 / (s - v)
    };
    half + T::from_f64(min_floor)
}

fn check_times(ts: &[f64]) -> Res<()> {
    req_inp(crate::cube::valid_exposure_times(ts), "invalid time grid")
}

fn check_cube<T: Real>(c: &NpvCube<T>, lbl: &str) -> Res<()> {
    if c.n_netting_sets == 0 || c.n_paths == 0 {
        return Err(CubeError::InvalidPathCount.into());
    }
    check_times(&c.times)?;
    let n = NpvCube::<T>::data_len(c.n_netting_sets, c.times.len(), c.n_paths)
        .ok_or(CubeError::DimensionOverflow)?;
    req_inp(n == c.data.len(), &format!("{lbl} length mismatch"))?;
    req_fin(all_fin(&c.data), &format!("{lbl} non-finite"))
}

fn check_match<T: Real>(
    c: &NpvCube<T>,
    ts: &[f64],
    np: usize,
    lo: Option<f64>,
    lbl: &str,
) -> Res<()> {
    check_cube(c, lbl)?;
    let ok =
        c.times == ts && c.n_paths == np && lo.is_none_or(|m| c.data.iter().all(|x| x.val() >= m));
    req_inp(ok, &format!("{lbl} mismatch"))
}

fn check_conf(a: f64, lo: f64) -> Res<()> {
    let ok = a.is_finite() && a > lo && a < 1.0;
    req_cfg(ok, &format!("confidence must lie in ({lo}, 1)"))
}

fn check_dim_opts<T: Real>(c: f64, q: f64, pos: [f64; 3], a: Option<T>, s: Option<T>) -> Res<()> {
    check_conf(c, 0.5)?;
    check_conf(q, 0.0)?;
    let p_ok = pos.iter().all(|x| x.is_finite() && *x > 0.0);
    req_cfg(p_ok, "DIM scale/floor must be > 0")?;
    let a_ok = [a, s]
        .into_iter()
        .flatten()
        .all(|x| x.all_lanes_finite() && x.val() >= 0.0);
    req_cfg(a_ok, "DIM anchor/scaling must be finite and >= 0")
}

fn finalize_dim<T: Real>(
    times: &[f64],
    raw: &[Vec<T>],
    raw_exp: &[T],
    opts: (Option<T>, Option<T>, f64),
) -> Res<DimOutput<T>> {
    let ((im0, explicit, q_lvl), t0) = (opts, raw_exp[0]);
    let sc = match (explicit, im0) {
        (Some(s), _) => s,
        (None, Some(v)) if t0.val() > 1e-15 => v / t0,
        (None, Some(_)) => return Err(E::InvalidInput("cannot anchor zero t0 DIM".into())),
        (None, None) => T::one(),
    };
    let (nt, np) = (times.len(), raw[0].len());
    let mut cube = NpvCube::<T>::try_new(1, times.to_vec(), np)?;
    let (mut exp_v, mut q_v) = (Vec::with_capacity(nt), Vec::with_capacity(nt));
    for k in 0..nt {
        let sl = cube.time_slice_mut(0, k);
        for (dst, &src) in sl.iter_mut().zip(&raw[k]) {
            *dst = src * sc;
        }
        exp_v.push(raw_exp[k] * sc);
        q_v.push(emp_q_real(sl, q_lvl));
    }
    let fin = all_fin(&cube.data) && all_fin(&exp_v) && all_fin(&q_v) && sc.all_lanes_finite();
    req_fin(fin, "DIM non-finite")?;
    Ok((cube, exp_v, q_v, sc, t0))
}

fn emp_q_real<T: Real>(vals: &[T], alpha: f64) -> T {
    let n = vals.len();
    if n == 1 {
        return vals[0];
    }
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by(|&a, &b| vals[a].val().total_cmp(&vals[b].val()));
    let pos = (alpha * (n - 1) as f64).clamp(0.0, (n - 1) as f64);
    let lo = pos.floor() as usize;
    let (hi, w) = ((lo + 1).min(n - 1), pos - lo as f64);
    vals[ord[lo]] * T::from_f64(1.0 - w) + vals[ord[hi]] * T::from_f64(w)
}

fn emp_var_es<T: Real>(vals: &[T], alpha: f64) -> (T, T) {
    let (n, nf) = (vals.len(), vals.len() as f64);
    let mut ord: Vec<usize> = (0..n).collect();
    ord.sort_by(|&a, &b| vals[a].val().total_cmp(&vals[b].val()));
    let var = vals[ord[((alpha * nf).ceil() as usize).saturating_sub(1).min(n - 1)]];
    let k = ((alpha * nf).floor() as usize).min(n - 1);
    let mass = (1.0 - alpha) * nf;
    if mass <= 1.0 {
        return (var, vals[ord[n - 1]]);
    }
    let mut tail = ExposureSum::new();
    tail.push(vals[ord[k]] * T::from_f64((k as f64 + 1.0 - alpha * nf).max(0.0)));
    for &i in &ord[k + 1..] {
        tail.push(vals[i]);
    }
    let es_raw = tail.per_path(T::from_f64(1.0 / mass), T::from_f64((n - k) as f64 / mass));
    let es = if es_raw.val() >= var.val() {
        es_raw
    } else {
        var
    };
    (var, es)
}

fn monomial_exps(dim: usize, max_ord: usize) -> Res<Vec<Vec<usize>>> {
    req_cfg(
        ql_math::total_degree_basis_size(dim, max_ord).is_some_and(|n| n <= 512),
        "polynomial basis > 512 terms",
    )?;
    let mut terms = ql_math::total_degree_multi_indices(&vec![true; dim], max_ord)
        .ok_or(CubeError::DimensionOverflow)?;
    // DIM uses reverse lexicographic order within each degree.
    terms.reverse();
    terms.sort_by_key(|row| row.iter().sum::<usize>());
    Ok(terms)
}

/// Gauss-Jordan row operations in pivot order. Each finished column holds
/// the reciprocal pivot and multipliers for any subsequent right-hand side.
struct Elimination<T> {
    factors: Vec<Vec<T>>,
    pivots: Vec<usize>,
}

impl<T: Real> Elimination<T> {
    fn factor(mut m: Vec<Vec<T>>) -> Res<Self> {
        let n = m.len();
        let mut pivots = Vec::with_capacity(n);
        for c in 0..n {
            let (pivot, best) = (c..n)
                .map(|r| (r, m[r][c].val().abs()))
                .max_by(|x, y| x.1.total_cmp(&y.1))
                .unwrap();
            req_num(best.is_finite() && best > 1e-14, "singular linear system")?;
            pivots.push(pivot);
            if pivot != c {
                let (top, bottom) = m.split_at_mut(pivot);
                top[c][c..].swap_with_slice(&mut bottom[0][c..]);
            }
            let inv = T::one() / m[c][c];
            m[c][c] = inv;
            m[c][c + 1..].iter_mut().for_each(|v| *v *= inv);
            for r in 0..n {
                let f = m[r][c];
                if r != c && (f.val() != 0.0 || f.has_nonzero_derivative_lanes()) {
                    for j in c + 1..n {
                        let v = m[c][j];
                        m[r][j] -= f * v;
                    }
                }
            }
        }
        Ok(Self { factors: m, pivots })
    }

    fn solve<U: Real + std::ops::Mul<T, Output = U>>(&self, rhs: &mut [impl AsMut<[U]>]) {
        for (c, &pivot) in self.pivots.iter().enumerate() {
            rhs.swap(c, pivot);
            rhs[c]
                .as_mut()
                .iter_mut()
                .for_each(|v| *v = *v * self.factors[c][c]);
            for (r, row) in self.factors.iter().enumerate() {
                let f = row[c];
                if r != c && (f.val() != 0.0 || f.has_nonzero_derivative_lanes()) {
                    for j in 0..rhs[c].as_mut().len() {
                        let v = rhs[c].as_mut()[j];
                        rhs[r].as_mut()[j] -= v * f;
                    }
                }
            }
        }
    }
}

fn gauss_jordan<T: Real>(a: &[Vec<T>], b: &[Vec<T>]) -> Res<Vec<Vec<T>>> {
    let mut rhs = b.to_vec();
    Elimination::factor(a.to_vec())?.solve(&mut rhs);
    Ok(rhs)
}

fn mat_mul<T: Real>(a: &[Vec<T>], b: &[Vec<T>]) -> Vec<Vec<T>> {
    let n = a.len();
    let mut out = vec![vec![T::zero(); n]; n];
    for i in 0..n {
        for k in 0..n {
            for j in 0..n {
                out[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    out
}

fn dot<T: Real>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::zero(), |s, (&x, &y)| s + x * y)
}
fn mat_vec<T: Real>(a: &[Vec<T>], v: &[T]) -> Vec<T> {
    a.iter().map(|r| dot(r, v)).collect()
}

// Only the diagonal of AB contributes. Retain the usual row order
// unless the covariance is nearly singular and terms can cancel.
fn trace_product<T: Real>(a: &[Vec<T>], b: &[Vec<T>], compensate: bool) -> T {
    if compensate {
        let unit = ql_ad::ScaledJetCoeff::from_f64(1.);
        let mut terms = Vec::with_capacity(a.len() * a.len());
        for (i, row) in a.iter().enumerate() {
            for (j, &x) in row.iter().enumerate() {
                terms.push((unit, [x, b[j][i]]));
            }
        }
        return T::sum_products(&terms);
    }
    a.iter().enumerate().fold(T::zero(), |s, (i, row)| {
        s + row.iter().zip(b).fold(T::zero(), |v, (&x, y)| v + x * y[i])
    })
}

fn covariance_loadings<T: Real>(matrix: &[Vec<T>], dimension: usize) -> Res<Vec<Vec<f64>>> {
    req_inp(matrix.len() == dimension, "covariance dimension mismatch")?;
    ql_math::covariance_factors(matrix, true)
        .map(|(_, loadings)| loadings)
        .map_err(|error| {
            if matrix.iter().flatten().any(|x| !x.all_lanes_finite()) {
                E::NonFiniteValue("covariance".into())
            } else {
                E::InvalidInput(error.to_string())
            }
        })
}

/// Keep the lower-triangular mapping from the ordered Philox draws. Use the
/// pivoted covariance root if a near-singular pivot fails in this order.
fn copula_loadings<T: Real>(matrix: &[Vec<T>]) -> Res<Vec<Vec<f64>>> {
    let n = matrix.len();
    req_cfg(
        n > 0
            && matrix
                .iter()
                .enumerate()
                .all(|(i, row)| row.len() == n && (row[i].val() - 1.0).abs() <= 1e-8),
        "invalid multi-factor copula",
    )?;
    let consistent = ql_math::consistent_correlation_loadings(n, |i, j| matrix[i][j].val());
    req_inp(consistent, "inconsistent factor correlation")?;
    req_fin(matrix.iter().all(|row| all_fin(row)), "factor correlation")?;
    let tol = 16.0 * f64::EPSILON * n as f64;
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let (a, b) = (matrix[i][j].val(), matrix[j][i].val());
            req_inp((a - b).abs() <= tol, "asymmetric factor correlation")?;
            let s = a.midpoint(b) - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            if i == j && s >= -tol {
                l[i][j] = s.max(0.0).sqrt();
            } else if i != j && l[j][j] > 1e-14 {
                l[i][j] = s / l[j][j];
            } else if i == j || s.abs() > tol {
                return covariance_loadings(matrix, n);
            }
        }
    }
    Ok(l)
}

// ---------------------------------------------------------------------------
// 1. Regression Dynamic Initial Margin (`RegressionDimCalculator`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DimConfidenceMode {
    #[default]
    NormalParametric,
    EmpiricalStandardized,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MvaIntegrationRule {
    #[default]
    RightEndpoint,
    Trapezoidal,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RegressionDimConfig<T: Real = f64> {
    pub confidence: f64,
    pub confidence_mode: DimConfidenceMode,
    pub max_poly_order: usize,
    pub ridge_lambda: f64,
    pub horizon_scale: f64,
    pub variance_smooth_eps: f64,
    pub variance_floor_min: f64,
    pub t0_anchor_im: Option<T>,
    pub explicit_dim_scaling: Option<T>,
    pub dim_quantile_level: f64,
}

impl<T: Real> Default for RegressionDimConfig<T> {
    fn default() -> Self {
        Self {
            confidence: 0.99,
            confidence_mode: DimConfidenceMode::NormalParametric,
            max_poly_order: 2,
            ridge_lambda: 1e-6,
            horizon_scale: 1.0,
            variance_smooth_eps: 1e-12,
            variance_floor_min: 1e-16,
            t0_anchor_im: None,
            explicit_dim_scaling: None,
            dim_quantile_level: 0.95,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct RegressionDimReport<T: Real = f64> {
    pub times: Vec<f64>,
    pub dim_cube: NpvCube<T>,
    pub expected_dim: Vec<T>,
    pub quantile_dim: Vec<T>,
    pub zero_order_dim: Vec<T>,
    pub conditional_mean_drift: Vec<Vec<T>>,
    pub conditional_variance: Vec<Vec<T>>,
    pub anchor_scaling_factor: T,
    pub unscaled_t0_dim: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DimAdjustedExposure<T: Real = f64> {
    pub positive_exposure_cube: NpvCube<T>,
    pub negative_exposure_cube: NpvCube<T>,
    pub expected_positive_exposure: Vec<T>,
    pub expected_negative_exposure: Vec<T>,
}

/// Two-stage polynomial ridge regression Dynamic Initial Margin calculator.
#[derive(Clone, Debug, PartialEq)]
pub struct RegressionDimCalculator<T: Real = f64> {
    config: RegressionDimConfig<T>,
}

fn narrow_spread(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (lo, hi) = values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
        (lo.min(x), hi.max(x))
    });
    let range = hi - lo;
    (range < 1e-8 * lo.abs().max(hi.abs()).max(1.)).then_some(range)
}

fn fit_two_stage<T: Real>(
    y: &[T],
    xk: &[Vec<T>],
    exps: &[Vec<usize>],
    lam: f64,
) -> Res<(Vec<T>, Vec<T>)> {
    let (np, d_dim, m) = (y.len(), xk[0].len(), exps.len());
    let inv_n = T::from_f64(1.0 / np as f64);
    let mut xs = xk.to_vec();
    // Measure narrow columns in units of their actual spread before
    // standardization. A quote-unit change must not remove a factor.
    for d in 0..d_dim {
        if let Some(range) = narrow_spread(xk.iter().map(|row| row[d].val()))
            && range > 0.
        {
            for row in &mut xs {
                row[d] = (row[d] - xk[0][d]) / range;
            }
        }
    }
    let (means, stds, active) =
        crate::cam_amc_cube::standardized_feature_moments(np, d_dim, |p, j| xs[p][j]);
    req_fin(all_fin(&means) && all_fin(&stds), "DIM regressor moments")?;
    for d in 0..d_dim {
        let mu = means[d];
        if active[d] {
            let sc = T::one() / stds[d];
            for row in &mut xs {
                let x = row[d];
                row[d] = if (x.val() - mu.val()).is_finite() {
                    (x - mu) * sc
                } else {
                    x * sc - mu * sc
                };
            }
        } else {
            for row in &mut xs {
                row[d] = T::zero();
            }
        }
    }
    let mon = |xp: &[T], ev: &[usize]| -> T {
        ev.iter()
            .enumerate()
            .fold(T::one(), |a, (d, &e)| (0..e).fold(a, |u, _| u * xp[d]))
    };
    let phi: Vec<Vec<_>> = xs
        .iter()
        .map(|xp| exps.iter().map(|ev| mon(xp, ev)).collect())
        .collect();
    let mut g = vec![vec![T::zero(); m]; m];
    let (mut sums, mut act) = (vec![ExposureSum::new(); m], vec![true; m]);
    for p in 0..np {
        for i in 0..m {
            sums[i].push(phi[p][i] * y[p]);
            (i..m).for_each(|j| g[i][j] += phi[p][i] * phi[p][j]);
        }
    }
    let mut b_mu: Vec<_> = sums
        .into_iter()
        .map(|s| s.per_path(inv_n, T::one()))
        .collect();
    for i in 0..m {
        for j in i..m {
            g[i][j] *= inv_n;
            g[j][i] = g[i][j];
        }
        if i > 0 {
            g[i][i] += T::from_f64(lam);
            if g[i][i].val() <= 1e-24 {
                act[i] = false;
                (0..m).for_each(|j| (g[i][j], g[j][i]) = (T::zero(), T::zero()));
                (g[i][i], b_mu[i]) = (T::one(), T::zero());
            }
        }
    }
    let factor = TapeScope::rollback_on_err(|| Elimination::factor(g.clone())).or_else(|_| {
        (1..m).for_each(|i| g[i][i] += T::from_f64(1e-10));
        Elimination::factor(g)
    })?;
    factor.solve(b_mu.as_chunks_mut::<1>().0);
    let mu_hat: Vec<T> = phi.iter().map(|r| dot(r, &b_mu)).collect();
    let mut b_v = vec![T::zero(); m];
    for p in 0..np {
        let r2 = (y[p] - mu_hat[p]) * (y[p] - mu_hat[p]) * inv_n;
        for i in 0..m {
            if act[i] {
                b_v[i] += phi[p][i] * r2;
            }
        }
    }
    factor.solve(b_v.as_chunks_mut::<1>().0);
    Ok((mu_hat, phi.iter().map(|r| dot(r, &b_v)).collect()))
}

impl<T: Real> RegressionDimCalculator<T> {
    pub fn new(c: RegressionDimConfig<T>) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let p = [c.horizon_scale, c.variance_smooth_eps, c.variance_floor_min];
            let (a, s) = (c.t0_anchor_im, c.explicit_dim_scaling);
            check_dim_opts(c.confidence, c.dim_quantile_level, p, a, s)?;
            let r_ok = c.ridge_lambda.is_finite() && c.ridge_lambda >= 0.0;
            req_cfg(r_ok, "ridge_lambda >= 0")?;
            Ok(Self { config: c })
        })
    }

    pub fn config(&self) -> &RegressionDimConfig<T> {
        &self.config
    }

    pub fn compute(
        &self,
        times: &[f64],
        delta_npv: &[Vec<T>],
        regs: Option<&[Vec<Vec<T>>]>,
    ) -> Res<RegressionDimReport<T>> {
        TapeScope::rollback_on_err(|| {
            check_times(times)?;
            let (c, nt) = (&self.config, times.len());
            let np = delta_npv.first().map_or(0, Vec::len);
            let dv_ok = delta_npv.len() == nt
                && np >= 2
                && delta_npv.iter().all(|r| r.len() == np && all_fin(r));
            req_inp(dv_ok, "invalid delta_npv")?;
            let d = if c.max_poly_order == 0 {
                0
            } else {
                let r = regs.ok_or_else(|| E::InvalidInput("regressors required".into()))?;
                let d0 = r.first().and_then(|v| v.first()).map_or(0, Vec::len);
                let ok = r.len() == nt
                    && d0 > 0
                    && r.iter().all(|t| t.len() == np)
                    && r.iter().flatten().all(|x| x.len() == d0 && all_fin(x));
                req_inp(ok, "invalid regressors")?;
                d0
            };
            let exps = monomial_exps(d, c.max_poly_order)?;
            let ok_p = c.max_poly_order == 0 || c.ridge_lambda > 0.0 || np >= exps.len();
            req_inp(ok_p, "paths < basis size with zero ridge")?;
            let z_n = inv_z(c.confidence)?;
            let hs = T::from_f64(c.horizon_scale);
            let (eps, fl) = (c.variance_smooth_eps, c.variance_floor_min);
            let spv = |v: T| smooth_positive_variance(v, eps, fl);
            let mut raw_dim = vec![vec![T::zero(); np]; nt];
            let (mut raw_exp, mut raw_zero) = (vec![T::zero(); nt], vec![T::zero(); nt]);
            let (mut c_mean, mut c_var) = (Vec::with_capacity(nt), Vec::with_capacity(nt));
            for k in 0..nt {
                // The unpenalized intercept absorbs a common shift. Keep it
                // separate until after fitting both moments and the quantile.
                let raw = &delta_npv[k];
                let centered = narrow_spread(raw.iter().map(|x| x.val()))
                    .map(|_| raw.iter().map(|&x| x - raw[0]).collect::<Vec<_>>());
                let y = centered.as_deref().unwrap_or(raw);
                let my = exposure_mean(y);
                let mut variance = ExposureSum::new();
                for &v in y {
                    let centered = v - my;
                    variance.push(centered * centered);
                }
                let vy = variance.mean();
                let z_std = spv(vy).sqrt();
                let (mut mu, vr) = if c.max_poly_order == 0 {
                    (vec![my; np], vec![vy; np])
                } else {
                    fit_two_stage(y, &regs.expect("checked")[k], &exps, c.ridge_lambda)?
                };
                let vp: Vec<T> = vr.iter().copied().map(spv).collect();
                let sd: Vec<T> = vp.iter().map(|v| v.sqrt()).collect();
                let (zm, z0) = match c.confidence_mode {
                    DimConfidenceMode::NormalParametric => (T::from_f64(z_n), T::from_f64(z_n)),
                    DimConfidenceMode::EmpiricalStandardized => {
                        let rs: Vec<T> = (0..np).map(|p| (y[p] - mu[p]) / sd[p]).collect();
                        let r0: Vec<T> = (0..np).map(|p| (y[p] - my) / z_std).collect();
                        let q = |v: &[T]| {
                            smooth_positive_variance(emp_q_real(v, c.confidence), eps, 0.0)
                        };
                        (q(&rs), q(&r0))
                    }
                };
                raw_zero[k] = z0 * z_std * hs;
                if c.max_poly_order == 0 {
                    raw_dim[k].fill(raw_zero[k]);
                    raw_exp[k] = raw_zero[k];
                } else {
                    raw_dim[k] = sd.iter().map(|&s| zm * s * hs).collect();
                    raw_exp[k] = exposure_mean(&raw_dim[k]);
                }
                if centered.is_some() {
                    mu.iter_mut().for_each(|v| *v += raw[0]);
                }
                c_mean.push(mu);
                c_var.push(vp);
            }
            let opts = (c.t0_anchor_im, c.explicit_dim_scaling, c.dim_quantile_level);
            let (dim_cube, expected_dim, quantile_dim, sc, t0) =
                finalize_dim(times, &raw_dim, &raw_exp, opts)?;
            let zero_order_dim: Vec<_> = raw_zero.into_iter().map(|v| v * sc).collect();
            req_fin(
                all_fin(&zero_order_dim) && c_mean.iter().chain(&c_var).all(|row| all_fin(row)),
                "non-finite DIM regression diagnostic",
            )?;
            Ok(RegressionDimReport {
                times: times.to_vec(),
                dim_cube,
                expected_dim,
                quantile_dim,
                zero_order_dim,
                conditional_mean_drift: c_mean,
                conditional_variance: c_var,
                anchor_scaling_factor: sc,
                unscaled_t0_dim: t0,
            })
        })
    }

    pub fn compute_1d(
        &self,
        times: &[f64],
        dv: &[Vec<T>],
        reg: &[Vec<T>],
    ) -> Res<RegressionDimReport<T>> {
        TapeScope::rollback_on_err(|| {
            let w: Vec<Vec<_>> = reg
                .iter()
                .map(|r| r.iter().map(|&x| vec![x]).collect())
                .collect();
            self.compute(times, dv, Some(&w))
        })
    }

    pub fn compute_from_mpor_cubes(
        &self,
        def_c: &NpvCube<T>,
        co_c: &NpvCube<T>,
        cfs: Option<&NpvCube<T>>,
        ns: usize,
        regs: Option<&[Vec<Vec<T>>]>,
    ) -> Res<RegressionDimReport<T>> {
        TapeScope::rollback_on_err(|| {
            check_cube(def_c, "default_cube")?;
            check_match(co_c, &def_c.times, def_c.n_paths, None, "closeout_cube")?;
            if let Some(cf) = cfs {
                check_match(cf, &def_c.times, def_c.n_paths, None, "mpor_cashflows")?;
            }
            let ok_ns = ns < def_c.n_netting_sets
                && ns < co_c.n_netting_sets
                && cfs.is_none_or(|c| ns < c.n_netting_sets);
            req_inp(ok_ns, "netting_set_idx out of bounds")?;
            let (nt, np) = (def_c.times.len(), def_c.n_paths);
            let mut dv = Vec::with_capacity(nt);
            for k in 0..nt {
                let (v0, v1) = (def_c.time_slice(ns, k), co_c.time_slice(ns, k));
                let cf = cfs.map(|c| c.time_slice(ns, k));
                let row = (0..np)
                    .map(|p| sum_three(v1[p], cf.map_or_else(T::zero, |s| s[p]), -v0[p]))
                    .collect();
                dv.push(row);
            }
            if regs.is_some() || self.config.max_poly_order == 0 {
                self.compute(&def_c.times, &dv, regs)
            } else {
                let slice = |k| def_c.time_slice(ns, k).iter().map(|&v| vec![v]).collect();
                let r: Vec<Vec<_>> = (0..nt).map(slice).collect();
                self.compute(&def_c.times, &dv, Some(&r))
            }
        })
    }
}

/// Applies pathwise DIM exposure reduction: $E^+_{\text{DIM}} = \max(E - \mathrm{DIM}, 0)$.
pub fn apply_dim_exposure_reduction<T: Real>(
    exp_c: &NpvCube<T>,
    ns: usize,
    dim_c: &NpvCube<T>,
    bilateral_im: bool,
) -> Res<DimAdjustedExposure<T>> {
    TapeScope::rollback_on_err(|| {
        check_cube(exp_c, "exposure_cube")?;
        check_match(dim_c, &exp_c.times, exp_c.n_paths, Some(0.0), "dim_cube")?;
        req_inp(ns < exp_c.n_netting_sets, "netting_set_idx out of bounds")?;
        let (nt, np) = (exp_c.times.len(), exp_c.n_paths);
        let mut pos_c = NpvCube::<T>::try_new(1, exp_c.times.clone(), np)?;
        let mut neg_c = NpvCube::<T>::try_new(1, exp_c.times.clone(), np)?;
        let (mut epe, mut ene) = (Vec::with_capacity(nt), Vec::with_capacity(nt));
        for k in 0..nt {
            let (es, ds) = (exp_c.time_slice(ns, k), dim_c.time_slice(0, k));
            let (po, no) = (pos_c.time_slice_mut(0, k), neg_c.time_slice_mut(0, k));
            for p in 0..np {
                po[p] = (es[p] - ds[p]).max_val(T::zero());
                no[p] = (if bilateral_im { -es[p] - ds[p] } else { -es[p] }).max_val(T::zero());
            }
            epe.push(exposure_mean(po));
            ene.push(exposure_mean(no));
        }
        req_fin(all_fin(&epe) && all_fin(&ene), "non-finite DIM exposure")?;
        Ok(DimAdjustedExposure {
            positive_exposure_cube: pos_c,
            negative_exposure_cube: neg_c,
            expected_positive_exposure: epe,
            expected_negative_exposure: ene,
        })
    })
}

/// Computes time-integrated MVA: $\sum_k s_{\text{IM}}(t_k) P(0, t_k^*) S(t_k^*) \overline{\mathrm{DIM}}(t_k) \Delta t_k$.
pub fn compute_mva_from_dim_profile<T: Real>(
    times: &[f64],
    exp_dim: &[T],
    dfs: &[T],
    spreads: &[T],
    surv: Option<&[T]>,
    rule: MvaIntegrationRule,
) -> Res<T> {
    TapeScope::rollback_on_err(|| {
        check_times(times)?;
        let n = times.len();
        let ok = exp_dim.len() == n
            && dfs.len() == n
            && spreads.len() == n
            && surv.is_none_or(|s| s.len() == n);
        req_inp(ok, "MVA profile length mismatch")?;
        let (mut mva, mut previous_survival) = (T::zero(), 1.0);
        let mut previous = ([T::zero(); 4], Some(T::zero()));
        for k in 0..n {
            let (d, df, sp) = (exp_dim[k], dfs[k], spreads[k]);
            let s = surv.map_or_else(T::one, |v| v[k]);
            req_fin(all_fin(&[d, df, sp, s]), "non-finite MVA input")?;
            let ok_v = d.val() >= 0.0
                && df.val() >= 0.0
                && valid_survival_step(times[k], previous_survival, s.val());
            req_inp(ok_v, "invalid MVA input")?;
            previous_survival = s.val();
            let leg = [sp, df, s, d];
            let ordinary = leg
                .iter()
                .all(|v| v.val() == 0.0 || (1e-55..=1e55).contains(&v.val().abs()));
            let ig = ordinary
                .then(|| sp * df * s * d)
                .filter(Real::all_lanes_finite);
            let dt = times[k] - if k == 0 { 0.0 } else { times[k - 1] };
            if dt > 0.0 {
                let average = rule == MvaIntegrationRule::Trapezoidal && k > 0;
                let weighted = if average {
                    previous.1.zip(ig).map(|(a, b)| T::from_f64(0.5) * (a + b))
                } else {
                    ig
                };
                mva += if let Some(value) = weighted {
                    value * T::from_f64(dt)
                } else {
                    // The integrand can exceed the numeric range before the
                    // time weight or another factor restores its scale.
                    let w = ql_ad::ScaledJetCoeff::from_f64(dt);
                    if average {
                        T::sum_products(&[(w * 0.5, previous.0), (w * 0.5, leg)])
                    } else {
                        T::sum_products(&[(w, leg)])
                    }
                };
            }
            previous = (leg, ig);
        }
        req_fin(mva.all_lanes_finite(), "MVA non-finite")?;
        Ok(mva)
    })
}

// ---------------------------------------------------------------------------
// 2. Parametric Delta-Gamma-Normal VaR DIM (`DynamicDeltaVarDimCalculator`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DeltaVarMethod {
    DeltaNormal,
    #[default]
    DeltaGammaNormal,
    DeltaGammaCornishFisherSkew,
    DeltaGammaCornishFisherFull,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DynamicDeltaVarDimConfig<T: Real = f64> {
    pub confidence: f64,
    pub method: DeltaVarMethod,
    pub include_convexity_mean: bool,
    pub horizon_scale: f64,
    pub variance_smooth_eps: f64,
    pub variance_floor_min: f64,
    pub t0_anchor_im: Option<T>,
    pub explicit_dim_scaling: Option<T>,
    pub dim_quantile_level: f64,
}

impl<T: Real> Default for DynamicDeltaVarDimConfig<T> {
    fn default() -> Self {
        Self {
            confidence: 0.99,
            method: DeltaVarMethod::DeltaGammaNormal,
            include_convexity_mean: false,
            horizon_scale: 1.0,
            variance_smooth_eps: 1e-12,
            variance_floor_min: 1e-16,
            t0_anchor_im: None,
            explicit_dim_scaling: None,
            dim_quantile_level: 0.95,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaGammaVarPoint<T: Real = f64> {
    pub mean: T,
    pub variance: T,
    pub skewness: T,
    pub excess_kurtosis: T,
    pub effective_multiplier: T,
    pub var: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeltaVarDimReport<T: Real = f64> {
    pub times: Vec<f64>,
    pub dim_cube: NpvCube<T>,
    pub expected_dim: Vec<T>,
    pub quantile_dim: Vec<T>,
    pub anchor_scaling_factor: T,
    pub unscaled_t0_dim: T,
}

#[allow(clippy::too_many_arguments)]
pub fn delta_gamma_var_point<T: Real>(
    delta: &[T],
    gamma: Option<&[Vec<T>]>,
    cov: &[Vec<T>],
    conf: f64,
    method: DeltaVarMethod,
    inc_mean: bool,
    eps: f64,
    fl: f64,
) -> Res<DeltaGammaVarPoint<T>> {
    TapeScope::rollback_on_err(|| {
        check_conf(conf, 0.5)?;
        req_cfg(
            eps.is_finite() && eps >= 0.0 && fl.is_finite() && fl >= 0.0,
            "variance smoothing and floor must be finite and non-negative",
        )?;
        let factors = covariance_loadings(cov, delta.len())?;
        let z = T::from_f64(inv_z(conf)?);
        eval_dg(delta, gamma, cov, &factors, z, (method, inc_mean, eps, fl))
    })
}

// Replace coordinate i by x_i + w x_j in a bilinear form. Contract the
// diagonal in one sum so the large legs cancel before rounding.
fn shear<T: Real>(m: &mut [Vec<T>], i: usize, j: usize, w: ql_ad::ScaledJetCoeff) {
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    m[i][i] = T::sum_products(&[
        (one, [m[i][i]]),
        (w, [m[i][j]]),
        (w, [m[j][i]]),
        (w * w, [m[j][j]]),
    ]);
    for k in 0..m.len() {
        if k != i {
            m[i][k] = T::sum_products(&[(one, [m[i][k]]), (w, [m[j][k]])]);
            m[k][i] = T::sum_products(&[(one, [m[k][i]]), (w, [m[k][j]])]);
        }
    }
}

// Remove the common shocks before taking powers of ΓΣ. Holding each
// coordinate change fixed and transforming both forms retains live Σ risk.
fn separate_shocks<T: Real>(marginal: &mut [T], gamma: &mut [Vec<T>], cov: &mut [Vec<T>]) {
    let mut left: Vec<_> = (0..marginal.len()).collect();
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    let mut shock = Vec::new();
    let mut terms = Vec::new();
    while left.len() > 1 {
        let mut p = 0;
        for (i, &j) in left.iter().enumerate().skip(1) {
            if cov[j][j].val() > cov[left[p]][left[p]].val() {
                p = i;
            }
        }
        let j = left.remove(p);
        if cov[j][j].val() <= 0. {
            break;
        }
        shock.clear();
        shock.push((j, one));
        for &i in &left {
            let beta = cov[i][j].val() / cov[j][j].val();
            if beta != 0. {
                let b = ql_ad::ScaledJetCoeff::from_f64(beta);
                shear(cov, i, j, -b);
                // Apply the same shear to the already contracted Σδ.
                marginal[i] = T::sum_products(&[(one, [marginal[i]]), (-b, [marginal[j]])]);
                shock.push((i, b));
            }
        }
        if shock.len() == 1 {
            continue;
        }
        // Contract the whole common shock before rounding. Pairwise
        // updates lose a small holding between two offsetting positions.
        terms.clear();
        for &(i, a) in &shock {
            for &(k, b) in &shock {
                terms.push((a * b, [gamma[i][k]]));
            }
        }
        gamma[j][j] = T::sum_products(&terms);
        let mut project = |row: &[T]| {
            terms.clear();
            terms.extend(shock.iter().map(|&(i, a)| (a, [row[i]])));
            T::sum_products(&terms)
        };
        for k in 0..gamma.len() {
            if k != j {
                gamma[k][j] = project(&gamma[k]);
                gamma[j][k] = gamma[k][j];
            }
        }
    }
}

fn cornish_fisher<T: Real>(z: T, skew: T, excess: T, full: bool) -> T {
    let z2 = z * z;
    let adjusted = z + skew * (z2 - T::one()) * (1. / 6.);
    if full {
        adjusted + excess * z * (z2 - 3.) * (1. / 24.)
            - skew * skew * z * (z2 * 2. - 5.) * (1. / 36.)
    } else {
        adjusted
    }
}

fn gamma_var<T: Real>(tail: T, mean: T, method: DeltaVarMethod, include_mean: bool, eps: f64) -> T {
    if !include_mean && method == DeltaVarMethod::DeltaGammaNormal {
        tail
    } else {
        smooth_positive_variance(if include_mean { tail + mean } else { tail }, eps, 0.)
    }
}

// Extract a live unit s with primal 1. Scaling Γ and Σ together scales
// the quadratic P&L by s², even if the whole portfolio is in tiny units.
fn moment_unit<T: Real>(gamma: &[Vec<T>], cov: &[Vec<T>]) -> T {
    let active = |m: &[Vec<T>]| m.iter().flatten().any(Real::has_nonzero_derivative_lanes);
    if T::derivative_order() <= 2 || !active(gamma) || !active(cov) {
        return T::one();
    }
    let x = gamma
        .iter()
        .chain(cov)
        .flatten()
        .copied()
        .max_by(|a, b| a.val().abs().total_cmp(&b.val().abs()))
        .unwrap();
    if x.val().is_normal() && x.has_nonzero_derivative_lanes() {
        x / x.val()
    } else {
        T::one()
    }
}

// Evaluate s² f(1/s) without cancellation of the homogeneous derivatives.
// Each order j of f(p) is a polynomial in p of degree at most j. The
// even and odd parts are polynomials in p² after removing their first
// power. Interpolate the change from p=1 on dyadic nodes. That change
// has zero primal, so only floor(order/2) node pairs are needed.
fn scaled_tail<T: Real>(s: T, f: impl Fn(f64) -> T) -> T {
    let square = s * s;
    let plus = f(1.);
    let minus = f(-1.);
    let odd = (plus - minus) * 0.5;
    let even = (plus - plus.val()) * 0.5 + (minus - minus.val()) * 0.5;
    let mut value = plus + (square - 1.) * plus.val() + (s - 1.) * odd;
    let count = T::derivative_order() / 2;
    if count > 1 {
        let target = T::one() / square;
        for i in 1..count {
            let x = 2f64.powi(i as i32);
            let mut weight = (target - 1.) / (x * x - 1.);
            for j in 1..count {
                if i != j {
                    let y = 4f64.powi(j as i32);
                    weight = weight * (target - y) / (x * x - y);
                }
            }
            let up = f(x);
            let down = f(-x);
            let slope = (up - down) * (0.5 / x);
            let curvature = ((up - up.val()) * 0.5 + (down - down.val()) * 0.5) / (x * x);
            value += weight * (s * (slope - odd) + (curvature - even));
        }
    }
    value
}

fn unsmoothed_point<T: Real>(
    mean: T,
    variance: T,
    skewness: T,
    excess_kurtosis: T,
    effective_multiplier: T,
    tail: T,
    (method, include_mean): (DeltaVarMethod, bool),
) -> Result<DeltaGammaVarPoint<T>, ()> {
    let var = gamma_var(tail, mean, method, include_mean, 0.);
    all_fin(&[
        mean,
        variance,
        skewness,
        excess_kurtosis,
        effective_multiplier,
        var,
    ])
    .then_some(DeltaGammaVarPoint {
        mean,
        variance,
        skewness,
        excess_kurtosis,
        effective_multiplier,
        var,
    })
    .ok_or(())
}

fn normalized_covariance<T: Real>(
    delta: &[T],
    cov: &[Vec<T>],
    factors: &[Vec<f64>],
    s: T,
) -> Result<(T, Vec<T>), ql_math::CovarianceError> {
    let weights = delta.iter().map(|&y| y / s).collect::<Vec<_>>();
    let norm = cov
        .iter()
        .map(|r| r.iter().map(|&v| v / s).collect())
        .collect::<Vec<_>>();
    ql_math::covariance_variance_and_marginals(&norm, factors, &weights)
}

// For a single diagonal gamma, condition on that factor. Its aligned
// linear variance is (Σδ)ᵢ²/Σᵢᵢ. The remaining linear shock is independent.
// This reduces all four moments to covariance contractions.
fn diagonal_point<T: Real>(
    delta: &[T],
    gamma: &[Vec<T>],
    cov: &[Vec<T>],
    factors: &[Vec<f64>],
    z: T,
    method: DeltaVarMethod,
    include_mean: bool,
) -> Result<DeltaGammaVarPoint<T>, ()> {
    let mut live = gamma
        .iter()
        .flatten()
        .copied()
        .enumerate()
        .filter(|(_, g)| g.val() != 0. || g.has_nonzero_derivative_lanes());
    let (index, g) = live.next().ok_or(())?;
    let i = index / delta.len();
    let x = cov[i][i];
    if index % delta.len() != i
        || live.next().is_some()
        || !g.val().is_normal()
        || !x.val().is_normal()
    {
        return Err(());
    }
    let contract = |c: &[Vec<T>], d: &[T]| {
        ql_math::covariance_variance_and_marginals(c, factors, d).map_err(|_| ())
    };
    let (raw, m) = contract(cov, delta)?;
    let trace = g * x;
    let variance = raw + trace * trace * 0.5;
    if !variance.val().is_normal() {
        return Err(());
    }
    // Keep an exactly proportional tangent equal to one, even when the
    // reciprocal rounds. Factor out this scale for a dominant gamma.
    let one = ql_ad::ScaledJetCoeff::from_f64(1.);
    let unit = |v: T| T::sum_products(&[(one / v.val(), [v])]);
    let dominant = raw.val() < 0.5 * variance.val();
    let s = if dominant { unit(x) } else { T::one() };
    let mut basis = if dominant { T::from_f64(x.val()) } else { x };
    if cov[i]
        .iter()
        .enumerate()
        .any(|(j, y)| i != j && y.val().abs() > x.val().sqrt() * cov[j][j].val().sqrt())
    {
        // The PSD projection changes the value, keeping the quoted tangent.
        let mut terms = factors[i]
            .iter()
            .map(|&y| (one, [y, y]))
            .collect::<Vec<_>>();
        terms.push((-one, [x.val(), 1.]));
        basis += T::from_f64(f64::sum_products(&terms)) / s;
    }
    let tr = g * basis;
    let linear = raw / (s * s);
    let v = linear + tr * tr * 0.5;
    let d = linear / v;
    let mi = m[i] / s;
    let aligned = mi * mi / x / v;
    let (sigma, skew, excess) = if d.val() < 0.5 {
        // At the pure quadratic limit a parallel first-order change in
        // linear variance leaves both standardized moments stationary.
        let q = T::one() - d;
        let orthogonal = d - aligned;
        let root = (q * 2.).sqrt();
        let skew = (T::from_f64(8.) - d * d * (d * 2. + 6.)).sqrt() - root * orthogonal * 3.;
        (
            tr.abs() / root,
            skew * tr.val().signum(),
            (T::one() - d * d - q * orthogonal * 2.) * 12.,
        )
    } else {
        let sigma = v.sqrt();
        let r = tr / sigma;
        let q = r * r * 0.5;
        (
            sigma,
            r * (q * 2. + aligned * 3.),
            q * (q + aligned * 2.) * 12.,
        )
    };
    let full = method == DeltaVarMethod::DeltaGammaCornishFisherFull;
    let excess = if full { excess } else { T::zero() };
    let ez = cornish_fisher(z, skew, excess, full);
    let mut tail = ez * sigma * s;
    if T::derivative_order() > 2 && s.has_nonzero_derivative_lanes() && d.val() < 0.5 {
        // Remove the common scale before differentiating the small tail
        // correction. This avoids cancellation in third derivatives of large positions.
        let (l, m) = normalized_covariance(delta, cov, factors, s).map_err(|_| ())?;
        let l = l * s;
        let h = m[i] * m[i] / x.val() * s;
        let u = l / (tr * tr);
        let a = h / (tr * tr);
        let r = (T::one() + u * 2.).sqrt();
        let t = u * 2. / (r + 1.);
        // rem[j] = r⁻ʲ − 1 + j u, where t = r − 1. The four
        // Cornish–Fisher terms use powers 1, −2, −3 and −5.
        let mut rem = [T::zero(); 6];
        let r1 = t * t * (T::one() / r + 0.5);
        for j in 1..=5 {
            rem[j] = rem[j - 1] / r + r1 + u * ((j - 1) as f64) * t / r;
        }
        let z = z.val();
        let z2 = z * z;
        let c1 = g.val().signum() * 2_f64.sqrt() * 2. * (z2 - 1.) / 6.;
        let c2 = if full { z * (z2 - 3.) * 0.5 } else { 0. };
        let c3 = if full {
            -z * (2. * z2 - 5.) * 8. / 36.
        } else {
            0.
        };
        let constant = z + c1 + c2 + c3;
        let linear = l * (z - 2. * c1 - 3. * c2 - 5. * c3) + h * (3. * c1 + 4. * c2 + 6. * c3);
        let rest = -t * t * (z * 0.5)
            + (rem[2] + a * 3. * (rem[2] - u * 2.)) * c1
            + (rem[3] + a * 4. * (rem[3] - u * 3.)) * c2
            + (rem[5] + a * 6. * (rem[5] - u * 5.) + a * a * 9. / r / r / r / r / r) * c3;
        let scaled = s / unit(g) / (x.val() * g.val().abs());
        let value = (trace.abs() * (rest + constant) + linear * scaled) / 2_f64.sqrt();
        tail = (value - value.val()) + tail.val();
    }
    unsmoothed_point(
        tr * s * 0.5,
        variance,
        skew,
        excess,
        ez,
        tail,
        (method, include_mean),
    )
}

// Bormetti et al., arXiv:1002.4817 §2.1. Contract the two-factor
// polynomials before rounding. This retains small holdings and the
// exact zero cross derivative between unrelated covariance entries.
fn pair_point<T: Real>(
    delta: &[T],
    gamma: &[Vec<T>],
    cov: &[Vec<T>],
    anchor: T,
    z: T,
    method: DeltaVarMethod,
    include_mean: bool,
) -> Result<DeltaGammaVarPoint<T>, ()> {
    use ql_ad::ScaledJetCoeff;
    let one = ScaledJetCoeff::from_f64(1.);
    let half = one * 0.5;
    let two = one * 2.;
    // Choose the smaller variance as the reference so the rotation
    // uses |ratio| ≥ 1 and the inverse loading is bounded.
    let i = usize::from(cov[0][0].val() > cov[1][1].val());
    let j = 1 - i;
    let symmetric = |m: &[Vec<T>]| {
        [
            m[i][i],
            T::sum_products(&[(half, [m[i][j]]), (half, [m[j][i]])]),
            m[j][j],
        ]
    };
    let [x, r, y] = symmetric(cov);
    // Linear coefficients [l,m] and symmetric quadratic form [[a,b],[b,c]].
    let [a, b, c] = symmetric(gamma);
    let [l, m] = [delta[i], delta[j]];
    let mean = T::sum_products(&[(half, [a, x]), (half, [c, y]), (one, [b, r])]);
    let variance = T::sum_products(&[
        (half, [a, x, a, x]),
        (half, [c, y, c, y]),
        (one, [a, c, r, r]),
        (one, [b, b, x, y]),
        (one, [b, b, r, r]),
        (two, [b, r, a, x]),
        (two, [b, r, c, y]),
        (one, [l, l, x, T::one()]),
        (one, [m, m, y, T::one()]),
        (two, [l, m, r, T::one()]),
    ]);
    if variance.val() < 0. || !all_fin(&[mean, variance]) {
        return Err(());
    }
    let sigma = variance.sqrt();
    let report = |skew, excess, ez, tail| {
        unsmoothed_point(
            mean,
            variance,
            skew,
            excess,
            ez,
            tail,
            (method, include_mean),
        )
    };
    if sigma.val() == 0. || method == DeltaVarMethod::DeltaGammaNormal {
        return report(T::zero(), T::zero(), z, z * sigma);
    }

    // Work in a power-of-two cash unit before forming fourth moments.
    let cash = if !(1e-40..=1e40).contains(&sigma.val()) {
        ql_ad::scalbn_bits(1., ql_ad::frexp_bits(sigma.val()).1 - 1)
    } else {
        1.
    };
    let scaled = |v: T| if cash == 1. { v } else { v / cash };
    let [a, b, c] = [a, b, c].map(scaled);
    let [l, m] = [l, m].map(scaled);
    let sigma = if cash == 1. {
        sigma
    } else {
        (variance / cash / cash).sqrt()
    };
    let full = method == DeltaVarMethod::DeltaGammaCornishFisherFull;
    let unit = anchor * anchor;

    // Freeze the rotation into sum and difference shocks. Their covariance
    // k may have live derivatives even when its value is zero.
    let ratio = (y.val() / x.val()).sqrt() * r.val().signum();
    // A volatility ratio rounded one ulp away from an exact hedge
    // creates a spurious strong exposure. Use the hedge within roundoff.
    let hedge = if m.val() == 0. {
        ratio
    } else {
        -l.val() / m.val()
    };
    let ratio = if (hedge - ratio).abs() <= 8. * f64::EPSILON * ratio.abs() {
        hedge
    } else {
        ratio
    };
    let rotate = |[a, b, c]: [T; 3], factor: ScaledJetCoeff, q: f64| {
        let w = one * q;
        let v = factor * factor * q;
        let diagonal =
            |sign: f64| T::sum_products(&[(w, [a]), (v, [c]), (factor * (2. * q * sign), [b])]);
        [
            diagonal(1.),
            T::sum_products(&[(w, [a]), (-v, [c])]),
            diagonal(-1.),
        ]
    };
    let shocks = rotate([x, r, y], one / ratio, 0.25);
    let gammas = rotate([a, b, c], one * ratio, 1.);
    let deltas = [ratio, -ratio].map(|z| T::sum_products(&[(one, [l]), (one * z, [m])]));
    let moment = |p: Option<f64>| {
        // At p=1/s each adjusted input is divided by s. In the scaled
        // P&L only the squared linear contribution also needs weight 1/s.
        let s = if p.is_some() { T::one() } else { unit };
        let adjust = |v: T| p.map_or(v, |t| (v - anchor * v.val()) * t + v.val());
        let weight = p.map_or_else(T::one, |t| T::one() - (anchor - 1.) * t);
        let [t, k, mut h] = shocks.map(|v| adjust(v) / x.val());
        if h.val() < 0. {
            h = h - h.val();
        }
        let vol = x.val().sqrt();
        let [l, m] = deltas.map(|v| adjust(v) * vol / s);
        let [a0, b0, c0] = gammas.map(|v| adjust(v) * x.val() / s);
        // Work with tr(ΓΣ) and det(ΓΣ) in the rotated basis.
        let at = a0 * t + b0 * k * 2.;
        let tr = at + c0 * h;
        // Divide out h when the weak shock supplies most of the variance.
        let weak = h.val() > 0.
            && (l.val() * l.val() * t.val() + at.val() * at.val() * 0.5)
                < 0.5 * sigma.val() * sigma.val();
        let (w, hw) = if weak { (h, T::one()) } else { (T::one(), h) };
        let dg = a0 * c0 - b0 * b0;
        let determinant = dg * (t * hw - k * k / w);
        let quadratic = (at * at * 0.5 + dg * k * k) / w
            + (b0 * b0 * t + c0 * (k * b0 * 2. + c0 * h * 0.5)) * hw;
        let linear = ((l * l * t + l * m * k * 2.) / w + m * m * hw) * weight;
        let variance = linear + quadratic;
        let d = linear / variance;
        let q = if quadratic.val() > linear.val() {
            T::one() - d
        } else {
            quadratic / variance
        };
        let det = determinant / variance;

        // Differentiate about the rank-one limit σ = |tr|/√2
        // only when the linear variance is small.
        let sd = if d.val() < 0.1 && tr.val().abs() > sigma.val() {
            let root = tr.abs() * ((linear - determinant) * w / (tr * tr) + 0.5).sqrt();
            (root - root.val()) + sigma.val()
        } else if p.is_some() || anchor.has_nonzero_derivative_lanes() {
            let root = (variance * w).sqrt();
            (root - root.val()) + sigma.val()
        } else {
            sigma
        };
        let trace = tr / sd;
        let mut trace2 = (at * at / w + (at * c0 * 2. + c0 * c0 * h) * hw) / variance;
        if T::derivative_order() >= 2 {
            // If V ≈ L tr, divide tr² by V using the small remainder
            // R = V − L tr. Contract R before any products are rounded.
            let [a, b, c] = [a, b, c].map(adjust);
            let [x, r, y] = [x, r, y].map(adjust);
            let pivot = T::sum_products(&[(half, [a, x]), (-half, [c, y])]) / s;
            if pivot.val().abs() > sd.val()
                && ((trace.val() * pivot.val()).abs() - sd.val()).abs() < 0.5 * sd.val()
            {
                let sign = pivot.val().signum() * tr.val().signum();
                let lead = pivot * sign;
                let (x, y, a, c) = if sign < 0. {
                    (y, x, c, a)
                } else {
                    (x, y, a, c)
                };
                let rem = T::sum_products(&[
                    (one, [c, c, y, y]),
                    (one * 3., [c, b, y, r]),
                    (one, [b, b, r, r]),
                    (one, [a, c, r, r]),
                    (one, [a, b, x, r]),
                    (one, [b, b, x, y]),
                ]) / s
                    / s
                    + linear * w;
                let norm = rem / lead;
                // tr²/V = (tr − R/L)/L + (R/L)²/V.
                let stable = (tr - norm) / lead + norm * norm / (variance * w);
                trace2 = (stable - stable.val()) + trace2.val();
            }
        }
        let [a, b, c] = [a0, b0, c0];
        let x = l * t + m * k;
        let y = l * k;
        let mixed = ((a * x * x + b * x * y * 2. + c * y * y) / w
            + (b * x * 2. + c * (y * 2. + h * m)) * m * hw)
            * weight;
        // Cayley–Hamilton gives the skew and excess kurtosis without
        // subtracting nearly equal powers of the eigenvalues.
        let concentrated = trace2.val() > q.val();
        let cubic = if concentrated && q.val() > 0.5 {
            (q * q * q * 8. + det * det * (det * 2. - q * 6.)).sqrt() * trace.val().signum()
        } else {
            trace * (q * 3. - trace2 * 0.5)
        };
        let skew = cubic + (mixed / variance / sd) * 3.;
        let excess = if !full {
            T::zero()
        } else if d.val() > 0.5 || concentrated {
            let f = (a * x + b * y) / w + b * m * hw;
            let g = b * x + c * y;
            let u = c * m;
            let fourth =
                f * f * t + f * (g / w + u * hw) * k * 2. + (g * g / w + g * u * 2. * hw) * hw;
            let v2 = variance * variance;
            let value =
                q * q * 12. - det * det * 6. + (fourth + u * u * h * hw * hw) / v2 * 12. * weight;
            if T::derivative_order() > 2 && weak && m.val() * m.val() > 0.5 * variance.val() {
                // A weak linear hedge gives V = B + R/h. Evaluate h/V²
                // as (h − (R/V)(1+B/V))/B² before differentiating.
                let gamma_rem = at * at * 0.5 + dg * k * k + (b * b * t + c * (k * b * 2.)) * h;
                let rem = gamma_rem + (l * l * t + l * m * k * 2.) * weight;
                let base = m * m * weight + c * c * h * 0.5;
                let reduced = (h - rem / variance * (T::one() + base / variance)) / base / base;
                // Cancel h in the cross term of (gamma_rem/h + c²h/2)².
                let q0 = gamma_rem / h;
                let q1 = c * c * h * 0.5;
                let stable = (q0 * q0 + gamma_rem * c * c + q1 * q1 + fourth * weight) / v2 * 12.
                    - det * det * 6.
                    + reduced * (u * u) * weight * 12.;
                (stable - stable.val()) + value.val()
            } else {
                value
            }
        } else {
            let cross = (at / w + c * hw) * mixed / (variance * variance);
            (T::one() - d * d) * 6.
                + trace2 * ((T::one() - d * 2.) * 6. - trace2 * 1.5)
                + cross * 12.
        };
        (sd, skew, excess, q)
    };
    let (sd, skew, excess, q) = moment(None);
    let ez = cornish_fisher(z, skew, excess, full);
    let mut tail = ez * (sd * unit);
    if q.val() > 0.5 && anchor.has_nonzero_derivative_lanes() {
        let price = scaled_tail(anchor, |p| {
            let (sd, sk, ku, _) = moment(Some(p));
            sd * cornish_fisher(z, sk, ku, full)
        });
        tail = (price - price.val()) + tail.val();
    }
    report(skew, excess, ez, tail * cash)
}

fn eval_dg<T: Real>(
    delta: &[T],
    gamma: Option<&[Vec<T>]>,
    cov: &[Vec<T>],
    factors: &[Vec<f64>],
    z: T,
    opts: (DeltaVarMethod, bool, f64, f64),
) -> Res<DeltaGammaVarPoint<T>> {
    let ((method, inc_mean, eps, fl), d, f) = (opts, delta.len(), T::from_f64);
    req_inp(d > 0 && all_fin(delta), "invalid delta")?;
    if let Some(g) = gamma {
        let ok = g.len() == d && g.iter().all(|r| r.len() == d && all_fin(r));
        req_inp(ok, "invalid gamma")?;
    }
    // The raw quadratic form can lose half its digits at a near hedge.
    // Re-evaluate those portfolios with the shared covariance contraction.
    let linear = || {
        TapeScope::rollback_on_err(|| {
            let sd = mat_vec(cov, delta);
            let v = dot(delta, &sd);
            let peak = delta
                .iter()
                .enumerate()
                .map(|(i, x)| x.val().abs() * cov[i][i].val().sqrt())
                .fold(0.0, f64::max);
            (v.all_lanes_finite() && v.val() >= f64::EPSILON.sqrt() * (d as f64 * peak).powi(2))
                .then_some((v, sd))
                .ok_or(())
        })
        .or_else(|_| {
            ql_math::covariance_variance_and_marginals(cov, factors, delta)
                .map_err(|e| E::NonFiniteValue(e.to_string()))
        })
    };
    let (mut mean, mut skewness, mut excess_kurtosis, mut ez) =
        (T::zero(), T::zero(), T::zero(), z);
    let mut variance;
    let var = if let Some(gr) = gamma.filter(|_| !matches!(method, DeltaVarMethod::DeltaNormal)) {
        // The smallest remaining standardized variance enters up to four
        // matrix powers. Separate the shocks before losing half the digits.
        let separate = d > 1
            && factors.iter().enumerate().all(|(i, r)| {
                let last = r[d - 1].abs();
                last == 0. || (last / cov[i][i].val().sqrt()).powi(8) <= f64::EPSILON.sqrt()
            });
        if d > 1
            && eps == 0.
            && fl == 0.
            && method != DeltaVarMethod::DeltaGammaNormal
            && let Ok(point) = TapeScope::rollback_on_err(|| {
                diagonal_point(delta, gr, cov, factors, z, method, inc_mean)
            })
        {
            return Ok(point);
        }
        let pair = d == 2 && eps == 0. && fl == 0.;
        let anchor = if d > 1 && eps == 0. && fl == 0. && method != DeltaVarMethod::DeltaGammaNormal
        {
            moment_unit(gr, cov)
        } else {
            T::one()
        };
        if pair
            && separate
            && (cov[1][1].val() / cov[0][0].val()).is_normal()
            && cov[0][1].val().abs().max(cov[1][0].val().abs())
                <= cov[0][0].val().sqrt() * cov[1][1].val().sqrt()
            && let Ok(report) = TapeScope::rollback_on_err(|| {
                pair_point(delta, gr, cov, anchor, z, method, inc_mean)
            })
        {
            return Ok(report);
        }
        let mut gs: Vec<Vec<T>> = (0..d)
            .map(|i| {
                (0..d)
                    .map(|j| {
                        let (x, y) = (gr[i][j], gr[j][i]);
                        if (x.val() + y.val()).is_finite() {
                            f(0.5) * (x + y)
                        } else {
                            x * 0.5 + y * 0.5
                        }
                    })
                    .collect()
            })
            .collect();

        let original_cov = cov;
        let mut shifted;
        let mut sd;
        let cov = if separate {
            shifted = cov.to_vec();
            // Validation accepts roundoff at the PSD boundary. Use the
            // validated loading product for outward noise only, retaining
            // both the raw inward gap and the covariance tangents.
            for (i, row) in shifted.iter_mut().enumerate() {
                let a = cov[i][i].val().sqrt();
                for (j, x) in row.iter_mut().enumerate() {
                    if i != j && x.val().abs() > a * cov[j][j].val().sqrt() {
                        *x = (*x - x.val()) + dot(&factors[i], &factors[j]);
                    }
                }
            }
            mean = f(0.5) * trace_product(&gs, &shifted, true);
            (variance, sd) = ql_math::covariance_variance_and_marginals(cov, factors, delta)
                .map_err(|e| E::NonFiniteValue(e.to_string()))?;
            separate_shocks(&mut sd, &mut gs, &mut shifted);
            &shifted
        } else {
            (variance, sd) = linear()?;
            mean = f(0.5) * trace_product(&gs, cov, false);
            cov
        };
        let mut a = mat_mul(&gs, cov);
        let delta_variance = variance;
        variance += f(0.5) * trace_product(&a, &a, separate);
        req_num(variance.val() >= 0., "negative delta-gamma variance")?;
        let unit = anchor * anchor;
        // Each mixed cumulant has one less power of the joint scale
        // than its pure quadratic term. Keep them separate for higher AD.
        let centered = d > 2 && unit.has_nonzero_derivative_lanes();
        let mut quadratic = T::zero();
        let vp = if unit.has_nonzero_derivative_lanes() {
            for x in a.iter_mut().flatten().chain(&mut sd) {
                *x /= unit;
            }
            let gamma_unit = if centered { anchor } else { unit };
            for x in gs.iter_mut().flatten() {
                *x /= gamma_unit;
            }
            quadratic = f(0.5) * trace_product(&a, &a, separate);
            delta_variance / (unit * unit) + quadratic
        } else {
            smooth_positive_variance(variance, eps, fl)
        };
        let mut adjusted = None;
        let sig = vp.sqrt();
        if !matches!(method, DeltaVarMethod::DeltaGammaNormal) && sig.val() > 0.0 {
            let full = matches!(method, DeltaVarMethod::DeltaGammaCornishFisherFull);
            // Standardized cumulants are dimensionless. When sigma^4 is
            // outside the normal range, divide before taking matrix powers.
            let scale = !(1e-70..=1e70).contains(&sig.val());
            if scale {
                for x in a.iter_mut().flatten().chain(&mut sd) {
                    *x /= sig;
                }
            }
            let a2 = mat_mul(&a, &a);
            let mut g_sd = mat_vec(&gs, &sd);
            if scale {
                for x in &mut g_sd {
                    *x /= sig;
                }
            }
            let g3 = trace_product(&a2, &a, separate);
            let d3 = f(3.) * dot(&sd, &g_sd);
            let k3 = g3 + if centered { d3 / anchor } else { d3 };
            skewness = if scale { k3 } else { k3 / (vp * sig) };
            let (mut g4, mut d4) = (T::zero(), T::zero());
            if full {
                g4 = f(3.) * trace_product(&a2, &a2, separate);
                d4 = f(12.) * dot(&g_sd, &mat_vec(cov, &g_sd));
                if centered {
                    d4 /= anchor;
                }
                let k4 = g4 + if centered { d4 / anchor } else { d4 };
                excess_kurtosis = if scale { k4 } else { k4 / (vp * vp) };
            }
            ez = cornish_fisher(z, skewness, excess_kurtosis, full);
            if centered && !scale {
                let (linear, _) = normalized_covariance(delta, original_cov, factors, anchor)
                    .map_err(|e| E::NonFiniteValue(e.to_string()))?;
                // At p = 1/s this is the quadratic contribution plus
                // the linear contribution divided by s. Keep p = 0 fixed.
                adjusted = Some(scaled_tail(anchor, |p| {
                    let mix = |g: T, d: T| {
                        ((g - g.val()) * anchor + d - anchor * d.val()) * p + g.val() + d.val()
                    };
                    let v = mix(quadratic, linear);
                    let sd = v.sqrt();
                    sd * cornish_fisher(z, mix(g3, d3) / (v * sd), mix(g4, d4) / (v * v), full)
                }));
            }
        }
        let raw = ez * (sig * unit);
        let value = adjusted.map_or(raw, |x| (x - x.val()) + raw.val());
        gamma_var(value, mean, method, inc_mean, eps)
    } else {
        variance = linear()?.0;
        z * smooth_positive_variance(variance, eps, fl).sqrt()
    };
    req_fin(
        all_fin(&[mean, variance, skewness, excess_kurtosis, ez, var]),
        "non-finite delta-gamma moment or VaR",
    )?;
    Ok(DeltaGammaVarPoint {
        mean,
        variance,
        skewness,
        excess_kurtosis,
        effective_multiplier: ez,
        var,
    })
}

/// Pathwise parametric Delta-Gamma-Normal (and Cornish-Fisher) VaR DIM calculator.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicDeltaVarDimCalculator<T: Real = f64> {
    config: DynamicDeltaVarDimConfig<T>,
}

impl<T: Real> DynamicDeltaVarDimCalculator<T> {
    pub fn new(c: DynamicDeltaVarDimConfig<T>) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let p = [c.horizon_scale, c.variance_smooth_eps, c.variance_floor_min];
            let (a, s) = (c.t0_anchor_im, c.explicit_dim_scaling);
            check_dim_opts(c.confidence, c.dim_quantile_level, p, a, s)?;
            Ok(Self { config: c })
        })
    }

    pub fn config(&self) -> &DynamicDeltaVarDimConfig<T> {
        &self.config
    }

    pub fn compute(
        &self,
        times: &[f64],
        deltas: &[Vec<Vec<T>>],
        gammas: Option<&[Vec<Vec<Vec<T>>>]>,
        covs: &[Vec<Vec<T>>],
    ) -> Res<DeltaVarDimReport<T>> {
        TapeScope::rollback_on_err(|| {
            check_times(times)?;
            let (c, nt) = (&self.config, times.len());
            let np = deltas.first().map_or(0, Vec::len);
            let d = deltas.first().and_then(|r| r.first()).map_or(0, Vec::len);
            let ok = deltas.len() == nt && covs.len() == nt && gammas.is_none_or(|g| g.len() == nt);
            req_inp(ok && np > 0 && d > 0, "invalid Delta-VaR shapes")?;
            let (z, hs) = (
                T::from_f64(inv_z(c.confidence)?),
                T::from_f64(c.horizon_scale),
            );
            let (eps, fl) = (c.variance_smooth_eps, c.variance_floor_min);
            let dg = (c.method, c.include_convexity_mean, eps, fl);
            let (mut raw_dim, mut raw_exp) = (vec![vec![T::zero(); np]; nt], vec![T::zero(); nt]);
            for k in 0..nt {
                let factors = covariance_loadings(&covs[k], d)?;
                let ok_p = deltas[k].len() == np && gammas.is_none_or(|g| g[k].len() == np);
                req_inp(ok_p, "path count mismatch")?;
                for p in 0..np {
                    req_inp(deltas[k][p].len() == d, "delta dimension mismatch")?;
                    let gp = gammas.map(|ga| ga[k][p].as_slice());
                    raw_dim[k][p] = eval_dg(&deltas[k][p], gp, &covs[k], &factors, z, dg)?.var * hs;
                }
                raw_exp[k] = exposure_mean(&raw_dim[k]);
            }
            let opts = (c.t0_anchor_im, c.explicit_dim_scaling, c.dim_quantile_level);
            let (dim_cube, expected_dim, quantile_dim, sc, t0) =
                finalize_dim(times, &raw_dim, &raw_exp, opts)?;
            Ok(DeltaVarDimReport {
                times: times.to_vec(),
                dim_cube,
                expected_dim,
                quantile_dim,
                anchor_scaling_factor: sc,
                unscaled_t0_dim: t0,
            })
        })
    }
}

// ---------------------------------------------------------------------------
// 3. Stochastic-Credit WWR XVA (`DynamicCreditXvaCalculator`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum HazardIntensityModel<T: Real = f64> {
    CirPlusPlus {
        initial_y: T,
        kappa: T,
        theta: T,
        sigma: T,
        deterministic_shift: Vec<T>,
    },
    OrnsteinUhlenbeck {
        initial_intensity: T,
        kappa: T,
        theta: T,
        sigma: T,
    },
    Lognormal {
        initial_intensity: T,
        kappa: T,
        log_theta: T,
        sigma: T,
    },
}

impl<T: Real> HazardIntensityModel<T> {
    fn params(&self) -> (T, T, T, T) {
        match *self {
            Self::CirPlusPlus {
                initial_y: y,
                kappa: k,
                theta: th,
                sigma: s,
                ..
            }
            | Self::OrnsteinUhlenbeck {
                initial_intensity: y,
                kappa: k,
                theta: th,
                sigma: s,
            }
            | Self::Lognormal {
                initial_intensity: y,
                kappa: k,
                log_theta: th,
                sigma: s,
            } => (y, k, th, s),
        }
    }

    fn validate_and_init(&self, nt: usize) -> Res<T> {
        let (y, k, th, s) = self.params();
        let base = all_fin(&[y, k, th, s]) && k.val() >= 0.0 && s.val() >= 0.0;
        let (ok, init) = match self {
            Self::CirPlusPlus {
                deterministic_shift: ds,
                ..
            } => {
                let d_ok = (ds.is_empty() || ds.len() == nt) && all_fin(ds);
                (base && y.val() >= 0.0 && th.val() >= 0.0 && d_ok, y)
            }
            Self::OrnsteinUhlenbeck { .. } => (base, y),
            Self::Lognormal { .. } => (base && y.val() > 0.0, y.ln()),
        };
        req_cfg(ok, "invalid hazard parameters")?;
        Ok(init)
    }

    fn lam(&self, st: T, shift: T, eps: f64) -> T {
        match self {
            Self::CirPlusPlus { .. } => smooth_positive_variance(st + shift, eps, 0.0),
            Self::OrnsteinUhlenbeck { .. } => smooth_positive_variance(st, eps, 0.0),
            Self::Lognormal { .. } => st.exp(),
        }
    }

    fn step(&self, st: T, h: f64, zh: T, eps: f64) -> T {
        let ((_, k, th, s), ht) = (self.params(), T::from_f64(h));
        if matches!(self, Self::CirPlusPlus { .. }) {
            let yp = smooth_positive_variance(st, eps, 1e-10);
            st + k * (th - yp) * ht + s * yp.sqrt() * T::from_f64(h.sqrt()) * zh
        } else {
            let vf = crate::cube::hw_variance_factor(k, ht);
            let x = -k * ht;
            let mean = if x.val().abs() < 1e-8 || !(st.val() - th.val()).is_finite() {
                st * x.exp() - th * x.exp_m1()
            } else {
                th + (st - th) * x.exp()
            };
            mean + s * vf.sqrt() * zh
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StochasticHazardSimulation<T: Real = f64> {
    pub hazard_cube: NpvCube<T>,
    pub survival_cube: NpvCube<T>,
    pub average_survival: Vec<T>,
}

fn check_hazard_steps(dates: usize, sub_steps: usize) -> Res<()> {
    // Two Philox counters per substep, including the independent hazard shock.
    let valid = dates
        .checked_mul(sub_steps)
        .and_then(|n| n.checked_sub(1))
        .is_some_and(|last| last <= u32::MAX as usize / 2);
    req_cfg(valid, "invalid hazard substep count")
}

/// Simulates pathwise hazard intensity and survival $S(t_k,\omega)=\exp(-\int_0^{t_k}\lambda_u du)$.
pub fn simulate_correlated_hazard_survival_cube<T: Real>(
    model: &HazardIntensityModel<T>,
    times: &[f64],
    exposure_normals: &[Vec<f64>],
    rho: T,
    sub_steps: usize,
    seed: u64,
) -> Res<StochasticHazardSimulation<T>> {
    TapeScope::rollback_on_err(|| {
        check_times(times)?;
        let (nt, np) = (times.len(), exposure_normals.first().map_or(0, Vec::len));
        let ok_z = exposure_normals.len() == nt
            && np > 0
            && exposure_normals
                .iter()
                .all(|r| r.len() == np && r.iter().all(|z| z.is_finite()));
        req_inp(ok_z, "invalid exposure_normals")?;
        check_hazard_steps(nt, sub_steps)?;
        req_cfg(
            rho.all_lanes_finite() && rho.val().abs() <= 1.0,
            "invalid correlation",
        )?;
        let init_st = model.validate_and_init(nt)?;
        let (rng, f, eps) = (PhiloxRng::new(seed), T::from_f64, 1e-7);
        let omr2 = (T::one() - rho * rho).max_val(T::zero());
        let rho_p = if omr2.val() > 0.0 {
            omr2.sqrt()
        } else {
            T::zero()
        };
        let shifts = match model {
            HazardIntensityModel::CirPlusPlus {
                deterministic_shift,
                ..
            } => deterministic_shift.as_slice(),
            _ => &[],
        };
        let mut hz_c = NpvCube::<T>::try_new(1, times.to_vec(), np)?;
        let mut sv_c = NpvCube::<T>::try_new(1, times.to_vec(), np)?;
        let mut z_sub = crate::cube::path_buffer(1, sub_steps, 1, 0.0_f64)?;
        let inv_m = 1.0 / sub_steps as f64;
        #[allow(clippy::needless_range_loop)]
        for p in 0..np {
            let (mut st, mut cum, mut prev_t) = (init_st, T::zero(), 0.0_f64);
            for (k, &tk) in times.iter().enumerate() {
                let (sp, sc) = shifts.get(k).map_or((T::zero(), T::zero()), |&c| {
                    (shifts[k.saturating_sub(1)], c)
                });
                if tk > prev_t {
                    let h = (tk - prev_t) * inv_m;
                    z_sub.fill(exposure_normals[k][p]);
                    if sub_steps > 1 {
                        let (m, mut sr) = (sub_steps as f64, 0.0);
                        for (s, sl) in z_sub.iter_mut().enumerate() {
                            let c0 = (k * sub_steps + s) as u32 * 2;
                            *sl = rng.normal4(p as u64, c0)[0];
                            sr += *sl;
                        }
                        let adj = exposure_normals[k][p] / m.sqrt() - sr / m;
                        z_sub.iter_mut().for_each(|v| *v += adj);
                    }
                    for (s, &ze) in z_sub.iter().enumerate() {
                        let idx = (k * sub_steps + s) as u32 * 2 + 1;
                        let zh = rho * f(ze) + rho_p * f(rng.normal4(p as u64, idx)[1]);
                        let (f0, f1) = (s as f64 * inv_m, (s + 1) as f64 * inv_m);
                        let l0 = model.lam(st, sp * f(1.0 - f0) + sc * f(f0), eps);
                        st = model.step(st, h, zh, eps);
                        let l1 = model.lam(st, sp * f(1.0 - f1) + sc * f(f1), eps);
                        cum += f(0.5 * h) * (l0 + l1);
                    }
                }
                prev_t = tk;
                let sk = (-cum).exp();
                hz_c.set(0, k, p, model.lam(st, sc, eps));
                sv_c.set(0, k, p, sk);
            }
        }
        let avg_s: Vec<_> = (0..nt)
            .map(|k| exposure_mean(sv_c.time_slice(0, k)))
            .collect();
        let fin = all_fin(&hz_c.data) && all_fin(&sv_c.data) && all_fin(&avg_s);
        req_fin(fin, "hazard simulation non-finite")?;
        Ok(StochasticHazardSimulation {
            hazard_cube: hz_c,
            survival_cube: sv_c,
            average_survival: avg_s,
        })
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct JointExposureCreditSimulation<T: Real = f64> {
    pub exposure_cube: NpvCube<T>,
    pub exposure_normals: Vec<Vec<f64>>,
    pub cpty_hazard: StochasticHazardSimulation<T>,
    pub own_hazard: Option<StochasticHazardSimulation<T>>,
}

/// Gaussian exposure driven by the same standardized step shocks as credit.
/// A bridge maturity pins the terminal mark to zero with the Brownian bridge
/// conditional law (Vrins, 2016, eq. 3.6 with zero deterministic drift).
#[allow(clippy::too_many_arguments)]
pub fn simulate_joint_gaussian_exposure_and_credit<T: Real>(
    times: &[f64],
    initial_mtm: T,
    exposure_vol: T,
    bridge_maturity: Option<f64>,
    cpty_model: &HazardIntensityModel<T>,
    rho_cpty: T,
    own_model: Option<(&HazardIntensityModel<T>, T)>,
    n_paths: usize,
    sub_steps: usize,
    seed: u64,
) -> Res<JointExposureCreditSimulation<T>> {
    TapeScope::rollback_on_err(|| {
        check_times(times)?;
        let bm = bridge_maturity;
        let last_t = *times.last().unwrap_or(&0.0);
        let ok = n_paths > 0
            && all_fin(&[initial_mtm, exposure_vol])
            && exposure_vol.val() >= 0.0
            && bm.is_none_or(|tm| tm.is_finite() && tm > last_t);
        req_cfg(ok, "invalid joint simulation parameters")?;
        check_hazard_steps(times.len(), sub_steps)?;
        let rng = PhiloxRng::new(seed);
        let mut exp_c = NpvCube::<T>::try_new(1, times.to_vec(), n_paths)?;
        let mut normals = vec![vec![0.0_f64; n_paths]; times.len()];
        let mut previous = 0.;
        let steps: Vec<_> = times
            .iter()
            .map(|&time| {
                let weight = bm.map_or(1., |end| (end - time) / (end - previous));
                let std = ((time - previous) * weight).sqrt();
                previous = time;
                (weight, std, bm.map_or(1., |end| (end - time) / end))
            })
            .collect();
        #[allow(clippy::needless_range_loop)]
        for p in 0..n_paths {
            let mut w = 0.;
            for (k, &(weight, std, mean_weight)) in steps.iter().enumerate() {
                let z = rng.normal4(p as u64, k as u32)[0];
                normals[k][p] = z;
                w = weight * w + std * z;
                let mark = initial_mtm * mean_weight + exposure_vol * w;
                req_fin(mark.all_lanes_finite(), "non-finite joint exposure")?;
                exp_c.set(0, k, p, mark);
            }
        }
        let s1 = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let s2 = seed.wrapping_add(0xBF58_476D_1CE4_E5B9);
        let sim =
            |m, r, s| simulate_correlated_hazard_survival_cube(m, times, &normals, r, sub_steps, s);
        let cpty_hazard = sim(cpty_model, rho_cpty, s1)?;
        let own_hazard = own_model.map(|(m, r)| sim(m, r, s2)).transpose()?;
        Ok(JointExposureCreditSimulation {
            exposure_cube: exp_c,
            exposure_normals: normals,
            cpty_hazard,
            own_hazard,
        })
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCreditXvaConfig<T: Real = f64> {
    pub cpty_lgd: T,
    pub own_lgd: T,
    pub funding_borrow_spread: T,
    pub funding_lend_spread: T,
    pub im_funding_spread: T,
    pub bilateral: bool,
    pub apply_dim_to_exposure: bool,
    pub bilateral_im_reduction: bool,
}

impl<T: Real> Default for DynamicCreditXvaConfig<T> {
    fn default() -> Self {
        Self {
            cpty_lgd: T::from_f64(0.6),
            own_lgd: T::from_f64(0.6),
            funding_borrow_spread: T::zero(),
            funding_lend_spread: T::zero(),
            im_funding_spread: T::zero(),
            bilateral: true,
            apply_dim_to_exposure: false,
            bilateral_im_reduction: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DynamicCreditXvaInput<'a, T: Real = f64> {
    pub exposure_cube: &'a NpvCube<T>,
    /// Selects the exposure set. Auxiliary survival, discount and margin
    /// cubes use their first set, even when the exposure index is nonzero.
    pub netting_set_idx: usize,
    pub discount_factors: &'a [T],
    pub stochastic_discount_cube: Option<&'a NpvCube<T>>,
    pub cpty_survival_cube: &'a NpvCube<T>,
    pub own_survival_cube: Option<&'a NpvCube<T>>,
    pub dim_cube: Option<&'a NpvCube<T>>,
    pub funding_borrow_spreads: Option<&'a [T]>,
    pub funding_lend_spreads: Option<&'a [T]>,
    pub im_funding_spreads: Option<&'a [T]>,
}

impl<T: Real> DynamicCreditXvaInput<'_, T> {
    fn check_exposure_and_discount(&self) -> Res<()> {
        check_cube(self.exposure_cube, "exposure_cube")?;
        req_inp(
            self.netting_set_idx < self.exposure_cube.n_netting_sets,
            "bad netting_set_idx",
        )?;
        let ts = &self.exposure_cube.times;
        if let Some(df) = self.stochastic_discount_cube {
            check_match(
                df,
                ts,
                self.exposure_cube.n_paths,
                Some(0.0),
                "stochastic_discount_cube",
            )
        } else {
            let df = self.discount_factors;
            req_inp(
                df.len() == ts.len() && df.iter().all(|x| x.all_lanes_finite() && x.val() >= 0.0),
                "invalid discount_factors",
            )
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCreditXvaReport<T: Real = f64> {
    pub cva: T,
    pub dva: T,
    pub fca: T,
    pub fba: T,
    pub mva: T,
    pub total_xva: T,
    pub unilateral_cva: T,
    pub bilateral_cva: T,
    pub unilateral_dva: T,
    pub bilateral_dva: T,
    pub independent_cva: T,
    pub cva_wwr_uplift: T,
    pub expected_positive_exposure: Vec<T>,
    pub expected_negative_exposure: Vec<T>,
    pub average_cpty_survival: Vec<T>,
    pub average_own_survival: Vec<T>,
}

/// Stochastic-credit XVA aggregator capturing joint exposure-credit wrong-way risk.
#[derive(Clone, Debug, PartialEq)]
pub struct DynamicCreditXvaCalculator<T: Real = f64> {
    config: DynamicCreditXvaConfig<T>,
}

fn check_surv<T: Real>(c: &NpvCube<T>, ts: &[f64], np: usize, lbl: &str) -> Res<()> {
    check_match(c, ts, np, Some(0.0), lbl)?;
    for (k, &t) in ts.iter().enumerate() {
        let prev = k.checked_sub(1).map(|j| c.time_slice(0, j));
        if c.time_slice(0, k)
            .iter()
            .enumerate()
            .any(|(p, s)| !valid_survival_step(t, prev.map_or(1.0, |row| row[p].val()), s.val()))
        {
            return Err(E::InvalidInput(format!("{lbl} invalid survival")));
        }
    }
    Ok(())
}

impl<T: Real> DynamicCreditXvaCalculator<T> {
    pub fn new(c: DynamicCreditXvaConfig<T>) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let a = [c.cpty_lgd, c.own_lgd];
            let b = [
                c.funding_borrow_spread,
                c.funding_lend_spread,
                c.im_funding_spread,
            ];
            req_fin(
                all_fin(&a) && all_fin(&b),
                "DynamicCreditXvaConfig non-finite",
            )?;
            let ok_l =
                (0.0..=1.0).contains(&c.cpty_lgd.val()) && (0.0..=1.0).contains(&c.own_lgd.val());
            req_cfg(ok_l, "LGD must lie in [0, 1]")?;
            Ok(Self { config: c })
        })
    }

    pub fn config(&self) -> &DynamicCreditXvaConfig<T> {
        &self.config
    }

    pub fn calculate(&self, inp: &DynamicCreditXvaInput<'_, T>) -> Res<DynamicCreditXvaReport<T>> {
        TapeScope::rollback_on_err(|| {
            inp.check_exposure_and_discount()?;
            let (c, ts) = (&self.config, &inp.exposure_cube.times);
            let (nt, np) = (ts.len(), inp.exposure_cube.n_paths);
            check_surv(inp.cpty_survival_cube, ts, np, "cpty_survival_cube")?;
            if let Some(own) = inp.own_survival_cube {
                check_surv(own, ts, np, "own_survival_cube")?;
            }
            if let Some(dim) = inp.dim_cube {
                check_match(dim, ts, np, Some(0.0), "dim_cube")?;
            }
            let sps = [
                inp.funding_borrow_spreads,
                inp.funding_lend_spreads,
                inp.im_funding_spreads,
            ];
            let sp_ok = sps
                .into_iter()
                .flatten()
                .all(|s| s.len() == nt && all_fin(s));
            req_inp(sp_ok, "invalid spread slice")?;

            let mut acc = [T::zero(); 9];
            let (mut epe, mut ene) = (Vec::with_capacity(nt), Vec::with_capacity(nt));
            let (mut avg_sc, mut avg_sb) = (Vec::with_capacity(nt), Vec::with_capacity(nt));
            let mut prev_sb = T::one();
            let sp = |opt: Option<&[T]>, flat: T, k: usize| opt.map_or(flat, |v| v[k]);
            let pos = |x: T| x.max_val(T::zero());
            let at = |sl: Option<&[T]>, p: usize, d: T| sl.map_or(d, |v| v[p]);
            fn sl_at<U: Real>(o: Option<&NpvCube<U>>, k: usize) -> Option<&[U]> {
                o.map(|x| x.time_slice(0, k))
            }
            let (z0, o1) = (T::zero(), T::one());

            for k in 0..nt {
                let dt = T::from_f64((ts[k] - if k == 0 { 0.0 } else { ts[k - 1] }).max(0.0));
                let es = inp.exposure_cube.time_slice(inp.netting_set_idx, k);
                let sc_c = inp.cpty_survival_cube.time_slice(0, k);
                let sc_p = (k > 0).then(|| inp.cpty_survival_cube.time_slice(0, k - 1));
                let sb_c = sl_at(inp.own_survival_cube, k);
                let sb_p = (k > 0)
                    .then(|| sl_at(inp.own_survival_cube, k - 1))
                    .flatten();
                let dim_sl = sl_at(inp.dim_cube, k);
                let df_sl = sl_at(inp.stochastic_discount_cube, k);
                let det_df = df_sl.map_or_else(|| inp.discount_factors[k], |_| o1);
                let has_d = dim_sl.is_some();
                let use_dp = c.apply_dim_to_exposure && has_d;
                let use_dn = use_dp && c.bilateral_im_reduction;

                let (cl, ol) = (c.cpty_lgd, c.own_lgd);
                let borrow = sp(inp.funding_borrow_spreads, c.funding_borrow_spread, k);
                let lend = sp(inp.funding_lend_spreads, c.funding_lend_spread, k);
                let margin = sp(inp.im_funding_spreads, c.im_funding_spread, k);
                // A discounted mark can overflow or a joint weight underflow
                // while the whole charge is representable. Work per path then,
                // since common rescaling can erase the path that defaults.
                let loses_scale = |a: f64, b: f64| !(a * b).is_normal() && a != 0. && b != 0.;
                let wide = loses_scale(cl.val(), prev_sb.val())
                    || [borrow, lend, margin]
                        .iter()
                        .any(|s| loses_scale(s.val(), dt.val()))
                    || es.iter().enumerate().any(|(p, mark)| {
                        let df = at(df_sl, p, det_df).val();
                        let sc = sc_c[p].val();
                        let sb = if c.bilateral {
                            at(sb_c, p, o1).val()
                        } else {
                            1.
                        };
                        loses_scale(df, mark.val())
                            || loses_scale(sc, sb)
                            || dim_sl.is_some_and(|dim| {
                                loses_scale(df, dim[p].val()) || loses_scale(df, sc * sb)
                            })
                    });
                let weighted = wide.then(|| {
                    let mut pd = ExposureSum::new();
                    for (p, &s) in sc_c.iter().enumerate() {
                        pd.push(pos(at(sc_p, p, o1) - s));
                    }
                    (ql_ad::ScaledJetCoeff::from_f64(1.) / np as f64, pd.mean())
                });
                let mut profiles = [ExposureSum::new(); 4];
                let mut sums = [ExposureSum::new(); 9];
                let mut costs = [z0; 9];
                for p in 0..np {
                    let (df, dp) = (at(df_sl, p, det_df), at(dim_sl, p, z0));
                    let ep = pos(if use_dp { es[p] - dp } else { es[p] });
                    let en = pos(if use_dn { -es[p] - dp } else { -es[p] });
                    let (sc0, sc1) = (at(sc_p, p, o1), sc_c[p]);
                    let (sb0, sb1) = (at(sb_p, p, o1), at(sb_c, p, o1));
                    let (dqc, dqb) = (pos(sc0 - sc1), pos(sb0 - sb1));
                    for (sum, v) in profiles.iter_mut().zip([ep, en, sc1, sb1]) {
                        sum.push(v);
                    }
                    if let Some((w, pd)) = weighted {
                        let own = if c.bilateral { sb1 } else { o1 };
                        let path = [
                            T::sum_products(&[(w, [cl, df, ep, dqc])]),
                            T::sum_products(&[(w, [cl, df, ep, sb0, dqc])]),
                            T::sum_products(&[(w, [ol, df, en, dqb])]),
                            T::sum_products(&[(w, [ol, df, en, sc0, dqb])]),
                            T::sum_products(&[(w, [cl, df, ep, pd])]),
                            T::sum_products(&[(w, [cl, prev_sb, df, ep, pd])]),
                            T::sum_products(&[(w, [borrow, dt, df, ep, sc1, own])]),
                            T::sum_products(&[(w, [lend, dt, df, en, sc1, own])]),
                            T::sum_products(&[(w, [margin, dt, df, dp, sc1, own])]),
                        ];
                        for (sum, value) in costs.iter_mut().zip(path) {
                            *sum += value;
                        }
                    } else {
                        let (dep, den) = (df * ep, df * en);
                        let js = if c.bilateral { sc1 * sb1 } else { sc1 };
                        let mp = if has_d { df * js * dp } else { z0 };
                        let path = [
                            dep,
                            dep * dqc,
                            dep * sb0 * dqc,
                            den * dqb,
                            den * sc0 * dqb,
                            dep * js,
                            den * js,
                            mp,
                            dqc,
                        ];
                        for (sum, value) in sums.iter_mut().zip(path) {
                            sum.push(value);
                        }
                    }
                }
                let profile = profiles.map(ExposureSum::mean);
                req_fin(all_fin(&profile), "non-finite dynamic credit path average")?;
                let [ep, en, sc, sb] = profile;
                if !wide {
                    // Differencing averaged survival can erase small default masses.
                    let averages = sums.map(ExposureSum::mean);
                    req_fin(all_fin(&averages), "non-finite dynamic credit path average")?;
                    let [dep, uc, bc, ud, bd, fca, fba, mva, pd] = averages;
                    costs = [
                        cl * uc,
                        cl * bc,
                        ol * ud,
                        ol * bd,
                        cl * dep * pd,
                        cl * prev_sb * dep * pd,
                        z0,
                        z0,
                        z0,
                    ];
                    if dt.val() > 0. {
                        costs[6] = borrow * dt * fca;
                        costs[7] = lend * dt * fba;
                        if has_d {
                            costs[8] = margin * dt * mva;
                        }
                    }
                }
                for (sum, cost) in acc.iter_mut().zip(costs) {
                    *sum += cost;
                }
                epe.push(ep);
                ene.push(en);
                avg_sc.push(sc);
                avg_sb.push(sb);
                prev_sb = sb;
            }
            let o = usize::from(c.bilateral);
            let (cva, ind_cva, dva) = (
                acc[o],
                acc[4 + o],
                if c.bilateral { acc[3] } else { T::zero() },
            );
            let total_xva = cva - dva + acc[6] - acc[7] + acc[8];
            let fin = all_fin(&acc) && total_xva.all_lanes_finite();
            req_fin(fin, "DynamicCreditXvaCalculator non-finite")?;
            Ok(DynamicCreditXvaReport {
                cva,
                dva,
                fca: acc[6],
                fba: acc[7],
                mva: acc[8],
                total_xva,
                unilateral_cva: acc[0],
                bilateral_cva: acc[1],
                unilateral_dva: acc[2],
                bilateral_dva: acc[3],
                independent_cva: ind_cva,
                cva_wwr_uplift: cva - ind_cva,
                expected_positive_exposure: epe,
                expected_negative_exposure: ene,
                average_cpty_survival: avg_sc,
                average_own_survival: avg_sb,
            })
        })
    }
}

/// Unilateral CVA under all couplings of whole exposure paths and default buckets.
#[derive(Clone, Debug, PartialEq)]
pub struct CvaDependenceBounds {
    /// Extremal CVAs and joint probabilities indexed by `[path][bucket]`.
    pub bounds: ql_ad::TransportBounds,
    /// CVA when default time is independent of the discounted exposure path.
    pub independent_cva: f64,
    /// CVA under the supplied path-conditional counterparty survival curves.
    pub observed_cva: f64,
    /// Unconditional probabilities of default by interval, then survival to the end.
    pub default_time_mass: Vec<f64>,
}

/// Tempered dependence between full exposure paths and default intervals.
#[derive(Clone, Debug, PartialEq)]
pub struct TemperedCvaReport {
    /// Expected discounted loss under the fitted law, before any entropy penalty.
    pub cva: f64,
    pub independent_cva: f64,
    /// Relative entropy of the coupling against the product law, in nats.
    pub kl_to_independence: f64,
    /// Joint probabilities by path and interval, with survival in the final column.
    pub coupling: Vec<Vec<f64>>,
    pub max_relative_marginal_error: f64,
    pub iterations: usize,
}

/// Brackets for both unilateral CVA extrema on the original path grid.
/// To numerical tolerance, the minimum is in `[lower_outer, lower_inner]`
/// and the maximum is in `[upper_inner, upper_outer]`.
#[derive(Clone, Debug, PartialEq)]
pub struct CvaDependenceEnclosure {
    pub lower_outer: f64,
    pub lower_inner: f64,
    pub upper_inner: f64,
    pub upper_outer: f64,
    pub independent_cva: f64,
    pub observed_cva: f64,
    /// Absolute comparison tolerance in CVA units, separate from the bracket widths.
    pub numerical_tolerance: f64,
}

struct CvaLossGrid {
    loss: Vec<Vec<f64>>,
    default_time_mass: Vec<f64>,
    independent_cva: f64,
    observed_cva: f64,
    scale: f64,
}

impl CvaLossGrid {
    fn midrange(values: impl Iterator<Item = f64> + Clone) -> f64 {
        let lo = values.clone().fold(f64::INFINITY, f64::min);
        lo.midpoint(values.fold(f64::NEG_INFINITY, f64::max))
    }

    fn log_normalizer(values: impl Iterator<Item = f64> + Clone, mass: f64) -> (f64, f64) {
        let peak = values.clone().fold(f64::NEG_INFINITY, f64::max);
        let sum = Self::sum(values.map(|v| (v - peak).exp()));
        (peak, mass.ln() - sum.ln())
    }

    fn fit_tilt(
        &self,
        active: &[usize],
        theta: f64,
        max_iterations: usize,
    ) -> Res<(Vec<Vec<f64>>, usize)> {
        let q = &self.default_time_mass;
        let p = 1. / self.loss.len() as f64;
        let mut coupling = vec![vec![0.; q.len()]; self.loss.len()];
        let mut independent = true;
        // Row and column shifts leave the optimizer unchanged. Center columns
        // first so a large constant loss at one date cannot mask another date.
        for &j in active {
            let values = self.loss.iter().map(|row| row[j]);
            let mid = Self::midrange(values.clone());
            for (row, value) in coupling.iter_mut().zip(values) {
                row[j] = value - mid;
            }
        }
        for row in &mut coupling {
            let mid = Self::midrange(active.iter().map(|&j| row[j]));
            for &j in active {
                let tilt = theta * (row[j] - mid);
                // Positive f64 probabilities have a finite log range.
                req_num(
                    tilt.abs() <= -f64::from_bits(1).ln(),
                    "unrepresentable loss tilt",
                )?;
                independent &= tilt == 0.;
                row[j] = tilt;
            }
        }
        if independent {
            for row in &mut coupling {
                for &j in active {
                    row[j] = p * q[j];
                }
            }
            return Ok((coupling, 0));
        }

        for iteration in 1..=max_iterations {
            for &j in active {
                let (peak, shift) = Self::log_normalizer(coupling.iter().map(|r| r[j]), q[j]);
                for row in &mut coupling {
                    row[j] = (row[j] - peak) + shift;
                }
            }
            for row in &mut coupling {
                let (peak, shift) = Self::log_normalizer(active.iter().map(|&j| row[j]), p);
                for &j in active {
                    row[j] = (row[j] - peak) + shift;
                }
            }
            if active.iter().all(|&j| {
                let mass = Self::sum(coupling.iter().map(|r| r[j].exp()));
                (mass / q[j] - 1.).abs() <= 1e-12
            }) {
                for row in &mut coupling {
                    for &j in active {
                        row[j] = row[j].exp();
                    }
                }
                return Ok((coupling, iteration));
            }
        }
        Err(E::NumericalFailure(
            "CVA proportional fitting did not converge".into(),
        ))
    }

    // Compensate path sums so repeated probabilities preserve unit total mass.
    fn add(sum: &mut f64, correction: &mut f64, value: f64) {
        let term = value - *correction;
        let next = *sum + term;
        *correction = (next - *sum) - term;
        *sum = next;
    }

    fn sum(values: impl Iterator<Item = f64>) -> f64 {
        let (mut sum, mut correction) = (0., 0.);
        for value in values {
            Self::add(&mut sum, &mut correction, value);
        }
        sum
    }

    fn solve(&self, weights: &[f64], costs: &[Vec<f64>]) -> Res<ql_ad::TransportBounds> {
        ql_ad::try_transport_bounds(weights, &self.default_time_mass, costs, None)
            .map_err(|e| E::NumericalFailure(e.to_string()))
    }

    // Reprice a dual potential on every original path. Center it on the most
    // probable bucket to reduce cancellation for rare defaults.
    fn outer(&self, potential: &[f64], sign: f64) -> Res<f64> {
        if self.scale == 0.0 {
            return Ok(0.0);
        }
        let q = &self.default_time_mass;
        let anchor = (0..q.len()).max_by(|&i, &j| q[i].total_cmp(&q[j])).unwrap();
        let center = potential[anchor] / self.scale;
        let active: Vec<_> = (0..q.len())
            .filter(|&j| q[j] > 0.0)
            .map(|j| (j, potential[j] / self.scale - center))
            .collect();
        let dual = Self::sum(active.iter().map(|&(j, v)| q[j] * v));
        let response = Self::sum(self.loss.iter().map(|row| {
            active
                .iter()
                .map(|&(j, v)| sign * (row[j] / self.scale - v))
                .fold(f64::NEG_INFINITY, f64::max)
        })) / self.loss.len() as f64;
        let value = dual + sign * response;
        req_num(value.is_finite(), "non-finite CVA dual")?;
        Ok(value.clamp(0.0, 1.0) * self.scale)
    }
}

// Median splits along the bucket with the widest spread in discounted loss.
// Return whether every leaf consists entirely of identical loss paths.
fn group_losses(
    rows: &mut [Vec<f64>],
    groups: usize,
    means: &mut Vec<Vec<f64>>,
    counts: &mut Vec<f64>,
) -> bool {
    if groups > 1 {
        let mut widest = 0.0;
        let mut bucket = 0;
        for j in 0..rows[0].len() {
            let (mut lo, mut hi) = (f64::MAX, 0.0_f64);
            for row in rows.iter() {
                lo = lo.min(row[j]);
                hi = hi.max(row[j]);
            }
            if hi - lo > widest {
                widest = hi - lo;
                bucket = j;
            }
        }
        if widest > 0.0 {
            let mid = rows.len() / 2;
            rows.select_nth_unstable_by(mid, |a, b| a[bucket].total_cmp(&b[bucket]));
            let left = group_losses(&mut rows[..mid], groups / 2, means, counts);
            let right = group_losses(&mut rows[mid..], groups - groups / 2, means, counts);
            return left && right;
        }
    }
    let mut exact = true;
    let mut mean = rows[0].clone();
    for (i, row) in rows.iter().enumerate().skip(1) {
        for (m, x) in mean.iter_mut().zip(row) {
            exact &= *m == *x;
            *m += (x - *m) / (i + 1) as f64;
        }
    }
    means.push(mean);
    counts.push(rows.len() as f64);
    exact
}

impl DynamicCreditXvaCalculator<f64> {
    /// Maximize `theta * CVA - KL(coupling || independence)` with the marginals
    /// and loss convention of [Self::unilateral_cva_bounds] (Glasserman & Yang,
    /// §3). Theta has inverse loss units. Positive values stress wrong-way risk,
    /// negative values stress right-way risk and zero gives exact independence.
    /// Log-domain proportional fitting requires both relative marginal errors
    /// below 1e-12 and representable positive probabilities on the active grid.
    pub fn tempered_unilateral_cva(
        &self,
        inp: &DynamicCreditXvaInput<'_>,
        theta: f64,
        max_iterations: usize,
    ) -> Res<TemperedCvaReport> {
        req_inp(
            theta.is_finite() && max_iterations > 0,
            "invalid tilt or iteration limit",
        )?;
        let grid = self.cva_loss_grid(inp)?;
        let q = &grid.default_time_mass;
        let p = 1. / grid.loss.len() as f64;
        let active: Vec<_> = (0..q.len()).filter(|&j| q[j] > 0.).collect();
        let (coupling, iterations) = grid.fit_tilt(&active, theta, max_iterations)?;
        let mut error = 0.0_f64;
        let (mut cva, mut kl, mut cva_err, mut kl_err) = (0., 0., 0., 0.);
        for (row, loss) in coupling.iter().zip(&grid.loss) {
            error = error.max((CvaLossGrid::sum(row.iter().copied()) / p - 1.).abs());
            for &j in &active {
                let (w, base) = (row[j], p * q[j]);
                req_num(w > 0. && base > 0., "unrepresentable CVA probability")?;
                CvaLossGrid::add(&mut cva, &mut cva_err, w * loss[j]);
                // Sum w ln(w/base) - w + base to avoid cancellation near independence.
                let ratio = w / base;
                let divergence = ratio.mul_add(ratio.ln(), 1. - ratio).max(0.);
                CvaLossGrid::add(&mut kl, &mut kl_err, base * divergence);
            }
        }
        for &j in &active {
            error = error.max((CvaLossGrid::sum(coupling.iter().map(|r| r[j])) / q[j] - 1.).abs());
        }
        req_num(
            error <= 1e-12 && cva.is_finite() && kl.is_finite(),
            "invalid tempered CVA",
        )?;
        Ok(TemperedCvaReport {
            cva: if iterations == 0 {
                grid.independent_cva
            } else {
                cva
            },
            independent_cva: grid.independent_cva,
            kl_to_independence: kl,
            coupling,
            max_relative_marginal_error: error,
            iterations,
        })
    }

    /// Sharp finite-grid dependence stresses to LP tolerance. Each path has mass 1/N and incurs
    /// LGD × DF × max(exposure − applicable DIM, 0) at the right endpoint of
    /// the default interval, or zero on survival. Discounts and DIM stay on path.
    ///
    /// Survival starts at one at time zero and must be nonincreasing on each
    /// path. Its decrements give the observed conditional law. Zero-probability
    /// intervals carry zero cost in the transport problem. The extremes
    /// preserve only its default-time marginal and may depend on future exposure.
    /// Own default, first-to-default effects and funding are excluded even when
    /// configured for bilateral XVA.
    pub fn unilateral_cva_bounds(
        &self,
        inp: &DynamicCreditXvaInput<'_>,
    ) -> Res<CvaDependenceBounds> {
        let grid = self.cva_loss_grid(inp)?;
        let n = grid.loss.len();
        let bounds = grid.solve(&vec![1.0 / n as f64; n], &grid.loss)?;
        let tol = 1e-9 * grid.scale;
        req_num(
            [grid.observed_cva, grid.independent_cva]
                .into_iter()
                .all(|v| bounds.lower.value - v <= tol && v - bounds.upper.value <= tol),
            "CVA outside dependence bounds",
        )?;
        Ok(CvaDependenceBounds {
            bounds,
            independent_cva: grid.independent_cva,
            observed_cva: grid.observed_cva,
            default_time_mass: grid.default_time_mass,
        })
    }

    /// Approximate [the same stresses](Self::unilateral_cva_bounds) using at
    /// most `max_groups` LP rows. All paths contribute to the default law,
    /// loss grid and dual evaluation. The group mean LP supplies attainable
    /// values by assigning each member the same conditional default law.
    /// Outer values use the LP's bucket potentials on individual paths.
    /// Groups of identical loss paths preserve the LP endpoints exactly.
    pub fn unilateral_cva_enclosure(
        &self,
        inp: &DynamicCreditXvaInput<'_>,
        max_groups: usize,
    ) -> Res<CvaDependenceEnclosure> {
        req_inp(max_groups > 0, "max_groups must be positive")?;
        let mut grid = self.cva_loss_grid(inp)?;
        let n = grid.loss.len();
        let (mut means, mut weights) = (Vec::new(), Vec::new());
        let exact = group_losses(&mut grid.loss, max_groups.min(n), &mut means, &mut weights);
        for weight in &mut weights {
            *weight /= n as f64;
        }
        let bounds = grid.solve(&weights, &means)?;
        let (lower_outer, upper_outer) = if exact {
            (bounds.lower.value, bounds.upper.value)
        } else {
            (
                grid.outer(&bounds.lower.target_potentials, -1.0)?,
                grid.outer(&bounds.upper.target_potentials, 1.0)?,
            )
        };
        let (observed_cva, independent_cva) = (grid.observed_cva, grid.independent_cva);
        let lower_inner = bounds.lower.value.min(observed_cva).min(independent_cva);
        let upper_inner = bounds.upper.value.max(observed_cva).max(independent_cva);
        let numerical_tolerance = 1e-9 * grid.scale;
        req_num(
            lower_outer - lower_inner <= numerical_tolerance
                && upper_inner - upper_outer <= numerical_tolerance,
            "inconsistent CVA enclosure",
        )?;
        Ok(CvaDependenceEnclosure {
            lower_outer,
            lower_inner,
            upper_inner,
            upper_outer,
            independent_cva,
            observed_cva,
            numerical_tolerance,
        })
    }

    fn cva_loss_grid(&self, inp: &DynamicCreditXvaInput<'_>) -> Res<CvaLossGrid> {
        inp.check_exposure_and_discount()?;
        let ts = &inp.exposure_cube.times;
        let (nt, np) = (ts.len(), inp.exposure_cube.n_paths);
        let surv = inp.cpty_survival_cube;
        check_surv(surv, ts, np, "cpty_survival_cube")?;
        let dim = inp.dim_cube.filter(|_| self.config.apply_dim_to_exposure);
        if let Some(d) = dim {
            check_match(d, ts, np, Some(0.0), "dim_cube")?;
        }

        let weight = 1.0 / np as f64;
        let mut default_time_mass = vec![0.0; nt + 1];
        let mut loss = vec![vec![0.0; nt + 1]; np];
        let (mut observed_cva, mut independent_cva) = (0.0, 0.0);
        let (mut obs_err, mut ind_err) = (0., 0.);
        let mut scale = 0.0_f64;
        for k in 0..nt {
            let s = surv.time_slice(0, k);
            let prev = k.checked_sub(1).map(|j| surv.time_slice(0, j));
            let decrement = |p: usize| prev.map_or(1.0, |v| v[p]) - s[p];
            let mass = CvaLossGrid::sum((0..np).map(decrement));
            default_time_mass[k] = weight * mass;
            if mass == 0.0 || self.config.cpty_lgd == 0.0 {
                continue;
            }
            let exp = inp.exposure_cube.time_slice(inp.netting_set_idx, k);
            let margin = dim.map(|d| d.time_slice(0, k));
            let dfs = inp.stochastic_discount_cube.map(|d| d.time_slice(0, k));
            for (p, row) in loss.iter_mut().enumerate() {
                let df = dfs.map_or_else(|| inp.discount_factors[k], |v| v[p]);
                let ep = (exp[p] - margin.map_or(0.0, |v| v[p])).max(0.0);
                let cost = self.config.cpty_lgd * df.max(ep) * df.min(ep);
                req_fin(cost.is_finite(), "non-finite discounted credit loss")?;
                scale = scale.max(cost);
                row[k] = cost;
                CvaLossGrid::add(
                    &mut observed_cva,
                    &mut obs_err,
                    cost * decrement(p) * weight,
                );
                CvaLossGrid::add(
                    &mut independent_cva,
                    &mut ind_err,
                    cost * default_time_mass[k] * weight,
                );
            }
        }
        default_time_mass[nt] =
            weight * CvaLossGrid::sum(surv.time_slice(0, nt - 1).iter().copied());
        req_fin(
            observed_cva.is_finite() && independent_cva.is_finite(),
            "non-finite CVA",
        )?;
        Ok(CvaLossGrid {
            loss,
            independent_cva,
            observed_cva,
            default_time_mass,
            scale,
        })
    }
}

// ---------------------------------------------------------------------------
// 4. Multi-Rating Credit Migration (`CreditMigrationCalculator`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum TransitionHorizonScaling<T: Real = f64> {
    DiscretePower(usize),
    ContinuousGenerator {
        horizon_years: T,
    },
    ExplicitGenerator {
        generator: Vec<Vec<T>>,
        horizon_years: T,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum CreditCopulaSpec<T: Real = f64> {
    SingleFactor {
        loadings: Vec<T>,
    },
    MultiFactor {
        factor_correlation: Vec<Vec<T>>,
        loadings: Vec<Vec<T>>,
    },
}

impl<T: Real> CreditCopulaSpec<T> {
    pub fn homogeneous_single_factor(n_obligors: usize, asset_correlation: T) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            let ok = n_obligors > 0
                && asset_correlation.all_lanes_finite()
                && (0.0..=1.0).contains(&asset_correlation.val());
            req_cfg(ok, "invalid single-factor copula")?;
            let loading = if asset_correlation.val() == 0.0
                && !asset_correlation.has_nonzero_derivative_lanes()
            {
                T::zero()
            } else {
                asset_correlation.sqrt()
            };
            req_fin(loading.all_lanes_finite(), "non-finite copula loading")?;
            Ok(Self::SingleFactor {
                loadings: vec![loading; n_obligors],
            })
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CreditMigrationObligor<T: Real = f64> {
    pub name: String,
    pub initial_rating: usize,
    pub current_value: T,
    pub state_horizon_values: Vec<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CreditMigrationConfig<T: Real = f64> {
    pub transition_matrix: Vec<Vec<T>>,
    pub horizon_scaling: TransitionHorizonScaling<T>,
    pub copula: CreditCopulaSpec<T>,
    pub confidence: f64,
    pub n_paths: usize,
    pub seed: u64,
    pub antithetic: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CreditMigrationReport<T: Real = f64> {
    pub scaled_transition_matrix: Vec<Vec<T>>,
    pub ordered_probit_thresholds: Vec<Vec<T>>,
    pub current_portfolio_value: T,
    pub unchanged_rating_horizon_value: T,
    pub expected_portfolio_value: T,
    pub analytical_expected_portfolio_value: T,
    pub expected_total_pnl: T,
    pub expected_carry_pnl: T,
    pub expected_mtm_migration_pnl: T,
    pub expected_default_only_pnl: T,
    pub analytical_expected_mtm_migration_pnl: T,
    pub analytical_expected_default_only_pnl: T,
    pub portfolio_value_std: T,
    pub credit_var: T,
    pub credit_es: T,
    pub unexpected_loss_var: T,
    pub unexpected_loss_es: T,
    pub default_only_credit_var: T,
    pub default_only_credit_es: T,
    pub migration_only_credit_var: T,
    pub migration_only_credit_es: T,
    pub empirical_rating_frequencies: Vec<Vec<f64>>,
    pub empirical_default_rate: f64,
}

fn mat_id<T: Real>(n: usize) -> Vec<Vec<T>> {
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| if i == j { T::one() } else { T::zero() })
                .collect()
        })
        .collect()
}

fn mat_axpy<T: Real>(dst: &mut [Vec<T>], src: &[Vec<T>], w: f64) {
    dst.iter_mut()
        .zip(src)
        .for_each(|(dr, sr)| dr.iter_mut().zip(sr).for_each(|(d, &s)| *d += s * w));
}

fn mat_pow<T: Real>(p: &[Vec<T>], mut e: usize) -> Vec<Vec<T>> {
    let (mut acc, mut b) = (mat_id::<T>(p.len()), p.to_vec());
    while e > 0 {
        if e & 1 == 1 {
            acc = mat_mul(&acc, &b);
        }
        e >>= 1;
        if e > 0 {
            b = mat_mul(&b, &b);
        }
    }
    acc
}

fn mat_sqrt_real<T: Real>(a: &[Vec<T>]) -> Res<Vec<Vec<T>>> {
    let n = a.len();
    let a0: Vec<Vec<f64>> = a
        .iter()
        .map(|r| r.iter().map(|v| v.val()).collect())
        .collect();
    // Coupled Denman–Beavers iteration. Replacing the inverse of Z by
    // Y⁻¹A is algebraically equivalent but unstable for low survival.
    let id = mat_id(n);
    let (mut y0, mut z) = (a0, id.clone());
    let mut converged = false;
    for _ in 0..32 {
        let yi = gauss_jordan(&y0, &id)?;
        let zi = gauss_jordan(&z, &id)?;
        let mut diff = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let next = y0[i][j].midpoint(zi[i][j]);
                diff = diff.max((next - y0[i][j]).abs());
                y0[i][j] = next;
                z[i][j] = z[i][j].midpoint(yi[i][j]);
            }
        }
        if diff < 1e-13 {
            converged = true;
            break;
        }
    }
    req_num(converged, "matrix sqrt did not converge")?;
    if !a.iter().flatten().any(Real::has_nonzero_derivative_lanes) {
        return Ok(y0
            .into_iter()
            .map(|r| r.into_iter().map(T::from_f64).collect())
            .collect());
    }
    // For Y = Y₀ + D, solve Y₀D + DY₀ = (A − A₀) − D².
    // Reuse the passive Sylvester factors once per derivative order.
    let m = n * n;
    let mut k_mat = vec![vec![0.0_f64; m]; m];
    for i in 0..n {
        for j in 0..n {
            let row = i * n + j;
            for k in 0..n {
                k_mat[row][k * n + j] += y0[i][k];
                k_mat[row][i * n + k] += y0[k][j];
            }
        }
    }
    let factor = Elimination::factor(k_mat)?;
    let delta: Vec<[T; 1]> = a.iter().flatten().map(|&v| [v - v.val()]).collect();
    let mut rhs = delta.clone();
    let mut d = vec![vec![T::zero(); n]; n];
    for pass in 0..T::derivative_order() {
        if pass != 0 {
            let square = mat_mul(&d, &d);
            for (i, &v) in square.iter().flatten().enumerate() {
                rhs[i][0] = delta[i][0] - v;
            }
        }
        factor.solve(&mut rhs);
        for (v, &[r]) in d.iter_mut().flatten().zip(&rhs) {
            *v = r;
        }
    }
    for (v, &y) in d.iter_mut().flatten().zip(y0.iter().flatten()) {
        *v = *v + y;
    }
    Ok(d)
}

fn exp_scaled_gen<T: Real>(q: &[Vec<T>], t: T) -> Res<Vec<Vec<T>>> {
    let n = q.len();
    let tv = t.val();
    let norm = q
        .iter()
        .map(|r| r.iter().map(|x| (x.val() * tv).abs()).sum::<f64>())
        .fold(0.0, f64::max);
    req_num(norm.is_finite(), "generator horizon norm overflow")?;
    let s = (norm.log2() + 2.0).ceil().max(0.0) as i32;
    // Keep both scaling factors normal even at the largest finite norms.
    let sc = t * 2.0_f64.powi(-s.min(1022)) * 2.0_f64.powi(-(s - 1022).max(0));
    let b: Vec<Vec<T>> = q
        .iter()
        .map(|r| r.iter().map(|&v| v * sc).collect())
        .collect();
    let (mut sum, mut term) = (mat_id::<T>(n), mat_id::<T>(n));
    for k in 1..=18 {
        term = mat_mul(&term, &b);
        let inv_k = 1.0 / k as f64;
        term.iter_mut().flatten().for_each(|v| *v = *v * inv_k);
        mat_axpy(&mut sum, &term, 1.0);
    }
    (0..s).for_each(|_| sum = mat_mul(&sum, &sum));
    for (i, row) in sum.iter_mut().enumerate() {
        if i == n - 1 {
            (0..n).for_each(|j| row[j] = if j == n - 1 { T::one() } else { T::zero() });
        } else {
            row.iter_mut().for_each(|v| {
                if v.val() < 0.0 && v.val() > -1e-12 {
                    *v = T::zero();
                }
            });
            let rs = row.iter().fold(T::zero(), |a, &b| a + b);
            if rs.val() > 0.0 && (rs.val() - 1.0).abs() <= 1e-10 {
                let inv_rs = T::one() / rs;
                row.iter_mut().for_each(|v| *v *= inv_rs);
            }
        }
    }
    CreditMigrationCalculator::<T>::validate_transition_matrix(&sum)?;
    Ok(sum)
}

fn markov_gen<T: Real>(p: &[Vec<T>]) -> Res<Vec<Vec<T>>> {
    let (n, id) = (p.len(), mat_id::<T>(p.len()));
    let (mut a, mut s) = (p.to_vec(), 0u32);
    loop {
        let row_d = |i: usize| {
            (0..n)
                .map(|j| (a[i][j].val() - f64::from(i == j)).abs())
                .sum::<f64>()
        };
        if (0..n).map(row_d).fold(0.0, f64::max) <= 0.25 {
            break;
        }
        req_num(s < 12, "transition matrix too far from identity")?;
        let y = mat_sqrt_real(&a)?;
        (a, s) = (y, s + 1);
    }
    let (mut am, mut ap) = (a.clone(), a);
    (0..n).for_each(|i| {
        am[i][i] -= T::one();
        ap[i][i] += T::one();
    });
    let x = mat_mul(&am, &gauss_jordan(&ap, &id)?);
    let x2 = mat_mul(&x, &x);
    let (mut xp, mut lg) = (x, vec![vec![T::zero(); n]; n]);
    for m in 0..=7 {
        mat_axpy(&mut lg, &xp, 2.0 / (2 * m + 1) as f64);
        if m < 7 {
            xp = mat_mul(&xp, &x2);
        }
    }
    let (sc, mut q) = (2.0_f64.powi(s as i32), vec![vec![T::zero(); n]; n]);
    for i in 0..(n - 1) {
        for j in (0..n).filter(|&j| j != i) {
            q[i][j] = (lg[i][j] * sc).max_val(T::zero());
            let q_ij = q[i][j];
            q[i][i] -= q_ij;
        }
    }
    Ok(q)
}

/// Multi-rating Gaussian-copula credit migration and default simulator.
#[derive(Clone, Debug)]
pub struct CreditMigrationCalculator<T: Real = f64> {
    config: CreditMigrationConfig<T>,
    scaled_transition: Vec<Vec<T>>,
    generator: Option<Vec<Vec<T>>>,
    thresholds: Vec<Vec<T>>,
    factor_cholesky: Vec<Vec<f64>>,
    obligor_loadings: Vec<Vec<f64>>,
    idiosyncratic_vols: Vec<f64>,
}

impl<T: Real> CreditMigrationCalculator<T> {
    pub fn validate_transition_matrix(m: &[Vec<T>]) -> Res<()> {
        let r = m.len();
        let ok_r = r >= 2 && m.iter().all(|row| row.len() == r);
        req_cfg(ok_r, "transition matrix must be R x R (R >= 2)")?;
        let ok_p = m.iter().all(|row| {
            row.iter().all(|p| p.all_lanes_finite() && p.val() >= 0.0)
                && (row.iter().map(|p| p.val()).sum::<f64>() - 1.0).abs() <= 1e-8
        });
        req_cfg(ok_p, "invalid transition matrix probabilities")?;
        let abs = (0..r).all(|j| (m[r - 1][j].val() - f64::from(j == r - 1)).abs() <= 1e-8);
        req_cfg(abs, "final transition row must be absorbing Default")
    }

    pub fn scale_transition_matrix(
        m: &[Vec<T>],
        scaling: &TransitionHorizonScaling<T>,
    ) -> Res<ScaledTransition<T>> {
        TapeScope::rollback_on_err(|| {
            Self::validate_transition_matrix(m)?;
            let r = m.len();
            match scaling {
                TransitionHorizonScaling::DiscretePower(n) => {
                    let p = mat_pow(m, *n);
                    req_num(
                        Self::validate_transition_matrix(&p).is_ok(),
                        "invalid transition power",
                    )?;
                    Ok((p, None))
                }
                TransitionHorizonScaling::ContinuousGenerator { horizon_years: t } => {
                    req_cfg(
                        t.all_lanes_finite() && t.val() >= 0.0,
                        "horizon_years must be >= 0",
                    )?;
                    let q = markov_gen(m)?;
                    Ok((exp_scaled_gen(&q, *t)?, Some(q)))
                }
                TransitionHorizonScaling::ExplicitGenerator {
                    generator: g,
                    horizon_years: t,
                } => {
                    let ok_h = t.all_lanes_finite()
                        && t.val() >= 0.0
                        && g.len() == r
                        && g[r - 1]
                            .iter()
                            .all(|v| v.all_lanes_finite() && v.val().abs() <= 1e-10);
                    req_cfg(ok_h, "invalid explicit generator")?;
                    for (i, row) in g.iter().enumerate() {
                        let ok = row.len() == r
                            && row.iter().all(Real::all_lanes_finite)
                            && (0..r).all(|j| i == j || row[j].val() >= -1e-12)
                            && row.iter().map(|v| v.val()).sum::<f64>().abs() <= 1e-8;
                        req_cfg(ok, "invalid explicit generator row")?;
                    }
                    Ok((exp_scaled_gen(g, *t)?, Some(g.clone())))
                }
            }
        })
    }

    pub fn ordered_probit_thresholds(m: &[Vec<T>]) -> Res<Vec<Vec<T>>> {
        TapeScope::rollback_on_err(|| {
            Self::validate_transition_matrix(m)?;
            let r = m.len();
            let mut out = vec![vec![T::zero(); r]; r];
            for (row, thresholds) in m.iter().zip(&mut out) {
                // Both cumulative probabilities are needed. Subtracting a
                // nearly full tail from one can erase an entire rating.
                let mut total = T::zero();
                for (prefix, &p) in thresholds.iter_mut().zip(row) {
                    *prefix = total;
                    total += p;
                }
                req_fin(total.all_lanes_finite(), "transition row sum")?;
                let mut tail = T::zero();
                for j in (0..r).rev() {
                    tail += row[j];
                    let prefix = thresholds[j];
                    let lower = tail.val() <= prefix.val();
                    let p = if lower { tail } else { prefix } / total;
                    let z = inv_norm_cdf(p);
                    req_fin(
                        p.all_lanes_finite() && (p.val() == 0.0 || z.all_lanes_finite()),
                        "non-finite ordered probit threshold",
                    )?;
                    thresholds[j] = if lower { z } else { -z };
                }
            }
            Ok(out)
        })
    }

    pub fn new(config: CreditMigrationConfig<T>) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            check_conf(config.confidence, 0.0)?;
            req_cfg(
                config.n_paths > 0 && std::alloc::Layout::array::<T>(config.n_paths).is_ok(),
                "invalid credit migration path count",
            )?;
            let (st, generator) =
                Self::scale_transition_matrix(&config.transition_matrix, &config.horizon_scaling)?;
            let thresholds = Self::ordered_probit_thresholds(&st)?;
            let (chol, loads, idio) = match &config.copula {
                CreditCopulaSpec::SingleFactor { loadings: l } => {
                    let ok = !l.is_empty()
                        && l.iter()
                            .all(|w| w.all_lanes_finite() && w.val().abs() <= 1.0);
                    req_cfg(ok, "invalid loadings")?;
                    let lv = l.iter().map(|w| vec![w.val()]).collect();
                    let iv = l
                        .iter()
                        .map(|w| {
                            let wv = w.val();
                            (1.0 - wv * wv).max(0.0).sqrt()
                        })
                        .collect();
                    (vec![vec![1.0]], lv, iv)
                }
                CreditCopulaSpec::MultiFactor {
                    factor_correlation: fc,
                    loadings: ls,
                } => {
                    let f = fc.len();
                    req_cfg(!ls.is_empty(), "invalid multi-factor copula")?;
                    let ch = copula_loadings(fc)?;
                    let mut iv = Vec::with_capacity(ls.len());
                    let mut loads_f64 = Vec::with_capacity(ls.len());
                    for w in ls {
                        let ok_w = w.len() == f && w.iter().all(Real::all_lanes_finite);
                        req_cfg(ok_w, "invalid obligor loadings")?;
                        let sv = dot(w, &mat_vec(fc, w));
                        req_fin(sv.all_lanes_finite(), "non-finite systematic variance")?;
                        let sv_ok = (-1e-10..=1.0 + 1e-10).contains(&sv.val());
                        req_cfg(sv_ok, "systematic variance outside [0, 1]")?;
                        iv.push((1.0 - sv.val()).max(0.0).sqrt());
                        loads_f64.push(w.iter().map(|x| x.val()).collect());
                    }
                    (ch, loads_f64, iv)
                }
            };
            Ok(Self {
                config,
                scaled_transition: st,
                generator,
                thresholds,
                factor_cholesky: chol,
                obligor_loadings: loads,
                idiosyncratic_vols: idio,
            })
        })
    }

    pub fn config(&self) -> &CreditMigrationConfig<T> {
        &self.config
    }
    pub fn scaled_transition_matrix(&self) -> &[Vec<T>] {
        &self.scaled_transition
    }
    pub fn generator_matrix(&self) -> Option<&[Vec<T>]> {
        self.generator.as_deref()
    }
    pub fn thresholds(&self) -> &[Vec<T>] {
        &self.thresholds
    }

    pub fn evaluate(
        &self,
        obligors: &[CreditMigrationObligor<T>],
    ) -> Res<CreditMigrationReport<T>> {
        TapeScope::rollback_on_err(|| {
            let (r, n_obl) = (self.scaled_transition.len(), obligors.len());
            let def_st = r - 1;
            let ok_n = n_obl > 0 && n_obl == self.obligor_loadings.len();
            req_inp(ok_n, "obligor count mismatch")?;
            let [
                mut cur_v,
                mut unch_v,
                mut carry,
                mut ana_v,
                mut ana_mig,
                mut ana_def,
            ] = [OrderedSum::default(); 6];
            for o in obligors {
                let ok = o.initial_rating < r
                    && o.state_horizon_values.len() == r
                    && o.current_value.all_lanes_finite()
                    && o.state_horizon_values.iter().all(Real::all_lanes_finite);
                req_inp(ok, "invalid obligor specification")?;
                let (r0, v0) = (o.initial_rating, o.state_horizon_values[o.initial_rating]);
                cur_v.add(o.current_value);
                unch_v.add(v0);
                carry.add(v0);
                carry.add(-o.current_value);
                for st in 0..r {
                    let (p, v) = (self.scaled_transition[r0][st], o.state_horizon_values[st]);
                    ana_v.add(p * v);
                    let pnl = if st == def_st {
                        &mut ana_def
                    } else {
                        &mut ana_mig
                    };
                    pnl.add(if (v.val() - v0.val()).is_finite() {
                        p * (v - v0)
                    } else {
                        p * v - p * v0
                    });
                }
            }
            let (n_paths, n_fac) = (self.config.n_paths, self.factor_cholesky.len());
            let observations = n_paths
                .checked_mul(n_obl)
                .ok_or(CubeError::DimensionOverflow)?;
            req_cfg(
                n_fac.div_ceil(4) + (n_obl - 1) / 4 <= u32::MAX as usize,
                "credit migration Philox counter overflow",
            )?;
            let (rng, idio_off) = (PhiloxRng::new(self.config.seed), n_fac.div_ceil(4) as u32);
            let (mut tot_l, mut def_l, mut mig_l) = (
                vec![T::zero(); n_paths],
                vec![T::zero(); n_paths],
                vec![T::zero(); n_paths],
            );
            let mut counts = vec![vec![0usize; r]; n_obl];
            let [mut sv, mut sm, mut sd] = [ExposureSum::new(); 3];
            let mut defs = 0usize;
            let mut peak = 0.0_f64;
            let (mut sf, mut cf) = (vec![0.0; n_fac], vec![0.0; n_fac]);
            let anti = self.config.antithetic;
            for idx in 0..n_paths {
                let pid = if anti { idx / 2 } else { idx } as u64;
                let sign = if anti && idx % 2 == 1 { -1.0 } else { 1.0 };
                for (block, chunk) in sf.chunks_mut(4).enumerate() {
                    for (dst, z) in chunk.iter_mut().zip(rng.normal4(pid, block as u32)) {
                        *dst = sign * z;
                    }
                }
                for (factor, row) in cf.iter_mut().zip(&self.factor_cholesky) {
                    *factor = dot(row, &sf);
                }
                let [mut pv, mut mp, mut dp] = [OrderedSum::default(); 3];
                // Offset a common holding before rounding the portfolio loss.
                let mut loss = cur_v;
                let mut block = [0.0; 4];
                for (i, o) in obligors.iter().enumerate() {
                    if i % 4 == 0 {
                        block = rng.normal4(pid, idio_off + (i / 4) as u32);
                    }
                    let eps = sign * block[i % 4];
                    let z = dot(&self.obligor_loadings[i], &cf) + self.idiosyncratic_vols[i] * eps;
                    let r0 = o.initial_rating;
                    req_fin(z.is_finite(), "credit migration factor")?;
                    let term = map_latent(z, &self.thresholds[r0], &self.scaled_transition[r0]);
                    counts[i][term] += 1;
                    defs += usize::from(term == def_st);
                    let (vt, vb) = (o.state_horizon_values[term], o.state_horizon_values[r0]);
                    pv.add(vt);
                    loss.add(-vt);
                    let pnl = if term == def_st { &mut dp } else { &mut mp };
                    pnl.add(vt);
                    pnl.add(-vb);
                }
                let (mp, dp) = (mp.value(), dp.value());
                (tot_l[idx], def_l[idx], mig_l[idx]) = (loss.value(), -dp, -mp);
                peak = peak.max(tot_l[idx].val().abs());
                sv.push(pv.value());
                sm.push(mp);
                sd.push(dp);
            }
            let inv_n = 1.0 / n_paths as f64;
            let mean = |sum: ExposureSum<T>| sum.per_path(T::from_f64(inv_n), T::one());
            let exp_v = mean(sv);
            let (credit_var, credit_es) = emp_var_es(&tot_l, self.config.confidence);
            let (def_var, def_es) = emp_var_es(&def_l, self.config.confidence);
            let (mig_var, mig_es) = emp_var_es(&mig_l, self.config.confidence);
            let exp_loss = exposure_mean(&tot_l);
            let portfolio_value_std = path_std_dev(n_paths, exp_loss, peak, 0.0, |p| tot_l[p]);
            let freqs = counts
                .into_iter()
                .map(|c| c.into_iter().map(|v| v as f64 * inv_n).collect())
                .collect();
            let rep = CreditMigrationReport {
                scaled_transition_matrix: self.scaled_transition.clone(),
                ordered_probit_thresholds: self.thresholds.clone(),
                current_portfolio_value: cur_v.value(),
                unchanged_rating_horizon_value: unch_v.value(),
                expected_portfolio_value: exp_v,
                analytical_expected_portfolio_value: ana_v.value(),
                expected_total_pnl: -exp_loss,
                expected_carry_pnl: carry.value(),
                expected_mtm_migration_pnl: mean(sm),
                expected_default_only_pnl: mean(sd),
                analytical_expected_mtm_migration_pnl: ana_mig.value(),
                analytical_expected_default_only_pnl: ana_def.value(),
                portfolio_value_std,
                credit_var,
                credit_es,
                unexpected_loss_var: credit_var - exp_loss,
                unexpected_loss_es: credit_es - exp_loss,
                default_only_credit_var: def_var,
                default_only_credit_es: def_es,
                migration_only_credit_var: mig_var,
                migration_only_credit_es: mig_es,
                empirical_rating_frequencies: freqs,
                empirical_default_rate: defs as f64 / observations as f64,
            };
            let fin = [
                rep.current_portfolio_value,
                rep.unchanged_rating_horizon_value,
                rep.expected_portfolio_value,
                rep.analytical_expected_portfolio_value,
                rep.expected_total_pnl,
                rep.expected_carry_pnl,
                rep.expected_mtm_migration_pnl,
                rep.expected_default_only_pnl,
                rep.analytical_expected_mtm_migration_pnl,
                rep.analytical_expected_default_only_pnl,
                rep.portfolio_value_std,
                rep.credit_var,
                rep.credit_es,
                rep.unexpected_loss_var,
                rep.unexpected_loss_es,
                rep.default_only_credit_var,
                rep.default_only_credit_es,
                rep.migration_only_credit_var,
                rep.migration_only_credit_es,
            ]
            .iter()
            .all(Real::all_lanes_finite);
            req_fin(fin, "credit migration output non-finite")?;
            Ok(rep)
        })
    }
}

fn map_latent<T: Real>(z: f64, th: &[T], p: &[T]) -> usize {
    (0..p.len())
        .rev()
        .find(|&s| p[s].val() > 0.0 && z <= th[s].val())
        .unwrap_or_else(|| p.iter().position(|v| v.val() > 0.0).unwrap_or(0))
}
