//! Regression and Delta-Gamma-Normal VaR Dynamic Initial Margin calculators,
//! stochastic-credit wrong-way-risk XVA aggregation, and multi-rating Gaussian-copula
//! credit migration simulation.

use crate::cube::{CubeError, NpvCube};
use ql_ad::{Real, TapeScope};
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
fn mean_t<T: Real>(xs: &[T]) -> T {
    xs.iter().fold(T::zero(), |a, &b| a + b) * T::from_f64(1.0 / xs.len() as f64)
}
fn inv_z(a: f64) -> Res<f64> {
    try_inv_norm_cdf_f64(a).map_err(|e| E::NumericalFailure(e.to_string()))
}

/// Smooth strictly positive variance floor:
/// $v_{\text{pos}} = \tfrac{1}{2}(v + \sqrt{v^2 + \epsilon^2}) + \epsilon_{\min}$.
#[inline]
pub fn smooth_positive_variance<T: Real>(v: T, smooth_eps: f64, min_floor: f64) -> T {
    let (f, e2) = (T::from_f64, T::from_f64(smooth_eps * smooth_eps));
    let s = (v * v + e2).sqrt();
    let half = if v.val() >= 0.0 {
        f(0.5) * (v + s)
    } else {
        f(0.5) * e2 / (s - v)
    };
    half + f(min_floor)
}

fn check_times(ts: &[f64]) -> Res<()> {
    let ok = !ts.is_empty()
        && ts.iter().all(|t| t.is_finite() && *t >= 0.0)
        && ts.windows(2).all(|w| w[1] > w[0]);
    req_inp(ok, "invalid time grid")
}

fn check_cube<T: Real>(c: &NpvCube<T>, lbl: &str) -> Res<()> {
    if c.n_netting_sets == 0 || c.n_paths == 0 {
        return Err(CubeError::InvalidPathCount.into());
    }
    check_times(&c.times)?;
    let n = c
        .n_netting_sets
        .checked_mul(c.times.len())
        .and_then(|x| x.checked_mul(c.n_paths))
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
    let fin = all_fin(&cube.data) && sc.all_lanes_finite();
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
    if mass <= 1e-15 {
        return (var, vals[ord[n - 1]]);
    }
    let head = vals[ord[k]] * T::from_f64((k as f64 + 1.0 - alpha * nf).max(0.0));
    let tail = ord[k + 1..].iter().fold(head, |acc, &idx| acc + vals[idx]);
    let es_raw = tail * T::from_f64(1.0 / mass);
    let es = if es_raw.val() >= var.val() {
        es_raw
    } else {
        var
    };
    (var, es)
}

fn monomial_exps(dim: usize, max_ord: usize) -> Res<Vec<Vec<usize>>> {
    let mut out = vec![vec![0usize; dim]];
    let mut prev = out.clone();
    for _ in 0..(usize::from(dim > 0) * max_ord) {
        let mut next = Vec::new();
        for tup in &prev {
            for d in tup.iter().rposition(|&e| e > 0).unwrap_or(0)..dim {
                req_cfg(out.len() + next.len() < 512, "polynomial basis > 512 terms")?;
                let mut c = tup.clone();
                c[d] += 1;
                next.push(c);
            }
        }
        out.extend_from_slice(&next);
        prev = next;
    }
    Ok(out)
}

fn gauss_jordan<T: Real>(a: &[Vec<T>], b: &[Vec<T>]) -> Res<Vec<Vec<T>>> {
    let (n, k) = (a.len(), b[0].len());
    let (mut m, mut rhs) = (a.to_vec(), b.to_vec());
    for c in 0..n {
        let (piv, best) = (c..n)
            .map(|r| (r, m[r][c].val().abs()))
            .max_by(|x, y| x.1.total_cmp(&y.1))
            .unwrap();
        req_num(best.is_finite() && best > 1e-14, "singular linear system")?;
        m.swap(c, piv);
        rhs.swap(c, piv);
        let ip = T::one() / m[c][c];
        m[c][c..].iter_mut().for_each(|v| *v *= ip);
        rhs[c].iter_mut().for_each(|v| *v *= ip);
        for r in 0..n {
            let f = m[r][c];
            if r != c && (f.val() != 0.0 || f.has_nonzero_derivative_lanes()) {
                m[r][c] = T::zero();
                for j in (c + 1)..n {
                    let v = m[c][j];
                    m[r][j] -= f * v;
                }
                for j in 0..k {
                    let v = rhs[c][j];
                    rhs[r][j] -= f * v;
                }
            }
        }
    }
    Ok(rhs)
}

fn solve_normal<T: Real>(g: &[Vec<T>], rhs: &[T]) -> Res<Vec<T>> {
    let b: Vec<Vec<T>> = rhs.iter().map(|&v| vec![v]).collect();
    let sol = TapeScope::rollback_on_err(|| gauss_jordan(g, &b)).or_else(|_| {
        let mut reg = g.to_vec();
        (1..reg.len()).for_each(|i| reg[i][i] += T::from_f64(1e-10));
        gauss_jordan(&reg, &b)
    })?;
    Ok(sol.into_iter().map(|r| r[0]).collect())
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
fn trace<T: Real>(a: &[Vec<T>]) -> T {
    (0..a.len()).fold(T::zero(), |s, i| s + a[i][i])
}

/// Validates symmetry, finiteness, and PSD via generalized Cholesky $L L^\top = A$.
fn factor_psd<T: Real>(mat: &[Vec<T>], d: usize, lbl: &str) -> Res<Vec<Vec<f64>>> {
    let ok = d > 0 && mat.len() == d && mat.iter().all(|r| r.len() == d);
    req_inp(ok, &format!("{lbl} must be {d}x{d}"))?;
    let mut l = vec![vec![0.0_f64; d]; d];
    for i in 0..d {
        let diag_i = mat[i][i].val();
        req_inp(
            diag_i.is_finite() && diag_i >= -1e-12 * (1.0 + diag_i.abs()),
            &format!("{lbl} not PSD"),
        )?;
        let tol_i = 1e-10 * (1.0 + diag_i.abs());
        for j in 0..=i {
            let (a, b) = (mat[i][j], mat[j][i]);
            let fin = a.all_lanes_finite() && b.all_lanes_finite();
            req_fin(fin, &format!("{lbl} non-finite"))?;
            let scale_ij = a.val().abs().max(b.val().abs());
            let sym = (a.val() - b.val()).abs() <= 1e-10 * (1.0 + scale_ij);
            req_inp(sym, &format!("{lbl} not symmetric"))?;
            let s = 0.5 * (a.val() + b.val()) - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            if i == j {
                req_inp(s >= -tol_i, &format!("{lbl} not PSD"))?;
                l[i][j] = s.max(0.0).sqrt();
            } else if l[j][j] > 1e-14 {
                l[i][j] = s / l[j][j];
            } else {
                let tol_ij = 1e-10 * (1.0 + diag_i.abs().max(mat[j][j].val().abs()));
                req_inp(s.abs() <= tol_ij, &format!("{lbl} not PSD"))?;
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

fn fit_two_stage<T: Real>(
    y: &[T],
    xk: &[Vec<T>],
    exps: &[Vec<usize>],
    lam: f64,
) -> Res<(Vec<T>, Vec<T>)> {
    let (np, d_dim, m) = (y.len(), xk[0].len(), exps.len());
    let inv_n = T::from_f64(1.0 / np as f64);
    let mut xs = vec![vec![T::zero(); d_dim]; np];
    for d in 0..d_dim {
        let mu = xk.iter().fold(T::zero(), |a, r| a + r[d]) * inv_n;
        let var = xk
            .iter()
            .fold(T::zero(), |a, r| a + (r[d] - mu) * (r[d] - mu))
            * inv_n;
        let var_tol = 1e-24 * (1.0 + mu.val() * mu.val());
        if var.val() > var_tol {
            let sc = T::one() / var.sqrt();
            (0..np).for_each(|p| xs[p][d] = (xk[p][d] - mu) * sc);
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
    let (mut b_mu, mut act) = (vec![T::zero(); m], vec![true; m]);
    for p in 0..np {
        for i in 0..m {
            b_mu[i] += phi[p][i] * y[p];
            (i..m).for_each(|j| g[i][j] += phi[p][i] * phi[p][j]);
        }
    }
    for i in 0..m {
        b_mu[i] *= inv_n;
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
    let beta_mu = solve_normal(&g, &b_mu)?;
    let mu_hat: Vec<T> = phi.iter().map(|r| dot(r, &beta_mu)).collect();
    let mut b_v = vec![T::zero(); m];
    for p in 0..np {
        let r2 = (y[p] - mu_hat[p]) * (y[p] - mu_hat[p]) * inv_n;
        for i in 0..m {
            if act[i] {
                b_v[i] += phi[p][i] * r2;
            }
        }
    }
    let beta_v = solve_normal(&g, &b_v)?;
    Ok((mu_hat, phi.iter().map(|r| dot(r, &beta_v)).collect()))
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
            let (z_n, inv_n) = (inv_z(c.confidence)?, T::from_f64(1.0 / np as f64));
            let hs = T::from_f64(c.horizon_scale);
            let (eps, fl) = (c.variance_smooth_eps, c.variance_floor_min);
            let spv = |v: T| smooth_positive_variance(v, eps, fl);
            let mut raw_dim = vec![vec![T::zero(); np]; nt];
            let (mut raw_exp, mut raw_zero) = (vec![T::zero(); nt], vec![T::zero(); nt]);
            let (mut c_mean, mut c_var) = (Vec::with_capacity(nt), Vec::with_capacity(nt));
            for k in 0..nt {
                let y = &delta_npv[k];
                let my = mean_t(y);
                let vy = y.iter().fold(T::zero(), |a, &v| a + (v - my) * (v - my)) * inv_n;
                let z_std = spv(vy).sqrt();
                let (mu, vr) = if c.max_poly_order == 0 {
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
                    raw_exp[k] = mean_t(&raw_dim[k]);
                }
                c_mean.push(mu);
                c_var.push(vp);
            }
            let opts = (c.t0_anchor_im, c.explicit_dim_scaling, c.dim_quantile_level);
            let (dim_cube, expected_dim, quantile_dim, sc, t0) =
                finalize_dim(times, &raw_dim, &raw_exp, opts)?;
            Ok(RegressionDimReport {
                times: times.to_vec(),
                dim_cube,
                expected_dim,
                quantile_dim,
                zero_order_dim: raw_zero.into_iter().map(|v| v * sc).collect(),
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
                    .map(|p| v1[p] + cf.map_or_else(T::zero, |s| s[p]) - v0[p])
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
        check_match(dim_c, &exp_c.times, exp_c.n_paths, Some(-1e-12), "dim_cube")?;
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
            epe.push(mean_t(po));
            ene.push(mean_t(no));
        }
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
        let (mut mva, mut prev_ig) = (T::zero(), T::zero());
        for k in 0..n {
            let (d, df, sp) = (exp_dim[k], dfs[k], spreads[k]);
            let s = surv.map_or_else(T::one, |v| v[k]);
            req_fin(all_fin(&[d, df, sp, s]), "non-finite MVA input")?;
            let ok_v = d.val() >= -1e-12 && df.val() >= 0.0 && s.val() >= 0.0;
            req_inp(ok_v, "negative MVA input")?;
            let ig = sp * df * s * d;
            let dt = times[k] - if k == 0 { 0.0 } else { times[k - 1] };
            if dt > 0.0 {
                let term = match rule {
                    MvaIntegrationRule::Trapezoidal if k > 0 => T::from_f64(0.5) * (prev_ig + ig),
                    _ => ig,
                };
                mva += term * T::from_f64(dt);
            }
            prev_ig = ig;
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
        factor_psd(cov, delta.len(), "covariance")?;
        let z = T::from_f64(inv_z(conf)?);
        eval_dg(delta, gamma, cov, z, (method, inc_mean, eps, fl))
    })
}

fn eval_dg<T: Real>(
    delta: &[T],
    gamma: Option<&[Vec<T>]>,
    cov: &[Vec<T>],
    z: T,
    opts: (DeltaVarMethod, bool, f64, f64),
) -> Res<DeltaGammaVarPoint<T>> {
    let ((method, inc_mean, eps, fl), d, f) = (opts, delta.len(), T::from_f64);
    req_inp(d > 0 && all_fin(delta), "invalid delta")?;
    if let Some(g) = gamma {
        let ok = g.len() == d && g.iter().all(|r| r.len() == d && all_fin(r));
        req_inp(ok, "invalid gamma")?;
    }
    let sd = mat_vec(cov, delta);
    let d_var = dot(delta, &sd);
    let (mut mean, mut variance, mut skewness, mut excess_kurtosis, mut ez) =
        (T::zero(), d_var, T::zero(), T::zero(), z);
    let var = if let Some(gr) = gamma.filter(|_| !matches!(method, DeltaVarMethod::DeltaNormal)) {
        let gs: Vec<Vec<T>> = (0..d)
            .map(|i| (0..d).map(|j| f(0.5) * (gr[i][j] + gr[j][i])).collect())
            .collect();
        let a = mat_mul(&gs, cov);
        let a2 = mat_mul(&a, &a);
        (mean, variance) = (f(0.5) * trace(&a), d_var + f(0.5) * trace(&a2));
        let vp = smooth_positive_variance(variance, eps, fl);
        let sig = vp.sqrt();
        if !matches!(method, DeltaVarMethod::DeltaGammaNormal) {
            let g_sd = mat_vec(&gs, &sd);
            skewness = (trace(&mat_mul(&a2, &a)) + f(3.0) * dot(&sd, &g_sd)) / (vp * sig);
            let z2 = z * z;
            ez = z + skewness * (z2 - T::one()) * f(1.0 / 6.0);
            if matches!(method, DeltaVarMethod::DeltaGammaCornishFisherFull) {
                let k4 =
                    f(3.0) * trace(&mat_mul(&a2, &a2)) + f(12.0) * dot(&g_sd, &mat_vec(cov, &g_sd));
                excess_kurtosis = k4 / (vp * vp);
                ez = ez + excess_kurtosis * z * (z2 - f(3.0)) * f(1.0 / 24.0)
                    - skewness * skewness * z * (f(2.0) * z2 - f(5.0)) * f(1.0 / 36.0);
            }
        }
        let raw = if inc_mean { ez * sig + mean } else { ez * sig };
        if matches!(method, DeltaVarMethod::DeltaGammaNormal) && !inc_mean {
            raw
        } else {
            smooth_positive_variance(raw, eps, 0.0)
        }
    } else {
        z * smooth_positive_variance(d_var, eps, fl).sqrt()
    };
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
                factor_psd(&covs[k], d, "covariance")?;
                let ok_p = deltas[k].len() == np && gammas.is_none_or(|g| g[k].len() == np);
                req_inp(ok_p, "path count mismatch")?;
                for p in 0..np {
                    req_inp(deltas[k][p].len() == d, "delta dimension mismatch")?;
                    let gp = gammas.map(|ga| ga[k][p].as_slice());
                    raw_dim[k][p] = eval_dg(&deltas[k][p], gp, &covs[k], z, dg)?.var * hs;
                }
                raw_exp[k] = mean_t(&raw_dim[k]);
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
            th + (st - th) * (-k * ht).exp() + s * vf.sqrt() * zh
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StochasticHazardSimulation<T: Real = f64> {
    pub hazard_cube: NpvCube<T>,
    pub survival_cube: NpvCube<T>,
    pub average_survival: Vec<T>,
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
        let ok_r = rho.all_lanes_finite() && rho.val().abs() <= 1.0 && sub_steps > 0;
        req_cfg(ok_r, "invalid correlation or sub_steps")?;
        let init_st = model.validate_and_init(nt)?;
        let (rng, f, eps) = (PhiloxRng::new(seed), T::from_f64, 1e-7);
        let inv_n = f(1.0 / np as f64);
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
        let (mut avg_s, mut z_sub) = (vec![T::zero(); nt], vec![0.0_f64; sub_steps]);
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
                            let c0 = ((k * sub_steps + s) as u32).wrapping_mul(2);
                            *sl = rng.normal4(p as u64, c0)[0];
                            sr += *sl;
                        }
                        let adj = exposure_normals[k][p] / m.sqrt() - sr / m;
                        z_sub.iter_mut().for_each(|v| *v += adj);
                    }
                    for (s, &ze) in z_sub.iter().enumerate() {
                        let idx = ((k * sub_steps + s) as u32).wrapping_mul(2) + 1;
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
                avg_s[k] += sk * inv_n;
            }
        }
        let fin = all_fin(&hz_c.data) && all_fin(&sv_c.data);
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
        let rng = PhiloxRng::new(seed);
        let mut normals = vec![vec![0.0_f64; n_paths]; times.len()];
        let mut exp_c = NpvCube::<T>::try_new(1, times.to_vec(), n_paths)?;
        #[allow(clippy::needless_range_loop)]
        for p in 0..n_paths {
            let (mut w, mut prev_t) = (T::zero(), 0.0_f64);
            for (k, &tk) in times.iter().enumerate() {
                let z = rng.normal4(p as u64, k as u32)[0];
                normals[k][p] = z;
                if tk > prev_t {
                    w += T::from_f64((tk - prev_t).sqrt() * z);
                }
                let sc = bm.map_or_else(T::one, |tm| T::from_f64((1.0 - tk / tm).max(0.0)));
                exp_c.set(0, k, p, (initial_mtm + exposure_vol * w) * sc);
                prev_t = tk;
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
    for p in 0..np {
        let mut prev = 1.0_f64;
        for k in 0..ts.len() {
            let s = c.time_slice(0, k)[p].val();
            let ok = s <= 1.0 + 1e-12 && s <= prev + 1e-10;
            req_inp(ok, &format!("{lbl} invalid survival"))?;
            prev = s;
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
                check_match(dim, ts, np, Some(-1e-12), "dim_cube")?;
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

            let (inv_n, mut acc) = (T::from_f64(1.0 / np as f64), [T::zero(); 9]);
            let (mut epe, mut ene) = (Vec::with_capacity(nt), Vec::with_capacity(nt));
            let (mut avg_sc, mut avg_sb) = (Vec::with_capacity(nt), Vec::with_capacity(nt));
            let (mut prev_sc, mut prev_sb) = (T::one(), T::one());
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

                let mut s = [z0; 12];
                for p in 0..np {
                    let (df, dp) = (at(df_sl, p, det_df), at(dim_sl, p, z0));
                    let ep = pos(if use_dp { es[p] - dp } else { es[p] });
                    let en = pos(if use_dn { -es[p] - dp } else { -es[p] });
                    let (sc0, sc1) = (at(sc_p, p, o1), sc_c[p]);
                    let (sb0, sb1) = (at(sb_p, p, o1), at(sb_c, p, o1));
                    let (dqc, dqb) = (pos(sc0 - sc1), pos(sb0 - sb1));
                    let (dep, den) = (df * ep, df * en);
                    let js = if c.bilateral { sc1 * sb1 } else { sc1 };
                    let mp = if has_d { df * js * dp } else { z0 };
                    let a = [ep, en, dep, sc1, sb1, dep * dqc, dep * sb0 * dqc];
                    let b = [den * dqb, den * sc0 * dqb, dep * js, den * js, mp];
                    s.iter_mut()
                        .zip(a.into_iter().chain(b))
                        .for_each(|(x, v)| *x += v);
                }
                let (asc, asb, adep) = (s[3] * inv_n, s[4] * inv_n, s[2] * inv_n);
                let (adqc, cl, ol) = (pos(prev_sc - asc), c.cpty_lgd * inv_n, c.own_lgd * inv_n);
                let dc = [cl * s[5], cl * s[6], ol * s[7], ol * s[8]];
                (0..4).for_each(|i| acc[i] += dc[i]);
                acc[4] += c.cpty_lgd * adep * adqc;
                acc[5] += c.cpty_lgd * prev_sb * adep * adqc;
                if dt.val() > 0.0 {
                    let f = dt * inv_n;
                    acc[6] += sp(inp.funding_borrow_spreads, c.funding_borrow_spread, k) * f * s[9];
                    acc[7] += sp(inp.funding_lend_spreads, c.funding_lend_spread, k) * f * s[10];
                    if has_d {
                        acc[8] += sp(inp.im_funding_spreads, c.im_funding_spread, k) * f * s[11];
                    }
                }
                epe.push(s[0] * inv_n);
                ene.push(s[1] * inv_n);
                avg_sc.push(asc);
                avg_sb.push(asb);
                (prev_sc, prev_sb) = (asc, asb);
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
fn group_losses(
    rows: &mut [Vec<f64>],
    groups: usize,
    means: &mut Vec<Vec<f64>>,
    counts: &mut Vec<f64>,
) {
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
            group_losses(&mut rows[..mid], groups / 2, means, counts);
            group_losses(&mut rows[mid..], groups - groups / 2, means, counts);
            return;
        }
    }
    let mut mean = vec![0.0; rows[0].len()];
    for (i, row) in rows.iter().enumerate() {
        for (m, x) in mean.iter_mut().zip(row) {
            *m += (x - *m) / (i + 1) as f64;
        }
    }
    means.push(mean);
    counts.push(rows.len() as f64);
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
    /// The outer values use the LP's bucket potentials on individual paths.
    pub fn unilateral_cva_enclosure(
        &self,
        inp: &DynamicCreditXvaInput<'_>,
        max_groups: usize,
    ) -> Res<CvaDependenceEnclosure> {
        req_inp(max_groups > 0, "max_groups must be positive")?;
        let mut grid = self.cva_loss_grid(inp)?;
        let n = grid.loss.len();
        let (mut means, mut weights) = (Vec::new(), Vec::new());
        group_losses(&mut grid.loss, max_groups.min(n), &mut means, &mut weights);
        for weight in &mut weights {
            *weight /= n as f64;
        }
        let bounds = grid.solve(&weights, &means)?;
        let lower_outer = grid.outer(&bounds.lower.target_potentials, -1.0)?;
        let upper_outer = grid.outer(&bounds.upper.target_potentials, 1.0)?;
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
        check_match(surv, ts, np, Some(0.0), "cpty_survival_cube")?;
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
        for (k, &t) in ts.iter().enumerate() {
            let s = surv.time_slice(0, k);
            let prev = k.checked_sub(1).map(|j| surv.time_slice(0, j));
            let decrement = |p: usize| prev.map_or(1.0, |v| v[p]) - s[p];
            req_inp(
                (0..np)
                    .map(decrement)
                    .all(|d| d >= 0.0 && (t > 0.0 || d == 0.0)),
                "invalid conditional survival",
            )?;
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
    let (mut y0, mut ok) = (a0.clone(), false);
    for _ in 0..32 {
        let yia = gauss_jordan(&y0, &a0)?;
        let mut diff = 0.0_f64;
        for (yr, wr) in y0.iter_mut().zip(&yia) {
            for (yv, &wv) in yr.iter_mut().zip(wr) {
                let yn = 0.5 * (*yv + wv);
                diff = diff.max((yn - *yv).abs());
                *yv = yn;
            }
        }
        if diff < 1e-13 {
            ok = true;
            break;
        }
    }
    req_num(ok, "matrix sqrt did not converge")?;
    if !a.iter().flatten().any(Real::has_nonzero_derivative_lanes) {
        return Ok(y0
            .into_iter()
            .map(|r| r.into_iter().map(T::from_f64).collect())
            .collect());
    }
    // Exact Sylvester IFT lift for Y^2 = A: Y0 dY + dY Y0 = A - Y0^2 (plus 2nd-order term for Dual2).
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
    let k_inv = gauss_jordan(&k_mat, &mat_id::<f64>(m))?;
    let apply_k_inv = |rhs: &[Vec<T>]| -> Vec<Vec<T>> {
        let mut out = vec![vec![T::zero(); n]; n];
        for i in 0..n {
            for j in 0..n {
                let row = &k_inv[i * n + j];
                let mut acc = T::zero();
                for p in 0..n {
                    for q in 0..n {
                        let c = row[p * n + q];
                        if c != 0.0 {
                            acc += rhs[p][q] * c;
                        }
                    }
                }
                out[i][j] = acc;
            }
        }
        out
    };
    let y0_sq = mat_mul(&y0, &y0);
    let res1: Vec<Vec<T>> = (0..n)
        .map(|i| (0..n).map(|j| a[i][j] - y0_sq[i][j]).collect())
        .collect();
    let d1 = apply_k_inv(&res1);
    let mut y: Vec<Vec<T>> = (0..n)
        .map(|i| (0..n).map(|j| T::from_f64(y0[i][j]) + d1[i][j]).collect())
        .collect();
    if T::needs_second_order() {
        let neg_d1_sq: Vec<Vec<T>> = mat_mul(&d1, &d1)
            .into_iter()
            .map(|r| r.into_iter().map(|v| -v).collect())
            .collect();
        let d2 = apply_k_inv(&neg_d1_sq);
        for i in 0..n {
            for j in 0..n {
                y[i][j] += d2[i][j];
            }
        }
    }
    Ok(y)
}

fn exp_scaled_gen<T: Real>(q: &[Vec<T>], t: T) -> Res<Vec<Vec<T>>> {
    let n = q.len();
    let tv = t.val();
    let norm = q
        .iter()
        .map(|r| r.iter().map(|x| (x.val() * tv).abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let s = if norm > 0.25 {
        (norm * 4.0).log2().ceil() as u32
    } else {
        0
    };
    let sc = t * 2.0_f64.powi(-(s as i32));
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
                TransitionHorizonScaling::DiscretePower(n) => Ok((mat_pow(m, *n), None)),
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
            let th = |p: T| {
                let pv = p.val();
                if pv <= 0.0 {
                    T::from_f64(f64::NEG_INFINITY)
                } else if pv >= 1.0 - 1e-15 {
                    T::from_f64(f64::INFINITY)
                } else {
                    inv_norm_cdf(p)
                }
            };
            for i in 0..r {
                let row_sum_raw = m[i].iter().fold(T::zero(), |a, &b| a + b);
                let row_sum = if row_sum_raw.val() > 1e-30 {
                    row_sum_raw
                } else {
                    T::from_f64(1e-30)
                };
                let mut tail = T::zero();
                for j in (0..r).rev() {
                    tail += m[i][j];
                    let ratio = tail / row_sum;
                    let capped = if ratio.val() < 1.0 { ratio } else { T::one() };
                    out[i][j] = th(capped);
                }
            }
            Ok(out)
        })
    }

    pub fn new(config: CreditMigrationConfig<T>) -> Res<Self> {
        TapeScope::rollback_on_err(|| {
            check_conf(config.confidence, 0.0)?;
            req_cfg(config.n_paths > 0, "n_paths must be positive")?;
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
                    let diag =
                        (0..f).all(|i| fc[i].len() == f && (fc[i][i].val() - 1.0).abs() <= 1e-8);
                    req_cfg(
                        f > 0 && !ls.is_empty() && diag,
                        "invalid multi-factor copula",
                    )?;
                    let ch = factor_psd(fc, f, "factor_correlation")?;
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
            let (mut cur_v, mut unch_v, mut ana_v) = (T::zero(), T::zero(), T::zero());
            let (mut ana_mig, mut ana_def) = (T::zero(), T::zero());
            for o in obligors {
                let ok = o.initial_rating < r
                    && o.state_horizon_values.len() == r
                    && o.current_value.all_lanes_finite()
                    && o.state_horizon_values.iter().all(Real::all_lanes_finite);
                req_inp(ok, "invalid obligor specification")?;
                let (r0, v0) = (o.initial_rating, o.state_horizon_values[o.initial_rating]);
                (cur_v, unch_v) = (cur_v + o.current_value, unch_v + v0);
                for st in 0..r {
                    let (p, v) = (self.scaled_transition[r0][st], o.state_horizon_values[st]);
                    ana_v += p * v;
                    *if st == def_st {
                        &mut ana_def
                    } else {
                        &mut ana_mig
                    } += p * (v - v0);
                }
            }
            let (n_paths, n_fac) = (self.config.n_paths, self.factor_cholesky.len());
            let (rng, idio_off) = (PhiloxRng::new(self.config.seed), n_fac.div_ceil(4) as u32);
            let (mut tot_l, mut def_l, mut mig_l) = (
                vec![T::zero(); n_paths],
                vec![T::zero(); n_paths],
                vec![T::zero(); n_paths],
            );
            let mut counts = vec![vec![0usize; r]; n_obl];
            let (mut sv, mut sm, mut sd, mut defs) = (T::zero(), T::zero(), T::zero(), 0usize);
            let (mut sf, mut cf) = (vec![0.0; n_fac], vec![0.0; n_fac]);
            let th_vals: Vec<Vec<f64>> = self
                .thresholds
                .iter()
                .map(|row| row.iter().map(|x| x.val()).collect())
                .collect();
            let st_vals: Vec<Vec<f64>> = self
                .scaled_transition
                .iter()
                .map(|row| row.iter().map(|x| x.val()).collect())
                .collect();
            let anti = self.config.antithetic;
            for idx in 0..n_paths {
                let pid = if anti { idx / 2 } else { idx } as u64;
                let sign = if anti && idx % 2 == 1 { -1.0 } else { 1.0 };
                for (fi, sl) in sf.iter_mut().enumerate() {
                    *sl = sign * rng.normal4(pid, (fi / 4) as u32)[fi % 4];
                }
                for i in 0..n_fac {
                    cf[i] = (0..=i).map(|j| self.factor_cholesky[i][j] * sf[j]).sum();
                }
                let (mut pv, mut mp, mut dp) = (T::zero(), T::zero(), T::zero());
                for (i, o) in obligors.iter().enumerate() {
                    let eps = sign * rng.normal4(pid, idio_off + (i / 4) as u32)[i % 4];
                    let z = dot(&self.obligor_loadings[i], &cf) + self.idiosyncratic_vols[i] * eps;
                    let r0 = o.initial_rating;
                    let term = map_latent(z, &th_vals[r0], &st_vals[r0]);
                    counts[i][term] += 1;
                    defs += usize::from(term == def_st);
                    let (vt, vb) = (o.state_horizon_values[term], o.state_horizon_values[r0]);
                    pv += vt;
                    *if term == def_st { &mut dp } else { &mut mp } += vt - vb;
                }
                (tot_l[idx], def_l[idx], mig_l[idx]) = (cur_v - pv, -dp, -mp);
                (sv, sm, sd) = (sv + pv, sm + mp, sd + dp);
            }
            let inv_n = 1.0 / n_paths as f64;
            let exp_v = sv * inv_n;
            let (credit_var, credit_es) = emp_var_es(&tot_l, self.config.confidence);
            let (def_var, def_es) = emp_var_es(&def_l, self.config.confidence);
            let (mig_var, mig_es) = emp_var_es(&mig_l, self.config.confidence);
            let exp_loss = cur_v - exp_v;
            let var_v = tot_l.iter().fold(T::zero(), |acc, &l| {
                let d = l - exp_loss;
                acc + d * d
            }) * inv_n;
            let portfolio_value_std = if var_v.val() > 0.0 {
                var_v.sqrt()
            } else {
                T::zero()
            };
            let freqs = counts
                .into_iter()
                .map(|c| c.into_iter().map(|v| v as f64 * inv_n).collect())
                .collect();
            let rep = CreditMigrationReport {
                scaled_transition_matrix: self.scaled_transition.clone(),
                ordered_probit_thresholds: self.thresholds.clone(),
                current_portfolio_value: cur_v,
                unchanged_rating_horizon_value: unch_v,
                expected_portfolio_value: exp_v,
                analytical_expected_portfolio_value: ana_v,
                expected_total_pnl: exp_v - cur_v,
                expected_carry_pnl: unch_v - cur_v,
                expected_mtm_migration_pnl: sm * inv_n,
                expected_default_only_pnl: sd * inv_n,
                analytical_expected_mtm_migration_pnl: ana_mig,
                analytical_expected_default_only_pnl: ana_def,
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
                empirical_default_rate: defs as f64 / (n_paths * n_obl) as f64,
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

fn map_latent(z: f64, th: &[f64], p: &[f64]) -> usize {
    (0..p.len())
        .rev()
        .find(|&s| p[s] > 0.0 && z <= th[s])
        .unwrap_or_else(|| p.iter().position(|&v| v > 0.0).unwrap_or(0))
}
