//! Coupled double-boundary negative-rate American put solver (`q < r < 0`)
//! following Andersen & Lake (2021).
//!
//! For `q < r < 0`, immediate exercise is optimal on `[B_l(tau), B_u(tau)]`
//! with `B_l(0^+) = (r/q) K` and `B_u(0^+) = K`, collapsing at a finite
//! critical horizon `tau*` beyond which early exercise is never optimal.

use super::{
    BoundaryRepresentation, EngineCore, PutCoreOutput, QdAmericanError, QdPlusConfig,
    QdQuadratureKind, ResolvedFpScheme, barycentric_eval, chebyshev_second_kind_nodes_and_weights,
    close_enough_ql, d_pair, smooth_ddr, tanh_sinh_unit_interval,
};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Real, TapeScope, try_ift_lift_1d};
use ql_math::quadrature::gauss_legendre;
use std::f64::consts::{FRAC_PI_2, PI};

use QdAmericanError as E;
type Res<X> = Result<X, QdAmericanError>;

#[derive(Clone, Copy)]
struct DbParams<T: Real> {
    r: T,
    q: T,
    vol: T,
}

impl<T: Real> DbParams<T> {
    #[inline]
    fn new(r: T, q: T, vol: T) -> Self {
        Self { r, q, vol }
    }
    #[inline]
    fn f64(self) -> DbParams<f64> {
        DbParams::new(self.r.val(), self.q.val(), self.vol.val())
    }
    #[inline]
    fn dual<const N: usize>(self) -> DbParams<Dual<N>> {
        DbParams::new(
            Dual::from_f64(self.r.val()),
            Dual::from_f64(self.q.val()),
            Dual::from_f64(self.vol.val()),
        )
    }
}

/// Double-boundary Chebyshev representation for a negative-rate American put (`q < r < 0`).
#[derive(Clone, Debug, PartialEq)]
pub(super) struct DoubleBoundaryPutRepr<T: Real> {
    pub strike: T,
    pub lower_terminal: T,
    pub effective_horizon: T,
    pub critical_horizon: Option<T>,
    pub nodes: Vec<f64>,
    pub weights: Vec<f64>,
    pub log_bu_nodes: Vec<T>,
    pub log_bl_nodes: Vec<T>,
}

impl<T: Real> DoubleBoundaryPutRepr<T> {
    fn tau_nodes(&self) -> Vec<T> {
        self.nodes
            .iter()
            .map(|&z| self.effective_horizon * (0.25 * (1.0 + z) * (1.0 + z)))
            .collect()
    }

    fn end_pair(&self) -> (T, T) {
        let last = self.log_bu_nodes.len() - 1;
        (
            self.strike * self.log_bl_nodes[last].exp(),
            self.strike * self.log_bu_nodes[last].exp(),
        )
    }

    /// Evaluates `(B_l(tau), B_u(tau))` at `tau >= 0`; returns `None` if `tau > tau*`.
    pub(super) fn boundary_pair_at_tau(&self, tau: T) -> Option<(T, T)> {
        let tv = tau.val();
        if !tau.all_lanes_finite() || tv < 0.0 {
            return None;
        }
        if tv <= 0.0 || self.effective_horizon.val() <= 0.0 {
            return Some((self.lower_terminal, self.strike));
        }
        if self.critical_horizon.is_some_and(|ts| tv > ts.val()) {
            return None;
        }
        let ratio = (tau / self.effective_horizon).min_val(T::one());
        if ratio.val() >= 1.0 - 1e-15 {
            return Some(self.end_pair());
        }
        let z = ratio.sqrt() * 2.0 - 1.0;
        let eval =
            |vals: &[T]| self.strike * barycentric_eval(&self.nodes, &self.weights, vals, z).exp();
        Some((eval(&self.log_bl_nodes), eval(&self.log_bu_nodes)))
    }
}

/// QD+ double-boundary residual in dimensionless `x = S / K`.
/// `sign = -1.0` selects the upper boundary (`lambda_- < 0`), `+1.0` the lower (`lambda_+ > 0`).
#[inline]
fn qd_plus_db_residual<T: Real>(x: T, p: DbParams<T>, tau: T, sign: f64) -> T {
    let sig2 = p.vol * p.vol;
    let v = p.vol * tau.sqrt();
    let (dr, dq, ddr) = ((-p.r * tau).exp(), (-p.q * tau).exp(), smooth_ddr(p.r, tau));
    let om1 = (p.r - p.q) * 2.0 / sig2 - 1.0;
    let disc = (om1 * om1 + ddr * 8.0 / sig2).sqrt();
    let lam = (-om1 + disc * sign) * 0.5;
    let lam_p = ddr * ddr * (-2.0 * sign) / (sig2 * disc);
    let denom = lam * 2.0 + om1;
    let alpha = dr * 2.0 / (sig2 * denom);
    let beta = alpha * (ddr + lam_p / denom) - lam;
    let (dp, dm) = d_pair(p.vol, p.r, p.q, tau, x);
    let (pndp, pndm) = ((-dp).norm_cdf(), (-dm).norm_cdf());
    let npv = dr * pndm - x * dq * pndp;
    let theta = p.r * dr * pndm - p.q * x * dq * pndp - sig2 * x / (v * 2.0) * dq * dp.norm_pdf();
    (T::one() - dq * pndp) * x - beta * (T::one() - x - npv) + alpha * theta / dr
}

fn any_ad<T: Real>(xs: &[T]) -> bool {
    xs.iter().any(|x| x.has_nonzero_derivative_lanes())
}

fn qd_plus_db_jet(x: f64, p: DbParams<f64>, tau: f64, sign: f64) -> (f64, f64) {
    let r = qd_plus_db_residual(
        Dual::<1>::new(x, 0),
        p.dual::<1>(),
        Dual::from_f64(tau),
        sign,
    );
    (r.val, r.d[0])
}

fn qd_plus_2x2(b: f64, t: f64, p: DbParams<f64>) -> (Dual<2>, Dual<2>) {
    let (pd, xd, td) = (p.dual::<2>(), Dual::<2>::new(b, 0), Dual::<2>::new(t, 1));
    (
        qd_plus_db_residual(xd, pd, td, -1.0),
        qd_plus_db_residual(xd, pd, td, 1.0),
    )
}

#[inline]
fn has_perpetual_open_band(p: DbParams<f64>) -> bool {
    let s2 = p.vol * p.vol;
    let om1 = 2.0 * (p.r - p.q) / s2 - 1.0;
    om1 > 0.0 && (om1 * om1 + 8.0 * p.r / s2) >= 0.0
}

#[inline]
fn d_pair_log<T: Real>(vol: T, rate: T, div_yield: T, t: T, log_ratio: T) -> (T, T) {
    let v = vol * t.sqrt();
    let dp = (log_ratio + (rate - div_yield) * t) / v + v * 0.5;
    (dp, dp - v)
}

fn find_qd_plus_db_root(p: DbParams<f64>, tau: f64, sign: f64, eps: f64) -> Option<f64> {
    let b0 = p.r / p.q;
    if tau <= 1e-15 {
        return Some(if sign < 0.0 { 1.0 } else { b0 });
    }
    let (mut lo_b, hi_b) = (b0 * (1.0 + 1e-12), 1.0 - 1e-12);
    if lo_b >= hi_b {
        return None;
    }
    let mut steps = 48usize;
    if sign > 0.0
        && has_perpetual_open_band(p)
        && qd_plus_db_residual(lo_b, p, tau, 1.0) > 0.0
        && qd_plus_db_residual(lo_b, p, tau, -1.0) < 0.0
    {
        lo_b = 0.25 * b0;
        steps = 64;
    }
    let (l_lo, l_hi) = (lo_b.ln(), hi_b.ln());
    let (mut px, mut pf) = (lo_b, qd_plus_db_residual(lo_b, p, tau, sign));
    let mut bracket = None;
    for k in 1..=steps {
        let x = (l_lo + (l_hi - l_lo) * (k as f64) / (steps as f64)).exp();
        let fx = qd_plus_db_residual(x, p, tau, sign);
        if !fx.is_finite() || !pf.is_finite() {
            return None;
        }
        if fx == 0.0 {
            return Some(x);
        }
        if pf * fx <= 0.0 {
            bracket = Some((px, pf, x));
            if sign > 0.0 {
                break;
            }
        }
        (px, pf) = (x, fx);
    }
    let (mut a, mut fa, mut b) = bracket?;
    let (tol, mut x) = (eps.clamp(1e-13, 1e-6), 0.5 * (a + b));
    for _ in 0..80 {
        let (fx, dfx) = qd_plus_db_jet(x, p, tau, sign);
        if !fx.is_finite() {
            return None;
        }
        if fx.abs() <= 1e-14 || (b - a).abs() <= tol * x.max(1e-6) {
            return Some(x);
        }
        if fa * fx <= 0.0 {
            b = x;
        } else {
            (a, fa) = (x, fx);
        }
        let mid = 0.5 * (a + b);
        let cand = if dfx.is_finite() && dfx.abs() > 1e-14 {
            x - fx / dfx
        } else {
            mid
        };
        x = if cand > a && cand < b { cand } else { mid };
    }
    Some(x)
}

fn qd_plus_db_pair(p: DbParams<f64>, tau: f64, eps: f64) -> Option<(f64, f64)> {
    let bl = find_qd_plus_db_root(p, tau, 1.0, eps)?;
    let bu = find_qd_plus_db_root(p, tau, -1.0, eps)?;
    (bl < bu).then_some((bl, bu))
}

// Keep the initial guess inside the terminal exercise band even when r and q
// nearly coincide. The solver's residual tolerances are independent of this pad.
fn intersection_guess(value: f64, b0: f64, pad: f64) -> f64 {
    let pad = pad.min(0.25 * (1.0 - b0));
    value.clamp(b0 * (1.0 + pad), 1.0 - pad)
}

fn find_qd_plus_intersection(p: DbParams<f64>, eps: f64) -> Option<(f64, f64)> {
    let b0 = p.r / p.q;
    let gap = |tau: f64| -> Option<(f64, f64)> {
        let bl = find_qd_plus_db_root(p, tau, 1.0, eps)?;
        let bu = find_qd_plus_db_root(p, tau, -1.0, eps)?;
        Some((bu - bl, 0.5 * (bl + bu)))
    };
    let (mut lo, mut b_mid) = (
        (b0.ln().abs() / p.vol.max(1e-4)).powi(2).clamp(1e-4, 1e3),
        0.5 * (b0 + 1.0),
    );
    while !gap(lo).is_some_and(|(g, _)| g > 0.0) {
        lo *= 0.25;
        if lo < 1e-10 {
            return None;
        }
    }
    let mut hi = lo * 2.0;
    while gap(hi).is_some_and(|(g, _)| g > 0.0) {
        (lo, hi) = (hi, hi * 2.0);
        if hi > 1e6 {
            return None;
        }
    }
    for _ in 0..70 {
        let mid = 0.5 * (lo + hi);
        match gap(mid) {
            Some((g, bm)) if g > 0.0 => (lo, b_mid) = (mid, bm),
            Some((_, bm)) => (hi, b_mid) = (mid, bm),
            None => hi = mid,
        }
        if (hi - lo) <= 1e-12 * mid.max(1e-6) {
            break;
        }
    }
    let (mut b_s, mut t_s) = (intersection_guess(b_mid, b0, 1e-9), 0.5 * (lo + hi));
    for _ in 0..12 {
        let (fu, fl) = qd_plus_2x2(b_s, t_s, p);
        let det = fu.d[0] * fl.d[1] - fu.d[1] * fl.d[0];
        if fu.val.abs().max(fl.val.abs()) < 1e-13 || !det.is_finite() || det.abs() < 1e-18 {
            break;
        }
        let nb = b_s - (fl.d[1] * fu.val - fu.d[1] * fl.val) / det;
        let nt = t_s - (-fl.d[0] * fu.val + fu.d[0] * fl.val) / det;
        if !(b0 < nb && nb < 1.0 && nt > 0.0 && nb.is_finite() && nt.is_finite()) {
            break;
        }
        (b_s, t_s) = (nb, nt);
    }
    Some((t_s, b_s))
}

struct VolterraQuadPoint {
    u_frac: f64,
    m_frac: f64,
    du_coeff: f64,
    du_sqrt_m_coeff: f64,
    bary: Vec<f64>,
}

/// Precomputed constant collocation weights for `tau(z) = T_eff * ((1 + z) / 2)^2`.
struct CollocationCache {
    m: usize,
    nodes: Vec<f64>,
    weights: Vec<f64>,
    tau_frac: Vec<f64>,
    quad_rows: Vec<Vec<VolterraQuadPoint>>,
}

impl CollocationCache {
    fn new(m: usize, gl_order: usize) -> Self {
        let (nodes, weights) = chebyshev_second_kind_nodes_and_weights(m + 1);
        let s_nodes: Vec<f64> = nodes.iter().map(|&z| 0.5 * (1.0 + z)).collect();
        let tau_frac: Vec<f64> = s_nodes.iter().map(|&s| s * s).collect();
        let rule = gauss_legendre(gl_order);
        let mut quad_rows = Vec::with_capacity(m);
        for &si in &s_nodes[1..] {
            let mut row = Vec::with_capacity(gl_order);
            for (&yi, &wi) in rule.nodes().iter().zip(rule.weights()) {
                let (st, ct) = (FRAC_PI_2 * 0.5 * (1.0 + yi)).sin_cos();
                let z = (2.0 * si * st - 1.0).clamp(-1.0, 1.0);
                let mut bary = vec![0.0; nodes.len()];
                if let Some(idx) = nodes.iter().position(|&xi| (z - xi).abs() <= 1e-14) {
                    bary[idx] = 1.0;
                } else {
                    let mut den = 0.0;
                    for (o, (&xi, &w)) in bary.iter_mut().zip(nodes.iter().zip(&weights)) {
                        *o = w / (z - xi);
                        den += *o;
                    }
                    bary.iter_mut().for_each(|v| *v /= den);
                }
                row.push(VolterraQuadPoint {
                    u_frac: st * st,
                    m_frac: ct * ct,
                    du_coeff: wi * FRAC_PI_2 * st * ct,
                    du_sqrt_m_coeff: wi * FRAC_PI_2 * st,
                    bary,
                });
            }
            quad_rows.push(row);
        }
        Self {
            m,
            nodes,
            weights,
            tau_frac,
            quad_rows,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn node_res<T: Real>(
        &self,
        idx: usize,
        tau: T,
        log_x: T,
        lu: &[T],
        ll: &[T],
        p: DbParams<T>,
    ) -> (T, T) {
        let x = log_x.exp();
        let (st, iv) = (tau.sqrt(), T::one() / p.vol);
        let v = p.vol * st;
        let (mut inb, mut idb, mut ina, mut ida) = (T::zero(), T::zero(), T::zero(), T::zero());
        for qp in &self.quad_rows[idx - 1] {
            let (u, m) = (tau * qp.u_frac, tau * qp.m_frac);
            let (mut lbu, mut lbl) = (T::zero(), T::zero());
            for (j, &w) in qp.bary.iter().enumerate() {
                if w != 0.0 {
                    lbu += lu[j] * w;
                    lbl += ll[j] * w;
                }
            }
            let (dpu, dmu) = d_pair_log(p.vol, p.r, p.q, m, log_x - lbu);
            let (dpl, dml) = d_pair_log(p.vol, p.r, p.q, m, log_x - lbl);
            let (er, eq) = ((p.r * u).exp(), (p.q * u).exp());
            let cdf_p = dpu.norm_cdf() + (-dpl).norm_cdf();
            let (w_du, w_sm) = (tau * qp.du_coeff, st * qp.du_sqrt_m_coeff * iv);
            inb += er * w_du * (dmu.norm_cdf() + (-dml).norm_cdf());
            idb += eq * w_du * cdf_p;
            ina += er * w_sm * (dmu.norm_pdf() - dml.norm_pdf());
            ida += eq * (w_du * cdf_p + w_sm * (dpu.norm_pdf() - dpl.norm_pdf()));
        }
        let (dpk, dmk) = d_pair_log(p.vol, p.r, p.q, tau, log_x);
        let na = dmk.norm_pdf() / v + p.r * ina;
        let da = dpk.norm_cdf() + dpk.norm_pdf() / v + p.q * ida;
        let (ert, eqt) = ((-p.r * tau).exp(), (-p.q * tau).exp());
        let v_vm = eqt * x * (dpk.norm_cdf() + p.q * idb) - ert * (dmk.norm_cdf() + p.r * inb);
        (v_vm, eqt * x * da - ert * na)
    }
}

fn unpack_state<T: Real>(
    y: &[T],
    m: usize,
    log_b0: T,
    expiry: T,
    free_horizon: bool,
) -> (Vec<T>, Vec<T>, T) {
    let (mut lu, mut ll) = (Vec::with_capacity(m + 1), Vec::with_capacity(m + 1));
    lu.push(T::zero());
    ll.push(log_b0);
    if free_horizon {
        lu.extend_from_slice(&y[0..(m - 1)]);
        lu.push(y[2 * m - 2]);
        ll.extend_from_slice(&y[(m - 1)..(2 * m - 2)]);
        ll.push(y[2 * m - 2]);
        (lu, ll, y[2 * m - 1].exp())
    } else {
        lu.extend_from_slice(&y[0..m]);
        ll.extend_from_slice(&y[m..(2 * m)]);
        (lu, ll, expiry)
    }
}

fn eval_coupled_residual<T: Real>(
    cache: &CollocationCache,
    y: &[T],
    p: DbParams<T>,
    expiry: T,
    free_horizon: bool,
) -> Vec<T> {
    let m = cache.m;
    let (lu, ll, t_eff) = unpack_state(y, m, (p.r / p.q).ln(), expiry, free_horizon);
    let n_pair = if free_horizon { m - 1 } else { m };
    let mut res = vec![T::zero(); 2 * m];
    for i in 1..=n_pair {
        let tau = t_eff * cache.tau_frac[i];
        let (vmu, spu) = cache.node_res(i, tau, lu[i], &lu, &ll, p);
        let (vml, spl) = cache.node_res(i, tau, ll[i], &lu, &ll, p);
        res[i - 1] = vmu + spu * 0.25;
        res[n_pair + i - 1] = vml - spl * 0.25;
    }
    if free_horizon {
        (res[2 * m - 2], res[2 * m - 1]) = cache.node_res(m, t_eff, lu[m], &lu, &ll, p);
    }
    res
}

fn eval_coupled_jacobian_f64(
    cache: &CollocationCache,
    y: &[f64],
    p: DbParams<f64>,
    expiry: f64,
    free_horizon: bool,
) -> (Vec<f64>, DMatrix<f64>) {
    let dim = y.len();
    let (mut f0, mut jac) = (vec![0.0; dim], DMatrix::<f64>::zeros(dim, dim));
    let (pd, td) = (p.dual::<8>(), Dual::<8>::from_f64(expiry));
    for base in (0..dim).step_by(8) {
        let mut yd: Vec<Dual<8>> = y.iter().map(|&v| Dual::from_f64(v)).collect();
        let width = (dim - base).min(8);
        for (lane, slot) in yd[base..(base + width)].iter_mut().enumerate() {
            slot.d[lane] = 1.0;
        }
        let out = eval_coupled_residual(cache, &yd, pd, td, free_horizon);
        if base == 0 {
            f0.iter_mut().zip(&out).for_each(|(dst, o)| *dst = o.val);
        }
        for i in 0..dim {
            for lane in 0..width {
                jac[(i, base + lane)] = out[i].d[lane];
            }
        }
    }
    (f0, jac)
}

fn norm2(xs: &[f64]) -> f64 {
    xs.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn solve_lu_svd<C: nalgebra::Dim>(
    jac: &DMatrix<f64>,
    rhs: &nalgebra::OMatrix<f64, nalgebra::Dyn, C>,
) -> Res<nalgebra::OMatrix<f64, nalgebra::Dyn, C>>
where
    nalgebra::DefaultAllocator: nalgebra::allocator::Allocator<nalgebra::Dyn, C>,
{
    if jac.iter().any(|x| !x.is_finite()) {
        return Err(E::NumericalFailure("non-finite double-boundary Jacobian"));
    }
    let ok = |x: &nalgebra::OMatrix<f64, nalgebra::Dyn, C>| x.iter().all(|v| v.is_finite());
    jac.clone()
        .lu()
        .solve(rhs)
        .filter(ok)
        .or_else(|| {
            jac.clone()
                .svd(true, true)
                .solve(rhs, 1e-12)
                .ok()
                .filter(ok)
        })
        .ok_or(E::NumericalFailure("singular double-boundary Jacobian"))
}

fn valid_state(y: &[f64], log_b0: f64, free_horizon: bool) -> bool {
    if y.iter().any(|x| !x.is_finite()) {
        return false;
    }
    let m = y.len() / 2;
    let n_pair = if free_horizon {
        if !(log_b0..0.0).contains(&y[2 * m - 2]) || !(-18.0..12.0).contains(&y[2 * m - 1]) {
            return false;
        }
        m - 1
    } else {
        m
    };
    (0..n_pair).all(|i| log_b0 < y[n_pair + i] && y[n_pair + i] < y[i] && y[i] < 0.0)
}

fn max_feasible_step(y: &[f64], d: &[f64], log_b0: f64, free_horizon: bool) -> f64 {
    let (m, mut s) = (y.len() / 2, 1.0_f64);
    let cap_box = |s: &mut f64, v: f64, dv: f64| {
        if dv > 0.0 {
            *s = s.min(0.9 * -v / dv);
        } else if dv < 0.0 {
            *s = s.min(0.9 * (log_b0 - v) / dv);
        }
    };
    let n_pair = if free_horizon {
        cap_box(&mut s, y[2 * m - 2], d[2 * m - 2]);
        if d[2 * m - 1].abs() > 1.5 {
            s = s.min(1.5 / d[2 * m - 1].abs());
        }
        m - 1
    } else {
        m
    };
    for i in 0..n_pair {
        let (u, du, l, dl) = (y[i], d[i], y[n_pair + i], d[n_pair + i]);
        cap_box(&mut s, u, du);
        cap_box(&mut s, l, dl);
        if dl > du {
            s = s.min(0.9 * (u - l) / (dl - du));
        }
    }
    s.clamp(1e-8, 1.0)
}

fn solve_coupled_newton(
    cache: &CollocationCache,
    mut y: Vec<f64>,
    p: DbParams<f64>,
    expiry: f64,
    free_horizon: bool,
    max_iter: usize,
) -> Res<(Vec<f64>, DMatrix<f64>)> {
    let log_b0 = (p.r / p.q).ln();
    for _ in 0..max_iter {
        let (f0, jac) = eval_coupled_jacobian_f64(cache, &y, p, expiry, free_horizon);
        let norm0 = norm2(&f0);
        if !norm0.is_finite() {
            return Err(E::NumericalFailure("non-finite double-boundary residual"));
        }
        if norm0 < 1e-11 {
            return Ok((y, jac));
        }
        let delta = solve_lu_svd(
            &jac,
            &DVector::from_iterator(f0.len(), f0.iter().map(|&v| -v)),
        )?;
        let mut step = max_feasible_step(&y, delta.as_slice(), log_b0, free_horizon);
        let mut accepted = false;
        for _ in 0..18 {
            let cand: Vec<f64> = y.iter().zip(&delta).map(|(&a, &d)| a + step * d).collect();
            if valid_state(&cand, log_b0, free_horizon) {
                let nc = norm2(&eval_coupled_residual(
                    cache,
                    &cand,
                    p,
                    expiry,
                    free_horizon,
                ));
                if nc.is_finite() && (nc < (1.0 - 1e-4 * step) * norm0 || step < 1e-5) {
                    (y, accepted) = (cand, true);
                    break;
                }
            }
            step *= 0.5;
        }
        if !accepted {
            return Err(E::NumericalFailure("double-boundary line search failed"));
        }
    }
    let (f_end, jac) = eval_coupled_jacobian_f64(cache, &y, p, expiry, free_horizon);
    (norm2(&f_end) < 1e-7 && valid_state(&y, log_b0, free_horizon))
        .then_some((y, jac))
        .ok_or(E::NumericalFailure(
            "double-boundary Newton did not converge",
        ))
}

/// Exact 1st-order (`Dual`/`TapeVar`) and 2nd-order (`Dual2`) coupled `2M`-node IFT lift.
fn ift_lift_coupled_vector<T: Real>(
    cache: &CollocationCache,
    y_star: &[f64],
    jac: &DMatrix<f64>,
    p: DbParams<T>,
    expiry: T,
    free_horizon: bool,
) -> Res<Vec<T>> {
    if !any_ad(&[p.r, p.q, p.vol, expiry]) {
        return Ok(y_star.iter().map(|&v| T::from_f64(v)).collect());
    }
    let inv_jac = solve_lu_svd(jac, &DMatrix::<f64>::identity(jac.nrows(), jac.ncols()))?;
    let dim = y_star.len();
    let lift_step = |base: &[T]| -> Res<Vec<T>> {
        let r_vec = eval_coupled_residual(cache, base, p, expiry, free_horizon);
        if r_vec.iter().any(|x| !x.all_lanes_finite()) {
            return Err(E::NumericalFailure("non-finite AD residual in IFT lift"));
        }
        let next: Vec<T> = (0..dim)
            .map(|i| {
                let mut dy = T::zero();
                for (j, &rj) in r_vec.iter().enumerate() {
                    if inv_jac[(i, j)] != 0.0 {
                        dy -= rj * inv_jac[(i, j)];
                    }
                }
                base[i] + (dy - T::from_f64(dy.val()))
            })
            .collect();
        if next.iter().any(|x| !x.all_lanes_finite()) {
            return Err(E::NumericalFailure("non-finite double-boundary IFT lift"));
        }
        Ok(next)
    };
    let y1 = lift_step(&y_star.iter().map(|&v| T::from_f64(v)).collect::<Vec<_>>())?;
    if T::needs_second_order() {
        lift_step(&y1)
    } else {
        Ok(y1)
    }
}

fn init_fixed_horizon_guess(
    cache: &CollocationCache,
    p: DbParams<f64>,
    expiry: f64,
) -> Option<Vec<f64>> {
    let (m, b0) = (cache.m, p.r / p.q);
    let margin = (p.vol * p.vol * expiry).clamp(1e-13, 1e-6);
    let bl_lo = b0 * (1.0 + margin);
    let mut y = vec![0.0; 2 * m];
    for i in 1..=m {
        let (bl_raw, bu) = qd_plus_db_pair(p, expiry * cache.tau_frac[i], 1e-8)?;
        let bl_hi = bu * (1.0 - margin);
        if !(bl_lo < bl_hi && bu < 1.0) {
            return None;
        }
        let bl = bl_raw.clamp(bl_lo, bl_hi);
        if !(b0 < bl && bl < bu && bu < 1.0) {
            return None;
        }
        (y[i - 1], y[m + i - 1]) = (bu.ln(), bl.ln());
    }
    Some(y)
}

fn init_free_horizon_guess(
    cache: &CollocationCache,
    p: DbParams<f64>,
    use_qd_plus: bool,
) -> Vec<f64> {
    let (m, b0) = (cache.m, p.r / p.q);
    let log_b0 = b0.ln();
    let fallback = (
        (b0.ln().abs() / (p.vol * 1.6)).powi(2).clamp(1e-3, 1e2),
        b0.powf(0.7),
    );
    let (ts0, bs0) = if use_qd_plus {
        find_qd_plus_intersection(p, 1e-8).unwrap_or(fallback)
    } else {
        fallback
    };
    let ln_bs = intersection_guess(bs0, b0, 1e-5).ln();
    let mut y = vec![0.0; 2 * m];
    for i in 1..m {
        let s = cache.tau_frac[i].sqrt();
        y[i - 1] = ln_bs * s;
        y[m - 1 + i - 1] = log_b0 + (ln_bs - log_b0) * s;
    }
    y[2 * m - 2] = ln_bs;
    y[2 * m - 1] = ts0.max(1e-8).ln();
    y
}

fn integrate_double_boundary_eep<T: Real>(
    spot: T,
    strike: T,
    p: DbParams<T>,
    expiry: T,
    repr: &DoubleBoundaryPutRepr<T>,
    quad: QdQuadratureKind,
) -> T {
    let (t_eff, is_full) = (repr.effective_horizon, repr.critical_horizon.is_none());
    let integrand = |s: f64, one_minus_s: f64| -> T {
        let (st, ct) = ((FRAC_PI_2 * s).sin(), (FRAC_PI_2 * one_minus_s).sin());
        let u = t_eff * (st * st);
        let m = if is_full {
            expiry * (ct * ct)
        } else {
            expiry - u
        };
        let jac = t_eff * (PI * st * ct);
        if jac.val() <= 0.0 {
            return T::zero();
        }
        let zc = T::from_f64(2.0 * st - 1.0);
        let eval_b = |v: &[T]| strike * barycentric_eval(&repr.nodes, &repr.weights, v, zc).exp();
        let (bl, bu) = (eval_b(&repr.log_bl_nodes), eval_b(&repr.log_bu_nodes));
        let (dr, dq) = ((-p.r * m).exp(), (-p.q * m).exp());
        if m.val() > 0.0 && (p.vol * m.sqrt()).val() >= f64::EPSILON {
            let (dpu, dmu) = d_pair(p.vol, p.r, p.q, m, spot / bu);
            let (dpl, dml) = d_pair(p.vol, p.r, p.q, m, spot / bl);
            jac * (p.r * strike * dr * (dml.norm_cdf() - dmu.norm_cdf())
                - p.q * spot * dq * (dpl.norm_cdf() - dpu.norm_cdf()))
        } else if spot.val() > bl.val() && spot.val() < bu.val() {
            jac * (p.r * strike * dr - p.q * spot * dq)
        } else if close_enough_ql(spot.val(), bl.val()) || close_enough_ql(spot.val(), bu.val()) {
            jac * (p.r * strike * dr - p.q * spot * dq) * 0.5
        } else {
            T::zero()
        }
    };
    match quad {
        QdQuadratureKind::Legendre(order) => {
            let rule = gauss_legendre(order.max(32));
            rule.nodes()
                .iter()
                .zip(rule.weights())
                .fold(T::zero(), |acc, (&xi, &wi)| {
                    acc + integrand(0.5 * (1.0 + xi), 0.5 * (1.0 - xi)) * (0.5 * wi)
                })
        }
        QdQuadratureKind::TanhSinh(eps) => tanh_sinh_unit_interval(eps, integrand),
    }
}

fn lift_qd_plus_db_root<T: Real>(root: f64, p: DbParams<T>, tau: T, sign: f64) -> Res<T> {
    if !any_ad(&[p.r, p.q, p.vol, tau]) {
        return Ok(T::from_f64(root));
    }
    let pf = p.f64();
    // The lower root can be smaller than the absolute step floor near r = 0.
    let eps = (1e-6 * root).max(1e-9).min(0.25 * root);
    if eps <= 0.0 {
        return Err(E::NumericalFailure("unrepresentable QD+ root perturbation"));
    }
    let (_, dfx) = qd_plus_db_jet(root, pf, tau.val(), sign);
    let fxx = (qd_plus_db_jet(root + eps, pf, tau.val(), sign).1
        - qd_plus_db_jet(root - eps, pf, tau.val(), sign).1)
        / (2.0 * eps);
    let fx_t = (qd_plus_db_residual(T::from_f64(root + eps), p, tau, sign)
        - qd_plus_db_residual(T::from_f64(root - eps), p, tau, sign))
        / (2.0 * eps);
    if dfx.abs() > 1e-13 && fxx.is_finite() && fx_t.all_lanes_finite() {
        try_ift_lift_1d(root, |x| qd_plus_db_residual(x, p, tau, sign), fx_t, fxx)
            .map_err(|_| E::NumericalFailure("singular QD+ double-boundary IFT"))
    } else {
        Ok(T::from_f64(root))
    }
}

fn lift_qd_plus_intersection<T: Real>(b_star: f64, t_star: f64, p: DbParams<T>) -> Res<(T, T)> {
    if !any_ad(&[p.r, p.q, p.vol]) {
        return Ok((T::from_f64(b_star), T::from_f64(t_star)));
    }
    let (fu, fl) = qd_plus_2x2(b_star, t_star, p.f64());
    let det = fu.d[0] * fl.d[1] - fu.d[1] * fl.d[0];
    if !det.is_finite() || det.abs() < 1e-16 {
        return Err(E::NumericalFailure("singular QD+ intersection Jacobian"));
    }
    let (i00, i01, i10, i11) = (fl.d[1] / det, -fu.d[1] / det, -fl.d[0] / det, fu.d[0] / det);
    let step = |xb: T, tt: T| -> (T, T) {
        let ru = qd_plus_db_residual(xb, p, tt, -1.0);
        let rl = qd_plus_db_residual(xb, p, tt, 1.0);
        let (db, dt) = (-(ru * i00 + rl * i01), -(ru * i10 + rl * i11));
        (
            xb + (db - T::from_f64(db.val())),
            tt + (dt - T::from_f64(dt.val())),
        )
    };
    let (b1, t1) = step(T::from_f64(b_star), T::from_f64(t_star));
    let (bo, to) = if T::needs_second_order() {
        step(b1, t1)
    } else {
        (b1, t1)
    };
    (bo.all_lanes_finite() && to.all_lanes_finite())
        .then_some((bo, to))
        .ok_or(E::NumericalFailure("non-finite QD+ intersection IFT lift"))
}

fn solve_double_boundary_qd_plus<T: Real>(
    strike: T,
    p: DbParams<T>,
    expiry: T,
    cfg: QdPlusConfig,
) -> Res<DoubleBoundaryPutRepr<T>> {
    let (pf, t_exp, n_pts) = (p.f64(), expiry.val(), cfg.interpolation_points.max(6));
    let (nodes, weights) = chebyshev_second_kind_nodes_and_weights(n_pts);
    let log_b0 = (p.r / p.q).ln();
    let (t_eff, crit_horizon, b_star_opt) = if qd_plus_db_pair(pf, t_exp, cfg.eps).is_some() {
        (expiry, None, None)
    } else {
        let (ts_f, bs_f) = find_qd_plus_intersection(pf, cfg.eps)
            .ok_or(E::NumericalFailure("failed to locate QD+ intersection"))?;
        let (bs_t, ts_t) = lift_qd_plus_intersection(bs_f, ts_f, p)?;
        if ts_f <= t_exp {
            (ts_t, Some(ts_t), Some(bs_t))
        } else {
            (expiry, None, None)
        }
    };
    let (mut log_bu, mut log_bl) = (vec![], vec![]);
    for (idx, &z) in nodes.iter().enumerate() {
        let frac = 0.25 * (1.0 + z) * (1.0 + z);
        let tau = t_eff * frac;
        if idx == 0 || frac < f64::EPSILON {
            log_bu.push(T::zero());
            log_bl.push(log_b0);
        } else if idx + 1 == n_pts
            && let Some(bs) = b_star_opt
        {
            let ln_bs = bs.ln();
            log_bu.push(ln_bs);
            log_bl.push(ln_bs);
        } else {
            let (bl_f, bu_f) = qd_plus_db_pair(pf, tau.val(), cfg.eps)
                .ok_or(E::NumericalFailure("failed to bracket QD+ roots"))?;
            log_bu.push(lift_qd_plus_db_root(bu_f, p, tau, -1.0)?.ln());
            log_bl.push(lift_qd_plus_db_root(bl_f, p, tau, 1.0)?.ln());
        }
    }
    Ok(DoubleBoundaryPutRepr {
        strike,
        lower_terminal: strike * (p.r / p.q),
        effective_horizon: t_eff,
        critical_horizon: crit_horizon,
        nodes,
        weights,
        log_bu_nodes: log_bu,
        log_bl_nodes: log_bl,
    })
}

fn solve_fixed_horizon_coarse_to_fine(
    cache: &CollocationCache,
    p: DbParams<f64>,
    expiry: f64,
    coarse_gl: usize,
) -> Res<(Vec<f64>, DMatrix<f64>)> {
    let (m, log_b0) = (cache.m, (p.r / p.q).ln());
    let fallback_guess = |c: &CollocationCache| -> Vec<f64> {
        let mut y = vec![0.0; 2 * c.m];
        for i in 1..=c.m {
            let s = c.tau_frac[i].sqrt();
            y[i - 1] = log_b0 * (0.15 * s);
            y[c.m + i - 1] = log_b0 * (1.0 - 0.15 * s);
        }
        y
    };
    let coarse_seed = (m > 10)
        .then(|| {
            let cc = CollocationCache::new(8, coarse_gl);
            let y0 =
                init_fixed_horizon_guess(&cc, p, expiry).unwrap_or_else(|| fallback_guess(&cc));
            solve_coupled_newton(&cc, y0, p, expiry, false, 28)
                .ok()
                .map(|(yc, _)| {
                    let (luc, llc, _) = unpack_state(&yc, 8, log_b0, expiry, false);
                    let mut yf = vec![0.0; 2 * m];
                    for i in 1..=m {
                        yf[i - 1] = barycentric_eval(&cc.nodes, &cc.weights, &luc, cache.nodes[i]);
                        yf[m + i - 1] =
                            barycentric_eval(&cc.nodes, &cc.weights, &llc, cache.nodes[i]);
                    }
                    yf
                })
        })
        .flatten();
    if let Some(seed) = coarse_seed
        && valid_state(&seed, log_b0, false)
        && let Ok(res) = solve_coupled_newton(cache, seed, p, expiry, false, 28)
    {
        return Ok(res);
    }
    let y_init =
        init_fixed_horizon_guess(cache, p, expiry).unwrap_or_else(|| fallback_guess(cache));
    solve_coupled_newton(cache, y_init, p, expiry, false, 28)
}

fn solve_free_or_warm_fixed(
    cache: &CollocationCache,
    p: DbParams<f64>,
    expiry: f64,
    coarse_gl: usize,
) -> Res<(bool, Vec<f64>, DMatrix<f64>)> {
    let (m, log_b0) = (cache.m, (p.r / p.q).ln());
    let solve_free_on = |c: &CollocationCache, seed: Option<Vec<f64>>| {
        if let Some(s) = seed
            && let Ok(res) = solve_coupled_newton(c, s, p, expiry, true, 24)
        {
            return Ok(res);
        }
        solve_coupled_newton(c, init_free_horizon_guess(c, p, true), p, expiry, true, 24).or_else(
            |_| solve_coupled_newton(c, init_free_horizon_guess(c, p, false), p, expiry, true, 28),
        )
    };
    let coarse_seed = (m > 10)
        .then(|| {
            let cc = CollocationCache::new(8, coarse_gl);
            solve_free_on(&cc, None).ok().map(|(yc, _)| {
                let (luc, llc, tsc) = unpack_state(&yc, 8, log_b0, expiry, true);
                let mut yf = vec![0.0; 2 * m];
                for i in 1..m {
                    yf[i - 1] = barycentric_eval(&cc.nodes, &cc.weights, &luc, cache.nodes[i]);
                    yf[m - 1 + i - 1] =
                        barycentric_eval(&cc.nodes, &cc.weights, &llc, cache.nodes[i]);
                }
                (yf[2 * m - 2], yf[2 * m - 1]) = (luc[8], tsc.ln());
                yf
            })
        })
        .flatten();
    let (y_free, jac_free) = solve_free_on(cache, coarse_seed)?;
    let (lu_f, ll_f, tau_star) = unpack_state(&y_free, m, log_b0, expiry, true);
    if tau_star <= expiry {
        return Ok((true, y_free, jac_free));
    }
    let mut y_init = vec![0.0; 2 * m];
    for i in 1..=m {
        let z = 2.0
            * (expiry * cache.tau_frac[i] / tau_star)
                .clamp(0.0, 1.0)
                .sqrt()
            - 1.0;
        y_init[i - 1] = barycentric_eval(&cache.nodes, &cache.weights, &lu_f, z);
        y_init[m + i - 1] = barycentric_eval(&cache.nodes, &cache.weights, &ll_f, z);
    }
    let (y_fixed, jac_fixed) = solve_coupled_newton(cache, y_init, p, expiry, false, 16)?;
    Ok((false, y_fixed, jac_fixed))
}

fn solve_double_boundary_qd_fp<T: Real>(
    strike: T,
    p: DbParams<T>,
    expiry: T,
    scheme: ResolvedFpScheme,
) -> Res<DoubleBoundaryPutRepr<T>> {
    let (m, min_gl) = if scheme.n >= 13 {
        (scheme.n.clamp(16, 20), 32)
    } else {
        (scheme.n.clamp(8, 20), 21)
    };
    let (pf, t_exp) = (p.f64(), expiry.val());
    let m = if pf.vol < 0.08 { m.max(12) } else { m };
    let peclet = (pf.r - pf.q).abs() * t_exp.sqrt() / pf.vol.max(1e-4);
    let low_vol_gl = if pf.vol < 0.08 { 32 } else { min_gl };
    let min_req_gl = low_vol_gl.max(((20.0 + 4.0 * peclet).ceil() as usize).min(64));
    let gl = match scheme.fp_quad {
        QdQuadratureKind::Legendre(l) => l.clamp(min_req_gl, 40.max(min_req_gl)),
        QdQuadratureKind::TanhSinh(_) => 36.max(min_req_gl),
    };
    let coarse_gl = 25.max(min_req_gl);
    let cache = CollocationCache::new(m, gl);
    let well_below = qd_plus_db_pair(pf, t_exp, 1e-8)
        .is_some_and(|(bl, bu)| (bu - bl) > 0.22 * (1.0 - pf.r / pf.q));
    let (free_horizon, y_star, jac) = if has_perpetual_open_band(pf) {
        let (y_c, j_c) = solve_fixed_horizon_coarse_to_fine(&cache, pf, t_exp, coarse_gl)?;
        (false, y_c, j_c)
    } else if well_below
        && let Some(y_init) = init_fixed_horizon_guess(&cache, pf, t_exp)
        && let Ok((y_c, j_c)) = solve_coupled_newton(&cache, y_init, pf, t_exp, false, 16)
    {
        (false, y_c, j_c)
    } else {
        solve_free_or_warm_fixed(&cache, pf, t_exp, coarse_gl)?
    };
    let y_l = ift_lift_coupled_vector(&cache, &y_star, &jac, p, expiry, free_horizon)?;
    let (log_bu, log_bl, t_eff) = unpack_state(&y_l, m, (p.r / p.q).ln(), expiry, free_horizon);
    Ok(DoubleBoundaryPutRepr {
        strike,
        lower_terminal: strike * (p.r / p.q),
        effective_horizon: t_eff,
        critical_horizon: free_horizon.then_some(t_eff),
        nodes: cache.nodes,
        weights: cache.weights,
        log_bu_nodes: log_bu,
        log_bl_nodes: log_bl,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn price_double_boundary_put_core<T: Real>(
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    vol: T,
    expiry: T,
    euro: T,
    intrinsic: T,
    core: &EngineCore,
) -> Res<PutCoreOutput<T>> {
    TapeScope::rollback_on_err(|| {
        if ![spot, strike, rate, div_yield, vol, expiry, euro, intrinsic]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(E::InvalidInput("non-finite double-boundary input"));
        }
        let params = DbParams::new(rate, div_yield, vol);
        let (repr, price_quad, tol_floor) = match *core {
            EngineCore::QdPlus(cfg) => (
                solve_double_boundary_qd_plus(strike, params, expiry, cfg)?,
                QdQuadratureKind::TanhSinh(cfg.eps),
                10.0 * cfg.eps,
            ),
            EngineCore::QdFp(scheme, _) => {
                let tol = match scheme.price_quad {
                    QdQuadratureKind::TanhSinh(eps) => 10.0 * eps,
                    QdQuadratureKind::Legendre(_) => 1e-5,
                };
                (
                    solve_double_boundary_qd_fp(strike, params, expiry, scheme)?,
                    scheme.price_quad,
                    tol,
                )
            }
        };
        let tau_nodes = repr.tau_nodes();
        if !repr.log_bu_nodes.iter().all(Real::all_lanes_finite)
            || !repr.log_bl_nodes.iter().all(Real::all_lanes_finite)
            || !repr.effective_horizon.all_lanes_finite()
        {
            return Err(E::NumericalFailure("non-finite double-boundary curve"));
        }
        let (bl_t, bu_t) = repr.end_pair();
        let inside_band =
            repr.critical_horizon.is_none() && spot.val() > bl_t.val() && spot.val() < bu_t.val();
        let price = if inside_band {
            intrinsic
        } else {
            let add_on =
                integrate_double_boundary_eep(spot, strike, params, expiry, &repr, price_quad);
            if !add_on.all_lanes_finite() || add_on.val() < -tol_floor {
                return Err(E::NumericalFailure("invalid double-boundary EEP"));
            }
            let eep = if add_on.val() > 0.0 {
                add_on
            } else {
                T::zero()
            };
            (euro + eep).max_val(intrinsic)
        };
        if !price.all_lanes_finite() {
            return Err(E::NumericalFailure("non-finite double-boundary price"));
        }
        let boundary_nodes = repr
            .log_bu_nodes
            .iter()
            .map(|&l| strike * l.exp())
            .collect();
        let nodes = repr.nodes.clone();
        Ok(PutCoreOutput {
            price,
            euro,
            repr: BoundaryRepresentation::PutDoubleBoundary(repr),
            nodes,
            tau_nodes,
            boundary_nodes,
            xmax: strike,
        })
    })
}

pub(super) fn qd_plus_double_boundary_upper_at_tau(
    strike: f64,
    rate: f64,
    div_yield: f64,
    vol: f64,
    tau: f64,
    eps: f64,
) -> Res<(usize, f64)> {
    if tau < f64::EPSILON || strike == 0.0 || vol == 0.0 {
        return Ok((0, strike));
    }
    let bu = qd_plus_db_pair(DbParams::new(rate, div_yield, vol), tau, eps)
        .map_or(0.0, |(_, u)| strike * u);
    Ok((1, bu))
}
