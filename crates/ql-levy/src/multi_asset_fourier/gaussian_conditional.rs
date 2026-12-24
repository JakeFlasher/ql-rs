use super::{
    FactorLevyProcess2D, GL16_HALF_NODES, GL16_HALF_WEIGHTS, GaussianSingularGap, SpreadOptionSpec,
    gaussian_spread, raw_unit_cumulants,
};
use crate::{LevyModel, QlError};
use ql_ad::Real;
use ql_instruments::OptionType;
use std::f64::consts::TAU;

#[inline]
pub(super) fn apply_spread_parity<T: Real>(
    call: T,
    spec: &SpreadOptionSpec<T>,
    rate: T,
    div_yields: [T; 2],
    expiry: T,
) -> T {
    if spec.option_type.is_call() {
        call
    } else {
        let f1_disc = spec.weight1 * spec.spot1 * (-div_yields[0] * expiry).exp();
        let f2_disc = spec.weight2 * spec.spot2 * (-div_yields[1] * expiry).exp();
        let k_disc = spec.strike * (-rate * expiry).exp();
        call + (f2_disc + k_disc - f1_disc)
    }
}

#[inline]
pub(super) fn spread_intrinsic<T: Real>(spec: &SpreadOptionSpec<T>) -> T {
    let spread = spec.weight1 * spec.spot1 - spec.weight2 * spec.spot2 - spec.strike;
    if spec.option_type.is_call() {
        spread.max_val(T::zero())
    } else {
        (-spread).max_val(T::zero())
    }
}

/// Run a primal-only probe closure without leaving any recorded ops on an active `TapeScope`.
pub(super) fn probe_without_tape<R>(f: impl FnOnce() -> R) -> R {
    let mut out = None;
    let _ = ql_ad::TapeScope::rollback_on_err::<(), (), _>(|| {
        out = Some(f());
        Err(())
    });
    out.expect("probe closure executed")
}

/// Expand a single panel `[a, b]` into 16-point Gauss–Legendre `(node, weight)` pairs,
/// transforming each base weight via `map_weight(node, base_weight)`.
#[inline]
pub(super) fn push_gl16_panel(
    nodes: &mut Vec<(f64, f64)>,
    a: f64,
    b: f64,
    mut map_weight: impl FnMut(f64, f64) -> f64,
) {
    let mid = 0.5 * (a + b);
    let half = 0.5 * (b - a);
    for (&xn, &wn) in GL16_HALF_NODES.iter().zip(&GL16_HALF_WEIGHTS) {
        let u_lo = mid - half * xn;
        let u_hi = mid + half * xn;
        let w_base = half * wn;
        nodes.push((u_lo, map_weight(u_lo, w_base)));
        nodes.push((u_hi, map_weight(u_hi, w_base)));
    }
}

pub(super) fn expand_gl16_edges(edges: &[f64]) -> Vec<(f64, f64)> {
    let mut nodes = Vec::with_capacity((edges.len() - 1) * 16);
    for panel in edges.windows(2) {
        push_gl16_panel(&mut nodes, panel[0], panel[1], |_, w| w);
    }
    nodes
}

/// Split `[0, u_end]` into geometrically graded panel edges with initial width `h0`,
/// growth factor `growth`, and maximum panel width `h_max`, returning `None` if more than
/// `max_panels` panels are required.
pub(super) fn build_graded_edges(
    u_end: f64,
    h0: f64,
    h_max: f64,
    growth: f64,
    max_panels: usize,
) -> Option<Vec<f64>> {
    let mut edges = Vec::with_capacity(max_panels.min(32) + 1);
    edges.push(0.0);
    let mut t = 0.0_f64;
    let mut h = h0.max(1e-6);
    while t < u_end {
        if edges.len() > max_panels {
            return None;
        }
        let rem = u_end - t;
        if rem <= h_max && rem <= 1.5 * h {
            edges.push(u_end);
            break;
        }
        if rem > h_max && rem <= 2.0 * h_max && h >= 0.5 * h_max {
            if edges.len() + 1 > max_panels {
                return None;
            }
            edges.push(t + 0.5 * rem);
            edges.push(u_end);
            break;
        }
        t += h;
        edges.push(t);
        h = (h * growth).min(h_max);
    }
    Some(edges)
}

/// Build graded 16-point Gauss–Legendre nodes and weights on $[0, u_{\max}]$ resolving both
/// near-origin Gamma poles (`pole_dist`) and Fourier phase oscillations (`osc_freq`).
/// Guarantees every panel width satisfies $\Delta u \le h_{\text{osc}} = 12 / \max(\omega, 0.25)$;
/// returns `None` if doing so exceeds `hard_max_panels`.
pub(super) fn build_halfline_gl16(
    u_max: f64,
    pole_dist: f64,
    osc_freq: f64,
    min_panels: usize,
    hard_max_panels: usize,
) -> Option<Vec<(f64, f64)>> {
    let h_max = 12.0 / osc_freq.max(0.25);
    let h0 = (2.0 * pole_dist).min(h_max).min(u_max / min_panels as f64);
    let mut edges = build_graded_edges(u_max, h0, h_max, 1.8, hard_max_panels)?;
    while edges.len() - 1 < min_panels {
        let mut widest_idx = 0usize;
        let mut widest = 0.0;
        for idx in 0..(edges.len() - 1) {
            let width = edges[idx + 1] - edges[idx];
            if width > widest {
                widest = width;
                widest_idx = idx;
            }
        }
        let mid = 0.5 * (edges[widest_idx] + edges[widest_idx + 1]);
        edges.insert(widest_idx + 1, mid);
    }
    Some(expand_gl16_edges(&edges))
}

#[inline]
fn log_add_exp<T: Real>(a: T, b: T) -> T {
    if a.val() >= b.val() {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

#[inline]
fn sigmoid_log_ratio<T: Real>(a: T, b: T) -> T {
    if a.val() >= b.val() {
        T::one() / (T::one() + (b - a).exp())
    } else {
        let e = (a - b).exp();
        e / (T::one() + e)
    }
}

#[inline]
pub(super) fn ln_ratio_near_one<T: Real>(a: T, b: T) -> T {
    let rel = (a - b) / b;
    if rel.val().abs() < 0.5 {
        rel.ln_1p()
    } else {
        (a / b).ln()
    }
}

#[inline]
fn combine_spread_otm_parity<T: Real>(
    val: T,
    val_is_call: bool,
    fwd_spread: T,
    df_r: T,
    option_type: OptionType,
) -> T {
    if val_is_call == option_type.is_call() {
        val
    } else if val_is_call {
        val - df_r * fwd_spread
    } else {
        val + df_r * fwd_spread
    }
}

#[derive(Clone, Copy)]
struct ConditionalDomainF64 {
    f1: f64,
    f2: f64,
    k: f64,
    ln_f1: f64,
    ln_f2: f64,
    ln_k: f64,
}

#[derive(Clone, Copy)]
pub(super) struct SeedWindow {
    pub(super) lo: f64,
    pub(super) hi: f64,
    pub(super) sd_cond: f64,
}

impl SeedWindow {
    #[inline]
    fn push(self, dst: &mut Vec<f64>, z: f64) {
        if z.is_finite() && z > self.lo && z < self.hi {
            dst.push(z);
        }
    }

    #[inline]
    pub(super) fn transition(self, dst: &mut Vec<f64>, z_star: f64, step: f64) {
        self.push(dst, z_star);
        if step.is_finite() && step > 0.0 {
            for c in [0.5, 2.0, 6.0, 15.0] {
                self.push(dst, z_star - c * step);
                self.push(dst, z_star + c * step);
            }
        }
    }

    #[inline]
    fn monotone(
        self,
        dst: &mut Vec<f64>,
        increasing: bool,
        h_cap: f64,
        eval_u: &impl Fn(f64) -> (f64, f64),
    ) {
        let bracket = if increasing {
            (eval_u(self.hi).0 > 0.0)
                .then(|| find_left_neg_bracket(self.lo, self.hi, eval_u))
                .flatten()
                .map(|zl| (zl, self.hi))
        } else {
            (eval_u(self.lo).0 > 0.0 && eval_u(self.hi).0 < 0.0).then_some((self.lo, self.hi))
        };
        if let Some((a, b)) = bracket {
            let z_star = solve_monotone_root_f64(a, b, increasing, eval_u);
            let h = (self.sd_cond / eval_u(z_star).1.abs().max(1e-300)).min(h_cap);
            self.transition(dst, z_star, h);
        }
    }

    fn concave(self, dst: &mut Vec<f64>, z_c: f64, curv: f64, eval_u: &impl Fn(f64) -> (f64, f64)) {
        let h_curv = (self.sd_cond / curv.max(1e-300)).sqrt();
        self.push(dst, z_c);
        if z_c >= self.hi {
            self.monotone(dst, true, h_curv, eval_u);
        } else if z_c <= self.lo {
            self.monotone(dst, false, h_curv, eval_u);
        } else {
            let u_peak = eval_u(z_c).0;
            if u_peak > 0.0 {
                if let Some(zl) = find_left_neg_bracket(self.lo, z_c, eval_u) {
                    let z1 = solve_monotone_root_f64(zl, z_c, true, eval_u);
                    let h1 = (self.sd_cond / eval_u(z1).1.abs().max(1e-300)).min(h_curv);
                    self.transition(dst, z1, h1);
                }
                if eval_u(self.hi).0 < 0.0 {
                    let z2 = solve_monotone_root_f64(z_c, self.hi, false, eval_u);
                    let h2 = (self.sd_cond / eval_u(z2).1.abs().max(1e-300)).min(h_curv);
                    self.transition(dst, z2, h2);
                }
                if u_peak < 15.0 * self.sd_cond {
                    self.transition(dst, z_c, h_curv);
                }
            } else if u_peak / self.sd_cond + 0.5 * self.sd_cond > -15.0 {
                self.transition(dst, z_c, h_curv);
            }
        }
    }

    pub(super) fn refine(self, seeded: &[f64], d1_at: impl Fn(f64) -> f64) -> Vec<(f64, f64)> {
        const MAX_PANELS: usize = 160;
        let n_init = (((self.hi - self.lo) / 1.25).ceil() as usize).clamp(16, 48);
        let mut edges = Vec::with_capacity(MAX_PANELS + 1);
        for i in 0..=n_init {
            edges.push(self.lo + (self.hi - self.lo) * (i as f64 / n_init as f64));
        }
        edges.extend_from_slice(seeded);
        edges.sort_by(f64::total_cmp);
        let mut dedup = Vec::with_capacity(edges.len());
        for e in edges {
            if dedup
                .last()
                .is_none_or(|&prev| e - prev > 1e-13 * (1.0 + e.abs()))
            {
                dedup.push(e);
            }
        }
        if dedup.len() < 2 {
            return expand_gl16_edges(&[self.lo, self.hi]);
        }
        dedup[0] = self.lo;
        *dedup.last_mut().unwrap() = self.hi;
        let mut edges = dedup;

        let d1_hi = 10.0 + self.sd_cond;
        while edges.len() - 1 < MAX_PANELS {
            let mut splits = Vec::new();
            for idx in 0..(edges.len() - 1) {
                let (a, b) = (edges[idx], edges[idx + 1]);
                if b - a <= 1e-12 {
                    continue;
                }
                let m = 0.5 * (a + b);
                let (da, dm, db) = (d1_at(a), d1_at(m), d1_at(b));
                let span = (dm - da).abs().max((db - dm).abs()) * 2.0;
                if da.min(dm).min(db) <= d1_hi && da.max(dm).max(db) >= -10.0 && span > 3.5 {
                    splits.push((idx, m));
                }
            }
            if splits.is_empty() {
                break;
            }
            for &(idx, m) in splits.iter().rev() {
                if edges.len() > MAX_PANELS {
                    break;
                }
                edges.insert(idx + 1, m);
            }
        }
        expand_gl16_edges(&edges)
    }
}

#[inline]
fn find_left_neg_bracket(
    mut a: f64,
    mut b: f64,
    eval_u: &impl Fn(f64) -> (f64, f64),
) -> Option<f64> {
    let ua = eval_u(a).0;
    if ua.is_finite() {
        return (ua < 0.0).then_some(a);
    }
    for _ in 0..80 {
        let mid = 0.5 * (a + b);
        if mid <= a || mid >= b {
            return None;
        }
        let u = eval_u(mid).0;
        if u.is_finite() && u < 0.0 {
            return Some(mid);
        } else if u.is_finite() {
            b = mid;
        } else {
            a = mid;
        }
    }
    None
}

/// Cancellation-free 4-point Gauss–Legendre evaluation of $\Phi(m + \sigma/2) - \Phi(m - \sigma/2)$
/// for small $\sigma > 0$, preserving full precision in primal, `Dual`, `Dual2`, and `TapeVar`.
#[inline]
fn norm_cdf_diff_small<T: Real>(m: T, sigma: T) -> T {
    const T1: f64 = 0.169_990_521_792_428_13;
    const T2: f64 = 0.430_568_155_797_026_3;
    const W1: f64 = 0.326_072_577_431_273_07;
    const W2: f64 = 0.173_927_422_568_726_92;
    let (s1, s2) = (sigma * T1, sigma * T2);
    let p1 = (m - s1).norm_pdf() + (m + s1).norm_pdf();
    let p2 = (m - s2).norm_pdf() + (m + s2).norm_pdf();
    sigma * (p1 * W1 + p2 * W2)
}

#[inline]
pub(super) fn bs_small_cond_term<T: Real>(
    r: T,
    sd_cond: T,
    asset_phi: T,
    delta_phi: T,
    integrate_call_like: bool,
) -> (T, T) {
    let m = r / sd_cond;
    let d2 = m - sd_cond * 0.5;
    let cdf_diff = norm_cdf_diff_small(m, sd_cond);
    let term = if integrate_call_like {
        delta_phi * d2.norm_cdf() + asset_phi * cdf_diff
    } else {
        -delta_phi * (-d2).norm_cdf() + asset_phi * cdf_diff
    };
    (m + sd_cond * 0.5, term)
}

/// Adaptive 16-point Gauss–Legendre nodes over $Z_2 \sim \mathcal{N}(0, 1)$ covering all Gaussian
/// peaks by at least $10\sigma$, seeding exact stationary peaks / roots of the conditional
/// log-moneyness $r(z)$ with graded transition sub-panels, and refining $d_1(z) \in [-10, 10 + \sigma_{\text{cond}}]$.
fn build_conditional_bs_nodes(
    dom: ConditionalDomainF64,
    sd2: f64,
    beta: f64,
    sd_cond: f64,
) -> Vec<(f64, f64)> {
    let win = SeedWindow {
        lo: 0.0_f64.min(beta).min(sd2) - 10.0,
        hi: 0.0_f64.max(beta).max(sd2) + 10.0,
        sd_cond,
    };
    let (c1, c2) = (dom.ln_f1 - 0.5 * beta * beta, dom.ln_f2 - 0.5 * sd2 * sd2);
    let small_vol = sd2 <= 1e-3
        && beta.abs() <= 1e-3
        && dom.f1.is_finite()
        && dom.f2.is_finite()
        && dom.k >= 0.0
        && dom.k.is_finite();
    let eval_r = |z: f64| -> (f64, f64) {
        let a = c2 + sd2 * z;
        let w2 = sigmoid_log_ratio(a, dom.ln_k);
        let r = if small_vol {
            let e1_m1 = (beta * z - 0.5 * beta * beta).exp_m1();
            let e2_m1 = (sd2 * z - 0.5 * sd2 * sd2).exp_m1();
            let rel = ((dom.f1 - dom.f2 - dom.k) + dom.f1 * e1_m1 - dom.f2 * e2_m1)
                / (dom.f2 + dom.k + dom.f2 * e2_m1);
            if rel.abs() < 0.5 {
                rel.ln_1p()
            } else {
                c1 + beta * z - log_add_exp(a, dom.ln_k)
            }
        } else {
            c1 + beta * z - log_add_exp(a, dom.ln_k)
        };
        (r, beta - sd2 * w2)
    };
    let mut seeded = Vec::with_capacity(32);
    if sd2 > 0.0 && sd_cond > 0.0 {
        if 0.0 < beta && beta < sd2 {
            let z_c = ((beta / (sd2 - beta)).ln() + dom.ln_k - c2) / sd2;
            win.concave(&mut seeded, z_c, beta * (sd2 - beta), &eval_r);
        } else {
            win.monotone(&mut seeded, beta >= sd2, f64::INFINITY, &eval_r);
        }
    }
    win.refine(&seeded, |z| {
        (eval_r(z).0 / sd_cond + 0.5 * sd_cond).clamp(-1e6, 1e6)
    })
}

#[derive(Clone, Copy)]
pub(super) struct BsSpreadRates<T: Real> {
    pub(super) rate: T,
    pub(super) div_yields: [T; 2],
}

impl<T: Real> BsSpreadRates<T> {
    pub(super) fn map_real<U: Real>(self, mut f: impl FnMut(T) -> U) -> BsSpreadRates<U> {
        BsSpreadRates {
            rate: f(self.rate),
            div_yields: [f(self.div_yields[0]), f(self.div_yields[1])],
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct ConditionalBsMoments<T: Real> {
    pub(super) sd2: T,
    pub(super) sd2_sq: T,
    pub(super) beta: T,
    pub(super) sd_cond: T,
}

pub(super) fn build_conditional_bs_nodes_for_spec<T: Real>(
    spec: &SpreadOptionSpec<T>,
    rates: BsSpreadRates<T>,
    sd2: f64,
    beta: f64,
    sd_cond: f64,
) -> Vec<(f64, f64)> {
    let t_f = spec.expiry.val();
    let f1 = spec.weight1.val()
        * spec.spot1.val()
        * ((rates.rate.val() - rates.div_yields[0].val()) * t_f).exp();
    let f2 = spec.weight2.val()
        * spec.spot2.val()
        * ((rates.rate.val() - rates.div_yields[1].val()) * t_f).exp();
    let k = spec.strike.val();
    let ln_f1 = (spec.weight1.val() * spec.spot1.val()).ln()
        + (rates.rate.val() - rates.div_yields[0].val()) * t_f;
    let ln_f2 = (spec.weight2.val() * spec.spot2.val()).ln()
        + (rates.rate.val() - rates.div_yields[1].val()) * t_f;
    build_conditional_bs_nodes(
        ConditionalDomainF64 {
            f1,
            f2,
            k,
            ln_f1,
            ln_f2,
            ln_k: k.ln(),
        },
        sd2,
        beta,
        sd_cond,
    )
}

pub(super) fn build_bs_spread_nodes<T: Real>(
    spec: &SpreadOptionSpec<T>,
    rates: BsSpreadRates<T>,
    sigma1: f64,
    sigma2: f64,
    rho: f64,
) -> Vec<(f64, f64)> {
    let sqrt_t = spec.expiry.val().sqrt();
    let s1 = sigma1 * sqrt_t;
    let s2 = sigma2 * sqrt_t;
    let beta = rho * s1;
    let sd_cond = s1 * ((1.0 - rho) * (1.0 + rho)).sqrt();
    build_conditional_bs_nodes_for_spec(spec, rates, s2, beta, sd_cond)
}

/// Core overflow-free 1D conditional Black–Scholes quadrature returning `(price, df_r, extra_sum)`
/// where `extra_weight(w)` weights the `f1 * phi_f1 * phi(d1)` integrand for analytic Greeks.
pub(super) fn conditional_bs_spread_quad<T: Real>(
    spec: &SpreadOptionSpec<T>,
    rates: BsSpreadRates<T>,
    moments: ConditionalBsMoments<T>,
    nodes: &[(f64, f64)],
    mut extra_weight: Option<&mut dyn FnMut(T) -> T>,
) -> (T, T, T) {
    let df_r = (-rates.rate * spec.expiry).exp();
    let f1 = spec.weight1 * spec.spot1 * ((rates.rate - rates.div_yields[0]) * spec.expiry).exp();
    let f2 = spec.weight2 * spec.spot2 * ((rates.rate - rates.div_yields[1]) * spec.expiry).exp();
    let ln_f1 = f1.ln();
    let ln_f2 = f2.ln();
    let ln_k = spec.strike.ln();
    let integrate_call = f1.val() <= f2.val() + spec.strike.val();
    let inv_sqrt_tau = 1.0 / TAU.sqrt();
    let small_cond = moments.sd_cond.val() <= 1e-3;
    let small_all = small_cond
        && moments.sd2.val() <= 1e-3
        && moments.beta.val().abs() <= 1e-3
        && spec.strike.val() >= 0.0;
    let fwd_spread = f1 - f2 - spec.strike;
    let f2_plus_k = f2 + spec.strike;

    let mut sum_v = T::zero();
    let mut sum_extra = T::zero();
    for &(z, wt) in nodes {
        let z_t = T::from_f64(z);
        let a = ln_f2 - moments.sd2_sq * 0.5 + moments.sd2 * z;
        let phi_f1 = (z_t - moments.beta).norm_pdf();
        let phi_f2 = (z_t - moments.sd2).norm_pdf();
        let phi_k = (-0.5 * z * z).exp() * inv_sqrt_tau;
        let f1_phi = f1 * phi_f1;
        let keff_phi = f2 * phi_f2 + spec.strike * phi_k;

        let (d1, term_v) = if small_cond {
            let (r, delta_phi) = if small_all {
                let e1_m1 = (moments.beta * z - moments.beta * moments.beta * 0.5).exp_m1();
                let e2_m1 = (moments.sd2 * z - moments.sd2_sq * 0.5).exp_m1();
                let delta = fwd_spread + f1 * e1_m1 - f2 * e2_m1;
                let keff = f2_plus_k + f2 * e2_m1;
                let rel = delta / keff;
                let r = if rel.val().abs() < 0.5 {
                    rel.ln_1p()
                } else {
                    ln_f1 + moments.beta * z
                        - moments.beta * moments.beta * 0.5
                        - log_add_exp(a, ln_k)
                };
                (r, delta * phi_k)
            } else {
                let ln_keff = log_add_exp(a, ln_k);
                let r = ln_f1 + moments.beta * z - moments.beta * moments.beta * 0.5 - ln_keff;
                let dp = if r.val().abs() < 0.5 {
                    keff_phi * r.exp_m1()
                } else {
                    f1_phi - keff_phi
                };
                (r, dp)
            };
            bs_small_cond_term(r, moments.sd_cond, f1_phi, delta_phi, integrate_call)
        } else {
            let ln_keff = log_add_exp(a, ln_k);
            let d1 = (ln_f1 + moments.beta * z - moments.beta * moments.beta * 0.5 - ln_keff)
                / moments.sd_cond
                + moments.sd_cond * 0.5;
            let d2 = d1 - moments.sd_cond;
            let tv = if integrate_call {
                f1_phi * d1.norm_cdf() - keff_phi * d2.norm_cdf()
            } else {
                keff_phi * (-d2).norm_cdf() - f1_phi * (-d1).norm_cdf()
            };
            (d1, tv)
        };
        sum_v += term_v * wt;
        if let Some(weight_fn) = extra_weight.as_deref_mut() {
            let w = sigmoid_log_ratio(a, ln_k);
            sum_extra += f1_phi * d1.norm_pdf() * weight_fn(w) * wt;
        }
    }

    let price = combine_spread_otm_parity(
        df_r * sum_v,
        integrate_call,
        fwd_spread,
        df_r,
        spec.option_type,
    );
    (price, df_r, sum_extra)
}

/// Fourth-cumulant check for the Hurd-Zhou fallback, including custom Gaussian models
/// without an explicit diffusion volatility.
pub(super) fn is_pure_gaussian<T: Real, Z: LevyModel<T>, Y: LevyModel<T>>(
    model: &FactorLevyProcess2D<T, Z, Y>,
) -> bool {
    probe_without_tape(|| {
        let is_zero_c4 = |c4: T| c4.val() == 0.0 && !c4.has_nonzero_derivative_lanes();
        if !is_zero_c4(raw_unit_cumulants(&model.idiosyncratic[0]).2)
            || !is_zero_c4(raw_unit_cumulants(&model.idiosyncratic[1]).2)
        {
            return false;
        }
        model
            .factors
            .iter()
            .all(|z| is_zero_c4(raw_unit_cumulants(z).2))
    })
}

#[inline]
fn norm_cdf_diff<T: Real>(a: T, b: T) -> T {
    if a.val() > 0.0 && b.val() > 0.0 {
        (-a).norm_cdf() - (-b).norm_cdf()
    } else {
        b.norm_cdf() - a.norm_cdf()
    }
}

/// Safeguarded Newton–bisection on a finite monotone bracket `[lo, hi]` converging to `f64` machine precision.
fn solve_monotone_root_f64(
    mut lo: f64,
    mut hi: f64,
    increasing: bool,
    eval: impl Fn(f64) -> (f64, f64),
) -> f64 {
    let mut x = 0.5 * (lo + hi);
    for _ in 0..80 {
        let (res, slope) = eval(x);
        if res == 0.0
            || (slope.is_finite() && res.abs() <= 1e-15 * slope.abs())
            || (hi - lo) <= 4.0 * f64::EPSILON * (1.0 + x.abs())
        {
            return x;
        }
        let go_right = if increasing { res < 0.0 } else { res > 0.0 };
        if go_right {
            lo = x;
        } else {
            hi = x;
        }
        let slope_ok = slope.is_finite()
            && if increasing {
                slope > f64::MIN_POSITIVE
            } else {
                slope < -f64::MIN_POSITIVE
            };
        let cand = if slope_ok {
            x - res / slope
        } else {
            0.5 * (lo + hi)
        };
        x = if cand > lo && cand < hi {
            cand
        } else {
            0.5 * (lo + hi)
        };
    }
    0.5 * (lo + hi)
}

#[derive(Clone, Copy)]
enum RootPos<T: Real> {
    BelowCut,
    Finite(T),
    AboveCut,
}

#[derive(Clone, Copy)]
struct SingleFactorGaussianSpread<T: Real> {
    f1: T,
    f2: T,
    k: T,
    s1: T,
    s2: T,
    c1: T,
    c2: T,
}

impl<T: Real> SingleFactorGaussianSpread<T> {
    #[inline]
    fn fwd_spread(&self) -> T {
        self.f1 - self.f2 - self.k
    }

    #[inline]
    fn call_right(&self, z: T) -> T {
        self.f1 * (self.s1 - z).norm_cdf()
            - self.f2 * (self.s2 - z).norm_cdf()
            - self.k * (-z).norm_cdf()
    }

    #[inline]
    fn call_left(&self, z: T) -> T {
        self.f1 * (z - self.s1).norm_cdf()
            - self.f2 * (z - self.s2).norm_cdf()
            - self.k * z.norm_cdf()
    }

    #[inline]
    fn put_left(&self, z: T) -> T {
        self.f2 * (z - self.s2).norm_cdf() - self.f1 * (z - self.s1).norm_cdf()
            + self.k * z.norm_cdf()
    }

    #[inline]
    fn put_right(&self, z: T) -> T {
        self.f2 * (self.s2 - z).norm_cdf() - self.f1 * (self.s1 - z).norm_cdf()
            + self.k * (-z).norm_cdf()
    }

    #[inline]
    fn call_interval(&self, z1: T, z2: T) -> T {
        self.f1 * norm_cdf_diff(z1 - self.s1, z2 - self.s1)
            - self.f2 * norm_cdf_diff(z1 - self.s2, z2 - self.s2)
            - self.k * norm_cdf_diff(z1, z2)
    }

    #[inline]
    fn put_interval(&self, z1: T, z2: T) -> T {
        self.f2 * norm_cdf_diff(z1 - self.s2, z2 - self.s2)
            - self.f1 * norm_cdf_diff(z1 - self.s1, z2 - self.s1)
            + self.k * norm_cdf_diff(z1, z2)
    }

    #[inline]
    fn combine_with_parity(
        &self,
        otm_val: T,
        otm_is_call: bool,
        df_r: T,
        option_type: OptionType,
    ) -> T {
        if otm_is_call == option_type.is_call() {
            otm_val
        } else if otm_is_call {
            otm_val - df_r * self.fwd_spread()
        } else {
            otm_val + df_r * self.fwd_spread()
        }
    }

    fn price_single_root(
        &self,
        root: RootPos<T>,
        call_above_root: bool,
        df_r: T,
        option_type: OptionType,
    ) -> T {
        match root {
            RootPos::AboveCut => {
                if call_above_root {
                    self.combine_with_parity(T::zero(), true, df_r, option_type)
                } else {
                    self.combine_with_parity(T::zero(), false, df_r, option_type)
                }
            }
            RootPos::BelowCut => {
                if call_above_root {
                    self.combine_with_parity(T::zero(), false, df_r, option_type)
                } else {
                    self.combine_with_parity(T::zero(), true, df_r, option_type)
                }
            }
            RootPos::Finite(z) => {
                let otm_is_call = self.fwd_spread().val() <= 0.0;
                let otm_undisc = match (otm_is_call, call_above_root) {
                    (true, true) => self.call_right(z),
                    (true, false) => self.call_left(z),
                    (false, true) => self.put_left(z),
                    (false, false) => self.put_right(z),
                };
                self.combine_with_parity(df_r * otm_undisc, otm_is_call, df_r, option_type)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn price_two_root_band(
        &self,
        r1: RootPos<T>,
        r2: RootPos<T>,
        band_is_call: bool,
        near_tangent: bool,
        df_r: T,
        option_type: OptionType,
        gl16_band: impl FnOnce(T, T) -> T,
    ) -> T {
        match (r1, r2) {
            (RootPos::BelowCut, RootPos::BelowCut) | (RootPos::AboveCut, RootPos::AboveCut) => {
                self.combine_with_parity(T::zero(), band_is_call, df_r, option_type)
            }
            (RootPos::BelowCut, RootPos::AboveCut) => {
                self.combine_with_parity(T::zero(), !band_is_call, df_r, option_type)
            }
            (RootPos::BelowCut, RootPos::Finite(z2)) => {
                self.price_single_root(RootPos::Finite(z2), !band_is_call, df_r, option_type)
            }
            (RootPos::Finite(z1), RootPos::AboveCut) => {
                self.price_single_root(RootPos::Finite(z1), band_is_call, df_r, option_type)
            }
            (RootPos::Finite(z1), RootPos::Finite(z2)) => {
                let fwd = self.fwd_spread().val();
                let use_band = if band_is_call { fwd <= 0.0 } else { fwd >= 0.0 };
                if use_band {
                    let band_undisc = if near_tangent {
                        gl16_band(z1, z2)
                    } else if band_is_call {
                        self.call_interval(z1, z2)
                    } else {
                        self.put_interval(z1, z2)
                    };
                    self.combine_with_parity(df_r * band_undisc, band_is_call, df_r, option_type)
                } else {
                    let comp_undisc = if band_is_call {
                        self.put_left(z1) + self.put_right(z2)
                    } else {
                        self.call_left(z1) + self.call_right(z2)
                    };
                    self.combine_with_parity(df_r * comp_undisc, !band_is_call, df_r, option_type)
                }
            }
            (RootPos::AboveCut, RootPos::BelowCut)
            | (RootPos::AboveCut, RootPos::Finite(_))
            | (RootPos::Finite(_), RootPos::BelowCut) => {
                self.combine_with_parity(T::zero(), band_is_call, df_r, option_type)
            }
        }
    }

    fn lift_root_k_pos(&self, z_star: f64, ln_k: T) -> Result<T, QlError> {
        let z_t = T::from_f64(z_star);
        let a1 = self.c1 + self.s1 * z_t;
        let a2 = self.c2 + self.s2 * z_t;
        let r_eval = a1 - log_add_exp(a2, ln_k);
        let w2 = sigmoid_log_ratio(a2, ln_k);
        let f_x = self.s1 - self.s2 * w2;
        let w2_f = w2.val();
        let s2_f = self.s2.val();
        let f_xx = -s2_f * s2_f * w2_f * (1.0 - w2_f);
        ql_ad::try_ift_lift_1d(z_star, |_| r_eval, f_x, f_xx).map_err(|_| {
            QlError::InvalidArgument("singular IFT root in single-factor Gaussian spread pricer")
        })
    }

    fn lift_root_k_neg(&self, z_star: f64, ln_m: T) -> Result<T, QlError> {
        let z_t = T::from_f64(z_star);
        let a1 = self.c1 + self.s1 * z_t;
        let a2 = self.c2 + self.s2 * z_t;
        let r_eval = log_add_exp(a1, ln_m) - a2;
        let w1 = sigmoid_log_ratio(a1, ln_m);
        let f_x = self.s1 * w1 - self.s2;
        let w1_f = w1.val();
        let s1_f = self.s1.val();
        let f_xx = s1_f * s1_f * w1_f * (1.0 - w1_f);
        ql_ad::try_ift_lift_1d(z_star, |_| r_eval, f_x, f_xx).map_err(|_| {
            QlError::InvalidArgument("singular IFT root in single-factor Gaussian spread pricer")
        })
    }

    fn gl16_integrate_band(&self, z1: T, z2: T, integrand: impl Fn(T) -> T) -> T {
        let z1_f = z1.val();
        let z2_f = z2.val();
        let s1_f = self.s1.val();
        let s2_f = self.s2.val();
        let z_scale = 1.0_f64
            .max(z1_f.abs())
            .max(z2_f.abs())
            .max((z1_f - s1_f).abs())
            .max((z2_f - s1_f).abs())
            .max((z1_f - s2_f).abs())
            .max((z2_f - s2_f).abs());
        let n_panels = (((z2_f - z1_f) * z_scale / 0.5).ceil() as usize).clamp(2, 64);
        let step = (z2 - z1) / (n_panels as f64);
        let half = step * 0.5;
        let mut total = T::zero();
        for p in 0..n_panels {
            let mid = z1 + step * (p as f64 + 0.5);
            for (&xn, &wn) in GL16_HALF_NODES.iter().zip(&GL16_HALF_WEIGHTS) {
                let off = half * xn;
                total += (integrand(mid - off) + integrand(mid + off)) * wn;
            }
        }
        total * half
    }

    fn gl16_call_band_k_pos(&self, z1: T, z2: T, ln_k: T) -> T {
        self.gl16_integrate_band(z1, z2, |z| {
            let a1 = self.c1 + self.s1 * z;
            let a2 = self.c2 + self.s2 * z;
            let r_pos = a1 - log_add_exp(a2, ln_k);
            (self.f2 * (z - self.s2).norm_pdf() + self.k * z.norm_pdf()) * r_pos.exp_m1()
        })
    }

    fn gl16_put_band_k_neg(&self, z1: T, z2: T, m: T, ln_m: T) -> T {
        self.gl16_integrate_band(z1, z2, |z| {
            let a1 = self.c1 + self.s1 * z;
            let a2 = self.c2 + self.s2 * z;
            let neg_r = a2 - log_add_exp(a1, ln_m);
            (self.f1 * (z - self.s1).norm_pdf() + m * z.norm_pdf()) * neg_r.exp_m1()
        })
    }

    /// Exact 1st and 2nd Price-theorem covariance derivatives `(dV/ds12, d2V/ds12^2)` at the
    /// singular limit $|\rho| = 1$ contributed by a simple finite root `z` of
    /// $S_1(z) - S_2(z) - K = 0$ with $w_2 = S_2(z) / S_1(z)$.
    fn price_cov_terms_at_root(&self, z: T, w2: T, df_r: T) -> (T, T) {
        let alpha = z - self.s2;
        let h = self.f2 * alpha.norm_pdf();
        let a = self.s1 - self.s2 * w2;
        let abs_a = if a.val() >= 0.0 { a } else { -a };
        let inv_a = T::one() / a;
        let h_over_abs_a = h / abs_a;
        let v1 = -(df_r * h_over_abs_a);
        let p = w2 * (T::one() - w2);
        let s2_p_a = self.s2 * p * inv_a;
        let a2m1 = alpha * alpha - T::one();
        let bracket_over_s2 = a2m1 * w2 * inv_a - alpha + self.s2 * s2_p_a
            - alpha * s2_p_a * (self.s1 * inv_a * 3.0 - T::one())
            + self.s1 * self.s2 * s2_p_a * inv_a * (s2_p_a * 3.0 + (T::one() - w2 * 2.0));
        let v2 = df_r * h_over_abs_a * bracket_over_s2 * inv_a;
        (v1, v2)
    }
}

/// Find the positive band `(r1, r2)` and peak height `u_max` of a strictly concave function
/// `u(z)` with unique global maximum at `z_c` clipped to `[z_lo_cut, z_hi_cut]`.
/// Returns `Ok(None)` when `u(z) <= 0` throughout `[z_lo_cut, z_hi_cut]` (or tangent to machine precision).
#[allow(clippy::type_complexity)]
fn solve_concave_positive_band<T: Real>(
    z_c: f64,
    z_lo_cut: f64,
    z_hi_cut: f64,
    slope_floor: f64,
    eval_u: impl Fn(f64) -> (f64, f64),
    lift_root: impl Fn(f64) -> Result<T, QlError>,
) -> Result<Option<(RootPos<T>, RootPos<T>, bool)>, QlError> {
    if z_c >= z_hi_cut {
        if eval_u(z_hi_cut).0 <= 0.0 {
            return Ok(None);
        }
        let r1 = if eval_u(z_lo_cut).0 >= 0.0 {
            RootPos::BelowCut
        } else {
            let z1 = solve_monotone_root_f64(z_lo_cut, z_hi_cut, true, &eval_u);
            RootPos::Finite(lift_root(z1)?)
        };
        return Ok(Some((r1, RootPos::AboveCut, false)));
    }
    if z_c <= z_lo_cut {
        if eval_u(z_lo_cut).0 <= 0.0 {
            return Ok(None);
        }
        let r2 = if eval_u(z_hi_cut).0 >= 0.0 {
            RootPos::AboveCut
        } else {
            let z2 = solve_monotone_root_f64(z_lo_cut, z_hi_cut, false, &eval_u);
            RootPos::Finite(lift_root(z2)?)
        };
        return Ok(Some((RootPos::BelowCut, r2, false)));
    }
    let u_max = eval_u(z_c).0;
    if u_max <= 0.0 {
        return Ok(None);
    }
    let r1 = if eval_u(z_lo_cut).0 >= 0.0 {
        RootPos::BelowCut
    } else {
        let z1 = solve_monotone_root_f64(z_lo_cut, z_c, true, &eval_u);
        if eval_u(z1).1.abs() <= slope_floor {
            return Ok(None);
        }
        RootPos::Finite(lift_root(z1)?)
    };
    let r2 = if eval_u(z_hi_cut).0 >= 0.0 {
        RootPos::AboveCut
    } else {
        let z2 = solve_monotone_root_f64(z_c, z_hi_cut, false, &eval_u);
        if eval_u(z2).1.abs() <= slope_floor {
            return Ok(None);
        }
        RootPos::Finite(lift_root(z2)?)
    };
    Ok(Some((r1, r2, u_max < 0.25)))
}

/// Exact 1D single-factor Gaussian spread option pricer for the comonotonic ($\rho = +1$)
/// and anti-comonotonic ($\rho = -1$) singular limits with $s_{11} > 0, s_{22} > 0$, plus
/// optional 2-term Price-theorem covariance expansion in `delta_s12` for near-singular $|\rho| \to 1$.
/// Returns `Ok(None)` only when `delta_s12` requests a near-singular expansion too close to
/// tangency/inflection so the caller can fall back to root-seeded conditional BS quadrature.
fn gaussian_single_factor_spread_price<T: Real>(
    spec: &SpreadOptionSpec<T>,
    s11: T,
    s12: T,
    s22: T,
    delta_s12: Option<(T, f64)>,
    rates: BsSpreadRates<T>,
) -> Result<Option<T>, QlError> {
    let df_r = (-rates.rate * spec.expiry).exp();
    let f1 = spec.weight1 * spec.spot1 * ((rates.rate - rates.div_yields[0]) * spec.expiry).exp();
    let f2 = spec.weight2 * spec.spot2 * ((rates.rate - rates.div_yields[1]) * spec.expiry).exp();
    let s1 = s11.sqrt();
    let s2 = if s12.val() >= 0.0 {
        s22.sqrt()
    } else {
        -s22.sqrt()
    };
    let c1 = f1.ln() - s11 * 0.5;
    let c2 = f2.ln() - s22 * 0.5;
    let ctx = SingleFactorGaussianSpread {
        f1,
        f2,
        k: spec.strike,
        s1,
        s2,
        c1,
        c2,
    };

    let s1_f = s1.val();
    let s2_f = s2.val();
    let c1_f = c1.val();
    let c2_f = c2.val();
    let k_f = spec.strike.val();
    if ![s1_f, s2_f, c1_f, c2_f, k_f].iter().all(|v| v.is_finite()) {
        return Err(QlError::InvalidArgument(
            "non-finite single-factor Gaussian spread inputs",
        ));
    }
    let z_lo_cut = s1_f.min(s2_f).min(0.0) - 40.0;
    let z_hi_cut = s1_f.max(s2_f).max(0.0) + 40.0;
    let need_price_taylor =
        delta_s12.is_some_and(|(d, _)| d.val() != 0.0 || d.has_nonzero_derivative_lanes());
    let sd_cond_f = delta_s12.map_or(0.0, |(_, sc)| sc);
    let can_fallback = sd_cond_f > 0.0 && k_f > 0.0;
    let mut roots = [(T::zero(), T::zero()); 2];
    let mut n_roots = 0usize;

    let mut price = if k_f > 0.0 {
        let ln_k = spec.strike.ln();
        let ln_k_f = ln_k.val();
        let eval_r_pos = |z: f64| -> (f64, f64) {
            let a1 = c1_f + s1_f * z;
            let a2 = c2_f + s2_f * z;
            let r = a1 - log_add_exp(a2, ln_k_f);
            let w2 = sigmoid_log_ratio(a2, ln_k_f);
            (r, s1_f - s2_f * w2)
        };
        if s1_f == s2_f {
            let df_f = f1.val() - f2.val();
            if df_f <= 0.0
                && can_fallback
                && eval_r_pos(s1_f.max(0.0) + 10.0).0 >= -12.0 * sd_cond_f
            {
                return Ok(None);
            }
            let root = if df_f <= 0.0 {
                RootPos::AboveCut
            } else {
                let z_bs = ((k_f / df_f).ln() + 0.5 * s1_f * s1_f) / s1_f;
                if z_bs >= z_hi_cut {
                    RootPos::AboveCut
                } else if z_bs <= z_lo_cut {
                    RootPos::BelowCut
                } else {
                    RootPos::Finite(ctx.lift_root_k_pos(z_bs, ln_k)?)
                }
            };
            if need_price_taylor && let RootPos::Finite(z) = root {
                roots[n_roots] = (z, sigmoid_log_ratio(c2 + s2 * z, ln_k));
                n_roots += 1;
            }
            ctx.price_single_root(root, true, df_r, spec.option_type)
        } else if s1_f > s2_f {
            // Strictly increasing residual: covers rho = -1 (s2 < 0) and comonotonic s1 > s2 > 0.
            let root = if eval_r_pos(z_hi_cut).0 <= 0.0 {
                RootPos::AboveCut
            } else if eval_r_pos(z_lo_cut).0 >= 0.0 {
                RootPos::BelowCut
            } else {
                let z_star = solve_monotone_root_f64(z_lo_cut, z_hi_cut, true, eval_r_pos);
                RootPos::Finite(ctx.lift_root_k_pos(z_star, ln_k)?)
            };
            if need_price_taylor && let RootPos::Finite(z) = root {
                roots[n_roots] = (z, sigmoid_log_ratio(c2 + s2 * z, ln_k));
                n_roots += 1;
            }
            ctx.price_single_root(root, true, df_r, spec.option_type)
        } else {
            // Strictly concave residual (0 < s1 < s2): 0 or 2 roots around peak z_c.
            let z_c = ((s1_f / (s2_f - s1_f)).ln() + ln_k_f - c2_f) / s2_f;
            if can_fallback
                && z_c > z_lo_cut
                && z_c < z_hi_cut
                && eval_r_pos(z_c).0.abs() <= 12.0 * sd_cond_f
            {
                return Ok(None);
            }
            match solve_concave_positive_band(
                z_c,
                z_lo_cut,
                z_hi_cut,
                1e-14 * (s1_f + s2_f),
                eval_r_pos,
                |z| ctx.lift_root_k_pos(z, ln_k),
            )? {
                None => ctx.combine_with_parity(T::zero(), true, df_r, spec.option_type),
                Some((r1, r2, near_tangent)) => {
                    if need_price_taylor {
                        for r in [r1, r2] {
                            if let RootPos::Finite(z) = r {
                                roots[n_roots] = (z, sigmoid_log_ratio(c2 + s2 * z, ln_k));
                                n_roots += 1;
                            }
                        }
                    }
                    ctx.price_two_root_band(
                        r1,
                        r2,
                        true,
                        near_tangent,
                        df_r,
                        spec.option_type,
                        |a, b| ctx.gl16_call_band_k_pos(a, b, ln_k),
                    )
                }
            }
        }
    } else if k_f == 0.0 {
        let diff_s = s1_f - s2_f;
        if diff_s.abs() <= 1e-14 * s1_f.max(s2_f.abs()) {
            let diff = df_r * ctx.fwd_spread();
            if spec.option_type.is_call() {
                diff.max_val(T::zero())
            } else {
                (-diff).max_val(T::zero())
            }
        } else {
            let z0 = (c2 - c1) / (s1 - s2);
            let z0_f = z0.val();
            let root = if z0_f >= z_hi_cut {
                RootPos::AboveCut
            } else if z0_f <= z_lo_cut {
                RootPos::BelowCut
            } else {
                let z_lifted = if spec.strike.has_nonzero_derivative_lanes() {
                    let y1_at_z0 = (c1 + s1 * z0).exp();
                    z0 + spec.strike / (y1_at_z0 * (s1 - s2))
                } else {
                    z0
                };
                RootPos::Finite(z_lifted)
            };
            if need_price_taylor && let RootPos::Finite(z) = root {
                let w2 = if spec.strike.has_nonzero_derivative_lanes() {
                    let y2 = (c2 + s2 * z).exp();
                    y2 / (y2 + spec.strike)
                } else {
                    T::one()
                };
                roots[n_roots] = (z, w2);
                n_roots += 1;
            }
            ctx.price_single_root(root, diff_s > 0.0, df_r, spec.option_type)
        }
    } else {
        let m = -spec.strike;
        let ln_m = m.ln();
        let ln_m_f = ln_m.val();
        let eval_r_neg = |z: f64| -> (f64, f64) {
            let a1 = c1_f + s1_f * z;
            let a2 = c2_f + s2_f * z;
            let r = log_add_exp(a1, ln_m_f) - a2;
            let w1 = sigmoid_log_ratio(a1, ln_m_f);
            (r, s1_f * w1 - s2_f)
        };
        let mut push_k_neg_root = |r: RootPos<T>| {
            if need_price_taylor && let RootPos::Finite(z) = r {
                let w1 = sigmoid_log_ratio(c1 + s1 * z, ln_m);
                if w1.val() > 1e-100 {
                    roots[n_roots] = (z, T::one() / w1);
                    n_roots += 1;
                }
            }
        };
        if s1_f == s2_f {
            let df_f = f2.val() - f1.val();
            let root = if df_f <= 0.0 {
                RootPos::AboveCut
            } else {
                let z_bs = ((m.val() / df_f).ln() + 0.5 * s1_f * s1_f) / s1_f;
                if z_bs >= z_hi_cut {
                    RootPos::AboveCut
                } else if z_bs <= z_lo_cut {
                    RootPos::BelowCut
                } else {
                    RootPos::Finite(ctx.lift_root_k_neg(z_bs, ln_m)?)
                }
            };
            push_k_neg_root(root);
            ctx.price_single_root(root, false, df_r, spec.option_type)
        } else if s2_f < 0.0 {
            // Anti-comonotonic (s2 < 0 < s1): strictly increasing.
            let root = if eval_r_neg(z_hi_cut).0 <= 0.0 {
                RootPos::AboveCut
            } else if eval_r_neg(z_lo_cut).0 >= 0.0 {
                RootPos::BelowCut
            } else {
                let z_star = solve_monotone_root_f64(z_lo_cut, z_hi_cut, true, eval_r_neg);
                RootPos::Finite(ctx.lift_root_k_neg(z_star, ln_m)?)
            };
            push_k_neg_root(root);
            ctx.price_single_root(root, true, df_r, spec.option_type)
        } else if s1_f < s2_f {
            // Strictly decreasing (0 < s1 < s2).
            let root = if eval_r_neg(z_lo_cut).0 <= 0.0 {
                RootPos::BelowCut
            } else if eval_r_neg(z_hi_cut).0 >= 0.0 {
                RootPos::AboveCut
            } else {
                let z_star = solve_monotone_root_f64(z_lo_cut, z_hi_cut, false, eval_r_neg);
                RootPos::Finite(ctx.lift_root_k_neg(z_star, ln_m)?)
            };
            push_k_neg_root(root);
            ctx.price_single_root(root, false, df_r, spec.option_type)
        } else {
            // Strictly concave Put residual u(z) = -r_neg(z) (s1 > s2 > 0): 0 or 2 roots around z_c.
            let z_c = ((s2_f / (s1_f - s2_f)).ln() + ln_m_f - c1_f) / s1_f;
            let eval_u_put = |z: f64| -> (f64, f64) {
                let (r, dr) = eval_r_neg(z);
                (-r, -dr)
            };
            match solve_concave_positive_band(
                z_c,
                z_lo_cut,
                z_hi_cut,
                1e-14 * (s1_f + s2_f),
                eval_u_put,
                |z| ctx.lift_root_k_neg(z, ln_m),
            )? {
                None => ctx.combine_with_parity(T::zero(), false, df_r, spec.option_type),
                Some((r1, r2, near_tangent)) => {
                    push_k_neg_root(r1);
                    push_k_neg_root(r2);
                    ctx.price_two_root_band(
                        r1,
                        r2,
                        false,
                        near_tangent,
                        df_r,
                        spec.option_type,
                        |a, b| ctx.gl16_put_band_k_neg(a, b, m, ln_m),
                    )
                }
            }
        }
    };

    if need_price_taylor && let Some((ds12, _)) = delta_s12 {
        let mut v1_tot = T::zero();
        let mut v2_tot = T::zero();
        let slope_tol = 1e-10 * (s1_f + s2_f.abs());
        for &(z, w2) in &roots[..n_roots] {
            let a_val = (s1 - s2 * w2).val().abs();
            if a_val <= slope_tol {
                if can_fallback {
                    return Ok(None);
                }
                continue;
            }
            let (v1_i, v2_i) = ctx.price_cov_terms_at_root(z, w2, df_r);
            if !v1_i.all_lanes_finite() || !v2_i.all_lanes_finite() {
                if can_fallback {
                    return Ok(None);
                }
                continue;
            }
            if can_fallback
                && v1_i.val().abs() > 1e-300
                && (v2_i.val() * ds12.val() / v1_i.val()).abs() > 1e-3
            {
                return Ok(None);
            }
            v1_tot += v1_i;
            v2_tot += v2_i;
        }
        if can_fallback
            && v1_tot.val().abs() > 1e-300
            && (v2_tot.val() * ds12.val() / v1_tot.val()).abs() > 1e-3
        {
            return Ok(None);
        }
        price += v1_tot * ds12 + v2_tot * (ds12 * ds12 * 0.5);
    }

    if !price.all_lanes_finite() {
        return Err(QlError::InvalidArgument(
            "non-finite single-factor Gaussian spread price",
        ));
    }
    Ok(Some(price))
}

/// Adaptive 16-point Gauss–Legendre nodes over $Z_1 \sim \mathcal{N}(0, 1)$ on $[z_{\text{lo}}, z_{\text{hi}}]$,
/// seeding the exact stationary point and root(s) of
/// $r_1(z) = \ln F_2 - \frac{1}{2}\beta_2^2 + \beta_2 z - \ln(F_1 e^{-\frac{1}{2}s_{11} + \text{sd}_1 z} - K)$
/// with graded $\text{sd}_{\text{cond},2} / |r_1'(z^*)|$-scaled transition panels and adaptive $d_1$-span splitting.
fn build_conditional_z1_nodes(
    dom: ConditionalDomainF64,
    sd1: f64,
    beta2: f64,
    win: SeedWindow,
    z_k: Option<f64>,
) -> Vec<(f64, f64)> {
    let (c1, c2) = (dom.ln_f1 - 0.5 * sd1 * sd1, dom.ln_f2 - 0.5 * beta2 * beta2);
    let ln_f1_over_k = if dom.k > 0.0 {
        ln_ratio_near_one(dom.f1, dom.k)
    } else {
        0.0
    };
    let ln_m = if dom.k < 0.0 { (-dom.k).ln() } else { 0.0 };
    let small_vol = sd1 <= 1e-3 && beta2.abs() <= 1e-3;
    let eval_r1 = |z: f64| -> (f64, f64) {
        if dom.k > 0.0 {
            let u = ln_f1_over_k - 0.5 * sd1 * sd1 + sd1 * z;
            if u <= 0.0 {
                return (f64::INFINITY, f64::NEG_INFINITY);
            }
            let ln_keff = if u > 36.0 {
                dom.ln_k + u + (-(-u).exp()).ln_1p()
            } else {
                dom.ln_k + u.exp_m1().ln()
            };
            let r1 = if small_vol && u <= 36.0 {
                let e1_m1 = (-0.5 * sd1 * sd1 + sd1 * z).exp_m1();
                let e2_m1 = (-0.5 * beta2 * beta2 + beta2 * z).exp_m1();
                let rel = ((dom.f2 - dom.f1 + dom.k) + dom.f2 * e2_m1 - dom.f1 * e1_m1)
                    / (dom.k * u.exp_m1());
                if rel.abs() < 0.5 {
                    rel.ln_1p()
                } else {
                    c2 + beta2 * z - ln_keff
                }
            } else {
                c2 + beta2 * z - ln_keff
            };
            (r1, beta2 + sd1 / (-u).exp_m1())
        } else if dom.k == 0.0 {
            ((c2 - c1) + (beta2 - sd1) * z, beta2 - sd1)
        } else {
            let a1 = c1 + sd1 * z;
            (
                c2 + beta2 * z - log_add_exp(a1, ln_m),
                beta2 - sd1 * sigmoid_log_ratio(a1, ln_m),
            )
        }
    };
    let mut seeded = Vec::with_capacity(32);
    if sd1 > 0.0 && win.sd_cond > 0.0 {
        if dom.k > 0.0 {
            let eval_neg = |z: f64| -> (f64, f64) {
                let (r, dr) = eval_r1(z);
                (-r, -dr)
            };
            if beta2 > sd1 {
                let zk = z_k.unwrap_or_else(|| (-ln_f1_over_k + 0.5 * sd1 * sd1) / sd1);
                let z_c = zk + (sd1 / (beta2 - sd1)).ln_1p() / sd1;
                win.concave(&mut seeded, z_c, beta2 * (beta2 - sd1), &eval_neg);
            } else {
                win.monotone(&mut seeded, true, f64::INFINITY, &eval_neg);
            }
        } else if dom.k == 0.0 {
            let slope = beta2 - sd1;
            if slope.abs() > 1e-300 {
                win.transition(&mut seeded, (c1 - c2) / slope, win.sd_cond / slope.abs());
            }
        } else if 0.0 < beta2 && beta2 < sd1 {
            let z_c = ((beta2 / (sd1 - beta2)).ln() + ln_m - c1) / sd1;
            win.concave(&mut seeded, z_c, beta2 * (sd1 - beta2), &eval_r1);
        } else {
            win.monotone(&mut seeded, beta2 >= sd1, f64::INFINITY, &eval_r1);
        }
    }
    win.refine(&seeded, |z| {
        let r = eval_r1(z).0;
        if !r.is_finite() {
            if r.is_sign_positive() { 1e6 } else { -1e6 }
        } else {
            (r / win.sd_cond + 0.5 * win.sd_cond).clamp(-1e6, 1e6)
        }
    })
}

/// Conditional Black–Scholes spread pricer conditioning on $Z_1$ for non-singular asymmetric
/// regimes where $s_{11} \ll s_{22}$ ($s_{11} \le 10^{-18} < s_{22}$).
fn gaussian_conditional_on_z1_spread_price<T: Real>(
    spec: &SpreadOptionSpec<T>,
    s11: T,
    sd1: T,
    beta2: T,
    sd_cond2: T,
    rates: BsSpreadRates<T>,
) -> Result<T, QlError> {
    let df_r = (-rates.rate * spec.expiry).exp();
    let f1 = spec.weight1 * spec.spot1 * ((rates.rate - rates.div_yields[0]) * spec.expiry).exp();
    let f2 = spec.weight2 * spec.spot2 * ((rates.rate - rates.div_yields[1]) * spec.expiry).exp();
    let (ln_f1, ln_f2, k_val) = (f1.ln(), f2.ln(), spec.strike.val());
    let z_lo_base = 0.0_f64.min(beta2.val()).min(sd1.val()) - 10.0;
    let z_hi = 0.0_f64.max(beta2.val()).max(sd1.val()) + 10.0;

    let (z_lo, z_k_opt, full_domain) = if k_val > 0.0 {
        let z_k_f = (-ln_ratio_near_one(f1.val(), k_val) + 0.5 * s11.val()) / sd1.val();
        if z_k_f >= z_hi {
            return Ok(apply_spread_parity(
                T::zero(),
                spec,
                rates.rate,
                rates.div_yields,
                spec.expiry,
            ));
        } else if z_k_f > z_lo_base {
            (z_k_f, Some(z_k_f), false)
        } else {
            (z_lo_base, Some(z_k_f), true)
        }
    } else {
        (z_lo_base, None, true)
    };

    let nodes = build_conditional_z1_nodes(
        ConditionalDomainF64 {
            f1: f1.val(),
            f2: f2.val(),
            k: k_val,
            ln_f1: ln_f1.val(),
            ln_f2: ln_f2.val(),
            ln_k: if k_val > 0.0 { k_val.ln() } else { 0.0 },
        },
        sd1.val(),
        beta2.val(),
        SeedWindow {
            lo: z_lo,
            hi: z_hi,
            sd_cond: sd_cond2.val(),
        },
        z_k_opt,
    );

    let integrate_put = full_domain && f1.val() > f2.val() + k_val;
    let inv_sqrt_tau = 1.0 / TAU.sqrt();
    let ln_k = if k_val > 0.0 {
        spec.strike.ln()
    } else if k_val < 0.0 {
        (-spec.strike).ln()
    } else {
        T::zero()
    };
    let ln_f1_over_k = if k_val > 0.0 {
        ln_ratio_near_one(f1, spec.strike)
    } else {
        T::zero()
    };
    let small_cond = sd_cond2.val() <= 1e-3;
    let small_all = small_cond && sd1.val() <= 1e-3 && beta2.val().abs() <= 1e-3;
    let fwd_spread = f1 - f2 - spec.strike;

    let mut sum = T::zero();
    for &(z, wt) in &nodes {
        let z_t = T::from_f64(z);
        let phi_z = (-0.5 * z * z).exp() * inv_sqrt_tau;
        let ln_f2c = ln_f2 - beta2 * beta2 * 0.5 + beta2 * z;
        let f2_phi = f2 * (z_t - beta2).norm_pdf();

        let (ln_keff, keff_phi, u_pos) = if k_val > 0.0 {
            let u = ln_f1_over_k - s11 * 0.5 + sd1 * z;
            if u.val() <= 0.0 {
                continue;
            }
            if u.val() > 36.0 {
                (
                    ln_k + u + (-(-u).exp()).ln_1p(),
                    f1 * (z_t - sd1).norm_pdf() - spec.strike * phi_z,
                    Some(u),
                )
            } else {
                let em1 = u.exp_m1();
                (ln_k + em1.ln(), spec.strike * em1 * phi_z, Some(u))
            }
        } else if k_val == 0.0 {
            (
                ln_f1 - s11 * 0.5 + sd1 * z,
                f1 * (z_t - sd1).norm_pdf(),
                None,
            )
        } else {
            let a1 = ln_f1 - s11 * 0.5 + sd1 * z;
            (
                log_add_exp(a1, ln_k),
                f1 * (z_t - sd1).norm_pdf() - spec.strike * phi_z,
                None,
            )
        };

        let r1 = if small_all
            && let Some(u) = u_pos
            && u.val() <= 36.0
        {
            let e1_m1 = (-s11 * 0.5 + sd1 * z).exp_m1();
            let e2_m1 = (-beta2 * beta2 * 0.5 + beta2 * z).exp_m1();
            let rel = (-fwd_spread + f2 * e2_m1 - f1 * e1_m1) / (spec.strike * u.exp_m1());
            if rel.val().abs() < 0.5 {
                rel.ln_1p()
            } else {
                ln_f2c - ln_keff
            }
        } else {
            ln_f2c - ln_keff
        };

        let term = if small_cond {
            let delta_phi = if r1.val().abs() < 0.5 {
                keff_phi * r1.exp_m1()
            } else {
                f2_phi - keff_phi
            };
            bs_small_cond_term(r1, sd_cond2, f2_phi, delta_phi, integrate_put).1
        } else {
            let d1 = r1 / sd_cond2 + sd_cond2 * 0.5;
            let d2 = d1 - sd_cond2;
            if integrate_put {
                f2_phi * d1.norm_cdf() - keff_phi * d2.norm_cdf()
            } else {
                keff_phi * (-d2).norm_cdf() - f2_phi * (-d1).norm_cdf()
            }
        };
        sum += term * wt;
    }

    let price = combine_spread_otm_parity(
        df_r * sum,
        !integrate_put,
        fwd_spread,
        df_r,
        spec.option_type,
    );
    if !price.all_lanes_finite() {
        return Err(QlError::InvalidArgument(
            "non-finite conditional-Z1 Gaussian spread price",
        ));
    }
    Ok(price)
}

#[allow(clippy::too_many_arguments)]
fn single_leg_dirac_bs_price<T: Real>(
    df_r: T,
    f_act: T,
    f_tiny: T,
    k_eff: T,
    s_act: T,
    s12: T,
    s_tiny: T,
    want_active_call: bool,
) -> T {
    if k_eff.val() <= 0.0 {
        return if want_active_call {
            df_r * (f_act - k_eff)
        } else {
            T::zero()
        };
    }
    let sd = s_act.sqrt();
    let beta = s12 / sd;
    let d1 = (f_act / k_eff).ln() / sd + sd * 0.5;
    let d2 = d1 - sd;
    let z_star = -d2;
    let conv = if z_star.val().abs() < 38.0 {
        df_r * (f_tiny * (f_tiny / k_eff) * z_star.norm_pdf() / sd * 0.5)
            * (s_tiny + (z_star * z_star - T::one()) * beta * beta)
    } else {
        T::zero()
    };
    if f_act.val() <= k_eff.val() {
        let act_call = df_r
            * (f_act * d1.norm_cdf() - k_eff * d2.norm_cdf()
                + f_tiny * (d2.norm_cdf() - (beta - z_star).norm_cdf()))
            + conv;
        if want_active_call {
            act_call
        } else {
            act_call + df_r * (k_eff - f_act)
        }
    } else {
        let act_put = df_r
            * (k_eff * (-d2).norm_cdf() - f_act * (-d1).norm_cdf()
                + f_tiny * ((z_star - beta).norm_cdf() - (-d2).norm_cdf()))
            + conv;
        if want_active_call {
            act_put + df_r * (f_act - k_eff)
        } else {
            act_put
        }
    }
}

pub(super) fn gaussian_conditional_spread_price_exact<T: Real>(
    spec: &SpreadOptionSpec<T>,
    s11: T,
    s12: T,
    s22: T,
    exact_gap: Option<GaussianSingularGap<T>>,
    rates: BsSpreadRates<T>,
) -> Result<T, QlError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let s11_f = s11.val();
        let s22_f = s22.val();
        let both_zero = s11_f == 0.0 && s22_f == 0.0;
        let (dirac_s22, dirac_s11) = if !both_zero && (s11_f <= 1e-24 || s22_f <= 1e-24) {
            let t_f = spec.expiry.val();
            let f1_val = spec.weight1.val()
                * spec.spot1.val()
                * ((rates.rate.val() - rates.div_yields[0].val()) * t_f).exp();
            let f2_val = spec.weight2.val()
                * spec.spot2.val()
                * ((rates.rate.val() - rates.div_yields[1].val()) * t_f).exp();
            let d1 = f1_val * s11_f.sqrt();
            let d2 = f2_val * s22_f.sqrt();
            let use_s22 = s22_f == 0.0 || (s22_f <= 1e-24 && d2 <= 1e-6 * d1);
            let use_s11 = s11_f == 0.0 || (s11_f <= 1e-24 && d1 <= 1e-6 * d2);
            (use_s22, use_s11)
        } else {
            (false, false)
        };
        if both_zero || dirac_s22 || dirac_s11 {
            let df_r = (-rates.rate * spec.expiry).exp();
            let f1 = spec.weight1
                * spec.spot1
                * ((rates.rate - rates.div_yields[0]) * spec.expiry).exp();
            let f2 = spec.weight2
                * spec.spot2
                * ((rates.rate - rates.div_yields[1]) * spec.expiry).exp();
            let price = if both_zero {
                let diff = df_r * (f1 - f2 - spec.strike);
                if spec.option_type.is_call() {
                    diff.max_val(T::zero())
                } else {
                    (-diff).max_val(T::zero())
                }
            } else if dirac_s22 {
                single_leg_dirac_bs_price(
                    df_r,
                    f1,
                    f2,
                    f2 + spec.strike,
                    s11,
                    s12,
                    s22,
                    spec.option_type.is_call(),
                )
            } else {
                single_leg_dirac_bs_price(
                    df_r,
                    f2,
                    f1,
                    f1 - spec.strike,
                    s22,
                    s12,
                    s11,
                    !spec.option_type.is_call(),
                )
            };
            if !price.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite single-leg Gaussian spread price",
                ));
            }
            return Ok(price);
        }

        let gap = if let Some(g) = exact_gap {
            g
        } else {
            let sd1 = s11.sqrt();
            let sd2 = s22.sqrt();
            let beta1 = s12 / sd2;
            let beta2 = s12 / sd1;
            let v_cond1 = s11 - beta1 * beta1;
            let v_cond2 = s22 - beta2 * beta2;
            let prod = (s11 * s22).sqrt();
            let delta_s12 = if s12.val() >= 0.0 {
                s12 - prod
            } else {
                s12 + prod
            };
            GaussianSingularGap {
                sd1,
                sd2,
                beta1,
                beta2,
                v_cond1,
                sd_cond1: v_cond1.sqrt(),
                sd_cond2: v_cond2.sqrt(),
                delta_s12,
            }
        };
        let strictly_singular = gap.v_cond1.val() <= 1e-28 * s11.val()
            || (spec.strike.val() <= 0.0 && gap.v_cond1.val() <= 1e-14 * s11.val());
        if strictly_singular {
            let taylor =
                if gap.delta_s12.val() != 0.0 || gap.delta_s12.has_nonzero_derivative_lanes() {
                    Some((gap.delta_s12, 0.0))
                } else {
                    None
                };
            return gaussian_single_factor_spread_price(spec, s11, s12, s22, taylor, rates)?.ok_or(
                QlError::InvalidArgument("singular Gaussian spread evaluation failed"),
            );
        }
        if gap.v_cond1.val() <= 1e-8 * s11.val() && spec.strike.val() > 0.0 {
            let sd_cond_f = gap.v_cond1.val().sqrt();
            if let Some(price) = gaussian_single_factor_spread_price(
                spec,
                s11,
                s12,
                s22,
                Some((gap.delta_s12, sd_cond_f)),
                rates,
            )? {
                return Ok(price);
            }
        }
        if let Some(price) =
            gaussian_spread::try_tiny_leg_cv_spread_price(spec, rates, s11, s12, s22, gap)
        {
            if !price.all_lanes_finite() {
                return Err(QlError::InvalidArgument(
                    "non-finite control-variate Gaussian spread price",
                ));
            }
            return Ok(price);
        }
        if s11.val() <= 1e-18 && s22.val() > 1e-12 {
            return gaussian_conditional_on_z1_spread_price(
                spec,
                s11,
                gap.sd1,
                gap.beta2,
                gap.sd_cond2,
                rates,
            );
        }
        let nodes = build_conditional_bs_nodes_for_spec(
            spec,
            rates,
            gap.sd2.val(),
            gap.beta1.val(),
            gap.sd_cond1.val(),
        );
        let moments = ConditionalBsMoments {
            sd2: gap.sd2,
            sd2_sq: s22,
            beta: gap.beta1,
            sd_cond: gap.sd_cond1,
        };
        let (price, _, _) = conditional_bs_spread_quad(spec, rates, moments, &nodes, None);
        if !price.all_lanes_finite() {
            return Err(QlError::InvalidArgument(
                "non-finite conditional Gaussian spread price",
            ));
        }
        Ok(price)
    })
}
