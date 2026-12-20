use super::{
    BsSpreadRates, SeedWindow, SpreadOptionSpec, bs_small_cond_term, ln_ratio_near_one,
    raw_unit_cumulants,
};
use crate::LevyModel;
use ql_ad::Real;
use std::f64::consts::TAU;

/// 4-point Gauss–Legendre nodes on $[0, 1]$ paired with $(1 - \theta_i) w_i$.
const GL4_THETA_WEIGHTED: [(f64, f64); 4] = [
    (0.069_431_844_202_973_71, 0.161_851_320_862_310_3),
    (0.330_009_478_207_571_87, 0.218_465_536_295_380_6),
    (0.669_990_521_792_428_1, 0.107_607_041_135_892_5),
    (0.930_568_155_797_026_2, 0.012_076_101_706_416_632),
];

/// 8-point Gauss–Legendre nodes on $[0, 1]$ paired with $(1 - \theta_i) w_i$.
const GL8_THETA_WEIGHTED: [(f64, f64); 8] = [
    (0.019_855_071_751_231_856, 0.049_609_318_219_529_33),
    (0.101_666_761_293_186_64, 0.099_886_137_453_735_67),
    (0.237_233_795_041_835_5, 0.119_642_413_873_215_45),
    (0.408_282_678_752_175_1, 0.107_303_138_380_335_37),
    (0.591_717_321_247_825, 0.074_038_753_308_845_6),
    (0.762_766_204_958_164_5, 0.037_210_909_065_728_19),
    (0.898_333_238_706_813_4, 0.011_304_379_772_951_569),
    (0.980_144_928_248_768_2, 0.001_004_949_925_658_796_3),
];

#[derive(Clone, Copy)]
pub(super) struct GaussianSingularGap<T: Real> {
    pub(super) sd1: T,
    pub(super) sd2: T,
    pub(super) beta1: T,
    pub(super) beta2: T,
    pub(super) v_cond1: T,
    pub(super) sd_cond1: T,
    pub(super) sd_cond2: T,
    pub(super) delta_s12: T,
}

impl<T: Real> GaussianSingularGap<T> {
    #[inline]
    pub(super) fn zero() -> Self {
        let z = T::zero();
        Self {
            sd1: z,
            sd2: z,
            beta1: z,
            beta2: z,
            v_cond1: z,
            sd_cond1: z,
            sd_cond2: z,
            delta_s12: z,
        }
    }
}

#[inline]
fn is_passive_zero<T: Real>(x: T) -> bool {
    x.val() == 0.0 && !x.has_nonzero_derivative_lanes()
}

#[inline]
fn unit_diffusion_vol_and_raw_var<T: Real, M: LevyModel<T>>(model: &M) -> (T, Option<T>) {
    if let Some(sig) = model.gaussian_diffusion_vol() {
        (sig, None)
    } else {
        let c2 = raw_unit_cumulants(model).1;
        (c2.sqrt(), Some(c2))
    }
}

#[inline]
fn has_active_zero_var<T: Real>(c2: Option<T>) -> bool {
    c2.is_some_and(|v| v.val() == 0.0 && v.has_nonzero_derivative_lanes())
}

#[inline]
fn dot<T: Real>(a: &[T], b: &[T]) -> T {
    let mut acc = T::zero();
    for (&x, &y) in a.iter().zip(b) {
        if !is_passive_zero(x) && !is_passive_zero(y) {
            acc += x * y;
        }
    }
    acc
}

/// Normalize `w` by factoring out its max-primal component before squaring so unit-direction
/// division never amplifies tiny-vol `Dual2` rounding. Returns `None` if all primal entries are 0.
fn normalize_unit_vec<T: Real>(w: &[T]) -> Option<(T, Vec<T>)> {
    let mut p_star = 0usize;
    let mut max_abs = 0.0_f64;
    for (i, x) in w.iter().enumerate() {
        let a = x.val().abs();
        if a > max_abs {
            max_abs = a;
            p_star = i;
        }
    }
    if max_abs == 0.0 {
        return None;
    }
    let sgn = if w[p_star].val() >= 0.0 { 1.0 } else { -1.0 };
    let w_abs = w[p_star] * sgn;
    let mut scaled = vec![T::zero(); w.len()];
    let mut sum_sq = T::one();
    let mut has_other = false;
    for (i, &x) in w.iter().enumerate() {
        if i == p_star {
            scaled[i] = T::from_f64(sgn);
        } else if !is_passive_zero(x) {
            // Exact algebraic shift q0 + (x - w_abs * q0) / w_abs (|q0| <= 1) eliminates
            // O(1 / w_abs^2) Dual2 reciprocal-product cancellation while preserving all jets.
            let q0 = x.val() / w_abs.val();
            let rem = x - w_abs * q0;
            let r = if is_passive_zero(rem) {
                T::from_f64(q0)
            } else {
                rem / w_abs + q0
            };
            sum_sq += r * r;
            scaled[i] = r;
            has_other = true;
        }
    }
    if !has_other {
        return Some((w_abs, scaled));
    }
    let n_tilde = sum_sq.sqrt();
    for r in &mut scaled {
        if !is_passive_zero(*r) {
            *r /= n_tilde;
        }
    }
    Some((w_abs * n_tilde, scaled))
}

/// Return `(\sum_{p < q} (a_p b_q - a_q b_p)^2, ||a \wedge b||_2)` via max-component normalization.
fn exterior_cross<T: Real>(a: &[T], b: &[T]) -> (T, T) {
    let n = a.len();
    let mut terms = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    let mut sq = T::zero();
    for p in 0..n {
        for q in (p + 1)..n {
            let t1_zero = is_passive_zero(a[p]) || is_passive_zero(b[q]);
            let t2_zero = is_passive_zero(a[q]) || is_passive_zero(b[p]);
            if t1_zero && t2_zero {
                continue;
            }
            let v = match (t1_zero, t2_zero) {
                (false, true) => a[p] * b[q],
                (true, false) => -(a[q] * b[p]),
                (false, false) => a[p] * b[q] - a[q] * b[p],
                (true, true) => unreachable!(),
            };
            sq += v * v;
            terms.push(v);
        }
    }
    let norm = normalize_unit_vec(&terms).map_or(T::zero(), |(m, _)| m);
    (sq, norm)
}

pub(super) fn gaussian_cov_and_singular_gap_bs<T: Real>(
    sig1: T,
    sig2: T,
    rho: T,
    expiry: T,
) -> (T, T, T, GaussianSingularGap<T>) {
    let sqrt_t = expiry.sqrt();
    let sd1 = sig1 * sqrt_t;
    let sd2 = sig2 * sqrt_t;
    let s11 = sig1 * sig1 * expiry;
    let s22 = sig2 * sig2 * expiry;
    let s12 = rho * sig1 * sig2 * expiry;
    let beta1 = rho * sd1;
    let beta2 = rho * sd2;
    let gap = if rho.val().abs() == 1.0 {
        GaussianSingularGap {
            sd1,
            sd2,
            beta1,
            beta2,
            ..GaussianSingularGap::zero()
        }
    } else {
        let one_m_r2 = (T::one() - rho) * (T::one() + rho);
        let sqrt_one_m_r2 = one_m_r2.sqrt();
        let delta_s12 = if rho.val() >= 0.0 {
            sig1 * sig2 * expiry * (rho - T::one())
        } else {
            sig1 * sig2 * expiry * (rho + T::one())
        };
        GaussianSingularGap {
            sd1,
            sd2,
            beta1,
            beta2,
            v_cond1: s11 * one_m_r2,
            sd_cond1: sd1 * sqrt_one_m_r2,
            sd_cond2: sd2 * sqrt_one_m_r2,
            delta_s12,
        }
    };
    (s11, s12, s22, gap)
}

pub(super) fn gaussian_cov_and_singular_gap_from_innovations<
    T: Real,
    Z: LevyModel<T>,
    Y: LevyModel<T>,
>(
    factors: &[Z],
    loadings: &[[T; 2]],
    idiosyncratic: &[Y; 2],
    expiry: T,
) -> (T, T, T, GaussianSingularGap<T>) {
    let n = factors.len() + 2;
    let mut u = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    let (y0_v, y0_c2) = unit_diffusion_vol_and_raw_var(&idiosyncratic[0]);
    let (y1_v, y1_c2) = unit_diffusion_vol_and_raw_var(&idiosyncratic[1]);
    u.push(y0_v);
    u.push(T::zero());
    v.push(T::zero());
    v.push(y1_v);
    let mut dropped_zero_c2_jet = has_active_zero_var(y0_c2) || has_active_zero_var(y1_c2);
    let mut s11 = y0_c2.unwrap_or_else(|| {
        if is_passive_zero(y0_v) {
            T::zero()
        } else {
            y0_v * y0_v
        }
    });
    let mut s22 = y1_c2.unwrap_or_else(|| {
        if is_passive_zero(y1_v) {
            T::zero()
        } else {
            y1_v * y1_v
        }
    });
    let mut s12 = T::zero();
    for (z, a) in factors.iter().zip(loadings) {
        let (zv, z_c2) = unit_diffusion_vol_and_raw_var(z);
        if has_active_zero_var(z_c2) {
            dropped_zero_c2_jet = true;
        }
        let uk = if is_passive_zero(a[0]) || is_passive_zero(zv) {
            T::zero()
        } else {
            a[0] * zv
        };
        let vk = if is_passive_zero(a[1]) || is_passive_zero(zv) {
            T::zero()
        } else {
            a[1] * zv
        };
        u.push(uk);
        v.push(vk);
        if let Some(c2) = z_c2 {
            if !is_passive_zero(a[0]) && !is_passive_zero(c2) {
                s11 += a[0] * a[0] * c2;
            }
            if !is_passive_zero(a[1]) && !is_passive_zero(c2) {
                s22 += a[1] * a[1] * c2;
            }
            if !is_passive_zero(a[0]) && !is_passive_zero(a[1]) && !is_passive_zero(c2) {
                s12 += a[0] * a[1] * c2;
            }
        } else {
            if !is_passive_zero(uk) {
                s11 += uk * uk;
            }
            if !is_passive_zero(vk) {
                s22 += vk * vk;
            }
            if !is_passive_zero(uk) && !is_passive_zero(vk) {
                s12 += uk * vk;
            }
        }
    }
    s11 *= expiry;
    s22 *= expiry;
    s12 *= expiry;
    let gap = if dropped_zero_c2_jet && s11.val() > 0.0 && s22.val() > 0.0 {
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
    } else if expiry.val() > 0.0
        && let (Some((un, u_hat)), Some((vn, v_hat))) =
            (normalize_unit_vec(&u), normalize_unit_vec(&v))
    {
        let sqrt_t = expiry.sqrt();
        let sd1 = un * sqrt_t;
        let sd2 = vn * sqrt_t;
        let (c1_sq, c1_norm) = exterior_cross(&v_hat, &u);
        let (_, c2_norm) = exterior_cross(&u_hat, &v);
        let (c_uv_sq, _) = exterior_cross(&u_hat, &v_hat);
        let dot_uv = dot(&u_hat, &v_hat);
        let delta_s12 = if is_passive_zero(c_uv_sq) {
            T::zero()
        } else if dot_uv.val() >= 0.0 {
            -(sd1 * sd2 * c_uv_sq) / (T::one() + dot_uv)
        } else {
            (sd1 * sd2 * c_uv_sq) / (T::one() - dot_uv)
        };
        GaussianSingularGap {
            sd1,
            sd2,
            beta1: dot(&v_hat, &u) * sqrt_t,
            beta2: dot(&u_hat, &v) * sqrt_t,
            v_cond1: c1_sq * expiry,
            sd_cond1: c1_norm * sqrt_t,
            sd_cond2: c2_norm * sqrt_t,
            delta_s12,
        }
    } else {
        GaussianSingularGap::zero()
    };
    (s11, s12, s22, gap)
}

struct TinyLegCvInputs<T: Real> {
    df_r: T,
    f_act: T,
    f_tiny: T,
    k0: T,
    s_tiny: T,
    s12: T,
    s_act: T,
    sd_tiny: T,
    beta_act: T,
    sd_cond_act: T,
    want_active_call: bool,
}

/// Exact control-variate divided-difference spread pricer for asymmetric tiny-vol regimes
/// (`s_tiny << s_act`) on full domain $K_0 > 0$.
///
/// Splits the exact conditional Black–Scholes payoff around $K_0$ into the closed-form 2-term
/// Gaussian + Stein baseline (independent of tiny-leg unit direction $\hat{u}$ or $\hat{v}$) plus
/// an $O(s_{\text{tiny}})$ integral remainder so all `Dual`, `Dual2`, and `TapeVar` intermediates
/// remain $O(1)$ without reciprocal-rotation cancellation.
pub(super) fn try_tiny_leg_cv_spread_price<T: Real>(
    spec: &SpreadOptionSpec<T>,
    rates: BsSpreadRates<T>,
    s11: T,
    s12: T,
    s22: T,
    gap: GaussianSingularGap<T>,
) -> Option<T> {
    let s11_f = s11.val();
    let s22_f = s22.val();
    let cv_leg1 = s11_f <= 1e-5 && s22_f > 1e-12 && s11_f <= 1e-3 * s22_f;
    let cv_leg2 = s22_f <= 1e-5 && s11_f > 1e-12 && s22_f <= 1e-3 * s11_f;
    if !cv_leg1 && !cv_leg2 {
        return None;
    }
    let df_r = (-rates.rate * spec.expiry).exp();
    let f1 = spec.weight1 * spec.spot1 * ((rates.rate - rates.div_yields[0]) * spec.expiry).exp();
    let f2 = spec.weight2 * spec.spot2 * ((rates.rate - rates.div_yields[1]) * spec.expiry).exp();
    let inp = if cv_leg1 {
        TinyLegCvInputs {
            df_r,
            f_act: f2,
            f_tiny: f1,
            k0: f1 - spec.strike,
            s_tiny: s11,
            s12,
            s_act: s22,
            sd_tiny: gap.sd1,
            beta_act: gap.beta2,
            sd_cond_act: gap.sd_cond2,
            want_active_call: !spec.option_type.is_call(),
        }
    } else {
        TinyLegCvInputs {
            df_r,
            f_act: f1,
            f_tiny: f2,
            k0: f2 + spec.strike,
            s_tiny: s22,
            s12,
            s_act: s11,
            sd_tiny: gap.sd2,
            beta_act: gap.beta1,
            sd_cond_act: gap.sd_cond1,
            want_active_call: spec.option_type.is_call(),
        }
    };
    eval_tiny_leg_cv_spread_price(inp)
}

fn eval_tiny_leg_cv_spread_price<T: Real>(inp: TinyLegCvInputs<T>) -> Option<T> {
    const Z_CUT: f64 = 11.5;
    let k0_f = inp.k0.val();
    let sd_cond_f = inp.sd_cond_act.val();
    if k0_f <= 0.0 || sd_cond_f <= 0.0 {
        return None;
    }
    let s_tiny_f = inp.s_tiny.val();
    let sd_tiny_f = inp.sd_tiny.val();
    let w_lo = -0.5 * s_tiny_f - sd_tiny_f * Z_CUT;
    let w_hi = -0.5 * s_tiny_f + sd_tiny_f * Z_CUT;
    if w_lo.abs() >= 0.05 || w_hi.abs() >= 0.05 {
        return None;
    }
    let max_abs_delta = inp.f_tiny.val() * w_lo.exp_m1().abs().max(w_hi.exp_m1().abs());
    if k0_f <= 2.0 * max_abs_delta {
        return None;
    }
    let max_d_jump = (-max_abs_delta / k0_f).ln_1p().abs() / sd_cond_f;
    if !max_d_jump.is_finite() || max_d_jump > 1.0 {
        return None;
    }

    let r0 = ln_ratio_near_one(inp.f_act, inp.k0);
    let c0 = r0 - inp.s_act * 0.5;
    let c0_f = c0.val();
    let beta_f = inp.beta_act.val();
    let win = SeedWindow {
        lo: -Z_CUT,
        hi: Z_CUT,
        sd_cond: sd_cond_f,
    };
    let mut seeded = Vec::with_capacity(16);
    if beta_f.abs() > 1e-300 {
        let z_star = -c0_f / beta_f;
        win.transition(&mut seeded, z_star, sd_cond_f / beta_f.abs());
    }
    let nodes = win.refine(&seeded, |z| {
        ((c0_f + beta_f * z) / sd_cond_f + sd_cond_f).clamp(-1e6, 1e6)
    });

    let integrate_active_call = inp.f_act.val() <= k0_f;
    let sd_act = inp.s_act.sqrt();
    let big_d1 = r0 / sd_act + sd_act * 0.5;
    let big_d2 = big_d1 - sd_act;
    let bs_base = if sd_act.val() <= 1e-2 {
        bs_small_cond_term(
            r0,
            sd_act,
            inp.f_act,
            inp.f_act - inp.k0,
            integrate_active_call,
        )
        .1
    } else if integrate_active_call {
        inp.f_act * big_d1.norm_cdf() - inp.k0 * big_d2.norm_cdf()
    } else {
        inp.k0 * (-big_d2).norm_cdf() - inp.f_act * (-big_d1).norm_cdf()
    };
    let stein_term = if big_d2.val().abs() < 39.0 {
        -(inp.f_tiny * (inp.s12 / sd_act) * big_d2.norm_pdf())
    } else {
        T::zero()
    };
    let base_integral = bs_base + stein_term;

    let theta_rule: &[(f64, f64)] = if max_d_jump <= 0.05 {
        &GL4_THETA_WEIGHTED
    } else {
        &GL8_THETA_WEIGHTED
    };
    let inv_sqrt_tau = 1.0 / TAU.sqrt();
    let mut sum_rem = T::zero();
    for &(z, wt) in &nodes {
        let phi_z = (-0.5 * z * z).exp() * inv_sqrt_tau;
        let w = inp.sd_tiny * z - inp.s_tiny * 0.5;
        let w2 = inp.s_tiny * (z * z) + inp.s_tiny * (inp.s_tiny * 0.25 - inp.sd_tiny * z);
        let p_tail = ((((((w * (1.0 / 3_628_800.0) + 1.0 / 362_880.0) * w + 1.0 / 40_320.0) * w
            + 1.0 / 5_040.0)
            * w
            + 1.0 / 720.0)
            * w
            + 1.0 / 120.0)
            * w
            + 1.0 / 24.0)
            * w
            + 1.0 / 6.0;
        let p1 = w * p_tail + 0.5;
        let delta = inp.f_tiny * (w + w2 * p1);
        let delta_nl = inp.f_tiny
            * (inp.s_tiny * (0.5 * (z * z - 1.0))
                + inp.s_tiny * (inp.s_tiny * 0.125 - inp.sd_tiny * (0.5 * z))
                + w2 * w * p_tail);

        let num0 = c0 + inp.beta_act * z;
        let d2_0 = num0 / inp.sd_cond_act;
        let term1 = if integrate_active_call {
            -delta_nl * d2_0.norm_cdf()
        } else {
            delta_nl * (-d2_0).norm_cdf()
        };

        let term2 = if d2_0.val().abs() < 40.0 {
            let mut curv = T::zero();
            let rel_delta = delta / inp.k0;
            for &(th, w_th) in theta_rule {
                let kt = inp.k0 + delta * th;
                let d2_t = (num0 - (rel_delta * th).ln_1p()) / inp.sd_cond_act;
                if d2_t.val().abs() < 39.0 {
                    curv += (d2_t.norm_pdf() / (kt * inp.sd_cond_act)) * w_th;
                }
            }
            let scale = inp.f_tiny * (T::one() + w * p1);
            (w2 * scale) * (scale * curv)
        } else {
            T::zero()
        };
        sum_rem += (term1 + term2) * (phi_z * wt);
    }

    let otm_total = base_integral + sum_rem;
    let total = if integrate_active_call == inp.want_active_call {
        otm_total
    } else if integrate_active_call {
        otm_total - (inp.f_act - inp.k0)
    } else {
        otm_total + (inp.f_act - inp.k0)
    };
    Some(inp.df_r * total)
}
