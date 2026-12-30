//! Conditional Brownian bridge survival within one variance interval.
//!
//! The low-level kernels take strictly positive endpoint clearances and
//! integrated variances. Resolve touches and deterministic paths first.
//! Accumulate log survival across intervals before converting to probabilities.

use crate::scaled_math::{scaled_exp, scaled_exp_m1, scaled_ln, scaled_ln_1p};
use ql_ad::ScaledJetCoeff as Wide;
mod wedge;
pub use wedge::wedge_2d_cell_log_survival;

/// Log probability of staying strictly on the safe side of one barrier.
pub fn single_cell_log_survival(d_prev: Wide, d_next: Wide, dv: Wide) -> Wide {
    let exponent = -(d_prev * d_next * 2.) / dv;
    if exponent.hi < 0. && exponent.exp2 > 13 {
        Wide::ZERO
    } else if exponent.to_f64() >= -0.5 {
        scaled_ln(-scaled_exp_m1(exponent))
    } else {
        scaled_ln_1p(-scaled_exp(exponent))
    }
}

#[inline]
fn wide_pi() -> Wide {
    Wide::from_dd_exp2(std::f64::consts::PI, 1.224_646_799_147_353_2e-16, 0)
}

#[inline]
fn wide_exp_neg(pos_arg: Wide) -> Wide {
    if pos_arg.hi > 0. && pos_arg.exp2 > 13 {
        Wide::ZERO
    } else {
        scaled_exp(-pos_arg)
    }
}

#[inline]
fn wide_neg_expm1_neg(pos_arg: Wide) -> Wide {
    if pos_arg.hi > 0. && pos_arg.exp2 > 13 {
        Wide::from_f64(1.0)
    } else {
        -scaled_exp_m1(-pos_arg)
    }
}

/// Evaluates `sin(n_mode * pi * d_low / h)` in 106-bit `Wide` anchored at the
/// nearer barrier (`min(d_low, d_up) <= h / 2`) so tiny clearances never cancel.
fn wide_sin_pi_clearance(d_low: Wide, d_up: Wide, h: Wide, n_mode: u32) -> Wide {
    let (m_clear, near_upper) = if (d_low - d_up).hi <= 0. {
        (d_low, false)
    } else {
        (d_up, true)
    };
    let u = (m_clear * f64::from(n_mode)) / h;
    let q = (u * 2.0).to_f64().round() as i32;
    let t = u - Wide::from_f64(0.5 * f64::from(q));
    let x = wide_pi() * t;
    let x2 = x * x;

    let raw = match q & 3 {
        0 | 2 => {
            let mut sum = x;
            let mut term = x;
            for j in 1_u32..=14 {
                let denom = f64::from(2 * j) * f64::from(2 * j + 1);
                term = -(term * x2) / denom;
                sum = sum + term;
                if term.is_zero() || term.exp2 < sum.exp2.saturating_sub(115) {
                    break;
                }
            }
            if (q & 3) == 2 { -sum } else { sum }
        }
        _ => {
            let mut sum = Wide::from_f64(1.0);
            let mut term = Wide::from_f64(1.0);
            for j in 1_u32..=14 {
                let denom = f64::from(2 * j - 1) * f64::from(2 * j);
                term = -(term * x2) / denom;
                sum = sum + term;
                if term.is_zero() || term.exp2 < sum.exp2.saturating_sub(115) {
                    break;
                }
            }
            if (q & 3) == 3 { -sum } else { sum }
        }
    };
    if near_upper && n_mode.is_multiple_of(2) {
        -raw
    } else {
        raw
    }
}

/// Single-cell log survival probability for a pinned Brownian bridge in `(0, h)`
/// with endpoint clearances `(d0, u0)` and `(d1, u1)` (`d + u = h`) and variance `dv > 0`.
/// `dx` is the signed displacement d1 − d0, supplied separately so a
/// small change in position can retain its original precision.
pub fn corridor_cell_log_survival(
    d0: Wide,
    u0: Wide,
    d1: Wide,
    u1: Wide,
    h: Wide,
    dx: Wide,
    dv: Wide,
) -> Wide {
    let pi = wide_pi();
    let ratio = (h * h) / dv;
    if (ratio - pi).hi >= 0. {
        let one = Wide::from_f64(1.0);
        let gamma_low_1 = (d0 * d1 * 2.0) / dv;
        let gamma_up_1 = (u0 * u1 * 2.0) / dv;
        if (gamma_low_1 - one).hi >= 0. && (gamma_up_1 - one).hi >= 0. {
            // Interior rare-hit regime: accumulate P_hit directly to preserve subnormal tails.
            let mut p_hit = Wide::ZERO;
            let min_g1 = if (gamma_low_1 - gamma_up_1).hi <= 0. {
                gamma_low_1
            } else {
                gamma_up_1
            };
            for k in 1_u32..=12 {
                let km1_h = h * f64::from(k - 1);
                let kh = h * f64::from(k);
                let g_low = ((km1_h + d0) * (km1_h + d1) * 2.0) / dv;
                let g_up = ((km1_h + u0) * (km1_h + u1) * 2.0) / dv;
                if k >= 2 && (g_low - min_g1).to_f64() > 120.0 && (g_up - min_g1).to_f64() > 120.0 {
                    break;
                }
                let d_pos = (kh * (km1_h + u0 + d1) * 2.0) / dv;
                let d_neg = (kh * (km1_h + d0 + u1) * 2.0) / dv;
                let term = (wide_exp_neg(g_low) + wide_exp_neg(g_up))
                    - (wide_exp_neg(d_pos) + wide_exp_neg(d_neg));
                p_hit = p_hit + term;
            }
            return scaled_ln_1p(-p_hit);
        }

        // Near-barrier regime: evaluate P_surv directly via cancellation-free paired reflections.
        let x0_low = (d0 - u0).hi <= 0.;
        let x1_low = (d1 - u1).hi <= 0.;
        let mut p_surv;
        if x0_low == x1_low {
            // Same-side corner: pair m = +k and m = -k using hyperbolic expm1 factoring.
            let (e0, o0, e1) = if x0_low { (d0, u0, d1) } else { (u0, d0, u1) };
            let q0 = wide_neg_expm1_neg((e0 * e1 * 2.0) / dv);
            p_surv = q0;
            let rem0 = {
                let r = o0 - e1;
                if r.hi < 0. { Wide::ZERO } else { r }
            };
            let sum_e = e0 + e1;
            for k in 1_u32..=12 {
                let kh = h * f64::from(k);
                let km1_h = h * f64::from(k - 1);
                let m_k = (kh * (km1_h + rem0) * 2.0) / dv;
                if k >= 2 && m_k.hi > 0. && m_k.exp2 > 7 {
                    break;
                }
                let exp_m = wide_exp_neg(m_k);
                let exp_p = wide_exp_neg((kh * (kh + sum_e) * 2.0) / dv);
                let f0 = wide_neg_expm1_neg((kh * e0 * 4.0) / dv);
                let f1 = wide_neg_expm1_neg((kh * e1 * 4.0) / dv);
                let term = q0 * (exp_m + exp_p) - exp_m * f0 * f1;
                p_surv = p_surv + term;
            }
        } else {
            // Opposite-side corner: pair half-integer reflections (m = k - 1) + (m = -k).
            let (e0, o0, e1, o1) = if x0_low {
                (d0, u0, u1, d1)
            } else {
                (u0, d0, d1, u1)
            };
            let q_cross = wide_neg_expm1_neg((e0 * e1 * 2.0) / dv);
            let rem0 = {
                let r = o0 - e1;
                if r.hi < 0. { Wide::ZERO } else { r }
            };
            p_surv = Wide::ZERO;
            for k in 1_u32..=12 {
                let km1_h = h * f64::from(k - 1);
                let c_k = h * f64::from(2 * k - 1);
                let a_km1 = (km1_h * (km1_h + rem0) * 2.0) / dv;
                if k >= 2 && a_km1.hi > 0. && a_km1.exp2 > 7 {
                    break;
                }
                let exp_a = wide_exp_neg(a_km1);
                let b_km1 = ((km1_h + e0) * (km1_h + o1) * 2.0) / dv;
                let b_mk = ((km1_h + o0) * (km1_h + e1) * 2.0) / dv;
                let f0 = wide_neg_expm1_neg((c_k * e0 * 2.0) / dv);
                let f1 = wide_neg_expm1_neg((c_k * e1 * 2.0) / dv);
                let term = exp_a * f0 * f1 - (wide_exp_neg(b_km1) + wide_exp_neg(b_mk)) * q_cross;
                p_surv = p_surv + term;
            }
        }
        scaled_ln(p_surv)
    } else {
        // Narrow corridor (H^2 / dv < pi): Fourier sin-eigenfunction dual.
        let alpha = (pi * pi) / (ratio * 2.0);
        let mut series = wide_sin_pi_clearance(d0, u0, h, 1) * wide_sin_pi_clearance(d1, u1, h, 1);
        for n in 2_u32..=12 {
            let decay_arg = alpha * f64::from(n * n - 1);
            if decay_arg.hi > 0. && decay_arg.exp2 > 7 {
                break;
            }
            let s0 = wide_sin_pi_clearance(d0, u0, h, n);
            let s1 = wide_sin_pi_clearance(d1, u1, h, n);
            series = series + wide_exp_neg(decay_arg) * s0 * s1;
        }
        scaled_ln((pi * 8.0) / ratio) * 0.5 + (dx * dx) / (dv * 2.0) - alpha + scaled_ln(series)
    }
}
