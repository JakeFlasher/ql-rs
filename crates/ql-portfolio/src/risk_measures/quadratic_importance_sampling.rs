//! Quadratic exponential-twisting saddlepoint importance sampling and Lugannani-Rice tail quantiles.

use ql_ad::{Dual2, Real, ScaledJetCoeff as Wide, try_ift_lift_1d};
use ql_math::{
    normal_mills_ratio_ad,
    scaled_math::{scaled_exp, scaled_exp_m1, scaled_ln, scaled_ln_1p, scaled_sqrt},
};

// ============================================================================
// Glasserman, Heidelberger & Shahabuddin (2000, 2002) Importance Sampling Credit/Delta-Gamma VaR
// ============================================================================

/// Specification for the Glasserman, Heidelberger & Shahabuddin (2000, *Management Science* 46(10);
/// 2002, *Math. Finance* 12(3)) and Glasserman (2004, Ch. 9) exponential-twisting saddlepoint
/// importance-sampling tail risk and Value-at-Risk engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassermanImportanceSamplingVaRSpec<T: Real> {
    /// Signed linear exposure a.
    pub portfolio_linear_delta_exposure_a: T,
    /// Nonnegative quadratic exposure b.
    pub portfolio_quadratic_gamma_exposure_b: T,
    /// Nonnegative idiosyncratic loss volatility σ.
    pub idiosyncratic_noise_volatility_sigma_e: T,
    /// Loss threshold x above the mean c + b for right-tail twisting.
    pub tail_loss_threshold_x: T,
    /// Constant portfolio loss drift offset $c_0$.
    pub constant_loss_drift_c0: T,
    /// Confidence α in (0,1) with a right-tail saddlepoint quantile.
    pub confidence_level_alpha: T,
    /// Importance-sampling Monte Carlo path budget $N_{\text{IS}} > 0$.
    pub effective_sample_paths_n: T,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum QuadraticTiltError {
    #[error(
        "expected a nonconstant convex Gaussian loss, nonnegative volatility and threshold above the mean"
    )]
    InvalidLoss,
    #[error("expected finite standard normal draws")]
    InvalidDraw,
    #[error("quadratic tilt is not representable")]
    NumericalFailure,
}

/// Exponential tilt of a Gaussian quadratic loss. Generate independent
/// standard normals and average [`Self::try_contribution`] over all draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianQuadraticTilt {
    theta: Wide,
    factor_mean: Wide,
    factor_std_dev: Wide,
    noise_mean: Wide,
    log_factor_std_dev: Wide,
    excess_coefficients: [Wide; 3],
    log_weight_bound: f64,
    rate_i: Wide,
    psi_pp: Wide,
    w2_minus_u2: Wide,
}

/// A draw under the tilted law Q for full portfolio repricing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GaussianRepricingDraw {
    pub factor: f64,
    pub noise: f64,
    /// Log density ratio log(dP/dQ) for the original independent normal law P.
    pub log_likelihood_ratio: f64,
}

// Cancel large terms first so a much smaller third term can decide a strict inequality.
fn loss_sum(mut terms: [Wide; 3]) -> Wide {
    terms.sort_unstable_by_key(|x| std::cmp::Reverse(x.exp2));
    terms[0] + terms[1] + terms[2]
}

// Expand t - ln(1 + 2t)/2 for |t| < 2^-16 to retain full 106-bit accuracy
// even when -trace cancels -(t z^2 - t) near the log(dP/dQ) = 0 contour;
// for t >= 2^-16 the general Wide branch retains >= 58 bits on that contour.
fn small_t_trace(t: Wide) -> Wide {
    let f = Wide::from_f64;
    t * t
        * (f(1.)
            - t * (f(4.) / 3.
                - t * (f(2.)
                    - t * (f(16.) / 5. - t * (f(16.) / 3. - t * (f(64.) / 7. - t * 16.))))))
}

// Expand trace(t) - t^2 = t - ln(1 + 2t)/2 - t^2 for |t| < 2^-16 to retain
// full 106-bit accuracy in w_hat^2 - u_hat^2 without O(t^2) cancellation.
fn small_t_trace_minus_t2(t: Wide) -> Wide {
    let f = Wide::from_f64;
    let poly = f(4.) / 3.
        - t * (f(2.)
            - t * (f(16.) / 5.
                - t * (f(16.) / 3.
                    - t * (f(64.) / 7.
                        - t * (f(16.)
                            - t * (f(256.) / 9. - t * (f(256.) / 5. - t * (f(1024.) / 11.))))))));
    -(t * t * t) * poly
}

// Cancellation-free 106-bit Lugannani-Rice saddlepoint tail probability
// P_LR = Phi(-w_hat) + phi(w_hat) * (1 / u_hat - 1 / w_hat).
fn lugannani_rice_from_wide(
    theta: Wide,
    rate_i: Wide,
    psi_pp: Wide,
    w2_minus_u2: Wide,
) -> Result<f64, QuadraticTiltError> {
    if !theta.hi.is_finite()
        || theta.hi <= 0.
        || !rate_i.hi.is_finite()
        || rate_i.hi <= 0.
        || !psi_pp.hi.is_finite()
        || psi_pp.hi <= 0.
        || !w2_minus_u2.hi.is_finite()
    {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    if rate_i.exp2 > 13 {
        return Ok(0.0);
    }
    let w_hat = scaled_sqrt(rate_i * 2.);
    let u_hat = theta * scaled_sqrt(psi_pp);
    if !w_hat.hi.is_finite() || w_hat.hi <= 0. || !u_hat.hi.is_finite() || u_hat.hi <= 0. {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    let tau = Wide::from_dd_exp2(std::f64::consts::TAU, 2.449_293_598_294_706_4e-16, 0);
    let inv_sqrt_2pi = Wide::from_f64(1.) / scaled_sqrt(tau);
    let phi_w = inv_sqrt_2pi * scaled_exp(-rate_i);
    let prob = if (w_hat - Wide::from_f64(4.)).hi < 0. {
        let w2 = rate_i * 2.;
        let mut term = w_hat;
        let mut series = term;
        for m in 1_u32..=80 {
            term = term * w2 / f64::from(2 * m + 1);
            series = series + term;
            if term.is_zero() || term.exp2 < series.exp2.saturating_sub(112) {
                break;
            }
        }
        let phi_neg_w = Wide::from_f64(0.5) - phi_w * series;
        if w2_minus_u2.is_zero() {
            phi_neg_w
        } else {
            phi_neg_w + phi_w * (w2_minus_u2 / (u_hat * w_hat * (w_hat + u_hat)))
        }
    } else {
        let mut cf = Wide::ZERO;
        for m in (1_u32..=100).rev() {
            cf = Wide::from_f64(f64::from(m)) / (w_hat + cf);
        }
        if w2_minus_u2.is_zero() {
            phi_w / (w_hat + cf)
        } else {
            let delta_mills = cf / (w_hat * (w_hat + cf));
            phi_w * (Wide::from_f64(1.) / u_hat - delta_mills)
        }
    };
    let out = prob.to_f64();
    if !out.is_finite() {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    Ok(out)
}

#[inline]
fn f64_to_ordered(x: f64) -> u64 {
    let bits = if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    };
    if (bits >> 63) != 0 {
        (!bits).wrapping_add(1)
    } else {
        bits ^ (1_u64 << 63)
    }
}

#[inline]
fn ordered_to_f64(ord: u64) -> f64 {
    let bits = if (ord >> 63) != 0 {
        ord ^ (1_u64 << 63)
    } else {
        !(ord.wrapping_sub(1))
    };
    let x = f64::from_bits(bits);
    if x == 0.0 { 0.0 } else { x }
}

#[inline]
fn ordered_midpoint(a: f64, b: f64) -> f64 {
    let lo_ord = f64_to_ordered(a);
    let hi_ord = f64_to_ordered(b);
    if hi_ord <= lo_ord + 1 {
        a
    } else {
        ordered_to_f64(lo_ord + (hi_ord - lo_ord) / 2)
    }
}

// Prefer the lower threshold at an exact tie in log probability.
fn nearest_tail(target: f64, (lo, pl): (f64, f64), (hi, ph): (f64, f64)) -> f64 {
    if (pl / target).ln().abs() > (ph / target).ln().abs() {
        hi
    } else {
        lo
    }
}

#[doc(hidden)]
pub fn solve_lugannani_rice_quantile(
    confidence_alpha: f64,
    mu_q: Wide,
    kappa2: Wide,
    kappa3: Wide,
    max_excess: Option<Wide>,
    mut eval_prob: impl FnMut(f64) -> Result<f64, QuadraticTiltError>,
) -> Result<f64, QuadraticTiltError> {
    if !confidence_alpha.is_finite() || confidence_alpha <= 0.0 || confidence_alpha >= 1.0 {
        return Err(QuadraticTiltError::InvalidLoss);
    }
    let p_target = 1.0 - confidence_alpha;
    if !p_target.is_finite()
        || p_target <= 0.0
        || p_target >= 1.0
        || kappa2.is_zero()
        || !kappa2.hi.is_finite()
        || kappa2.hi <= 0.0
    {
        return Err(QuadraticTiltError::InvalidLoss);
    }
    let sigma_q_w = scaled_sqrt(kappa2);
    let skewness_gamma1 = (kappa3 / (kappa2 * sigma_q_w)).to_f64();
    if !skewness_gamma1.is_finite() {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    let p_limit = 0.5 - skewness_gamma1 / (6.0 * std::f64::consts::TAU.sqrt());
    if !p_limit.is_finite() || p_target >= p_limit {
        return Err(QuadraticTiltError::InvalidLoss);
    }

    let mu_f64 = mu_q.to_f64();
    if !mu_f64.is_finite() {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    let mut x_min = mu_f64;
    if (Wide::from_f64(x_min) - mu_q).hi <= 0.0 {
        x_min = x_min.next_up();
    }
    if !x_min.is_finite() || (Wide::from_f64(x_min) - mu_q).hi <= 0.0 {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    let x_sup_opt = if let Some(me) = max_excess {
        let q_max = mu_q + me;
        let mut x_sup = q_max.to_f64();
        if !x_sup.is_finite() {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        if (q_max - Wide::from_f64(x_sup)).hi <= 0.0 {
            x_sup = x_sup.next_down();
        }
        if !x_sup.is_finite() || x_min > x_sup || (q_max - Wide::from_f64(x_sup)).hi <= 0.0 {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Some(x_sup)
    } else {
        None
    };

    let is_same_scale = |a: f64, b: f64| -> bool {
        (a > 0.0 && b > 0.0 && b / a <= 16.0)
            || (a < 0.0 && b < 0.0 && a / b <= 16.0)
            || ((a == 0.0 || b == 0.0) && a.abs().max(b.abs()) <= 1e-300)
            || (a < 0.0 && b > 0.0 && (b / (-a)).max((-a) / b) <= 16.0)
    };
    let midpoint = |a: f64, b: f64| -> f64 {
        if is_same_scale(a, b) {
            if (a >= 0.0) == (b >= 0.0) {
                a + 0.5 * (b - a)
            } else {
                0.5 * a + 0.5 * b
            }
        } else {
            ordered_midpoint(a, b)
        }
    };

    let z = -ql_math::inv_norm_cdf_f64(p_target);
    let cf = z + skewness_gamma1 * (z * z - 1.0) / 6.0;
    let scale = cf.max(0.25 * z.max(1e-3)).max(1e-6);
    let mut delta_w = sigma_q_w * scale;
    if let Some(me) = max_excess
        && (delta_w - me * 0.5).hi > 0.0
    {
        delta_w = me * 0.5;
    }
    let raw_x0 = (mu_q + delta_w).to_f64();
    let x0 = match x_sup_opt {
        Some(xs) => (if raw_x0.is_finite() { raw_x0 } else { xs }).clamp(x_min, xs),
        None => (if raw_x0.is_finite() { raw_x0 } else { f64::MAX }).max(x_min),
    };
    let p0 = eval_prob(x0)?;
    if p0 == p_target {
        return Ok(x0);
    }

    let (mut x_lo, mut p_lo, mut x_hi, mut p_hi);
    if p0 > p_target {
        x_lo = x0;
        p_lo = p0;
        x_hi = x0;
        p_hi = p0;
        let mut found = false;
        if let Some(me) = max_excess {
            let x_sup = x_sup_opt.unwrap();
            let mut rem = me - (Wide::from_f64(x_lo) - mu_q);
            if rem.hi <= 0.0 || x_lo >= x_sup {
                return Err(QuadraticTiltError::NumericalFailure);
            }
            for _ in 0..1075 {
                rem = rem * 0.25;
                let mut x_cand = (mu_q + me - rem).to_f64();
                if !x_cand.is_finite() || x_cand > x_sup {
                    x_cand = x_sup;
                }
                if x_cand <= x_lo {
                    x_cand = x_lo.next_up().min(x_sup);
                }
                let p_cand = eval_prob(x_cand)?;
                if p_cand <= p_target {
                    x_hi = x_cand;
                    p_hi = p_cand;
                    found = true;
                    break;
                }
                x_lo = x_cand;
                p_lo = p_cand;
                if x_cand >= x_sup {
                    break;
                }
            }
        } else {
            let mut dw = Wide::from_f64(x_lo) - mu_q;
            for _ in 0..1075 {
                dw = dw * 2.0;
                let mut x_cand = (mu_q + dw).to_f64();
                if !x_cand.is_finite() {
                    x_cand = f64::MAX;
                }
                if x_cand <= x_lo {
                    if x_lo == f64::MAX {
                        break;
                    }
                    x_cand = x_lo.next_up();
                    dw = Wide::from_f64(x_cand) - mu_q;
                }
                let p_cand = eval_prob(x_cand)?;
                if p_cand <= p_target {
                    x_hi = x_cand;
                    p_hi = p_cand;
                    found = true;
                    break;
                }
                x_lo = x_cand;
                p_lo = p_cand;
                if x_cand == f64::MAX {
                    break;
                }
            }
        }
        if !found {
            return Err(QuadraticTiltError::NumericalFailure);
        }
    } else {
        x_hi = x0;
        p_hi = p0;
        x_lo = x0;
        p_lo = p0;
        let mut found = false;
        let mut dw = Wide::from_f64(x_hi) - mu_q;
        for _ in 0..1075 {
            if x_hi <= x_min {
                break;
            }
            dw = dw * 0.5;
            let mut x_cand = (mu_q + dw).to_f64();
            if !x_cand.is_finite() || (Wide::from_f64(x_cand) - mu_q).hi <= 0.0 || x_cand < x_min {
                x_cand = x_min;
            }
            if x_cand >= x_hi {
                x_cand = x_hi.next_down().max(x_min);
                dw = Wide::from_f64(x_cand) - mu_q;
            }
            let p_cand = eval_prob(x_cand)?;
            if p_cand >= p_target {
                x_lo = x_cand;
                p_lo = p_cand;
                found = true;
                break;
            }
            x_hi = x_cand;
            p_hi = p_cand;
            if x_cand <= x_min {
                break;
            }
        }
        if !found {
            let min_gap = ((Wide::from_f64(x_min) - mu_q) / sigma_q_w).to_f64();
            return Err(if min_gap <= 1e-6 {
                QuadraticTiltError::InvalidLoss
            } else {
                QuadraticTiltError::NumericalFailure
            });
        }
    }

    if p_lo == p_target {
        return Ok(x_lo);
    }
    if p_hi == p_target {
        return Ok(x_hi);
    }

    // Contract any zero-tail upper bracket (`p_hi == 0.0`) via IEEE-754 ordered integer bit-space
    // bisection (guaranteed <= 64 steps to either locate `0.0 < p_mid < p_target` or reach 1-ULP
    // adjacency `hi_ord <= lo_ord + 1`).
    fn bisect_zero_tail(
        p_target: f64,
        x_lo: &mut f64,
        p_lo: &mut f64,
        x_hi: &mut f64,
        p_hi: &mut f64,
        eval_prob: &mut impl FnMut(f64) -> Result<f64, QuadraticTiltError>,
    ) -> Result<Option<f64>, QuadraticTiltError> {
        for _ in 0..64 {
            if *p_hi > 0.0 {
                break;
            }
            let lo_ord = f64_to_ordered(*x_lo);
            let hi_ord = f64_to_ordered(*x_hi);
            if hi_ord <= lo_ord + 1 {
                break;
            }
            let mid = ordered_to_f64(lo_ord + (hi_ord - lo_ord) / 2);
            if mid <= *x_lo || mid >= *x_hi {
                break;
            }
            let p_mid = eval_prob(mid)?;
            if p_mid == p_target {
                return Ok(Some(mid));
            }
            if p_mid > p_target {
                *x_lo = mid;
                *p_lo = p_mid;
            } else {
                *x_hi = mid;
                *p_hi = p_mid;
            }
        }
        Ok(None)
    }

    if p_hi == 0.0
        && let Some(exact) = bisect_zero_tail(
            p_target,
            &mut x_lo,
            &mut p_lo,
            &mut x_hi,
            &mut p_hi,
            &mut eval_prob,
        )?
    {
        return Ok(exact);
    }

    if p_hi > 0.0 && x_hi > x_lo.next_up() {
        let mut f_lo = (p_lo / p_target).ln();
        let mut f_hi = (p_hi / p_target).ln();
        let mut side: i8 = 0;
        for iter in 0..128 {
            if x_hi <= x_lo.next_up() || f_lo == 0.0 || f_hi == 0.0 {
                break;
            }
            let span = x_hi - x_lo;
            let x_next =
                if iter % 4 == 3 || !span.is_finite() || !is_same_scale(x_lo, x_hi) || f_lo <= f_hi
                {
                    midpoint(x_lo, x_hi)
                } else {
                    let sec = x_lo + span * (f_lo / (f_lo - f_hi));
                    let pad = 0.05 * span;
                    if sec > x_lo + pad && sec < x_hi - pad {
                        sec
                    } else {
                        midpoint(x_lo, x_hi)
                    }
                };
            if x_next <= x_lo || x_next >= x_hi {
                break;
            }
            let p_next = eval_prob(x_next)?;
            if p_next == p_target {
                return Ok(x_next);
            }
            if p_next > p_target {
                x_lo = x_next;
                p_lo = p_next;
                f_lo = (p_lo / p_target).ln();
                if side == -1 {
                    f_hi *= 0.5;
                }
                side = -1;
            } else if p_next > 0.0 {
                x_hi = x_next;
                p_hi = p_next;
                f_hi = (p_hi / p_target).ln();
                if side == 1 {
                    f_lo *= 0.5;
                }
                side = 1;
            } else {
                x_hi = x_next;
                p_hi = 0.0;
                if let Some(exact) = bisect_zero_tail(
                    p_target,
                    &mut x_lo,
                    &mut p_lo,
                    &mut x_hi,
                    &mut p_hi,
                    &mut eval_prob,
                )? {
                    return Ok(exact);
                }
                if p_hi > 0.0 {
                    f_lo = (p_lo / p_target).ln();
                    f_hi = (p_hi / p_target).ln();
                    side = 0;
                } else {
                    break;
                }
            }
        }
    }

    if p_lo == p_target {
        Ok(x_lo)
    } else if p_hi == p_target {
        Ok(x_hi)
    } else if p_hi == 0.0 {
        if (p_lo - p_target).abs() <= 1e-6 * p_target {
            Ok(x_lo)
        } else if x_hi == x_lo.next_up() && p_lo > p_target {
            Ok(if (p_lo - p_target).abs() > p_target {
                x_hi
            } else {
                x_lo
            })
        } else {
            Err(QuadraticTiltError::NumericalFailure)
        }
    } else {
        let ulp_gap = f64_to_ordered(x_hi).saturating_sub(f64_to_ordered(x_lo));
        let x_scale = x_lo.abs().max(x_hi.abs()).max(mu_f64.abs());
        if ulp_gap > 64 && (x_hi - x_lo).abs() > 1e-10 * x_scale {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Ok(nearest_tail(p_target, (x_lo, p_lo), (x_hi, p_hi)))
    }
}

fn polish_lower_bounded_simplex_sum(out: &mut [f64], floor: f64) {
    let k = out.len();
    if k == 0 {
        return;
    }
    for x in out.iter_mut() {
        if *x < floor {
            *x = floor;
        }
    }
    for _ in 0..4 {
        let sum: f64 = out.iter().sum();
        let diff = sum - 1.0;
        if diff.abs() <= 0.5 * f64::EPSILON {
            break;
        }
        if diff > 0.0 {
            let total_slack: f64 = out.iter().map(|&x| (x - floor).max(0.0)).sum();
            if total_slack <= 0.0 {
                break;
            }
            let ratio = (diff / total_slack).min(1.0);
            let mut changed = false;
            for x in out.iter_mut() {
                if *x > floor {
                    let prev = *x;
                    *x = (*x - ratio * (*x - floor)).max(floor);
                    if *x != prev {
                        changed = true;
                    }
                }
            }
            if !changed {
                let mut rem = diff;
                let mut order: Vec<usize> = (0..k).filter(|&j| out[j] > floor).collect();
                order.sort_unstable_by(|&a, &b| out[b].total_cmp(&out[a]));
                for j in order {
                    if rem <= 0.0 {
                        break;
                    }
                    let take = rem.min(out[j] - floor);
                    let next = (out[j] - take).max(floor);
                    rem -= out[j] - next;
                    out[j] = next;
                }
            }
        } else {
            let deficit = -diff;
            let active: Vec<usize> = (0..k).filter(|&j| out[j] > floor).collect();
            if !active.is_empty() {
                let share = deficit / (active.len() as f64);
                let mut changed = false;
                for &j in &active {
                    let prev = out[j];
                    out[j] += share;
                    if out[j] != prev {
                        changed = true;
                    }
                }
                if !changed {
                    let max_idx = active
                        .iter()
                        .copied()
                        .max_by(|&a, &b| out[a].total_cmp(&out[b]))
                        .unwrap();
                    out[max_idx] += deficit;
                }
            } else {
                let share = deficit / (k as f64);
                let mut changed = false;
                for x in out.iter_mut() {
                    let prev = *x;
                    *x += share;
                    if *x != prev {
                        changed = true;
                    }
                }
                if !changed {
                    out[0] += deficit;
                }
            }
        }
    }
}

#[doc(hidden)]
pub fn project_lower_bounded_simplex(v: &[f64], floor: f64) -> Vec<f64> {
    let k = v.len();
    if k == 0 {
        return Vec::new();
    }
    let free_budget = 1.0 - (k as f64) * floor;
    if free_budget <= 0.0 {
        return vec![
            if free_budget == 0.0 {
                floor
            } else {
                1.0 / (k as f64)
            };
            k
        ];
    }
    let v_max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let u: Vec<f64> = v.iter().map(|&vj| vj - v_max).collect();
    let mut shifted = u.clone();
    shifted.sort_unstable_by(|a, b| b.total_cmp(a));
    let mut cssv = 0.0_f64;
    let mut rho = 0_usize;
    let mut rho_sum = shifted[0];
    for (j, &uj) in shifted.iter().enumerate() {
        if !uj.is_finite() {
            break;
        }
        cssv += uj;
        let t = (cssv - free_budget) / ((j + 1) as f64);
        if uj > t {
            rho = j;
            rho_sum = cssv;
        }
    }
    let tau = (rho_sum - free_budget) / ((rho + 1) as f64);
    let mut out: Vec<f64> = u.iter().map(|&uj| floor + (uj - tau).max(0.0)).collect();
    polish_lower_bounded_simplex_sum(&mut out, floor);
    out
}

fn normalize_lower_bounded_simplex(weights: &[f64], floor: f64) -> Vec<f64> {
    let k = weights.len();
    if k == 0 {
        return Vec::new();
    }
    let free_budget = 1.0 - (k as f64) * floor;
    if free_budget <= 0.0 {
        return vec![
            if free_budget == 0.0 {
                floor
            } else {
                1.0 / (k as f64)
            };
            k
        ];
    }
    let mut clamped = vec![false; k];
    let mut clamped_count = 0_usize;
    let mut out = vec![floor; k];
    loop {
        let active_sum: f64 = (0..k).filter(|&j| !clamped[j]).map(|j| weights[j]).sum();
        if !active_sum.is_finite() || active_sum <= 0.0 {
            let rem = (1.0 - (clamped_count as f64) * floor).max(0.0);
            let n_act = k - clamped_count;
            if n_act > 0 {
                let share = (rem / (n_act as f64)).max(floor);
                for j in 0..k {
                    if !clamped[j] {
                        out[j] = share;
                    }
                }
            }
            break;
        }
        let rem = (1.0 - (clamped_count as f64) * floor).max(0.0);
        let mut newly_clamped = false;
        for j in 0..k {
            if !clamped[j] {
                let cand = rem * (weights[j] / active_sum);
                if cand < floor {
                    clamped[j] = true;
                    out[j] = floor;
                    clamped_count += 1;
                    newly_clamped = true;
                } else {
                    out[j] = cand;
                }
            }
        }
        if !newly_clamped || clamped_count == k {
            break;
        }
    }
    polish_lower_bounded_simplex_sum(&mut out, floor);
    out
}

fn solve_linear_system_in_place(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Option<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut pivot_row = col;
        let mut max_abs = a[col][col].abs();
        for (r, row) in a.iter().enumerate().skip(col + 1) {
            let val = row[col].abs();
            if val > max_abs {
                max_abs = val;
                pivot_row = r;
            }
        }
        if !max_abs.is_finite() || max_abs <= 1e-30 {
            return None;
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }
        let diag = a[col][col];
        for r in (col + 1)..n {
            let factor = a[r][col] / diag;
            if factor == 0.0 {
                continue;
            }
            for c in (col + 1)..n {
                a[r][c] -= factor * a[col][c];
            }
            b[r] -= factor * b[col];
        }
    }
    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut rhs = b[i];
        for j in (i + 1)..n {
            rhs -= a[i][j] * x[j];
        }
        let xi = rhs / a[i][i];
        if !xi.is_finite() {
            return None;
        }
        x[i] = xi;
    }
    Some(x)
}

fn valid_pilot_floor(k: usize, floor: f64) -> bool {
    k > 0 && floor > 0. && floor <= 1. / k as f64 && std::alloc::Layout::array::<f64>(k).is_ok()
}

fn pilot_probabilities<Z>(
    k: usize,
    draws: &[(usize, Z, f64)],
    valid: impl Fn(&Z) -> bool,
) -> Result<Vec<Wide>, QuadraticTiltError> {
    if draws.is_empty() {
        return Err(QuadraticTiltError::InvalidDraw);
    }
    let mut counts = vec![0_usize; k];
    for (index, z, eps) in draws {
        if *index >= k || !valid(z) || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        counts[*index] += 1;
    }
    let inv_n = 1. / draws.len() as f64;
    Ok(counts
        .into_iter()
        .map(|n| Wide::from_f64(n as f64 * inv_n))
        .collect())
}

#[doc(hidden)]
pub fn optimize_pilot_mixture_masses(
    k: usize,
    min_component_mass: f64,
    active_samples: &[(Wide, Vec<f64>)],
) -> Result<Vec<f64>, QuadraticTiltError> {
    let floor = min_component_mass;
    if !valid_pilot_floor(k, floor) {
        return Err(QuadraticTiltError::InvalidLoss);
    }
    for (w, r) in active_samples {
        if r.len() != k || r.iter().any(|&v| !v.is_finite() || v < 0.) {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        if !(w.hi + w.lo).is_finite() || w.hi + w.lo < 0. {
            return Err(QuadraticTiltError::NumericalFailure);
        }
    }
    let mut initial = Vec::new();
    initial
        .try_reserve_exact(k)
        .map_err(|_| QuadraticTiltError::InvalidLoss)?;
    initial.resize(k, 1. / k as f64);
    let uniform = project_lower_bounded_simplex(&initial, floor);
    if k == 1 || active_samples.is_empty() || 1.0 - (k as f64) * floor <= 2.0 * f64::EPSILON {
        return Ok(uniform);
    }

    let max_exp2 = active_samples
        .iter()
        .filter(|(w, _)| !w.is_zero())
        .map(|(w, _)| w.exp2)
        .max()
        .unwrap_or(0);
    let mut samples = Vec::with_capacity(active_samples.len());
    for (w, r) in active_samples {
        let c = Wide {
            exp2: w.exp2.saturating_sub(max_exp2),
            ..*w
        }
        .to_f64();
        if !c.is_finite() || c < 0.0 {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        if c > 0.0 {
            samples.push((c, r.as_slice()));
        }
    }
    if samples.is_empty() {
        return Ok(uniform);
    }

    let eval_m2_f_g_h = |m: &[f64]| -> Option<(f64, Vec<f64>, Vec<Vec<f64>>)> {
        let mut f = 0.0_f64;
        let mut g = vec![0.0_f64; k];
        let mut h = vec![vec![0.0_f64; k]; k];
        for &(c, r) in &samples {
            let d: f64 = m.iter().zip(r).map(|(&mj, &rj)| mj * rj).sum();
            if !d.is_finite() || d <= 0.0 {
                return None;
            }
            let c1 = c / d;
            if !c1.is_finite() {
                return None;
            }
            f += c1;
            for j in 0..k {
                let rj = r[j];
                if rj == 0.0 {
                    continue;
                }
                let rj_over_d = rj / d;
                let term_g = c1 * rj_over_d;
                if !term_g.is_finite() {
                    return None;
                }
                g[j] -= term_g;
                let two_term_g = 2.0 * term_g;
                for l in j..k {
                    let rl = r[l];
                    if rl == 0.0 {
                        continue;
                    }
                    let term_h = two_term_g * (rl / d);
                    if !term_h.is_finite() {
                        return None;
                    }
                    h[j][l] += term_h;
                }
            }
        }
        if !f.is_finite() || g.iter().any(|x| !x.is_finite()) {
            return None;
        }
        for j in 0..k {
            if h[j][j..k].iter().any(|x| !x.is_finite()) {
                return None;
            }
            for l in 0..j {
                h[j][l] = h[l][j];
            }
        }
        Some((f, g, h))
    };

    let compute_fw_gap = |m: &[f64], g: &[f64]| -> f64 {
        let g_min = g.iter().copied().fold(f64::INFINITY, f64::min);
        (0..k)
            .map(|j| (m[j] - floor).max(0.0) * (g[j] - g_min).max(0.0))
            .sum()
    };

    let mut m = uniform;
    let Some((mut f, mut g, mut h)) = eval_m2_f_g_h(&m) else {
        return Err(QuadraticTiltError::NumericalFailure);
    };

    const MAX_ITERS: usize = 200;
    for _ in 0..MAX_ITERS {
        let g_min = g.iter().copied().fold(f64::INFINITY, f64::min);
        let gap = compute_fw_gap(&m, &g);
        if gap <= 1e-13 * f.abs().max(1.0) {
            break;
        }

        // Exact Majorization-Minimization multiplicative fixed-point proposal on the
        // `floor`-bounded simplex: m'_j = max(alpha * m_j * sqrt((-g_j)_+), floor).
        struct MixtureCandidate {
            m: Vec<f64>,
            f: f64,
            g: Vec<f64>,
            h: Vec<Vec<f64>>,
        }
        let mut best_cand: Option<MixtureCandidate> = None;
        let mut ln_w = vec![f64::NEG_INFINITY; k];
        let mut max_ln_w = f64::NEG_INFINITY;
        for j in 0..k {
            let neg_gj = (-g[j]).max(0.0);
            if m[j] > 0.0 && neg_gj > 0.0 {
                let lw = m[j].ln() + 0.5 * neg_gj.ln();
                if lw.is_finite() {
                    ln_w[j] = lw;
                    max_ln_w = max_ln_w.max(lw);
                }
            }
        }
        if max_ln_w.is_finite() {
            let w_mult: Vec<f64> = ln_w
                .iter()
                .map(|&lw| {
                    if lw.is_finite() {
                        (lw - max_ln_w).exp()
                    } else {
                        0.0
                    }
                })
                .collect();
            let m_mult = normalize_lower_bounded_simplex(&w_mult, floor);
            if let Some((f_m, g_m, h_m)) = eval_m2_f_g_h(&m_mult) {
                let step = (0..k)
                    .map(|j| (m_mult[j] - m[j]).abs())
                    .fold(0.0_f64, f64::max);
                if step > 0.0 && f_m <= f {
                    best_cand = Some(MixtureCandidate {
                        m: m_mult,
                        f: f_m,
                        g: g_m,
                        h: h_m,
                    });
                }
            }
        }

        let g_tol = 1e-12 * g_min.abs().max(1.0);
        let free: Vec<usize> = (0..k)
            .filter(|&j| !(m[j] <= floor * (1.0 + 1e-12) && g[j] > g_min + g_tol))
            .collect();

        let newton_dir = if free.len() >= 2 {
            let p = *free
                .iter()
                .max_by(|&&a, &&b| m[a].total_cmp(&m[b]))
                .unwrap();
            let vars: Vec<usize> = free.into_iter().filter(|&j| j != p).collect();
            let r_dim = vars.len();
            let mut rh_base = vec![vec![0.0_f64; r_dim]; r_dim];
            let mut rg = vec![0.0_f64; r_dim];
            let mut max_diag = 0.0_f64;
            for (a_idx, &va) in vars.iter().enumerate() {
                rg[a_idx] = -(g[va] - g[p]);
                for (b_idx, &vb) in vars.iter().enumerate() {
                    let val = h[va][vb] - h[va][p] - h[p][vb] + h[p][p];
                    rh_base[a_idx][b_idx] = val;
                    if a_idx == b_idx {
                        max_diag = max_diag.max(val.abs());
                    }
                }
            }
            let mut reg = 1e-12 * max_diag.max(1.0);
            let mut solved = None;
            for _ in 0..8 {
                let mut rh = rh_base.clone();
                for (a_idx, row) in rh.iter_mut().enumerate() {
                    row[a_idx] += reg;
                }
                if let Some(u) = solve_linear_system_in_place(rh, rg.clone()) {
                    solved = Some(u);
                    break;
                }
                reg *= 100.0;
            }
            solved.map(|u| {
                let mut dm = vec![0.0_f64; k];
                let mut sum_u = 0.0_f64;
                for (&va, &ua) in vars.iter().zip(&u) {
                    dm[va] = ua;
                    sum_u += ua;
                }
                dm[p] = -sum_u;
                dm
            })
        } else {
            None
        };

        let search = |direction: &[f64], mut alpha: f64, attempts: usize| {
            for _ in 0..attempts {
                let trial: Vec<_> = (0..k).map(|j| m[j] + alpha * direction[j]).collect();
                let next = project_lower_bounded_simplex(&trial, floor);
                let deriv: f64 = (0..k).map(|j| g[j] * (next[j] - m[j])).sum();
                if deriv < 0.
                    && let Some((value, gradient, hessian)) = eval_m2_f_g_h(&next)
                    && value <= f + 1e-4 * deriv
                {
                    return Some(MixtureCandidate {
                        m: next,
                        f: value,
                        g: gradient,
                        h: hessian,
                    });
                }
                alpha *= 0.5;
            }
            None
        };
        // Keep the multiplicative candidate on ties. Try steepest descent
        // only if neither of the first two directions succeeded.
        if let Some(dm) = newton_dir
            && let Some(next) = search(&dm, 1., 45)
            && best_cand.as_ref().is_none_or(|old| next.f < old.f)
        {
            best_cand = Some(next);
        }
        if best_cand.is_none() {
            let max_h = (0..k).map(|j| h[j][j]).fold(0.0_f64, f64::max).max(1.0);
            best_cand = search(&g, -1. / max_h, 50);
        }

        if let Some(next) = best_cand {
            m = next.m;
            f = next.f;
            g = next.g;
            h = next.h;
        } else {
            break;
        }
    }

    let fw_gap = compute_fw_gap(&m, &g);
    if !f.is_finite() || !fw_gap.is_finite() || fw_gap > 1e-6 * f.abs().max(1.0) {
        return Err(QuadraticTiltError::NumericalFailure);
    }

    Ok(m)
}

struct GaussianQuadraticTiltWide {
    a: Wide,
    b: Wide,
    sigma: Wide,
    theta: Wide,
    v: Wide,
    m: Wide,
    n: Wide,
    log_sd: Wide,
    rate_i: Wide,
    psi_pp: Wide,
    w2_minus_u2: Wide,
}

fn loss_unit(a: f64, b: f64, s: f64) -> f64 {
    let magnitude = a.abs().max(b).max(s);
    f64::from_bits(magnitude.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
}

impl GlassermanImportanceSamplingVaRSpec<f64> {
    fn solve_wide_tilt(&self, x: f64) -> Result<GaussianQuadraticTiltWide, QuadraticTiltError> {
        use QuadraticTiltError::*;
        let a = self.portfolio_linear_delta_exposure_a;
        let b = self.portfolio_quadratic_gamma_exposure_b;
        let sigma = self.idiosyncratic_noise_volatility_sigma_e;
        let c = self.constant_loss_drift_c0;
        if ![a, b, sigma, c, x].iter().all(|v| v.is_finite())
            || b < 0.
            || sigma < 0.
            || (a == 0. && b == 0. && sigma == 0.)
        {
            return Err(InvalidLoss);
        }
        let [a, b, sigma, c, x] = [a, b, sigma, c, x].map(Wide::from_f64);
        let target = loss_sum([x, -c, -b]);
        if target.hi <= 0. {
            return Err(InvalidLoss);
        }
        // u = θ/(1−2bθ) removes the pole. The excess mean is increasing:
        // u (a²+2b² + ba²u + σ²/(1+2bu)). Bound u by dropping positive terms.
        let one = Wide::from_f64(1.);
        let variance = |u: Wide| one + b * u * 2.;
        let k = a * a + b * b * 2.;
        let s2 = sigma * sigma;
        let u = if b.is_zero() {
            target / (k + s2)
        } else {
            let slope = b * a * a;
            // Clear the denominator before comparing the noise term to its
            // asymptote. Their difference can be smaller than one ulp of σ².
            let gap = s2 - b * target * 2.;
            let residual = |z: Wide| z * ((k + slope * z) * variance(z) + gap) - target;
            let mut hi = target / k;
            let mut lo = target / (k + slope * hi + s2);
            // Halve exponent gaps first for widely separated cash scales.
            for _ in 0..128 {
                let span = hi.exp2 - lo.exp2;
                let mid = if span > 1 {
                    hi.scale_exp2(-span.div_euclid(2))
                } else {
                    (lo + hi) * 0.5
                };
                let residual = residual(mid);
                if residual.is_zero() {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if residual.hi > 0. {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            // Bisection can leave a low limb on an exactly representable
            // root. Remove it only when the rounded root solves the equation.
            let mid = (lo + hi) * 0.5;
            let candidate = Wide { lo: 0., ..mid };
            if residual(candidate).is_zero() {
                candidate
            } else {
                mid
            }
        };
        let v = variance(u);
        let theta = u / v;
        if !theta.hi.is_finite() || theta.hi <= 0. {
            return Err(NumericalFailure);
        }
        let m = a * u;
        let n = sigma * theta;
        let t = b * u;
        let log_sd = scaled_ln_1p(t * 2.) * 0.5;
        // Negative Gaussian KL. Expand t − log(1+2t)/2 near zero.
        let (trace, trace_minus_t2) = if t.is_zero() || t.exp2 < -15 {
            (small_t_trace(t), small_t_trace_minus_t2(t))
        } else {
            let tr = t - log_sd;
            (tr, tr - t * t)
        };
        let rate_i = (m * m + n * n) * 0.5 + trace;
        let psi_pp = s2 + b * b * v * v * 2. + a * a * v * v * v;
        let w2_minus_u2 = (trace_minus_t2 - m * m * t) * 2.;
        Ok(GaussianQuadraticTiltWide {
            a,
            b,
            sigma,
            theta,
            v,
            m,
            n,
            log_sd,
            rate_i,
            psi_pp,
            w2_minus_u2,
        })
    }

    fn eval_prob_wide(&self, x: f64) -> Result<f64, QuadraticTiltError> {
        let w = self.solve_wide_tilt(x)?;
        lugannani_rice_from_wide(w.theta, w.rate_i, w.psi_pp, w.w2_minus_u2)
    }

    fn tilt_at_threshold(&self, x: f64) -> Result<GaussianQuadraticTilt, QuadraticTiltError> {
        let w = self.solve_wide_tilt(x)?;
        let bound = (-w.rate_i).to_f64();
        let theta_f64 = w.theta.to_f64();
        if !bound.is_finite() || !theta_f64.is_finite() || theta_f64 <= 0. {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        // The variance can exceed f64::MAX with a representable standard
        // deviation. One Newton step retains its low part for strict ties.
        let sd = scaled_sqrt(w.v);
        Ok(GaussianQuadraticTilt {
            theta: w.theta,
            factor_mean: w.m,
            noise_mean: w.n,
            factor_std_dev: sd,
            log_factor_std_dev: w.log_sd,
            // L−x = a v^(3/2) z + b v (z²−1) + σ ε.
            excess_coefficients: [w.a * w.v * sd, w.b * w.v, w.sigma],
            log_weight_bound: bound,
            rate_i: w.rate_i,
            psi_pp: w.psi_pp,
            w2_minus_u2: w.w2_minus_u2,
        })
    }

    /// Prepare a proposal for `P(a Z + b Z² + σ ε + c > x)` with independent
    /// standard normals. Requires b, σ ≥ 0 and x > c + b. The fixed threshold
    /// ignores confidence and path count. Matching the tilted mean to x
    /// minimizes the Chernoff bound, without guaranteeing minimum variance.
    /// See [Glasserman, Heidelberger & Shahabuddin (2000)](https://doi.org/10.1287/mnsc.46.10.1349.12274).
    pub fn try_quadratic_tilt(&self) -> Result<GaussianQuadraticTilt, QuadraticTiltError> {
        self.tilt_at_threshold(self.tail_loss_threshold_x)
    }

    // Predict in h directly. Only accept a one-ulp bracket certified
    // by the wide solver. Defer flat ties and near-mean roots to the
    // original full-range inversion (all convex Gaussian tail limits exceed 1/4).
    fn predicted_quantile(&self, alpha: f64) -> Option<f64> {
        if !(0.75..1.).contains(&alpha) {
            return None;
        }
        let target = 1. - alpha;
        let a = self.portfolio_linear_delta_exposure_a;
        let b = self.portfolio_quadratic_gamma_exposure_b;
        let s = self.idiosyncratic_noise_volatility_sigma_e;
        let unit = loss_unit(a, b, s);
        let params = [a / unit, b / unit, s / unit];
        // This inexpensive trial interval never constrains the full solver.
        let h = ql_math::brent_solve(
            |h| {
                let (i, r) = tilted_tail(params, h, 1.);
                (-i).exp() * r - target
            },
            0.,
            1024.,
            0.,
            100,
        )
        .ok()?;
        let mut x = tilted_mean(params, h).mul_add(unit, self.constant_loss_drift_c0);
        let mut p = self.eval_prob_wide(x).ok()?;
        for _ in 0..5 {
            if p == target {
                return (self.eval_prob_wide(x.next_down()).ok()? > target
                    && self.eval_prob_wide(x.next_up()).ok()? < target)
                    .then_some(x);
            }
            let y = if p > target {
                x.next_up()
            } else {
                x.next_down()
            };
            let q = self.eval_prob_wide(y).ok()?;
            let ((lo, pl), (hi, ph)) = if p > target {
                ((x, p), (y, q))
            } else {
                ((y, q), (x, p))
            };
            if pl > target && ph < target && ph > 0. {
                return Some(nearest_tail(target, (lo, pl), (hi, ph)));
            }
            x = y;
            p = q;
        }
        None
    }

    /// Invert `lugannani_rice_tail_probability() == 1 - confidence_alpha` on `(c + b, +∞)`
    /// to obtain the automatic right-tail proxy quantile `x_α` without manual threshold tuning.
    pub fn try_lugannani_rice_quantile(
        &self,
        confidence_alpha: f64,
    ) -> Result<f64, QuadraticTiltError> {
        use QuadraticTiltError::*;
        let a = self.portfolio_linear_delta_exposure_a;
        let b = self.portfolio_quadratic_gamma_exposure_b;
        let sigma = self.idiosyncratic_noise_volatility_sigma_e;
        let c = self.constant_loss_drift_c0;
        if ![a, b, sigma, c].iter().all(|v| v.is_finite())
            || b < 0.
            || sigma < 0.
            || (a == 0. && b == 0. && sigma == 0.)
        {
            return Err(InvalidLoss);
        }
        if let Some(q) = self.predicted_quantile(confidence_alpha) {
            return Ok(q);
        }
        let [aw, bw, sw, cw] = [a, b, sigma, c].map(Wide::from_f64);
        let mu_q = cw + bw;
        let kappa2 = aw * aw + bw * bw * 2. + sw * sw;
        let kappa3 = aw * aw * bw * 6. + bw * bw * bw * 8.;
        solve_lugannani_rice_quantile(confidence_alpha, mu_q, kappa2, kappa3, None, |x| {
            self.eval_prob_wide(x)
        })
    }

    /// Solve for the Lugannani–Rice proxy quantile `x_α` at `confidence_alpha` and return
    /// the corresponding confidence-pitched saddlepoint tilt directly.
    pub fn try_quadratic_tilt_for_confidence(
        &self,
        confidence_alpha: f64,
    ) -> Result<GaussianQuadraticTilt, QuadraticTiltError> {
        let x = self.try_lugannani_rice_quantile(confidence_alpha)?;
        self.tilt_at_threshold(x)
    }
}

impl GaussianQuadraticTilt {
    /// May round to the pole. Use the proposal getters directly.
    pub fn theta(&self) -> f64 {
        self.theta.to_f64()
    }
    pub fn factor_mean(&self) -> f64 {
        self.factor_mean.to_f64()
    }
    pub fn factor_std_dev(&self) -> f64 {
        self.factor_std_dev.to_f64()
    }
    pub fn noise_mean(&self) -> f64 {
        self.noise_mean.to_f64()
    }

    fn log_ratio_local(&self, z_local: Wide, eps_local: Wide) -> Wide {
        let (m, sd, n) = (self.factor_mean, self.factor_std_dev, self.noise_mean);
        let noise_ratio = -n * (n * 0.5 + eps_local);
        // Expand near unit variance so a tiny change survives a large z.
        // At the pole use the transformed factor to avoid cancelling O(v) terms.
        let t = self.theta * self.excess_coefficients[1];
        let terms = if t.is_zero() || t.exp2 < -15 {
            let trace = small_t_trace(t);
            [
                -trace - (t * z_local * z_local - t),
                -m * (m * 0.5 + sd * z_local),
                noise_ratio,
            ]
        } else {
            let factor = m + sd * z_local;
            [
                self.log_factor_std_dev,
                (z_local - factor) * (z_local + factor) * 0.5,
                noise_ratio,
            ]
        };
        loss_sum(terms)
    }

    /// Transform two independent standard normals for full repricing.
    /// Evaluate the true loss on the returned factor and noise, then weight
    /// its indicator by `exp(log_likelihood_ratio)` and average over all draws.
    /// The quadratic proxy's [`Self::log_weight_bound`] need not hold on the
    /// repriced event. A proxy miss can still contribute.
    pub fn try_repricing_draw(
        &self,
        z: f64,
        eps: f64,
    ) -> Result<GaussianRepricingDraw, QuadraticTiltError> {
        if !z.is_finite() || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        let (z_w, eps_w) = (Wide::from_f64(z), Wide::from_f64(eps));
        let factor = (self.factor_mean + self.factor_std_dev * z_w).to_f64();
        let noise = (self.noise_mean + eps_w).to_f64();
        let log_likelihood_ratio = self.log_ratio_local(z_w, eps_w).to_f64();
        if ![factor, noise, log_likelihood_ratio]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Ok(GaussianRepricingDraw {
            factor,
            noise,
            log_likelihood_ratio,
        })
    }

    /// Log supremum of the likelihood ratio on quadratic loss exceedances.
    pub fn log_weight_bound(&self) -> f64 {
        self.log_weight_bound
    }

    /// Lugannani–Rice saddlepoint tail probability approximation for `P(Q > x)`
    /// (Lugannani & Rice, 1980; Glasserman, Heidelberger & Shahabuddin, 2000).
    pub fn lugannani_rice_tail_probability(&self) -> Result<f64, QuadraticTiltError> {
        lugannani_rice_from_wide(self.theta, self.rate_i, self.psi_pp, self.w2_minus_u2)
    }

    /// Log weighted indicator for independent standard normal inputs.
    /// Non-exceedances (including ties) return negative infinity.
    pub fn try_log_contribution(&self, z: f64, eps: f64) -> Result<f64, QuadraticTiltError> {
        if !z.is_finite() || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        let [a, b, sigma] = self.excess_coefficients;
        // A narrow coefficient can disappear before a large shock rescales
        // it. Determine the sign before applying even a subnormal θ.
        let excess = loss_sum([a * z, sigma * eps, b * z * z - b]);
        Ok(if excess.hi > 0. {
            self.log_weight_bound - (self.theta * excess).to_f64()
        } else {
            f64::NEG_INFINITY
        })
    }

    /// One unbiased tail probability observation in exact arithmetic.
    pub fn try_contribution(&self, z: f64, eps: f64) -> Result<f64, QuadraticTiltError> {
        Ok(self.try_log_contribution(z, eps)?.exp())
    }
}

/// Multiple-importance-sampling mixture over original independent standard normal
/// (`None`) and tilted Gaussian (`Some`) repricing proposals (Hesterberg, 1995;
/// Owen & Zhou, 2000; Elvira et al., 2019). Any `None` component certifies a
/// universal upper bound on `log(dP / dQ_mix)` across all of R² for full repricing.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussianQuadraticMixture {
    components: Vec<(Wide, Option<GaussianQuadraticTilt>)>,
    total: Wide,
    defensive_log_weight_bound: Option<f64>,
}

impl GaussianQuadraticMixture {
    /// Build a mixture proposal from positive relative masses and components.
    /// `None` denotes the original independent standard normal law `N(0, I_2)`.
    pub fn from_components(
        components: &[(f64, Option<GaussianQuadraticTilt>)],
    ) -> Result<Self, QuadraticTiltError> {
        if components.is_empty()
            || components
                .iter()
                .any(|&(mass, _)| !mass.is_finite() || mass <= 0.)
        {
            return Err(QuadraticTiltError::InvalidLoss);
        }
        let mut stored = Vec::with_capacity(components.len());
        let mut original_mass = Wide::ZERO;
        let mut non_original_mass = Wide::ZERO;
        for &(mass, tilt) in components {
            let w = Wide::from_f64(mass);
            if tilt.is_none() {
                original_mass = original_mass + w;
            } else {
                non_original_mass = non_original_mass + w;
            }
            stored.push((w, tilt));
        }
        let total = original_mass + non_original_mass;
        let defensive_log_weight_bound =
            defensive_bound_from_masses(original_mass, non_original_mass)?;
        Ok(Self {
            components: stored,
            total,
            defensive_log_weight_bound,
        })
    }

    pub fn len(&self) -> usize {
        self.components.len()
    }

    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    /// Universal upper bound `ln(S / m_orig)` on `log(dP / dQ_mix)` when at least
    /// one original-law (`None`) defensive component is present.
    pub fn defensive_log_weight_bound(&self) -> Option<f64> {
        self.defensive_log_weight_bound
    }

    fn component_coordinates(&self, index: usize, z_w: Wide, eps_w: Wide) -> (Wide, Wide) {
        match self.components[index].1 {
            None => (z_w, eps_w),
            Some(t) => (t.factor_mean + t.factor_std_dev * z_w, t.noise_mean + eps_w),
        }
    }

    fn with_log_densities<R>(
        &self,
        index: usize,
        z_w: Wide,
        eps_w: Wide,
        f: impl FnOnce(&[Wide], Wide) -> Result<R, QuadraticTiltError>,
    ) -> Result<R, QuadraticTiltError> {
        let mut stack = [Wide::ZERO; 8];
        let mut heap = Vec::new();
        let us: &mut [Wide] = if self.components.len() <= stack.len() {
            &mut stack[..self.components.len()]
        } else {
            heap.resize(self.components.len(), Wide::ZERO);
            &mut heap
        };
        let (m_i, sd_i, n_i) = match self.components[index].1 {
            None => (Wide::ZERO, Wide::from_f64(1.), Wide::ZERO),
            Some(t) => (t.factor_mean, t.factor_std_dev, t.noise_mean),
        };
        let mut u_max = Wide::ZERO;
        for (j, (_, comp_j)) in self.components.iter().enumerate() {
            let u_j = match comp_j {
                None => Wide::ZERO,
                Some(t_j) => {
                    let (z_local, eps_local) = if j == index {
                        (z_w, eps_w)
                    } else {
                        (
                            ((m_i - t_j.factor_mean) + sd_i * z_w) / t_j.factor_std_dev,
                            (n_i - t_j.noise_mean) + eps_w,
                        )
                    };
                    -t_j.log_ratio_local(z_local, eps_local)
                }
            };
            if !u_j.hi.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure);
            }
            us[j] = u_j;
            if j == 0 || (u_j - u_max).hi > 0. {
                u_max = u_j;
            }
        }
        f(us, u_max)
    }

    /// Transform independent standard normals `(z, eps)` through component `index`
    /// and return its balance-heuristic mixture log likelihood ratio `log(dP / dQ_mix)`.
    pub fn try_component_draw(
        &self,
        index: usize,
        z: f64,
        eps: f64,
    ) -> Result<GaussianRepricingDraw, QuadraticTiltError> {
        if index >= self.components.len() || !z.is_finite() || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        let (z_w, eps_w) = (Wide::from_f64(z), Wide::from_f64(eps));
        let (factor_w, noise_w) = self.component_coordinates(index, z_w, eps_w);
        let factor = factor_w.to_f64();
        let noise = noise_w.to_f64();
        let log_ratio_w = self.with_log_densities(index, z_w, eps_w, |us, u_max| {
            mixture_log_likelihood_ratio(&self.components, self.total, us, u_max)
        })?;
        let log_likelihood_ratio = log_ratio_w.to_f64();
        if ![factor, noise, log_likelihood_ratio]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Ok(GaussianRepricingDraw {
            factor,
            noise,
            log_likelihood_ratio,
        })
    }

    /// Shared-shock deterministic-mixture observation
    /// `sum_i (m_i / D(Z_i, eps_i)) * payoff(factor_i, noise_i)` evaluated in
    /// component order `0..self.len()`, eliminating component-selection variance.
    pub fn try_evaluate<E: From<QuadraticTiltError>>(
        &self,
        z: f64,
        eps: f64,
        mut payoff: impl FnMut(f64, f64) -> Result<f64, E>,
    ) -> Result<f64, E> {
        if !z.is_finite() || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw.into());
        }
        let (z_w, eps_w) = (Wide::from_f64(z), Wide::from_f64(eps));
        let mut sum = Wide::ZERO;
        for (index, &(mass, _)) in self.components.iter().enumerate() {
            let (factor_w, noise_w) = self.component_coordinates(index, z_w, eps_w);
            let factor = factor_w.to_f64();
            let noise = noise_w.to_f64();
            if !factor.is_finite() || !noise.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let y = payoff(factor, noise)?;
            if !y.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            if y == 0. {
                continue;
            }
            let (u_max, shifted) = self.with_log_densities(index, z_w, eps_w, |us, u_max| {
                Ok((
                    u_max,
                    shifted_mixture_denominator(&self.components, us, u_max)?,
                ))
            })?;
            let term = (mass / shifted) * scaled_exp(-u_max) * Wide::from_f64(y);
            if !term.hi.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            sum = sum + term;
        }
        let out = sum.to_f64();
        if !out.is_finite() {
            return Err(QuadraticTiltError::NumericalFailure.into());
        }
        Ok(out)
    }

    /// Estimate importance-weighted VaR and Expected Shortfall from independent
    /// component draws `(index, z, eps)` using Rockafellar–Uryasev empirical tail
    /// optimization, Sun–Hong (2010) replicate ES SE, and Glasserman (§9.2.4) VaR CI.
    pub fn try_estimate_component_var_es<E: From<QuadraticTiltError>>(
        &self,
        confidence_alpha: f64,
        ci_z_score: f64,
        draws: &[(usize, f64, f64)],
        mut loss_fn: impl FnMut(f64, f64) -> Result<f64, E>,
    ) -> Result<ImportanceTailRiskEstimate, E> {
        validate_var_es_params(confidence_alpha, ci_z_score, draws.len())?;
        let mut atoms = loss_buffer(draws.len(), 1)?;
        for (rep, &(index, z, eps)) in draws.iter().enumerate() {
            if index >= self.components.len() || !z.is_finite() || !eps.is_finite() {
                return Err(QuadraticTiltError::InvalidDraw.into());
            }
            let (z_w, eps_w) = (Wide::from_f64(z), Wide::from_f64(eps));
            let (factor_w, noise_w) = self.component_coordinates(index, z_w, eps_w);
            let factor = factor_w.to_f64();
            let noise = noise_w.to_f64();
            if !factor.is_finite() || !noise.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let loss = loss_fn(factor, noise)?;
            if !loss.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let w = self.with_log_densities(index, z_w, eps_w, |us, u_max| {
                mixture_atom_weight(self.total, &self.components, us, u_max)
            })?;
            atoms.push((rep, if loss == 0. { 0. } else { loss }, w));
        }
        compute_importance_var_es(confidence_alpha, ci_z_score, draws.len(), atoms).map_err(E::from)
    }

    /// Estimate importance-weighted VaR and Expected Shortfall from independent
    /// shared-shock replicates `(z, eps)`, evaluating every mixture component in
    /// order `0..self.len()` without zero-loss short-circuiting.
    pub fn try_estimate_shared_var_es<E: From<QuadraticTiltError>>(
        &self,
        confidence_alpha: f64,
        ci_z_score: f64,
        shocks: &[(f64, f64)],
        mut loss_fn: impl FnMut(f64, f64) -> Result<f64, E>,
    ) -> Result<ImportanceTailRiskEstimate, E> {
        validate_var_es_params(confidence_alpha, ci_z_score, shocks.len())?;
        let mut atoms = loss_buffer(shocks.len(), self.components.len())?;
        for (rep, &(z, eps)) in shocks.iter().enumerate() {
            if !z.is_finite() || !eps.is_finite() {
                return Err(QuadraticTiltError::InvalidDraw.into());
            }
            let (z_w, eps_w) = (Wide::from_f64(z), Wide::from_f64(eps));
            for (index, &(mass, _)) in self.components.iter().enumerate() {
                let (factor_w, noise_w) = self.component_coordinates(index, z_w, eps_w);
                let factor = factor_w.to_f64();
                let noise = noise_w.to_f64();
                if !factor.is_finite() || !noise.is_finite() {
                    return Err(QuadraticTiltError::NumericalFailure.into());
                }
                let loss = loss_fn(factor, noise)?;
                if !loss.is_finite() {
                    return Err(QuadraticTiltError::NumericalFailure.into());
                }
                let w = self.with_log_densities(index, z_w, eps_w, |us, u_max| {
                    mixture_atom_weight(mass, &self.components, us, u_max)
                })?;
                atoms.push((rep, if loss == 0. { 0. } else { loss }, w));
            }
        }
        compute_importance_var_es(confidence_alpha, ci_z_score, shocks.len(), atoms)
            .map_err(E::from)
    }

    /// Minimize the globally convex random-component MIS second moment
    /// `M_2(m) = E_P[y(X)^2 / sum_j m_j r_j(X)]` on `{m_j >= min_component_mass, sum_j m_j = 1}`
    /// from pilot draws `(candidate_index, z, eps)` using active-set projected Newton + Armijo search.
    /// Requires at least one original-law (`None`) defensive candidate.
    pub fn try_optimize_component_masses<E: From<QuadraticTiltError>>(
        candidates: &[Option<GaussianQuadraticTilt>],
        min_component_mass: f64,
        pilot_draws: &[(usize, f64, f64)],
        mut payoff: impl FnMut(f64, f64) -> Result<f64, E>,
    ) -> Result<(Self, Vec<f64>), E> {
        let k = candidates.len();
        if !valid_pilot_floor(k, min_component_mass) || !candidates.iter().any(Option::is_none) {
            return Err(QuadraticTiltError::InvalidLoss.into());
        }
        let uniform_specs: Vec<(f64, Option<GaussianQuadraticTilt>)> =
            candidates.iter().map(|&c| (1.0, c)).collect();
        let base_mix = Self::from_components(&uniform_specs).map_err(E::from)?;

        let pi_w = pilot_probabilities(k, pilot_draws, |z| z.is_finite())?;
        let mut active_samples = Vec::new();
        for &(index, z, eps) in pilot_draws {
            let (z_w, eps_w) = (Wide::from_f64(z), Wide::from_f64(eps));
            let (factor_w, noise_w) = base_mix.component_coordinates(index, z_w, eps_w);
            let factor = factor_w.to_f64();
            let noise = noise_w.to_f64();
            if !factor.is_finite() || !noise.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let y = payoff(factor, noise)?;
            if !y.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            if y == 0.0 {
                continue;
            }
            let sample = base_mix
                .with_log_densities(index, z_w, eps_w, |us, u_max| {
                    pilot_second_moment_sample(y, &pi_w, us, u_max)
                })
                .map_err(E::from)?;
            if !sample.0.is_zero() {
                active_samples.push(sample);
            }
        }

        let masses = optimize_pilot_mixture_masses(k, min_component_mass, &active_samples)
            .map_err(E::from)?;
        let opt_specs: Vec<(f64, Option<GaussianQuadraticTilt>)> = masses
            .iter()
            .copied()
            .zip(candidates.iter().copied())
            .collect();
        let opt_mix = Self::from_components(&opt_specs).map_err(E::from)?;
        Ok((opt_mix, masses))
    }
}

fn defensive_bound_from_masses(
    original_mass: Wide,
    non_original_mass: Wide,
) -> Result<Option<f64>, QuadraticTiltError> {
    if original_mass.is_zero() {
        Ok(None)
    } else {
        let bound = scaled_ln_1p(non_original_mass / original_mass).to_f64();
        if !bound.is_finite() {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Ok(Some(bound))
    }
}

fn shifted_mixture_denominator<T>(
    components: &[(Wide, T)],
    us: &[Wide],
    u_max: Wide,
) -> Result<Wide, QuadraticTiltError> {
    let mut shifted = Wide::ZERO;
    for ((mass, _), &u_j) in components.iter().zip(us) {
        let diff = u_j - u_max;
        let factor = if diff.is_zero() {
            Wide::from_f64(1.)
        } else {
            scaled_exp(diff)
        };
        shifted = shifted + *mass * factor;
    }
    if shifted.is_zero() || !shifted.hi.is_finite() || shifted.hi <= 0. {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    Ok(shifted)
}

fn mixture_log_likelihood_ratio<T>(
    components: &[(Wide, T)],
    total: Wide,
    us: &[Wide],
    u_max: Wide,
) -> Result<Wide, QuadraticTiltError> {
    let mut delta = Wide::ZERO;
    for ((mass, _), &u_j) in components.iter().zip(us) {
        let diff = u_j - u_max;
        if !diff.is_zero() {
            delta = delta + *mass * scaled_exp_m1(diff);
        }
    }
    let r = delta / total;
    if r.hi.is_finite() && r.to_f64() > -0.125 {
        Ok(-u_max - scaled_ln_1p(r))
    } else {
        let shifted = shifted_mixture_denominator(components, us, u_max)?;
        Ok(scaled_ln(total / shifted) - u_max)
    }
}

fn mixture_atom_weight<T>(
    numerator_mass: Wide,
    components: &[(Wide, T)],
    us: &[Wide],
    u_max: Wide,
) -> Result<Wide, QuadraticTiltError> {
    let shifted = shifted_mixture_denominator(components, us, u_max)?;
    let w = (numerator_mass / shifted) * scaled_exp(-u_max);
    if !w.hi.is_finite() || w.hi < 0. {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    Ok(w)
}

fn pilot_second_moment_sample(
    y: f64,
    pi_w: &[Wide],
    us: &[Wide],
    u_max: Wide,
) -> Result<(Wide, Vec<f64>), QuadraticTiltError> {
    let one = Wide::from_f64(1.0);
    let mut r_f64 = Vec::with_capacity(us.len());
    let mut pi_denom = Wide::ZERO;
    for (j, &u_j) in us.iter().enumerate() {
        let diff = u_j - u_max;
        let r_w = if diff.is_zero() {
            one
        } else {
            scaled_exp(diff)
        };
        let rf = r_w.to_f64();
        if !rf.is_finite() || rf < 0.0 {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        r_f64.push(rf);
        if !pi_w[j].is_zero() {
            pi_denom = pi_denom + pi_w[j] * r_w;
        }
    }
    if pi_denom.is_zero() || !pi_denom.hi.is_finite() || pi_denom.hi <= 0.0 {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    let y_w = Wide::from_f64(y);
    let w_c = ((y_w * y_w) / pi_denom) * scaled_exp(-u_max * 2.0);
    if !w_c.hi.is_finite() || w_c.hi < 0.0 {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    Ok((w_c, r_f64))
}

/// Importance-weighted Value-at-Risk and Expected Shortfall (Rockafellar & Uryasev, 2000;
/// Acerbi & Tasche, 2002) with Sun & Hong (2010) density-free Bahadur replicate standard
/// error for ES and Glasserman (2004, §9.2.4) inverted exceedance-band VaR confidence interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImportanceTailRiskEstimate {
    pub var: f64,
    pub expected_shortfall: f64,
    pub es_standard_error: f64,
    pub tail_probability_at_var: f64,
    pub tail_probability_standard_error: f64,
    pub var_confidence_interval: Option<(f64, f64)>,
}

fn validate_var_es_params(
    confidence_alpha: f64,
    ci_z_score: f64,
    n_replicates: usize,
) -> Result<(), QuadraticTiltError> {
    if !confidence_alpha.is_finite()
        || confidence_alpha <= 0.
        || confidence_alpha >= 1.
        || !ci_z_score.is_finite()
        || ci_z_score <= 0.
    {
        return Err(QuadraticTiltError::InvalidLoss);
    }
    if n_replicates < 2 {
        return Err(QuadraticTiltError::InvalidDraw);
    }
    Ok(())
}

type WeightedLoss = (usize, f64, Wide);

fn loss_buffer(n: usize, components: usize) -> Result<Vec<WeightedLoss>, QuadraticTiltError> {
    let count = n
        .checked_mul(components)
        .ok_or(QuadraticTiltError::InvalidLoss)?;
    let mut atoms = Vec::new();
    atoms
        .try_reserve_exact(count)
        .map_err(|_| QuadraticTiltError::InvalidLoss)?;
    Ok(atoms)
}

fn compute_importance_var_es(
    confidence_alpha: f64,
    ci_z_score: f64,
    n_replicates: usize,
    mut atoms: Vec<WeightedLoss>,
) -> Result<ImportanceTailRiskEstimate, QuadraticTiltError> {
    validate_var_es_params(confidence_alpha, ci_z_score, n_replicates)?;
    let p_tail = Wide::from_f64(1.) - Wide::from_f64(confidence_alpha);
    let n_w = Wide::from_f64(n_replicates as f64);
    let target_mass = p_tail * n_w;

    atoms.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut groups: Vec<(f64, Wide)> = Vec::new();
    let mut cum = Wide::ZERO;
    for &(_, loss, w) in &atoms {
        cum = cum + w;
        if let Some(last) = groups.last_mut()
            && last.0.to_bits() == loss.to_bits()
        {
            last.1 = cum;
        } else {
            groups.push((loss, cum));
        }
    }
    let total_mass = cum;
    if !total_mass.hi.is_finite() || (total_mass - target_mass).hi <= 0. {
        return Err(QuadraticTiltError::NumericalFailure);
    }

    let quantile_for_tail_mass = |tm: Wide| -> Option<f64> {
        if !tm.hi.is_finite() || tm.hi <= 0. || (total_mass - tm).hi <= 0. {
            return None;
        }
        let idx = groups.partition_point(|&(_, c)| (c - tm).hi <= 0.);
        groups.get(idx).map(|&(v, _)| v)
    };

    let var = quantile_for_tail_mass(target_mass).ok_or(QuadraticTiltError::NumericalFailure)?;
    let var_w = Wide::from_f64(var);

    let mut rep_excess = vec![Wide::ZERO; n_replicates];
    let mut rep_hit = vec![Wide::ZERO; n_replicates];
    for &(rep, loss, w) in &atoms {
        if loss > var {
            rep_hit[rep] = rep_hit[rep] + w;
            rep_excess[rep] = rep_excess[rep] + w * (Wide::from_f64(loss) - var_w);
        }
    }

    let denom_se = n_w * Wide::from_f64((n_replicates - 1) as f64);
    let stats = |replicates: &[Wide]| {
        let mean = replicates.iter().copied().fold(Wide::ZERO, |a, b| a + b) / n_w;
        let mut sum = Wide::ZERO;
        for &value in replicates {
            let d = value - mean;
            sum = sum + d * d;
        }
        (mean, scaled_sqrt(sum / denom_se))
    };
    let (mean_excess, excess_se) = stats(&rep_excess);
    let es_w = var_w + mean_excess / p_tail;
    let es_se_w = excess_se / p_tail;
    let (p_hat_w, p_se_w) = stats(&rep_hit);
    let band = p_se_w * Wide::from_f64(ci_z_score) * n_w;
    let var_confidence_interval = match (
        quantile_for_tail_mass(target_mass + band),
        quantile_for_tail_mass(target_mass - band),
    ) {
        (Some(lo), Some(hi)) => Some((lo.min(hi), hi.max(lo))),
        _ => None,
    };

    let expected_shortfall = es_w.to_f64();
    let es_standard_error = es_se_w.to_f64();
    let tail_probability_at_var = p_hat_w.to_f64();
    let tail_probability_standard_error = p_se_w.to_f64();
    if ![
        var,
        expected_shortfall,
        es_standard_error,
        tail_probability_at_var,
        tail_probability_standard_error,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(QuadraticTiltError::NumericalFailure);
    }

    Ok(ImportanceTailRiskEstimate {
        var,
        expected_shortfall,
        es_standard_error,
        tail_probability_at_var,
        tail_probability_standard_error,
        var_confidence_interval,
    })
}

/// Multi-factor Gaussian delta-gamma quadratic loss specification
/// `Q(Z, eps) = constant_drift_c0 + linear_delta^T Z + Z^T quadratic_gamma Z + noise_volatility * eps`
/// for `Z ~ N(0, I_d)` (`d >= 1`) and independent `eps ~ N(0, 1)`.
/// `quadratic_gamma` must be finite and symmetric (`B[i][j] == B[j][i]`), and may be indefinite
/// (both positive and negative eigenvalues).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiFactorQuadraticLossSpec {
    pub constant_drift_c0: f64,
    pub linear_delta: Vec<f64>,
    pub quadratic_gamma: Vec<Vec<f64>>,
    pub noise_volatility: f64,
    pub threshold: f64,
}

/// Multi-factor exponential tilt of a Gaussian quadratic loss with arbitrary
/// symmetric (possibly indefinite or concave) Hessian.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiFactorQuadraticTilt {
    basis: Option<Vec<Vec<f64>>>,
    theta: Wide,
    eigen_means: Vec<Wide>,
    eigen_std_devs: Vec<Wide>,
    log_eigen_std_devs: Vec<Wide>,
    t: Vec<Wide>,
    noise_mean: Wide,
    noise_volatility: Wide,
    excess_linear: Vec<Wide>,
    excess_quad: Vec<Wide>,
    log_weight_bound: f64,
    rate_i: Wide,
    psi_pp: Wide,
    w2_minus_u2: Wide,
}

/// A draw under the tilted multi-factor law Q for full portfolio repricing.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiFactorRepricingDraw {
    pub factors: Vec<f64>,
    pub noise: f64,
    pub log_likelihood_ratio: f64,
}

/// Multiple-importance-sampling mixture over original independent standard normal
/// (`None`) and multi-factor tilted Gaussian (`Some`) repricing proposals.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiFactorQuadraticMixture {
    dimension: usize,
    components: Vec<(Wide, Option<MultiFactorQuadraticTilt>)>,
    total: Wide,
    defensive_log_weight_bound: Option<f64>,
}

fn wide_sum(terms: &mut [Wide]) -> Wide {
    terms.sort_unstable_by_key(|v| std::cmp::Reverse(v.exp2));
    let mut acc = Wide::ZERO;
    for &t in terms.iter() {
        acc = acc + t;
    }
    acc
}

fn jacobi_symmetric_eigen(
    matrix: &[Vec<f64>],
) -> Result<(Vec<Wide>, Vec<Vec<f64>>), QuadraticTiltError> {
    let d = matrix.len();
    let max_abs = matrix
        .iter()
        .flatten()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    let scale_exp = Wide::from_f64(max_abs).exp2;
    let mut a: Vec<Vec<f64>> = matrix
        .iter()
        .map(|row| {
            row.iter()
                .map(|&v| Wide::from_f64(v).scale_exp2(-scale_exp).to_f64())
                .collect()
        })
        .collect();
    let mut u = vec![vec![0.0_f64; d]; d];
    for (i, row) in u.iter_mut().enumerate() {
        row[i] = 1.0;
    }

    let max_off_diag = |mat: &[Vec<f64>]| -> f64 {
        let mut m = 0.0_f64;
        for (p, row) in mat.iter().enumerate() {
            for &val in &row[(p + 1)..] {
                m = m.max(val.abs());
            }
        }
        m
    };

    let mut converged = false;
    for _ in 0..80 {
        if max_off_diag(&a) <= 4.0 * f64::EPSILON {
            converged = true;
            break;
        }
        for p in 0..d {
            for q in (p + 1)..d {
                let a_pq = a[p][q];
                if a_pq == 0.0 {
                    continue;
                }
                let a_pp = a[p][p];
                let a_qq = a[q][q];
                let diff = a_qq - a_pp;
                let t = if a_pq.abs() <= 1e-16 * diff.abs() {
                    a_pq / diff
                } else {
                    let tau = diff / (2.0 * a_pq);
                    if tau >= 0.0 {
                        1.0 / (tau + tau.hypot(1.0))
                    } else {
                        -1.0 / (-tau + tau.hypot(1.0))
                    }
                };
                if t == 0.0 {
                    a[p][q] = 0.0;
                    a[q][p] = 0.0;
                    continue;
                }
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                let eta = s / (1.0 + c);

                a[p][p] = a_pp - t * a_pq;
                a[q][q] = a_qq + t * a_pq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..d {
                    if r != p && r != q {
                        let arp = a[r][p];
                        let arq = a[r][q];
                        let nrp = arp - s * (arq + eta * arp);
                        let nrq = arq + s * (arp - eta * arq);
                        a[r][p] = nrp;
                        a[p][r] = nrp;
                        a[r][q] = nrq;
                        a[q][r] = nrq;
                    }
                }
                for row in &mut u {
                    let urp = row[p];
                    let urq = row[q];
                    row[p] = urp - s * (urq + eta * urp);
                    row[q] = urq + s * (urp - eta * urq);
                }
            }
        }
    }
    if !converged {
        let residual = max_off_diag(&a);
        if !residual.is_finite() || residual > 1e-10 {
            return Err(QuadraticTiltError::NumericalFailure);
        }
    }

    let mut order: Vec<usize> = (0..d).collect();
    order.sort_by(|&i, &j| a[j][j].total_cmp(&a[i][i]).then_with(|| i.cmp(&j)));
    let eigenvalues = order
        .iter()
        .map(|&idx| Wide::from_f64(a[idx][idx]).scale_exp2(scale_exp))
        .collect();
    let basis = (0..d)
        .map(|row| order.iter().map(|&col| u[row][col]).collect())
        .collect();
    Ok((eigenvalues, basis))
}

fn bisect_positive_root(
    mut seed: Wide,
    residual: impl Fn(Wide) -> Wide,
) -> Result<Wide, QuadraticTiltError> {
    if seed.is_zero() || !seed.hi.is_finite() || seed.hi <= 0. {
        seed = Wide::from_f64(1.);
    }
    let r_seed = residual(seed);
    if !r_seed.hi.is_finite() {
        return Err(QuadraticTiltError::NumericalFailure);
    }
    if r_seed.is_zero() {
        return Ok(seed);
    }
    let (mut lo, mut hi) = (seed, seed);
    if r_seed.hi < 0. {
        let mut bracketed = false;
        for _ in 0..2048 {
            lo = hi;
            hi = hi.scale_exp2(1);
            let r = residual(hi);
            if !r.hi.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure);
            }
            if r.is_zero() {
                return Ok(hi);
            }
            if r.hi > 0. {
                bracketed = true;
                break;
            }
        }
        if !bracketed {
            return Err(QuadraticTiltError::NumericalFailure);
        }
    } else {
        let mut bracketed = false;
        for _ in 0..2048 {
            hi = lo;
            lo = lo.scale_exp2(-1);
            let r = residual(lo);
            if !r.hi.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure);
            }
            if r.is_zero() {
                return Ok(lo);
            }
            if r.hi < 0. {
                bracketed = true;
                break;
            }
        }
        if !bracketed {
            return Err(QuadraticTiltError::NumericalFailure);
        }
    }
    for _ in 0..128 {
        let span = hi.exp2 - lo.exp2;
        let mid = if span > 1 {
            hi.scale_exp2(-span.div_euclid(2))
        } else {
            (lo + hi) * 0.5
        };
        let r = residual(mid);
        if r.is_zero() {
            lo = mid;
            hi = mid;
            break;
        }
        if r.hi > 0. {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let mid = (lo + hi) * 0.5;
    let candidate = Wide { lo: 0., ..mid };
    if residual(candidate).is_zero() {
        Ok(candidate)
    } else {
        Ok(mid)
    }
}

struct PreparedMultiFactorSpec {
    basis: Option<Vec<Vec<f64>>>,
    eigenvalues: Vec<Wide>,
    eigen_delta: Vec<Wide>,
    sigma: Wide,
    c0: Wide,
}

struct MultiFactorSaddlepointWide {
    theta: Wide,
    u_vec: Vec<Wide>,
    v_vec: Vec<Wide>,
    a_sq: Vec<Wide>,
    two_lam_sq: Vec<Wide>,
}

impl PreparedMultiFactorSpec {
    fn solve_saddlepoint_wide(
        &self,
        threshold: f64,
    ) -> Result<MultiFactorSaddlepointWide, QuadraticTiltError> {
        use QuadraticTiltError::*;
        if !threshold.is_finite() {
            return Err(InvalidLoss);
        }
        let d = self.eigenvalues.len();
        let sigma = self.sigma;
        let c0 = self.c0;
        let threshold = Wide::from_f64(threshold);
        let mut target_terms = Vec::with_capacity(d + 2);
        target_terms.push(threshold);
        target_terms.push(-c0);
        for &lam in &self.eigenvalues {
            target_terms.push(-lam);
        }
        let target = wide_sum(&mut target_terms);
        if target.hi <= 0. {
            return Err(InvalidLoss);
        }

        let one = Wide::from_f64(1.);
        let s2 = sigma * sigma;
        let a_sq: Vec<Wide> = self.eigen_delta.iter().map(|&a| a * a).collect();
        let two_lam_sq: Vec<Wide> = self.eigenvalues.iter().map(|&l| l * l * 2.).collect();
        let mut slope0 = s2;
        for k in 0..d {
            slope0 = slope0 + a_sq[k] + two_lam_sq[k];
        }
        let seed = target / slope0;

        let mut max_idx = 0;
        for k in 1..d {
            if (self.eigenvalues[k] - self.eigenvalues[max_idx]).hi > 0. {
                max_idx = k;
            }
        }
        let lambda_max = self.eigenvalues[max_idx];

        let (theta, u_vec, v_vec) = if lambda_max.hi > 0. {
            // Case A: right pole at theta_max = 1 / (2 * lambda_max).
            let deltas: Vec<Wide> = self
                .eigenvalues
                .iter()
                .map(|&lam| {
                    if lam == lambda_max {
                        Wide::ZERO
                    } else {
                        lambda_max - lam
                    }
                })
                .collect();
            let gap = s2 - lambda_max * target * 2.;
            let w = bisect_positive_root(seed, |w| {
                let mut m_sum = Wide::ZERO;
                for k in 0..d {
                    let dk = deltas[k];
                    let denom = if dk.is_zero() { one } else { one + dk * w * 2. };
                    let lin_ratio = (one + (lambda_max + dk) * w) / denom;
                    m_sum = m_sum + (two_lam_sq[k] + a_sq[k] * lin_ratio) / denom;
                }
                if s2.is_zero() {
                    w * m_sum - target
                } else {
                    let v_max = one + lambda_max * w * 2.;
                    w * m_sum + (w * gap - target) / v_max
                }
            })?;
            let v_max = one + lambda_max * w * 2.;
            let theta = w / v_max;
            let mut u_vec = Vec::with_capacity(d);
            let mut v_vec = Vec::with_capacity(d);
            for &dk in &deltas {
                if dk.is_zero() {
                    u_vec.push(w);
                    v_vec.push(v_max);
                } else {
                    let denom = one + dk * w * 2.;
                    u_vec.push(w / denom);
                    v_vec.push(v_max / denom);
                }
            }
            (theta, u_vec, v_vec)
        } else if self.eigenvalues.iter().all(|l| l.is_zero()) {
            // Pure linear Gaussian fast-path.
            let theta = seed;
            (theta, vec![theta; d], vec![one; d])
        } else {
            // Case B: all eigenvalues <= 0, no right pole (theta in (0, +inf)).
            let abs_lams: Vec<Wide> = self
                .eigenvalues
                .iter()
                .map(|&l| if l.is_zero() { Wide::ZERO } else { -l })
                .collect();
            let bounded_support = s2.is_zero()
                && (0..d).all(|k| !abs_lams[k].is_zero() || self.eigen_delta[k].is_zero());
            let headroom = if bounded_support {
                let mut max_excess = Wide::ZERO;
                for k in 0..d {
                    if !abs_lams[k].is_zero() {
                        max_excess = max_excess + abs_lams[k] + a_sq[k] / (abs_lams[k] * 4.);
                    }
                }
                let diff = max_excess - target;
                if diff.hi <= 0. {
                    return Err(InvalidLoss);
                }
                if (target * 2. - max_excess).hi > 0. {
                    Some(diff)
                } else {
                    None
                }
            } else {
                None
            };
            let theta = bisect_positive_root(seed, |th| {
                if let Some(hr) = headroom {
                    let mut deficit = Wide::ZERO;
                    for k in 0..d {
                        let al = abs_lams[k];
                        if !al.is_zero() {
                            let denom = one + al * th * 2.;
                            deficit = deficit + al / denom + a_sq[k] / (al * 4. * denom * denom);
                        }
                    }
                    hr - deficit
                } else {
                    let mut g = s2 * th;
                    for k in 0..d {
                        let al = abs_lams[k];
                        if al.is_zero() {
                            g = g + a_sq[k] * th;
                        } else {
                            let denom = one + al * th * 2.;
                            let u = th / denom;
                            let lin_ratio = (one + al * th) / denom;
                            g = g + u * (two_lam_sq[k] + a_sq[k] * lin_ratio);
                        }
                    }
                    g - target
                }
            })?;
            let mut u_vec = Vec::with_capacity(d);
            let mut v_vec = Vec::with_capacity(d);
            for &al in &abs_lams {
                if al.is_zero() {
                    u_vec.push(theta);
                    v_vec.push(one);
                } else {
                    let denom = one + al * theta * 2.;
                    u_vec.push(theta / denom);
                    v_vec.push(one / denom);
                }
            }
            (theta, u_vec, v_vec)
        };

        if !theta.hi.is_finite() || theta.hi <= 0. {
            return Err(NumericalFailure);
        }
        Ok(MultiFactorSaddlepointWide {
            theta,
            u_vec,
            v_vec,
            a_sq,
            two_lam_sq,
        })
    }

    fn eval_prob_wide(&self, threshold: f64) -> Result<f64, QuadraticTiltError> {
        let MultiFactorSaddlepointWide {
            theta,
            u_vec,
            v_vec,
            a_sq,
            two_lam_sq,
        } = self.solve_saddlepoint_wide(threshold)?;
        let d = self.eigenvalues.len();
        let sigma = self.sigma;
        let s2 = sigma * sigma;
        let noise_mean = sigma * theta;
        let mut mean_sq_sum = noise_mean * noise_mean;
        let mut trace_sum = Wide::ZERO;
        let mut psi_pp = s2;
        let mut w2_u2_terms = Vec::with_capacity(d);

        for k in 0..d {
            let u_k = u_vec[k];
            let v_k = v_vec[k];
            let mean_k = self.eigen_delta[k] * u_k;
            let t_k = self.eigenvalues[k] * u_k;
            let log_sd_k = if (t_k + Wide::from_f64(0.25)).hi > 0. {
                scaled_ln_1p(t_k * 2.) * 0.5
            } else {
                scaled_ln(v_k) * 0.5
            };
            let (trace_k, trace_minus_t2_k) = if t_k.is_zero() || t_k.exp2 < -15 {
                (small_t_trace(t_k), small_t_trace_minus_t2(t_k))
            } else {
                let tr = t_k - log_sd_k;
                (tr, tr - t_k * t_k)
            };
            mean_sq_sum = mean_sq_sum + mean_k * mean_k;
            trace_sum = trace_sum + trace_k;
            psi_pp = psi_pp + two_lam_sq[k] * v_k * v_k + a_sq[k] * v_k * v_k * v_k;
            w2_u2_terms.push((trace_minus_t2_k - mean_k * mean_k * t_k) * 2.);
        }

        let rate_i = mean_sq_sum * 0.5 + trace_sum;
        let w2_minus_u2 = wide_sum(&mut w2_u2_terms);
        lugannani_rice_from_wide(theta, rate_i, psi_pp, w2_minus_u2)
    }

    fn tilt_at_threshold(
        &self,
        threshold: f64,
    ) -> Result<MultiFactorQuadraticTilt, QuadraticTiltError> {
        use QuadraticTiltError::*;
        let MultiFactorSaddlepointWide {
            theta,
            u_vec,
            v_vec,
            a_sq,
            two_lam_sq,
        } = self.solve_saddlepoint_wide(threshold)?;
        let d = self.eigenvalues.len();
        let sigma = self.sigma;
        let s2 = sigma * sigma;

        let noise_mean = sigma * theta;
        let mut eigen_means = Vec::with_capacity(d);
        let mut eigen_std_devs = Vec::with_capacity(d);
        let mut log_eigen_std_devs = Vec::with_capacity(d);
        let mut t_vec = Vec::with_capacity(d);
        let mut excess_linear = Vec::with_capacity(d);
        let mut excess_quad = Vec::with_capacity(d);
        let mut mean_sq_sum = noise_mean * noise_mean;
        let mut trace_sum = Wide::ZERO;
        let mut psi_pp = s2;
        let mut w2_u2_terms = Vec::with_capacity(d);

        for k in 0..d {
            let u_k = u_vec[k];
            let v_k = v_vec[k];
            let mean_k = self.eigen_delta[k] * u_k;
            let sd_k = scaled_sqrt(v_k);
            let t_k = self.eigenvalues[k] * u_k;
            let log_sd_k = if (t_k + Wide::from_f64(0.25)).hi > 0. {
                scaled_ln_1p(t_k * 2.) * 0.5
            } else {
                scaled_ln(v_k) * 0.5
            };
            let (trace_k, trace_minus_t2_k) = if t_k.is_zero() || t_k.exp2 < -15 {
                (small_t_trace(t_k), small_t_trace_minus_t2(t_k))
            } else {
                let tr = t_k - log_sd_k;
                (tr, tr - t_k * t_k)
            };
            mean_sq_sum = mean_sq_sum + mean_k * mean_k;
            trace_sum = trace_sum + trace_k;
            psi_pp = psi_pp + two_lam_sq[k] * v_k * v_k + a_sq[k] * v_k * v_k * v_k;
            w2_u2_terms.push((trace_minus_t2_k - mean_k * mean_k * t_k) * 2.);
            eigen_means.push(mean_k);
            eigen_std_devs.push(sd_k);
            log_eigen_std_devs.push(log_sd_k);
            t_vec.push(t_k);
            excess_linear.push(self.eigen_delta[k] * v_k * sd_k);
            excess_quad.push(self.eigenvalues[k] * v_k);
        }

        let rate_i = mean_sq_sum * 0.5 + trace_sum;
        let w2_minus_u2 = wide_sum(&mut w2_u2_terms);
        let log_weight_bound = (-rate_i).to_f64();
        let theta_f64 = theta.to_f64();
        if !log_weight_bound.is_finite() || !theta_f64.is_finite() || theta_f64 <= 0. {
            return Err(NumericalFailure);
        }

        Ok(MultiFactorQuadraticTilt {
            basis: self.basis.clone(),
            theta,
            eigen_means,
            eigen_std_devs,
            log_eigen_std_devs,
            t: t_vec,
            noise_mean,
            noise_volatility: sigma,
            excess_linear,
            excess_quad,
            log_weight_bound,
            rate_i,
            psi_pp,
            w2_minus_u2,
        })
    }

    fn quantile(&self, confidence_alpha: f64) -> Result<f64, QuadraticTiltError> {
        let d = self.eigenvalues.len();
        let mut mu_terms = Vec::with_capacity(d + 1);
        mu_terms.push(self.c0);
        for &lam in &self.eigenvalues {
            mu_terms.push(lam);
        }
        let mu_q = wide_sum(&mut mu_terms);

        let s2 = self.sigma * self.sigma;
        let mut k2_terms = Vec::with_capacity(2 * d + 1);
        k2_terms.push(s2);
        let mut k3_terms = Vec::with_capacity(2 * d);
        let mut has_pos_lam = false;
        let mut has_neg_lam = false;
        for k in 0..d {
            let a = self.eigen_delta[k];
            let lam = self.eigenvalues[k];
            let a2 = a * a;
            let lam2 = lam * lam;
            k2_terms.push(a2);
            k2_terms.push(lam2 * 2.);
            k3_terms.push(a2 * lam * 6.);
            k3_terms.push(lam2 * lam * 8.);
            if lam.hi > 0. {
                has_pos_lam = true;
            } else if lam.hi < 0. {
                has_neg_lam = true;
            }
        }
        let kappa2 = wide_sum(&mut k2_terms);
        let kappa3 = wide_sum(&mut k3_terms);

        let max_excess = if !has_pos_lam
            && has_neg_lam
            && s2.is_zero()
            && (0..d).all(|k| !self.eigenvalues[k].is_zero() || self.eigen_delta[k].is_zero())
        {
            let mut me_terms = Vec::with_capacity(2 * d);
            for k in 0..d {
                let lam = self.eigenvalues[k];
                if !lam.is_zero() {
                    let al = -lam;
                    let a2 = self.eigen_delta[k] * self.eigen_delta[k];
                    me_terms.push(al);
                    me_terms.push(a2 / (al * 4.));
                }
            }
            Some(wide_sum(&mut me_terms))
        } else {
            None
        };

        solve_lugannani_rice_quantile(confidence_alpha, mu_q, kappa2, kappa3, max_excess, |x| {
            self.eval_prob_wide(x)
        })
    }
}

impl MultiFactorQuadraticLossSpec {
    /// Construct a diagonal multi-factor quadratic loss specification.
    pub fn from_diagonal(
        constant_drift_c0: f64,
        linear_delta: Vec<f64>,
        eigen_gamma: Vec<f64>,
        noise_volatility: f64,
        threshold: f64,
    ) -> Result<Self, QuadraticTiltError> {
        let d = linear_delta.len();
        if d == 0 || eigen_gamma.len() != d {
            return Err(QuadraticTiltError::InvalidLoss);
        }
        let mut quadratic_gamma = vec![vec![0.0; d]; d];
        for (i, &lam) in eigen_gamma.iter().enumerate() {
            quadratic_gamma[i][i] = lam;
        }
        Ok(Self {
            constant_drift_c0,
            linear_delta,
            quadratic_gamma,
            noise_volatility,
            threshold,
        })
    }

    fn prepare(&self) -> Result<PreparedMultiFactorSpec, QuadraticTiltError> {
        use QuadraticTiltError::*;
        let d = self.linear_delta.len();
        if d == 0
            || self.quadratic_gamma.len() != d
            || self.quadratic_gamma.iter().any(|row| row.len() != d)
            || !self.constant_drift_c0.is_finite()
            || !self.noise_volatility.is_finite()
            || self.noise_volatility < 0.0
            || self.linear_delta.iter().any(|v| !v.is_finite())
            || self
                .quadratic_gamma
                .iter()
                .flatten()
                .any(|v| !v.is_finite())
        {
            return Err(InvalidLoss);
        }
        let mut is_diagonal = true;
        let mut has_nonzero_gamma = false;
        for i in 0..d {
            if self.quadratic_gamma[i][i] != 0.0 {
                has_nonzero_gamma = true;
            }
            for j in (i + 1)..d {
                let bij = self.quadratic_gamma[i][j];
                if bij != self.quadratic_gamma[j][i] {
                    return Err(InvalidLoss);
                }
                if bij != 0.0 {
                    is_diagonal = false;
                    has_nonzero_gamma = true;
                }
            }
        }
        if self.noise_volatility == 0.0
            && !has_nonzero_gamma
            && self.linear_delta.iter().all(|&v| v == 0.0)
        {
            return Err(InvalidLoss);
        }

        let (basis, eigenvalues, eigen_delta) = if is_diagonal {
            let eigenvalues = (0..d)
                .map(|i| Wide::from_f64(self.quadratic_gamma[i][i]))
                .collect::<Vec<_>>();
            let eigen_delta = self
                .linear_delta
                .iter()
                .copied()
                .map(Wide::from_f64)
                .collect::<Vec<_>>();
            (None, eigenvalues, eigen_delta)
        } else {
            let (eigenvalues, u) = jacobi_symmetric_eigen(&self.quadratic_gamma)?;
            let mut proj = Vec::with_capacity(d);
            let eigen_delta = (0..d)
                .map(|k| {
                    proj.clear();
                    for (u_row, &a_r) in u.iter().zip(&self.linear_delta) {
                        proj.push(Wide::from_f64(u_row[k]) * Wide::from_f64(a_r));
                    }
                    wide_sum(&mut proj)
                })
                .collect();
            (Some(u), eigenvalues, eigen_delta)
        };

        Ok(PreparedMultiFactorSpec {
            basis,
            eigenvalues,
            eigen_delta,
            sigma: Wide::from_f64(self.noise_volatility),
            c0: Wide::from_f64(self.constant_drift_c0),
        })
    }

    /// Solve the exact multi-factor saddlepoint equation for arbitrary symmetric
    /// (including indefinite and purely concave) `quadratic_gamma`.
    pub fn try_quadratic_tilt(&self) -> Result<MultiFactorQuadraticTilt, QuadraticTiltError> {
        if !self.threshold.is_finite() {
            return Err(QuadraticTiltError::InvalidLoss);
        }
        self.prepare()?.tilt_at_threshold(self.threshold)
    }

    /// Invert `lugannani_rice_tail_probability() == 1 - confidence_alpha` on `(c_0 + tr(B), Q_max)`
    /// to obtain the automatic right-tail proxy quantile `x_α` without manual threshold tuning.
    pub fn try_lugannani_rice_quantile(
        &self,
        confidence_alpha: f64,
    ) -> Result<f64, QuadraticTiltError> {
        self.prepare()?.quantile(confidence_alpha)
    }

    /// Solve for the Lugannani–Rice proxy quantile `x_α` at `confidence_alpha` and return
    /// the corresponding confidence-pitched multi-factor saddlepoint tilt directly.
    pub fn try_quadratic_tilt_for_confidence(
        &self,
        confidence_alpha: f64,
    ) -> Result<MultiFactorQuadraticTilt, QuadraticTiltError> {
        let prep = self.prepare()?;
        let x = prep.quantile(confidence_alpha)?;
        prep.tilt_at_threshold(x)
    }
}

impl MultiFactorQuadraticTilt {
    pub fn dimension(&self) -> usize {
        self.eigen_means.len()
    }

    pub fn theta(&self) -> f64 {
        self.theta.to_f64()
    }

    pub fn eigen_means(&self) -> Vec<f64> {
        self.eigen_means.iter().map(|v| v.to_f64()).collect()
    }

    pub fn eigen_std_devs(&self) -> Vec<f64> {
        self.eigen_std_devs.iter().map(|v| v.to_f64()).collect()
    }

    pub fn noise_mean(&self) -> f64 {
        self.noise_mean.to_f64()
    }

    pub fn log_weight_bound(&self) -> f64 {
        self.log_weight_bound
    }

    /// Lugannani–Rice saddlepoint tail probability approximation for `P(Q > x)`
    /// (Lugannani & Rice, 1980; Glasserman, Heidelberger & Shahabuddin, 2000).
    pub fn lugannani_rice_tail_probability(&self) -> Result<f64, QuadraticTiltError> {
        lugannani_rice_from_wide(self.theta, self.rate_i, self.psi_pp, self.w2_minus_u2)
    }

    fn physical_factors_wide(&self, z_w: &[Wide]) -> Vec<Wide> {
        let d = self.dimension();
        let y_w: Vec<Wide> = (0..d)
            .map(|k| self.eigen_means[k] + self.eigen_std_devs[k] * z_w[k])
            .collect();
        match &self.basis {
            None => y_w,
            Some(u) => {
                let mut row_terms = Vec::with_capacity(d);
                u.iter()
                    .map(|u_row| {
                        row_terms.clear();
                        for (&u_rk, &yk) in u_row.iter().zip(&y_w) {
                            row_terms.push(Wide::from_f64(u_rk) * yk);
                        }
                        wide_sum(&mut row_terms)
                    })
                    .collect()
            }
        }
    }

    fn log_ratio_local(&self, z_local: &[Wide], eps_local: Wide) -> Wide {
        let d = self.dimension();
        let mut terms = Vec::with_capacity(2 * d + 1);
        let n = self.noise_mean;
        terms.push(-n * (n * 0.5 + eps_local));
        for k in 0..d {
            let zk = z_local[k];
            let mk = self.eigen_means[k];
            let sdk = self.eigen_std_devs[k];
            let tk = self.t[k];
            if tk.is_zero() || tk.exp2 < -15 {
                let trace = small_t_trace(tk);
                terms.push(-trace - (tk * zk * zk - tk));
                terms.push(-mk * (mk * 0.5 + sdk * zk));
            } else {
                let yk = mk + sdk * zk;
                terms.push(self.log_eigen_std_devs[k]);
                terms.push((zk - yk) * (zk + yk) * 0.5);
            }
        }
        wide_sum(&mut terms)
    }

    /// Log weighted indicator for independent standard normal inputs `(z, eps)`.
    /// Non-exceedances (including ties) return negative infinity.
    pub fn try_log_contribution(&self, z: &[f64], eps: f64) -> Result<f64, QuadraticTiltError> {
        let d = self.dimension();
        if z.len() != d || !z.iter().all(|v| v.is_finite()) || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        let mut terms = Vec::with_capacity(2 * d + 1);
        terms.push(self.noise_volatility * eps);
        for (k, &zk) in z.iter().enumerate() {
            terms.push(self.excess_linear[k] * zk);
            terms.push(self.excess_quad[k] * zk * zk - self.excess_quad[k]);
        }
        let excess = wide_sum(&mut terms);
        Ok(if excess.hi > 0. {
            self.log_weight_bound - (self.theta * excess).to_f64()
        } else {
            f64::NEG_INFINITY
        })
    }

    /// One unbiased tail probability observation for the quadratic proxy.
    pub fn try_contribution(&self, z: &[f64], eps: f64) -> Result<f64, QuadraticTiltError> {
        Ok(self.try_log_contribution(z, eps)?.exp())
    }

    /// Transform independent standard normals `(z, eps)` to physical factors and
    /// return the unconditional log density ratio `log(dP / dQ)` for full repricing.
    pub fn try_repricing_draw(
        &self,
        z: &[f64],
        eps: f64,
    ) -> Result<MultiFactorRepricingDraw, QuadraticTiltError> {
        let d = self.dimension();
        if z.len() != d || !z.iter().all(|v| v.is_finite()) || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        let z_w: Vec<Wide> = z.iter().copied().map(Wide::from_f64).collect();
        let eps_w = Wide::from_f64(eps);
        let factors: Vec<f64> = self
            .physical_factors_wide(&z_w)
            .into_iter()
            .map(Wide::to_f64)
            .collect();
        let noise = (self.noise_mean + eps_w).to_f64();
        let log_likelihood_ratio = self.log_ratio_local(&z_w, eps_w).to_f64();
        if !factors.iter().all(|v| v.is_finite())
            || !noise.is_finite()
            || !log_likelihood_ratio.is_finite()
        {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Ok(MultiFactorRepricingDraw {
            factors,
            noise,
            log_likelihood_ratio,
        })
    }
}

impl MultiFactorQuadraticMixture {
    /// Build a multi-factor mixture proposal from positive relative masses and
    /// components. `None` denotes the original independent standard normal law `N(0, I_{d+1})`.
    pub fn from_components(
        dimension: usize,
        components: &[(f64, Option<MultiFactorQuadraticTilt>)],
    ) -> Result<Self, QuadraticTiltError> {
        if dimension == 0
            || components.is_empty()
            || components.iter().any(|(mass, tilt)| {
                !mass.is_finite()
                    || *mass <= 0.
                    || tilt.as_ref().is_some_and(|t| t.dimension() != dimension)
            })
        {
            return Err(QuadraticTiltError::InvalidLoss);
        }
        let mut stored = Vec::with_capacity(components.len());
        let mut original_mass = Wide::ZERO;
        let mut non_original_mass = Wide::ZERO;
        for (mass, tilt) in components {
            let w = Wide::from_f64(*mass);
            if tilt.is_none() {
                original_mass = original_mass + w;
            } else {
                non_original_mass = non_original_mass + w;
            }
            stored.push((w, tilt.clone()));
        }
        let total = original_mass + non_original_mass;
        let defensive_log_weight_bound =
            defensive_bound_from_masses(original_mass, non_original_mass)?;
        Ok(Self {
            dimension,
            components: stored,
            total,
            defensive_log_weight_bound,
        })
    }

    pub fn dimension(&self) -> usize {
        self.dimension
    }

    pub fn len(&self) -> usize {
        self.components.len()
    }

    pub fn is_empty(&self) -> bool {
        self.components.is_empty()
    }

    /// Universal upper bound `ln(S / m_orig)` on `log(dP / dQ_mix)` when at least
    /// one original-law (`None`) defensive component is present.
    pub fn defensive_log_weight_bound(&self) -> Option<f64> {
        self.defensive_log_weight_bound
    }

    fn component_coordinates(&self, index: usize, z_w: &[Wide], eps_w: Wide) -> (Vec<Wide>, Wide) {
        match &self.components[index].1 {
            None => (z_w.to_vec(), eps_w),
            Some(t) => (t.physical_factors_wide(z_w), t.noise_mean + eps_w),
        }
    }

    fn with_log_densities<R>(
        &self,
        index: usize,
        z_w: &[Wide],
        eps_w: Wide,
        factors_w: &[Wide],
        f: impl FnOnce(&[Wide], Wide) -> Result<R, QuadraticTiltError>,
    ) -> Result<R, QuadraticTiltError> {
        let d = self.dimension;
        let mut us = vec![Wide::ZERO; self.components.len()];
        let comp_i = &self.components[index].1;
        let comp_i_canonical = comp_i.as_ref().is_none_or(|t| t.basis.is_none());
        let n_i = comp_i.as_ref().map_or(Wide::ZERO, |t| t.noise_mean);
        let one = Wide::from_f64(1.);

        let mut z_local = vec![Wide::ZERO; d];
        let mut proj = Vec::with_capacity(d);
        let mut u_max = Wide::ZERO;

        for (j, (_, comp_j)) in self.components.iter().enumerate() {
            let u_j = match comp_j {
                None => Wide::ZERO,
                Some(t_j) => {
                    if j == index {
                        -t_j.log_ratio_local(z_w, eps_w)
                    } else {
                        let eps_local = (n_i - t_j.noise_mean) + eps_w;
                        if comp_i_canonical && t_j.basis.is_none() {
                            for k in 0..d {
                                let (m_i, sd_i) = match comp_i {
                                    None => (Wide::ZERO, one),
                                    Some(t_i) => (t_i.eigen_means[k], t_i.eigen_std_devs[k]),
                                };
                                z_local[k] = ((m_i - t_j.eigen_means[k]) + sd_i * z_w[k])
                                    / t_j.eigen_std_devs[k];
                            }
                        } else if let Some(u_j_mat) = &t_j.basis {
                            for (k, z_loc) in z_local.iter_mut().enumerate() {
                                proj.clear();
                                for (u_row, &f_r) in u_j_mat.iter().zip(factors_w) {
                                    proj.push(Wide::from_f64(u_row[k]) * f_r);
                                }
                                let z_tilde = wide_sum(&mut proj);
                                *z_loc = (z_tilde - t_j.eigen_means[k]) / t_j.eigen_std_devs[k];
                            }
                        } else {
                            for k in 0..d {
                                z_local[k] =
                                    (factors_w[k] - t_j.eigen_means[k]) / t_j.eigen_std_devs[k];
                            }
                        }
                        -t_j.log_ratio_local(&z_local, eps_local)
                    }
                }
            };
            if !u_j.hi.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure);
            }
            us[j] = u_j;
            if j == 0 || (u_j - u_max).hi > 0. {
                u_max = u_j;
            }
        }
        f(&us, u_max)
    }

    /// Transform independent standard normals `(z, eps)` through component `index`
    /// and return its balance-heuristic mixture log likelihood ratio `log(dP / dQ_mix)`.
    pub fn try_component_draw(
        &self,
        index: usize,
        z: &[f64],
        eps: f64,
    ) -> Result<MultiFactorRepricingDraw, QuadraticTiltError> {
        if index >= self.components.len()
            || z.len() != self.dimension
            || !z.iter().all(|v| v.is_finite())
            || !eps.is_finite()
        {
            return Err(QuadraticTiltError::InvalidDraw);
        }
        let z_w: Vec<Wide> = z.iter().copied().map(Wide::from_f64).collect();
        let eps_w = Wide::from_f64(eps);
        let (factors_w, noise_w) = self.component_coordinates(index, &z_w, eps_w);
        let factors: Vec<f64> = factors_w.iter().copied().map(Wide::to_f64).collect();
        let noise = noise_w.to_f64();
        let log_ratio_w =
            self.with_log_densities(index, &z_w, eps_w, &factors_w, |us, u_max| {
                mixture_log_likelihood_ratio(&self.components, self.total, us, u_max)
            })?;
        let log_likelihood_ratio = log_ratio_w.to_f64();
        if !factors.iter().all(|v| v.is_finite())
            || !noise.is_finite()
            || !log_likelihood_ratio.is_finite()
        {
            return Err(QuadraticTiltError::NumericalFailure);
        }
        Ok(MultiFactorRepricingDraw {
            factors,
            noise,
            log_likelihood_ratio,
        })
    }

    /// Shared-shock deterministic-mixture observation
    /// `sum_i (m_i / D(Z_i, eps_i)) * payoff(factors_i, noise_i)` evaluated in
    /// component order `0..self.len()`, short-circuiting zero payoffs.
    pub fn try_evaluate<E: From<QuadraticTiltError>>(
        &self,
        z: &[f64],
        eps: f64,
        mut payoff: impl FnMut(&[f64], f64) -> Result<f64, E>,
    ) -> Result<f64, E> {
        if z.len() != self.dimension || !z.iter().all(|v| v.is_finite()) || !eps.is_finite() {
            return Err(QuadraticTiltError::InvalidDraw.into());
        }
        let z_w: Vec<Wide> = z.iter().copied().map(Wide::from_f64).collect();
        let eps_w = Wide::from_f64(eps);
        let mut sum = Wide::ZERO;
        for (index, (mass, _)) in self.components.iter().enumerate() {
            let (factors_w, noise_w) = self.component_coordinates(index, &z_w, eps_w);
            let factors: Vec<f64> = factors_w.iter().copied().map(Wide::to_f64).collect();
            let noise = noise_w.to_f64();
            if !factors.iter().all(|v| v.is_finite()) || !noise.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let y = payoff(&factors, noise)?;
            if !y.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            if y == 0. {
                continue;
            }
            let (u_max, shifted) =
                self.with_log_densities(index, &z_w, eps_w, &factors_w, |us, u_max| {
                    Ok((
                        u_max,
                        shifted_mixture_denominator(&self.components, us, u_max)?,
                    ))
                })?;
            let term = (*mass / shifted) * scaled_exp(-u_max) * Wide::from_f64(y);
            if !term.hi.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            sum = sum + term;
        }
        let out = sum.to_f64();
        if !out.is_finite() {
            return Err(QuadraticTiltError::NumericalFailure.into());
        }
        Ok(out)
    }

    /// Estimate importance-weighted VaR and Expected Shortfall from independent
    /// component draws `(index, z, eps)` using Rockafellar–Uryasev empirical tail
    /// optimization, Sun–Hong (2010) replicate ES SE, and Glasserman (§9.2.4) VaR CI.
    pub fn try_estimate_component_var_es<E: From<QuadraticTiltError>>(
        &self,
        confidence_alpha: f64,
        ci_z_score: f64,
        draws: &[(usize, &[f64], f64)],
        mut loss_fn: impl FnMut(&[f64], f64) -> Result<f64, E>,
    ) -> Result<ImportanceTailRiskEstimate, E> {
        validate_var_es_params(confidence_alpha, ci_z_score, draws.len())?;
        let mut atoms = loss_buffer(draws.len(), 1)?;
        for (rep, &(index, z, eps)) in draws.iter().enumerate() {
            if index >= self.components.len()
                || z.len() != self.dimension
                || !z.iter().all(|v| v.is_finite())
                || !eps.is_finite()
            {
                return Err(QuadraticTiltError::InvalidDraw.into());
            }
            let z_w: Vec<Wide> = z.iter().copied().map(Wide::from_f64).collect();
            let eps_w = Wide::from_f64(eps);
            let (factors_w, noise_w) = self.component_coordinates(index, &z_w, eps_w);
            let factors: Vec<f64> = factors_w.iter().copied().map(Wide::to_f64).collect();
            let noise = noise_w.to_f64();
            if !factors.iter().all(|v| v.is_finite()) || !noise.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let loss = loss_fn(&factors, noise)?;
            if !loss.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let w = self.with_log_densities(index, &z_w, eps_w, &factors_w, |us, u_max| {
                mixture_atom_weight(self.total, &self.components, us, u_max)
            })?;
            atoms.push((rep, if loss == 0. { 0. } else { loss }, w));
        }
        compute_importance_var_es(confidence_alpha, ci_z_score, draws.len(), atoms).map_err(E::from)
    }

    /// Estimate importance-weighted VaR and Expected Shortfall from independent
    /// shared-shock replicates `(z, eps)`, evaluating every mixture component in
    /// order `0..self.len()` without zero-loss short-circuiting.
    pub fn try_estimate_shared_var_es<E: From<QuadraticTiltError>>(
        &self,
        confidence_alpha: f64,
        ci_z_score: f64,
        shocks: &[(&[f64], f64)],
        mut loss_fn: impl FnMut(&[f64], f64) -> Result<f64, E>,
    ) -> Result<ImportanceTailRiskEstimate, E> {
        validate_var_es_params(confidence_alpha, ci_z_score, shocks.len())?;
        let mut atoms = loss_buffer(shocks.len(), self.components.len())?;
        for (rep, &(z, eps)) in shocks.iter().enumerate() {
            if z.len() != self.dimension || !z.iter().all(|v| v.is_finite()) || !eps.is_finite() {
                return Err(QuadraticTiltError::InvalidDraw.into());
            }
            let z_w: Vec<Wide> = z.iter().copied().map(Wide::from_f64).collect();
            let eps_w = Wide::from_f64(eps);
            for (index, (mass, _)) in self.components.iter().enumerate() {
                let (factors_w, noise_w) = self.component_coordinates(index, &z_w, eps_w);
                let factors: Vec<f64> = factors_w.iter().copied().map(Wide::to_f64).collect();
                let noise = noise_w.to_f64();
                if !factors.iter().all(|v| v.is_finite()) || !noise.is_finite() {
                    return Err(QuadraticTiltError::NumericalFailure.into());
                }
                let loss = loss_fn(&factors, noise)?;
                if !loss.is_finite() {
                    return Err(QuadraticTiltError::NumericalFailure.into());
                }
                let w = self.with_log_densities(index, &z_w, eps_w, &factors_w, |us, u_max| {
                    mixture_atom_weight(*mass, &self.components, us, u_max)
                })?;
                atoms.push((rep, if loss == 0. { 0. } else { loss }, w));
            }
        }
        compute_importance_var_es(confidence_alpha, ci_z_score, shocks.len(), atoms)
            .map_err(E::from)
    }

    /// Minimize the globally convex random-component MIS second moment
    /// `M_2(m) = E_P[y(X)^2 / sum_j m_j r_j(X)]` on `{m_j >= min_component_mass, sum_j m_j = 1}`
    /// from multi-factor pilot draws `(candidate_index, z, eps)` using active-set projected
    /// Newton + Armijo search. Requires at least one original-law (`None`) defensive candidate.
    pub fn try_optimize_component_masses<E: From<QuadraticTiltError>>(
        dimension: usize,
        candidates: &[Option<MultiFactorQuadraticTilt>],
        min_component_mass: f64,
        pilot_draws: &[(usize, &[f64], f64)],
        mut payoff: impl FnMut(&[f64], f64) -> Result<f64, E>,
    ) -> Result<(Self, Vec<f64>), E> {
        let k = candidates.len();
        if dimension == 0
            || !valid_pilot_floor(k, min_component_mass)
            || !candidates.iter().any(Option::is_none)
        {
            return Err(QuadraticTiltError::InvalidLoss.into());
        }
        let uniform_specs: Vec<(f64, Option<MultiFactorQuadraticTilt>)> =
            candidates.iter().map(|c| (1.0, c.clone())).collect();
        let base_mix = Self::from_components(dimension, &uniform_specs).map_err(E::from)?;

        let pi_w = pilot_probabilities(k, pilot_draws, |z| {
            z.len() == dimension && z.iter().all(|v| v.is_finite())
        })?;
        let mut active_samples = Vec::new();
        for &(index, z, eps) in pilot_draws {
            let z_w: Vec<Wide> = z.iter().copied().map(Wide::from_f64).collect();
            let eps_w = Wide::from_f64(eps);
            let (factors_w, noise_w) = base_mix.component_coordinates(index, &z_w, eps_w);
            let factors: Vec<f64> = factors_w.iter().copied().map(Wide::to_f64).collect();
            let noise = noise_w.to_f64();
            if !factors.iter().all(|v| v.is_finite()) || !noise.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            let y = payoff(&factors, noise)?;
            if !y.is_finite() {
                return Err(QuadraticTiltError::NumericalFailure.into());
            }
            if y == 0.0 {
                continue;
            }
            let sample = base_mix
                .with_log_densities(index, &z_w, eps_w, &factors_w, |us, u_max| {
                    pilot_second_moment_sample(y, &pi_w, us, u_max)
                })
                .map_err(E::from)?;
            if !sample.0.is_zero() {
                active_samples.push(sample);
            }
        }

        let masses = optimize_pilot_mixture_masses(k, min_component_mass, &active_samples)
            .map_err(E::from)?;
        let opt_specs: Vec<(f64, Option<MultiFactorQuadraticTilt>)> = masses
            .iter()
            .copied()
            .zip(candidates.iter().cloned())
            .collect();
        let opt_mix = Self::from_components(dimension, &opt_specs).map_err(E::from)?;
        Ok((opt_mix, masses))
    }
}

/// Analytical outputs for the Glasserman-Heidelberger-Shahabuddin importance-sampling VaR engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassermanImportanceSamplingVaRAnalytics<T: Real> {
    /// Optimal exponential-twisting saddlepoint parameter $\theta^* > 0$ solving $\psi'(\theta^*) = x$.
    pub optimal_exponential_twisting_theta: T,
    /// Lugannani-Rice / saddlepoint tail exceedance probability $P(L > x)$.
    pub saddlepoint_tail_exceedance_probability: T,
    /// Lugannani–Rice estimate of probability standard error over N independent draws.
    pub importance_sampling_standard_error: T,
    /// Lugannani–Rice quantile at α, in loss units.
    pub saddlepoint_adjusted_quadratic_var: T,
}

// Write h = θ/(1−2bθ), t = bh and v = 1+2t. Both the tilted
// mean and variance are regular functions of h, even close to the pole.
fn tilted_mean<T: Real>([a, b, s]: [T; 3], h: T) -> T {
    let t = b * h;
    b + h * (a * a * (t + 1.) + b * b * 2. + s * s / (t * 2. + 1.))
}

// For j=1,2 return (I_j, exp(I_j) * LR_j) at the saddlepoint jθ
// under the law tilted by (1−j)θ. At j=1 the original law is recovered.
fn tilted_tail<T: Real>([a, b, s]: [T; 3], h: T, j: f64) -> (T, T) {
    let v = b * h * 2. + 1.;
    let t = b * h * j;
    // F(t) = (t−log1p(2t)/2)/t², G(t)=(F(t)−1)/t. Expand
    // G at zero to avoid subtracting the singular LR correction terms.
    let (f, g) = if t.val() < 0.0625 {
        let g = (3..=23)
            .rev()
            .fold(T::zero(), |p, k| -t * 2. * p - 4. / f64::from(k));
        (t * g + 1., g)
    } else {
        let f = (t - (t * 2.).ln_1p() * 0.5) / t / t;
        (f, (f - 1.) / t)
    };
    let k = if j == 1. { T::one() } else { v / (t * 2. + 1.) };
    let noise = s / v;
    let u = (a * a * v + b * b * 2. + noise * noise).sqrt();
    let w = (a * a * k + b * b * f * 2. + noise * noise).sqrt();
    let correction = (b * b * g - a * a * k) * b * 2. / (u * w * (w + u));
    let z = h * w * j;
    (
        z * z * 0.5,
        (normal_mills_ratio_ad(z) + correction) / std::f64::consts::TAU.sqrt(),
    )
}

// Local variables are a, b, σ and h in common binary cash units.
// Replace the fourth coordinate by x−c or α through the implicit equation.
type LossJet = Dual2<4>;
fn implicit_h(
    h: f64,
    mut equation: LossJet,
    target_slope: f64,
) -> Result<LossJet, QuadraticTiltError> {
    let mut slope = LossJet::from_value(equation.d1[3]);
    slope.d1[..3].copy_from_slice(&equation.d2[3][..3]);
    let curvature = equation.d2[3][3];
    // The checked wide solver supplies the converged primal.
    equation.val = 0.;
    equation.d1[3] = -target_slope;
    equation.d2[3] = [0.; 4];
    for row in &mut equation.d2 {
        row[3] = 0.;
    }
    try_ift_lift_1d(h, |_| equation, slope, curvature)
        .map_err(|_| QuadraticTiltError::NumericalFailure)
}

fn lift_loss<T: Real, const N: usize>(
    inputs: [T; N],
    units: [Wide; N],
    output_unit: Wide,
    value: f64,
    jet: LossJet,
) -> T {
    T::lift_jet2_fn(
        &inputs,
        value,
        |i| units[i] * output_unit * jet.d1[i.min(3)],
        |i, j| units[i] * units[j] * output_unit * jet.d2[i.min(3)][j.min(3)],
    )
}

// When the tail has vanished, even h² can overflow. Set r=h/h*, v=1+2bh*,
// k=I*+1 and differentiate the tilted mean in units k/θ*. The variables
// are (a h*/sqrt(k), b θ*, σ θ*/sqrt(k), r), all O(1) at the solution.
fn deep_tail_theta<T: Real>(
    inputs: [T; 5],
    tilt: GaussianQuadraticTilt,
) -> Result<T, QuadraticTiltError> {
    if !inputs.iter().any(Real::has_nonzero_derivative_lanes) {
        return Ok(T::from_f64(tilt.theta()));
    }
    let one = Wide::from_f64(1.);
    let k = one + tilt.rate_i;
    let v = tilt.factor_std_dev * tilt.factor_std_dev;
    let inv_v = (one / v).to_f64();
    let inv_k = (one / k).to_f64();
    let sigma_unit = tilt.theta / scaled_sqrt(k);
    let loss_unit = tilt.theta / k;
    let units = [
        sigma_unit * v,
        tilt.theta,
        sigma_unit,
        loss_unit,
        -loss_unit,
    ];
    let [a, b, s] =
        std::array::from_fn(|i| LossJet::variable((units[i] * inputs[i].val()).to_f64(), i));
    let r = LossJet::variable(1., 3);
    let mean = b * inv_k
        + r * (a * a * (b * r + inv_v)
            + b * b * 2. * (v / k).to_f64()
            + s * s / (b * r * 2. + inv_v));
    let r = implicit_h(1., mean, 1.)?;
    // Retain ∂θ/∂r even when 2bθ* rounds to one.
    let relative = ((r - 1.) * inv_v - (b - b.val) * r * 2.) / (b * r * 2. + inv_v);
    Ok(lift_loss(inputs, units, tilt.theta, tilt.theta(), relative))
}

/// Use the checked scalar tilt and Lugannani–Rice quantile solves for
/// L = c + a Z + b Z² + σ ε with independent standard normals. Only
/// the estimated probability standard error depends on the draw count.
/// Invalid or unrepresentable fields return NaN independently.
pub fn evaluate_glasserman_heidelberger_shahabuddin_importance_sampling_credit_var<T: Real>(
    spec: &GlassermanImportanceSamplingVaRSpec<T>,
) -> GlassermanImportanceSamplingVaRAnalytics<T> {
    let a = spec.portfolio_linear_delta_exposure_a;
    let b = spec.portfolio_quadratic_gamma_exposure_b;
    let s = spec.idiosyncratic_noise_volatility_sigma_e;
    let c = spec.constant_loss_drift_c0;
    let x = spec.tail_loss_threshold_x;
    let alpha = spec.confidence_level_alpha;
    let n = spec.effective_sample_paths_n;
    let primal = GlassermanImportanceSamplingVaRSpec {
        portfolio_linear_delta_exposure_a: a.val(),
        portfolio_quadratic_gamma_exposure_b: b.val(),
        idiosyncratic_noise_volatility_sigma_e: s.val(),
        tail_loss_threshold_x: x.val(),
        constant_loss_drift_c0: c.val(),
        confidence_level_alpha: alpha.val(),
        effective_sample_paths_n: n.val(),
    };
    let nan = T::from_f64(f64::NAN);
    let one = Wide::from_f64(1.);
    let scale = loss_unit(a.val(), b.val(), s.val());
    let inv = one / scale;
    let params = std::array::from_fn(|i| LossJet::variable([a, b, s][i].val() / scale, i));
    let h_at = |tilt: GaussianQuadraticTilt| {
        (tilt.theta * tilt.factor_std_dev * tilt.factor_std_dev * scale).to_f64()
    };

    let threshold = || -> Result<_, QuadraticTiltError> {
        let tilt = primal.try_quadratic_tilt()?;
        let p = tilt.lugannani_rice_tail_probability()?;
        let valid_n = n.all_lanes_finite() && n.val() > 0.;
        // At I ≥ 2048 even dividing by sqrt(the smallest positive N)
        // cannot restore a nonzero exceedance standard error.
        if tilt.rate_i.exp2 >= 12 {
            let theta = deep_tail_theta([a, b, s, x, c], tilt)?;
            return Ok((theta, T::zero(), if valid_n { T::zero() } else { nan }));
        }
        let h0 = h_at(tilt);
        let h = implicit_h(h0, tilted_mean(params, LossJet::variable(h0, 3)), 1.)?;
        let lift = |unit, value, jet| {
            lift_loss(
                [a, b, s, x, c],
                [inv, inv, inv, inv, -inv],
                unit,
                value,
                jet,
            )
        };
        let theta = lift(inv, tilt.theta(), h / (params[1] * h * 2. + 1.));
        let (rate, r1) = tilted_tail(params, h, 1.);
        let weight = (-rate).exp();
        let prob = lift(one, p, weight * r1);
        // E_Qθ[(1_{L>x} dP/dQθ)²] = exp(ψ(θ)+ψ(−θ)) Q_{−θ}(L>x).
        // Factoring out exp(−2I₁) keeps the variance representable in deep tails.
        let se = if valid_n {
            let (_, r2) = tilted_tail(params, h, 2.);
            let sd = weight * (r2 - r1 * r1).sqrt();
            lift(one, sd.val, sd) / n.sqrt()
        } else {
            nan
        };
        Ok((theta, prob, se))
    };
    let quantile = || -> Result<T, QuadraticTiltError> {
        let q = primal.try_lugannani_rice_quantile(alpha.val())?;
        if ![a, b, s, alpha]
            .iter()
            .any(Real::has_nonzero_derivative_lanes)
        {
            return Ok(T::from_f64(q) + (c - c.val()));
        }
        let h0 = h_at(primal.tilt_at_threshold(q)?);
        let (rate, r) = tilted_tail(params, LossJet::variable(h0, 3), 1.);
        let h = implicit_h(h0, (-rate).exp() * r, -1.)?;
        let excess = tilted_mean(params, h);
        Ok(lift_loss(
            [a, b, s, alpha],
            [inv, inv, inv, one],
            Wide::from_f64(scale),
            q,
            excess,
        ) + (c - c.val()))
    };
    let (theta, prob, se) = threshold().unwrap_or((nan, nan, nan));
    GlassermanImportanceSamplingVaRAnalytics {
        optimal_exponential_twisting_theta: theta,
        saddlepoint_tail_exceedance_probability: prob,
        importance_sampling_standard_error: se,
        saddlepoint_adjusted_quadratic_var: quantile().unwrap_or(nan),
    }
}
