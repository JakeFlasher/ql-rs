//! Saddlepoint portfolio credit loss model under Gaussian and Student-t factor copulas.
//!
//! Implements the conditional-independent cumulant generating function
//! `K(s | Z) = \sum_i \ln(1 - p_i(Z) + p_i(Z) e^{s w_i})`, safeguarded Newton
//! saddlepoint inversion `K'(\hat{s}) = x` with implicit-function AD lifting,
//! Lugannani–Rice (1980) tail probabilities with exact removable-singularity
//! series through `x = E[L | Z]`, and expected tranche loss (`ETL`) conserving
//! exact pool expected loss across `[0, 1]`.

use crate::bespoke_copula::{ConditionalScenario, build_non_mo_scenarios};
use crate::{CreditError, FactorCopulaFamily, InhomogeneousIssuerSpec};
use ql_ad::{Real, try_ift_lift_1d};
use ql_math::brent_solve;

/// 8-point Gauss–Legendre nodes and weights on `[-1, 1]` (exact to degree 15).
const GL8_X: [f64; 8] = [
    -0.960_289_856_497_536_3,
    -0.796_666_477_413_626_7,
    -0.525_532_409_916_329,
    -0.183_434_642_495_649_8,
    0.183_434_642_495_649_8,
    0.525_532_409_916_329,
    0.796_666_477_413_626_7,
    0.960_289_856_497_536_3,
];

const GL8_W: [f64; 8] = [
    0.101_228_536_290_376_26,
    0.222_381_034_453_374_48,
    0.313_706_645_877_887_27,
    0.362_683_783_378_362,
    0.362_683_783_378_362,
    0.313_706_645_877_887_27,
    0.222_381_034_453_374_48,
    0.101_228_536_290_376_26,
];

/// Single-horizon constituent specification for [`SaddlePointLossModel`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaddlePointIssuer<T: Real = f64> {
    pub notional_weight: T,
    pub recovery_rate: T,
    pub default_prob: T,
}

/// Factor-copula specification for [`SaddlePointLossModel`].
#[derive(Clone, Debug, PartialEq)]
pub enum SaddlePointCopula<T: Real = f64> {
    /// Independent defaults (`Z` trivial; single scenario).
    Independent,
    /// One-factor Gaussian copula `X_i = \beta_i M + \sqrt{1 - \beta_i^2} Z_i`
    /// (`loadings` of length 1 broadcasts across all issuers).
    Gaussian { loadings: Vec<T> },
    /// Multivariate Student-t factor copula with common `\chi^2_{df_market}` frailty (`df_market > 2`).
    StudentT { loadings: Vec<T>, df_market: f64 },
}

impl<T: Real> SaddlePointCopula<T> {
    pub fn from_factor_family(copula: &FactorCopulaFamily<T>) -> Result<Self, CreditError> {
        match copula {
            FactorCopulaFamily::Gaussian { loadings } => Ok(Self::Gaussian {
                loadings: loadings.clone(),
            }),
            FactorCopulaFamily::StudentT {
                loadings,
                df_market,
            } => Ok(Self::StudentT {
                loadings: loadings.clone(),
                df_market: *df_market,
            }),
            _ => Err(CreditError::InvalidInput),
        }
    }
}

/// Cumulant generating function `K(s)` and its first four derivatives `(K, K', K'', K''', K'''')`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CumulantJet<T: Real = f64> {
    pub k0: T,
    pub k1: T,
    pub k2: T,
    pub k3: T,
    pub k4: T,
}

#[derive(Clone, Debug)]
struct WeightedGroup<T: Real> {
    mult: f64,
    prob: T,
    weight: T,
}

#[derive(Clone, Debug)]
struct PreparedPool<T: Real> {
    groups: Vec<WeightedGroup<T>>,
    w_min_det: T,
    w_max_att: T,
    min_step: f64,
    log_p_survive: T,
    log_p_default: T,
    any_random: bool,
    c0: [T; 6],
}

fn prepare_pool<T: Real>(
    cond_probs: &[T],
    lgd_weights: &[T],
) -> Result<PreparedPool<T>, CreditError> {
    if cond_probs.len() != lgd_weights.len() {
        return Err(CreditError::InvalidInput);
    }
    let mut groups: Vec<WeightedGroup<T>> = Vec::new();
    let mut w_min_det = T::zero();
    let mut w_max_att = T::zero();
    let mut min_step = f64::INFINITY;
    let mut log_p_survive = T::zero();
    let mut log_p_default = T::zero();
    let mut any_random = false;
    let mut c0 = [T::zero(); 6];

    for (&p, &w) in cond_probs.iter().zip(lgd_weights) {
        if !p.all_lanes_finite()
            || !w.all_lanes_finite()
            || p.val() < 0.0
            || p.val() > 1.0
            || w.val() < 0.0
        {
            return Err(CreditError::InvalidInput);
        }
        let pv = p.val();
        let wv = w.val();
        if wv == 0.0 || pv == 0.0 {
            continue;
        }
        w_max_att += w;
        if pv >= 1.0 {
            w_min_det += w;
            c0[0] += w;
            continue;
        }
        any_random = true;
        min_step = min_step.min(wv);
        log_p_survive += (-p).ln_1p();
        log_p_default += p.ln();

        let v = p * (T::one() - p);
        let d = T::one() - p * 2.0;
        let w2 = w * w;
        let w3 = w2 * w;
        let w4 = w2 * w2;
        let w5 = w4 * w;
        let w6 = w3 * w3;
        c0[0] += w * p;
        c0[1] += w2 * v;
        c0[2] += w3 * v * d;
        c0[3] += w4 * v * (T::one() - v * 6.0);
        c0[4] += w5 * v * d * (T::one() - v * 12.0);
        c0[5] += w6 * v * (T::one() - v * 30.0 + v * v * 120.0);

        if let Some(last) = groups.last_mut()
            && !last.prob.has_nonzero_derivative_lanes()
            && !last.weight.has_nonzero_derivative_lanes()
            && !p.has_nonzero_derivative_lanes()
            && !w.has_nonzero_derivative_lanes()
            && last.prob == p
            && last.weight == w
        {
            last.mult += 1.0;
        } else {
            groups.push(WeightedGroup {
                mult: 1.0,
                prob: p,
                weight: w,
            });
        }
    }

    Ok(PreparedPool {
        groups,
        w_min_det,
        w_max_att,
        min_step,
        log_p_survive,
        log_p_default,
        any_random,
        c0,
    })
}

fn cgf_jet_iter<T: Real>(
    w_min_det: T,
    groups: impl Iterator<Item = (T, T, f64)>,
    s: T,
) -> CumulantJet<T> {
    let mut k0 = s * w_min_det;
    let mut k1 = w_min_det;
    let mut k2 = T::zero();
    let mut k3 = T::zero();
    let mut k4 = T::zero();
    for (p, w, m) in groups {
        let u = s * w;
        let q = if u.val() <= 1.0 {
            let em1 = u.exp_m1();
            k0 += (p * em1).ln_1p() * m;
            let pe = p * (em1 + T::one());
            pe / (T::one() - p + pe)
        } else {
            let em = (-u).exp();
            let denom = p + (T::one() - p) * em;
            k0 += (u + denom.ln()) * m;
            p / denom
        };
        let v = q * (T::one() - q);
        let w2 = w * w;
        let w3 = w2 * w;
        let w4 = w2 * w2;
        k1 += w * q * m;
        k2 += w2 * v * m;
        k3 += w3 * v * (T::one() - q * 2.0) * m;
        k4 += w4 * v * (T::one() - v * 6.0) * m;
    }
    CumulantJet { k0, k1, k2, k3, k4 }
}

fn cgf_jet_prepared<T: Real>(pool: &PreparedPool<T>, s: T) -> CumulantJet<T> {
    cgf_jet_iter(
        pool.w_min_det,
        pool.groups.iter().map(|g| (g.prob, g.weight, g.mult)),
        s,
    )
}

fn cgf_f64_grouped(pool: &PreparedPool<impl Real>, s: f64) -> CumulantJet<f64> {
    cgf_jet_iter(
        pool.w_min_det.val(),
        pool.groups
            .iter()
            .map(|g| (g.prob.val(), g.weight.val(), g.mult)),
        s,
    )
}

/// Evaluate `K(s | Z) = \sum_i \ln(1 - p_i + p_i e^{s w_i})` and its first four
/// derivatives in log-sum-exp stabilized form without `exp(+s w_i)` overflow.
pub fn conditional_cgf_jet<T: Real>(cond_probs: &[T], lgd_weights: &[T], s: T) -> CumulantJet<T> {
    let Ok(pool) = prepare_pool(cond_probs, lgd_weights) else {
        let nan = T::from_f64(f64::NAN);
        return CumulantJet {
            k0: nan,
            k1: nan,
            k2: nan,
            k3: nan,
            k4: nan,
        };
    };
    cgf_jet_prepared(&pool, s)
}

fn find_saddlepoint_prepared<T: Real>(
    pool: &PreparedPool<T>,
    target_loss: T,
    need_ad: bool,
) -> Result<T, CreditError> {
    let x0 = target_loss.val();
    let w_min = pool.w_min_det.val();
    let w_max = pool.w_max_att.val();
    if !(x0 > w_min && x0 < w_max) || !pool.any_random {
        return Err(CreditError::InvalidInput);
    }
    let mu0 = pool.c0[0].val();
    let k2_0 = pool.c0[1].val();
    if k2_0 <= 0.0 {
        return Err(CreditError::InvalidInput);
    }

    let s_star = if (x0 - mu0).abs() <= 4.0 * f64::EPSILON * (1.0 + mu0) {
        0.0
    } else {
        let dir = (x0 - mu0).signum();
        let guess0 = (x0 - mu0) / k2_0;
        let mut step = guess0
            .abs()
            .clamp(1e-4 / pool.min_step, 4.0 / pool.min_step);
        let (mut lo, mut hi) = if dir > 0.0 {
            let mut a = 0.0;
            let mut b = step;
            for _ in 0..64 {
                if cgf_f64_grouped(pool, b).k1 >= x0 {
                    break;
                }
                a = b;
                step *= 2.0;
                b += step;
            }
            (a, b)
        } else {
            let mut b = 0.0;
            let mut a = -step;
            for _ in 0..64 {
                if cgf_f64_grouped(pool, a).k1 <= x0 {
                    break;
                }
                b = a;
                step *= 2.0;
                a -= step;
            }
            (a, b)
        };
        let mut s = guess0.clamp(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo));
        for _ in 0..64 {
            let jet = cgf_f64_grouped(pool, s);
            let f = jet.k1 - x0;
            if f.abs() <= 1e-14 * (1.0 + x0) || (hi - lo) <= 4.0 * f64::EPSILON * (1.0 + s.abs()) {
                break;
            }
            if f < 0.0 {
                lo = s;
            } else {
                hi = s;
            }
            let cand = if jet.k2 > 0.0 {
                s - f / jet.k2
            } else {
                f64::NAN
            };
            s = if cand > lo && cand < hi {
                cand
            } else {
                0.5 * (lo + hi)
            };
        }
        s
    };

    if !need_ad && !target_loss.has_nonzero_derivative_lanes() {
        return Ok(T::from_f64(s_star));
    }
    let k3_star = cgf_f64_grouped(pool, s_star).k3;
    let jet_at_star = cgf_jet_prepared(pool, T::from_f64(s_star));
    try_ift_lift_1d(
        s_star,
        |s_t| cgf_jet_prepared(pool, s_t).k1 - target_loss,
        jet_at_star.k2,
        k3_star,
    )
    .map_err(|_| CreditError::Solver("singular saddlepoint IFT".into()))
}

/// Solve `K'(\hat{s} | Z) = target_loss` via safeguarded Newton–Raphson and lift
/// `\hat{s}` to `T: Real` (`Dual` / `Dual2`) via the implicit function theorem.
pub fn find_saddlepoint<T: Real>(
    cond_probs: &[T],
    lgd_weights: &[T],
    target_loss: T,
) -> Result<T, CreditError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !target_loss.all_lanes_finite() {
            return Err(CreditError::InvalidInput);
        }
        let pool = prepare_pool(cond_probs, lgd_weights)?;
        let need_ad = T::needs_second_order()
            || cond_probs.iter().any(|x| x.has_nonzero_derivative_lanes())
            || lgd_weights.iter().any(|x| x.has_nonzero_derivative_lanes());
        find_saddlepoint_prepared(&pool, target_loss, need_ad)
    })
}

fn tail_prepared<T: Real>(
    pool: &PreparedPool<T>,
    loss: T,
    need_ad: bool,
) -> Result<T, CreditError> {
    let x0 = loss.val();
    let w_min = pool.w_min_det.val();
    let w_max = pool.w_max_att.val();
    if x0 < w_min {
        return Ok(T::one());
    }
    if x0 >= w_max || !pool.any_random {
        return Ok(T::zero());
    }
    if x0 <= w_min + 0.5 * pool.min_step {
        return Ok(-pool.log_p_survive.exp_m1());
    }
    if x0 >= w_max - 0.5 * pool.min_step {
        return Ok(pool.log_p_default.exp());
    }

    let s_hat = find_saddlepoint_prepared(pool, loss, need_ad)?;
    let c0 = &pool.c0;
    let sigma = c0[1].sqrt();
    let t = s_hat * sigma;

    if t.val().abs() < 1e-3 {
        let s2 = c0[1];
        let s3 = s2 * sigma;
        let s4 = s2 * s2;
        let s5 = s4 * sigma;
        let s6 = s3 * s3;
        let g3 = c0[2] / s3;
        let g4 = c0[3] / s4;
        let g5 = c0[4] / s5;
        let g6 = c0[5] / s6;
        let t2 = t * t;
        let t3 = t2 * t;
        let t4 = t2 * t2;
        let g_sq = T::one()
            + g3 * t * (2.0 / 3.0)
            + g4 * t2 * 0.25
            + g5 * t3 * (1.0 / 15.0)
            + g6 * t4 * (1.0 / 72.0);
        let h_sq =
            T::one() + g3 * t + g4 * t2 * 0.5 + g5 * t3 * (1.0 / 6.0) + g6 * t4 * (1.0 / 24.0);
        let diff_over_t = -(g3 / 3.0 + g4 * t * 0.25 + g5 * t2 * 0.1 + g6 * t3 * (1.0 / 36.0));
        let g = g_sq.sqrt();
        let h = h_sq.sqrt();
        let w_hat = t * g;
        let correction = diff_over_t / (g * h * (g + h));
        Ok((-w_hat).norm_cdf() + w_hat.norm_pdf() * correction)
    } else {
        let jet = cgf_jet_prepared(pool, s_hat);
        let two_psi = (s_hat * loss - jet.k0) * 2.0;
        if two_psi.val() <= 0.0 || jet.k2.val() <= 0.0 {
            return Err(CreditError::Solver(
                "nonpositive saddlepoint deviance".into(),
            ));
        }
        let sign = if s_hat.val() >= 0.0 { 1.0 } else { -1.0 };
        let w_hat = two_psi.sqrt() * sign;
        let u_hat = s_hat * jet.k2.sqrt();
        Ok((-w_hat).norm_cdf() + w_hat.norm_pdf() * (T::one() / u_hat - T::one() / w_hat))
    }
}

/// Conditional Lugannani–Rice tail probability `P(L > loss | Z)` with smooth
/// removable-singularity series around `loss = E[L | Z]` and exact boundary atoms.
pub fn conditional_lugannani_rice_tail<T: Real>(
    cond_probs: &[T],
    lgd_weights: &[T],
    loss: T,
) -> Result<T, CreditError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !loss.all_lanes_finite() {
            return Err(CreditError::InvalidInput);
        }
        let pool = prepare_pool(cond_probs, lgd_weights)?;
        let need_ad = T::needs_second_order()
            || cond_probs.iter().any(|x| x.has_nonzero_derivative_lanes())
            || lgd_weights.iter().any(|x| x.has_nonzero_derivative_lanes());
        tail_prepared(&pool, loss, need_ad)
    })
}

fn integrate_gl8<T: Real>(
    a: T,
    b: T,
    mut f: impl FnMut(T) -> Result<T, CreditError>,
) -> Result<T, CreditError> {
    if (b - a).val() <= 0.0 {
        return Ok(T::zero());
    }
    let half = (b - a) * 0.5;
    let mid = (a + b) * 0.5;
    let mut sum = T::zero();
    for (&x, &w) in GL8_X.iter().zip(&GL8_W) {
        let node = mid + half * x;
        sum += f(node)? * w;
    }
    Ok(sum * half)
}

fn integrate_tail_on<T: Real>(
    pool: &PreparedPool<T>,
    lo: T,
    hi: T,
    need_ad: bool,
) -> Result<T, CreditError> {
    let a0 = lo.val();
    let b0 = hi.val();
    if b0 <= a0 {
        return Ok(T::zero());
    }
    let mu0 = pool.c0[0].val();
    let sd0 = pool.c0[1].val().sqrt().max(pool.min_step);
    // Collect constant primal interior split landmarks in `(a0, b0)` so steep regions near `mu0`
    // are resolved accurately without introducing parameter-dependent kinks.
    let mut knots = Vec::with_capacity(8);
    for cand in [
        mu0 - 5.0 * sd0,
        mu0 - 2.0 * sd0,
        mu0,
        mu0 + 2.0 * sd0,
        mu0 + 5.0 * sd0,
        mu0 + 12.0 * sd0,
        mu0 + 25.0 * sd0,
    ] {
        if cand > a0 + 1e-12 && cand < b0 - 1e-12 {
            knots.push(cand);
        }
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|x, y| (*x - *y).abs() <= 1e-10);

    let mut total = T::zero();
    let mut cur = lo;
    for &k in &knots {
        if cur.val() > mu0 && tail_prepared(pool, cur, false)?.val() <= 1e-15 {
            return Ok(total);
        }
        let next = T::from_f64(k);
        total += integrate_gl8(cur, next, |x| tail_prepared(pool, x, need_ad))?;
        cur = next;
    }
    if !(cur.val() > mu0 && tail_prepared(pool, cur, false)?.val() <= 1e-15) {
        total += integrate_gl8(cur, hi, |x| tail_prepared(pool, x, need_ad))?;
    }
    Ok(total)
}

fn stop_loss_prepared<T: Real>(
    pool: &PreparedPool<T>,
    strike: T,
    need_ad: bool,
) -> Result<T, CreditError> {
    let mu = pool.c0[0];
    let k0 = strike.val();
    if k0 <= pool.w_min_det.val() {
        return Ok(mu - strike);
    }
    if k0 >= pool.w_max_att.val() || !pool.any_random {
        return Ok(T::zero());
    }

    let lo_atom = pool.w_min_det.val() + 0.5 * pool.min_step;
    let hi_atom = pool.w_max_att.val() - 0.5 * pool.min_step;
    if hi_atom <= lo_atom {
        let p_jump = -pool.log_p_survive.exp_m1();
        return Ok((pool.w_max_att - strike) * p_jump);
    }

    let top_cap = pool.w_max_att - pool.min_step * 0.5;
    if k0 >= hi_atom {
        return Ok((pool.w_max_att - strike) * pool.log_p_default.exp());
    }
    if k0 >= lo_atom {
        let tail_int = integrate_tail_on(pool, strike, top_cap, need_ad)?;
        return Ok(tail_int + pool.log_p_default.exp() * (pool.min_step * 0.5));
    }

    // Linearly bridge `[w_min_det, w_min_det + 0.5 * min_step]` from exact `C(w_min_det) = mu - w_min_det`
    // to `C(lo_bound)` since no discrete support points lie strictly inside that first half-step.
    let lo_bound = pool.w_min_det + pool.min_step * 0.5;
    let c_lo = integrate_tail_on(pool, lo_bound, top_cap, need_ad)?
        + pool.log_p_default.exp() * (pool.min_step * 0.5);
    let c_start = mu - pool.w_min_det;
    let frac = (strike - pool.w_min_det) / (0.5 * pool.min_step);
    Ok(c_start + frac * (c_lo - c_start))
}

/// Conditional call expectation `C(K | Z) = E[\max(L - K, 0) | Z]`.
pub fn conditional_stop_loss<T: Real>(
    cond_probs: &[T],
    lgd_weights: &[T],
    strike: T,
) -> Result<T, CreditError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !strike.all_lanes_finite() {
            return Err(CreditError::InvalidInput);
        }
        let pool = prepare_pool(cond_probs, lgd_weights)?;
        let need_ad = T::needs_second_order()
            || cond_probs.iter().any(|x| x.has_nonzero_derivative_lanes())
            || lgd_weights.iter().any(|x| x.has_nonzero_derivative_lanes());
        stop_loss_prepared(&pool, strike, need_ad)
    })
}

fn tranche_loss_prepared<T: Real>(
    pool: &PreparedPool<T>,
    attachment: T,
    detachment: T,
    need_ad: bool,
) -> Result<T, CreditError> {
    if detachment.val() <= attachment.val() {
        return Ok(T::zero());
    }
    let c1 = stop_loss_prepared(pool, attachment, need_ad)?;
    let c2 = stop_loss_prepared(pool, detachment, need_ad)?;
    Ok(c1 - c2)
}

/// Saddlepoint portfolio credit loss model under conditional-independent factor copulas.
#[derive(Clone, Debug)]
pub struct SaddlePointLossModel<T: Real = f64> {
    total_notional: T,
    lgd_weights: Vec<T>,
    default_probs: Vec<T>,
    scenarios: Vec<(T, PreparedPool<T>)>,
    has_ad_inputs: bool,
}

impl<T: Real> SaddlePointLossModel<T> {
    /// Build a saddlepoint loss model normalizing `lgd_weights` to unit portfolio notional.
    pub fn try_new(
        issuers: &[SaddlePointIssuer<T>],
        copula: &SaddlePointCopula<T>,
    ) -> Result<Self, CreditError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if issuers.is_empty() {
                return Err(CreditError::InvalidInput);
            }
            let mut total_notional = T::zero();
            for iss in issuers {
                if !iss.notional_weight.all_lanes_finite()
                    || iss.notional_weight.val() <= 0.0
                    || !iss.recovery_rate.all_lanes_finite()
                    || !(0.0..1.0).contains(&iss.recovery_rate.val())
                    || !iss.default_prob.all_lanes_finite()
                    || !(0.0..1.0).contains(&iss.default_prob.val())
                {
                    return Err(CreditError::InvalidInput);
                }
                total_notional += iss.notional_weight;
            }
            if !total_notional.all_lanes_finite() || total_notional.val() <= 0.0 {
                return Err(CreditError::InvalidInput);
            }
            let mut lgd_weights = Vec::with_capacity(issuers.len());
            let mut default_probs = Vec::with_capacity(issuers.len());
            for iss in issuers {
                let w = (iss.notional_weight / total_notional) * (T::one() - iss.recovery_rate);
                lgd_weights.push(w);
                default_probs.push(iss.default_prob);
            }

            let raw_scenarios = match copula {
                SaddlePointCopula::Independent => vec![ConditionalScenario {
                    weight: T::one(),
                    cond_probs: default_probs.clone(),
                }],
                SaddlePointCopula::Gaussian { loadings } => build_non_mo_scenarios(
                    &default_probs,
                    &FactorCopulaFamily::Gaussian {
                        loadings: loadings.clone(),
                    },
                )
                .map_err(|_| CreditError::InvalidInput)?,
                SaddlePointCopula::StudentT {
                    loadings,
                    df_market,
                } => build_non_mo_scenarios(
                    &default_probs,
                    &FactorCopulaFamily::StudentT {
                        loadings: loadings.clone(),
                        df_market: *df_market,
                    },
                )
                .map_err(|_| CreditError::InvalidInput)?,
            };

            let mut has_ad_inputs = T::needs_second_order()
                || lgd_weights.iter().any(|w| w.has_nonzero_derivative_lanes());
            let mut scenarios = Vec::with_capacity(raw_scenarios.len());
            for sc in raw_scenarios {
                if sc.weight.val() < 1e-16 && !sc.weight.has_nonzero_derivative_lanes() {
                    continue;
                }
                if sc.weight.has_nonzero_derivative_lanes()
                    || sc
                        .cond_probs
                        .iter()
                        .any(|p| p.has_nonzero_derivative_lanes())
                {
                    has_ad_inputs = true;
                }
                let prepared = prepare_pool(&sc.cond_probs, &lgd_weights)?;
                scenarios.push((sc.weight, prepared));
            }

            Ok(Self {
                total_notional,
                lgd_weights,
                default_probs,
                scenarios,
                has_ad_inputs,
            })
        })
    }

    /// Construct directly from [`InhomogeneousIssuerSpec`] and [`FactorCopulaFamily`] at `horizon`.
    pub fn from_inhomogeneous_specs(
        issuers: &[InhomogeneousIssuerSpec<T>],
        copula: &FactorCopulaFamily<T>,
        horizon: f64,
    ) -> Result<Self, CreditError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !horizon.is_finite() || horizon <= 0.0 {
                return Err(CreditError::InvalidInput);
            }
            let sp_copula = SaddlePointCopula::from_factor_family(copula)?;
            let mut sp_issuers = Vec::with_capacity(issuers.len());
            for iss in issuers {
                let q = if let Some(curve) = &iss.survival_curve {
                    T::one() - curve.survival_probability(horizon)
                } else if let Some(&p) = iss.horizon_default_probs.first() {
                    p
                } else {
                    return Err(CreditError::InvalidInput);
                };
                sp_issuers.push(SaddlePointIssuer {
                    notional_weight: iss.notional_weight,
                    recovery_rate: iss.recovery_rate,
                    default_prob: q,
                });
            }
            Self::try_new(&sp_issuers, &sp_copula)
        })
    }

    pub fn total_notional(&self) -> T {
        self.total_notional
    }

    /// Exact analytical pool expected loss as a fraction of total portfolio notional.
    pub fn expected_loss(&self) -> T {
        self.lgd_weights
            .iter()
            .zip(&self.default_probs)
            .fold(T::zero(), |acc, (&w, &p)| acc + w * p)
    }

    /// Maximum attainable portfolio loss fraction `\sum_i w_i (1 - R_i)`.
    pub fn max_loss(&self) -> T {
        self.lgd_weights
            .iter()
            .copied()
            .fold(T::zero(), |a, b| a + b)
    }

    /// Unconditional portfolio exceedance probability `P(L > loss_fraction)`.
    pub fn tail_probability(&self, loss_fraction: T) -> Result<T, CreditError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !loss_fraction.all_lanes_finite() {
                return Err(CreditError::InvalidInput);
            }
            if loss_fraction.val() < 0.0 {
                return Ok(T::one());
            }
            if loss_fraction.val() >= self.max_loss().val() {
                return Ok(T::zero());
            }
            let need_ad = self.has_ad_inputs || loss_fraction.has_nonzero_derivative_lanes();
            let mut acc = T::zero();
            for (weight, pool) in &self.scenarios {
                let p_cond = tail_prepared(pool, loss_fraction, need_ad)?;
                acc += *weight * p_cond;
            }
            Ok(acc)
        })
    }

    /// Expected tranche loss `E[\min(\max(L - attachment, 0), detachment - attachment)]`
    /// expressed as a fraction of total portfolio notional (`0 <= attachment <= detachment <= 1`).
    pub fn expected_tranche_loss(&self, attachment: T, detachment: T) -> Result<T, CreditError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !attachment.all_lanes_finite()
                || !detachment.all_lanes_finite()
                || attachment.val() < 0.0
                || detachment.val() < attachment.val()
                || detachment.val() > 1.0
            {
                return Err(CreditError::InvalidInput);
            }
            if (detachment - attachment).val() == 0.0 {
                return Ok(T::zero());
            }
            let need_ad = self.has_ad_inputs
                || attachment.has_nonzero_derivative_lanes()
                || detachment.has_nonzero_derivative_lanes();
            let mut acc = T::zero();
            for (weight, pool) in &self.scenarios {
                let etl = tranche_loss_prepared(pool, attachment, detachment, need_ad)?;
                acc += *weight * etl;
            }
            Ok(acc)
        })
    }

    /// Expected tranche loss normalized by tranche thickness `(detachment - attachment)`.
    pub fn expected_tranche_loss_fraction(
        &self,
        attachment: T,
        detachment: T,
    ) -> Result<T, CreditError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let width = detachment - attachment;
            if !width.all_lanes_finite() || width.val() <= 0.0 {
                return Err(CreditError::InvalidInput);
            }
            Ok(self.expected_tranche_loss(attachment, detachment)? / width)
        })
    }
}

impl SaddlePointLossModel<f64> {
    /// Portfolio loss fraction `q_\alpha` at confidence `\alpha \in (0, 1)` solving `P(L > q_\alpha) = 1 - \alpha`.
    pub fn var(&self, confidence: f64) -> Result<f64, CreditError> {
        if !confidence.is_finite() || !(0.0..1.0).contains(&confidence) {
            return Err(CreditError::InvalidInput);
        }
        let target_tail = 1.0 - confidence;
        let p_gt_zero = self.tail_probability(0.0)?;
        if p_gt_zero <= target_tail {
            return Ok(0.0);
        }
        let max_l = self.max_loss();
        let hi = max_l * (1.0 - 1e-12);
        let p_hi = self.tail_probability(hi)?;
        if p_hi >= target_tail {
            return Ok(max_l);
        }
        brent_solve(
            |x| self.tail_probability(x).unwrap_or(f64::NAN) - target_tail,
            0.0,
            hi,
            1e-12,
            200,
        )
        .map_err(|e| CreditError::Solver(e.to_string()))
    }

    /// Portfolio Expected Shortfall `ES_\alpha = q_\alpha + E[\max(L - q_\alpha, 0)] / (1 - \alpha)`.
    pub fn expected_shortfall(&self, confidence: f64) -> Result<f64, CreditError> {
        let q = self.var(confidence)?;
        let excess = self.expected_tranche_loss(q, 1.0)?;
        Ok(q + excess / (1.0 - confidence))
    }
}
