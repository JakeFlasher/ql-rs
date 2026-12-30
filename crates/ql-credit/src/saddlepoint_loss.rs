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
use ql_ad::{Real, try_ift_lift_1d_iterated};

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
    min_step: T,
    log_p_survive: T,
    log_p_default: T,
    max_step: f64,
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
    let mut min_step = T::zero();
    let mut log_p_survive = T::zero();
    let mut log_p_default = T::zero();
    let mut max_step = 0.0_f64;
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
        max_step = max_step.max(wv);
        if min_step.val() == 0.0 || wv < min_step.val() {
            min_step = w;
        }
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

    if !w_max_att.all_lanes_finite() {
        return Err(CreditError::InvalidInput);
    }

    Ok(PreparedPool {
        groups,
        w_min_det,
        w_max_att,
        min_step,
        log_p_survive,
        log_p_default,
        max_step,
        c0,
    })
}

// Compute both tails of the tilted Bernoulli law directly. Neither
// expm1(u) + 1 nor 1 - q retains the small tail under extreme tilts.
fn tilted_pair<T: Real>(p: T, u: T) -> (T, T) {
    let (a, b) = if u.val().abs() > 700.0 {
        let log_odds = p.ln() - (-p).ln_1p() + u;
        if log_odds.val() < 0.0 {
            (log_odds.exp(), T::one())
        } else {
            (T::one(), (-log_odds).exp())
        }
    } else if u.val() < 0.0 {
        (p * u.exp(), T::one() - p)
    } else {
        (p, (T::one() - p) * (-u).exp())
    };
    let sum = a + b;
    (a / sum, b / sum)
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
        let (q, r) = tilted_pair(p, u);
        let log_mgf = if u.val().abs() <= 1.0 {
            (p * u.exp_m1()).ln_1p()
        } else if q.val() < 0.5 {
            (-p).ln_1p() - (-q).ln_1p()
        } else {
            u + p.ln() - q.ln()
        };
        k0 += log_mgf * m;
        let v = q * r;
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

// Work relative to the closer endpoint. Near full loss the equation
// in survival probabilities avoids subtracting two almost equal totals.
fn saddle_equation<T: Real>(
    groups: impl Iterator<Item = (T, T, f64)>,
    upper: bool,
    distance: T,
    s: T,
) -> (T, T) {
    let mut moment = T::zero();
    let mut slope = T::zero();
    for (p, w, m) in groups {
        let (q, r) = tilted_pair(p, w * s);
        moment += w * (if upper { r } else { q }) * m;
        slope += w * w * (q * r) * m;
    }
    let f = if upper {
        distance - moment
    } else {
        moment - distance
    };
    (f, slope)
}

/// Evaluate `K(s | Z) = \sum_i \ln(1 - p_i + p_i e^{s w_i})` and its first four
/// derivatives in log-sum-exp stabilized form without `exp(+s w_i)` overflow.
pub fn conditional_cgf_jet<T: Real>(cond_probs: &[T], lgd_weights: &[T], s: T) -> CumulantJet<T> {
    let Ok(pool) = ql_ad::TapeScope::rollback_on_err(|| prepare_pool(cond_probs, lgd_weights))
    else {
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
    if !(x0 > w_min && x0 < w_max) || pool.groups.is_empty() {
        return Err(CreditError::InvalidInput);
    }
    let upper = w_max - x0 < x0 - w_min;
    let distance = if upper {
        pool.w_max_att - target_loss
    } else {
        target_loss - pool.w_min_det
    };
    let evaluate = |s| {
        saddle_equation(
            pool.groups
                .iter()
                .map(|g| (g.prob.val(), g.weight.val(), g.mult)),
            upper,
            distance.val(),
            s,
        )
    };
    let (f0, slope0) = evaluate(0.0);
    let tol = (16.0 * f64::EPSILON) * distance.val();
    let failure = || CreditError::Solver("saddlepoint equation did not converge".into());
    if !f0.is_finite() {
        return Err(failure());
    }
    let s_star = if f0.abs() <= tol {
        0.0
    } else {
        let dir = -f0.signum();
        let initial = (f0 / slope0).abs();
        let mut lo = 0.0;
        let mut hi = initial
            .clamp(1e-4 / pool.max_step, 4.0 / pool.max_step)
            .min(f64::MAX);
        while evaluate(dir * hi).0 * dir < 0.0 {
            if hi == f64::MAX {
                return Err(failure());
            }
            lo = hi;
            hi = (hi * 2.0).min(f64::MAX);
        }
        let mut s = initial.clamp(lo, hi);
        let mut iterations = 0;
        loop {
            let (f, slope) = evaluate(dir * s);
            if !f.is_finite() || iterations >= 128 {
                return Err(failure());
            }
            if f.abs() <= tol {
                break dir * s;
            }
            if f * dir < 0.0 {
                lo = s;
            } else {
                hi = s;
            }
            let mid = lo.midpoint(hi);
            if mid == lo || mid == hi {
                // Both adjacent representable endpoints bracket the root.
                break dir
                    * if evaluate(dir * lo).0.abs() <= evaluate(dir * hi).0.abs() {
                        lo
                    } else {
                        hi
                    };
            }
            let newton = s - f * dir / slope;
            s = if newton > lo
                && newton < hi
                && (iterations < 8 || (newton - mid).abs() < 0.4 * (hi - lo))
            {
                newton
            } else {
                mid
            };
            iterations += 1;
        }
    };

    if !need_ad && !target_loss.has_nonzero_derivative_lanes() {
        return Ok(T::from_f64(s_star));
    }
    let slope = evaluate(s_star).1;
    try_ift_lift_1d_iterated(s_star, slope, |s| {
        let f = saddle_equation(
            pool.groups.iter().map(|g| (g.prob, g.weight, g.mult)),
            upper,
            distance,
            s,
        )
        .0;
        f - f.val()
    })
    .map_err(|_| CreditError::Solver("singular saddlepoint IFT".into()))
}

fn conditional_evaluation<T: Real>(
    cond_probs: &[T],
    lgd_weights: &[T],
    value: T,
    evaluate: impl FnOnce(&PreparedPool<T>, T, bool) -> Result<T, CreditError>,
) -> Result<T, CreditError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !value.all_lanes_finite() {
            return Err(CreditError::InvalidInput);
        }
        let pool = prepare_pool(cond_probs, lgd_weights)?;
        let need_ad = value.has_nonzero_derivative_lanes()
            || cond_probs
                .iter()
                .chain(lgd_weights)
                .any(|x| x.has_nonzero_derivative_lanes());
        let result = evaluate(&pool, value, need_ad)?;
        if !result.all_lanes_finite() {
            return Err(CreditError::Solver("nonfinite saddlepoint result".into()));
        }
        Ok(result)
    })
}

/// Solve `K'(\hat{s} | Z) = target_loss` via safeguarded Newton–Raphson and lift
/// `\hat{s}` to `T: Real` (`Dual` / `Dual2`) via the implicit function theorem.
pub fn find_saddlepoint<T: Real>(
    cond_probs: &[T],
    lgd_weights: &[T],
    target_loss: T,
) -> Result<T, CreditError> {
    conditional_evaluation(
        cond_probs,
        lgd_weights,
        target_loss,
        find_saddlepoint_prepared,
    )
}

// There is no need to approximate a law with at most four atoms.
fn small_loss_payoff<T: Real>(pool: &PreparedPool<T>, f: impl Fn(T) -> T) -> Option<T> {
    let base = pool.w_min_det;
    let (a, b) = match pool.groups.as_slice() {
        [a] if a.mult == 1.0 => {
            return Some((T::one() - a.prob) * f(base) + a.prob * f(base + a.weight));
        }
        [a] if a.mult == 2.0 => (a, a),
        [a, b] if a.mult == 1.0 && b.mult == 1.0 => (a, b),
        _ => return None,
    };
    let sa = T::one() - a.prob;
    let sb = T::one() - b.prob;
    Some(
        sa * sb * f(base)
            + a.prob * sb * f(base + a.weight)
            + sa * b.prob * f(base + b.weight)
            + a.prob * b.prob * f(pool.w_max_att),
    )
}

fn bounded<T: Real>(value: T, upper: T) -> Result<T, CreditError> {
    let tol = (64.0 * f64::EPSILON) * upper.val();
    if !value.all_lanes_finite() || value.val() < -tol || value.val() > upper.val() + tol {
        return Err(CreditError::Solver(
            "saddlepoint approximation outside payoff bounds".into(),
        ));
    }
    if value.val() < 0.0 {
        Ok(T::zero())
    } else if value.val() > upper.val() {
        Ok(upper)
    } else {
        Ok(value)
    }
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
    if x0 >= w_max || pool.groups.is_empty() {
        return Ok(T::zero());
    }
    if let Some(value) =
        small_loss_payoff(pool, |l| if l.val() > x0 { T::one() } else { T::zero() })
    {
        return Ok(value);
    }
    if x0 < w_min + pool.min_step.val() {
        return Ok(-pool.log_p_survive.exp_m1());
    }
    if x0 >= w_max - pool.min_step.val() {
        return Ok(pool.log_p_default.exp());
    }

    let s_hat = find_saddlepoint_prepared(pool, loss, need_ad)?;
    let c0 = &pool.c0;
    let sigma = c0[1].sqrt();
    let t = s_hat * sigma;

    let tail = if t.val().abs() < 1e-3 && s_hat.val().abs() * pool.max_step < 0.01 {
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
        (-w_hat).norm_cdf() + w_hat.norm_pdf() * correction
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
        (-w_hat).norm_cdf() + w_hat.norm_pdf() * (T::one() / u_hat - T::one() / w_hat)
    };
    bounded(tail, T::one())
}

/// Conditional Lugannani–Rice tail probability `P(L > loss | Z)` with smooth
/// removable-singularity series around `loss = E[L | Z]` and exact boundary atoms.
/// Pools with one or two random losses use the exact discrete law. A materially
/// negative or above-one skew correction returns a solver error.
pub fn conditional_lugannani_rice_tail<T: Real>(
    cond_probs: &[T],
    lgd_weights: &[T],
    loss: T,
) -> Result<T, CreditError> {
    conditional_evaluation(cond_probs, lgd_weights, loss, tail_prepared)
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
    let mid = a + half;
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
    let mu = pool.c0[0];
    let sd = pool.c0[1].sqrt().max_val(pool.min_step);
    // Keep both the loss step and interior quadrature splits active on
    // smooth branches, including when a single exposure changes.
    let mut total = T::zero();
    let mut cur = lo;
    for z in [-5.0, -2.0, 0.0, 2.0, 5.0, 12.0, 25.0] {
        let next = mu + sd * z;
        if next.val() <= cur.val() || next.val() >= b0 {
            continue;
        }
        total += integrate_gl8(cur, next, |x| tail_prepared(pool, x, need_ad))?;
        cur = next;
    }
    total += integrate_gl8(cur, hi, |x| tail_prepared(pool, x, need_ad))?;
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
    if k0 >= pool.w_max_att.val() || pool.groups.is_empty() {
        return Ok(T::zero());
    }

    if let Some(value) = small_loss_payoff(pool, |l| (l - strike).max_val(T::zero())) {
        return Ok(value);
    }
    let step = pool.min_step;
    let (lo, hi) = (pool.w_min_det + step, pool.w_max_att - step);
    let p_any = -pool.log_p_survive.exp_m1();
    let p_all = pool.log_p_default.exp();
    // Below the smallest possible jump only the zero-loss atom matters.
    // The top strip is paid exclusively by the joint-default atom.
    let first = |k: T| (mu - pool.w_min_det) - p_any * (k - pool.w_min_det);
    let last = |k: T| p_all * (pool.w_max_att - k);
    if k0 <= lo.val() {
        return Ok(first(strike).max_val(T::zero()));
    }
    if k0 >= hi.val() {
        return Ok(last(strike));
    }

    // The exact endpoint calls and their one-sided slopes bound every
    // convex call curve between them. Enforce those bounds on the integral
    // so attaching immediately above an exact strip cannot increase the call.
    let (left, right) = (first(lo), last(hi));
    let lower = first(strike).max_val(last(strike));
    let upper = right + (left - right) * ((hi - strike) / (hi - lo));
    let value = integrate_tail_on(pool, strike, hi, need_ad)? + right;
    Ok(value.min_val(upper).max_val(lower))
}

/// Conditional call expectation `C(K | Z) = E[\max(L - K, 0) | Z]`.
pub fn conditional_stop_loss<T: Real>(
    cond_probs: &[T],
    lgd_weights: &[T],
    strike: T,
) -> Result<T, CreditError> {
    conditional_evaluation(cond_probs, lgd_weights, strike, |pool, strike, need_ad| {
        let loss = stop_loss_prepared(pool, strike, need_ad)?;
        let upper = (pool.w_max_att - strike).max_val(T::zero());
        bounded(loss, upper)
    })
}

fn tranche_loss_prepared<T: Real>(
    pool: &PreparedPool<T>,
    a: T,
    d: T,
    need_ad: bool,
    fraction: bool,
) -> Result<T, CreditError> {
    let width = d - a;
    let normalize = |x: T| if fraction { x / width } else { x };
    let full = if fraction { T::one() } else { width };
    if a.val() >= pool.w_max_att.val() {
        return Ok(T::zero());
    }
    if d.val() <= pool.w_min_det.val() {
        return Ok(full);
    }
    if let Some(value) = small_loss_payoff(pool, |l| {
        normalize((l - a).max_val(T::zero()).min_val(width))
    }) {
        return Ok(value);
    }
    let lo = pool.w_min_det + pool.min_step;
    let hi = pool.w_max_att - pool.min_step;
    if d.val() <= lo.val() {
        let sure = normalize((pool.w_min_det - a).max_val(T::zero()));
        return Ok((-pool.log_p_survive.exp_m1()).mul_add(full - sure, sure));
    }
    if a.val() >= hi.val() {
        return Ok(pool.log_p_default.exp() * normalize(d.min_val(pool.w_max_att) - a));
    }
    // Integrate a narrow interior strip in its own coordinates. Two
    // independently rounded calls can carry no common significant digits.
    if width.val() <= f64::EPSILON.sqrt() * pool.min_step.val() {
        let mean = integrate_gl8(T::zero(), T::one(), |u| {
            tail_prepared(pool, width.mul_add(u, a), need_ad)
        })?;
        return Ok(full * mean);
    }
    let c1 = stop_loss_prepared(pool, a, need_ad)?;
    let c2 = stop_loss_prepared(pool, d, need_ad)?;
    Ok(normalize(c1 - c2))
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
            // Scale negligible-node pruning to the smallest issuer tail.
            let min_tail = default_probs
                .iter()
                .map(|p| p.val().min(1.0 - p.val()))
                .filter(|&p| p > 0.0)
                .fold(1.0, f64::min);
            for sc in raw_scenarios {
                if sc.weight.val() <= 1e-16 * min_tail && !sc.weight.has_nonzero_derivative_lanes()
                {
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
                let q = iss
                    .default_prob_at(0, horizon)
                    .map_err(|_| CreditError::InvalidInput)?;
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
            .zip(&self.default_probs)
            .filter(|&(_, p)| p.val() > 0.0)
            .fold(T::zero(), |a, (&w, _)| a + w)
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
            bounded(acc, T::one())
        })
    }

    /// Expected tranche loss `E[\min(\max(L - attachment, 0), detachment - attachment)]`
    /// expressed as a fraction of total portfolio notional (`0 <= attachment <= detachment <= 1`).
    pub fn expected_tranche_loss(&self, attachment: T, detachment: T) -> Result<T, CreditError> {
        self.layer(attachment, detachment, false)
    }

    fn layer(&self, attachment: T, detachment: T, fraction: bool) -> Result<T, CreditError> {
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
                return if fraction {
                    Err(CreditError::InvalidInput)
                } else {
                    Ok(T::zero())
                };
            }
            let need_ad = self.has_ad_inputs
                || attachment.has_nonzero_derivative_lanes()
                || detachment.has_nonzero_derivative_lanes();
            let mut acc = T::zero();
            for (weight, pool) in &self.scenarios {
                let etl = tranche_loss_prepared(pool, attachment, detachment, need_ad, fraction)?;
                acc += *weight * etl;
            }
            bounded(
                acc,
                if fraction {
                    T::one()
                } else {
                    detachment - attachment
                },
            )
        })
    }

    /// Expected tranche loss normalized by tranche thickness `(detachment - attachment)`.
    pub fn expected_tranche_loss_fraction(
        &self,
        attachment: T,
        detachment: T,
    ) -> Result<T, CreditError> {
        self.layer(attachment, detachment, true)
    }
}

impl SaddlePointLossModel<f64> {
    /// Least portfolio loss with cumulative probability at least `confidence`.
    pub fn var(&self, confidence: f64) -> Result<f64, CreditError> {
        if !confidence.is_finite() || !(0.0..1.0).contains(&confidence) {
            return Err(CreditError::InvalidInput);
        }
        let target = 1.0 - confidence;
        if self.tail_probability(0.0)? <= target {
            return Ok(0.0);
        }
        let (mut lo, mut hi) = (0.0_f64, self.max_loss());
        // The inverse of a discrete CDF is a lower bound search. Requiring
        // equality to a target tail probability misses atoms and flat spans.
        loop {
            let mid = lo.midpoint(hi);
            if mid == hi || mid == lo {
                return Ok(hi);
            }
            if self.tail_probability(mid)? <= target {
                hi = mid;
            } else {
                lo = mid;
            }
        }
    }

    /// Portfolio Expected Shortfall `ES_\alpha = q_\alpha + E[\max(L - q_\alpha, 0)] / (1 - \alpha)`.
    pub fn expected_shortfall(&self, confidence: f64) -> Result<f64, CreditError> {
        let q = self.var(confidence)?;
        let excess = self.expected_tranche_loss(q, 1.0)?;
        bounded(q + excess / (1.0 - confidence), self.max_loss())
    }
}
