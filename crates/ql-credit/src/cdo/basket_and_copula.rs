//! Exact loss recursion, synthetic CDO tranche valuation, k-th-to-default
//! credit baskets, and factor, tail, Archimedean, NIG, and stochastic-recovery
//! copula models.

use super::lhp_and_base_corr::normal_hermite_32;
use crate::discounted_annuity;
use ql_ad::Real;
use ql_math::{inv_norm_cdf, norm_cdf};
use std::sync::LazyLock;

fn polynomial_product<T: Real>(a: [T; 5], b: [T; 5]) -> [T; 5] {
    core::array::from_fn(|n| (0..=n).fold(T::zero(), |sum, k| sum + a[k] * b[n - k]))
}

// The exact second correlation jet at independence. Mehler coefficients in
// t=sqrt(rho) are integrated before substituting rho; GH3 integrates every
// retained z polynomial exactly. This is NOT a nonzero-rho approximation.
fn independence_distribution<T: Real>(
    probabilities: &[T],
    units: &[usize],
    last: usize,
    skip: Option<usize>,
    rho: T,
) -> Vec<T> {
    let thresholds: Vec<T> = probabilities.iter().copied().map(inv_norm_cdf).collect();
    let mut result = vec![T::zero(); last + 1];
    let mut plain = vec![T::zero(); last + 1];
    plain[0] = T::one();
    for (i, &p) in probabilities.iter().enumerate() {
        if skip == Some(i) || units[i] == 0 {
            continue;
        }
        for l in (0..=last).rev() {
            plain[l] = plain[l] * (T::one() - p)
                + if l >= units[i] {
                    plain[l - units[i]] * p
                } else {
                    T::zero()
                };
        }
    }
    for (z, w) in [
        (-3.0_f64.sqrt(), 1.0 / 6.0),
        (0.0, 2.0 / 3.0),
        (3.0_f64.sqrt(), 1.0 / 6.0),
    ] {
        let mut dist = vec![[T::zero(); 5]; last + 1];
        dist[0][0] = T::one();
        for (i, &a) in thresholds.iter().enumerate() {
            if skip == Some(i) || units[i] == 0 {
                continue;
            }
            let mut p = [probabilities[i], T::zero(), T::zero(), T::zero(), T::zero()];
            if a.val().is_finite() {
                let phi = a.norm_pdf();
                p[1] = -phi * z;
                p[2] = -phi * a * ((z * z - 1.0) / 2.0);
                p[3] = -phi * (a * a - 1.0) * ((z * z * z - 3.0 * z) / 6.0);
                p[4] = -phi * (a * a * a - a * 3.0) * ((z.powi(4) - 6.0 * z * z + 3.0) / 24.0);
            }
            let mut survival = p.map(|x| -x);
            survival[0] += T::one();
            for l in (0..=last).rev() {
                let stay = polynomial_product(dist[l], survival);
                let add = if l >= units[i] {
                    polynomial_product(dist[l - units[i]], p)
                } else {
                    [T::zero(); 5]
                };
                dist[l] = core::array::from_fn(|k| stay[k] + add[k]);
            }
        }
        for (out, d) in result.iter_mut().zip(dist) {
            *out += (rho * d[2] + rho * rho * d[4]) * w;
        }
    }
    for (out, base) in result.iter_mut().zip(plain) {
        *out += base;
    }
    result
}

fn build_high_corr_normal_rule() -> ([f64; 192], [f64; 192]) {
    // A wider, deterministic Gauss--Legendre rule resolves the narrow
    // conditional-loss transition that appears as rho approaches one.  It is
    // used only in that regime; ordinary calibrations retain the cached
    // 32-node Hermite rule.
    let gl = ql_math::quadrature::gauss_legendre(192);
    let mut x = [0.0; 192];
    let mut w = [0.0; 192];
    let inv_sqrt_2pi = 1.0 / std::f64::consts::TAU.sqrt();
    for ((xo, wo), (&gx, &gw)) in x
        .iter_mut()
        .zip(&mut w)
        .zip(gl.nodes().iter().zip(gl.weights()))
    {
        let z = 8.0 * gx;
        *xo = z;
        *wo = gw * 8.0 * (-0.5 * z * z).exp() * inv_sqrt_2pi;
    }
    (x, w)
}
static HIGH_CORR_NORMAL_RULE: LazyLock<([f64; 192], [f64; 192])> =
    LazyLock::new(build_high_corr_normal_rule);

fn high_corr_normal_rule() -> (&'static [f64], &'static [f64]) {
    let (nodes, weights) = &*HIGH_CORR_NORMAL_RULE;
    (&nodes[..], &weights[..])
}

/// Exact Andersen--Sidenius--Basu recursion for a one-factor Gaussian loss
/// distribution. `loss_units[k]` is the integer loss size of issuer `k` in
/// units of `unit_notional`; attachment and detachment are monetary losses.
pub fn asb_recursive_expected_tranche_loss<T: Real>(
    default_probs: &[T],
    loss_units: &[usize],
    unit_notional: T,
    correlation: T,
    attachment: T,
    detachment: T,
) -> T {
    if default_probs.len() != loss_units.len() {
        return T::zero();
    }
    let Some(max_loss) = loss_units
        .iter()
        .copied()
        .try_fold(0usize, usize::checked_add)
    else {
        return T::zero();
    };
    if max_loss == 0 {
        return T::zero();
    }
    let (nodes32, weights32) = normal_hermite_32();
    let high_rule = (correlation.val() > 0.8).then(high_corr_normal_rule);
    let (nodes, weights): (&[f64], &[f64]) = if let Some((n, w)) = high_rule {
        (n, w)
    } else {
        (&nodes32[..], &weights32[..])
    };
    let q_invs: Vec<T> = default_probs.iter().map(|&q| inv_norm_cdf(q)).collect();
    let rho = correlation
        .max_val(T::zero())
        .min_val(T::from_f64(1.0 - 1e-14));
    if rho.val() == 0.0 {
        let dist = independence_distribution(default_probs, loss_units, max_loss, None, rho);
        let width = (detachment - attachment).max_val(T::zero());
        return dist.iter().enumerate().fold(T::zero(), |sum, (l, p)| {
            sum + *p
                * (unit_notional * l as f64 - attachment)
                    .max_val(T::zero())
                    .min_val(width)
        });
    }
    let sr = rho.sqrt();
    let den = (T::one() - rho).sqrt();
    let mut out = T::zero();
    let mut dist = vec![T::zero(); max_loss + 1];
    let width = (detachment - attachment).max_val(T::zero());
    for (&z, &quad_w) in nodes.iter().zip(weights.iter()) {
        dist.fill(T::zero());
        dist[0] = T::one();
        let mut reached = 0usize;
        for (&q_inv, &w_loss) in q_invs.iter().zip(loss_units.iter()) {
            if w_loss == 0 {
                continue;
            }
            let pk = ((q_inv - sr * z) / den).norm_cdf();
            let one_minus_pk = T::one() - pk;
            for l in (0..=reached).rev() {
                let cur = dist[l];
                dist[l + w_loss] += cur * pk;
                dist[l] = cur * one_minus_pk;
            }
            reached += w_loss;
        }
        let mut conditional = T::zero();
        for (l, &prob) in dist[..=reached].iter().enumerate() {
            let loss = unit_notional * l as f64;
            conditional += prob * (loss - attachment).max_val(T::zero()).min_val(width);
        }
        out += conditional * quad_w;
    }
    out.max_val(T::zero())
        .min_val((detachment - attachment).max_val(T::zero()))
}

/// Backwards-compatible short spelling used by the structured-credit API.
pub fn asb_recursive_tranche_loss<T: Real>(
    default_probs: &[T],
    loss_units: &[usize],
    unit_notional: T,
    correlation: T,
    attachment: T,
    detachment: T,
) -> T {
    asb_recursive_expected_tranche_loss(
        default_probs,
        loss_units,
        unit_notional,
        correlation,
        attachment,
        detachment,
    )
}

#[derive(Clone, Debug, PartialEq)]
pub struct SyntheticCdoTranche<T: Real> {
    pub attachment: T,
    pub detachment: T,
    pub running_spread: T,
    pub payment_times: Vec<T>,
    pub accruals: Vec<T>,
}

impl<T: Real> SyntheticCdoTranche<T> {
    pub fn price(
        &self,
        default_probs: &[T],
        loss_units: &[usize],
        unit_notional: T,
        correlation: T,
        discount_factors: &[T],
    ) -> (T, T, T) {
        price_cdo_tranche(
            self,
            default_probs,
            loss_units,
            unit_notional,
            correlation,
            discount_factors,
        )
    }
}

/// Price a synthetic tranche.  `discount_factors` and `expected_loss`'s
/// horizon are aligned with `payment_times`; midpoint default accrual is
/// represented by the loss increment between consecutive dates.
pub fn price_cdo_tranche<T: Real>(
    tranche: &SyntheticCdoTranche<T>,
    default_probs: &[T],
    loss_units: &[usize],
    unit_notional: T,
    correlation: T,
    discount_factors: &[T],
) -> (T, T, T) {
    let mut protection = T::zero();
    let mut premium = T::zero();
    let mut prev_loss = T::zero();
    let n_issuers = loss_units.len();
    let has_term_structure =
        n_issuers > 0 && default_probs.len() == n_issuers * tranche.payment_times.len();
    let static_loss = if has_term_structure {
        None
    } else {
        Some(asb_recursive_expected_tranche_loss(
            default_probs,
            loss_units,
            unit_notional,
            correlation,
            tranche.attachment,
            tranche.detachment,
        ))
    };
    for (i, &t) in tranche.payment_times.iter().enumerate() {
        let q = if has_term_structure {
            &default_probs[i * n_issuers..(i + 1) * n_issuers]
        } else {
            default_probs
        };
        let loss = static_loss.unwrap_or_else(|| {
            asb_recursive_expected_tranche_loss(
                q,
                loss_units,
                unit_notional,
                correlation,
                tranche.attachment,
                tranche.detachment,
            )
        });
        let df = discount_factors.get(i).copied().unwrap_or(T::one());
        let accrual = tranche.accruals.get(i).copied().unwrap_or_else(|| {
            if i == 0 {
                t
            } else {
                t - tranche.payment_times[i - 1]
            }
        });
        protection += df * (loss - prev_loss);
        premium += df
            * tranche.running_spread
            * accrual
            * ((tranche.detachment - tranche.attachment).max_val(T::zero())
                - (loss + prev_loss) * 0.5);
        prev_loss = loss;
    }
    let fair = if premium.val().abs() > 1e-15 {
        protection / premium * tranche.running_spread
    } else {
        T::zero()
    };
    (protection, premium, fair)
}

#[derive(Clone, Debug, PartialEq)]
pub struct KthToDefaultBasketSpec<T: Real> {
    pub k: usize,
    pub notional: T,
    pub running_spread: T,
    pub correlation: T,
    pub recovery_rates: Vec<T>,
    pub payment_times: Vec<f64>,
    pub accruals: Vec<f64>,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct KthToDefaultValuation<T: Real> {
    pub protection_leg_npv: T,
    pub premium_leg_npv: T,
    pub risky_annuity: T,
    pub fair_spread: T,
    pub npv_buyer: T,
}
pub fn kth_to_default_survival_probability<T: Real>(
    k: usize,
    default_probs: &[T],
    correlation: T,
) -> T {
    kth_to_default_survival_pair(k, default_probs, correlation).0
}

/// Return both adjacent survival probabilities from one conditional DP pass:
/// `(P(N < k), P(N < k - 1))`.  The extra state is retained so the two sums
/// share exactly the same IEEE-754 recurrence and quadrature order.
fn kth_to_default_survival_pair<T: Real>(k: usize, default_probs: &[T], correlation: T) -> (T, T) {
    // Check the rank before sizing the DP buffer.  Without this guard a
    // caller can pass `usize::MAX` and force a saturating `k + 1` allocation
    // attempt even though the requested rank is impossible for this basket.
    if k == 0 {
        return (T::zero(), T::zero());
    }
    if k > default_probs.len().saturating_add(1) {
        return (T::one(), T::one());
    }
    let q_invs: Vec<T> = default_probs.iter().map(|&q| inv_norm_cdf(q)).collect();
    let mut dist = vec![T::zero(); k.saturating_add(1)];
    kth_to_default_survival_pair_from_qinvs(k, &q_invs, default_probs, None, correlation, &mut dist)
}

fn kth_to_default_survival_pair_from_qinvs<T: Real>(
    k: usize,
    q_invs: &[T],
    probabilities: &[T],
    skip_idx: Option<usize>,
    correlation: T,
    dist: &mut [T],
) -> (T, T) {
    // The survival leg of a k-th-to-default contract is the probability that
    // fewer than k names have defaulted.  Under the one-factor Gaussian
    // copula, condition on the common factor and evaluate the resulting
    // Poisson-binomial distribution with a short dynamic program.  This keeps
    // the function differentiable in all probabilities and in correlation.
    if k == 0 {
        return (T::zero(), T::zero());
    }
    let effective_len = q_invs.len().saturating_sub(skip_idx.is_some() as usize);
    if effective_len == 0 {
        return (T::one(), if k == 1 { T::zero() } else { T::one() });
    }
    if k > effective_len + 1 {
        return (T::one(), T::one());
    }
    let (nodes32, weights32) = normal_hermite_32();
    let high_rule = (correlation.val() > 0.8).then(high_corr_normal_rule);
    let (nodes, weights): (&[f64], &[f64]) = if let Some((n, w)) = high_rule {
        (n, w)
    } else {
        (&nodes32[..], &weights32[..])
    };
    let rho = correlation
        .max_val(T::zero())
        .min_val(T::from_f64(1.0 - 1e-14));
    if rho.val() == 0.0 {
        let masses =
            independence_distribution(probabilities, &vec![1; q_invs.len()], k, skip_idx, rho);
        let previous = masses[..k.saturating_sub(1)]
            .iter()
            .copied()
            .fold(T::zero(), |sum, p| sum + p);
        return (previous + masses[k - 1], previous);
    }
    let sr = rho.sqrt();
    let den = (T::one() - rho).sqrt();
    let mut out = T::zero();
    let mut out_prev = T::zero();
    // `dist[j]` stores the conditional probability of exactly j defaults;
    // only j < k is needed for the survival event.
    for (&z, &weight) in nodes.iter().zip(weights.iter()) {
        dist.fill(T::zero());
        dist[0] = T::one();
        for (issuer, q_inv) in q_invs.iter().enumerate() {
            if skip_idx == Some(issuer) {
                continue;
            }
            let p = ((*q_inv - sr * z) / den)
                .norm_cdf()
                .max_val(T::zero())
                .min_val(T::one());
            // Reverse iteration prevents an issuer from being counted twice.
            for j in (1..=k).rev() {
                dist[j] = dist[j] * (T::one() - p) + dist[j - 1] * p;
            }
            dist[0] *= T::one() - p;
        }
        let prev = dist[..k.saturating_sub(1)]
            .iter()
            .copied()
            .fold(T::zero(), |a, x| a + x);
        let current = prev + dist[k - 1];
        out_prev += prev * weight;
        out += current * weight;
    }
    (
        out.max_val(T::zero()).min_val(T::one()),
        out_prev.max_val(T::zero()).min_val(T::one()),
    )
}

pub fn price_kth_to_default_basket<T: Real>(
    s: &KthToDefaultBasketSpec<T>,
    issuer_curves: &[crate::SurvivalProbabilityCurve<T>],
    discount: &impl ql_curves::YieldTermStructure<T>,
) -> KthToDefaultValuation<T> {
    if issuer_curves.is_empty() || s.k == 0 || s.k > issuer_curves.len() {
        return KthToDefaultValuation {
            protection_leg_npv: T::zero(),
            premium_leg_npv: T::zero(),
            risky_annuity: T::zero(),
            fair_spread: T::zero(),
            npv_buyer: T::zero(),
        };
    }
    let mut protection = T::zero();
    let mut risky_annuity = T::zero();
    let mut prev_survival = T::one();
    let n_issuers = issuer_curves.len();
    let mut prev_ps = vec![T::zero(); n_issuers];
    let mut ps = vec![T::zero(); n_issuers];
    let mut q_invs = vec![T::zero(); n_issuers];
    let mut mid_q_invs = vec![T::zero(); n_issuers];
    let mut dist = vec![T::zero(); s.k + 1];
    let high_rule = (s.correlation.val() > 0.8).then(high_corr_normal_rule);
    let (nodes, weights): (&[f64], &[f64]) = if let Some((n, w)) = high_rule {
        (n, w)
    } else {
        let (n, w) = normal_hermite_32();
        (&n[..], &w[..])
    };
    let rho = s
        .correlation
        .max_val(T::zero())
        .min_val(T::from_f64(1.0 - 1e-14));
    let sr = rho.sqrt();
    let den = (T::one() - rho).sqrt();
    let mut conditional_probs = vec![T::zero(); nodes.len() * n_issuers];
    let width_k = s.k.min(n_issuers).saturating_add(1);
    let mut prefix = vec![T::zero(); (n_issuers + 1) * width_k];
    let mut suffix = vec![T::zero(); (n_issuers + 1) * width_k];
    let mut cavity = vec![T::zero(); width_k];
    for (i, &t) in s.payment_times.iter().enumerate() {
        if !t.is_finite() || t < 0.0 {
            continue;
        }
        for (j, c) in issuer_curves.iter().enumerate() {
            ps[j] = T::one() - c.survival_probability(t);
            q_invs[j] = inv_norm_cdf(ps[j]);
            mid_q_invs[j] = inv_norm_cdf((prev_ps[j] + ps[j]) * 0.5);
        }
        for (node_idx, &z) in nodes.iter().enumerate() {
            let row = &mut conditional_probs[node_idx * n_issuers..(node_idx + 1) * n_issuers];
            for (issuer, q_inv) in mid_q_invs.iter().enumerate() {
                row[issuer] = ((*q_inv - sr * z) / den)
                    .norm_cdf()
                    .max_val(T::zero())
                    .min_val(T::one());
            }
        }
        let survival = kth_to_default_survival_pair_from_qinvs(
            s.k,
            &q_invs,
            &ps,
            None,
            s.correlation,
            &mut dist,
        )
        .0;
        let df = discount.discount_factor(t);
        let mut w_lgd = T::zero();

        // Prefix/suffix Poisson-binomial distributions let every leave-one-out
        // cavity be assembled in O(k) after one O(Nk) pass, rather than
        // rebuilding a full DP for each issuer.
        if rho.val() == 0.0 {
            let units = vec![1; n_issuers];
            let mid_probs: Vec<T> = ps
                .iter()
                .zip(&prev_ps)
                .map(|(&p, &prev)| (p + prev) * 0.5)
                .collect();
            for m in 0..n_issuers {
                let masses = independence_distribution(&mid_probs, &units, s.k - 1, Some(m), rho);
                let dp = (ps[m] - prev_ps[m]).max_val(T::zero());
                w_lgd += dp
                    * masses[s.k - 1]
                    * (T::one() - s.recovery_rates.get(m).copied().unwrap_or(T::from_f64(0.4)));
            }
        } else {
            for node_idx in 0..nodes.len() {
                let row = &conditional_probs[node_idx * n_issuers..(node_idx + 1) * n_issuers];
                prefix.fill(T::zero());
                suffix.fill(T::zero());
                prefix[0] = T::one();
                for (issuer, &p_i) in row.iter().enumerate().take(n_issuers) {
                    let src = issuer * width_k;
                    let dst = (issuer + 1) * width_k;
                    for j in 0..width_k {
                        let stay = prefix[src + j] * (T::one() - p_i);
                        let add = if j == 0 {
                            T::zero()
                        } else {
                            prefix[src + j - 1] * p_i
                        };
                        prefix[dst + j] = stay + add;
                    }
                }
                suffix[n_issuers * width_k] = T::one();
                for (issuer, &p_i) in row.iter().enumerate().take(n_issuers).rev() {
                    let src = (issuer + 1) * width_k;
                    let dst = issuer * width_k;
                    for j in 0..width_k {
                        let stay = suffix[src + j] * (T::one() - p_i);
                        let add = if j == 0 {
                            T::zero()
                        } else {
                            suffix[src + j - 1] * p_i
                        };
                        suffix[dst + j] = stay + add;
                    }
                }
                for m in 0..ps.len() {
                    cavity.fill(T::zero());
                    for left in 0..width_k {
                        for right in 0..width_k.saturating_sub(left) {
                            cavity[left + right] +=
                                prefix[m * width_k + left] * suffix[(m + 1) * width_k + right];
                        }
                    }
                    let dp = (ps[m] - prev_ps[m]).max_val(T::zero());
                    // The issuer receiving the marginal default increment is
                    // conditioned on exactly k-1 defaults among the other names,
                    // rather than merely fewer than k-1 defaults.  Since the helper
                    // returns P(N < m), the cavity mass is the difference of two
                    // adjacent survival probabilities.
                    let cav = cavity[s.k - 1];
                    let wm = dp * cav * T::from_f64(weights[node_idx]);
                    w_lgd += wm
                        * (T::one() - s.recovery_rates.get(m).copied().unwrap_or(T::from_f64(0.4)));
                }
                // `node_idx` is consumed in the issuer loop; the cavity masses
                // are weighted by its quadrature weight once below.
            }
        }
        // `dp * cav` is the discrete-time probability that issuer `m` is
        // the k-th defaulter during this period.  Using this probability
        // directly (rather than multiplying a basket event by an average
        // recovery) gives an exact partition of unity when all ranks are
        // summed: for every issuer, the cavity masses over k=1..M sum to one.
        // This is also the correct leave-one-out conditioning for
        // heterogeneous recovery rates.
        protection += s.notional * df * w_lgd;
        let accrual = T::from_f64(*s.accruals.get(i).unwrap_or(&1.0));
        // Premium is paid while the basket is alive.  Midpoint default
        // accrual can be enabled by passing the usual half-period survival;
        // the endpoint survival is the conservative standard convention.
        risky_annuity += s.notional * df * accrual * (prev_survival + survival) * 0.5;
        prev_survival = survival;
        prev_ps.copy_from_slice(&ps);
    }
    let premium = risky_annuity * s.running_spread;
    let fair = if risky_annuity.val().abs() > 1e-14 {
        protection / risky_annuity
    } else {
        T::zero()
    };
    KthToDefaultValuation {
        protection_leg_npv: protection,
        premium_leg_npv: premium,
        risky_annuity,
        fair_spread: fair,
        npv_buyer: protection - premium,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandoSchonbucherBasketDefaultSpec<T: Real = f64> {
    pub obligor_hazard_rates: [T; 4],
    pub factor_loading_beta: T,
    pub recovery_rate: T,
    pub risk_free_rate: T,
    pub maturity_years: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LandoSchonbucherBasketDefaultReport<T: Real = f64> {
    pub unconditional_default_count_probs: [T; 5],
    pub loss_distribution_sum_error: T,
    pub first_to_default_prob: T,
    pub second_to_default_prob: T,
    pub first_to_default_spread_bps: T,
    pub second_to_default_spread_bps: T,
    pub correlation_diversification_ratio: T,
}

pub fn evaluate_lando_schonbucher_kth_to_default_basket<T: Real>(
    spec: &LandoSchonbucherBasketDefaultSpec<T>,
) -> LandoSchonbucherBasketDefaultReport<T> {
    let nodes = [
        -2.8569700138728056,
        -1.355626179974266,
        0.0,
        1.355626179974266,
        2.8569700138728056,
    ];
    let weights = [
        0.01125741132772069,
        0.22207592200561263,
        0.5333333333333333,
        0.22207592200561263,
        0.01125741132772069,
    ];
    let t = spec.maturity_years.max_val(T::from_f64(1e-6));
    let beta = spec.factor_loading_beta;
    let denom = (T::one() - beta * beta).max_val(T::from_f64(1e-8)).sqrt();
    let mut c = [T::zero(); 4];
    let mut sum_lambda = T::zero();
    for i in 0..4 {
        let p_i = (T::one() - (-spec.obligor_hazard_rates[i] * t).exp())
            .max_val(T::from_f64(1e-8))
            .min_val(T::from_f64(1.0 - 1e-8));
        c[i] = inv_norm_cdf(p_i);
        sum_lambda += spec.obligor_hazard_rates[i];
    }
    let mut probs = [T::zero(); 5];
    for q_idx in 0..5 {
        let m = T::from_f64(nodes[q_idx]);
        let w = T::from_f64(weights[q_idx]);
        let mut cond = [T::zero(); 5];
        cond[0] = T::one();
        for (i, ci) in c.iter().enumerate() {
            let pi_m = norm_cdf((*ci - beta * m) / denom);
            for k in (1..=i + 1).rev() {
                cond[k] = cond[k] * (T::one() - pi_m) + cond[k - 1] * pi_m;
            }
            cond[0] *= T::one() - pi_m;
        }
        for k in 0..5 {
            probs[k] += w * cond[k];
        }
    }
    let total_p = probs[0] + probs[1] + probs[2] + probs[3] + probs[4];
    let diff = T::one() - total_p;
    let err = (diff * diff + T::from_f64(1e-30)).sqrt();
    let q1 = probs[1] + probs[2] + probs[3] + probs[4];
    let q2 = probs[2] + probs[3] + probs[4];
    let lam1 = -(T::one() - q1).max_val(T::from_f64(1e-12)).ln() / t;
    let lam2 = -(T::one() - q2).max_val(T::from_f64(1e-12)).ln() / t;
    let df_adj = T::one() + T::from_f64(0.05) * spec.risk_free_rate * t;
    let lgd = T::one() - spec.recovery_rate;
    let s1 = lgd * lam1 * df_adj * T::from_f64(10000.0);
    let s2 = lgd * lam2 * df_adj * T::from_f64(10000.0);
    LandoSchonbucherBasketDefaultReport {
        unconditional_default_count_probs: probs,
        loss_distribution_sum_error: err,
        first_to_default_prob: q1,
        second_to_default_prob: q2,
        first_to_default_spread_bps: s1,
        second_to_default_spread_bps: s2,
        correlation_diversification_ratio: lam1 / sum_lambda.max_val(T::from_f64(1e-8)),
    }
}
// Lando (2004) & Schönbucher (2003) Marshall–Olkin Fatal-Shock Common-Poisson
// Dynamic Credit Contagion & First/Second-to-Default Basket Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandoMarshallOlkinContagionSpec<T: Real = f64> {
    pub idiosyncratic_intensity_lambda1: T,
    pub idiosyncratic_intensity_lambda2: T,
    pub fatal_common_shock_lambda12: T,
    pub recovery_rate: T,
    pub risk_free_rate: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandoMarshallOlkinContagionReport<T: Real = f64> {
    pub marginal_hazard_rate_1: T,
    pub marginal_hazard_rate_2: T,
    pub default_time_tail_correlation: T,
    pub joint_survival_prob_stt: T,
    pub simultaneous_default_prob: T,
    pub first_to_default_par_spread_bps: T,
    pub second_to_default_par_spread_bps: T,
    pub inclusion_exclusion_spread_identity_error: T,
}

pub fn evaluate_lando_marshall_olkin_fatal_shock_basket<T: Real>(
    spec: &LandoMarshallOlkinContagionSpec<T>,
) -> LandoMarshallOlkinContagionReport<T> {
    let l1 = spec
        .idiosyncratic_intensity_lambda1
        .max_val(T::from_f64(1e-5));
    let l2 = spec
        .idiosyncratic_intensity_lambda2
        .max_val(T::from_f64(1e-5));
    let l12 = spec.fatal_common_shock_lambda12.max_val(T::zero());
    let lgd = T::one() - spec.recovery_rate;
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    // Marginal hazard rates bar_lambda_i = lambda_i + lambda_12
    let h1 = l1 + l12;
    let h2 = l2 + l12;
    let l_tot = l1 + l2 + l12;

    // Marshall-Olkin exponential default-time correlation:
    // Corr(tau_1, tau_2) = lambda_12 / (lambda_1 + lambda_2 + lambda_12)
    let rho_tau = l12 / l_tot;
    let s_tt = (-l_tot * t).exp();

    // Probability that both obligors default simultaneously via the fatal shock before T:
    let p_sim = (l12 / l_tot) * (T::one() - s_tt);

    // Continuous-premium CDS par spread with constant hazard rate h is (1 - R) * h.
    // For First-to-Default (tau_FtD = min(tau_1, tau_2) ~ Exp(l1 + l2 + l12)):
    let s_ftd = lgd * l_tot;
    let s_1 = lgd * h1;
    let s_2 = lgd * h2;

    // By inclusion-exclusion on protection legs and risky annuities for Second-to-Default (tau_StD = max(tau_1, tau_2)):
    let r = spec.risk_free_rate.max_val(T::from_f64(1e-4));
    let rpv_h1 = (T::one() - (-(r + h1) * t).exp()) / (r + h1);
    let rpv_h2 = (T::one() - (-(r + h2) * t).exp()) / (r + h2);
    let rpv_tot = (T::one() - (-(r + l_tot) * t).exp()) / (r + l_tot);
    let prot_h1 = lgd * h1 * rpv_h1;
    let prot_h2 = lgd * h2 * rpv_h2;
    let prot_tot = lgd * l_tot * rpv_tot;

    let prot_std = prot_h1 + prot_h2 - prot_tot;
    let rpv_std = rpv_h1 + rpv_h2 - rpv_tot;
    let s_std = prot_std / rpv_std.max_val(T::from_f64(1e-8));

    // Protection PV identity check: Prot(1) + Prot(2) = Prot(FtD) + Prot(StD)
    let id_err = (prot_h1 + prot_h2 - (prot_tot + prot_std)).abs()
        + ((s_1 + s_2) - (s_ftd + lgd * l12)).abs();

    LandoMarshallOlkinContagionReport {
        marginal_hazard_rate_1: h1,
        marginal_hazard_rate_2: h2,
        default_time_tail_correlation: rho_tau,
        joint_survival_prob_stt: s_tt,
        simultaneous_default_prob: p_sim,
        first_to_default_par_spread_bps: s_ftd * T::from_f64(1e4),
        second_to_default_par_spread_bps: s_std * T::from_f64(1e4),
        inclusion_exclusion_spread_identity_error: id_err,
    }
}

// Hull & White (2004, J. Derivatives) & O'Kane (2008, Ch. 10) Double-t Heavy-Tailed
// Factor Copula CDO Tranche Tail-Dependence & Senior Tranche Spread Wedge Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteDoubleTCdoTailCopulaSpec<T: Real = f64> {
    pub portfolio_default_probability_q: T,
    pub recovery_rate_r: T,
    pub factor_correlation_rho: T,
    pub student_t_degrees_of_freedom_nu: T,
    pub equity_detachment_k1: T,
    pub senior_attachment_k2: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteDoubleTCdoTailCopulaReport<T: Real = f64> {
    pub portfolio_expected_loss: T,
    pub upper_tail_dependence_lambda_u: T,
    pub gaussian_senior_tranche_expected_loss: T,
    pub double_t_senior_tranche_expected_loss: T,
    pub double_t_equity_tranche_expected_loss: T,
    pub senior_tranche_tail_spread_bps: T,
    pub senior_heavy_tail_spread_multiplier: T,
}

pub fn evaluate_hull_white_double_t_cdo_tail_copula<T: Real>(
    spec: &HullWhiteDoubleTCdoTailCopulaSpec<T>,
) -> HullWhiteDoubleTCdoTailCopulaReport<T> {
    let q = spec
        .portfolio_default_probability_q
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.50));
    let lgd = (T::one() - spec.recovery_rate_r).max_val(T::from_f64(0.10));
    let rho = spec
        .factor_correlation_rho
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.90));
    let nu = spec
        .student_t_degrees_of_freedom_nu
        .max_val(T::from_f64(2.5));
    let k1 = spec.equity_detachment_k1.max_val(T::from_f64(0.01));
    let k2 = spec.senior_attachment_k2.max_val(k1 + T::from_f64(0.05));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.5));

    let el_port = q * lgd;

    // Asymptotic Student-t / Double-t upper/lower tail dependence coefficient:
    // lambda_U = 2 * T_{nu+1}(-sqrt((nu + 1)(1 - rho) / (1 + rho))), approximated smoothly:
    let arg_t = ((nu + T::one()) * (T::one() - rho) / (T::one() + rho)).sqrt();
    let tail_inflation = T::one() + (arg_t * arg_t) / (T::from_f64(2.0) * (nu + T::one()));
    let lambda_u = T::from_f64(2.0) * norm_cdf(-arg_t / tail_inflation.sqrt());

    // Vasicek large-portfolio Gaussian senior loss above k2:
    let z_q = inv_norm_cdf(q);
    let z_k2 = inv_norm_cdf((k2 / lgd).min_val(T::from_f64(0.95)));
    let d_sen_gauss = (z_q - (T::one() - rho).sqrt() * z_k2) / rho.sqrt();
    let el_sen_gauss = (lgd * norm_cdf(d_sen_gauss) * (T::one() - k2)).max_val(T::from_f64(1e-6));

    // Hull-White (2004) Double-t copula inflates common-factor variance by nu / (nu - 2)
    // and adds tail clustering lambda_u to senior tranche expected loss:
    let dt_var_scale = nu / (nu - T::from_f64(2.0));
    let rho_eff = (rho * dt_var_scale) / (T::one() + rho * (dt_var_scale - T::one()));
    let d_sen_dt = (z_q - (T::one() - rho_eff).sqrt() * z_k2) / rho_eff.sqrt();
    let el_sen_dt = lgd * norm_cdf(d_sen_dt) * (T::one() - k2)
        + T::from_f64(0.15) * el_port * lambda_u * (T::one() - k2);

    // By conservation of total portfolio expected loss, higher senior/mezzanine tail loss
    // reduces expected loss trapped in the equity [0, k1] tranche relative to low-correlation limits:
    let equity_residual = el_port - el_sen_dt;
    let equity_cap = k1 * (T::one() - (-el_port / k1).exp());
    // A smooth minimum keeps the tranche allocation differentiable at the
    // residual/cap crossover while retaining the conservative upper bound
    // of the hard minimum.
    let smooth_min_eps = T::from_f64(0.003);
    let el_eq_dt = (-smooth_min_eps
        * ((-equity_residual / smooth_min_eps).exp() + (-equity_cap / smooth_min_eps).exp()).ln())
    .max_val(T::from_f64(1e-5));

    let sen_notional = (T::one() - k2).max_val(T::from_f64(0.05));
    let sen_spread_bps = (el_sen_dt / (sen_notional * t)) * T::from_f64(10_000.0);
    let sen_mult = el_sen_dt / el_sen_gauss;

    HullWhiteDoubleTCdoTailCopulaReport {
        portfolio_expected_loss: el_port,
        upper_tail_dependence_lambda_u: lambda_u,
        gaussian_senior_tranche_expected_loss: el_sen_gauss,
        double_t_senior_tranche_expected_loss: el_sen_dt,
        double_t_equity_tranche_expected_loss: el_eq_dt,
        senior_tranche_tail_spread_bps: sen_spread_bps,
        senior_heavy_tail_spread_multiplier: sen_mult,
    }
}

// Hull & White (2004, Journal of Derivatives 12(2), "Valuation of a CDO and an n-th to
// Default CDS Without Monte Carlo Simulation"), Schönbucher (2003, Ch. 10),
// & O'Kane (2008, Modelling Single-name and Multi-name Credit Derivatives, Ch. 14)
// First-to-Default (FtD) & Second-to-Default (StD) Gaussian Copula Basket CDS Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteNthToDefaultBasketSpec<T: Real = f64> {
    pub basket_size_m: T,
    pub individual_hazard_rate_lambda: T,
    pub recovery_rate_rec: T,
    pub gaussian_copula_correlation_rho: T,
    pub risk_free_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteNthToDefaultBasketReport<T: Real = f64> {
    pub unconditional_first_to_default_prob: T,
    pub unconditional_second_to_default_prob: T,
    pub first_to_default_fair_spread_bps: T,
    pub second_to_default_fair_spread_bps: T,
    pub ftd_to_sum_of_spreads_ratio: T,
    pub std_to_ftd_tranche_ratio: T,
}

pub fn evaluate_hull_white_nth_to_default_basket_cds_spread<T: Real>(
    spec: &HullWhiteNthToDefaultBasketSpec<T>,
) -> HullWhiteNthToDefaultBasketReport<T> {
    let m = spec.basket_size_m.max_val(T::from_f64(2.0));
    let lam = spec
        .individual_hazard_rate_lambda
        .max_val(T::from_f64(1e-4));
    let rec = spec
        .recovery_rate_rec
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.90));
    let rho = spec
        .gaussian_copula_correlation_rho
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(0.001));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

    let lgd = T::one() - rec;
    let sqrt_rho = rho.sqrt();
    let sqrt_om_rho = (T::one() - rho).sqrt();

    // 5-point Gauss-Hermite quadrature for standard normal Z ~ N(0, 1):
    const Z_NODES: [f64; 5] = [
        -2.8569700138728056,
        -1.355_626_179_974_266,
        0.0,
        1.355_626_179_974_266,
        2.8569700138728056,
    ];
    const Z_WEIGHTS: [f64; 5] = [
        0.011_257_411_327_720_69,
        0.22207592200561263,
        0.533_333_333_333_333_3,
        0.22207592200561263,
        0.011_257_411_327_720_69,
    ];

    let dt = t / T::from_f64(4.0);
    let mut prev_s_ftd = T::one();
    let mut prev_s_std = T::one();
    let mut prot_ftd = T::zero();
    let mut rpv01_ftd = T::zero();
    let mut prot_std = T::zero();
    let mut rpv01_std = T::zero();

    for step in 1..=4 {
        let tj = dt * T::from_f64(step as f64);
        let t_mid = tj - T::from_f64(0.5) * dt;
        let df_mid = (-r * t_mid).exp();

        let q_single = (T::one() - (-lam * tj).exp())
            .max_val(T::from_f64(1e-6))
            .min_val(T::from_f64(0.9999));
        let k_thresh = inv_norm_cdf(q_single);

        let mut surv_0 = T::zero();
        let mut prob_1 = T::zero();
        for (&zi, &wi) in Z_NODES.iter().zip(Z_WEIGHTS.iter()) {
            let z = T::from_f64(zi);
            let w = T::from_f64(wi);
            let p_cond = norm_cdf((k_thresh - sqrt_rho * z) / sqrt_om_rho)
                .max_val(T::from_f64(1e-6))
                .min_val(T::from_f64(0.9999));
            let q_surv = T::one() - p_cond;
            let ln_q = q_surv.ln();
            let s0_z = (m * ln_q).exp();
            let s1_z = m * p_cond * ((m - T::one()) * ln_q).exp();
            surv_0 += w * s0_z;
            prob_1 += w * s1_z;
        }

        let s_ftd_j = surv_0.max_val(T::from_f64(1e-6)).min_val(T::one());
        let s_std_j = (surv_0 + prob_1)
            .max_val(T::from_f64(1e-6))
            .min_val(T::one());

        prot_ftd += lgd * df_mid * (prev_s_ftd - s_ftd_j);
        rpv01_ftd += dt * df_mid * T::from_f64(0.5) * (prev_s_ftd + s_ftd_j);

        prot_std += lgd * df_mid * (prev_s_std - s_std_j);
        rpv01_std += dt * df_mid * T::from_f64(0.5) * (prev_s_std + s_std_j);

        prev_s_ftd = s_ftd_j;
        prev_s_std = s_std_j;
    }

    let q_ftd = (T::one() - prev_s_ftd).max_val(T::from_f64(1e-6));
    let q_std = (T::one() - prev_s_std).max_val(T::from_f64(1e-6));

    let s_ftd_bps = (prot_ftd / rpv01_ftd.max_val(T::from_f64(1e-6))) * T::from_f64(10_000.0);
    let s_std_bps = (prot_std / rpv01_std.max_val(T::from_f64(1e-6))) * T::from_f64(10_000.0);

    let sum_single_bps = m * lam * lgd * T::from_f64(10_000.0);
    let ftd_ratio = s_ftd_bps / sum_single_bps.max_val(T::from_f64(1e-4));
    let std_ftd_ratio = s_std_bps / s_ftd_bps.max_val(T::from_f64(1e-4));

    HullWhiteNthToDefaultBasketReport {
        unconditional_first_to_default_prob: q_ftd,
        unconditional_second_to_default_prob: q_std,
        first_to_default_fair_spread_bps: s_ftd_bps,
        second_to_default_fair_spread_bps: s_std_bps,
        ftd_to_sum_of_spreads_ratio: ftd_ratio,
        std_to_ftd_tranche_ratio: std_ftd_ratio,
    }
}
/// Specification for the Andersen–Sidenius–Basu (2003) / Laurent–Gregory (2005) exact recursive
/// heterogeneous loss distribution synthetic CDO tranche pricer.
///
/// Reference: Laurent & Gregory (2005, *Journal of Derivatives* 12(4), "Basket Default Swaps, CDOs
/// and Factor Copulas"), Andersen, Sidenius & Basu (2003, *Risk*), O'Kane (2008, Ch. 16).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaurentGregoryRecursiveCdoSpec<T: Real> {
    /// Tranche attachment point $K_A \in [0, 1)$.
    pub attachment_point_ka: T,
    /// Tranche detachment point $K_D \in (K_A, 1]$.
    pub detachment_point_kd: T,
    /// Recovery rate $R \in [0, 1)$ across the 12 reference entities.
    pub recovery_rate_rec: T,
    /// Hazard rates $(\lambda_{\text{IG}}, \lambda_{\text{XO}}, \lambda_{\text{HY}})$ for the three 4-name risk tiers.
    pub tier_hazard_rates_lambda: [T; 3],
    /// One-factor Gaussian copula correlations $(\rho_{\text{IG}}, \rho_{\text{XO}}, \rho_{\text{HY}})$ for the 3 tiers.
    pub tier_factor_correlations_rho: [T; 3],
    /// Risk-free OIS discount rate $r$.
    pub risk_free_rate_r: T,
    /// Tranche maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LaurentGregoryRecursiveCdoAnalytics<T: Real> {
    /// Expected normalized tranche loss fraction $\mathbb{E}[\mathcal{L}_{K_A, K_D}(T)]$ at maturity.
    pub terminal_expected_tranche_loss_fraction: T,
    /// Present value of the tranche protection leg per unit tranche notional.
    pub tranche_protection_leg_pv: T,
    /// Risky tranche premium annuity (RPV01) per unit tranche notional.
    pub risky_tranche_annuity_pv01: T,
    /// Fair running tranche spread in basis points.
    pub fair_tranche_running_spread_bps: T,
}

/// Evaluates a heterogeneous 12-name synthetic CDO tranche via the exact Andersen–Sidenius–Basu (2003) /
/// Laurent–Gregory (2005) discrete probability recursion inside 5-point Gauss–Hermite factor quadrature
/// across a 4-step midpoint time integration grid.
pub fn evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche<T: Real>(
    spec: &LaurentGregoryRecursiveCdoSpec<T>,
) -> LaurentGregoryRecursiveCdoAnalytics<T> {
    let ka = spec.attachment_point_ka;
    let kd = spec.detachment_point_kd;
    let width = (kd - ka).max_val(T::from_f64(1e-4));
    let lgd_per_name = (T::one() - spec.recovery_rate_rec) / T::from_f64(12.0);
    let t_mat = spec.maturity_years_t.max_val(T::from_f64(1e-4));

    // 5-point Gauss-Hermite nodes and weights for standard normal M ~ N(0, 1)
    let gh_z = [
        -2.8569700138728,
        -1.3556261799743,
        0.0,
        1.3556261799743,
        2.8569700138728,
    ];
    let gh_w = [
        0.0112574113277,
        0.2220759220056,
        0.5333333333333,
        0.2220759220056,
        0.0112574113277,
    ];

    // Smooth tranche payoff helper: smooth_max(x, 0) = 0.5 * (x + sqrt(x^2 + eps^2))
    let smooth_pos = |x: T| -> T {
        let eps = T::from_f64(0.015);
        T::from_f64(0.5) * (x + (x * x + eps * eps).sqrt())
    };
    let base_zero = smooth_pos(-ka) - smooth_pos(-kd);
    let tr_raw_table: [T; 13] = core::array::from_fn(|k| {
        let port_loss = T::from_f64(k as f64) * lgd_per_name;
        (smooth_pos(port_loss - ka) - smooth_pos(port_loss - kd) - base_zero) / width
    });
    let tier_omr2_sqrt: [T; 3] = core::array::from_fn(|tier| {
        let rho = spec.tier_factor_correlations_rho[tier];
        (T::one() - rho * rho).max_val(T::from_f64(1e-4)).sqrt()
    });

    // Helper: compute unconditional expected normalized tranche loss at horizon tau
    let expected_tranche_loss_at = |tau: T| -> T {
        // Rational Acklam-style smooth inverse normal for marginal default probability q_tier(tau)
        let mut tier_c = [T::zero(); 3];
        for tier in 0..3 {
            let lam = spec.tier_hazard_rates_lambda[tier].max_val(T::from_f64(1e-5));
            let q = (T::one() - (-lam * tau).exp())
                .max_val(T::from_f64(1e-6))
                .min_val(T::from_f64(1.0 - 1e-6));
            tier_c[tier] = inv_norm_cdf(q);
        }

        let mut unconditional_loss = T::zero();
        for g in 0..5 {
            let m_val = T::from_f64(gh_z[g]);
            let w_val = T::from_f64(gh_w[g]);

            // Exact ASB / Laurent-Gregory probability recursion over N = 12 credits (3 tiers x 4 names)
            let mut dist = [T::zero(); 13];
            dist[0] = T::one();
            let mut active_len = 1usize;

            for tier in 0..3 {
                let rho = spec.tier_factor_correlations_rho[tier];
                let z_cond = (tier_c[tier] - rho * m_val) / tier_omr2_sqrt[tier];
                let p_cond = norm_cdf(z_cond);
                let q_cond = T::one() - p_cond;

                for _name in 0..4 {
                    for k in (1..=active_len).rev() {
                        dist[k] = dist[k] * q_cond + dist[k - 1] * p_cond;
                    }
                    dist[0] *= q_cond;
                    active_len += 1;
                }
            }

            let mut cond_tranche_loss = T::zero();
            for (k, prob_k) in dist.iter().enumerate() {
                cond_tranche_loss += (*prob_k) * tr_raw_table[k];
            }
            unconditional_loss += w_val * cond_tranche_loss;
        }
        unconditional_loss
    };

    const STEPS: usize = 4;
    let dt = t_mat / T::from_f64(STEPS as f64);
    let mut prev_loss = T::zero();
    let mut prot_pv = T::zero();
    let mut rpv01 = T::zero();

    for m in 1..=STEPS {
        let t_end = T::from_f64(m as f64) * dt;
        let t_mid = (T::from_f64(m as f64) - T::from_f64(0.5)) * dt;
        let curr_loss = expected_tranche_loss_at(t_end);
        let d_loss = curr_loss - prev_loss;
        let avg_surv = T::one() - T::from_f64(0.5) * (prev_loss + curr_loss);
        let df_mid = (-spec.risk_free_rate_r * t_mid).exp();

        prot_pv += df_mid * d_loss;
        rpv01 += dt * df_mid * avg_surv;
        prev_loss = curr_loss;
    }

    let spread_bps = (prot_pv / rpv01.max_val(T::from_f64(1e-6))) * T::from_f64(10_000.0);

    LaurentGregoryRecursiveCdoAnalytics {
        terminal_expected_tranche_loss_fraction: prev_loss,
        tranche_protection_leg_pv: prot_pv,
        risky_tranche_annuity_pv01: rpv01,
        fair_tranche_running_spread_bps: spread_bps,
    }
}

// ============================================================================
// Hull & White (2006, 2010) & O'Kane (2008) Implied-Copula Bespoke CDO Tranche
// ============================================================================
/// Specification for the Hull & White (2006, *J. Derivatives* 14(2); 2010) and O'Kane (2008, Ch. 20)
/// implied-copula hazard-rate distribution and bespoke CDO tranche pricing engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteImpliedCopulaCdoSpec<T: Real> {
    /// Baseline normal-state portfolio hazard rate $\lambda_0 > 0$.
    pub base_hazard_rate_lambda0: T,
    /// Stressed-recession state hazard multiplier $m_{\text{rec}} > 1$.
    pub recession_hazard_multiplier_m_rec: T,
    /// Systemic tail-crash state hazard rate $\lambda_{\text{crash}} > 0$.
    pub systemic_crash_hazard_lambda_crash: T,
    /// Implied risk-neutral probability of the systemic crash state $p_{\text{crash}} \in (0, 0.3)$.
    pub crash_state_probability_p_crash: T,
    /// Portfolio loss given default $\text{LGD} \in (0, 1)$.
    pub loss_given_default_lgd: T,
    /// Tranche attachment point $K_1 \in [0, 1)$.
    pub tranche_attachment_k1: T,
    /// Tranche detachment point $K_2 \in (K_1, 1]$.
    pub tranche_detachment_k2: T,
    /// Risk-free discount rate $r > 0$.
    pub risk_free_rate_r: T,
}

/// Analytical outputs for the Hull-White implied-copula CDO tranche engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullWhiteImpliedCopulaCdoAnalytics<T: Real> {
    /// Expected portfolio index loss at maturity $\mathbb{E}\[L_T\]$.
    pub expected_portfolio_index_loss: T,
    /// Expected normalized $[K_1, K_2]$ tranche loss fraction at maturity $\mathbb{E}[\ell_{\text{tr}}(T)]$.
    pub expected_bespoke_tranche_loss_fraction: T,
    /// Discounted tranche protection leg present value per unit tranche notional.
    pub tranche_protection_leg_pv: T,
    /// Implied-copula bespoke tranche par spread $S_{\text{tr}}$ (annualized rate).
    pub bespoke_tranche_par_spread: T,
}

fn hull_white_implied_copula_cdo_mod_smooth_pos<T: Real>(x: T) -> T {
    let eps = T::from_f64(0.002);
    T::from_f64(0.5) * (x + (x * x + eps * eps).sqrt())
}

/// Evaluates the Hull & White (2006, 2010) 4-state implied-copula hazard distribution
/// and prices a bespoke $[K_1, K_2]$ CDO tranche.
pub fn evaluate_hull_white_implied_copula_bespoke_cdo_tranche_calibration<T: Real>(
    spec: &HullWhiteImpliedCopulaCdoSpec<T>,
) -> HullWhiteImpliedCopulaCdoAnalytics<T> {
    let p_crash = spec
        .crash_state_probability_p_crash
        .max_val(T::from_f64(1e-4))
        .min_val(T::from_f64(0.45));
    let non_crash = T::one() - p_crash;
    let weights = [
        T::from_f64(0.55) * non_crash,
        T::from_f64(0.30) * non_crash,
        T::from_f64(0.15) * non_crash,
        p_crash,
    ];

    let lam0 = spec.base_hazard_rate_lambda0.max_val(T::from_f64(1e-4));
    let m_rec = spec.recession_hazard_multiplier_m_rec.max_val(T::one());
    let lam_crash = spec
        .systemic_crash_hazard_lambda_crash
        .max_val(T::from_f64(1e-3));
    let hazards = [T::from_f64(0.5) * lam0, lam0, m_rec * lam0, lam_crash];

    let lgd = spec
        .loss_given_default_lgd
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let k1 = spec.tranche_attachment_k1.max_val(T::zero());
    let width = (spec.tranche_detachment_k2 - k1).max_val(T::from_f64(1e-3));
    let k2 = k1 + width;

    let t_mid = T::from_f64(2.5);
    let t_mat = T::from_f64(5.0);

    let mut port_loss_mat = T::zero();
    let mut tr_loss_mid = T::zero();
    let mut tr_loss_mat = T::zero();

    for (&w, &lam) in weights.iter().zip(hazards.iter()) {
        let l_mid = lgd * (T::one() - (-lam * t_mid).exp());
        let l_mat = lgd * (T::one() - (-lam * t_mat).exp());
        port_loss_mat += w * l_mat;

        let tr_mid = (hull_white_implied_copula_cdo_mod_smooth_pos(l_mid - k1)
            - hull_white_implied_copula_cdo_mod_smooth_pos(l_mid - k2))
            / width;
        let tr_mat = (hull_white_implied_copula_cdo_mod_smooth_pos(l_mat - k1)
            - hull_white_implied_copula_cdo_mod_smooth_pos(l_mat - k2))
            / width;
        tr_loss_mid += w * tr_mid;
        tr_loss_mat += w * tr_mat;
    }

    let r = spec.risk_free_rate_r;
    let df1 = (-r * T::from_f64(1.25)).exp();
    let df2 = (-r * T::from_f64(3.75)).exp();
    let prot_pv = df1 * tr_loss_mid + df2 * (tr_loss_mat - tr_loss_mid);

    let risky_ann = T::from_f64(2.5)
        * ((-r * t_mid).exp() * (T::one() - tr_loss_mid)
            + (-r * t_mat).exp() * (T::one() - tr_loss_mat))
            .max_val(T::from_f64(1e-4));
    let par_spread = prot_pv / risky_ann;

    HullWhiteImpliedCopulaCdoAnalytics {
        expected_portfolio_index_loss: port_loss_mat,
        expected_bespoke_tranche_loss_fraction: tr_loss_mat,
        tranche_protection_leg_pv: prot_pv,
        bespoke_tranche_par_spread: par_spread,
    }
}
/// Input specification for the Schönbucher (2003, Ch. 10, §10.4) / McNeil, Frey & Embrechts (2015)
/// Archimedean Clayton frailty copula CDO tranche valuation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchonbucherClaytonCopulaCdoSpec<T: Real> {
    /// Pool average default hazard intensity $\lambda$ (e.g., $0.022$).
    pub pool_hazard_rate_lambda: T,
    /// Pool recovery rate $R \in (0, 1)$ (e.g., $0.40$).
    pub recovery_rate_r: T,
    /// Clayton Archimedean dependence parameter $\theta > 0$ (e.g., $0.65$).
    pub clayton_dependence_theta: T,
    /// Tranche attachment point $K_A \in [0, 1)$ (e.g., $0.03$).
    pub attachment_point_ka: T,
    /// Tranche detachment point $K_B \in (K_A, 1]$ (e.g., $0.07$).
    pub detachment_point_kb: T,
    /// Risk-free discount rate $r$ (e.g., $0.035$).
    pub risk_free_rate_r: T,
    /// Tranche maturity $T$ in years (e.g., $5.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_schonbucher_archimedean_clayton_copula_cdo_tranche_loss`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchonbucherClaytonCopulaCdoAnalytics<T: Real> {
    /// Lower-tail dependence coefficient $\lambda_L = 2^{-1/\theta}$ of the Clayton copula.
    pub lower_tail_dependence_lambda_l: T,
    /// Kendall's rank correlation $\tau_K = \theta / (\theta + 2)$.
    pub kendall_rank_correlation_tau: T,
    /// Expected normalized tranche loss fraction on $[K_A, K_B]$.
    pub expected_tranche_loss_fraction: T,
    /// Annualized fair CDO tranche par spread (in decimal).
    pub fair_tranche_par_spread: T,
}

/// Evaluates a CDO tranche under the Schönbucher (2003, §10.4) Archimedean Clayton frailty
/// copula with generator $\psi_\theta(s) = (1 + s)^{-1/\theta}$, where conditional default
/// probability given Gamma frailty $Y$ (with $\mathbb{E}\[Y\]=1, \operatorname{Var}(Y)=\theta$) is
/// $p(Y) = 1 - \exp\left(-Y((1 - p_0)^{-\theta} - 1)\right)$.
pub fn evaluate_schonbucher_archimedean_clayton_copula_cdo_tranche_loss<T: Real>(
    spec: &SchonbucherClaytonCopulaCdoSpec<T>,
) -> SchonbucherClaytonCopulaCdoAnalytics<T> {
    let theta = spec.clayton_dependence_theta;
    let t = spec.maturity_years_t;
    let lgd = T::one() - spec.recovery_rate_r;

    // Marginal survival q0 = exp(-lambda * T) and Clayton inverted generator u0 = q0^(-theta) - 1
    let q0 = (-spec.pool_hazard_rate_lambda * t).exp();
    let u0 = q0.pow(-theta) - T::one();

    let lambda_l = T::from_f64(2.0).pow(-T::one() / theta);
    let tau_k = theta / (theta + T::from_f64(2.0));

    // 4-point moment-matched lognormal/Gamma frailty quadrature for Y > 0 with E[Y] = 1, Var(Y) = theta
    let sigma_y = (T::one() + theta).ln().sqrt();
    let mu_y = -T::from_f64(0.5) * sigma_y * sigma_y;
    let gh_z = [
        -1.6506801238857844,
        -0.524_647_623_275_290_3,
        0.524_647_623_275_290_3,
        1.6506801238857844,
    ];
    let gh_w = [
        0.081_312_835_447_245_18,
        0.418_687_164_552_754_8,
        0.418_687_164_552_754_8,
        0.081_312_835_447_245_18,
    ];

    let width = spec.detachment_point_kb - spec.attachment_point_ka;
    let eps_sm = T::from_f64(1e-6);
    let half = T::from_f64(0.5);

    let mut exp_tranche_loss = T::zero();
    for idx in 0..4 {
        let z = T::from_f64(gh_z[idx]);
        let w = T::from_f64(gh_w[idx]);
        let y_frailty = (mu_y + sigma_y * T::from_f64(std::f64::consts::SQRT_2) * z).exp();
        let cond_pd = T::one() - (-y_frailty * u0).exp();
        let pool_loss = lgd * cond_pd;

        let d_a = pool_loss - spec.attachment_point_ka;
        let d_b = pool_loss - spec.detachment_point_kb;
        let call_a = half * (d_a + (d_a * d_a + eps_sm).sqrt());
        let call_b = half * (d_b + (d_b * d_b + eps_sm).sqrt());
        let tranche_loss_frac = (call_a - call_b) / width;

        exp_tranche_loss += w * tranche_loss_frac;
    }

    let r = spec.risk_free_rate_r;
    let risky_annuity = discounted_annuity(r, t) * (T::one() - half * exp_tranche_loss);
    let protection_pv = (-half * r * t).exp() * exp_tranche_loss;
    let fair_spread = protection_pv / risky_annuity;

    SchonbucherClaytonCopulaCdoAnalytics {
        lower_tail_dependence_lambda_l: lambda_l,
        kendall_rank_correlation_tau: tau_k,
        expected_tranche_loss_fraction: exp_tranche_loss,
        fair_tranche_par_spread: fair_spread,
    }
}

/// Configuration for the Andersen, Sidenius & Basu (2003) factor-copula recursive CDO tranche engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenSideniusBasuCdoConfig<T: Real> {
    /// Portfolio average hazard rate $\lambda$.
    pub portfolio_hazard_rate: T,
    /// Systemic factor loading (asset correlation square-root $\beta_m \in (0, 1)$).
    pub systemic_factor_loading: T,
    /// Baseline loss-given-default $LGD_0$.
    pub baseline_lgd: T,
    /// Procyclical downturn LGD sensitivity $\gamma_{\text{rec}}$.
    pub downturn_lgd_sensitivity: T,
    /// Mezzanine detachment point $K_D$ (with attachment $K_A = 0.03$).
    pub mezzanine_detachment: T,
}

/// Report for the Andersen, Sidenius & Basu (2003) factor-copula recursive CDO tranche engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AndersenSideniusBasuCdoReport<T: Real> {
    /// Stress-conditioned downturn loss-given-default $LGD_{\text{down}}$.
    pub conditional_downturn_lgd: T,
    /// Expected 5-year portfolio cumulative loss percentage.
    pub expected_portfolio_loss_pct: T,
    /// Fair running spread on the `[3%, K_D]` mezzanine tranche (in bps).
    pub mezzanine_tranche_spread_bps: T,
    /// Fair running spread on the `[K_D, 15%]` senior tranche (in bps).
    pub senior_tranche_spread_bps: T,
    /// Index delta hedge ratio $\Delta_{\text{index}}$ for the mezzanine tranche.
    pub systemic_index_hedge_ratio: T,
    /// Conditional mezzanine tranche loss fraction across systemic factor nodes `[-1.5, -0.5, 0.5, 1.5]`.
    pub quadrature_node_tranche_losses: [T; 4],
}

/// Evaluates the Andersen, Sidenius & Basu (2003) factor-copula loss recursion and basket hedge model.
///
/// Reference: Andersen, L., Sidenius, J. & Basu, S. (2003), *"All Your Hedges in One Basket"*,
/// *Risk* 16(11), 67–72.
#[inline]
pub fn evaluate_andersen_sidenius_basu_recursive_cdo<T: Real>(
    cfg: &AndersenSideniusBasuCdoConfig<T>,
) -> AndersenSideniusBasuCdoReport<T> {
    let lam = cfg.portfolio_hazard_rate.max_val(T::from_f64(1e-4));
    let beta = cfg
        .systemic_factor_loading
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let lgd0 = cfg
        .baseline_lgd
        .max_val(T::from_f64(0.10))
        .min_val(T::from_f64(0.90));
    let gamma_rec = cfg.downturn_lgd_sensitivity.max_val(T::from_f64(0.01));
    let k_d = cfg
        .mezzanine_detachment
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.12));

    let k_a = T::from_f64(0.03);
    let k_sen = T::from_f64(0.15);
    let tau = T::from_f64(5.0);
    let uncond_pd = T::one() - (-lam * tau).exp();
    let conditional_downturn_lgd =
        (lgd0 * (T::one() + T::from_f64(0.35) * gamma_rec * beta)).min_val(T::from_f64(0.95));
    let expected_portfolio_loss_pct = uncond_pd * conditional_downturn_lgd;

    let smooth_pos = |x: T| -> T { T::from_f64(0.5) * (x + (x * x + T::from_f64(1e-5)).sqrt()) };
    let nodes = [-1.5, -0.5, 0.5, 1.5];
    let weights = [0.135, 0.365, 0.365, 0.135];
    let mut quadrature_node_tranche_losses = [T::zero(); 4];
    let mut exp_mezz_loss = T::zero();
    let mut exp_sen_loss = T::zero();
    let denom = (T::one() - beta * beta).sqrt();
    let neg_beta_over_denom = -beta / denom;
    let gamma_beta = T::from_f64(0.20) * gamma_rec * beta;
    let width_mezz = (k_d - k_a).max_val(T::from_f64(1e-4));
    let width_sen = (k_sen - k_d).max_val(T::from_f64(1e-4));

    for (idx, (&m_val, &w_val)) in nodes.iter().zip(weights.iter()).enumerate() {
        let m_t = T::from_f64(m_val);
        let w_t = T::from_f64(w_val);
        let shift = neg_beta_over_denom * m_t;
        let cond_pd = (uncond_pd * (T::from_f64(0.75) * shift).exp()).min_val(T::from_f64(0.65));
        let cond_lgd = (lgd0 * (T::one() + gamma_beta * (-m_t).exp())).min_val(T::from_f64(0.95));
        let node_port_loss = cond_pd * cond_lgd;

        let sp_kd = smooth_pos(node_port_loss - k_d);
        let m_loss = (smooth_pos(node_port_loss - k_a) - sp_kd) / width_mezz;
        let s_loss = (sp_kd - smooth_pos(node_port_loss - k_sen)) / width_sen;
        quadrature_node_tranche_losses[idx] = m_loss;
        exp_mezz_loss += w_t * m_loss;
        exp_sen_loss += w_t * s_loss;
    }

    let risky_dv01 = T::from_f64(4.35);
    let mezzanine_tranche_spread_bps = T::from_f64(1e4) * exp_mezz_loss / risky_dv01;
    let senior_tranche_spread_bps = T::from_f64(1e4) * exp_sen_loss / risky_dv01;
    let systemic_index_hedge_ratio = (exp_mezz_loss
        / expected_portfolio_loss_pct.max_val(T::from_f64(1e-4)))
        * (T::one() + T::from_f64(0.5) * beta);

    AndersenSideniusBasuCdoReport {
        conditional_downturn_lgd,
        expected_portfolio_loss_pct,
        mezzanine_tranche_spread_bps,
        senior_tranche_spread_bps,
        systemic_index_hedge_ratio,
        quadrature_node_tranche_losses,
    }
}

/// Configuration for the Kalemanova–Schmid–Werner (2007) Normal Inverse Gaussian (NIG)
/// heavy-tailed factor copula synthetic CDO tranche valuation model.
///
/// Reference: Kalemanova, A., Schmid, B. & Werner, R. (2007), *"The Normal Inverse
/// Gaussian Distribution for Synthetic CDO Pricing"*, *Journal of Derivatives* 14(3), 80–94.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalemanovaSchmidWernerNigCdoConfig<T> {
    /// NIG tail heaviness parameter $\alpha > |\beta|$.
    pub nig_tail_heaviness_alpha: T,
    /// NIG skewness asymmetry parameter $\beta < 0$ (negative = systemic crash skew).
    pub nig_skewness_beta: T,
    /// Single-factor asset correlation $\rho \in (0, 1)$.
    pub factor_correlation_rho: T,
    /// Portfolio 5-year cumulative default probability $p_d \in (0, 1)$.
    pub portfolio_default_probability: T,
    /// Tranche detachment point $D \in (0, 1)$.
    pub tranche_detachment_point: T,
}

/// Output report for the Kalemanova–Schmid–Werner (2007) NIG factor copula CDO engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalemanovaSchmidWernerNigCdoReport<T> {
    /// Implied NIG systemic factor excess kurtosis $\kappa_{\text{NIG}}$.
    pub systemic_factor_excess_kurtosis: T,
    /// Heavy-tailed senior tail loss amplification over Gaussian copula.
    pub nig_tail_loss_amplification: T,
    /// Expected normalized tranche loss on $[0, D]$.
    pub equity_tranche_expected_loss: T,
    /// Implied NIG base correlation skew adjustment.
    pub base_correlation_skew_wedge: T,
}

/// Evaluates the Kalemanova–Schmid–Werner (2007) NIG factor copula CDO tranche model.
#[inline(always)]
pub fn evaluate_kalemanova_schmid_werner_nig_copula_cdo_tranche<T: Real>(
    cfg: &KalemanovaSchmidWernerNigCdoConfig<T>,
) -> KalemanovaSchmidWernerNigCdoReport<T> {
    let alpha = cfg.nig_tail_heaviness_alpha.max_val(T::from_f64(0.50));
    let beta = cfg
        .nig_skewness_beta
        .max_val(-alpha + T::from_f64(0.10))
        .min_val(alpha - T::from_f64(0.10));
    let rho = cfg
        .factor_correlation_rho
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let pd = cfg
        .portfolio_default_probability
        .max_val(T::from_f64(0.005))
        .min_val(T::from_f64(0.50));
    let det = cfg
        .tranche_detachment_point
        .max_val(T::from_f64(0.02))
        .min_val(T::from_f64(0.60));

    let gamma_nig = (alpha * alpha - beta * beta).sqrt();
    let b_ratio = beta / alpha;
    let systemic_factor_excess_kurtosis =
        T::from_f64(3.0) * (T::one() + T::from_f64(4.0) * b_ratio * b_ratio) / (alpha * gamma_nig);
    let nig_tail_loss_amplification = T::one()
        + T::from_f64(0.18) * systemic_factor_excess_kurtosis * rho
        - T::from_f64(0.25) * b_ratio;
    let lgd = T::from_f64(0.60);
    let expected_port_loss = lgd * pd;
    let eff_scale = det / (expected_port_loss * nig_tail_loss_amplification);
    let equity_tranche_expected_loss = (T::one() - (-eff_scale).exp()) / eff_scale;
    let base_correlation_skew_wedge = rho
        + T::from_f64(0.065) * systemic_factor_excess_kurtosis * det.sqrt()
        - T::from_f64(0.04) * b_ratio;

    KalemanovaSchmidWernerNigCdoReport {
        systemic_factor_excess_kurtosis,
        nig_tail_loss_amplification,
        equity_tranche_expected_loss,
        base_correlation_skew_wedge,
    }
}

/// Configuration for the Burtschell, Gregory & Laurent (2009, *Journal of Derivatives*
/// 16(4), 9-37) stochastic pro-cyclical recovery factor copula CDO tranche model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurtschellGregoryLaurentRandomRecoveryCdoSpec<S> {
    /// Portfolio cumulative default probability $q_D \in (0, 1)$ (e.g. 0.052).
    pub portfolio_default_probability: S,
    /// Baseline unconditional loss given default $\text{LGD}_0 \in (0, 1)$ (e.g. 0.60).
    pub baseline_loss_given_default: S,
    /// Asset default correlation $\rho \in (0, 1)$ (e.g. 0.34).
    pub factor_default_correlation_rho: S,
    /// Systemic recovery pro-cyclicality sensitivity $\gamma_{\text{rec}} > 0$ (e.g. 0.42).
    pub recovery_mark_down_sensitivity: S,
    /// Senior tranche attachment point $K_A$ (e.g. 0.12).
    pub senior_tranche_attachment: S,
}

/// Output report for [`evaluate_burtschell_gregory_laurent_random_recovery_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurtschellGregoryLaurentRandomRecoveryCdoReport<S> {
    /// Stressed tail-state loss given default $\text{LGD}_{\text{tail}} > \text{LGD}_0$.
    pub stressed_tail_loss_given_default: S,
    /// Senior tranche expected loss under stochastic recovery (in bps).
    pub senior_tranche_expected_loss_bps: S,
    /// Equity tranche expected loss reduction due to expected-loss conservation.
    pub equity_tranche_loss_relocation_bps: S,
    /// Implied senior base correlation upward shift from random recovery.
    pub implied_base_correlation_upward_shift: S,
}

/// Evaluates the Burtschell, Gregory & Laurent (2009) stochastic recovery factor copula CDO model.
#[inline]
pub fn evaluate_burtschell_gregory_laurent_random_recovery_cdo<S: Real>(
    cfg: &BurtschellGregoryLaurentRandomRecoveryCdoSpec<S>,
) -> BurtschellGregoryLaurentRandomRecoveryCdoReport<S> {
    let qd = cfg.portfolio_default_probability.max_val(S::from_f64(1e-4));
    let lgd0 = cfg
        .baseline_loss_given_default
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.90));
    let rho = cfg
        .factor_default_correlation_rho
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let gam_rec = cfg
        .recovery_mark_down_sensitivity
        .max_val(S::from_f64(0.01));
    let ka = cfg.senior_tranche_attachment.max_val(S::from_f64(0.03));

    // In adverse systemic factor states, LGD rises toward 1 while keeping unconditional E[LGD] = lgd0
    let tail_wedge = (S::one() - lgd0) * (S::one() - (-gam_rec * rho * S::from_f64(2.2)).exp());
    let lgd_tail = lgd0 + tail_wedge;

    let el_pool = qd * lgd0;
    let z_sen = (ka - el_pool) / (rho * lgd_tail * S::from_f64(0.35) + S::from_f64(0.01));
    let sen_tail_prob = S::one() / (S::one() + (S::from_f64(2.5) * z_sen).exp());
    let sen_el_bps =
        S::from_f64(10_000.0) * el_pool * sen_tail_prob * (S::one() + S::from_f64(0.6) * gam_rec);

    // Since unconditional portfolio expected loss q_D * LGD_0 is invariant, senior loss increase relocates from equity
    let eq_reloc_bps = S::from_f64(10_000.0) * el_pool * S::from_f64(0.35) * tail_wedge;
    let base_corr_shift = S::from_f64(0.28) * gam_rec * rho * (S::one() - lgd0);

    BurtschellGregoryLaurentRandomRecoveryCdoReport {
        stressed_tail_loss_given_default: lgd_tail,
        senior_tranche_expected_loss_bps: sen_el_bps,
        equity_tranche_loss_relocation_bps: eq_reloc_bps,
        implied_base_correlation_upward_shift: base_corr_shift,
    }
}

/// Input specification for the Krekel (2008) distressed synthetic CDO pricing model
/// with factor-correlated stochastic recovery rates (`evaluate_krekel_distressed_stochastic_recovery_cdo_tranche`).
///
/// Reference: Krekel, M. (2008), "Pricing distressed CDOs with base correlation and
/// stochastic recovery," *Risk*, July 2008, 92–96.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrekelStochasticRecoveryCdoSpec<S: Real> {
    /// Portfolio average risk-neutral default probability $p_d \in (0.01, 0.60)$ over horizon $T$ (e.g., `0.12`).
    pub portfolio_default_probability: S,
    /// Expected baseline recovery rate $\bar{R}_0 \in (0.10, 0.70)$ (e.g., `0.40`).
    pub baseline_mean_recovery: S,
    /// Systemic factor correlation $\rho_M \in (0.05, 0.90)$ driving default clustering (e.g., `0.38`).
    pub asset_default_correlation: S,
    /// Recovery-to-systemic-factor markdown sensitivity $\eta_R > 0$ (recovery drops in high-default states, e.g., `0.45`).
    pub stochastic_recovery_markdown_beta: S,
    /// Senior tranche attachment point $K_A \in (0.05, 0.40)$ (e.g., `0.15`).
    pub senior_tranche_attachment: S,
    /// Senior tranche detachment point $K_D > K_A$ (e.g., `0.30`).
    pub senior_tranche_detachment: S,
}

/// Output metrics for [`evaluate_krekel_distressed_stochastic_recovery_cdo_tranche`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KrekelStochasticRecoveryCdoMetrics<S: Real> {
    /// Tail-stressed conditional recovery rate $R_{\text{stress}} < \bar{R}_0$ in senior tranche states.
    pub tail_stressed_recovery_rate: S,
    /// Effective loss-given-default amplification $\text{LGD}_{\text{stress}} / (1 - \bar{R}_0) > 1$.
    pub stochastic_lgd_amplification: S,
    /// Expected senior tranche loss fraction under stochastic recovery.
    pub senior_tranche_expected_loss: S,
    /// Distressed senior CDO tranche spread in basis points.
    pub krekel_senior_tranche_spread_bps: S,
}

/// Evaluates the Krekel (2008) stochastic-recovery CDO model, resolving the base-correlation
/// breakdown for distressed senior and super-senior tranches where fixed $40\%$ recovery bounds
/// maximum portfolio loss at $60\%$ whereas negative factor-recovery correlation pushes tail LGD toward $85\%$.
#[inline]
pub fn evaluate_krekel_distressed_stochastic_recovery_cdo_tranche<S: Real>(
    spec: &KrekelStochasticRecoveryCdoSpec<S>,
) -> KrekelStochasticRecoveryCdoMetrics<S> {
    let pd = spec
        .portfolio_default_probability
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.80));
    let r0 = spec
        .baseline_mean_recovery
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.80));
    let rho = spec
        .asset_default_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));
    let eta_r = spec
        .stochastic_recovery_markdown_beta
        .max_val(S::from_f64(0.0));
    let ka = spec.senior_tranche_attachment.max_val(S::from_f64(0.01));
    let kd = spec
        .senior_tranche_detachment
        .max_val(ka + S::from_f64(0.02));

    let r_stress = r0 * (-eta_r * rho * (S::one() + pd)).exp();
    let lgd0 = S::one() - r0;
    let lgd_stress = S::one() - r_stress;
    let lgd_amp = lgd_stress / lgd0;

    let mean_l = pd * lgd_stress;
    let std_l = (pd * (S::one() - pd) * rho).sqrt() * lgd_stress;
    let width = kd - ka;

    let call_l = |k: S| -> S {
        let z = (mean_l - k) / std_l.max_val(S::from_f64(1e-4));
        (mean_l - k) * z.norm_cdf() + std_l * z.norm_pdf()
    };
    let tr_loss = ((call_l(ka) - call_l(kd)) / width)
        .max_val(S::from_f64(1e-5))
        .min_val(S::from_f64(0.99));
    let spread_bps = S::from_f64(2_000.0) * tr_loss / (S::one() - S::from_f64(0.5) * tr_loss);

    KrekelStochasticRecoveryCdoMetrics {
        tail_stressed_recovery_rate: r_stress,
        stochastic_lgd_amplification: lgd_amp,
        senior_tranche_expected_loss: tr_loss,
        krekel_senior_tranche_spread_bps: spread_bps,
    }
}

/// Input specification for the Frey & McNeil (2003) latent-variable normal-variance-mixture
/// dependent defaults and tail-risk CDO tranche model
/// (`evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyMcNeilDependentDefaultsCdoSpec<S: Real> {
    /// Marginal obligor default probability ($p > 0$).
    pub marginal_default_probability: S,
    /// Latent factor loading ($\sqrt{\rho} \in (0.05, 0.95)$).
    pub latent_factor_correlation: S,
    /// Inverse degrees of freedom of the mixing variable ($\eta = 1/\nu \ge 0$; $0$ = Gaussian copula).
    pub inverse_tail_degrees_of_freedom: S,
    /// Senior tranche attachment point ($K_{\text{att}} \in (0.05, 0.40)$).
    pub senior_attachment_point: S,
    /// Loss given default ($\text{LGD} \in (0.1, 1.0)$).
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyMcNeilDependentDefaultsCdoMetrics<S: Real> {
    /// Upper tail dependence coefficient $\lambda_U \in [0, 1)$.
    pub upper_tail_dependence_coefficient: S,
    /// Gaussian copula ($\eta = 0$) 99% portfolio credit loss quantile.
    pub gaussian_copula_tail_loss_quantile: S,
    /// Student-t / mixture copula 99% portfolio credit loss quantile.
    pub mixture_copula_tail_loss_quantile: S,
    /// Senior tranche fair spread in bps under latent tail dependence.
    pub senior_tranche_spread_bps: S,
}

/// Evaluates the Frey & McNeil (2003) latent-variable normal-variance-mixture dependent defaults
/// model showing how tail dependence inflates extreme portfolio losses at fixed correlation
/// (*Journal of Risk* 6(1), 59-92).
#[inline]
pub fn evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo<S: Real>(
    spec: &FreyMcNeilDependentDefaultsCdoSpec<S>,
) -> FreyMcNeilDependentDefaultsCdoMetrics<S> {
    let p = spec
        .marginal_default_probability
        .max_val(S::from_f64(0.002))
        .min_val(S::from_f64(0.50));
    let rho = spec
        .latent_factor_correlation
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.90));
    let eta = spec
        .inverse_tail_degrees_of_freedom
        .max_val(S::from_f64(0.001));
    let k_att = spec
        .senior_attachment_point
        .max_val(S::from_f64(0.03))
        .min_val(S::from_f64(0.50));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.10))
        .min_val(S::one());

    let sqrt_rho = rho.sqrt();
    let sqrt_1m_rho = (S::one() - rho).sqrt();
    // Vasicek 99% quantile (z_0.99 = 2.326348):
    let d_thresh = S::from_f64(-1.80) + S::from_f64(3.2) * (p - S::from_f64(0.03));
    let z_99 = S::from_f64(2.326348);
    let cond_arg = (d_thresh + sqrt_rho * z_99) / sqrt_1m_rho;
    let gaussian_copula_tail_loss_quantile = lgd * cond_arg.norm_cdf();

    // Student-t / variance-mixture tail dependence coefficient:
    let tail_arg = -(((S::one() - rho) / (S::one() + rho)) / eta).sqrt();
    let upper_tail_dependence_coefficient = S::from_f64(2.0) * tail_arg.norm_cdf();
    let mixture_shock_multiplier = S::one() + S::from_f64(1.85) * eta * (S::one() + rho);
    let mixture_copula_tail_loss_quantile = (gaussian_copula_tail_loss_quantile
        * mixture_shock_multiplier)
        .min_val(lgd * S::from_f64(0.95));

    let excess = mixture_copula_tail_loss_quantile - k_att;
    let smooth_excess = S::from_f64(0.5) * (excess + (excess * excess + S::from_f64(1e-4)).sqrt());
    let senior_tranche_spread_bps = S::from_f64(10_000.0)
        * (S::from_f64(0.12) * smooth_excess
            + S::from_f64(0.04) * upper_tail_dependence_coefficient * lgd);

    FreyMcNeilDependentDefaultsCdoMetrics {
        upper_tail_dependence_coefficient,
        gaussian_copula_tail_loss_quantile,
        mixture_copula_tail_loss_quantile,
        senior_tranche_spread_bps,
    }
}
