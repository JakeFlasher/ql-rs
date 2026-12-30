//! Exact loss recursion, synthetic CDO tranche valuation, k-th-to-default
//! credit baskets, and factor, tail, Archimedean, and stochastic-recovery
//! copula models.

use super::lhp_and_base_corr::normal_hermite_32;
use crate::bespoke_copula::{
    gaussian_factor_quad_nodes, rank_density, rank_probabilities, split_normal_nodes,
};
use crate::cds_option::unit_spread;
use ql_ad::{Real, ScaledJetCoeff as Coeff};
use ql_math::{
    bivariate_normal_cdf, inv_norm_cdf,
    quadrature::{GaussLegendreRule, gauss_legendre},
};
use std::collections::TryReserveError;

// Near independence differentiating sqrt(rho) twice loses the curvature.
// Integrate the Mehler expansion through rho^5 (GH6 is exact through z^11).
const COEFFICIENTS: usize = 11;
type Series<T> = [T; COEFFICIENTS];
fn coefficients<T: Real>(pair: Point<T>, z: f64) -> Series<T> {
    let a = threshold(pair);
    let mut c = [T::zero(); COEFFICIENTS];
    c[0] = pair[0];
    if a.val().is_finite() {
        let mut scale = -a.norm_pdf();
        let (mut h0, mut h) = (T::zero(), T::one());
        let (mut z0, mut hz) = (1., z);
        for (i, term) in c.iter_mut().enumerate().skip(1) {
            let n = i as f64;
            scale = scale / n;
            *term = scale * h * hz;
            (h0, h) = (h, a * h - h0 * (n - 1.));
            (z0, hz) = (hz, z * hz - z0 * n);
        }
    }
    c
}
fn add_product<T: Real>(a: Series<T>, b: Series<T>, c: Series<T>) -> Series<T> {
    core::array::from_fn(|n| (0..=n).fold(c[n], |sum, k| sum + a[k] * b[n - k]))
}
fn complement<T: Real>(p: Series<T>, survival: T) -> Series<T> {
    let mut q = p.map(|x| -x);
    q[0] = survival;
    q
}
fn small_correlation<T: Real>(rho: T, n: usize) -> bool {
    // Keep the expansion well inside the covariance matrix's closest
    // singularity at -1/(n-1), including for large pools.
    rho.val() * n as f64 <= 1e-4
}
fn series_term<T: Real>(rho: T, c: &Series<T>) -> T {
    (2..COEFFICIENTS)
        .step_by(2)
        .rev()
        .fold(T::zero(), |v, j| (v + c[j]) * rho)
}
fn normal_moments() -> impl Iterator<Item = (f64, f64)> {
    static GH: std::sync::LazyLock<ql_math::GaussianQuadratureRule> =
        std::sync::LazyLock::new(|| {
            ql_math::probabilist_gauss_hermite(6).expect("six-node Gauss-Hermite")
        });
    GH.nodes().iter().copied().zip(GH.weights().iter().copied())
}

// Each marginal carries [default, survival]. Both entries can remain
// informative in different names of one portfolio.
type Point<T> = [T; 2];
fn point<T: Real>(p: T) -> Point<T> {
    [p, T::one() - p]
}
fn hazard_point<T: Real>(h: T) -> Point<T> {
    [-(-h).exp_m1(), (-h).exp()]
}
fn threshold<T: Real>([p, q]: Point<T>) -> T {
    if p.val() < q.val() {
        inv_norm_cdf(p)
    } else {
        -inv_norm_cdf(q)
    }
}
fn increment<T: Real>(a: Point<T>, b: Point<T>) -> T {
    if a[0].val() < b[1].val() {
        b[0] - a[0]
    } else {
        a[1] - b[1]
    }
}

// Both endpoints share the factor. At perfect dependence the events are
// nested intervals on a single uniform variable.
fn gaussian_scenarios<T: Real>(
    before: &[Point<T>],
    after: &[Point<T>],
    rho: T,
    mut visit: impl FnMut(&[Point<T>], &[Point<T>], T),
) {
    if rho.val() <= 0. {
        visit(before, after, T::one());
        return;
    }
    let mut left = before.to_vec();
    let mut right = after.to_vec();
    if rho.val() >= 1. {
        let mut cuts: Vec<_> = before.iter().chain(after).copied().collect();
        cuts.push(point(T::one()));
        let order = |a: &Point<T>, b: &Point<T>| {
            a[0].val()
                .total_cmp(&b[0].val())
                .then_with(|| b[1].val().total_cmp(&a[1].val()))
        };
        cuts.sort_by(order);
        let mut prev = point(T::zero());
        for end in cuts {
            let weight = increment(prev, end);
            if weight.val() <= 0. {
                continue;
            }
            for (p, q) in left
                .iter_mut()
                .chain(&mut right)
                .zip(before.iter().chain(after))
            {
                *p = point(T::from_f64(f64::from(!order(q, &end).is_lt())));
            }
            visit(&left, &right, weight);
            prev = end;
        }
        return;
    }
    let beta = rho.sqrt();
    let inv = T::one() / (T::one() - rho).sqrt();
    let thresholds: Vec<_> = before.iter().chain(after).copied().map(threshold).collect();
    let mut node = |z: f64, w: f64| {
        for (pair, &x) in left.iter_mut().chain(&mut right).zip(&thresholds) {
            *pair = if x.val().is_finite() {
                let u = (x - beta * z) * inv;
                [u.norm_cdf(), (-u).norm_cdf()]
            } else {
                point(T::from_f64(f64::from(x.val() > 0.)))
            };
        }
        visit(&left, &right, T::from_f64(w));
    };
    // A rare single event concentrates the factor near beta*x.
    // For n equal thresholds, minimizing the joint normal exponent
    // moves the all-name mode out to n*beta*x / (1 + (n-1)*rho).
    let n = after.len() as f64;
    let stretch = n / (1. + (n - 1.) * rho.val());
    let mut tails = thresholds
        .iter()
        .filter(|x| x.val().abs() > 4.)
        .flat_map(|x| {
            let m = x.val() * beta.val();
            [m, m * stretch]
        })
        .filter(|m| m.is_finite() && m.abs() > 4.)
        .flat_map(|m| [(m, 1., 1.), (m, 1., (m.abs() / 3.).max(1.))])
        .peekable();
    if beta.val() > 0.975 || tails.peek().is_some() {
        split_normal_nodes(
            thresholds
                .iter()
                .map(|x| (x.val(), beta.val(), inv.val()))
                .chain(tails),
            node,
        );
    } else {
        let (nodes, weights) = if rho.val() <= 0.25 {
            let (n, w) = normal_hermite_32();
            (&n[..], &w[..])
        } else {
            gaussian_factor_quad_nodes(beta.val())
        };
        for (&z, &w) in nodes.iter().zip(weights) {
            node(z, w)
        }
    }
}

// Preserve an exact strike tie and collapse only strictly higher losses.
fn loss_cap<T: Real>(unit: T, d: T) -> u128 {
    if unit.val() > 0. && d.val() > 0. {
        (d.val() / unit.val()).next_up().ceil() as u128
    } else {
        u128::MAX
    }
}

// Store reachable losses only. A change of lattice denomination cannot turn
// a two-state distribution into an allocation proportional to the face value.
fn loss_levels(units: &[usize], cap: u128) -> Result<Vec<u128>, TryReserveError> {
    let mut levels = Vec::new();
    if let Some(&size) = units.first()
        && size > 0
        && units.iter().all(|&u| u == size)
    {
        let step = size as u128;
        let last = cap.div_ceil(step).min(units.len() as u128) as usize;
        levels.try_reserve_exact(last + 1)?;
        levels.extend((0..=last).map(|i| (i as u128 * step).min(cap)));
        return Ok(levels);
    }
    levels.push(0u128);
    for &w in units {
        if w == 0 {
            continue;
        }
        let n = levels.len();
        let moving = levels.partition_point(|&x| x + (w as u128) < cap);
        let add_cap = moving < n && levels[n - 1] != cap;
        levels.try_reserve(moving + usize::from(add_cap))?;
        for i in 0..moving {
            levels.push(levels[i] + w as u128);
        }
        if add_cap {
            levels.push(cap);
        }
        levels.sort_unstable();
        levels.dedup();
    }
    Ok(levels)
}

fn loss_buffer<T: Copy>(n: usize, zero: T) -> Result<Vec<T>, TryReserveError> {
    let mut values = Vec::new();
    values.try_reserve_exact(n)?;
    values.resize(n, zero);
    Ok(values)
}

fn shift_mass<V: Copy>(
    levels: &[u128],
    dist: &mut [V],
    unit: usize,
    (p, q): (V, V),
    zero: V,
    add_mul: impl Fn(V, V, V) -> V,
) {
    if unit == 0 {
        return;
    }
    let mut to = levels.len() - 1;
    // The highest state is absorbing. Traverse backwards so an issuer can
    // only default once, even when several losses hit the same upper bound.
    for i in (0..to).rev() {
        let next = levels[i] + unit as u128;
        while to > i + 1 && levels[to - 1] >= next {
            to -= 1;
        }
        let mass = dist[i];
        dist[to] = add_mul(mass, p, dist[to]);
        dist[i] = add_mul(mass, q, zero);
    }
}

/// Exact Andersen--Sidenius--Basu recursion for a one-factor Gaussian loss
/// distribution. `loss_units[k]` is the integer loss size of issuer `k` in
/// units of `unit_notional`. Attachment and detachment are monetary losses.
/// An unallocatable loss lattice yields NaN.
pub fn asb_recursive_expected_tranche_loss<T: Real>(
    default_probs: &[T],
    loss_units: &[usize],
    unit_notional: T,
    correlation: T,
    attachment: T,
    detachment: T,
) -> T {
    if default_probs.len() != loss_units.len() || loss_units.iter().all(|&u| u == 0) {
        return T::zero();
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let width = (detachment - attachment).max_val(T::zero());
        let payoff = |loss: u128| {
            (unit_notional * loss as f64 - attachment)
                .max_val(T::zero())
                .min_val(width)
        };
        if let [p] = default_probs {
            return Ok(*p * payoff(loss_units[0] as u128) + (T::one() - *p) * payoff(0));
        }
        // A fully linear layer needs no state lattice, even with many
        // distinct loss denominations.
        let total_units: u128 = loss_units.iter().map(|&u| u as u128).sum();
        let max_loss = unit_notional.val() * total_units as f64;
        if unit_notional.val() > 0. && attachment.val() > max_loss {
            return Ok(T::zero());
        }
        if unit_notional.val() > 0.
            && attachment.val() == 0.
            && !attachment.has_nonzero_derivative_lanes()
            && max_loss <= detachment.val()
        {
            return Ok(default_probs
                .iter()
                .zip(loss_units)
                .fold(T::zero(), |v, (&p, &u)| v + p * (unit_notional * u as f64)));
        }
        let rho = correlation.max_val(T::zero()).min_val(T::one());
        let cap = loss_cap(unit_notional, detachment);
        let levels = loss_levels(loss_units, cap)?;
        let mut points = Vec::new();
        points.try_reserve_exact(default_probs.len())?;
        points.extend(default_probs.iter().copied().map(point));
        let dist = loss_distribution(&points, loss_units, &levels, rho)?;
        Ok::<_, TryReserveError>(
            dist.iter()
                .zip(&levels)
                .fold(T::zero(), |v, (&p, &level)| v + p * payoff(level))
                .max_val(T::zero())
                .min_val(width),
        )
    })
    .unwrap_or_else(|_| T::from_f64(f64::NAN))
}

fn loss_distribution<T: Real>(
    default_probs: &[Point<T>],
    loss_units: &[usize],
    levels: &[u128],
    rho: T,
) -> Result<Vec<T>, TryReserveError> {
    let mut dist = loss_buffer(levels.len(), T::zero())?;
    let mut out = loss_buffer(levels.len(), T::zero())?;
    let tiny = small_correlation(rho, default_probs.len());
    gaussian_scenarios(
        &[],
        default_probs,
        if tiny { T::zero() } else { rho },
        |_, sc, weight| {
            dist.fill(T::zero());
            dist[0] = T::one();
            for (&[p, q], &unit) in sc.iter().zip(loss_units) {
                shift_mass(levels, &mut dist, unit, (p, q), T::zero(), |a, b, c| {
                    c + a * b
                });
            }
            for (v, &p) in out.iter_mut().zip(&dist) {
                *v += p * weight
            }
        },
    );
    if tiny && (rho.val() != 0. || rho.has_nonzero_derivative_lanes()) {
        let zero = [T::zero(); COEFFICIENTS];
        let mut jet = loss_buffer(levels.len(), zero)?;
        for (z, w) in normal_moments() {
            jet.fill(zero);
            jet[0][0] = T::one();
            for (&q, &unit) in default_probs.iter().zip(loss_units) {
                let p = coefficients(q, z);
                shift_mass(
                    levels,
                    &mut jet,
                    unit,
                    (p, complement(p, q[1])),
                    zero,
                    add_product,
                );
            }
            for (v, p) in out.iter_mut().zip(&jet) {
                *v += series_term(rho, p) * w;
            }
        }
    }
    Ok(out)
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
    let mut annuity = T::zero();
    let width = (tranche.detachment - tranche.attachment).max_val(T::zero());
    let mut prev_loss = T::zero();
    let n_issuers = loss_units.len();
    let has_term_structure = n_issuers > 0
        && default_probs.len() == n_issuers.saturating_mul(tranche.payment_times.len());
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
        let half = Coeff::from_f64(0.5);
        annuity += T::sum_products(&[
            (half, [df, accrual, width - prev_loss]),
            (half, [df, accrual, width - loss]),
        ]);
        prev_loss = loss;
    }
    let fair = unit_spread(protection, annuity);
    (protection, annuity * tranche.running_spread, fair)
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
    if k == 0 {
        return T::zero();
    }
    if k > default_probs.len() {
        return T::one();
    }
    let points: Vec<_> = default_probs.iter().copied().map(point).collect();
    rank_interval(&[], &points, &[], correlation, k, &[], None).1
}

// Each event carries its own probability and its complement. At the two
// ends of the interval the unused side may already have rounded to one.
fn joint<T: Real>([p, s]: [T; 2], [q, t]: [T; 2], rho: T) -> T {
    if p.val() == 0. || q.val() == 0. || s.val() == 0. || t.val() == 0. {
        return p * q;
    }
    if rho.val() == 1. {
        return p.min_val(q);
    }
    if rho.val() == -1. {
        let gap = if p.val() < q.val() { p - t } else { q - s };
        return gap.max_val(T::zero());
    }
    let (a, b) = (threshold([p, s]), threshold([q, t]));
    if rho.val() == 0. {
        return p * q + rho * a.norm_pdf() * b.norm_pdf() * (T::one() + a * b * rho * 0.5);
    }
    bivariate_normal_cdf(a, b, rho)
}

// The conditional-linear two-name density integrates exactly by averaging
// the opposite name's required state at both endpoints. First rank needs
// the other name alive, second rank needs the other in default.
fn pair_interval<T: Real>(
    before: [[T; 2]; 2],
    after: [[T; 2]; 2],
    rho: T,
    k: usize,
    lgd: &[T],
) -> (T, T, T) {
    let flip = |[p, s]: [T; 2]| [s, p];
    let [a, b] = after;
    let (tail, survival) = if k == 1 {
        (a[0] + joint(flip(a), b, -rho), joint(flip(a), flip(b), rho))
    } else {
        (joint(a, b, rho), a[1] + joint(a, flip(b), -rho))
    };
    if lgd.is_empty() {
        return (tail, survival, T::zero());
    }
    let crossing = |i: usize| {
        let old = before[i];
        let new = after[i];
        let at = |event| {
            let (other, r) = if k == 1 {
                (flip(event), -rho)
            } else {
                (event, rho)
            };
            if old[0].val() < new[1].val() {
                joint(new, other, r) - joint(old, other, r)
            } else {
                joint(flip(old), other, -r) - joint(flip(new), other, -r)
            }
        };
        (at(before[1 - i]) + at(after[1 - i])) * 0.5
    };
    (tail, survival, crossing(0) * lgd[0] + crossing(1) * lgd[1])
}

// Differentiate the same conditional-linear rank claim at independence,
// where factor loadings themselves are not differentiable in correlation.
fn rank_correction<T: Real>(
    before: &[Point<T>],
    after: &[Point<T>],
    delta: &[T],
    rho: T,
    k: usize,
    lgd: &[T],
    rule: Option<&GaussLegendreRule>,
) -> (T, T) {
    let zero = [T::zero(); COEFFICIENTS];
    let mut pmf = vec![zero; k];
    let mut g = vec![zero; k];
    let mut tail = T::zero();
    let mut loss = T::zero();
    for (z, w) in normal_moments() {
        let old: Vec<_> = before.iter().map(|&q| coefficients(q, z)).collect();
        let new: Vec<_> = after.iter().map(|&q| coefficients(q, z)).collect();
        let mut flux = zero;
        pmf.fill(zero);
        pmf[0][0] = T::one();
        for (m, &p) in new.iter().enumerate() {
            let q = complement(p, after[m][1]);
            for j in (1..k.min(m + 2)).rev() {
                pmf[j] = add_product(q, pmf[j], add_product(p, pmf[j - 1], zero));
            }
            pmf[0] = add_product(q, pmf[0], zero);
        }
        for c in &pmf {
            tail -= series_term(rho, c) * w;
        }
        let Some(rule) = rule else { continue };
        for (&node, &weight) in rule.nodes().iter().zip(rule.weights()) {
            let u = (node + 1.) * 0.5;
            pmf.fill(zero);
            g.fill(zero);
            pmf[0][0] = T::one();
            for (m, (&a, &b)) in old.iter().zip(&new).enumerate() {
                let mut dp: Series<T> = core::array::from_fn(|j| b[j] - a[j]);
                dp[0] = delta[m];
                let p = core::array::from_fn(|j| a[j] + dp[j] * u);
                let q = complement(p, after[m][1] + dp[0] * (1. - u));
                let h = dp.map(|x| x * lgd[m]);
                for j in (0..k.min(m + 2)).rev() {
                    let prev = if j == 0 {
                        zero
                    } else {
                        add_product(p, g[j - 1], zero)
                    };
                    g[j] = add_product(h, pmf[j], add_product(q, g[j], prev));
                    let prev = if j == 0 {
                        zero
                    } else {
                        add_product(p, pmf[j - 1], zero)
                    };
                    pmf[j] = add_product(q, pmf[j], prev);
                }
            }
            for (v, c) in flux.iter_mut().zip(g[k - 1]) {
                *v += c * (weight * 0.5)
            }
        }
        loss += series_term(rho, &flux) * w;
    }
    (tail, loss)
}

fn rank_interval<T: Real>(
    before: &[Point<T>],
    after: &[Point<T>],
    delta: &[T],
    correlation: T,
    k: usize,
    lgd: &[T],
    rule: Option<&GaussLegendreRule>,
) -> (T, T, T) {
    let rho = correlation.max_val(T::zero()).min_val(T::one());
    if let &[[p, s]] = after {
        return (p, s, T::zero());
    }
    if let &[a, b] = after
        && (rho.val() != 0. || rho.has_nonzero_derivative_lanes())
    {
        let old = if before.is_empty() {
            [point(T::zero()); 2]
        } else {
            [before[0], before[1]]
        };
        return pair_interval(old, [a, b], rho, k, lgd);
    }
    let (mut tail, mut survival, mut cash) = (T::zero(), T::zero(), T::zero());
    let mut pmf = vec![T::zero(); k];
    let mut g = vec![T::zero(); k];
    let tiny = small_correlation(rho, after.len());
    gaussian_scenarios(
        before,
        after,
        if tiny { T::zero() } else { rho },
        |old, new, weight| {
            let (p, q) = rank_probabilities(&mut pmf, new.iter().map(|&[p, q]| (p, q)));
            tail += weight * p;
            survival += weight * q;
            let Some(rule) = rule else { return };
            for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
                let u = (node + 1.) * 0.5;
                let points = old.iter().zip(new).enumerate().map(|(i, (&a, &b))| {
                    let dp = if tiny { delta[i] } else { increment(a, b) };
                    (a[0] + dp * u, b[1] + dp * (1. - u), dp * lgd[i])
                });
                cash += weight * rank_density(&mut pmf, &mut g, points) * (w * 0.5);
            }
        },
    );
    if tiny && (rho.val() != 0. || rho.has_nonzero_derivative_lanes()) {
        let (p, g) = rank_correction(before, after, delta, rho, k, lgd, rule);
        tail += p;
        survival -= p;
        cash += g;
    }
    if tail.val() < survival.val() {
        survival = T::one() - tail
    } else {
        tail = T::one() - survival
    }
    (tail, survival, cash)
}

/// Conditional issuer probabilities interpolate linearly over each payment
/// interval. Protection settles at its end and premium accrues to mid-default.
pub fn price_kth_to_default_basket<T: Real>(
    s: &KthToDefaultBasketSpec<T>,
    issuer_curves: &[crate::SurvivalProbabilityCurve<T>],
    discount: &impl ql_curves::YieldTermStructure<T>,
) -> KthToDefaultValuation<T> {
    let n = issuer_curves.len();
    let mut protection = T::zero();
    let mut risky_annuity = T::zero();
    if s.k > 0 && s.k <= n {
        let lgd: Vec<T> = (0..n)
            .map(|i| T::one() - s.recovery_rates.get(i).copied().unwrap_or(T::from_f64(0.4)))
            .collect();
        let common = lgd.iter().all(|&x| {
            let diff = x - lgd[0];
            diff.val() == 0. && !diff.has_nonzero_derivative_lanes()
        });
        // The marked rank density has degree at most N - 1 in the interval.
        let rule = (!common).then(|| gauss_legendre(n.div_ceil(2)));
        let mut before = vec![point(T::zero()); n];
        let mut after = before.clone();
        let mut delta = if !common && small_correlation(s.correlation, n) {
            vec![T::zero(); n]
        } else {
            Vec::new()
        };
        let (mut prev_tail, mut prev_survival) = (T::zero(), T::one());
        let mut previous_time = 0.;
        for (i, &t) in s.payment_times.iter().enumerate() {
            if !t.is_finite() || t < 0. {
                continue;
            }
            for (p, c) in after.iter_mut().zip(issuer_curves) {
                *p = hazard_point(c.integrated_hazard(0., t));
            }
            for (dp, c) in delta.iter_mut().zip(issuer_curves) {
                *dp = c.default_probability(previous_time, t);
            }
            let (tail, survival, loss) = rank_interval(
                if common { &[] } else { &before },
                &after,
                &delta,
                s.correlation,
                s.k,
                if common { &[] } else { &lgd },
                rule.as_ref(),
            );
            previous_time = t;
            let loss = if common {
                let trigger = if prev_tail.val() < survival.val() {
                    tail - prev_tail
                } else {
                    prev_survival - survival
                };
                lgd[0] * trigger.max_val(T::zero())
            } else {
                loss
            };
            let df = discount.discount_factor(t);
            protection += T::sum_products(&[(Coeff::from_f64(1.), [s.notional, df, loss])]);
            let accrual = T::from_f64(s.accruals.get(i).copied().unwrap_or(1.));
            risky_annuity += T::sum_products(&[(
                Coeff::from_f64(0.5),
                [s.notional, df, accrual, prev_survival + survival],
            )]);
            (prev_tail, prev_survival) = (tail, survival);
            std::mem::swap(&mut before, &mut after);
        }
    }
    let premium = risky_annuity * s.running_spread;
    let fair = unit_spread(protection, risky_annuity);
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

// For joint survival below the normal floating-point range, center the
// normal factor at the log-integrand maximum. Its concavity bounds the
// shifted integrand by the standard normal density.
fn log_survival<T: Real>(levels: &[T], beta: T) -> T {
    use ql_math::{normal_mills_ratio, normal_mills_ratio_ad};
    let v = (T::one() - beta * beta).sqrt();
    let slope = |z: f64| {
        levels.iter().fold(-z, |f, x| {
            let cut = (x.val() - beta.val() * z) / v.val();
            f + beta.val() / v.val() / normal_mills_ratio(cut)
        })
    };
    let mode = if beta.val() == 0. {
        0.
    } else {
        ql_math::brent_solve(slope, 0., slope(0.) + 1., 1e-13, 100).unwrap_or(f64::NAN)
    };
    if !mode.is_finite() {
        return T::from_f64(f64::NAN);
    }
    let cuts = levels
        .iter()
        .map(|x| (x.val() - beta.val() * mode, beta.val(), 1. / v.val()))
        .chain([(0., 1., mode.max(1.)), (0., 1., (mode * 0.25).max(1.))]);
    let log_conditional = |z: f64| {
        levels.iter().fold(T::zero(), |sum, &x| {
            let u = (beta * z - x) / v;
            sum + if u.val() < -6. {
                normal_mills_ratio_ad(-u).ln() - u * u * 0.5 - 0.918_938_533_204_672_7
            } else {
                u.norm_cdf().ln()
            }
        })
    };
    // Center the active integrand too, so its score stays small before
    // subtracting the squared first derivative in log's curvature.
    let offset = log_conditional(mode);
    let mut total = T::zero();
    split_normal_nodes(cuts, |z, w| {
        total += (log_conditional(mode + z) - offset - mode * z).exp() * w;
    });
    total.ln() + (offset - 0.5 * mode * mode)
}

fn deep_rank_hazards<T: Real>(h: [T; 4], beta: T, t: T, second: Option<T>) -> (T, T) {
    use ql_math::{normal_log_cdf, normal_mills_ratio};
    let beta = if beta.val() < 0. { -beta } else { beta };
    let levels: Vec<_> = h
        .into_iter()
        .filter(|x| x.val() > 0.)
        .map(|x| {
            let h = x * t;
            if h.val() < 100. {
                return threshold(hazard_point(h));
            }
            // Invert log Phi(-z) = -h. Its inverse slope is the Mills ratio.
            let mut z = h.val().sqrt() * std::f64::consts::SQRT_2;
            for _ in 0..5 {
                z += (normal_log_cdf(-z) + h.val()) * normal_mills_ratio(z);
            }
            if T::derivative_order() > 2 {
                return crate::rpa_and_cls::nested_hazard_threshold(h, z);
            }
            let m = ql_math::normal_mills_ratio_ad(ql_ad::Dual::<1>::variable(z, 0));
            T::lift_jet2_fn(
                &[h],
                z,
                |_| Coeff::from_f64(m.val),
                |_, _| Coeff::from_f64(m.val * m.d[0]),
            )
        })
        .collect();
    let all = log_survival(&levels, beta);
    if let Some(q) = second {
        return (-all / t, q);
    }
    // At most one default. Sum the leave-one-out survivals and
    // remove the extra copies of all names surviving.
    let mut subsets = Vec::new();
    for i in 0..levels.len() {
        let mut other = levels.clone();
        other.remove(i);
        subsets.push(log_survival(&other, beta));
    }
    let peak = subsets.iter().copied().fold(all, T::max_val);
    let sum = subsets
        .into_iter()
        .fold(T::zero(), |s, q| s + (q - peak).exp())
        - (all - peak).exp() * ((levels.len() - 1) as f64);
    (-all / t, -(sum.ln() + peak) / t)
}

/// Terminal-equivalent constant rank hazards. Each spread is LGD times
/// its implied hazard because continuous protection and fee legs use the
/// same discounted survival integral. Use the dated basket engine for
/// time-resolved spreads.
pub fn evaluate_lando_schonbucher_kth_to_default_basket<T: Real>(
    spec: &LandoSchonbucherBasketDefaultSpec<T>,
) -> LandoSchonbucherBasketDefaultReport<T> {
    let t = spec.maturity_years.max_val(T::zero());
    let rho = (spec.factor_loading_beta * spec.factor_loading_beta).min_val(T::one());
    let h = spec.obligor_hazard_rates.map(|x| x.max_val(T::zero()));
    let sum = h.into_iter().fold(T::zero(), |v, x| v + x);
    let pd = h.map(|x| hazard_point(x * t));
    let probs: [T; 5] = loss_distribution(&pd, &[1; 4], &[0, 1, 2, 3, 4], rho)
        .ok()
        .and_then(|v| v.try_into().ok())
        .unwrap_or([T::from_f64(f64::NAN); 5]);
    let mass = probs.into_iter().fold(T::zero(), |v, x| v + x);
    let s1 = probs[0];
    let s2 = s1 + probs[1];
    let q2 = if s2.val() < 0.5 {
        T::one() - s2
    } else {
        probs[2] + probs[3] + probs[4]
    };
    let q1 = if s1.val() < 0.5 {
        T::one() - s1
    } else {
        probs[1] + q2
    };
    let hazard = |q: T, s: T| {
        if s.val() < 0.5 {
            -s.ln() / t
        } else {
            -(-q).ln_1p() / t
        }
    };
    let (lam1, lam2) = if rho.val() == 1. {
        let mut ordered = h;
        ordered.sort_by(|a, b| b.val().total_cmp(&a.val()));
        (ordered[0], ordered[1])
    } else if t.val() == 0. {
        (sum, T::zero())
    } else if rho.val() == 0.
        && !rho.has_nonzero_derivative_lanes()
        && s2.val() >= f64::MIN_POSITIVE
    {
        (sum, hazard(q2, s2))
    } else if s1.val() < f64::MIN_POSITIVE {
        let second = (s2.val() >= f64::MIN_POSITIVE).then(|| hazard(q2, s2));
        deep_rank_hazards(h, spec.factor_loading_beta, t, second)
    } else {
        (hazard(q1, s1), hazard(q2, s2))
    };
    let scale = (T::one() - spec.recovery_rate) * 1e4;
    LandoSchonbucherBasketDefaultReport {
        unconditional_default_count_probs: probs,
        loss_distribution_sum_error: (T::one() - mass).abs(),
        first_to_default_prob: q1,
        second_to_default_prob: q2,
        first_to_default_spread_bps: scale * lam1,
        second_to_default_spread_bps: scale * lam2,
        correlation_diversification_ratio: unit_spread(lam1, sum),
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

/// Continuous premiums stop at the relevant default rank. The common
/// clock triggers both ranks when it rings first. An empty set of clocks
/// has zero spreads and a reported correlation of zero.
pub fn evaluate_lando_marshall_olkin_fatal_shock_basket<T: Real>(
    spec: &LandoMarshallOlkinContagionSpec<T>,
) -> LandoMarshallOlkinContagionReport<T> {
    use ql_math::ou_moments::{decay_ratio, exponential_b};
    let l1 = spec.idiosyncratic_intensity_lambda1.max_val(T::zero());
    let l2 = spec.idiosyncratic_intensity_lambda2.max_val(T::zero());
    let common = spec.fatal_common_shock_lambda12.max_val(T::zero());
    let h1 = l1 + common;
    let h2 = l2 + common;
    let total = l1 + l2 + common;
    let t = spec.maturity_years_t.max_val(T::zero());
    let r = spec.risk_free_rate;
    let g = T::one() - spec.recovery_rate;
    let x1 = (r + h1) * t;
    let x2 = (r + h2) * t;
    let a1 = decay_ratio(x1);
    let a2 = decay_ratio(x2);
    let first = decay_ratio((r + total) * t);
    // d1 = A1 - Afirst counts time with only name 1 alive. Evaluate
    // this difference directly so rare second defaults retain their mass.
    // All annuities are divided by T, including the T=0 limit.
    let surviving = |x: T, y: T, annuity: T| {
        if x.val() > 8. {
            // Form the decay difference before the divided difference
            // underflows when both exponential clocks run very fast.
            y / (x + y) * (annuity - (-x).exp() * decay_ratio(y))
        } else {
            y * exponential_b(x, y, 1.)
        }
    };
    let d1 = surviving(x1, l2 * t, a1);
    let d2 = surviving(x2, l1 * t, a2);
    let second = a1 + d2;
    let protection = common * second + l1 * d1 + l2 * d2;
    let s_first = g * total;
    let s_second = g * protection / second;
    let error = g * t * (h1 * a1 + h2 * a2 - (total * first + protection)).abs()
        + (g * h1 + g * h2 - (s_first + g * common)).abs();

    LandoMarshallOlkinContagionReport {
        marginal_hazard_rate_1: h1,
        marginal_hazard_rate_2: h2,
        default_time_tail_correlation: unit_spread(common, total),
        joint_survival_prob_stt: (-total * t).exp(),
        simultaneous_default_prob: common * t * decay_ratio(total * t),
        first_to_default_par_spread_bps: s_first * 1e4,
        second_to_default_par_spread_bps: s_second * 1e4,
        inclusion_exclusion_spread_identity_error: error,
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

// Untilted t factors M,Z are independent and have the same degrees of
// freedom. The common variance normalization cancels after fitting c.
// Condition on M and split the integral at each tranche crossing.
fn double_t_layer<T: Real>(
    c: T,
    rho: T,
    nu: T,
    g: T,
    a: T,
    d: T,
) -> Result<T, crate::TrancheError> {
    use crate::TrancheError as E;
    use ql_math::ou_moments::{decay_ratio, log_ratio};
    if a.val() >= g.val() || d.val() == a.val() {
        return Ok(T::zero());
    }
    let s = rho.sqrt();
    let v = (T::one() - rho).sqrt();
    // m = sign(z) sqrt(nu expm1(z²/nu)); the transformed t density
    // is a normal kernel divided by sqrt((1-exp(-h))/h), h=z²/nu.
    let zc = c.val().abs() / nu.val().sqrt();
    let limit = (nu.val() * (zc * zc).ln_1p() + 80.).sqrt().clamp(12., 40.);
    let panels = (limit * 0.5).ceil() as i32;
    let mut cuts = Vec::new();
    let mut split = |m: T| {
        if m.val().abs() > 1e150 {
            return;
        }
        let z = m * log_ratio(m * m / nu).sqrt();
        if z.val().abs() < limit {
            cuts.push(z);
        }
    };
    for k in [a, d] {
        if k.val() > 0. && k.val() < g.val() {
            let z = ql_math::student_t_quantile_active(k / g, nu).map_err(|_| E::Numerical)?;
            split((c - v * z) / s);
        }
    }
    if rho.val() > 0.8 || c.val().abs() > 3. {
        // The narrow conditional transition has algebraic Student wings.
        split(c / s);
        let mut j = 1.;
        let reach = ((12. + c.val().abs()) / v.val()).min(1e10);
        while j < reach {
            split((c + v * j) / s);
            split((c - v * j) / s);
            j *= 4.;
        }
    }
    // A strike crossing at a panel edge retains its moving boundary.
    cuts.extend((-panels..=panels).map(|i| T::from_f64(2. * i as f64)));
    cuts.sort_by(|x, y| x.val().total_cmp(&y.val()));
    cuts.dedup_by(|x, y| x.val() == y.val());
    let rule = gauss_legendre(24);
    let mut norm = T::zero();
    let mut acc = T::zero();
    for pair in cuts.windows(2) {
        let half = (pair[1] - pair[0]) * 0.5;
        for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
            let z = pair[0] + half * (1. + node);
            let z2 = z * z;
            let h = z2 / nu;
            let ds = decay_ratio(h).sqrt();
            let m = z * ds * (h * 0.5).exp();
            let mass = (-z2 * 0.5).exp() / ds * half * w;
            let conditional =
                ql_math::student_t_cdf_active((c - s * m) / v, nu).map_err(|_| E::Numerical)?;
            norm += mass;
            acc += mass * (g * conditional - a).max_val(T::zero()).min_val(d - a);
        }
    }
    let value = acc / norm;
    value
        .all_lanes_finite()
        .then_some(value)
        .ok_or(E::Numerical)
}

fn double_t_threshold<T: Real>(p: T, rho: T, nu: T) -> Result<T, crate::TrancheError> {
    use crate::TrancheError as E;
    use ql_ad::Dual;
    // The convolution is symmetric under exchange of market and issuer.
    let r = if rho.val() > 0.5 { T::one() - rho } else { rho };
    let small = if p.val() > 0.5 { T::one() - p } else { p };
    let f = |x| double_t_layer(x, r.val(), nu.val(), 1., 0., 1.).map(|v| v - small.val());
    // If both factors exceed their p/2 quantile the weighted sum exceeds lo.
    let lo = ql_math::student_t_quantile(small.val() * 0.5, nu.val()).map_err(|_| E::Numerical)?
        * (r.val().sqrt() + (1. - r.val()).sqrt());
    let root = if small.val() == 0.5 {
        0.
    } else {
        ql_math::try_brent_solve(f, lo, 0., 1e-13, 100, |_| E::Numerical)?
    };
    let root = if p.val() > 0.5 { -root } else { root };
    if ![p, rho, nu].iter().any(T::has_nonzero_derivative_lanes) {
        return Ok(T::from_f64(root));
    }
    let d = Dual::<1>::from_value;
    let slope = double_t_layer(
        Dual::variable(root, 0),
        d(r.val()),
        d(nu.val()),
        d(1.),
        d(0.),
        d(1.),
    )?
    .d[0];
    ql_ad::try_ift_lift_1d_fallible(
        root,
        slope,
        |c| double_t_layer(c, r, nu, T::one(), T::zero(), T::one()).map(|v| v - p),
        |_| E::Numerical,
    )
}

/// Independent, equal-degree Student market and issuer shocks. Losses are
/// in pool units, and the annualized senior loss spread uses `[K2,1]` face.
pub fn evaluate_hull_white_double_t_cdo_tail_copula<T: Real>(
    spec: &HullWhiteDoubleTCdoTailCopulaSpec<T>,
) -> HullWhiteDoubleTCdoTailCopulaReport<T> {
    let p = spec.portfolio_default_probability_q;
    let r = spec.recovery_rate_r;
    let rho = spec.factor_correlation_rho;
    let nu = spec.student_t_degrees_of_freedom_nu;
    let (a, d) = (spec.equity_detachment_k1, spec.senior_attachment_k2);
    let g = T::one() - r;
    let el_port = g * p;
    let gaussian = crate::try_gaussian_lhp_expected_tranche_loss(p, r, rho, d, T::one())
        .unwrap_or_else(|_| T::from_f64(f64::NAN));
    let solve = || {
        use crate::TrancheError as E;
        if !nu.all_lanes_finite()
            || nu.val() <= 2.
            || ![p, r, rho, a, d]
                .iter()
                .all(|x| x.all_lanes_finite() && (0. ..=1.).contains(&x.val()))
        {
            return Err(E::Domain);
        }
        // A joint extreme comes from the common factor. Marginal power-law
        // tail constants add, giving s^nu/(s^nu + v^nu).
        let tail = if rho.val() == 0. || rho.val() == 1. {
            rho
        } else {
            let z = (rho.ln() - (-rho).ln_1p()) * nu * 0.5;
            if z.val() > 0. {
                T::one() / (T::one() + (-z).exp())
            } else {
                let t = z.exp();
                t / (T::one() + t)
            }
        };
        if rho.val() == 0. || rho.val() == 1. || p.val() == 0. || p.val() == 1. {
            let eq = crate::try_gaussian_lhp_expected_tranche_loss(p, r, rho, T::zero(), a)?;
            return Ok((eq, gaussian, tail));
        }
        let c = double_t_threshold(p, rho, nu)?;
        let eq = double_t_layer(c, rho, nu, g, T::zero(), a)?;
        let sen = double_t_layer(c, rho, nu, g, d, T::one())?;
        Ok((eq, sen, tail))
    };
    let (equity, senior, tail) = ql_ad::TapeScope::rollback_on_err(solve).unwrap_or_else(|_| {
        let nan = T::from_f64(f64::NAN);
        (nan, nan, nan)
    });
    let annualized = if d.val() == 1. {
        T::zero()
    } else {
        senior * 10000. / (T::one() - d) / spec.maturity_years_t
    };
    HullWhiteDoubleTCdoTailCopulaReport {
        portfolio_expected_loss: el_port,
        upper_tail_dependence_lambda_u: tail,
        gaussian_senior_tranche_expected_loss: gaussian,
        double_t_senior_tranche_expected_loss: senior,
        double_t_equity_tranche_expected_loss: equity,
        senior_tranche_tail_spread_bps: annualized,
        senior_heavy_tail_spread_multiplier: if senior.val() == 0. && gaussian.val() == 0. {
            T::one()
        } else {
            senior / gaussian
        },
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

// Coefficients of x^m from x (x^m)' = m x' x^m. The power remains active
// so basket-size sensitivities are continuous across integer values.
fn series_power<T: Real>(x: Series<T>, m: T) -> Series<T> {
    let mut y = [T::zero(); COEFFICIENTS];
    y[0] = (m * x[0].ln()).exp();
    for k in 1..COEFFICIENTS {
        let mut v = T::zero();
        for j in 1..=k {
            v += ((m + 1.) * j as f64 - k as f64) * x[j] * y[k - j];
        }
        y[k] = v / (x[0] * k as f64);
    }
    y
}

// Conditional binomial tails for one and two defaults, extended to real m.
fn first_two_tails<T: Real>(m: T, p: T, rho: T) -> [T; 2] {
    if rho.val() >= 1. || p.val() >= 1. {
        return [p, p];
    }
    let conditional = |x: T| {
        if x.val() >= 1. {
            return [T::one(); 2];
        }
        let log_s = (-x).ln_1p();
        let other = m - 1.;
        // The linear terms cancel in log(P[N < 2]). Keep the quadratic
        // mass when both logarithms would round to their arguments.
        let y = other * x;
        let log_two = if y.val() < 1e-3 {
            let remainder = |v: T| {
                -v * v
                    * (2..=7)
                        .rev()
                        .fold(T::zero(), |a, k| T::from_f64(1. / f64::from(k)) - v * a)
            };
            other * remainder(-x) + remainder(y)
        } else {
            other * log_s + y.ln_1p()
        };
        [-(m * log_s).exp_m1(), -log_two.exp_m1()]
    };
    if p.val() <= 0. {
        return conditional(p);
    }
    if small_correlation(rho, m.val() as usize) {
        let mut out = conditional(p);
        if rho.val() == 0. && !rho.has_nonzero_derivative_lanes() {
            return out;
        }
        let zero = [T::zero(); COEFFICIENTS];
        for (z, w) in normal_moments() {
            let q = coefficients(point(p), z);
            let alive = complement(q, T::one() - p);
            let base = series_power(alive, m - 1.);
            let s0 = add_product(base, alive, zero);
            let s1 = add_product(base, q.map(|v| v * m), s0);
            out[0] -= series_term(rho, &s0) * w;
            out[1] -= series_term(rho, &s1) * w;
        }
        return out;
    }
    let mut out = [T::zero(); 2];
    gaussian_scenarios(&[], &[point(p)], rho, |_, sc, weight| {
        let tails = conditional(sc[0][0]);
        for (sum, x) in out.iter_mut().zip(tails) {
            *sum += weight * x;
        }
    });
    out
}

/// Gaussian first- and second-default probabilities with a continuous
/// binomial extension in basket size. Four equal time intervals use midpoint
/// discounting and half-period default accrual for both ranks.
pub fn evaluate_hull_white_nth_to_default_basket_cds_spread<T: Real>(
    spec: &HullWhiteNthToDefaultBasketSpec<T>,
) -> HullWhiteNthToDefaultBasketReport<T> {
    let m = spec.basket_size_m.max_val(T::from_f64(2.));
    let lam = spec.individual_hazard_rate_lambda.max_val(T::zero());
    let lgd = T::one() - spec.recovery_rate_rec.max_val(T::zero()).min_val(T::one());
    let rho = spec
        .gaussian_copula_correlation_rho
        .max_val(T::zero())
        .min_val(T::one());
    let dt = spec.maturity_years_t.max_val(T::zero()) * 0.25;
    let mut prev = [T::zero(); 2];
    let mut protection = prev;
    let mut annuity = prev;
    for step in 1..=4 {
        let t = dt * f64::from(step);
        let df = (-spec.risk_free_rate_r * (t - dt * 0.5)).exp();
        let q = first_two_tails(m, -(-lam * t).exp_m1(), rho);
        for k in 0..2 {
            protection[k] += lgd * df * (q[k] - prev[k]);
            annuity[k] += dt * df * (T::one() - (q[k] + prev[k]) * 0.5);
        }
        prev = q;
    }
    let [first, second] =
        core::array::from_fn(|k| unit_spread(protection[k], annuity[k]) * 10_000.);
    HullWhiteNthToDefaultBasketReport {
        unconditional_first_to_default_prob: prev[0],
        unconditional_second_to_default_prob: prev[1],
        first_to_default_fair_spread_bps: first,
        second_to_default_fair_spread_bps: second,
        ftd_to_sum_of_spreads_ratio: unit_spread(first, m * lam * lgd * 10_000.),
        std_to_ftd_tranche_ratio: unit_spread(second, first),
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
    /// Each tier's correlation with the common Gaussian factor (its factor loading).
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
/// Laurent–Gregory (2005) discrete probability recursion. Four midpoint time steps
/// use normal factor quadrature, subdivided around each tier's default
/// threshold at high loadings (at most 560 factor nodes per step).
pub fn evaluate_laurent_gregory_fft_recursion_synthetic_cdo_tranche<T: Real>(
    spec: &LaurentGregoryRecursiveCdoSpec<T>,
) -> LaurentGregoryRecursiveCdoAnalytics<T> {
    let ka = spec.attachment_point_ka;
    let kd = spec.detachment_point_kd;
    let width = kd - ka;
    let lgd = T::one() - spec.recovery_rate_rec;
    let lgd_per_name = lgd / 12.;
    let t_mat = spec.maturity_years_t.max_val(T::zero());
    // Equal loss sizes give consecutive default counts. The first count
    // strictly above detachment absorbs every later default.
    let last = loss_cap(lgd_per_name, kd).clamp(1, 12) as usize;
    let payoffs: [T; 13] = core::array::from_fn(|k| {
        if width.val() <= 0. {
            return T::zero();
        }
        (lgd_per_name * k as f64 - ka)
            .max_val(T::zero())
            .min_val(width)
            / width
    });
    let beta = spec.tier_factor_correlations_rho;
    let max_beta = beta.iter().map(|b| b.val().abs()).fold(0., f64::max);
    let idio = beta.map(|x| {
        if x.val().abs() >= 1. {
            T::zero()
        } else {
            ((T::one() - x) * (T::one() + x)).sqrt()
        }
    });
    let expected_tranche_loss_at = |tau: T| {
        if width.val() <= 0. || ka.val() > lgd.val() {
            return T::zero();
        }
        let pd = spec
            .tier_hazard_rates_lambda
            .map(|h| -(-h.max_val(T::zero()) * tau).exp_m1());
        if ka.val() == 0. && !ka.has_nonzero_derivative_lanes() && kd.val() > lgd.val() {
            return (pd[0] + pd[1] + pd[2]) * lgd / (width * 3.);
        }
        let thresholds = pd.map(inv_norm_cdf);
        let mut out = T::zero();
        let mut integrate = |z: T, w: T| {
            let mut dist = [T::zero(); 13];
            dist[0] = T::one();
            for tier in 0..3 {
                let b = beta[tier];
                let p = if !thresholds[tier].val().is_finite()
                    || (b.val() == 0. && !b.has_nonzero_derivative_lanes())
                {
                    pd[tier]
                } else if idio[tier].val() == 0. {
                    if thresholds[tier].val() >= b.val() * z.val() {
                        T::one()
                    } else {
                        T::zero()
                    }
                } else {
                    ((thresholds[tier] - b * z) / idio[tier]).norm_cdf()
                };
                let q = T::one() - p;
                for _ in 0..4 {
                    dist[last] += dist[last - 1] * p;
                    for k in (1..last).rev() {
                        dist[k] = dist[k] * q + dist[k - 1] * p;
                    }
                    dist[0] *= q;
                }
            }
            out += dist[..=last]
                .iter()
                .zip(&payoffs)
                .fold(T::zero(), |v, (&p, &x)| v + p * x)
                * w;
        };
        if max_beta > 0.85 {
            // At a deterministic tier, the integration boundary itself moves
            // with the hazard. Smooth conditional CDFs only need primal cuts.
            let cuts = (0..3).map(|i| {
                let th = if idio[i].val() == 0. {
                    thresholds[i]
                } else {
                    T::from_f64(thresholds[i].val())
                };
                (th, beta[i].val(), 1. / idio[i].val())
            });
            split_normal_nodes(cuts, integrate);
        } else {
            let (z, w) = if max_beta <= 0.45 {
                let (z, w) = normal_hermite_32();
                (&z[..], &w[..])
            } else {
                gaussian_factor_quad_nodes(max_beta)
            };
            for (&z, &w) in z.iter().zip(w) {
                integrate(T::from_f64(z), T::from_f64(w));
            }
        }
        out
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

    let spread_bps = unit_spread(prot_pv, rpv01) * 10_000.;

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

/// Four supplied hazard scenarios in the homogeneous portfolio limit.
/// The non-crash states have weights 55%, 30% and 15%. Premiums are
/// paid at years 2.5 and 5 on remaining face. Losses settle at the two
/// midpoints. A fully exhausted premium leg has no finite par spread.
pub fn evaluate_hull_white_implied_copula_bespoke_cdo_tranche_calibration<T: Real>(
    spec: &HullWhiteImpliedCopulaCdoSpec<T>,
) -> HullWhiteImpliedCopulaCdoAnalytics<T> {
    let p = spec
        .crash_state_probability_p_crash
        .max_val(T::zero())
        .min_val(T::one());
    let normal = T::one() - p;
    let h = spec.base_hazard_rate_lambda0.max_val(T::zero());
    let crash = spec.systemic_crash_hazard_lambda_crash.max_val(T::zero());
    let multiplier = spec.recession_hazard_multiplier_m_rec.max_val(T::one());
    let g = spec
        .loss_given_default_lgd
        .max_val(T::zero())
        .min_val(T::one());
    let a = spec.tranche_attachment_k1;
    let d = spec.tranche_detachment_k2;
    let width = d - a;
    let r = spec.risk_free_rate_r;
    let mut portfolio = T::zero();
    let mut loss = T::zero();
    let mut protection = T::zero();
    let mut annuity = T::zero();
    let df = |time: f64| (-r * time).exp();
    let (df1, df2, df3, df4) = (df(1.25), df(2.5), df(3.75), df(5.));
    let state = |x: T| {
        // Near complete default retain surviving face even when pool
        // loss has rounded to LGD. On a tie use the interior derivative.
        let (pool, used, remaining) = if x.val() > std::f64::consts::LN_2 {
            let alive = g * (-x).exp();
            (g - alive, (g - a) - alive, (d - g) + alive)
        } else {
            let loss = -g * (-x).exp_m1();
            (loss, loss - a, d - loss)
        };
        if used.val() < 0. {
            (pool, T::zero(), T::one())
        } else if remaining.val() < 0. {
            (pool, T::one(), T::zero())
        } else {
            (pool, used / width, remaining / width)
        }
    };
    for (w, rate) in [
        (normal * 0.55, h * 0.5),
        (normal * 0.30, h),
        (normal * 0.15, h * multiplier),
        (p, crash),
    ] {
        let (_, l1, a1) = state(rate * 2.5);
        let (end, l2, a2) = state(rate * 5.);
        let increment = if l1.val() > 0.5 { a1 - a2 } else { l2 - l1 };
        portfolio += w * end;
        loss += w * l2;
        protection += w * (df1 * l1 + df3 * increment);
        annuity += w * (df2 * a1 + df4 * a2) * 2.5;
    }
    HullWhiteImpliedCopulaCdoAnalytics {
        expected_portfolio_index_loss: portfolio,
        expected_bespoke_tranche_loss_fraction: loss,
        tranche_protection_leg_pv: protection,
        bespoke_tranche_par_spread: if annuity.val() > 0. {
            protection / annuity
        } else {
            T::from_f64(f64::NAN)
        },
    }
}

/// Input specification for the Schönbucher (2003, Ch. 10, §10.4) / McNeil, Frey & Embrechts (2015)
/// Archimedean Clayton frailty copula CDO tranche valuation model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SchonbucherClaytonCopulaCdoSpec<T: Real> {
    /// Nonnegative annual pool hazard $\lambda$ (e.g., $0.022$).
    pub pool_hazard_rate_lambda: T,
    /// Pool recovery rate $R \in [0, 1]$ (e.g., $0.40$).
    pub recovery_rate_r: T,
    /// Clayton Archimedean dependence parameter $\theta \ge 0$ (e.g., $0.65$).
    pub clayton_dependence_theta: T,
    /// Tranche attachment point $K_A \in [0, 1)$ (e.g., $0.03$).
    pub attachment_point_ka: T,
    /// Tranche detachment point $K_B \in (K_A, 1]$ (e.g., $0.07$).
    pub detachment_point_kb: T,
    /// Risk-free discount rate $r$ (e.g., $0.035$).
    pub risk_free_rate_r: T,
    /// Tranche maturity $T > 0$ in years (e.g., $5.0$).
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

// Given Y <= x for a unit-rate Gamma(shape), average
// (1-exp(-t Y/x))/(1-exp(-t)). Expand in z = 1 - Y/x. Integrating
// exp(xz) gives the mass series with term x^j / (shape + 1)_j.
// In the numerator factor out (1-z) first to retain small shapes.
fn gamma_lower_mean<T: Real>(shape: T, x: T, t: T) -> T {
    let ratio = T::one() / ql_math::ou_moments::decay_ratio(-t);
    let (mut power, mut delta) = (T::one(), T::zero());
    let mut term = shape / (shape + 1.);
    let (mut mass, mut moment) = (T::one(), term);
    // Both series have term ratios bounded by 1/4 before differencing.
    for j in 1..=32 + T::derivative_order() {
        let j = j as f64;
        // Delta is the divided difference of the mass term at x and x+t.
        delta = (power + (x + t) * delta) / (shape + j);
        power *= x / (shape + j);
        term = (term * j + shape * (power - ratio * delta)) / (shape + (j + 1.));
        mass += power;
        moment += term;
    }
    moment / mass
}

// A deterministic integrated hazard may precede the gamma loss. Keep
// strikes in pool units for adjacent layers and the upper tail.
pub(super) fn clayton_layer<T: Real>(
    h: T,
    theta: T,
    g: T,
    a: T,
    d: T,
    shift: Option<(T, Coeff, T)>,
) -> T {
    use ql_math::incomplete_gamma_q;
    let width = d - a;
    if width.val() <= 0. || theta.val() < 0. || h.val() < 0. {
        return T::from_f64(f64::NAN);
    }
    let fixed = shift.map_or(T::zero(), |x| x.0);
    let remaining = g * (-fixed).exp();
    let floor = -g * (-fixed).exp_m1();
    let p = -(-h).exp_m1();
    let mean = p * remaining;
    // A small positive loading can put the loss distribution within
    // a few ulps of the deterministic floor.
    let gap = |k: T| {
        let raw = k - floor;
        if let Some((_, base, _)) = shift
            && raw.val().abs() <= 0.05 * k.val()
        {
            let w = Coeff::from_f64;
            let v = w(k.val()) + w(g.val()) * ql_math::scaled_math::scaled_exp_m1(-base);
            return (raw - raw.val()) + v.to_f64();
        }
        raw
    };
    let (lo, hi) = (gap(a), gap(d));
    if g.val() <= a.val() {
        return T::zero();
    }
    if hi.val() < 0. {
        return T::one();
    }
    if theta.val() < f64::MIN_POSITIVE || h.val() == 0. || (a.val() == 0. && d.val() >= g.val()) {
        let v = mean - lo;
        return if v.val() < 0. {
            T::zero()
        } else if v.val() > width.val() {
            T::one()
        } else {
            v / width
        };
    }
    let shape = shift.map_or_else(|| T::one() / theta, |x| x.2);
    let q = (-h).exp();
    let logscale = if shift.is_some() {
        h / shape
    } else {
        theta * h
    };
    let threshold = |k: T, offset: T| {
        if offset.val() < 0.5 * remaining.val() {
            -(-offset / remaining).ln_1p()
        } else {
            -((g - k) / remaining).ln()
        }
    };
    let law = |t: T| {
        if logscale.val() > 200. {
            // x=t/expm1(theta*h) may underflow while x^shape is material.
            // Anchor P(shape,x) proportional to x^shape in the small-x tail.
            if q.val() == 0. {
                return (T::zero(), T::one());
            }
            let at = T::from_f64(1e-40);
            let upper = incomplete_gamma_q(shape, at);
            let logp = if upper.val() < 0.5 {
                (-upper).ln_1p()
            } else {
                ql_math::incomplete_gamma_p(shape, at).ln()
            };
            return (T::zero(), -((logp + shape * (t / at).ln()) - h).exp_m1());
        }
        // The gamma Chernoff bound is below exp(−5,000) here.
        // Skip a ratio whose active second derivative can overflow.
        if t.val() / logscale.val().exp_m1() > 4. * shape.val().max(4000.) {
            return (T::from_f64(f64::INFINITY), T::zero());
        }
        let x = t / logscale.exp_m1();
        (x, incomplete_gamma_q(shape, x))
    };
    // Integrate (g(1-exp(-fixed-uY))-K)+ over Y>x. Exponential tilting
    // shifts the upper-gamma cutoff from x to (1+u)x=x+t.
    let stop = |k: T, offset: T| {
        if offset.val() <= 0. {
            return mean - offset;
        }
        if k.val() >= g.val() {
            return T::zero();
        }
        let t = threshold(k, offset);
        let (x, s) = law(t);
        if x.val().is_infinite() {
            return T::zero();
        }
        if h.val() < 1e-6 && logscale.val() < 1e-3 && t.val() < 1e-3 {
            // Combine the common tail first, integrating its small shift
            // over x exp(theta*h*v), 0<v<1, with the Gamma recurrence.
            let rule = gauss_legendre(8);
            let drift = rule.unit_interval().fold(T::zero(), |sum, (u, w)| {
                sum + (h * u - x * (logscale * u).exp_m1()).exp() * w
            });
            return (mean - offset) * s
                + remaining * q * h * (incomplete_gamma_q(shape + 1., x) - s) * drift;
        }
        (g - k) * s - remaining * q * incomplete_gamma_q(shape, t + x)
    };
    let near_floor = hi.val() < 0.2 * remaining.val() && {
        let t = -(-hi.val() / remaining.val()).ln_1p();
        t + t / logscale.val().exp_m1() <= 0.25 * (shape.val() + 1.)
    };
    // Near the floor, differencing two caps can lose strike curvature.
    // Limit the ratio of positive offsets in each panel to three, so
    // the gamma density and its shape derivatives stay resolved.
    if width.val() <= 1e-4 * lo.val().min(g.val() - d.val()) * theta.val().sqrt().min(1.)
        || near_floor && lo.val() > 0.
    {
        let rule = gauss_legendre(if near_floor { 16 } else { 8 });
        let step = (2. * lo.val() / width.val()).max(f64::from_bits(1));
        let (mut sum, mut mass, mut start) = (T::zero(), 0., 0.);
        while start < 1. {
            let end = (3. * start + step).min(1.);
            for (u, w) in rule.unit_interval() {
                let dx = width * (start + (end - start) * u);
                let weight = w * (end - start);
                sum += law(threshold(a + dx, lo + dx)).1 * weight;
                mass += weight;
            }
            start = end;
        }
        return sum / mass;
    }
    // Attachment at or below the floor. Price the first-loss layer
    // above it from the truncated gamma mean and the upper tail.
    if near_floor {
        let t = threshold(d, hi);
        let (x, tail) = law(t);
        let mean = gamma_lower_mean(shape, x, t);
        if tail.val() > 0.5 {
            let below = if x.val() > 0. {
                ql_math::incomplete_gamma_p(shape, x)
            } else {
                T::one() - tail
            };
            return T::one() - (hi / width) * below * (T::one() - mean);
        }
        return (hi / width) * (tail + (T::one() - tail) * mean) - lo / width;
    }
    (stop(a, lo) - stop(d, hi)) / width
}

// Mortensen (2005), equations 20 and 22. Protection settles at midperiod.
// Premium on the final balance plus half-period accrual on losses is
// the average of the two balances, discounted to payment at period end.
pub(super) fn tranche_legs<T: Real>(t: T, rate: T, mut loss: impl FnMut(T) -> T) -> (T, T) {
    const PERIODS: u32 = 20;
    let (mut previous, mut protection, mut annuity) = (T::zero(), T::zero(), T::zero());
    let step = t / f64::from(PERIODS);
    // A common discount factor cancels. Use the date with largest PV
    // factor to avoid overflowing on a long horizon with negative rates.
    let anchor = if rate.val() < 0. { t } else { step * 0.5 };
    for j in 1..=PERIODS {
        let payment = if j == PERIODS { t } else { step * f64::from(j) };
        let current = loss(payment);
        let average = ((T::one() - previous) + (T::one() - current)) * 0.5;
        let end = payment - anchor;
        protection += (-rate * (end - step * 0.5)).exp() * (current - previous);
        annuity += (-rate * end).exp() * average;
        previous = current;
    }
    (previous, (protection / annuity) * f64::from(PERIODS) / t)
}

/// Schönbucher survival Clayton copula. For Y ~ Gamma(1/theta, rate 1)
/// the conditional default probability is 1-exp(-Y expm1(theta lambda T)).
/// Thus the marginal survival is exp(-lambda T) at every dependence level.
/// The quote assumes 20 equal periods, midpoint protection and premiums
/// on each period's average balance discounted to period end, as in
/// [Mortensen, equations 20 and 22](https://web-docs.stern.nyu.edu/salomon/docs/Credit2006/AM_BasketIntensities_wp05.pdf#page=12).
/// Invalid inputs return NaNs.
pub fn evaluate_schonbucher_archimedean_clayton_copula_cdo_tranche_loss<T: Real>(
    spec: &SchonbucherClaytonCopulaCdoSpec<T>,
) -> SchonbucherClaytonCopulaCdoAnalytics<T> {
    let theta = spec.clayton_dependence_theta;
    let t = spec.maturity_years_t;
    let (hazard, r, recovery) = (
        spec.pool_hazard_rate_lambda,
        spec.risk_free_rate_r,
        spec.recovery_rate_r,
    );
    let (a, d) = (spec.attachment_point_ka, spec.detachment_point_kb);
    if ![theta, t, hazard, r, recovery, a, d]
        .iter()
        .all(T::all_lanes_finite)
        || t.val() <= 0.
        || hazard.val() < 0.
        || theta.val() < 0.
        || !(0. ..=1.).contains(&recovery.val())
        || a.val() < 0.
        || a.val() >= d.val()
        || d.val() > 1.
    {
        let nan = T::from_f64(f64::NAN);
        return SchonbucherClaytonCopulaCdoAnalytics {
            lower_tail_dependence_lambda_l: nan,
            kendall_rank_correlation_tau: nan,
            expected_tranche_loss_fraction: nan,
            fair_tranche_par_spread: nan,
        };
    }
    let lgd = T::one() - recovery;
    let lambda_l = if theta.val() == 0. {
        T::zero()
    } else {
        (-T::from_f64(std::f64::consts::LN_2) / theta).exp()
    };
    let tau_k = theta / (theta + 2.);
    let (exp_tranche_loss, fair_spread) = tranche_legs(t, r, |u| {
        let h = hazard * u;
        if a.val() == 0. && !a.has_nonzero_derivative_lanes() && d.val() >= lgd.val() {
            // The whole-pool marginal also gives recovery risk at zero LGD.
            -(-h).exp_m1() * (lgd / d)
        } else {
            clayton_layer(h, theta, lgd, a, d, None)
        }
    });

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
    /// Change in normalized mezzanine loss per unit change in expected
    /// pool loss, holding recovery stress and factor loading fixed.
    pub systemic_index_hedge_ratio: T,
    /// Conditional mezzanine tranche loss fraction across systemic factor nodes `[-1.5, -0.5, 0.5, 1.5]`.
    pub quadrature_node_tranche_losses: [T; 4],
}

// Two recovery outcomes conditional on default. The deepest portion of
// the default region incurs stressed LGD, the rest recovers in full.
// Its unconditional probability keeps the single-name expected loss.
fn loss_event<T: Real>(p: T, lgd: T, stress: T) -> T {
    if stress.val() == 0. {
        T::zero()
    } else {
        p * (lgd / stress)
    }
}

/// Homogeneous limit of the Andersen, Sidenius & Basu factor recursion.
/// The input has no finite basket size. Five-year spreads use the 4.35
/// annuity convention. The four factor marks are conditional diagnostics.
pub fn evaluate_andersen_sidenius_basu_recursive_cdo<T: Real>(
    cfg: &AndersenSideniusBasuCdoConfig<T>,
) -> AndersenSideniusBasuCdoReport<T> {
    let p = -(-cfg.portfolio_hazard_rate * 5.).exp_m1();
    let beta = cfg.systemic_factor_loading;
    let rho = beta * beta;
    let lgd = cfg.baseline_lgd;
    let stress = (lgd * (T::one() + cfg.downturn_lgd_sensitivity * beta * 0.35)).min_val(T::one());
    let q = loss_event(p, lgd, stress);
    let a = T::from_f64(0.03);
    let d = cfg.mezzanine_detachment;
    let width = d - a;
    let quote = |lo, hi| {
        crate::try_gaussian_lhp_expected_tranche_loss_fraction(q, T::one() - stress, rho, lo, hi)
            .unwrap_or_else(|_| T::from_f64(f64::NAN))
            * (1e4 / 4.35)
    };
    let x = inv_norm_cdf(q);
    let v = (T::one() - rho).sqrt();
    let nodes = [-1.5, -0.5, 0.5, 1.5].map(|z| {
        let pd = if q.val() == 0. || q.val() == 1. {
            q
        } else if rho.val() == 1. {
            T::from_f64(f64::from(z < x.val()))
        } else {
            ((x - beta * z) / v).norm_cdf()
        };
        ((stress * pd - a) / width)
            .max_val(T::zero())
            .min_val(T::one())
    });
    let hedge = if stress.val() <= a.val() || q.val() == 0. {
        T::zero()
    } else if beta.val() == 0. {
        let mean = (lgd * p).val();
        if mean > a.val() && mean < d.val() {
            T::one() / width
        } else {
            T::zero()
        }
    } else if rho.val() == 1. {
        (stress.min_val(d) - a) / stress / width
    } else if q.val() == 1. {
        T::from_f64(f64::from(stress.val() <= d.val())) / width
    } else {
        // Differentiate the two capped Gaussian losses with respect to p LGD.
        let za = inv_norm_cdf(a / stress);
        let low = (za - v * x) / beta;
        let delta = if d.val() >= stress.val() {
            (-low).norm_cdf()
        } else {
            ql_math::normal_cdf_increment(low, (inv_norm_cdf(d / stress) - za) / beta)
        };
        delta / width
    };
    AndersenSideniusBasuCdoReport {
        conditional_downturn_lgd: stress,
        expected_portfolio_loss_pct: p * lgd,
        mezzanine_tranche_spread_bps: quote(a, d),
        senior_tranche_spread_bps: quote(d, T::from_f64(0.15)),
        systemic_index_hedge_ratio: hedge,
        quadrature_node_tranche_losses: nodes,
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
    /// Senior loss in basis points of original pool face.
    pub senior_tranche_expected_loss_bps: S,
    /// Equity tranche expected loss reduction due to expected-loss conservation.
    pub equity_tranche_loss_relocation_bps: S,
    /// Implied fixed-recovery correlation minus the specified correlation.
    /// NaN when the quote is unattainable or fails to identify a unique shift.
    pub implied_base_correlation_upward_shift: S,
}

// The first two amounts use pool face. The remaining equity amount uses
// equity face so it can also identify correlation on a very thin tranche.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum BaseLeg {
    Equity,
    Senior,
    RemainingEquity,
}
impl BaseLeg {
    fn price<T: Real>(self, p: T, g: T, rho: T, k: T) -> Result<T, crate::TrancheError> {
        use crate::try_gaussian_lhp_expected_tranche_loss as layer;
        match self {
            Self::Equity => layer(p, T::one() - g, rho, T::zero(), k),
            Self::Senior => layer(p, T::one() - g, rho, k, T::one()),
            Self::RemainingEquity => crate::lhp_layer::equity_shortfall_fraction(p, g, rho, k),
        }
    }
}

// Gaussian equity decreases with rho. Senior loss and the remaining
// equity fraction increase for an interior PD and 0 < K < LGD.
pub(super) fn implied_base_correlation<T: Real>(
    p: T,
    g: T,
    rho: T,
    k: T,
    leg: BaseLeg,
    target: T,
    original: T,
) -> Result<T, crate::TrancheError> {
    use crate::TrancheError as E;
    use ql_ad::Dual;
    if !(0. < p.val() && p.val() < 1. && k.val() > 0. && k.val() < g.val())
        || !target.all_lanes_finite()
        || (rho.val() > 0. && target.val() == 0.)
    {
        return Err(E::Unidentified);
    }
    let loss = |x| leg.price(p.val(), g.val(), x, k.val());
    let (lo, hi) = if leg == BaseLeg::Equity {
        (loss(1.)?, loss(0.)?)
    } else {
        (loss(0.)?, loss(1.)?)
    };
    if !(hi > lo && (lo..=hi).contains(&target.val())) {
        return Err(E::Unidentified);
    }
    let diff = target - original;
    if diff.val() == 0. && !diff.has_nonzero_derivative_lanes() {
        return Ok(rho);
    }
    let root = ql_math::try_brent_solve(
        |x| loss(x).map(|v| v - target.val()),
        0.,
        1.,
        1e-14,
        100,
        |_| E::Unidentified,
    )?;
    if ![p, g, rho, k, target]
        .iter()
        .any(T::has_nonzero_derivative_lanes)
    {
        return Ok(T::from_f64(root));
    }
    let c = Dual::<1>::from_value;
    let slope = leg
        .price(c(p.val()), c(g.val()), Dual::variable(root, 0), c(k.val()))?
        .d[0];
    ql_ad::try_ift_lift_1d_fallible(
        root,
        slope,
        |x| leg.price(p, g, x, k).map(|v| v - target),
        |_| E::Unidentified,
    )
}

/// Homogeneous factor-copula comparison with two conditional recovery
/// outcomes. Senior and equity changes offset in units of original pool face.
pub fn evaluate_burtschell_gregory_laurent_random_recovery_cdo<S: Real>(
    cfg: &BurtschellGregoryLaurentRandomRecoveryCdoSpec<S>,
) -> BurtschellGregoryLaurentRandomRecoveryCdoReport<S> {
    let p = cfg.portfolio_default_probability;
    let g = cfg.baseline_loss_given_default;
    let rho = cfg.factor_default_correlation_rho;
    let k = cfg.senior_tranche_attachment;
    let stress = g - (S::one() - g) * (-cfg.recovery_mark_down_sensitivity * rho * 2.2).exp_m1();
    let layer = |pd, lgd| {
        crate::try_gaussian_lhp_expected_tranche_loss(pd, S::one() - lgd, rho, k, S::one())
            .unwrap_or_else(|_| S::from_f64(f64::NAN))
    };
    let original = layer(p, g);
    let senior = layer(loss_event(p, g, stress), stress);
    let shift = ql_ad::TapeScope::rollback_on_err(|| {
        implied_base_correlation(p, g, rho, k, BaseLeg::Senior, senior, original)
    })
    .map(|x| x - rho)
    .unwrap_or_else(|_| S::from_f64(f64::NAN));
    BurtschellGregoryLaurentRandomRecoveryCdoReport {
        stressed_tail_loss_given_default: stress,
        senior_tranche_expected_loss_bps: senior * 1e4,
        equity_tranche_loss_relocation_bps: (senior - original) * 1e4,
        implied_base_correlation_upward_shift: shift,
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

/// Krekel's discrete recovery construction with a stressed and a full
/// recovery state. The stressed state occupies the lowest p LGD / LGDstress
/// Gaussian trigger quantile. Spreads use a five-year half-loss annuity.
pub fn evaluate_krekel_distressed_stochastic_recovery_cdo_tranche<S: Real>(
    spec: &KrekelStochasticRecoveryCdoSpec<S>,
) -> KrekelStochasticRecoveryCdoMetrics<S> {
    let p = spec.portfolio_default_probability;
    let r = spec.baseline_mean_recovery;
    let rho = spec.asset_default_correlation;
    let stress = r * (-spec.stochastic_recovery_markdown_beta * rho * (S::one() + p)).exp();
    let base = S::one() - r;
    let g = S::one() - stress;
    let loss = crate::try_gaussian_lhp_expected_tranche_loss_fraction(
        loss_event(p, base, g),
        stress,
        rho,
        spec.senior_tranche_attachment,
        spec.senior_tranche_detachment,
    )
    .unwrap_or_else(|_| S::from_f64(f64::NAN));
    KrekelStochasticRecoveryCdoMetrics {
        tail_stressed_recovery_rate: stress,
        stochastic_lgd_amplification: g / base,
        senior_tranche_expected_loss: loss,
        krekel_senior_tranche_spread_bps: loss * 2000. / (S::one() - loss * 0.5),
    }
}

/// Input specification for the Frey & McNeil (2003) latent-variable normal-variance-mixture
/// dependent defaults and tail-risk CDO tranche model
/// (`evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FreyMcNeilDependentDefaultsCdoSpec<S: Real> {
    /// Marginal obligor default probability ($p > 0$).
    pub marginal_default_probability: S,
    /// Latent asset correlation $\rho$ with factor loading $\sqrt{\rho}$.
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
/// model (*Journal of Risk* 6(1), 59–92). The spread uses one year,
/// no discounting and half the terminal expected loss on the fee leg
/// for the layer from the supplied attachment to LGD.
#[inline]
pub fn evaluate_frey_mcneil_dependent_defaults_latent_variable_cdo<S: Real>(
    spec: &FreyMcNeilDependentDefaultsCdoSpec<S>,
) -> FreyMcNeilDependentDefaultsCdoMetrics<S> {
    use super::lhp_and_base_corr::{student_layer, student_loss_99};
    let p = spec.marginal_default_probability;
    let rho = spec.latent_factor_correlation;
    let eta = spec.inverse_tail_degrees_of_freedom;
    let k = spec.senior_attachment_point;
    let lgd = spec.loss_given_default;
    let r = S::one() - lgd;
    let end = lgd.max_val(k);
    let gaussian = if rho.val() == 1. || p.val() == 0. || p.val() == 1. {
        S::from_f64(f64::from(p.val() > 0.01))
    } else if rho.val() == 0. {
        p
    } else {
        ((inv_norm_cdf(p) + rho.sqrt() * inv_norm_cdf(0.99)) / (S::one() - rho).sqrt()).norm_cdf()
    };
    let gaussian_copula_tail_loss_quantile = lgd * gaussian;
    let (tail, q, loss) = if eta.val() == 0. && !eta.has_nonzero_derivative_lanes() {
        let loss = crate::try_gaussian_lhp_expected_tranche_loss_fraction(p, r, rho, k, end)
            .unwrap_or_else(|_| S::from_f64(f64::NAN));
        (S::from_f64(f64::from(rho.val() == 1.)), gaussian, loss)
    } else {
        ql_ad::TapeScope::rollback_on_err(|| {
            let nu = S::one() / eta;
            let tail =
                ql_math::student_t_copula_tail(rho, nu).map_err(|_| crate::TrancheError::Domain)?;
            let q = student_loss_99(p, rho, nu)?;
            let loss = student_layer(p, r, rho, nu, k, end)?;
            Ok::<_, crate::TrancheError>((tail, q, loss))
        })
        .unwrap_or_else(|_| {
            let nan = S::from_f64(f64::NAN);
            (nan, nan, nan)
        })
    };

    FreyMcNeilDependentDefaultsCdoMetrics {
        upper_tail_dependence_coefficient: tail,
        gaussian_copula_tail_loss_quantile,
        mixture_copula_tail_loss_quantile: lgd * q,
        senior_tranche_spread_bps: loss * 10000. / (S::one() - loss * 0.5),
    }
}
