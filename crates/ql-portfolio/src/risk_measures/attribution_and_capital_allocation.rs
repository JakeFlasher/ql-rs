//! Euler and axiomatic capital allocation, factor/Brinson/fixed-income/timing attribution, and ENB.

use super::empirical_and_drawdown::{
    EmpiricalTail, dot, gaussian_expected_shortfall, validate_confidence,
};
use crate::allocation::{binary_unit, euler_exposures, exposure_unit, rank_one_euler};
use ql_ad::{Real, ScaledJetCoeff as Wide, TapeScope, TapeVar};
use ql_math::sample_moments::OrderedSum;

#[derive(Clone, Debug, PartialEq)]
pub struct EulerRiskAllocation {
    pub es: f64,
    pub marginal_es: Vec<f64>,
    pub component_es: Vec<f64>,
}

pub type EulerEsAllocation = EulerRiskAllocation;

// A rounded factorization or rounded component risks can mask the hedge.
// Contract the quoted covariance before rounding in that case.
fn hedge_variance<T: Real>(
    variance: T,
    peak: f64,
    weights: &[T],
    scale: Wide,
    covariance: impl Fn(usize, usize) -> T,
) -> T {
    if peak == 0. || variance.val() > f64::EPSILON.sqrt() * peak * peak {
        return variance;
    }
    let mut terms = Vec::with_capacity(weights.len() * weights.len());
    for (i, &a) in weights.iter().enumerate() {
        for (j, &b) in weights.iter().enumerate() {
            terms.push((scale, [a, covariance(i, j), b]));
        }
    }
    TapeScope::rollback_on_err(|| {
        let direct = T::sum_products(&terms);
        (direct.val() >= 0. && direct.all_lanes_finite())
            .then_some(direct)
            .ok_or(())
    })
    .unwrap_or(variance)
}

/// Euler allocation of Gaussian ES through one reverse tape pass.
pub fn euler_gaussian_es_allocation_aad(
    means: &[f64],
    covariance: &[Vec<f64>],
    weights: &[f64],
    confidence: f64,
) -> EulerRiskAllocation {
    if means.len() != weights.len()
        || covariance.len() != weights.len()
        || covariance.iter().any(|row| row.len() != weights.len())
    {
        return EulerRiskAllocation {
            es: 0.0,
            marginal_es: vec![0.0; weights.len()],
            component_es: vec![0.0; weights.len()],
        };
    }
    let factors = crate::allocation::hedge_factors(covariance, weights);
    gaussian_es_with_flag(means, covariance, weights, confidence, factors.as_ref()).allocation
}

fn gaussian_es_with_flag(
    means: &[f64],
    covariance: &[Vec<f64>],
    weights: &[f64],
    confidence: f64,
    factors: Option<&crate::allocation::CovarianceFactors>,
) -> CheckedEulerRiskAllocationV16 {
    let guard = TapeScope::guard_with_capacity(weights.len() * weights.len() * 4 + 32);
    let vars: Vec<TapeVar<f64>> = weights
        .iter()
        .map(|&w| TapeScope::with_active(|tape| tape.input(w)))
        .collect();
    let terms: Vec<_> = vars
        .iter()
        .zip(means)
        .map(|(&w, &m)| (Wide::from_f64(m), [w]))
        .collect();
    let mean = TapeVar::sum_products(&terms);
    let (exposures, unit, peak) = euler_exposures(covariance, &vars);
    let variance = if let Some(factors) = factors {
        factors.variance(&exposures)
    } else {
        let mut value = TapeVar::zero();
        for i in 0..exposures.len() {
            value += covariance[i][i] * exposures[i] * exposures[i];
            for j in (i + 1)..exposures.len() {
                value += (covariance[i][j] + covariance[j][i]) * exposures[i] * exposures[j];
            }
        }
        value
    };
    let variance = hedge_variance(variance, peak, &exposures, Wide::from_f64(1.), |i, j| {
        TapeVar::from_f64(covariance[i][j])
    });
    let non_differentiable = variance.val == 0.0;
    let sigma = if non_differentiable {
        TapeVar::zero()
    } else {
        variance.sqrt() * unit
    };
    let es = gaussian_expected_shortfall(mean, sigma, confidence);
    let adjoints = TapeScope::gradient_from(es);
    let marginal: Vec<f64> = vars.iter().map(|v| adjoints.gradient(*v)).collect();
    let component: Vec<f64> = weights
        .iter()
        .zip(&marginal)
        .map(|(&w, &m)| w * m)
        .collect();
    let allocation = EulerRiskAllocation {
        es: es.val,
        marginal_es: marginal,
        component_es: component,
    };
    let _ = guard.stop();
    CheckedEulerRiskAllocationV16 {
        allocation,
        non_differentiable,
    }
}

/// Exact scenario Euler allocation using the fractional Acerbi--Tasche tail
/// weights. Rows are asset returns and `weights` are portfolio exposures.
pub fn euler_scenario_es_allocation(
    scenarios: &[Vec<f64>],
    weights: &[f64],
    confidence: f64,
) -> EulerRiskAllocation {
    let alpha = validate_confidence(confidence);
    if scenarios.is_empty() || scenarios.iter().any(|row| row.len() != weights.len()) {
        return EulerRiskAllocation {
            es: 0.0,
            marginal_es: vec![0.0; weights.len()],
            component_es: vec![0.0; weights.len()],
        };
    }
    let mut pnl: Vec<(f64, usize)> = scenarios
        .iter()
        .enumerate()
        .map(|(i, row)| (dot(row, weights), i))
        .collect();
    pnl.sort_by(|a, b| a.0.total_cmp(&b.0));
    let tail = EmpiricalTail::new(scenarios.len(), alpha);
    let es = -tail.average(&pnl, |row| row.0);
    let marginal: Vec<_> = (0..weights.len())
        .map(|j| -tail.average(&pnl, |&(_, i)| scenarios[i][j]))
        .collect();
    let component: Vec<f64> = weights
        .iter()
        .zip(&marginal)
        .map(|(&w, &m)| w * m)
        .collect();
    EulerRiskAllocation {
        es,
        marginal_es: marginal,
        component_es: component,
    }
}

/// The zero covariance-norm selects the zero norm subgradient; directional
/// norm derivatives there need not equal this finite selection.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckedEulerRiskAllocationV16 {
    pub allocation: EulerRiskAllocation,
    pub non_differentiable: bool,
}

pub fn try_euler_gaussian_es_allocation_v16(
    means: &[f64],
    covariance: &[Vec<f64>],
    weights: &[f64],
    confidence: f64,
) -> Result<CheckedEulerRiskAllocationV16, &'static str> {
    let n = weights.len();
    if n == 0
        || means.len() != n
        || covariance.len() != n
        || covariance.iter().any(|r| r.len() != n)
        || means
            .iter()
            .chain(weights)
            .chain(covariance.iter().flatten())
            .any(|v| !v.is_finite())
        || confidence <= 0.5
        || confidence >= 1.0
        || !confidence.is_finite()
    {
        return Err("invalid ES input");
    }
    let factors =
        crate::allocation::validate_covariance(covariance, true).map_err(|e| match e {
            crate::AllocationError::InvalidDimensions => "asymmetric covariance",
            _ => "indefinite covariance",
        })?;
    let report = gaussian_es_with_flag(means, covariance, weights, confidence, Some(&factors));
    let allocation = &report.allocation;
    if !allocation.es.is_finite()
        || allocation
            .marginal_es
            .iter()
            .chain(&allocation.component_es)
            .any(|v| !v.is_finite())
    {
        return Err("non-finite ES output");
    }
    Ok(report)
}

#[derive(Clone, Debug, PartialEq)]
pub struct FactorRiskAttribution<T: Real> {
    pub total_volatility: T,
    pub systematic_volatility: T,
    pub idiosyncratic_volatility: T,
    pub portfolio_betas: Vec<T>,
    pub factor_risk_contributions: Vec<T>,
    pub idiosyncratic_risk_contribution: T,
    pub r_squared: T,
}

pub fn factor_risk_attribution<T: Real>(
    weights: &[T],
    factor_loadings: &[Vec<T>],
    factor_covariance: &[Vec<T>],
    idiosyncratic_vars: &[T],
) -> FactorRiskAttribution<T> {
    let n = weights.len();
    let k = factor_covariance.len();
    assert!(
        factor_loadings.len() == n
            && idiosyncratic_vars.len() == n
            && factor_loadings
                .iter()
                .chain(factor_covariance)
                .all(|row| row.len() == k),
        "inconsistent factor dimensions"
    );
    let one = Wide::from_f64(1.);
    let betas: Vec<_> = (0..k)
        .map(|f| {
            let terms: Vec<_> = (0..n)
                .map(|i| (one, [weights[i], factor_loadings[i][f]]))
                .collect();
            T::sum_products(&terms)
        })
        .collect();
    if idiosyncratic_vars
        .iter()
        .all(|v| v.same_value_and_risk(&T::zero()))
        && let Some((sigma, risk)) = rank_one_euler(factor_covariance, &betas)
    {
        return FactorRiskAttribution {
            total_volatility: sigma,
            systematic_volatility: sigma,
            idiosyncratic_volatility: T::zero(),
            portfolio_betas: betas,
            factor_risk_contributions: risk,
            idiosyncratic_risk_contribution: T::zero(),
            r_squared: if sigma.val() == 0. {
                T::zero()
            } else {
                T::one()
            },
        };
    }
    // Scale variance terms by a common exposure before rounding.
    let systematic = betas.iter().enumerate().map(|(i, b)| {
        let v = factor_covariance[i][i].val();
        b.val().abs() * v.abs().sqrt()
    });
    let specific = weights
        .iter()
        .zip(idiosyncratic_vars)
        .map(|(w, v)| w.val().abs() * v.val().abs().sqrt());
    let peak = systematic.fold(0., f64::max);
    let unit = exposure_unit(specific.fold(peak, f64::max));
    let scale = one / unit / unit;
    let components: Vec<_> = factor_covariance
        .iter()
        .zip(&betas)
        .map(|(row, &b)| {
            let terms: Vec<_> = row
                .iter()
                .zip(&betas)
                .map(|(&c, &x)| (scale, [b, c, x]))
                .collect();
            T::sum_products(&terms)
        })
        .collect();
    let sys_var = hedge_variance(
        dot(&components, &vec![T::one(); k]),
        peak / unit,
        &betas,
        scale,
        |i, j| factor_covariance[i][j],
    );
    let terms: Vec<_> = (0..n)
        .map(|i| (scale, [weights[i], weights[i], idiosyncratic_vars[i]]))
        .collect();
    let idio_var = T::sum_products(&terms);
    // At the origin select the zero norm subgradient, as for Gaussian ES.
    let volatility = |v: T| if v.val() <= 0. { T::zero() } else { v.sqrt() };
    let tot_var = sys_var + idio_var;
    let tot_vol = volatility(tot_var);
    let (frc, irc, r_squared) = if tot_vol.val() == 0. {
        (vec![T::zero(); k], T::zero(), T::zero())
    } else {
        let frc = components.iter().map(|&v| v / tot_vol * unit).collect();
        (frc, idio_var / tot_vol * unit, sys_var / tot_var)
    };
    FactorRiskAttribution {
        total_volatility: tot_vol * unit,
        systematic_volatility: volatility(sys_var) * unit,
        idiosyncratic_volatility: volatility(idio_var) * unit,
        portfolio_betas: betas,
        factor_risk_contributions: frc,
        idiosyncratic_risk_contribution: irc,
        r_squared,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MinimumTorsionEnbReport<T: Real> {
    pub enb: T,
    pub risk_contributions: Vec<T>,
    pub probabilities: Vec<T>,
    pub portfolio_variance: T,
}

// Apply the principal root of the correlation matrix to σ ∘ w.
// The SVD of the validated correlation factor gives C = U D² Uᵀ.
fn torsion_exposures<T: Real>(
    weights: &[T],
    cov: &[Vec<T>],
    loading: &[Vec<f64>],
) -> Result<Vec<T>, String> {
    use nalgebra::{DMatrix, linalg::SVD};

    let n = weights.len();
    let sig: Vec<_> = (0..n).map(|i| cov[i][i].sqrt()).collect();
    let x: Vec<_> = weights.iter().zip(&sig).map(|(&w, &s)| s * w).collect();
    let correlation = |i: usize, j: usize| {
        let (a, b) = if sig[i].val() < sig[j].val() {
            (sig[i], sig[j])
        } else {
            (sig[j], sig[i])
        };
        (cov[i][j] / a / b + cov[j][i] / a / b) * 0.5
    };
    if n == 1 {
        return Ok(x);
    }
    if n == 2 {
        // Explicit common and spread modes also avoid cancellation in a near hedge.
        let r = correlation(0, 1);
        let plus = (T::one() + r).sqrt() * 0.5 * (x[0] + x[1]);
        let minus = (T::one() - r).sqrt() * 0.5 * (x[0] - x[1]);
        return Ok(vec![plus + minus, plus - minus]);
    }
    let factor = DMatrix::from_fn(n, n, |i, j| loading[i][j] / sig[i].val());
    let svd = SVD::try_new_unordered(factor, true, false, f64::EPSILON, n.saturating_mul(64))
        .ok_or("correlation square root did not converge")?;
    let u = svd.u.ok_or("missing correlation modes")?;
    let d = svd.singular_values;
    if d.iter().any(|v| !v.is_finite() || *v <= 0.) {
        return Err("singular correlation square root".into());
    }
    let rotate = |input: &[T], transpose: bool| -> Vec<T> {
        (0..n)
            .map(|i| {
                (0..n).fold(T::zero(), |sum, j| {
                    sum + input[j] * if transpose { u[(j, i)] } else { u[(i, j)] }
                })
            })
            .collect()
    };
    let modes = rotate(&x, true);
    let mut out: Vec<_> = (0..n).map(|i| modes[i] * d[i]).collect();
    if cov
        .iter()
        .flatten()
        .any(|x| x.has_nonzero_derivative_lanes())
    {
        // In the eigenbasis the first and quadratic corrections solve
        // D K + K D = Uᵀ δC U and D L + L D = −K². Repeated roots are safe.
        let mut delta_u = vec![vec![T::zero(); n]; n];
        for i in 0..n {
            for j in 0..i {
                let r = correlation(i, j);
                let delta = r - r.val();
                for k in 0..n {
                    delta_u[i][k] += delta * u[(j, k)];
                    delta_u[j][k] += delta * u[(i, k)];
                }
            }
        }
        let mut first = vec![vec![T::zero(); n]; n];
        for i in 0..n {
            for j in 0..=i {
                let h = (0..n).fold(T::zero(), |v, k| v + delta_u[k][j] * u[(k, i)]);
                first[i][j] = h / (d[i] + d[j]);
                first[j][i] = first[i][j];
            }
        }
        for i in 0..n {
            for j in 0..n {
                let mut correction = first[i][j];
                if T::needs_second_order() {
                    let square = (0..n).fold(T::zero(), |v, k| v + first[i][k] * first[k][j]);
                    correction -= square / (d[i] + d[j]);
                }
                out[i] += correction * modes[j];
            }
        }
    }
    Ok(rotate(&out, false))
}

/// Effective number of bets from Meucci's Riccati approximation to minimum
/// torsion. This uses the principal correlation square root and requires
/// a positive-definite covariance. The zero portfolio has no risk shares
/// and retains the zero-entropy convention (one effective bet).
pub fn try_effective_number_of_bets_minimum_torsion<T: Real>(
    weights: &[T],
    cov: &[Vec<T>],
) -> Result<MinimumTorsionEnbReport<T>, String> {
    TapeScope::rollback_on_err(|| {
        if weights.len() != cov.len() || weights.iter().any(|x| !x.all_lanes_finite()) {
            return Err("invalid dimensions or weights".into());
        }
        let (_, loading) = ql_math::covariance_factors(cov, false)
            .map_err(|_| "invalid or singular covariance")?;
        let exposures = torsion_exposures(weights, cov, &loading)?;
        let contributions: Vec<_> = exposures.iter().map(|&x| x * x).collect();
        let variance = contributions.iter().fold(T::zero(), |s, &x| s + x);
        if !variance.all_lanes_finite() || contributions.iter().any(|v| !v.all_lanes_finite()) {
            return Err("non-finite torsion variance".into());
        }
        let scale = exposures.iter().map(|x| x.val().abs()).fold(0., f64::max);
        let mut p = vec![T::zero(); weights.len()];
        let mut entropy = T::zero();
        if scale > 0. {
            let mut total = T::zero();
            for (v, &x) in p.iter_mut().zip(&exposures) {
                let y = x / scale;
                *v = y * y;
                total += *v;
            }
            for v in &mut p {
                *v /= total;
                if v.val() > 0. {
                    entropy -= *v * v.ln();
                }
            }
        }
        let enb = entropy.exp();
        if !enb.all_lanes_finite() || p.iter().any(|v| !v.all_lanes_finite()) {
            return Err("non-finite torsion probabilities".into());
        }
        Ok(MinimumTorsionEnbReport {
            enb,
            risk_contributions: contributions,
            probabilities: p,
            portfolio_variance: variance,
        })
    })
}

pub fn effective_number_of_bets_minimum_torsion<T: Real>(
    weights: &[T],
    cov: &[Vec<T>],
) -> MinimumTorsionEnbReport<T> {
    try_effective_number_of_bets_minimum_torsion(weights, cov).expect("invalid covariance")
}

#[derive(Clone, Debug, PartialEq)]
pub struct BaconCarinoMultiPeriodBrinsonSpec<T: Real = f64> {
    pub portfolio_weights_by_period: Vec<Vec<T>>,
    pub benchmark_weights_by_period: Vec<Vec<T>>,
    pub portfolio_returns_by_period: Vec<Vec<T>>,
    pub benchmark_returns_by_period: Vec<Vec<T>>,
    pub fx_spot_returns_by_sector: Vec<T>,
    pub foreign_cash_rates_by_sector: Vec<T>,
    pub domestic_cash_rate: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BaconCarinoMultiPeriodBrinsonReport<T: Real = f64> {
    pub cumulative_portfolio_return: T,
    pub cumulative_benchmark_return: T,
    /// Relative wealth, (1 + cumulative portfolio return) / (1 + cumulative benchmark return) − 1.
    pub total_geometric_active_return: T,
    /// Cariño effects add to the arithmetic difference in cumulative returns.
    pub carino_linked_allocation_total: T,
    pub carino_linked_selection_total: T,
    pub carino_linked_interaction_total: T,
    /// Arithmetic active return less the three linked effects.
    pub multi_period_linking_residual: T,
    pub karnosky_singer_currency_allocation: T,
    pub karnosky_singer_local_excess_allocation: T,
}

// Divided difference of log(1+r). Near equality the relative change
// preserves both derivatives, including the curvature at a tie.
fn carino<T: Real>(p: T, b: T) -> T {
    // Reversing the same two returns must produce exactly the same multiplier.
    let (p, b) = if p.val() < b.val() { (b, p) } else { (p, b) };
    let d = p - b;
    let base = b + 1.;
    if d.val().abs() <= 0.25 * base.val() {
        ql_math::ou_moments::log_ratio(d / base) / base
    } else {
        (p.ln_1p() - b.ln_1p()) / d
    }
}

struct Link<T> {
    portfolio: T,
    benchmark: T,
    arithmetic: T,
    log_relative: T,
    carino: T,
    menchero: T,
}

// Keep even small corrections when opposite periods offset. The active
// return can be much smaller than either period's contribution.
fn linked_total<T: Real>(terms: OrderedSum<T>) -> T {
    let (main, correction) = terms.split_value();
    main + correction
}

// Evaluate both logarithmic means in log wealth. Keep the paired log
// differences separate, since rounded cumulative returns can coincide.
fn link_returns<T: Real>(portfolio: &[T], benchmark: &[T]) -> Link<T> {
    use ql_math::ou_moments::decay_ratio;
    assert_eq!(
        portfolio.len(),
        benchmark.len(),
        "unpaired return histories"
    );
    let compound = |returns: &[T]| {
        let mut acc = OrderedSum::default();
        for &r in returns {
            acc.add(r.ln_1p());
        }
        acc.value()
    };
    let p = compound(portfolio);
    let b = compound(benchmark);
    let mut relative = OrderedSum::default();
    for (&x, &y) in portfolio.iter().zip(benchmark) {
        relative.add((x - y) * carino(x, y));
    }
    let d = linked_total(relative);
    let (high, gap, sign) = if d.val() >= 0. {
        (p, d, 1.)
    } else {
        (b, -d, -1.)
    };
    let ratio = decay_ratio(gap);
    let n = portfolio.len() as f64;
    let menchero = if n == 0. {
        T::zero()
    } else {
        (high * ((n - 1.) / n)).exp() * ratio / decay_ratio(gap / n)
    };
    Link {
        portfolio: p.exp_m1(),
        benchmark: b.exp_m1(),
        arithmetic: -(-gap).exp_m1() * high.exp() * sign,
        log_relative: d,
        carino: (-high).exp() / ratio,
        menchero,
    }
}

// Brinson–Fachler allocation, selection and interaction for beginning-of-period weights.
fn brinson_period<T: Real>(wp: &[T], wb: &[T], rp: &[T], rb: &[T]) -> [T; 5] {
    assert!(
        wp.len() == wb.len() && wp.len() == rp.len() && wp.len() == rb.len(),
        "inconsistent sector dimensions"
    );
    let p = dot(wp, rp);
    let b = dot(wb, rb);
    let mut allocation = T::zero();
    let mut selection = T::zero();
    let mut interaction = T::zero();
    for i in 0..wp.len() {
        let dw = wp[i] - wb[i];
        let dr = rp[i] - rb[i];
        allocation += dw * (rb[i] - b);
        selection += wb[i] * dr;
        interaction += dw * dr;
    }
    [p, b, allocation, selection, interaction]
}

fn active_allocation<T: Real>(wp: &[T], wb: &[T], returns: &[T]) -> T {
    let base = dot(wb, returns);
    let mut total = T::zero();
    for i in 0..wp.len() {
        total += (wp[i] - wb[i]) * (returns[i] - base);
    }
    total
}

/// Link simple period returns with Cariño's arithmetic attribution.
/// The optional Karnosky–Singer breakdown uses first-period sector weights
/// and additive local and currency premiums. Trailing sectors without FX
/// and foreign cash inputs are domestic. Empty FX data omit this breakdown.
#[inline]
pub fn evaluate_bacon_carino_brinson_and_karnosky_singer_attribution<T: Real>(
    s: &BaconCarinoMultiPeriodBrinsonSpec<T>,
) -> BaconCarinoMultiPeriodBrinsonReport<T> {
    let m = s.portfolio_weights_by_period.len();
    assert!(
        s.benchmark_weights_by_period.len() == m
            && s.portfolio_returns_by_period.len() == m
            && s.benchmark_returns_by_period.len() == m,
        "inconsistent attribution periods"
    );
    let n_fx = s.fx_spot_returns_by_sector.len();
    assert_eq!(
        n_fx,
        s.foreign_cash_rates_by_sector.len(),
        "unpaired FX and cash rates"
    );
    assert!(
        n_fx == 0 || m > 0 && n_fx <= s.portfolio_weights_by_period[0].len(),
        "FX data exceed first-period sectors"
    );
    let mut rp = Vec::with_capacity(m);
    let mut rb = Vec::with_capacity(m);
    let mut aa = OrderedSum::default();
    let mut ss = OrderedSum::default();
    let mut ii = OrderedSum::default();
    for t in 0..m {
        let [p, b, a, selection, interaction] = brinson_period(
            &s.portfolio_weights_by_period[t],
            &s.benchmark_weights_by_period[t],
            &s.portfolio_returns_by_period[t],
            &s.benchmark_returns_by_period[t],
        );
        rp.push(p);
        rb.push(b);
        let k = carino(p, b);
        aa.add(a * k);
        ss.add(selection * k);
        ii.add(interaction * k);
    }
    let link = link_returns(&rp, &rb);
    let alloc = linked_total(aa) / link.carino;
    let sel = linked_total(ss) / link.carino;
    let inter = linked_total(ii) / link.carino;
    let residual = link.arithmetic - (alloc + sel + inter);
    let (kcur, kloc) = if n_fx == 0 {
        (T::zero(), T::zero())
    } else {
        let wp = &s.portfolio_weights_by_period[0];
        let wb = &s.benchmark_weights_by_period[0];
        let mut currency = vec![T::zero(); wp.len()];
        let mut local = s.benchmark_returns_by_period[0].clone();
        for i in 0..wp.len() {
            let cash = if i < n_fx {
                let foreign = s.foreign_cash_rates_by_sector[i];
                currency[i] = s.fx_spot_returns_by_sector[i] + foreign - s.domestic_cash_rate;
                foreign
            } else {
                s.domestic_cash_rate
            };
            local[i] -= cash;
        }
        (
            active_allocation(wp, wb, &currency),
            active_allocation(wp, wb, &local),
        )
    };
    BaconCarinoMultiPeriodBrinsonReport {
        cumulative_portfolio_return: link.portfolio,
        cumulative_benchmark_return: link.benchmark,
        total_geometric_active_return: link.log_relative.exp_m1(),
        carino_linked_allocation_total: alloc,
        carino_linked_selection_total: sel,
        carino_linked_interaction_total: inter,
        multi_period_linking_residual: residual,
        karnosky_singer_currency_allocation: kcur,
        karnosky_singer_local_excess_allocation: kloc,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColinBaconCampisiFixedIncomeAttributionSpec<T: Real = f64> {
    pub portfolio_total_return: T,
    pub benchmark_total_return: T,
    pub portfolio_coupon_yield: T,
    pub benchmark_coupon_yield: T,
    pub portfolio_eff_duration: T,
    pub benchmark_eff_duration: T,
    pub portfolio_spread_duration: T,
    pub benchmark_spread_duration: T,
    pub parallel_treasury_shift: T,
    pub portfolio_key_rate_twist_shift: T,
    pub benchmark_key_rate_twist_shift: T,
    pub portfolio_credit_spread_change: T,
    pub benchmark_credit_spread_change: T,
    pub fx_spot_return: T,
    pub domestic_cash_rate: T,
    pub foreign_cash_rate: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColinBaconCampisiFixedIncomeAttributionReport<T: Real = f64> {
    pub active_income_effect: T,
    pub active_treasury_shift_effect: T,
    pub active_treasury_twist_effect: T,
    pub active_spread_allocation_effect: T,
    pub active_security_selection_residual: T,
    pub total_active_local_return: T,
    pub campisi_identity_conservation_error: T,
    pub karnosky_singer_forward_hedge_carry: T,
    pub karnosky_singer_unhedged_currency_surprise: T,
}

/// Coupon income and returns are for the attribution period. Yield and spread
/// changes are decimal shifts. A widening spread lowers local return.
/// The separate FX overlay uses additive spot and cash returns for that period.
#[inline]
pub fn evaluate_colin_bacon_campisi_fixed_income_attribution<T: Real>(
    s: &ColinBaconCampisiFixedIncomeAttributionSpec<T>,
) -> ColinBaconCampisiFixedIncomeAttributionReport<T> {
    let active = s.portfolio_total_return - s.benchmark_total_return;
    let income = s.portfolio_coupon_yield - s.benchmark_coupon_yield;
    let treasury =
        -(s.portfolio_eff_duration - s.benchmark_eff_duration) * s.parallel_treasury_shift;
    let twist = -(s.portfolio_eff_duration * s.portfolio_key_rate_twist_shift
        - s.benchmark_eff_duration * s.benchmark_key_rate_twist_shift);
    let spread = -(s.portfolio_spread_duration * s.portfolio_credit_spread_change
        - s.benchmark_spread_duration * s.benchmark_credit_spread_change);
    let residual = active - income - treasury - twist - spread;
    let carry = s.domestic_cash_rate - s.foreign_cash_rate;
    let currency = s.fx_spot_return - carry;
    ColinBaconCampisiFixedIncomeAttributionReport {
        active_income_effect: income,
        active_treasury_shift_effect: treasury,
        active_treasury_twist_effect: twist,
        active_spread_allocation_effect: spread,
        active_security_selection_residual: residual,
        total_active_local_return: income + treasury + twist + spread + residual,
        campisi_identity_conservation_error: income + treasury + twist + spread + residual - active,
        karnosky_singer_forward_hedge_carry: carry,
        karnosky_singer_unhedged_currency_surprise: currency,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct KarnoskySingerMencheroAttributionSpec<T: Real = f64> {
    pub portfolio_asset_weights: Vec<T>,
    pub benchmark_asset_weights: Vec<T>,
    pub portfolio_currency_weights: Vec<T>,
    pub benchmark_currency_weights: Vec<T>,
    pub local_portfolio_returns: Vec<T>,
    pub local_benchmark_returns: Vec<T>,
    pub local_eurodollar_rates: Vec<T>,
    pub base_eurodollar_rate: T,
    pub spot_fx_returns: Vec<T>,
    pub multi_period_port_returns: Vec<T>,
    pub multi_period_bench_returns: Vec<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KarnoskySingerMencheroAttributionReport<T: Real = f64> {
    pub karnosky_singer_market_allocation: T,
    pub karnosky_singer_security_selection: T,
    pub karnosky_singer_currency_management: T,
    pub karnosky_singer_active_return_error: T,
    pub menchero_natural_scaling_multiplier: T,
    /// Menchero links the arithmetic difference of the two compounded returns.
    pub cumulative_active_return: T,
    pub menchero_multi_period_linking_error: T,
}

/// Karnosky–Singer uses continuously compounded returns and separate market
/// and currency weights. Each list indexes the same local cash rates from
/// the first slot. A trailing cash position can share a currency with stock.
/// Menchero uses the separate histories of simple period returns.
#[inline]
pub fn evaluate_karnosky_singer_multicurrency_and_menchero_attribution<T: Real>(
    s: &KarnoskySingerMencheroAttributionSpec<T>,
) -> KarnoskySingerMencheroAttributionReport<T> {
    let n = s.portfolio_asset_weights.len();
    let c = s.portfolio_currency_weights.len();
    assert!(
        s.benchmark_asset_weights.len() == n
            && s.local_portfolio_returns.len() == n
            && s.local_benchmark_returns.len() == n,
        "inconsistent market dimensions"
    );
    assert!(
        s.benchmark_currency_weights.len() == c
            && s.spot_fx_returns.len() == c
            && s.local_eurodollar_rates.len() == n.max(c),
        "inconsistent currency dimensions"
    );
    let p = &s.multi_period_port_returns;
    let b = &s.multi_period_bench_returns;
    let link = link_returns(p, b);
    let market: Vec<_> = (0..n)
        .map(|i| s.local_benchmark_returns[i] - s.local_eurodollar_rates[i])
        .collect();
    let currency: Vec<_> = (0..c)
        .map(|i| s.spot_fx_returns[i] + s.local_eurodollar_rates[i] - s.base_eurodollar_rate)
        .collect();
    let mkt = active_allocation(
        &s.portfolio_asset_weights,
        &s.benchmark_asset_weights,
        &market,
    );
    let ccy = active_allocation(
        &s.portfolio_currency_weights,
        &s.benchmark_currency_weights,
        &currency,
    );
    let mut sec = T::zero();
    let mut portfolio_total = dot(&s.portfolio_currency_weights, &currency);
    let benchmark_total =
        dot(&s.benchmark_asset_weights, &market) + dot(&s.benchmark_currency_weights, &currency);
    for i in 0..n {
        let w = s.portfolio_asset_weights[i];
        sec += w * (s.local_portfolio_returns[i] - s.local_benchmark_returns[i]);
        portfolio_total += w * (s.local_portfolio_returns[i] - s.local_eurodollar_rates[i]);
    }
    let active = portfolio_total - benchmark_total;
    let multiplier = link.menchero;
    let cumulative = link.arithmetic;
    let diff: Vec<_> = p.iter().zip(b).map(|(&x, &y)| x - y).collect();
    let norm = crate::allocation::column_norm(&diff);
    let mut linked = OrderedSum::default();
    if norm.val() > 0. {
        let mut total = OrderedSum::default();
        for &x in &diff {
            total.add(x);
        }
        let correction = cumulative - multiplier * linked_total(total);
        for x in diff {
            let w = x / norm;
            linked.add_pair(multiplier * x, correction * w * w);
        }
    }
    KarnoskySingerMencheroAttributionReport {
        karnosky_singer_market_allocation: mkt,
        karnosky_singer_security_selection: sec,
        karnosky_singer_currency_management: ccy,
        karnosky_singer_active_return_error: (active - (mkt + sec + ccy)).abs(),
        menchero_natural_scaling_multiplier: multiplier,
        cumulative_active_return: cumulative,
        menchero_multi_period_linking_error: (linked_total(linked) - cumulative).abs(),
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DgtwTreynorMazuyTimingSpec<T: Real = f64> {
    pub current_weights: Vec<T>,
    pub lagged_weights: Vec<T>,
    pub stock_returns: Vec<T>,
    pub current_char_bench_returns: Vec<T>,
    pub lagged_char_bench_returns: Vec<T>,
    pub portfolio_excess_series: Vec<T>,
    pub market_excess_series: Vec<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DgtwTreynorMazuyTimingReport<T: Real = f64> {
    pub dgtw_characteristic_selectivity_cs: T,
    pub dgtw_characteristic_timing_ct: T,
    pub dgtw_average_style_as: T,
    pub dgtw_decomposition_identity_error: T,
    pub treynor_mazuy_selectivity_alpha: T,
    pub treynor_mazuy_market_beta: T,
    pub treynor_mazuy_timing_gamma: T,
    pub treynor_mazuy_r_squared: T,
}

/// DGTW (1997), equations 1–3. Holdings at t−1 and t−13 can differ.
/// Both sets of characteristic benchmarks earn their returns in month t.
///
/// Fit portfolio excess returns to an intercept, market excess return
/// and its square. Omit dependent columns in that order. A constant
/// response is fitted by the intercept and has R²=1 by convention.
#[inline]
pub fn evaluate_dgtw_characteristic_and_treynor_mazuy_timing<T: Real>(
    s: &DgtwTreynorMazuyTimingSpec<T>,
) -> DgtwTreynorMazuyTimingReport<T> {
    assert!(
        s.current_weights.len() == s.stock_returns.len()
            && s.current_weights.len() == s.current_char_bench_returns.len(),
        "inconsistent current holdings"
    );
    assert_eq!(
        s.lagged_weights.len(),
        s.lagged_char_bench_returns.len(),
        "inconsistent lagged holdings"
    );
    let xs = &s.market_excess_series;
    let y = &s.portfolio_excess_series;
    assert_eq!(xs.len(), y.len(), "unpaired return histories");
    let rp = dot(&s.current_weights, &s.stock_returns);
    let as_ = dot(&s.lagged_weights, &s.lagged_char_bench_returns);
    let ct = dot(&s.current_weights, &s.current_char_bench_returns) - as_;
    let mut cs = T::zero();
    for i in 0..s.current_weights.len() {
        cs += s.current_weights[i] * (s.stock_returns[i] - s.current_char_bench_returns[i]);
    }
    let unit = xs.iter().fold(0_f64, |a, x| a.max(x.val().abs()));
    let unit = if unit == 0. { 1. } else { unit };
    let rows: Vec<_> = xs
        .iter()
        .map(|&x| {
            let u = x / unit;
            [T::one(), u, u * u]
        })
        .collect();
    let coef = super::behavioral_microstructure_and_regime::fit_columns(&rows, y, T::zero());
    let mut sample = ql_math::sample_moments::AntitheticMean::new(false);
    for &price in y {
        sample.push(price);
    }
    let mean = sample.finish().unwrap_or_else(|_| T::zero());
    let residual: Vec<_> = rows
        .iter()
        .zip(y)
        .map(|(r, &price)| price - dot(r, &coef))
        .collect();
    let centered: Vec<_> = y.iter().map(|&price| price - mean).collect();
    let scale = crate::allocation::column_norm(&centered);
    let r2 = if scale.val() == 0. {
        T::one()
    } else {
        let scaled: Vec<_> = residual.iter().map(|&x| x / scale).collect();
        T::one() - dot(&scaled, &scaled)
    };
    DgtwTreynorMazuyTimingReport {
        dgtw_characteristic_selectivity_cs: cs,
        dgtw_characteristic_timing_ct: ct,
        dgtw_average_style_as: as_,
        dgtw_decomposition_identity_error: (rp - (cs + ct + as_)).abs(),
        treynor_mazuy_selectivity_alpha: coef[0],
        treynor_mazuy_market_beta: coef[1] / unit,
        treynor_mazuy_timing_gamma: coef[2] / unit / unit,
        treynor_mazuy_r_squared: r2,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BaconBrinsonFachlerCarinoSpec<T: Real = f64> {
    pub portfolio_sector_weights: Vec<T>,
    pub benchmark_sector_weights: Vec<T>,
    pub portfolio_sector_returns: Vec<T>,
    pub benchmark_sector_returns: Vec<T>,
    pub multi_period_port_returns: Vec<T>,
    pub multi_period_bench_returns: Vec<T>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaconBrinsonFachlerCarinoReport<T: Real = f64> {
    pub brinson_fachler_allocation: T,
    pub brinson_fachler_selection: T,
    pub brinson_fachler_interaction: T,
    pub single_period_active_return: T,
    pub single_period_conservation_error: T,
    pub cumulative_portfolio_return: T,
    pub cumulative_benchmark_return: T,
    pub carino_total_linking_factor: T,
    /// Arithmetic portfolio less benchmark return after compounding both histories.
    pub carino_smoothed_active_return: T,
    pub carino_linking_conservation_error: T,
}

#[inline]
pub fn evaluate_bacon_brinson_fachler_and_carino_linking<T: Real>(
    s: &BaconBrinsonFachlerCarinoSpec<T>,
) -> BaconBrinsonFachlerCarinoReport<T> {
    let [rp, rb, a, se, inx] = brinson_period(
        &s.portfolio_sector_weights,
        &s.benchmark_sector_weights,
        &s.portfolio_sector_returns,
        &s.benchmark_sector_returns,
    );
    let link = link_returns(&s.multi_period_port_returns, &s.multi_period_bench_returns);
    let k = link.carino;
    let mut carino_sum = OrderedSum::default();
    for (rpt, rbt) in s
        .multi_period_port_returns
        .iter()
        .zip(s.multi_period_bench_returns.iter())
    {
        carino_sum.add((carino(*rpt, *rbt) / k) * (*rpt - *rbt));
    }
    let carino_sum = linked_total(carino_sum);
    BaconBrinsonFachlerCarinoReport {
        brinson_fachler_allocation: a,
        brinson_fachler_selection: se,
        brinson_fachler_interaction: inx,
        single_period_active_return: rp - rb,
        single_period_conservation_error: ((rp - rb) - (a + se + inx)).abs(),
        cumulative_portfolio_return: link.portfolio,
        cumulative_benchmark_return: link.benchmark,
        carino_total_linking_factor: k,
        carino_smoothed_active_return: carino_sum,
        carino_linking_conservation_error: (carino_sum - link.arithmetic).abs(),
    }
}

// Treynor & Black (1973, JB) & Grinold–Kahn (2000) Active-Passive Portfolio Separation,
// Security Appraisal Ratio (`alpha_i / sigma_eps_i`) & Squared-Sharpe Theorem Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreynorBlackAppraisalPortfolioSpec<T: Real = f64> {
    pub security_alphas: [T; 3],
    pub security_market_betas: [T; 3],
    pub security_residual_variances: [T; 3],
    pub market_excess_return_mu_m: T,
    pub market_return_variance_sigma_m2: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreynorBlackAppraisalPortfolioReport<T: Real = f64> {
    pub active_portfolio_relative_weights: [T; 3],
    pub aggregate_active_alpha: T,
    pub aggregate_active_residual_variance: T,
    pub active_portfolio_appraisal_ratio: T,
    pub beta_adjusted_active_allocation_wa: T,
    pub combined_tangency_sharpe_ratio: T,
    pub sharpe_squared_orthogonality_residual: T,
}

/// Treynor–Black tangency for independent residuals. Relative active
/// weights sum to one even for a negative signal sum, with a signed
/// active allocation. At exactly zero net signal use unit gross exposure
/// and keep a full unit of the market. All-zero alphas need no active
/// investment. The reported Sharpe is a magnitude. A zero total budget
/// cannot normalize the tangency direction and gives infinite allocation.
#[inline]
pub fn evaluate_treynor_black_appraisal_portfolio<T: Real>(
    spec: &TreynorBlackAppraisalPortfolioSpec<T>,
) -> TreynorBlackAppraisalPortfolioReport<T> {
    use crate::execution::positive_or;
    let alpha = spec.security_alphas;
    let var = spec
        .security_residual_variances
        .map(|v| positive_or(v, 1e-5));
    let vm = positive_or(spec.market_return_variance_sigma_m2, 1e-4);
    let mu = spec.market_excess_return_mu_m;
    let z = std::array::from_fn::<_, 3, _>(|i| alpha[i] / var[i]);
    let ones = [T::one(); 3];
    let net = dot(&z, &ones);
    let scale = if net.val() == 0. {
        dot(&z.map(|x| x.abs()), &ones)
    } else {
        net
    };
    let weights = if scale.val() == 0. {
        [T::zero(); 3]
    } else {
        z.map(|x| x / scale)
    };
    // Tangency holds z in securities and μₘ/σₘ² − βᵀz in the market.
    let budget = mu / vm + dot(&z, &spec.security_market_betas.map(|b| T::one() - b));
    let active = if scale.val() == 0. {
        T::zero()
    } else {
        scale / budget
    };
    let alpha_a = dot(&alpha, &weights);
    let terms =
        std::array::from_fn::<_, 3, _>(|i| (Wide::from_f64(1.), [weights[i], weights[i], var[i]]));
    let variance = T::sum_products(&terms);
    let appraisal = if variance.val() == 0. {
        T::zero()
    } else {
        alpha_a / variance.sqrt()
    };
    let market = mu / vm.sqrt();
    let sr2 = market * market + dot(&alpha, &z);
    let sr = if sr2.val() == 0. {
        T::zero()
    } else {
        sr2.sqrt()
    };
    TreynorBlackAppraisalPortfolioReport {
        active_portfolio_relative_weights: weights,
        aggregate_active_alpha: alpha_a,
        aggregate_active_residual_variance: variance,
        active_portfolio_appraisal_ratio: appraisal,
        beta_adjusted_active_allocation_wa: active,
        combined_tangency_sharpe_ratio: sr,
        sharpe_squared_orthogonality_residual: sr * sr - (market * market + appraisal * appraisal),
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct McneilFreyCopulaEulerAllocationSpec<T: Real = f64> {
    pub clayton_theta: T,
    pub gumbel_theta: T,
    pub student_t_df_nu: T,
    pub student_t_corr_rho: T,
    pub desk_weights: [T; 4],
    pub desk_expected_losses: [T; 4],
    pub loss_covariance_4x4: [[T; 4]; 4],
    pub es_tail_multiplier: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct McneilFreyCopulaEulerAllocationReport<T: Real = f64> {
    pub clayton_lower_tail_lambda: T,
    pub gumbel_upper_tail_lambda: T,
    pub student_t_tail_lambda: T,
    pub total_portfolio_es: T,
    pub standalone_es_sum: T,
    pub euler_desk_allocations: [T; 4],
    pub portfolio_diversification_benefit: T,
    pub euler_additivity_error: T,
}

/// Tail-dependence diagnostics accompany a separate mean-plus-volatility
/// ES allocation with the supplied multiplier. A perfect hedge selects
/// the zero norm subgradient and allocates only the signed means. An
/// invalid Student input or active correlation at ±1 gives NaN only
/// for the Student coefficient.
#[inline]
pub fn evaluate_mcneil_frey_copula_tail_and_euler_allocation<T: Real>(
    s: &McneilFreyCopulaEulerAllocationSpec<T>,
) -> McneilFreyCopulaEulerAllocationReport<T> {
    let ln2 = T::from_f64(std::f64::consts::LN_2);
    let cl = if s.clayton_theta.val() == 0. {
        T::zero()
    } else {
        (-ln2 / s.clayton_theta).exp()
    };
    let gu = -((T::one() - s.gumbel_theta) * ln2 / s.gumbel_theta).exp_m1() * 2.;
    let st = ql_math::student_t_copula_tail(s.student_t_corr_rho, s.student_t_df_nu)
        .unwrap_or_else(|_| T::from_f64(f64::NAN));
    let w = &s.desk_weights;
    let cov = s.loss_covariance_4x4.map(|row| row.to_vec());
    let (sigma, contributions) = crate::euler_risk_contributions(&cov, w);
    let m = s.es_tail_multiplier;
    let mean = dot(w, &s.desk_expected_losses);
    let es = mean + m * sigma;
    let rc = std::array::from_fn(|i| w[i] * s.desk_expected_losses[i] + m * contributions[i]);
    let stand_vol = std::array::from_fn::<_, 4, _>(|i| {
        if cov[i][i].val() == 0. {
            T::zero()
        } else {
            cov[i][i].sqrt()
        }
    });
    let stand = mean + m * dot(&w.map(|x| x.abs()), &stand_vol);
    let sum_rc = dot(&rc, &[T::one(); 4]);
    McneilFreyCopulaEulerAllocationReport {
        clayton_lower_tail_lambda: cl,
        gumbel_upper_tail_lambda: gu,
        student_t_tail_lambda: st,
        total_portfolio_es: es,
        standalone_es_sum: stand,
        euler_desk_allocations: rc,
        portfolio_diversification_benefit: stand - es,
        euler_additivity_error: (es - sum_rc).abs(),
    }
}

// Litterman (1996), “Hot Spots and Hedges”, and Tasche (2002), “Expected Shortfall and Beyond”.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TascheLittermanHotSpotsBestHedgeSpec<T: Real = f64> {
    pub focal_position_weight_w1: T,
    pub core_portfolio_weight_w2: T,
    pub focal_asset_volatility_sigma1: T,
    pub core_portfolio_volatility_sigma2: T,
    pub asset_core_correlation_rho12: T,
    pub focal_expected_return_mu1: T,
    pub core_expected_return_mu2: T,
    pub gaussian_es_tail_multiplier_m_alpha: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TascheLittermanHotSpotsBestHedgeReport<T: Real = f64> {
    pub total_portfolio_expected_shortfall: T,
    pub focal_marginal_expected_shortfall: T,
    pub focal_component_expected_shortfall: T,
    pub focal_hot_spot_percentage_share: T,
    pub litterman_best_hedge_trade_delta_w1: T,
    pub post_best_hedge_expected_shortfall: T,
    pub best_hedge_es_reduction: T,
}

// Return total volatility, the first asset's projection on the portfolio,
// and its signed volatility exposure after accounting for the core.
fn risk_projection<T: Real>(w1: T, sig1: T, w2: T, sig2: T, rho: T) -> (T, T, T) {
    let peak = (w1.val() * sig1.val())
        .abs()
        .max((w2.val() * sig2.val()).abs());
    let unit = if peak == 0. { 1. } else { binary_unit(peak) };
    let scale = Wide::from_f64(1.) / unit;
    let x = T::sum_products(&[(scale, [w1, sig1, T::one()]), (scale, [rho, w2, sig2])]);
    let signed = x * unit;
    if rho.val().abs() == 1. && !rho.has_nonzero_derivative_lanes() && x.val() != 0. {
        return (signed.abs(), T::from_f64(x.val().signum()), signed);
    }
    let y = w2 * sig2 / unit;
    let v = x * x + (T::one() - rho) * (T::one() + rho) * y * y;
    if v.val() == 0. {
        return (T::zero(), T::zero(), signed);
    }
    let vol = v.sqrt();
    (vol * unit, x / vol, signed)
}

/// The hedge minimizes variance in the focal asset, holding the core
/// fixed. Its ES reduction can be negative once expected returns enter.
/// A riskless focal asset needs no trade. The percentage uses signed ES
/// and follows IEEE division at zero.
#[inline]
pub fn evaluate_tasche_litterman_hot_spots_best_hedge_es_decomposition<T: Real>(
    spec: &TascheLittermanHotSpotsBestHedgeSpec<T>,
) -> TascheLittermanHotSpotsBestHedgeReport<T> {
    let w1 = spec.focal_position_weight_w1;
    let w2 = spec.core_portfolio_weight_w2;
    let sig1 = spec.focal_asset_volatility_sigma1.max_val(T::zero());
    let sig2 = spec.core_portfolio_volatility_sigma2.max_val(T::zero());
    let rho = spec
        .asset_core_correlation_rho12
        .max_val(-T::one())
        .min_val(T::one());
    let mu1 = spec.focal_expected_return_mu1;
    let mu2 = spec.core_expected_return_mu2;
    let m = spec.gaussian_es_tail_multiplier_m_alpha.max_val(T::zero());

    let core = w2 * sig2;
    let (sigma, projection, signed) = risk_projection(w1, sig1, w2, sig2, rho);
    let es_total = m * sigma - (w1 * mu1 + w2 * mu2);
    let mes1 = m * (sig1 * projection) - mu1;
    let ces1 = w1 * mes1;
    let (hedge, residual, delta) = if sig1.val() == 0. {
        (w1, sigma, T::zero())
    } else {
        let v = (T::one() - rho) * (T::one() + rho);
        let residual = if v.val() == 0. {
            T::zero()
        } else {
            core.abs() * v.sqrt()
        };
        (-rho * core / sig1, residual, -signed / sig1)
    };
    let es_hedged = m * residual - (hedge * mu1 + w2 * mu2);
    // σ² − σ_hedged² equals the squared signed exposure.
    let vol_reduction = if sigma.val() == 0. || sig1.val() == 0. {
        T::zero()
    } else {
        signed * projection / (T::one() + residual / sigma)
    };
    TascheLittermanHotSpotsBestHedgeReport {
        total_portfolio_expected_shortfall: es_total,
        focal_marginal_expected_shortfall: mes1,
        focal_component_expected_shortfall: ces1,
        focal_hot_spot_percentage_share: ces1 / es_total * 100.,
        litterman_best_hedge_trade_delta_w1: delta,
        post_best_hedge_expected_shortfall: es_hedged,
        best_hedge_es_reduction: m * vol_reduction + delta * mu1,
    }
}

/// Input specification for the Gouriéroux, Laurent & Scaillet (2000, *J. Empirical Finance*) /
/// Tasche (1999; 2008) Cornish–Fisher Modified VaR Euler decomposition and RAROC engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlsTascheCornishFisherRarocSpec<T: Real> {
    /// Portfolio expected excess return $\mu_P$ (e.g., $0.082$).
    pub portfolio_expected_excess_return_mu_p: T,
    /// Portfolio volatility $\sigma_P$ (e.g., $0.145$).
    pub portfolio_volatility_sigma_p: T,
    /// Portfolio return skewness $S_P$ (negative for crash risk, e.g., $-0.65$).
    pub portfolio_skewness_s_p: T,
    /// Portfolio excess kurtosis $K_P$ (e.g., $2.40$).
    pub portfolio_excess_kurtosis_k_p: T,
    /// Standard normal tail quantile $z_\alpha > 0$ (e.g., $2.326347874$ for 99% VaR).
    pub normal_tail_quantile_z_alpha: T,
    /// Subportfolio expected excess return $\mu_i$ (e.g., $0.105$).
    pub subportfolio_expected_excess_return_mu_i: T,
    /// Subportfolio return volatility $\sigma_i$ (e.g., $0.180$).
    pub subportfolio_volatility_sigma_i: T,
    /// Correlation $\rho_{i,P}$ between subportfolio $i$ and total portfolio $P$ (e.g., $0.72$).
    pub subportfolio_portfolio_correlation_rho: T,
}

/// Analytics returned by [`evaluate_gourieroux_laurent_scaillet_tasche_cornish_fisher_euler_var_raroc`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlsTascheCornishFisherRarocAnalytics<T: Real> {
    /// Cornish–Fisher four-moment adjusted tail quantile $z_{\text{CF}}(\alpha)$.
    pub cornish_fisher_adjusted_quantile: T,
    /// Portfolio Modified Value-at-Risk $\text{mVaR}_\alpha(P) = -\mu_P + z_{\text{CF}}(\alpha)\sigma_P$.
    pub portfolio_modified_var: T,
    /// Marginal Modified VaR $\partial \text{mVaR}_\alpha / \partial w_i$ of subportfolio $i$.
    pub subportfolio_marginal_modified_var: T,
    /// Tasche (1999) Euler Risk-Adjusted Return on Capital $\text{RAROC}_i = \mu_i / (\partial \text{mVaR}_\alpha / \partial w_i)$.
    pub subportfolio_euler_raroc: T,
}

/// Hold standardized portfolio skewness and kurtosis fixed when taking
/// the Euler derivative. Higher co-moments are unavailable. The signed
/// marginal VaR enters RAROC directly, with IEEE division at zero.
#[inline]
pub fn evaluate_gourieroux_laurent_scaillet_tasche_cornish_fisher_euler_var_raroc<T: Real>(
    spec: &GlsTascheCornishFisherRarocSpec<T>,
) -> GlsTascheCornishFisherRarocAnalytics<T> {
    let z_cf = super::coherent_spectral_and_expectiles::cornish_fisher_quantile(
        spec.normal_tail_quantile_z_alpha,
        spec.portfolio_skewness_s_p,
        spec.portfolio_excess_kurtosis_k_p,
    );
    let mvar_p =
        -spec.portfolio_expected_excess_return_mu_p + z_cf * spec.portfolio_volatility_sigma_p;
    let rho = capital_correlation(
        spec.subportfolio_portfolio_correlation_rho,
        spec.portfolio_volatility_sigma_p,
    );
    let mu = spec.subportfolio_expected_excess_return_mu_i;
    let marginal = -mu + z_cf * (rho * spec.subportfolio_volatility_sigma_i);
    GlsTascheCornishFisherRarocAnalytics {
        cornish_fisher_adjusted_quantile: z_cf,
        portfolio_modified_var: mvar_p,
        subportfolio_marginal_modified_var: marginal,
        subportfolio_euler_raroc: mu / marginal,
    }
}

/// Input specification for the Tasche (2002) Euler homogeneous Expected Shortfall
/// capital allocation and RORAC performance suitability engine (`evaluate_tasche_euler_expected_shortfall_capital_allocation`).
///
/// Reference: Tasche, D. (2002), "Expected shortfall and beyond,"
/// *Journal of Banking & Finance* 26(7), 1519–1533.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TascheEulerCapitalAllocationSpec<S: Real> {
    /// Sub-portfolio weight $w_i \in (0.05, 0.95)$ in the aggregate bank portfolio (e.g., `0.25`).
    pub subportfolio_weight: S,
    /// Sub-portfolio loss volatility $\sigma_i > 0$ (annualized decimal, e.g., `0.22`).
    pub subportfolio_volatility: S,
    /// Rest-of-portfolio loss volatility $\sigma_{-i} > 0$ (annualized decimal, e.g., `0.15`).
    pub rest_of_portfolio_volatility: S,
    /// Tail correlation $\rho_{i,-i} \in (-0.9, 0.95)$ between sub-portfolio $i$ and rest of bank (e.g., `0.58`).
    pub portfolio_tail_correlation: S,
    /// Sub-portfolio expected excess return $\mu_i > 0$ for RORAC evaluation (e.g., `0.038`).
    pub subportfolio_expected_return: S,
}

/// Output metrics for [`evaluate_tasche_euler_expected_shortfall_capital_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TascheEulerCapitalAllocationMetrics<S: Real> {
    /// Aggregate portfolio $99\%$ Expected Shortfall $\text{ES}_\alpha(L)$.
    pub portfolio_expected_shortfall: S,
    /// Tasche Euler marginal ES capital contribution $w_i \frac{\partial \text{ES}_\alpha}{\partial w_i} = w_i \mathbb{E}[L_i \mid L \ge q_\alpha]$.
    pub euler_allocated_es_capital: S,
    /// Diversification benefit reduction vs standalone sub-portfolio ES.
    pub standalone_es_diversification_benefit: S,
    /// Return on Risk-Adjusted Capital $\text{RORAC}_i = w_i \mu_i / \text{Capital}_i^{\text{Euler}}$.
    pub subportfolio_euler_rorac: S,
}

/// Gaussian ES at 99% with centered losses. The expected return enters
/// only the RORAC numerator. Use signed Euler capital, preserving IEEE
/// division at a zero contribution.
#[inline]
pub fn evaluate_tasche_euler_expected_shortfall_capital_allocation<S: Real>(
    spec: &TascheEulerCapitalAllocationSpec<S>,
) -> TascheEulerCapitalAllocationMetrics<S> {
    let wi = spec
        .subportfolio_weight
        .max_val(S::zero())
        .min_val(S::one());
    let own = spec.subportfolio_volatility.max_val(S::zero());
    let other = spec.rest_of_portfolio_volatility.max_val(S::zero());
    let rho = spec
        .portfolio_tail_correlation
        .max_val(-S::one())
        .min_val(S::one());
    let (sigma, projection, _) = risk_projection(wi, own, S::one() - wi, other, rho);
    let m = ql_math::norm_pdf(ql_math::inv_norm_cdf(0.01)) / 0.01;
    let standalone = wi * own * m;
    let capital = standalone * projection;
    TascheEulerCapitalAllocationMetrics {
        portfolio_expected_shortfall: sigma * m,
        euler_allocated_es_capital: capital,
        standalone_es_diversification_benefit: standalone - capital,
        subportfolio_euler_rorac: wi * spec.subportfolio_expected_return / capital,
    }
}

/// Local loss and repricing data for [Self::try_var_allocation].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordyJunejaNestedRiskSpec<S: Real> {
    /// Budget in thousands of inner evaluations, including outer overhead.
    pub total_compute_budget_k: S,
    /// Square root of mean conditional repricing variance at the VaR quantile.
    pub inner_repricing_noise_std: S,
    /// Portfolio loss density value $f_L(q_\alpha) > 0$ at the target quantile (e.g., `0.042`).
    pub quantile_loss_density: S,
    /// Negative log-density slope −f′(q)/f(q) at the loss quantile.
    pub tail_density_steepness: S,
}

/// Continuous nested VaR allocation and leading error estimates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordyJunejaNestedRiskMetrics<S: Real> {
    /// Inner evaluations N per outer scenario.
    pub optimal_inner_sample_size: S,
    /// Outer scenarios in thousands, equal to budget in thousands / (N + outer cost).
    pub optimal_outer_scenarios_k: S,
    /// Signed quantile bias from inner repricing noise.
    pub asymptotic_nested_var_bias: S,
    /// Leading root mean squared error of the nested VaR estimate.
    pub optimal_nested_rmse: S,
}

impl<S: Real> GordyJunejaNestedRiskSpec<S> {
    /// Minimize leading squared VaR error with continuous inner and outer
    /// counts of at least one. Assumes a smooth density and confidence in
    /// (0.5, 1). The asymptotics require large counts on both levels.
    ///
    /// `outer_cost` is the overhead per scenario in inner evaluations.
    /// `variance_slope` is the derivative of mean conditional inner variance
    /// with respect to loss at the quantile, zero for constant noise.
    /// [Gordy & Juneja, Eq. 3 and Prop. 2](https://www.federalreserve.gov/pubs/feds/2008/200821/200821pap.pdf#page=9).
    pub fn try_var_allocation(
        &self,
        confidence: f64,
        outer_cost: S,
        variance_slope: S,
    ) -> Result<GordyJunejaNestedRiskMetrics<S>, &'static str> {
        TapeScope::rollback_on_err(|| {
            let budget = self.total_compute_budget_k * 1000.;
            let sigma = self.inner_repricing_noise_std;
            let density = self.quantile_loss_density;
            let steep = self.tail_density_steepness;
            let cap = budget - outer_cost;
            if !(confidence > 0.5 && confidence < 1.)
                || ![budget, sigma, density, steep, outer_cost, variance_slope]
                    .iter()
                    .all(Real::all_lanes_finite)
                || sigma.val() <= 0.
                || density.val() <= 0.
                || outer_cost.val() < 0.
                || cap.val() < 1.
            {
                return Err("invalid nested VaR inputs or insufficient budget");
            }
            // MSE = b²/N² + p(N + outer_cost)/(budget f²). Compute the
            // stationary point in logs to avoid squaring extreme monetary units.
            let p = confidence * (1. - confidence);
            // The density and noise slopes can nearly cancel.
            let half = ql_ad::ScaledJetCoeff::from_f64(0.5);
            let b = S::sum_products(&[
                (half, [steep, sigma, sigma]),
                (-half, [variance_slope, S::one(), S::one()]),
            ]);
            let inner = if b.val() == 0. {
                S::one()
            } else {
                let log_n = (budget.ln() + (b.abs().ln() + density.ln()) * 2. + (2. / p).ln()) / 3.;
                if log_n.val() <= 0. {
                    S::one()
                } else if log_n.val() >= cap.val().ln() {
                    cap
                } else {
                    log_n.exp()
                }
            };
            let outer = budget / (inner + outer_cost);
            let bias = b / inner;
            let se = S::from_f64(p.sqrt()) / outer.sqrt() / density;
            if !bias.all_lanes_finite() || !se.all_lanes_finite() || se.val() <= 0. {
                return Err("unrepresentable nested VaR error");
            }
            let scale = bias.val().abs().max(se.val());
            let (x, y) = (bias / scale, se / scale);
            let rmse = (x * x + y * y).sqrt() * scale;
            if ![inner, outer, rmse].iter().all(Real::all_lanes_finite) {
                return Err("unrepresentable nested VaR allocation");
            }
            Ok(GordyJunejaNestedRiskMetrics {
                optimal_inner_sample_size: inner,
                optimal_outer_scenarios_k: outer / 1000.,
                asymptotic_nested_var_bias: bias,
                optimal_nested_rmse: rmse,
            })
        })
    }
}

/// Compatibility approximation used by the 99% VaR benchmark and terminal.
/// For the leading MSE minimizer use [GordyJunejaNestedRiskSpec::try_var_allocation].
#[inline]
pub fn evaluate_gordy_juneja_nested_simulation_portfolio_risk_allocation<S: Real>(
    spec: &GordyJunejaNestedRiskSpec<S>,
) -> GordyJunejaNestedRiskMetrics<S> {
    let c_k = spec.total_compute_budget_k.max_val(S::from_f64(1.0));
    let sig_e = spec.inner_repricing_noise_std.max_val(S::from_f64(0.05));
    let f_q = spec.quantile_loss_density.max_val(S::from_f64(1e-3));
    let steep = spec.tail_density_steepness.max_val(S::from_f64(0.05));

    // Cube root via exp(ln(x)/3)
    let c_third = (c_k.ln() / S::from_f64(3.0)).exp();
    let n_opt = S::from_f64(4.5) * c_third * (sig_e * steep * f_q).sqrt();
    let l_opt_k = c_k / n_opt;

    let bias = S::from_f64(0.5) * (sig_e * sig_e / n_opt) * steep;
    let var_outer = S::from_f64(0.0099) / (S::from_f64(1000.0) * l_opt_k * f_q * f_q);
    let rmse = (bias * bias + var_outer).sqrt();

    GordyJunejaNestedRiskMetrics {
        optimal_inner_sample_size: n_opt,
        optimal_outer_scenarios_k: l_opt_k,
        asymptotic_nested_var_bias: bias,
        optimal_nested_rmse: rmse,
    }
}

/// Configuration for the Kalkbrener (2005, *Mathematical Finance*, 15(3), 425–437)
/// axiomatic directional-derivative capital allocation under coherent / spectral risk measures
/// (`evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalkbrenerAxiomaticAllocationConfig<S> {
    /// Sub-portfolio standalone loss volatility $\sigma_i$ ($M, e.g., 18.0).
    pub subportfolio_loss_volatility: S,
    /// Aggregate portfolio loss volatility $\sigma_P$ ($M, e.g., 95.0).
    pub total_portfolio_loss_volatility: S,
    /// Sub-portfolio tail correlation with the aggregate portfolio $\rho_{i,P} \in (-1, 1)$ (e.g., 0.64).
    pub tail_loss_correlation: S,
    /// Expected Shortfall confidence tail probability $1 - \alpha \in (0.005, 0.10)$ (e.g., 0.025).
    pub tail_probability_complement: S,
    /// Heavy-tailed excess kurtosis multiplier $\kappa_{\text{tail}} \ge 1$ (e.g., 1.28).
    pub tail_kurtosis_multiplier: S,
}

/// Output report for [`evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalkbrenerAxiomaticAllocationReport<S> {
    /// Sub-portfolio standalone Expected Shortfall capital $\rho(X_i)$ ($M).
    pub standalone_subportfolio_es: S,
    /// Kalkbrener axiomatic Gâteaux directional-derivative capital allocation $\Lambda_\rho(X_i, X_P)$ ($M).
    pub kalkbrener_allocated_capital: S,
    /// Diversification benefit $\rho(X_i) - \Lambda_\rho(X_i, X_P) \ge 0$ ($M).
    pub axiomatic_diversification_benefit: S,
    /// Marginal risk contribution per unit of aggregate portfolio ES.
    pub marginal_es_beta: S,
}

fn capital_correlation<S: Real>(rho: S, portfolio_sigma: S) -> S {
    if portfolio_sigma.val() <= 0. {
        S::zero()
    } else {
        rho.max_val(-S::one()).min_val(S::one())
    }
}

/// For jointly normal centered losses, the ES Euler allocation equals
/// correlation times standalone ES. The same tail multiplier applies
/// to all losses. A constant aggregate selects zero loading and beta.
#[inline]
pub fn evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk<S: Real>(
    cfg: &KalkbrenerAxiomaticAllocationConfig<S>,
) -> KalkbrenerAxiomaticAllocationReport<S> {
    let sig_i = cfg.subportfolio_loss_volatility.max_val(S::zero());
    let sig_p = cfg.total_portfolio_loss_volatility;
    let rho = capital_correlation(cfg.tail_loss_correlation, sig_p);
    let p_tail = cfg
        .tail_probability_complement
        .max_val(S::from_f64(0.002))
        .min_val(S::from_f64(0.20));
    let kurt = cfg.tail_kurtosis_multiplier.max_val(S::one());
    let standalone_es = sig_i * (ql_math::norm_pdf(ql_math::inv_norm_cdf(p_tail)) / p_tail) * kurt;
    let allocated = rho * standalone_es;
    KalkbrenerAxiomaticAllocationReport {
        standalone_subportfolio_es: standalone_es,
        kalkbrener_allocated_capital: allocated,
        axiomatic_diversification_benefit: standalone_es - allocated,
        marginal_es_beta: if sig_p.val() > 0. {
            rho * sig_i / sig_p
        } else {
            S::zero()
        },
    }
}

/// Input specification for [`evaluate_cherny_weighted_var_concave_distortion_capital_allocation`].
///
/// Reference: Cherny, A. S. (2006), "Weighted VaR and its Properties",
/// *Finance and Stochastics*, 10(3), 367–393.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernyWeightedVarAllocationSpec<S: Real> {
    /// Sub-portfolio loss volatility $\sigma_i > 0$ ($ millions).
    pub subportfolio_loss_volatility: S,
    /// Aggregate portfolio loss volatility $\sigma_P > 0$ ($ millions).
    pub aggregate_portfolio_volatility: S,
    /// Tail correlation between sub-portfolio $i$ and aggregate portfolio $\rho_{i,P} \in (-1, 1)$.
    pub tail_correlation_with_portfolio: S,
    /// MINMAXVAR / Weighted-VaR concave distortion parameter $\gamma_{\text{Cherny}} > 0$.
    pub distortion_concavity_gamma: S,
    /// Base Expected Shortfall tail level $\alpha_{\text{tail}} \in (0.005, 0.15)$.
    pub base_tail_probability: S,
}

/// Output metrics for [`evaluate_cherny_weighted_var_concave_distortion_capital_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChernyWeightedVarAllocationMetrics<S: Real> {
    /// Standalone sub-portfolio Weighted VaR $\text{WVaR}_\mu(X_i)$ ($ millions).
    pub standalone_weighted_var: S,
    /// Cherny L2-gradient coherent capital allocation $\text{WCov}_\mu(X_i, X_P)$ ($ millions).
    pub cherny_allocated_capital: S,
    /// Concave distortion tail-risk multiplier relative to standard Expected Shortfall (≥ 1).
    pub distortion_tail_multiplier: S,
    /// Coherent subadditivity diversification benefit ($ millions).
    pub subadditivity_diversification_benefit: S,
}

// Standard normal upper tail above q, distorted by MINMAXVAR. Integrate
// in y=(z−q)/√c, c=1+γ. At fixed z write a=log(Q(z)/α)/c, J=c log(1−exp(a)),
// P=−∂J/∂a. Then α∂W/∂α = −∫ exp(J) P/c dz (boundary terms cancel).
// Differentiate that integral at fixed z−q for the second α derivative.
fn minmaxvar_es<S: Real>(alpha: S, gamma: S) -> S {
    let c = 1. + gamma.val();
    let mode = c.ln();
    let root = c.sqrt();
    let q = -ql_math::inv_norm_cdf(alpha.val());
    let hq = ql_math::normal_mills_ratio(q).recip();
    // In y²/2 the integrand is one below this interval and negligible above.
    let lo = (mode - 9.).max(0.5);
    let start = if lo > 0.5 {
        root * (2. * lo).sqrt()
    } else {
        0.
    };
    let mut jets = [q + start, 0., 0., 0., 0., 0.];
    let mut add = |y: f64, weight: f64| {
        let w = weight * root;
        let hz = ql_math::normal_mills_ratio(q + root * y).recip();
        let a = if y < 1e-9 {
            -y * hq / root
        } else {
            -y * (q / root + y * 0.5) + (hq / hz).ln() / c
        };
        if a + mode > 4.4 {
            jets[0] += w;
            return;
        }
        let (j, p, d) = if a < -35. {
            let p = (a + mode).exp();
            (-p, p, 1. - p)
        } else {
            let u = -a.exp_m1();
            let j = if a > -0.5 { u.ln() } else { (-a.exp()).ln_1p() };
            let p = c * a.exp() / u;
            (c * j, p, u.recip() - p)
        };
        let f = w * j.exp();
        let mass = f * p / c;
        jets[0] -= w * j.exp_m1();
        jets[1] -= mass;
        jets[2] -= f * (j + p * a);
        jets[3] += mass * (1. - d * ((hz / hq - 1.) / c));
        jets[4] -= mass * (j - a * d);
        jets[5] += f * (p * d * a * a - j * (2. * a * p + j));
    };
    let rule = ql_math::quadrature::gauss_legendre(16);
    if start == 0. {
        // y=t⁶ resolves the logarithmic derivatives at γ=0, z=q.
        for i in [1., 3., 5., 7.] {
            for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
                let t = (i + node) / 8.;
                add(t.powi(6), 0.75 * w * t.powi(5));
            }
        }
    }
    let half = (mode + 45. - lo) / 64.;
    for i in 0..32 {
        for (&node, &w) in rule.nodes().iter().zip(rule.weights()) {
            let y = (2. * (lo + half * ((2 * i + 1) as f64 + node))).sqrt();
            add(y, half * w / y);
        }
    }
    // Both jets use relative input coordinates, so derivatives stay in
    // range even when the distortion is large.
    S::lift_jet2_fn(
        &[alpha / alpha.val(), gamma / c],
        if gamma.val() == 0. { hq } else { jets[0] },
        |i| Wide::from_f64(jets[1 + i]),
        |i, j| Wide::from_f64(jets[3 + i + j]),
    )
}

/// Compose the ES tail distortion min(u/α, 1) with Cherny–Madan
/// MINMAXVAR, Ψ(v)=1−(1−v^(1/c))^c, c=1+γ. At γ=0 this gives ordinary
/// ES. Centered jointly normal losses allocate by correlation, selecting
/// zero loading for a constant aggregate.
pub fn evaluate_cherny_weighted_var_concave_distortion_capital_allocation<S: Real>(
    spec: &ChernyWeightedVarAllocationSpec<S>,
) -> ChernyWeightedVarAllocationMetrics<S> {
    let sig_i = spec.subportfolio_loss_volatility.max_val(S::zero());
    let rho = capital_correlation(
        spec.tail_correlation_with_portfolio,
        spec.aggregate_portfolio_volatility,
    );
    let gamma = spec.distortion_concavity_gamma.max_val(S::zero());
    let alpha = spec
        .base_tail_probability
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.15));
    let weighted = minmaxvar_es(alpha, gamma);
    let standalone = sig_i * weighted;
    let allocated = rho * standalone;

    ChernyWeightedVarAllocationMetrics {
        standalone_weighted_var: standalone,
        cherny_allocated_capital: allocated,
        distortion_tail_multiplier: weighted * alpha
            / ql_math::norm_pdf(ql_math::inv_norm_cdf(alpha)),
        subadditivity_diversification_benefit: standalone - allocated,
    }
}

/// Input specification for the Fischer (2003) one-sided moment coherent risk measure and Euler
/// risk capital allocation model (`evaluate_fischer_one_sided_moment_coherent_risk_allocation`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FischerOneSidedMomentRiskAllocationSpec<S: Real> {
    /// Expected loss of sub-portfolio $i$ ($\mu_i$).
    pub subportfolio_expected_loss: S,
    /// Loss standard deviation of sub-portfolio $i$ ($\sigma_i > 0$).
    pub subportfolio_loss_volatility: S,
    /// Aggregate portfolio loss standard deviation ($\sigma_X > 0$).
    pub aggregate_loss_volatility: S,
    /// Correlation between sub-portfolio $i$ and aggregate loss ($\rho_{i,X} \in (-1, 1)$).
    pub subportfolio_aggregate_correlation: S,
    /// One-sided semideviation loading weight ($a \in (0, 1]$).
    pub semideviation_weight_a: S,
    /// Moment exponent ($p \ge 1$).
    pub moment_exponent_p: S,
}

/// Output metrics for [`evaluate_fischer_one_sided_moment_coherent_risk_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FischerOneSidedMomentRiskAllocationMetrics<S: Real> {
    /// Aggregate risk using estimated mean 2.5 μᵢ, $\rho_{a,p}(X)$.
    pub aggregate_coherent_risk_capital: S,
    /// Standalone one-sided moment risk capital for sub-portfolio $i$, $\rho_{a,p}(X_i)$.
    pub standalone_subportfolio_risk_capital: S,
    /// Gateaux / Euler allocated risk capital $\text{RC}_i$ for sub-portfolio $i$.
    pub euler_allocated_subportfolio_capital: S,
    /// Diversification benefit $\rho_{a,p}(X_i) - \text{RC}_i > 0$.
    pub subportfolio_diversification_benefit: S,
}

/// Gaussian upper semideviation risk μ + a σ ‖Z₊‖ₚ and its Euler
/// allocation. The API has no aggregate mean, so only the aggregate
/// report retains the original proxy 2.5 μᵢ. A constant aggregate
/// selects zero loading on semideviation risk.
#[inline]
pub fn evaluate_fischer_one_sided_moment_coherent_risk_allocation<S: Real>(
    spec: &FischerOneSidedMomentRiskAllocationSpec<S>,
) -> FischerOneSidedMomentRiskAllocationMetrics<S> {
    let mu_i = spec.subportfolio_expected_loss;
    let sig_i = spec.subportfolio_loss_volatility.max_val(S::zero());
    let sig_x = spec.aggregate_loss_volatility.max_val(S::zero());
    let rho = capital_correlation(spec.subportfolio_aggregate_correlation, sig_x);
    let a = spec
        .semideviation_weight_a
        .max_val(S::zero())
        .min_val(S::one());
    let p = spec.moment_exponent_p.max_val(S::one());

    // E[Z₊^p] = 2^(p/2−1) Γ((p+1)/2) / √π. For large p, expand
    // its log after division by p so the intermediate cannot overflow.
    let ln2 = std::f64::consts::LN_2;
    let log_norm = if p.val() > 1e10 {
        (p.ln() - 1.) * 0.5 - S::from_f64(0.5 * ln2) / p
    } else {
        let gamma = crate::execution::log_gamma_positive_v16((p + 1.) * 0.5);
        ((p * 0.5 - 1.) * ln2 + gamma - 0.5 * std::f64::consts::PI.ln()) / p
    };
    let loading = a * log_norm.exp();
    let premium = loading * sig_i;
    FischerOneSidedMomentRiskAllocationMetrics {
        aggregate_coherent_risk_capital: mu_i * 2.5 + loading * sig_x,
        standalone_subportfolio_risk_capital: mu_i + premium,
        euler_allocated_subportfolio_capital: mu_i + rho * premium,
        subportfolio_diversification_benefit: (S::one() - rho) * premium,
    }
}

/// Kalkbrener axiomatic allocation specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalkbrenerAxiomaticAllocationSpec<S: Real = f64> {
    pub expected_return: S,
    pub volatility: S,
    /// Correlation of the unscaled position with the total portfolio.
    pub correlation: S,
    pub risk_aversion: S,
    pub capital: S,
    /// Maximum absolute weight as a fraction of capital.
    pub concentration_limit: S,
}

impl<S: Real> KalkbrenerAxiomaticAllocationSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.expected_return,
            self.volatility,
            self.correlation,
            self.risk_aversion,
            self.capital,
            self.concentration_limit,
        ];
        if values.iter().any(|x| !x.all_lanes_finite()) {
            return Err("non-finite parameter");
        }
        if self.volatility.val() < 0.
            || self.correlation.val().abs() > 1.
            || self.risk_aversion.val() < 0.
            || self.concentration_limit.val() < 0.
        {
            return Err("invalid constrained allocation inputs");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalkbrenerAxiomaticAllocationMetrics<S: Real = f64> {
    pub optimal_allocation: S,
    pub risk_contribution: S,
    pub return_contribution: S,
    pub diversification_benefit: S,
}

/// Choose one position against cash by maximizing μw−γσ²w²/2 subject
/// to the absolute weight cap. With no risk penalty use the favorable
/// endpoint, or zero when indifferent. The separate Euler allocation
/// of volatility for signed amount A is Aσρ. Its diversification benefit
/// is relative to the standalone risk |A|σ.
pub fn evaluate_kalkbrener_axiomatic_allocation<S: Real>(
    spec: &KalkbrenerAxiomaticAllocationSpec<S>,
) -> KalkbrenerAxiomaticAllocationMetrics<S> {
    let mu = spec.expected_return;
    let vol = spec.volatility;
    let gamma = spec.risk_aversion;
    let cap = spec.concentration_limit.max_val(S::zero());
    let capital = spec.capital;
    let rho = spec.correlation;
    let unit = Wide::from_f64(1.);
    let (numerator, scale, denominator) = if vol.val() == 0. || gamma.val() == 0. {
        let w = if mu.val() == 0. {
            S::zero()
        } else {
            cap * mu.val().signum()
        };
        (w, unit, S::one())
    } else {
        // Compare weights before converting them to cash. A representable
        // cash amount or exposure need not have a representable weight.
        let scale = unit / vol.val() / gamma.val() / vol.val();
        let w = mu.val() / vol.val() / gamma.val() / vol.val();
        // Keep the original division order for an exact tie at a normal cap.
        let capped = if w.is_normal() {
            w.abs() > cap.val()
        } else {
            (scale * mu.val().abs() - Wide::from_f64(cap.val())).hi > 0.
        };
        if capped {
            (cap * mu.val().signum(), unit, S::one())
        } else {
            (mu, scale, S::sum_products(&[(scale, [gamma, vol, vol])]))
        }
    };
    let negative = capital.val() != 0.
        && numerator.val() != 0.
        && (capital.val() < 0.) != (numerator.val() < 0.);
    let direction = S::from_f64(if negative { -1. } else { 1. });
    let exposure =
        |factor| S::sum_products(&[(scale, [capital, numerator, vol, factor])]) / denominator;
    KalkbrenerAxiomaticAllocationMetrics {
        optimal_allocation: S::sum_products(&[(scale, [capital, numerator])]) / denominator,
        risk_contribution: exposure(rho),
        return_contribution: S::sum_products(&[(scale, [capital, numerator, mu])]) / denominator,
        diversification_benefit: exposure(direction - rho),
    }
}
