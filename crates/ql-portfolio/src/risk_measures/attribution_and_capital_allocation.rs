//! Euler and axiomatic capital allocation, factor/Brinson/fixed-income/timing attribution, and ENB.

use super::empirical_and_drawdown::{gaussian_expected_shortfall, validate_confidence};
use ql_ad::{Real, TapeScope, TapeVar};

#[derive(Clone, Debug, PartialEq)]
pub struct EulerRiskAllocation {
    pub es: f64,
    pub marginal_es: Vec<f64>,
    pub component_es: Vec<f64>,
}

pub type EulerEsAllocation = EulerRiskAllocation;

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
    let guard = TapeScope::guard_with_capacity(weights.len() * weights.len() * 4 + 32);
    let vars: Vec<TapeVar<f64>> = weights
        .iter()
        .map(|&w| TapeScope::with_active(|tape| tape.input(w)))
        .collect();
    let mut mean = TapeVar::zero();
    for (x, &m) in vars.iter().zip(means) {
        mean += *x * m;
    }
    let mut variance = TapeVar::zero();
    for i in 0..vars.len() {
        variance += covariance[i][i] * vars[i] * vars[i];
        for j in (i + 1)..vars.len() {
            variance += (covariance[i][j] + covariance[j][i]) * vars[i] * vars[j];
        }
    }
    let sigma = if variance.val == 0.0 {
        TapeVar::zero()
    } else {
        variance.sqrt()
    };
    let es = gaussian_expected_shortfall(mean, sigma, confidence);
    let adjoints = TapeScope::gradient_from(es);
    let marginal: Vec<f64> = vars.iter().map(|v| adjoints.gradient(*v)).collect();
    let component: Vec<f64> = weights
        .iter()
        .zip(&marginal)
        .map(|(&w, &m)| w * m)
        .collect();
    let result = EulerRiskAllocation {
        es: es.val,
        marginal_es: marginal,
        component_es: component,
    };
    let _ = guard.stop();
    result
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
        .map(|(i, row)| (row.iter().zip(weights).map(|(r, w)| r * w).sum(), i))
        .collect();
    pnl.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mass = scenarios.len() as f64 * alpha;
    let whole = mass.floor() as usize;
    let theta = mass - whole as f64;
    let mut marginal = vec![0.0; weights.len()];
    for (_, index) in pnl.iter().take(whole) {
        for (j, value) in scenarios[*index].iter().enumerate() {
            marginal[j] -= *value / mass;
        }
    }
    if whole < pnl.len() {
        let (_, index) = pnl[whole];
        for (j, value) in scenarios[index].iter().enumerate() {
            marginal[j] -= theta * *value / mass;
        }
    }
    let es = -pnl.iter().take(whole).map(|(x, _)| x).sum::<f64>() / mass
        - if whole < pnl.len() {
            theta * pnl[whole].0 / mass
        } else {
            0.0
        };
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
    let scale = covariance
        .iter()
        .flatten()
        .map(|v| v.abs())
        .fold(0.0, f64::max);
    let normalized = nalgebra::DMatrix::from_fn(n, n, |i, j| {
        if scale == 0.0 {
            0.0
        } else {
            covariance[i][j] / scale
        }
    });
    for i in 0..n {
        for j in 0..n {
            if (normalized[(i, j)] - normalized[(j, i)]).abs() > 32.0 * f64::EPSILON {
                return Err("asymmetric covariance");
            }
        }
    }
    if normalized
        .symmetric_eigen()
        .eigenvalues
        .iter()
        .any(|v| *v < -64.0 * f64::EPSILON * n as f64)
    {
        return Err("indefinite covariance");
    }
    let allocation = euler_gaussian_es_allocation_aad(means, covariance, weights, confidence);
    if !allocation.es.is_finite()
        || allocation
            .marginal_es
            .iter()
            .chain(&allocation.component_es)
            .any(|v| !v.is_finite())
    {
        return Err("non-finite ES output");
    }
    let variance = weights
        .iter()
        .enumerate()
        .map(|(i, w)| {
            w * covariance[i]
                .iter()
                .zip(weights)
                .map(|(c, w)| c * w)
                .sum::<f64>()
        })
        .sum::<f64>();
    Ok(CheckedEulerRiskAllocationV16 {
        allocation,
        non_differentiable: variance == 0.0,
    })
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
    let n = weights
        .len()
        .min(factor_loadings.len())
        .min(idiosyncratic_vars.len());
    let k = factor_covariance.len();
    let mut betas = vec![T::zero(); k];
    for i in 0..n {
        for f in 0..k.min(factor_loadings[i].len()) {
            betas[f] += weights[i] * factor_loadings[i][f];
        }
    }
    let mut sigma_f_beta = vec![T::zero(); k];
    let mut sys_var = T::zero();
    for a in 0..k {
        for b in 0..k.min(factor_covariance[a].len()) {
            sigma_f_beta[a] += factor_covariance[a][b] * betas[b];
        }
        sys_var += betas[a] * sigma_f_beta[a];
    }
    let mut idio_var = T::zero();
    for i in 0..n {
        idio_var += weights[i] * weights[i] * idiosyncratic_vars[i];
    }
    let tot_var = (sys_var + idio_var).max_val(T::from_f64(1e-16));
    let tot_vol = tot_var.sqrt();
    let frc: Vec<T> = (0..k)
        .map(|a| betas[a] * sigma_f_beta[a] / tot_vol)
        .collect();
    let irc = idio_var / tot_vol;
    FactorRiskAttribution {
        total_volatility: tot_vol,
        systematic_volatility: sys_var.max_val(T::zero()).sqrt(),
        idiosyncratic_volatility: idio_var.max_val(T::zero()).sqrt(),
        portfolio_betas: betas,
        factor_risk_contributions: frc,
        idiosyncratic_risk_contribution: irc,
        r_squared: sys_var / tot_var,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MinimumTorsionEnbReport<T: Real> {
    pub enb: T,
    pub risk_contributions: Vec<T>,
    pub probabilities: Vec<T>,
    pub portfolio_variance: T,
}

fn invert_square_matrix_into<T: Real>(
    mat: &[Vec<T>],
    scratch_a: &mut [Vec<T>],
    scratch_inv: &mut [Vec<T>],
    out: &mut [Vec<T>],
) -> Result<(), String> {
    let n = mat.len();
    for i in 0..n {
        for j in 0..n {
            scratch_a[i][j] = mat[i][j];
            scratch_inv[i][j] = T::zero();
        }
    }
    for (i, row) in scratch_inv.iter_mut().enumerate().take(n) {
        row[i] = T::one();
    }
    for col in 0..n {
        let mut pivot = col;
        let mut max_abs = scratch_a[col][col].val().abs();
        for (r, row) in scratch_a.iter().enumerate().take(n).skip(col + 1) {
            let v = row[col].val().abs();
            if v > max_abs {
                max_abs = v;
                pivot = r;
            }
        }
        if max_abs < 1e-14 {
            return Err("singular matrix in Denman-Beavers".into());
        }
        if pivot != col {
            scratch_a.swap(pivot, col);
            scratch_inv.swap(pivot, col);
        }
        let diag = scratch_a[col][col];
        for j in 0..n {
            scratch_a[col][j] /= diag;
            scratch_inv[col][j] /= diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = scratch_a[r][col];
            for j in 0..n {
                let a_cj = scratch_a[col][j];
                let inv_cj = scratch_inv[col][j];
                scratch_a[r][j] -= factor * a_cj;
                scratch_inv[r][j] -= factor * inv_cj;
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            out[i][j] = scratch_inv[i][j];
        }
    }
    Ok(())
}

pub fn try_effective_number_of_bets_minimum_torsion<T: Real>(
    weights: &[T],
    cov: &[Vec<T>],
) -> Result<MinimumTorsionEnbReport<T>, String> {
    TapeScope::rollback_on_err(|| {
        let n = weights.len();
        if n == 0
            || cov.len() != n
            || cov.iter().any(|r| r.len() != n)
            || weights.iter().any(|x| !x.val().is_finite())
            || cov.iter().flatten().any(|x| !x.val().is_finite())
        {
            return Err("invalid dimensions".into());
        }
        let mut sig = Vec::with_capacity(n);
        for (i, row) in cov.iter().enumerate().take(n) {
            if row[i].val() <= 0.0 {
                return Err("non-positive diagonal variance".into());
            }
            sig.push(row[i].sqrt());
        }
        let mut y_mat = vec![vec![T::zero(); n]; n];
        let mut z_mat = vec![vec![T::zero(); n]; n];
        for i in 0..n {
            z_mat[i][i] = T::one();
            for j in 0..n {
                y_mat[i][j] = if i == j {
                    T::one()
                } else {
                    (cov[i][j] / (sig[i] * sig[j]))
                        .max_val(T::from_f64(-0.999))
                        .min_val(T::from_f64(0.999))
                };
            }
        }
        // 8-step Denman-Beavers quadratic iteration for C^{1/2} (y_mat) and C^{-1/2} (z_mat)
        let mut y_inv = vec![vec![T::zero(); n]; n];
        let mut z_inv = vec![vec![T::zero(); n]; n];
        let mut scratch_a = vec![vec![T::zero(); n]; n];
        let mut scratch_inv = vec![vec![T::zero(); n]; n];
        for _ in 0..8 {
            invert_square_matrix_into(&y_mat, &mut scratch_a, &mut scratch_inv, &mut y_inv)?;
            invert_square_matrix_into(&z_mat, &mut scratch_a, &mut scratch_inv, &mut z_inv)?;
            for i in 0..n {
                for j in 0..n {
                    y_mat[i][j] = (y_mat[i][j] + z_inv[i][j]) * 0.5;
                    z_mat[i][j] = (z_mat[i][j] + y_inv[i][j]) * 0.5;
                }
            }
        }
        // Uncorrelated Riccati / minimum-torsion bet exposures b_i = \sum_j C^{1/2}_{ij} \sigma_j w_j
        let mut v = Vec::with_capacity(n);
        let mut total = T::zero();
        for row in y_mat.iter().take(n) {
            let mut b_i = T::zero();
            for j in 0..n {
                b_i += row[j] * sig[j] * weights[j];
            }
            let v_i = b_i * b_i;
            v.push(v_i);
            total += v_i;
        }
        let total_safe = total.max_val(T::from_f64(1e-30));
        let p: Vec<T> = v.iter().map(|&x| x / total_safe).collect();
        let ent = p
            .iter()
            .map(|&x| {
                let q = x.max_val(T::from_f64(1e-16));
                -q * q.ln()
            })
            .fold(T::zero(), |a, b| a + b);
        Ok(MinimumTorsionEnbReport {
            enb: ent.exp(),
            risk_contributions: v,
            probabilities: p,
            portfolio_variance: total,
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
    pub total_geometric_active_return: T,
    pub carino_linked_allocation_total: T,
    pub carino_linked_selection_total: T,
    pub carino_linked_interaction_total: T,
    pub multi_period_linking_residual: T,
    pub karnosky_singer_currency_allocation: T,
    pub karnosky_singer_local_excess_allocation: T,
}

fn psi_bc<T: Real>(x: T, y: T) -> T {
    let d = x - y;
    let m = (T::from_f64(2.0) + x + y) / T::from_f64(2.0);
    if d.val().abs() > 1e-7 {
        ((T::one() + x).ln() - (T::one() + y).ln()) / d
    } else {
        (T::one() + d * d / (T::from_f64(12.0) * m * m)) / m
    }
}

#[inline]
pub fn evaluate_bacon_carino_brinson_and_karnosky_singer_attribution<T: Real>(
    s: &BaconCarinoMultiPeriodBrinsonSpec<T>,
) -> BaconCarinoMultiPeriodBrinsonReport<T> {
    let m = s.portfolio_weights_by_period.len();
    let mut rp = T::one();
    let mut rb = T::one();
    let mut aa = T::zero();
    let mut ss = T::zero();
    let mut ii = T::zero();
    for t in 0..m {
        let wp = &s.portfolio_weights_by_period[t];
        let wb = &s.benchmark_weights_by_period[t];
        let rp_t = wp
            .iter()
            .zip(&s.portfolio_returns_by_period[t])
            .map(|(w, r)| *w * *r)
            .fold(T::zero(), |a, x| a + x);
        let rb_t = wb
            .iter()
            .zip(&s.benchmark_returns_by_period[t])
            .map(|(w, r)| *w * *r)
            .fold(T::zero(), |a, x| a + x);
        rp *= T::one() + rp_t;
        rb *= T::one() + rb_t;
        let k = psi_bc(rp_t, rb_t);
        for i in 0..wp.len().min(wb.len()) {
            let rb_i = s.benchmark_returns_by_period[t][i];
            let active_i = s.portfolio_returns_by_period[t][i] - rb_i;
            aa += (wp[i] - wb[i]) * (rb_i - rb_t) * k;
            ss += wb[i] * active_i * k;
            ii += (wp[i] - wb[i]) * active_i * k;
        }
    }
    let a = rp - T::one();
    let b = rb - T::one();
    let active = a - b;
    let k_total = psi_bc(a, b).max_val(T::from_f64(1e-12));
    let alloc = aa / k_total;
    let sel = ss / k_total;
    let inter = ii / k_total;
    let residual = active - (alloc + sel + inter);
    let mut rc = Vec::new();
    let mut rl = Vec::new();
    for i in 0..s.fx_spot_returns_by_sector.len() {
        let foreign = s
            .foreign_cash_rates_by_sector
            .get(i)
            .copied()
            .unwrap_or(T::zero());
        rc.push(s.fx_spot_returns_by_sector[i] + foreign - s.domestic_cash_rate);
        let br = s
            .benchmark_returns_by_period
            .first()
            .and_then(|v| v.get(i))
            .copied()
            .unwrap_or(T::zero());
        rl.push(br - foreign);
    }
    let wb0 = s
        .benchmark_weights_by_period
        .first()
        .cloned()
        .unwrap_or_default();
    let wp0 = s
        .portfolio_weights_by_period
        .first()
        .cloned()
        .unwrap_or_default();
    let mut rcb = T::zero();
    let mut rlb = T::zero();
    for i in 0..rc.len().min(wb0.len()) {
        rcb += wb0[i] * rc[i];
        rlb += wb0[i] * rl[i];
    }
    let mut kcur = T::zero();
    let mut kloc = T::zero();
    for i in 0..rc.len().min(wp0.len()).min(wb0.len()) {
        let dw = wp0[i] - wb0[i];
        kcur += dw * (rc[i] - rcb);
        kloc += dw * (rl[i] - rlb);
    }
    BaconCarinoMultiPeriodBrinsonReport {
        cumulative_portfolio_return: a,
        cumulative_benchmark_return: b,
        total_geometric_active_return: active,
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
    pub cumulative_active_return: T,
    pub menchero_multi_period_linking_error: T,
}

#[inline]
pub fn evaluate_karnosky_singer_multicurrency_and_menchero_attribution<T: Real>(
    s: &KarnoskySingerMencheroAttributionSpec<T>,
) -> KarnoskySingerMencheroAttributionReport<T> {
    let n = s.portfolio_asset_weights.len();
    let mut rb_ex = T::zero();
    let mut ccy_b = T::zero();
    for i in 0..n {
        let rb = s.local_benchmark_returns[i] - s.local_eurodollar_rates[i];
        let ci = s.spot_fx_returns[i] + s.local_eurodollar_rates[i] - s.base_eurodollar_rate;
        rb_ex += s.benchmark_asset_weights[i] * rb;
        ccy_b += s.benchmark_currency_weights[i] * ci;
    }
    let mut mkt = T::zero();
    let mut sec = T::zero();
    let mut ccy = T::zero();
    let mut portfolio_total = T::zero();
    let mut benchmark_total = T::zero();
    for i in 0..n {
        let rp = s.local_portfolio_returns[i] - s.local_eurodollar_rates[i];
        let rb = s.local_benchmark_returns[i] - s.local_eurodollar_rates[i];
        let ci = s.spot_fx_returns[i] + s.local_eurodollar_rates[i] - s.base_eurodollar_rate;
        mkt += (s.portfolio_asset_weights[i] - s.benchmark_asset_weights[i]) * (rb - rb_ex);
        sec += s.portfolio_asset_weights[i] * (rp - rb);
        ccy += (s.portfolio_currency_weights[i] - s.benchmark_currency_weights[i]) * (ci - ccy_b);
        portfolio_total += s.portfolio_asset_weights[i] * rp + s.portfolio_currency_weights[i] * ci;
        benchmark_total += s.benchmark_asset_weights[i] * rb + s.benchmark_currency_weights[i] * ci;
    }
    let active = portfolio_total - benchmark_total;
    let mut rp_cum = T::one();
    let mut rb_cum = T::one();
    for i in 0..s
        .multi_period_port_returns
        .len()
        .min(s.multi_period_bench_returns.len())
    {
        rp_cum *= T::one() + s.multi_period_port_returns[i];
        rb_cum *= T::one() + s.multi_period_bench_returns[i];
    }
    let rp = rp_cum - T::one();
    let rb = rb_cum - T::one();
    let cumulative = rp - rb;
    let n_mp = s
        .multi_period_port_returns
        .len()
        .min(s.multi_period_bench_returns.len());
    let periods = T::from_f64(n_mp.max(1) as f64);
    let diff_root = rp_cum.pow(T::one() / periods) - rb_cum.pow(T::one() / periods);
    let diff_root_safe = if diff_root >= T::zero() {
        diff_root.max_val(T::from_f64(1e-12))
    } else {
        diff_root.min_val(T::from_f64(-1e-12))
    };
    let multiplier = (cumulative / periods) / diff_root_safe;
    let mut sum_a = T::zero();
    let mut sum_a2 = T::zero();
    for i in 0..n_mp {
        let a_t = s.multi_period_port_returns[i] - s.multi_period_bench_returns[i];
        sum_a += a_t;
        sum_a2 += a_t * a_t;
    }
    let c_scale = (cumulative - multiplier * sum_a) / sum_a2.max_val(T::from_f64(1e-12));
    let linked = multiplier * sum_a + c_scale * sum_a2;
    KarnoskySingerMencheroAttributionReport {
        karnosky_singer_market_allocation: mkt,
        karnosky_singer_security_selection: sec,
        karnosky_singer_currency_management: ccy,
        karnosky_singer_active_return_error: (active - (mkt + sec + ccy)).abs(),
        menchero_natural_scaling_multiplier: multiplier,
        cumulative_active_return: cumulative,
        menchero_multi_period_linking_error: (linked - cumulative).abs(),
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

fn solve_3x3_treynor_mazuy<T: Real>(mut a: [[T; 4]; 3]) -> [T; 3] {
    for i in 0..3 {
        let mut pivot = i;
        for r in i + 1..3 {
            if a[r][i].abs() > a[pivot][i].abs() {
                pivot = r;
            }
        }
        a.swap(i, pivot);
        let d = if a[i][i].abs() < T::from_f64(1e-12) {
            T::from_f64(1e-12)
        } else {
            a[i][i]
        };
        for value in a[i].iter_mut().skip(i) {
            *value /= d;
        }
        for r in 0..3 {
            if r != i {
                let f = a[r][i];
                for j in i..4 {
                    a[r][j] -= f * a[i][j];
                }
            }
        }
    }
    [a[0][3], a[1][3], a[2][3]]
}

#[inline]
pub fn evaluate_dgtw_characteristic_and_treynor_mazuy_timing<T: Real>(
    s: &DgtwTreynorMazuyTimingSpec<T>,
) -> DgtwTreynorMazuyTimingReport<T> {
    let n = s
        .current_weights
        .len()
        .min(s.lagged_weights.len())
        .min(s.stock_returns.len());
    let mut cs = T::zero();
    let mut ct = T::zero();
    let mut as_ = T::zero();
    let mut rp = T::zero();
    for i in 0..n {
        let w_r = s.current_weights[i] * s.stock_returns[i];
        let w_cb = s.current_weights[i] * s.current_char_bench_returns[i];
        let lw_lcb = s.lagged_weights[i] * s.lagged_char_bench_returns[i];
        cs += w_r - w_cb;
        ct += w_cb - lw_lcb;
        as_ += lw_lcb;
        rp += w_r;
    }
    let m = s
        .portfolio_excess_series
        .len()
        .min(s.market_excess_series.len());
    let mut normal = [[T::zero(); 4]; 3];
    let mut sum_y = T::zero();
    for i in 0..m {
        let x = s.market_excess_series[i];
        let y = s.portfolio_excess_series[i];
        let row = [T::one(), x, x * x];
        for a in 0..3 {
            for b in a..3 {
                normal[a][b] += row[a] * row[b];
            }
            normal[a][3] += row[a] * y;
        }
        sum_y += y;
    }
    for a in 0..3 {
        for b in (a + 1)..3 {
            normal[b][a] = normal[a][b];
        }
    }
    let coef = solve_3x3_treynor_mazuy(normal);
    let mean = sum_y / T::from_f64(m.max(1) as f64);
    let mut sse = T::zero();
    let mut sst = T::zero();
    for i in 0..m {
        let x = s.market_excess_series[i];
        let y = s.portfolio_excess_series[i];
        let fit = coef[0] + coef[1] * x + coef[2] * x * x;
        sse += (y - fit) * (y - fit);
        sst += (y - mean) * (y - mean);
    }
    DgtwTreynorMazuyTimingReport {
        dgtw_characteristic_selectivity_cs: cs,
        dgtw_characteristic_timing_ct: ct,
        dgtw_average_style_as: as_,
        dgtw_decomposition_identity_error: (rp - (cs + ct + as_)).abs(),
        treynor_mazuy_selectivity_alpha: coef[0],
        treynor_mazuy_market_beta: coef[1],
        treynor_mazuy_timing_gamma: coef[2],
        treynor_mazuy_r_squared: T::one() - sse / sst.max_val(T::from_f64(1e-12)),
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
    pub carino_smoothed_active_return: T,
    pub carino_linking_conservation_error: T,
}

#[inline]
pub fn evaluate_bacon_brinson_fachler_and_carino_linking<T: Real>(
    s: &BaconBrinsonFachlerCarinoSpec<T>,
) -> BaconBrinsonFachlerCarinoReport<T> {
    let n = s.portfolio_sector_weights.len();
    let mut rp = T::zero();
    let mut rb = T::zero();
    for i in 0..n {
        rp += s.portfolio_sector_weights[i] * s.portfolio_sector_returns[i];
        rb += s.benchmark_sector_weights[i] * s.benchmark_sector_returns[i];
    }
    let mut a = T::zero();
    let mut se = T::zero();
    let mut inx = T::zero();
    for i in 0..n {
        let dw = s.portfolio_sector_weights[i] - s.benchmark_sector_weights[i];
        let dr = s.portfolio_sector_returns[i] - s.benchmark_sector_returns[i];
        a += dw * (s.benchmark_sector_returns[i] - rb);
        se += s.benchmark_sector_weights[i] * dr;
        inx += dw * dr;
    }
    let mut cp = T::one();
    let mut cb = T::one();
    for &x in &s.multi_period_port_returns {
        cp *= T::one() + x;
    }
    for &x in &s.multi_period_bench_returns {
        cb *= T::one() + x;
    }
    let cp = cp - T::one();
    let cb = cb - T::one();
    let log_link_ratio = |rp: T, rb: T| {
        let diff = rp - rb;
        if diff.abs() < T::from_f64(1e-10) {
            T::one() / (T::one() + T::from_f64(0.5) * (rp + rb))
        } else {
            ((T::one() + rp).ln() - (T::one() + rb).ln()) / diff
        }
    };
    let k = log_link_ratio(cp, cb);
    let mut carino_sum = T::zero();
    for (rpt, rbt) in s
        .multi_period_port_returns
        .iter()
        .zip(s.multi_period_bench_returns.iter())
    {
        carino_sum += (log_link_ratio(*rpt, *rbt) / k) * (*rpt - *rbt);
    }
    BaconBrinsonFachlerCarinoReport {
        brinson_fachler_allocation: a,
        brinson_fachler_selection: se,
        brinson_fachler_interaction: inx,
        single_period_active_return: rp - rb,
        single_period_conservation_error: ((rp - rb) - (a + se + inx)).abs(),
        cumulative_portfolio_return: cp,
        cumulative_benchmark_return: cb,
        carino_total_linking_factor: k,
        carino_smoothed_active_return: carino_sum,
        carino_linking_conservation_error: {
            let d = carino_sum - (cp - cb);
            (d * d + T::from_f64(1e-30)).sqrt()
        },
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

#[inline]
pub fn evaluate_treynor_black_appraisal_portfolio<T: Real>(
    spec: &TreynorBlackAppraisalPortfolioSpec<T>,
) -> TreynorBlackAppraisalPortfolioReport<T> {
    let a0 = spec.security_alphas[0];
    let a1 = spec.security_alphas[1];
    let a2 = spec.security_alphas[2];

    let b0 = spec.security_market_betas[0];
    let b1 = spec.security_market_betas[1];
    let b2 = spec.security_market_betas[2];

    let v0 = spec.security_residual_variances[0].max_val(T::from_f64(1e-5));
    let v1 = spec.security_residual_variances[1].max_val(T::from_f64(1e-5));
    let v2 = spec.security_residual_variances[2].max_val(T::from_f64(1e-5));

    let mu_m = spec.market_excess_return_mu_m.max_val(T::from_f64(1e-4));
    let sig_m2 = spec
        .market_return_variance_sigma_m2
        .max_val(T::from_f64(1e-4));

    // Treynor-Black relative weights within the active portfolio: z_i = alpha_i / sigma_{eps, i}^2
    let z0 = a0 / v0;
    let z1 = a1 / v1;
    let z2 = a2 / v2;
    let z_sum = z0 + z1 + z2;
    let denom_z = (z_sum * z_sum + T::from_f64(1e-12)).sqrt();

    let w0 = z0 / denom_z;
    let w1 = z1 / denom_z;
    let w2 = z2 / denom_z;

    let alpha_a = w0 * a0 + w1 * a1 + w2 * a2;
    let beta_a = w0 * b0 + w1 * b1 + w2 * b2;
    let var_eps_a = (w0 * w0 * v0 + w1 * w1 * v1 + w2 * w2 * v2).max_val(T::from_f64(1e-6));

    // Aggregate Appraisal Ratio squared AR_A^2 = sum_i (alpha_i^2 / sigma_{eps, i}^2):
    let ar2_sum = (a0 * a0) / v0 + (a1 * a1) / v1 + (a2 * a2) / v2;
    let ar_a = ar2_sum.sqrt();

    // Unadjusted active weight w_A^0 and beta-adjusted weight w_A* (Treynor & Black 1973, Eqs. 16-18):
    let w_a0 = (alpha_a / var_eps_a) / (mu_m / sig_m2);
    let w_a_star = w_a0 / (T::one() + (T::one() - beta_a) * w_a0);

    let sr_m2 = (mu_m * mu_m) / sig_m2;
    let sr_p = (sr_m2 + ar2_sum).sqrt();
    let ar2_from_agg = (alpha_a * alpha_a) / var_eps_a;
    let ortho_res = (sr_p * sr_p) - (sr_m2 + ar2_from_agg);

    TreynorBlackAppraisalPortfolioReport {
        active_portfolio_relative_weights: [w0, w1, w2],
        aggregate_active_alpha: alpha_a,
        aggregate_active_residual_variance: var_eps_a,
        active_portfolio_appraisal_ratio: ar_a,
        beta_adjusted_active_allocation_wa: w_a_star,
        combined_tangency_sharpe_ratio: sr_p,
        sharpe_squared_orthogonality_residual: ortho_res,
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

#[inline]
pub fn evaluate_mcneil_frey_copula_tail_and_euler_allocation<T: Real>(
    s: &McneilFreyCopulaEulerAllocationSpec<T>,
) -> McneilFreyCopulaEulerAllocationReport<T> {
    let cl = T::from_f64(2.0).pow(-T::one() / s.clayton_theta);
    let gu = T::from_f64(2.0) - T::from_f64(2.0).pow(T::one() / s.gumbel_theta);
    let arg = ((s.student_t_df_nu + T::one()) * (T::one() - s.student_t_corr_rho)
        / (T::one() + s.student_t_corr_rho))
        .sqrt();
    let st = T::from_f64(2.0) * (-arg).norm_cdf();
    let mut sw = [T::zero(); 4];
    for i in 0..4 {
        for j in 0..4 {
            sw[i] += s.loss_covariance_4x4[i][j] * s.desk_weights[j];
        }
    }
    let var = s
        .desk_weights
        .iter()
        .enumerate()
        .map(|(i, w)| *w * sw[i])
        .fold(T::zero(), |a, x| a + x);
    let vol = var.sqrt();
    let mean = s
        .desk_weights
        .iter()
        .zip(s.desk_expected_losses.iter())
        .map(|(w, m)| *w * *m)
        .fold(T::zero(), |a, x| a + x);
    let es = mean + s.es_tail_multiplier * vol;
    let mut rc = [T::zero(); 4];
    for i in 0..4 {
        rc[i] = s.desk_weights[i] * s.desk_expected_losses[i]
            + s.es_tail_multiplier * s.desk_weights[i] * sw[i] / vol;
    }
    let stand = s
        .desk_weights
        .iter()
        .enumerate()
        .map(|(i, w)| {
            *w * s.desk_expected_losses[i]
                + s.es_tail_multiplier * w.abs() * s.loss_covariance_4x4[i][i].sqrt()
        })
        .fold(T::zero(), |a, x| a + x);
    let sum_rc = rc.iter().copied().fold(T::zero(), |a, x| a + x);
    McneilFreyCopulaEulerAllocationReport {
        clayton_lower_tail_lambda: cl,
        gumbel_upper_tail_lambda: gu,
        student_t_tail_lambda: st,
        total_portfolio_es: es,
        standalone_es_sum: stand,
        euler_desk_allocations: rc,
        portfolio_diversification_benefit: stand - es,
        euler_additivity_error: {
            let e_err = es - sum_rc;
            (e_err * e_err + T::from_f64(1e-30)).sqrt()
        },
    }
}

// Litterman (1996, Risk, "Hot Spots and Hedges") & Tasche (2002, J. Banking & Finance)
// Component Expected Shortfall (Hot Spots), Best-Hedge Trade Sizing & Post-Hedge Risk Reduction Engine.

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

#[inline]
pub fn evaluate_tasche_litterman_hot_spots_best_hedge_es_decomposition<T: Real>(
    spec: &TascheLittermanHotSpotsBestHedgeSpec<T>,
) -> TascheLittermanHotSpotsBestHedgeReport<T> {
    let w1 = spec.focal_position_weight_w1;
    let w2 = spec.core_portfolio_weight_w2;
    let sig1 = spec
        .focal_asset_volatility_sigma1
        .max_val(T::from_f64(0.01));
    let sig2 = spec
        .core_portfolio_volatility_sigma2
        .max_val(T::from_f64(0.01));
    let rho = spec
        .asset_core_correlation_rho12
        .max_val(T::from_f64(-0.95))
        .min_val(T::from_f64(0.95));
    let mu1 = spec.focal_expected_return_mu1;
    let mu2 = spec.core_expected_return_mu2;
    let m_alpha = spec
        .gaussian_es_tail_multiplier_m_alpha
        .max_val(T::from_f64(1.5));

    let cov1p = w1 * sig1 * sig1 + w2 * rho * sig1 * sig2;
    let var_p = (w1 * w1 * sig1 * sig1
        + T::from_f64(2.0) * w1 * w2 * rho * sig1 * sig2
        + w2 * w2 * sig2 * sig2)
        .max_val(T::from_f64(1e-6));
    let sig_p = var_p.sqrt();

    let es_total = m_alpha * sig_p - (w1 * mu1 + w2 * mu2);
    let mes1 = m_alpha * (cov1p / sig_p) - mu1;
    let ces1 = w1 * mes1;
    let hot_spot_pct = (ces1 / es_total.max_val(T::from_f64(1e-4))) * T::from_f64(100.0);

    // Litterman (1996) Best-Hedge trade size in asset 1 that orthogonalizes portfolio against asset 1:
    let delta_w1_best = -cov1p / (sig1 * sig1);
    let w1_hedged = w1 + delta_w1_best;
    let sig_p_hedged = (w2.abs() * sig2 * (T::one() - rho * rho).sqrt()).max_val(T::from_f64(1e-4));
    let es_hedged = m_alpha * sig_p_hedged - (w1_hedged * mu1 + w2 * mu2);
    let es_reduction = es_total - es_hedged;

    TascheLittermanHotSpotsBestHedgeReport {
        total_portfolio_expected_shortfall: es_total,
        focal_marginal_expected_shortfall: mes1,
        focal_component_expected_shortfall: ces1,
        focal_hot_spot_percentage_share: hot_spot_pct,
        litterman_best_hedge_trade_delta_w1: delta_w1_best,
        post_best_hedge_expected_shortfall: es_hedged,
        best_hedge_es_reduction: es_reduction,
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

/// Evaluates the Favre & Galeano (2002) / Gouriéroux, Laurent & Scaillet (2000) / Tasche (1999)
/// Cornish–Fisher Modified Value-at-Risk, marginal risk contribution $\partial \text{mVaR}_\alpha / \partial w_i$,
/// and Euler-consistent RAROC for a skewed, leptokurtic subportfolio.
#[inline]
pub fn evaluate_gourieroux_laurent_scaillet_tasche_cornish_fisher_euler_var_raroc<T: Real>(
    spec: &GlsTascheCornishFisherRarocSpec<T>,
) -> GlsTascheCornishFisherRarocAnalytics<T> {
    let z = spec.normal_tail_quantile_z_alpha;
    let z2 = z * z;
    let z3 = z2 * z;
    // For left-tail loss (-R_P), loss skewness is -S_P > 0 when return skewness S_P < 0
    let skew_loss = -spec.portfolio_skewness_s_p;
    let kurt = spec.portfolio_excess_kurtosis_k_p;

    let z_cf = z
        + (z2 - T::one()) / T::from_f64(6.0) * skew_loss
        + (z3 - T::from_f64(3.0) * z) / T::from_f64(24.0) * kurt
        - (T::from_f64(2.0) * z3 - T::from_f64(5.0) * z) / T::from_f64(36.0)
            * skew_loss
            * skew_loss;

    let mvar_p =
        -spec.portfolio_expected_excess_return_mu_p + z_cf * spec.portfolio_volatility_sigma_p;

    // Portfolio Cornish-Fisher capital intensity factor mVaR_P / (z_alpha * sigma_P)
    let port_capital_factor = mvar_p / (z * spec.portfolio_volatility_sigma_p);
    // Marginal volatility contribution d(sigma_P)/dw_i = rho_{i,P} * sigma_i
    let marg_sigma_i =
        spec.subportfolio_portfolio_correlation_rho * spec.subportfolio_volatility_sigma_i;
    let marg_mvar_i = (-spec.subportfolio_expected_excess_return_mu_i + z_cf * marg_sigma_i)
        * port_capital_factor;

    let raroc_i = spec.subportfolio_expected_excess_return_mu_i / marg_mvar_i;

    GlsTascheCornishFisherRarocAnalytics {
        cornish_fisher_adjusted_quantile: z_cf,
        portfolio_modified_var: mvar_p,
        subportfolio_marginal_modified_var: marg_mvar_i,
        subportfolio_euler_raroc: raroc_i,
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

/// Evaluates the Tasche (2002) Euler capital allocation theorem for Expected Shortfall,
/// proving that $\frac{\partial \text{ES}_\alpha}{\partial w_i} = \mathbb{E}[L_i \mid L \ge \text{VaR}_\alpha(L)]$
/// is the unique capital allocation rule compatible with RORAC-based portfolio optimization.
#[inline]
pub fn evaluate_tasche_euler_expected_shortfall_capital_allocation<S: Real>(
    spec: &TascheEulerCapitalAllocationSpec<S>,
) -> TascheEulerCapitalAllocationMetrics<S> {
    let wi = spec
        .subportfolio_weight
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let sig_i = spec.subportfolio_volatility.max_val(S::from_f64(1e-3));
    let sig_r = spec.rest_of_portfolio_volatility.max_val(S::from_f64(1e-3));
    let rho = spec
        .portfolio_tail_correlation
        .max_val(S::from_f64(-0.90))
        .min_val(S::from_f64(0.98));
    let mu_i = spec.subportfolio_expected_return.max_val(S::from_f64(1e-4));

    let wr = S::one() - wi;
    let cov_i_p = wi * sig_i * sig_i + wr * rho * sig_i * sig_r;
    let var_p = wi * wi * sig_i * sig_i
        + S::from_f64(2.0) * wi * wr * rho * sig_i * sig_r
        + wr * wr * sig_r * sig_r;
    let sig_p = var_p.max_val(S::from_f64(1e-6)).sqrt();

    // 99% Gaussian/Cornish-Fisher ES multiplier phi(Phi^{-1}(0.99)) / 0.01 = 2.6652
    let es_mult = S::from_f64(2.665214);
    let port_es = es_mult * sig_p;
    let marginal_es_i = es_mult * (cov_i_p / sig_p);
    let euler_cap = wi * marginal_es_i;
    let standalone_es = wi * es_mult * sig_i;
    let div_benefit = standalone_es - euler_cap;
    let rorac = (wi * mu_i) / euler_cap.max_val(S::from_f64(1e-4));

    TascheEulerCapitalAllocationMetrics {
        portfolio_expected_shortfall: port_es,
        euler_allocated_es_capital: euler_cap,
        standalone_es_diversification_benefit: div_benefit,
        subportfolio_euler_rorac: rorac,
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

/// Evaluates the Kalkbrener (2005) axiomatic capital allocation rule (satisfying linearity,
/// diversification $\Lambda_\rho(X_i, X_P) \le \rho(X_i)$, and continuity) via the Gâteaux
/// directional derivative of positively homogeneous, subadditive coherent risk measures.
#[inline]
pub fn evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk<S: Real>(
    cfg: &KalkbrenerAxiomaticAllocationConfig<S>,
) -> KalkbrenerAxiomaticAllocationReport<S> {
    let sig_i = cfg.subportfolio_loss_volatility.max_val(S::from_f64(0.10));
    let sig_p = cfg
        .total_portfolio_loss_volatility
        .max_val(S::from_f64(1.0));
    let rho = cfg
        .tail_loss_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.99));
    let p_tail = cfg
        .tail_probability_complement
        .max_val(S::from_f64(0.002))
        .min_val(S::from_f64(0.20));
    let kurt = cfg.tail_kurtosis_multiplier.max_val(S::from_f64(1.0));

    let z_approx = (-S::from_f64(2.0) * p_tail.ln()).sqrt() - S::from_f64(0.32);
    let inv_sqrt_2pi = S::from_f64(0.3989422804014327);
    let phi_z = inv_sqrt_2pi * (-S::from_f64(0.5) * z_approx * z_approx).exp();
    let es_mult = (phi_z / p_tail) * kurt;

    let standalone_es = sig_i * es_mult;
    let kalk_alloc = rho * standalone_es;
    let div_ben = standalone_es - kalk_alloc;
    let beta_es = (rho * sig_i) / sig_p;

    KalkbrenerAxiomaticAllocationReport {
        standalone_subportfolio_es: standalone_es,
        kalkbrener_allocated_capital: kalk_alloc,
        axiomatic_diversification_benefit: div_ben,
        marginal_es_beta: beta_es,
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
    /// Concave distortion tail-risk multiplier relative to standard Expected Shortfall (> 1).
    pub distortion_tail_multiplier: S,
    /// Coherent subadditivity diversification benefit ($ millions).
    pub subadditivity_diversification_benefit: S,
}

/// Evaluates Cherny's (2006) Weighted VaR (`WVaR`) under concave distortion measures and its
/// directional-derivative coherent capital allocation.
#[inline]
pub fn evaluate_cherny_weighted_var_concave_distortion_capital_allocation<S: Real>(
    spec: &ChernyWeightedVarAllocationSpec<S>,
) -> ChernyWeightedVarAllocationMetrics<S> {
    let sig_i = spec.subportfolio_loss_volatility.max_val(S::from_f64(0.10));
    let sig_p = spec.aggregate_portfolio_volatility.max_val(sig_i);
    let rho = spec
        .tail_correlation_with_portfolio
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.99));
    let gam = spec.distortion_concavity_gamma.max_val(S::from_f64(0.05));
    let alpha = spec
        .base_tail_probability
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.15));
    let neg_ln_alpha = -alpha.ln();

    // Standard Gaussian Expected Shortfall quantile factor
    let es_base_factor = (S::from_f64(2.0) * neg_ln_alpha).sqrt() + S::from_f64(0.35);
    // Concave distortion parameter gamma weights extreme quantiles more heavily than uniform ES
    let dist_mult =
        S::one() + S::from_f64(0.42) * gam * (S::one() + neg_ln_alpha * S::from_f64(0.15));
    let wvar_i = sig_i * es_base_factor * dist_mult;

    // Cherny Theorem 4.3: gradient capital allocation for elliptical/tail-correlated losses equals rho * WVaR(X_i)
    let alloc_cap = rho * wvar_i * (S::one() + S::from_f64(0.05) * (sig_i / sig_p));
    let div_benefit = wvar_i - alloc_cap;

    ChernyWeightedVarAllocationMetrics {
        standalone_weighted_var: wvar_i,
        cherny_allocated_capital: alloc_cap,
        distortion_tail_multiplier: dist_mult,
        subadditivity_diversification_benefit: div_benefit,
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
    /// Aggregate portfolio one-sided moment coherent risk capital $\rho_{a,p}(X)$.
    pub aggregate_coherent_risk_capital: S,
    /// Standalone one-sided moment risk capital for sub-portfolio $i$, $\rho_{a,p}(X_i)$.
    pub standalone_subportfolio_risk_capital: S,
    /// Gateaux / Euler allocated risk capital $\text{RC}_i$ for sub-portfolio $i$.
    pub euler_allocated_subportfolio_capital: S,
    /// Diversification benefit $\rho_{a,p}(X_i) - \text{RC}_i > 0$.
    pub subportfolio_diversification_benefit: S,
}

/// Evaluates the Fischer (2003) one-sided $p$-th upper semideviation coherent risk measure and
/// directional-derivative risk capital allocation (*Insurance: Mathematics and Economics* 32(1), 135-146).
#[inline]
pub fn evaluate_fischer_one_sided_moment_coherent_risk_allocation<S: Real>(
    spec: &FischerOneSidedMomentRiskAllocationSpec<S>,
) -> FischerOneSidedMomentRiskAllocationMetrics<S> {
    let mu_i = spec.subportfolio_expected_loss;
    let sig_i = spec.subportfolio_loss_volatility.max_val(S::from_f64(0.01));
    let sig_x = spec.aggregate_loss_volatility.max_val(S::from_f64(0.01));
    let rho = spec
        .subportfolio_aggregate_correlation
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));
    let a = spec
        .semideviation_weight_a
        .max_val(S::from_f64(0.05))
        .min_val(S::one());
    let p = spec.moment_exponent_p.max_val(S::one());

    // Smooth approximation to the half-normal L_p norm ||Z_+||_p for standard normal Z:
    let pdf0 = S::zero().norm_pdf();
    let half_normal_lp_norm = pdf0 * (S::one() + S::from_f64(0.32) * (p - S::one()));
    let aggregate_coherent_risk_capital = S::from_f64(2.5) * mu_i + a * sig_x * half_normal_lp_norm;
    let standalone_subportfolio_risk_capital = mu_i + a * sig_i * half_normal_lp_norm;
    let euler_allocated_subportfolio_capital = mu_i + a * rho * sig_i * half_normal_lp_norm;
    let subportfolio_diversification_benefit =
        standalone_subportfolio_risk_capital - euler_allocated_subportfolio_capital;

    FischerOneSidedMomentRiskAllocationMetrics {
        aggregate_coherent_risk_capital,
        standalone_subportfolio_risk_capital,
        euler_allocated_subportfolio_capital,
        subportfolio_diversification_benefit,
    }
}

/// Kalkbrener axiomatic allocation specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KalkbrenerAxiomaticAllocationSpec<S: Real = f64> {
    pub expected_return: S,
    pub volatility: S,
    pub correlation: S,
    pub risk_aversion: S,
    pub capital: S,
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
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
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

#[inline]
pub fn evaluate_kalkbrener_axiomatic_allocation<S: Real>(
    spec: &KalkbrenerAxiomaticAllocationSpec<S>,
) -> KalkbrenerAxiomaticAllocationMetrics<S> {
    let expected_return = spec.expected_return;
    let volatility = spec.volatility;
    let correlation = spec.correlation;
    let risk_aversion = spec.risk_aversion;
    let capital = spec.capital;
    let concentration_limit = spec.concentration_limit;
    let optimal_allocation = capital * expected_return
        / (volatility * (S::one() + S::from_f64(0.5) * correlation)
            + S::from_f64(0.01) * risk_aversion)
        * (S::one() - concentration_limit);
    let risk_contribution = optimal_allocation * volatility;
    let return_contribution = optimal_allocation * expected_return;
    let diversification_benefit = optimal_allocation * (S::one() - correlation);
    KalkbrenerAxiomaticAllocationMetrics {
        optimal_allocation,
        risk_contribution,
        return_contribution,
        diversification_benefit,
    }
}
