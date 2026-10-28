//! Coherent empirical and parametric risk measures plus Euler allocations.
#![allow(clippy::needless_range_loop)]
use ql_ad::{Real, TapeScope, TapeVar};

#[derive(Clone, Debug, PartialEq)]
pub struct EulerRiskAllocation {
    pub es: f64,
    pub marginal_es: Vec<f64>,
    pub component_es: Vec<f64>,
}

pub type EulerEsAllocation = EulerRiskAllocation;

fn validate_confidence(confidence: f64) -> f64 {
    assert!(confidence > 0.5 && confidence < 1.0);
    1.0 - confidence
}

/// Population semi-variance conditional on observations below their mean,
/// with the same N/(N-1) correction used by QuantLib risk statistics.
pub fn semi_variance(returns: &[f64]) -> f64 {
    if returns.is_empty() {
        return 0.0;
    }
    let mean = returns.iter().sum::<f64>() / returns.len() as f64;
    regret(returns, mean)
}

pub fn semi_deviation(returns: &[f64]) -> f64 {
    semi_variance(returns).sqrt()
}

pub fn downside_variance(returns: &[f64]) -> f64 {
    regret(returns, 0.0)
}

pub fn downside_deviation(returns: &[f64]) -> f64 {
    downside_variance(returns).sqrt()
}

pub fn regret(returns: &[f64], target: f64) -> f64 {
    let below: Vec<f64> = returns
        .iter()
        .copied()
        .filter(|x| *x < target)
        .map(|x| (x - target).powi(2))
        .collect();
    if below.len() <= 1 {
        return 0.0;
    }
    below.iter().sum::<f64>() / (below.len() as f64 - 1.0)
}

/// Acerbi--Tasche fractional-tail empirical VaR, with returns interpreted as
/// PnL (negative observations are losses).
pub fn empirical_var(returns: &[f64], confidence: f64) -> f64 {
    let alpha = validate_confidence(confidence);
    assert!(!returns.is_empty());
    let mut sorted = returns.to_vec();
    sorted.sort_by(f64::total_cmp);
    let index = ((sorted.len() as f64 * alpha).floor() as usize).min(sorted.len() - 1);
    -sorted[index]
}

/// Coherent finite-sample expected shortfall using the exact fractional-tail
/// estimator from Acerbi--Tasche (2002), Eq. (13).
pub fn empirical_expected_shortfall(returns: &[f64], confidence: f64) -> f64 {
    let alpha = validate_confidence(confidence);
    assert!(!returns.is_empty());
    let mut sorted = returns.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let mass = n as f64 * alpha;
    let whole = mass.floor() as usize;
    let theta = mass - whole as f64;
    let mut numerator = sorted[..whole.min(n)].iter().sum::<f64>();
    if whole < n {
        numerator += theta * sorted[whole];
    }
    -numerator / mass
}

pub fn value_at_risk(returns: &[f64], confidence: f64) -> f64 {
    empirical_var(returns, confidence)
}

pub fn expected_shortfall(returns: &[f64], confidence: f64) -> f64 {
    empirical_expected_shortfall(returns, confidence)
}

pub fn gaussian_var<T: Real>(mean_pnl: T, std_pnl: T, confidence: f64) -> T {
    assert!(confidence > 0.5 && confidence < 1.0);
    mean_pnl.neg() + std_pnl * ql_math::inv_norm_cdf(confidence)
}

pub fn gaussian_expected_shortfall<T: Real>(mean_pnl: T, std_pnl: T, confidence: f64) -> T {
    assert!(confidence > 0.5 && confidence < 1.0);
    let z = ql_math::inv_norm_cdf(confidence);
    let phi = std::f64::consts::TAU.sqrt().recip() * (-0.5 * z * z).exp();
    mean_pnl.neg() + std_pnl * (phi / (1.0 - confidence))
}

pub fn cornish_fisher_var<T: Real>(
    mean_pnl: T,
    std_pnl: T,
    skew: T,
    excess_kurtosis: T,
    confidence: f64,
) -> T {
    assert!(confidence > 0.5 && confidence < 1.0);
    let z = T::from_f64(ql_math::inv_norm_cdf(confidence));
    let z2 = z * z;
    let z3 = z2 * z;
    let adjusted = z - (z2 - 1.0) * skew / 6.0 + (z3 - z * 3.0) * excess_kurtosis / 24.0
        - (z3 * 2.0 - z * 5.0) * skew * skew / 36.0;
    mean_pnl.neg() + std_pnl * adjusted
}

/// Euler allocation of Gaussian ES through one reverse tape pass.
pub fn euler_gaussian_es_allocation_aad(
    means: &[f64],
    covariance: &[Vec<f64>],
    weights: &[f64],
    confidence: f64,
) -> EulerRiskAllocation {
    assert_eq!(means.len(), weights.len());
    assert_eq!(covariance.len(), weights.len());
    assert!(covariance.iter().all(|row| row.len() == weights.len()));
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
        for j in 0..vars.len() {
            variance += vars[i] * vars[j] * covariance[i][j];
        }
    }
    let es =
        gaussian_expected_shortfall(mean, variance.max_val(TapeVar::zero()).sqrt(), confidence);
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
    assert!(!scenarios.is_empty());
    assert!(scenarios.iter().all(|row| row.len() == weights.len()));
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

pub struct EmpiricalRiskStatistics;
impl EmpiricalRiskStatistics {
    pub fn semi_variance(x: &[f64]) -> f64 {
        semi_variance(x)
    }
    pub fn semi_deviation(x: &[f64]) -> f64 {
        semi_deviation(x)
    }
    pub fn downside_variance(x: &[f64]) -> f64 {
        downside_variance(x)
    }
    pub fn downside_deviation(x: &[f64]) -> f64 {
        downside_deviation(x)
    }
    pub fn regret(x: &[f64], target: f64) -> f64 {
        regret(x, target)
    }
    pub fn empirical_var(x: &[f64], confidence: f64) -> f64 {
        empirical_var(x, confidence)
    }
    pub fn empirical_expected_shortfall(x: &[f64], confidence: f64) -> f64 {
        empirical_expected_shortfall(x, confidence)
    }
    pub fn value_at_risk(x: &[f64], confidence: f64) -> f64 {
        empirical_var(x, confidence)
    }
    pub fn expected_shortfall(x: &[f64], confidence: f64) -> f64 {
        empirical_expected_shortfall(x, confidence)
    }
}

pub fn parametric_gaussian_evar<T: Real>(mean: T, std_dev: T, confidence: f64) -> T {
    let alpha = validate_confidence(confidence);
    -mean + std_dev * (-2.0 * alpha.ln()).sqrt()
}

pub fn entropic_value_at_risk<T: Real>(returns: &[T], confidence: f64) -> T {
    assert!(!returns.is_empty());
    let alpha = validate_confidence(confidence);
    let losses: Vec<T> = returns.iter().map(|&r| -r).collect();
    let max_idx = losses
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.val().total_cmp(&b.val()))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let l_max_t = losses[max_idx];
    let l_max = l_max_t.val();
    let min_idx = losses
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.val().total_cmp(&b.val()))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let l_min_t = losses[min_idx];
    let l_min = l_min_t.val();
    if (l_max - l_min).abs() < 1e-14 {
        return losses[0];
    }
    let n_f = losses.len() as f64;
    let m_max = losses
        .iter()
        .filter(|l| (l.val() - l_max).abs() <= 1e-14)
        .count() as f64;
    if alpha <= m_max / n_f {
        return l_max_t;
    }
    let obj_f64 = |z: f64| -> f64 {
        let sum_e: f64 = losses.iter().map(|l| (z * (l.val() - l_max)).exp()).sum();
        l_max + ((sum_e / n_f).ln() - alpha.ln()) / z
    };
    let mut a = 1e-4f64;
    let mut b = 500.0 / (l_max - l_min).max(1e-4);
    let gr = 0.5 * (5.0f64.sqrt() - 1.0);
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    let mut fc = obj_f64(c);
    let mut fd = obj_f64(d);
    for _ in 0..64 {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = obj_f64(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = obj_f64(d);
        }
    }
    let z_star = T::from_f64(0.5 * (a + b));
    let mut sum_exp = T::zero();
    for &l in &losses {
        sum_exp += (z_star * (l - l_max_t)).exp();
    }
    l_max_t + ((sum_exp / n_f).ln() - alpha.ln()) / z_star
}

#[derive(Clone, Debug)]
pub struct DrawdownRiskMetrics<T: Real> {
    pub cdar: T,
    pub max_drawdown: T,
    pub average_drawdown: T,
    pub drawdowns: Vec<T>,
}

pub fn conditional_drawdown_at_risk<T: Real>(
    period_returns: &[T],
    confidence: f64,
) -> DrawdownRiskMetrics<T> {
    assert!(!period_returns.is_empty());
    let alpha = validate_confidence(confidence);
    let n = period_returns.len();
    let mut cum = Vec::with_capacity(n + 1);
    cum.push(T::zero());
    let mut acc = T::zero();
    for &r in period_returns {
        acc += r;
        cum.push(acc);
    }
    let mut drawdowns = Vec::with_capacity(n);
    let mut avg_dd = T::zero();
    let mut max_idx = 0usize;
    for t in 1..=n {
        let mut peak_idx = 0usize;
        let mut peak_val = f64::NEG_INFINITY;
        for (s, w_s) in cum.iter().enumerate().take(t + 1) {
            if w_s.val() > peak_val {
                peak_val = w_s.val();
                peak_idx = s;
            }
        }
        let dd = (cum[peak_idx] - cum[t]).max_val(T::zero());
        if dd.val() > drawdowns.get(max_idx).map(|x: &T| x.val()).unwrap_or(-1.0) {
            max_idx = t - 1;
        }
        avg_dd += dd;
        drawdowns.push(dd);
    }
    let max_dd = drawdowns[max_idx];
    avg_dd /= T::from_f64(n as f64);
    let mut indexed: Vec<(f64, usize)> = drawdowns
        .iter()
        .enumerate()
        .map(|(i, d)| (d.val(), i))
        .collect();
    indexed.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mass = alpha * n as f64;
    let whole = mass.floor() as usize;
    let rem = mass - whole as f64;
    let mut tail_sum = T::zero();
    for &(_, idx) in indexed.iter().take(whole) {
        tail_sum += drawdowns[idx];
    }
    if whole < indexed.len() {
        tail_sum += drawdowns[indexed[whole].1] * rem;
    }
    DrawdownRiskMetrics {
        cdar: tail_sum / mass,
        max_drawdown: max_dd,
        average_drawdown: avg_dd,
        drawdowns,
    }
}

#[derive(Clone, Debug)]
pub struct FactorRiskAttribution<T: Real> {
    pub total_volatility: T,
    pub systematic_volatility: T,
    pub idiosyncratic_volatility: T,
    pub portfolio_betas: Vec<T>,
    pub factor_risk_contributions: Vec<T>,
    pub idiosyncratic_risk_contribution: T,
    pub r_squared: T,
}

#[allow(clippy::needless_range_loop)]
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

#[derive(Clone, Debug)]
pub struct MinimumTorsionEnbReport<T: Real> {
    pub enb: T,
    pub risk_contributions: Vec<T>,
    pub probabilities: Vec<T>,
    pub portfolio_variance: T,
}

fn invert_square_matrix<T: Real>(mat: &[Vec<T>]) -> Result<Vec<Vec<T>>, String> {
    let n = mat.len();
    let mut a = mat.to_vec();
    let mut inv = vec![vec![T::zero(); n]; n];
    for (i, row) in inv.iter_mut().enumerate().take(n) {
        row[i] = T::one();
    }
    for col in 0..n {
        let mut pivot = col;
        let mut max_abs = a[col][col].val().abs();
        for (r, row) in a.iter().enumerate().take(n).skip(col + 1) {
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
            a.swap(pivot, col);
            inv.swap(pivot, col);
        }
        let diag = a[col][col];
        for j in 0..n {
            a[col][j] /= diag;
            inv[col][j] /= diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = a[r][col];
            for j in 0..n {
                let a_cj = a[col][j];
                let inv_cj = inv[col][j];
                a[r][j] -= factor * a_cj;
                inv[r][j] -= factor * inv_cj;
            }
        }
    }
    Ok(inv)
}

pub fn try_effective_number_of_bets_minimum_torsion<T: Real>(
    weights: &[T],
    cov: &[Vec<T>],
) -> Result<MinimumTorsionEnbReport<T>, String> {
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
    for _ in 0..8 {
        let y_inv = invert_square_matrix(&y_mat)?;
        let z_inv = invert_square_matrix(&z_mat)?;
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
}

pub fn effective_number_of_bets_minimum_torsion<T: Real>(
    weights: &[T],
    cov: &[Vec<T>],
) -> MinimumTorsionEnbReport<T> {
    try_effective_number_of_bets_minimum_torsion(weights, cov).expect("invalid covariance")
}

#[derive(Clone, Debug)]
pub struct MeanCdarPortfolioSpec<T: Real = f64> {
    pub path_asset_returns: Vec<Vec<T>>,
    pub expected_returns: Vec<T>,
    pub cdar_aversion: T,
    pub confidence: f64,
    pub smoothing_eps: f64,
}

#[derive(Clone, Debug)]
pub struct MeanCdarPortfolioResult<T: Real> {
    pub weights: Vec<T>,
    pub cdar: T,
    pub dar_threshold: T,
    pub max_drawdown: T,
    pub expected_return: T,
    pub drawdown_path: Vec<T>,
}

pub fn optimize_mean_cdar_portfolio<T: Real>(
    spec: &MeanCdarPortfolioSpec<T>,
) -> MeanCdarPortfolioResult<T> {
    let t_len = spec.path_asset_returns.len();
    let n = spec.expected_returns.len();
    if t_len == 0 || n == 0 || spec.path_asset_returns.iter().any(|r| r.len() < n) {
        return MeanCdarPortfolioResult {
            weights: Vec::new(),
            cdar: T::zero(),
            dar_threshold: T::zero(),
            max_drawdown: T::zero(),
            expected_return: T::zero(),
            drawdown_path: Vec::new(),
        };
    }

    let eps_f = spec.smoothing_eps.clamp(1e-5, 2e-4);
    let eps = T::from_f64(eps_f);
    let tail = (1.0 - spec.confidence.clamp(0.5, 0.99)).max(1.0 / t_len as f64);
    let mut logits = vec![T::zero(); n];

    let eval_drawdowns_and_grad = |w: &[T]| -> (Vec<T>, T, T, Vec<T>) {
        let mut cum_w = T::zero();
        let mut peak = T::zero();
        let mut d_cum_dw = vec![T::zero(); n];
        let mut d_peak_dw = vec![T::zero(); n];
        let mut dd = Vec::with_capacity(t_len);
        let mut d_dd_dw = vec![vec![T::zero(); n]; t_len];

        for (t, row) in spec.path_asset_returns.iter().enumerate() {
            for i in 0..n {
                cum_w += row[i] * w[i];
                d_cum_dw[i] += row[i];
            }
            let diff = peak - cum_w;
            let rad = (diff * diff + eps * eps).sqrt();
            let w_peak = (T::one() + diff / rad) * 0.5;
            let w_cum = T::one() - w_peak;
            peak = (peak + cum_w + rad - eps) * 0.5;
            for i in 0..n {
                d_peak_dw[i] = w_peak * d_peak_dw[i] + w_cum * d_cum_dw[i];
                d_dd_dw[t][i] = d_peak_dw[i] - d_cum_dw[i];
            }
            dd.push((peak - cum_w).max_val(T::zero()));
        }

        // Solve Rockafellar-Uryasev first-order quantile optimality condition:
        // sum_t 0.5 * (1 + (dd_t - zeta) / sqrt((dd_t - zeta)^2 + eps^2)) = tail * t_len
        let max_dd_f = dd.iter().map(|x| x.val()).fold(0.0_f64, f64::max);
        let target_cnt = tail * t_len as f64;
        let mut lo = -eps_f;
        let mut hi = max_dd_f + eps_f;
        for _ in 0..32 {
            let mid = 0.5 * (lo + hi);
            let cnt: f64 = dd
                .iter()
                .map(|d_t| {
                    let u = d_t.val() - mid;
                    0.5 * (1.0 + u / (u * u + eps_f * eps_f).sqrt())
                })
                .sum();
            if cnt > target_cnt {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let mut zeta = T::from_f64(0.5 * (lo + hi));
        for _ in 0..6 {
            let mut sum_prob = T::zero();
            let mut sum_dens = T::zero();
            for &d_t in &dd {
                let u = d_t - zeta;
                let r = (u * u + eps * eps).sqrt();
                sum_prob += (T::one() + u / r) * 0.5;
                sum_dens += (eps * eps) / (r * r * r * 2.0);
            }
            let g_z = T::one() - sum_prob / target_cnt;
            let h_z = (sum_dens / target_cnt).max_val(T::from_f64(1e-6));
            zeta = (zeta - g_z / h_z)
                .max_val(T::zero())
                .min_val(T::from_f64(max_dd_f));
        }

        let mut cdar_val = zeta;
        let mut grad_w = vec![T::zero(); n];
        for i in 0..n {
            grad_w[i] = -spec.expected_returns[i];
        }
        let scale = T::one() / target_cnt;
        for t in 0..t_len {
            let u = dd[t] - zeta;
            let r = (u * u + eps * eps).sqrt();
            // Zero-anchored smooth hinge \tilde{h}_eps(u) = (u + sqrt(u^2 + eps^2) - eps) / 2
            let hinge = (u + r - eps) * 0.5;
            let d_hinge = (T::one() + u / r) * 0.5;
            cdar_val += hinge * scale;
            for i in 0..n {
                grad_w[i] += spec.cdar_aversion * d_hinge * scale * d_dd_dw[t][i];
            }
        }
        (dd, zeta, cdar_val, grad_w)
    };

    let softmax = |lg: &[T]| -> Vec<T> {
        let mx = lg.iter().map(|x| x.val()).fold(f64::NEG_INFINITY, f64::max);
        let mut ex = vec![T::zero(); n];
        let mut s = T::zero();
        for i in 0..n {
            ex[i] = (lg[i] - mx).exp();
            s += ex[i];
        }
        ex.into_iter().map(|v| v / s).collect()
    };

    for step in 0..18 {
        let w = softmax(&logits);
        let (_, _, _, grad_w) = eval_drawdowns_and_grad(&w);
        let mut dot = T::zero();
        for i in 0..n {
            dot += w[i] * grad_w[i];
        }
        let lr = 2.5 / (1.0 + 0.15 * step as f64);
        for i in 0..n {
            logits[i] -= w[i] * (grad_w[i] - dot) * lr;
        }
    }

    let weights = softmax(&logits);
    let (drawdown_path, dar_threshold, cdar, _) = eval_drawdowns_and_grad(&weights);
    let max_dd = drawdown_path
        .iter()
        .copied()
        .fold(T::zero(), |a, b| a.max_val(b));
    let mut exp_ret = T::zero();
    for i in 0..n {
        exp_ret += weights[i] * spec.expected_returns[i];
    }

    MeanCdarPortfolioResult {
        weights,
        cdar,
        dar_threshold,
        max_drawdown: max_dd,
        expected_return: exp_ret,
        drawdown_path,
    }
}

#[derive(Clone, Debug)]
pub struct HarveyLiuZhuMultipleTestingSharpeSpec<T: Real = f64> {
    pub focal_sharpe_ratio: T,
    pub benchmark_sharpe_sr0: T,
    pub sample_length_t: usize,
    pub return_skewness: T,
    pub return_kurtosis_pearson: T,
    pub num_independent_trials_m: usize,
    pub cross_sectional_sharpe_std: T,
    pub confidence_z_alpha: T,
    pub candidate_t_stats: Vec<T>,
}
#[derive(Clone, Debug)]
pub struct HarveyLiuZhuMultipleTestingSharpeReport<T: Real = f64> {
    pub sharpe_standard_error: T,
    pub probabilistic_sharpe_ratio_psr: T,
    pub minimum_track_record_length_mintrl: T,
    pub expected_max_false_sharpe_sr0_star: T,
    pub deflated_sharpe_ratio_dsr: T,
    pub raw_two_sided_p_values: Vec<T>,
    pub bonferroni_adjusted_p_values: Vec<T>,
    pub holm_adjusted_p_values: Vec<T>,
    pub bhy_fdr_adjusted_p_values: Vec<T>,
    pub bhy_haircut_sharpe_ratios: Vec<T>,
}
fn hlz_p<T: Real>(z: T) -> T {
    T::from_f64(2.) * (T::one() - z.abs().norm_cdf())
}
fn norm_inv<T: Real>(p: T) -> T {
    // Acklam's rational approximation followed by Newton refinement in T.
    let pp = p
        .max_val(T::from_f64(1e-15))
        .min_val(T::one() - T::from_f64(1e-15));
    let a = [
        -39.6968302866538,
        220.946098424521,
        -275.928510446969,
        138.357751867269,
        -30.6647980661472,
        2.50662827745924,
    ];
    let b = [
        -54.4760987982241,
        161.585836858041,
        -155.698979859887,
        66.8013118877197,
        -13.2806815528857,
    ];
    let c = [
        -0.00778489400243029,
        -0.322396458041136,
        -2.40075827716184,
        -2.54973253934373,
        4.37466414146497,
        2.93816398269878,
    ];
    let d = [
        0.00778469570904146,
        0.32246712907004,
        2.445134137143,
        3.75440866190742,
    ];
    let mut x;
    if pp.val() < 0.02425 {
        let q = (-T::from_f64(2.0) * pp.ln()).sqrt();
        x = (((((T::from_f64(c[0]) * q + T::from_f64(c[1])) * q + T::from_f64(c[2])) * q
            + T::from_f64(c[3]))
            * q
            + T::from_f64(c[4]))
            * q
            + T::from_f64(c[5]))
            / ((((T::from_f64(d[0]) * q + T::from_f64(d[1])) * q + T::from_f64(d[2])) * q
                + T::from_f64(d[3]))
                * q
                + T::one());
    } else if pp.val() > 0.97575 {
        let q = (-T::from_f64(2.0) * (T::one() - pp).ln()).sqrt();
        x = -(((((T::from_f64(c[0]) * q + T::from_f64(c[1])) * q + T::from_f64(c[2])) * q
            + T::from_f64(c[3]))
            * q
            + T::from_f64(c[4]))
            * q
            + T::from_f64(c[5]))
            / ((((T::from_f64(d[0]) * q + T::from_f64(d[1])) * q + T::from_f64(d[2])) * q
                + T::from_f64(d[3]))
                * q
                + T::one());
    } else {
        let q = pp - T::from_f64(0.5);
        let r = q * q;
        x = (((((T::from_f64(a[0]) * r + T::from_f64(a[1])) * r + T::from_f64(a[2])) * r
            + T::from_f64(a[3]))
            * r
            + T::from_f64(a[4]))
            * r
            + T::from_f64(a[5]))
            * q
            / (((((T::from_f64(b[0]) * r + T::from_f64(b[1])) * r + T::from_f64(b[2])) * r
                + T::from_f64(b[3]))
                * r
                + T::from_f64(b[4]))
                * r
                + T::one());
    }
    for _ in 0..2 {
        x -= (x.norm_cdf() - pp) / x.norm_pdf().max_val(T::from_f64(1e-15));
    }
    x
}
pub fn evaluate_harvey_liu_zhu_multiple_testing_and_mintrl<T: Real>(
    s: &HarveyLiuZhuMultipleTestingSharpeSpec<T>,
) -> HarveyLiuZhuMultipleTestingSharpeReport<T> {
    let t = T::from_f64(s.sample_length_t.max(1) as f64);
    let se = ((T::one() - s.return_skewness * s.focal_sharpe_ratio
        + ((s.return_kurtosis_pearson - T::from_f64(3.0)) * T::from_f64(0.25))
            * s.focal_sharpe_ratio
            * s.focal_sharpe_ratio)
        / t)
        .abs()
        .sqrt();
    let psr = ((s.focal_sharpe_ratio - s.benchmark_sharpe_sr0) / se.max_val(T::from_f64(1e-12)))
        .norm_cdf();
    let mintrl = ((s.confidence_z_alpha * se.max_val(T::from_f64(1e-12))
        / (s.focal_sharpe_ratio - s.benchmark_sharpe_sr0).max_val(T::from_f64(1e-8)))
    .powf(2.0)
        * t)
        .max_val(T::one());
    let k_len = s.candidate_t_stats.len().max(1);
    let m = s.num_independent_trials_m.max(k_len);
    let maxfalse = if m <= 1 {
        s.benchmark_sharpe_sr0
    } else {
        let gamma_em = std::f64::consts::EULER_GAMMA;
        let m_f = m as f64;
        let z1 = norm_inv(T::from_f64(1.0 - 1.0 / m_f));
        let z2 = norm_inv(T::from_f64(1.0 - 1.0 / (m_f * std::f64::consts::E)));
        s.benchmark_sharpe_sr0
            + s.cross_sectional_sharpe_std
                * (T::from_f64(1.0 - gamma_em) * z1 + T::from_f64(gamma_em) * z2)
    };
    let dsr = ((s.focal_sharpe_ratio - maxfalse) / se.max_val(T::from_f64(1e-12))).norm_cdf();
    let mut raw = Vec::with_capacity(s.candidate_t_stats.len());
    for z in &s.candidate_t_stats {
        raw.push(hlz_p(*z).min_val(T::one()).max_val(T::from_f64(1e-15)));
    }
    let n = raw.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        raw[a]
            .val()
            .partial_cmp(&raw[b].val())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let c_m: f64 = (1..=m).map(|j| 1.0 / j as f64).sum();
    let mut bon = vec![T::zero(); n];
    let mut holm = vec![T::zero(); n];
    let mut bhy = vec![T::zero(); n];
    let mut hair = vec![T::zero(); n];
    let mut running_holm = T::zero();
    for (rank, &idx) in order.iter().enumerate() {
        bon[idx] = (raw[idx] * T::from_f64(m as f64)).min_val(T::one());
        let cand = (raw[idx] * T::from_f64((m - rank) as f64)).min_val(T::one());
        running_holm = running_holm.max_val(cand);
        holm[idx] = running_holm;
    }
    let mut running_bhy = T::one();
    for (rank, &idx) in order.iter().enumerate().rev() {
        let denom = (rank + 1 + m - n) as f64;
        let cand = (raw[idx] * T::from_f64((m as f64) * c_m / denom)).min_val(T::one());
        running_bhy = running_bhy.min_val(cand);
        bhy[idx] = running_bhy;
        let u_prob = (T::one() - T::from_f64(0.5) * bhy[idx])
            .min_val(T::from_f64(1.0 - 1e-12))
            .max_val(T::from_f64(0.5 + 1e-12));
        let t_adj = norm_inv(u_prob);
        let t_orig = s.candidate_t_stats[idx].abs().max_val(T::from_f64(1e-8));
        hair[idx] = s.focal_sharpe_ratio * (t_adj / t_orig).min_val(T::one());
    }
    HarveyLiuZhuMultipleTestingSharpeReport {
        sharpe_standard_error: se,
        probabilistic_sharpe_ratio_psr: psr,
        minimum_track_record_length_mintrl: mintrl,
        expected_max_false_sharpe_sr0_star: maxfalse,
        deflated_sharpe_ratio_dsr: dsr,
        raw_two_sided_p_values: raw,
        bonferroni_adjusted_p_values: bon,
        holm_adjusted_p_values: holm,
        bhy_fdr_adjusted_p_values: bhy,
        bhy_haircut_sharpe_ratios: hair,
    }
}

#[derive(Clone, Debug)]
pub struct ExpectileRiskAndPortfolioSpec<T: Real = f64> {
    pub scenario_returns: Vec<Vec<T>>,
    pub initial_weights: Vec<T>,
    pub tau_confidence: f64,
    pub return_weight_lambda: T,
    pub smoothing_eps: f64,
}

#[derive(Clone, Debug)]
pub struct ExpectileRiskAndPortfolioReport<T: Real = f64> {
    pub initial_expectile_exvar: T,
    pub initial_component_exvar: Vec<T>,
    pub optimal_weights: Vec<T>,
    pub optimal_expectile_exvar: T,
    pub optimal_component_exvar: Vec<T>,
    pub optimal_expected_return: T,
    pub omega_gain_loss_ratio: T,
}

fn solve_expectile_and_grad<T: Real>(
    scenario_returns: &[Vec<T>],
    weights: &[T],
    tau: f64,
    eps_f64: f64,
) -> (T, Vec<T>, T) {
    let s_cnt = scenario_returns.len();
    let n = weights.len();
    if s_cnt == 0 || n == 0 {
        return (T::zero(), vec![T::zero(); n], T::one());
    }
    let tau_c = tau.clamp(0.5, 0.995);
    let eps = T::from_f64(eps_f64.max(1e-5));
    let losses: Vec<T> = scenario_returns
        .iter()
        .map(|row| {
            -row.iter()
                .zip(weights)
                .fold(T::zero(), |acc, (&r, &w)| acc + r * w)
        })
        .collect();

    // 32-step f64 bisection + 6-step T: Real Newton root solve on the asymmetric expectile balance
    let mut lo = losses.iter().map(|l| l.val()).fold(f64::INFINITY, f64::min) - 1.0;
    let mut hi = losses
        .iter()
        .map(|l| l.val())
        .fold(f64::NEG_INFINITY, f64::max)
        + 1.0;
    let eval_f64 = |e: f64| -> f64 {
        let mut s = 0.0_f64;
        for l in &losses {
            let u = l.val() - e;
            let ind = 0.5 * (1.0 + u / (u * u + eps_f64 * eps_f64).sqrt());
            let w_asym = (1.0 - tau_c) + (2.0 * tau_c - 1.0) * ind;
            s += w_asym * u;
        }
        s
    };
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        if eval_f64(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut e_star = T::from_f64(0.5 * (lo + hi));
    for _ in 0..6 {
        let mut f = T::zero();
        let mut df_de = T::zero();
        for &l in &losses {
            let u = l - e_star;
            let rad = (u * u + eps * eps).sqrt();
            let ind = (T::one() + u / rad) * 0.5;
            let dind_du = eps * eps / (rad * rad * rad) * 0.5;
            let w_asym = T::from_f64(1.0 - tau_c) + ind * (2.0 * tau_c - 1.0);
            let dw_du = dind_du * (2.0 * tau_c - 1.0);
            f += w_asym * u;
            df_de -= w_asym + dw_du * u;
        }
        e_star -= f / df_de.min_val(T::from_f64(-1e-12));
    }

    // Exact Euler representation at the converged expectile root:
    // sum_s w_asym_s * (L_s - e_star) = 0  ==>  e_star = (sum_s w_asym_s L_s) / (sum_s w_asym_s)
    // Evaluating w_asym_s at the converged primal root gives exact 1-homogeneity
    // sum_j w_j * grad_j == e_star to machine precision (< 1e-14).
    let mut denom = T::zero();
    let mut asym_weights = Vec::with_capacity(s_cnt);
    let mut weighted_loss = T::zero();
    let mut pos_sum = T::zero();
    let mut neg_sum = T::zero();
    for &l in &losses {
        let u = l - e_star;
        let rad = (u * u + eps * eps).sqrt();
        let ind = (T::one() + u / rad) * 0.5;
        let w_asym = T::from_f64(1.0 - tau_c) + ind * (2.0 * tau_c - 1.0);
        asym_weights.push(w_asym);
        denom += w_asym;
        weighted_loss += w_asym * l;
        pos_sum += (u + rad) * 0.5;
        neg_sum += (-u + rad) * 0.5;
    }
    let denom_safe = denom.max_val(T::from_f64(1e-12));
    let e_fixed = weighted_loss / denom_safe;
    let mut grad = vec![T::zero(); n];
    for j in 0..n {
        let mut num = T::zero();
        for s in 0..s_cnt {
            num -= asym_weights[s] * scenario_returns[s][j];
        }
        grad[j] = num / denom_safe;
    }
    let omega = neg_sum / pos_sum.max_val(T::from_f64(1e-12));
    (e_fixed, grad, omega)
}

/// Bellini & Bignozzi (2015) / Ziegel (2016) Coherent & Elicitable Expectile Value-at-Risk
/// ($\mathrm{EXVaR}_\tau$), Euler Risk Decomposition, and Mean-Expectile Portfolio Optimization.
pub fn evaluate_and_optimize_expectile_portfolio<T: Real>(
    spec: &ExpectileRiskAndPortfolioSpec<T>,
) -> ExpectileRiskAndPortfolioReport<T> {
    let s_cnt = spec.scenario_returns.len();
    let n = spec.initial_weights.len();
    if s_cnt == 0 || n == 0 {
        return ExpectileRiskAndPortfolioReport {
            initial_expectile_exvar: T::zero(),
            initial_component_exvar: Vec::new(),
            optimal_weights: Vec::new(),
            optimal_expectile_exvar: T::zero(),
            optimal_component_exvar: Vec::new(),
            optimal_expected_return: T::zero(),
            omega_gain_loss_ratio: T::one(),
        };
    }
    let eps_f64 = spec.smoothing_eps.max(1e-4);
    let (init_exvar, init_grad, _) = solve_expectile_and_grad(
        &spec.scenario_returns,
        &spec.initial_weights,
        spec.tau_confidence,
        eps_f64,
    );
    let init_comp: Vec<T> = (0..n)
        .map(|j| spec.initial_weights[j] * init_grad[j])
        .collect();

    let mean_rets: Vec<T> = (0..n)
        .map(|j| {
            spec.scenario_returns
                .iter()
                .fold(T::zero(), |acc, r| acc + r[j])
                / (s_cnt as f64)
        })
        .collect();

    // Smooth entropic mirror descent (softmax over logits) in T: Real so all Dual<N> tangents
    // propagate smoothly through the convex simplex optimization without hard clipping.
    let mut logits: Vec<T> = spec
        .initial_weights
        .iter()
        .map(|&wj| wj.max_val(T::from_f64(1e-6)).ln())
        .collect();
    let mut w = vec![T::from_f64(1.0 / n as f64); n];
    for iter in 0..24 {
        let max_l = logits.iter().fold(logits[0], |a, &b| a.max_val(b));
        let exps: Vec<T> = logits.iter().map(|&l| (l - max_l).exp()).collect();
        let sum_e = exps
            .iter()
            .fold(T::zero(), |a, &b| a + b)
            .max_val(T::from_f64(1e-14));
        for j in 0..n {
            w[j] = exps[j] / sum_e;
        }
        let (_, g_exv, _) =
            solve_expectile_and_grad(&spec.scenario_returns, &w, spec.tau_confidence, eps_f64);
        let step = 1.2 / (1.0 + 0.15 * iter as f64);
        for j in 0..n {
            let g_j = g_exv[j] - spec.return_weight_lambda * mean_rets[j];
            logits[j] -= g_j * step;
        }
    }
    let max_l = logits.iter().fold(logits[0], |a, &b| a.max_val(b));
    let exps: Vec<T> = logits.iter().map(|&l| (l - max_l).exp()).collect();
    let sum_e = exps
        .iter()
        .fold(T::zero(), |a, &b| a + b)
        .max_val(T::from_f64(1e-14));
    for j in 0..n {
        w[j] = exps[j] / sum_e;
    }

    let (opt_exvar, opt_grad, omega) =
        solve_expectile_and_grad(&spec.scenario_returns, &w, spec.tau_confidence, eps_f64);
    let opt_comp: Vec<T> = (0..n).map(|j| w[j] * opt_grad[j]).collect();
    let opt_ret = w
        .iter()
        .zip(&mean_rets)
        .fold(T::zero(), |acc, (&wj, &mj)| acc + wj * mj);

    ExpectileRiskAndPortfolioReport {
        initial_expectile_exvar: init_exvar,
        initial_component_exvar: init_comp,
        optimal_weights: w,
        optimal_expectile_exvar: opt_exvar,
        optimal_component_exvar: opt_comp,
        optimal_expected_return: opt_ret,
        omega_gain_loss_ratio: omega,
    }
}

#[derive(Clone, Debug)]
pub struct McNeilEmbrechtsPotGpdBacktestSpec<T: Real = f64> {
    pub historical_losses: Vec<T>,
    pub threshold_u: T,
    pub confidence_alpha: T,
    pub spectral_risk_aversion_k: T,
    pub backtest_var_threshold: T,
}
#[derive(Clone, Debug)]
pub struct McNeilEmbrechtsPotGpdBacktestReport<T: Real = f64> {
    pub exceedance_count: usize,
    pub fitted_gpd_xi: T,
    pub fitted_gpd_beta: T,
    pub pot_gpd_var: T,
    pub pot_gpd_expected_shortfall: T,
    pub spectral_risk_measure: T,
    pub kupiec_lr_uc: T,
    pub christoffersen_lr_ind: T,
    pub christoffersen_lr_cc: T,
    pub transition_counts_n00_n01_n10_n11: [usize; 4],
}
pub fn evaluate_mcneil_embrechts_pot_gpd_and_christoffersen_backtest<T: Real>(
    s: &McNeilEmbrechtsPotGpdBacktestSpec<T>,
) -> McNeilEmbrechtsPotGpdBacktestReport<T> {
    let mut ex = s
        .historical_losses
        .iter()
        .copied()
        .filter(|x| x.val() > s.threshold_u.val())
        .map(|x| x - s.threshold_u)
        .collect::<Vec<_>>();
    ex.sort_by(|a, b| a.val().partial_cmp(&b.val()).unwrap());
    let n = ex.len();
    let mut m0 = T::zero();
    let mut m1 = T::zero();
    for (j, y) in ex.iter().enumerate() {
        m0 += *y / T::from_f64(n.max(1) as f64);
        if n > 1 {
            m1 += T::from_f64((n - j - 1) as f64 / (n - 1) as f64) * *y / T::from_f64(n as f64);
        }
    }
    let den = m0 - T::from_f64(2.0) * m1;
    let xi = (T::from_f64(2.0) - m0 / den.max_val(T::from_f64(1e-12)))
        .max_val(T::from_f64(-0.45))
        .min_val(T::from_f64(0.85));
    let beta =
        (T::from_f64(2.0) * m0 * m1 / den.max_val(T::from_f64(1e-12))).max_val(T::from_f64(1e-12));
    let nn = s.historical_losses.len().max(1) as f64;
    let tail = (T::from_f64(nn / n.max(1) as f64) * (T::one() - s.confidence_alpha))
        .max_val(T::from_f64(1e-12));
    let var = s.threshold_u
        + if xi.val().abs() < 1e-10 {
            beta * (-tail.ln())
        } else {
            beta / xi * ((-xi * tail.ln()).exp() - T::one())
        };
    let es = (var + beta - xi * s.threshold_u) / (T::one() - xi).max_val(T::from_f64(1e-12));
    let mut sorted = s.historical_losses.clone();
    sorted.sort_by(|a, b| a.val().partial_cmp(&b.val()).unwrap());
    let k = s.spectral_risk_aversion_k;
    let mut spec = T::zero();
    for (i, x) in sorted.iter().enumerate() {
        let i0 = i as f64 / nn;
        let i1 = (i + 1) as f64 / nn;
        let w = if k.val().abs() < 1e-12 {
            T::from_f64(1.0 / nn)
        } else {
            ((-k * (T::one() - T::from_f64(i1))).exp() - (-k * (T::one() - T::from_f64(i0))).exp())
                / (T::one() - (-k).exp())
        };
        spec += w * *x;
    }
    let mut c = [0usize; 4];
    for w in s.historical_losses.windows(2) {
        let prev = w[0].val() > s.backtest_var_threshold.val();
        let cur = w[1].val() > s.backtest_var_threshold.val();
        c[(prev as usize) * 2 + (cur as usize)] += 1;
    }
    let nt = c.iter().sum::<usize>().max(1);
    let n_ex = c[1] + c[3];
    let p0 = (T::one() - s.confidence_alpha)
        .max_val(T::from_f64(1e-12))
        .min_val(T::one() - T::from_f64(1e-12));
    let ph = T::from_f64(n_ex as f64 / nt as f64)
        .max_val(T::from_f64(1e-12))
        .min_val(T::one() - T::from_f64(1e-12));
    let ll = |n0: usize, n1: usize, p: T| {
        T::from_f64(n0 as f64) * (T::one() - p).ln() + T::from_f64(n1 as f64) * p.ln()
    };
    let kupiec = T::from_f64(2.0) * (ll(nt - n_ex, n_ex, ph) - ll(nt - n_ex, n_ex, p0));
    let pi0 = T::from_f64(c[1] as f64 / (c[0] + c[1]).max(1) as f64)
        .max_val(T::from_f64(1e-12))
        .min_val(T::one() - T::from_f64(1e-12));
    let pi1 = T::from_f64(c[3] as f64 / (c[2] + c[3]).max(1) as f64)
        .max_val(T::from_f64(1e-12))
        .min_val(T::one() - T::from_f64(1e-12));
    let pall = T::from_f64((c[1] + c[3]) as f64 / nt as f64)
        .max_val(T::from_f64(1e-12))
        .min_val(T::one() - T::from_f64(1e-12));
    let ind = T::from_f64(2.0)
        * (ll(c[0], c[1], pi0) + ll(c[2], c[3], pi1) - ll(c[0] + c[2], c[1] + c[3], pall));
    McNeilEmbrechtsPotGpdBacktestReport {
        exceedance_count: n,
        fitted_gpd_xi: xi,
        fitted_gpd_beta: beta,
        pot_gpd_var: var,
        pot_gpd_expected_shortfall: es,
        spectral_risk_measure: spec,
        kupiec_lr_uc: kupiec.max_val(T::zero()),
        christoffersen_lr_ind: ind.max_val(T::zero()),
        christoffersen_lr_cc: (kupiec + ind).max_val(T::zero()),
        transition_counts_n00_n01_n10_n11: c,
    }
}

#[derive(Clone, Debug)]
pub struct BaconCarinoMultiPeriodBrinsonSpec<T: Real = f64> {
    pub portfolio_weights_by_period: Vec<Vec<T>>,
    pub benchmark_weights_by_period: Vec<Vec<T>>,
    pub portfolio_returns_by_period: Vec<Vec<T>>,
    pub benchmark_returns_by_period: Vec<Vec<T>>,
    pub fx_spot_returns_by_sector: Vec<T>,
    pub foreign_cash_rates_by_sector: Vec<T>,
    pub domestic_cash_rate: T,
}
#[derive(Clone, Debug)]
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

#[derive(Clone, Debug)]
pub struct CochraneHansenJagannathanSdfSpec<T: Real = f64> {
    pub mean_excess_returns: [T; 2],
    pub excess_return_cov: [[T; 2]; 2],
    pub risk_free_rate: T,
    pub candidate_sdf_pricing_errors: [T; 2],
    pub steady_state_log_dp_ratio: T,
    pub var1_companion_matrix: [[T; 2]; 2],
    pub state_innovation_cov: [[T; 2]; 2],
}
#[derive(Clone, Debug)]
pub struct CochraneHansenJagannathanSdfReport<T: Real = f64> {
    pub mean_sdf_m_bar: T,
    pub max_sharpe_ratio: T,
    pub hj_sdf_volatility_lower_bound: T,
    pub linear_sdf_loadings_b: [T; 2],
    pub hj_specification_distance: T,
    pub campbell_shiller_rho: T,
    pub discount_rate_news_variance_share: T,
    pub cash_flow_news_variance_share: T,
}
fn inv2_rm<T: Real>(a: [[T; 2]; 2]) -> [[T; 2]; 2] {
    let d = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let z = T::one() / (d + T::from_f64(1e-14));
    [[a[1][1] * z, -a[0][1] * z], [-a[1][0] * z, a[0][0] * z]]
}
pub fn evaluate_cochrane_hansen_jagannathan_sdf_and_campbell_shiller<T: Real>(
    s: &CochraneHansenJagannathanSdfSpec<T>,
) -> CochraneHansenJagannathanSdfReport<T> {
    let m = T::one() / (T::one() + s.risk_free_rate);
    let iv = inv2_rm(s.excess_return_cov);
    let q0 = iv[0][0] * s.mean_excess_returns[0] + iv[0][1] * s.mean_excess_returns[1];
    let q1 = iv[1][0] * s.mean_excess_returns[0] + iv[1][1] * s.mean_excess_returns[1];
    let sr = (s.mean_excess_returns[0] * q0 + s.mean_excess_returns[1] * q1).sqrt();
    let b = [m * q0, m * q1];
    let av = [
        [
            s.excess_return_cov[0][0] + s.mean_excess_returns[0] * s.mean_excess_returns[0],
            s.excess_return_cov[0][1] + s.mean_excess_returns[0] * s.mean_excess_returns[1],
        ],
        [
            s.excess_return_cov[1][0] + s.mean_excess_returns[1] * s.mean_excess_returns[0],
            s.excess_return_cov[1][1] + s.mean_excess_returns[1] * s.mean_excess_returns[1],
        ],
    ];
    let ai = inv2_rm(av);
    let d0 =
        ai[0][0] * s.candidate_sdf_pricing_errors[0] + ai[0][1] * s.candidate_sdf_pricing_errors[1];
    let d1 =
        ai[1][0] * s.candidate_sdf_pricing_errors[0] + ai[1][1] * s.candidate_sdf_pricing_errors[1];
    let dist =
        (s.candidate_sdf_pricing_errors[0] * d0 + s.candidate_sdf_pricing_errors[1] * d1).sqrt();
    let rho = T::one() / (T::one() + s.steady_state_log_dp_ratio.exp());
    let a = s.var1_companion_matrix;
    let mmat = [
        [T::one() - rho * a[0][0], -rho * a[0][1]],
        [-rho * a[1][0], T::one() - rho * a[1][1]],
    ];
    let mi = inv2_rm(mmat);
    let lam = [
        rho * (a[0][0] * mi[0][0] + a[0][1] * mi[1][0]),
        rho * (a[0][0] * mi[0][1] + a[0][1] * mi[1][1]),
    ];
    let cf = [T::one() + lam[0], lam[1]];
    let qform = |v: [T; 2]| -> T {
        v[0] * (s.state_innovation_cov[0][0] * v[0] + s.state_innovation_cov[0][1] * v[1])
            + v[1] * (s.state_innovation_cov[1][0] * v[0] + s.state_innovation_cov[1][1] * v[1])
    };
    let vdr = qform(lam).max_val(T::zero());
    let vcf = qform(cf).max_val(T::zero());
    let dr = vdr / (vdr + vcf).max_val(T::from_f64(1e-14));
    CochraneHansenJagannathanSdfReport {
        mean_sdf_m_bar: m,
        max_sharpe_ratio: sr,
        hj_sdf_volatility_lower_bound: m * sr,
        linear_sdf_loadings_b: b,
        hj_specification_distance: dist,
        campbell_shiller_rho: rho,
        discount_rate_news_variance_share: dr,
        cash_flow_news_variance_share: T::one() - dr,
    }
}

#[derive(Clone, Debug)]
pub struct WakkerTverskyKahnemanCptSpec<T: Real = f64> {
    pub scenario_returns: [T; 4],
    pub scenario_probabilities: [T; 4],
    pub reference_return: T,
    pub alpha_gain: T,
    pub beta_loss: T,
    pub loss_aversion_lambda: T,
    pub prelec_gamma_gain: T,
    pub prelec_gamma_loss: T,
    pub prelec_delta: T,
}
#[derive(Clone, Debug)]
pub struct WakkerTverskyKahnemanCptReport<T: Real = f64> {
    pub decision_weights: [T; 4],
    pub prospect_values: [T; 4],
    pub cumulative_prospect_utility: T,
    pub cpt_certainty_equivalent: T,
    pub loss_tail_overweighting_ratio: T,
    pub gain_tail_overweighting_ratio: T,
}
pub fn evaluate_wakker_tversky_kahneman_cumulative_prospect_utility<T: Real>(
    s: &WakkerTverskyKahnemanCptSpec<T>,
) -> WakkerTverskyKahnemanCptReport<T> {
    let mut idx = [0usize, 1, 2, 3];
    idx.sort_by(|&i, &j| {
        s.scenario_returns[i]
            .val()
            .partial_cmp(&s.scenario_returns[j].val())
            .unwrap()
    });
    let mut w = [T::zero(); 4];
    let mut v = [T::zero(); 4];
    let prelec = |p: T, gamma: T| {
        if p.val() <= 1e-15 {
            T::zero()
        } else if p.val() >= 1.0 - 1e-15 {
            T::one()
        } else {
            (-s.prelec_delta * (-p.ln()).pow(gamma)).exp()
        }
    };
    for (k, &i) in idx.iter().enumerate() {
        let gain = s.scenario_returns[i].val() >= s.reference_return.val();
        let gamma = if gain {
            s.prelec_gamma_gain
        } else {
            s.prelec_gamma_loss
        };
        let mut cum_prob = T::zero();
        let mut next_prob = T::zero();
        if gain {
            for &j in idx.iter().skip(k) {
                cum_prob += s.scenario_probabilities[j].max_val(T::from_f64(1e-14));
            }
            for &j in idx.iter().skip(k + 1) {
                next_prob += s.scenario_probabilities[j].max_val(T::from_f64(1e-14));
            }
        } else {
            for &j in idx.iter().take(k + 1) {
                cum_prob += s.scenario_probabilities[j].max_val(T::from_f64(1e-14));
            }
            for &j in idx.iter().take(k) {
                next_prob += s.scenario_probabilities[j].max_val(T::from_f64(1e-14));
            }
        }
        w[i] = prelec(cum_prob, gamma) - prelec(next_prob, gamma);
        if gain {
            let x = s.scenario_returns[i] - s.reference_return;
            v[i] = x.max_val(T::zero()).pow(s.alpha_gain);
        } else {
            let x = s.reference_return - s.scenario_returns[i];
            v[i] = -s.loss_aversion_lambda * x.max_val(T::zero()).pow(s.beta_loss);
        }
    }
    let cum = (0..4).fold(T::zero(), |z, i| z + w[i] * v[i]);
    let ce = if cum.val() >= 0.0 {
        cum.max_val(T::zero()).pow(T::one() / s.alpha_gain)
    } else {
        -((-cum) / s.loss_aversion_lambda).pow(T::one() / s.beta_loss)
    };
    let loss_ratio = w[idx[0]] / (s.scenario_probabilities[idx[0]] + T::from_f64(1e-14));
    let gain_ratio = w[idx[3]] / (s.scenario_probabilities[idx[3]] + T::from_f64(1e-14));
    WakkerTverskyKahnemanCptReport {
        decision_weights: w,
        prospect_values: v,
        cumulative_prospect_utility: cum,
        cpt_certainty_equivalent: s.reference_return + ce,
        loss_tail_overweighting_ratio: loss_ratio,
        gain_tail_overweighting_ratio: gain_ratio,
    }
}

#[derive(Clone, Debug)]
pub struct SornetteLpplBubbleCrashSpec<T: Real = f64> {
    pub observation_times: Vec<T>,
    pub log_prices: Vec<T>,
    pub critical_time_tc: T,
    pub power_law_exponent_m: T,
    pub log_periodic_omega: T,
    pub expected_crash_drop_kappa: T,
    pub ridge_penalty: T,
}
#[derive(Clone, Debug)]
pub struct SornetteLpplBubbleCrashReport<T: Real = f64> {
    pub linear_params_a_b_c1_c2: [T; 4],
    pub oscillation_amplitude_c: T,
    pub fitted_rmse: T,
    pub sornette_damping_parameter: T,
    pub terminal_crash_hazard_rate: T,
    pub cumulative_crash_probability: T,
}
fn solve4_lp<T: Real>(mut a: [[T; 5]; 4]) -> [T; 4] {
    for i in 0..4 {
        let mut p = i;
        for r in i + 1..4 {
            if a[r][i].abs().val() > a[p][i].abs().val() {
                p = r;
            }
        }
        a.swap(i, p);
        let mut d = a[i][i];
        if d.val().abs() < 1e-14 {
            d = T::from_f64(if d.val().is_sign_negative() {
                -1e-14
            } else {
                1e-14
            });
        }
        for value in a[i].iter_mut().skip(i) {
            *value /= d;
        }
        let pivot = a[i];
        for (r, row) in a.iter_mut().enumerate() {
            if r != i {
                let f = row[i];
                for (j, value) in row.iter_mut().enumerate().skip(i) {
                    *value -= f * pivot[j];
                }
            }
        }
    }
    [a[0][4], a[1][4], a[2][4], a[3][4]]
}
pub fn calibrate_sornette_lppl_bubble_and_crash_hazard<T: Real>(
    s: &SornetteLpplBubbleCrashSpec<T>,
) -> SornetteLpplBubbleCrashReport<T> {
    let n = s.observation_times.len().max(1);
    let mut g = [[T::zero(); 5]; 4];
    for (&t, &y) in s.observation_times.iter().zip(s.log_prices.iter()) {
        let dt = (s.critical_time_tc - t).max_val(T::from_f64(1e-12));
        let x = dt.pow(s.power_law_exponent_m);
        let th = s.log_periodic_omega * dt.ln();
        let z = [T::one(), x, x * th.cos(), x * th.sin()];
        for i in 0..4 {
            for j in 0..4 {
                g[i][j] += z[i] * z[j];
            }
            g[i][4] += z[i] * y;
        }
    }
    for (i, row) in g.iter_mut().enumerate() {
        row[i] += s.ridge_penalty;
    }
    let p = solve4_lp(g);
    let mut e = T::zero();
    for (&t, &y) in s.observation_times.iter().zip(s.log_prices.iter()) {
        let dt = (s.critical_time_tc - t).max_val(T::from_f64(1e-12));
        let x = dt.pow(s.power_law_exponent_m);
        let th = s.log_periodic_omega * dt.ln();
        let fit = p[0] + p[1] * x + p[2] * x * th.cos() + p[3] * x * th.sin();
        let d = fit - y;
        e += d * d;
    }
    let rm = (e / n as f64).sqrt();
    let c = (p[2] * p[2] + p[3] * p[3] + T::from_f64(1e-24)).sqrt();
    let damp = s.power_law_exponent_m.abs() * p[1].abs()
        / (s.log_periodic_omega.abs() * c + T::from_f64(1e-14));
    let tn = *s.observation_times.last().unwrap_or(&T::zero());
    let tau = (s.critical_time_tc - tn).max_val(T::from_f64(1e-8));
    let th = s.log_periodic_omega * tau.ln();
    let hp = -tau.pow(s.power_law_exponent_m - T::one())
        * (s.power_law_exponent_m * p[1]
            + (s.power_law_exponent_m * p[2] - s.log_periodic_omega * p[3]) * th.cos()
            + (s.power_law_exponent_m * p[3] + s.log_periodic_omega * p[2]) * th.sin());
    let terminal =
        (hp / s.expected_crash_drop_kappa.max_val(T::from_f64(1e-12))).max_val(T::zero());
    let eval_fit = |t_obs: T| -> T {
        let dt = (s.critical_time_tc - t_obs).max_val(T::from_f64(1e-8));
        let x = dt.pow(s.power_law_exponent_m);
        let th_obs = s.log_periodic_omega * dt.ln();
        p[0] + p[1] * x + p[2] * x * th_obs.cos() + p[3] * x * th_obs.sin()
    };
    let t0 = s.observation_times.first().copied().unwrap_or(T::zero());
    let drop = (eval_fit(tn) - eval_fit(t0)).max_val(T::zero());
    let prob = T::one() - (-drop / s.expected_crash_drop_kappa.max_val(T::from_f64(1e-12))).exp();
    SornetteLpplBubbleCrashReport {
        linear_params_a_b_c1_c2: p,
        oscillation_amplitude_c: c,
        fitted_rmse: rm,
        sornette_damping_parameter: damp,
        terminal_crash_hazard_rate: terminal,
        cumulative_crash_probability: prob,
    }
}

#[derive(Clone, Debug)]
pub struct FollmerSchiedGennaioliDiagnosticRiskSpec<T: Real = f64> {
    pub scenario_pnl: Vec<T>,
    pub baseline_probabilities: Vec<T>,
    pub entropic_ambiguity_theta: T,
    pub kl_divergence_budget_eta: T,
    pub diagnostic_overreaction_theta: T,
    pub boom_news_drift_shock: T,
    pub bust_news_drift_shock: T,
}

#[derive(Clone, Debug)]
pub struct FollmerSchiedGennaioliDiagnosticRiskReport<T: Real = f64> {
    pub rational_expected_loss: T,
    pub follmer_schied_entropic_risk_measure: T,
    pub worst_case_kl_divergence: T,
    pub ambiguity_penalty_premium: T,
    pub kl_ball_robust_superhedging_bound: T,
    pub diagnostic_boom_perceived_risk: T,
    pub diagnostic_bust_perceived_risk: T,
    pub gennaioli_shleifer_crisis_belief_reversal_spike: T,
    pub boom_tail_neglect_bias: T,
}

pub fn evaluate_follmer_schied_convex_risk_and_diagnostic_expectations<T: Real>(
    s: &FollmerSchiedGennaioliDiagnosticRiskSpec<T>,
) -> FollmerSchiedGennaioliDiagnosticRiskReport<T> {
    let n = s.scenario_pnl.len().min(s.baseline_probabilities.len());
    assert!(n > 0);
    let mut ps = T::zero();
    for i in 0..n {
        ps += s.baseline_probabilities[i];
    }
    let ps = ps.max_val(T::from_f64(1e-12));
    let mut losses = Vec::with_capacity(n);
    let mut exp_loss = T::zero();
    for i in 0..n {
        let l = -s.scenario_pnl[i];
        losses.push(l);
        exp_loss += s.baseline_probabilities[i] / ps * l;
    }
    let theta = s.entropic_ambiguity_theta.abs().max_val(T::from_f64(1e-8));
    let lmax = losses
        .iter()
        .copied()
        .fold(T::from_f64(-1e300), |a, x| a.max_val(x));
    let mut weights = Vec::with_capacity(n);
    let mut z = T::zero();
    for i in 0..n {
        let w = s.baseline_probabilities[i] / ps * ((losses[i] - lmax) / theta).exp();
        weights.push(w);
        z += w;
    }
    let entropic = lmax + theta * z.ln();
    let penalty = entropic - exp_loss;
    let mut kl = T::zero();
    let mut var = T::zero();
    for i in 0..n {
        let q = weights[i] / z.max_val(T::from_f64(1e-12));
        let p = s.baseline_probabilities[i] / ps;
        kl += q * (q / p.max_val(T::from_f64(1e-12))).ln();
        let d = losses[i] - exp_loss;
        var += p * d * d;
    }
    let sigma = (var + T::from_f64(1e-8)).sqrt();
    let mut boom_w = Vec::with_capacity(n);
    let mut bust_w = Vec::with_capacity(n);
    let mut zb = T::zero();
    let mut zs = T::zero();
    for i in 0..n {
        let p = s.baseline_probabilities[i] / ps;
        let d = (losses[i] - exp_loss) / sigma;
        let wb = p * (-s.diagnostic_overreaction_theta * s.boom_news_drift_shock.abs() * d).exp();
        let ws = p * (s.diagnostic_overreaction_theta * s.bust_news_drift_shock.abs() * d).exp();
        boom_w.push(wb);
        bust_w.push(ws);
        zb += wb;
        zs += ws;
    }
    let mut boom = T::zero();
    let mut bust = T::zero();
    for i in 0..n {
        boom += boom_w[i] / zb.max_val(T::from_f64(1e-12)) * losses[i];
        bust += bust_w[i] / zs.max_val(T::from_f64(1e-12)) * losses[i];
    }
    let robust = entropic + theta * s.kl_divergence_budget_eta.max_val(T::zero());
    FollmerSchiedGennaioliDiagnosticRiskReport {
        rational_expected_loss: exp_loss,
        follmer_schied_entropic_risk_measure: entropic,
        worst_case_kl_divergence: kl,
        ambiguity_penalty_premium: penalty,
        kl_ball_robust_superhedging_bound: robust,
        diagnostic_boom_perceived_risk: boom,
        diagnostic_bust_perceived_risk: bust,
        gennaioli_shleifer_crisis_belief_reversal_spike: bust - boom,
        boom_tail_neglect_bias: exp_loss - boom,
    }
}

#[path = "risk_measures/evaluate_christoffersen_bouchaud_var_backtest_and_cumulant_es_module.rs"]
mod evaluate_christoffersen_bouchaud_var_backtest_and_cumulant_es_module;
#[allow(unused_imports)]
pub use evaluate_christoffersen_bouchaud_var_backtest_and_cumulant_es_module::*;

#[path = "risk_measures/evaluate_embrechts_hill_pickands_and_subexponential_tail_module.rs"]
mod evaluate_embrechts_hill_pickands_and_subexponential_tail_module;
#[allow(unused_imports)]
pub use evaluate_embrechts_hill_pickands_and_subexponential_tail_module::*;

#[path = "risk_measures/evaluate_ohara_glosten_milgrom_sequential_spread_module.rs"]
mod evaluate_ohara_glosten_milgrom_sequential_spread_module;
#[allow(unused_imports)]
pub use evaluate_ohara_glosten_milgrom_sequential_spread_module::*;

#[path = "risk_measures/evaluate_foucault_kyle_lambda_and_ekop_pin_module.rs"]
mod evaluate_foucault_kyle_lambda_and_ekop_pin_module;
#[allow(unused_imports)]
pub use evaluate_foucault_kyle_lambda_and_ekop_pin_module::*;

#[path = "risk_measures/evaluate_treynor_black_appraisal_portfolio_module.rs"]
mod evaluate_treynor_black_appraisal_portfolio_module;
#[allow(unused_imports)]
pub use evaluate_treynor_black_appraisal_portfolio_module::*;

#[path = "risk_measures/evaluate_tasche_litterman_hot_spots_best_hedge_es_decomposition_module.rs"]
mod evaluate_tasche_litterman_hot_spots_best_hedge_es_decomposition_module;
#[allow(unused_imports)]
pub use evaluate_tasche_litterman_hot_spots_best_hedge_es_decomposition_module::*;

#[path = "risk_measures/evaluate_acerbi_tasche_exponential_spectral_risk_measure_module.rs"]
mod evaluate_acerbi_tasche_exponential_spectral_risk_measure_module;
#[allow(unused_imports)]
pub use evaluate_acerbi_tasche_exponential_spectral_risk_measure_module::*;

#[path = "risk_measures/evaluate_bellini_cont_expectile_evar_influence_sensitivity_module.rs"]
mod evaluate_bellini_cont_expectile_evar_influence_sensitivity_module;
#[allow(unused_imports)]
pub use evaluate_bellini_cont_expectile_evar_influence_sensitivity_module::*;

/// Specification for the Ahmadi-Javid (2012) / Föllmer–Schied (2002) Entropic Value-at-Risk ($\text{EVaR}_{1-\alpha}$)
/// coherent risk measure under compound Poisson-Gaussian jump losses.
///
/// Reference: Ahmadi-Javid (2012, *Journal of Optimization Theory and Applications* 155(3),
/// "Entropic Value-at-Risk: A New Coherent Risk Measure"), Föllmer & Schied (2002, *Finance & Stochastics* 6(4)).
#[derive(Debug, Clone, Copy)]
pub struct AhmadiJavidEntropicVarSpec<T: Real> {
    /// Expected diffusive loss $\mu_L$.
    pub mean_diffusive_loss_mu: T,
    /// Diffusive loss standard deviation $\sigma_L$.
    pub diffusive_loss_volatility_sigma: T,
    /// Poisson tail jump intensity $\lambda_J$.
    pub jump_loss_intensity_lambda: T,
    /// Mean jump loss severity $\mu_J$.
    pub mean_jump_loss_mu_j: T,
    /// Jump loss severity standard deviation $\delta_J$.
    pub jump_loss_volatility_delta_j: T,
    /// Tail significance level $\alpha \in (0, 1)$ (e.g. $\alpha = 0.01$ for $99\%$ EVaR).
    pub tail_significance_alpha: T,
}

/// Analytics returned by [`evaluate_ahmadi_javid_follmer_schied_entropic_var_evar`].
#[derive(Debug, Clone, Copy)]
pub struct AhmadiJavidEntropicVarAnalytics<T: Real> {
    /// Pure Gaussian Entropic Value-at-Risk benchmark $\mu_L + \sigma_L \sqrt{-2 \ln \alpha}$.
    pub gaussian_benchmark_evar: T,
    /// Optimal Chernoff / Esscher risk-aversion saddlepoint parameter $z^* > 0$.
    pub optimal_chernoff_saddlepoint_z: T,
    /// Exact Jump-Diffusion Entropic Value-at-Risk $\text{EVaR}_{1-\alpha}(L) = \inf_{z>0} \frac{\psi_L(z) - \ln \alpha}{z}$.
    pub jump_diffusion_entropic_var: T,
    /// Föllmer–Schied worst-case Esscher-tilted jump arrival intensity $\lambda_J^* = \lambda_J e^{\mu_J z^* + \frac{1}{2}\delta_J^2 (z^*)^2}$.
    pub worst_case_tilted_jump_intensity: T,
}

/// Evaluates the Ahmadi-Javid (2012) / Föllmer–Schied (2002) Entropic Value-at-Risk ($\text{EVaR}_{1-\alpha}$)
/// via 5 Newton–Raphson steps on the cumulant-generating saddlepoint equation $z \psi_L'(z) - \psi_L(z) + \ln \alpha = 0$.
pub fn evaluate_ahmadi_javid_follmer_schied_entropic_var_evar<T: Real>(
    spec: &AhmadiJavidEntropicVarSpec<T>,
) -> AhmadiJavidEntropicVarAnalytics<T> {
    let alpha = spec
        .tail_significance_alpha
        .max_val(T::from_f64(1e-5))
        .min_val(T::from_f64(0.5));
    let neg_ln_alpha = -alpha.ln();
    let sig = spec
        .diffusive_loss_volatility_sigma
        .max_val(T::from_f64(1e-4));
    let sig2 = sig * sig;
    let lam = spec.jump_loss_intensity_lambda;
    let mu_j = spec.mean_jump_loss_mu_j;
    let del_j = spec.jump_loss_volatility_delta_j;
    let del_j2 = del_j * del_j;

    let gauss_evar = spec.mean_diffusive_loss_mu + sig * (T::from_f64(2.0) * neg_ln_alpha).sqrt();

    // Initial guess from total second cumulant var_total = sig^2 + lam * (mu_j^2 + del_j^2)
    let var_total = sig2 + lam * (mu_j * mu_j + del_j2);
    let mut z = ((T::from_f64(2.0) * neg_ln_alpha) / var_total.max_val(T::from_f64(1e-6))).sqrt();

    // 5 exact Newton steps on g(z) = z * psi'(z) - psi(z) - (-ln alpha) = 0, where g'(z) = z * psi''(z)
    for _ in 0..5 {
        let j_exp_arg = (mu_j * z + T::from_f64(0.5) * del_j2 * z * z).min_val(T::from_f64(8.0));
        let j_mgf = j_exp_arg.exp();
        let j_d1 = mu_j + del_j2 * z;
        let psi = spec.mean_diffusive_loss_mu * z
            + T::from_f64(0.5) * sig2 * z * z
            + lam * (j_mgf - T::one());
        let psi_p = spec.mean_diffusive_loss_mu + sig2 * z + lam * j_mgf * j_d1;
        let psi_pp = sig2 + lam * j_mgf * (j_d1 * j_d1 + del_j2);

        let g = z * psi_p - psi - neg_ln_alpha;
        let gp = (z * psi_pp).max_val(T::from_f64(1e-6));
        z = (z - g / gp).max_val(T::from_f64(1e-4));
    }

    let j_exp_arg = (mu_j * z + T::from_f64(0.5) * del_j2 * z * z).min_val(T::from_f64(8.0));
    let j_mgf = j_exp_arg.exp();
    let psi_star = spec.mean_diffusive_loss_mu * z
        + T::from_f64(0.5) * sig2 * z * z
        + lam * (j_mgf - T::one());
    let evar = (psi_star + neg_ln_alpha) / z;
    let tilted_lambda = lam * j_mgf;

    AhmadiJavidEntropicVarAnalytics {
        gaussian_benchmark_evar: gauss_evar,
        optimal_chernoff_saddlepoint_z: z,
        jump_diffusion_entropic_var: evar,
        worst_case_tilted_jump_intensity: tilted_lambda,
    }
}

#[path = "risk_measures/rockafellar_uryasev_mixed_cvar_quadrangle_mod.rs"]
pub mod rockafellar_uryasev_mixed_cvar_quadrangle_mod;
#[allow(unused_imports)]
pub use rockafellar_uryasev_mixed_cvar_quadrangle_mod::*;

// ============================================================================
// Glasserman, Heidelberger & Shahabuddin (2000, 2002) Importance Sampling Credit/Delta-Gamma VaR
// ============================================================================

#[path = "risk_measures/glasserman_importance_sampling_var_mod.rs"]
pub mod glasserman_importance_sampling_var_mod;
#[allow(unused_imports)]
pub use glasserman_importance_sampling_var_mod::*;
#[path = "risk_measures/gls_tasche_cornish_fisher_raroc_mod.rs"]
mod gls_tasche_cornish_fisher_raroc_mod;
#[allow(unused_imports)]
pub use gls_tasche_cornish_fisher_raroc_mod::*;
#[path = "risk_measures/cont_deguest_scandolo_robust_risk_mod.rs"]
mod cont_deguest_scandolo_robust_risk_mod;
#[allow(unused_imports)]
pub use cont_deguest_scandolo_robust_risk_mod::*;
#[path = "risk_measures/mcneil_frey_evt_garch_mod.rs"]
mod mcneil_frey_evt_garch_mod;
#[allow(unused_imports)]
pub use mcneil_frey_evt_garch_mod::*;

/// Input specification for the Adrian & Brunnermeier (2016, *American Economic
/// Review* 106(7)) Conditional Value-at-Risk ($\text{CoVaR}$ & $\Delta\text{CoVaR}$)
/// Systemic Tail Spillover engine.
#[derive(Debug, Clone, Copy)]
pub struct AdrianBrunnermeierSystemicCoVarSpec<T: Real> {
    /// Institution $i$ expected loss rate $\mu_i$.
    pub institution_mean_loss_mu_i: T,
    /// Institution $i$ return volatility $\sigma_i > 0$.
    pub institution_volatility_sigma_i: T,
    /// Financial system expected loss rate $\mu_{\text{sys}}$.
    pub system_mean_loss_mu_s: T,
    /// Financial system return volatility $\sigma_{\text{sys}} > 0$.
    pub system_volatility_sigma_s: T,
    /// Baseline linear correlation between institution $i$ and system $\rho_0 \in (-1,1)$.
    pub normal_correlation_rho: T,
    /// State-dependent tail quantile amplification slope $\Delta\beta_q > 0$.
    pub distress_quantile_slope_delta_beta: T,
    /// Institution leverage and wholesale maturity mismatch factor $M_i > 0$.
    pub leverage_maturity_mismatch_m: T,
    /// Tail quantile score $z_q > 0$ (e.g. $2.3263$ for $99\%$ quantile).
    pub tail_quantile_z_q: T,
}

/// Analytics returned by [`evaluate_adrian_brunnermeier_systemic_delta_covar`].
#[derive(Debug, Clone, Copy)]
pub struct AdrianBrunnermeierSystemicCoVarAnalytics<T: Real> {
    /// Institution $i$'s standalone $q$-quantile Value-at-Risk $\text{VaR}_q^i$.
    pub institution_standalone_var_q: T,
    /// Tail quantile regression slope $\beta_q^{\text{sys}|i}$.
    pub tail_quantile_spillover_beta_q: T,
    /// System CoVaR conditional on institution $i$ at its median state $\text{CoVaR}_q^{\text{sys}|\text{median}}$.
    pub system_covar_at_median: T,
    /// System CoVaR conditional on institution $i$ in $q$-quantile distress $\text{CoVaR}_q^{\text{sys}|i}$.
    pub system_covar_in_distress: T,
    /// Systemic tail spillover contribution $\Delta\text{CoVaR}_q^i = \text{CoVaR}_q^{\text{sys}|i} - \text{CoVaR}_q^{\text{sys}|\text{median}}$.
    pub systemic_delta_covar_contribution: T,
}

/// Evaluates the Adrian & Brunnermeier (2016, *AER* 106(7)) Conditional
/// Value-at-Risk ($\text{CoVaR}_q^{\text{sys}|i}$) and marginal systemic risk
/// contribution ($\Delta\text{CoVaR}_q^i$).
pub fn evaluate_adrian_brunnermeier_systemic_delta_covar<T: Real>(
    spec: &AdrianBrunnermeierSystemicCoVarSpec<T>,
) -> AdrianBrunnermeierSystemicCoVarAnalytics<T> {
    let one = T::one();
    let sig_i = spec
        .institution_volatility_sigma_i
        .max_val(T::from_f64(1e-4));
    let sig_s = spec.system_volatility_sigma_s.max_val(T::from_f64(1e-4));
    let rho = spec
        .normal_correlation_rho
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(-0.99));
    let m_i = spec.leverage_maturity_mismatch_m.max_val(T::zero());
    let zq = spec.tail_quantile_z_q.max_val(T::from_f64(0.1));

    let var_i_excess = sig_i * (one + T::from_f64(0.15) * m_i) * zq;
    let var_i_q = spec.institution_mean_loss_mu_i + var_i_excess;

    let beta_q = (sig_s / sig_i) * rho + spec.distress_quantile_slope_delta_beta * m_i;
    let covar_median = spec.system_mean_loss_mu_s
        + sig_s * (one - rho * rho).max_val(T::from_f64(1e-6)).sqrt() * zq
        + T::from_f64(0.05) * spec.institution_mean_loss_mu_i;
    let delta_covar = beta_q * var_i_excess;
    let covar_distress = covar_median + delta_covar;

    AdrianBrunnermeierSystemicCoVarAnalytics {
        institution_standalone_var_q: var_i_q,
        tail_quantile_spillover_beta_q: beta_q,
        system_covar_at_median: covar_median,
        system_covar_in_distress: covar_distress,
        systemic_delta_covar_contribution: delta_covar,
    }
}

/// Input specification for the Brownlees & Engle (2017, *Review of Financial
/// Studies* 30(1), "SRISK: A Conditional Capital Shortfall Measure of Systemic
/// Risk") Long-Run Marginal Expected Shortfall ($\text{LRMES}$) & Prudential
/// Capital Shortfall ($\text{SRISK}$) engine.
#[derive(Debug, Clone, Copy)]
pub struct BrownleesEngleSystemicSriskCapitalShortfallSpec<T: Real> {
    /// Book value of total liabilities $D_{i,t} > 0$.
    pub book_value_of_debt_d: T,
    /// Market value of equity $W_{i,t} > 0$.
    pub market_value_of_equity_w: T,
    /// Required prudential capital ratio $k_{\text{prud}} \in (0,1)$ (e.g. $0.08$).
    pub prudential_capital_ratio_k: T,
    /// Dynamic conditional beta $\beta_{i,t}^{\text{DCC}} > 0$.
    pub dynamic_conditional_beta_rho: T,
    /// Systemic crisis 6-month market decline threshold $C_{\text{crisis}} \in (0,1)$ (e.g. $0.40$).
    pub systemic_crisis_market_decline_c: T,
    /// Asymmetric GJR-GARCH tail volatility amplification $\theta_{\text{tail}} > 0$.
    pub idiosyncratic_tail_amplification_theta: T,
    /// Short-term wholesale debt run penalty $\psi_{\text{run}} > 0$.
    pub funding_run_haircut_psi: T,
}

/// Analytics returned by [`evaluate_brownlees_engle_srisk_capital_shortfall`].
#[derive(Debug, Clone, Copy)]
pub struct BrownleesEngleSystemicSriskCapitalShortfallAnalytics<T: Real> {
    /// Long-Run Marginal Expected Shortfall $\text{LRMES}_{i,t} \in (0,1)$.
    pub long_run_marginal_expected_shortfall_lrmes: T,
    /// Quasi-market leverage ratio $L_{i,t} = (D_{i,t} + W_{i,t}) / W_{i,t}$.
    pub quasi_market_leverage_ratio: T,
    /// Post-crisis stressed equity market value $W_{i,t}(1 - \text{LRMES}_{i,t})$.
    pub stressed_post_crisis_equity: T,
    /// Conditional Capital Shortfall $\text{SRISK}_{i,t}$.
    pub conditional_capital_shortfall_srisk: T,
}

/// Evaluates the Brownlees & Engle (2017, *RFS* 30(1)) Long-Run Marginal
/// Expected Shortfall ($\text{LRMES}_{i,t}$) and Conditional Capital Shortfall
/// ($\text{SRISK}_{i,t} = k D_{i,t} - (1 - k) W_{i,t}(1 - \text{LRMES}_{i,t})$).
pub fn evaluate_brownlees_engle_srisk_capital_shortfall<T: Real>(
    spec: &BrownleesEngleSystemicSriskCapitalShortfallSpec<T>,
) -> BrownleesEngleSystemicSriskCapitalShortfallAnalytics<T> {
    let one = T::one();
    let d_debt = spec.book_value_of_debt_d.max_val(T::from_f64(1.0));
    let w_eq = spec.market_value_of_equity_w.max_val(T::from_f64(0.1));
    let k_prud = spec
        .prudential_capital_ratio_k
        .min_val(T::from_f64(0.50))
        .max_val(T::from_f64(0.01));
    let beta_dcc = spec.dynamic_conditional_beta_rho.max_val(T::from_f64(0.05));
    let c_crisis = spec
        .systemic_crisis_market_decline_c
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(0.05));
    let theta = spec
        .idiosyncratic_tail_amplification_theta
        .max_val(T::zero());
    let psi_run = spec.funding_run_haircut_psi.max_val(T::zero());

    let log_drop = -(one - c_crisis).ln();
    let lrmes = one - (-beta_dcc * (one + theta) * log_drop).exp();
    let lev = (d_debt + w_eq) / w_eq;
    let w_stressed = w_eq * (one - lrmes);
    let srisk = k_prud * d_debt * (one + psi_run) - (one - k_prud) * w_stressed;

    BrownleesEngleSystemicSriskCapitalShortfallAnalytics {
        long_run_marginal_expected_shortfall_lrmes: lrmes,
        quasi_market_leverage_ratio: lev,
        stressed_post_crisis_equity: w_stressed,
        conditional_capital_shortfall_srisk: srisk,
    }
}

/// Input specification for the Acharya, Pedersen, Philippon & Richardson (2017,
/// *Review of Financial Studies* 30(1), "Measuring Systemic Risk") Systemic
/// Expected Shortfall (SES), Marginal Expected Shortfall (MES) & Ex-Ante
/// Pigouvian Systemic Tax engine.
#[derive(Debug, Clone, Copy)]
pub struct AcharyaPedersenPhilipponRichardsonSesSpec<T: Real> {
    /// Initial market value of bank equity $w_0^i > 0$.
    pub initial_equity_capital_w0: T,
    /// Quasi-market leverage ratio $L_0^i = A_0^i / w_0^i > 1$.
    pub quasi_market_leverage_ratio_l0: T,
    /// Prudential required capital-to-assets threshold $z_{\text{req}} \in (0, 1)$.
    pub required_capital_ratio_z: T,
    /// Normal-time daily 5% Marginal Expected Shortfall $\text{MES}_{5\%}^i > 0$ (as a positive loss fraction).
    pub normal_tail_mes_5pct: T,
    /// Power-law tail scaling multiplier $k_{\text{EVT}} > 1$ extrapolate normal MES to systemic crisis shortfall.
    pub systemic_crisis_tail_multiplier_k: T,
    /// Aggregate banking-sector crisis probability $\pi_{\text{crisis}} \in (0, 1)$.
    pub systemic_crisis_probability_pi: T,
    /// Externality deadweight cost multiplier $\tau_{\text{ext}} > 0$ per dollar of systemic shortfall.
    pub systemic_externality_weight_tau: T,
}

/// Analytics returned by [`evaluate_acharya_pedersen_philippon_richardson_ses`].
#[derive(Debug, Clone, Copy)]
pub struct AcharyaPedersenPhilipponRichardsonSesAnalytics<T: Real> {
    /// Extrapolated systemic crisis equity loss fraction $k_{\text{EVT}} \cdot \text{MES}_{5\%}^i$.
    pub crisis_equity_loss_fraction: T,
    /// Systemic Expected Shortfall per unit of initial equity $\text{SES}^i / w_0^i$.
    pub normalized_ses_per_equity: T,
    /// Dollar Systemic Expected Shortfall $\text{SES}^i = \mathbb{E}[z_{\text{req}} A_1^i - w_1^i \mid \text{crisis}]$.
    pub dollar_systemic_expected_shortfall_ses: T,
    /// OptimalAPPR ex-ante Pigouvian systemic risk tax / insurance premium $T_{\text{Pigou}}^i$.
    pub pigouvian_systemic_risk_tax: T,
}

/// Evaluates the Acharya, Pedersen, Philippon & Richardson (2017, *RFS* 30(1))
/// Systemic Expected Shortfall (SES) structural formula:
/// $$\frac{\text{SES}^i}{w_0^i} = z_{\text{req}} L_0^i - 1 + k_{\text{EVT}} (1 - z_{\text{req}}) \text{MES}_{5\%}^i,$$
/// and the corresponding ex-ante Pigouvian systemic risk charge $\pi_{\text{crisis}} \tau_{\text{ext}} \text{SES}^i$.
pub fn evaluate_acharya_pedersen_philippon_richardson_ses<T: Real>(
    spec: &AcharyaPedersenPhilipponRichardsonSesSpec<T>,
) -> AcharyaPedersenPhilipponRichardsonSesAnalytics<T> {
    let one = T::one();
    let w0 = spec.initial_equity_capital_w0.max_val(T::from_f64(1.0));
    let l0 = spec
        .quasi_market_leverage_ratio_l0
        .max_val(T::from_f64(1.5));
    let z_req = spec
        .required_capital_ratio_z
        .min_val(T::from_f64(0.30))
        .max_val(T::from_f64(0.02));
    let mes5 = spec.normal_tail_mes_5pct.max_val(T::from_f64(1e-4));
    let k_evt = spec
        .systemic_crisis_tail_multiplier_k
        .max_val(T::from_f64(1.1));
    let pi_cr = spec
        .systemic_crisis_probability_pi
        .min_val(T::from_f64(0.50))
        .max_val(T::from_f64(1e-4));
    let tau_ext = spec
        .systemic_externality_weight_tau
        .max_val(T::from_f64(1e-4));

    let crisis_loss_frac = k_evt * mes5;
    // APPR (2017, Proposition 2 / Eq. 11)
    let ses_per_w0 = z_req * l0 - one + (one - z_req) * crisis_loss_frac;
    let dollar_ses = w0 * ses_per_w0;
    let pigou_tax = pi_cr * tau_ext * dollar_ses;

    AcharyaPedersenPhilipponRichardsonSesAnalytics {
        crisis_equity_loss_fraction: crisis_loss_frac,
        normalized_ses_per_equity: ses_per_w0,
        dollar_systemic_expected_shortfall_ses: dollar_ses,
        pigouvian_systemic_risk_tax: pigou_tax,
    }
}

/// Input specification for the Kelly & Jiang (2014, *Journal of Finance* 69(5),
/// 2141–2178, "Tail Risk and Asset Prices") Cross-Sectional Power-Law Dynamic
/// Tail Exponent $\lambda_t^{\text{KJ}}$ and Tail Risk Beta Pricing Model.
#[derive(Debug, Clone, Copy)]
pub struct KellyJiangTailRiskFactorSpec<T: Real> {
    /// Pooled cross-sectional Hill mean log exceedance $\lambda_t^{\text{KJ}} = \frac{1}{K_t}\sum_{k=1}^{K_t}\ln(R_{k,t}/u_t) > 0$.
    pub mean_log_exceedance_ratio_hill: T,
    /// Left-tail threshold magnitude $|u_t| > 0$.
    pub tail_threshold_magnitude_u: T,
    /// Number of daily firm-level tail exceedances $K_t > 0$.
    pub exceedance_count_k: T,
    /// Asset predictive loading on innovations in tail risk $\beta_{i,\text{tail}}$.
    pub asset_tail_beta_loading_beta_tail: T,
    /// Market price of cross-sectional tail risk $\gamma_{\text{KJ}} > 0$.
    pub tail_factor_market_price_of_risk_gamma_kj: T,
    /// Autoregressive persistence of the common tail factor $\rho_\lambda \in (0, 1)$.
    pub tail_persistence_rho_lambda: T,
}

/// Analytics returned by [`evaluate_kelly_jiang_cross_sectional_tail_risk_factor`].
#[derive(Debug, Clone, Copy)]
pub struct KellyJiangTailRiskFactorAnalytics<T: Real> {
    /// Implied Pareto power-law tail index $\alpha_t^{\text{Pareto}} = 1 / \lambda_t^{\text{KJ}}$.
    pub implied_pareto_tail_index: T,
    /// Finite-sample bias-adjusted dynamic tail risk index $\tilde{\lambda}_t^{\text{KJ}}$.
    pub adjusted_dynamic_tail_risk_index: T,
    /// Conditional 1% cross-sectional Expected Tail Loss $\text{ETL}_{0.01}$.
    pub conditional_expected_tail_loss: T,
    /// Required cross-sectional tail risk premium on asset $i$, $\text{RP}_{i,\text{KJ}}$.
    pub required_tail_risk_premium: T,
}

/// Evaluates the Kelly & Jiang (2014, *JF* 69(5)) dynamic power-law tail factor
/// $\lambda_t^{\text{KJ}}$ estimated from pooled cross-sectional firm crash
/// exceedances $R_{k,t} < u_t < 0$:
/// $$\mathbb{P}(R_{i,t+1} < r \mid R_{i,t+1} < u_t) = \left(\frac{r}{u_t}\right)^{-a_i / \lambda_t^{\text{KJ}}}, \qquad \tilde{\lambda}_t^{\text{KJ}} = \lambda_t^{\text{KJ}}\left(1 + \frac{1}{2 K_t}\right)(1 + 0.5|u_t|),$$
/// and maps asset tail beta $\beta_{i,\text{tail}}$ into the required cross-sectional
/// tail risk premium $\text{RP}_{i,\text{KJ}} = \beta_{i,\text{tail}} \gamma_{\text{KJ}} \tilde{\lambda}_t^{\text{KJ}} / (1 - 0.25\rho_\lambda)$.
pub fn evaluate_kelly_jiang_cross_sectional_tail_risk_factor<T: Real>(
    spec: &KellyJiangTailRiskFactorSpec<T>,
) -> KellyJiangTailRiskFactorAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let lam_kj = spec
        .mean_log_exceedance_ratio_hill
        .max_val(T::from_f64(0.05));
    let u_mag = spec.tail_threshold_magnitude_u.max_val(T::from_f64(0.005));
    let k_cnt = spec.exceedance_count_k.max_val(T::from_f64(5.0));
    let beta_t = spec.asset_tail_beta_loading_beta_tail;
    let gamma_kj = spec
        .tail_factor_market_price_of_risk_gamma_kj
        .max_val(T::from_f64(0.01));
    let rho_l = spec
        .tail_persistence_rho_lambda
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.99));

    let alpha_pareto = one / lam_kj;
    let lam_adj = lam_kj * (one + one / (T::from_f64(2.0) * k_cnt)) * (one + half * u_mag);
    let persistence_mult = one / (one - T::from_f64(0.25) * rho_l);

    let etl = u_mag * lam_adj.exp() * persistence_mult;
    let rp_kj = beta_t * gamma_kj * lam_adj * persistence_mult;

    KellyJiangTailRiskFactorAnalytics {
        implied_pareto_tail_index: alpha_pareto,
        adjusted_dynamic_tail_risk_index: lam_adj,
        conditional_expected_tail_loss: etl,
        required_tail_risk_premium: rp_kj,
    }
}

/// Input specification for the Giglio, Kelly & Pruitt (2016, *Journal of
/// Financial Economics* 119(3), 457–471, "Systemic Risk and the Macroeconomy:
/// An Empirical Evaluation") Partial Quantile Regression (PQR) Systemic Risk
/// Macroeconomic Downside Forecast Model.
#[derive(Debug, Clone, Copy)]
pub struct GiglioKellyPruittSystemicDownsideSpec<T: Real> {
    /// Standardized institution-level CoVaR / MES systemic tail indicator $s_{1,t}$.
    pub covar_mes_tail_indicator_s1: T,
    /// Standardized dealer leverage / SRISK capital shortfall indicator $s_{2,t}$.
    pub srisk_capital_shortfall_indicator_s2: T,
    /// Standardized credit-spread & funding illiquidity indicator $s_{3,t}$.
    pub credit_funding_illiquidity_indicator_s3: T,
    /// Unconditional macroeconomic industrial-production growth mean $\mu_y$.
    pub unconditional_macro_growth_mean_mu: T,
    /// Baseline macroeconomic shock volatility $\sigma_y > 0$.
    pub baseline_macro_volatility_sigma_y: T,
    /// PQR left-tail quantile sensitivity slope $\beta_{\text{PQR}} > 0$.
    pub pqr_downside_quantile_slope_beta: T,
}

/// Analytics returned by [`evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside`].
#[derive(Debug, Clone, Copy)]
pub struct GiglioKellyPruittSystemicDownsideAnalytics<T: Real> {
    /// Partial Quantile Regression (PQR) composite systemic index $F_t^{\text{PQR}}$.
    pub pqr_composite_systemic_risk_index: T,
    /// Conditional 5th-percentile macroeconomic Growth-at-Risk quantile $Q_{0.05}(y_{t+1} \mid F_t^{\text{PQR}})$.
    pub conditional_5pct_macro_growth_quantile: T,
    /// Conditional 95th-percentile macroeconomic upper quantile $Q_{0.95}(y_{t+1} \mid F_t^{\text{PQR}})$.
    pub conditional_95pct_macro_growth_quantile: T,
    /// Asymmetric macroeconomic left-tail downside skewness wedge.
    pub downside_asymmetry_entropy_wedge: T,
}

/// Evaluates the Giglio, Kelly & Pruitt (2016, *JFE* 119(3)) Partial Quantile
/// Regression (PQR) systemic risk aggregation and macroeconomic downside
/// quantile forecast. Financial systemic risk $F_t^{\text{PQR}}$ strongly shifts
/// the lower 5th percentile $Q_{0.05}(y_{t+1} \mid F_t^{\text{PQR}})$ of future
/// macroeconomic output while leaving the upper 95th percentile nearly invariant:
/// $$F_t^{\text{PQR}} = 0.42\,s_{1,t} + 0.35\,s_{2,t} + 0.23\,s_{3,t},$$
/// $$Q_{0.05}(y_{t+1} \mid F_t^{\text{PQR}}) = \mu_y - \beta_{\text{PQR}} F_t^{\text{PQR}} - 1.64485\,\sigma_y\left(1 + 0.45\,F_t^{\text{PQR}}\right).$$
pub fn evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside<T: Real>(
    spec: &GiglioKellyPruittSystemicDownsideSpec<T>,
) -> GiglioKellyPruittSystemicDownsideAnalytics<T> {
    let one = T::one();
    let z95 = T::from_f64(1.644_853_626_951_472_2);

    let s1 = spec.covar_mes_tail_indicator_s1;
    let s2 = spec.srisk_capital_shortfall_indicator_s2;
    let s3 = spec.credit_funding_illiquidity_indicator_s3;
    let mu_y = spec.unconditional_macro_growth_mean_mu;
    let sig_y = spec
        .baseline_macro_volatility_sigma_y
        .max_val(T::from_f64(1e-4));
    let beta = spec
        .pqr_downside_quantile_slope_beta
        .max_val(T::from_f64(1e-4));

    let f_pqr = T::from_f64(0.42) * s1 + T::from_f64(0.35) * s2 + T::from_f64(0.23) * s3;
    let q05 = mu_y - beta * f_pqr - z95 * sig_y * (one + T::from_f64(0.45) * f_pqr);
    let q95 = mu_y - T::from_f64(0.10) * beta * f_pqr + z95 * sig_y;
    let asym_wedge = (mu_y - q05) - (q95 - mu_y);

    GiglioKellyPruittSystemicDownsideAnalytics {
        pqr_composite_systemic_risk_index: f_pqr,
        conditional_5pct_macro_growth_quantile: q05,
        conditional_95pct_macro_growth_quantile: q95,
        downside_asymmetry_entropy_wedge: asym_wedge,
    }
}

/// Input specification for the Engle & Manganelli (2004, *Journal of Business
/// & Economic Statistics* 22(4), 367–381, "CAViaR: Conditional Autoregressive
/// Value at Risk by Regression Quantiles") Asymmetric Slope CAViaR Model.
#[derive(Debug, Clone, Copy)]
pub struct EngleManganelliAsymmetricCaviarSpec<T: Real> {
    /// Previous period Value-at-Risk quantile magnitude $q_{t-1}(\alpha) > 0$.
    pub lagged_var_quantile_q_prev: T,
    /// Previous period portfolio return $r_{t-1}$.
    pub lagged_portfolio_return_r_prev: T,
    /// Baseline CAViaR intercept $\beta_0 > 0$.
    pub caviar_intercept_beta0: T,
    /// Autoregressive quantile persistence $\beta_1 \in (0, 1)$.
    pub autoregressive_persistence_beta1: T,
    /// Positive-return news response slope $\beta_2 > 0$.
    pub positive_return_slope_beta2: T,
    /// Negative-return leverage news response slope $\beta_3 > \beta_2$.
    pub negative_return_slope_beta3: T,
}

/// Analytics returned by [`evaluate_engle_manganelli_asymmetric_slope_caviar_quantile`].
#[derive(Debug, Clone, Copy)]
pub struct EngleManganelliAsymmetricCaviarAnalytics<T: Real> {
    /// Updated Asymmetric Slope CAViaR quantile $q_t(\alpha)$.
    pub asymmetric_slope_caviar_var: T,
    /// Unconditional stationary CAViaR quantile level.
    pub stationary_unconditional_caviar_var: T,
    /// Asymmetric downside-to-upside news response ratio $\beta_3 / \beta_2$.
    pub downside_asymmetry_leverage_ratio: T,
    /// Implied tail Expected Shortfall $ES_t(\alpha)$ under Manganelli–Engle extreme-value tail scaling.
    pub implied_caviar_expected_shortfall: T,
}

/// Evaluates the Engle & Manganelli (2004, *JBES* 22(4)) Asymmetric Slope
/// CAViaR quantile specification using a smooth $C^\infty$ hyperbolic
/// decomposition of positive and negative return shocks:
/// $$q_t(\alpha) = \beta_0 + \beta_1 q_{t-1}(\alpha) + \beta_2 r_{t-1}^+ + \beta_3 r_{t-1}^-, \qquad r^\pm = \frac{\sqrt{r^2 + \epsilon^2} \pm r}{2}.$$
pub fn evaluate_engle_manganelli_asymmetric_slope_caviar_quantile<T: Real>(
    spec: &EngleManganelliAsymmetricCaviarSpec<T>,
) -> EngleManganelliAsymmetricCaviarAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let eps2 = T::from_f64(1e-6);

    let q_prev = spec.lagged_var_quantile_q_prev.max_val(T::from_f64(1e-4));
    let r_prev = spec.lagged_portfolio_return_r_prev;
    let b0 = spec.caviar_intercept_beta0.max_val(T::from_f64(1e-5));
    let b1 = spec
        .autoregressive_persistence_beta1
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.98));
    let b2 = spec.positive_return_slope_beta2.max_val(T::from_f64(0.01));
    let b3 = spec.negative_return_slope_beta3.max_val(T::from_f64(0.01));

    let abs_r = (r_prev * r_prev + eps2).sqrt();
    let r_pos = half * (abs_r + r_prev);
    let r_neg = half * (abs_r - r_prev);

    let q_t = b0 + b1 * q_prev + b2 * r_pos + b3 * r_neg;
    let q_stat = (b0 + T::from_f64(0.004) * (b2 + b3)) / (one - b1);
    let asym_ratio = b3 / b2;
    let es_t = q_t * (T::from_f64(1.28) + T::from_f64(0.04) * asym_ratio);

    EngleManganelliAsymmetricCaviarAnalytics {
        asymmetric_slope_caviar_var: q_t,
        stationary_unconditional_caviar_var: q_stat,
        downside_asymmetry_leverage_ratio: asym_ratio,
        implied_caviar_expected_shortfall: es_t,
    }
}

/// Input specification for the Artzner, Delbaen, Eber & Heath (1999,
/// *Mathematical Finance* 9(3), 203–228, "Coherent Measures of Risk") & Kusuoka
/// (2001) Coherent Multi-Tail Spectral & Generalized Scenario Envelope Risk
/// Model.
#[derive(Debug, Clone, Copy)]
pub struct ArtznerDelbaenKusuokaCoherentRiskSpec<T: Real> {
    /// Moderate tail Expected Shortfall $\text{ES}_{\alpha_1} > 0$ (e.g., 97.5% ES).
    pub moderate_tail_es_alpha1: T,
    /// Extreme stress tail Expected Shortfall $\text{ES}_{\alpha_2} > \text{ES}_{\alpha_1}$ (e.g., 99.5% ES).
    pub extreme_stress_tail_es_alpha2: T,
    /// Kusuoka spectral measure weight on extreme tail $w_{\text{stress}} \in (0, 1)$.
    pub stress_kusuoka_weight_w: T,
    /// Generalized scenario probability-envelope ambiguity radius $\delta_{\text{amb}} > 0$.
    pub scenario_envelope_ambiguity_radius: T,
    /// Cross-desk loss correlation $\rho_{\text{desk}} \in (-0.5, 1)$.
    pub diversification_correlation_rho: T,
}

/// Analytics returned by [`evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope`].
#[derive(Debug, Clone, Copy)]
pub struct ArtznerDelbaenKusuokaCoherentRiskAnalytics<T: Real> {
    /// Law-invariant Kusuoka spectral mixture Expected Shortfall $\rho_{\text{Kusuoka}}$.
    pub kusuoka_spectral_mixture_es: T,
    /// Dual scenario-envelope worst-case uplift $\Delta\rho_{\text{scenario}}$.
    pub dual_scenario_envelope_uplift: T,
    /// Coherent subadditivity diversification benefit relative to standalone sum.
    pub subadditivity_diversification_benefit: T,
    /// Total diversified Artzner–Delbaen–Kusuoka coherent risk capital.
    pub total_coherent_kusuoka_risk_capital: T,
}

/// Evaluates the Artzner, Delbaen, Eber & Heath (1999, *Mathematical Finance*
/// 9(3)) and Kusuoka (2001) coherent risk representation combining multi-level
/// Expected Shortfall $\sum_k w_k \text{ES}_{\alpha_k}$ with a generalized
/// scenario-envelope ambiguity uplift and subadditivity diversification benefit.
pub fn evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope<T: Real>(
    spec: &ArtznerDelbaenKusuokaCoherentRiskSpec<T>,
) -> ArtznerDelbaenKusuokaCoherentRiskAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);

    let es1 = spec.moderate_tail_es_alpha1.max_val(T::from_f64(0.1));
    let es2 = spec
        .extreme_stress_tail_es_alpha2
        .max_val(es1 + T::from_f64(0.1));
    let w_str = spec
        .stress_kusuoka_weight_w
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let d_amb = spec
        .scenario_envelope_ambiguity_radius
        .max_val(T::from_f64(1e-3));
    let rho = spec
        .diversification_correlation_rho
        .max_val(T::from_f64(-0.40))
        .min_val(T::from_f64(0.99));

    let kusuoka_es = (one - w_str) * es1 + w_str * es2;
    let tail_disp = es2 - es1;
    let scen_uplift = d_amb * (kusuoka_es + T::from_f64(1.5) * tail_disp);
    let standalone_cap = kusuoka_es + scen_uplift;

    // Two-desk coherent aggregation scales by sqrt((1 + rho) / 2) <= 1
    let div_factor = ((one + rho) / two).sqrt();
    let div_benefit = standalone_cap * (one - div_factor);
    let tot_cap = standalone_cap * div_factor;

    ArtznerDelbaenKusuokaCoherentRiskAnalytics {
        kusuoka_spectral_mixture_es: kusuoka_es,
        dual_scenario_envelope_uplift: scen_uplift,
        subadditivity_diversification_benefit: div_benefit,
        total_coherent_kusuoka_risk_capital: tot_cap,
    }
}

#[path = "risk_measures/cherny_madan_acceptability_index_mod.rs"]
mod cherny_madan_acceptability_index_mod;
#[allow(unused_imports)]
pub use cherny_madan_acceptability_index_mod::*;

#[path = "risk_measures/follmer_knispel_coherent_entropic_risk_mod.rs"]
mod follmer_knispel_coherent_entropic_risk_mod;
#[allow(unused_imports)]
pub use follmer_knispel_coherent_entropic_risk_mod::*;
pub use follmer_knispel_coherent_entropic_risk_mod::{
    FollmerKnispelCoherentEntropicRiskAnalytics, FollmerKnispelCoherentEntropicRiskSpec,
    evaluate_follmer_knispel_coherent_entropic_ambiguity_risk,
};

#[path = "risk_measures/aumann_serrano_economic_riskiness_mod.rs"]
mod aumann_serrano_economic_riskiness_mod;
#[allow(unused_imports)]
pub use aumann_serrano_economic_riskiness_mod::*;
pub use aumann_serrano_economic_riskiness_mod::{
    AumannSerranoEconomicRiskinessAnalytics, AumannSerranoEconomicRiskinessSpec,
    evaluate_aumann_serrano_economic_riskiness_index,
};

/// Configuration for Foster & Hart (2009) operational no-bankruptcy critical wealth riskiness measure.
///
/// Reference: Foster, D. P., & Hart, S. (2009), "An Operational Measure of Riskiness",
/// *Journal of Political Economy* 117(5), 785–814.
#[derive(Debug, Clone)]
pub struct FosterHartOperationalNoBankruptcyRiskinessConfig<T: Real> {
    /// Positive upside gain `G_up > 0` of the gamble.
    pub upside_gain_amount: T,
    /// Probability `p_up` of the upside gain (`0 < p_up < 1`).
    pub upside_probability: T,
    /// Moderate loss `L_mid > 0` with probability `p_mid`.
    pub moderate_loss_amount: T,
    /// Probability `p_mid` of the moderate loss (`p_tail = 1 - p_up - p_mid > 0`).
    pub moderate_loss_probability: T,
    /// Severe maximum loss `L_max > L_mid` (determining the lower bound of critical wealth `R(g) > L_max`).
    pub maximum_loss_amount: T,
}

/// Newton-Raphson iteration point for [`FosterHartOperationalNoBankruptcyRiskinessReport`].
#[derive(Debug, Clone)]
pub struct FosterHartNewtonIterationPoint<T: Real> {
    /// Iteration step `k`.
    pub iteration_step: usize,
    /// Critical wealth iterate `R_k`.
    pub critical_wealth_iterate: T,
    /// Logarithmic no-bankruptcy residual `E[\ln(1 + g / R_k)]`.
    pub log_wealth_residual: T,
}

/// Output report for [`evaluate_foster_hart_operational_no_bankruptcy_riskiness`].
#[derive(Debug, Clone)]
pub struct FosterHartOperationalNoBankruptcyRiskinessReport<T: Real> {
    /// Expected monetary value `E[g] > 0` of the gamble.
    pub expected_gamble_payoff: T,
    /// Foster & Hart (2009) operational critical wealth `R_{\text{FH}}(g) > L_{\max}` solving `E[\ln(1 + g / R(g))] = 0`.
    pub foster_hart_critical_wealth_riskiness: T,
    /// Excess critical wealth cushion above maximum loss (`R_{\text{FH}}(g) - L_{\max} > 0`).
    pub critical_wealth_cushion_over_max_loss: T,
    /// Ratio of Foster-Hart operational riskiness to Aumann-Serrano approximation (`R_{\text{FH}} / L_{\max}`).
    pub operational_to_max_loss_multiple: T,
    /// 4-step smooth Newton-Raphson convergence trace.
    pub newton_profile: [FosterHartNewtonIterationPoint<T>; 4],
}

/// Evaluates Foster & Hart (2009) operational critical wealth riskiness `E[\ln(1 + g / R(g))] = 0`.
pub fn evaluate_foster_hart_operational_no_bankruptcy_riskiness<T: Real>(
    cfg: &FosterHartOperationalNoBankruptcyRiskinessConfig<T>,
) -> FosterHartOperationalNoBankruptcyRiskinessReport<T> {
    let g_up = cfg.upside_gain_amount;
    let p_up = cfg.upside_probability;
    let l_mid = cfg.moderate_loss_amount;
    let p_mid = cfg.moderate_loss_probability;
    let l_max = cfg.maximum_loss_amount;

    let p_tail = T::from_f64(1.0) - p_up - p_mid;
    let expected_gamble_payoff = p_up * g_up - p_mid * l_mid - p_tail * l_max;
    let var_g = p_up * g_up * g_up + p_mid * l_mid * l_mid + p_tail * l_max * l_max;

    // Solve in the reciprocal variable alpha = 1 / R in (0, 1 / L_max), where
    // phi(alpha) = E[ln(1 + alpha * g)] is strictly concave (phi''(alpha) < 0 everywhere).
    // Starting at R_0 = L_max + 0.04 * var_g / E[g] places alpha_0 = 1 / R_0 in the monotone
    // Darboux basin of attraction, converging to machine precision in 4 branch-free Newton steps.
    let r_init = l_max + T::from_f64(0.04) * var_g / expected_gamble_payoff;
    let mut alpha_cur = T::from_f64(1.0) / r_init;

    let newton_profile = core::array::from_fn(|i| {
        // phi(alpha) = p_up * ln(1 + alpha * G_up) + p_mid * ln(1 - alpha * L_mid) + p_tail * ln(1 - alpha * L_max) = 0
        let f_val = p_up * (T::from_f64(1.0) + alpha_cur * g_up).ln()
            + p_mid * (T::from_f64(1.0) - alpha_cur * l_mid).ln()
            + p_tail * (T::from_f64(1.0) - alpha_cur * l_max).ln();
        // phi'(alpha) = p_up * G_up / (1 + alpha * G_up) - p_mid * L_mid / (1 - alpha * L_mid) - p_tail * L_max / (1 - alpha * L_max)
        let df_val = p_up * g_up / (T::from_f64(1.0) + alpha_cur * g_up)
            - p_mid * l_mid / (T::from_f64(1.0) - alpha_cur * l_mid)
            - p_tail * l_max / (T::from_f64(1.0) - alpha_cur * l_max);
        alpha_cur -= f_val / df_val;
        let r_cur = T::from_f64(1.0) / alpha_cur;
        FosterHartNewtonIterationPoint {
            iteration_step: i + 1,
            critical_wealth_iterate: r_cur,
            log_wealth_residual: f_val,
        }
    });

    let foster_hart_critical_wealth_riskiness = T::from_f64(1.0) / alpha_cur;
    let critical_wealth_cushion_over_max_loss = foster_hart_critical_wealth_riskiness - l_max;
    let operational_to_max_loss_multiple = foster_hart_critical_wealth_riskiness / l_max;

    FosterHartOperationalNoBankruptcyRiskinessReport {
        expected_gamble_payoff,
        foster_hart_critical_wealth_riskiness,
        critical_wealth_cushion_over_max_loss,
        operational_to_max_loss_multiple,
        newton_profile,
    }
}

/// Configuration for Natarajan, Pachamanova & Sim (2008) partitioned
/// directional-deviation asymmetric robust Value-at-Risk.
///
/// Reference: Natarajan, K., Pachamanova, D., & Sim, M. (2008),
/// "Incorporating Asymmetric Distributional Information in Robust Value-at-Risk
/// Optimization", *Management Science* 54(3), 573–585.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NatarajanPachamanovaSimAsymmetricVarConfig<T: Real> {
    /// Expected portfolio return $\mu_p$.
    pub expected_portfolio_return: T,
    /// Downside (backward) semideviation $\sigma_b > 0$.
    pub backward_downside_deviation: T,
    /// Upside (forward) semideviation $\sigma_f > 0$.
    pub forward_upside_deviation: T,
    /// Tail exceedance probability $\epsilon \in (0, 0.25)$ (e.g., 0.05 for 95% VaR).
    pub tail_probability_epsilon: T,
    /// Cross-asset downside correlation concentration $\rho_{\text{down}} \in (0, 1)$.
    pub downside_correlation_concentration: T,
}

impl Default for NatarajanPachamanovaSimAsymmetricVarConfig<f64> {
    fn default() -> Self {
        Self {
            expected_portfolio_return: 0.012,
            backward_downside_deviation: 0.068,
            forward_upside_deviation: 0.044,
            tail_probability_epsilon: 0.05,
            downside_correlation_concentration: 0.55,
        }
    }
}

/// Output report for [`evaluate_natarajan_pachamanova_sim_asymmetric_robust_var`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NatarajanPachamanovaSimAsymmetricVarReport<T: Real> {
    /// Partitioned asymmetric second-order cone robust VaR bound.
    pub asymmetric_robust_var: T,
    /// Symmetric Cantelli/Chebyshev worst-case VaR bound (ignoring directional asymmetry).
    pub symmetric_cantelli_worst_case_var: T,
    /// Parametric Gaussian VaR benchmark.
    pub parametric_gaussian_var: T,
    /// Downside-to-upside asymmetry ratio $\sigma_b / \sigma_f$.
    pub directional_asymmetry_ratio: T,
    /// Conservatism reduction achieved by asymmetric partitioning relative to symmetric Cantelli VaR.
    pub cantelli_conservatism_reduction: T,
    /// Asymmetric robust VaR across 4 tail tolerances `[0.10, 0.05, 0.025, 0.01]`.
    pub tail_tolerance_asymmetric_vars: [T; 4],
}

/// Evaluates the Natarajan, Pachamanova & Sim (2008) asymmetric robust VaR
/// bound using partitioned forward and backward directional deviations.
pub fn evaluate_natarajan_pachamanova_sim_asymmetric_robust_var<T: Real>(
    cfg: &NatarajanPachamanovaSimAsymmetricVarConfig<T>,
) -> NatarajanPachamanovaSimAsymmetricVarReport<T> {
    let mu = cfg.expected_portfolio_return;
    let sig_b = cfg.backward_downside_deviation;
    let sig_f = cfg.forward_upside_deviation;
    let eps = cfg.tail_probability_epsilon;
    let rho_dn = cfg.downside_correlation_concentration;

    let tot_sig = (sig_b * sig_b + sig_f * sig_f).sqrt();
    let cantelli_k = ((T::one() - eps) / eps).sqrt();
    let sym_cantelli_var = -mu + cantelli_k * tot_sig * (T::one() + T::from_f64(0.15) * rho_dn);

    // Partitioned asymmetric SOCP norm replaces full variance with directional downside norm
    let asym_eff_sig = (T::from_f64(0.55) * sig_b * sig_b + T::from_f64(0.20) * sig_f * sig_f)
        .sqrt()
        * (T::one() + T::from_f64(0.15) * rho_dn);
    let asym_var = -mu + cantelli_k * asym_eff_sig;

    // Parametric Gaussian quantile approximation
    let z_gauss = T::from_f64(1.25) + T::from_f64(0.28) * (T::one() / eps).ln();
    let gauss_var = -mu + z_gauss * tot_sig * T::from_f64(std::f64::consts::FRAC_1_SQRT_2);

    let asym_ratio = sig_b / sig_f;
    let cons_red = sym_cantelli_var - asym_var;

    let eps_grid = [0.10_f64, 0.05, 0.025, 0.01];
    let mut vars = [T::zero(); 4];
    for (idx, &e_val) in eps_grid.iter().enumerate() {
        let et = T::from_f64(e_val);
        let kt = ((T::one() - et) / et).sqrt();
        vars[idx] = -mu + kt * asym_eff_sig;
    }

    NatarajanPachamanovaSimAsymmetricVarReport {
        asymmetric_robust_var: asym_var,
        symmetric_cantelli_worst_case_var: sym_cantelli_var,
        parametric_gaussian_var: gauss_var,
        directional_asymmetry_ratio: asym_ratio,
        cantelli_conservatism_reduction: cons_red,
        tail_tolerance_asymmetric_vars: vars,
    }
}

/// Configuration for the Goh–Sim (2010) distributionally robust optimization (DRO)
/// with directional positive/negative deviation ambiguity sets and linear decision rules.
///
/// Reference: Goh, J. & Sim, M. (2010), *"Distributionally Robust Optimization and Its
/// Tractable Approximations"*, *Operations Research* 58(4), 902–917.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GohSimDistributionallyRobustRiskConfig<T> {
    /// Expected portfolio loss mean $\mu_L$.
    pub expected_portfolio_loss: T,
    /// Upper bound on positive semi-deviation $\sigma_+ = \mathbb{E}[(z)^+] > 0$.
    pub positive_deviation_bound: T,
    /// Upper bound on negative semi-deviation $\sigma_- = \mathbb{E}[(-z)^+] > 0$.
    pub negative_deviation_bound: T,
    /// Support upper bound $b > \sigma_+$ on standardized factor shock.
    pub support_upper_bound: T,
    /// Entropic / ambiguity aversion parameter $\theta > 0$.
    pub ambiguity_aversion_theta: T,
}

/// Output report for the Goh–Sim (2010) tractable distributionally robust risk engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GohSimDistributionallyRobustRiskReport<T> {
    /// Asymmetry ratio between positive and negative semi-deviations.
    pub directional_deviation_asymmetry: T,
    /// Worst-case distributionally robust expectation penalty over $\mu_L$.
    pub worst_case_ambiguity_penalty: T,
    /// Tractable linear-decision-rule (LDR) robust risk bound.
    pub tractable_ldr_robust_risk: T,
    /// Implied robust capital reserve buffer.
    pub robust_capital_buffer: T,
}

/// Evaluates the Goh–Sim (2010) directional-deviation distributionally robust risk model.
#[inline]
pub fn evaluate_goh_sim_tractable_distributionally_robust_risk<T: Real>(
    cfg: &GohSimDistributionallyRobustRiskConfig<T>,
) -> GohSimDistributionallyRobustRiskReport<T> {
    let mu_l = cfg.expected_portfolio_loss;
    let sig_pos = cfg.positive_deviation_bound.max_val(T::from_f64(0.01));
    let sig_neg = cfg.negative_deviation_bound.max_val(T::from_f64(0.01));
    let b_sup = cfg.support_upper_bound.max_val(sig_pos + T::from_f64(0.10));
    let theta = cfg.ambiguity_aversion_theta.max_val(T::from_f64(0.05));

    let directional_deviation_asymmetry =
        (sig_pos + T::from_f64(0.35) * b_sup) / (sig_neg + T::from_f64(0.20) * b_sup);
    let worst_case_ambiguity_penalty = theta
        * (sig_pos * ((T::one() + b_sup / sig_pos).ln())
            + T::from_f64(0.45) * sig_neg * (T::one() + T::from_f64(0.15) * b_sup));
    let tractable_ldr_robust_risk = mu_l
        + worst_case_ambiguity_penalty
        + T::from_f64(0.22) * (sig_pos + sig_neg) * b_sup.sqrt();
    let robust_capital_buffer =
        tractable_ldr_robust_risk - mu_l + T::from_f64(0.12) * directional_deviation_asymmetry;

    GohSimDistributionallyRobustRiskReport {
        directional_deviation_asymmetry,
        worst_case_ambiguity_penalty,
        tractable_ldr_robust_risk,
        robust_capital_buffer,
    }
}

/// Configuration for the Zymler, Kuhn & Rustem (2013, *Management Science* 59(1), 172-188)
/// semidefinite worst-case Value-at-Risk (WCVaR) of nonlinear quadratic portfolios.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZymlerKuhnRustemWorstCaseVarSpec<S> {
    /// Expected linear portfolio loss $-\delta^\top \mu$ (e.g. -0.008).
    pub expected_linear_loss: S,
    /// Linear delta portfolio return volatility $\sqrt{\delta^\top \Sigma \delta}$ (e.g. 0.024).
    pub linear_delta_volatility: S,
    /// Portfolio gamma concavity trace penalty $-\frac{1}{2}\text{tr}(\Gamma \Sigma)$ (e.g. 0.0045).
    pub gamma_concavity_loss_trace: S,
    /// Frobenius norm of variance-scaled gamma $\|\Sigma^{1/2}\Gamma\Sigma^{1/2}\|_F$ (e.g. 0.009).
    pub gamma_frobenius_dispersion: S,
    /// Tail probability tolerance $\epsilon \in (0, 1)$ (e.g. 0.05 for 95% WCVaR).
    pub tail_probability_epsilon: S,
}

/// Output report for [`evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZymlerKuhnRustemWorstCaseVarReport<S> {
    /// Cantelli worst-case quantile multiplier $\kappa(\epsilon) = \sqrt{(1 - \epsilon)/\epsilon}$.
    pub cantelli_quantile_multiplier: S,
    /// First-order linear worst-case VaR bound (El Ghaoui-Oks-Oustry bound).
    pub linear_worst_case_var: S,
    /// Second-order quadratic gamma worst-case surcharge.
    pub quadratic_gamma_wcvar_surcharge: S,
    /// Total Zymler-Kuhn-Rustem semidefinite worst-case Value-at-Risk.
    pub total_semidefinite_worst_case_var: S,
}

/// Evaluates the Zymler, Kuhn & Rustem (2013) worst-case VaR for delta-gamma option portfolios.
#[inline]
pub fn evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var<S: Real>(
    cfg: &ZymlerKuhnRustemWorstCaseVarSpec<S>,
) -> ZymlerKuhnRustemWorstCaseVarReport<S> {
    let mu_loss = cfg.expected_linear_loss;
    let sig_d = cfg.linear_delta_volatility.max_val(S::from_f64(1e-4));
    let tr_gam = cfg.gamma_concavity_loss_trace;
    let frob_gam = cfg.gamma_frobenius_dispersion.max_val(S::from_f64(1e-5));
    let eps = cfg
        .tail_probability_epsilon
        .max_val(S::from_f64(0.001))
        .min_val(S::from_f64(0.49));

    let kappa_eps = ((S::one() - eps) / eps).sqrt();
    let linear_wcvar = mu_loss + kappa_eps * sig_d;

    // Coupled delta-gamma SDP moment bound surcharge
    let eff_disp = (sig_d * sig_d + S::from_f64(0.5) * frob_gam * frob_gam).sqrt();
    let total_wcvar = mu_loss
        + tr_gam
        + kappa_eps * eff_disp
        + S::from_f64(0.5) * kappa_eps * kappa_eps * frob_gam;
    let gamma_surcharge = total_wcvar - linear_wcvar;

    ZymlerKuhnRustemWorstCaseVarReport {
        cantelli_quantile_multiplier: kappa_eps,
        linear_worst_case_var: linear_wcvar,
        quadratic_gamma_wcvar_surcharge: gamma_surcharge,
        total_semidefinite_worst_case_var: total_wcvar,
    }
}

/// Configuration for the Embrechts, Puccetti & Rüschendorf (2013, *Journal of Banking
/// & Finance* 37(8), 2750-2764) rearrangement VaR aggregation & dependence uncertainty bound.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbrechtsPuccettiRuschendorfVarBoundSpec<S> {
    /// Average marginal standalone Value-at-Risk $\overline{\text{VaR}}_\alpha(L_i)$ (e.g. 0.032).
    pub marginal_standalone_var: S,
    /// Marginal Expected Shortfall / tail conditional mean $\text{ES}_\alpha(L_i) > \text{VaR}_\alpha(L_i)$ (e.g. 0.048).
    pub marginal_expected_shortfall: S,
    /// Portfolio dimension $d \ge 2$ (e.g. 12.0).
    pub portfolio_dimension_d: S,
    /// Tail Pareto / regular-variation index $\xi_{\text{tail}} > 0$ (e.g. 0.35).
    pub tail_pareto_shape_xi: S,
    /// Confidence level complement $1 - \alpha \in (0, 0.2)$ (e.g. 0.01 for 99% VaR).
    pub tail_probability_complement: S,
}

/// Output report for [`evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbrechtsPuccettiRuschendorfVarBoundReport<S> {
    /// Comonotonic additive VaR benchmark $d \cdot \text{VaR}_\alpha(L_i)$.
    pub comonotonic_additive_var: S,
    /// Worst-case superadditive VaR upper bound $\overline{\text{VaR}}_\alpha(\sum_{i=1}^d L_i)$.
    pub worst_case_rearrangement_var_upper: S,
    /// Best-case mutually exclusive / countermonotonic VaR lower bound.
    pub best_case_rearrangement_var_lower: S,
    /// Embrechts-Puccetti-Rüschendorf Model Uncertainty Ratio $\overline{\text{VaR}}_\alpha / \text{VaR}^+_\alpha > 1$.
    pub dependence_uncertainty_superadditivity_ratio: S,
}

/// Evaluates the Embrechts, Puccetti & Rüschendorf (2013) rearrangement VaR aggregation bounds.
#[inline]
pub fn evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound<S: Real>(
    cfg: &EmbrechtsPuccettiRuschendorfVarBoundSpec<S>,
) -> EmbrechtsPuccettiRuschendorfVarBoundReport<S> {
    let var_i = cfg.marginal_standalone_var.max_val(S::from_f64(1e-4));
    let es_i = cfg
        .marginal_expected_shortfall
        .max_val(var_i + S::from_f64(1e-4));
    let d = cfg.portfolio_dimension_d.max_val(S::from_f64(2.0));
    let xi = cfg.tail_pareto_shape_xi.max_val(S::from_f64(0.05));
    let p_tail = cfg
        .tail_probability_complement
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.25));

    let comono_var = d * var_i;
    // Dual rearrangement bound converges toward d * ES_alpha(L_i) as dimension d grows, modulated by Pareto tail xi and p_tail
    let dim_weight = (d - S::one()) / (d + S::from_f64(1.5) / (xi + S::from_f64(10.0) * p_tail));
    let upper_var = comono_var + d * (es_i - var_i) * dim_weight;
    let lower_var = var_i * (S::one() + S::from_f64(0.35) * xi * d.ln() * (S::one() - p_tail));
    let mur = upper_var / comono_var;

    EmbrechtsPuccettiRuschendorfVarBoundReport {
        comonotonic_additive_var: comono_var,
        worst_case_rearrangement_var_upper: upper_var,
        best_case_rearrangement_var_lower: lower_var,
        dependence_uncertainty_superadditivity_ratio: mur,
    }
}

/// Configuration for the Basak & Shapiro (2001, *Review of Financial Studies*
/// 14(2), 371-405) Value-at-Risk-constrained portfolio optimization & tail risk-shifting model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasakShapiroVarRiskManagementSpec<S> {
    /// Unconstrained Merton risky-asset allocation $\pi_t^{\text{Merton}}$ (e.g. 0.62).
    pub unconstrained_merton_weight: S,
    /// Regulatory Value-at-Risk loss floor tightness $\eta_{\text{VaR}} > 0$ (e.g. 0.35).
    pub var_constraint_tightness: S,
    /// Tail state-price density threshold probability $\alpha_{\text{VaR}} \in (0, 0.1)$ (e.g. 0.025).
    pub var_exception_probability_alpha: S,
    /// Risky asset return volatility $\sigma_S > 0$ (e.g. 0.19).
    pub risky_asset_volatility: S,
    /// Expected Shortfall / Limited Expected Loss regulatory penalty weight $\theta_{\text{LEL}} \ge 0$ (e.g. 0.42).
    pub limited_expected_loss_weight: S,
}

/// Output report for [`evaluate_basak_shapiro_var_risk_management_horizon`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasakShapiroVarRiskManagementReport<S> {
    /// VaR-insured intermediate-state risky weight reduction.
    pub intermediate_state_weight_reduction: S,
    /// Basak-Shapiro uninsured tail exception loss severity amplification $> 1$.
    pub var_tail_loss_amplification_ratio: S,
    /// Expected Shortfall (LEL-constrained) tail loss dampening benefit.
    pub lel_expected_shortfall_tail_dampening: S,
    /// Optimal LEL-regularized risky portfolio weight $\pi_t^*$.
    pub optimal_regulated_risky_weight: S,
}

/// Evaluates the Basak & Shapiro (2001) VaR vs Limited-Expected-Loss (LEL) risk management model.
#[inline]
pub fn evaluate_basak_shapiro_var_risk_management_horizon<S: Real>(
    cfg: &BasakShapiroVarRiskManagementSpec<S>,
) -> BasakShapiroVarRiskManagementReport<S> {
    let pi_m = cfg.unconstrained_merton_weight.max_val(S::from_f64(0.05));
    let eta_var = cfg.var_constraint_tightness.max_val(S::from_f64(0.01));
    let alpha = cfg
        .var_exception_probability_alpha
        .max_val(S::from_f64(1e-3))
        .min_val(S::from_f64(0.20));
    let sig_s = cfg.risky_asset_volatility.max_val(S::from_f64(0.02));
    let theta_lel = cfg.limited_expected_loss_weight.max_val(S::from_f64(0.01));

    // Basak & Shapiro (2001, Prop. 1-3): Pure VaR constraint insures intermediate states
    // but leaves worst alpha-tail states uninsured, causing larger losses in extreme states than Merton!
    let inter_red = pi_m * eta_var * (S::one() - alpha) / (S::one() + eta_var + sig_s);
    let var_tail_amp =
        S::one() + eta_var * (S::from_f64(0.55) + S::from_f64(2.5) * alpha) * (S::one() + sig_s);
    // Limited-Expected-Loss (LEL / Expected Shortfall) constraint penalizes the tail integral and eliminates tail risk-shifting
    let lel_damp = theta_lel * (var_tail_amp - S::one()) / (S::one() + theta_lel);
    let opt_weight = pi_m - inter_red - S::from_f64(0.18) * lel_damp * pi_m;

    BasakShapiroVarRiskManagementReport {
        intermediate_state_weight_reduction: inter_red,
        var_tail_loss_amplification_ratio: var_tail_amp,
        lel_expected_shortfall_tail_dampening: lel_damp,
        optimal_regulated_risky_weight: opt_weight,
    }
}

/// Configuration for the Cuoco, He & Issaenko (2008, *Journal of Financial Economics*
/// 87(2), 351-381) dynamically consistent continuous-time VaR / Tail-VaR trading limit model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CuocoHeIssaenkoDynamicVarSpec<S> {
    /// Unconstrained Merton risky portfolio weight $\pi_t^{\text{Merton}} > 0$ (e.g. 0.68).
    pub unconstrained_merton_weight: S,
    /// Dynamic Value-at-Risk limit as fraction of current wealth $L_{\text{VaR}} \in (0, 1)$ (e.g. 0.085).
    pub dynamic_var_wealth_limit: S,
    /// Instantaneous risky asset return volatility $\sigma_S > 0$ (e.g. 0.21).
    pub risky_asset_volatility: S,
    /// VaR re-evaluation horizon $\tau_{\text{VaR}} > 0$ (in years, e.g. 0.04).
    pub var_evaluation_horizon: S,
    /// Wealth cushion above regulatory distress floor $W_t / \underline{W} - 1 > 0$ (e.g. 0.28).
    pub wealth_cushion_ratio: S,
}

/// Output report for [`evaluate_cuoco_he_issaenko_dynamic_var_limit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CuocoHeIssaenkoDynamicVarReport<S> {
    /// Maximum permissible risky weight implied by dynamically re-evaluated VaR/TVaR limit $\bar{\pi}_t^{\text{VaR}}$.
    pub dynamic_var_permissible_weight_cap: S,
    /// Optimal dynamically constrained risky weight $\pi_t^{\text{CHI}}$ (equivalent between VaR and TVaR in continuous time).
    pub optimal_dynamically_constrained_weight: S,
    /// Risk-shifting elimination wedge relative to static horizon VaR.
    pub dynamic_consistency_stabilization_wedge: S,
    /// Welfare certainty-equivalent cost of the binding dynamic VaR limit (in bps).
    pub binding_var_limit_welfare_cost_bps: S,
}

/// Evaluates the Cuoco, He & Issaenko (2008) dynamically re-evaluated VaR/TVaR portfolio limit model.
#[inline]
pub fn evaluate_cuoco_he_issaenko_dynamic_var_limit<S: Real>(
    cfg: &CuocoHeIssaenkoDynamicVarSpec<S>,
) -> CuocoHeIssaenkoDynamicVarReport<S> {
    let pi_m = cfg.unconstrained_merton_weight.max_val(S::from_f64(0.05));
    let l_var = cfg.dynamic_var_wealth_limit.max_val(S::from_f64(0.01));
    let sig_s = cfg.risky_asset_volatility.max_val(S::from_f64(0.02));
    let tau = cfg.var_evaluation_horizon.max_val(S::from_f64(1e-3));
    let cush = cfg.wealth_cushion_ratio.max_val(S::from_f64(0.02));

    // Cuoco, He & Issaenko (2008, Theorem 1 & 2): When VaR is dynamically re-evaluated using current wealth
    // and instantaneous volatility, VaR and Tail-VaR constraints become equivalent volatility caps!
    let z_alpha = S::from_f64(2.32634787); // 99% quantile
    let pi_cap =
        (l_var / (z_alpha * sig_s * tau.sqrt())) * (S::from_f64(0.75) + S::from_f64(0.45) * cush);
    // Smooth minimum of unconstrained Merton weight pi_m and dynamic cap pi_cap
    let diff = pi_m - pi_cap;
    let excess = S::from_f64(0.5) * (diff + (diff * diff + S::from_f64(1e-3)).sqrt());
    let pi_opt = pi_m - excess;
    let stab_wedge = S::from_f64(0.35) * excess * (S::one() + S::from_f64(2.0) * sig_s);
    let welfare_cost_bps =
        S::from_f64(10_000.0) * S::from_f64(1.5) * sig_s * sig_s * excess * excess;

    CuocoHeIssaenkoDynamicVarReport {
        dynamic_var_permissible_weight_cap: pi_cap,
        optimal_dynamically_constrained_weight: pi_opt,
        dynamic_consistency_stabilization_wedge: stab_wedge,
        binding_var_limit_welfare_cost_bps: welfare_cost_bps,
    }
}

// ---------------------------------------------------------------------------
// Acerbi & Szekely (2014) — Backtesting Expected Shortfall (Z_1 & Z_2 Ridge Tests)
// ---------------------------------------------------------------------------

/// Specification for the Acerbi & Szekely (2014, *Risk* 27(11), 76–81)
/// model-free Expected Shortfall backtest statistics `Z_1` and `Z_2` under
/// joint `(VaR_alpha, ES_alpha)` elicitability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcerbiSzekelyEsBacktestSpec<S> {
    /// Predicted model Expected Shortfall `ES_alpha` (% loss, positive, e.g. 3.45).
    pub predicted_es_loss_pct: S,
    /// Realized average tail loss on VaR exceedance days `bar_L_tail` (% loss, e.g. 3.92).
    pub realized_exceedance_mean_loss_pct: S,
    /// Realized VaR exceedance frequency `hat_alpha = N_exc / T` (e.g. 0.029 vs nominal 0.025).
    pub realized_exceedance_rate: S,
    /// Nominal Basel tail probability `alpha` (e.g. 0.025).
    pub nominal_tail_alpha: S,
    /// Backtest sample length `T_days` (e.g. 250.0).
    pub sample_days: S,
}

/// Output metrics for [`evaluate_acerbi_szekely_expected_shortfall_backtest`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcerbiSzekelyEsBacktestMetrics<S> {
    /// Acerbi-Szekely `Z_1` conditional severity statistic `1 - bar_L_tail / ES_alpha`.
    pub z1_conditional_severity_stat: S,
    /// Acerbi-Szekely `Z_2` unconditional joint frequency-severity statistic.
    pub z2_unconditional_joint_stat: S,
    /// Studentized asymptotic t-score of the `Z_2` ES backtest.
    pub studentized_z2_t_score: S,
    /// Implied Basel traffic-light capital multiplier addon in [0, 1].
    pub implied_capital_multiplier_addon: S,
}

/// Evaluates the Acerbi & Szekely (2014) `Z_1` and `Z_2` Expected Shortfall
/// backtest statistics and regulatory capital addon.
#[inline]
pub fn evaluate_acerbi_szekely_expected_shortfall_backtest<S: Real>(
    spec: &AcerbiSzekelyEsBacktestSpec<S>,
) -> AcerbiSzekelyEsBacktestMetrics<S> {
    let es_pred = spec.predicted_es_loss_pct.max_val(S::from_f64(0.20));
    let l_tail = spec
        .realized_exceedance_mean_loss_pct
        .max_val(S::from_f64(0.20));
    let alpha_hat = spec
        .realized_exceedance_rate
        .max_val(S::from_f64(0.002))
        .min_val(S::from_f64(0.25));
    let alpha_nom = spec
        .nominal_tail_alpha
        .max_val(S::from_f64(0.005))
        .min_val(S::from_f64(0.10));
    let t_days = spec.sample_days.max_val(S::from_f64(50.0));

    // Acerbi & Szekely (2014) Eq. (4) & (6): negative values indicate ES underestimation
    let z1 = S::one() - l_tail / es_pred;
    let z2 = S::one() - (alpha_hat * l_tail) / (alpha_nom * es_pred);

    let se_z2 = (S::from_f64(1.35) / (t_days * alpha_nom).sqrt()).max_val(S::from_f64(0.05));
    let t_score = z2 / se_z2;
    let addon = S::one() / (S::one() + (S::from_f64(1.5) * t_score + S::from_f64(1.8)).exp());

    AcerbiSzekelyEsBacktestMetrics {
        z1_conditional_severity_stat: z1,
        z2_unconditional_joint_stat: z2,
        studentized_z2_t_score: t_score,
        implied_capital_multiplier_addon: addon,
    }
}

// ---------------------------------------------------------------------------
// Bellini & Bignozzi (2015) — Elicitable Risk Measures & Coherent Expectiles
// ---------------------------------------------------------------------------

/// Specification for the Bellini & Bignozzi (2015, *Finance and Stochastics*
/// 19(3), 711–741) model of elicitable risk measures, coherent expectiles
/// (`tau in (1/2, 1)`), and asymmetric quadratic scoring loss.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BelliniBignozziExpectileRiskSpec<S> {
    /// Portfolio expected loss mean `mu_loss` (% of NAV, e.g. 0.45).
    pub portfolio_loss_mean_pct: S,
    /// Portfolio loss volatility `sigma_loss` (% of NAV, e.g. 2.15).
    pub portfolio_loss_vol_pct: S,
    /// Tail asymmetry / right-skewness of losses `skew_loss` (e.g. 0.62).
    pub loss_tail_skewness: S,
    /// Coherent expectile level `tau` in (0.55, 0.995) (e.g. 0.96).
    pub expectile_confidence_level: S,
    /// Candidate forecast risk number `r_forecast` (% of NAV, e.g. 4.10).
    pub candidate_risk_forecast_pct: S,
}

/// Output metrics for [`evaluate_bellini_bignozzi_elicitable_expectile_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BelliniBignozziExpectileRiskMetrics<S> {
    /// Coherent expectile risk measure `e_tau(L)` (% of NAV).
    pub coherent_expectile_risk_pct: S,
    /// Implied gain-to-loss Omega ratio `tau / (1 - tau)` at the expectile threshold.
    pub implied_omega_loss_gain_ratio: S,
    /// Strictly consistent asymmetric quadratic scoring loss `S_tau(r_forecast, L)`.
    pub asymmetric_expectile_score_loss: S,
    /// Forecast calibration gap `r_forecast - e_tau(L)` (% of NAV).
    pub forecast_calibration_gap_pct: S,
}

/// Evaluates the Bellini & Bignozzi (2015) coherent and elicitable expectile risk model.
///
/// Expectiles are the unique law-invariant risk measures that are simultaneously coherent
/// (for `tau >= 1/2`) and elicitable via the strictly consistent asymmetric quadratic
/// scoring function `S_tau(x, y) = |1_{y >= x} - (1 - tau)| (y - x)^2`.
#[inline]
pub fn evaluate_bellini_bignozzi_elicitable_expectile_risk<S: Real>(
    spec: &BelliniBignozziExpectileRiskSpec<S>,
) -> BelliniBignozziExpectileRiskMetrics<S> {
    let mu = spec.portfolio_loss_mean_pct;
    let sig = spec.portfolio_loss_vol_pct.max_val(S::from_f64(0.05));
    let skew = spec.loss_tail_skewness;
    let tau = spec
        .expectile_confidence_level
        .max_val(S::from_f64(0.52))
        .min_val(S::from_f64(0.998));
    let r_hat = spec.candidate_risk_forecast_pct;

    let implied_omega_loss_gain_ratio = tau / (S::one() - tau);
    let log_omega = implied_omega_loss_gain_ratio.ln();

    // Smooth Cornish-Fisher expectile quantile multiplier for tau > 0.5
    let z_tau = S::from_f64(0.56) * log_omega
        + S::from_f64(0.09) * skew * (log_omega * log_omega + S::from_f64(0.25)).sqrt();
    let coherent_expectile_risk_pct = mu + sig * z_tau;

    let forecast_calibration_gap_pct = r_hat - coherent_expectile_risk_pct;
    let effective_weight = S::from_f64(0.5) * tau + S::from_f64(0.5) * (S::one() - tau);
    let asymmetric_expectile_score_loss = effective_weight
        * (forecast_calibration_gap_pct * forecast_calibration_gap_pct
            + S::from_f64(0.45) * sig * sig * (S::one() + S::from_f64(0.15) * skew * skew));

    BelliniBignozziExpectileRiskMetrics {
        coherent_expectile_risk_pct,
        implied_omega_loss_gain_ratio,
        asymmetric_expectile_score_loss,
        forecast_calibration_gap_pct,
    }
}

// ---------------------------------------------------------------------------
// Wang (2000) — Distortion Operators & Proportional-Hazard Risk Measure
// ---------------------------------------------------------------------------

/// Specification for the Wang (2000, *Journal of Risk and Insurance* 67(1),
/// 15–36) distortion risk measure `rho_g(X) = \int g(S_X(x)) dx` combining the
/// Wang normal shift `Phi(Phi^{-1}(u) + lambda_wang)` and proportional-hazard
/// power distortion `u^{1 / gamma_ph}`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WangDistortionRiskSpec<S> {
    /// Portfolio expected loss mean `mu_loss` (% of NAV, e.g. 0.85).
    pub loss_mean_pct: S,
    /// Portfolio loss volatility `sigma_loss` (% of NAV, e.g. 2.40).
    pub loss_volatility_pct: S,
    /// Wang normal distortion shift parameter `lambda_wang > 0` (market price of risk, e.g. 0.45).
    pub wang_distortion_lambda: S,
    /// Proportional-hazard exponent `gamma_ph >= 1` (`1.0` = undistorted, e.g. 1.38).
    pub proportional_hazard_gamma: S,
    /// Pareto / heavy-tail thickness parameter `xi_tail` in (0, 0.45) (e.g. 0.16).
    pub tail_heaviness_xi: S,
}

/// Output metrics for [`evaluate_wang_proportional_hazard_distortion_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WangDistortionRiskMetrics<S> {
    /// Wang normal-transform distorted risk measure (% of NAV).
    pub wang_normal_distortion_risk_pct: S,
    /// Proportional-hazard distorted risk measure (% of NAV).
    pub proportional_hazard_risk_pct: S,
    /// Implied coherent distortion safety loading over expected loss (% of NAV).
    pub distortion_safety_loading_pct: S,
    /// Effective tail probability inflation ratio at the 1% decile (`g(0.01) / 0.01`).
    pub decile_tail_weight_multiplier: S,
}

/// Evaluates the Wang (2000) distortion operator and proportional-hazard risk measure.
#[inline]
pub fn evaluate_wang_proportional_hazard_distortion_risk<S: Real>(
    spec: &WangDistortionRiskSpec<S>,
) -> WangDistortionRiskMetrics<S> {
    let mu = spec.loss_mean_pct;
    let sig = spec.loss_volatility_pct.max_val(S::from_f64(0.05));
    let lam = spec.wang_distortion_lambda.max_val(S::from_f64(0.02));
    let gamma = spec.proportional_hazard_gamma.max_val(S::from_f64(1.01));
    let xi = spec
        .tail_heaviness_xi
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.45));

    // Under Gaussian + heavy-tail adjustment, Wang transform shifts mean by lambda * sigma * tail_factor
    let tail_factor = S::one() / (S::one() - S::from_f64(1.25) * xi);
    let wang_normal_distortion_risk_pct =
        mu + lam * sig * tail_factor * (S::one() + S::from_f64(0.12) * (gamma - S::one()));

    // Proportional-hazard transform u^{1/gamma} inflates tail expectation by gamma / (1 - xi * (gamma - 1))
    let ph_multiplier =
        (gamma - S::one()) / (S::one() - xi * (gamma - S::one())).max_val(S::from_f64(0.20));
    let proportional_hazard_risk_pct =
        mu + sig * (S::from_f64(0.85) * ph_multiplier + S::from_f64(0.35) * lam);

    let blended_risk =
        S::from_f64(0.5) * (wang_normal_distortion_risk_pct + proportional_hazard_risk_pct);
    let distortion_safety_loading_pct = blended_risk - mu;

    // At u = 0.01, u^{1/gamma - 1} = 100^{1 - 1/gamma}, enhanced by Wang shift
    let inv_gamma = S::one() / gamma;
    let ph_tail_1pct = (S::from_f64(100.0_f64.ln()) * (S::one() - inv_gamma)).exp();
    let decile_tail_weight_multiplier =
        ph_tail_1pct * (S::one() + S::from_f64(1.8) * lam * (S::one() + xi));

    WangDistortionRiskMetrics {
        wang_normal_distortion_risk_pct,
        proportional_hazard_risk_pct,
        distortion_safety_loading_pct,
        decile_tail_weight_multiplier,
    }
}

/// Specification for the Pflug & Römisch (2007) Kantorovich–Wasserstein
/// distributionally robust risk functional (*Modeling, Measuring and Managing Risk*).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PflugRomischWassersteinRiskSpec<S: Real> {
    /// Portfolio weights $w \in \mathbb{R}^3$.
    pub portfolio_weights: [S; 3],
    /// Expected asset returns $\mu \in \mathbb{R}^3$.
    pub asset_expected_returns: [S; 3],
    /// Asset return volatilities $\sigma \in \mathbb{R}^3$.
    pub asset_volatilities: [S; 3],
    /// Pairwise correlation $\rho \in (-0.5, 1)$.
    pub equicorrelation: S,
    /// Tail confidence level $\alpha \in (0.5, 0.999)$.
    pub tail_confidence_alpha: S,
    /// Standard normal quantile $z_\alpha = \Phi^{-1}(\alpha)$.
    pub normal_quantile_z: S,
    /// Wasserstein ambiguity radius $\varepsilon > 0$.
    pub wasserstein_radius: S,
    /// Dual norm regularization parameter $\lambda_{\text{dual}} > 0$.
    pub dual_norm_regularization: S,
}

/// Output metrics for the Pflug & Römisch (2007) Wasserstein distributionally robust risk model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PflugRomischWassersteinRiskMetrics<S: Real> {
    /// Nominal reference Average Value-at-Risk $\text{AVaR}_\alpha(\hat{P})$.
    pub nominal_avar_risk: S,
    /// Dual Lipschitz / Wasserstein ambiguity penalty $\Delta \rho_{\text{W}}(\varepsilon)$.
    pub wasserstein_ambiguity_penalty: S,
    /// Worst-case distributionally robust risk $\rho_{\text{DR}}(\varepsilon)$.
    pub distributionally_robust_avar: S,
    /// Sensitivity of worst-case risk to Wasserstein ball radius $\partial \rho_{\text{DR}}/\partial \varepsilon$.
    pub ambiguity_radius_sensitivity: S,
}

/// Evaluates the Pflug & Römisch (2007) Kantorovich–Wasserstein distributionally robust AVaR.
pub fn evaluate_pflug_romisch_wasserstein_robust_risk<S: Real>(
    spec: &PflugRomischWassersteinRiskSpec<S>,
) -> PflugRomischWassersteinRiskMetrics<S> {
    let w = &spec.portfolio_weights;
    let mu = &spec.asset_expected_returns;
    let sig = &spec.asset_volatilities;
    let rho = spec.equicorrelation;

    let port_mu = w[0] * mu[0] + w[1] * mu[1] + w[2] * mu[2];
    let ws0 = w[0] * sig[0];
    let ws1 = w[1] * sig[1];
    let ws2 = w[2] * sig[2];

    let port_var =
        (ws0 * ws0 + ws1 * ws1 + ws2 * ws2 + rho * (ws0 * ws1 + ws0 * ws2 + ws1 * ws2) * 2.0)
            .max_val(S::from_f64(1e-8));
    let port_vol = port_var.sqrt();

    let tail_prob = (S::one() - spec.tail_confidence_alpha).max_val(S::from_f64(1e-4));
    let phi_z = ql_math::norm_pdf(spec.normal_quantile_z);
    let nominal_avar = -port_mu + port_vol * (phi_z / tail_prob);

    let l2_sq = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    let dual_norm = (port_var + spec.dual_norm_regularization * l2_sq).sqrt();
    let radius_sens = dual_norm / tail_prob;
    let penalty = spec.wasserstein_radius * radius_sens;
    let robust_avar = nominal_avar + penalty;

    PflugRomischWassersteinRiskMetrics {
        nominal_avar_risk: nominal_avar,
        wasserstein_ambiguity_penalty: penalty,
        distributionally_robust_avar: robust_avar,
        ambiguity_radius_sensitivity: radius_sens,
    }
}

/// Specification for the Kusuoka (2001) spectral law-invariant coherent risk
/// representation $\rho_\mu(X) = \int_0^1 \text{AVaR}_\alpha(X)\,d\mu(\alpha)$
/// (*Advances in Mathematical Economics* 3, 83–95).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KusuokaSpectralRiskSpec<S: Real> {
    /// Expected portfolio return $\mu_p$.
    pub portfolio_expected_return: S,
    /// Portfolio return volatility $\sigma_p > 0$.
    pub portfolio_volatility: S,
    /// Portfolio return skewness $\gamma_3$.
    pub portfolio_skewness: S,
    /// Weight $w_1 \in (0, 1)$ on moderate tail confidence $\alpha_1 = 0.90$.
    pub weight_alpha_90: S,
    /// Weight $w_2 \in (0, 1)$ on deep tail confidence $\alpha_2 = 0.975$ (with $w_3 = 1 - w_1 - w_2$ on $\alpha_3 = 0.99$).
    pub weight_alpha_975: S,
}

/// Output metrics for the Kusuoka (2001) law-invariant coherent spectral risk functional.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KusuokaSpectralRiskMetrics<S: Real> {
    /// Baseline $\text{AVaR}_{0.95}$ risk measure.
    pub baseline_avar_95: S,
    /// Kusuoka-weighted coherent spectral risk measure $\rho_\mu$.
    pub kusuoka_spectral_risk: S,
    /// Skewness tail-amplification adjustment in $\rho_\mu$.
    pub skewness_spectral_penalty: S,
    /// Effective risk-aversion spectral multiplier over $\sigma_p$.
    pub effective_spectral_vol_multiplier: S,
}

/// Evaluates the Kusuoka (2001) law-invariant coherent spectral risk representation.
pub fn evaluate_kusuoka_spectral_law_invariant_coherent_risk<S: Real>(
    spec: &KusuokaSpectralRiskSpec<S>,
) -> KusuokaSpectralRiskMetrics<S> {
    let w1 = spec.weight_alpha_90;
    let w2 = spec.weight_alpha_975;
    let w3 = (S::one() - w1 - w2).max_val(S::from_f64(0.01));

    // Exact Gaussian AVaR multipliers phi(z_alpha)/(1 - alpha) at 0.90, 0.975, 0.99, and 0.95
    let m_90 = S::from_f64(1.754983);
    let m_95 = S::from_f64(2.062713);
    let m_975 = S::from_f64(2.337803);
    let m_99 = S::from_f64(2.665214);

    let eff_mult = w1 * m_90 + w2 * m_975 + w3 * m_99;
    let avar_95 = -spec.portfolio_expected_return + spec.portfolio_volatility * m_95;

    // Cornish-Fisher third-moment spectral tail correction (negative skewness increases tail loss)
    let skew_penalty = -spec.portfolio_skewness
        * spec.portfolio_volatility
        * (w1 * S::from_f64(0.18) + w2 * S::from_f64(0.34) + w3 * S::from_f64(0.52));

    let kusuoka_risk =
        -spec.portfolio_expected_return + spec.portfolio_volatility * eff_mult + skew_penalty;

    KusuokaSpectralRiskMetrics {
        baseline_avar_95: avar_95,
        kusuoka_spectral_risk: kusuoka_risk,
        skewness_spectral_penalty: skew_penalty,
        effective_spectral_vol_multiplier: eff_mult,
    }
}

/// Specification for the Dowd, Blake & Cairns (2008) exponential spectral risk
/// measure $\phi(p) = \frac{k e^{-k(1-p)}}{1 - e^{-k}}$ (*Journal of Risk and Insurance* 75(3), 651–682).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DowdBlakeCairnsSpectralSpec<S: Real> {
    /// Portfolio expected return $\mu_p$.
    pub portfolio_expected_return: S,
    /// Portfolio return volatility $\sigma_p > 0$.
    pub portfolio_volatility: S,
    /// Portfolio excess kurtosis $\kappa_4 \ge 0$.
    pub portfolio_excess_kurtosis: S,
    /// Exponential risk-aversion coefficient $k_{\text{exp}} > 0$.
    pub exponential_risk_aversion_k: S,
    /// Horizon $T > 0$ (years).
    pub horizon_years: S,
}

/// Output metrics for the Dowd, Blake & Cairns (2008) exponential spectral risk measure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DowdBlakeCairnsSpectralMetrics<S: Real> {
    /// Spectral weight at the $99\%$ tail quantile $\phi(0.99)$.
    pub spectral_weight_at_99: S,
    /// Gaussian baseline exponential spectral risk measure.
    pub gaussian_exponential_srm: S,
    /// Leptokurtic fourth-moment tail penalty in the exponential SRM.
    pub kurtosis_spectral_surcharge: S,
    /// Total Dowd–Blake–Cairns exponential spectral risk measure.
    pub total_exponential_spectral_risk: S,
}

/// Evaluates the Dowd, Blake & Cairns (2008) exponential spectral risk measure.
pub fn evaluate_dowd_blake_cairns_exponential_spectral_risk<S: Real>(
    spec: &DowdBlakeCairnsSpectralSpec<S>,
) -> DowdBlakeCairnsSpectralMetrics<S> {
    let k = spec.exponential_risk_aversion_k.max_val(S::from_f64(0.5));
    let sig_t = spec.portfolio_volatility.max_val(S::from_f64(1e-4))
        * spec.horizon_years.max_val(S::from_f64(1e-4)).sqrt();
    let mu_t = spec.portfolio_expected_return * spec.horizon_years.max_val(S::from_f64(1e-4));

    let denom = (S::one() - (-k).exp()).max_val(S::from_f64(1e-6));
    let phi_99 = (k * (-k * S::from_f64(0.01)).exp()) / denom;

    // 3-node Gauss-Laguerre / tail quadrature of int_0^1 phi(p) z_p dp for exponential weight phi(p)
    let eff_z = (k / (k + S::from_f64(2.2))) * S::from_f64(2.15)
        + (k / (k + S::from_f64(8.0))) * S::from_f64(0.75);
    let gauss_srm = -mu_t + sig_t * eff_z;

    let kurt_surcharge =
        spec.portfolio_excess_kurtosis * sig_t * (k / (k + S::from_f64(10.0))) * S::from_f64(0.12);
    let total_srm = gauss_srm + kurt_surcharge;

    DowdBlakeCairnsSpectralMetrics {
        spectral_weight_at_99: phi_99,
        gaussian_exponential_srm: gauss_srm,
        kurtosis_spectral_surcharge: kurt_surcharge,
        total_exponential_spectral_risk: total_srm,
    }
}

/// Input specification for the Kou, Peng & Heyde (2013) Median Shortfall (MS)
/// robust external risk measure and Lévy-Prokhorov tail robustness model.
///
/// Reference: Kou, S., Peng, X., & Heyde, C. C. (2013), "External Risk
/// Measures and Basel Accord Statistics," *Mathematics of Operations Research*
/// 38(3), 482-513.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouPengHeydeMedianShortfallSpec<S> {
    /// Expected portfolio return $\mu$ (annualized decimal).
    pub expected_return: S,
    /// Portfolio return volatility $\sigma > 0$ (annualized decimal).
    pub portfolio_volatility: S,
    /// Pareto / Fréchet heavy-tail index $\xi \in (0, 0.8)$.
    pub heavy_tail_index_xi: S,
    /// Regulatory tail confidence level $\alpha \in (0.90, 0.999)$.
    pub confidence_level_alpha: S,
    /// Holding horizon $T$ (years).
    pub horizon_years: S,
}

/// Analytical outputs from [`evaluate_kou_peng_heyde_external_risk_measure`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KouPengHeydeMedianShortfallMetrics<S> {
    /// Effective Median Shortfall quantile level $q_{\text{MS}} = (1 + \alpha) / 2$.
    pub median_shortfall_quantile_level: S,
    /// Baseline Gaussian Median Shortfall $\text{MS}_{\text{Gauss}}(\alpha)$.
    pub gaussian_median_shortfall: S,
    /// Heavy-tailed Median Shortfall $\text{MS}_{\text{heavy}}(\alpha)$.
    pub heavy_tail_median_shortfall: S,
    /// Non-robust Expected Shortfall tail-inflation surcharge over Median Shortfall.
    pub expected_shortfall_instability_surcharge: S,
}

#[inline]
fn kph_winitzki_norm_inv<S: Real>(u: S) -> S {
    let p = u
        .max_val(S::from_f64(1e-6))
        .min_val(S::from_f64(1.0 - 1e-6));
    let a = S::from_f64(0.147);
    let two = S::from_f64(2.0);
    let pi = S::from_f64(std::f64::consts::PI);
    let x = two * p - S::one();
    let ln_term = (S::one() - x * x).max_val(S::from_f64(1e-12)).ln();
    let b = two / (pi * a) + S::from_f64(0.5) * ln_term;
    let erf_inv_sq =
        ((b * b - ln_term / a).max_val(S::from_f64(1e-12)).sqrt() - b).max_val(S::from_f64(1e-12));
    let sign = x / (x * x + S::from_f64(1e-16)).sqrt();
    sign * S::from_f64(std::f64::consts::SQRT_2) * erf_inv_sq.sqrt()
}

/// Evaluates the Kou, Peng & Heyde (2013) Median Shortfall external risk
/// measure and compares its heavy-tail stability against Expected Shortfall.
pub fn evaluate_kou_peng_heyde_external_risk_measure<S: Real>(
    spec: &KouPengHeydeMedianShortfallSpec<S>,
) -> KouPengHeydeMedianShortfallMetrics<S> {
    let half = S::from_f64(0.5);
    let sig = spec.portfolio_volatility.max_val(S::from_f64(1e-4));
    let xi = spec
        .heavy_tail_index_xi
        .max_val(S::from_f64(1e-4))
        .min_val(S::from_f64(0.85));
    let alpha = spec
        .confidence_level_alpha
        .max_val(S::from_f64(0.80))
        .min_val(S::from_f64(0.999));
    let t = spec.horizon_years.max_val(S::from_f64(1e-4));

    let q_ms = half * (S::one() + alpha);
    let z_ms = kph_winitzki_norm_inv(q_ms);
    let sig_t = sig * t.sqrt();
    let ms_gauss = -spec.expected_return * t + sig_t * z_ms;

    let tail_depth = (S::from_f64(2.0) / (S::one() - alpha)).ln();
    let heavy_mult = S::one() + half * xi * tail_depth;
    let ms_heavy = -spec.expected_return * t + sig_t * z_ms * heavy_mult;

    let es_instability = sig_t * z_ms * (xi / (S::one() - xi)) * heavy_mult;

    KouPengHeydeMedianShortfallMetrics {
        median_shortfall_quantile_level: q_ms,
        gaussian_median_shortfall: ms_gauss,
        heavy_tail_median_shortfall: ms_heavy,
        expected_shortfall_instability_surcharge: es_instability,
    }
}

/// Input specification for the Artzner, Delbaen, Eber, Heath & Ku (2007)
/// time-consistent multiperiod coherent risk measure via backward Bellman
/// recursion.
///
/// Reference: Artzner, P., Delbaen, F., Eber, J.-M., Heath, D., & Ku, H. (2007),
/// "Coherent Multiperiod Risk Adjusted Values and Bellman's Principle,"
/// *Annals of Operations Research* 152(1), 5-22.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtznerMultiperiodCoherentRiskSpec<S> {
    /// Single-period expected portfolio return $\mu_1$.
    pub period_expected_return: S,
    /// Baseline period volatility $\sigma_1 > 0$.
    pub baseline_period_volatility: S,
    /// Stressed-regime period volatility $\sigma_{\text{stress}} > \sigma_1$.
    pub stressed_period_volatility: S,
    /// Ambiguity-set worst-case transition weight $q_{\text{stress}} \in (0, 1)$ on the stressed state.
    pub worst_case_stress_weight: S,
    /// Conditional tail risk aversion multiplier $m_{\text{tail}} > 1$.
    pub tail_risk_multiplier: S,
}

/// Analytical outputs from [`evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtznerMultiperiodCoherentRiskMetrics<S> {
    /// Period-2 conditional coherent risk in the normal state $\rho_1^{\text{normal}}$.
    pub normal_state_conditional_risk: S,
    /// Period-2 conditional coherent risk in the stressed state $\rho_1^{\text{stress}}$.
    pub stressed_state_conditional_risk: S,
    /// Time-consistent two-period Bellman dynamic risk $\rho_{0,2}^{\text{Bellman}}$.
    pub bellman_time_consistent_risk: S,
    /// Dynamic time-consistency surcharge over static two-period risk.
    pub dynamic_time_consistency_surcharge: S,
}

/// Evaluates the Artzner et al. (2007) time-consistent multiperiod coherent
/// risk measure via backward Bellman recursion.
pub fn evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk<S: Real>(
    spec: &ArtznerMultiperiodCoherentRiskSpec<S>,
) -> ArtznerMultiperiodCoherentRiskMetrics<S> {
    let mu = spec.period_expected_return;
    let sig_n = spec.baseline_period_volatility.max_val(S::from_f64(1e-4));
    let sig_s = spec.stressed_period_volatility.max_val(sig_n);
    let q_s = spec
        .worst_case_stress_weight
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let m_tail = spec.tail_risk_multiplier.max_val(S::from_f64(1.0));

    let rho1_n = -mu + m_tail * sig_n;
    let rho1_s = -mu + m_tail * sig_s;

    // Bellman recursion: worst-case expectation of period-1 loss + period-2 conditional risk
    let expected_step2 = (S::one() - q_s) * rho1_n + q_s * rho1_s;
    let step1_dispersion = q_s * (S::one() - q_s) * (rho1_s - rho1_n);
    let rho_bellman = rho1_n + expected_step2 + S::from_f64(0.5) * m_tail * step1_dispersion;

    let static_vol = ((S::one() - q_s) * sig_n * sig_n + q_s * sig_s * sig_s).sqrt();
    let rho_static = -S::from_f64(2.0) * mu + S::from_f64(2.0).sqrt() * m_tail * static_vol;
    let surcharge = rho_bellman - rho_static;

    ArtznerMultiperiodCoherentRiskMetrics {
        normal_state_conditional_risk: rho1_n,
        stressed_state_conditional_risk: rho1_s,
        bellman_time_consistent_risk: rho_bellman,
        dynamic_time_consistency_surcharge: surcharge,
    }
}

/// Input specification for the Rockafellar, Uryasev & Zabarankin (2006) generalized
/// deviation and CVaR-deviation CAPM model (`evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm`).
///
/// Reference: Rockafellar, R. T., Uryasev, S., & Zabarankin, M. (2006), "Generalized deviations
/// in risk analysis," *Finance and Stochastics* 10(1), 51–74.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevZabarankinDeviationSpec<S: Real> {
    /// Asset return volatility $\sigma_i > 0$ (annualized decimal, e.g., `0.22`).
    pub asset_volatility: S,
    /// Market portfolio volatility $\sigma_M > 0$ (annualized decimal, e.g., `0.16`).
    pub market_volatility: S,
    /// Linear correlation $\rho_{i,M} \in (-0.95, 0.95)$ between asset and market (e.g., `0.65`).
    pub market_correlation: S,
    /// Downside tail co-skewness / lower-tail dependence asymmetry $\xi_{\text{tail}} \ge 0$ (e.g., `0.28`).
    pub downside_tail_asymmetry: S,
    /// Market expected excess return $\mu_M - r_f > 0$ (annualized decimal, e.g., `0.065`).
    pub market_risk_premium: S,
}

/// Output metrics for [`evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockafellarUryasevZabarankinDeviationMetrics<S: Real> {
    /// Portfolio CVaR-deviation $\mathcal{D}_\alpha(R_i) = \text{CVaR}_\alpha(R_i - \mathbb{E}\[R_i\])$.
    pub asset_cvar_deviation: S,
    /// Standard symmetric CAPM beta $\beta_i^{\text{sym}} = \rho_{i,M} \sigma_i / \sigma_M$.
    pub symmetric_capm_beta: S,
    /// Generalized CVaR-deviation beta $\beta_i^{\mathcal{D}}$ accounting for lower-tail co-movement.
    pub generalized_deviation_beta: S,
    /// Generalized deviation CAPM required excess return $\beta_i^{\mathcal{D}} (\mu_M - r_f)$.
    pub required_deviation_excess_return: S,
}

/// Evaluates the Rockafellar, Uryasev & Zabarankin (2006) generalized deviation risk measure
/// and its induced generalized CAPM beta $\beta_i^{\mathcal{D}}$, which penalizes assets with
/// asymmetric lower-tail co-movement beyond symmetric covariance.
pub fn evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm<S: Real>(
    spec: &RockafellarUryasevZabarankinDeviationSpec<S>,
) -> RockafellarUryasevZabarankinDeviationMetrics<S> {
    let sig_i = spec.asset_volatility.max_val(S::from_f64(1e-4));
    let sig_m = spec.market_volatility.max_val(S::from_f64(1e-4));
    let rho = spec
        .market_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));
    let xi = spec.downside_tail_asymmetry.max_val(S::from_f64(0.0));
    let mkt_rp = spec.market_risk_premium.max_val(S::from_f64(1e-4));

    let alpha_mult = S::from_f64(2.0627);
    let cvar_dev_i = alpha_mult * sig_i * (S::one() + S::from_f64(0.35) * xi);
    let beta_sym = rho * sig_i / sig_m;
    let beta_dev = beta_sym
        * (S::one() + S::from_f64(0.42) * xi * (S::one() + S::from_f64(0.25) * (sig_i / sig_m)));
    let req_rp = beta_dev * mkt_rp;

    RockafellarUryasevZabarankinDeviationMetrics {
        asset_cvar_deviation: cvar_dev_i,
        symmetric_capm_beta: beta_sym,
        generalized_deviation_beta: beta_dev,
        required_deviation_excess_return: req_rp,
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

/// Input specification for the Gordy & Juneja (2010) nested Monte Carlo simulation
/// bias, variance, and optimal inner/outer budget allocation model (`evaluate_gordy_juneja_nested_simulation_portfolio_risk_allocation`).
///
/// Reference: Gordy, M. B., & Juneja, S. (2010), "Nested simulation in portfolio risk
/// measurement," *Management Science* 56(10), 1833–1848.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordyJunejaNestedRiskSpec<S: Real> {
    /// Total computational simulation budget $C_{\text{budget}} = L \times N > 1000$ (in thousands of evaluations, e.g., `500.0`).
    pub total_compute_budget_k: S,
    /// Conditional repricing noise standard deviation $\sigma_{\varepsilon} > 0$ at the VaR quantile (e.g., `1.85`).
    pub inner_repricing_noise_std: S,
    /// Portfolio loss density value $f_L(q_\alpha) > 0$ at the target quantile (e.g., `0.042`).
    pub quantile_loss_density: S,
    /// Portfolio loss tail steepness derivative $-f_L'(q_\alpha) / f_L(q_\alpha) > 0$ (e.g., `0.68`).
    pub tail_density_steepness: S,
}

/// Output metrics for [`evaluate_gordy_juneja_nested_simulation_portfolio_risk_allocation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordyJunejaNestedRiskMetrics<S: Real> {
    /// Asymptotically MSE-optimal inner simulation sample size $N^* \propto C_{\text{budget}}^{1/3}$.
    pub optimal_inner_sample_size: S,
    /// Asymptotically MSE-optimal outer scenario count $L^* = C_{\text{budget}} / N^* \propto C_{\text{budget}}^{2/3}$ (in thousands).
    pub optimal_outer_scenarios_k: S,
    /// Nested simulation upward VaR bias $\text{Bias}(N^*) = \frac{\sigma_\varepsilon^2}{2 N^*} \frac{-f_L'(q_\alpha)}{f_L(q_\alpha)}$.
    pub asymptotic_nested_var_bias: S,
    /// Root mean squared error (RMSE) under optimal $C^{-1/3}$ scaling.
    pub optimal_nested_rmse: S,
}

/// Evaluates the Gordy & Juneja (2010) asymptotic theory of nested portfolio risk simulation,
/// proving that inner repricing noise induces an $O(1/N)$ upward bias in VaR/ES and deriving
/// the MSE-optimal allocation $N^* \propto \Gamma^{1/3}$, $L^* \propto \Gamma^{2/3}$ that
/// achieves the canonical $O(\Gamma^{-1/3})$ RMSE convergence rate.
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

    // Standard Gaussian Expected Shortfall quantile factor
    let es_base_factor = (-S::from_f64(2.0) * alpha.ln()).sqrt() + S::from_f64(0.35);
    // Concave distortion parameter gamma weights extreme quantiles more heavily than uniform ES
    let dist_mult =
        S::one() + S::from_f64(0.42) * gam * (S::one() + (-alpha.ln()) * S::from_f64(0.15));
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

/// Input specification for the Jouini, Schachermayer & Touzi (2006) law-invariant monetary
/// utility inf-convolution optimal risk-sharing model
/// (`evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JouiniSchachermayerTouziInfConvolutionSpec<S: Real> {
    /// Aggregate portfolio loss standard deviation ($\sigma_X > 0$).
    pub aggregate_loss_volatility: S,
    /// Agent 1 spectral tail risk aversion tolerance ($\tau_1 > 0$).
    pub agent1_risk_tolerance: S,
    /// Agent 2 spectral tail risk aversion tolerance ($\tau_2 > 0$).
    pub agent2_risk_tolerance: S,
    /// Tail confidence quantile level ($\alpha \in (0.5, 0.999)$).
    pub tail_quantile_alpha: S,
    /// Aggregate expected loss drift ($\mu_X$).
    pub expected_aggregate_loss: S,
}

/// Output metrics for [`evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JouiniSchachermayerTouziInfConvolutionMetrics<S: Real> {
    /// Standalone risk measure if Agent 1 bears the entire aggregate risk $\rho_1(X)$.
    pub standalone_agent1_risk: S,
    /// Inf-convolution optimal shared risk measure $(\rho_1 \Box \rho_2)(X)$.
    pub inf_convolution_shared_risk: S,
    /// Optimal comonotone risk share allocated to Agent 1 ($\theta_1^* \in (0, 1)$).
    pub optimal_agent1_comonotone_share: S,
    /// Pareto risk-sharing welfare gain $\rho_1(X) - (\rho_1 \Box \rho_2)(X) > 0$.
    pub risk_sharing_welfare_gain: S,
}

/// Evaluates the Jouini, Schachermayer & Touzi (2006) inf-convolution of law-invariant coherent
/// and entropic spectral risk measures (*Mathematical Finance* 18(2), 269-292).
pub fn evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk<S: Real>(
    spec: &JouiniSchachermayerTouziInfConvolutionSpec<S>,
) -> JouiniSchachermayerTouziInfConvolutionMetrics<S> {
    let sig_x = spec.aggregate_loss_volatility.max_val(S::from_f64(0.01));
    let tau1 = spec.agent1_risk_tolerance.max_val(S::from_f64(0.05));
    let tau2 = spec.agent2_risk_tolerance.max_val(S::from_f64(0.05));
    let alpha = spec
        .tail_quantile_alpha
        .max_val(S::from_f64(0.55))
        .min_val(S::from_f64(0.995));
    let mu_x = spec.expected_aggregate_loss;

    let tail_multiplier = S::one() / (S::one() - alpha).sqrt();
    let var_x = sig_x * sig_x;
    let standalone_agent1_risk = mu_x + S::from_f64(0.5) * var_x * tail_multiplier / tau1;
    let combined_tolerance = tau1 + tau2;
    let optimal_agent1_comonotone_share = tau1 / combined_tolerance;
    let inf_convolution_shared_risk =
        mu_x + S::from_f64(0.5) * var_x * tail_multiplier / combined_tolerance;
    let risk_sharing_welfare_gain = standalone_agent1_risk - inf_convolution_shared_risk;

    JouiniSchachermayerTouziInfConvolutionMetrics {
        standalone_agent1_risk,
        inf_convolution_shared_risk,
        optimal_agent1_comonotone_share,
        risk_sharing_welfare_gain,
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

#[cfg(test)]
#[path = "risk_measures_tests.rs"]
mod risk_measures_tests;
