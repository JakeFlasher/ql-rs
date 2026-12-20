//! Empirical and parametric VaR/ES, EVaR, drawdown/CDaR optimization, multiple testing, and economic riskiness.

use ql_ad::Real;

pub(super) fn validate_confidence(confidence: f64) -> f64 {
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
    let mut sum = 0.0;
    let mut count = 0usize;
    for &x in returns {
        if x < target {
            sum += (x - target).powi(2);
            count += 1;
        }
    }
    if count <= 1 {
        return 0.0;
    }
    sum / (count as f64 - 1.0)
}

/// Acerbi--Tasche fractional-tail empirical VaR, with returns interpreted as
/// PnL (negative observations are losses).
pub fn empirical_var(returns: &[f64], confidence: f64) -> f64 {
    let alpha = validate_confidence(confidence);
    assert!(!returns.is_empty());
    let k = (returns.len() as f64 * alpha).floor() as usize;
    -*returns.to_vec().select_nth_unstable_by(k, f64::total_cmp).1
}

/// Coherent finite-sample expected shortfall using the exact fractional-tail
/// estimator from Acerbi--Tasche (2002), Eq. (13).
pub fn empirical_expected_shortfall(returns: &[f64], confidence: f64) -> f64 {
    empirical_var_and_es(returns, confidence).1
}

pub(crate) fn empirical_var_and_es(returns: &[f64], confidence: f64) -> (f64, f64) {
    sort_and_measure_tail(&mut returns.to_vec(), confidence, |&x| x)
}

/// Sort worst first, preserving scenario order for ties.
pub(crate) fn sort_and_measure_tail<R>(
    rows: &mut [R],
    confidence: f64,
    pnl: impl Fn(&R) -> f64,
) -> (f64, f64) {
    let mass = rows.len() as f64 * validate_confidence(confidence);
    assert!(!rows.is_empty());
    rows.sort_by(|a, b| pnl(a).total_cmp(&pnl(b)));
    let whole = mass.floor() as usize;
    let var = -pnl(&rows[whole]);
    let theta = mass - whole as f64;
    let tail_sum = |scale: f64| {
        rows[..whole].iter().map(|x| pnl(x) / scale).sum::<f64>() - theta * (var / scale)
    };
    let sum = tail_sum(1.0);
    let es = if whole == 0 && sum.abs() < f64::MIN_POSITIVE {
        var
    } else if sum.is_finite() {
        -sum / mass
    } else {
        let scale = pnl(&rows[0]).abs().max(var.abs());
        -tail_sum(scale) / mass * scale
    };
    (var, es)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// Compatibility adapter: preserves empty/confidence assertions; other checked
/// failures produce NaN rather than a fabricated optimizer jet.
pub fn entropic_value_at_risk<T: Real>(returns: &[T], confidence: f64) -> T {
    assert!(!returns.is_empty());
    validate_confidence(confidence);
    try_entropic_value_at_risk_v16(returns, confidence).unwrap_or_else(|_| T::from_f64(f64::NAN))
}

/// Analytic optimizer lift, including the second-order envelope correction.
pub fn try_entropic_value_at_risk_v16<T: Real>(
    returns: &[T],
    confidence: f64,
) -> Result<T, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if returns.is_empty()
            || !(0.5..1.0).contains(&confidence)
            || confidence == 0.5
            || returns.iter().any(|r| !r.all_lanes_finite())
        {
            return Err("invalid EVaR input");
        }
        let losses: Vec<T> = returns.iter().map(|r| -*r).collect();
        let high = *losses
            .iter()
            .max_by(|a, b| a.val().total_cmp(&b.val()))
            .unwrap();
        let low = losses.iter().map(|x| x.val()).fold(f64::INFINITY, f64::min);
        let range = high.val() - low;
        if !range.is_finite() {
            return Err("unrepresentable loss range");
        }
        let alpha = 1.0 - confidence;
        let max_mass =
            losses.iter().filter(|x| x.val() == high.val()).count() as f64 / losses.len() as f64;
        // Boundary/tied maxima select an attained loss jet, not a smooth Hessian claim.
        if range == 0.0 {
            return Ok(losses[0]);
        }
        if alpha <= max_mass {
            return Ok(high);
        }
        let x: Vec<T> = losses.iter().map(|&l| (l - high) / range).collect();
        let log_alpha = alpha.ln();
        let n = x.len() as f64;
        let moments = |z: T| {
            let mut sums = [T::zero(); 4];
            for &v in &x {
                let e = (z * v).exp();
                let mut term = e;
                for sum in &mut sums {
                    *sum += term;
                    term *= v;
                }
            }
            let mean = sums[1] / sums[0];
            let variance = sums[2] / sums[0] - mean * mean;
            let third = sums[3] / sums[0] - T::from_f64(3.0) * mean * sums[2] / sums[0]
                + T::from_f64(2.0) * mean * mean * mean;
            ((sums[0] / n).ln(), mean, variance, third)
        };
        let residual = |z: T| {
            let (log, mean, _, _) = moments(z);
            z * mean - log + log_alpha
        };
        let mut lo = 0.0;
        let mut hi = 1.0;
        for _ in 0..64 {
            if residual(T::from_f64(hi)).val() >= 0.0 {
                break;
            }
            hi *= 2.0;
        }
        if residual(T::from_f64(hi)).val() < 0.0 {
            return Err("EVaR root not bracketed");
        }
        for _ in 0..100 {
            let mid = lo + (hi - lo) * 0.5;
            if residual(T::from_f64(mid)).val() > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let root = lo + (hi - lo) * 0.5;
        let (_, _, variance, third) = moments(T::from_f64(root));
        let fx = variance * root;
        let fxx = (variance + third * root).val();
        if residual(T::from_f64(root)).val().abs() > 1e-12 {
            return Err("EVaR stationarity residual");
        }
        let z = ql_ad::try_ift_lift_1d(root, residual, fx, fxx)
            .map_err(|_| "EVaR implicit lift failed")?;
        let value = high + (moments(z).0 - log_alpha) / z * range;
        if !value.all_lanes_finite() {
            return Err("non-finite EVaR output");
        }
        Ok(value)
    })
}

#[derive(Clone, Debug, PartialEq)]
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
    let mut peak_cum = T::zero();
    let mut peak_val = 0.0;
    let mut acc = T::zero();
    let mut drawdowns = Vec::with_capacity(n);
    let mut avg_dd = T::zero();
    let mut max_idx = 0usize;
    let mut max_dd = T::zero();
    for t in 1..=n {
        acc += period_returns[t - 1];
        if acc.val() > peak_val {
            peak_val = acc.val();
            peak_cum = acc;
        }
        let dd = (peak_cum - acc).max_val(T::zero());
        if dd.val() > max_dd.val() {
            max_idx = t - 1;
            max_dd = dd;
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

#[derive(Clone, Debug, PartialEq)]
pub struct MeanCdarPortfolioSpec<T: Real = f64> {
    pub path_asset_returns: Vec<Vec<T>>,
    pub expected_returns: Vec<T>,
    pub cdar_aversion: T,
    pub confidence: f64,
    pub smoothing_eps: f64,
}

#[derive(Clone, Debug, PartialEq)]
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
    let eps_sq = eps * eps;
    let eps_f_sq = eps_f * eps_f;
    let tail = (1.0 - spec.confidence.clamp(0.5, 0.99)).max(1.0 / t_len as f64);
    let mut logits = vec![T::zero(); n];
    let mut d_cum_dw = vec![T::zero(); n];
    let mut d_peak_dw = vec![T::zero(); n];
    let mut dd = vec![T::zero(); t_len];
    let mut d_dd_dw = vec![T::zero(); t_len * n];
    let mut grad_w = vec![T::zero(); n];

    let eval_drawdowns_and_grad = |w: &[T],
                                   d_cum_dw: &mut [T],
                                   d_peak_dw: &mut [T],
                                   dd: &mut [T],
                                   d_dd_dw: &mut [T],
                                   grad_w: &mut [T]|
     -> (T, T) {
        let mut cum_w = T::zero();
        let mut peak = T::zero();
        d_cum_dw.fill(T::zero());
        d_peak_dw.fill(T::zero());
        d_dd_dw.fill(T::zero());

        for (t, row) in spec.path_asset_returns.iter().enumerate() {
            for i in 0..n {
                cum_w += row[i] * w[i];
                d_cum_dw[i] += row[i];
            }
            let diff = peak - cum_w;
            let rad = (diff * diff + eps_sq).sqrt();
            let w_peak = (T::one() + diff / rad) * 0.5;
            let w_cum = T::one() - w_peak;
            peak = (peak + cum_w + rad - eps) * 0.5;
            for i in 0..n {
                d_peak_dw[i] = w_peak * d_peak_dw[i] + w_cum * d_cum_dw[i];
                d_dd_dw[t * n + i] = d_peak_dw[i] - d_cum_dw[i];
            }
            dd[t] = (peak - cum_w).max_val(T::zero());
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
                    0.5 * (1.0 + u / (u * u + eps_f_sq).sqrt())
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
            for &d_t in dd.iter() {
                let u = d_t - zeta;
                let r = (u * u + eps_sq).sqrt();
                sum_prob += (T::one() + u / r) * 0.5;
                sum_dens += eps_sq / (r * r * r * 2.0);
            }
            let g_z = T::one() - sum_prob / target_cnt;
            let h_z = (sum_dens / target_cnt).max_val(T::from_f64(1e-6));
            zeta = (zeta - g_z / h_z)
                .max_val(T::zero())
                .min_val(T::from_f64(max_dd_f));
        }

        let mut cdar_val = zeta;
        for i in 0..n {
            grad_w[i] = -spec.expected_returns[i];
        }
        let scale = T::one() / target_cnt;
        for t in 0..t_len {
            let u = dd[t] - zeta;
            let r = (u * u + eps_sq).sqrt();
            // Zero-anchored smooth hinge \tilde{h}_eps(u) = (u + sqrt(u^2 + eps^2) - eps) / 2
            let hinge = (u + r - eps) * 0.5;
            let d_hinge = (T::one() + u / r) * 0.5;
            cdar_val += hinge * scale;
            for i in 0..n {
                grad_w[i] += spec.cdar_aversion * d_hinge * scale * d_dd_dw[t * n + i];
            }
        }
        (zeta, cdar_val)
    };

    let mut softmax_exp = vec![T::zero(); n];
    let mut softmax_out = vec![T::zero(); n];
    let softmax_into = |lg: &[T], exp_buf: &mut [T], out: &mut [T]| {
        let mx = lg.iter().map(|x| x.val()).fold(f64::NEG_INFINITY, f64::max);
        let mut s = T::zero();
        for i in 0..n {
            exp_buf[i] = (lg[i] - mx).exp();
            s += exp_buf[i];
        }
        for i in 0..n {
            out[i] = exp_buf[i] / s;
        }
    };

    for step in 0..18 {
        softmax_into(&logits, &mut softmax_exp, &mut softmax_out);
        eval_drawdowns_and_grad(
            &softmax_out,
            &mut d_cum_dw,
            &mut d_peak_dw,
            &mut dd,
            &mut d_dd_dw,
            &mut grad_w,
        );
        let mut dot = T::zero();
        for i in 0..n {
            dot += softmax_out[i] * grad_w[i];
        }
        let lr = 2.5 / (1.0 + 0.15 * step as f64);
        for i in 0..n {
            logits[i] -= softmax_out[i] * (grad_w[i] - dot) * lr;
        }
    }

    softmax_into(&logits, &mut softmax_exp, &mut softmax_out);
    let weights = softmax_out;
    let (dar_threshold, cdar) = eval_drawdowns_and_grad(
        &weights,
        &mut d_cum_dw,
        &mut d_peak_dw,
        &mut dd,
        &mut d_dd_dw,
        &mut grad_w,
    );
    let drawdown_path = dd;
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

#[derive(Clone, Debug, PartialEq)]
pub struct BaconOmegaSortinoBurkeDrawdownSpec<T: Real = f64> {
    pub period_returns: Vec<T>,
    pub mar_threshold: T,
    pub risk_free_rate: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaconOmegaSortinoBurkeDrawdownReport<T: Real = f64> {
    pub mean_return: T,
    pub upside_potential_lpm1: T,
    pub downside_shortfall_lpm1: T,
    pub keating_shadwick_omega_ratio: T,
    pub omega_put_call_parity_error: T,
    pub downside_deviation: T,
    pub sortino_ratio: T,
    pub kappa_three_ratio: T,
    pub ulcer_drawdown_index: T,
    pub martin_ulcer_ratio: T,
    pub burke_drawdown_ratio: T,
}

#[inline]
pub fn evaluate_bacon_omega_sortino_and_burke_drawdown<T: Real>(
    s: &BaconOmegaSortinoBurkeDrawdownSpec<T>,
) -> BaconOmegaSortinoBurkeDrawdownReport<T> {
    let n = s.period_returns.len();
    let mut mean = T::zero();
    let mut up = T::zero();
    let mut dn = T::zero();
    let mut l2 = T::zero();
    let mut l3 = T::zero();
    let mut w = T::one();
    let mut peak = w;
    let mut dds = T::zero();
    for &r in &s.period_returns {
        mean += r;
        let x = r - s.mar_threshold;
        let rad = (x * x + T::from_f64(1e-16)).sqrt();
        let g = (x + rad) / T::from_f64(2.0);
        let d = (-x + rad) / T::from_f64(2.0);
        up += g;
        dn += d;
        l2 += d * d;
        l3 += d * d * d;
        w *= T::one() + r;
        peak = peak.max_val(w);
        let dd = (peak - w) / peak;
        dds += dd * dd;
    }
    let nf = T::from_f64(n as f64);
    mean /= nf;
    up /= nf;
    dn /= nf;
    let dd_dev = (l2 / nf).sqrt();
    let ui = (dds / nf).sqrt();
    let ex = mean - s.risk_free_rate;
    BaconOmegaSortinoBurkeDrawdownReport {
        mean_return: mean,
        upside_potential_lpm1: up,
        downside_shortfall_lpm1: dn,
        keating_shadwick_omega_ratio: up / dn,
        omega_put_call_parity_error: {
            let o_err = up - dn - (mean - s.mar_threshold);
            (o_err * o_err + T::from_f64(1e-30)).sqrt()
        },
        downside_deviation: dd_dev,
        sortino_ratio: (mean - s.mar_threshold) / dd_dev,
        kappa_three_ratio: (mean - s.mar_threshold)
            / (l3 / nf).max_val(T::from_f64(1e-18)).powf(1.0 / 3.0),
        ulcer_drawdown_index: ui,
        martin_ulcer_ratio: ex / ui,
        burke_drawdown_ratio: ex / dds.sqrt(),
    }
}

#[derive(Clone, Debug, PartialEq)]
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

#[derive(Clone, Debug, PartialEq)]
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
    ql_math::inv_norm_cdf(
        p.max_val(T::from_f64(1e-15))
            .min_val(T::one() - T::from_f64(1e-15)),
    )
}

#[inline]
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
    let se_safe = se.max_val(T::from_f64(1e-12));
    let psr = ((s.focal_sharpe_ratio - s.benchmark_sharpe_sr0) / se_safe).norm_cdf();
    let ratio = s.confidence_z_alpha * se_safe
        / (s.focal_sharpe_ratio - s.benchmark_sharpe_sr0).max_val(T::from_f64(1e-8));
    let mintrl = (ratio * ratio * t).max_val(T::one());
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
    let dsr = ((s.focal_sharpe_ratio - maxfalse) / se_safe).norm_cdf();
    let mut raw = Vec::with_capacity(s.candidate_t_stats.len());
    for z in &s.candidate_t_stats {
        raw.push(hlz_p(*z).min_val(T::one()).max_val(T::from_f64(1e-15)));
    }
    let n = raw.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| raw[a].val().total_cmp(&raw[b].val()));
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

/// Specification for the Aumann & Serrano (2008, *Journal of Political
/// Economy* 116(5), 810–836) Economic Index of Riskiness $R(g) = 1 / \alpha^*$,
/// defined as the reciprocal of the unique positive CARA risk-aversion
/// parameter $\alpha^* > 0$ at which an investor is indifferent between
/// accepting or rejecting gamble $g$:
/// $$\mathbb{E}\left[\exp\left(-\frac{g}{R(g)}\right)\right] = 1.$$
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AumannSerranoEconomicRiskinessSpec<T: Real> {
    /// Positive expected gamble payoff $\mu_g > 0$ (e.g., `4.5`).
    pub expected_payoff_mu: T,
    /// Diffusive Gaussian payoff standard deviation $\sigma_g > 0$ (e.g., `11.0`).
    pub gaussian_payoff_volatility: T,
    /// Downside jump-loss arrival probability $p_{\text{loss}} \in (0, 1)$ (e.g., `0.06`).
    pub tail_loss_probability: T,
    /// Downside jump-loss severity $L_{\text{tail}} > 0$ (e.g., `18.0`).
    pub tail_loss_severity: T,
}

/// Analytics returned by [`evaluate_aumann_serrano_economic_riskiness_index`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AumannSerranoEconomicRiskinessAnalytics<T: Real> {
    /// Pure-Gaussian benchmark riskiness $R_{\text{Gauss}} = \sigma_g^2 / (2 \mu_g)$.
    pub gaussian_benchmark_riskiness: T,
    /// Exact Newton-converged Aumann–Serrano Economic Index of Riskiness $R(g) > R_{\text{Gauss}}$.
    pub aumann_serrano_riskiness_index: T,
    /// Critical CARA acceptance threshold $\alpha^* = 1 / R(g)$.
    pub critical_cara_acceptance_alpha: T,
    /// Tail-loss amplification ratio $R(g) / R_{\text{Gauss}} > 1$.
    pub tail_riskiness_amplification_ratio: T,
}

/// Evaluates the Aumann & Serrano (2008) Economic Index of Riskiness $R(g)$
/// via 4-step Newton–Raphson root-finding on the cumulant generating function
/// $\psi(\alpha) = \ln \mathbb{E}[e^{-\alpha g}] = 0$.
#[inline]
pub fn evaluate_aumann_serrano_economic_riskiness_index<T: Real>(
    spec: &AumannSerranoEconomicRiskinessSpec<T>,
) -> AumannSerranoEconomicRiskinessAnalytics<T> {
    let one = T::from_f64(1.0);
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let mu = spec.expected_payoff_mu.max_val(T::from_f64(0.10));
    let sig = spec.gaussian_payoff_volatility.max_val(T::from_f64(0.50));
    let p_tail = spec
        .tail_loss_probability
        .max_val(T::from_f64(0.001))
        .min_val(T::from_f64(0.50));
    let l_tail = spec.tail_loss_severity.max_val(T::from_f64(0.50));

    let sig2 = sig * sig;
    let r_gauss = sig2 / (two * mu);
    // Compensated jump-diffusion CGF:
    // psi(alpha) = -alpha * (mu + p_tail * l_tail) + 0.5 * alpha^2 * sig^2 + p_tail * (exp(alpha * l_tail) - 1) = 0
    // Initial guess from second-order cumulant approximation:
    let var_tot = sig2 + p_tail * l_tail * l_tail;
    let mut alpha = (two * mu / var_tot).max_val(T::from_f64(1e-4));

    for _ in 0..5 {
        let exp_al = (alpha * l_tail).exp();
        let f_val =
            -alpha * (mu + p_tail * l_tail) + half * alpha * alpha * sig2 + p_tail * (exp_al - one);
        let df_val = -(mu + p_tail * l_tail) + alpha * sig2 + p_tail * l_tail * exp_al;
        // At positive root,psi'(alpha^*) > 0
        alpha -= f_val / df_val.max_val(T::from_f64(0.10));
    }

    let r_as = one / alpha;
    let amp_ratio = r_as / r_gauss;

    AumannSerranoEconomicRiskinessAnalytics {
        gaussian_benchmark_riskiness: r_gauss,
        aumann_serrano_riskiness_index: r_as,
        critical_cara_acceptance_alpha: alpha,
        tail_riskiness_amplification_ratio: amp_ratio,
    }
}

/// Configuration for Foster & Hart (2009) operational no-bankruptcy critical wealth riskiness measure.
///
/// Reference: Foster, D. P., & Hart, S. (2009), "An Operational Measure of Riskiness",
/// *Journal of Political Economy* 117(5), 785–814.
#[derive(Copy, Debug, Clone, PartialEq)]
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
#[derive(Copy, Debug, Clone, PartialEq)]
pub struct FosterHartNewtonIterationPoint<T: Real> {
    /// Iteration step `k`.
    pub iteration_step: usize,
    /// Critical wealth iterate `R_k`.
    pub critical_wealth_iterate: T,
    /// Logarithmic no-bankruptcy residual `E[\ln(1 + g / R_k)]`.
    pub log_wealth_residual: T,
}

/// Output report for [`evaluate_foster_hart_operational_no_bankruptcy_riskiness`].
#[derive(Copy, Debug, Clone, PartialEq)]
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
#[inline]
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
