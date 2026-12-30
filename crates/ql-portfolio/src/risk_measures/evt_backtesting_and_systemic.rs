//! EVT/POT, VaR/ES backtesting, systemic risk measures, and distributionally robust/dynamic VaR bounds.

use crate::execution::positive_or;
use ql_ad::Real;

#[derive(Clone, Debug, PartialEq)]
pub struct McNeilEmbrechtsPotGpdBacktestSpec<T: Real = f64> {
    pub historical_losses: Vec<T>,
    pub threshold_u: T,
    pub confidence_alpha: T,
    pub spectral_risk_aversion_k: T,
    pub backtest_var_threshold: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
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

/// Hosking–Wallis unbiased PWM fit for sorted strict exceedances.
/// L1 = L2 + 2 M1. Positive spacings keep L2 accurate for tightly clustered data.
fn fit_pot<T: Real>(losses: &[T], u: T) -> Option<(T, T, T)> {
    let last = losses.last()?.val();
    if losses.len() < 2 || last == losses[0].val() {
        return None;
    }
    let n = losses.len() as f64;
    let scale = ql_ad::scalbn_bits(1., ql_ad::frexp_bits(last.abs().max(u.val().abs())).1 - 1);
    let u = u / scale;
    let mut previous = losses[0] / scale;
    let mut m1 = T::zero();
    let mut l2 = T::zero();
    for (j, loss) in losses.iter().enumerate().skip(1) {
        let j = j as f64;
        let current = *loss / scale;
        m1 += (previous - u) * (n - j);
        l2 += (current - previous) * (j * (n - j));
        previous = current;
    }
    let mean = (l2 + m1 * 2.) / (n * (n - 1.));
    let one_minus_xi = (m1 * 2.) / l2;
    Some((
        T::one() - one_minus_xi,
        mean * one_minus_xi * scale,
        mean * scale,
    ))
}

// Conditional GPD quantile. The exponential limit at xi = 0 includes both derivatives.
pub(super) fn gpd_quantile<T: Real>(u: T, beta: T, xi: T, log_ratio: T) -> T {
    u + beta * (log_ratio * ql_math::ou_moments::decay_ratio(-xi * log_ratio))
}

pub(super) fn gpd_tail<T: Real>(u: T, beta: T, xi: T, log_ratio: T) -> (T, T) {
    if !beta.val().is_finite()
        || beta.val() <= 0.
        || !xi.val().is_finite()
        || !log_ratio.val().is_finite()
        || log_ratio.val() < 0.
    {
        return (T::from_f64(f64::NAN), T::from_f64(f64::NAN));
    }
    let var = gpd_quantile(u, beta, xi, log_ratio);
    let es = if xi.val() < 1. {
        var + (beta / (T::one() - xi)) * (xi * log_ratio).exp()
    } else {
        T::from_f64(f64::INFINITY)
    };
    (var, es)
}

fn exponential_spectrum<T: Real>(sorted: &[T], k: T) -> T {
    use ql_math::ou_moments::decay_ratio;
    let n = sorted.len() as f64;
    let reverse = k.val() < 0.;
    let rate = if reverse { -k } else { k };
    // Integrate over each rank bin, anchoring the largest weight at exponent zero.
    let peak = decay_ratio(rate / n) / decay_ratio(rate) / n;
    let mut risk = T::zero();
    for (i, &x) in sorted.iter().enumerate() {
        let rank = if reverse { i } else { sorted.len() - 1 - i };
        risk += (peak * (-rate * (rank as f64 / n)).exp()) * x;
    }
    risk
}

/// Fit the two-parameter GPD to losses strictly above the threshold. For negative shape
/// the fitted upper endpoint is `u - beta / xi`. The unadjusted PWM fit can place that
/// endpoint below an observed loss. The first moment exists for `xi < 1`.
///
/// Fewer than two distinct excesses give NaN fit and tail fields. A confidence below
/// the empirical threshold CDF gives NaN VaR and ES. Spectrum and coverage are independent
/// of the fit. Kupiec uses every observation. Christoffersen conditions
/// on the first observation in both likelihoods and uses adjacent pairs.
#[inline]
pub fn evaluate_mcneil_embrechts_pot_gpd_and_christoffersen_backtest<T: Real>(
    s: &McNeilEmbrechtsPotGpdBacktestSpec<T>,
) -> McNeilEmbrechtsPotGpdBacktestReport<T> {
    use crate::market_risk_backtest::{exception_counts, independence_lr, kupiec_lr};
    let missing = T::from_f64(f64::NAN);
    let mut sorted = s.historical_losses.clone();
    sorted.sort_by(|a, b| a.val().total_cmp(&b.val()));
    let n = sorted.len();
    let valid_sample = n > 0 && sorted.iter().all(|x| x.val().is_finite());
    let start = if valid_sample && s.threshold_u.val().is_finite() {
        sorted.partition_point(|x| x.val() <= s.threshold_u.val())
    } else {
        n
    };
    let alpha = s.confidence_alpha;
    let valid_alpha = alpha.val() > 0. && alpha.val() < 1.;
    let fit = fit_pot(&sorted[start..], s.threshold_u);
    let (xi, beta, mean) = fit.unwrap_or((missing, missing, missing));
    let (var, es) = if fit.is_some() && valid_alpha && alpha.val() >= start as f64 / n as f64 {
        let pu = (n - start) as f64 / n as f64;
        let l = T::from_f64(pu.ln()) - (-alpha).ln_1p();
        let l = if alpha.val() == start as f64 / n as f64 {
            l - l.val()
        } else {
            l
        };
        let var = gpd_quantile(s.threshold_u, beta, xi, l);
        // Keep the fitted mean even if a heavy tail rounds xi to one.
        (var, var + mean * (xi * l).exp())
    } else {
        (missing, missing)
    };
    let spec = if valid_sample && s.spectral_risk_aversion_k.val().is_finite() {
        exponential_spectrum(&sorted, s.spectral_risk_aversion_k)
    } else {
        missing
    };
    let (counts, kupiec, ind, cc) = if valid_sample && s.backtest_var_threshold.val().is_finite() {
        let (hits, counts) = exception_counts(
            s.historical_losses
                .iter()
                .map(|x| x.val() > s.backtest_var_threshold.val()),
        );
        let ind = T::from_f64(independence_lr(counts.map(|x| x as f64)));
        let (lr, cc) = if valid_alpha {
            let transitions = kupiec_lr(n - 1, counts[1] + counts[3], alpha);
            (kupiec_lr(n, hits, alpha), transitions + ind)
        } else {
            (missing, missing)
        };
        (counts, lr, ind, cc)
    } else {
        ([0; 4], missing, missing, missing)
    };
    McNeilEmbrechtsPotGpdBacktestReport {
        exceedance_count: n - start,
        fitted_gpd_xi: xi,
        fitted_gpd_beta: beta,
        pot_gpd_var: var,
        pot_gpd_expected_shortfall: es,
        spectral_risk_measure: spec,
        kupiec_lr_uc: kupiec,
        christoffersen_lr_ind: ind,
        christoffersen_lr_cc: cc,
        transition_counts_n00_n01_n10_n11: counts,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChristoffersenBouchaudVarBacktestAndCumulantSpec<T: Real = f64> {
    /// Number of classified transitions, equal to the sum of the four counts.
    /// The initial state precedes these forecasts.
    pub total_days_t: usize,
    pub count_n00: T,
    pub count_n01: T,
    pub count_n10: T,
    pub count_n11: T,
    pub var_tail_probability_p: T,
    pub portfolio_mean_loss: T,
    pub portfolio_std_loss: T,
    pub loss_skewness_gamma1: T,
    pub loss_excess_kurtosis_gamma2: T,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChristoffersenBouchaudVarBacktestAndCumulantReport<T: Real = f64> {
    pub empirical_hit_rate: T,
    pub transition_prob_pi01: T,
    pub transition_prob_pi11: T,
    pub kupiec_unconditional_lr_uc: T,
    pub christoffersen_independence_lr_ind: T,
    pub christoffersen_conditional_coverage_lr_cc: T,
    pub lr_decomposition_identity_error: T,
    pub gaussian_var: T,
    pub cornish_fisher_var: T,
    pub gram_charlier_expected_shortfall: T,
}

/// The quantile and tail-mean approximations keep skewness, excess
/// kurtosis and squared skewness terms in the same expansion. Integrate
/// the quantile adjustment over the tail for expected shortfall.
#[inline]
pub fn evaluate_christoffersen_bouchaud_var_backtest_and_cumulant_es<T: Real>(
    s: &ChristoffersenBouchaudVarBacktestAndCumulantSpec<T>,
) -> ChristoffersenBouchaudVarBacktestAndCumulantReport<T> {
    let p = if s.var_tail_probability_p.val() > 0. && s.var_tail_probability_p.val() < 1. {
        s.var_tail_probability_p
    } else {
        T::from_f64(f64::NAN)
    };
    let hits = s.count_n01 + s.count_n11;
    let misses = s.count_n00 + s.count_n10;
    let rate = |k: T, total: T| {
        if total.val() == 0. {
            T::zero()
        } else {
            k / total
        }
    };
    let hit = rate(hits, hits + misses);
    let pi01 = rate(s.count_n01, s.count_n00 + s.count_n01);
    let pi11 = rate(s.count_n11, s.count_n10 + s.count_n11);
    let counts = [s.count_n00, s.count_n01, s.count_n10, s.count_n11];
    let valid_counts = counts.iter().all(|c| c.all_lanes_finite() && c.val() >= 0.);
    let missing = T::from_f64(f64::NAN);
    let lr_uc =
        if valid_counts && s.total_days_t > 0 && (hits + misses).val() == s.total_days_t as f64 {
            crate::market_risk_backtest::coverage_lr(hits, misses, p, T::one() - p)
        } else {
            missing
        };
    let lr_ind = if valid_counts {
        crate::market_risk_backtest::independence_lr(counts)
    } else {
        missing
    };
    let cc = lr_uc + lr_ind;
    let z = -ql_math::inv_norm_cdf(p);
    let gaussian = s.portfolio_mean_loss + s.portfolio_std_loss * z;
    use super::coherent_spectral_and_expectiles::{
        cornish_fisher_es_factor, cornish_fisher_quantile,
    };
    let skew = -s.loss_skewness_gamma1;
    let kurt = s.loss_excess_kurtosis_gamma2;
    let cf = s.portfolio_mean_loss + s.portfolio_std_loss * cornish_fisher_quantile(z, skew, kurt);
    let es = s.portfolio_mean_loss
        + s.portfolio_std_loss * (z.norm_pdf() / p) * cornish_fisher_es_factor(z, skew, kurt);
    ChristoffersenBouchaudVarBacktestAndCumulantReport {
        empirical_hit_rate: hit,
        transition_prob_pi01: pi01,
        transition_prob_pi11: pi11,
        kupiec_unconditional_lr_uc: lr_uc,
        christoffersen_independence_lr_ind: lr_ind,
        christoffersen_conditional_coverage_lr_cc: cc,
        lr_decomposition_identity_error: cc - lr_uc - lr_ind,
        gaussian_var: gaussian,
        cornish_fisher_var: cf,
        gram_charlier_expected_shortfall: es,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EmbrechtsHillPickandsSubexponentialSpec<T: Real = f64> {
    pub loss_samples: Vec<T>,
    pub tail_order_k: usize,
    pub extreme_tail_prob: T,
    pub portfolio_positions_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmbrechtsHillPickandsSubexponentialReport<T: Real = f64> {
    pub hill_xi_tail_index: T,
    pub hill_alpha_pareto_exponent: T,
    pub pickands_xi_tail_index: T,
    pub hill_asymptotic_std_error: T,
    pub weissman_extreme_var: T,
    pub weissman_extreme_es: T,
    /// Asymptotic quantile of the sum divided by one marginal quantile, m^ξ.
    pub subexponential_sum_to_single_tail_multiplier: T,
    /// Asymptotic VaR divided by the sum of m standalone VaRs, m^(ξ−1).
    pub superadditive_var_excess_ratio: T,
}

fn hill_pickands<T: Real>(
    s: &EmbrechtsHillPickandsSubexponentialSpec<T>,
) -> Result<EmbrechtsHillPickandsSubexponentialReport<T>, &'static str> {
    let k = s.tail_order_k;
    let i4 = k.checked_mul(4).ok_or("tail_order_k overflow")?;
    if k == 0 || s.loss_samples.len() < i4 || s.portfolio_positions_count == 0 {
        return Err("invalid Embrechts-Hill-Pickands tail specification");
    }
    let p = s.extreme_tail_prob;
    let fraction = k as f64 / s.loss_samples.len() as f64;
    if !p.all_lanes_finite() || s.loss_samples.iter().any(|v| !v.all_lanes_finite()) {
        return Err("non-finite Embrechts-Hill-Pickands input");
    }
    if p.val() <= 0. || p.val() > fraction {
        return Err("Weissman probability must lie in (0, k/n]");
    }
    let mut x = s.loss_samples.clone();
    x.sort_by(|a, b| b.val().total_cmp(&a.val()));
    let threshold = x[k];
    let mid = x[2 * k - 1];
    let upper = x[k - 1] - mid;
    let lower = mid - x[i4 - 1];
    if threshold.val() <= 0. || upper.val() <= 0. || lower.val() <= 0. {
        return Err("Hill threshold and Pickands spacings must be positive");
    }
    let mut sum_log = T::zero();
    for &value in &x[..k] {
        sum_log += if (value.val() / threshold.val()).is_finite() {
            ((value - threshold) / threshold).ln_1p()
        } else {
            value.ln() - threshold.ln()
        };
    }
    let xi = sum_log / k as f64;
    if xi.val() <= 0. {
        return Err("Hill tail index must be positive");
    }
    let ratio = upper.val() / lower.val();
    let pick = if ratio.is_normal() {
        (upper / lower).ln()
    } else {
        upper.ln() - lower.ln()
    } / std::f64::consts::LN_2;
    let growth = xi * (T::from_f64(fraction.ln()) - p.ln());
    let var = if growth.val() > f64::MAX.ln() {
        (threshold.ln() + growth).exp()
    } else {
        threshold * growth.exp()
    };
    let es = if xi.val() < 1. {
        var / (T::one() - xi)
    } else {
        T::from_f64(f64::INFINITY)
    };
    let m = T::from_f64(s.portfolio_positions_count as f64);
    let multiplier = m.pow(xi);
    Ok(EmbrechtsHillPickandsSubexponentialReport {
        hill_xi_tail_index: xi,
        hill_alpha_pareto_exponent: T::one() / xi,
        pickands_xi_tail_index: pick,
        hill_asymptotic_std_error: xi / (k as f64).sqrt(),
        weissman_extreme_var: var,
        weissman_extreme_es: es,
        subexponential_sum_to_single_tail_multiplier: multiplier,
        superadditive_var_excess_ratio: multiplier / m,
    })
}

/// Checked Hill, Pickands and Weissman estimates. The threshold is the (k+1)th
/// largest observation. The target tail probability must lie in (0, k/n].
/// A finite Pareto mean requires the estimated tail index to be below one.
/// The aggregation ratios assume iid regularly varying losses at high
/// confidence (Degen, Lambrigger & Segers, equation 1).
#[inline]
pub fn try_evaluate_embrechts_hill_pickands_and_subexponential_tail<T: Real>(
    s: &EmbrechtsHillPickandsSubexponentialSpec<T>,
) -> Result<EmbrechtsHillPickandsSubexponentialReport<T>, &'static str> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let r = hill_pickands(s)?;
        if r.hill_xi_tail_index.val() >= 1. {
            return Err("the fitted Pareto tail has infinite expected shortfall");
        }
        if [
            r.hill_xi_tail_index,
            r.hill_alpha_pareto_exponent,
            r.pickands_xi_tail_index,
            r.hill_asymptotic_std_error,
            r.weissman_extreme_var,
            r.weissman_extreme_es,
            r.subexponential_sum_to_single_tail_multiplier,
            r.superadditive_var_excess_ratio,
        ]
        .iter()
        .any(|v| !v.all_lanes_finite())
        {
            return Err("non-finite Embrechts-Hill-Pickands estimate");
        }
        Ok(r)
    })
}

/// Compatibility evaluator. Invalid inputs give the zero report. If the Pareto
/// mean diverges the ES field is positive infinity and the other estimates remain available.
#[inline]
pub fn evaluate_embrechts_hill_pickands_and_subexponential_tail<T: Real>(
    s: &EmbrechtsHillPickandsSubexponentialSpec<T>,
) -> EmbrechtsHillPickandsSubexponentialReport<T> {
    ql_ad::TapeScope::rollback_on_err(|| hill_pickands(s)).unwrap_or_else(|_| {
        EmbrechtsHillPickandsSubexponentialReport {
            hill_xi_tail_index: T::zero(),
            hill_alpha_pareto_exponent: T::zero(),
            pickands_xi_tail_index: T::zero(),
            hill_asymptotic_std_error: T::zero(),
            weissman_extreme_var: T::zero(),
            weissman_extreme_es: T::zero(),
            subexponential_sum_to_single_tail_multiplier: T::zero(),
            superadditive_var_excess_ratio: T::zero(),
        }
    })
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BouchaudPottersCumulantSmileSpec<T: Real = f64> {
    /// Return standard deviation over one step of the horizon.
    pub single_period_vol: T,
    pub single_period_skewness: T,
    /// Full excess kurtosis of one return, including contemporaneous variation.
    pub single_period_excess_kurtosis: T,
    /// Covariance amplitude C₂(0) for exponentially decaying squared-return dependence.
    pub vol_of_vol_kurtosis_component: T,
    /// Exponential decay time in steps. Zero means no serial dependence.
    pub vol_decorrelation_steps: T,
    /// Number of steps in the return horizon, at least one.
    pub horizon_steps_n: T,
    pub log_moneyness: T,
    pub confidence_z: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BouchaudPottersCumulantSmileReport<T: Real = f64> {
    pub horizon_skewness_k3: T,
    pub iid_clt_kurtosis_k4: T,
    pub bouchaud_potters_persistent_kurtosis_k4: T,
    /// Ratio to iid excess kurtosis, with IEEE division at zero.
    pub kurtosis_persistence_amplification: T,
    /// At-the-money implied volatility minus the single-period volatility.
    pub atm_implied_vol_kurtosis_shift: T,
    pub cumulant_smile_implied_vol: T,
    pub naive_sqrt_t_gaussian_var: T,
    pub bouchaud_potters_non_gaussian_var: T,
    pub sqrt_time_var_underestimation_ratio: T,
}

// Sum (n−j) exp(−j/τ) for j=1..n−1, divided by n². At slow decay
// use the second exponential moment to cancel the common constant term.
fn lagged_volatility_pairs<T: Real>(n: T, tau: T) -> T {
    use ql_math::ou_moments::{decay_moment2, decay_ratio};
    if tau.val() < 0. || !tau.all_lanes_finite() {
        return T::from_f64(f64::NAN);
    }
    if tau.val() == 0. || (-1. / tau.val()).exp() == 0. {
        return T::zero();
    }
    let x = T::one() / tau;
    let r = (-x).exp();
    if x.val() <= 0.5 {
        let scale = decay_ratio(x);
        r * (decay_moment2(n * x) - decay_moment2(x) / n) / (scale * scale)
    } else {
        let denom = -(-x).exp_m1() * n;
        r * (T::one() + (-n * x).exp_m1() / denom) / denom
    }
}

/// Bouchaud (1998), equations (7) and (17), with exponential serial
/// dependence and a first-order skew term. Count only distinct time
/// pairs. The geometric sum extends continuously to fractional horizons.
pub fn evaluate_bouchaud_potters_power_law_cumulant_and_smile_scaling<T: Real>(
    s: &BouchaudPottersCumulantSmileSpec<T>,
) -> BouchaudPottersCumulantSmileReport<T> {
    use super::coherent_spectral_and_expectiles::cornish_fisher_quantile;
    let n = if s.horizon_steps_n.val() >= 1. && s.horizon_steps_n.all_lanes_finite() {
        s.horizon_steps_n
    } else {
        T::from_f64(f64::NAN)
    };
    let sigma = s.single_period_vol;
    let root = n.sqrt();
    let k3 = s.single_period_skewness / root;
    let iid = s.single_period_excess_kurtosis / n;
    let pairs = lagged_volatility_pairs(n, s.vol_decorrelation_steps);
    let persistent = iid + s.vol_of_vol_kurtosis_component * pairs * 6.;
    let horizon_vol = sigma * root;
    let m = s.log_moneyness / horizon_vol;
    let smile = sigma * (T::one() + k3 * m / 6. + persistent * ((m * m - 1.) / 24.));
    let z = s.confidence_z;
    let cf = cornish_fisher_quantile(z, k3, persistent);
    BouchaudPottersCumulantSmileReport {
        horizon_skewness_k3: k3,
        iid_clt_kurtosis_k4: iid,
        bouchaud_potters_persistent_kurtosis_k4: persistent,
        kurtosis_persistence_amplification: persistent / iid,
        atm_implied_vol_kurtosis_shift: -sigma * (persistent / 24.),
        cumulant_smile_implied_vol: smile,
        naive_sqrt_t_gaussian_var: z * horizon_vol,
        bouchaud_potters_non_gaussian_var: cf * horizon_vol,
        sqrt_time_var_underestimation_ratio: cf / z,
    }
}

/// Input specification for the McNeil & Frey (2000, *Journal of Empirical Finance* 7(3),
/// *"Estimation of Tail-Related Risk Measures for Heteroscedastic Financial Time Series"*)
/// two-stage GARCH-filtered Peaks-Over-Threshold (POT) Generalized Pareto conditional
/// $\text{VaR}$ and Expected Shortfall engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McNeilFreyConditionalEvtGarchRiskSpec<T: Real> {
    /// Conditional 1-step loss drift forecast $\mu_{t+1}$ (e.g., $0.0005$).
    pub conditional_loss_mean_mu: T,
    /// GARCH$(1,1)$ unconditional variance intercept $\omega > 0$ (e.g., $0.000012$).
    pub garch_omega: T,
    /// GARCH$(1,1)$ squared-shock reaction coefficient $\alpha_{\text{ARCH}} \times \epsilon_t^2$ (e.g., $0.00018$).
    pub garch_arch_shock_term: T,
    /// GARCH$(1,1)$ lagged conditional variance term $\beta_{\text{GARCH}} \times \sigma_t^2$ (e.g., $0.00022$).
    pub garch_lagged_variance_term: T,
    /// Standardized residual POT threshold $u_z > 0$ (e.g., $1.65$).
    pub standardized_pot_threshold_u: T,
    /// Tail exceedance fraction $p_u = N_u / n \in (1 - q, 1)$ above $u_z$ (e.g., $0.060$).
    pub threshold_exceedance_rate_pu: T,
    /// Shape of the residual tail. Zero gives an exponential tail, negative
    /// shapes give finite upper endpoints and shapes at least one give infinite ES.
    pub gpd_shape_index_xi: T,
    /// GPD scale parameter $\beta_{\text{GPD}} > 0$ on standardized residuals (e.g., $0.52$).
    pub gpd_scale_beta: T,
}

/// Analytics returned by [`evaluate_mcneil_frey_garch_filtered_evt_pot_tail_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct McNeilFreyConditionalEvtGarchRiskAnalytics<T: Real> {
    /// 1-step-ahead GARCH conditional volatility forecast $\sigma_{t+1}$.
    pub conditional_garch_volatility: T,
    /// Standardized 99% EVT-POT innovation quantile $z_{0.99}$.
    pub standardized_evt_quantile_z: T,
    /// Dynamic conditional 99% Value-at-Risk $\text{VaR}_{t+1}^{0.99} = \mu_{t+1} + \sigma_{t+1} z_{0.99}$.
    pub conditional_evt_garch_var99: T,
    /// Dynamic conditional 99% Expected Shortfall $\text{ES}_{t+1}^{0.99} = \mu_{t+1} + \sigma_{t+1} s_{0.99}$.
    pub conditional_evt_garch_es99: T,
}

/// Evaluates the McNeil & Frey (2000, Eqs. 11–13) two-stage GARCH-EVT conditional tail
/// risk estimator at confidence level $q = 0.99$:
/// $$z_q = u_z + \frac{\beta_{\text{GPD}}}{\xi}\left(\left(\frac{1 - q}{p_u}\right)^{-\xi} - 1\right), \qquad s_q = \frac{z_q}{1 - \xi} + \frac{\beta_{\text{GPD}} - \xi u_z}{1 - \xi},$$
/// scaling standardized tail risk by the 1-step GARCH volatility $\sigma_{t+1} = \sqrt{\omega + \alpha\epsilon_t^2 + \beta\sigma_t^2}$.
#[inline(always)]
pub fn evaluate_mcneil_frey_garch_filtered_evt_pot_tail_risk<T: Real>(
    spec: &McNeilFreyConditionalEvtGarchRiskSpec<T>,
) -> McNeilFreyConditionalEvtGarchRiskAnalytics<T> {
    let sig_next =
        (spec.garch_omega + spec.garch_arch_shock_term + spec.garch_lagged_variance_term).sqrt();
    let u_z = spec.standardized_pot_threshold_u;
    let p_u = spec.threshold_exceedance_rate_pu;
    let xi = spec.gpd_shape_index_xi;
    let beta = spec.gpd_scale_beta;

    let (z_q, s_q) = if (0.01..=1.).contains(&p_u.val()) {
        gpd_tail(u_z, beta, xi, (p_u / 0.01).ln())
    } else {
        (T::from_f64(f64::NAN), T::from_f64(f64::NAN))
    };

    let var99 = spec.conditional_loss_mean_mu + sig_next * z_q;
    let es99 = spec.conditional_loss_mean_mu + sig_next * s_q;

    McNeilFreyConditionalEvtGarchRiskAnalytics {
        conditional_garch_volatility: sig_next,
        standardized_evt_quantile_z: z_q,
        conditional_evt_garch_var99: var99,
        conditional_evt_garch_es99: es99,
    }
}

/// Input specification for the Adrian & Brunnermeier (2016, *American Economic
/// Review* 106(7)) Conditional Value-at-Risk ($\text{CoVaR}$ & $\Delta\text{CoVaR}$)
/// Systemic Tail Spillover engine.
#[derive(Debug, Clone, Copy, PartialEq)]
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
    /// Optional scenario increment $\Delta\beta_q$ per unit of mismatch. Zero selects the Gaussian model.
    pub distress_quantile_slope_delta_beta: T,
    /// Nonnegative mismatch factor $M_i$, applied only to the scenario increment.
    pub leverage_maturity_mismatch_m: T,
    /// Tail quantile score $z_q > 0$ (e.g. $2.3263$ for $99\%$ quantile).
    pub tail_quantile_z_q: T,
}

/// Analytics returned by [`evaluate_adrian_brunnermeier_systemic_delta_covar`].
#[derive(Debug, Clone, Copy, PartialEq)]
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
///
/// On a loss scale, the Gaussian model gives ΔCoVaR = z ρ σ_sys
/// ([Adrian & Brunnermeier, Appendix B, eqs. 20–25](https://www.newyorkfed.org/medialibrary/media/research/staff_reports/sr348.pdf)).
/// The optional scenario adds M Δβ to the conditional slope. It leaves
/// standalone VaR and the median-state conditional distribution unchanged.
#[inline]
pub fn evaluate_adrian_brunnermeier_systemic_delta_covar<T: Real>(
    spec: &AdrianBrunnermeierSystemicCoVarSpec<T>,
) -> AdrianBrunnermeierSystemicCoVarAnalytics<T> {
    let one = T::one();
    let sig_i = positive_or(spec.institution_volatility_sigma_i, 1e-4);
    let sig_s = spec.system_volatility_sigma_s.max_val(T::zero());
    let rho = spec.normal_correlation_rho.max_val(-one).min_val(one);
    let m_i = spec.leverage_maturity_mismatch_m.max_val(T::zero());
    let zq = spec.tail_quantile_z_q;

    let var_i_q = sig_i.mul_add(zq, spec.institution_mean_loss_mu_i);
    let slope = spec.distress_quantile_slope_delta_beta;
    let beta_q = ql_math::scaled_math::mul_ratio(rho, sig_s, sig_i) + slope * m_i;
    let covar_median = spec.system_mean_loss_mu_s + sig_s * ((one - rho) * (one + rho)).sqrt() * zq;
    // Cancel σ_i in the Gaussian term before differentiation.
    let unit = ql_ad::ScaledJetCoeff::from_f64(1.);
    let delta_covar = T::sum_products(&[
        (unit, [rho, sig_s, zq, one]),
        (unit, [slope, m_i, sig_i, zq]),
    ]);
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Brownlees–Engle SRISK with an optional funding-run stress on debt.
/// The signed shortfall is k D (1+ψ) − (1−k) W (1−LRMES).
/// The conditional beta is multiplied by 1+θ on the crisis log return.
#[inline]
pub fn evaluate_brownlees_engle_srisk_capital_shortfall<T: Real>(
    spec: &BrownleesEngleSystemicSriskCapitalShortfallSpec<T>,
) -> BrownleesEngleSystemicSriskCapitalShortfallAnalytics<T> {
    let one = T::one();
    let d_debt = spec.book_value_of_debt_d.max_val(T::zero());
    let w_eq = positive_or(spec.market_value_of_equity_w, 0.1);
    let k_prud = spec
        .prudential_capital_ratio_k
        .max_val(T::zero())
        .min_val(one);
    let beta_dcc = spec.dynamic_conditional_beta_rho.max_val(T::zero());
    let c_crisis = spec
        .systemic_crisis_market_decline_c
        .max_val(T::zero())
        .min_val(one);
    let theta = spec
        .idiosyncratic_tail_amplification_theta
        .max_val(T::zero());
    let psi_run = spec.funding_run_haircut_psi.max_val(T::zero());

    let beta = beta_dcc * (one + theta);
    let (lrmes, w_stressed) = if c_crisis.val() == 1. {
        if beta.val() == 0. {
            (T::zero(), w_eq)
        } else {
            (one, T::zero())
        }
    } else {
        let log_ret = beta * (-c_crisis).ln_1p();
        (-log_ret.exp_m1(), w_eq * log_ret.exp())
    };
    let lev = one + d_debt / w_eq;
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
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcharyaPedersenPhilipponRichardsonSesAnalytics<T: Real> {
    /// Extrapolated systemic crisis equity loss fraction $k_{\text{EVT}} \cdot \text{MES}_{5\%}^i$.
    pub crisis_equity_loss_fraction: T,
    /// Systemic Expected Shortfall per unit of initial equity $\text{SES}^i / w_0^i$.
    pub normalized_ses_per_equity: T,
    /// Signed shortfall $\text{SES}^i = \mathbb{E}[z_{\text{req}} A_0^i - w_1^i \mid \text{crisis}]$.
    pub dollar_systemic_expected_shortfall_ses: T,
    /// Signed ex-ante Pigouvian systemic risk charge $\pi_{\text{crisis}} \tau_{\text{ext}} \text{SES}^i$.
    pub pigouvian_systemic_risk_tax: T,
}

/// Acharya, Pedersen, Philippon & Richardson (2017, Proposition 2) target
/// capital on initial assets. Here $\text{SES}/w_0 = z L_0 - 1 + k\,\text{MES}_{5\%}$
/// assumes $\Delta=0$ because the inputs omit distress and funding adjustments.
#[inline]
pub fn evaluate_acharya_pedersen_philippon_richardson_ses<T: Real>(
    spec: &AcharyaPedersenPhilipponRichardsonSesSpec<T>,
) -> AcharyaPedersenPhilipponRichardsonSesAnalytics<T> {
    let one = T::one();
    let w0 = spec.initial_equity_capital_w0.max_val(T::zero());
    let l0 = spec.quasi_market_leverage_ratio_l0.max_val(one);
    let z_req = spec
        .required_capital_ratio_z
        .max_val(T::zero())
        .min_val(one);
    let mes5 = spec.normal_tail_mes_5pct.max_val(T::zero());
    let k_evt = spec.systemic_crisis_tail_multiplier_k.max_val(one);
    let pi_cr = spec
        .systemic_crisis_probability_pi
        .max_val(T::zero())
        .min_val(one);
    let tau_ext = spec.systemic_externality_weight_tau.max_val(T::zero());

    let crisis_loss_frac = k_evt * mes5;
    let ses_per_w0 = z_req * l0 - one + crisis_loss_frac;
    let dollar_ses = w0 * ses_per_w0;
    let pigou_tax = pi_cr * tau_ext * dollar_ses;

    AcharyaPedersenPhilipponRichardsonSesAnalytics {
        crisis_equity_loss_fraction: crisis_loss_frac,
        normalized_ses_per_equity: ses_per_w0,
        dollar_systemic_expected_shortfall_ses: dollar_ses,
        pigouvian_systemic_risk_tax: pigou_tax,
    }
}

/// Input specification for the Kelly & Jiang (2014, *Review of Financial Studies* 27(10),
/// 2841–2871, "Tail Risk and Asset Prices") Cross-Sectional Power-Law Dynamic
/// Tail Exponent $\lambda_t^{\text{KJ}}$ and Tail Risk Beta Pricing Model.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KellyJiangTailRiskFactorAnalytics<T: Real> {
    /// Implied Pareto power-law tail index $\alpha_t^{\text{Pareto}} = 1 / \lambda_t^{\text{KJ}}$.
    pub implied_pareto_tail_index: T,
    /// Local pricing index with the scenario’s count and threshold adjustments.
    pub adjusted_dynamic_tail_risk_index: T,
    /// Expected loss in the most severe 1% of threshold exceedances.
    pub conditional_expected_tail_loss: T,
    /// Required cross-sectional tail risk premium on asset $i$, $\text{RP}_{i,\text{KJ}}$.
    pub required_tail_risk_premium: T,
}

/// Kelly–Jiang (2014), eq. (1), with asset exponent scale aᵢ=1.
/// Conditional on exceeding u the survival probability is (x/u)^(−1/λ)
/// for Hill estimate λ. The 1% conditional tail starts at u·100^λ and
/// its expected loss diverges for λ≥1.
///
/// The pricing fields retain the local scenario index
/// A=λ(1+1/(2K))(1+u/2) and premium βγA/(1−ρ/4). Use decimal returns.
/// These are illustrative adjustments. The conditional Pareto model
/// alone implies neither this rescaling nor this market price of risk.
pub fn evaluate_kelly_jiang_cross_sectional_tail_risk_factor<T: Real>(
    spec: &KellyJiangTailRiskFactorSpec<T>,
) -> KellyJiangTailRiskFactorAnalytics<T> {
    let lambda = spec.mean_log_exceedance_ratio_hill;
    let u = spec.tail_threshold_magnitude_u;
    let k = spec.exceedance_count_k;
    let index = lambda * (T::one() + T::from_f64(0.5) / k) * (T::one() + u * 0.5);
    let loss = if lambda.val() >= 1. {
        T::from_f64(f64::INFINITY)
    } else {
        u * (lambda * 100_f64.ln()).exp() / (T::one() - lambda)
    };
    KellyJiangTailRiskFactorAnalytics {
        implied_pareto_tail_index: T::one() / lambda,
        adjusted_dynamic_tail_risk_index: index,
        conditional_expected_tail_loss: loss,
        required_tail_risk_premium: spec.asset_tail_beta_loading_beta_tail
            * spec.tail_factor_market_price_of_risk_gamma_kj
            * index
            / (T::one() - spec.tail_persistence_rho_lambda * 0.25),
    }
}

/// Input specification for the Giglio, Kelly & Pruitt (2016, *Journal of
/// Financial Economics* 119(3), 457–471, "Systemic Risk and the Macroeconomy:
/// An Empirical Evaluation") Partial Quantile Regression (PQR) Systemic Risk
/// Macroeconomic Downside Forecast Model.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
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

/// Illustrative forecasts inspired by Giglio, Kelly & Pruitt (2016).
/// The inputs supply one observation, so the index weights (42, 35, 23)%
/// and responses are scenario assumptions. For index F, reduce the lower
/// quantile by βF and scale its volatility by 1+0.45F. Reduce the upper
/// quantile by 0.1βF. Pool crossing forecasts at their least-squares
/// midpoint. The wedge reports asymmetry around unconditional growth.
pub fn evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside<T: Real>(
    spec: &GiglioKellyPruittSystemicDownsideSpec<T>,
) -> GiglioKellyPruittSystemicDownsideAnalytics<T> {
    let factor = spec.covar_mes_tail_indicator_s1 * 0.42
        + spec.srisk_capital_shortfall_indicator_s2 * 0.35
        + spec.credit_funding_illiquidity_indicator_s3 * 0.23;
    let mu = spec.unconditional_macro_growth_mean_mu;
    let width = spec.baseline_macro_volatility_sigma_y * -ql_math::inv_norm_cdf(0.05);
    let response = spec.pqr_downside_quantile_slope_beta * factor;
    let lo = -response - width * (T::one() + factor * 0.45);
    let hi = width - response * 0.10;
    let (a, b) = if lo.val() > hi.val() {
        let mid = lo * 0.5 + hi * 0.5;
        (mid, mid)
    } else {
        (lo, hi)
    };
    GiglioKellyPruittSystemicDownsideAnalytics {
        pqr_composite_systemic_risk_index: factor,
        conditional_5pct_macro_growth_quantile: mu + a,
        conditional_95pct_macro_growth_quantile: mu + b,
        downside_asymmetry_entropy_wedge: -(a + b),
    }
}

/// Input specification for the Engle & Manganelli (2004, *Journal of Business
/// & Economic Statistics* 22(4), 367–381, "CAViaR: Conditional Autoregressive
/// Value at Risk by Regression Quantiles") Asymmetric Slope CAViaR Model.
#[derive(Debug, Clone, Copy, PartialEq)]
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
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngleManganelliAsymmetricCaviarAnalytics<T: Real> {
    /// Updated Asymmetric Slope CAViaR quantile $q_t(\alpha)$.
    pub asymmetric_slope_caviar_var: T,
    /// Unconditional stationary CAViaR quantile level.
    pub stationary_unconditional_caviar_var: T,
    /// Asymmetric downside-to-upside news response ratio $\beta_3 / \beta_2$.
    pub downside_asymmetry_leverage_ratio: T,
    /// Gaussian 99% expected shortfall matching the reported conditional VaR.
    pub implied_caviar_expected_shortfall: T,
}

/// Engle–Manganelli asymmetric slope with the local smoothing
/// r±=(√(r²+ε²) ± r)/2 at ε=0.001 in decimal return units. The
/// stationary scenario assumes E[r⁺]=E[r⁻]=0.004 and persistence below
/// one. For the separate ES illustration assume a zero-mean normal
/// with 99% VaR equal to the forecast. A quantile alone does not
/// determine ES. The slope ratio uses IEEE division at zero.
pub fn evaluate_engle_manganelli_asymmetric_slope_caviar_quantile<T: Real>(
    spec: &EngleManganelliAsymmetricCaviarSpec<T>,
) -> EngleManganelliAsymmetricCaviarAnalytics<T> {
    let r = spec.lagged_portfolio_return_r_prev;
    let b0 = spec.caviar_intercept_beta0;
    let b1 = spec.autoregressive_persistence_beta1;
    let b2 = spec.positive_return_slope_beta2;
    let b3 = spec.negative_return_slope_beta3;
    let unit = r.val().abs().max(1.);
    let shock =
        |x: T| crate::allocation::smooth_hinge(x / unit, T::from_f64(0.001 / unit)).0 * unit;
    let forecast = b0 + b1 * spec.lagged_var_quantile_q_prev + b2 * shock(r) + b3 * shock(-r);
    let z = -ql_math::inv_norm_cdf(0.01);
    EngleManganelliAsymmetricCaviarAnalytics {
        asymmetric_slope_caviar_var: forecast,
        stationary_unconditional_caviar_var: (b0 + (b2 + b3) * 0.004) / (T::one() - b1),
        downside_asymmetry_leverage_ratio: b3 / b2,
        implied_caviar_expected_shortfall: forecast * (ql_math::norm_pdf(z) / (0.01 * z)),
    }
}

/// Aggregate portfolio moments for an asymmetric robust VaR comparison.
///
/// Reference: Natarajan, K., Pachamanova, D., & Sim, M. (2008),
/// "Incorporating Asymmetric Distributional Information in Robust Value-at-Risk
/// Optimization", *Management Science* 54(3), 573–585.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NatarajanPachamanovaSimAsymmetricVarConfig<T: Real> {
    /// Expected portfolio return $\mu_p$.
    pub expected_portfolio_return: T,
    /// Portfolio downside root second partial moment about the mean.
    pub backward_downside_deviation: T,
    /// Portfolio upside root second partial moment about the mean.
    pub forward_upside_deviation: T,
    /// Tail exceedance probability $\epsilon \in (0, 0.25)$ (e.g., 0.05 for 95% VaR).
    pub tail_probability_epsilon: T,
    /// Cross-asset downside correlation. Informational for aggregate inputs.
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
    /// Sharp scalar bound from the two portfolio semideviations.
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

/// Scalar alternative to the Natarajan–Pachamanova–Sim portfolio program.
/// The supplied root second partial moments b, f already describe the
/// whole portfolio. There are no asset exposures to aggregate using ρ.
///
/// For a centered loss exceeding x ≥ 0 with probability p, p x² ≤ b²
/// and p x ≤ f √(1−p) by centering and Cauchy–Schwarz. With moment
/// upper bounds the smaller limit is sharp. Put mass p just above ε
/// on x and the rest on −px/(1−p). At a tie use the downside limit.
/// The asymmetry ratio uses IEEE division when f = 0.
pub fn evaluate_natarajan_pachamanova_sim_asymmetric_robust_var<T: Real>(
    cfg: &NatarajanPachamanovaSimAsymmetricVarConfig<T>,
) -> NatarajanPachamanovaSimAsymmetricVarReport<T> {
    let mu = cfg.expected_portfolio_return;
    let b = cfg.backward_downside_deviation;
    let f = cfg.forward_upside_deviation;
    let eps = cfg.tail_probability_epsilon;
    let limit = |p: T| {
        let down = b / p.sqrt();
        let up = f * (T::one() - p).sqrt() / p;
        if down.val() <= up.val() { down } else { up }
    };
    let vol = if b.val() == 0. && f.val() == 0. {
        T::zero()
    } else {
        ql_math::scaled_math::hypot(b, f)
    };
    let symmetric = vol * (T::one() - eps).sqrt() / eps.sqrt();
    let directional = limit(eps);
    NatarajanPachamanovaSimAsymmetricVarReport {
        asymmetric_robust_var: directional - mu,
        symmetric_cantelli_worst_case_var: symmetric - mu,
        parametric_gaussian_var: -ql_math::inv_norm_cdf(eps) * vol - mu,
        directional_asymmetry_ratio: b / f,
        cantelli_conservatism_reduction: symmetric - directional,
        tail_tolerance_asymmetric_vars: [0.1, 0.05, 0.025, 0.01]
            .map(|p| limit(T::from_f64(p)) - mu),
    }
}

/// First partial moment bounds for a single centered shock.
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
    /// Upper support bound b on the centered loss shock, in loss units.
    pub support_upper_bound: T,
    /// Nonnegative entropic aversion θ in inverse loss units.
    pub ambiguity_aversion_theta: T,
}

/// Robust premium and reserve for the single-shock scenario.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GohSimDistributionallyRobustRiskReport<T> {
    /// Asymmetry ratio between positive and negative semi-deviations.
    pub directional_deviation_asymmetry: T,
    /// Worst-case entropic premium over the mean loss.
    pub worst_case_ambiguity_penalty: T,
    /// Robust entropic risk of the scalar affine loss μ + z.
    pub tractable_ldr_robust_risk: T,
    /// Implied robust capital reserve buffer.
    pub robust_capital_buffer: T,
}

/// Scalar support and first-moment scenario inspired by Goh–Sim.
/// For loss μ+z, `E[z] = 0` forces equal positive and negative first
/// moments, bounded by m=min(σ₊, σ₋, b). On `[0, b]` use the chord of
/// exp(θz), and below zero bound it by one. The supremum for θ>0
/// is 1+(m/b)expm1(θb), approached by mass m/b at b, a vanishing
/// probability of a large negative offset, and the rest at zero.
///
/// Without a lower support bound the premium tends to m as θ↓0,
/// while risk-neutral evaluation at θ=0 gives the mean itself. The
/// diagnostic ratio compares the supplied bounds using IEEE division.
pub fn evaluate_goh_sim_tractable_distributionally_robust_risk<T: Real>(
    cfg: &GohSimDistributionallyRobustRiskConfig<T>,
) -> GohSimDistributionallyRobustRiskReport<T> {
    use ql_math::ou_moments::{decay_ratio, log_ratio};
    let u = cfg.positive_deviation_bound;
    let v = cfg.negative_deviation_bound;
    let b = cfg.support_upper_bound;
    let theta = cfg.ambiguity_aversion_theta;
    let m = u.min_val(v).min_val(b);
    let x = theta.val() * b.val();
    let premium = if m.val() <= 0. || theta.val() <= 0. {
        T::zero()
    } else if x < 0.5 {
        let scaled = m * decay_ratio(-theta * b);
        scaled * log_ratio(theta * scaled)
    } else {
        // Sum the two support masses in log space.
        let log_w = m.ln() - b.ln();
        if x > 1600. {
            b + log_w / theta
        } else {
            let a = theta * b + log_w;
            let w = m / b;
            if a.val() > 0. {
                (a + ((T::one() - w) * (-a).exp()).ln_1p()) / theta
            } else {
                (a.exp() - w).ln_1p() / theta
            }
        }
    };
    GohSimDistributionallyRobustRiskReport {
        directional_deviation_asymmetry: u / v,
        worst_case_ambiguity_penalty: premium,
        tractable_ldr_robust_risk: cfg.expected_portfolio_loss + premium,
        robust_capital_buffer: premium,
    }
}

/// Inputs for a scalar simplification of the quadratic portfolio problem
/// in Zymler, Kuhn & Rustem (2013, *Management Science* 59, 172–188).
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
    /// Scalar Cantelli bound with the assumed quadratic loss moments.
    pub total_semidefinite_worst_case_var: S,
}

/// Scalar loss-moment scenario for the Zymler–Kuhn–Rustem report.
/// The full SDP needs delta and gamma exposures. Here assume centered
/// innovations with Gaussian third and fourth moments. Linear and
/// quadratic losses are then uncorrelated, and the latter has variance
/// F²/2. Apply Cantelli to the resulting scalar loss mean and variance.
/// This extra moment assumption restricts the original ambiguity set.
pub fn evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var<S: Real>(
    cfg: &ZymlerKuhnRustemWorstCaseVarSpec<S>,
) -> ZymlerKuhnRustemWorstCaseVarReport<S> {
    let mu = cfg.expected_linear_loss;
    let delta = cfg.linear_delta_volatility;
    let trace = cfg.gamma_concavity_loss_trace;
    let gamma = cfg.gamma_frobenius_dispersion * std::f64::consts::FRAC_1_SQRT_2;
    let eps = cfg.tail_probability_epsilon;
    let k = (S::one() - eps).sqrt() / eps.sqrt();
    let (vol, increase) = if delta.val() == 0. && gamma.val() == 0. {
        (S::zero(), S::zero())
    } else {
        let vol = ql_math::scaled_math::hypot(delta, gamma);
        (vol, gamma * ((gamma / vol) / (S::one() + delta / vol)))
    };
    ZymlerKuhnRustemWorstCaseVarReport {
        cantelli_quantile_multiplier: k,
        linear_worst_case_var: mu + k * delta,
        quadratic_gamma_wcvar_surcharge: trace + k * increase,
        total_semidefinite_worst_case_var: mu + trace + k * vol,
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
    /// Generalized Pareto excess shape 0 ≤ ξ < 1 (e.g. 0.35).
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
    /// A lower bound for nonnegative losses, with no assumed body.
    pub best_case_rearrangement_var_lower: S,
    /// Embrechts-Puccetti-Rüschendorf Model Uncertainty Ratio $\overline{\text{VaR}}_\alpha / \text{VaR}^+_\alpha > 1$.
    pub dependence_uncertainty_superadditivity_ratio: S,
}

// For a GPD between two tail quantiles with survival ratio exp(r),
// the truncated mean as a fraction of their gap, measured from the
// lower quantile. The exponential integrals include ξ=0 and r=0.
fn gpd_interval_fraction<T: Real>(r: T, xi: T) -> T {
    use ql_math::ou_moments::{decay_ratio, exponential_b};
    let y = xi * r;
    exponential_b((T::one() - xi) * r, y, 1.) * (-y).exp() / decay_ratio(r) / decay_ratio(y)
}

/// Homogeneous sharp worst VaR via Embrechts et al. (2014), revised
/// Prop. 3.1, eqs. (3.2)–(3.3). Assume nonnegative identically distributed
/// losses with GPD excesses at the supplied VaR and scale (1−ξ)(ES−VaR).
/// The common tail probability cancels on conditioning. The body is
/// unspecified, so only the marginal VaR lower bound is reported.
///
/// The theorem uses integer d≥2. The same expression extends smoothly
/// to real d for sensitivities. Outside 0≤ξ<1 retain the distribution-free
/// upper bound d·ES. A failed tail solve gives NaN. The ratio uses IEEE
/// division when the comonotonic VaR is zero.
pub fn evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound<S: Real>(
    cfg: &EmbrechtsPuccettiRuschendorfVarBoundSpec<S>,
) -> EmbrechtsPuccettiRuschendorfVarBoundReport<S> {
    use ql_ad::Dual2;
    let var = cfg.marginal_standalone_var;
    let es = cfg.marginal_expected_shortfall.max_val(var);
    let d = cfg.portfolio_dimension_d.max_val(S::from_f64(2.));
    let xi = cfg.tail_pareto_shape_xi;
    let upper = if !(0.0..1.0).contains(&xi.val()) {
        d * es
    } else {
        let r = ql_math::brent_solve_ad_analytic(
            |x| gpd_interval_fraction(x, xi) - S::one() / d,
            |x| {
                let h =
                    gpd_interval_fraction(Dual2::<2>::variable(x, 0), Dual2::variable(xi.val(), 1));
                (
                    S::from_f64(h.d1[0]) + (xi - xi.val()) * h.d2[0][1],
                    h.d2[0][0],
                )
            },
            0.,
            d.val() * 2.,
            0.,
            160,
        )
        .unwrap_or_else(|_| S::from_f64(f64::NAN));
        // Differentiate the truncated mean itself. The equivalent sum
        // of endpoint quantiles cancels large shape derivatives as d grows.
        use ql_math::ou_moments::{decay_ratio, exponential_b};
        let a = ((d - S::one()) * (-r).exp()).ln_1p();
        let z = (S::one() - xi) * r;
        let y = xi * r;
        let excess_share = if z.val() < 0.5 {
            z * exponential_b(z, y, 1.) / decay_ratio(r)
        } else {
            S::one() - (-z).exp() * decay_ratio(y) / decay_ratio(r)
        };
        let beta = (es - var) * (S::one() - xi);
        d * (gpd_quantile(var, beta, xi, a) + (es - var) * (xi * a).exp() * excess_share)
    };
    EmbrechtsPuccettiRuschendorfVarBoundReport {
        comonotonic_additive_var: d * var,
        worst_case_rearrangement_var_upper: upper,
        best_case_rearrangement_var_lower: var,
        dependence_uncertainty_superadditivity_ratio: upper / (d * var),
    }
}

/// Configuration for the Basak & Shapiro (2001, *Review of Financial Studies*
/// 14(2), 371-405) Value-at-Risk-constrained portfolio optimization & tail risk-shifting model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasakShapiroVarRiskManagementSpec<S> {
    /// Unconstrained Merton risky-asset allocation $\pi_t^{\text{Merton}}$ (e.g. 0.62).
    pub unconstrained_merton_weight: S,
    /// Nonnegative tightness η. Divide the unconstrained VaR loss by 1+η.
    pub var_constraint_tightness: S,
    /// Tail state-price density threshold probability $\alpha_{\text{VaR}} \in (0, 0.1)$ (e.g. 0.025).
    pub var_exception_probability_alpha: S,
    /// Risky asset return volatility $\sigma_S > 0$ (e.g. 0.19).
    pub risky_asset_volatility: S,
    /// Relative limited expected loss (LEL) multiplier θ=ν/(y−ν) ≥ 0.
    pub limited_expected_loss_weight: S,
}

/// Output report for [`evaluate_basak_shapiro_var_risk_management_horizon`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasakShapiroVarRiskManagementReport<S> {
    /// Absolute pure-VaR hedge reduction from the insured interval alone.
    pub intermediate_state_weight_reduction: S,
    /// Pure VaR floor shortfall relative to the benchmark in exempt states.
    pub var_tail_loss_amplification_ratio: S,
    /// Fall in that ratio after applying the LEL penalty.
    pub lel_expected_shortfall_tail_dampening: S,
    /// Initial signed risky fraction under VaR and the LEL penalty.
    pub optimal_regulated_risky_weight: S,
}

/// One-year, one-asset log-utility example combining Basak–Shapiro
/// (2001), Propositions 1 and 4. Set cash rate zero and initial wealth
/// one. For h=|πₘ|σ and standard normal Z, the unconstrained benchmark
/// is B=exp(hZ+h²/2) and the state price density is 1/B. Set the floor
/// F=1−(1−B(q))₊/(1+η) at the exception quantile q=Φ⁻¹(α).
///
/// With budget multiplier y=1/a, penalize discounted floor shortfall
/// at rate ν=yθ/(1+θ). Optimal terminal wealth is aB above the insured
/// region, F within it, and min(F,a(1+θ)B) in exempt states Z<q
/// where aB<F. Compare physical expected floor shortfalls conditional
/// on the same exempt states Z<q for each policy. At h=0 keep the
/// benchmark weight and report unit amplification.
/// A failed budget solve returns NaN for the affected outputs.
pub fn evaluate_basak_shapiro_var_risk_management_horizon<S: Real>(
    cfg: &BasakShapiroVarRiskManagementSpec<S>,
) -> BasakShapiroVarRiskManagementReport<S> {
    use ql_math::{norm_cdf, norm_pdf, normal_cdf_increment as increment};
    let pi = cfg.unconstrained_merton_weight;
    let h = pi.abs() * cfg.risky_asset_volatility;
    if h.val() == 0. {
        return BasakShapiroVarRiskManagementReport {
            intermediate_state_weight_reduction: S::zero(),
            var_tail_loss_amplification_ratio: S::one(),
            lel_expected_shortfall_tail_dampening: S::zero(),
            optimal_regulated_risky_weight: pi,
        };
    }
    let eta = cfg.var_constraint_tightness;
    let q = ql_math::inv_norm_cdf(cfg.var_exception_probability_alpha);
    let log_q = (h * (q + h * 0.5)).min_val(S::zero());
    let log_floor = if log_q.val() < -0.5 && eta.val() < 1. {
        (log_q.exp() + eta).ln() - eta.ln_1p()
    } else {
        (log_q.exp_m1() / (S::one() + eta)).ln_1p()
    };
    let floor = log_floor.exp();
    let c0 = log_floor / h - h * 0.5;
    let cut = c0.min_val(q);
    // Physical expected shortfall divided by F. A positive gap means
    // that terminal wealth jumps to the floor at the lower cutoff b.
    let loss = |b: S, gap: S| {
        let exponent = h * (h * 0.5 - b) - gap;
        if cut.val() < -20. {
            // Remove the common benchmark density before it underflows.
            let relative = ((cut - b) * (cut + b) * 0.5).exp();
            relative
                * (ql_math::normal_mills_ratio_ad(-b)
                    - (-gap).exp() * ql_math::normal_mills_ratio_ad(h - b))
        } else if exponent.val() < 0.5 {
            increment(b - h, h) - exponent.exp_m1() * norm_cdf(b - h)
        } else {
            norm_cdf(b) - (-gap).exp() * norm_pdf(b) * ql_math::normal_mills_ratio_ad(h - b)
        }
    };
    let benchmark = loss(cut, h * (c0 - cut));
    let insured = |b: S, c: S| {
        if (c - b).val() < 1. {
            increment(b + h, c - b)
        } else {
            norm_cdf(c + h) - norm_cdf(b + h)
        }
    };
    let solve = |theta: S| {
        let log_k = theta.ln_1p();
        // x=−log(a)/h, aB(c)=F, with exemptions below b.
        let cuts = |x: S| {
            let c = c0 + x;
            ((c - log_k / h).min_val(q), c)
        };
        let x = ql_math::brent_solve_ad_analytic(
            |x| {
                let (b, c) = cuts(x);
                // E[W/B]−1, differenced from unit wealth before scaling.
                let base =
                    (-h * x).exp_m1() * norm_cdf(-c) + (log_k - h * x).exp_m1() * norm_cdf(b);
                (base + log_floor.exp_m1() * insured(b, c) + increment(c, h) - increment(b, h)) / h
            },
            |x| {
                let (b, c) = cuts(S::from_f64(x));
                let a = (-h * x).exp();
                let tail = (log_k - h * x).exp();
                let slope = -a * norm_cdf(-c) - tail * norm_cdf(b);
                let mut curvature = a * norm_pdf(c) - h * slope;
                if b.val() < q.val() {
                    curvature -= tail * norm_pdf(b);
                }
                (slope, curvature.val())
            },
            -1. / (1. + h.val()),
            40. - c0.val(),
            0.,
            160,
        )
        .unwrap_or_else(|_| S::from_f64(f64::NAN));
        let (b, c) = cuts(x);
        let gap = (h * (c - q) - log_k).max_val(S::zero());
        let reserve = floor * insured(b, c);
        // Initial delta includes the digital at the exemption cutoff.
        let digital = -floor * norm_pdf(b + h) * (-gap).exp_m1() / h;
        (
            reserve,
            loss(b, gap) / benchmark,
            pi * (S::one() - reserve + digital),
        )
    };
    let (reserve, ratio, _) = solve(S::zero());
    let (_, penalized, weight) = solve(cfg.limited_expected_loss_weight);
    BasakShapiroVarRiskManagementReport {
        intermediate_state_weight_reduction: pi.abs() * reserve,
        var_tail_loss_amplification_ratio: ratio,
        lel_expected_shortfall_tail_dampening: ratio - penalized,
        optimal_regulated_risky_weight: weight,
    }
}

/// Cuoco, He & Isaenko, “Optimal Dynamic Trading Strategies with Risk
/// Limits” (2008, *Operations Research* 56, 358–368).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CuocoHeIssaenkoDynamicVarSpec<S> {
    /// Signed unconstrained Merton weight.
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
    /// Maximum permissible absolute weight from the current VaR limit.
    pub dynamic_var_permissible_weight_cap: S,
    /// Signed optimum with the current proportional limit held fixed.
    pub optimal_dynamically_constrained_weight: S,
    /// Absolute exposure removed from the unconstrained allocation.
    pub dynamic_consistency_stabilization_wedge: S,
    /// Annualized continuously compounded certainty-equivalent cost in bp.
    pub binding_var_limit_welfare_cost_bps: S,
}

/// Single risky asset, zero cash rate, CRRA γ=3, 99% VaR. Infer
/// excess drift γπₘσ² from the Merton weight. For this decision take
/// the smaller of the stated proportional loss limit and the current
/// cushion above the floor as a fraction of wealth. Hold this fraction
/// fixed as in Cuoco et al., §4. This omits future changes in the cushion.
///
/// For x=|π|σ√τ the lower log-wealth quantile is
/// x(γ|πₘ|σ√τ−z₉₉)−x²/2. Solve the quadratic for the largest feasible x.
/// A zero horizon or volatility imposes no cap.
pub fn evaluate_cuoco_he_issaenko_dynamic_var_limit<S: Real>(
    cfg: &CuocoHeIssaenkoDynamicVarSpec<S>,
) -> CuocoHeIssaenkoDynamicVarReport<S> {
    let pi = cfg.unconstrained_merton_weight;
    let sigma = cfg.risky_asset_volatility;
    let tau = cfg.var_evaluation_horizon;
    let cap = if sigma.val() == 0. || tau.val() == 0. {
        S::from_f64(f64::INFINITY)
    } else {
        let allowance =
            (-(-cfg.dynamic_var_wealth_limit).ln_1p()).min_val(cfg.wealth_cushion_ratio.ln_1p());
        let vol = sigma * tau.sqrt();
        let k = S::from_f64(-ql_math::inv_norm_cdf(0.01)) - pi.abs() * vol * 3.;
        let root = (k * k + allowance * 2.).sqrt();
        let x = if k.val() > 0. {
            allowance * 2. / (root + k)
        } else {
            root - k
        };
        x / vol
    };
    let magnitude = pi.abs().min_val(cap);
    let removed = pi.abs() - magnitude;
    let diff = removed * sigma;
    CuocoHeIssaenkoDynamicVarReport {
        dynamic_var_permissible_weight_cap: cap,
        optimal_dynamically_constrained_weight: if pi.val() < 0. { -magnitude } else { magnitude },
        dynamic_consistency_stabilization_wedge: removed,
        binding_var_limit_welfare_cost_bps: diff * diff * 15_000.,
    }
}

/// Inputs for Acerbi & Székely (2014), “Backtesting Expected Shortfall”,
/// conditional Z₁ and unconditional Z₂ with a common forecast.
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
    /// Undefined (NaN) when the realized exception count is zero.
    pub z1_conditional_severity_stat: S,
    /// Acerbi-Szekely `Z_2` unconditional joint frequency-severity statistic.
    pub z2_unconditional_joint_stat: S,
    /// Unavailable (NaN). A tail mean does not identify a sampling variance.
    pub studentized_z2_t_score: S,
    /// Unavailable (NaN). Neither statistic implies a capital multiplier.
    pub implied_capital_multiplier_addon: S,
}

/// [Acerbi and Székely (2014), equations 4, 6 and 7](https://www.msci.com/documents/10199/238916/Research_Insight_Backtesting_Expecting_Shortfall_December_2014.pdf#page=5).
/// Rates may be supplied as scenarios. With no exceptions only Z₂ is
/// defined. Invalid inputs give NaN. For varying daily forecasts use
/// [`crate::try_acerbi_szekely_z1_z2`].
pub fn evaluate_acerbi_szekely_expected_shortfall_backtest<S: Real>(
    spec: &AcerbiSzekelyEsBacktestSpec<S>,
) -> AcerbiSzekelyEsBacktestMetrics<S> {
    let es = spec.predicted_es_loss_pct;
    let loss = spec.realized_exceedance_mean_loss_pct;
    let hits = spec.realized_exceedance_rate;
    let alpha = spec.nominal_tail_alpha;
    let missing = S::from_f64(f64::NAN);
    let (z1, z2) = if ![es, hits, alpha, spec.sample_days]
        .iter()
        .all(Real::all_lanes_finite)
        || es.val() <= 0.
        || spec.sample_days.val() <= 0.
        || !(0.0..=1.0).contains(&hits.val())
        || alpha.val() <= 0.
        || alpha.val() >= 1.
    {
        (missing, missing)
    } else if hits.val() == 0. {
        (missing, S::one())
    } else if !loss.all_lanes_finite() || loss.val() < 0. {
        (missing, missing)
    } else {
        let severity = loss / es;
        let weighted = if severity.val().is_normal() && (hits.val() / alpha.val()).is_normal() {
            severity * (hits / alpha)
        } else {
            // Either separate ratio can overflow or underflow while the
            // joint statistic remains finite.
            let w = ql_ad::ScaledJetCoeff::from_f64(1.) / es.val() / alpha.val();
            S::sum_products(&[(w, [loss, hits])]) / S::sum_products(&[(w, [es, alpha])])
        };
        (S::one() - severity, S::one() - weighted)
    };
    AcerbiSzekelyEsBacktestMetrics {
        z1_conditional_severity_stat: z1,
        z2_unconditional_joint_stat: z2,
        studentized_z2_t_score: missing,
        implied_capital_multiplier_addon: missing,
    }
}

/// Inputs for a 1-Wasserstein robust Gaussian portfolio AVaR.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PflugRomischWassersteinRiskSpec<S: Real> {
    /// Portfolio weights $w \in \mathbb{R}^3$.
    pub portfolio_weights: [S; 3],
    /// Expected asset returns $\mu \in \mathbb{R}^3$.
    pub asset_expected_returns: [S; 3],
    /// Asset return volatilities $\sigma \in \mathbb{R}^3$.
    pub asset_volatilities: [S; 3],
    /// Equicorrelation −1/2 ≤ ρ ≤ 1.
    pub equicorrelation: S,
    /// Tail confidence level $\alpha \in (0.5, 0.999)$.
    pub tail_confidence_alpha: S,
    /// Standard normal quantile $z_\alpha = \Phi^{-1}(\alpha)$.
    pub normal_quantile_z: S,
    /// Wasserstein ambiguity radius $\varepsilon > 0$.
    pub wasserstein_radius: S,
    /// Nonnegative diagonal regularization in variance units.
    pub dual_norm_regularization: S,
}

/// Gaussian AVaR, worst-case AVaR and its dependence on the Wasserstein radius.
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

/// Gaussian reference law with covariance Σ. Under the ground norm
/// induced by (Σ+λI)⁻¹ the 1-Wasserstein robust AVaR adds
/// ε √(wᵀ(Σ+λI)w)/(1−α). At λ=0 take the continuous limit. A zero
/// norm selects a zero subgradient. The caller supplies z=Φ⁻¹(α).
/// See Kuhn, Shafiee & Wiesemann (2025), Proposition 6.18.
pub fn evaluate_pflug_romisch_wasserstein_robust_risk<S: Real>(
    spec: &PflugRomischWassersteinRiskSpec<S>,
) -> PflugRomischWassersteinRiskMetrics<S> {
    use super::empirical_and_drawdown::dot;
    use ql_ad::ScaledJetCoeff as Wide;
    let w = &spec.portfolio_weights;
    let sig = &spec.asset_volatilities;
    let rho = spec.equicorrelation;
    // Split the equicorrelation quadratic into the common mode and
    // pairwise differences. A power-of-two scale keeps their sums finite.
    let quarter = Wide::from_f64(0.25);
    let common = S::sum_products(&[0, 1, 2].map(|i| (quarter, [w[i], sig[i]])));
    let [a, b, c] = [(0, 1), (1, 2), (2, 0)]
        .map(|(i, j)| S::sum_products(&[(quarter, [w[i], sig[i]]), (-quarter, [w[j], sig[j]])]));
    let total = (S::one() + rho * 2.) * (16. / 3.);
    let spread = (S::one() - rho) * (16. / 3.);
    let norm = |lambda| {
        super::empirical_and_drawdown::weighted_norm([
            (total, common),
            (spread, a),
            (spread, b),
            (spread, c),
            (lambda, w[0]),
            (lambda, w[1]),
            (lambda, w[2]),
        ])
    };
    let vol = norm(S::zero());
    let dual = norm(spec.dual_norm_regularization);
    let p = S::one() - spec.tail_confidence_alpha;
    let nominal = -dot(w, &spec.asset_expected_returns)
        + vol * (ql_math::norm_pdf(spec.normal_quantile_z) / p);
    let sens = dual / p;
    let penalty = spec.wasserstein_radius * sens;
    PflugRomischWassersteinRiskMetrics {
        nominal_avar_risk: nominal,
        wasserstein_ambiguity_penalty: penalty,
        distributionally_robust_avar: nominal + penalty,
        ambiguity_radius_sensitivity: sens,
    }
}
