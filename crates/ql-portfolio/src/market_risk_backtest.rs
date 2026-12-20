//! OREAnalytics-aligned Regulatory Market Risk & SIMM Backtesting Engine
//! (`orea/engine/marketriskbacktest.hpp`).
//!
//! Implements:
//! - Exception counting for one-sided VaR/margin models and bilateral Call/Post SIMM margins
//!   matching `ore::analytics::MarketRiskBacktest::SummaryResults`.
//! - **Basel Traffic-Light Zone & Capital Multiplier** (`Green` / `Amber` / `Red`, standard
//!   250-day Basel II/III schedule plus exact Binomial CDF quantile scaling for arbitrary
//!   sample size $N \ge 1$ matching `QuantExt::stopLightBounds`).
//! - **Kupiec (1995) Proportion-of-Failures (`POF`)** unconditional coverage likelihood-ratio
//!   test $LR_{\text{uc}}$ with exact boundary limits at $x = 0$ and $x = N$ and exact $\chi^2_1$
//!   $p$-value $\operatorname{erfc}(\sqrt{LR_{\text{uc}} / 2})$.
//! - **Christoffersen (1998) Markov Independence & Conditional Coverage** tests ($LR_{\text{ind}}$,
//!   $LR_{\text{cc}} = LR_{\text{uc}} + LR_{\text{ind}}$) with transition counts
//!   $(n_{00}, n_{01}, n_{10}, n_{11})$, exact $\chi^2_1$ and $\chi^2_2$ ($\exp(-LR_{\text{cc}}/2)$)
//!   $p$-values.
//! - **Acerbi–Szekely (2014) Expected Shortfall (`ES`) Backtests** $Z_1$ and $Z_2$:
//!   with P&L $X_t = \mathrm{pnl}_t = -L_t$ (so loss $L_t > 0$ when $\mathrm{pnl}_t < 0$),
//!   positive thresholds $\mathrm{VaR}_t > 0$, $\mathrm{ES}_t > 0$, and exceedance indicator
//!   $I_t = \mathbf{1}_{\{L_t > \mathrm{VaR}_t + \text{exception\_threshold}\}}$:
//!   $$Z_1 = \frac{1}{N_{\text{exc}}} \sum_{t: I_t = 1} \frac{X_t}{\mathrm{ES}_t} + 1
//!   = 1 - \frac{1}{N_{\text{exc}}} \sum_{t: I_t = 1} \frac{L_t}{\mathrm{ES}_t}
//!   \quad (N_{\text{exc}} > 0),$$
//!   $$Z_2 = \frac{1}{N(1 - c)} \sum_{t=1}^{N} \frac{X_t I_t}{\mathrm{ES}_t} + 1
//!   = 1 - \frac{1}{N(1 - c)} \sum_{t=1}^{N} \frac{L_t I_t}{\mathrm{ES}_t}.$$
//!   Under the true data-generating law ($\mathbb{P}(L_t > \mathrm{VaR}_t) = 1 - c$ and
//!   $\mathbb{E}[L_t \mid L_t > \mathrm{VaR}_t] = \mathrm{ES}_t$), both statistics satisfy
//!   $\mathbb{E}[Z_1 \mid N_{\text{exc}} > 0] = 0$ and $\mathbb{E}(Z_2) = 0$; negative values
//!   indicate Expected Shortfall underestimation.

use ql_ad::{Real, TapeScope};
use ql_math::{erfc, try_incomplete_beta_f64};
use thiserror::Error;

use crate::{empirical_var_and_es, gaussian_expected_shortfall, gaussian_var};

// ============================================================================
// Errors & Core Enums
// ============================================================================

/// Errors produced by [`MarketRiskBacktester`] and standalone statistical backtest functions.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum MarketRiskBacktestError {
    #[error("backtest requires at least one observation")]
    EmptySeries,
    #[error("series length mismatch: expected {expected}, got {actual}")]
    LengthMismatch { expected: usize, actual: usize },
    #[error("confidence level {0} must be finite and strictly in (0, 1)")]
    InvalidConfidence(f64),
    #[error("exception threshold {0} must be finite and non-negative")]
    InvalidThreshold(f64),
    #[error("invalid RAG probability levels: {0}")]
    InvalidRagLevels(String),
    #[error("exceptions count ({exceptions}) cannot exceed observations ({observations})")]
    ExceptionsExceedObservations {
        exceptions: usize,
        observations: usize,
    },
    #[error("non-finite value encountered in {0}")]
    NonFiniteValue(&'static str),
    #[error(
        "expected shortfall at index {index} must be finite and strictly positive (got {value})"
    )]
    NonPositiveExpectedShortfall { index: usize, value: f64 },
    #[error("margin at index {index} must be finite and non-negative (got {value})")]
    InvalidMargin { index: usize, value: f64 },
    #[error("invalid benchmark specification: {0}")]
    InvalidBenchmark(String),
    #[error("special function evaluation failed: {0}")]
    Math(String),
}

/// Risk benchmark methodology matching `ore::analytics::MarketRiskBacktest::VarType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BacktestBenchmarkKind {
    /// Full-revaluation historical simulation (`VarType::HistSim`).
    HistoricalSimulation,
    /// Historical delta-gamma Taylor sensitivity simulation (`VarType::HistSimTaylor`).
    HistoricalTaylorSensi,
    /// Parametric Gaussian VaR / ES (`VarType::Parametric`).
    ParametricNormal,
    /// Bilateral or one-sided ISDA SIMM Initial Margin (`SIMM`).
    SimmMargin,
}

/// Regulatory Basel II/III traffic-light classification zone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BaselTrafficLightZone {
    Green,
    Amber,
    Red,
}

// ============================================================================
// Result Structs
// ============================================================================

/// Basel traffic-light zone, stop-light bounds, binomial tail probabilities, and capital multiplier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaselTrafficLightResult {
    pub observations: usize,
    pub exceptions: usize,
    pub confidence: f64,
    pub rag_levels: [f64; 2],
    /// Inclusive upper bounds `[green_max, amber_max]` matching `QuantExt::stopLightBounds`.
    /// `exceptions <= green_max` is Green, `green_max < exceptions <= amber_max` is Amber,
    /// and `exceptions > amber_max` is Red.
    pub rag_bounds: [usize; 2],
    pub zone: BaselTrafficLightZone,
    /// Basel capital multiplier $k \in [3.0, 4.0]$ ($k = 3.0 + \text{plus\_factor}$).
    pub capital_multiplier: f64,
    /// Basel plus-factor $\Delta k \in [0.0, 1.0]$.
    pub plus_factor: f64,
    /// Exact binomial CDF $\mathbb{P}(X \le x)$ under $X \sim \operatorname{Binomial}(N, 1 - c)$.
    pub binomial_cdf: f64,
    /// Exact upper tail $\mathbb{P}(X \ge x)$ under $X \sim \operatorname{Binomial}(N, 1 - c)$.
    pub binomial_upper_tail: f64,
}

/// Result of the Kupiec (1995) Proportion-of-Failures (`POF`) unconditional coverage test.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KupiecPofResult {
    pub observations: usize,
    pub exceptions: usize,
    pub confidence: f64,
    pub nominal_failure_rate: f64,
    pub empirical_failure_rate: f64,
    /// Likelihood-ratio statistic $LR_{\text{uc}} \ge 0$ ($\sim \chi^2_1$ under $H_0$).
    pub lr_uc: f64,
    /// Exact $\chi^2_1$ right-tail $p$-value $\operatorname{erfc}(\sqrt{LR_{\text{uc}} / 2})$.
    pub p_value: f64,
}

/// Result of the Christoffersen (1998) Markov independence and conditional coverage tests.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChristoffersenResult {
    pub observations: usize,
    pub exceptions: usize,
    /// Transition counts $(I_{t-1}, I_t)$ for $t = 1, \dots, N - 1$.
    pub n00: usize,
    pub n01: usize,
    pub n10: usize,
    pub n11: usize,
    /// Empirical $\hat{\pi}_{01} = n_{01} / (n_{00} + n_{01})$ when $n_{00} + n_{01} > 0$.
    pub pi_01: Option<f64>,
    /// Empirical $\hat{\pi}_{11} = n_{11} / (n_{10} + n_{11})$ when $n_{10} + n_{11} > 0$.
    pub pi_11: Option<f64>,
    /// Pooled transition rate $\hat{\pi}_2 = (n_{01} + n_{11}) / (N - 1)$ when $N > 1$.
    pub pi_pooled: Option<f64>,
    /// Markov independence likelihood-ratio statistic $LR_{\text{ind}} \ge 0$ ($\sim \chi^2_1$).
    pub lr_ind: f64,
    /// Exact $\chi^2_1$ right-tail $p$-value $\operatorname{erfc}(\sqrt{LR_{\text{ind}} / 2})$.
    pub p_value_ind: f64,
    /// Conditional coverage statistic $LR_{\text{cc}} = LR_{\text{uc}} + LR_{\text{ind}}$ ($\sim \chi^2_2$).
    pub lr_cc: f64,
    /// Exact $\chi^2_2$ right-tail $p$-value $\exp(-LR_{\text{cc}} / 2)$.
    pub p_value_cc: f64,
}

/// Result of the Acerbi–Szekely (2014) Expected Shortfall (`ES`) backtests $Z_1$ and $Z_2$.
///
/// Sign convention: `pnl_t = -loss_t`, `var_t > 0`, `es_t > 0`:
/// - $Z_1 = 1 - \frac{1}{N_{\text{exc}}} \sum_{t: L_t > \mathrm{VaR}_t + \epsilon} L_t / \mathrm{ES}_t$
///   (`None` when $N_{\text{exc}} = 0$).
/// - $Z_2 = 1 - \frac{1}{N(1-c)} \sum_{t=1}^N I_t L_t / \mathrm{ES}_t$.
///
/// Under the true law, $\mathbb{E}[Z_1 \mid N_{\text{exc}} > 0] = 0$ and $\mathbb{E}(Z_2) = 0$;
/// negative values indicate ES underestimation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AcerbiSzekelyBacktestResult {
    pub observations: usize,
    pub exceptions: usize,
    pub confidence: f64,
    /// Conditional severity statistic $Z_1$ (`None` when `exceptions == 0`).
    pub z1: Option<f64>,
    /// Unconditional joint frequency-severity statistic $Z_2$.
    pub z2: f64,
    /// Realized mean ratio $\frac{1}{N_{\text{exc}}} \sum_{t: I_t=1} L_t / \mathrm{ES}_t = 1 - Z_1$.
    pub mean_exceedance_loss_to_es_ratio: Option<f64>,
}

/// Full one-sided market-risk backtest report produced by [`MarketRiskBacktester`].
#[derive(Clone, Debug, PartialEq)]
pub struct MarketRiskBacktestReport {
    pub benchmark: BacktestBenchmarkKind,
    pub observations: usize,
    pub exceptions: usize,
    pub exception_indices: Vec<usize>,
    pub confidence: f64,
    pub exception_threshold: f64,
    pub mean_risk_threshold: f64,
    pub max_loss: f64,
    pub basel: BaselTrafficLightResult,
    pub kupiec: KupiecPofResult,
    pub christoffersen: ChristoffersenResult,
    pub acerbi_szekely: Option<AcerbiSzekelyBacktestResult>,
}

/// Bilateral Call & Post SIMM backtest summary matching `ore::analytics::MarketRiskBacktest::SummaryResults`.
///
/// Sign convention (matching ORE `marketriskbacktest.cpp`):
/// - `call_value` is the Call-side Initial Margin (IM called/collected from the counterparty,
///   i.e., posted by the counterparty), protecting against positive P&L moves:
///   Call exception occurs when `pnl_t > call_margin_t.max(exception_threshold)`.
/// - `post_value` is the Post-side Initial Margin (IM posted to the counterparty, i.e., called
///   by the counterparty), protecting against negative P&L moves (our losses):
///   Post exception occurs when `-pnl_t > post_margin_t.max(exception_threshold)`.
#[derive(Clone, Debug, PartialEq)]
pub struct BilateralSimmBacktestSummary {
    pub observations: usize,
    pub call_value: f64,
    pub call_exceptions: usize,
    pub post_value: f64,
    pub post_exceptions: usize,
    /// Inclusive `[green_max, amber_max]` traffic-light bounds.
    pub rag_bounds: [usize; 2],
    pub call_report: MarketRiskBacktestReport,
    pub post_report: MarketRiskBacktestReport,
}

// ============================================================================
// Validation & Mathematical Helpers
// ============================================================================

fn validate_confidence(confidence: f64) -> Result<(), MarketRiskBacktestError> {
    if !confidence.is_finite() || confidence <= 0.0 || confidence >= 1.0 {
        return Err(MarketRiskBacktestError::InvalidConfidence(confidence));
    }
    Ok(())
}

fn validate_threshold(threshold: f64) -> Result<(), MarketRiskBacktestError> {
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(MarketRiskBacktestError::InvalidThreshold(threshold));
    }
    Ok(())
}

fn validate_rag_levels(rag_levels: [f64; 2]) -> Result<(), MarketRiskBacktestError> {
    let [amber_p, red_p] = rag_levels;
    if !amber_p.is_finite()
        || !red_p.is_finite()
        || amber_p <= 0.5
        || red_p <= amber_p
        || red_p >= 1.0
    {
        return Err(MarketRiskBacktestError::InvalidRagLevels(format!(
            "expected 0.5 < amber ({amber_p}) < red ({red_p}) < 1.0"
        )));
    }
    Ok(())
}

/// Exact Binomial CDF $\mathbb{P}(X \le k)$ for $X \sim \operatorname{Binomial}(n, 1 - c)$
/// using the regularized incomplete beta identity $P(X \le k) = I_c(n - k, k + 1)$.
fn binomial_cdf_at(n: usize, k: usize, confidence: f64) -> Result<f64, MarketRiskBacktestError> {
    if k >= n {
        return Ok(1.0);
    }
    try_incomplete_beta_f64((n - k) as f64, (k + 1) as f64, confidence)
        .map_err(|e| MarketRiskBacktestError::Math(e.to_string()))
}

/// Exact Binomial upper tail $\mathbb{P}(X \ge k)$ for $X \sim \operatorname{Binomial}(n, 1 - c)$
/// using $P(X \ge k) = I_{1 - c}(k, n - k + 1)$.
fn binomial_upper_tail_at(
    n: usize,
    k: usize,
    confidence: f64,
) -> Result<f64, MarketRiskBacktestError> {
    if k == 0 {
        return Ok(1.0);
    }
    if k > n {
        return Ok(0.0);
    }
    let p = 1.0 - confidence;
    try_incomplete_beta_f64(k as f64, (n - k + 1) as f64, p)
        .map_err(|e| MarketRiskBacktestError::Math(e.to_string()))
}

/// Smallest integer $K \in \{0, \dots, n\}$ such that $\mathbb{P}(X \le K) \ge s$,
/// where $X \sim \operatorname{Binomial}(n, 1 - c)$.
fn binomial_upper_quantile(
    n: usize,
    confidence: f64,
    level: f64,
) -> Result<usize, MarketRiskBacktestError> {
    let mut lo = 0usize;
    let mut hi = n;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let cdf = binomial_cdf_at(n, mid, confidence)?;
        if cdf >= level {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(lo)
}

/// Boundary-safe $k \ln(k / n)$ using the exact continuous limit $0 \ln 0 = 0$.
#[inline]
fn k_ln_k_over_n(k: usize, n: usize) -> f64 {
    if k == 0 || k == n {
        0.0
    } else {
        let kf = k as f64;
        kf * (kf / n as f64).ln()
    }
}

/// Exact $\chi^2_1$ right-tail probability $\mathbb{P}(\chi^2_1 \ge x) = \operatorname{erfc}(\sqrt{x / 2})$.
#[inline]
pub fn chi2_df1_sf(x: f64) -> f64 {
    if x <= 0.0 {
        1.0
    } else {
        erfc((0.5 * x).sqrt()).clamp(0.0, 1.0)
    }
}

/// Exact $\chi^2_2$ right-tail probability $\mathbb{P}(\chi^2_2 \ge x) = \exp(-x / 2)$.
#[inline]
pub fn chi2_df2_sf(x: f64) -> f64 {
    if x <= 0.0 {
        1.0
    } else {
        (-0.5 * x).exp().clamp(0.0, 1.0)
    }
}

// ============================================================================
// Standalone Regulatory & Statistical Backtest Functions
// ============================================================================

/// Compute exact IID stop-light inclusive zone upper bounds `[green_max, amber_max]` matching
/// `QuantExt::stopLightBounds(rag_levels, observations, confidence)`.
///
/// For `observations = 250`, `confidence = 0.99`, and `rag_levels = [0.95, 0.9999]`, this
/// reproduces the exact Basel II/III bounds `[4, 9]` (`0..=4` Green, `5..=9` Amber, `>= 10` Red).
pub fn basel_traffic_light_bounds(
    observations: usize,
    confidence: f64,
    rag_levels: [f64; 2],
) -> Result<[usize; 2], MarketRiskBacktestError> {
    if observations == 0 {
        return Err(MarketRiskBacktestError::EmptySeries);
    }
    validate_confidence(confidence)?;
    validate_rag_levels(rag_levels)?;
    let k_amber = binomial_upper_quantile(observations, confidence, rag_levels[0])?;
    let k_red = binomial_upper_quantile(observations, confidence, rag_levels[1])?;
    Ok([k_amber.saturating_sub(1), k_red.saturating_sub(1)])
}

/// Classify a backtest exception count into Basel Green/Amber/Red zones and compute the
/// regulatory capital multiplier $k \in [3.0, 4.0]$.
///
/// Uses the official Basel II/III table (`5 => 3.40`, `6 => 3.50`, `7 => 3.65`, `8 => 3.75`,
/// `9 => 3.85`) when `observations == 250`, `confidence == 0.99`, and `rag_levels == [0.95, 0.9999]`,
/// and exact binomial quantile scaling with monotone Amber interpolation across `[3.40, 3.85]`
/// for arbitrary sample sizes $N \ge 1$ and confidence levels $c \in (0, 1)$.
pub fn basel_traffic_light(
    observations: usize,
    exceptions: usize,
    confidence: f64,
    rag_levels: [f64; 2],
) -> Result<BaselTrafficLightResult, MarketRiskBacktestError> {
    if observations == 0 {
        return Err(MarketRiskBacktestError::EmptySeries);
    }
    if exceptions > observations {
        return Err(MarketRiskBacktestError::ExceptionsExceedObservations {
            exceptions,
            observations,
        });
    }
    let rag_bounds = basel_traffic_light_bounds(observations, confidence, rag_levels)?;
    let [green_max, amber_max] = rag_bounds;

    let zone = if exceptions <= green_max {
        BaselTrafficLightZone::Green
    } else if exceptions <= amber_max {
        BaselTrafficLightZone::Amber
    } else {
        BaselTrafficLightZone::Red
    };

    let is_standard_basel_250 = observations == 250
        && (confidence - 0.99).abs() <= 1e-12
        && (rag_levels[0] - 0.95).abs() <= 1e-12
        && (rag_levels[1] - 0.9999).abs() <= 1e-12;

    let plus_factor = match zone {
        BaselTrafficLightZone::Green => 0.0,
        BaselTrafficLightZone::Red => 1.0,
        BaselTrafficLightZone::Amber => {
            if is_standard_basel_250 {
                match exceptions {
                    5 => 0.40,
                    6 => 0.50,
                    7 => 0.65,
                    8 => 0.75,
                    9 => 0.85,
                    _ => 1.0,
                }
            } else {
                let amber_start = green_max + 1;
                if amber_max <= amber_start {
                    0.40
                } else {
                    let frac = (exceptions - amber_start) as f64 / (amber_max - amber_start) as f64;
                    0.40 + 0.45 * frac
                }
            }
        }
    };

    let binomial_cdf = binomial_cdf_at(observations, exceptions, confidence)?;
    let binomial_upper_tail = binomial_upper_tail_at(observations, exceptions, confidence)?;

    Ok(BaselTrafficLightResult {
        observations,
        exceptions,
        confidence,
        rag_levels,
        rag_bounds,
        zone,
        capital_multiplier: 3.0 + plus_factor,
        plus_factor,
        binomial_cdf,
        binomial_upper_tail,
    })
}

/// Nonnegative contribution x log(x/e) - (x-e) to the binomial log likelihood ratio.
fn deviance_term(x: f64, expected: f64) -> f64 {
    let delta = x - expected;
    if delta.abs() > 0.5 * expected {
        let ratio = x / expected;
        let log_ratio = if ratio.is_finite() {
            ratio.ln()
        } else {
            // A subnormal nominal probability can overflow the ratio.
            x.ln() - expected.ln()
        };
        return x * log_ratio - delta;
    }
    let u = delta / expected;
    if u.abs() < 1e-3 {
        // (1+u) log(1+u) - u, expanded about the null.
        return delta * u * (0.5 - u * (1. / 6. - u * (1. / 12. - u * (1. / 20. - u / 30.))));
    }
    x * u.ln_1p() - delta
}

/// Kupiec (1995) Proportion-of-Failures (`POF`) unconditional coverage test with exact
/// boundary limits at $x = 0$ and $x = N$ (never produces `0 * ln(0)` `NaN`).
pub fn kupiec_pof_test(
    observations: usize,
    exceptions: usize,
    confidence: f64,
) -> Result<KupiecPofResult, MarketRiskBacktestError> {
    if observations == 0 {
        return Err(MarketRiskBacktestError::EmptySeries);
    }
    if exceptions > observations {
        return Err(MarketRiskBacktestError::ExceptionsExceedObservations {
            exceptions,
            observations,
        });
    }
    validate_confidence(confidence)?;

    let n = observations as f64;
    let x = exceptions as f64;
    let q = confidence;
    let p = 1.0 - q;
    let p_hat = x / n;
    let y = (observations - exceptions) as f64;

    let lr_uc = if exceptions == 0 {
        // Exact limit as p_hat -> 0+: -2 * N * ln(1 - p) = -2 * N * ln(q)
        -2.0 * n * q.ln()
    } else if exceptions == observations {
        // Exact limit as p_hat -> 1-: -2 * N * ln(p)
        -2.0 * n * (-q).ln_1p()
    } else {
        2.0 * (deviance_term(x, n * p) + deviance_term(y, n * q))
    };

    Ok(KupiecPofResult {
        observations,
        exceptions,
        confidence,
        nominal_failure_rate: p,
        empirical_failure_rate: p_hat,
        lr_uc,
        p_value: chi2_df1_sf(lr_uc),
    })
}

/// Christoffersen (1998) Markov independence ($LR_{\text{ind}}$) and conditional coverage
/// ($LR_{\text{cc}} = LR_{\text{uc}} + LR_{\text{ind}}$) tests over a binary exception sequence.
pub fn christoffersen_test(
    exceptions: &[bool],
    confidence: f64,
) -> Result<ChristoffersenResult, MarketRiskBacktestError> {
    if exceptions.is_empty() {
        return Err(MarketRiskBacktestError::EmptySeries);
    }
    validate_confidence(confidence)?;

    let observations = exceptions.len();
    let total_exceptions = exceptions.iter().filter(|&&b| b).count();
    let kupiec = kupiec_pof_test(observations, total_exceptions, confidence)?;

    let mut n00 = 0usize;
    let mut n01 = 0usize;
    let mut n10 = 0usize;
    let mut n11 = 0usize;
    for w in exceptions.windows(2) {
        match (w[0], w[1]) {
            (false, false) => n00 += 1,
            (false, true) => n01 += 1,
            (true, false) => n10 += 1,
            (true, true) => n11 += 1,
        }
    }

    let n0 = n00 + n01;
    let n1 = n10 + n11;
    let m = n0 + n1;

    let pi_01 = (n0 > 0).then(|| n01 as f64 / n0 as f64);
    let pi_11 = (n1 > 0).then(|| n11 as f64 / n1 as f64);
    let pi_pooled = (m > 0).then(|| (n01 + n11) as f64 / m as f64);

    let lr_ind = if m == 0 || n0 == 0 || n1 == 0 {
        0.0
    } else {
        let ll_alt = k_ln_k_over_n(n00, n0)
            + k_ln_k_over_n(n01, n0)
            + k_ln_k_over_n(n10, n1)
            + k_ln_k_over_n(n11, n1);
        let ll_null = k_ln_k_over_n(n00 + n10, m) + k_ln_k_over_n(n01 + n11, m);
        (2.0 * (ll_alt - ll_null)).max(0.0)
    };

    let lr_cc = kupiec.lr_uc + lr_ind;

    Ok(ChristoffersenResult {
        observations,
        exceptions: total_exceptions,
        n00,
        n01,
        n10,
        n11,
        pi_01,
        pi_11,
        pi_pooled,
        lr_ind,
        p_value_ind: chi2_df1_sf(lr_ind),
        lr_cc,
        p_value_cc: chi2_df2_sf(lr_cc),
    })
}

fn validate_tail_series<T>(
    pnls: &[T],
    vars: &[T],
    expected_shortfalls: &[T],
    confidence: f64,
) -> Result<(), MarketRiskBacktestError> {
    let n = pnls.len();
    if n == 0 {
        return Err(MarketRiskBacktestError::EmptySeries);
    }
    for actual in [vars.len(), expected_shortfalls.len()] {
        if actual != n {
            return Err(MarketRiskBacktestError::LengthMismatch {
                expected: n,
                actual,
            });
        }
    }
    validate_confidence(confidence)
}

fn validate_tail_row<T: Real>(
    index: usize,
    pnl: T,
    var: T,
    es: T,
) -> Result<(), MarketRiskBacktestError> {
    if !pnl.all_lanes_finite() {
        return Err(MarketRiskBacktestError::NonFiniteValue("pnls"));
    }
    if !var.all_lanes_finite() {
        return Err(MarketRiskBacktestError::NonFiniteValue("vars"));
    }
    if !es.all_lanes_finite() || es.val() <= 0. {
        return Err(MarketRiskBacktestError::NonPositiveExpectedShortfall {
            index,
            value: es.val(),
        });
    }
    Ok(())
}

fn validate_joint_forecast<T: Real>(
    score: &str,
    index: usize,
    pnl: T,
    var: T,
    es: T,
) -> Result<(), MarketRiskBacktestError> {
    validate_tail_row(index, pnl, var, es)?;
    if var.val() <= 0. || var.val() > es.val() {
        return Err(MarketRiskBacktestError::InvalidBenchmark(format!(
            "{score} requires 0 < VaR <= ES at index {index}"
        )));
    }
    Ok(())
}

/// Mean FZ0 loss for joint VaR and ES forecasts (Patton, Ziegel & Chen, 2019, Eq. 6).
/// Lower is better on the same P&L series. Loss is negative P&L and forecasts
/// satisfy `0 < VaR <= ES`. At equality of loss and VaR, AD follows the
/// non-exceedance branch. The tail probability is `1 - confidence`.
pub fn try_fz0_score<T: Real>(
    pnls: &[T],
    vars: &[T],
    expected_shortfalls: &[T],
    confidence: f64,
) -> Result<T, MarketRiskBacktestError> {
    TapeScope::rollback_on_err(|| {
        validate_tail_series(pnls, vars, expected_shortfalls, confidence)?;
        let n = pnls.len() as f64;
        let tail = n * (1. - confidence);
        let mut score = T::zero();
        for i in 0..pnls.len() {
            let (pnl, var, es) = (pnls[i], vars[i], expected_shortfalls[i]);
            validate_joint_forecast("FZ0", i, pnl, var, es)?;
            score += (es.ln() + (var - es) / es) / n;
            if -pnl.val() > var.val() {
                let excess = -pnl - var;
                // Avoid overflow of the daily score or of ES times the tail count.
                score += if tail > 1. && es.val() < 1. {
                    excess / (es * tail)
                } else {
                    excess / es / tail
                };
            }
        }
        if !score.all_lanes_finite() {
            return Err(MarketRiskBacktestError::NonFiniteValue("FZ0 score"));
        }
        Ok(score)
    })
}

/// One distinct positive ES threshold and the mean score difference A minus B.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EsMurphyPoint {
    pub threshold: f64,
    /// Limit from smaller thresholds, excluding forecasts tied here.
    pub left_limit: f64,
    /// Value at this threshold, including all ties.
    pub difference: f64,
}

/// Empirical ES elementary score differences (Ziegel et al., Prop. 2.1).
/// Negative values favor A. With the conventions of [`try_fz0_score`], each
/// forecast contributes `VaR + max(-PnL - VaR, 0)/(1-confidence) - x` when
/// `x >= ES`, and zero otherwise. The common outcome term cancels.
///
/// The sorted knots describe the whole diagram in O(n log n) time. Start at
/// zero, interpolate linearly from each value to the next left limit, and
/// hold the last value constant (possibly nonzero for different VaRs).
/// Integrating against `dx/x²` on positive thresholds gives the FZ0 difference.
pub fn try_es_murphy_diagram(
    pnls: &[f64],
    vars_a: &[f64],
    es_a: &[f64],
    vars_b: &[f64],
    es_b: &[f64],
    confidence: f64,
) -> Result<Vec<EsMurphyPoint>, MarketRiskBacktestError> {
    use ql_ad::ScaledJetCoeff as Wide;
    use std::collections::BTreeMap;

    validate_tail_series(pnls, vars_a, es_a, confidence)?;
    validate_tail_series(pnls, vars_b, es_b, confidence)?;
    let n = pnls.len();
    let mut events = Vec::with_capacity(2 * n);
    for (i, &pnl) in pnls.iter().enumerate() {
        for (var, es, sign) in [(vars_a[i], es_a[i], 1.), (vars_b[i], es_b[i], -1.)] {
            validate_joint_forecast("ES Murphy diagram", i, pnl, var, es)?;
            events.push((es, sign, var, -pnl));
        }
    }
    events.sort_by(|a, b| a.0.total_cmp(&b.0));

    // Sum tail * (VaR - x) and positive excesses before dividing. Separate
    // exponent bands let large opposite entries cancel across different knots
    // without absorbing small losses. Each band spans 16 binary exponents.
    let tail = 1. - confidence;
    // Rounding the reciprocal alone can push a finite endpoint past MAX.
    let reciprocal = Wide::from_f64(1.) / tail / n as f64;
    let high = reciprocal.to_f64();
    let low = (reciprocal - Wide::from_f64(high)).to_f64();
    let mut bands = BTreeMap::new();
    let mut terms = Vec::new();
    let mut count = 0.;
    let mut points = Vec::new();
    for group in events.chunk_by(|a, b| a.0 == b.0) {
        let threshold = group[0].0;
        let mut mean = |bands: &BTreeMap<i64, [Wide; 2]>, count: f64| {
            terms.clear();
            for scale in [high, low].into_iter().filter(|s| *s != 0.) {
                terms.push((Wide::from_f64(threshold) * -count, [tail, scale]));
                for &[var, excess] in bands.values() {
                    terms.push((var, [tail, scale]));
                    terms.push((excess, [1., scale]));
                }
            }
            let value = ql_ad::sum_products(&terms);
            if value.is_finite() {
                Ok(value)
            } else {
                Err(MarketRiskBacktestError::NonFiniteValue(
                    "ES Murphy difference",
                ))
            }
        };
        let left_limit = mean(&bands, count)?;
        let mut add = |value: f64, column: usize| {
            let term = Wide::from_f64(value);
            let sum = &mut bands.entry(term.exp2.div_euclid(16)).or_default()[column];
            *sum = *sum + term;
        };
        for &(_, sign, var, loss) in group {
            count += sign;
            add(sign * var, 0);
            if loss > var {
                add(sign * loss, 1);
                add(-sign * var, 1);
            }
        }
        points.push(EsMurphyPoint {
            threshold,
            left_limit,
            difference: mean(&bands, count)?,
        });
    }
    Ok(points)
}

/// Generic `<T: Real>` differentiable Acerbi–Szekely (2014) $Z_1$ and $Z_2$ statistics
/// wrapped in `TapeScope::rollback_on_err`.
///
/// Sign convention: `pnls[t] = -loss_t`, `vars[t]` is the positive VaR threshold, and
/// `expected_shortfalls[t] > 0` is the positive ES loss forecast. Exceedances are evaluated
/// via primal comparison `-pnls[t].val() > vars[t].val() + exception_threshold`.
pub fn try_acerbi_szekely_z1_z2<T: Real>(
    pnls: &[T],
    vars: &[T],
    expected_shortfalls: &[T],
    confidence: f64,
    exception_threshold: f64,
) -> Result<(Option<T>, T, usize), MarketRiskBacktestError> {
    TapeScope::rollback_on_err(|| {
        validate_tail_series(pnls, vars, expected_shortfalls, confidence)?;
        validate_threshold(exception_threshold)?;
        acerbi_statistics(pnls, vars, expected_shortfalls, confidence, |i| {
            -pnls[i].val() > vars[i].val() + exception_threshold
        })
    })
}

fn acerbi_statistics<T: Real>(
    pnls: &[T],
    vars: &[T],
    expected_shortfalls: &[T],
    confidence: f64,
    is_exception: impl Fn(usize) -> bool,
) -> Result<(Option<T>, T, usize), MarketRiskBacktestError> {
    let mut ratio_sum = T::zero();
    let mut n_exc = 0usize;
    for i in 0..pnls.len() {
        validate_tail_row(i, pnls[i], vars[i], expected_shortfalls[i])?;
        if is_exception(i) {
            ratio_sum += -pnls[i] / expected_shortfalls[i];
            n_exc += 1;
        }
    }

    let z1 = (n_exc > 0).then(|| T::one() - ratio_sum / T::from_f64(n_exc as f64));
    let z2 = T::one() - ratio_sum / T::from_f64(pnls.len() as f64 * (1.0 - confidence));
    if z1.is_some_and(|v| !v.all_lanes_finite()) || !z2.all_lanes_finite() {
        return Err(MarketRiskBacktestError::NonFiniteValue(
            "Acerbi-Szekely Z1/Z2",
        ));
    }
    Ok((z1, z2, n_exc))
}

/// Acerbi–Szekely (2014) Expected Shortfall backtest returning `Z_1`, `Z_2`, and tail ratio diagnostics.
pub fn acerbi_szekely_es_backtest(
    pnls: &[f64],
    vars: &[f64],
    expected_shortfalls: &[f64],
    confidence: f64,
    exception_threshold: f64,
) -> Result<AcerbiSzekelyBacktestResult, MarketRiskBacktestError> {
    let stats = try_acerbi_szekely_z1_z2(
        pnls,
        vars,
        expected_shortfalls,
        confidence,
        exception_threshold,
    )?;
    Ok(acerbi_report(pnls.len(), confidence, stats))
}

fn acerbi_report(
    observations: usize,
    confidence: f64,
    (z1, z2, exceptions): (Option<f64>, f64, usize),
) -> AcerbiSzekelyBacktestResult {
    AcerbiSzekelyBacktestResult {
        observations,
        exceptions,
        confidence,
        z1,
        z2,
        mean_exceedance_loss_to_es_ratio: z1.map(|v| 1.0 - v),
    }
}

// ============================================================================
// MarketRiskBacktester
// ============================================================================

/// Regulatory Market Risk (VaR / ES / SIMM) backtesting engine (`orea/engine/marketriskbacktest.hpp`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MarketRiskBacktester {
    /// Model confidence level $c \in (0, 1)$ (e.g., `0.99` for Basel VaR / SIMM or `0.975` for FRTB ES).
    pub confidence: f64,
    /// Additive buffer for VaR, or a floor for SIMM margins (default `0.0`).
    pub exception_threshold: f64,
    /// Binomial stop-light quantile levels `[amber_level, red_level]` (default `[0.95, 0.9999]`).
    pub rag_levels: [f64; 2],
}

impl Default for MarketRiskBacktester {
    fn default() -> Self {
        Self {
            confidence: 0.99,
            exception_threshold: 0.0,
            rag_levels: [0.95, 0.9999],
        }
    }
}

impl MarketRiskBacktester {
    /// Construct a validated backtester with standard Basel RAG levels `[0.95, 0.9999]`.
    pub fn new(confidence: f64, exception_threshold: f64) -> Result<Self, MarketRiskBacktestError> {
        validate_confidence(confidence)?;
        validate_threshold(exception_threshold)?;
        Ok(Self {
            confidence,
            exception_threshold,
            rag_levels: [0.95, 0.9999],
        })
    }

    /// Override the `[amber, red]` binomial stop-light quantile levels.
    pub fn with_rag_levels(
        mut self,
        rag_levels: [f64; 2],
    ) -> Result<Self, MarketRiskBacktestError> {
        validate_rag_levels(rag_levels)?;
        self.rag_levels = rag_levels;
        Ok(self)
    }

    fn validate_config(&self) -> Result<(), MarketRiskBacktestError> {
        validate_confidence(self.confidence)?;
        validate_threshold(self.exception_threshold)?;
        validate_rag_levels(self.rag_levels)?;
        Ok(())
    }

    /// Compute benchmark `(VaR, ES)` from a historical benchmark P&L sample according to `kind`.
    ///
    /// Supports [`BacktestBenchmarkKind::HistoricalSimulation`],
    /// [`BacktestBenchmarkKind::HistoricalTaylorSensi`], and
    /// [`BacktestBenchmarkKind::ParametricNormal`].
    pub fn benchmark_var_and_es(
        &self,
        benchmark_pnls: &[f64],
        kind: BacktestBenchmarkKind,
    ) -> Result<(f64, f64), MarketRiskBacktestError> {
        self.validate_config()?;
        if benchmark_pnls.is_empty() {
            return Err(MarketRiskBacktestError::EmptySeries);
        }
        let mut scale = 0.0_f64;
        for &pnl in benchmark_pnls {
            if !pnl.is_finite() {
                return Err(MarketRiskBacktestError::NonFiniteValue("benchmark_pnls"));
            }
            scale = scale.max(pnl.abs());
        }
        if self.confidence <= 0.5 {
            return Err(MarketRiskBacktestError::InvalidBenchmark(
                "benchmark VaR/ES calculation requires confidence > 0.5".into(),
            ));
        }

        let (var, es) = match kind {
            BacktestBenchmarkKind::HistoricalSimulation
            | BacktestBenchmarkKind::HistoricalTaylorSensi => {
                empirical_var_and_es(benchmark_pnls, self.confidence)
            }
            BacktestBenchmarkKind::ParametricNormal => {
                // Normalize before squaring and restore cash units only after combining moments.
                if scale == 0.0 {
                    return Ok((0.0, 0.0));
                }
                let n = benchmark_pnls.len();
                let sample = benchmark_pnls.iter().map(|x| x / scale);
                let mean = sample.clone().sum::<f64>() / n as f64;
                let squares = sample.map(|x| (x - mean).powi(2)).sum::<f64>();
                let std_dev = (squares / (n - 1).max(1) as f64).sqrt();
                let var = gaussian_var(mean, std_dev, self.confidence);
                let es = gaussian_expected_shortfall(mean, std_dev, self.confidence);
                (var * scale, es * scale)
            }
            BacktestBenchmarkKind::SimmMargin => return Err(MarketRiskBacktestError::InvalidBenchmark(
                "SimmMargin thresholds are supplied externally via backtest_var or backtest_bilateral_simm".into(),
            )),
        };
        if !var.is_finite() || !es.is_finite() {
            return Err(MarketRiskBacktestError::NonFiniteValue("benchmark VaR/ES"));
        }
        Ok((var, es))
    }

    /// A loss must exceed VaR plus the buffer, or both the SIMM margin and the threshold.
    pub fn backtest_var(
        &self,
        pnls: &[f64],
        vars_or_margins: &[f64],
        benchmark: BacktestBenchmarkKind,
    ) -> Result<MarketRiskBacktestReport, MarketRiskBacktestError> {
        self.run_one_sided_backtest(pnls, vars_or_margins, None, benchmark)
    }

    /// Run a one-sided VaR or margin backtest against a constant risk threshold `var_or_margin`.
    pub fn backtest_var_scalar(
        &self,
        pnls: &[f64],
        var_or_margin: f64,
        benchmark: BacktestBenchmarkKind,
    ) -> Result<MarketRiskBacktestReport, MarketRiskBacktestError> {
        if pnls.is_empty() {
            return Err(MarketRiskBacktestError::EmptySeries);
        }
        if !var_or_margin.is_finite() {
            return Err(MarketRiskBacktestError::NonFiniteValue("var_or_margin"));
        }
        let thresholds = vec![var_or_margin; pnls.len()];
        self.run_one_sided_backtest(pnls, &thresholds, None, benchmark)
    }

    /// Run a joint VaR + Expected Shortfall backtest (Basel traffic-light, Kupiec POF,
    /// Christoffersen Markov/CC, and Acerbi–Szekely $Z_1$/$Z_2$).
    pub fn backtest_var_and_es(
        &self,
        pnls: &[f64],
        vars: &[f64],
        expected_shortfalls: &[f64],
        benchmark: BacktestBenchmarkKind,
    ) -> Result<MarketRiskBacktestReport, MarketRiskBacktestError> {
        self.run_one_sided_backtest(pnls, vars, Some(expected_shortfalls), benchmark)
    }

    /// Run a joint VaR + Expected Shortfall backtest against constant `(var, es)` forecasts.
    pub fn backtest_var_and_es_scalar(
        &self,
        pnls: &[f64],
        var: f64,
        es: f64,
        benchmark: BacktestBenchmarkKind,
    ) -> Result<MarketRiskBacktestReport, MarketRiskBacktestError> {
        if pnls.is_empty() {
            return Err(MarketRiskBacktestError::EmptySeries);
        }
        if !var.is_finite() {
            return Err(MarketRiskBacktestError::NonFiniteValue("var"));
        }
        if !es.is_finite() || es <= 0.0 {
            return Err(MarketRiskBacktestError::NonPositiveExpectedShortfall {
                index: 0,
                value: es,
            });
        }
        let vars = vec![var; pnls.len()];
        let ess = vec![es; pnls.len()];
        self.run_one_sided_backtest(pnls, &vars, Some(&ess), benchmark)
    }

    /// Run a bilateral Call & Post SIMM Initial Margin backtest matching
    /// `ore::analytics::MarketRiskBacktest::SummaryResults`.
    ///
    /// - Call exceptions: `pnls[t] > call_margins[t].max(exception_threshold)`
    /// - Post exceptions: `-pnls[t] > post_margins[t].max(exception_threshold)`
    pub fn backtest_bilateral_simm(
        &self,
        pnls: &[f64],
        call_margins: &[f64],
        post_margins: &[f64],
    ) -> Result<BilateralSimmBacktestSummary, MarketRiskBacktestError> {
        self.validate_config()?;
        if pnls.is_empty() {
            return Err(MarketRiskBacktestError::EmptySeries);
        }
        let n = pnls.len();
        if call_margins.len() != n {
            return Err(MarketRiskBacktestError::LengthMismatch {
                expected: n,
                actual: call_margins.len(),
            });
        }
        if post_margins.len() != n {
            return Err(MarketRiskBacktestError::LengthMismatch {
                expected: n,
                actual: post_margins.len(),
            });
        }
        if pnls.iter().any(|x| !x.is_finite()) {
            return Err(MarketRiskBacktestError::NonFiniteValue("pnls"));
        }
        for (i, &m) in call_margins.iter().enumerate() {
            if !m.is_finite() || m < 0.0 {
                return Err(MarketRiskBacktestError::InvalidMargin { index: i, value: m });
            }
        }
        for (i, &m) in post_margins.iter().enumerate() {
            if !m.is_finite() || m < 0.0 {
                return Err(MarketRiskBacktestError::InvalidMargin { index: i, value: m });
            }
        }

        // Call side tests positive P&L exceeding call_margin -> negate P&L to reuse one-sided engine.
        let negated_pnls: Vec<f64> = pnls.iter().map(|&p| -p).collect();
        let call_report = self.run_one_sided_backtest(
            &negated_pnls,
            call_margins,
            None,
            BacktestBenchmarkKind::SimmMargin,
        )?;
        let post_report = self.run_one_sided_backtest(
            pnls,
            post_margins,
            None,
            BacktestBenchmarkKind::SimmMargin,
        )?;

        Ok(BilateralSimmBacktestSummary {
            observations: n,
            call_value: call_report.mean_risk_threshold,
            call_exceptions: call_report.exceptions,
            post_value: post_report.mean_risk_threshold,
            post_exceptions: post_report.exceptions,
            rag_bounds: call_report.basel.rag_bounds,
            call_report,
            post_report,
        })
    }

    /// Run a bilateral Call & Post SIMM backtest with scalar Call and Post IM amounts.
    pub fn backtest_bilateral_simm_scalar(
        &self,
        pnls: &[f64],
        call_margin: f64,
        post_margin: f64,
    ) -> Result<BilateralSimmBacktestSummary, MarketRiskBacktestError> {
        if pnls.is_empty() {
            return Err(MarketRiskBacktestError::EmptySeries);
        }
        let calls = vec![call_margin; pnls.len()];
        let posts = vec![post_margin; pnls.len()];
        self.backtest_bilateral_simm(pnls, &calls, &posts)
    }

    fn run_one_sided_backtest(
        &self,
        pnls: &[f64],
        vars_or_margins: &[f64],
        expected_shortfalls: Option<&[f64]>,
        benchmark: BacktestBenchmarkKind,
    ) -> Result<MarketRiskBacktestReport, MarketRiskBacktestError> {
        self.validate_config()?;
        if pnls.is_empty() {
            return Err(MarketRiskBacktestError::EmptySeries);
        }
        let n = pnls.len();
        if vars_or_margins.len() != n {
            return Err(MarketRiskBacktestError::LengthMismatch {
                expected: n,
                actual: vars_or_margins.len(),
            });
        }
        if let Some(ess) = expected_shortfalls
            && ess.len() != n
        {
            return Err(MarketRiskBacktestError::LengthMismatch {
                expected: n,
                actual: ess.len(),
            });
        }

        let mut flags = Vec::with_capacity(n);
        let mut exception_indices = Vec::new();
        let mut threshold_sum = 0.0_f64;
        let mut max_loss = f64::NEG_INFINITY;

        for i in 0..n {
            let pnl = pnls[i];
            let thr = vars_or_margins[i];
            if !pnl.is_finite() {
                return Err(MarketRiskBacktestError::NonFiniteValue("pnls"));
            }
            if !thr.is_finite() {
                return Err(MarketRiskBacktestError::NonFiniteValue("vars_or_margins"));
            }
            if matches!(benchmark, BacktestBenchmarkKind::SimmMargin) && thr < 0.0 {
                return Err(MarketRiskBacktestError::InvalidMargin {
                    index: i,
                    value: thr,
                });
            }
            let loss = -pnl;
            if loss > max_loss {
                max_loss = loss;
            }
            threshold_sum += thr;
            let eff_thr = match benchmark {
                BacktestBenchmarkKind::SimmMargin => thr.max(self.exception_threshold),
                _ => thr + self.exception_threshold,
            };
            let is_exc = loss > eff_thr;
            flags.push(is_exc);
            if is_exc {
                exception_indices.push(i);
            }
        }

        let exceptions = exception_indices.len();
        let mean_risk_threshold = if threshold_sum.is_finite() {
            threshold_sum / n as f64
        } else {
            vars_or_margins.iter().map(|v| v / f64::MAX).sum::<f64>() / n as f64 * f64::MAX
        };
        let basel = basel_traffic_light(n, exceptions, self.confidence, self.rag_levels)?;
        let kupiec = kupiec_pof_test(n, exceptions, self.confidence)?;
        let christoffersen = christoffersen_test(&flags, self.confidence)?;
        let acerbi_szekely = expected_shortfalls
            .map(|ess| {
                let stats =
                    acerbi_statistics(pnls, vars_or_margins, ess, self.confidence, |i| flags[i])?;
                Ok(acerbi_report(n, self.confidence, stats))
            })
            .transpose()?;

        Ok(MarketRiskBacktestReport {
            benchmark,
            observations: n,
            exceptions,
            exception_indices,
            confidence: self.confidence,
            exception_threshold: self.exception_threshold,
            mean_risk_threshold,
            max_loss,
            basel,
            kupiec,
            christoffersen,
            acerbi_szekely,
        })
    }
}
