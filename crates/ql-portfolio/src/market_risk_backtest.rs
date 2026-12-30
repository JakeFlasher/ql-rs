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
//!   $LR_{\text{cc}} = LR_{\text{uc, transitions}} + LR_{\text{ind}}$) with transition counts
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
//!   At zero buffer under the true data-generating law ($\mathbb{P}(L_t > \mathrm{VaR}_t) = 1 - c$ and
//!   $\mathbb{E}[L_t \mid L_t > \mathrm{VaR}_t] = \mathrm{ES}_t$), both statistics satisfy
//!   $\mathbb{E}[Z_1 \mid N_{\text{exc}} > 0] = 0$ and $\mathbb{E}(Z_2) = 0$; negative values
//!   indicate Expected Shortfall underestimation.

use ql_ad::{Jet2Term, Real, ScaledJetCoeff as Wide, TapeScope};
use ql_math::sample_moments::{AntitheticMean, MonteCarloMoments, OrderedRiskSum};
use ql_math::scaled_math::{frexp, scalbn};
use ql_math::{binomial_cdf, erfc, try_incomplete_beta_f64};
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

/// Historical Basel VaR traffic light (BCBS 1996, Table 2). The FRTB
/// capital multiplier uses the distinct MAR32.9 schedule in `ql-xva`.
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
    /// Conditional coverage ($\sim \chi^2_2$) uses transition outcomes only.
    /// The standalone Kupiec report includes the initial observation.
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
/// At zero buffer under the continuous null, $\mathbb{E}[Z_1 \mid N_{\text{exc}} > 0] = 0$ and $\mathbb{E}(Z_2) = 0$;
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

// Short panels can put an exact dyadic probability at a zone boundary.
// Sum positive masses with extra precision to preserve ties and adjacent levels.
fn short_binomial_sum(n: usize, k: usize, q: Wide) -> Wide {
    let p = Wide::from_f64(1.) - q;
    let mut mass = (0..n).fold(Wide::from_f64(1.), |x, _| x * q);
    let mut total = mass;
    for j in 0..k {
        mass = mass * (n - j) as f64 * p / (j + 1) as f64 / q;
        total = total + mass;
    }
    total
}

// P(X >= k) is a lower binomial tail for the number of non-exceptions.
// Passing confidence directly avoids rounding 1 - c to one.
fn binomial_upper_tail_at(
    n: usize,
    k: usize,
    confidence: f64,
) -> Result<Wide, MarketRiskBacktestError> {
    let one = Wide::from_f64(1.);
    if k == 0 {
        return Ok(one);
    }
    if n <= 64 {
        return Ok(short_binomial_sum(
            n,
            n - k,
            one - Wide::from_f64(confidence),
        ));
    }
    let tail = binomial_cdf((n - k) as u64, n as u64, confidence);
    if tail.is_finite() {
        Ok(Wide::from_f64(tail))
    } else {
        Err(MarketRiskBacktestError::Math("binomial upper tail".into()))
    }
}

fn binomial_cdf_at(n: usize, k: usize, confidence: f64) -> Result<f64, MarketRiskBacktestError> {
    if 1. - (1. - confidence) == confidence {
        return Ok(binomial_upper_tail_at(n, n - k, 1. - confidence)?.to_f64());
    }
    if k == n {
        return Ok(1.);
    }
    if n <= 64 {
        return Ok(short_binomial_sum(n, k, Wide::from_f64(confidence)).to_f64());
    }
    try_incomplete_beta_f64((n - k) as f64, (k + 1) as f64, confidence)
        .map_err(|e| MarketRiskBacktestError::Math(e.to_string()))
}

// Only a cutoff within rounding error needs a higher precision comparison.
// Sum the masses on either side relative to P(X=k), avoiding log-gammas.
fn covers_at_boundary(n: usize, k: usize, confidence: f64, level: f64) -> bool {
    let one = Wide::from_f64(1.);
    let q = Wide::from_f64(confidence);
    let p = one - q;
    let relative = |distance: usize, odds: Wide| {
        let mut term = one;
        let mut sum = Wide::ZERO;
        for i in (1..=distance).rev() {
            term = term * odds * i as f64 / (n - i + 1) as f64;
            sum = sum + term;
            if term.exp2 < sum.exp2 - 110 {
                break;
            }
        }
        sum
    };
    let covered = one + relative(k, q / p);
    let missed = relative(n - k, p / q);
    (covered * (1. - level) - missed * level).hi >= 0.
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
        let tail = binomial_upper_tail_at(n, mid + 1, confidence)?;
        let gap = tail - Wide::from_f64(1. - level);
        // The recurrence needs exact integer multipliers. Beyond 2^53
        // binomial_cdf retains the full integer offset in its beta argument.
        let covered = if n > 64
            && (n as u64) <= 1 << 53
            && !(confidence == 0.5 && mid == n - mid - 1)
            && gap.to_f64().abs() <= 256. * f64::EPSILON * (1. - level)
        {
            covers_at_boundary(n, mid, confidence, level)
        } else {
            gap.hi <= 0.
        };
        if covered {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(lo)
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
    let binomial_upper_tail =
        binomial_upper_tail_at(observations, exceptions, confidence)?.to_f64();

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

// x log(x/e) - (x-e). Supply the residual separately to retain nearly
// independent counts and departures from the nominal failure probability.
pub(crate) fn deviance_term<T: Real>(x: T, expected: T, delta: T) -> T {
    if x.val() == 0. {
        return expected;
    }
    if delta.val().abs() > 0.5 * expected.val() {
        return x * ql_math::scaled_math::log_ratio(x, expected) - delta;
    }
    let u = delta / expected;
    if u.val().abs() < 1e-3 {
        // (1+u) log(1+u) - u, expanded about the null.
        let mut series = T::zero();
        for k in (2..=8.max(T::derivative_order() + 5)).rev() {
            series = T::from_f64(1. / (k * (k - 1)) as f64) - u * series;
        }
        return delta * u * series;
    }
    x * u.ln_1p() - delta
}

pub(crate) fn coverage_lr<T: Real>(hits: T, misses: T, p: T, q: T) -> T {
    let n = hits + misses;
    if hits.val() == 0. {
        return -misses * (if p.val() < 0.5 { (-p).ln_1p() } else { q.ln() }) * 2.;
    }
    if misses.val() == 0. {
        return -hits * (if q.val() < 0.5 { (-q).ln_1p() } else { p.ln() }) * 2.;
    }
    let delta = if p.val() < 0.5 {
        (-n).mul_add(p, hits)
    } else {
        n.mul_add(q, -misses)
    };
    (deviance_term(hits, n * p, delta) + deviance_term(misses, n * q, -delta)) * 2.
}

pub(crate) fn kupiec_lr<T: Real>(observations: usize, exceptions: usize, confidence: T) -> T {
    if observations == 0 {
        return T::zero();
    }
    let x = exceptions as f64;
    let y = (observations - exceptions) as f64;
    let q = confidence.val();
    let p = 1. - q;
    let lr_uc = if observations as u64 > 1 << 53 && x > 0. && y > 0. {
        // Keep a one-count deviation visible even above the binary64 integer limit.
        let exact = |n: usize| {
            let high = n as f64;
            Wide::from_dd_exp2(high, (n as i128 - high as i128) as f64, 0)
        };
        let n = exact(observations);
        let d = (n * q - exact(observations - exceptions)).to_f64();
        (deviance_term(x, (n * p).to_f64(), d) + deviance_term(y, (n * q).to_f64(), -d)) * 2.
    } else {
        coverage_lr(x, y, p, q)
    };
    if !confidence.has_nonzero_derivative_lanes() {
        return T::from_f64(lr_uc);
    }
    // Only the nominal likelihood depends on the confidence. For higher
    // orders keep its full variation about the stable primal value.
    if T::derivative_order() > 2 {
        let h = confidence - q;
        let mut value = T::from_f64(lr_uc);
        if x > 0. {
            value -= (-h / p).ln_1p() * (2. * x);
        }
        if y > 0. {
            value -= (h / q).ln_1p() * (2. * y);
        }
        return value;
    }
    let q = Wide::from_f64(q);
    let p = Wide::from_f64(1.) - q;
    let a = Wide::from_f64(2. * x) / p;
    let b = Wide::from_f64(2. * y) / q;
    T::lift_jet2(
        &[confidence],
        lr_uc,
        &Jet2Term {
            grad: [a - b],
            hess: [[a / p + b / q]],
        },
    )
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
    let lr_uc = kupiec_lr(observations, exceptions, confidence);

    Ok(KupiecPofResult {
        observations,
        exceptions,
        confidence,
        nominal_failure_rate: 1. - confidence,
        empirical_failure_rate: exceptions as f64 / observations as f64,
        lr_uc,
        p_value: chi2_df1_sf(lr_uc),
    })
}

pub(crate) fn exception_counts(flags: impl IntoIterator<Item = bool>) -> (usize, [usize; 4]) {
    let mut previous = None;
    let mut exceptions = 0;
    let mut counts = [0; 4];
    for flag in flags {
        let hit = usize::from(flag);
        exceptions += hit;
        if let Some(prev) = previous {
            counts[prev * 2 + hit] += 1;
        }
        previous = Some(hit);
    }
    (exceptions, counts)
}

pub(crate) fn independence_lr<T: Real>([a, b, c, d]: [T; 4]) -> T {
    let n0 = a + b;
    let n1 = c + d;
    let m = n0 + n1;
    if n0.val() == 0. || n1.val() == 0. {
        return T::zero();
    }
    // All four observed-minus-expected cells have the same magnitude.
    let one = Wide::from_f64(1.);
    let delta = T::sum_products(&[(one, [a, d]), (-one, [b, c])]) / m;
    (deviance_term(a, n0 * (a + c) / m, delta)
        + deviance_term(b, n0 * (b + d) / m, -delta)
        + deviance_term(c, n1 * (a + c) / m, -delta)
        + deviance_term(d, n1 * (b + d) / m, delta))
        * 2.
}

/// [Christoffersen (1998), pp. 845–847](https://users.ssc.wisc.edu/~behansen/718/Christoffersen1998.pdf#page=7).
/// Condition on the first flag in both likelihoods. The coverage term in
/// `lr_cc` counts `n01 + n11` hits in `N - 1` transitions. A single flag
/// gives no transitions, zero log ratios and survival probabilities of one.
pub fn christoffersen_test(
    exceptions: &[bool],
    confidence: f64,
) -> Result<ChristoffersenResult, MarketRiskBacktestError> {
    if exceptions.is_empty() {
        return Err(MarketRiskBacktestError::EmptySeries);
    }
    validate_confidence(confidence)?;

    let observations = exceptions.len();
    let (total_exceptions, counts) = exception_counts(exceptions.iter().copied());
    let [n00, n01, n10, n11] = counts;

    let n0 = n00 + n01;
    let n1 = n10 + n11;
    let m = n0 + n1;

    let pi_01 = (n0 > 0).then(|| n01 as f64 / n0 as f64);
    let pi_11 = (n1 > 0).then(|| n11 as f64 / n1 as f64);
    let pi_pooled = (m > 0).then(|| (n01 + n11) as f64 / m as f64);

    let lr_ind = independence_lr(counts.map(|x| x as f64));
    let lr_cc = kupiec_lr(m, n01 + n11, confidence) + lr_ind;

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

fn scaled_tail_ratio<T: Real>(loss: T, es: T, count: f64) -> T {
    // Dividing in this order avoids overflowing a single ratio or ES times
    // the count when their final quotient is representable.
    if count > 1. && es.val() < 1. {
        loss / (es * count)
    } else {
        loss / es / count
    }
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
        let mut score = OrderedRiskSum::default();
        for i in 0..pnls.len() {
            let (pnl, var, es) = (pnls[i], vars[i], expected_shortfalls[i]);
            validate_joint_forecast("FZ0", i, pnl, var, es)?;
            score.add((es.ln() + (var - es) / es) / n);
            if -pnl.val() > var.val() {
                score.add(scaled_tail_ratio(-pnl - var, es, tail));
            }
        }
        let score = score.value();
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
        let (mean, z2, n_exc) = acerbi_tail_ratios(
            pnls,
            vars,
            expected_shortfalls,
            confidence,
            exception_threshold,
        )?;
        Ok((mean.map(|r| T::one() - r), z2, n_exc))
    })
}

fn acerbi_tail_ratios<T: Real>(
    pnls: &[T],
    vars: &[T],
    expected_shortfalls: &[T],
    confidence: f64,
    exception_threshold: f64,
) -> Result<(Option<T>, T, usize), MarketRiskBacktestError> {
    validate_tail_series(pnls, vars, expected_shortfalls, confidence)?;
    validate_threshold(exception_threshold)?;
    acerbi_statistics(pnls, vars, expected_shortfalls, confidence, |i| {
        -pnls[i].val() > vars[i].val() + exception_threshold
    })
}

fn acerbi_statistics<T: Real>(
    pnls: &[T],
    vars: &[T],
    expected_shortfalls: &[T],
    confidence: f64,
    is_exception: impl Fn(usize) -> bool,
) -> Result<(Option<T>, T, usize), MarketRiskBacktestError> {
    let n = pnls.len() as f64;
    let mut n_exc = 0usize;
    let mut scale = 1.;
    for i in 0..pnls.len() {
        validate_tail_row(i, pnls[i], vars[i], expected_shortfalls[i])?;
        if is_exception(i) {
            n_exc += 1;
            if pnls[i].val().abs() / expected_shortfalls[i].val() >= f64::MAX / n {
                scale = n;
            }
        }
    }

    let mut ratio_sum = OrderedRiskSum::default();
    for i in 0..pnls.len() {
        if is_exception(i) {
            ratio_sum.add(scaled_tail_ratio(-pnls[i], expected_shortfalls[i], scale));
        }
    }
    let ratio_sum = ratio_sum.value();
    let mean = (n_exc > 0).then(|| ratio_sum / (n_exc as f64 / scale));
    let z2 = T::one() - ratio_sum / ((n / scale) * (1.0 - confidence));
    if mean.is_some_and(|v| !v.all_lanes_finite()) || !z2.all_lanes_finite() {
        return Err(MarketRiskBacktestError::NonFiniteValue(
            "Acerbi-Szekely Z1/Z2",
        ));
    }
    Ok((mean, z2, n_exc))
}

/// Acerbi–Szekely (2014) Expected Shortfall backtest returning `Z_1`, `Z_2`, and tail ratio diagnostics.
pub fn acerbi_szekely_es_backtest(
    pnls: &[f64],
    vars: &[f64],
    expected_shortfalls: &[f64],
    confidence: f64,
    exception_threshold: f64,
) -> Result<AcerbiSzekelyBacktestResult, MarketRiskBacktestError> {
    let stats = acerbi_tail_ratios(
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
    (mean, z2, exceptions): (Option<f64>, f64, usize),
) -> AcerbiSzekelyBacktestResult {
    AcerbiSzekelyBacktestResult {
        observations,
        exceptions,
        confidence,
        z1: mean.map(|v| 1. - v),
        z2,
        mean_exceedance_loss_to_es_ratio: mean,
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
                if benchmark_pnls.len() == 1 || scale == 0. {
                    let loss = -benchmark_pnls[0];
                    return Ok((loss, loss));
                }
                // Binary scaling preserves a narrow spread. Restore cash
                // only after combining mean and sample standard deviation.
                let unit = scalbn(0.5, frexp(scale).1);
                let mut sample = MonteCarloMoments::in_path_order();
                let invalid = |_| MarketRiskBacktestError::NonFiniteValue("benchmark moments");
                for &pnl in benchmark_pnls {
                    sample.push(pnl / unit).map_err(invalid)?;
                }
                let (mean, se) = sample.estimate().map_err(invalid)?;
                let std_dev = se * (sample.count() as f64).sqrt();
                let var = gaussian_var(mean, std_dev, self.confidence);
                let es = gaussian_expected_shortfall(mean, std_dev, self.confidence);
                (var * unit, es * unit)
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
        let mut thresholds = AntitheticMean::new(false);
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
            thresholds.push(thr);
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
        let mean_risk_threshold = thresholds
            .finish()
            .map_err(|_| MarketRiskBacktestError::NonFiniteValue("mean threshold"))?;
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
