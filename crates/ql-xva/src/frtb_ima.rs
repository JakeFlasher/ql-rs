//! Basel III `MAR30–MAR33` Internal Models Approach (`FRTB-IMA`) capital engine.
//!
//! Covers the 90-block liquidity-adjusted Expected Shortfall cascade (`IMCC`, `MAR33.1–15`),
//! Risk Factor Eligibility Test (`RFET`, `MAR31.12`), Non-Modellable Risk Factor (`NMRF`)
//! Stressed Expected Shortfall (`SES`, `MAR33.16–17`), 250-day desk VaR backtesting and
//! P&L Attribution Test (`PLAT`, `MAR32`) with exact mid-rank Spearman correlation and
//! two-sample Kolmogorov–Smirnov statistics, Amber `PLAT` surcharge `H`, and 60-day rolling
//! Aggregate Capital Requirement (`ACR`, `MAR33.41–43`).

use ql_ad::Real;
use std::error::Error;
use std::fmt;

/// Statutory Basel `MAR33.3` tail confidence level (`97.5%`) for Expected Shortfall.
pub const DEFAULT_IMA_CONFIDENCE: f64 = 0.975;

/// Statutory Basel `MAR33.15` unconstrained-vs-constrained aggregation weight (`0.5`).
pub const DEFAULT_RHO_IMCC: f64 = 0.5;

/// Statutory Basel `MAR33.17` correlation across non-idiosyncratic NMRFs (`0.6`).
pub const DEFAULT_RHO_SES: f64 = 0.6;

/// Statutory Basel `MAR33.12` minimum reduced-to-full risk factor coverage ratio (`75%`).
pub const DEFAULT_REDUCED_SET_MIN_RATIO: f64 = 0.75;

/// Minimum scenario count required for empirical tail Expected Shortfall estimation.
pub const MIN_IMA_SCENARIOS: usize = 20;

/// Guard threshold below which a denominator Expected Shortfall is treated as zero.
pub const IMA_DENOMINATOR_FLOOR: f64 = 1e-15;

/// Errors returned by the Basel III `MAR30–MAR33` `FRTB-IMA` capital and attribution engines.
#[derive(Clone, Debug, PartialEq)]
pub enum BaselFrtbImaError {
    /// Mismatched or empty vector/matrix dimensions.
    InvalidDimension(String),
    /// `NaN` or infinite numerical input or output.
    NonFiniteInput(String),
    /// Fewer than [`MIN_IMA_SCENARIOS`] scenarios supplied to an ES block.
    InsufficientScenarios {
        scope: String,
        count: usize,
        min_required: usize,
    },
    /// Reduced risk-factor set explains less than `75%` of full-set unconstrained ES (`MAR33.12`).
    InsufficientReducedSetCoverage { ratio: f64 },
    /// Duplicate trading desk identifier.
    DuplicateDeskId(String),
    /// Out-of-range model parameter (confidence level, correlation, negative standalone charge).
    InvalidParameter(String),
    /// Linear program in Clarke subdifferential verification is infeasible, unbounded, or exceeded pivot cap.
    LpSolverFailure(String),
}

impl fmt::Display for BaselFrtbImaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimension(msg) => write!(f, "invalid FRTB-IMA dimension: {msg}"),
            Self::NonFiniteInput(msg) => write!(f, "non-finite FRTB-IMA value: {msg}"),
            Self::InsufficientScenarios {
                scope,
                count,
                min_required,
            } => write!(
                f,
                "insufficient scenarios in {scope}: got {count}, need at least {min_required}"
            ),
            Self::InsufficientReducedSetCoverage { ratio } => write!(
                f,
                "MAR33.12 reduced-set ES coverage ratio {ratio:.6} is below 0.75"
            ),
            Self::DuplicateDeskId(id) => write!(f, "duplicate FRTB-IMA desk identifier: {id}"),
            Self::InvalidParameter(msg) => write!(f, "invalid FRTB-IMA parameter: {msg}"),
            Self::LpSolverFailure(msg) => write!(f, "Clarke LP solver failure: {msg}"),
        }
    }
}

impl Error for BaselFrtbImaError {}

/// Five constrained regulatory risk classes in `MAR33.14–15`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImaRiskClass {
    InterestRate,
    Equity,
    Fx,
    Commodity,
    CreditSpread,
}

impl ImaRiskClass {
    /// Ordered list of all five constrained `FRTB-IMA` risk classes.
    pub const ALL: [Self; 5] = [
        Self::InterestRate,
        Self::Equity,
        Self::Fx,
        Self::Commodity,
        Self::CreditSpread,
    ];

    /// Zero-based index in `0..5`.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::InterestRate => 0,
            Self::Equity => 1,
            Self::Fx => 2,
            Self::Commodity => 3,
            Self::CreditSpread => 4,
        }
    }

    /// Short regulatory label.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::InterestRate => "IR",
            Self::Equity => "EQ",
            Self::Fx => "FX",
            Self::Commodity => "Comm",
            Self::CreditSpread => "Credit",
        }
    }
}

/// Six `IMCC` diversification scopes: unconstrained `All` plus five single-class scopes (`MAR33.14–15`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImaScope {
    All,
    RiskClass(ImaRiskClass),
}

impl ImaScope {
    /// Ordered list of all six `IMCC` scopes (`0 = All`, `1..=5 = IR, EQ, FX, Comm, Credit`).
    pub const ALL: [Self; 6] = [
        Self::All,
        Self::RiskClass(ImaRiskClass::InterestRate),
        Self::RiskClass(ImaRiskClass::Equity),
        Self::RiskClass(ImaRiskClass::Fx),
        Self::RiskClass(ImaRiskClass::Commodity),
        Self::RiskClass(ImaRiskClass::CreditSpread),
    ];

    /// Zero-based scope index in `0..6`.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::All => 0,
            Self::RiskClass(rc) => rc.index() + 1,
        }
    }

    /// Inverse lookup from `0..6`.
    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::All),
            1 => Some(Self::RiskClass(ImaRiskClass::InterestRate)),
            2 => Some(Self::RiskClass(ImaRiskClass::Equity)),
            3 => Some(Self::RiskClass(ImaRiskClass::Fx)),
            4 => Some(Self::RiskClass(ImaRiskClass::Commodity)),
            5 => Some(Self::RiskClass(ImaRiskClass::CreditSpread)),
            _ => None,
        }
    }

    /// Short human-readable scope name.
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::RiskClass(rc) => rc.label(),
        }
    }
}

/// Five supervisory liquidity horizons (`MAR33.4`, `MAR33.12`) with base horizon `10` days.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImaLiquidityHorizon {
    Days10,
    Days20,
    Days40,
    Days60,
    Days120,
}

impl ImaLiquidityHorizon {
    /// Ordered cascade `j = 1..=5` (`10d, 20d, 40d, 60d, 120d`).
    pub const ALL: [Self; 5] = [
        Self::Days10,
        Self::Days20,
        Self::Days40,
        Self::Days60,
        Self::Days120,
    ];

    /// Liquidity horizon length in trading days (`LH_j`).
    #[inline]
    pub const fn days(self) -> u32 {
        match self {
            Self::Days10 => 10,
            Self::Days20 => 20,
            Self::Days40 => 40,
            Self::Days60 => 60,
            Self::Days120 => 120,
        }
    }

    /// Zero-based cascade index in `0..5` corresponding to `j = 1..=5`.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::Days10 => 0,
            Self::Days20 => 1,
            Self::Days40 => 2,
            Self::Days60 => 3,
            Self::Days120 => 4,
        }
    }

    /// Squared liquidity-horizon cascade weight `(LH_j - LH_{j-1}) / 10.0` (`1.0` for `j = 1`).
    #[inline]
    pub const fn cascade_weight_sq(self) -> f64 {
        match self {
            Self::Days10 => 1.0,
            Self::Days20 => 1.0,
            Self::Days40 => 2.0,
            Self::Days60 => 2.0,
            Self::Days120 => 6.0,
        }
    }

    /// Liquidity-horizon cascade scaling weight `w_1 = 1.0`, `w_j = sqrt((LH_j - LH_{j-1}) / 10.0)`.
    #[inline]
    pub fn cascade_weight(self) -> f64 {
        match self {
            Self::Days10 | Self::Days20 => 1.0,
            Self::Days40 | Self::Days60 => 2.0_f64.sqrt(),
            Self::Days120 => 6.0_f64.sqrt(),
        }
    }
}

/// Three calibration period / factor-set combinations in `MAR33.5–7`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ImaPeriodSet {
    /// Full set of modellable risk factors calibrated to the current 12-month period (`ES_{F,C}`).
    FullCurrent,
    /// Reduced subset of modellable risk factors calibrated to the current 12-month period (`ES_{R,C}`).
    ReducedCurrent,
    /// Reduced subset of modellable risk factors calibrated to the 12-month stressed period (`ES_{R,S}`).
    ReducedStressed,
}

impl ImaPeriodSet {
    /// Ordered list `[FullCurrent, ReducedCurrent, ReducedStressed]`.
    pub const ALL: [Self; 3] = [
        Self::FullCurrent,
        Self::ReducedCurrent,
        Self::ReducedStressed,
    ];

    /// Zero-based index in `0..3`.
    #[inline]
    pub const fn index(self) -> usize {
        match self {
            Self::FullCurrent => 0,
            Self::ReducedCurrent => 1,
            Self::ReducedStressed => 2,
        }
    }

    /// Short period-set code (`FC`, `RC`, `RS`).
    #[inline]
    pub const fn label(self) -> &'static str {
        match self {
            Self::FullCurrent => "FC",
            Self::ReducedCurrent => "RC",
            Self::ReducedStressed => "RS",
        }
    }
}

/// Compute exact tail mass `S * (1 - alpha)` with near-integer snapping (`<= 1e-12`) to avoid
/// IEEE-754 `1.0 - alpha` cancellation artifacts when `S * (1 - alpha)` is mathematically exact.
#[inline]
pub(crate) fn exact_tail_parameters(
    num_scenarios: usize,
    alpha: f64,
) -> Result<(f64, usize, f64), BaselFrtbImaError> {
    if !alpha.is_finite() || !(0.0..1.0).contains(&alpha) {
        return Err(BaselFrtbImaError::InvalidParameter(format!(
            "confidence alpha={alpha} must lie strictly in (0, 1)"
        )));
    }
    let tail_prob = if alpha == 0.975 {
        0.025
    } else if alpha == 0.99 {
        0.01
    } else {
        1.0 - alpha
    };
    let raw_mass = (num_scenarios as f64) * tail_prob;
    if !raw_mass.is_finite() || raw_mass <= 0.0 {
        return Err(BaselFrtbImaError::InvalidParameter(
            "non-positive expected shortfall tail mass".to_owned(),
        ));
    }
    let rounded = raw_mass.round();
    let tail_mass = if (raw_mass - rounded).abs() <= 1e-12 * raw_mass.max(1.0) {
        rounded
    } else {
        raw_mass
    };
    let k_tail = (tail_mass.floor() as usize).min(num_scenarios);
    let theta = if k_tail >= num_scenarios {
        0.0
    } else {
        (tail_mass - (k_tail as f64)).max(0.0)
    };
    Ok((tail_mass, k_tail, theta))
}

/// Detailed result of empirical Acerbi–Tasche Expected Shortfall evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct EmpiricalEsResult {
    /// Exact Acerbi–Tasche Expected Shortfall at confidence `alpha`.
    pub es: f64,
    /// Empirical `alpha`-VaR loss cutoff `L_{(k_tail + 1)}` (or `L_{(k_tail)}` when `theta == 0`).
    pub var_quantile: f64,
    /// Number of full-weight worst scenarios `k_tail = floor(S * (1 - alpha))`.
    pub tail_full_count: usize,
    /// Fractional boundary weight `theta = S * (1 - alpha) - k_tail`.
    pub tail_fractional_weight: f64,
    /// Scenario indices sorted in descending loss order with deterministic index tie-breaking.
    pub sorted_scenario_indices: Vec<usize>,
}

/// Compute exact empirical Acerbi–Tasche Expected Shortfall at confidence `alpha` (`S >= 20`).
///
/// Losses are sorted in descending order `L_{(1)} >= ... >= L_{(S)}` with deterministic
/// ascending scenario-index tie-breaking. With `k_tail = floor(S * (1 - alpha))` and
/// `theta = S * (1 - alpha) - k_tail`, returns
/// `(sum_{i=1}^{k_tail} L_{(i)} + theta * L_{(k_tail + 1)}) / (S * (1 - alpha))`.
pub fn compute_empirical_es_acerbi_tasche(
    losses: &[f64],
    alpha: f64,
) -> Result<EmpiricalEsResult, BaselFrtbImaError> {
    if losses.len() < MIN_IMA_SCENARIOS {
        return Err(BaselFrtbImaError::InsufficientScenarios {
            scope: "empirical_es".to_owned(),
            count: losses.len(),
            min_required: MIN_IMA_SCENARIOS,
        });
    }
    if losses.iter().any(|x| !x.is_finite()) {
        return Err(BaselFrtbImaError::NonFiniteInput(
            "empirical_es scenario losses".to_owned(),
        ));
    }
    let (tail_mass, k_tail, theta) = exact_tail_parameters(losses.len(), alpha)?;
    let mut order: Vec<usize> = (0..losses.len()).collect();
    order.sort_by(|&a, &b| losses[b].total_cmp(&losses[a]).then_with(|| a.cmp(&b)));

    let mut weighted_sum = 0.0_f64;
    for &idx in order.iter().take(k_tail) {
        weighted_sum += losses[idx];
    }
    if theta > 0.0 && k_tail < order.len() {
        weighted_sum += theta * losses[order[k_tail]];
    }
    let es = weighted_sum / tail_mass;
    let var_idx = if theta > 0.0 && k_tail < order.len() {
        order[k_tail]
    } else {
        order[k_tail.saturating_sub(1)]
    };

    Ok(EmpiricalEsResult {
        es,
        var_quantile: losses[var_idx],
        tail_full_count: k_tail,
        tail_fractional_weight: theta,
        sorted_scenario_indices: order,
    })
}

/// Convenience wrapper computing exact `97.5%` Acerbi–Tasche Expected Shortfall (`MAR33.3`).
#[inline]
pub fn compute_empirical_es_975(losses: &[f64]) -> Result<f64, BaselFrtbImaError> {
    Ok(compute_empirical_es_acerbi_tasche(losses, DEFAULT_IMA_CONFIDENCE)?.es)
}

/// Full 90-block (`6 scopes x 5 liquidity horizons x 3 period sets`) scenario loss container.
#[derive(Clone, Debug, PartialEq)]
pub struct Ima90BlockScenarioSet {
    /// Scenario loss vectors indexed by `blocks[scope][horizon][period]`.
    pub blocks: [[[Vec<f64>; 3]; 5]; 6],
}

impl Ima90BlockScenarioSet {
    /// Construct a 90-block scenario set from a generator `(scope, horizon, period) -> Vec<f64>`.
    pub fn from_fn(
        mut f: impl FnMut(ImaScope, ImaLiquidityHorizon, ImaPeriodSet) -> Vec<f64>,
    ) -> Self {
        let blocks = std::array::from_fn(|c| {
            let scope = ImaScope::ALL[c];
            std::array::from_fn(|j| {
                let horizon = ImaLiquidityHorizon::ALL[j];
                std::array::from_fn(|p| f(scope, horizon, ImaPeriodSet::ALL[p]))
            })
        });
        Self { blocks }
    }

    /// Borrow the scenario loss slice for `(scope, horizon, period)`.
    #[inline]
    pub fn block(
        &self,
        scope: ImaScope,
        horizon: ImaLiquidityHorizon,
        period: ImaPeriodSet,
    ) -> &[f64] {
        &self.blocks[scope.index()][horizon.index()][period.index()]
    }

    /// Mutably borrow the scenario loss vector for `(scope, horizon, period)`.
    #[inline]
    pub fn block_mut(
        &mut self,
        scope: ImaScope,
        horizon: ImaLiquidityHorizon,
        period: ImaPeriodSet,
    ) -> &mut Vec<f64> {
        &mut self.blocks[scope.index()][horizon.index()][period.index()]
    }
}

/// Output report for the 90-block `MAR33.4–15` `IMCC` calculation.
#[derive(Clone, Debug, PartialEq)]
pub struct Imcc90BlockReport {
    /// Base 10-day scenario `ES_alpha` per `(scope, horizon, period)` across all 90 blocks.
    pub block_es: [[[f64; 3]; 5]; 6],
    /// Liquidity-adjusted cascade `ES_p(c)` per `(scope, period)` (`6 x 3 = 18` values).
    pub cascade_es: [[f64; 3]; 6],
    /// Indirect stress scaling ratio `max(ES_FC(c) / ES_RC(c), 1.0)` per scope `c`.
    pub stress_ratios: [f64; 6],
    /// Indirectly stressed `IMCC(c) = ES_RS(c) * ratio_c` per scope `c`.
    pub scope_imcc: [f64; 6],
    /// Reduced-set unconstrained coverage ratio `ES_RC(All) / ES_FC(All)` (`1.0` when `ES_FC(All) <= 0`).
    pub reduced_set_coverage_ratio: f64,
    /// Aggregate `IMCC = rho_imcc * IMCC(All) + (1 - rho_imcc) * sum_{k=1}^5 IMCC(C_k)`.
    pub imcc_total: f64,
}

/// Evaluate all 90 Expected Shortfall blocks, liquidity cascades, optional `MAR33.12` `75%`
/// reduced-set coverage gate, indirect stress ratios, and total `IMCC` (`MAR33.4–15`).
pub fn compute_imcc_90_blocks(
    scenarios: &Ima90BlockScenarioSet,
    alpha: f64,
    rho_imcc: f64,
    enforce_75pct_gate: bool,
) -> Result<Imcc90BlockReport, BaselFrtbImaError> {
    if !rho_imcc.is_finite() || !(0.0..=1.0).contains(&rho_imcc) {
        return Err(BaselFrtbImaError::InvalidParameter(format!(
            "rho_imcc={rho_imcc} must lie in [0, 1]"
        )));
    }

    let mut block_es = [[[0.0_f64; 3]; 5]; 6];
    let mut cascade_es = [[0.0_f64; 3]; 6];

    for scope in ImaScope::ALL {
        let c = scope.index();
        for period in ImaPeriodSet::ALL {
            let p = period.index();
            let mut sum_sq = 0.0_f64;
            for horizon in ImaLiquidityHorizon::ALL {
                let j = horizon.index();
                let losses = scenarios.block(scope, horizon, period);
                if losses.len() < MIN_IMA_SCENARIOS {
                    return Err(BaselFrtbImaError::InsufficientScenarios {
                        scope: format!("{}:{}:{}d", scope.label(), period.label(), horizon.days()),
                        count: losses.len(),
                        min_required: MIN_IMA_SCENARIOS,
                    });
                }
                if losses.iter().any(|x| !x.is_finite()) {
                    return Err(BaselFrtbImaError::NonFiniteInput(format!(
                        "IMCC block {}:{}:{}d",
                        scope.label(),
                        period.label(),
                        horizon.days()
                    )));
                }
                let es_cjp = compute_empirical_es_acerbi_tasche(losses, alpha)?.es;
                block_es[c][j][p] = es_cjp;
                let w = horizon.cascade_weight();
                let scaled = w * es_cjp;
                sum_sq += scaled * scaled;
            }
            cascade_es[c][p] = sum_sq.sqrt();
        }
    }

    let es_fc_all = cascade_es[0][ImaPeriodSet::FullCurrent.index()];
    let es_rc_all = cascade_es[0][ImaPeriodSet::ReducedCurrent.index()];
    let reduced_set_coverage_ratio = if es_fc_all > 0.0 {
        es_rc_all / es_fc_all
    } else {
        1.0
    };
    if enforce_75pct_gate
        && es_fc_all > 0.0
        && reduced_set_coverage_ratio < DEFAULT_REDUCED_SET_MIN_RATIO
    {
        return Err(BaselFrtbImaError::InsufficientReducedSetCoverage {
            ratio: reduced_set_coverage_ratio,
        });
    }

    let mut stress_ratios = [1.0_f64; 6];
    let mut scope_imcc = [0.0_f64; 6];
    for c in 0..6 {
        let fc = cascade_es[c][ImaPeriodSet::FullCurrent.index()];
        let rc = cascade_es[c][ImaPeriodSet::ReducedCurrent.index()];
        let rs = cascade_es[c][ImaPeriodSet::ReducedStressed.index()];
        let ratio = if rc <= IMA_DENOMINATOR_FLOOR {
            1.0
        } else {
            (fc / rc).max(1.0)
        };
        stress_ratios[c] = ratio;
        scope_imcc[c] = rs * ratio;
    }

    let constrained_sum: f64 = scope_imcc[1..6].iter().sum();
    let imcc_total = rho_imcc * scope_imcc[0] + (1.0 - rho_imcc) * constrained_sum;

    Ok(Imcc90BlockReport {
        block_es,
        cascade_es,
        stress_ratios,
        scope_imcc,
        reduced_set_coverage_ratio,
        imcc_total,
    })
}

/// Diagnostic report for the `MAR31.12` Risk Factor Eligibility Test (`RFET`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RfetEligibilityReport {
    /// Count of real price observations within the trailing 365-day lookback window.
    pub observation_count_in_window: usize,
    /// Number of distinct observation dates within the 365-day window.
    pub distinct_day_count: usize,
    /// Maximum gap in days between consecutive real price observations in the window.
    pub max_consecutive_gap_days: u32,
    /// Whether `>= 24` observations on distinct days with max consecutive gap `<= 31` days holds.
    pub passes_standard_24_rule: bool,
    /// Whether `>= 100` real price observations in 12 months holds (`MAR31.12(2)`).
    pub passes_seasonal_100_rule: bool,
    /// Overall modellability status (`passes_standard_24_rule || passes_seasonal_100_rule`).
    pub is_modellable: bool,
}

/// Evaluate `MAR31.12` Risk Factor Eligibility Test (`RFET`) from real price observation day offsets.
///
/// A risk factor is modellable iff over the 365-day lookback window it either records at least
/// `24` real price observations with maximum gap `<= 31` days between consecutive observations,
/// or records at least `100` real price observations over 12 months.
pub fn evaluate_rfet_eligibility(observation_day_offsets: &[u32]) -> RfetEligibilityReport {
    if observation_day_offsets.is_empty() {
        return RfetEligibilityReport {
            observation_count_in_window: 0,
            distinct_day_count: 0,
            max_consecutive_gap_days: 365,
            passes_standard_24_rule: false,
            passes_seasonal_100_rule: false,
            is_modellable: false,
        };
    }

    let mut sorted = observation_day_offsets.to_vec();
    sorted.sort_unstable();

    let window_end = *sorted.last().unwrap_or(&0);
    let window_start = window_end.saturating_sub(365);
    let start_idx = sorted.partition_point(|&d| d < window_start);
    let in_window = &sorted[start_idx..];

    let observation_count_in_window = in_window.len();
    let mut distinct_day_count = 0_usize;
    let mut prev_day: Option<u32> = None;
    let mut max_consecutive_gap_days = 0_u32;

    for &d in in_window {
        if let Some(prev) = prev_day {
            let gap = d - prev;
            if gap > 0 {
                distinct_day_count += 1;
            }
            if gap > max_consecutive_gap_days {
                max_consecutive_gap_days = gap;
            }
        } else {
            distinct_day_count = 1;
        }
        prev_day = Some(d);
    }
    if observation_count_in_window < 2 {
        max_consecutive_gap_days = 365;
    }

    let passes_standard_24_rule = observation_count_in_window >= 24
        && distinct_day_count >= 24
        && max_consecutive_gap_days <= 31;
    let passes_seasonal_100_rule = observation_count_in_window >= 100;

    RfetEligibilityReport {
        observation_count_in_window,
        distinct_day_count,
        max_consecutive_gap_days,
        passes_standard_24_rule,
        passes_seasonal_100_rule,
        is_modellable: passes_standard_24_rule || passes_seasonal_100_rule,
    }
}

/// Regulatory aggregation bucket for Non-Modellable Risk Factor (`NMRF`) stressed ES (`MAR33.16–17`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NmrfStressBucket<T = f64> {
    /// Zero-correlation idiosyncratic credit spread NMRF (`ISES_{CSR,i}`).
    IdiosyncraticCsr(T),
    /// Zero-correlation idiosyncratic equity NMRF (`ISES_{EQ,j}`).
    IdiosyncraticEquity(T),
    /// Systematic / non-idiosyncratic NMRF aggregated with `rho_SES = 0.6` (`SSES_l`).
    NonIdiosyncratic(T),
}

impl<T: Copy> NmrfStressBucket<T> {
    /// Extract inner stressed Expected Shortfall charge.
    #[inline]
    pub const fn value(self) -> T {
        match self {
            Self::IdiosyncraticCsr(v)
            | Self::IdiosyncraticEquity(v)
            | Self::NonIdiosyncratic(v) => v,
        }
    }
}

/// Decomposed `MAR33.17` Non-Modellable Risk Factor (`NMRF`) Stressed Expected Shortfall report.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NmrfSesReport<T = f64> {
    pub idiosyncratic_csr_ses: T,
    pub idiosyncratic_equity_ses: T,
    pub non_idiosyncratic_ses: T,
    pub total_ses: T,
}

#[inline]
fn ima_scalbn(mut x: f64, mut exp: i32) -> f64 {
    if exp > 1023 {
        x *= f64::from_bits(2046_u64 << 52);
        exp -= 1023;
    } else if exp < -1022 {
        x *= f64::from_bits(54_u64 << 52);
        exp += 969;
    }
    x * f64::from_bits(((exp + 1023) as u64) << 52)
}

/// Evaluate `sqrt(c * (sum v_i)^2 + (1 - c) * sum v_i^2)` for `c in [0, 1]` using
/// exponent-separated primal scaling and `ScaledJetCoeff` partials so large values
/// (e.g. `1e200`) never prematurely overflow `v * v` and tiny values never overflow AD lanes.
fn equicorrelated_ses_norm<T: Real>(values: &[T], c: f64) -> T {
    if values.is_empty() {
        return T::zero();
    }
    let max_abs = values.iter().map(|v| v.val().abs()).fold(0.0_f64, f64::max);
    if !max_abs.is_finite() {
        return T::from_f64(max_abs);
    }
    if max_abs == 0.0 {
        return T::zero();
    }
    let exp = ql_ad::ScaledJetCoeff::from_f64(max_abs).exp2 as i32;
    let u: Vec<f64> = values.iter().map(|v| ima_scalbn(v.val(), -exp)).collect();
    let sum_u: f64 = u.iter().copied().sum();
    let sum_u2: f64 = u.iter().map(|&x| x * x).sum();
    let one_minus_c = 1.0 - c;
    let q_hat = c * sum_u * sum_u + one_minus_c * sum_u2;
    if !q_hat.is_finite() {
        return T::from_f64(q_hat);
    }
    if q_hat <= 0.0 {
        return T::zero();
    }
    let r_hat = q_hat.sqrt();
    let k0 = ima_scalbn(r_hat, exp);
    if !k0.is_finite() || !values.iter().any(Real::has_nonzero_derivative_lanes) {
        return T::from_f64(k0);
    }
    let k_hat: Vec<f64> = u
        .iter()
        .map(|&ui| (c * sum_u + one_minus_c * ui) / r_hat)
        .collect();
    let neg_exp = -i64::from(exp);
    T::lift_jet2_fn(
        values,
        k0,
        |i| ql_ad::ScaledJetCoeff::from_f64(k_hat[i]),
        |i, j| {
            let m_ij = if i == j { 1.0 } else { c };
            ql_ad::ScaledJetCoeff::from_f64((m_ij - k_hat[i] * k_hat[j]) / r_hat)
                .scale_exp2(neg_exp)
        },
    )
}

/// Compute `MAR33.17` `NMRF` Stressed Expected Shortfall (`SES`) generic over `T: Real`.
pub fn compute_nmrf_ses_report<T: Real>(
    buckets: &[NmrfStressBucket<T>],
    rho_ses: f64,
) -> NmrfSesReport<T> {
    let mut csr_vals = Vec::new();
    let mut eq_vals = Vec::new();
    let mut non_id_vals = Vec::new();

    for bucket in buckets {
        match *bucket {
            NmrfStressBucket::IdiosyncraticCsr(v) => csr_vals.push(v),
            NmrfStressBucket::IdiosyncraticEquity(v) => eq_vals.push(v),
            NmrfStressBucket::NonIdiosyncratic(v) => non_id_vals.push(v),
        }
    }

    let rho_sq = rho_ses * rho_ses;
    let idiosyncratic_csr_ses = equicorrelated_ses_norm(&csr_vals, 0.0);
    let idiosyncratic_equity_ses = equicorrelated_ses_norm(&eq_vals, 0.0);
    let non_idiosyncratic_ses = equicorrelated_ses_norm(&non_id_vals, rho_sq);
    let total_ses = idiosyncratic_csr_ses + idiosyncratic_equity_ses + non_idiosyncratic_ses;

    NmrfSesReport {
        idiosyncratic_csr_ses,
        idiosyncratic_equity_ses,
        non_idiosyncratic_ses,
        total_ses,
    }
}

/// Compute total `MAR33.17` `NMRF` Stressed Expected Shortfall (`SES`).
#[inline]
pub fn compute_nmrf_ses<T: Real>(buckets: &[NmrfStressBucket<T>], rho_ses: f64) -> T {
    compute_nmrf_ses_report(buckets, rho_ses).total_ses
}

/// Checked `MAR33.17` `NMRF` Stressed Expected Shortfall (`SES`) evaluator.
pub fn try_compute_nmrf_ses<T: Real>(
    buckets: &[NmrfStressBucket<T>],
    rho_ses: f64,
) -> Result<NmrfSesReport<T>, BaselFrtbImaError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !rho_ses.is_finite() || !(0.0..=1.0).contains(&rho_ses) {
            return Err(BaselFrtbImaError::InvalidParameter(format!(
                "rho_ses={rho_ses} must lie in [0, 1]"
            )));
        }
        for b in buckets {
            let v = b.value();
            if !v.all_lanes_finite() {
                return Err(BaselFrtbImaError::NonFiniteInput("NMRF bucket".to_owned()));
            }
            if v.val() < 0.0 {
                return Err(BaselFrtbImaError::InvalidParameter(
                    "NMRF stressed ES bucket cannot be negative".to_owned(),
                ));
            }
        }
        let report = compute_nmrf_ses_report(buckets, rho_ses);
        if !report.idiosyncratic_csr_ses.all_lanes_finite()
            || !report.idiosyncratic_equity_ses.all_lanes_finite()
            || !report.non_idiosyncratic_ses.all_lanes_finite()
            || !report.total_ses.all_lanes_finite()
        {
            return Err(BaselFrtbImaError::NonFiniteInput(
                "NMRF SES output overflow".to_owned(),
            ));
        }
        Ok(report)
    })
}

/// `MAR32` desk-level backtesting & P&L Attribution Test (`PLAT`) traffic-light classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PlatZone {
    /// Passes desk VaR backtesting and `r_S > 0.80`, `KS < 0.09`: full `IMA` eligibility, no surcharge.
    Green,
    /// Passes desk VaR backtesting and neither metric in Red while not in Green: `IMA` eligible with surcharge `H`.
    Amber,
    /// Passes desk VaR backtesting but `r_S < 0.70` or `KS > 0.12`: falls back to standalone `SA`.
    Red,
    /// Exceeds `12` exceptions at `99%` VaR or `30` exceptions at `97.5%` VaR (`MAR32.9`): falls back to `SA`.
    BacktestDisqualified,
}

impl PlatZone {
    /// Whether the desk remains eligible for inclusion in the `IMA` model pool (`Green` or `Amber`).
    #[inline]
    pub const fn is_ima_eligible(self) -> bool {
        matches!(self, Self::Green | Self::Amber)
    }
}

/// Compute average mid-ranks (1-based) for `values`, assigning `(a + b) / 2 + 1` to tied runs `a..=b`.
fn average_mid_ranks(values: &[f64]) -> Vec<f64> {
    let n = values.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]).then_with(|| a.cmp(&b)));

    let mut ranks = vec![0.0_f64; n];
    let mut start = 0_usize;
    while start < n {
        let v = values[order[start]];
        let mut end = start + 1;
        while end < n && values[order[end]] == v {
            end += 1;
        }
        let mid_rank = 1.0 + ((start + end - 1) as f64) * 0.5;
        for &orig_idx in &order[start..end] {
            ranks[orig_idx] = mid_rank;
        }
        start = end;
    }
    ranks
}

/// Compute exact Spearman rank correlation `r_S` (`MAR32.28–33`) using average mid-ranks on ties.
pub fn compute_spearman_rank_correlation(x: &[f64], y: &[f64]) -> Result<f64, BaselFrtbImaError> {
    if x.len() != y.len() || x.len() < 2 {
        return Err(BaselFrtbImaError::InvalidDimension(
            "Spearman inputs must have equal length >= 2".to_owned(),
        ));
    }
    if x.iter().chain(y.iter()).any(|v| !v.is_finite()) {
        return Err(BaselFrtbImaError::NonFiniteInput(
            "Spearman series".to_owned(),
        ));
    }

    let rx = average_mid_ranks(x);
    let ry = average_mid_ranks(y);
    let mean = ((x.len() + 1) as f64) * 0.5;

    let mut cov = 0.0_f64;
    let mut var_x = 0.0_f64;
    let mut var_y = 0.0_f64;
    for i in 0..x.len() {
        let dx = rx[i] - mean;
        let dy = ry[i] - mean;
        cov += dx * dy;
        var_x += dx * dx;
        var_y += dy * dy;
    }
    let denom = (var_x * var_y).sqrt();
    if denom <= IMA_DENOMINATOR_FLOOR {
        let identical = x.iter().zip(y.iter()).all(|(a, b)| a == b);
        return Ok(if identical { 1.0 } else { 0.0 });
    }
    Ok((cov / denom).clamp(-1.0, 1.0))
}

/// Compute exact two-sample Kolmogorov–Smirnov statistic `sup_x |F_x(x) - F_y(x)|` (`MAR32.34–38`).
pub fn compute_two_sample_ks_statistic(x: &[f64], y: &[f64]) -> Result<f64, BaselFrtbImaError> {
    if x.is_empty() || y.is_empty() {
        return Err(BaselFrtbImaError::InvalidDimension(
            "KS samples must be non-empty".to_owned(),
        ));
    }
    if x.iter().chain(y.iter()).any(|v| !v.is_finite()) {
        return Err(BaselFrtbImaError::NonFiniteInput("KS series".to_owned()));
    }

    let mut sx = x.to_vec();
    let mut sy = y.to_vec();
    sx.sort_by(f64::total_cmp);
    sy.sort_by(f64::total_cmp);

    let n1 = sx.len();
    let n2 = sy.len();
    let inv_n1 = 1.0 / (n1 as f64);
    let inv_n2 = 1.0 / (n2 as f64);

    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut ks = 0.0_f64;
    while i < n1 || j < n2 {
        let cut = match (sx.get(i), sy.get(j)) {
            (Some(&a), Some(&b)) => a.min(b),
            (Some(&a), None) => a,
            (None, Some(&b)) => b,
            (None, None) => break,
        };
        while i < n1 && sx[i] <= cut {
            i += 1;
        }
        while j < n2 && sy[j] <= cut {
            j += 1;
        }
        let diff = ((i as f64) * inv_n1 - (j as f64) * inv_n2).abs();
        if diff > ks {
            ks = diff;
        }
    }
    Ok(ks)
}

/// Classify `(spearman_r, ks_statistic)` into `{Green, Amber, Red}` per `MAR32.39` Table 2.
#[inline]
pub fn classify_plat_metrics(spearman_r: f64, ks_statistic: f64) -> PlatZone {
    if spearman_r < 0.70 || ks_statistic > 0.12 {
        PlatZone::Red
    } else if spearman_r > 0.80 && ks_statistic < 0.09 {
        PlatZone::Green
    } else {
        PlatZone::Amber
    }
}

/// 250-day daily backtesting & `PLAT` input series for an individual trading desk (`MAR32`).
#[derive(Clone, Debug, PartialEq)]
pub struct ImaDeskBacktestPlatInput {
    /// Unique trading desk identifier.
    pub desk_id: String,
    /// Standalone Standardized Approach capital `SA_d >= 0` for the desk.
    pub standalone_sa_capital: f64,
    /// Optional 250-day Actual P&L (`APL`) series; when `None`, VaR backtesting uses `hpl_250d`.
    pub apl_250d: Option<Vec<f64>>,
    /// 250-day Hypothetical P&L (`HPL`) series (`profits > 0, losses < 0`).
    pub hpl_250d: Vec<f64>,
    /// 250-day Risk-Theoretical P&L (`RTPL`) series (`profits > 0, losses < 0`).
    pub rtpl_250d: Vec<f64>,
    /// 250-day positive 1-day `99%` VaR forecast series.
    pub var_99_250d: Vec<f64>,
    /// 250-day positive 1-day `97.5%` VaR forecast series.
    pub var_975_250d: Vec<f64>,
}

/// Desk-level `MAR32` VaR backtesting and `PLAT` assessment result.
#[derive(Clone, Debug, PartialEq)]
pub struct ImaDeskPlatAssessment {
    pub desk_id: String,
    pub standalone_sa_capital: f64,
    pub var_99_exceptions: usize,
    pub var_975_exceptions: usize,
    pub spearman_r: f64,
    pub ks_statistic: f64,
    pub zone: PlatZone,
    pub ima_eligible: bool,
}

fn count_var_exceptions(pnl: &[f64], var: &[f64]) -> usize {
    pnl.iter()
        .zip(var.iter())
        .filter(|(p, v)| -**p > **v)
        .count()
}

/// Evaluate 250-day 1-day VaR backtesting (`99%` max 12, `97.5%` max 30) and `PLAT` (`r_S`, `KS`)
/// for a trading desk (`MAR32.5–39`).
pub fn assess_desk_backtest_and_plat(
    desk: &ImaDeskBacktestPlatInput,
) -> Result<ImaDeskPlatAssessment, BaselFrtbImaError> {
    if desk.desk_id.trim().is_empty() {
        return Err(BaselFrtbImaError::InvalidParameter(
            "desk_id must be non-empty".to_owned(),
        ));
    }
    if !desk.standalone_sa_capital.is_finite() || desk.standalone_sa_capital < 0.0 {
        return Err(BaselFrtbImaError::InvalidParameter(format!(
            "desk {} standalone_sa_capital must be finite and >= 0",
            desk.desk_id
        )));
    }
    let n = desk.hpl_250d.len();
    if n != 250
        || desk.rtpl_250d.len() != 250
        || desk.var_99_250d.len() != 250
        || desk.var_975_250d.len() != 250
        || desk.apl_250d.as_ref().is_some_and(|apl| apl.len() != 250)
    {
        return Err(BaselFrtbImaError::InvalidDimension(format!(
            "desk {} requires 250-day backtesting/PLAT series, got HPL len {}",
            desk.desk_id, n
        )));
    }
    if desk
        .var_99_250d
        .iter()
        .chain(desk.var_975_250d.iter())
        .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(BaselFrtbImaError::InvalidParameter(format!(
            "desk {} VaR forecasts must be finite and non-negative",
            desk.desk_id
        )));
    }
    if let Some(apl) = &desk.apl_250d
        && apl.iter().any(|v| !v.is_finite())
    {
        return Err(BaselFrtbImaError::NonFiniteInput(format!(
            "desk {} APL series",
            desk.desk_id
        )));
    }

    let hpl_99 = count_var_exceptions(&desk.hpl_250d, &desk.var_99_250d);
    let hpl_975 = count_var_exceptions(&desk.hpl_250d, &desk.var_975_250d);
    let (var_99_exceptions, var_975_exceptions) = if let Some(apl) = &desk.apl_250d {
        (
            hpl_99.max(count_var_exceptions(apl, &desk.var_99_250d)),
            hpl_975.max(count_var_exceptions(apl, &desk.var_975_250d)),
        )
    } else {
        (hpl_99, hpl_975)
    };

    let spearman_r = compute_spearman_rank_correlation(&desk.hpl_250d, &desk.rtpl_250d)?;
    let ks_statistic = compute_two_sample_ks_statistic(&desk.hpl_250d, &desk.rtpl_250d)?;

    let zone = if var_99_exceptions > 12 || var_975_exceptions > 30 {
        PlatZone::BacktestDisqualified
    } else {
        classify_plat_metrics(spearman_r, ks_statistic)
    };

    Ok(ImaDeskPlatAssessment {
        desk_id: desk.desk_id.clone(),
        standalone_sa_capital: desk.standalone_sa_capital,
        var_99_exceptions,
        var_975_exceptions,
        spearman_r,
        ks_statistic,
        zone,
        ima_eligible: zone.is_ima_eligible(),
    })
}

/// Statutory `MAR33.42` Table 2 bank-wide backtesting plus-factor `k_bt` from 250-day `99%` VaR exceptions.
#[inline]
pub const fn basel_backtesting_plus_factor(bank_wide_var_99_exceptions: usize) -> f64 {
    match bank_wide_var_99_exceptions {
        0..=4 => 0.0,
        5 => 2.0 / 15.0,
        6 => 13.0 / 75.0,
        7 => 31.0 / 150.0,
        8 => 7.0 / 30.0,
        9 => 13.0 / 50.0,
        _ => 1.0 / 3.0,
    }
}

/// Statutory `MAR33.42` Table 2 bank-wide backtesting multiplier `m_c = 1.5 * (1 + k_bt) in [1.5, 2.0]`.
#[inline]
pub const fn basel_backtesting_multiplier(bank_wide_var_99_exceptions: usize) -> f64 {
    match bank_wide_var_99_exceptions {
        0..=4 => 1.50,
        5 => 1.70,
        6 => 1.76,
        7 => 1.81,
        8 => 1.85,
        9 => 1.89,
        _ => 2.00,
    }
}

/// Complete specification for Basel III `MAR30–MAR33` `FRTB-IMA` Aggregate Capital Requirement (`ACR`).
#[derive(Clone, Debug, PartialEq)]
pub struct BaselFrtbImaSpec {
    /// 90-block (`6 x 5 x 3`) scenario losses across eligible `IMA` desks (`G U A`).
    pub imcc_scenarios: Ima90BlockScenarioSet,
    /// `NMRF` stressed Expected Shortfall buckets across eligible `IMA` desks (`G U A`).
    pub nmrf_buckets: Vec<NmrfStressBucket<f64>>,
    /// 250-day desk-level VaR backtesting and `PLAT` inputs for all trading desks.
    pub desks: Vec<ImaDeskBacktestPlatInput>,
    /// Optional joint standalone `SA_{G U A}` override; defaults to `sum_{d in G U A} SA_d`.
    pub joint_eligible_sa_override: Option<f64>,
    /// Model-based Default Risk Charge (`DRC_IMA >= 0`) on eligible `IMA` desks.
    pub drc_ima: f64,
    /// Bank-wide 250-day `99%` 1-day VaR exception count determining `m_c in [1.5, 2.0]`.
    pub bank_wide_var_99_exceptions: usize,
    /// Optional prior 59 trading days of `(IMCC_{t-1-u}, SES_{t-1-u})`; when `None`, stationary `(IMCC_{t-1}, SES_{t-1})` is used.
    pub prior_59_days_imcc_ses: Option<Vec<(f64, f64)>>,
    /// Expected Shortfall tail confidence (`0.975` per `MAR33.3`).
    pub confidence: f64,
    /// `IMCC` unconstrained-vs-constrained weight (`0.5` per `MAR33.15`).
    pub rho_imcc: f64,
    /// Non-idiosyncratic `NMRF` correlation (`0.6` per `MAR33.17`).
    pub rho_ses: f64,
    /// Whether to enforce the `MAR33.12` `75%` `ES_RC(All) / ES_FC(All)` gate.
    pub enforce_75pct_gate: bool,
}

/// Complete output report for Basel III `MAR30–MAR33` `FRTB-IMA` capital (`ACR`).
#[derive(Clone, Debug, PartialEq)]
pub struct BaselFrtbImaReport {
    pub imcc: Imcc90BlockReport,
    pub ses: NmrfSesReport<f64>,
    pub desk_assessments: Vec<ImaDeskPlatAssessment>,
    pub k_bt: f64,
    pub m_c: f64,
    pub avg_60d_imcc: f64,
    pub avg_60d_ses: f64,
    pub current_imcc_plus_ses: f64,
    pub rolling_scaled_imcc_plus_ses: f64,
    pub rolling_branch_active: bool,
    pub c_a: f64,
    pub eligible_green_sa_sum: f64,
    pub eligible_amber_sa_sum: f64,
    pub joint_eligible_sa: f64,
    pub x_amber: f64,
    pub amber_plat_surcharge_h: f64,
    pub drc_ima: f64,
    pub sa_fallback: f64,
    pub acr_total: f64,
}

/// Checked evaluator for Basel III `MAR30–MAR33` `FRTB-IMA` Aggregate Capital Requirement (`ACR`).
pub fn try_compute_basel_frtb_ima(
    spec: &BaselFrtbImaSpec,
) -> Result<BaselFrtbImaReport, BaselFrtbImaError> {
    if spec.desks.is_empty() {
        return Err(BaselFrtbImaError::InvalidDimension(
            "at least one trading desk is required".to_owned(),
        ));
    }
    if !spec.drc_ima.is_finite() || spec.drc_ima < 0.0 {
        return Err(BaselFrtbImaError::InvalidParameter(
            "drc_ima must be finite and non-negative".to_owned(),
        ));
    }
    if let Some(joint_sa) = spec.joint_eligible_sa_override
        && (!joint_sa.is_finite() || joint_sa < 0.0)
    {
        return Err(BaselFrtbImaError::InvalidParameter(
            "joint_eligible_sa_override must be finite and non-negative".to_owned(),
        ));
    }
    if let Some(prior) = &spec.prior_59_days_imcc_ses {
        if prior.len() != 59 {
            return Err(BaselFrtbImaError::InvalidDimension(format!(
                "prior_59_days_imcc_ses must have length 59, got {}",
                prior.len()
            )));
        }
        if prior
            .iter()
            .any(|(imcc, ses)| !imcc.is_finite() || *imcc < 0.0 || !ses.is_finite() || *ses < 0.0)
        {
            return Err(BaselFrtbImaError::InvalidParameter(
                "prior_59_days_imcc_ses entries must be finite and non-negative".to_owned(),
            ));
        }
    }

    let mut seen_ids = std::collections::BTreeSet::new();
    let mut desk_assessments = Vec::with_capacity(spec.desks.len());
    let mut eligible_green_sa_sum = 0.0_f64;
    let mut eligible_amber_sa_sum = 0.0_f64;
    let mut sa_fallback = 0.0_f64;

    for desk in &spec.desks {
        if !seen_ids.insert(desk.desk_id.as_str()) {
            return Err(BaselFrtbImaError::DuplicateDeskId(desk.desk_id.clone()));
        }
        let assessment = assess_desk_backtest_and_plat(desk)?;
        match assessment.zone {
            PlatZone::Green => eligible_green_sa_sum += assessment.standalone_sa_capital,
            PlatZone::Amber => eligible_amber_sa_sum += assessment.standalone_sa_capital,
            PlatZone::Red | PlatZone::BacktestDisqualified => {
                sa_fallback += assessment.standalone_sa_capital;
            }
        }
        desk_assessments.push(assessment);
    }

    let has_eligible_desks = desk_assessments.iter().any(|d| d.ima_eligible);
    let imcc_raw = compute_imcc_90_blocks(
        &spec.imcc_scenarios,
        spec.confidence,
        spec.rho_imcc,
        spec.enforce_75pct_gate && has_eligible_desks,
    )?;
    let ses_raw = try_compute_nmrf_ses(&spec.nmrf_buckets, spec.rho_ses)?;

    let (imcc, ses, drc_ima) = if has_eligible_desks {
        (imcc_raw, ses_raw, spec.drc_ima)
    } else {
        (
            Imcc90BlockReport {
                block_es: [[[0.0; 3]; 5]; 6],
                cascade_es: [[0.0; 3]; 6],
                stress_ratios: [1.0; 6],
                scope_imcc: [0.0; 6],
                reduced_set_coverage_ratio: 1.0,
                imcc_total: 0.0,
            },
            NmrfSesReport {
                idiosyncratic_csr_ses: 0.0,
                idiosyncratic_equity_ses: 0.0,
                non_idiosyncratic_ses: 0.0,
                total_ses: 0.0,
            },
            0.0,
        )
    };

    let k_bt = basel_backtesting_plus_factor(spec.bank_wide_var_99_exceptions);
    let m_c = basel_backtesting_multiplier(spec.bank_wide_var_99_exceptions);

    let (avg_60d_imcc, avg_60d_ses) = if !has_eligible_desks {
        (0.0, 0.0)
    } else if let Some(prior) = &spec.prior_59_days_imcc_ses {
        let sum_imcc = imcc.imcc_total + prior.iter().map(|(x, _)| *x).sum::<f64>();
        let sum_ses = ses.total_ses + prior.iter().map(|(_, y)| *y).sum::<f64>();
        (sum_imcc / 60.0, sum_ses / 60.0)
    } else {
        (imcc.imcc_total, ses.total_ses)
    };

    let current_imcc_plus_ses = imcc.imcc_total + ses.total_ses;
    let rolling_scaled_imcc_plus_ses = m_c * avg_60d_imcc + avg_60d_ses;
    let rolling_branch_active = rolling_scaled_imcc_plus_ses > current_imcc_plus_ses;
    let c_a = if rolling_branch_active {
        rolling_scaled_imcc_plus_ses
    } else {
        current_imcc_plus_ses
    };

    let eligible_sa_sum = eligible_green_sa_sum + eligible_amber_sa_sum;
    let joint_eligible_sa = if has_eligible_desks {
        spec.joint_eligible_sa_override.unwrap_or(eligible_sa_sum)
    } else {
        0.0
    };
    let x_amber = if eligible_amber_sa_sum > 0.0 && eligible_sa_sum > 0.0 {
        eligible_amber_sa_sum / eligible_sa_sum
    } else {
        0.0
    };
    let amber_plat_surcharge_h = if x_amber > 0.0 && joint_eligible_sa > c_a {
        0.5 * x_amber * (joint_eligible_sa - c_a)
    } else {
        0.0
    };

    let acr_total = c_a + amber_plat_surcharge_h + drc_ima + sa_fallback;
    if !acr_total.is_finite()
        || !c_a.is_finite()
        || !amber_plat_surcharge_h.is_finite()
        || !current_imcc_plus_ses.is_finite()
        || !rolling_scaled_imcc_plus_ses.is_finite()
    {
        return Err(BaselFrtbImaError::NonFiniteInput(
            "FRTB-IMA ACR output overflow".to_owned(),
        ));
    }

    Ok(BaselFrtbImaReport {
        imcc,
        ses,
        desk_assessments,
        k_bt,
        m_c,
        avg_60d_imcc,
        avg_60d_ses,
        current_imcc_plus_ses,
        rolling_scaled_imcc_plus_ses,
        rolling_branch_active,
        c_a,
        eligible_green_sa_sum,
        eligible_amber_sa_sum,
        joint_eligible_sa,
        x_amber,
        amber_plat_surcharge_h,
        drc_ima,
        sa_fallback,
        acr_total,
    })
}

/// Unwrapped Basel III `MAR30–MAR33` `FRTB-IMA` evaluator.
#[inline]
pub fn compute_basel_frtb_ima(spec: &BaselFrtbImaSpec) -> BaselFrtbImaReport {
    try_compute_basel_frtb_ima(spec).expect("valid BaselFrtbImaSpec")
}
