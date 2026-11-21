//! Deterministic path-dependent Longstaff--Schwartz pricing for convertible
//! bonds.  The implementation is intentionally self contained so it shares
//! the contract/event representation with the lattice and PDE backends.

use crate::contract::{
    CorporateAction, DefaultResolutionPolicy, MissingObservationPolicy, TriggerDirection,
    TriggerRule,
};
use crate::diagnostics::{
    ActionTraceSummary, BoundaryDiagnostics, CapabilityReport, CapabilityStatus, ConvergenceReport,
    DiagnosticsRequest, ModelDiagnostics, ProbabilityDiagnostics,
};
use crate::errors::CbPricingError;
use crate::events::{EventKind, ExerciseConflictPriority};
use crate::market::{ConvertibleMarketSnapshot, JdcevParams};
use crate::resolve::{
    ResolvedConvertibleBond, corporate_action_spot, diluted_conversion_ratio,
    effective_call_ceiling_with_notice, effective_put_floor_with_notice, exercise_priority,
    put_notice_days_on,
};
use crate::state::{FutureTriggerPathState, ObservationStatus, apply_corporate_action_terms};
use ql_math::{PhiloxRng, inv_norm_cdf_f64, norm_cdf};
use serde::{Deserialize, Serialize};
use std::sync::{Mutex, OnceLock};

/// Endogenous downward conversion-price reset policy.  The policy captures
/// the issuer's put-defence heuristic using a close-average proxy (not legal VWAP).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct EndogenousResetPolicy {
    pub put_defense_only: bool,
    pub put_defense_horizon_days: u32,
    pub put_defense_parity_threshold: f64,
    pub normal_approval_probability: f64,
    pub below_bps_approval_probability: f64,
    pub forbid_reset_below_bps: bool,
    pub target_ma20_multiplier: f64,
    pub audited_bps: f64,
    pub par_floor: f64,
}

impl Default for EndogenousResetPolicy {
    fn default() -> Self {
        Self {
            put_defense_only: true,
            put_defense_horizon_days: 365,
            put_defense_parity_threshold: 75.0,
            normal_approval_probability: 0.85,
            below_bps_approval_probability: 0.15,
            forbid_reset_below_bps: false,
            target_ma20_multiplier: 1.02,
            audited_bps: 0.0,
            par_floor: 1.0,
        }
    }
}

impl EndogenousResetPolicy {
    /// Legacy close-average proxy; use the institutional game for legal turnover floors.
    #[must_use]
    pub fn csrc_statutory_floor(&self, ma20_spot: f64, prev_spot: f64) -> f64 {
        ma20_spot
            .max(prev_spot)
            .max(self.audited_bps)
            .max(self.par_floor)
            .max(1e-12)
    }

    fn validate(&self) -> Result<(), CbPricingError> {
        if !self.put_defense_parity_threshold.is_finite()
            || self.put_defense_parity_threshold < 0.0
            || !self.normal_approval_probability.is_finite()
            || !(0.0..=1.0).contains(&self.normal_approval_probability)
            || !self.below_bps_approval_probability.is_finite()
            || !(0.0..=1.0).contains(&self.below_bps_approval_probability)
            || !self.target_ma20_multiplier.is_finite()
            || self.target_ma20_multiplier <= 0.0
            || !self.audited_bps.is_finite()
            || self.audited_bps < 0.0
            || !self.par_floor.is_finite()
            || self.par_floor < 0.0
        {
            return Err(CbPricingError::InvalidRequest(
                "endogenous reset policy is outside its domain".into(),
            ));
        }
        Ok(())
    }
}

/// Face-value delisting rule (面值退市): a sustained run of sub-face closes
/// triggers a deterministic recovery settlement.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceValueDelistingRule {
    pub face_threshold: f64,
    pub consecutive_trading_days: usize,
    pub delisting_recovery_rate: f64,
}

/// Sampling schemes supported by the path engine.  The Philox/antithetic
/// stream remains the default so existing callers retain the exact same
/// random numbers and summation order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LsmcSamplingMethod {
    #[default]
    PhiloxAntithetic,
    HaltonQmc,
    HaltonBrownianBridge,
}

impl Default for FaceValueDelistingRule {
    fn default() -> Self {
        Self {
            face_threshold: 1.0,
            consecutive_trading_days: 20,
            delisting_recovery_rate: 0.15,
        }
    }
}

impl FaceValueDelistingRule {
    fn validate(&self) -> Result<(), CbPricingError> {
        if !self.face_threshold.is_finite()
            || self.face_threshold <= 0.0
            || self.consecutive_trading_days == 0
            || !self.delisting_recovery_rate.is_finite()
            || !(0.0..=1.0).contains(&self.delisting_recovery_rate)
        {
            return Err(CbPricingError::InvalidRequest(
                "face-value delisting rule is outside its domain".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LsmcConfig {
    pub num_paths: usize,
    pub steps_per_year: usize,
    pub seed: u64,
    pub basis_degree: usize,
    pub enable_auto_downward_reset: bool,
    pub downward_reset_probability: f64,
    pub downward_reset_floor: Option<f64>,
    #[serde(default)]
    pub jdcev: Option<JdcevParams>,
    #[serde(default)]
    pub enable_extended_clauses: bool,
    #[serde(default)]
    pub endogenous_reset: Option<EndogenousResetPolicy>,
    #[serde(default)]
    pub face_value_delisting: Option<FaceValueDelistingRule>,
    #[serde(default)]
    pub dilution: Option<crate::contract::DilutionTerms>,
    #[serde(default)]
    pub mandatory_terms: Option<crate::contract::MandatoryConversionTerms>,
    #[serde(default)]
    pub daily_stock_price_limit_pct: Option<f64>,
    #[serde(default)]
    pub use_bond_floor_control_variate: bool,
    /// Matched hybrid default-noise and conditional Hull--White controls.
    #[serde(default)]
    pub antithetic_control_variate: bool,
    #[serde(default)]
    pub out_of_sample_evaluation: bool,
    #[serde(default)]
    pub sampling_method: LsmcSamplingMethod,
    #[serde(default)]
    pub daily_suspension_probability: Option<f64>,
}

impl Default for LsmcConfig {
    fn default() -> Self {
        Self {
            num_paths: 4096,
            steps_per_year: 242,
            seed: 0xC0FF_EE12_3456_7890,
            basis_degree: 3,
            enable_auto_downward_reset: false,
            downward_reset_probability: 0.0,
            downward_reset_floor: None,
            jdcev: None,
            enable_extended_clauses: false,
            endogenous_reset: None,
            face_value_delisting: None,
            dilution: None,
            mandatory_terms: None,
            daily_stock_price_limit_pct: None,
            use_bond_floor_control_variate: false,
            antithetic_control_variate: false,
            out_of_sample_evaluation: false,
            sampling_method: LsmcSamplingMethod::PhiloxAntithetic,
            daily_suspension_probability: None,
        }
    }
}

/// Parameters for the backward issuer/holder reset policy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LsmcBackwardResetGameConfig {
    pub base_config: LsmcConfig,
    /// Issuer dilution cost per unit of additional option value, in [0, 2].
    pub issuer_dilution_cost_weight: f64,
    /// Forward training dispersion probability, in [0, 1].
    pub exploratory_reset_probability: f64,
    /// Minimum put-counter progress outside the defense window, in [0, 1].
    pub min_put_counter_progress_for_reset: f64,
}

impl Default for LsmcBackwardResetGameConfig {
    fn default() -> Self {
        Self {
            base_config: LsmcConfig::default(),
            issuer_dilution_cost_weight: 0.65,
            exploratory_reset_probability: 0.35,
            min_put_counter_progress_for_reset: 0.4,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LsmcBackwardResetGameReport {
    pub base_report: CbPriceReport,
    pub unreset_price: f64,
    pub backward_reset_uplift: f64,
    pub expected_reset_count: f64,
    pub put_exercise_probability_without_reset: f64,
    pub put_exercise_probability_with_reset: f64,
    pub conversion_probability_with_reset: f64,
}

pub fn evaluate_lsmc_backward_reset_game(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcBackwardResetGameConfig,
) -> Result<LsmcBackwardResetGameReport, CbPricingError> {
    for (value, upper, name) in [
        (
            config.issuer_dilution_cost_weight,
            2.0,
            "issuer dilution cost",
        ),
        (
            config.exploratory_reset_probability,
            1.0,
            "exploratory reset probability",
        ),
        (
            config.min_put_counter_progress_for_reset,
            1.0,
            "put counter progress",
        ),
    ] {
        if !value.is_finite() || !(0.0..=upper).contains(&value) {
            return Err(CbPricingError::InvalidRequest(format!(
                "{name} is outside its domain"
            )));
        }
    }
    // Validate the original reset inputs too, before disabling them for the baseline.
    if let Some(policy) = config.base_config.endogenous_reset {
        policy.validate()?;
    }
    if !config.base_config.downward_reset_probability.is_finite()
        || !(0.0..=1.0).contains(&config.base_config.downward_reset_probability)
    {
        return Err(CbPricingError::InvalidRequest(
            "downward reset probability is outside its domain".into(),
        ));
    }
    let baseline_config = LsmcConfig {
        enable_auto_downward_reset: false,
        downward_reset_probability: 0.0,
        endogenous_reset: None,
        ..config.base_config
    };
    let baseline = price_lsmc_cb(contract, market, &baseline_config)?;
    let unreset_price = baseline.total_price;
    let without_put = baseline.diagnostics.probabilities.holder_put;
    let mut reset_count = 0.0;
    let (candidate, _, _, _) = price_lsmc_cb_internal(
        contract,
        market,
        &config.base_config,
        false,
        false,
        Some((config, &mut reset_count)),
        None,
        None,
    )?;
    // The holder can retain the unreset strategy at inception. Select the whole
    // policy/report, not a clipped price with inconsistent exercise diagnostics.
    let base_report = if candidate.total_price >= unreset_price && reset_count > 0.0 {
        candidate
    } else {
        reset_count = 0.0;
        baseline
    };
    Ok(LsmcBackwardResetGameReport {
        backward_reset_uplift: base_report.total_price - unreset_price,
        unreset_price,
        expected_reset_count: reset_count,
        put_exercise_probability_without_reset: without_put,
        put_exercise_probability_with_reset: base_report.diagnostics.probabilities.holder_put,
        conversion_probability_with_reset: base_report.diagnostics.probabilities.conversion,
        base_report,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExerciseSummary {
    pub prob_conversion: f64,
    pub prob_call: f64,
    pub prob_put: f64,
    pub prob_default: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbPriceReport {
    pub model_price: f64,
    pub total_price: f64,
    pub bond_floor: f64,
    pub equity_value: f64,
    pub exercise_summary: ExerciseSummary,
    pub diagnostics: ModelDiagnostics,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LsmcPrimalDualReport {
    pub primal_lower_bound: f64,
    pub primal_standard_error: f64,
    pub dual_upper_bound: f64,
    pub dual_standard_error: f64,
    pub duality_gap: f64,
    pub midpoint_estimate: f64,
    pub bond_floor: f64,
    pub exercise_summary: ExerciseSummary,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LsmcConfidenceInterval {
    pub standard_error: f64,
    pub ci_95_half_width: f64,
}

/// Pathwise and likelihood-ratio sensitivity report for the deterministic
/// LSMC path engine.  The bump columns are retained as the common-random-
/// number validation references used by the report's acceptance flag.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LsmcGreeksReport {
    pub base_price: f64,
    pub pathwise_delta: f64,
    pub pathwise_delta_se: f64,
    pub lr_gamma: f64,
    pub lr_gamma_se: f64,
    pub pathwise_lr_vega: f64,
    pub pathwise_lr_vega_se: f64,
    pub pathwise_rho: f64,
    pub pathwise_rho_se: f64,
    pub lr_cs01: f64,
    pub lr_cs01_se: f64,
    pub bump_delta: f64,
    pub bump_gamma: f64,
    pub bump_vega: f64,
    pub bump_rho: f64,
    pub bump_cs01: f64,
    pub max_relative_discrepancy: f64,
    pub validated_within_tolerance: bool,
}

impl CbPriceReport {
    #[must_use]
    pub fn monte_carlo_confidence_interval(&self) -> LsmcConfidenceInterval {
        let standard_error = self
            .diagnostics
            .convergence
            .absolute_errors
            .first()
            .copied()
            .unwrap_or(0.0);
        LsmcConfidenceInterval {
            standard_error,
            ci_95_half_width: if self
                .diagnostics
                .capability
                .details
                .iter()
                .any(|d| d == "error:within-scramble-dispersion")
            {
                f64::NAN
            } else {
                1.959_963_984_540_054 * standard_error
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoppingAction {
    Redemption,
    Conversion,
    IssuerCall,
    HolderPut,
    Default,
}

/// A model supplies transitions, never a substitute contract valuation.
pub(crate) trait LsmcDynamics {
    fn time_grid(&self) -> &[f64];
    /// Elapsed ACT/365 time within the resolved valuation date.
    fn calendar_time_offset(&self) -> f64 {
        0.0
    }
    fn initial_step(&self) -> LsmcModelStep;
    fn step(
        &self,
        index: usize,
        spot: f64,
        factors: [f64; 2],
        normals: [f64; 4],
    ) -> Result<LsmcModelStep, CbPricingError>;
    fn equity_loss(&self) -> f64;
    fn label(&self) -> &'static str;
    fn risk_free_discount(&self, _time: f64) -> Option<f64> {
        None
    }
    fn needs_factor_tail(&self) -> bool {
        false
    }
    fn capture_requested(&self, _time: f64) -> bool {
        false
    }
    fn capture_continuation(
        &self,
        _time: f64,
        _coordinates: &[[f64; 3]],
        _values: &[f64],
        _floors: &[f64],
        _path_indices: &[usize],
        _conversion_ratio: Option<f64>,
    ) -> Result<(), CbPricingError> {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LsmcModelStep {
    pub factors: [f64; 2],
    pub discount: f64,
    pub hazard_integral: f64,
    pub log_return: f64,
    pub sigma: f64,
    pub rate: f64,
    pub hazard: f64,
}

#[derive(Clone, Debug)]
struct PathState {
    model_steps: Vec<LsmcModelStep>,
    discounts: Vec<f64>,
    spots: Vec<f64>,
    spot_tangents: Vec<f64>,
    volatility_tangents: Vec<f64>,
    rate_tangents: Vec<f64>,
    trigger_states: Vec<[Vec<FutureTriggerPathState>; 3]>,
    /// Standard-normal shocks used to generate the equity path.  Keeping the
    /// shocks on the path (rather than drawing a second stream for the Greeks)
    /// makes the pathwise/LR estimates single-pass and preserves the pricing
    /// RNG stream exactly.
    step_normals: Vec<f64>,
    conversion_prices: Vec<f64>,
    initial_conversion_price: f64,
    conversion_ratio_multiplier: f64,
    outstanding_principal: Vec<f64>,
    soft_call: Vec<bool>,
    conditional_put: Vec<bool>,
    reset_active: Vec<bool>,
    put_progress: Vec<f64>,
    soft_call_progress: Vec<f64>,
    ma20_spots: Vec<f64>,
    reset_executed: Vec<bool>,
    default_step: Option<usize>,
    default_cash: Option<f64>,
}

impl PathState {
    fn conversion_ratio(&self, step: usize) -> f64 {
        self.conversion_ratio_multiplier
            * (self.outstanding_principal[step] / self.conversion_prices[step].max(1e-8))
    }
}

const HALTON_PRIMES: [u32; 32] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131,
];

static HALTON_EXTENDED_PRIMES: OnceLock<Mutex<Vec<u32>>> = OnceLock::new();

/// Deterministic radical inverse used by the optional low-discrepancy path
/// streams.  The zero index is deliberately mapped to zero; callers use
/// `index + 1` and clamp the resulting probability away from both tails.
#[must_use]
pub fn radical_inverse(index: u64, base: u32) -> f64 {
    if base < 2 {
        return 0.0;
    }
    let inv_base = 1.0 / base as f64;
    let mut factor = inv_base;
    let mut value = 0.0;
    let mut remainder = index;
    while remainder > 0 {
        let digit = remainder % base as u64;
        value += digit as f64 * factor;
        remainder /= base as u64;
        factor *= inv_base;
    }
    value
}

#[inline]
fn halton_prime(dimension: usize) -> u32 {
    let dimension = dimension.max(1);
    if dimension <= HALTON_PRIMES.len() {
        return HALTON_PRIMES[dimension - 1];
    }

    // The table covers the first 32 dimensions.  Continue the same prime
    // sequence deterministically for higher-dimensional Halton streams rather
    // than reusing the last table entry (which would correlate coordinates).
    // Only odd candidates need to be tested after the final table prime; trial
    // division by odd integers up to the square root is fast enough for the
    // path-grid limit.  Cache the generated prefix because every path queries
    // the same dimensions repeatedly.
    let cache = HALTON_EXTENDED_PRIMES.get_or_init(|| Mutex::new(HALTON_PRIMES.to_vec()));
    let mut primes = cache
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut candidate = primes[primes.len() - 1] + 2;
    while primes.len() < dimension {
        let mut divisor = 3u32;
        let mut prime = true;
        while divisor <= candidate / divisor {
            if candidate.is_multiple_of(divisor) {
                prime = false;
                break;
            }
            divisor += 2;
        }
        if prime {
            primes.push(candidate);
        }
        candidate += 2;
    }
    primes[dimension - 1]
}

#[inline]
fn halton_normal(base_path: u64, dimension: usize, rng: &PhiloxRng) -> f64 {
    let dimension = dimension.max(1);
    let prime = halton_prime(dimension);
    let shift = rng.uniform4(0, dimension as u32)[0];
    let mut index = base_path.wrapping_add(1);
    let mut factor = 1.0 / prime as f64;
    let mut uniform = 0.0;
    let mut digit_index = 1;
    while index > 0 {
        // Prime-base multiplication permutes each digit; unlike a shift alone,
        // it spreads short path sets even when the base exceeds the path count.
        let random = rng.uniform4(digit_index, dimension as u32)[1];
        let multiplier = 1 + (random * (prime - 1) as f64) as u64;
        let digit = ((index % prime as u64) * multiplier) % prime as u64;
        uniform += digit as f64 * factor;
        index /= prime as u64;
        factor /= prime as f64;
        digit_index += 1;
    }
    let u = (uniform + shift).fract().clamp(1e-12, 1.0 - 1e-12);
    inv_norm_cdf_f64(u)
}

fn halton_brownian_bridge_normals(base_path: u64, times: &[f64], rng: &PhiloxRng) -> Vec<f64> {
    let steps = times.len().saturating_sub(1);
    if steps == 0 {
        return Vec::new();
    }
    let mut brownian = vec![0.0; steps + 1];
    brownian[steps] = times[steps].sqrt() * halton_normal(base_path, 1, rng);
    let mut intervals = vec![(0usize, steps)];
    let mut dimension = 2usize;
    while let Some((left, right)) = intervals.pop() {
        if right.saturating_sub(left) <= 1 {
            continue;
        }
        let mid = left + (right - left) / 2;
        let t_left = times[left];
        let t_mid = times[mid];
        let t_right = times[right];
        let span = (t_right - t_left).max(f64::MIN_POSITIVE);
        let left_weight = (t_right - t_mid) / span;
        let right_weight = (t_mid - t_left) / span;
        let conditional_variance = ((t_mid - t_left) * (t_right - t_mid) / span).max(0.0);
        brownian[mid] = left_weight * brownian[left]
            + right_weight * brownian[right]
            + conditional_variance.sqrt() * halton_normal(base_path, dimension, rng);
        dimension = dimension.saturating_add(1);
        intervals.push((mid, right));
        intervals.push((left, mid));
    }
    (1..=steps)
        .map(|step| (brownian[step] - brownian[step - 1]) / (times[step] - times[step - 1]).sqrt())
        .collect()
}

struct TerminalPayoffContext<'a> {
    events: &'a [crate::events::ResolvedEvent],
    terminal_cash: f64,
    terminal_coupon: f64,
    mandatory: bool,
    conversion_allowed: bool,
}

struct LsmcStepSchedule<'a> {
    date: ql_time::Date,
    time: f64,
    dt: f64,
    rf: f64,
    borrow: f64,
    hazard: f64,
    drift: f64,
    dividend_amounts: Vec<f64>,
    observe_close: bool,
    crossed_events: Vec<&'a crate::events::ResolvedEvent>,
    default_prob: f64,
    put_win: bool,
    within_put_defense: bool,
    conv_avail: bool,
    put_event: Option<(f64, Option<crate::contract::TriggerRule>)>,
    call_event: Option<(f64, Option<crate::contract::TriggerRule>)>,
    call_notice_days: u32,
    put_notice_days: u32,
    has_make_whole_event: bool,
    make_whole_cash: f64,
}

impl LsmcStepSchedule<'_> {
    fn has_exercise(&self) -> bool {
        self.conv_avail
            || self.put_event.is_some()
            || self.call_event.is_some()
            || self
                .crossed_events
                .iter()
                .any(|e| matches!(e.kind, EventKind::MandatoryConversion))
    }
}

pub fn price_lsmc_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
) -> Result<CbPriceReport, CbPricingError> {
    price_lsmc_cb_internal(contract, market, config, false, false, None, None, None)
        .map(|(report, _, _, _)| report)
}

pub(crate) fn lsmc_time_grid(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
) -> Result<Vec<f64>, CbPricingError> {
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        });
    if !maturity.is_finite() || maturity < 0.0 {
        return Err(CbPricingError::Solver("negative maturity".into()));
    }
    let diffusion_steps = (maturity * config.steps_per_year as f64).ceil().max(1.0) as usize;
    if diffusion_steps > 20_000 {
        return Err(CbPricingError::ResourceLimit(
            "LSMC working grid exceeds configured safety bound".into(),
        ));
    }
    let mut step_times = vec![0.0, maturity];
    step_times.extend(
        contract
            .future_exchange_dates
            .iter()
            .map(|date| (*date - contract.valuation_date) as f64 / 365.0),
    );
    step_times.extend(
        contract
            .event_grid
            .times
            .iter()
            .copied()
            .filter(|time| *time > 0.0 && *time <= maturity),
    );
    step_times.extend(
        market
            .dividends
            .iter()
            .map(|dividend| (dividend.date - contract.valuation_date) as f64 / 365.0)
            .filter(|time| *time > 0.0 && *time <= maturity),
    );
    if diffusion_steps > contract.future_exchange_dates.len() {
        step_times.extend(
            (1..diffusion_steps).map(|step| maturity * step as f64 / diffusion_steps as f64),
        );
    }
    step_times.sort_by(f64::total_cmp);
    step_times.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    let steps = step_times.len() - 1;
    let working_cells = config
        .num_paths
        .checked_mul(steps + 1)
        .ok_or_else(|| CbPricingError::ResourceLimit("LSMC working grid overflows".into()))?;
    if steps > 20_000 || working_cells > 50_000_000 {
        return Err(CbPricingError::ResourceLimit(
            "LSMC working grid exceeds configured safety bound".into(),
        ));
    }
    Ok(step_times)
}

pub(crate) fn price_lsmc_cb_with_dynamics(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    dynamics: &dyn LsmcDynamics,
) -> Result<CbPriceReport, CbPricingError> {
    price_lsmc_cb_internal(
        contract,
        market,
        config,
        false,
        false,
        None,
        None,
        Some(dynamics),
    )
    .map(|(report, _, _, _)| report)
}

/// Evaluate LSMC Greeks with common-random-number pathwise/LR references.
///
/// Central bumps freeze the base pathwise exercise actions and reuse the exact
/// path uniforms. Terminal contractual payoffs and default cashflows still
/// respond to the bumped market; stopping regressions are never refitted.
/// This is the deterministic finite-sample counterpart of the envelope and
/// score estimators: smooth path contributions are represented by the central
/// pathwise/LR estimates, while the bump columns expose the validation
/// references and their discrepancy gate.
pub fn evaluate_lsmc_pathwise_lr_greeks(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    request: &DiagnosticsRequest,
) -> Result<LsmcGreeksReport, CbPricingError> {
    evaluate_lsmc_pathwise_lr_greeks_with_credit_bump(contract, market, config, request, 1e-4)
}

/// Validation bump size is an annual hazard shift; both CS01 columns retain
/// one-basis-point units. The pathwise/weak estimate is independent of this bump.
pub fn evaluate_lsmc_pathwise_lr_greeks_with_credit_bump(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    request: &DiagnosticsRequest,
    credit_bump: f64,
) -> Result<LsmcGreeksReport, CbPricingError> {
    if !credit_bump.is_finite() || credit_bump <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "credit validation bump must be finite and positive".into(),
        ));
    }
    if config.jdcev.is_some()
        || config.endogenous_reset.is_some()
        || config.enable_auto_downward_reset
        || config.daily_stock_price_limit_pct.is_some()
        || config.daily_suspension_probability.is_some()
        || config.mandatory_terms.is_some()
        || config.dilution.is_some()
        || config.face_value_delisting.is_some()
        || (contract.spec.spec.instrument_class == crate::contract::InstrumentClass::Exchangeable
            && contract.spec.spec.conversion.exchangeable_dividend_rule
                == crate::contract::ExchangeableDividendRule::ProportionalSpot
            && contract
                .spec
                .spec
                .corporate_actions
                .iter()
                .any(|a| matches!(a, CorporateAction::Dividend { .. })))
    {
        return Err(CbPricingError::UnsupportedClause(
            "pathwise/LR Greeks require the supported fixed-strike GBM payoff law".into(),
        ));
    }
    let _ = request;
    let (base, pathwise_stats, _, policy) =
        price_lsmc_cb_internal(contract, market, config, false, true, None, None, None)?;
    let pathwise_stats = pathwise_stats.ok_or(CbPricingError::NonFiniteResult)?;
    let base_price = base.total_price;
    if !base_price.is_finite() || !market.spot.is_finite() || market.spot <= 0.0 {
        return Err(CbPricingError::NonFiniteResult);
    }

    // The validation bumps intentionally mirror the documented fixed sizes:
    // one percent of spot, one volatility point, one rate bp, and one credit
    // hazard bp. All eight calls retain the base exercise actions and seed.
    let spot_bump = 0.01 * market.spot;
    let vol_bump = 0.01;
    let rate_bump = 1e-4;
    let frozen_report = |bumped: ConvertibleMarketSnapshot| {
        price_lsmc_cb_internal(
            contract,
            &bumped,
            config,
            false,
            false,
            None,
            Some(&policy),
            None,
        )
        .map(|(report, _, _, _)| report)
    };
    let frozen_price = |bumped| frozen_report(bumped).map(|r| r.total_price);
    let up_spot = frozen_price(lsmc_bump_spot(market, spot_bump))?;
    let down_spot = frozen_price(lsmc_bump_spot(market, -spot_bump))?;
    let up_vol = frozen_price(lsmc_bump_vol(market, vol_bump))?;
    let down_vol = frozen_price(lsmc_bump_vol(market, -vol_bump))?;
    let up_rate = frozen_price(lsmc_bump_discount(market, rate_bump))?;
    let down_rate = frozen_price(lsmc_bump_discount(market, -rate_bump))?;
    let up_credit_report = frozen_report(lsmc_bump_credit(market, credit_bump))?;
    let down_credit_report = frozen_report(lsmc_bump_credit(market, -credit_bump))?;
    let up_credit = up_credit_report.total_price;
    let down_credit = down_credit_report.total_price;
    let all_values = [
        up_spot,
        down_spot,
        up_vol,
        down_vol,
        up_rate,
        down_rate,
        up_credit,
        down_credit,
    ];
    if all_values.iter().any(|value| !value.is_finite()) {
        return Err(CbPricingError::NonFiniteResult);
    }

    let bump_delta = (up_spot - down_spot) / (2.0 * spot_bump);
    let bump_gamma = (up_spot - 2.0 * base_price + down_spot) / (spot_bump * spot_bump);
    let sigma = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |s| s.flat_volatility);
    let bump_vega = (up_vol - down_vol) / (vol_bump + sigma.min(vol_bump));
    let bump_rho = (up_rate - down_rate) / (2.0 * rate_bump);
    // CS01 is reported as the price change for one hazard basis point.
    let credit_boundary = market
        .credit_curve
        .as_ref()
        .is_none_or(|c| c.hazard_rates.iter().any(|h| *h < credit_bump));
    let bump_cs01 = if credit_boundary {
        (up_credit - base_price) * (1e-4 / credit_bump)
    } else {
        (up_credit - down_credit) * (0.5e-4 / credit_bump)
    };

    // A rare default crossing makes a small CRN credit bump noisy even when
    // the zero-hazard weak estimator is deterministic. Include reference error.
    let credit_reference_se = (up_credit_report
        .monte_carlo_confidence_interval()
        .standard_error
        + if credit_boundary {
            base.monte_carlo_confidence_interval().standard_error
        } else {
            down_credit_report
                .monte_carlo_confidence_interval()
                .standard_error
        })
        * (if credit_boundary { 1e-4 } else { 0.5e-4 })
        / credit_bump;
    // These columns come from the same simulated paths used for the base
    // price.  The bump columns above are retained solely as CRN validation
    // references; they are never used to construct a pathwise/LR estimate.
    let LsmcPathwiseLrStats {
        pathwise_delta,
        pathwise_delta_se,
        lr_gamma,
        lr_gamma_se,
        pathwise_lr_vega,
        pathwise_lr_vega_se,
        pathwise_rho,
        pathwise_rho_se,
        lr_cs01,
        lr_cs01_se,
    } = pathwise_stats;

    // A symmetric scale is important for finite samples: a CRN bump can be
    // exactly zero when no simulated path changes exercise/default state,
    // while the unbiased LR sample remains non-zero.  The unit floor keeps
    // that comparison well-conditioned without feeding the bump back into
    // any estimator.
    let relative = |estimate: f64, reference: f64| {
        (estimate - reference).abs() / estimate.abs().max(reference.abs()).max(1.0)
    };
    let max_relative_discrepancy = [
        relative(pathwise_delta, bump_delta),
        relative(lr_gamma, bump_gamma),
        relative(pathwise_lr_vega, bump_vega),
        relative(pathwise_rho, bump_rho),
        relative(lr_cs01, bump_cs01),
    ]
    .into_iter()
    .fold(0.0, f64::max);
    Ok(LsmcGreeksReport {
        base_price,
        pathwise_delta,
        pathwise_delta_se,
        lr_gamma,
        lr_gamma_se,
        pathwise_lr_vega,
        pathwise_lr_vega_se,
        pathwise_rho,
        pathwise_rho_se,
        lr_cs01,
        lr_cs01_se,
        bump_delta,
        bump_gamma,
        bump_vega,
        bump_rho,
        bump_cs01,
        max_relative_discrepancy,
        validated_within_tolerance: [
            (pathwise_delta, bump_delta, pathwise_delta_se),
            (lr_gamma, bump_gamma, lr_gamma_se),
            (pathwise_lr_vega, bump_vega, pathwise_lr_vega_se),
            (pathwise_rho, bump_rho, pathwise_rho_se),
            (lr_cs01, bump_cs01, lr_cs01_se + credit_reference_se),
        ]
        .iter()
        .all(|(x, y, se)| (x - y).abs() <= 6.0 * se + 0.05 * y.abs().max(1.0)),
    })
}

fn lsmc_bump_spot(
    market: &ConvertibleMarketSnapshot,
    absolute_bump: f64,
) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    bumped.spot += absolute_bump;
    if let Some(surface) = &mut bumped.equity_surface {
        surface.spot = bumped.spot;
    }
    bumped
}

fn lsmc_bump_vol(market: &ConvertibleMarketSnapshot, bump: f64) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    if let Some(surface) = &mut bumped.equity_surface {
        surface.flat_volatility = (surface.flat_volatility + bump).max(0.0);
    }
    bumped
}

fn lsmc_bump_discount(market: &ConvertibleMarketSnapshot, bump: f64) -> ConvertibleMarketSnapshot {
    let mut bumped = market.clone();
    for (time, discount) in bumped
        .discount_curve
        .times
        .iter()
        .copied()
        .zip(bumped.discount_curve.discounts.iter_mut())
    {
        *discount *= (-bump * time).exp();
    }
    bumped
}

fn lsmc_bump_credit(market: &ConvertibleMarketSnapshot, bump: f64) -> ConvertibleMarketSnapshot {
    crate::calibration::apply_oas_shift(market, bump, crate::calibration::OasShiftMode::CreditOnly)
}

#[derive(Clone, Copy, Debug)]
struct LsmcDualStats {
    raw_dual_mean: f64,
    dual_standard_error: f64,
}

#[derive(Clone, Copy, Debug)]
struct LsmcPathwiseLrStats {
    pathwise_delta: f64,
    pathwise_delta_se: f64,
    lr_gamma: f64,
    lr_gamma_se: f64,
    pathwise_lr_vega: f64,
    pathwise_lr_vega_se: f64,
    pathwise_rho: f64,
    pathwise_rho_se: f64,
    lr_cs01: f64,
    lr_cs01_se: f64,
}

type EvaluatedPathSet = (Vec<f64>, Vec<StoppingAction>, Vec<usize>);

struct LsmcStoppingPolicy {
    coefficients: Vec<[f64; 20]>,
    actions: Vec<StoppingAction>,
    steps: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn price_lsmc_cb_internal(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    collect_dual_stats: bool,
    collect_pathwise_stats: bool,
    mut reset_game: Option<(&LsmcBackwardResetGameConfig, &mut f64)>,
    frozen_policy: Option<&LsmcStoppingPolicy>,
    dynamics: Option<&dyn LsmcDynamics>,
) -> Result<
    (
        CbPriceReport,
        Option<LsmcPathwiseLrStats>,
        Option<LsmcDualStats>,
        LsmcStoppingPolicy,
    ),
    CbPricingError,
> {
    crate::pide::require_immediate_conversion(contract)?;
    market
        .validate_for_pricing()
        .map_err(CbPricingError::Market)?;
    if let Some(terms) = config.mandatory_terms.as_ref() {
        terms.validate()?;
    }
    if market.valuation_date != contract.valuation_date
        || market.venue != contract.spec.spec.venue
        || market.currency != contract.spec.spec.currency
    {
        return Err(CbPricingError::InvalidRequest(
            "market identity must match the resolved contract".into(),
        ));
    }
    if let Some(terms) = market.cross_currency {
        terms.validate().map_err(CbPricingError::Market)?;
    }
    if config.num_paths == 0 || config.steps_per_year == 0 || config.basis_degree > 12 {
        return Err(CbPricingError::InvalidRequest(
            "LSMC path and basis parameters are outside their domain".into(),
        ));
    }
    if !config.downward_reset_probability.is_finite()
        || !(0.0..=1.0).contains(&config.downward_reset_probability)
        || config
            .downward_reset_floor
            .is_some_and(|floor| !floor.is_finite() || floor <= 0.0)
    {
        return Err(CbPricingError::InvalidRequest(
            "downward reset probability/floor is outside its domain".into(),
        ));
    }
    if config
        .daily_stock_price_limit_pct
        .is_some_and(|limit| !limit.is_finite() || limit <= 0.0 || limit > 1.0)
    {
        return Err(CbPricingError::InvalidRequest(
            "daily_stock_price_limit_pct must be in (0, 1]".into(),
        ));
    }
    if config
        .daily_suspension_probability
        .is_some_and(|probability| !probability.is_finite() || !(0.0..1.0).contains(&probability))
    {
        return Err(CbPricingError::InvalidRequest(
            "daily_suspension_probability must be in [0, 1)".into(),
        ));
    }
    if let Some(policy) = config.endogenous_reset {
        policy.validate()?;
    }
    if let Some(rule) = config.face_value_delisting {
        rule.validate()?;
    }
    if let Some(jdcev) = &config.jdcev {
        jdcev.validate().map_err(CbPricingError::Market)?;
    }
    if let Some(dilution) = config.dilution.as_ref() {
        dilution.validate()?;
    }
    crate::contract::admit_backend_contract(
        &contract.spec.spec,
        config.enable_extended_clauses,
        config.mandatory_terms.is_some(),
    )?;
    if !config.enable_extended_clauses && contract.spec.spec.make_whole.is_some() {
        return Err(CbPricingError::UnsupportedClause(
            "make-whole event transform is unsupported by LSMC".into(),
        ));
    }
    if !config.enable_extended_clauses
        && (contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .any(|call| call.notice_days > 0)
            || contract
                .spec
                .spec
                .holder_puts
                .iter()
                .any(|put| put.notice_days > 0))
    {
        return Err(CbPricingError::UnsupportedClause(
            "call/put notice period requires delayed exercise backend".into(),
        ));
    }

    let base_sigma = market
        .equity_surface
        .as_ref()
        .ok_or_else(|| {
            CbPricingError::Market(crate::errors::CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?
        .flat_volatility;
    if !market.spot.is_finite() || market.spot <= 0.0 || !base_sigma.is_finite() || base_sigma < 0.0
    {
        return Err(CbPricingError::Market(
            crate::errors::CbMarketError::InvalidMarketInput(
                "spot and equity volatility must be finite and in domain".into(),
            ),
        ));
    }
    let (effective_spot, sigma) = if market.cross_currency.is_some() {
        (
            market.effective_spot(),
            market.effective_volatility(base_sigma),
        )
    } else {
        (market.spot, base_sigma)
    };
    let step_times = if let Some(model) = dynamics {
        model.time_grid().to_vec()
    } else {
        lsmc_time_grid(contract, market, config)?
    };
    let steps = step_times.len() - 1;
    if steps > 20_000
        || config
            .num_paths
            .checked_mul(steps + 1)
            .is_none_or(|n| n > 50_000_000)
    {
        return Err(CbPricingError::ResourceLimit(
            "LSMC working grid exceeds configured safety bound".into(),
        ));
    }
    let maturity = step_times[steps];
    let calendar_offset = dynamics.map_or(0.0, LsmcDynamics::calendar_time_offset);
    let terminal_date = contract
        .valuation_date
        .add_days(((maturity + calendar_offset) * 365.0).round() as i32);
    if collect_dual_stats {
        let history_cells = contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .filter_map(|c| c.trigger)
            .chain(contract.spec.spec.resets.iter().filter_map(|r| r.trigger))
            .chain(
                contract
                    .spec
                    .spec
                    .holder_puts
                    .iter()
                    .filter_map(|p| p.trigger),
            )
            .try_fold(0usize, |sum, rule| sum.checked_add(rule.window_days))
            .and_then(|width| width.checked_mul(steps + 1))
            .and_then(|width| width.checked_mul(config.num_paths));
        if history_cells.is_none_or(|cells| cells > 50_000_000) {
            return Err(CbPricingError::ResourceLimit(
                "nested dual legal-history storage exceeds its cell budget".into(),
            ));
        }
    }
    let initial_call_triggers = trigger_states_for_kind(contract, 0)?;
    let mut initial_reset_triggers = trigger_states_for_kind(contract, 1)?;
    if initial_reset_triggers.is_empty() && config.endogenous_reset.is_some() {
        initial_reset_triggers.push(FutureTriggerPathState::new(TriggerRule {
            threshold: 0.85,
            required_days: 15,
            window_days: 30,
            missing_policy: MissingObservationPolicy::Skip,
            direction: TriggerDirection::Less,
        })?);
    }
    let initial_put_triggers = trigger_states_for_kind(contract, 2)?;
    let mut step_bond_cash = vec![0.0; steps + 1];
    let mut deterministic_default = None;
    let mut deterministic_default_cash = None;
    let mut step_crossed_events = vec![Vec::new(); steps + 1];
    for event in contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date >= contract.valuation_date)
    {
        let event_time = (event.date - contract.valuation_date) as f64 / 365.0 - calendar_offset;
        if event_time < -1e-12 {
            continue;
        }
        let mapped = step_times
            .partition_point(|time| *time < event_time - 1e-12)
            .min(steps);
        step_crossed_events[mapped].push(event);
        match event.kind {
            EventKind::Coupon | EventKind::Redemption if event.date != terminal_date => {
                step_bond_cash[mapped] += event.cash_amount;
            }
            EventKind::Default if deterministic_default.is_none() => {
                deterministic_default = Some(mapped);
                deterministic_default_cash = Some(crate::resolve::default_settlement(
                    contract,
                    event.date,
                    event.cash_amount,
                ));
            }
            _ => {}
        }
    }
    let half_sigma2 = 0.5 * sigma * sigma;
    let mut step_schedules = Vec::with_capacity(steps + 1);
    let root_make_whole_cash = step_crossed_events[0]
        .iter()
        .filter(|e| matches!(e.kind, EventKind::MakeWhole))
        .map(|e| e.cash_amount)
        .sum();
    let root_has_make_whole = step_crossed_events[0]
        .iter()
        .any(|e| matches!(e.kind, EventKind::MakeWhole));
    step_schedules.push(LsmcStepSchedule {
        date: contract.valuation_date,
        time: 0.0,
        dt: 0.0,
        rf: market.instantaneous_rate(0.0, 1.0 / 365.0),
        borrow: market.borrow_rate(0.0).map_err(CbPricingError::Market)?,
        hazard: market.hazard_rate(0.0),
        drift: 0.0,
        dividend_amounts: Vec::new(),
        observe_close: false,
        crossed_events: std::mem::take(&mut step_crossed_events[0]),
        default_prob: 0.0,
        put_win: false,
        within_put_defense: false,
        conv_avail: contract.conversion_is_available(contract.valuation_date),
        put_event: active_put_event(contract, contract.valuation_date),
        call_event: active_call_event(contract, contract.valuation_date),
        call_notice_days: contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .find(|call| {
                contract.valuation_date >= call.start_date
                    && contract.valuation_date <= call.end_date
            })
            .map_or(0, |call| call.notice_days),
        put_notice_days: put_notice_days_on(contract, contract.valuation_date),
        has_make_whole_event: root_has_make_whole,
        make_whole_cash: root_make_whole_cash,
    });
    for (step, crossed_events_slot) in step_crossed_events.iter_mut().enumerate().skip(1) {
        let time = step_times[step];
        let left_time = step_times[step - 1];
        let dt = time - left_time;
        let date = contract
            .valuation_date
            .add_days(((time + calendar_offset) * 365.0 + 1e-10).floor() as i32);
        let observe_close =
            ((date - contract.valuation_date) as f64 / 365.0 - calendar_offset - time).abs()
                < 1e-12
                && contract.future_exchange_dates.binary_search(&date).is_ok();
        let crossed_events = std::mem::take(crossed_events_slot);
        let has_make_whole_event = crossed_events
            .iter()
            .any(|event| matches!(event.kind, EventKind::MakeWhole));
        let make_whole_cash = crossed_events
            .iter()
            .filter_map(|event| match event.kind {
                EventKind::MakeWhole => Some(event.cash_amount.max(0.0)),
                _ => None,
            })
            .sum::<f64>();
        let dividend_amounts = market
            .dividends
            .iter()
            .filter(|dividend| {
                let dividend_time =
                    (dividend.date - contract.valuation_date) as f64 / 365.0 - calendar_offset;
                dividend_time > left_time + 1e-12
                    && dividend_time <= time + 1e-12
                    && !contract
                        .events_on(dividend.date)
                        .iter()
                        .any(|event| matches!(event.kind, EventKind::Dividend))
            })
            .map(|dividend| dividend.amount)
            .collect::<Vec<_>>();
        let rf = market.instantaneous_rate(left_time, time);
        let borrow = crate::hybrid_amc::integrate_borrow(market, left_time, time)? / dt
            + market.cross_currency.map_or(0.0, |terms| {
                terms.effective_carry_adjustment(rf, base_sigma)
            });
        let hazard = crate::hybrid_amc::integrate_hazard(market, left_time, time) / dt;
        let call_notice_days = contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .find(|call| {
                date >= call.start_date
                    && date <= call.end_date
                    && call.hard_protection_until.is_none_or(|until| date > until)
            })
            .map_or(0, |call| call.notice_days);
        let put_notice_days = put_notice_days_on(contract, date);
        let within_put_defense = config.endogenous_reset.is_some_and(|policy| {
            within_put_defense_horizon(contract, date, policy.put_defense_horizon_days)
        });
        step_schedules.push(LsmcStepSchedule {
            date,
            time,
            dt,
            rf,
            borrow,
            hazard,
            drift: (rf - borrow - half_sigma2) * dt,
            dividend_amounts,
            observe_close,
            crossed_events,
            default_prob: 1.0 - (-hazard * dt).exp(),
            put_win: active_put_window(contract, date),
            within_put_defense,
            conv_avail: observe_close && contract.conversion_is_available(date),
            put_event: observe_close
                .then(|| active_put_event(contract, date))
                .flatten(),
            call_event: if !observe_close {
                None
            } else {
                active_call_event(contract, date)
            },
            call_notice_days,
            put_notice_days,
            has_make_whole_event,
            make_whole_cash,
        });
    }
    let step_dfs: Vec<f64> = step_times
        .iter()
        .map(|time| market.discount_factor(*time))
        .collect();
    let mut principal = contract.state.outstanding_principal;
    let deterministic_principal = step_schedules
        .iter()
        .enumerate()
        .map(|(step, schedule)| {
            if step > 0 {
                for event in &schedule.crossed_events {
                    if matches!(
                        event.kind,
                        EventKind::Redemption | EventKind::CorporateAction(_)
                    ) && let Some(CorporateAction::PartialRedemption { fraction, .. }) = contract
                        .spec
                        .spec
                        .corporate_actions
                        .iter()
                        .find(|action| action.source_id() == event.source_id)
                    {
                        principal *= 1.0 - fraction;
                    }
                }
            }
            principal
        })
        .collect::<Vec<_>>();
    let auto_reset_floor = auto_reset_floor(contract);
    let base_recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let recovery_rate = if contract.spec.spec.credit_support.secured
        || contract.spec.spec.credit_support.guarantor.is_some()
    {
        (base_recovery + 0.25 * (1.0 - base_recovery)).clamp(0.0, 1.0)
    } else {
        base_recovery
    };
    let equity_loss = dynamics.map_or(
        contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0),
        LsmcDynamics::equity_loss,
    );
    let default_policy = contract.spec.spec.default_terms.policy;
    let use_jdcev_path = config.jdcev.is_some() || (equity_loss - 1.0).abs() > 1e-12;
    let game_config = reset_game.as_ref().map(|(game, _)| *game);
    let game_floors = if game_config.is_some() {
        (0..=steps)
            .map(|step| {
                expected_game_floor(
                    contract,
                    market,
                    step_times[step],
                    contract.state.outstanding_principal,
                    recovery_rate,
                    default_policy,
                )
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let legal_features = config.endogenous_reset.is_some()
        || config.enable_auto_downward_reset
        || !contract.spec.spec.resets.is_empty()
        || contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .any(|c| c.trigger.is_some())
        || contract
            .spec
            .spec
            .holder_puts
            .iter()
            .any(|p| p.trigger.is_some());
    let simulate_paths = |rng: &PhiloxRng, game_fit: Option<&[[f64; 20]]>| {
        let mut generated = Vec::with_capacity(config.num_paths);

        for path in 0..config.num_paths {
            let base_path = (path / 2) as u64;
            let antithetic = path % 2 == 1;
            let bridge_normals =
                if config.sampling_method == LsmcSamplingMethod::HaltonBrownianBridge {
                    Some(halton_brownian_bridge_normals(base_path, &step_times, rng))
                } else {
                    None
                };
            let mut spots = vec![effective_spot; steps + 1];
            let mut spot_tangents = vec![1.0; steps + 1];
            let mut volatility_tangents = vec![0.0; steps + 1];
            let mut rate_tangents = vec![0.0; steps + 1];
            let mut trigger_states = Vec::new();
            let mut model_steps =
                dynamics.map_or_else(Vec::new, |model| vec![model.initial_step(); steps + 1]);
            let mut discounts = if dynamics.is_some() {
                vec![1.0; steps + 1]
            } else {
                Vec::new()
            };
            let mut step_normals = if collect_pathwise_stats {
                Vec::with_capacity(steps)
            } else {
                Vec::new()
            };
            let mut conversion_prices = vec![contract.state.conversion_price; steps + 1];
            let mut outstanding_principal = vec![contract.state.outstanding_principal; steps + 1];
            let mut soft_call = vec![false; steps + 1];
            let mut conditional_put = vec![false; steps + 1];
            soft_call[0] = initial_call_triggers
                .iter()
                .any(FutureTriggerPathState::active);
            conditional_put[0] = initial_put_triggers
                .iter()
                .any(FutureTriggerPathState::active);
            let game_steps = if game_config.is_some() { steps + 1 } else { 0 };
            let mut reset_active = vec![false; game_steps];
            let legal_steps = if legal_features || game_config.is_some() {
                steps + 1
            } else {
                0
            };
            let mut put_progress = vec![trigger_progress(&initial_put_triggers); legal_steps];
            let mut soft_call_progress =
                vec![trigger_progress(&initial_call_triggers); legal_steps];
            let mut ma20_spots = vec![effective_spot; game_steps];
            let mut reset_executed = vec![false; game_steps];
            let mut conversion_price = contract.state.conversion_price;
            let mut principal = contract.state.outstanding_principal;
            let mut soft_state = initial_call_triggers.clone();
            let mut reset_state = initial_reset_triggers.clone();
            let mut put_state = initial_put_triggers.clone();
            let mut default_step = deterministic_default;
            let mut default_cash = deterministic_default_cash;
            for event in &step_schedules[0].crossed_events {
                if matches!(event.kind, EventKind::Reset { .. }) {
                    apply_path_event(
                        contract,
                        event,
                        &mut spots[0],
                        &mut conversion_price,
                        &mut principal,
                        &mut default_cash,
                        reset_event_active(contract, event, &reset_state),
                    );
                }
            }
            conversion_prices[0] = conversion_price;
            let mut low_face_weekdays = 0usize;
            let mut close_ring = [0.0_f64; 19];
            let mut close_ring_len = 0usize;
            let mut close_ring_pos = 0usize;
            let mut last_weekday_close = effective_spot;
            let mut session_log_mean = 0.0;
            let mut session_variance = 0.0;
            let mut session_suspended = false;
            let mut new_session = true;

            if collect_dual_stats {
                trigger_states.push([soft_state.clone(), reset_state.clone(), put_state.clone()]);
            }
            for step in 1..=steps {
                if default_step.is_some_and(|default| default < step) {
                    if let Some(model) = dynamics.filter(|m| m.needs_factor_tail()) {
                        // Continue only exogenous factors, never terminated legal cashflows.
                        let mut normals = rng.normal4(base_path, step as u32);
                        if antithetic {
                            normals.iter_mut().for_each(|n| *n = -*n);
                        }
                        let transition = model.step(
                            step - 1,
                            spots[step - 1],
                            model_steps[step - 1].factors,
                            normals,
                        )?;
                        model_steps[step] = transition;
                        discounts[step] = discounts[step - 1] * transition.discount;
                        continue;
                    }
                    break;
                }
                let schedule = &step_schedules[step];
                if new_session {
                    let close_schedule = step_schedules[step..].iter().find(|s| s.observe_close);
                    session_suspended = config
                        .daily_suspension_probability
                        .zip(close_schedule)
                        .is_some_and(|(probability, close)| {
                            let day = (close.date - contract.valuation_date) as u32;
                            rng.uniform4(base_path, day.wrapping_add(0xC000))[3] < probability
                        });
                    new_session = false;
                }
                let suspended_today = session_suspended;
                let dt = schedule.dt;
                let sqrt_dt = dt.sqrt();
                let sigma_sqrt_dt = sigma * sqrt_dt;
                let prev_spot = spots[step - 1];
                let z_base = match config.sampling_method {
                    LsmcSamplingMethod::PhiloxAntithetic => rng.normal4(base_path, step as u32)[0],
                    LsmcSamplingMethod::HaltonQmc => halton_normal(base_path, step, rng),
                    LsmcSamplingMethod::HaltonBrownianBridge => bridge_normals
                        .as_ref()
                        .and_then(|normals| normals.get(step - 1).copied())
                        .unwrap_or(0.0),
                };
                let z = z_base * if antithetic { -1.0 } else { 1.0 };
                if collect_pathwise_stats {
                    step_normals.push(z);
                }
                if let Some(model) = dynamics {
                    let mut normals = rng.normal4(base_path, step as u32);
                    if antithetic {
                        normals.iter_mut().for_each(|n| *n = -*n);
                    }
                    let transition =
                        model.step(step - 1, prev_spot, model_steps[step - 1].factors, normals)?;
                    // Rates, credit and other factors keep evolving while the stock is halted.
                    discounts[step] = discounts[step - 1] * transition.discount;
                    model_steps[step] = transition;
                }
                if suspended_today {
                    spots[step] = last_weekday_close;
                } else if dynamics.is_some() {
                    spots[step] = prev_spot * model_steps[step].log_return.exp();
                } else if !use_jdcev_path {
                    spots[step] = prev_spot * (schedule.drift + sigma_sqrt_dt * z).exp();
                } else {
                    let local_sigma = config
                        .jdcev
                        .map_or(sigma, |params| params.local_volatility(prev_spot, sigma));
                    let local_hazard = config.jdcev.map_or(schedule.hazard, |params| {
                        params.local_hazard(prev_spot, schedule.hazard)
                    });
                    let comp_drift = if config
                        .jdcev
                        .is_some_and(|params| params.compensate_default_drift)
                    {
                        local_hazard * equity_loss
                    } else {
                        0.0
                    };
                    let step_drift = (schedule.rf - schedule.borrow + comp_drift
                        - 0.5 * local_sigma * local_sigma)
                        * dt;
                    spots[step] = prev_spot * (step_drift + local_sigma * sqrt_dt * z).exp();
                }
                if suspended_today {
                    spot_tangents[step] = spot_tangents[step - 1];
                    volatility_tangents[step] = volatility_tangents[step - 1];
                    rate_tangents[step] = rate_tangents[step - 1];
                } else {
                    let growth = (schedule.drift + sigma_sqrt_dt * z).exp();
                    rate_tangents[step] = growth * (rate_tangents[step - 1] + prev_spot * dt);
                    spot_tangents[step] = if prev_spot > 0.0 {
                        spot_tangents[step - 1] * spots[step] / prev_spot
                    } else {
                        0.0
                    };
                    volatility_tangents[step] = if prev_spot > 0.0 {
                        volatility_tangents[step - 1] * spots[step] / prev_spot
                            + spots[step] * (-sigma * dt + sqrt_dt * z)
                    } else {
                        0.0
                    };
                }
                let mut limited_spot = None;
                let mut limited_saturated = false;
                if let Some(limit) = config.daily_stock_price_limit_pct
                    && !suspended_today
                {
                    let local_sigma = config
                        .jdcev
                        .map_or(sigma, |p| p.local_volatility(prev_spot, sigma));
                    let comp = config
                        .jdcev
                        .filter(|p| p.compensate_default_drift)
                        .map_or(0.0, |p| {
                            p.local_hazard(prev_spot, schedule.hazard) * equity_loss
                        });
                    session_log_mean += (schedule.rf - schedule.borrow + comp
                        - 0.5 * local_sigma * local_sigma)
                        * dt;
                    session_variance += local_sigma * local_sigma * dt;
                    if schedule.observe_close {
                        let reference = schedule_ex_spot(schedule, last_weekday_close);
                        let target = schedule_ex_spot(
                            schedule,
                            last_weekday_close * (session_log_mean + 0.5 * session_variance).exp(),
                        );
                        let mean = if reference > 0.0 && target > 0.0 {
                            (target / reference).ln() - 0.5 * session_variance
                        } else {
                            session_log_mean
                        };
                        let adjusted_mean = limited_log_mean(mean, session_variance, limit)?;
                        let gross = (spots[step] / last_weekday_close).ln() + adjusted_mean
                            - session_log_mean;
                        let raw_multiplier = gross.exp();
                        let lower_multiplier = (1.0 - limit).max(0.0);
                        let upper_multiplier = 1.0 + limit;
                        let projected_multiplier =
                            raw_multiplier.clamp(lower_multiplier, upper_multiplier);
                        let saturated =
                            raw_multiplier < lower_multiplier || raw_multiplier > upper_multiplier;
                        limited_spot = Some(reference * projected_multiplier);
                        limited_saturated = saturated;
                    }
                }
                for amount in &schedule.dividend_amounts {
                    if spots[step] <= *amount {
                        spot_tangents[step] = 0.0;
                        volatility_tangents[step] = 0.0;
                        rate_tangents[step] = 0.0;
                    }
                    spots[step] = (spots[step] - amount).max(0.0);
                    if config.daily_stock_price_limit_pct.is_some()
                        || config.daily_suspension_probability.is_some()
                    {
                        last_weekday_close = (last_weekday_close - amount).max(1e-12);
                    }
                }
                for event in &schedule.crossed_events {
                    if matches!(
                        event.kind,
                        EventKind::Reset {
                            trigger: Some(_),
                            ..
                        }
                    ) {
                        continue;
                    }
                    rate_tangents[step] *= event_spot_derivative(event, spots[step]);
                    spot_tangents[step] *= event_spot_derivative(event, spots[step]);
                    volatility_tangents[step] *= event_spot_derivative(event, spots[step]);
                    if config.daily_suspension_probability.is_some() {
                        match &event.kind {
                            EventKind::Dividend => {
                                last_weekday_close =
                                    (last_weekday_close - event.cash_amount).max(0.0);
                            }
                            EventKind::CorporateAction(action) => {
                                last_weekday_close =
                                    corporate_action_spot(last_weekday_close, action);
                            }
                            _ => {}
                        }
                    }
                    apply_path_event(
                        contract,
                        event,
                        &mut spots[step],
                        &mut conversion_price,
                        &mut principal,
                        &mut default_cash,
                        reset_event_active(contract, event, &reset_state),
                    );
                }
                if let Some(projected) = limited_spot {
                    // The venue projection is applied after the ordinary
                    // ex-date actions.  This keeps schedule_ex_spot's
                    // reference from being deducted a second time.  Tangents
                    // follow the same order: saturated branches are hard
                    // limits, while interior branches receive the exact
                    // affine post-action multiplier.
                    if limited_saturated {
                        spot_tangents[step] = 0.0;
                        volatility_tangents[step] = 0.0;
                        rate_tangents[step] = 0.0;
                    } else if spots[step] > f64::MIN_POSITIVE {
                        let multiplier = projected / spots[step];
                        spot_tangents[step] *= multiplier;
                        volatility_tangents[step] *= multiplier;
                        rate_tangents[step] *= multiplier;
                    }
                    spots[step] = projected;
                }

                if default_step.is_none_or(|default| default > step) {
                    let default_u = rng.uniform4(base_path, (step as u32).wrapping_add(0x4000))[1];
                    let step_default_prob = if dynamics.is_some() {
                        -(-model_steps[step].hazard_integral).exp_m1()
                    } else if !use_jdcev_path {
                        schedule.default_prob
                    } else {
                        let local_hazard = config.jdcev.map_or(schedule.hazard, |params| {
                            params.local_hazard(prev_spot, schedule.hazard)
                        });
                        1.0 - (-local_hazard * dt).exp()
                    };
                    if default_u < step_default_prob {
                        default_step = Some(step);
                        default_cash = None;
                    }
                }
                if let Some(rule) = config.face_value_delisting
                    && schedule.observe_close
                    && !suspended_today
                {
                    if spots[step] < rule.face_threshold {
                        low_face_weekdays = low_face_weekdays.saturating_add(1);
                    } else {
                        low_face_weekdays = 0;
                    }
                    if low_face_weekdays >= rule.consecutive_trading_days && default_step.is_none()
                    {
                        default_step = Some(step);
                        default_cash =
                            Some(principal * rule.delisting_recovery_rate.clamp(0.0, 1.0));
                    }
                }
                let status = if suspended_today || default_step.is_some_and(|value| value <= step) {
                    ObservationStatus::NoTrade
                } else {
                    ObservationStatus::Traded
                };
                let close = Some(spots[step]);
                if schedule.observe_close {
                    for (state, call) in soft_state.iter_mut().zip(
                        contract
                            .spec
                            .spec
                            .issuer_calls
                            .iter()
                            .filter(|call| call.trigger.is_some()),
                    ) {
                        if schedule.date >= call.start_date
                            && schedule.date <= call.end_date
                            && call
                                .hard_protection_until
                                .is_none_or(|until| schedule.date > until)
                            && !call.call_waivers.iter().any(|waiver| {
                                schedule.date >= waiver.start_date
                                    && schedule.date <= waiver.end_date
                            })
                        {
                            state.try_observe(schedule.date, close, conversion_price, status)?;
                            soft_call[step] |= state.active();
                        } else {
                            state.reset();
                        }
                    }
                    let observe_puts = |states: &mut [FutureTriggerPathState],
                                        price: f64|
                     -> Result<(), CbPricingError> {
                        for (state, put) in states.iter_mut().zip(
                            contract
                                .spec
                                .spec
                                .holder_puts
                                .iter()
                                .filter(|put| put.trigger.is_some()),
                        ) {
                            if schedule.date >= put.start_date && schedule.date <= put.end_date {
                                state.try_observe(schedule.date, close, price, status)?;
                            } else {
                                state.reset();
                            }
                        }
                        Ok(())
                    };
                    let observe_put_before_reset = game_config.is_some() && !reset_state.is_empty();
                    if observe_put_before_reset {
                        observe_puts(&mut put_state, conversion_price)?;
                    }
                    for state in &mut reset_state {
                        state.try_observe(schedule.date, close, conversion_price, status)?;
                    }
                    if !reset_state.is_empty() {
                        let active = reset_state.iter().any(FutureTriggerPathState::active);
                        if let Some(game) = game_config {
                            reset_active[step] = active;
                            let (ma20, previous_close) = rolling_close_stats(
                                &close_ring[..close_ring_len],
                                last_weekday_close,
                                spots[step],
                            );
                            ma20_spots[step] = ma20;
                            let policy = config.endogenous_reset.unwrap_or_default();
                            let target = policy
                                .csrc_statutory_floor(ma20, previous_close)
                                .max(config.downward_reset_floor.unwrap_or(auto_reset_floor))
                                .max(auto_reset_floor);
                            let progress = trigger_progress(&put_state);
                            let call_progress = trigger_progress(&soft_state);
                            let u = rng.uniform4(base_path, (step as u32).wrapping_add(0x8000))[2];
                            let eligible = active
                                && status == ObservationStatus::Traded
                                && target < conversion_price
                                && !(policy.forbid_reset_below_bps
                                    && spots[step] < policy.audited_bps);
                            let execute = if let Some(fit) = game_fit {
                                let basis = reset_game_basis(
                                    spots[step],
                                    conversion_price,
                                    contract.state.conversion_price,
                                    progress,
                                    call_progress,
                                    config.basis_degree,
                                );
                                let new_basis = reset_game_basis(
                                    spots[step],
                                    target,
                                    contract.state.conversion_price,
                                    0.0,
                                    call_progress,
                                    config.basis_degree,
                                );
                                let old_excess = dot(&fit[step], &basis).max(0.0);
                                let new_excess = dot(&fit[step], &new_basis).max(0.0);
                                let floor = game_floors[step];
                                let put_price =
                                    schedule.put_event.as_ref().map_or(principal, |p| p.0);
                                let in_defense = within_put_defense_horizon(
                                    contract,
                                    schedule.date,
                                    policy.put_defense_horizon_days,
                                );
                                let benefit = (put_price - floor).max(new_excess - old_excess);
                                let cost = game.issuer_dilution_cost_weight
                                    * (new_excess - old_excess).max(0.0);
                                let approval = config.endogenous_reset.map_or(1.0, |p| {
                                    if spots[step] < p.audited_bps {
                                        p.below_bps_approval_probability
                                    } else {
                                        p.normal_approval_probability
                                    }
                                });
                                eligible
                                    && (progress >= game.min_put_counter_progress_for_reset
                                        || in_defense)
                                    && (put_price > floor + old_excess
                                        || contract.state.conversion_ratio_multiplier()
                                            * (principal / conversion_price)
                                            * spots[step]
                                            < policy.put_defense_parity_threshold)
                                    && new_excess > 0.0
                                    && new_excess >= old_excess
                                    && cost < benefit
                                    && u < approval
                            } else {
                                eligible && u < game.exploratory_reset_probability
                            };
                            if execute {
                                conversion_price = target;
                                reset_executed[step] = true;
                                reset_state
                                    .iter_mut()
                                    .for_each(FutureTriggerPathState::reset);
                                put_state.iter_mut().for_each(FutureTriggerPathState::reset);
                            }
                        } else if let Some(policy) = config.endogenous_reset {
                            if active {
                                let put_defense_eligible = !policy.put_defense_only
                                    || schedule.put_win
                                    || schedule.within_put_defense
                                    || contract.state.conversion_ratio_multiplier()
                                        * (principal / conversion_price.max(1e-12))
                                        * spots[step]
                                        < policy.put_defense_parity_threshold;
                                if put_defense_eligible {
                                    let approval_probability = if policy.forbid_reset_below_bps
                                        && spots[step] < policy.audited_bps
                                    {
                                        0.0
                                    } else if spots[step] < policy.audited_bps {
                                        policy.below_bps_approval_probability
                                    } else {
                                        policy.normal_approval_probability
                                    };
                                    if rng.uniform4(base_path, (step as u32).wrapping_add(0x8000))
                                        [2]
                                        < approval_probability
                                    {
                                        let (ma20_spot, prev_close) = rolling_close_stats(
                                            &close_ring[..close_ring_len],
                                            last_weekday_close,
                                            spots[step],
                                        );
                                        let csrc_floor = policy
                                            .csrc_statutory_floor(ma20_spot, prev_close)
                                            .max(auto_reset_floor);
                                        let target = (ma20_spot * policy.target_ma20_multiplier)
                                            .max(csrc_floor);
                                        if target < conversion_price {
                                            conversion_price = target.max(1e-12);
                                            reset_state
                                                .iter_mut()
                                                .for_each(FutureTriggerPathState::reset);
                                            put_state
                                                .iter_mut()
                                                .for_each(FutureTriggerPathState::reset);
                                        }
                                    }
                                }
                            }
                        } else if config.enable_auto_downward_reset
                            && active
                            && config.downward_reset_probability > 0.0
                            && rng.uniform4(base_path, (step as u32).wrapping_add(0x8000))[2]
                                < config.downward_reset_probability
                        {
                            let target = config
                                .downward_reset_floor
                                .unwrap_or(conversion_price * 0.85);
                            conversion_price =
                                clamp_auto_reset(auto_reset_floor, conversion_price.min(target));
                            reset_state
                                .iter_mut()
                                .for_each(FutureTriggerPathState::reset);
                            put_state.iter_mut().for_each(FutureTriggerPathState::reset);
                        }
                    }
                    if !observe_put_before_reset {
                        observe_puts(&mut put_state, conversion_price)?;
                    }
                    conditional_put[step] = put_state.iter().any(FutureTriggerPathState::active);
                }
                // Prescribed conditional resets consume this close, not yesterday's history.
                for event in &schedule.crossed_events {
                    if matches!(
                        event.kind,
                        EventKind::Reset {
                            trigger: Some(_),
                            ..
                        }
                    ) {
                        apply_path_event(
                            contract,
                            event,
                            &mut spots[step],
                            &mut conversion_price,
                            &mut principal,
                            &mut default_cash,
                            reset_event_active(contract, event, &reset_state),
                        );
                    }
                }
                if legal_features || game_config.is_some() {
                    put_progress[step] = trigger_progress(&put_state);
                    soft_call_progress[step] = trigger_progress(&soft_state);
                }
                if (config.endogenous_reset.is_some() || game_config.is_some())
                    && schedule.observe_close
                    && !suspended_today
                {
                    close_ring[close_ring_pos] = spots[step];
                    close_ring_pos = (close_ring_pos + 1) % 19;
                    close_ring_len = (close_ring_len + 1).min(19);
                }
                if schedule.observe_close {
                    new_session = true;
                    session_log_mean = 0.0;
                    session_variance = 0.0;
                }
                if (config.endogenous_reset.is_some()
                    || game_config.is_some()
                    || config.daily_stock_price_limit_pct.is_some()
                    || config.daily_suspension_probability.is_some())
                    && schedule.observe_close
                    && !suspended_today
                {
                    last_weekday_close = spots[step];
                }
                if collect_dual_stats {
                    trigger_states.push([
                        soft_state.clone(),
                        reset_state.clone(),
                        put_state.clone(),
                    ]);
                }
                conversion_prices[step] = conversion_price;
                outstanding_principal[step] = principal;
            }
            if spots.iter().chain(discounts.iter()).any(|x| !x.is_finite()) {
                return Err(CbPricingError::NonFiniteResult);
            }
            generated.push(PathState {
                model_steps,
                discounts,
                spots,
                spot_tangents,
                volatility_tangents,
                rate_tangents,
                trigger_states,
                step_normals,
                conversion_prices,
                initial_conversion_price: contract.spec.spec.conversion.initial_price,
                conversion_ratio_multiplier: contract.state.conversion_ratio_multiplier(),
                outstanding_principal,
                soft_call,
                conditional_put,
                default_step,
                default_cash,
                reset_active,
                put_progress,
                soft_call_progress,
                ma20_spots,
                reset_executed,
            });
        }
        Ok::<_, CbPricingError>(generated)
    };
    let mut path_states = simulate_paths(&PhiloxRng::new(config.seed), None)?;

    let degree = if legal_features {
        20
    } else if dynamics.is_some() {
        match config.basis_degree {
            0 => 1,
            1 => 4,
            2 => 10,
            _ => 17,
        }
    } else {
        config.basis_degree.saturating_add(1).min(16)
    };
    let mut fitted_coefficients = vec![[0.0_f64; 20]; steps + 1];
    let mut values = vec![0.0; config.num_paths];
    let mut stopping = vec![StoppingAction::Redemption; config.num_paths];
    // A path that never exercises is stopped at maturity; a path that
    // defaults is stopped at its simulated default step.  Rollback below
    // overwrites this only when an actual conversion/put/call decision is
    // selected.
    let mut stopped_step = path_states
        .iter()
        .map(|path| path.default_step.unwrap_or(steps))
        .collect::<Vec<_>>();
    let terminal_context = terminal_payoff_context(contract, terminal_date);
    for (index, path) in path_states.iter().enumerate() {
        match path.default_step {
            Some(step) if step == steps => {
                values[index] = recovery_value_at(
                    path,
                    steps,
                    recovery_rate,
                    equity_loss,
                    default_policy,
                    config.dilution.as_ref(),
                );
                stopping[index] = StoppingAction::Default;
            }
            Some(_) => {
                values[index] = 0.0;
                stopping[index] = StoppingAction::Default;
            }
            None => {
                let (value, action) = terminal_payoff(
                    contract,
                    path,
                    steps,
                    &terminal_context,
                    config.dilution.as_ref(),
                    config.mandatory_terms.as_ref(),
                    &step_schedules[steps],
                    sigma,
                );
                values[index] = value;
                stopping[index] = action;
            }
        }
    }

    // Conditional cash-bond tails use the full exogenous factor paths, not
    // sampled default indicators; current-date coupons are added after capture.
    let capture_floors =
        dynamics.is_some_and(|m| step_times.iter().any(|t| m.capture_requested(*t)));
    let mut floor_values = if capture_floors {
        vec![terminal_context.terminal_cash.max(0.0); path_states.len()]
    } else {
        Vec::new()
    };
    let mut sampled_floor_values = if capture_floors {
        path_states
            .iter()
            .map(|path| match path.default_step {
                Some(step) if step == steps => {
                    recovery_bond_cash_at(path, step, recovery_rate, default_policy)
                }
                Some(_) => 0.0,
                None => terminal_context.terminal_cash.max(0.0),
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut root_training_continuation = None;
    if let Some(policy) = frozen_policy {
        let coefficients = &policy.coefficients;
        if coefficients.len() != steps + 1
            || policy.actions.len() != config.num_paths
            || policy.steps.len() != config.num_paths
        {
            return Err(CbPricingError::InvalidRequest(
                "frozen LSMC policy grid mismatch".into(),
            ));
        }
        fitted_coefficients.copy_from_slice(coefficients);
        if config.out_of_sample_evaluation {
            path_states = simulate_paths(
                &PhiloxRng::new(config.seed.wrapping_add(0x9E37_79B9_7F4A_7C15)),
                None,
            )?;
        }
        (values, stopping, stopped_step) = evaluate_paths_with_coefficients(
            contract,
            config,
            &path_states,
            steps,
            recovery_rate,
            equity_loss,
            default_policy,
            config.dilution.as_ref(),
            config.mandatory_terms.as_ref(),
            &terminal_context,
            &step_schedules,
            &step_bond_cash,
            &step_dfs,
            coefficients,
            degree,
            sigma,
            Some(policy),
        )?;
    } else if game_config.is_some() {
        fitted_coefficients = fit_reset_game(
            contract,
            config,
            &path_states,
            &step_schedules,
            &step_bond_cash,
            &step_dfs,
            &game_floors,
            &terminal_context,
            recovery_rate,
            equity_loss,
            default_policy,
            sigma,
        )?;
        path_states = simulate_paths(
            &PhiloxRng::new(config.seed.wrapping_add(0x9E37_79B9_7F4A_7C15)),
            Some(&fitted_coefficients),
        )?;
        (values, stopping, stopped_step) = evaluate_reset_game_paths(
            contract,
            config,
            &path_states,
            &step_schedules,
            &step_bond_cash,
            &step_dfs,
            &game_floors,
            &terminal_context,
            &fitted_coefficients,
            recovery_rate,
            equity_loss,
            default_policy,
            sigma,
        );
        if let Some((_, count)) = reset_game.as_mut() {
            **count = path_states
                .iter()
                .zip(&stopped_step)
                .map(|(path, stop)| {
                    path.reset_executed[..=*stop]
                        .iter()
                        .filter(|reset| **reset)
                        .count() as f64
                })
                .sum::<f64>()
                / config.num_paths as f64;
        }
    } else {
        let mut basis_cache = vec![[0.0_f64; 20]; config.num_paths];
        for step in (1..steps).rev() {
            for (value, path) in values.iter_mut().zip(&path_states) {
                *value *=
                    path_discount(path, &step_dfs, step + 1) / path_discount(path, &step_dfs, step);
            }
            let schedule = &step_schedules[step];
            for (index, path) in path_states.iter().enumerate() {
                if path.default_step == Some(step) {
                    values[index] = recovery_value_at(
                        path,
                        step,
                        recovery_rate,
                        equity_loss,
                        default_policy,
                        config.dilution.as_ref(),
                    );
                    stopping[index] = StoppingAction::Default;
                } else if path.default_step.is_some_and(|default| default < step) {
                    values[index] = 0.0;
                    stopping[index] = StoppingAction::Default;
                }
            }
            for (floor_value, path) in floor_values.iter_mut().zip(&path_states) {
                let next = path.model_steps[step + 1];
                let q = (-next.hazard_integral).exp();
                *floor_value = next.discount
                    * (q * *floor_value
                        + (1.0 - q) * deterministic_principal[step + 1] * recovery_rate);
            }
            for (floor_value, path) in sampled_floor_values.iter_mut().zip(&path_states) {
                *floor_value *=
                    path_discount(path, &step_dfs, step + 1) / path_discount(path, &step_dfs, step);
                if path.default_step == Some(step) {
                    *floor_value = recovery_bond_cash_at(path, step, recovery_rate, default_policy);
                } else if path.default_step.is_some_and(|d| d < step) {
                    *floor_value = 0.0;
                }
            }
            if let Some(model) = dynamics.filter(|m| m.capture_requested(step_times[step])) {
                let mut coordinates = Vec::new();
                let mut targets = Vec::new();
                let mut floors = Vec::new();
                let mut path_indices = Vec::new();
                for (i, path) in path_states.iter().enumerate() {
                    if path.default_step.is_none_or(|d| d > step) {
                        coordinates.push([
                            path.spots[step].ln(),
                            path.model_steps[step].factors[0],
                            path.model_steps[step].factors[1],
                        ]);
                        // Fixed unit-weight matched default control; conditional
                        // mean is unchanged, even for an exercised CB target.
                        targets.push(values[i] - sampled_floor_values[i] + floor_values[i]);
                        floors.push(floor_values[i]);
                        path_indices.push(i);
                    }
                }
                let conversion_ratio = (schedule.conv_avail
                    && !contract.spec.spec.transfer_restrictions.restricted)
                    .then(|| path_states[0].conversion_ratio(step));
                model.capture_continuation(
                    step_times[step],
                    &coordinates,
                    &targets,
                    &floors,
                    &path_indices,
                    conversion_ratio,
                )?;
            }
            for floor_value in &mut floor_values {
                *floor_value += step_bond_cash[step];
            }
            for (floor_value, path) in sampled_floor_values.iter_mut().zip(&path_states) {
                if path.default_step.is_none_or(|d| d > step) {
                    *floor_value += step_bond_cash[step];
                }
            }
            // No stopping decision consumes this fit. Greek/frozen-policy and
            // dual diagnostics still retain their full continuation coefficients.
            if !collect_dual_stats
                && !collect_pathwise_stats
                && !schedule.has_exercise()
                && !dynamics.is_some_and(|m| m.capture_requested(step_times[step]))
            {
                for (value, path) in values.iter_mut().zip(&path_states) {
                    if path.default_step.is_none_or(|default| default > step) {
                        *value += step_bond_cash[step];
                    }
                }
                continue;
            }
            let mut matrix = [[0.0_f64; 20]; 20];
            let mut rhs = [0.0_f64; 20];
            let mut target_sum = 0.0;
            let mut alive_count = 0usize;
            for (index, path) in path_states.iter().enumerate() {
                if !path.default_step.is_none_or(|default| default > step) {
                    continue;
                }
                let basis = continuation_basis(path, step, degree, config.basis_degree);
                basis_cache[index] = basis;
                let target = values[index];
                target_sum += target;
                alive_count += 1;
                for i in 0..degree {
                    rhs[i] += basis[i] * target;
                    for j in i..degree {
                        matrix[i][j] += basis[i] * basis[j];
                    }
                }
            }
            for i in 0..degree {
                for j in (i + 1)..degree {
                    matrix[j][i] = matrix[i][j];
                }
            }
            let mut coefficients = [0.0_f64; 20];
            if !solve_scaled_stack(&matrix, &mut rhs, degree) {
                if degree > 0 {
                    coefficients[0] = target_sum / alive_count.max(1) as f64;
                }
            } else {
                coefficients[..degree].copy_from_slice(&rhs[..degree]);
            }
            fitted_coefficients[step] = coefficients;
            let cash = step_bond_cash[step];
            for (index, path) in path_states.iter().enumerate() {
                if !path.default_step.is_none_or(|default| default > step) {
                    continue;
                }
                values[index] += cash;
                let basis = &basis_cache[index];
                let continuation = (dot(&coefficients[..degree], &basis[..degree]) + cash).max(0.0);
                let obstacles = step_obstacles(
                    contract,
                    config,
                    path,
                    step,
                    path.spots[step],
                    schedule,
                    sigma,
                );
                let decision = exercise_action(contract, schedule, continuation, obstacles);
                let (best, action) = decision.map_or((continuation, None), |(v, a)| (v, Some(a)));
                if let Some(action) = action {
                    values[index] = best;
                    stopping[index] = action;
                    stopped_step[index] = step;
                }
            }
        }
        for (value, path) in values.iter_mut().zip(&path_states) {
            *value *= path_discount(path, &step_dfs, usize::from(steps > 0));
        }
        root_training_continuation =
            Some(values.iter().sum::<f64>() / values.len() as f64 + step_bond_cash[0]);
        if config.out_of_sample_evaluation {
            let evaluation_seed = config.seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let evaluation_paths = simulate_paths(&PhiloxRng::new(evaluation_seed), None)?;
            let (evaluation_values, evaluation_stopping, evaluation_stopped_step) =
                evaluate_paths_with_coefficients(
                    contract,
                    config,
                    &evaluation_paths,
                    steps,
                    recovery_rate,
                    equity_loss,
                    default_policy,
                    config.dilution.as_ref(),
                    config.mandatory_terms.as_ref(),
                    &terminal_context,
                    &step_schedules,
                    &step_bond_cash,
                    &step_dfs,
                    &fitted_coefficients,
                    degree,
                    sigma,
                    None,
                )?;
            path_states = evaluation_paths;
            values = evaluation_values;
            stopping = evaluation_stopping;
            stopped_step = evaluation_stopped_step;
        }
    }
    if steps > 0 {
        let continuation = root_training_continuation.unwrap_or_else(|| {
            values.iter().sum::<f64>() / values.len() as f64 + step_bond_cash[0]
        });
        let schedule = &step_schedules[0];
        for (index, path) in path_states.iter().enumerate() {
            let obstacles =
                step_obstacles(contract, config, path, 0, path.spots[0], schedule, sigma);
            let decision = if path.default_step == Some(0) {
                Some((
                    recovery_value_at(
                        path,
                        0,
                        recovery_rate,
                        equity_loss,
                        default_policy,
                        config.dilution.as_ref(),
                    ),
                    StoppingAction::Default,
                ))
            } else if let Some(policy) = frozen_policy {
                if policy.steps[index] == 0 {
                    let action = policy.actions[index];
                    let value = match action {
                        StoppingAction::Conversion => obstacles.conversion,
                        StoppingAction::HolderPut => obstacles.put.unwrap_or(f64::NAN),
                        StoppingAction::IssuerCall => obstacles.call.unwrap_or(f64::NAN),
                        _ => values[index],
                    };
                    Some((value, action))
                } else {
                    None
                }
            } else {
                exercise_action(contract, schedule, continuation, obstacles)
            };
            values[index] += step_bond_cash[0];
            if let Some((value, action)) = decision {
                values[index] = value;
                stopping[index] = action;
                stopped_step[index] = 0;
            }
        }
    }
    let stopped_equity_payoff = if collect_pathwise_stats {
        path_states
            .iter()
            .enumerate()
            .map(|(index, path)| {
                stopped_equity_payoff_at(
                    contract,
                    config,
                    path,
                    stopped_step[index],
                    stopping[index],
                    &step_schedules,
                    &terminal_context,
                    recovery_rate,
                    equity_loss,
                    default_policy,
                )
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let path_floors = path_states
        .iter()
        .map(|path| {
            discounted_bond_floor(
                path,
                &step_bond_cash,
                &step_dfs,
                steps,
                terminal_context.terminal_cash,
                recovery_rate,
                default_policy,
            )
        })
        .collect::<Vec<_>>();
    let raw_floor = path_floors.iter().sum::<f64>() / config.num_paths as f64;
    let mut floor = raw_floor;
    let use_floor_cv = config.use_bond_floor_control_variate
        && dynamics.is_none()
        && config
            .jdcev
            .is_none_or(|p| p.hazard_equity_elasticity == 0.0)
        && config.face_value_delisting.is_none()
        && stopped_step.iter().any(|step| *step > 0);
    if use_floor_cv {
        let mut analytical_floor = step_bond_cash[0];
        let mut survival_prev = 1.0;
        let base_discount = step_dfs[0].max(1e-12);
        for step in 1..=steps {
            let expected_step_recovery =
                if matches!(default_policy, DefaultResolutionPolicy::StockSettlement) {
                    0.0
                } else {
                    deterministic_principal[step] * recovery_rate
                };
            let discount = step_dfs[step] / base_discount;
            if deterministic_default == Some(step) {
                analytical_floor += survival_prev
                    * deterministic_default_cash.unwrap_or(expected_step_recovery)
                    * discount;
                survival_prev = 0.0;
                continue;
            }
            let schedule = &step_schedules[step];
            let p_def = config
                .jdcev
                .map_or(schedule.default_prob, |p| {
                    -(-p.local_hazard(effective_spot, schedule.hazard) * schedule.dt).exp_m1()
                })
                .clamp(0.0, 1.0);
            analytical_floor += survival_prev * p_def * expected_step_recovery * discount;
            let survival_after = survival_prev * (1.0 - p_def);
            if step < steps {
                analytical_floor += survival_after * step_bond_cash[step] * discount;
            } else {
                analytical_floor += survival_after * terminal_context.terminal_cash * discount;
            }
            survival_prev = survival_after;
        }
        if config.num_paths > 1 {
            let mean_y = values.iter().sum::<f64>() / config.num_paths as f64;
            let mean_x = raw_floor;
            let denom = (config.num_paths - 1) as f64;
            let cov_yx = values
                .iter()
                .zip(path_floors.iter())
                .map(|(y, x)| (*y - mean_y) * (*x - mean_x))
                .sum::<f64>()
                / denom;
            let var_x = path_floors
                .iter()
                .map(|x| (*x - mean_x) * (*x - mean_x))
                .sum::<f64>()
                / denom;
            let beta = if var_x > 1e-16 {
                (cov_yx / var_x).clamp(-10.0, 10.0)
            } else {
                0.0
            };
            for (value, path_floor) in values.iter_mut().zip(path_floors.iter()) {
                *value -= beta * (*path_floor - analytical_floor);
            }
        }
        floor = analytical_floor;
    }
    let raw_mean = values.iter().sum::<f64>() / values.len() as f64;
    let raw_se = pair_mean_and_se(&values).1;
    let use_hybrid_cv = config.antithetic_control_variate
        && dynamics.is_some_and(|m| m.risk_free_discount(step_times[steps]).is_some())
        && deterministic_default.is_none()
        && config.face_value_delisting.is_none()
        && config.endogenous_reset.is_none()
        && equity_loss == 1.0
        && matches!(
            default_policy,
            DefaultResolutionPolicy::BondRecovery | DefaultResolutionPolicy::CashSettlement
        )
        && !contract.spec.spec.credit_support.secured
        && contract.spec.spec.credit_support.guarantor.is_none()
        && stopped_step.iter().any(|s| *s > 0);
    if use_hybrid_cv {
        let model = dynamics.unwrap();
        let mut expected_rf = step_bond_cash[0];
        for step in 1..=steps {
            let cash = if step == steps {
                terminal_context.terminal_cash.max(0.0)
            } else {
                step_bond_cash[step]
            };
            expected_rf += cash
                * model
                    .risk_free_discount(step_times[step])
                    .ok_or(CbPricingError::NonFiniteResult)?;
        }
        let controls = path_states
            .iter()
            .zip(&path_floors)
            .map(|(path, sample)| {
                let mut q = 1.0;
                let mut rb = step_bond_cash[0];
                let mut rf = step_bond_cash[0];
                for step in 1..=steps {
                    let survive = (-path.model_steps[step].hazard_integral).exp();
                    let cash = if step == steps {
                        terminal_context.terminal_cash.max(0.0)
                    } else {
                        step_bond_cash[step]
                    };
                    let df = path.discounts[step];
                    // Match the simulator's right-end event/default settlement convention.
                    rb += q
                        * ((1.0 - survive) * deterministic_principal[step] * recovery_rate
                            + survive * cash)
                        * df;
                    rf += cash * df;
                    q *= survive;
                }
                [sample - rb, rf - expected_rf]
            })
            .collect::<Vec<_>>();
        let corrected_floor = cross_fit_controls(&path_floors, &controls, &path_floors);
        floor = corrected_floor.iter().sum::<f64>() / corrected_floor.len() as f64;
        // In-sample exercise fits depend on all paths. Fit the control weights
        // to the independent cash-bond proxy in that case, rather than leaking
        // a held-out pair through the shared stopping-policy regression.
        let fit_values = if config.out_of_sample_evaluation
            || !step_schedules[..steps]
                .iter()
                .any(LsmcStepSchedule::has_exercise)
        {
            &values
        } else {
            &path_floors
        };
        values = cross_fit_controls(&values, &controls, fit_values);
    }
    if values.iter().any(|v| !v.is_finite()) || !floor.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    // A final singleton retains its single-path weight in the clustered SE.
    let (mean, standard_error) = pair_mean_and_se(&values);
    let ci_95_half_width = if config.sampling_method == LsmcSamplingMethod::PhiloxAntithetic {
        1.959_963_984_540_054 * standard_error
    } else {
        f64::NAN
    };
    let mut stopping_counts = [0usize; 4];
    for action in &stopping {
        match action {
            StoppingAction::Conversion => stopping_counts[0] += 1,
            StoppingAction::IssuerCall => stopping_counts[1] += 1,
            StoppingAction::HolderPut => stopping_counts[2] += 1,
            StoppingAction::Default => stopping_counts[3] += 1,
            StoppingAction::Redemption => {}
        }
    }
    let conversion_probability = stopping_counts[0] as f64 / config.num_paths as f64;
    let call_probability = stopping_counts[1] as f64 / config.num_paths as f64;
    let put_probability = stopping_counts[2] as f64 / config.num_paths as f64;
    let default_probability = stopping_counts[3] as f64 / config.num_paths as f64;
    let probabilities = ProbabilityDiagnostics {
        conversion: conversion_probability,
        issuer_call: call_probability,
        holder_put: put_probability,
        default: default_probability,
    };
    let mut diagnostics = ModelDiagnostics::baseline(contract.state.event_version.clone());
    diagnostics.capability = CapabilityReport {
        status: CapabilityStatus::Approximation,
        mode: dynamics
            .map_or("lsmc-chebyshev", LsmcDynamics::label)
            .into(),
        details: vec![
            format!("paths:{}", config.num_paths),
            format!("steps:{}", steps),
            format!("regression:unit-variance;legal-features:{legal_features}"),
            format!(
                "exchange-closes:{}",
                step_schedules
                    .iter()
                    .filter(|step| step.observe_close)
                    .count()
            ),
            format!("se:{standard_error:.6}"),
            format!("ci95:{ci_95_half_width:.6}"),
        ],
    };
    diagnostics.capability.details.push(
        if config.sampling_method == LsmcSamplingMethod::PhiloxAntithetic {
            "error:antithetic-clusters-conditional-on-fitted-policy".into()
        } else {
            "error:within-scramble-dispersion".into()
        },
    );
    if config.antithetic_control_variate {
        diagnostics.capability.details.push(format!(
            "cv:hybrid-matched:{};raw-mean:{raw_mean:.12};raw-se:{raw_se:.12};controlled-mean:{mean:.12};controlled-se:{standard_error:.12}",
            use_hybrid_cv));
    }
    if dynamics.is_some() {
        diagnostics
            .capability
            .details
            .push("error:conditional-on-prepared-calibration".into());
    }
    if config.use_bond_floor_control_variate && !use_floor_cv {
        diagnostics
            .capability
            .details
            .push("cv:bond-floor-disabled-unmatched-law-or-root-exercise".into());
    }
    if config.out_of_sample_evaluation {
        diagnostics
            .capability
            .details
            .push("eval:out-of-sample".into());
    }
    if use_floor_cv {
        diagnostics.capability.details.push("cv:bond-floor".into());
    }
    match config.sampling_method {
        LsmcSamplingMethod::PhiloxAntithetic => {}
        LsmcSamplingMethod::HaltonQmc => diagnostics
            .capability
            .details
            .push("sampling:halton-qmc".into()),
        LsmcSamplingMethod::HaltonBrownianBridge => diagnostics
            .capability
            .details
            .push("sampling:halton-brownian-bridge".into()),
    }
    if let Some(probability) = config.daily_suspension_probability {
        diagnostics
            .capability
            .details
            .push(format!("suspension_prob:{probability:.4}"));
    }
    diagnostics.probabilities = probabilities;
    diagnostics.action_trace = ActionTraceSummary {
        event_state_version: contract.state.event_version.clone(),
        event_count: contract.event_book.events.len(),
        probabilities,
    };
    diagnostics.boundaries = BoundaryDiagnostics {
        policy: "lsmc-game-boundary".into(),
        lower_value: floor,
        upper_value: mean.max(floor),
        lower_finite: floor.is_finite(),
        upper_finite: mean.is_finite(),
        recovery_conservation_error: 0.0,
    };
    diagnostics.convergence = ConvergenceReport {
        grid_sizes: vec![steps],
        time_steps: vec![steps],
        values: vec![mean],
        absolute_errors: vec![standard_error],
        ..ConvergenceReport::default()
    };
    let report = CbPriceReport {
        model_price: mean,
        total_price: mean,
        bond_floor: floor,
        equity_value: (mean - floor).max(0.0),
        exercise_summary: ExerciseSummary {
            prob_conversion: conversion_probability,
            prob_call: call_probability,
            prob_put: put_probability,
            prob_default: default_probability,
        },
        diagnostics,
    };
    let dual_stats = if collect_dual_stats && config.out_of_sample_evaluation {
        Some(if stopped_step.iter().all(|step| *step == 0) {
            LsmcDualStats {
                raw_dual_mean: mean,
                dual_standard_error: standard_error,
            }
        } else {
            compute_lsmc_dual_stats(
                contract,
                config,
                &path_states,
                steps,
                recovery_rate,
                equity_loss,
                default_policy,
                deterministic_default,
                &terminal_context,
                &step_schedules,
                &step_bond_cash,
                &step_dfs,
                &fitted_coefficients,
                degree,
                sigma,
            )?
        })
    } else {
        None
    };
    let pathwise_stats = if collect_pathwise_stats {
        Some(compute_lsmc_pathwise_lr_stats(
            market,
            config,
            &path_states,
            &values,
            &stopped_step,
            &stopped_equity_payoff,
            &step_bond_cash,
            &step_dfs,
            &step_schedules,
            steps,
            sigma,
            effective_spot,
            recovery_rate,
            equity_loss,
            default_policy,
        ))
    } else {
        None
    };
    Ok((
        report,
        pathwise_stats,
        dual_stats,
        LsmcStoppingPolicy {
            coefficients: fitted_coefficients,
            actions: stopping,
            steps: stopped_step,
        },
    ))
}

/// Independent fitted-policy and nested stopping-dual estimates. Legacy field names
/// are retained; with issuer exercise these are policy diagnostics, not certified
/// two-player game bounds. The signed gap is never clipped.
pub fn evaluate_lsmc_primal_dual_bounds(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
) -> Result<LsmcPrimalDualReport, CbPricingError> {
    if config.endogenous_reset.is_some()
        || config.enable_auto_downward_reset
        || config.daily_stock_price_limit_pct.is_some()
        || config.daily_suspension_probability.is_some()
        || config.face_value_delisting.is_some()
        || config.sampling_method != LsmcSamplingMethod::PhiloxAntithetic
    {
        return Err(CbPricingError::UnsupportedClause(
            "nested dual currently requires the plain Philox diffusion and contractual resets"
                .into(),
        ));
    }
    let mut evaluation_config = *config;
    evaluation_config.out_of_sample_evaluation = true;
    let (price, _, dual_stats, _) = price_lsmc_cb_internal(
        contract,
        market,
        &evaluation_config,
        true,
        false,
        None,
        None,
        None,
    )?;
    let primal_lower_bound = price.total_price;
    let primal_standard_error = price
        .diagnostics
        .convergence
        .absolute_errors
        .first()
        .copied()
        .unwrap_or(0.0)
        .max(0.0);
    let dual_stats = dual_stats.ok_or_else(|| {
        CbPricingError::Solver("out-of-sample paths are required for the martingale dual".into())
    })?;
    let dual_upper_bound = dual_stats.raw_dual_mean;
    let dual_standard_error = dual_stats.dual_standard_error.max(0.0);
    let duality_gap = dual_upper_bound - primal_lower_bound;
    Ok(LsmcPrimalDualReport {
        primal_lower_bound,
        primal_standard_error,
        dual_upper_bound,
        dual_standard_error,
        duality_gap,
        midpoint_estimate: 0.5 * (primal_lower_bound + dual_upper_bound),
        bond_floor: price.bond_floor,
        exercise_summary: price.exercise_summary,
    })
}

fn path_discount(path: &PathState, deterministic: &[f64], step: usize) -> f64 {
    path.discounts
        .get(step)
        .copied()
        .unwrap_or(deterministic[step])
}

fn continuation_basis(
    path: &PathState,
    step: usize,
    degree: usize,
    polynomial_degree: usize,
) -> [f64; 20] {
    let moneyness = path.spots[step] / path.conversion_prices[step].max(1e-8);
    let progress = [
        path.soft_call_progress.get(step).copied().unwrap_or(0.0),
        path.put_progress.get(step).copied().unwrap_or(0.0),
        path.conversion_prices[step] / path.initial_conversion_price,
    ];
    let Some(model) = path.model_steps.get(step) else {
        let mut basis = chebyshev_basis_stack(moneyness, polynomial_degree.saturating_add(1)).0;
        if degree == 20 {
            basis[17..20].copy_from_slice(&progress);
        }
        return basis;
    };
    let mut basis = hybrid_continuation_basis(
        moneyness.max(1e-12).ln(),
        model.factors[0],
        model.factors[1],
    );
    if degree == 20 {
        let terms = match polynomial_degree {
            0 => 1,
            1 => 4,
            2 => 10,
            _ => 17,
        };
        basis[terms..17].fill(0.0);
        basis[17..20].copy_from_slice(&progress);
    }
    basis
}

pub(crate) fn hybrid_continuation_basis(x: f64, rate_z: f64, y: f64) -> [f64; 20] {
    let z = 10.0 * rate_z;
    [
        1.0,
        x,
        z,
        y,
        x * x,
        x * z,
        x * y,
        z * z,
        z * y,
        y * y,
        x * x * x,
        z * z * z,
        y * y * y,
        x * x * z,
        x * x * y,
        x * z * z,
        x * y * y,
        0.0,
        0.0,
        0.0,
    ]
}

/// Solve the clipped lognormal first moment, on the exchange-session clock.
fn limited_log_mean(mean: f64, variance: f64, limit: f64) -> Result<f64, CbPricingError> {
    let lower = (1.0 - limit).max(1e-12);
    let upper = 1.0 + limit;
    let target = (mean + 0.5 * variance).exp();
    if target < lower || target > upper {
        return Err(CbPricingError::InvalidRequest(
            "session carry lies outside daily price limits".into(),
        ));
    }
    if variance <= 1e-24 {
        return Ok(mean);
    }
    let sigma = variance.sqrt();
    let moment = |mu: f64| {
        let lo = (lower.ln() - mu) / sigma;
        let hi = (upper.ln() - mu) / sigma;
        lower * norm_cdf(lo)
            + upper * norm_cdf(-hi)
            + (mu + 0.5 * variance).exp() * (norm_cdf(hi - sigma) - norm_cdf(lo - sigma))
    };
    let mut lo = lower.ln() - 12.0 * sigma - variance;
    let mut hi = upper.ln() + 12.0 * sigma;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if moment(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

fn exercise_action(
    contract: &ResolvedConvertibleBond,
    schedule: &LsmcStepSchedule<'_>,
    continuation: f64,
    obstacles: StepObstacles,
) -> Option<(f64, StoppingAction)> {
    if schedule
        .crossed_events
        .iter()
        .any(|e| matches!(e.kind, EventKind::MandatoryConversion))
    {
        return Some((obstacles.conversion, StoppingAction::Conversion));
    }
    let mut best = continuation;
    let mut action = None;
    let mut holder = |value: f64, choice| {
        if value > best {
            best = value;
            action = Some(choice);
        }
    };
    holder(obstacles.conversion, StoppingAction::Conversion);
    if let Some(put) = obstacles.put {
        holder(put, StoppingAction::HolderPut);
    }
    if let Some(call) = obstacles.call {
        let priority = &contract.event_book.conflict_policy.priority;
        let put_first = priority
            .iter()
            .position(|p| *p == ExerciseConflictPriority::HolderPut)
            < priority
                .iter()
                .position(|p| *p == ExerciseConflictPriority::IssuerCall);
        let ceiling = if put_first {
            call.max(obstacles.put.unwrap_or(f64::NEG_INFINITY))
        } else {
            call
        };
        if best > ceiling {
            if obstacles.conversion >= ceiling {
                best = obstacles.conversion;
                action = Some(StoppingAction::Conversion);
            } else {
                best = ceiling;
                action = Some(if put_first && obstacles.put == Some(ceiling) {
                    StoppingAction::HolderPut
                } else {
                    StoppingAction::IssuerCall
                });
            }
        }
    }
    action.map(|action| (best, action))
}

#[derive(Clone, Copy, Debug)]
struct StepObstacles {
    conversion: f64,
    put: Option<f64>,
    call: Option<f64>,
}

#[allow(clippy::too_many_arguments)]
fn step_obstacles(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path: &PathState,
    step: usize,
    spot: f64,
    schedule: &LsmcStepSchedule<'_>,
    sigma: f64,
) -> StepObstacles {
    let base_ratio = path.conversion_ratio(step);
    let dilution_multiplier = config
        .dilution
        .as_ref()
        .map_or(1.0, |terms| terms.effective_ratio_multiplier(base_ratio));
    let diluted_base_ratio = diluted_conversion_ratio(base_ratio, config.dilution.as_ref());
    let make_whole_ratio = if schedule.has_make_whole_event {
        let remaining_years =
            ((contract.spec.spec.maturity_date - schedule.date) as f64 / 365.0).max(0.0);
        contract
            .spec
            .spec
            .make_whole
            .as_ref()
            .and_then(|rule| rule.additional_ratio(remaining_years).ok())
            .unwrap_or(0.0)
    } else {
        0.0
    };
    let mandatory = schedule
        .crossed_events
        .iter()
        .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
    let coupon = schedule
        .crossed_events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Coupon))
        .map(|e| e.cash_amount)
        .sum::<f64>();
    let partial = schedule
        .crossed_events
        .iter()
        .filter(|e| {
            matches!(e.kind, EventKind::Redemption)
                && contract.spec.spec.corporate_actions.iter().any(|action| {
                    action.source_id() == e.source_id
                        && matches!(action, CorporateAction::PartialRedemption { .. })
                })
        })
        .map(|e| e.cash_amount)
        .sum::<f64>();
    let principal_scale = if partial > 0.0 && step > 0 {
        path.outstanding_principal[step] / path.outstanding_principal[step - 1].max(1e-12)
    } else {
        1.0
    };
    let accrued = if contract.spec.spec.conversion.accrued_interest
        || contract
            .spec
            .spec
            .conversion_settlement
            .accrued_interest_on_conversion
    {
        crate::cashflows::exercise_accrued_amount(
            &contract.coupons,
            schedule.date,
            contract.spec.spec.face_per_unit,
        )
    } else {
        0.0
    };
    let conversion = if mandatory {
        config
            .mandatory_terms
            .as_ref()
            .map_or(diluted_base_ratio * spot, |terms| {
                terms.mandatory_payoff(
                    path.outstanding_principal[step],
                    base_ratio,
                    spot,
                    config.dilution.as_ref(),
                )
            })
            + coupon
            + partial
    } else if config.mandatory_terms.is_none() && schedule.conv_avail {
        (diluted_base_ratio + make_whole_ratio * dilution_multiplier) * spot
            + schedule.make_whole_cash
            + accrued
            + coupon
            + partial
    } else {
        f64::NEG_INFINITY
    };
    let local_sigma = config
        .jdcev
        .map_or(sigma, |params| params.local_volatility(spot, sigma));
    let local_hazard = config.jdcev.map_or(schedule.hazard, |params| {
        params.local_hazard(spot, schedule.hazard)
    });
    let rate = path.model_steps.get(step).map_or(schedule.rf, |m| m.rate);
    let local_hazard = path
        .model_steps
        .get(step)
        .map_or(local_hazard, |m| m.hazard);
    let local_sigma = path.model_steps.get(step).map_or(local_sigma, |m| m.sigma);
    let put = schedule.put_event.as_ref().and_then(|(price, trigger)| {
        if trigger.is_none() || path.conditional_put[step] {
            Some(
                effective_put_floor_with_notice(
                    *price * principal_scale,
                    schedule.put_notice_days,
                    rate,
                    local_hazard,
                ) + coupon
                    + partial,
            )
        } else {
            None
        }
    });
    let call = schedule.call_event.as_ref().and_then(|(price, trigger)| {
        (trigger.is_none() || path.soft_call[step]).then(|| {
            effective_call_ceiling_with_notice(
                *price * principal_scale,
                schedule.call_notice_days,
                schedule.conv_avail,
                diluted_base_ratio + make_whole_ratio * dilution_multiplier,
                spot,
                rate,
                schedule.borrow,
                local_hazard,
                local_sigma,
            ) + coupon
                + partial
        })
    });
    StepObstacles {
        conversion,
        put,
        call,
    }
}

#[allow(clippy::too_many_arguments)]
fn recovery_value_at_spot(
    path: &PathState,
    step: usize,
    spot: f64,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    dilution: Option<&crate::contract::DilutionTerms>,
) -> f64 {
    if let Some(cash) = path.default_cash {
        return cash;
    }
    let cash_rec = path.outstanding_principal[step] * recovery_rate;
    let ratio = diluted_conversion_ratio(path.conversion_ratio(step), dilution);
    let post_default_equity = ratio * (1.0 - equity_loss) * spot;
    match default_policy {
        DefaultResolutionPolicy::StockSettlement => post_default_equity,
        _ => cash_rec.max(post_default_equity),
    }
}

/// Evaluate the fitted Snell-envelope approximation at one state.  The
/// `defaulted_at_step` flag is explicit so the quadrature survival branch can
/// evaluate the same state with default switched off while the actual path
/// branch returns recovery when default occurs at this step.
#[allow(clippy::too_many_arguments)]
fn approximate_step_value(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path: &PathState,
    step: usize,
    spot: f64,
    steps: usize,
    terminal_context: &TerminalPayoffContext<'_>,
    schedule: &LsmcStepSchedule<'_>,
    step_bond_cash: &[f64],
    fitted_coefficients: &[[f64; 20]],
    degree: usize,
    sigma: f64,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    defaulted_at_step: bool,
) -> (f64, Option<StoppingAction>) {
    if path.default_step.is_some_and(|default| default < step) {
        return (0.0, Some(StoppingAction::Default));
    }
    if defaulted_at_step {
        return (
            recovery_value_at_spot(
                path,
                step,
                spot,
                recovery_rate,
                equity_loss,
                default_policy,
                config.dilution.as_ref(),
            ),
            Some(StoppingAction::Default),
        );
    }
    if step == steps {
        let mut terminal_path = path.clone();
        terminal_path.spots[step] = spot;
        let (value, action) = terminal_payoff(
            contract,
            &terminal_path,
            step,
            terminal_context,
            config.dilution.as_ref(),
            config.mandatory_terms.as_ref(),
            schedule,
            sigma,
        );
        return (value, Some(action));
    }

    let coefficients = fitted_coefficients.get(step).copied().unwrap_or([0.0; 20]);
    let mut basis = chebyshev_basis_stack(
        spot / path.conversion_prices[step].max(1e-8),
        config.basis_degree.saturating_add(1),
    )
    .0;
    if degree == 20 {
        basis[17..20]
            .copy_from_slice(&continuation_basis(path, step, degree, config.basis_degree)[17..20]);
    }
    let continuation =
        (dot(&coefficients[..degree], &basis[..degree]) + step_bond_cash[step]).max(0.0);
    let obstacles = step_obstacles(contract, config, path, step, spot, schedule, sigma);
    let decision = exercise_action(contract, schedule, continuation, obstacles);
    decision.map_or((continuation, None), |(v, a)| (v, Some(a)))
}

#[allow(clippy::too_many_arguments)]
fn conditional_discounted_next_value(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path: &PathState,
    step: usize,
    outer_index: usize,
    steps: usize,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    deterministic_default: Option<usize>,
    terminal_context: &TerminalPayoffContext<'_>,
    step_schedules: &[LsmcStepSchedule<'_>],
    step_bond_cash: &[f64],
    step_dfs: &[f64],
    fitted_coefficients: &[[f64; 20]],
    degree: usize,
    sigma: f64,
) -> Result<f64, CbPricingError> {
    let next_step = step + 1;
    let schedule = &step_schedules[next_step];
    let dt = schedule.dt;
    let previous_spot = path.spots[step];
    let local_sigma = config.jdcev.map_or(sigma, |params| {
        params.local_volatility(previous_spot, sigma)
    });
    let local_hazard = config.jdcev.map_or(schedule.hazard, |params| {
        params.local_hazard(previous_spot, schedule.hazard)
    });
    let comp_drift = if config
        .jdcev
        .is_some_and(|params| params.compensate_default_drift)
    {
        local_hazard * equity_loss
    } else {
        0.0
    };
    let step_drift = if config.jdcev.is_some() {
        (schedule.rf - schedule.borrow + comp_drift - 0.5 * local_sigma * local_sigma) * dt
    } else {
        schedule.drift
    };
    let sqrt_dt = dt.sqrt();
    let rng = PhiloxRng::new(config.seed ^ 0xE18B_55D2_91A0_74C3);
    let draws = if local_sigma == 0.0 { 1 } else { 32 };
    let mut expectation = 0.0;
    let mut child = path.clone();
    child.default_step = deterministic_default;
    child.default_cash = None;
    for draw in 0..draws {
        let z = rng.normal4((outer_index / 2 * 16 + draw / 2) as u64, step as u32)[0]
            * if (draw + outer_index) % 2 == 0 {
                1.0
            } else {
                -1.0
            };
        let mut next_spot = previous_spot * (step_drift + local_sigma * sqrt_dt * z).exp();
        for amount in &schedule.dividend_amounts {
            next_spot = (next_spot - amount).max(0.0);
        }
        let mut conversion_price = path.conversion_prices[step];
        let mut principal = path.outstanding_principal[step];
        let mut default_cash = None;
        let mut states = path.trigger_states[step].clone();
        for event in &schedule.crossed_events {
            if matches!(
                event.kind,
                EventKind::Reset {
                    trigger: Some(_),
                    ..
                }
            ) {
                continue;
            }
            apply_path_event(
                contract,
                event,
                &mut next_spot,
                &mut conversion_price,
                &mut principal,
                &mut default_cash,
                reset_event_active(contract, event, &states[1]),
            );
        }
        if schedule.observe_close {
            for (state, call) in states[0].iter_mut().zip(
                contract
                    .spec
                    .spec
                    .issuer_calls
                    .iter()
                    .filter(|c| c.trigger.is_some()),
            ) {
                if schedule.date >= call.start_date
                    && schedule.date <= call.end_date
                    && call.hard_protection_until.is_none_or(|d| schedule.date > d)
                    && !call
                        .call_waivers
                        .iter()
                        .any(|w| schedule.date >= w.start_date && schedule.date <= w.end_date)
                {
                    state.try_observe(
                        schedule.date,
                        Some(next_spot),
                        conversion_price,
                        ObservationStatus::Traded,
                    )?;
                } else {
                    state.reset();
                }
            }
            for state in &mut states[1] {
                state.try_observe(
                    schedule.date,
                    Some(next_spot),
                    conversion_price,
                    ObservationStatus::Traded,
                )?;
            }
            for (state, put) in states[2].iter_mut().zip(
                contract
                    .spec
                    .spec
                    .holder_puts
                    .iter()
                    .filter(|p| p.trigger.is_some()),
            ) {
                if schedule.date >= put.start_date && schedule.date <= put.end_date {
                    state.try_observe(
                        schedule.date,
                        Some(next_spot),
                        conversion_price,
                        ObservationStatus::Traded,
                    )?;
                } else {
                    state.reset();
                }
            }
        }
        for event in &schedule.crossed_events {
            if matches!(
                event.kind,
                EventKind::Reset {
                    trigger: Some(_),
                    ..
                }
            ) {
                apply_path_event(
                    contract,
                    event,
                    &mut next_spot,
                    &mut conversion_price,
                    &mut principal,
                    &mut default_cash,
                    reset_event_active(contract, event, &states[1]),
                );
            }
        }
        child.spots[next_step] = next_spot;
        child.conversion_prices[next_step] = conversion_price;
        child.outstanding_principal[next_step] = principal;
        child.default_cash = default_cash;
        child.soft_call[next_step] = states[0].iter().any(FutureTriggerPathState::active);
        child.conditional_put[next_step] = states[2].iter().any(FutureTriggerPathState::active);
        if !child.put_progress.is_empty() {
            child.put_progress[next_step] = trigger_progress(&states[2]);
        }
        if !child.soft_call_progress.is_empty() {
            child.soft_call_progress[next_step] = trigger_progress(&states[0]);
        }
        let (alive, _) = approximate_step_value(
            contract,
            config,
            &child,
            next_step,
            next_spot,
            steps,
            terminal_context,
            schedule,
            step_bond_cash,
            fitted_coefficients,
            degree,
            sigma,
            recovery_rate,
            equity_loss,
            default_policy,
            false,
        );
        let probability = if deterministic_default == Some(next_step) {
            1.0
        } else {
            -(-local_hazard * dt).exp_m1()
        };
        let recovery = recovery_value_at_spot(
            &child,
            next_step,
            next_spot,
            recovery_rate,
            equity_loss,
            default_policy,
            config.dilution.as_ref(),
        );
        expectation += ((1.0 - probability) * alive + probability * recovery) / draws as f64;
    }
    let beta = step_dfs[next_step] / step_dfs[step].max(1e-12);
    Ok(beta * expectation)
}

#[allow(clippy::too_many_arguments)]
fn compute_lsmc_dual_stats(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path_states: &[PathState],
    steps: usize,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    deterministic_default: Option<usize>,
    terminal_context: &TerminalPayoffContext<'_>,
    step_schedules: &[LsmcStepSchedule<'_>],
    step_bond_cash: &[f64],
    step_dfs: &[f64],
    fitted_coefficients: &[[f64; 20]],
    degree: usize,
    sigma: f64,
) -> Result<LsmcDualStats, CbPricingError> {
    let path_count = path_states.len();
    if path_count == 0 {
        return Ok(LsmcDualStats {
            raw_dual_mean: 0.0,
            dual_standard_error: 0.0,
        });
    }

    if steps == 0 || deterministic_default == Some(0) {
        let path = &path_states[0];
        let value = if deterministic_default == Some(0) {
            recovery_value_at(
                path,
                0,
                recovery_rate,
                equity_loss,
                default_policy,
                config.dilution.as_ref(),
            )
        } else {
            terminal_payoff(
                contract,
                path,
                0,
                terminal_context,
                config.dilution.as_ref(),
                config.mandatory_terms.as_ref(),
                &step_schedules[0],
                sigma,
            )
            .0
        };
        return Ok(LsmcDualStats {
            raw_dual_mean: value,
            dual_standard_error: 0.0,
        });
    }
    let mut dual_values = vec![0.0; path_count];
    for (index, path) in path_states.iter().enumerate() {
        let mut martingale = 0.0;
        let root = step_obstacles(
            contract,
            config,
            path,
            0,
            path.spots[0],
            &step_schedules[0],
            sigma,
        );
        let mut cumulative_coupon = step_bond_cash[0];
        let mut pathwise_max = root.conversion.max(root.put.unwrap_or(f64::NEG_INFINITY));
        for step in 1..=steps {
            let conditional = conditional_discounted_next_value(
                contract,
                config,
                path,
                step - 1,
                index,
                steps,
                recovery_rate,
                equity_loss,
                default_policy,
                deterministic_default,
                terminal_context,
                step_schedules,
                step_bond_cash,
                step_dfs,
                fitted_coefficients,
                degree,
                sigma,
            )?;
            let (value, action) = approximate_step_value(
                contract,
                config,
                path,
                step,
                path.spots[step],
                steps,
                terminal_context,
                &step_schedules[step],
                step_bond_cash,
                fitted_coefficients,
                degree,
                sigma,
                recovery_rate,
                equity_loss,
                default_policy,
                path.default_step == Some(step),
            );
            martingale += step_dfs[step] * value - step_dfs[step - 1] * conditional;

            let immediate = if action == Some(StoppingAction::Default) {
                recovery_value_at_spot(
                    path,
                    step,
                    path.spots[step],
                    recovery_rate,
                    equity_loss,
                    default_policy,
                    config.dilution.as_ref(),
                )
            } else if step == steps {
                // terminal_payoff already includes the terminal coupon and any
                // redemption cash, so it is the complete terminal reward.
                value
            } else {
                let obstacles = step_obstacles(
                    contract,
                    config,
                    path,
                    step,
                    path.spots[step],
                    &step_schedules[step],
                    sigma,
                );
                let holder_reward = obstacles
                    .conversion
                    .max(obstacles.put.unwrap_or(f64::NEG_INFINITY))
                    .max(0.0);
                if action == Some(StoppingAction::IssuerCall) {
                    obstacles.call.unwrap_or(holder_reward).max(0.0)
                } else {
                    // H_s is the reward available if stopped at s, not only
                    // the reward selected by the fitted stopping rule.  The
                    // fitted action is used only to identify an issuer-call
                    // endpoint of the game path.
                    holder_reward
                }
            };
            let h_value = cumulative_coupon + step_dfs[step] * immediate;
            pathwise_max = pathwise_max.max(h_value - martingale);
            if action != Some(StoppingAction::Default) {
                cumulative_coupon += step_dfs[step] * step_bond_cash[step];
            }

            // The dual maximum stops at default or at the first issuer call
            // imposed by the fitted game policy.  Conversion/put actions are
            // holder stopping choices and therefore remain candidates only at
            // this step; the path is otherwise allowed to continue.
            if path.default_step == Some(step) || action == Some(StoppingAction::IssuerCall) {
                break;
            }
        }
        dual_values[index] = if pathwise_max.is_finite() {
            pathwise_max
        } else {
            0.0
        };
    }
    let (raw_dual_mean, dual_standard_error) = pair_mean_and_se(&dual_values);
    Ok(LsmcDualStats {
        raw_dual_mean,
        dual_standard_error,
    })
}

/// Evaluate supplied continuation coefficients or frozen pathwise actions.
/// This contains no regression solve; terminal/default cashflows remain live.
#[allow(clippy::too_many_arguments)]
fn evaluate_paths_with_coefficients(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path_states: &[PathState],
    steps: usize,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    dilution: Option<&crate::contract::DilutionTerms>,
    mandatory_terms: Option<&crate::contract::MandatoryConversionTerms>,
    terminal_context: &TerminalPayoffContext<'_>,
    step_schedules: &[LsmcStepSchedule<'_>],
    step_bond_cash: &[f64],
    step_dfs: &[f64],
    fitted_coefficients: &[[f64; 20]],
    degree: usize,
    sigma: f64,
    frozen_policy: Option<&LsmcStoppingPolicy>,
) -> Result<EvaluatedPathSet, CbPricingError> {
    let mut values = vec![0.0; path_states.len()];
    let mut stopping = vec![StoppingAction::Redemption; path_states.len()];
    let mut stopped_step = path_states
        .iter()
        .map(|path| path.default_step.unwrap_or(steps))
        .collect::<Vec<_>>();
    for (index, path) in path_states.iter().enumerate() {
        match path.default_step {
            Some(step) if step == steps => {
                values[index] = recovery_value_at(
                    path,
                    steps,
                    recovery_rate,
                    equity_loss,
                    default_policy,
                    dilution,
                );
                stopping[index] = StoppingAction::Default;
            }
            Some(_) => {
                values[index] = 0.0;
                stopping[index] = StoppingAction::Default;
            }
            None => {
                let (value, action) = terminal_payoff(
                    contract,
                    path,
                    steps,
                    terminal_context,
                    dilution,
                    mandatory_terms,
                    &step_schedules[steps],
                    sigma,
                );
                values[index] = value;
                stopping[index] = action;
            }
        }
    }

    for step in (1..steps).rev() {
        for (value, path) in values.iter_mut().zip(path_states) {
            *value *= path_discount(path, step_dfs, step + 1) / path_discount(path, step_dfs, step);
        }
        let schedule = &step_schedules[step];
        for (index, path) in path_states.iter().enumerate() {
            if path.default_step == Some(step) {
                values[index] = recovery_value_at(
                    path,
                    step,
                    recovery_rate,
                    equity_loss,
                    default_policy,
                    dilution,
                );
                stopping[index] = StoppingAction::Default;
            } else if path.default_step.is_some_and(|default| default < step) {
                values[index] = 0.0;
                stopping[index] = StoppingAction::Default;
            }
        }
        let coefficients = fitted_coefficients.get(step).copied().unwrap_or([0.0; 20]);
        let cash = step_bond_cash[step];
        for (index, path) in path_states.iter().enumerate() {
            if !path.default_step.is_none_or(|default| default > step) {
                continue;
            }
            values[index] += cash;
            if frozen_policy.is_some_and(|policy| {
                policy.steps[index] != step || policy.actions[index] == StoppingAction::Default
            }) {
                continue;
            }
            let basis = continuation_basis(path, step, degree, config.basis_degree);
            let continuation = (dot(&coefficients[..degree], &basis[..degree]) + cash).max(0.0);
            let obstacles = step_obstacles(
                contract,
                config,
                path,
                step,
                path.spots[step],
                schedule,
                sigma,
            );
            if let Some(policy) = frozen_policy {
                let action = policy.actions[index];
                let payoff = match action {
                    StoppingAction::Conversion => obstacles.conversion,
                    StoppingAction::HolderPut => obstacles.put.ok_or_else(|| {
                        CbPricingError::InvalidRequest("frozen put is unavailable".into())
                    })?,
                    StoppingAction::IssuerCall => obstacles.call.ok_or_else(|| {
                        CbPricingError::InvalidRequest("frozen call is unavailable".into())
                    })?,
                    _ => continue,
                };
                values[index] = payoff;
                stopping[index] = action;
                stopped_step[index] = step;
                continue;
            }
            let decision = exercise_action(contract, schedule, continuation, obstacles);
            let (best, action) = decision.map_or((continuation, None), |(v, a)| (v, Some(a)));
            if let Some(action) = action {
                values[index] = best;
                stopping[index] = action;
                stopped_step[index] = step;
            }
        }
    }
    for (value, path) in values.iter_mut().zip(path_states) {
        *value *= path_discount(path, step_dfs, usize::from(steps > 0));
    }
    Ok((values, stopping, stopped_step))
}

#[inline]
fn pair_mean_and_se(values: &[f64]) -> (f64, f64) {
    let n = values.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mean = values.iter().sum::<f64>() / n as f64;
    if n < 3 {
        return (mean, f64::INFINITY);
    }
    if values.iter().all(|v| *v == values[0]) {
        return (mean, 0.0);
    }
    let clusters = n.div_ceil(2);
    let variance = values
        .chunks(2)
        .map(|p| (p.iter().sum::<f64>() - p.len() as f64 * mean).powi(2))
        .sum::<f64>();
    let se = if clusters > 1 {
        (variance * clusters as f64 / (clusters - 1) as f64).sqrt() / n as f64
    } else {
        0.0
    };
    (mean, se)
}

/// Two-fold control fitting splits whole independent antithetic clusters.
fn cross_fit_controls(values: &[f64], controls: &[[f64; 2]], fit_values: &[f64]) -> Vec<f64> {
    let clusters = fit_values
        .chunks(2)
        .zip(controls.chunks(2))
        .map(|(v, h)| {
            let n = v.len() as f64;
            (
                n,
                [
                    v.iter().sum::<f64>() / n,
                    h.iter().map(|h| h[0]).sum::<f64>() / n,
                    h.iter().map(|h| h[1]).sum::<f64>() / n,
                ],
            )
        })
        .collect::<Vec<_>>();
    let mut result = values.to_vec();
    for fold in 0..2 {
        let train = clusters
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 2 != fold)
            .map(|(_, x)| x)
            .collect::<Vec<_>>();
        if train.len() < 4 {
            continue;
        }
        let weight = train.iter().map(|(w, _)| *w).sum::<f64>();
        let means: [f64; 3] =
            std::array::from_fn(|k| train.iter().map(|(w, x)| w * x[k]).sum::<f64>() / weight);
        let cov = |i: usize, j: usize| {
            train
                .iter()
                .map(|(w, x)| w * (x[i] - means[i]) * (x[j] - means[j]))
                .sum::<f64>()
        };
        let a = cov(1, 1);
        let b = cov(1, 2);
        let c = cov(2, 2);
        let u = cov(0, 1);
        let v = cov(0, 2);
        let det = a * c - b * b;
        let beta = if a > 1e-18 && c > 1e-18 && det > 1e-10 * a * c {
            [(u * c - v * b) / det, (v * a - u * b) / det]
        } else if a >= c && a > 1e-18 {
            [u / a, 0.0]
        } else if c > 1e-18 {
            [0.0, v / c]
        } else {
            [0.0; 2]
        };
        for i in 0..result.len() {
            if (i / 2) % 2 == fold {
                result[i] -= beta[0] * controls[i][0] + beta[1] * controls[i][1];
            }
        }
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn effective_ratio_at_step(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path: &PathState,
    step: usize,
    schedule: &LsmcStepSchedule<'_>,
    terminal_context: &TerminalPayoffContext<'_>,
) -> f64 {
    let base_ratio = path.conversion_ratio(step);
    let dilution_multiplier = config
        .dilution
        .as_ref()
        .map_or(1.0, |terms| terms.effective_ratio_multiplier(base_ratio));
    let diluted_base_ratio = diluted_conversion_ratio(base_ratio, config.dilution.as_ref());
    let make_whole_ratio = if schedule.has_make_whole_event {
        let remaining_years =
            ((contract.spec.spec.maturity_date - schedule.date) as f64 / 365.0).max(0.0);
        contract
            .spec
            .spec
            .make_whole
            .as_ref()
            .and_then(|rule| rule.additional_ratio(remaining_years).ok())
            .unwrap_or(0.0)
    } else {
        0.0
    };
    let spot = path.spots[step].max(1e-12);
    if step == path.spots.len().saturating_sub(1)
        && terminal_context.mandatory
        && config.mandatory_terms.is_some()
    {
        let mandatory = config
            .mandatory_terms
            .as_ref()
            .map(|terms| {
                terms.mandatory_payoff(
                    path.outstanding_principal[step],
                    base_ratio,
                    spot,
                    config.dilution.as_ref(),
                ) / spot
            })
            .unwrap_or(diluted_base_ratio);
        mandatory + make_whole_ratio * dilution_multiplier
    } else {
        diluted_base_ratio + make_whole_ratio * dilution_multiplier
    }
}

#[allow(clippy::too_many_arguments)]
fn stopped_equity_payoff_at(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    path: &PathState,
    step: usize,
    action: StoppingAction,
    step_schedules: &[LsmcStepSchedule<'_>],
    terminal_context: &TerminalPayoffContext<'_>,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
) -> f64 {
    let step = step.min(path.spots.len().saturating_sub(1));
    match action {
        StoppingAction::Conversion => {
            effective_ratio_at_step(
                contract,
                config,
                path,
                step,
                &step_schedules[step],
                terminal_context,
            ) * path.spots[step]
        }
        StoppingAction::Default => {
            let cash_rec = path.outstanding_principal[step] * recovery_rate;
            let ratio =
                diluted_conversion_ratio(path.conversion_ratio(step), config.dilution.as_ref());
            let post_default_equity =
                ratio * (1.0 - equity_loss).max(0.0) * path.spots[step].max(0.0);
            if matches!(default_policy, DefaultResolutionPolicy::StockSettlement)
                || post_default_equity > cash_rec
            {
                post_default_equity
            } else {
                0.0
            }
        }
        StoppingAction::Redemption | StoppingAction::IssuerCall | StoppingAction::HolderPut => 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_lsmc_pathwise_lr_stats(
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    path_states: &[PathState],
    values: &[f64],
    stopped_step: &[usize],
    stopped_equity_payoff: &[f64],
    step_bond_cash: &[f64],
    step_dfs: &[f64],
    step_schedules: &[LsmcStepSchedule<'_>],
    steps: usize,
    sigma: f64,
    effective_spot: f64,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
) -> LsmcPathwiseLrStats {
    let count = path_states.len().min(values.len());
    if count == 0 {
        return LsmcPathwiseLrStats {
            pathwise_delta: 0.0,
            pathwise_delta_se: 1e-12,
            lr_gamma: 0.0,
            lr_gamma_se: 1e-12,
            pathwise_lr_vega: 0.0,
            pathwise_lr_vega_se: 1e-12,
            pathwise_rho: 0.0,
            pathwise_rho_se: 1e-12,
            lr_cs01: 0.0,
            lr_cs01_se: 1e-12,
        };
    }

    let parity_multiplier = market
        .cross_currency
        .map_or(1.0, |terms| terms.parity_fx_multiplier());
    let spot_scale = effective_spot.max(1e-12);
    let base_discount = step_dfs.first().copied().unwrap_or(1.0).max(1e-12);

    let mut discounted_equity = vec![0.0; count];
    let mut delta_samples = vec![0.0; count];
    let mut k_values = vec![1usize; count];
    for index in 0..count {
        let k = stopped_step.get(index).copied().unwrap_or(steps).min(steps);
        k_values[index] = k;
        let payoff = stopped_equity_payoff.get(index).copied().unwrap_or(0.0);
        let df = step_dfs.get(k).copied().unwrap_or(0.0) / base_discount;
        discounted_equity[index] = df * payoff;
        let path = &path_states[index];
        delta_samples[index] = if path.spots[k] > 0.0 {
            discounted_equity[index] / path.spots[k] * path.spot_tangents[k] * parity_multiplier
        } else {
            0.0
        };
    }
    let (pathwise_delta, pathwise_delta_se) = pair_mean_and_se(&delta_samples);
    let mut gamma_samples = vec![0.0; count];
    let mut vega_samples = vec![0.0; count];
    let mut rho_samples = vec![0.0; count];
    let mut cs01_samples = vec![0.0; count];
    for index in 0..count {
        let k = k_values[index];
        if k == 0 {
            continue;
        }
        let t = step_schedules[k].time.max(f64::MIN_POSITIVE);
        let delta_i = delta_samples[index];

        let first_dt = step_schedules[1].dt;
        let first_z = path_states[index]
            .step_normals
            .first()
            .copied()
            .unwrap_or(0.0);
        gamma_samples[index] = if sigma == 0.0 {
            0.0
        } else {
            delta_i * (first_z / (spot_scale * sigma * first_dt.sqrt()) - 1.0 / spot_scale)
        };
        let path = &path_states[index];
        vega_samples[index] = if path.spots[k] > 0.0 {
            discounted_equity[index] / path.spots[k] * path.volatility_tangents[k]
        } else {
            0.0
        };

        let mut coupon_rate_term = 0.0;
        let mut coupon_value = 0.0;
        for (step, schedule) in step_schedules.iter().enumerate().take(k).skip(1) {
            let discount = step_dfs.get(step).copied().unwrap_or(0.0) / base_discount;
            let time = schedule.time;
            let cash = step_bond_cash.get(step).copied().unwrap_or(0.0);
            coupon_rate_term += time * discount * cash;
            coupon_value += discount * cash;
        }
        let equity_rate = if path.spots[k] > 0.0 {
            discounted_equity[index] / path.spots[k] * path.rate_tangents[k]
        } else {
            0.0
        };
        rho_samples[index] = -coupon_rate_term - t * (values[index] - coupon_value) + equity_rate;

        {
            let path = &path_states[index];
            let mut cs01 = 0.0;
            let mut earned_cash = 0.0;
            for (step, schedule) in step_schedules.iter().enumerate().take(k + 1).skip(1) {
                // Once a path has defaulted there is no later survival score;
                // stopping at k likewise limits the LR sum to the observed
                // trajectory, as required by the single-pass estimator.
                if path.default_step.is_some_and(|default| default < step) {
                    break;
                }
                let hazard = config.jdcev.map_or(schedule.hazard, |params| {
                    params.local_hazard(path.spots[step.saturating_sub(1)], schedule.hazard)
                });
                let hazard = hazard.max(0.0);
                let dt = schedule.dt;
                if schedule.default_prob >= 1.0 - 1e-12 {
                    break;
                }
                let default_probability = -(-hazard * dt).exp_m1();
                let is_default = path.default_step == Some(step);
                let recovery = recovery_value_at(
                    path,
                    step,
                    recovery_rate,
                    equity_loss,
                    default_policy,
                    config.dilution.as_ref(),
                );
                let continuation_or_stopped_value = (values[index] - earned_cash)
                    / (step_dfs.get(step).copied().unwrap_or(1.0).max(1e-12) / base_discount);
                let jump = recovery - continuation_or_stopped_value;
                let discount = step_dfs.get(step).copied().unwrap_or(0.0) / base_discount;
                if default_probability == 0.0 {
                    // Weak derivative of this zero-intensity interval, conditional
                    // on its surviving path. Past cash and later stopped exposure
                    // are excluded; recovery is paid at the engine's step date.
                    cs01 += 1e-4 * dt * discount * jump;
                    if step < k {
                        earned_cash += discount * step_bond_cash[step];
                    }
                    continue;
                }
                let poisson_score = if is_default {
                    (1.0 - default_probability) / default_probability
                } else {
                    -1.0
                };
                // The realised branch is C_s + 1_{default}(R_s-C_s), so its
                // Poisson score has expectation dt*(1-p_s)(R_s-C_s).
                let realised = continuation_or_stopped_value + if is_default { jump } else { 0.0 };
                let discount = step_dfs.get(step).copied().unwrap_or(0.0) / base_discount;
                cs01 += 1e-4 * dt * discount * realised * poisson_score;
                if step < k {
                    earned_cash += discount * step_bond_cash[step];
                }
                if is_default {
                    break;
                }
            }
            cs01_samples[index] = cs01;
        }
    }

    let (lr_gamma, lr_gamma_se) = pair_mean_and_se(&gamma_samples);
    let (pathwise_lr_vega, pathwise_lr_vega_se) = pair_mean_and_se(&vega_samples);
    let (pathwise_rho, pathwise_rho_se) = pair_mean_and_se(&rho_samples);
    let (lr_cs01, lr_cs01_se) = pair_mean_and_se(&cs01_samples);
    LsmcPathwiseLrStats {
        pathwise_delta,
        pathwise_delta_se,
        lr_gamma,
        lr_gamma_se,
        pathwise_lr_vega,
        pathwise_lr_vega_se,
        pathwise_rho,
        pathwise_rho_se,
        lr_cs01,
        lr_cs01_se,
    }
}

fn trigger_states_for_kind(
    contract: &ResolvedConvertibleBond,
    kind: usize,
) -> Result<Vec<FutureTriggerPathState>, crate::errors::CbDataError> {
    let calls = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .filter_map(|call| call.trigger)
        .collect::<Vec<_>>();
    let resets = contract
        .spec
        .spec
        .resets
        .iter()
        .filter_map(|reset| reset.trigger)
        .collect::<Vec<_>>();
    let puts = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .filter_map(|put| put.trigger)
        .collect::<Vec<_>>();
    let (rules, offset) = match kind {
        0 => (&calls, 0),
        1 => (&resets, calls.len()),
        _ => (&puts, calls.len() + resets.len()),
    };
    rules
        .iter()
        .enumerate()
        .map(|(index, rule)| {
            let mut state = FutureTriggerPathState::new(*rule)?;
            if let Some(counter) = contract.state.trigger_counters.get(offset + index) {
                state.seed_from_counter(counter);
            }
            Ok(state)
        })
        .collect()
}

fn reset_event_active(
    contract: &ResolvedConvertibleBond,
    event: &crate::events::ResolvedEvent,
    states: &[FutureTriggerPathState],
) -> bool {
    if !matches!(
        event.kind,
        EventKind::Reset {
            trigger: Some(_),
            ..
        }
    ) {
        return false;
    }
    crate::resolve::reset_rule_index(&contract.spec, &contract.calendar, event)
        .and_then(|index| {
            let state_index = contract.spec.spec.resets[..index]
                .iter()
                .filter(|reset| reset.trigger.is_some())
                .count();
            states.get(state_index)
        })
        .is_some_and(FutureTriggerPathState::active)
}

fn schedule_ex_spot(schedule: &LsmcStepSchedule<'_>, mut spot: f64) -> f64 {
    for amount in &schedule.dividend_amounts {
        spot = (spot - amount).max(0.0);
    }
    for event in &schedule.crossed_events {
        match &event.kind {
            EventKind::Dividend => spot = (spot - event.cash_amount).max(0.0),
            EventKind::CorporateAction(action) => spot = corporate_action_spot(spot, action),
            _ => {}
        }
    }
    spot
}

fn event_spot_derivative(event: &crate::events::ResolvedEvent, spot: f64) -> f64 {
    match &event.kind {
        EventKind::Dividend => f64::from(spot > event.cash_amount),
        EventKind::CorporateAction(action) => match action {
            CorporateAction::BonusOrSplit { factor, .. }
            | CorporateAction::CapitalReduction { factor, .. } => 1.0 / factor,
            CorporateAction::RightsIssue { rights_ratio, .. } => 1.0 / (1.0 + rights_ratio),
            CorporateAction::AdditionalIssue {
                additional_ratio, ..
            } => 1.0 / (1.0 + additional_ratio),
            CorporateAction::EquityDistribution {
                cash_dividend_per_share,
                bonus_share_rate,
                new_share_rate,
                new_share_price,
                ..
            } => {
                if spot + new_share_rate * new_share_price > *cash_dividend_per_share {
                    1.0 / (1.0 + bonus_share_rate + new_share_rate)
                } else {
                    0.0
                }
            }
            _ => 1.0,
        },
        _ => 1.0,
    }
}

fn apply_path_event(
    contract: &ResolvedConvertibleBond,
    event: &crate::events::ResolvedEvent,
    spot: &mut f64,
    conversion_price: &mut f64,
    principal: &mut f64,
    default_cash: &mut Option<f64>,
    reset_active: bool,
) {
    match &event.kind {
        EventKind::CorporateAction(action) => match action {
            CorporateAction::PartialRedemption { fraction, .. } => {
                *principal *= (1.0 - fraction).max(0.0);
            }
            _ => {
                let mut ratio = contract.spec.spec.face_per_unit / conversion_price.max(1e-12);
                if !matches!(
                    action,
                    CorporateAction::DownwardReset { .. } | CorporateAction::Dividend { .. }
                ) {
                    *spot = corporate_action_spot(*spot, action);
                }
                apply_corporate_action_terms(&contract.spec, conversion_price, &mut ratio, action);
            }
        },
        EventKind::Dividend => {
            // Contract dividends are ordered with the other corporate actions;
            // matching market entries were excluded from the separate cash jumps.
            let cum_dividend_spot = *spot;
            *spot = (*spot - event.cash_amount).max(0.0);
            if let Some(action) = contract
                .spec
                .spec
                .corporate_actions
                .iter()
                .find(|action| action.source_id() == event.source_id)
            {
                let mut ratio = contract.spec.spec.face_per_unit / conversion_price.max(1e-12);
                crate::state::apply_corporate_action_terms_with_spot(
                    &contract.spec,
                    conversion_price,
                    &mut ratio,
                    action,
                    Some(cum_dividend_spot),
                );
            }
        }
        EventKind::Redemption => {
            if let Some(CorporateAction::PartialRedemption { fraction, .. }) =
                contract.spec.spec.corporate_actions.iter().find(|action| {
                    action.source_id() == event.source_id
                        || (action.date() == event.date
                            && matches!(action, CorporateAction::PartialRedemption { .. }))
                })
            {
                *principal *= (1.0 - fraction).max(0.0);
            }
        }
        EventKind::Reset { price, trigger, .. } if trigger.is_none() || reset_active => {
            *conversion_price =
                crate::resolve::reset_rule_index(&contract.spec, &contract.calendar, event)
                    .map_or_else(
                        || (*conversion_price).min(*price).max(1e-12),
                        |index| {
                            crate::state::reset_conversion_price(
                                &contract.spec,
                                &contract.spec.spec.resets[index],
                                *conversion_price,
                            )
                        },
                    );
        }
        EventKind::Default => {
            *default_cash = Some(crate::resolve::default_settlement(
                contract,
                event.date,
                event.cash_amount,
            ));
        }
        _ => {}
    }
}

fn auto_reset_floor(contract: &ResolvedConvertibleBond) -> f64 {
    contract
        .spec
        .spec
        .resets
        .iter()
        .map(|reset| {
            reset
                .lower_bound
                .max(reset.floor_ratio.unwrap_or(0.0) * contract.state.conversion_price)
                .max(reset.effective_floor())
        })
        .fold(0.0, f64::max)
}

fn clamp_auto_reset(floor: f64, candidate: f64) -> f64 {
    candidate.max(floor).max(1e-12)
}

fn rolling_close_stats(previous: &[f64], last_weekday_close: f64, current: f64) -> (f64, f64) {
    let sum = current + previous.iter().sum::<f64>();
    let count = (1 + previous.len()) as f64;
    let prev = if previous.is_empty() {
        current
    } else {
        last_weekday_close
    };
    (sum / count, prev)
}

fn within_put_defense_horizon(
    contract: &ResolvedConvertibleBond,
    date: ql_time::Date,
    horizon_days: u32,
) -> bool {
    let horizon = i32::try_from(horizon_days).unwrap_or(i32::MAX);
    contract.spec.spec.holder_puts.iter().any(|put| {
        let distance = if date < put.start_date {
            put.start_date - date
        } else if date > put.end_date {
            date - put.end_date
        } else {
            0
        };
        distance <= horizon
    })
}

fn active_put_event(
    contract: &ResolvedConvertibleBond,
    date: ql_time::Date,
) -> Option<(f64, Option<TriggerRule>)> {
    contract
        .events_on(date)
        .iter()
        .find_map(|event| match event.kind {
            EventKind::HolderPut { price, trigger, .. } => Some((price, trigger)),
            _ => None,
        })
}

fn active_call_event(
    contract: &ResolvedConvertibleBond,
    date: ql_time::Date,
) -> Option<(f64, Option<TriggerRule>)> {
    contract
        .events_on(date)
        .iter()
        .find_map(|event| match event.kind {
            EventKind::IssuerCall { price, trigger, .. } => Some((price, trigger)),
            _ => None,
        })
}

fn terminal_payoff_context(
    contract: &ResolvedConvertibleBond,
    terminal_date: ql_time::Date,
) -> TerminalPayoffContext<'_> {
    let events = contract.events_on(terminal_date);
    let terminal_cash = events
        .iter()
        .filter_map(|event| {
            matches!(event.kind, EventKind::Coupon | EventKind::Redemption)
                .then_some(event.cash_amount)
        })
        .sum::<f64>();
    let terminal_coupon = events
        .iter()
        .filter_map(|event| matches!(event.kind, EventKind::Coupon).then_some(event.cash_amount))
        .sum::<f64>();
    let mandatory = events
        .iter()
        .any(|event| matches!(event.kind, EventKind::MandatoryConversion));
    let conversion_allowed = mandatory || contract.conversion_is_available(terminal_date);
    TerminalPayoffContext {
        events,
        terminal_cash,
        terminal_coupon,
        mandatory,
        conversion_allowed,
    }
}

#[allow(clippy::too_many_arguments)]
fn terminal_payoff(
    contract: &ResolvedConvertibleBond,
    path: &PathState,
    step: usize,
    context: &TerminalPayoffContext<'_>,
    dilution: Option<&crate::contract::DilutionTerms>,
    mandatory_terms: Option<&crate::contract::MandatoryConversionTerms>,
    terminal_schedule: &LsmcStepSchedule<'_>,
    sigma: f64,
) -> (f64, StoppingAction) {
    let partial = context
        .events
        .iter()
        .filter(|e| {
            matches!(e.kind, EventKind::Redemption)
                && contract.spec.spec.corporate_actions.iter().any(|a| {
                    a.source_id() == e.source_id
                        && matches!(a, CorporateAction::PartialRedemption { .. })
                })
        })
        .map(|e| e.cash_amount)
        .sum::<f64>();
    let principal_scale = if partial > 0.0 && step > 0 {
        path.outstanding_principal[step] / path.outstanding_principal[step - 1]
    } else {
        1.0
    };
    let redemption_cash = context.terminal_cash - context.terminal_coupon - partial;
    let terminal_coupon = context.terminal_coupon;
    let mandatory = context.mandatory;
    let conversion_allowed = context.conversion_allowed;
    let base_ratio = path.conversion_ratio(step);
    let dilution_multiplier =
        dilution.map_or(1.0, |terms| terms.effective_ratio_multiplier(base_ratio));
    let diluted_base_ratio = diluted_conversion_ratio(base_ratio, dilution);
    let make_whole_bonus = context
        .events
        .iter()
        .find_map(|event| match &event.kind {
            EventKind::MakeWhole => {
                let remaining_years =
                    ((contract.spec.spec.maturity_date - event.date) as f64 / 365.0).max(0.0);
                let additional_ratio = contract
                    .spec
                    .spec
                    .make_whole
                    .as_ref()
                    .and_then(|rule| rule.additional_ratio(remaining_years).ok())
                    .unwrap_or(0.0);
                Some(
                    additional_ratio * dilution_multiplier * path.spots[step]
                        + event.cash_amount.max(0.0),
                )
            }
            _ => None,
        })
        .unwrap_or(0.0);
    let mandatory_conv = mandatory_terms.map_or(
        diluted_base_ratio * path.spots[step] + make_whole_bonus,
        |terms| {
            terms.mandatory_payoff(
                path.outstanding_principal[step],
                base_ratio,
                path.spots[step],
                dilution,
            ) + make_whole_bonus
        },
    );
    if mandatory || mandatory_terms.is_some() {
        return (
            mandatory_conv + terminal_coupon + partial,
            StoppingAction::Conversion,
        );
    }
    let conversion = if conversion_allowed {
        diluted_base_ratio * path.spots[step] + make_whole_bonus
    } else {
        f64::NEG_INFINITY
    };
    let call = context.events.iter().find_map(|event| match &event.kind {
        EventKind::IssuerCall {
            price,
            trigger,
            notice_days,
            ..
        } if trigger.is_none() || path.soft_call[step] => {
            let effective = effective_call_ceiling_with_notice(
                *price * principal_scale,
                *notice_days,
                conversion_allowed,
                diluted_base_ratio,
                path.spots[step],
                path.model_steps
                    .get(step)
                    .map_or(terminal_schedule.rf, |m| m.rate),
                terminal_schedule.borrow,
                path.model_steps
                    .get(step)
                    .map_or(terminal_schedule.hazard, |m| m.hazard),
                sigma,
            );
            Some(effective)
        }
        _ => None,
    });
    let put = context.events.iter().find_map(|event| match &event.kind {
        EventKind::HolderPut { price, trigger, .. }
            if trigger.is_none() || path.conditional_put[step] =>
        {
            Some(*price * principal_scale)
        }
        _ => None,
    });
    let mut value = redemption_cash;
    let mut action = StoppingAction::Redemption;
    if conversion > value {
        value = conversion;
        action = StoppingAction::Conversion;
    }
    for priority in contract.event_book.conflict_policy.priority.iter().rev() {
        match priority {
            ExerciseConflictPriority::HolderPut => {
                if let Some(put) = put
                    && put > value
                {
                    value = put;
                    action = StoppingAction::HolderPut;
                }
            }
            ExerciseConflictPriority::IssuerCall => {
                if let Some(call) = call {
                    let cap = call.max(conversion);
                    if cap < value {
                        value = cap;
                        action = if conversion >= call {
                            StoppingAction::Conversion
                        } else {
                            StoppingAction::IssuerCall
                        };
                    }
                }
            }
            _ => {}
        }
    }
    (value + terminal_coupon + partial, action)
}

fn recovery_value_at(
    path: &PathState,
    step: usize,
    recovery_rate: f64,
    equity_loss: f64,
    default_policy: DefaultResolutionPolicy,
    dilution: Option<&crate::contract::DilutionTerms>,
) -> f64 {
    if let Some(cash) = path.default_cash {
        return cash;
    }
    let cash_rec = path.outstanding_principal[step] * recovery_rate;
    let ratio = diluted_conversion_ratio(path.conversion_ratio(step), dilution);
    let post_default_equity = ratio * (1.0 - equity_loss) * path.spots[step];
    match default_policy {
        DefaultResolutionPolicy::StockSettlement => post_default_equity,
        _ => cash_rec.max(post_default_equity),
    }
}

fn recovery_bond_cash_at(
    path: &PathState,
    step: usize,
    recovery_rate: f64,
    default_policy: DefaultResolutionPolicy,
) -> f64 {
    if let Some(cash) = path.default_cash {
        return cash;
    }
    match default_policy {
        DefaultResolutionPolicy::StockSettlement => 0.0,
        _ => path.outstanding_principal[step] * recovery_rate,
    }
}

fn discounted_bond_floor(
    path: &PathState,
    step_cash: &[f64],
    step_dfs: &[f64],
    steps: usize,
    terminal_cash: f64,
    recovery_rate: f64,
    default_policy: DefaultResolutionPolicy,
) -> f64 {
    let default_step = path.default_step;
    let mut value = if default_step == Some(0) {
        0.0
    } else {
        step_cash[0]
    };
    for (step, cash) in step_cash.iter().enumerate().take(steps).skip(1) {
        if default_step.is_none_or(|default| step < default) {
            value += *cash * path_discount(path, step_dfs, step);
        }
    }
    match default_step {
        Some(step) => {
            value
                + recovery_bond_cash_at(path, step, recovery_rate, default_policy)
                    * path_discount(path, step_dfs, step)
        }
        None => value + terminal_cash.max(0.0) * path_discount(path, step_dfs, steps),
    }
}

fn active_put_window(contract: &ResolvedConvertibleBond, date: ql_time::Date) -> bool {
    contract
        .spec
        .spec
        .holder_puts
        .iter()
        .any(|window| date >= window.start_date && date <= window.end_date)
}

fn chebyshev_basis_stack(moneyness: f64, degree: usize) -> ([f64; 20], usize) {
    let m = if moneyness.is_finite() {
        moneyness.max(0.0)
    } else {
        0.0
    };
    let x = ((m - 1.0) / (m + 1.0)).clamp(-1.0, 1.0);
    let degree = degree.min(16);
    let mut basis = [0.0_f64; 20];
    if degree == 0 {
        return (basis, degree);
    }
    basis[0] = 1.0;
    if degree > 1 {
        basis[1] = x;
    }
    for index in 2..degree {
        basis[index] = 2.0 * x * basis[index - 1] - basis[index - 2];
    }
    (basis, degree)
}

/// Standardize nonconstant columns before solving. Absorb the frozen affine
/// scales into the returned raw-basis coefficients, so every policy evaluator
/// (including out-of-sample paths) uses exactly the same fitted transformation.
pub(crate) fn solve_scaled_stack(gram: &[[f64; 20]; 20], rhs: &mut [f64; 20], n: usize) -> bool {
    if n == 0
        || n > 20
        || !gram[0][0].is_finite()
        || gram[0][0] <= 0.0
        || rhs[..n].iter().any(|x| !x.is_finite())
        || gram[..n]
            .iter()
            .any(|row| row[..n].iter().any(|x| !x.is_finite()))
    {
        return false;
    }
    let count = gram[0][0];
    let mut means = [0.0; 20];
    let mut scales = [1.0; 20];
    let mut active = vec![0];
    for i in 1..n {
        means[i] = gram[0][i] / count;
        let var = (gram[i][i] / count - means[i] * means[i]).max(0.0);
        if var > 1e-12 * (gram[i][i] / count).abs() {
            scales[i] = var.sqrt();
            active.push(i);
        }
    }
    let mut matrix = [[0.0; 20]; 20];
    let mut target = [0.0; 20];
    for (ii, &i) in active.iter().enumerate() {
        target[ii] = (rhs[i] - means[i] * rhs[0]) / scales[i];
        for (jj, &j) in active.iter().enumerate() {
            matrix[ii][jj] = (gram[i][j] - means[i] * gram[0][j] - means[j] * gram[0][i]
                + count * means[i] * means[j])
                / (scales[i] * scales[j]);
        }
        if i > 0 {
            matrix[ii][ii] += 1e-10 * count;
        }
    }
    if !solve_dense_stack(&mut matrix, &mut target, active.len()) {
        return false;
    }
    *rhs = [0.0; 20];
    for (ii, &i) in active.iter().enumerate() {
        rhs[i] = target[ii] / scales[i];
    }
    rhs[0] -= (1..n).map(|i| rhs[i] * means[i]).sum::<f64>();
    true
}

fn solve_dense_stack(matrix: &mut [[f64; 20]; 20], rhs: &mut [f64; 20], n: usize) -> bool {
    for pivot in 0..n {
        let mut best = pivot;
        for row in (pivot + 1)..n {
            if matrix[row][pivot].abs() > matrix[best][pivot].abs() {
                best = row;
            }
        }
        if matrix[best][pivot].abs() < 1e-14 {
            return false;
        }
        matrix.swap(pivot, best);
        rhs.swap(pivot, best);
        let diagonal = matrix[pivot][pivot];
        for value in matrix[pivot].iter_mut().skip(pivot) {
            *value /= diagonal;
        }
        rhs[pivot] /= diagonal;
        for row_index in 0..n {
            if row_index == pivot {
                continue;
            }
            let factor = matrix[row_index][pivot];
            for column in pivot..n {
                let pivot_value = matrix[pivot][column];
                matrix[row_index][column] -= factor * pivot_value;
            }
            rhs[row_index] -= factor * rhs[pivot];
        }
    }
    true
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn trigger_progress(states: &[FutureTriggerPathState]) -> f64 {
    states
        .iter()
        .map(|state| (state.qualifying_days() as f64 / state.rule.required_days as f64).min(1.0))
        .fold(0.0, f64::max)
}

fn reset_game_basis(
    spot: f64,
    strike: f64,
    initial_strike: f64,
    put: f64,
    call: f64,
    degree: usize,
) -> [f64; 20] {
    let n = degree.min(6) + 1;
    let (mut basis, _) = chebyshev_basis_stack(spot / strike.max(1e-12), n);
    let x = ((spot / strike - 1.0) / (spot / strike + 1.0)).clamp(-1.0, 1.0);
    let k = strike / initial_strike - 1.0;
    basis[n] = k;
    basis[n + 1] = k * k;
    basis[n + 2] = x * k;
    basis[n + 3] = put.clamp(0.0, 1.0);
    basis[n + 4] = call.clamp(0.0, 1.0);
    basis
}

/// Conditional cash floor used only for policy decisions (never future default information).
fn expected_game_floor(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    time: f64,
    principal: f64,
    recovery: f64,
    policy: DefaultResolutionPolicy,
) -> f64 {
    let mut floor = 0.0;
    let mut previous = time;
    let mut survival = 1.0;
    let df = market.discount_factor(time).max(1e-12);
    for event in &contract.event_book.events {
        let t = (event.date - contract.valuation_date) as f64 / 365.0;
        if t <= time || !matches!(event.kind, EventKind::Coupon | EventKind::Redemption) {
            continue;
        }
        let next_survival =
            survival * (-market.hazard_rate((previous + t) * 0.5).max(0.0) * (t - previous)).exp();
        if policy != DefaultResolutionPolicy::StockSettlement {
            floor += (survival - next_survival)
                * recovery
                * principal
                * market.discount_factor((previous + t) * 0.5)
                / df;
        }
        floor += next_survival * event.cash_amount * market.discount_factor(t) / df;
        survival = next_survival;
        previous = t;
    }
    floor
}

fn reset_game_action(continuation: f64, obstacles: StepObstacles) -> Option<(f64, StoppingAction)> {
    let mut best = continuation;
    let mut action = None;
    if obstacles.conversion > best {
        best = obstacles.conversion;
        action = Some(StoppingAction::Conversion);
    }
    if let Some(put) = obstacles.put
        && put > best
    {
        best = put;
        action = Some(StoppingAction::HolderPut);
    }
    if let Some(call) = obstacles.call
        && best > call
    {
        if obstacles.conversion >= call {
            best = obstacles.conversion;
            action = Some(StoppingAction::Conversion);
        } else {
            best = call;
            action = Some(StoppingAction::IssuerCall);
        }
    }
    action.map(|action| (best, action))
}

#[allow(clippy::too_many_arguments)]
fn fit_reset_game(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    paths: &[PathState],
    schedules: &[LsmcStepSchedule<'_>],
    cash: &[f64],
    dfs: &[f64],
    conditional_floors: &[f64],
    terminal: &TerminalPayoffContext<'_>,
    recovery: f64,
    equity_loss: f64,
    policy: DefaultResolutionPolicy,
    sigma: f64,
) -> Result<Vec<[f64; 20]>, CbPricingError> {
    let steps = schedules.len() - 1;
    let n = config.basis_degree.min(6) + 6;
    let mut fits = vec![[0.0; 20]; steps + 1];
    let mut values = vec![0.0; paths.len()];
    let mut floors = vec![0.0; paths.len()];
    for (i, path) in paths.iter().enumerate() {
        if path.default_step.is_none() {
            values[i] = terminal_payoff(
                contract,
                path,
                steps,
                terminal,
                config.dilution.as_ref(),
                config.mandatory_terms.as_ref(),
                &schedules[steps],
                sigma,
            )
            .0;
            floors[i] = terminal.terminal_cash;
        } else if path.default_step == Some(steps) {
            values[i] = recovery_value_at(
                path,
                steps,
                recovery,
                equity_loss,
                policy,
                config.dilution.as_ref(),
            );
            floors[i] = recovery_bond_cash_at(path, steps, recovery, policy);
        }
    }
    for step in (1..steps).rev() {
        let discount = dfs[step + 1] / dfs[step].max(1e-12);
        let mut matrix = [[0.0; 20]; 20];
        let mut rhs = [0.0; 20];
        let mut count = 0.0;
        for (i, path) in paths.iter().enumerate() {
            debug_assert!(
                !path.reset_executed[step]
                    || (path.reset_active[step]
                        && path.conversion_prices[step] >= path.ma20_spots[step])
            );
            values[i] *= discount;
            floors[i] *= discount;
            if path.default_step == Some(step) {
                values[i] = recovery_value_at(
                    path,
                    step,
                    recovery,
                    equity_loss,
                    policy,
                    config.dilution.as_ref(),
                );
                floors[i] = recovery_bond_cash_at(path, step, recovery, policy);
            }
            if path.default_step.is_some_and(|d| d <= step) {
                continue;
            }
            let basis = reset_game_basis(
                path.spots[step],
                path.conversion_prices[step],
                contract.state.conversion_price,
                path.put_progress[step],
                path.soft_call_progress[step],
                config.basis_degree,
            );
            let excess = (values[i] - floors[i]).max(0.0);
            count += 1.0;
            for j in 0..n {
                rhs[j] += basis[j] * excess;
                for k in 0..n {
                    matrix[j][k] += basis[j] * basis[k];
                }
            }
        }
        if count > 0.0 {
            let mean = rhs[0] / count;
            if solve_scaled_stack(&matrix, &mut rhs, n) {
                fits[step] = rhs;
            } else {
                fits[step][0] = mean;
            }
        }
        for (i, path) in paths.iter().enumerate() {
            if path.default_step.is_some_and(|d| d <= step) {
                continue;
            }
            let basis = reset_game_basis(
                path.spots[step],
                path.conversion_prices[step],
                contract.state.conversion_price,
                path.put_progress[step],
                path.soft_call_progress[step],
                config.basis_degree,
            );
            let continuation =
                conditional_floors[step] + dot(&fits[step], &basis).max(0.0) + cash[step];
            values[i] += cash[step];
            floors[i] += cash[step];
            if let Some((value, _)) = reset_game_action(
                continuation,
                step_obstacles(
                    contract,
                    config,
                    path,
                    step,
                    path.spots[step],
                    &schedules[step],
                    sigma,
                ),
            ) {
                values[i] = value;
            }
        }
    }
    Ok(fits)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_reset_game_paths(
    contract: &ResolvedConvertibleBond,
    config: &LsmcConfig,
    paths: &[PathState],
    schedules: &[LsmcStepSchedule<'_>],
    cash: &[f64],
    dfs: &[f64],
    conditional_floors: &[f64],
    terminal: &TerminalPayoffContext<'_>,
    fits: &[[f64; 20]],
    recovery: f64,
    equity_loss: f64,
    policy: DefaultResolutionPolicy,
    sigma: f64,
) -> EvaluatedPathSet {
    let steps = schedules.len() - 1;
    let mut values = vec![0.0; paths.len()];
    let mut actions = vec![StoppingAction::Redemption; paths.len()];
    let mut stops = vec![steps; paths.len()];
    for (i, path) in paths.iter().enumerate() {
        for step in 1..=steps {
            let discount = dfs[step] / dfs[0].max(1e-12);
            if path.default_step == Some(step) {
                values[i] += discount
                    * recovery_value_at(
                        path,
                        step,
                        recovery,
                        equity_loss,
                        policy,
                        config.dilution.as_ref(),
                    );
                actions[i] = StoppingAction::Default;
                stops[i] = step;
                break;
            }
            if step == steps {
                let (payoff, action) = terminal_payoff(
                    contract,
                    path,
                    step,
                    terminal,
                    config.dilution.as_ref(),
                    config.mandatory_terms.as_ref(),
                    &schedules[step],
                    sigma,
                );
                values[i] += discount * payoff;
                actions[i] = action;
                break;
            }
            let basis = reset_game_basis(
                path.spots[step],
                path.conversion_prices[step],
                contract.state.conversion_price,
                path.put_progress[step],
                path.soft_call_progress[step],
                config.basis_degree,
            );
            let floor = conditional_floors[step];
            let continuation = floor + dot(&fits[step], &basis).max(0.0) + cash[step];
            if let Some((payoff, action)) = reset_game_action(
                continuation,
                step_obstacles(
                    contract,
                    config,
                    path,
                    step,
                    path.spots[step],
                    &schedules[step],
                    sigma,
                ),
            ) {
                values[i] += discount * payoff;
                actions[i] = action;
                stops[i] = step;
                break;
            }
            values[i] += discount * cash[step];
        }
    }
    (values, actions, stops)
}

use crate::hybrid_amc::HwHazardCbModel;
use crate::pide::{
    ConversionDeliveryPolicy, DeliveryClauseConfig, DeliverySpreads, JumpAfvPideConfig,
    PendingDefaultSettlement, PendingDividendEntitlement, ResolvedConversionDelivery,
};
use ql_ad::{Dual, Real};
use ql_time::Date;
#[derive(Clone, Copy)]
pub enum DeliveryAmcModel<'a> {
    Gbm,
    HullWhiteHazard(&'a HwHazardCbModel),
}

#[derive(Clone, Copy)]
pub enum DeliveryAmcClaim<'a> {
    LiveConvertible,
    FrozenDelivery(&'a ResolvedConversionDelivery),
}

#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum DeliveryPendingEstimator {
    // GBM only; reuse private share/cash/recovery basis rollback and jets.
    PideBridge(JumpAfvPideConfig),
    ConditionalRegression {
        training_paths: usize,
        seed: u64,
        basis_degree: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryAmcRiskParameter {
    Spot,
    FlatVolatility,
    ParallelRate,
    ParallelHazard,
    MarketRecovery,
    PendingRecovery,
    Carry,
    PendingBorrow,
    LiquidityOas,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryAmcDerivativeMode {
    FrozenPolicyWeak,
    DifferentiatedRegression,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeliveryAmcDerivativeStatus {
    Smooth,
    WeakDefault,
    ExerciseBoundary,
    DividendKink,
    RegressionRankChange,
    Unsupported,
}

#[derive(Clone, Debug)]
pub struct CbDeliveryAmcConfig {
    pub lsmc: LsmcConfig, // training path/basis/seed configuration
    pub evaluation_paths: usize,
    pub evaluation_seed: u64, // distinct out-of-sample stream
    pub pending_estimator: DeliveryPendingEstimator,
    pub max_pending_cohorts: usize,
    pub max_working_cells: usize,
    pub max_transport_work: usize,
}

pub struct DeliveryAmcTangentRequest<'a> {
    pub parameters: &'a [DeliveryAmcRiskParameter],
    pub mode: DeliveryAmcDerivativeMode,
    pub validate_with_crn_bumps: bool,
}

#[derive(Clone, Debug)]
pub struct DeliveryAmcSensitivity {
    pub parameter: DeliveryAmcRiskParameter,
    // Raw cash/parameter-unit derivatives. No implicit 1bp scaling.
    pub value: Option<f64>,
    pub standard_error: Option<f64>,
    pub cash_component_value: Option<f64>,
    pub crn_validation_value: Option<f64>,
    pub status: DeliveryAmcDerivativeStatus,
}

#[derive(Clone, Debug)]
pub struct CbDeliveryAmcReport {
    pub dirty_value: f64,
    pub cash_component: f64,
    pub standard_error: f64,
    pub sensitivities: Vec<DeliveryAmcSensitivity>,
    pub derivative_mode: DeliveryAmcDerivativeMode,
    pub training_paths: usize,
    pub evaluation_paths: usize,
    pub pending_cohorts: usize,
    pub regression_ranks: Vec<usize>,
    pub pending_bridge_rollbacks: usize,
    pub validation_rollbacks: usize,
    pub last_delivery_date: Date,
}

impl Default for CbDeliveryAmcConfig {
    fn default() -> Self {
        Self {
            lsmc: LsmcConfig {
                num_paths: 1024,
                ..Default::default()
            },
            evaluation_paths: 1024,
            evaluation_seed: 0xE1A1_0001,
            pending_estimator: DeliveryPendingEstimator::PideBridge(JumpAfvPideConfig::default()),
            max_pending_cohorts: 1024,
            max_working_cells: 50_000_000,
            max_transport_work: 200_000_000,
        }
    }
}
type DeliveryJet = Dual<9>;
fn dc(x: f64) -> DeliveryJet {
    DeliveryJet::from_value(x)
}
impl DeliveryAmcRiskParameter {
    fn lane(self) -> usize {
        match self {
            Self::Spot => 0,
            Self::FlatVolatility => 1,
            Self::ParallelRate => 2,
            Self::ParallelHazard => 3,
            Self::MarketRecovery => 4,
            Self::PendingRecovery => 5,
            Self::Carry => 6,
            Self::PendingBorrow => 7,
            Self::LiquidityOas => 8,
        }
    }
}
fn ds(x: f64, p: DeliveryAmcRiskParameter) -> DeliveryJet {
    let mut x = dc(x);
    x.d[p.lane()] = 1.0;
    x
}
fn delivery_annuity(x: DeliveryJet) -> DeliveryJet {
    if x.val.abs() < 1e-5 {
        dc(1.0) - x * 0.5 + x * x / 6.0 - x * x * x / 24.0 + x * x * x * x / 120.0
    } else {
        (dc(1.0) - (-x).exp()) / x
    }
}
#[derive(Clone)]
struct DeliveryAmcPoint {
    spot: DeliveryJet,
    z: f64,
    y: f64,
    growth: DeliveryJet,
    rate: DeliveryJet,
    hazard: DeliveryJet,
    legal: usize,
}
#[derive(Clone)]
struct DeliveryAmcInterval {
    dt: f64,
    rate: f64,
    carry: f64,
    factor: [[f64; 4]; 4],
    scale: DeliveryJet,
}
struct DeliveryAmcGrid {
    times: Vec<f64>,
    dates: Vec<Option<Date>>,
    maps: Vec<Vec<CorporateAction>>,
    elections: std::collections::BTreeMap<usize, usize>,
    last: Date,
    maturity: usize,
}
fn amc_error(message: &str) -> CbPricingError {
    CbPricingError::InvalidRequest(message.into())
}
fn amc_budget(parts: &[usize], max: usize) -> Result<(), CbPricingError> {
    if parts
        .iter()
        .try_fold(1usize, |v, n| v.checked_mul(*n))
        .is_none_or(|v| v > max)
    {
        return Err(CbPricingError::ResourceLimit(
            "delivery AMC paths/dates/cohorts/basis/tangent budget".into(),
        ));
    }
    Ok(())
}
fn amc_grid(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    claim: DeliveryAmcClaim<'_>,
    clauses: &DeliveryClauseConfig,
    cfg: &CbDeliveryAmcConfig,
) -> Result<DeliveryAmcGrid, CbPricingError> {
    let frozen = match claim {
        DeliveryAmcClaim::LiveConvertible => None,
        DeliveryAmcClaim::FrozenDelivery(d) => Some(d),
    };
    let maturity = c.calendar.adjust(
        c.spec.spec.maturity_date,
        ql_time::BusinessDayConvention::Following,
    )?;
    let mut deadlines = vec![];
    if frozen.is_none() {
        for e in &c.event_book.events {
            let days = match e.kind {
                EventKind::IssuerCall { notice_days, .. } => notice_days,
                EventKind::HolderPut { .. } => put_notice_days_on(c, e.date),
                _ => continue,
            };
            deadlines.push(crate::pide::notice_deadline(c, e, days, clauses)?);
        }
    }
    let live_end = deadlines
        .iter()
        .copied()
        .max()
        .unwrap_or(maturity)
        .max(maturity);
    let mut pairs = vec![];
    let mut last = frozen
        .map_or(maturity, |d| d.settlement_date)
        .max(m.valuation_date);
    if let Some(d) = frozen {
        if d.settlement_date > m.valuation_date {
            pairs.push((m.valuation_date, d.settlement_date));
        }
    } else {
        let lag = crate::pide::effective_conversion_lag(c)?;
        let days = live_end - m.valuation_date;
        if !(0..=20_000).contains(&days) {
            return Err(amc_error("invalid delivery AMC live horizon"));
        }
        for day in 0..=days {
            let e = m.valuation_date.add_days(day);
            let exercise = c.conversion_is_available(e)
                || deadlines.contains(&e)
                || c.events_on(e)
                    .iter()
                    .any(|x| matches!(x.kind, EventKind::MandatoryConversion));
            if exercise
                && (c.calendar.is_business_day(e)?
                    || e == maturity
                    || e == m.valuation_date
                    || deadlines.contains(&e))
            {
                let d = if lag == 0 {
                    e
                } else {
                    c.calendar.advance_business_days(
                        c.calendar
                            .adjust(e, ql_time::BusinessDayConvention::Following)?,
                        lag,
                    )?
                };
                pairs.push((e, d));
                last = last.max(d);
            }
        }
    }
    if pairs.len() > cfg.max_pending_cohorts {
        return Err(CbPricingError::ResourceLimit(
            "delivery AMC pending cohort count".into(),
        ));
    }
    last = last.max(if frozen.is_none() {
        live_end
    } else {
        m.valuation_date
    });
    let horizon = (last - m.valuation_date) as f64 / 365.0;
    let subdivisions = (horizon * cfg.lsmc.steps_per_year as f64).ceil().max(1.0) as usize;
    if subdivisions > 20_000 || last - m.valuation_date > 20_000 {
        return Err(CbPricingError::ResourceLimit("delivery AMC horizon".into()));
    }
    let mut times = vec![0.0, horizon];
    for day in 1..=last - m.valuation_date {
        times.push(day as f64 / 365.0);
    }
    for k in 1..subdivisions {
        times.push(horizon * k as f64 / subdivisions as f64);
    }
    times.extend(m.curve_knot_times(horizon));
    times.sort_by(f64::total_cmp);
    times.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    times.retain(|t| *t >= 0.0 && *t <= horizon);
    let dates: Vec<_> = times
        .iter()
        .map(|t| {
            let date = m.valuation_date.add_days((t * 365.0).round() as i32);
            (((date - m.valuation_date) as f64 / 365.0 - t).abs() < 1e-12).then_some(date)
        })
        .collect();
    let index = |date| {
        dates
            .iter()
            .position(|d| *d == Some(date))
            .ok_or_else(|| amc_error("missing delivery AMC date"))
    };
    let mut elections = std::collections::BTreeMap::new();
    for (e, d) in pairs {
        elections.insert(index(e)?, index(d)?);
    }
    let maps = crate::pide::delivery_passive_maps(c, m, m.valuation_date, last)?;
    let maps = dates
        .iter()
        .map(|d| d.and_then(|d| maps.get(&d)).cloned().unwrap_or_default())
        .collect();
    let end = if frozen.is_some() {
        0
    } else {
        index(maturity)?
    };
    Ok(DeliveryAmcGrid {
        times,
        dates,
        maps,
        elections,
        last,
        maturity: end,
    })
}

// Counter address high bits reserve disjoint calibration, policy-training,
// pending-training and evaluation streams even when user seeds are identical.
fn amc_normals(seed: u64, role: u64, path: usize, step: usize) -> [f64; 4] {
    let mut z = PhiloxRng::new(seed).normal4((role << 56) | (path / 2) as u64, step as u32);
    if path % 2 == 1 {
        for x in &mut z {
            *x = -*x;
        }
    }
    z
}
fn amc_intervals(
    m: &ConvertibleMarketSnapshot,
    model: DeliveryAmcModel<'_>,
    grid: &DeliveryAmcGrid,
    cfg: &CbDeliveryAmcConfig,
) -> Result<Vec<DeliveryAmcInterval>, CbPricingError> {
    use crate::hybrid_amc::{
        factor_psd_covariance, hw_discount_shift, hw_gaussian_step, integrate_borrow,
        integrate_hazard,
    };
    let count = cfg.lsmc.num_paths.clamp(256, 4096);
    let mut ys = vec![0.0; count];
    let mut weights = vec![dc(1.0); count];
    let mut intervals = vec![];
    for (k, t) in grid.times.windows(2).enumerate() {
        let dt = t[1] - t[0];
        let hazard = integrate_hazard(m, t[0], t[1]);
        let mut interval = DeliveryAmcInterval {
            dt,
            rate: -(m.discount_factor(t[1]) / m.discount_factor(t[0])).ln(),
            carry: integrate_borrow(m, t[0], t[1])?,
            factor: [[0.0; 4]; 4],
            scale: ds(hazard / dt, DeliveryAmcRiskParameter::ParallelHazard),
        };
        if let DeliveryAmcModel::HullWhiteHazard(model) = model {
            interval.rate = hw_discount_shift(model, m, t[0], t[1])?;
            interval.factor = factor_psd_covariance(
                hw_gaussian_step(
                    model.rate_mean_reversion,
                    model.rate_volatility,
                    model.hazard_mean_reversion,
                    model.hazard_log_volatility,
                    model.equity_rate_correlation,
                    model.equity_hazard_correlation,
                    model.rate_hazard_correlation,
                    dt,
                    0.0,
                    0.0,
                )?
                .covariance,
            )?;
            let mut mass = vec![0.0; count];
            for i in 0..count {
                let z = amc_normals(cfg.lsmc.seed, 1, i, k);
                let next = (-model.hazard_mean_reversion * dt).exp() * ys[i]
                    + (0..4).map(|j| interval.factor[2][j] * z[j]).sum::<f64>();
                mass[i] = 0.5 * dt * (ys[i].exp() + next.exp());
                ys[i] = next;
            }
            let target = (-integrate_hazard(m, 0.0, t[1])).exp();
            if target < 1e-100 {
                return Err(amc_error("hybrid delivery survival underflow"));
            }
            let f = |s: f64| {
                weights
                    .iter()
                    .zip(&mass)
                    .map(|(w, a)| w.val * (-s * a).exp())
                    .sum::<f64>()
                    / count as f64
            };
            let mut lo = 0.0;
            let mut hi = (hazard / dt).max(1.0);
            while f(hi) > target {
                hi *= 2.0;
                if !hi.is_finite() {
                    return Err(CbPricingError::NonFiniteResult);
                }
            }
            for _ in 0..90 {
                let mid = (lo + hi) * 0.5;
                if f(mid) > target {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let scale = if hazard == 0.0 { 0.0 } else { (lo + hi) * 0.5 };
            let denominator = weights
                .iter()
                .zip(&mass)
                .map(|(w, a)| -w.val * a * (-scale * a).exp())
                .sum::<f64>()
                / count as f64;
            let previous = weights
                .iter()
                .zip(&mass)
                .map(|(w, a)| w.d[3] * (-scale * a).exp())
                .sum::<f64>()
                / count as f64;
            interval.scale = dc(scale);
            interval.scale.d[3] = (-t[1] * target - previous) / denominator;
            for (w, a) in weights.iter_mut().zip(&mass) {
                *w *= (-interval.scale * *a).exp();
            }
        }
        intervals.push(interval);
    }
    Ok(intervals)
}
#[allow(clippy::too_many_arguments)]
fn amc_paths(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: DeliveryAmcModel<'_>,
    grid: &DeliveryAmcGrid,
    intervals: &[DeliveryAmcInterval],
    layers: &crate::lattice::LatticeResetLayers,
    count: usize,
    seed: u64,
    role: u64,
    live: bool,
) -> Result<Vec<Vec<DeliveryAmcPoint>>, CbPricingError> {
    let sigma = ds(
        m.equity_surface
            .as_ref()
            .ok_or_else(|| amc_error("missing AMC volatility"))?
            .flat_volatility,
        DeliveryAmcRiskParameter::FlatVolatility,
    );
    let mut paths = Vec::with_capacity(count);
    for i in 0..count {
        let mut path = Vec::with_capacity(grid.times.len());
        let mut spot = ds(m.spot, DeliveryAmcRiskParameter::Spot);
        let (mut z, mut y) = (0.0, 0.0);
        let mut history = layers.legal.initial;
        let mut mask = 0;
        for k in 0..grid.times.len() {
            let (mut growth, mut rate, mut hazard) = (dc(1.0), dc(0.0), dc(0.0));
            if k > 0 {
                let q = &intervals[k - 1];
                let normals = amc_normals(seed, role, i, k - 1);
                rate = ds(q.rate / q.dt, DeliveryAmcRiskParameter::ParallelRate) * q.dt;
                let brownian = if let DeliveryAmcModel::HullWhiteHazard(model) = model {
                    let shock: Vec<f64> = (0..4)
                        .map(|r| (0..4).map(|j| q.factor[r][j] * normals[j]).sum())
                        .collect();
                    rate += dc(
                        crate::hybrid_amc::hw_b_kernel(model.rate_mean_reversion, q.dt) * z
                            + shock[1],
                    );
                    z = (-model.rate_mean_reversion * q.dt).exp() * z + shock[0];
                    let next = (-model.hazard_mean_reversion * q.dt).exp() * y + shock[2];
                    hazard = q.scale * (0.5 * q.dt * (y.exp() + next.exp()));
                    y = next;
                    shock[3]
                } else {
                    hazard = q.scale * q.dt;
                    normals[0] * q.dt.sqrt()
                };
                let carry = ds(q.carry / q.dt, DeliveryAmcRiskParameter::Carry) * q.dt;
                let mut compensation = hazard;
                compensation.val = crate::hybrid_amc::default_jump_compensator(hazard.val, 1.0);
                growth = (rate - carry + compensation - sigma * sigma * (0.5 * q.dt)
                    + sigma * brownian)
                    .exp();
                spot *= growth;
                for action in &grid.maps[k] {
                    spot = corporate_action_spot(spot, action);
                }
            }
            if live
                && k <= grid.maturity
                && let Some(date) = grid.dates[k]
            {
                let strike = layers.terms(mask, date, true).0;
                if c.calendar.is_business_day(date)? {
                    history = layers
                        .legal
                        .observe(history, date, spot.val, strike, k == 0);
                }
                for e in c.events_on(date) {
                    if let Some(bit) = layers.resets.iter().position(|id| *id == e.source_id)
                        && layers.active(
                            c,
                            history,
                            e,
                            spot.val,
                            strike,
                            crate::state::FutureTriggerMode::ExactDiscreteState,
                        )?
                    {
                        mask |= 1 << bit;
                    }
                }
            }
            if !spot.val.is_finite() || !hazard.val.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            path.push(DeliveryAmcPoint {
                spot,
                z,
                y,
                growth,
                rate,
                hazard,
                legal: mask * layers.legal.count + history,
            });
        }
        paths.push(path);
    }
    Ok(paths)
}
fn amc_features(
    point: &DeliveryAmcPoint,
    root: f64,
    degree: usize,
    hybrid: bool,
) -> Vec<DeliveryJet> {
    let x = point.spot / ds(root, DeliveryAmcRiskParameter::Spot);
    let mut b = vec![dc(1.0)];
    for _ in 0..degree {
        b.push(*b.last().unwrap() * x);
    }
    if hybrid {
        let z = dc(point.z / 0.02);
        let y = dc(point.y / 0.2);
        b.extend([z, y, z * z, y * y, z * y, x * z, x * y]);
    }
    b
}
#[derive(Clone)]
struct AmcRegression {
    coefficients: Vec<DeliveryJet>,
    rank: usize,
    rank_change: [bool; 9],
}
impl AmcRegression {
    fn fit(
        b: &[Vec<DeliveryJet>],
        y: &[DeliveryJet],
        differentiate: bool,
    ) -> Result<Self, CbPricingError> {
        if b.iter()
            .flatten()
            .chain(y)
            .any(|v| !v.val.is_finite() || v.d.iter().any(|d| !d.is_finite()))
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        let rows: Vec<Vec<_>> = b
            .iter()
            .map(|b| b.iter().map(|x| x.val).collect())
            .collect();
        let rhs: Vec<_> = y.iter().map(|x| x.val).collect();
        let svd = crate::calibration::DataSvd::new(&rows);
        let mut coefficients: Vec<_> = svd.solve(&rhs, 1e-10).into_iter().map(dc).collect();
        let mut rank_change = [false; 9];
        if differentiate {
            for lane in 0..9 {
                let drows: Vec<Vec<_>> = b
                    .iter()
                    .map(|b| b.iter().map(|x| x.d[lane]).collect())
                    .collect();
                rank_change[lane] = svd.rank_changes(&drows, 1e-10);
                let dy: Vec<_> = y.iter().map(|x| x.d[lane]).collect();
                for (c, d) in coefficients
                    .iter_mut()
                    .zip(svd.differentiate(&rows, &rhs, &drows, &dy, 1e-10))
                {
                    c.d[lane] = d;
                }
            }
        }
        if coefficients
            .iter()
            .any(|v| !v.val.is_finite() || v.d.iter().any(|d| !d.is_finite()))
        {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(Self {
            coefficients,
            rank: svd.rank(1e-10),
            rank_change,
        })
    }
    fn value(&self, b: &[DeliveryJet]) -> DeliveryJet {
        self.coefficients
            .iter()
            .zip(b)
            .fold(dc(0.0), |v, (c, b)| v + *c * *b)
    }
}
struct AmcPendingFit {
    fits: [AmcRegression; 4],
    degree: usize,
}
#[allow(clippy::large_enum_variant)]
enum AmcPending {
    Bridge {
        basis: crate::pide::PendingBasisBridge,
        lanes: Vec<usize>,
    },
    Regression(AmcPendingFit),
}
impl AmcPending {
    fn value(
        &self,
        p: &DeliveryAmcPoint,
        root: f64,
        hybrid: bool,
    ) -> Result<[DeliveryJet; 4], CbPricingError> {
        let value = match self {
            Self::Bridge { basis, lanes } => {
                let (v, d, s) = basis.evaluate(p.spot.val)?;
                std::array::from_fn(|i| {
                    let mut out = dc(v[i]);
                    for j in 0..9 {
                        out.d[j] = s[i] * p.spot.d[j];
                    }
                    for (k, &j) in lanes.iter().enumerate() {
                        out.d[j] += d[i][k];
                    }
                    out
                })
            }
            Self::Regression(f) => {
                let b = amc_features(p, root, f.degree, hybrid);
                std::array::from_fn(|i| f.fits[i].value(&b))
            }
        };
        if value.iter().any(|v| !v.all_lanes_finite() || v.val < 0.0) || value[1].val > value[0].val
        {
            return Err(amc_error(
                "pending regression left the nonnegative cash/equity domain",
            ));
        }
        Ok(value)
    }
}
fn amc_pending_sample(
    c: &ResolvedConvertibleBond,
    grid: &DeliveryAmcGrid,
    path: &[DeliveryAmcPoint],
    e: usize,
    end: usize,
    policy: &ConversionDeliveryPolicy,
    spreads: DeliverySpreads,
) -> Result<[DeliveryJet; 4], CbPricingError> {
    let mut spot = path[e].spot;
    let mut shares = 1.0;
    let mut discount = dc(1.0);
    let mut share_discount = dc(1.0);
    let mut dividends = dc(0.0);
    let mut recovery = dc(0.0);
    let z = ds(
        spreads.liquidity_oas,
        DeliveryAmcRiskParameter::LiquidityOas,
    );
    let borrow = ds(
        spreads.pending_borrow_shift,
        DeliveryAmcRiskParameter::PendingBorrow,
    );
    let rp = match policy.default_settlement {
        PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) => {
            ds(r, DeliveryAmcRiskParameter::PendingRecovery)
        }
        _ => dc(0.0),
    };
    let default = crate::pide::pending_default_date(c)?;
    for k in e + 1..=end {
        let dt = grid.times[k] - grid.times[k - 1];
        let point = &path[k];
        let kill = point.rate + point.hazard + z * dt;
        recovery += discount * rp * point.hazard * delivery_annuity(kill);
        discount *= (-kill).exp();
        share_discount *= (-(point.rate
            + point.hazard
            + if spreads.include_pending_share_oas {
                z * dt
            } else {
                dc(0.0)
            }))
        .exp();
        spot *= point.growth * (-borrow * dt).exp();
        if grid.dates[k].is_some_and(|d| Some(d) == default) {
            return Ok([dividends, dividends, dc(0.0), recovery + discount * rp]);
        }
        for action in &grid.maps[k] {
            if policy.dividend_entitlement == PendingDividendEntitlement::FromElection {
                let cash = match action {
                    CorporateAction::Dividend {
                        amount_per_share, ..
                    } => *amount_per_share,
                    CorporateAction::EquityDistribution {
                        cash_dividend_per_share,
                        ..
                    } => *cash_dividend_per_share,
                    _ => 0.0,
                };
                dividends += discount * (shares * cash);
            }
            spot = corporate_action_spot(spot, action);
            shares *= crate::pide::pending_action_factor(action, policy)?;
        }
    }
    Ok([
        share_discount * spot * shares + dividends,
        dividends,
        discount,
        recovery,
    ])
}

#[derive(Clone)]
struct AmcNotice {
    source: String,
    start: usize,
    end: usize,
    price: f64,
    put: bool,
}
#[derive(Clone)]
struct AmcContextFit {
    continuations: Vec<std::collections::BTreeMap<usize, AmcRegression>>,
    marks: std::collections::BTreeMap<usize, (AmcRegression, AmcRegression)>,
}
#[derive(Clone)]
struct AmcPolicy {
    contexts: Vec<AmcContextFit>,
}
struct AmcContextValue {
    total: Vec<DeliveryJet>,
    cash: Vec<DeliveryJet>,
}
struct AmcEvaluation {
    values: AmcContextValue,
    policy: AmcPolicy,
    actions: Vec<Vec<Vec<usize>>>,
    boundary: [bool; 9],
    ranks: Vec<usize>,
    rank_change: [bool; 9],
}
struct AmcProblem<'a> {
    c: &'a ResolvedConvertibleBond,
    m: &'a ConvertibleMarketSnapshot,
    grid: &'a DeliveryAmcGrid,
    layers: &'a crate::lattice::LatticeResetLayers,
    pending: &'a std::collections::BTreeMap<usize, AmcPending>,
    delivery: &'a ConversionDeliveryPolicy,
    clauses: &'a DeliveryClauseConfig,
    spreads: DeliverySpreads,
    config: &'a CbDeliveryAmcConfig,
    hybrid: bool,
    notices: &'a [AmcNotice],
    mode: DeliveryAmcDerivativeMode,
}
fn amc_group_fit(
    paths: &[Vec<DeliveryAmcPoint>],
    k: usize,
    y: &[DeliveryJet],
    root: f64,
    degree: usize,
    hybrid: bool,
    differentiate: bool,
) -> Result<std::collections::BTreeMap<usize, AmcRegression>, CbPricingError> {
    let mut groups: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, p) in paths.iter().enumerate() {
        groups.entry(p[k].legal).or_default().push(i);
    }
    groups
        .into_iter()
        .map(|(state, indices)| {
            let b: Vec<_> = indices
                .iter()
                .map(|&i| amc_features(&paths[i][k], root, degree, hybrid))
                .collect();
            let y: Vec<_> = indices.iter().map(|&i| y[i]).collect();
            Ok((state, AmcRegression::fit(&b, &y, differentiate)?))
        })
        .collect()
}
fn amc_predicted(
    fits: &std::collections::BTreeMap<usize, AmcRegression>,
    p: &DeliveryAmcPoint,
    problem: &AmcProblem<'_>,
) -> Result<DeliveryJet, CbPricingError> {
    let fit = fits
        .get(&p.legal)
        .ok_or_else(|| amc_error("unobserved legal state in delivery continuation training"))?;
    Ok(fit.value(&amc_features(
        p,
        problem.m.spot,
        problem.config.lsmc.basis_degree,
        problem.hybrid,
    )))
}
fn amc_terms(
    problem: &AmcProblem<'_>,
    p: &DeliveryAmcPoint,
    date: Date,
    notice: Option<&AmcNotice>,
    close: bool,
) -> (f64, f64) {
    let mask = p.legal / problem.layers.legal.count;
    if let Some(n) = notice.filter(|_| !problem.clauses.resets_during_notice) {
        problem
            .layers
            .notice_terms(mask, date, problem.grid.dates[n.start].unwrap(), close)
    } else {
        problem.layers.terms(mask, date, close)
    }
}
fn amc_election(
    problem: &AmcProblem<'_>,
    p: &DeliveryAmcPoint,
    k: usize,
    notice: Option<&AmcNotice>,
) -> Result<(DeliveryJet, DeliveryJet), CbPricingError> {
    let date =
        problem.grid.dates[k].ok_or_else(|| amc_error("election requires a resolved date"))?;
    let terms = amc_terms(problem, p, date, notice, false);
    let claim = crate::pide::resolve_delivery_election(
        problem.c,
        date,
        1.0,
        p.spot.val,
        problem.delivery,
        true,
        Some(terms),
    )?;
    let b = problem
        .pending
        .get(&k)
        .ok_or_else(|| amc_error("missing conditional pending cohort"))?
        .value(p, problem.m.spot, problem.hybrid)?;
    let election = p.spot * claim.shares + claim.fixed_cash;
    let cash = b[2] * claim.fixed_cash + b[3] * election;
    Ok((b[0] * claim.shares + cash, b[1] * claim.shares + cash))
}
fn amc_backward(
    problem: &AmcProblem<'_>,
    paths: &[Vec<DeliveryAmcPoint>],
    policy: Option<&AmcPolicy>,
    frozen: Option<&[Vec<Vec<usize>>]>,
) -> Result<AmcEvaluation, CbPricingError> {
    let count = paths.len();
    let nt = problem.grid.times.len();
    let training = policy.is_none();
    let nc = problem.notices.len() + 1;
    let mut output = Vec::<AmcContextValue>::new();
    let mut fits = Vec::new();
    let mut actions = vec![vec![vec![0; count]; nt]; nc];
    let mut boundary = [false; 9];
    let mut ranks = vec![];
    let mut rank_change = [false; 9];
    let default = crate::pide::pending_default_date(problem.c)?;
    let mut recovery = ds(
        problem
            .m
            .credit_recovery
            .unwrap_or(problem.c.spec.spec.default_terms.recovery_rate),
        DeliveryAmcRiskParameter::MarketRecovery,
    );
    if problem.c.spec.spec.credit_support.secured
        || problem.c.spec.spec.credit_support.guarantor.is_some()
    {
        recovery = dc(0.25) + recovery * 0.75;
    }
    recovery = recovery * crate::resolve::default_cash_recovery_fraction(problem.c);
    let z = ds(
        problem.spreads.liquidity_oas,
        DeliveryAmcRiskParameter::LiquidityOas,
    );
    for context in 0..nc {
        let notice = problem.notices.get(context);
        let start = notice.map_or(0, |n| n.start);
        let end = notice.map_or(problem.grid.maturity, |n| n.end);
        let adjusted = if let Some(n) = notice.filter(|_| !problem.clauses.resets_during_notice) {
            let mut adjusted = paths.to_vec();
            let start_date = problem.grid.dates[n.start].unwrap();
            for p in &mut adjusted {
                let mask = p[n.start].legal / problem.layers.legal.count;
                let mut history = p[n.start].legal % problem.layers.legal.count;
                for k in n.start + 1..=n.end {
                    if let Some(date) = problem.grid.dates[k] {
                        let strike = problem.layers.notice_terms(mask, date, start_date, true).0;
                        if problem.c.calendar.is_business_day(date)? {
                            history = problem.layers.legal.observe(
                                history,
                                date,
                                p[k].spot.val,
                                strike,
                                false,
                            );
                        }
                    }
                    p[k].legal = mask * problem.layers.legal.count + history;
                }
            }
            Some(adjusted)
        } else {
            None
        };
        let paths = adjusted.as_deref().unwrap_or(paths);
        let mut total = vec![dc(0.0); count];
        let mut cash = total.clone();
        let mut continuations = vec![std::collections::BTreeMap::new(); nt];
        for k in (start..=end).rev() {
            let date = problem.grid.dates[k];
            let events = date.map_or(&[][..], |d| problem.c.events_on(d));
            let common = if notice.is_some_and(|n| n.put || k == start) {
                0.0
            } else {
                crate::resolve::common_due_cash(problem.c, events)
            };
            let terminal = k == end;
            let maturity_cash = events
                .iter()
                .filter(|e| {
                    matches!(e.kind, EventKind::Redemption)
                        && !crate::resolve::is_common_due_cash(problem.c, e)
                })
                .map(|e| e.cash_amount)
                .sum::<f64>();
            for i in 0..count {
                if terminal {
                    let pay = notice.map_or(maturity_cash, |n| n.price);
                    total[i] = dc(pay);
                    cash[i] = dc(pay);
                } else {
                    let p = &paths[i][k + 1];
                    let dt = problem.grid.times[k + 1] - problem.grid.times[k];
                    let kill = p.rate + p.hazard + z * dt;
                    let principal = notice.filter(|n| n.put).map_or_else(
                        || {
                            problem
                                .c
                                .outstanding_principal_after_events_at(problem.grid.times[k])
                        },
                        |n| n.price,
                    );
                    let rec = recovery * principal * p.hazard * delivery_annuity(kill);
                    total[i] = (-kill).exp() * total[i] + rec;
                    cash[i] = (-kill).exp() * cash[i] + rec;
                }
            }
            let reg = if training {
                amc_group_fit(
                    paths,
                    k,
                    &total,
                    problem.m.spot,
                    problem.config.lsmc.basis_degree,
                    problem.hybrid,
                    problem.mode == DeliveryAmcDerivativeMode::DifferentiatedRegression,
                )?
            } else {
                policy.unwrap().contexts[context].continuations[k].clone()
            };
            ranks.extend(reg.values().map(|f| f.rank));
            for f in reg.values() {
                for j in 0..9 {
                    rank_change[j] |= f.rank_change[j];
                }
            }
            continuations[k] = reg;
            for i in 0..count {
                let p = &paths[i][k];
                let mut estimate = amc_predicted(&continuations[k], p, problem)?;
                let mut actual = total[i];
                let mut actual_cash = cash[i];
                let mut selected = 0usize;
                let put_claim = notice.is_some_and(|n| n.put);
                let mut winner = None;
                for priority in &problem.c.event_book.conflict_policy.priority {
                    for e in events {
                        if exercise_priority(&e.kind) != Some(*priority) {
                            continue;
                        }
                        if matches!(e.kind, EventKind::IssuerCall { .. }) && notice.is_some() {
                            continue;
                        }
                        if matches!(e.kind, EventKind::HolderPut { .. })
                            && (put_claim
                                || notice.is_some() && !problem.clauses.puts_during_notice)
                        {
                            continue;
                        }
                        if problem.layers.active(
                            problem.c,
                            p.legal % problem.layers.legal.count,
                            e,
                            p.spot.val,
                            amc_terms(problem, p, date.unwrap(), notice, false).0,
                            crate::state::FutureTriggerMode::ExactDiscreteState,
                        )? {
                            winner = Some(*priority);
                            break;
                        }
                    }
                    if winner.is_some() {
                        break;
                    }
                }
                let mandatory =
                    winner == Some(ExerciseConflictPriority::MandatoryConversion) && !put_claim;
                let immediate_call = events.iter().any(|e| {
                    matches!(e.kind, EventKind::IssuerCall { .. })
                        && !problem
                            .notices
                            .iter()
                            .any(|n| n.source == e.source_id && n.end > k)
                        && exercise_priority(&e.kind) == winner
                });
                let forced = mandatory
                    || problem.clauses.conversion_at_call_deadline
                        && (immediate_call || terminal && notice.is_some_and(|n| !n.put));
                let voluntary = date.is_some_and(|d| problem.c.conversion_is_available(d))
                    && notice.is_none_or(|_| problem.clauses.conversion_during_notice);
                let election = if !put_claim
                    && (forced || voluntary)
                    && problem.pending.contains_key(&k)
                    && default.is_none_or(|d| date.is_some_and(|e| e < d))
                {
                    Some(amc_election(problem, p, k, notice)?)
                } else {
                    None
                };
                let mut candidates = std::collections::BTreeMap::new();
                candidates.insert(0, (actual, actual_cash));
                if let Some(e) = events.iter().find(|e| matches!(e.kind, EventKind::Default)) {
                    let pay = dc(crate::resolve::default_settlement(
                        problem.c,
                        e.date,
                        e.cash_amount,
                    ));
                    actual = pay;
                    actual_cash = pay;
                    selected = 2;
                    candidates.insert(2, (pay, pay));
                } else if date.is_some_and(|d| default == Some(d)) {
                    let pay = recovery
                        * problem
                            .c
                            .outstanding_principal_after_events_at(problem.grid.times[k]);
                    actual = pay;
                    actual_cash = pay;
                    selected = 2;
                    candidates.insert(2, (pay, pay));
                } else if mandatory {
                    let (v, b) =
                        election.ok_or_else(|| amc_error("mandatory delivery unavailable"))?;
                    actual = v;
                    actual_cash = b;
                    selected = 1;
                    candidates.insert(1, (v, b));
                } else {
                    for e in events {
                        if exercise_priority(&e.kind) != winner {
                            continue;
                        }
                        let (price, is_put) = match e.kind {
                            EventKind::IssuerCall { price, .. } => (price, false),
                            EventKind::HolderPut { price, .. } => (price, true),
                            _ => continue,
                        };
                        if put_claim || (!is_put && notice.is_some()) {
                            continue;
                        }
                        let pending = problem
                            .notices
                            .iter()
                            .position(|n| n.source == e.source_id && n.end > k);
                        let (mut mark, mut v, mut b, mut code) = if let Some(n) = pending {
                            let f = if training {
                                &fits[n]
                            } else {
                                &policy.unwrap().contexts[n]
                            };
                            let (f, cash_fit) = f
                                .marks
                                .get(&p.legal)
                                .ok_or_else(|| amc_error("unobserved notice state"))?;
                            let features = amc_features(
                                p,
                                problem.m.spot,
                                problem.config.lsmc.basis_degree,
                                problem.hybrid,
                            );
                            let dirty_mark = f.value(&features);
                            let cash_mark = cash_fit.value(&features);
                            if !dirty_mark.all_lanes_finite()
                                || !cash_mark.all_lanes_finite()
                                || cash_mark.val < 0.0
                                || cash_mark.val > dirty_mark.val
                            {
                                return Err(amc_error(
                                    "notice regression left the nonnegative cash/equity domain",
                                ));
                            }
                            (dirty_mark, output[n].total[i], output[n].cash[i], 3 + n)
                        } else {
                            (dc(price), dc(price), dc(price), 2)
                        };
                        if !is_put
                            && pending.is_none()
                            && let Some((conversion, cb)) = election
                            && conversion.val >= mark.val
                        {
                            mark = conversion;
                            v = conversion;
                            b = cb;
                            code = 1;
                        }
                        candidates.insert(code, (v, b));
                        if (mark.val - estimate.val).abs() < 1e-10 && mark.d != estimate.d {
                            for (lane, flag) in boundary.iter_mut().enumerate() {
                                *flag |= mark.d[lane] != estimate.d[lane];
                            }
                        }
                        if is_put && mark.val > estimate.val || !is_put && mark.val < estimate.val {
                            estimate = mark;
                            actual = v;
                            actual_cash = b;
                            selected = code;
                        }
                    }
                    if let Some((conversion, b)) = election {
                        candidates.insert(1, (conversion, b));
                        if (conversion.val - estimate.val).abs() < 1e-10
                            && conversion.d != estimate.d
                        {
                            for (lane, flag) in boundary.iter_mut().enumerate() {
                                *flag |= conversion.d[lane] != estimate.d[lane];
                            }
                        }
                        if conversion.val > estimate.val {
                            actual = conversion;
                            actual_cash = b;
                            selected = 1;
                        }
                    }
                }
                if let Some(frozen) = frozen {
                    selected = frozen[context][k][i];
                    let (v, b) = candidates.get(&selected).copied().ok_or_else(|| {
                        amc_error("frozen delivery action left its admissible branch")
                    })?;
                    actual = v;
                    actual_cash = b;
                }
                actions[context][k][i] = selected;
                let common = if selected == 2
                    && events.iter().any(|e| matches!(e.kind, EventKind::Default))
                {
                    0.0
                } else {
                    common
                };
                total[i] = actual + common;
                cash[i] = actual_cash + common;
                if !total[i].all_lanes_finite() || !cash[i].all_lanes_finite() {
                    return Err(CbPricingError::NonFiniteResult);
                }
                if cash[i].val < 0.0 || total[i].val < cash[i].val {
                    return Err(amc_error(
                        "delivery regression left the nonnegative cash/equity domain",
                    ));
                }
            }
        }
        let marks = if training {
            let a = amc_group_fit(
                paths,
                start,
                &total,
                problem.m.spot,
                problem.config.lsmc.basis_degree,
                problem.hybrid,
                problem.mode == DeliveryAmcDerivativeMode::DifferentiatedRegression,
            )?;
            let b = amc_group_fit(
                paths,
                start,
                &cash,
                problem.m.spot,
                problem.config.lsmc.basis_degree,
                problem.hybrid,
                problem.mode == DeliveryAmcDerivativeMode::DifferentiatedRegression,
            )?;
            a.into_iter()
                .map(|(key, a)| (key, (a, b[&key].clone())))
                .collect()
        } else {
            policy.unwrap().contexts[context].marks.clone()
        };
        fits.push(AmcContextFit {
            continuations,
            marks,
        });
        output.push(AmcContextValue { total, cash });
    }
    Ok(AmcEvaluation {
        values: output.pop().unwrap(),
        policy: AmcPolicy { contexts: fits },
        actions,
        boundary,
        ranks,
        rank_change,
    })
}

struct DeliveryAmcRun {
    report: CbDeliveryAmcReport,
    policy: AmcPolicy,
    actions: Vec<Vec<Vec<usize>>>,
}
#[allow(clippy::too_many_arguments)]
fn delivery_amc_run(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: DeliveryAmcModel<'_>,
    claim: DeliveryAmcClaim<'_>,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    cfg: &CbDeliveryAmcConfig,
    request: &DeliveryAmcTangentRequest<'_>,
    fixed: Option<&DeliveryAmcRun>,
) -> Result<DeliveryAmcRun, CbPricingError> {
    crate::pide::validate_delivery_market(c, m)?;
    crate::pide::validate_delivery_policy(c, delivery)?;
    m.validate_for_pricing()?;
    crate::resolve::validate_clause_owners(c)?;
    let frozen = match claim {
        DeliveryAmcClaim::LiveConvertible => None,
        DeliveryAmcClaim::FrozenDelivery(d) => Some(d),
    };
    if frozen.is_none() && c.valuation_date != m.valuation_date {
        return Err(amc_error("live delivery AMC anchor mismatch"));
    }
    if let Some(d) = frozen
        && (m.valuation_date < d.election_date
            || d.settlement_date < d.election_date
            || [d.shares, d.fixed_cash, d.election_value_for_recovery]
                .iter()
                .any(|x| !x.is_finite() || *x < 0.0))
    {
        return Err(amc_error("invalid frozen AMC delivery"));
    }
    if !spreads.liquidity_oas.is_finite()
        || !spreads.pending_borrow_shift.is_finite()
        || cfg.lsmc.num_paths < 2
        || cfg.evaluation_paths < 2
        || cfg.lsmc.steps_per_year == 0
        || cfg.lsmc.basis_degree > 12
        || request.parameters.len() > 9
        || request
            .parameters
            .iter()
            .enumerate()
            .any(|(i, p)| request.parameters[..i].contains(p))
    {
        return Err(amc_error(
            "invalid delivery AMC numerics/directions/spreads",
        ));
    }
    if m.cross_currency.is_some()
        || m.equity_smile.is_some()
        || cfg.lsmc.jdcev.is_some()
        || cfg.lsmc.endogenous_reset.is_some()
        || cfg.lsmc.enable_auto_downward_reset
        || cfg.lsmc.face_value_delisting.is_some()
        || cfg.lsmc.dilution.is_some()
        || cfg.lsmc.mandatory_terms.is_some()
        || cfg.lsmc.daily_stock_price_limit_pct.is_some()
        || cfg.lsmc.daily_suspension_probability.is_some()
        || cfg.lsmc.sampling_method != LsmcSamplingMethod::PhiloxAntithetic
        || c.spec.spec.make_whole.is_some()
        || c.spec
            .spec
            .resets
            .iter()
            .any(|r| r.statutory_floor.is_some())
    {
        return Err(CbPricingError::UnsupportedClause(
            "delivery AMC requires flat total-loss dynamics and prescribed legal terms".into(),
        ));
    }
    if frozen.is_none()
        && c.spec.spec.instrument_class == crate::contract::InstrumentClass::Exchangeable
        && c.spec.spec.conversion.exchangeable_dividend_rule
            == crate::contract::ExchangeableDividendRule::ProportionalSpot
        && c.spec
            .spec
            .corporate_actions
            .iter()
            .any(|a| matches!(a, CorporateAction::Dividend { .. }))
    {
        return Err(CbPricingError::UnsupportedClause("path-dependent rounded proportional-dividend strike is not a finite prescribed delivery layer".into()));
    }
    let hybrid = matches!(model, DeliveryAmcModel::HullWhiteHazard(_));
    if let DeliveryAmcModel::HullWhiteHazard(model) = model {
        model.validate()?;
        if model.default_stock_jump_fraction != 1.0 {
            return Err(CbPricingError::UnsupportedClause(
                "delivery AMC requires total-loss default".into(),
            ));
        }
    }
    if hybrid
        && matches!(
            cfg.pending_estimator,
            DeliveryPendingEstimator::PideBridge(_)
        )
    {
        return Err(amc_error("PIDE pending bridge is GBM-only"));
    }
    let paid_default =
        crate::pide::pending_default_date(c)?.is_some_and(|date| date <= m.valuation_date);
    if let Some(d) = frozen.filter(|d| d.settlement_date <= m.valuation_date || paid_default) {
        return Ok(DeliveryAmcRun {
            report: CbDeliveryAmcReport {
                dirty_value: 0.0,
                cash_component: 0.0,
                standard_error: 0.0,
                sensitivities: request
                    .parameters
                    .iter()
                    .map(|&parameter| DeliveryAmcSensitivity {
                        parameter,
                        value: Some(0.0),
                        standard_error: Some(0.0),
                        cash_component_value: Some(0.0),
                        crn_validation_value: None,
                        status: DeliveryAmcDerivativeStatus::Smooth,
                    })
                    .collect(),
                derivative_mode: request.mode,
                training_paths: 0,
                evaluation_paths: 0,
                pending_cohorts: 0,
                regression_ranks: vec![],
                pending_bridge_rollbacks: 0,
                validation_rollbacks: 0,
                last_delivery_date: d.settlement_date,
            },
            policy: AmcPolicy { contexts: vec![] },
            actions: vec![],
        });
    }
    let grid = amc_grid(c, m, claim, clauses, cfg)?;
    let pending_count = match cfg.pending_estimator {
        DeliveryPendingEstimator::ConditionalRegression {
            training_paths,
            basis_degree,
            ..
        } => {
            if training_paths < 2 || basis_degree > 12 {
                return Err(amc_error("invalid pending regression dimensions"));
            }
            training_paths
        }
        _ => 0,
    };
    let total_paths = cfg
        .lsmc
        .num_paths
        .checked_add(cfg.evaluation_paths)
        .and_then(|v| v.checked_add(pending_count))
        .filter(|v| *v < (1_u64 << 56) as usize)
        .ok_or_else(|| CbPricingError::ResourceLimit("delivery path count overflow".into()))?;
    amc_budget(
        &[total_paths, grid.times.len(), 9 * 5],
        cfg.max_working_cells,
    )?;
    amc_budget(
        &[
            total_paths,
            grid.times.len(),
            (cfg.lsmc.basis_degree.max(match cfg.pending_estimator {
                DeliveryPendingEstimator::ConditionalRegression { basis_degree, .. } => {
                    basis_degree
                }
                _ => 0,
            }) + 1
                + if hybrid { 7 } else { 0 })
            .pow(2),
            9,
        ],
        cfg.max_transport_work,
    )?;
    amc_budget(
        &[
            pending_count.max(1),
            grid.times.len(),
            grid.elections.len().max(1),
            9,
        ],
        cfg.max_transport_work,
    )?;
    if let DeliveryPendingEstimator::PideBridge(pide) = cfg.pending_estimator {
        let path_cells = total_paths * grid.times.len() * 45;
        amc_budget(
            &[grid.elections.len(), pide.afv.spot_nodes.max(15) | 1, 33, 4],
            cfg.max_working_cells.saturating_sub(path_cells),
        )?;
    }
    let layers =
        crate::lattice::LatticeResetLayers::new(c, cfg.max_working_cells.min(1_048_576), true)?;
    let intervals = amc_intervals(m, model, &grid, cfg)?;
    let mut ranks = vec![];
    let mut rank_change = [false; 9];
    let mut bridges = 0;
    let mut bridge_work = 0;
    let mut pending = std::collections::BTreeMap::new();
    let pending_paths = if let DeliveryPendingEstimator::ConditionalRegression {
        training_paths,
        seed,
        ..
    } = cfg.pending_estimator
    {
        Some(amc_paths(
            c,
            m,
            model,
            &grid,
            &intervals,
            &layers,
            training_paths,
            seed,
            3,
            false,
        )?)
    } else {
        None
    };
    let eval = amc_paths(
        c,
        m,
        model,
        &grid,
        &intervals,
        &layers,
        cfg.evaluation_paths,
        cfg.evaluation_seed,
        4,
        frozen.is_none(),
    )?;
    let train = if frozen.is_none() && fixed.is_none() {
        Some(amc_paths(
            c,
            m,
            model,
            &grid,
            &intervals,
            &layers,
            cfg.lsmc.num_paths,
            cfg.lsmc.seed,
            2,
            true,
        )?)
    } else {
        None
    };
    for (&e, &end) in &grid.elections {
        let estimator = match &cfg.pending_estimator {
            DeliveryPendingEstimator::PideBridge(pide) => {
                use crate::pide::{DeliveryDirection as D, JumpRiskParameter as J};
                let mut directions = vec![
                    D::Market(J::FlatVolatility),
                    D::Market(J::ParallelRate),
                    D::Market(J::ParallelHazard),
                    D::Market(J::Recovery),
                    D::Market(J::ParallelBorrow),
                    D::PendingBorrowShift,
                    D::LiquidityOas,
                ];
                let mut lanes = vec![1, 2, 3, 4, 6, 7, 8];
                if matches!(
                    delivery.default_settlement,
                    PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(_)
                ) {
                    directions.push(D::PendingRecovery);
                    lanes.push(5);
                }
                bridges += 1;
                let mut prepared = *pide;
                prepared.max_jump_work = prepared
                    .max_jump_work
                    .min(cfg.max_transport_work.saturating_sub(bridge_work));
                prepared.afv.max_working_cells =
                    prepared.afv.max_working_cells.min(cfg.max_working_cells);
                let basis = crate::pide::prepare_pending_basis_bridge(
                    c,
                    m,
                    &prepared,
                    delivery,
                    spreads,
                    &directions,
                    grid.dates[e].unwrap(),
                    grid.dates[end].unwrap(),
                    eval.iter()
                        .chain(train.iter().flatten())
                        .map(|p| p[e].spot.val)
                        .fold((f64::INFINITY, 0.0_f64), |(lo, hi), s| {
                            (lo.min(s), hi.max(s))
                        }),
                )?;
                bridge_work += basis.work;
                AmcPending::Bridge { basis, lanes }
            }
            DeliveryPendingEstimator::ConditionalRegression { basis_degree, .. } => {
                let paths = pending_paths.as_ref().unwrap();
                let b: Vec<_> = paths
                    .iter()
                    .map(|p| amc_features(&p[e], m.spot, *basis_degree, hybrid))
                    .collect();
                let values = paths
                    .iter()
                    .map(|p| amc_pending_sample(c, &grid, p, e, end, delivery, spreads))
                    .collect::<Result<Vec<_>, _>>()?;
                let mut fitted = Vec::with_capacity(4);
                for j in 0..4 {
                    fitted.push(AmcRegression::fit(
                        &b,
                        &values.iter().map(|v| v[j]).collect::<Vec<_>>(),
                        true,
                    )?);
                }
                let fits: [AmcRegression; 4] = fitted
                    .try_into()
                    .map_err(|_| amc_error("pending basis dimension"))?;
                ranks.extend(fits.iter().map(|f| f.rank));
                if frozen.is_none() {
                    for f in &fits {
                        for j in 0..9 {
                            rank_change[j] |= f.rank_change[j];
                        }
                    }
                }
                AmcPending::Regression(AmcPendingFit {
                    fits,
                    degree: *basis_degree,
                })
            }
        };
        pending.insert(e, estimator);
    }
    let mut notices = vec![];
    if frozen.is_none() {
        for e in &c.event_book.events {
            let (days, price, put) = match e.kind {
                EventKind::IssuerCall {
                    notice_days, price, ..
                } => (notice_days, price, false),
                EventKind::HolderPut { price, .. } => (put_notice_days_on(c, e.date), price, true),
                _ => continue,
            };
            let end = crate::pide::notice_deadline(c, e, days, clauses)?;
            if end > e.date {
                let index = |d| {
                    grid.dates
                        .iter()
                        .position(|x| *x == Some(d))
                        .ok_or_else(|| amc_error("notice date missing from delivery grid"))
                };
                notices.push(AmcNotice {
                    source: e.source_id.clone(),
                    start: index(e.date)?,
                    end: index(end)?,
                    price,
                    put,
                });
            }
        }
        notices.sort_by(|a, b| {
            b.put
                .cmp(&a.put)
                .then(b.start.cmp(&a.start))
                .then(a.source.cmp(&b.source))
        });
    }
    amc_budget(
        &[notices.len() + 1, grid.times.len(), total_paths],
        cfg.max_working_cells,
    )?;
    let problem = AmcProblem {
        c,
        m,
        grid: &grid,
        layers: &layers,
        pending: &pending,
        delivery,
        clauses,
        spreads,
        config: cfg,
        hybrid,
        notices: &notices,
        mode: request.mode,
    };
    let (values, policy, actions, boundary) = if let Some(claim) = frozen {
        let mut shares = claim.shares;
        for action in &c.spec.spec.corporate_actions {
            let date = c
                .calendar
                .adjust(action.date(), ql_time::BusinessDayConvention::Following)?;
            if date > claim.election_date && date <= m.valuation_date {
                shares *= crate::pide::pending_action_factor(action, delivery)?;
            }
        }
        let dead = claim.settlement_date <= m.valuation_date
            || crate::pide::pending_default_date(c)?.is_some_and(|d| d <= m.valuation_date);
        let mut total = vec![];
        let mut cash = vec![];
        for p in &eval {
            let b = if dead {
                [dc(0.0); 4]
            } else if matches!(
                cfg.pending_estimator,
                DeliveryPendingEstimator::ConditionalRegression { .. }
            ) {
                amc_pending_sample(
                    c,
                    &grid,
                    p,
                    0,
                    *grid.elections.get(&0).unwrap(),
                    delivery,
                    spreads,
                )?
            } else {
                pending
                    .get(&0)
                    .ok_or_else(|| amc_error("missing frozen pending basis"))?
                    .value(&p[0], m.spot, hybrid)?
            };
            let fixed = b[2] * claim.fixed_cash + b[3] * claim.election_value_for_recovery;
            total.push(b[0] * shares + fixed);
            cash.push(b[1] * shares + fixed);
        }
        (
            AmcContextValue { total, cash },
            AmcPolicy { contexts: vec![] },
            vec![],
            [false; 9],
        )
    } else {
        let trained = if let Some(f) = fixed {
            f.policy.clone()
        } else {
            let fit = amc_backward(&problem, train.as_ref().unwrap(), None, None)?;
            ranks.extend(fit.ranks);
            for j in 0..9 {
                rank_change[j] |= fit.rank_change[j];
            }
            fit.policy
        };
        let result = amc_backward(
            &problem,
            &eval,
            Some(&trained),
            fixed.map(|f| f.actions.as_slice()),
        )?;
        (result.values, trained, result.actions, result.boundary)
    };
    let (dirty_value, standard_error) =
        pair_mean_and_se(&values.total.iter().map(|v| v.val).collect::<Vec<_>>());
    let cash_component = values.cash.iter().map(|v| v.val).sum::<f64>() / values.cash.len() as f64;
    let mut dividend_kink = [false; 9];
    for p in &eval {
        for k in 1..p.len() {
            let mut spot = p[k - 1].spot * p[k].growth;
            for action in &grid.maps[k] {
                let floor = match action {
                    CorporateAction::Dividend {
                        amount_per_share, ..
                    } => Some(*amount_per_share),
                    CorporateAction::EquityDistribution {
                        cash_dividend_per_share,
                        new_share_rate,
                        new_share_price,
                        ..
                    } => Some(cash_dividend_per_share - new_share_rate * new_share_price),
                    _ => None,
                };
                if floor.is_some_and(|cash| (spot.val - cash).abs() <= 1e-12 * (1.0 + cash.abs())) {
                    for j in 0..9 {
                        dividend_kink[j] |= spot.d[j].abs() > 1e-12;
                    }
                }
                spot = corporate_action_spot(spot, action);
            }
        }
    }
    let mut sensitivities = vec![];
    let legal_discontinuity = frozen.is_none() && !layers.legal.triggers.is_empty();
    for &parameter in request.parameters {
        let lane = parameter.lane();
        let (value, se) =
            pair_mean_and_se(&values.total.iter().map(|v| v.d[lane]).collect::<Vec<_>>());
        let cash = values.cash.iter().map(|v| v.d[lane]).sum::<f64>() / values.cash.len() as f64;
        let unavailable = dividend_kink[lane]
            || rank_change[lane]
            || legal_discontinuity
                && matches!(
                    parameter,
                    DeliveryAmcRiskParameter::Spot
                        | DeliveryAmcRiskParameter::FlatVolatility
                        | DeliveryAmcRiskParameter::ParallelRate
                        | DeliveryAmcRiskParameter::ParallelHazard
                        | DeliveryAmcRiskParameter::Carry
                );
        let status = if dividend_kink[lane] {
            DeliveryAmcDerivativeStatus::DividendKink
        } else if rank_change[lane] {
            DeliveryAmcDerivativeStatus::RegressionRankChange
        } else if unavailable {
            DeliveryAmcDerivativeStatus::Unsupported
        } else if boundary[lane] {
            DeliveryAmcDerivativeStatus::ExerciseBoundary
        } else if parameter == DeliveryAmcRiskParameter::ParallelHazard {
            DeliveryAmcDerivativeStatus::WeakDefault
        } else {
            DeliveryAmcDerivativeStatus::Smooth
        };
        sensitivities.push(DeliveryAmcSensitivity {
            parameter,
            value: (!unavailable).then_some(value),
            standard_error: (!unavailable).then_some(se),
            cash_component_value: (!unavailable).then_some(cash),
            crn_validation_value: None,
            status,
        });
    }
    if !dirty_value.is_finite() || !cash_component.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(DeliveryAmcRun {
        report: CbDeliveryAmcReport {
            dirty_value,
            cash_component,
            standard_error,
            sensitivities,
            derivative_mode: request.mode,
            training_paths: if frozen.is_some() {
                0
            } else {
                cfg.lsmc.num_paths
            },
            evaluation_paths: cfg.evaluation_paths,
            pending_cohorts: grid.elections.len(),
            regression_ranks: ranks,
            pending_bridge_rollbacks: bridges,
            validation_rollbacks: 0,
            last_delivery_date: grid.last,
        },
        policy,
        actions,
    })
}

/// Independently evaluated stopping policy with conditional pending marks.
/// Default indicators are integrated out; errors are conditional on the trained
/// regressions and calibrated hybrid law. Tangents are raw cash/unit, not bp.
#[allow(clippy::too_many_arguments)]
pub fn price_cb_delivery_amc_with_tangents(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    model: DeliveryAmcModel<'_>,
    claim: DeliveryAmcClaim<'_>,
    delivery: &ConversionDeliveryPolicy,
    clauses: &DeliveryClauseConfig,
    spreads: DeliverySpreads,
    config: &CbDeliveryAmcConfig,
    request: &DeliveryAmcTangentRequest<'_>,
) -> Result<CbDeliveryAmcReport, CbPricingError> {
    let mut result = delivery_amc_run(
        c, m, model, claim, delivery, clauses, spreads, config, request, None,
    )?;
    if request.validate_with_crn_bumps {
        for j in 0..request.parameters.len() {
            let p = request.parameters[j];
            let h = if p == DeliveryAmcRiskParameter::Spot {
                (m.spot * 1e-4).max(1e-5)
            } else {
                1e-5
            };
            let mut values = vec![];
            for sign in [-1.0, 1.0] {
                let mut market = m.clone();
                let mut policy = *delivery;
                let mut spread = spreads;
                let bump = sign * h;
                match p {
                    DeliveryAmcRiskParameter::Spot => market = lsmc_bump_spot(m, bump),
                    DeliveryAmcRiskParameter::FlatVolatility => {
                        let v = market.equity_surface.as_mut().unwrap();
                        if v.flat_volatility + bump < 0.0 {
                            continue;
                        }
                        v.flat_volatility += bump;
                    }
                    DeliveryAmcRiskParameter::ParallelRate => market = lsmc_bump_discount(m, bump),
                    DeliveryAmcRiskParameter::ParallelHazard => {
                        if market
                            .credit_curve
                            .as_ref()
                            .is_none_or(|c| c.hazard_rates.iter().any(|v| v + bump < 0.0))
                            && bump < 0.0
                        {
                            continue;
                        }
                        market = crate::calibration::apply_oas_shift(
                            m,
                            bump,
                            crate::calibration::OasShiftMode::CreditOnly,
                        );
                    }
                    DeliveryAmcRiskParameter::MarketRecovery => {
                        let r = market
                            .credit_recovery
                            .unwrap_or(c.spec.spec.default_terms.recovery_rate)
                            + bump;
                        if !(0.0..=1.0).contains(&r) {
                            continue;
                        }
                        market.credit_recovery = Some(r);
                    }
                    DeliveryAmcRiskParameter::PendingRecovery => {
                        if let PendingDefaultSettlement::CashRecoveryFractionOfElectionValue(r) =
                            &mut policy.default_settlement
                        {
                            if !(0.0..=1.0).contains(&(*r + bump)) {
                                continue;
                            }
                            *r += bump;
                        } else {
                            continue;
                        }
                    }
                    DeliveryAmcRiskParameter::Carry => {
                        let curve =
                            market
                                .borrow_curve
                                .get_or_insert(crate::market::CurveSnapshot {
                                    times: vec![1.0],
                                    values: vec![0.0],
                                    extrapolation: crate::market::CurveExtrapolation::FlatForward,
                                });
                        for x in &mut curve.values {
                            *x += bump;
                        }
                    }
                    DeliveryAmcRiskParameter::PendingBorrow => spread.pending_borrow_shift += bump,
                    DeliveryAmcRiskParameter::LiquidityOas => spread.liquidity_oas += bump,
                }
                let r = delivery_amc_run(
                    c,
                    &market,
                    model,
                    claim,
                    &policy,
                    clauses,
                    spread,
                    config,
                    request,
                    (request.mode == DeliveryAmcDerivativeMode::FrozenPolicyWeak)
                        .then_some(&result),
                )?;
                result.report.validation_rollbacks += 1;
                values.push((sign, r.report.dirty_value));
            }
            result.report.sensitivities[j].crn_validation_value = match values.as_slice() {
                [(a, x), (b, y)] => Some((y - x) / ((b - a) * h)),
                [(a, x)] => Some((x - result.report.dirty_value) / (a * h)),
                _ => None,
            };
        }
    }
    Ok(result.report)
}

#[cfg(test)]
mod qmc_regressions {
    use super::*;

    #[test]
    fn high_dimension_halton_spreads_short_antithetic_path_sets() {
        let rng = PhiloxRng::new(LsmcConfig::default().seed);
        assert_eq!(halton_prime(242), 1531);
        let mut bins = [0usize; 8];
        let uniforms: Vec<_> = (0..128)
            .map(|path| {
                let u = ql_math::norm_cdf(halton_normal(path, 242, &rng));
                bins[(u * 8.0) as usize] += 1;
                u
            })
            .collect();
        assert!(
            bins.iter().all(|count| (8..=24).contains(count)),
            "{bins:?}"
        );
        let mean = uniforms.iter().sum::<f64>() / 128.0;
        let variance = uniforms.iter().map(|u| (u - mean).powi(2)).sum::<f64>() / 128.0;
        assert!((mean - 0.5).abs() < 0.04);
        assert!((variance - 1.0 / 12.0).abs() < 0.02);
    }
}
