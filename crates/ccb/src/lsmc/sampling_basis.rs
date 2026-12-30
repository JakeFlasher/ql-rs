use super::*;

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

    pub(super) fn validate(&self) -> Result<(), CbPricingError> {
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
    pub(super) fn validate(&self) -> Result<(), CbPricingError> {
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
    /// Match the sampled cash floor to its expectation when the payoff law
    /// allows it. A constant sample uses a unit coefficient.
    #[serde(default)]
    pub use_bond_floor_control_variate: bool,
    /// Matched hybrid default-noise and conditional Hull--White controls.
    /// A fold without both default and survival uses a unit cash correction.
    /// Both cash controls bound their regression slopes to ±10 to limit
    /// amplification of rare outcomes and unpaired paths.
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
    /// Philox uncertainty uses antithetic clusters and treats fitted policies,
    /// control slopes and calibration as fixed. In small samples this can
    /// understate the variation across independent refits. A single Halton
    /// randomization provides within-set dispersion and a NaN interval width.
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
pub(super) struct PathState {
    pub(super) model_steps: Vec<LsmcModelStep>,
    pub(super) discounts: Vec<f64>,
    pub(super) spots: Vec<f64>,
    /// Pathwise derivatives of the stock with respect to spot, volatility and rate.
    pub(super) tangents: Vec<[f64; 3]>,
    /// The LR gamma score only needs the original first equity shock.
    pub(super) first_normal: f64,
    pub(super) trigger_states: Vec<[Vec<FutureTriggerPathState>; 3]>,
    pub(super) conversion_prices: Vec<f64>,
    pub(super) initial_conversion_price: f64,
    pub(super) conversion_ratio_multiplier: f64,
    pub(super) outstanding_principal: Vec<f64>,
    pub(super) soft_call: Vec<bool>,
    pub(super) conditional_put: Vec<bool>,
    pub(super) reset_active: Vec<bool>,
    pub(super) put_progress: Vec<f64>,
    pub(super) soft_call_progress: Vec<f64>,
    pub(super) ma20_spots: Vec<f64>,
    pub(super) reset_executed: Vec<bool>,
    pub(super) default_step: Option<usize>,
    pub(super) default_cash: Option<f64>,
}

impl PathState {
    pub(super) fn conversion_ratio(&self, step: usize) -> f64 {
        self.conversion_ratio_multiplier
            * (self.outstanding_principal[step] / self.conversion_prices[step])
    }
}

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

// Compatibility accessors for the individual-coordinate test hooks.
// Actual pricing requests the complete prime prefix once.
pub(crate) fn halton_prime(dimension: usize) -> u32 {
    ql_math::try_halton_bases(dimension.max(1))
        .ok()
        .and_then(|p| u32::try_from(*p.last()?).ok())
        .unwrap_or_default()
}

pub(crate) fn halton_normal(base_path: u64, dimension: usize, rng: &PhiloxRng) -> f64 {
    let prime = halton_prime(dimension);
    if prime == 0 {
        return f64::NAN;
    }
    shifted_normal(base_path, dimension.max(1), u64::from(prime), rng)
}

#[inline]
fn shifted_normal(base_path: u64, dimension: usize, prime: u64, rng: &PhiloxRng) -> f64 {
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
        let digit = ((index % prime) * multiplier) % prime;
        uniform += digit as f64 * factor;
        index /= prime;
        factor /= prime as f64;
        digit_index += 1;
    }
    let u = (uniform + shift).fract().clamp(1e-12, 1.0 - 1e-12);
    inv_norm_cdf_f64(u)
}

pub(super) fn halton_pair_normals(
    base_path: u64,
    times: &[f64],
    bases: &[u64],
    rng: &PhiloxRng,
    bridge: bool,
    normals: &mut Vec<f64>,
) {
    normals.clear();
    normals.extend(
        bases
            .iter()
            .enumerate()
            .map(|(i, &p)| shifted_normal(base_path, i + 1, p, rng)),
    );
    if !bridge || normals.is_empty() {
        return;
    }
    let steps = normals.len();
    let mut brownian = vec![0.0; steps + 1];
    brownian[steps] = times[steps].sqrt() * normals[0];
    let mut intervals = vec![(0usize, steps)];
    let mut dimension = 1;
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
            + conditional_variance.sqrt() * normals[dimension];
        dimension += 1;
        intervals.push((mid, right));
        intervals.push((left, mid));
    }
    for step in 1..=steps {
        normals[step - 1] =
            (brownian[step] - brownian[step - 1]) / (times[step] - times[step - 1]).sqrt();
    }
}

pub(super) struct TerminalPayoffContext<'a> {
    pub(super) events: &'a [crate::events::ResolvedEvent],
    pub(super) terminal_cash: f64,
    pub(super) redemption: f64,
    pub(super) common: f64,
    pub(super) mandatory: bool,
    pub(super) conversion_allowed: bool,
}

pub(super) struct LsmcStepSchedule<'a> {
    pub(super) date: ql_time::Date,
    pub(super) time: f64,
    pub(super) dt: f64,
    pub(super) rf: f64,
    pub(super) borrow: f64,
    pub(super) hazard: f64,
    pub(super) drift: f64,
    pub(super) spot_actions: Vec<CorporateAction>,
    pub(super) observe_close: bool,
    pub(super) crossed_events: Vec<&'a crate::events::ResolvedEvent>,
    pub(super) default_and_survival: (f64, f64),
    pub(super) put_win: bool,
    pub(super) within_put_defense: bool,
    pub(super) conv_avail: bool,
    pub(super) put_event: Option<ScheduledExercise>,
    pub(super) call_event: Option<ScheduledExercise>,
    pub(super) conversion_accrual: f64,
    pub(super) make_whole_ratio: f64,
    pub(super) make_whole_cash: f64,
}

/// Each tail can matter to an expected cashflow when the other rounds to one.
pub(crate) fn default_and_survival(hazard_integral: f64) -> (f64, f64) {
    (-(-hazard_integral).exp_m1(), (-hazard_integral).exp())
}

impl LsmcStepSchedule<'_> {
    pub(super) fn credit_probabilities(
        &self,
        jdcev: Option<&JdcevParams>,
        spot: f64,
    ) -> (f64, f64) {
        jdcev.map_or(self.default_and_survival, |params| {
            default_and_survival(params.local_hazard(spot, self.hazard) * self.dt)
        })
    }

    pub(super) fn mandatory_conversion(&self) -> bool {
        self.crossed_events
            .iter()
            .any(|e| matches!(e.kind, EventKind::MandatoryConversion))
    }

    pub(super) fn has_exercise(&self) -> bool {
        self.conv_avail
            || self.put_event.is_some()
            || self.call_event.is_some()
            || self.mandatory_conversion()
    }
}

pub(crate) fn lsmc_time_grid(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
) -> Result<Vec<f64>, CbPricingError> {
    let maturity = contract.pricing_horizon();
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

#[derive(Clone, Copy, Debug)]
pub(super) struct LsmcDualStats {
    pub(super) raw_dual_mean: f64,
    pub(super) dual_standard_error: f64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct LsmcPathwiseLrStats {
    pub(super) pathwise_delta: f64,
    pub(super) pathwise_delta_se: f64,
    pub(super) lr_gamma: f64,
    pub(super) lr_gamma_se: f64,
    pub(super) pathwise_lr_vega: f64,
    pub(super) pathwise_lr_vega_se: f64,
    pub(super) pathwise_rho: f64,
    pub(super) pathwise_rho_se: f64,
    pub(super) lr_cs01: f64,
    pub(super) lr_cs01_se: f64,
}

pub(super) type EvaluatedPathSet = (Vec<f64>, Vec<StoppingAction>, Vec<usize>);

#[derive(Default)]
pub(super) struct LsmcStoppingPolicy {
    pub(super) coefficients: Vec<ContinuationFit>,
    pub(super) actions: Vec<StoppingAction>,
    pub(super) steps: Vec<usize>,
}

pub(super) fn path_discount(path: &PathState, deterministic: &[f64], step: usize) -> f64 {
    path.discounts
        .get(step)
        .copied()
        .unwrap_or(deterministic[step])
}

pub(super) fn continuation_basis(
    path: &PathState,
    step: usize,
    degree: usize,
    polynomial_degree: usize,
) -> [f64; 20] {
    let moneyness = path.spots[step] / path.conversion_prices[step];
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
pub(super) fn limited_log_mean(
    mean: f64,
    variance: f64,
    limit: f64,
) -> Result<f64, CbPricingError> {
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

// Reserve room for a covariance determinant (four cash factors) and
// the path count. Power-of-two scaling preserves ordinary cash reductions.
pub(super) fn cash_unit<'a>(values: impl Iterator<Item = &'a f64>) -> f64 {
    let peak = values.map(|x| x.abs()).fold(0., f64::max);
    if peak == 0. || !peak.is_finite() || (1e-60..=1e60).contains(&peak) {
        return 1.;
    }
    f64::from_bits(peak.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE)
}

pub(super) fn path_mean(values: impl ExactSizeIterator<Item = f64> + Clone) -> f64 {
    let total = values.clone().sum::<f64>();
    if total.is_finite() {
        return total / values.len() as f64;
    }
    let mut mean = ql_math::sample_moments::AntitheticMean::new(false);
    for value in values {
        mean.push(value);
    }
    mean.finish().unwrap_or(f64::NAN)
}

#[inline]
pub(super) fn pair_mean_and_se(values: &[f64]) -> (f64, f64) {
    let n = values.len();
    if n == 0 {
        return (0., 0.);
    }
    let mean = path_mean(values.iter().copied());
    if n < 3 {
        return (mean, f64::INFINITY);
    }
    if values.iter().all(|v| *v == values[0]) {
        return (mean, 0.);
    }
    // Cluster sandwich with one residual per antithetic pair. A final
    // singleton contributes one path to both the mean and its residual.
    let clusters = n.div_ceil(2) as f64;
    let unit = cash_unit(values.iter());
    let center = mean / unit;
    let variance = values
        .chunks(2)
        .map(|p| (p.iter().map(|x| x / unit).sum::<f64>() - p.len() as f64 * center).powi(2))
        .sum::<f64>();
    let se = (variance * clusters / (clusters - 1.)).sqrt() / n as f64;
    (mean, se * unit)
}

// All three amounts are in the same currency per bond. Bounds apply to
// dimensionless slopes, never to the sample, its mean or its uncertainty.
pub(super) const CONTROL_LIMIT: f64 = 10.;

pub(super) struct MatchedControl {
    pub(super) sampled: f64,
    pub(super) conditional: f64,
    pub(super) rate: f64,
    pub(super) defaulted: bool,
}

impl MatchedControl {
    fn credit(&self) -> f64 {
        self.sampled - self.conditional
    }
    fn unit_correction(&self, value: f64) -> f64 {
        if self.sampled == self.conditional {
            value
        } else {
            (value - self.sampled) + self.conditional
        }
    }
}

// Solve the two-variable box-constrained regression. If the stationary
// point is outside the box, one coordinate must be on an edge.
fn bounded_slopes(a: f64, b: f64, c: f64, u: f64, v: f64, cutoff: f64) -> [f64; 2] {
    let bound = |x: f64| x.clamp(-CONTROL_LIMIT, CONTROL_LIMIT);
    let det = a * c - b * b;
    if a <= cutoff || c <= cutoff || det <= 1e-10 * a * c {
        return if a >= c && a > cutoff {
            [bound(u / a), 0.]
        } else if c > cutoff {
            [0., bound(v / c)]
        } else {
            [0.; 2]
        };
    }
    let beta = [(u * c - v * b) / det, (v * a - u * b) / det];
    if beta.iter().all(|x| x.abs() <= CONTROL_LIMIT) {
        return beta;
    }
    let loss = |[x, y]: [f64; 2]| (a * x - 2. * u) * x + (c * y + 2. * (b * x - v)) * y;
    let mut best = [0.; 2];
    let mut value = f64::INFINITY;
    for side in [-CONTROL_LIMIT, CONTROL_LIMIT] {
        for edge in [
            [side, bound((v - b * side) / c)],
            [bound((u - b * side) / a), side],
        ] {
            let score = loss(edge);
            if score < value {
                value = score;
                best = edge;
            }
        }
    }
    best
}

/// Two-fold control fitting splits whole independent antithetic clusters.
pub(super) fn cross_fit_controls(
    values: &[f64],
    controls: &[MatchedControl],
    fit_values: &[f64],
    face: f64,
) -> Vec<f64> {
    let mut result = values.to_vec();
    for fold in 0..2 {
        let training = (0..controls.len()).filter(|i| (i / 2) % 2 != fold);
        let unit = cash_unit(training.clone().flat_map(|i| {
            let h = &controls[i];
            [&fit_values[i], &h.sampled, &h.conditional, &h.rate]
        }));
        let cutoff = 1e-18 * (face / unit / 100.).powi(2);
        // Observing only one side of the default event cannot identify
        // its effect. Use the matched cash leg, then fit the rate residual.
        let mut errors = training.clone().map(|i| controls[i].credit());
        let fixed = !training.clone().any(|i| controls[i].defaulted)
            || !training.clone().any(|i| !controls[i].defaulted)
            || errors.next().is_none_or(|first| errors.all(|v| v == first));
        let train = fit_values
            .chunks(2)
            .zip(controls.chunks(2))
            .enumerate()
            .filter(|(i, _)| i % 2 != fold)
            .map(|(_, (v, h))| {
                let n = v.len() as f64;
                let target = v.iter().zip(h).map(|(&y, h)| {
                    if fixed {
                        h.unit_correction(y) / unit
                    } else {
                        y / unit
                    }
                });
                (
                    n,
                    [
                        target.sum::<f64>() / n,
                        h.iter().map(|x| x.credit() / unit).sum::<f64>() / n,
                        h.iter().map(|x| x.rate / unit).sum::<f64>() / n,
                    ],
                )
            })
            .collect::<Vec<_>>();
        if train.len() < 4 && !fixed {
            continue;
        }
        let weight = train.iter().map(|(w, _)| *w).sum::<f64>().max(1.);
        let means: [f64; 3] =
            std::array::from_fn(|k| train.iter().map(|(w, x)| w * x[k]).sum::<f64>() / weight);
        let cov = |i: usize, j: usize| {
            train
                .iter()
                .map(|(w, x)| w * (x[i] - means[i]) * (x[j] - means[j]))
                .sum::<f64>()
        };
        let c = cov(2, 2);
        let v = cov(0, 2);
        let [credit, rate] = if fixed {
            [
                1.,
                if train.len() >= 4 && c > cutoff {
                    (v / c).clamp(-CONTROL_LIMIT, CONTROL_LIMIT)
                } else {
                    0.
                },
            ]
        } else {
            bounded_slopes(cov(1, 1), cov(1, 2), c, cov(0, 1), v, cutoff)
        };
        for (i, (y, h)) in result.iter_mut().zip(controls).enumerate() {
            if (i / 2) % 2 == fold {
                if credit == 1. {
                    *y = h.unit_correction(*y) - rate * h.rate;
                } else {
                    *y -= credit * h.credit() + rate * h.rate;
                }
            }
        }
    }
    result
}

pub(super) fn chebyshev_basis_stack(moneyness: f64, degree: usize) -> ([f64; 20], usize) {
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

/// Keep the cash unit until evaluation. Individual coefficients and raw
/// target sums can overflow while the fitted continuation is representable.
#[derive(Clone, Copy, Default)]
pub(super) struct ContinuationFit {
    beta: [f64; 20],
    unit: f64,
}

impl ContinuationFit {
    pub(super) fn solve(
        gram: &[[f64; 20]; 20],
        mut rhs: [f64; 20],
        degree: usize,
        unit: f64,
    ) -> Self {
        // Both bases have a unit intercept. The first normal equation thus
        // supplies the same sample mean used when the system has no rank.
        let mean = rhs[0] / gram[0][0].max(1.);
        if !solve_scaled_stack(gram, &mut rhs, degree) {
            rhs = [0.; 20];
            rhs[0] = mean;
        }
        Self { beta: rhs, unit }
    }
    pub(super) fn value(&self, basis: &[f64]) -> f64 {
        self.beta.iter().zip(basis).map(|(a, b)| a * b).sum::<f64>() * self.unit
    }
}

pub(super) fn trigger_progress(states: &[FutureTriggerPathState]) -> f64 {
    states
        .iter()
        .map(|state| (state.qualifying_days() as f64 / state.rule.required_days as f64).min(1.0))
        .fold(0.0, f64::max)
}
