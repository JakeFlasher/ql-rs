//! Baseline conformance fixtures and reports for the pure convertible engine.
//!
//! A conformance case deliberately records more than a scalar price.  The
//! canonical event trace and event-ledger version are part of the observation,
//! so a refactor cannot pass by preserving a total while silently changing the
//! legal action sequence.  Later backends can add richer action traces without
//! changing this boundary.

use crate::TfLatticeConfig;
use crate::afv::{
    AfvPdeConfig, AfvPdeResult, CtmcConfig, TwoFactorCbConfig, price_afv_pde, price_ctmc_cb,
    price_two_factor_cb,
};
use crate::contract::{InstrumentClass, TriggerRule};
use crate::diagnostics::{ComputedEngineCapability, DiagnosticsRequest};
use crate::errors::{CbPricingError, CcbError};
use crate::events::EventPhase;
use crate::lattice::{TfLatticeResult, price_tf_lattice};
use crate::lsmc::{LsmcConfig, price_lsmc_cb};
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::ResolvedConvertibleBond;
use crate::risk::{CbEngineKind, CbModel};
use crate::state::{FutureTriggerMode, TriggerStateSpace};
use ql_time::Date;
use serde::{Deserialize, Serialize};

/// One deterministic event in the resolved legal/action trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConformanceEvent {
    pub date: Date,
    pub phase: EventPhase,
    pub priority: u16,
    pub label: String,
    pub cash_amount: f64,
    pub source_id: String,
}

/// Canonical event trace used by baseline fixtures and cross-backend checks.
pub fn canonical_event_trace(contract: &ResolvedConvertibleBond) -> Vec<ConformanceEvent> {
    contract
        .event_book
        .events
        .iter()
        .map(|event| ConformanceEvent {
            date: event.date,
            phase: event.phase,
            priority: event.priority.0,
            label: event.kind.label().to_owned(),
            cash_amount: event.cash_amount,
            source_id: event.source_id.clone(),
        })
        .collect()
}

/// A named baseline with explicit, scale-aware tolerances.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConformanceCase {
    pub id: String,
    pub expected_tf_price: Option<f64>,
    pub expected_afv_price: Option<f64>,
    /// The check is `abs(error) <= tolerance * (1 + abs(expected))`.
    pub tolerance: f64,
    pub expected_event_trace: Vec<ConformanceEvent>,
}

impl ConformanceCase {
    /// Build a validated fixture without changing any pricing inputs.
    pub fn new(
        id: impl Into<String>,
        expected_tf_price: Option<f64>,
        expected_afv_price: Option<f64>,
        tolerance: f64,
        expected_event_trace: Vec<ConformanceEvent>,
    ) -> Result<Self, CbPricingError> {
        let id = id.into();
        if id.trim().is_empty() || !tolerance.is_finite() || tolerance < 0.0 {
            return Err(CbPricingError::InvalidRequest(
                "conformance id must be non-empty and tolerance must be finite/non-negative".into(),
            ));
        }
        for (name, value) in [("TF", expected_tf_price), ("AFV", expected_afv_price)] {
            if value.is_some_and(|price| !price.is_finite()) {
                return Err(CbPricingError::InvalidRequest(format!(
                    "conformance {name} expected price must be finite"
                )));
            }
        }
        if expected_event_trace
            .iter()
            .any(|event| !event.cash_amount.is_finite() || event.source_id.is_empty())
        {
            return Err(CbPricingError::InvalidRequest(
                "conformance event trace must contain finite cash amounts and source ids".into(),
            ));
        }
        Ok(Self {
            id,
            expected_tf_price,
            expected_afv_price,
            tolerance,
            expected_event_trace,
        })
    }

    /// Evaluate already-computed model results against this immutable case.
    pub fn evaluate(
        &self,
        contract: &ResolvedConvertibleBond,
        tf: Option<&TfLatticeResult>,
        afv: Option<&AfvPdeResult>,
    ) -> ConformanceReport {
        let actual_event_trace = canonical_event_trace(contract);
        let event_trace_matches = actual_event_trace == self.expected_event_trace;
        let tf_observation = self.expected_tf_price.map(|expected| {
            price_observation(
                expected,
                tf.map(|result| result.total_price),
                self.tolerance,
            )
        });
        let afv_observation = self.expected_afv_price.map(|expected| {
            price_observation(
                expected,
                afv.map(|result| result.total_price),
                self.tolerance,
            )
        });
        let versions = tf
            .map(|r| &r.diagnostics.event_state_version)
            .into_iter()
            .chain(afv.map(|r| &r.diagnostics.event_state_version));
        let event_state_version_matches = (tf.is_some() || afv.is_some()).then(|| {
            versions
                .into_iter()
                .all(|v| *v == contract.state.event_version)
        });
        let passed = event_trace_matches
            && event_state_version_matches.unwrap_or(true)
            && tf_observation
                .as_ref()
                .is_none_or(|observation| observation.within_tolerance)
            && afv_observation
                .as_ref()
                .is_none_or(|observation| observation.within_tolerance);
        ConformanceReport {
            case_id: self.id.clone(),
            tf: tf_observation,
            afv: afv_observation,
            expected_event_trace: self.expected_event_trace.clone(),
            actual_event_trace,
            event_trace_matches,
            event_state_version_matches,
            passed,
        }
    }

    /// Run the selected baseline engines and evaluate their report.
    pub fn run(
        &self,
        contract: &ResolvedConvertibleBond,
        market: &ConvertibleMarketSnapshot,
        tf_config: Option<&TfLatticeConfig>,
        afv_config: Option<&AfvPdeConfig>,
        request: &DiagnosticsRequest,
    ) -> Result<ConformanceReport, CbPricingError> {
        let tf = tf_config
            .map(|config| price_tf_lattice(contract, market, config, request))
            .transpose()?;
        let afv = afv_config
            .map(|config| price_afv_pde(contract, market, config, request))
            .transpose()?;
        Ok(self.evaluate(contract, tf.as_ref(), afv.as_ref()))
    }
}

/// One scale-aware price comparison in a conformance report.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PriceObservation {
    pub expected: f64,
    pub actual: Option<f64>,
    pub absolute_error: Option<f64>,
    pub relative_error: Option<f64>,
    pub within_tolerance: bool,
}

/// Result of comparing model outputs and the canonical action trace.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConformanceReport {
    pub case_id: String,
    pub tf: Option<PriceObservation>,
    pub afv: Option<PriceObservation>,
    pub expected_event_trace: Vec<ConformanceEvent>,
    pub actual_event_trace: Vec<ConformanceEvent>,
    pub event_trace_matches: bool,
    pub event_state_version_matches: Option<bool>,
    pub passed: bool,
}

fn price_observation(expected: f64, actual: Option<f64>, tolerance: f64) -> PriceObservation {
    let (absolute_error, relative_error, within_tolerance) = match actual {
        Some(value) if value.is_finite() => {
            let absolute = (value - expected).abs();
            let scale = 1.0 + expected.abs();
            let bound = tolerance * scale;
            if absolute.is_finite() && bound.is_finite() {
                (Some(absolute), Some(absolute / scale), absolute <= bound)
            } else {
                let unit = 1.0_f64.max(expected.abs());
                let relative =
                    (value / unit - expected / unit).abs() / (1.0 / unit + expected.abs() / unit);
                (
                    absolute.is_finite().then_some(absolute),
                    Some(relative),
                    relative.is_finite() && relative <= tolerance,
                )
            }
        }
        _ => (None, None, false),
    };
    PriceObservation {
        expected,
        actual,
        absolute_error,
        relative_error,
        within_tolerance,
    }
}

/// Inspect a contract, market, and concrete engine without running a solver.
/// The result intentionally distinguishes malformed inputs from valid but
/// unsupported clauses/resources and from explicit numerical approximations.
pub fn evaluate_engine_capability(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    engine: &CbEngineKind,
) -> ComputedEngineCapability {
    match crate::pide::effective_conversion_lag(contract) {
        Err(error) => return invalid_capability(error.to_string()),
        Ok(lag) if lag != 0 => {
            return unsupported_capability(
                "delayed conversion requires an explicit conversion-delivery policy",
            );
        }
        _ => {}
    }
    if let Err(error) = market.validate() {
        return ComputedEngineCapability::InvalidInput {
            error: error.to_string(),
        };
    }
    if market.valuation_date != contract.valuation_date {
        return invalid_capability("market valuation date must match contract valuation date");
    }
    if market.venue != contract.spec.spec.venue {
        return invalid_capability("market venue must match contract venue");
    }
    if market.currency != contract.spec.spec.currency {
        return invalid_capability("market currency must match contract currency");
    }
    let Some(surface) = market.equity_surface.as_ref() else {
        return invalid_capability("equity volatility surface is required");
    };
    if let Err(error) = surface.validate() {
        return invalid_capability(error.to_string());
    }
    if surface.valuation_date != market.valuation_date {
        return invalid_capability(
            "equity volatility valuation date must match market valuation date",
        );
    }
    if !market.spot.is_finite() || market.spot <= 0.0 {
        return invalid_capability("market spot must be finite and positive");
    }
    let maturity = contract_maturity(contract);
    if !maturity.is_finite() || maturity <= 0.0 {
        return invalid_capability("contract maturity must be finite and positive");
    }

    let spec = &contract.spec.spec;
    if !spec.face_per_unit.is_finite()
        || spec.face_per_unit <= 0.0
        || !spec.default_terms.recovery_rate.is_finite()
        || !(0.0..=1.0).contains(&spec.default_terms.recovery_rate)
        || !spec.default_terms.equity_loss.is_finite()
        || !(0.0..=1.0).contains(&spec.default_terms.equity_loss)
        || !spec.credit_support.recovery_rate.is_finite()
        || !(0.0..=1.0).contains(&spec.credit_support.recovery_rate)
    {
        return invalid_capability("contract recovery/default terms are outside their domain");
    }

    let trigger_rules = contract_trigger_rules(contract);
    if let Some(rule) = trigger_rules.iter().find(|rule| !valid_trigger_rule(rule)) {
        return invalid_capability(format!("trigger rule is invalid: {rule:?}"));
    }

    match engine {
        CbModel::TfLattice(config) => evaluate_tf_capability(contract, market, config, maturity),
        CbModel::AfvPde(config) => evaluate_afv_capability(contract, market, config),
        CbModel::CoupledClauseAfv(config) => {
            match crate::afv::validate_coupled_clause_inputs(contract, market, config) {
                Ok(()) => ComputedEngineCapability::SupportedWithApproximation {
                    reason: "coupled-clause-strike-impulse PDE with factored counter buckets"
                        .into(),
                    error_bound: None,
                },
                Err(CbPricingError::UnsupportedClause(reason)) => unsupported_capability(reason),
                Err(error) => configuration_error_capability(error),
            }
        }
        CbModel::Lsmc(config) => evaluate_lsmc_capability(contract, market, config, maturity),
        CbModel::HwHazardAmc { model, lsmc } => {
            if let Err(error) = model.validate() {
                return configuration_error_capability(error);
            }
            evaluate_hybrid_capability(contract, market, lsmc, maturity)
        }
        CbModel::SlvLsmc(config) => {
            if let Err(error) = config.validate() {
                return configuration_error_capability(error);
            }
            evaluate_hybrid_capability(contract, market, &config.lsmc, maturity)
        }
        CbModel::WillowTree(config) => {
            if !(5..=255).contains(&config.spatial_nodes)
                || config.spatial_nodes % 2 == 0
                || config.steps_per_year == 0
                || config.max_steps < 2
                || !config.gamma_tail_exponent.is_finite()
                || !(0.0..=1.0).contains(&config.gamma_tail_exponent)
            {
                return invalid_capability("invalid Willow Tree grid or tail exponent");
            }
            let proxy = TfLatticeConfig {
                steps_per_year: config.steps_per_year,
                max_steps: config.max_steps,
                max_nodes: usize::MAX,
                future_trigger_mode: config.future_trigger_mode,
                enable_extended_clauses: config.enable_extended_clauses,
                jdcev: config.jdcev,
                dilution: config.dilution,
                mandatory_terms: config.mandatory_terms,
                use_volatility_smile: config.use_volatility_smile,
                ..TfLatticeConfig::default()
            };
            numerical_capability(
                evaluate_tf_capability(contract, market, &proxy, maturity),
                "finite-width Willow transition moment approximation",
            )
        }
        CbModel::Ctmc(config) => {
            if config
                .grid_concentration
                .is_some_and(|a| !a.is_finite() || a <= 0.0 || a > 5.0)
            {
                return invalid_capability("CTMC grid_concentration must be in (0, 5]");
            }
            let proxy = AfvPdeConfig {
                spot_nodes: config.state_count,
                time_steps: config.time_steps,
                log_half_width: config.log_half_width,
                max_working_cells: config.max_working_cells,
                future_trigger_mode: config.future_trigger_mode,
                enable_extended_clauses: config.enable_extended_clauses,
                jdcev: config.jdcev,
                dilution: config.dilution,
                mandatory_terms: config.mandatory_terms,
                use_volatility_smile: config.use_volatility_smile,
                ..AfvPdeConfig::default()
            };
            numerical_capability(
                evaluate_afv_capability(contract, market, &proxy),
                "finite-state CTMC generator approximation",
            )
        }
        CbModel::TwoFactor(config) => {
            if let Err(error) = crate::afv::validate_two_factor_config(config) {
                return configuration_error_capability(error);
            }
            let proxy = AfvPdeConfig {
                spot_nodes: config.spot_nodes,
                time_steps: config.time_steps,
                max_working_cells: 4_000_000 / config.rate_states,
                future_trigger_mode: FutureTriggerMode::ImpliedBarrierApproximation,
                enable_extended_clauses: true,
                jdcev: config.jdcev,
                dilution: config.dilution,
                mandatory_terms: config.mandatory_terms,
                ..AfvPdeConfig::default()
            };
            numerical_capability(
                evaluate_afv_capability(contract, market, &proxy),
                "finite equity/short-rate grid approximation",
            )
        }
        CbModel::Heston(config) => {
            if let Err(error) = crate::afv::validate_heston_config(config) {
                return configuration_error_capability(error);
            }
            let proxy = AfvPdeConfig {
                spot_nodes: config.spot_nodes,
                time_steps: config.time_steps,
                max_working_cells: 4_000_000 / config.variance_states,
                future_trigger_mode: config.future_trigger_mode,
                enable_extended_clauses: config.enable_extended_clauses,
                jdcev: config.jdcev,
                dilution: config.dilution,
                mandatory_terms: config.mandatory_terms,
                ..AfvPdeConfig::default()
            };
            numerical_capability(
                evaluate_afv_capability(contract, market, &proxy),
                "finite equity/variance grid approximation",
            )
        }
    }
}

fn evaluate_hybrid_capability(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    maturity: f64,
) -> ComputedEngineCapability {
    if market.cross_currency.is_some()
        || market.equity_smile.is_some()
        || config.jdcev.is_some()
        || config.daily_stock_price_limit_pct.is_some()
        || config.sampling_method != crate::lsmc::LsmcSamplingMethod::PhiloxAntithetic
    {
        return unsupported_capability(
            "hybrid/SLV requires single-currency Philox paths without competing smile, JDCEV or price limits",
        );
    }
    numerical_capability(
        evaluate_lsmc_capability(contract, market, config, maturity),
        "common-random-number Monte Carlo with fitted exercise regression",
    )
}

fn configuration_error_capability(error: CbPricingError) -> ComputedEngineCapability {
    match error {
        CbPricingError::ResourceLimit(reason) => unsupported_capability(reason),
        error => invalid_capability(error.to_string()),
    }
}

fn numerical_capability(
    capability: ComputedEngineCapability,
    reason: &str,
) -> ComputedEngineCapability {
    match capability {
        ComputedEngineCapability::SupportedExact => {
            approximation_capability(&[reason.into()], None)
        }
        ComputedEngineCapability::SupportedWithApproximation {
            reason: existing,
            error_bound,
        } => approximation_capability(&[existing, reason.into()], error_bound),
        other => other,
    }
}

fn invalid_capability(error: impl Into<String>) -> ComputedEngineCapability {
    ComputedEngineCapability::InvalidInput {
        error: error.into(),
    }
}

fn unsupported_capability(reason: impl Into<String>) -> ComputedEngineCapability {
    ComputedEngineCapability::Unsupported {
        reason: reason.into(),
    }
}

fn approximation_capability(
    reasons: &[String],
    error_bound: Option<f64>,
) -> ComputedEngineCapability {
    ComputedEngineCapability::SupportedWithApproximation {
        reason: reasons.join("; "),
        error_bound,
    }
}

fn contract_maturity(contract: &ResolvedConvertibleBond) -> f64 {
    contract
        .event_grid
        .times
        .last()
        .copied()
        .or_else(|| contract.payment_times.last().copied())
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        })
}

fn contract_trigger_rules(contract: &ResolvedConvertibleBond) -> Vec<TriggerRule> {
    contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .filter_map(|call| call.trigger)
        .chain(
            contract
                .spec
                .spec
                .holder_puts
                .iter()
                .filter_map(|put| put.trigger),
        )
        .chain(
            contract
                .spec
                .spec
                .resets
                .iter()
                .filter_map(|reset| reset.trigger),
        )
        .collect()
}

fn valid_trigger_rule(rule: &TriggerRule) -> bool {
    rule.threshold.is_finite()
        && rule.threshold > 0.0
        && rule.window_days >= 1
        && rule.required_days >= 1
        && rule.required_days <= rule.window_days
}

fn has_triggered_call_or_put(contract: &ResolvedConvertibleBond) -> bool {
    contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .any(|call| call.trigger.is_some())
        || contract
            .spec
            .spec
            .holder_puts
            .iter()
            .any(|put| put.trigger.is_some())
}

fn has_triggered_reset(contract: &ResolvedConvertibleBond) -> bool {
    contract
        .spec
        .spec
        .resets
        .iter()
        .any(|reset| reset.trigger.is_some())
}

pub(crate) fn trigger_approximation_reason(
    contract: &ResolvedConvertibleBond,
    mode: FutureTriggerMode,
) -> Option<&'static str> {
    if !has_triggered_call_or_put(contract) && !has_triggered_reset(contract) {
        return None;
    }
    match mode {
        FutureTriggerMode::ExactDiscreteState => Some(
            "ExactDiscreteState uses a scalar independent-hit probability-mixture approximation, \
             not joint stock/history rollback; no certified error bound",
        ),
        FutureTriggerMode::ImpliedBarrierApproximation => {
            Some("implied-barrier future trigger approximation")
        }
        FutureTriggerMode::FrozenTriggerStatus => Some("frozen future trigger status"),
        FutureTriggerMode::UnsupportedClause => None,
    }
}

fn has_notice_period(contract: &ResolvedConvertibleBond) -> bool {
    contract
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
            .any(|put| put.notice_days > 0)
}

fn has_clean_exercise_quote(contract: &ResolvedConvertibleBond) -> bool {
    contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .any(|call| call.clean_price)
        || contract
            .spec
            .spec
            .holder_puts
            .iter()
            .any(|put| put.clean_price)
}

fn validate_common_engine_contract(
    contract: &ResolvedConvertibleBond,
    extended_clauses: bool,
    allow_exchangeable: bool,
    allow_private: bool,
    allow_secured: bool,
    allow_mandatory_class: bool,
) -> Option<ComputedEngineCapability> {
    let class = &contract.spec.spec.instrument_class;
    let class_supported = matches!(class, InstrumentClass::PublicOffering)
        || ((extended_clauses || allow_mandatory_class)
            && ((allow_exchangeable && matches!(class, InstrumentClass::Exchangeable))
                || matches!(class, InstrumentClass::MandatoryConversion)
                || (allow_private && matches!(class, InstrumentClass::PrivatePlacement))
                || (allow_secured && matches!(class, InstrumentClass::SecuredOrGuaranteed))));
    if !class_supported {
        return Some(unsupported_capability(format!(
            "instrument class {class:?} is not enabled by this engine"
        )));
    }
    let policy = contract.spec.spec.default_terms.policy;
    if !policy.deterministic_supported() && !extended_clauses {
        return Some(unsupported_capability(format!(
            "default resolution policy {policy:?} requires extended settlement support"
        )));
    }
    let credit = &contract.spec.spec.credit_support;
    if !extended_clauses && (credit.secured || credit.guarantor.is_some()) {
        return Some(unsupported_capability(
            "secured or guaranteed credit support is not enabled",
        ));
    }
    if !extended_clauses && contract.spec.spec.make_whole.is_some() {
        return Some(unsupported_capability(
            "make-whole exercise transform is not enabled",
        ));
    }
    if !extended_clauses && has_notice_period(contract) {
        return Some(unsupported_capability(
            "call/put notice periods require delayed exercise support",
        ));
    }
    if has_triggered_reset(contract) && !extended_clauses {
        return Some(unsupported_capability(
            "triggered reset clauses require extended clause support",
        ));
    }
    None
}

fn validate_optional_terms(
    jdcev: Option<&crate::market::JdcevParams>,
    dilution: Option<&crate::contract::DilutionTerms>,
    mandatory_terms: Option<&crate::contract::MandatoryConversionTerms>,
) -> Option<ComputedEngineCapability> {
    if let Some(params) = jdcev
        && let Err(error) = params.validate()
    {
        return Some(invalid_capability(error.to_string()));
    }
    if let Some(terms) = dilution
        && let Err(error) = terms.validate()
    {
        return Some(invalid_capability(error.to_string()));
    }
    if let Some(terms) = mandatory_terms
        && let Err(error) = terms.validate()
    {
        return Some(invalid_capability(error.to_string()));
    }
    None
}

fn evaluate_tf_capability(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &TfLatticeConfig,
    maturity: f64,
) -> ComputedEngineCapability {
    if config.steps_per_year == 0
        || config.max_steps == 0
        || config.max_nodes == 0
        || config.max_trigger_states == 0
        || config.max_exercise_steps_per_year == Some(0)
    {
        return invalid_capability("lattice step and resource limits must be positive");
    }
    if let Some(capability) = validate_optional_terms(
        config.jdcev.as_ref(),
        config.dilution.as_ref(),
        config.mandatory_terms.as_ref(),
    ) {
        return capability;
    }
    if let Some(capability) = validate_common_engine_contract(
        contract,
        config.enable_extended_clauses,
        config.enable_extended_clauses || config.mandatory_terms.is_some(),
        false,
        false,
        config.mandatory_terms.is_some(),
    ) {
        return capability;
    }
    if config.dividend_policy == crate::lattice::DiscreteDividendPolicy::StrictReject
        && !market.dividends.is_empty()
    {
        return unsupported_capability("discrete dividends are rejected by strict lattice policy");
    }
    if let Err(error) = crate::lattice::check_tf_geometry(contract, market, config, maturity) {
        return unsupported_capability(error.to_string());
    }
    let mut reasons = Vec::new();
    if has_triggered_call_or_put(contract) || has_triggered_reset(contract) {
        match config.future_trigger_mode {
            FutureTriggerMode::UnsupportedClause => {
                return unsupported_capability(
                    "future trigger clauses require an enabled lattice trigger mode",
                );
            }
            FutureTriggerMode::ExactDiscreteState => {
                for rule in contract_trigger_rules(contract) {
                    if TriggerStateSpace::new(rule, config.max_trigger_states).is_err() {
                        return unsupported_capability(
                            "future trigger state space exceeds max_trigger_states",
                        );
                    }
                }
            }
            FutureTriggerMode::FrozenTriggerStatus
            | FutureTriggerMode::ImpliedBarrierApproximation => {}
        }
    }
    if let Some(reason) = trigger_approximation_reason(contract, config.future_trigger_mode) {
        reasons.push(reason.into());
    }
    if has_notice_period(contract) {
        reasons.push("delayed call/put notice payoff approximation".into());
    }
    if has_clean_exercise_quote(contract) {
        reasons.push("clean-price exercise quote conversion".into());
    }
    if contract.spec.spec.make_whole.is_some() {
        reasons.push("make-whole conversion transform".into());
    }
    if !market.dividends.is_empty() {
        reasons.push("discrete dividend tree adjustment".into());
    }
    if reasons.is_empty() {
        ComputedEngineCapability::SupportedExact
    } else {
        approximation_capability(&reasons, None)
    }
}

fn evaluate_afv_capability(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &AfvPdeConfig,
) -> ComputedEngineCapability {
    if config.spot_nodes < 3
        || config.time_steps == 0
        || config.max_working_cells == 0
        || !config.log_half_width.is_finite()
        || config.log_half_width <= 0.0
        || !config.smoothing_width.is_finite()
        || config.smoothing_width < 0.0
    {
        return invalid_capability("PDE grid, domain, and smoothing parameters are invalid");
    }
    if let Some(capability) = validate_optional_terms(
        config.jdcev.as_ref(),
        config.dilution.as_ref(),
        config.mandatory_terms.as_ref(),
    ) {
        return capability;
    }
    if let Some(capability) = validate_common_engine_contract(
        contract,
        config.enable_extended_clauses,
        config.enable_extended_clauses,
        config.enable_extended_clauses,
        config.enable_extended_clauses,
        config.mandatory_terms.is_some(),
    ) {
        return capability;
    }
    if let Err(error) = crate::afv::afv_working_cells(contract, market, config) {
        return unsupported_capability(error.to_string());
    }
    let mut reasons = Vec::new();
    if has_triggered_call_or_put(contract) || has_triggered_reset(contract) {
        if config.future_trigger_mode == FutureTriggerMode::UnsupportedClause {
            return unsupported_capability("PDE future trigger mode is not enabled");
        }
        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState {
            let max_states = config.max_working_cells.min(4_096);
            for rule in contract_trigger_rules(contract) {
                if TriggerStateSpace::new(rule, max_states).is_err() {
                    return unsupported_capability(
                        "future trigger state space exceeds PDE resource bound",
                    );
                }
            }
        }
    }
    if let Some(reason) = trigger_approximation_reason(contract, config.future_trigger_mode) {
        reasons.push(reason.into());
    }
    if has_notice_period(contract) {
        reasons.push("delayed call/put notice payoff approximation".into());
    }
    if has_clean_exercise_quote(contract) {
        reasons.push("clean-price exercise quote conversion".into());
    }
    if contract.spec.spec.make_whole.is_some() {
        reasons.push("make-whole conversion transform".into());
    }
    if reasons.is_empty() {
        ComputedEngineCapability::SupportedExact
    } else {
        approximation_capability(&reasons, None)
    }
}

fn evaluate_lsmc_capability(
    contract: &ResolvedConvertibleBond,
    _market: &ConvertibleMarketSnapshot,
    config: &LsmcConfig,
    maturity: f64,
) -> ComputedEngineCapability {
    if config.num_paths < 2 || config.steps_per_year == 0 || config.basis_degree > 12 {
        return invalid_capability("LSMC path and basis parameters are outside their domain");
    }
    if !config.downward_reset_probability.is_finite()
        || !(0.0..=1.0).contains(&config.downward_reset_probability)
        || config
            .downward_reset_floor
            .is_some_and(|floor| !floor.is_finite() || floor <= 0.0)
        || config
            .daily_stock_price_limit_pct
            .is_some_and(|limit| !limit.is_finite() || limit <= 0.0 || limit > 1.0)
        || config
            .daily_suspension_probability
            .is_some_and(|probability| {
                !probability.is_finite() || !(0.0..1.0).contains(&probability)
            })
        || config.endogenous_reset.is_some_and(|policy| {
            !policy.put_defense_parity_threshold.is_finite()
                || policy.put_defense_parity_threshold < 0.0
                || !policy.normal_approval_probability.is_finite()
                || !(0.0..=1.0).contains(&policy.normal_approval_probability)
                || !policy.below_bps_approval_probability.is_finite()
                || !(0.0..=1.0).contains(&policy.below_bps_approval_probability)
                || !policy.target_ma20_multiplier.is_finite()
                || policy.target_ma20_multiplier <= 0.0
                || !policy.audited_bps.is_finite()
                || policy.audited_bps < 0.0
                || !policy.par_floor.is_finite()
                || policy.par_floor < 0.0
        })
        || config.face_value_delisting.is_some_and(|rule| {
            !rule.face_threshold.is_finite()
                || rule.face_threshold <= 0.0
                || rule.consecutive_trading_days == 0
                || !rule.delisting_recovery_rate.is_finite()
                || !(0.0..=1.0).contains(&rule.delisting_recovery_rate)
        })
    {
        return invalid_capability("LSMC path controls are outside their domain");
    }
    if let Some(capability) = validate_optional_terms(
        config.jdcev.as_ref(),
        config.dilution.as_ref(),
        config.mandatory_terms.as_ref(),
    ) {
        return capability;
    }
    if let Some(capability) = validate_common_engine_contract(
        contract,
        config.enable_extended_clauses,
        config.enable_extended_clauses || config.mandatory_terms.is_some(),
        false,
        false,
        config.mandatory_terms.is_some(),
    ) {
        return capability;
    }
    let steps = (maturity * config.steps_per_year as f64).ceil().max(1.0) as usize;
    let cells = config.num_paths.checked_mul(steps.saturating_add(1));
    if steps > 20_000 || cells.is_none_or(|value| value > 50_000_000) {
        return unsupported_capability("LSMC max_paths/working-grid resource limit is exceeded");
    }
    let error_bound = None;
    let mut reasons = vec!["Monte Carlo sampling".to_owned()];
    if has_notice_period(contract) {
        reasons.push("delayed call/put notice payoff approximation".into());
    }
    if has_clean_exercise_quote(contract) {
        reasons.push("clean-price exercise quote conversion".into());
    }
    if contract.spec.spec.make_whole.is_some() {
        reasons.push("make-whole conversion transform".into());
    }
    approximation_capability(&reasons, error_bound)
}

/// Configuration shared by the deterministic and sampling engines in a
/// cross-model agreement check.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossEngineConformanceConfig {
    pub tf_config: TfLatticeConfig,
    pub afv_config: AfvPdeConfig,
    pub ctmc_config: CtmcConfig,
    pub lsmc_config: LsmcConfig,
    pub two_factor_config: TwoFactorCbConfig,
    pub max_deterministic_price_spread: f64,
    pub lsmc_sigma_multiplier: f64,
}

impl Default for CrossEngineConformanceConfig {
    fn default() -> Self {
        let tf_config = TfLatticeConfig {
            steps_per_year: 32,
            max_steps: 512,
            max_nodes: 1_000_000,
            ..TfLatticeConfig::default()
        };
        let afv_config = AfvPdeConfig {
            spot_nodes: 41,
            time_steps: 64,
            max_working_cells: 500_000,
            ..AfvPdeConfig::default()
        };
        let ctmc_config = CtmcConfig {
            state_count: 41,
            time_steps: 64,
            max_working_cells: 500_000,
            ..CtmcConfig::default()
        };
        let lsmc_config = LsmcConfig {
            num_paths: 512,
            steps_per_year: 32,
            ..LsmcConfig::default()
        };
        let two_factor_config = TwoFactorCbConfig {
            spot_nodes: 41,
            time_steps: 32,
            ..TwoFactorCbConfig::default()
        };
        Self {
            tf_config,
            afv_config,
            ctmc_config,
            lsmc_config,
            two_factor_config,
            max_deterministic_price_spread: 4.5,
            lsmc_sigma_multiplier: 4.0,
        }
    }
}

/// Scalar and diagnostic observations from the five convertible engines.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossEngineConformanceReport {
    pub tf_price: f64,
    pub afv_price: f64,
    pub ctmc_price: f64,
    pub lsmc_price: f64,
    pub lsmc_standard_error: f64,
    pub two_factor_price: f64,
    pub two_factor_1d_baseline_price: f64,
    pub tf_bond_floor: f64,
    pub afv_bond_floor: f64,
    pub ctmc_bond_floor: f64,
    pub lsmc_bond_floor: f64,
    pub deterministic_mean_price: f64,
    pub max_deterministic_spread: f64,
    pub event_state_versions_aligned: bool,
    pub no_arbitrage_bounds_satisfied: bool,
    pub lsmc_within_confidence_band: bool,
    pub all_checks_passed: bool,
}

/// Run TF, AFV/PDE, CTMC, LSMC, and two-factor ADI and compare their shared
/// event-state/bond-floor invariants.
pub fn evaluate_cross_engine_conformance(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CrossEngineConformanceConfig,
) -> Result<CrossEngineConformanceReport, CcbError> {
    if !config.max_deterministic_price_spread.is_finite()
        || config.max_deterministic_price_spread <= 0.0
    {
        return Err(CbPricingError::InvalidRequest(
            "max_deterministic_price_spread must be finite and positive".into(),
        ));
    }
    if !config.lsmc_sigma_multiplier.is_finite() || config.lsmc_sigma_multiplier <= 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "lsmc_sigma_multiplier must be finite and positive".into(),
        ));
    }
    let request = DiagnosticsRequest {
        include_event_ledger: true,
        include_convergence: false,
        include_probabilities: false,
        include_lattice_summary: false,
        convergence_tolerance: 1e-4,
    };
    let tf = price_tf_lattice(contract, market, &config.tf_config, &request)?;
    let afv = price_afv_pde(contract, market, &config.afv_config, &request)?;
    let ctmc = price_ctmc_cb(contract, market, &config.ctmc_config, &request)?;
    let lsmc = price_lsmc_cb(contract, market, &config.lsmc_config)?;
    let two_factor = price_two_factor_cb(contract, market, &config.two_factor_config)?;
    let deterministic_prices = [
        tf.total_price,
        afv.total_price,
        ctmc.total_price,
        two_factor.baseline_1d_clean_price,
    ];
    let deterministic_mean_price = deterministic_prices.iter().sum::<f64>() * 0.25;
    let max_deterministic_spread = deterministic_prices
        .iter()
        .copied()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(min, max), value| {
            (min.min(value), max.max(value))
        });
    let max_deterministic_spread = max_deterministic_spread.1 - max_deterministic_spread.0;
    let event_state_versions_aligned = [
        &tf.diagnostics.event_state_version,
        &afv.diagnostics.event_state_version,
        &ctmc.diagnostics.event_state_version,
        &lsmc.diagnostics.event_state_version,
        &two_factor.report.diagnostics.event_state_version,
    ]
    .iter()
    .all(|version| **version == contract.state.event_version);
    let no_arbitrage_bounds_satisfied = tf.total_price >= tf.bond_floor - 1e-8
        && afv.total_price >= afv.bond_floor - 1e-8
        && ctmc.total_price >= ctmc.bond_floor - 1e-8
        && lsmc.total_price >= lsmc.bond_floor - 1e-8
        && two_factor.report.total_price >= two_factor.report.bond_floor - 1e-8;
    let lsmc_standard_error = lsmc
        .monte_carlo_confidence_interval()
        .standard_error
        .max(0.0);
    // A heuristic cross-engine diagnostic, not statistical certification:
    // the reference is a heterogeneous mean and the SE has a fixed floor.
    let lsmc_within_confidence_band = (lsmc.total_price - deterministic_mean_price).abs()
        <= config.lsmc_sigma_multiplier * lsmc_standard_error.max(0.5)
            + config.max_deterministic_price_spread;
    let all_checks_passed = event_state_versions_aligned
        && no_arbitrage_bounds_satisfied
        && max_deterministic_spread <= config.max_deterministic_price_spread
        && lsmc_within_confidence_band;
    Ok(CrossEngineConformanceReport {
        tf_price: tf.total_price,
        afv_price: afv.total_price,
        ctmc_price: ctmc.total_price,
        lsmc_price: lsmc.total_price,
        lsmc_standard_error,
        two_factor_price: two_factor.report.total_price,
        two_factor_1d_baseline_price: two_factor.baseline_1d_clean_price,
        tf_bond_floor: tf.bond_floor,
        afv_bond_floor: afv.bond_floor,
        ctmc_bond_floor: ctmc.bond_floor,
        lsmc_bond_floor: lsmc.bond_floor,
        deterministic_mean_price,
        max_deterministic_spread,
        event_state_versions_aligned,
        no_arbitrage_bounds_satisfied,
        lsmc_within_confidence_band,
        all_checks_passed,
    })
}

/// First-hit (absorbing) probability comparison against literal path enumeration.
/// This is not current rolling eligibility after a prior trigger has expired.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TriggerEnumerationAuditReport {
    pub window_days: u16,
    pub required_days: u16,
    pub horizon_steps: usize,
    pub enumerated_path_count: usize,
    pub automaton_trigger_probability: f64,
    pub brute_force_trigger_probability: f64,
    pub absolute_discrepancy: f64,
    pub exact_match_within_1e14: bool,
}

pub fn verify_trigger_automaton_against_brute_force(
    rule: TriggerRule,
    initial_history_bits: &[bool],
    step_hit_probabilities: &[f64],
) -> Result<TriggerEnumerationAuditReport, CcbError> {
    if rule.window_days == 0
        || rule.window_days > 16
        || rule.required_days == 0
        || rule.required_days > rule.window_days
    {
        return Err(CbPricingError::InvalidRequest(
            "trigger audit window/required days are outside [1, 16]".into(),
        ));
    }
    if step_hit_probabilities.len() > 16 {
        return Err(CbPricingError::InvalidRequest(
            "trigger audit horizon cannot exceed 16 steps".into(),
        ));
    }
    if step_hit_probabilities
        .iter()
        .any(|probability| !probability.is_finite() || !(0.0..=1.0).contains(probability))
    {
        return Err(CbPricingError::InvalidRequest(
            "trigger hit probabilities must be finite and in [0, 1]".into(),
        ));
    }
    let space = TriggerStateSpace::new(rule, 65_536).map_err(CbPricingError::Data)?;
    let mut state = 0usize;
    let mut history_triggered = false;
    for bit in initial_history_bits.iter().copied() {
        state = space.next_state(state, bit);
        history_triggered |= space.is_triggered(state);
    }
    let mut masses = vec![0.0; space.state_count];
    if let Some(mass) = masses.get_mut(state) {
        *mass = 1.0;
    }
    let mut next = vec![0.0; space.state_count];
    for &probability in step_hit_probabilities {
        next.fill(0.0);
        for (current_state, mass) in masses.iter().copied().enumerate() {
            if mass == 0.0 {
                continue;
            }
            if space.is_triggered(current_state) {
                next[current_state] += mass;
            } else {
                let hit_state = space.next_state(current_state, true);
                let miss_state = space.next_state(current_state, false);
                next[hit_state] += mass * probability;
                next[miss_state] += mass * (1.0 - probability);
            }
        }
        std::mem::swap(&mut masses, &mut next);
    }
    let automaton_trigger_probability = if history_triggered {
        1.0
    } else {
        masses
            .iter()
            .enumerate()
            .filter(|(index, _)| space.is_triggered(*index))
            .map(|(_, mass)| *mass)
            .sum()
    };

    let seed_len = initial_history_bits.len().min(rule.window_days);
    let seed_start = initial_history_bits.len().saturating_sub(seed_len);
    let seed = &initial_history_bits[seed_start..];
    let mut history_window = Vec::new();
    let mut seed_triggered = false;
    for bit in initial_history_bits.iter().copied() {
        if history_window.len() == rule.window_days {
            history_window.remove(0);
        }
        history_window.push(bit);
        if history_window.iter().filter(|value| **value).count() >= rule.required_days {
            seed_triggered = true;
        }
    }
    let enumerated_path_count = 1usize << step_hit_probabilities.len();
    let mut brute_force_trigger_probability = 0.0;
    for mask in 0..enumerated_path_count {
        let mut window = seed.to_vec();
        let mut triggered =
            seed_triggered || window.iter().filter(|bit| **bit).count() >= rule.required_days;
        let mut path_probability = 1.0;
        for (step, probability) in step_hit_probabilities.iter().copied().enumerate() {
            let hit = (mask >> step) & 1 == 1;
            path_probability *= if hit { probability } else { 1.0 - probability };
            if window.len() == rule.window_days {
                window.remove(0);
            }
            window.push(hit);
            if window.iter().filter(|bit| **bit).count() >= rule.required_days {
                triggered = true;
            }
        }
        if triggered {
            brute_force_trigger_probability += path_probability;
        }
    }
    let absolute_discrepancy =
        (automaton_trigger_probability - brute_force_trigger_probability).abs();
    Ok(TriggerEnumerationAuditReport {
        window_days: rule.window_days as u16,
        required_days: rule.required_days as u16,
        horizon_steps: step_hit_probabilities.len(),
        enumerated_path_count,
        automaton_trigger_probability,
        brute_force_trigger_probability,
        absolute_discrepancy,
        exact_match_within_1e14: absolute_discrepancy <= 1e-14,
    })
}

/// Current rolling-active probability under independent supplied session hits.
/// Unlike the first-hit diagnostic, this transition is never absorbing.
pub fn rolling_trigger_active_probability(
    rule: TriggerRule,
    history: &[bool],
    probabilities: &[f64],
) -> Result<f64, CcbError> {
    if rule.window_days == 0
        || rule.window_days > 16
        || rule.required_days == 0
        || rule.required_days > rule.window_days
        || probabilities
            .iter()
            .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
    {
        return Err(CbPricingError::InvalidInput(
            "invalid rolling-active probability inputs".into(),
        ));
    }
    let space = TriggerStateSpace::new(rule, 65_536).map_err(CbPricingError::Data)?;
    let mut state = 0;
    for &hit in history {
        state = space.next_state(state, hit);
    }
    let mut mass = vec![0.0; space.state_count];
    mass[state] = 1.0;
    for &p in probabilities {
        let mut next = vec![0.0; mass.len()];
        for (state, m) in mass.iter().enumerate() {
            next[space.next_state(state, true)] += m * p;
            next[space.next_state(state, false)] += m * (1.0 - p);
        }
        mass = next;
    }
    Ok(mass
        .iter()
        .enumerate()
        .filter(|(s, _)| space.is_triggered(*s))
        .map(|(_, m)| m)
        .sum())
}
