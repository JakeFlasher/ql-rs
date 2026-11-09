use crate::contract::{DefaultResolutionPolicy, DilutionTerms, MandatoryConversionTerms};
use crate::diagnostics::{
    ActionTraceSummary, BoundaryDiagnostics, CapabilityReport, CapabilityStatus, ConvergenceReport,
    DiagnosticsRequest, ModelDiagnostics, ProbabilityDiagnostics,
};
use crate::errors::CbPricingError;
use crate::events::EventKind;
use crate::market::{ConvertibleMarketSnapshot, JdcevParams};
use crate::resolve::{
    ResolvedConvertibleBond, adjusted_equity_terms, conversion_terms_at, default_settlement,
    diluted_conversion_ratio, effective_call_ceiling_with_notice, effective_put_floor_with_notice,
    exercise_priority, exercise_winner, put_notice_days_on, put_trigger_is_active,
    reset_trigger_is_active, trigger_event_probability_with_vol, trigger_is_active,
};
use crate::state::{FutureTriggerMode, TriggerStateSpace};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiscreteDividendPolicy {
    PositiveShift,
    JumpInterpolation,
    StrictReject,
}

/// Deterministic tree family selected by the TF backend.  The enum is the
/// stable configuration boundary; the trait keeps transition math reusable by
/// future CRR/Jarrow-Rudd/Tian implementations without dynamic dispatch in
/// the hot rollback loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TfTreeStrategy {
    TsiveriotisFernandesBinomial,
    CoxRossRubinstein,
    JarrowRudd,
    Trigeorgis,
    Tian,
}

pub trait DeterministicTreeStrategy {
    fn label(&self) -> &'static str;
    fn transition_probability(&self, rate: f64, sigma: f64, dt: f64) -> f64;
    fn node_spot(&self, spot: f64, sigma: f64, time: f64, step: usize, up: usize) -> f64;
}

impl DeterministicTreeStrategy for TfTreeStrategy {
    fn label(&self) -> &'static str {
        match self {
            Self::TsiveriotisFernandesBinomial => "tf-binomial",
            Self::CoxRossRubinstein => "crr",
            Self::JarrowRudd => "jarrow-rudd",
            Self::Trigeorgis => "trigeorgis",
            Self::Tian => "tian",
        }
    }

    fn transition_probability(&self, rate: f64, sigma: f64, dt: f64) -> f64 {
        match self {
            Self::TsiveriotisFernandesBinomial if sigma <= 1e-12 => 0.5,
            Self::TsiveriotisFernandesBinomial => {
                (0.5 + 0.5 * (rate - 0.5 * sigma * sigma) * dt.sqrt() / sigma).clamp(0.0, 1.0)
            }
            Self::CoxRossRubinstein if sigma <= 1e-12 => 0.5,
            Self::CoxRossRubinstein => {
                let root = sigma * dt.sqrt();
                let up = root.exp();
                let down = (-root).exp();
                (((rate * dt).exp() - down) / (up - down).max(1e-15)).clamp(0.0, 1.0)
            }
            Self::JarrowRudd if sigma <= 1e-12 || dt <= 1e-12 => 0.5,
            Self::JarrowRudd => {
                let root = sigma * dt.sqrt();
                let up = root.exp();
                let down = (-root).exp();
                ((((rate + 0.5 * sigma * sigma) * dt).exp() - down) / (up - down).max(1e-15))
                    .clamp(0.0, 1.0)
            }
            Self::Trigeorgis if sigma <= 1e-12 || dt <= 1e-12 => 0.5,
            Self::Trigeorgis => {
                (0.5 + 0.5 * (rate - 0.5 * sigma * sigma) * dt.sqrt() / sigma).clamp(0.0, 1.0)
            }
            Self::Tian if sigma <= 1e-12 || dt <= 1e-12 => 0.5,
            Self::Tian => {
                let v = (sigma * sigma * dt).exp();
                let disc = ((v - 1.0) * (v + 3.0)).max(0.0).sqrt();
                let up = 0.5 * (v + 1.0 + disc);
                let down = 1.0 / up.max(1e-15);
                (((rate * dt).exp() - down) / (up - down).max(1e-15)).clamp(0.0, 1.0)
            }
        }
    }

    fn node_spot(&self, spot: f64, sigma: f64, time: f64, step: usize, up: usize) -> f64 {
        match self {
            Self::TsiveriotisFernandesBinomial => node_spot(spot, sigma, time, step, up, 0.0),
            Self::CoxRossRubinstein => {
                if sigma <= 1e-12 {
                    return spot;
                }
                let per_step_time = if step == 0 {
                    0.0
                } else {
                    (time / step as f64).max(0.0)
                };
                spot * ((2.0 * up as f64 - step as f64) * sigma * per_step_time.sqrt()).exp()
            }
            Self::JarrowRudd => node_spot(spot, sigma, time, step, up, 0.0),
            Self::Trigeorgis => {
                if sigma <= 1e-12 {
                    return spot;
                }
                let per_step_time = if step == 0 {
                    0.0
                } else {
                    (time / step as f64).max(0.0)
                };
                spot * ((2.0 * up as f64 - step as f64) * sigma * per_step_time.sqrt()).exp()
            }
            Self::Tian => {
                if sigma <= 1e-12 || step == 0 {
                    return spot;
                }
                let dt = (time / step as f64).max(0.0);
                let v = (sigma * sigma * dt).exp();
                let disc = ((v - 1.0) * (v + 3.0)).max(0.0).sqrt();
                let up_tian = 0.5 * (v + 1.0 + disc);
                spot * up_tian.powf(2.0 * up as f64 - step as f64)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TfLatticeConfig {
    pub strategy: TfTreeStrategy,
    pub steps_per_year: usize,
    pub max_steps: usize,
    pub max_nodes: usize,
    pub max_trigger_states: usize,
    pub dividend_policy: DiscreteDividendPolicy,
    pub include_convergence: bool,
    pub future_trigger_mode: FutureTriggerMode,
    #[serde(default)]
    pub max_exercise_steps_per_year: Option<usize>,
    #[serde(default)]
    pub jdcev: Option<JdcevParams>,
    #[serde(default)]
    pub enable_extended_clauses: bool,
    #[serde(default)]
    pub dilution: Option<crate::contract::DilutionTerms>,
    #[serde(default)]
    pub mandatory_terms: Option<crate::contract::MandatoryConversionTerms>,
    #[serde(default)]
    pub use_volatility_smile: bool,
}

impl Default for TfLatticeConfig {
    fn default() -> Self {
        Self {
            strategy: TfTreeStrategy::TsiveriotisFernandesBinomial,
            steps_per_year: 80,
            max_steps: 600,
            max_nodes: 2_000_000,
            max_trigger_states: 4_096,
            dividend_policy: DiscreteDividendPolicy::PositiveShift,
            include_convergence: true,
            future_trigger_mode: FutureTriggerMode::UnsupportedClause,
            max_exercise_steps_per_year: None,
            jdcev: None,
            enable_extended_clauses: false,
            dilution: None,
            mandatory_terms: None,
            use_volatility_smile: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TfLatticeResult {
    pub total_price: f64,
    pub bond_floor: f64,
    pub equity_value: f64,
    pub conversion_probability: f64,
    pub issuer_call_probability: f64,
    pub holder_put_probability: f64,
    pub grid_times: Vec<f64>,
    pub node_counts: Vec<usize>,
    pub diagnostics: ModelDiagnostics,
}

pub fn price_tf_lattice(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &TfLatticeConfig,
    request: &DiagnosticsRequest,
) -> Result<TfLatticeResult, CbPricingError> {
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
    if !request.convergence_tolerance.is_finite() || request.convergence_tolerance < 0.0 {
        return Err(CbPricingError::InvalidRequest(
            "convergence tolerance must be finite and non-negative".into(),
        ));
    }
    if config.steps_per_year == 0
        || config.max_steps == 0
        || config.max_nodes == 0
        || config.max_trigger_states == 0
    {
        return Err(CbPricingError::InvalidRequest(
            "lattice resource and step limits must be positive".into(),
        ));
    }
    if config.max_exercise_steps_per_year == Some(0) {
        return Err(CbPricingError::InvalidRequest(
            "max_exercise_steps_per_year must be positive when set".into(),
        ));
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
    let has_future_trigger = contract.event_book.events.iter().any(|event| {
        matches!(
            event.kind,
            EventKind::IssuerCall {
                trigger: Some(_),
                ..
            } | EventKind::HolderPut {
                trigger: Some(_),
                ..
            } | EventKind::Reset {
                trigger: Some(_),
                ..
            }
        )
    });
    let has_notice_period = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .any(|call| call.notice_days > 0);
    let has_put_notice_period = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .any(|put| put.notice_days > 0);
    if !config.enable_extended_clauses && (has_notice_period || has_put_notice_period) {
        return Err(CbPricingError::UnsupportedClause(
            "call/put notice period requires delayed exercise backend".into(),
        ));
    }
    let has_clean_exercise = contract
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
            .any(|put| put.clean_price);
    if has_future_trigger {
        match config.future_trigger_mode {
            FutureTriggerMode::UnsupportedClause => {
                return Err(CbPricingError::UnsupportedClause(
                    "future soft-call trigger requires an explicit lattice state mode".into(),
                ));
            }
            FutureTriggerMode::ExactDiscreteState => {
                for rule in
                    contract
                        .event_book
                        .events
                        .iter()
                        .filter_map(|event| match &event.kind {
                            EventKind::IssuerCall {
                                trigger: Some(rule),
                                ..
                            }
                            | EventKind::HolderPut {
                                trigger: Some(rule),
                                ..
                            }
                            | EventKind::Reset {
                                trigger: Some(rule),
                                ..
                            } => Some(*rule),
                            _ => None,
                        })
                {
                    TriggerStateSpace::new(rule, config.max_trigger_states).map_err(|_| {
                        CbPricingError::ResourceLimit(
                            "future trigger state space exceeds configured bound".into(),
                        )
                    })?;
                }
            }
            FutureTriggerMode::FrozenTriggerStatus
            | FutureTriggerMode::ImpliedBarrierApproximation => {}
        }
    }
    // The event grid includes redemption and other terminal events.  Using
    // the last coupon date as the horizon silently dropped post-coupon
    // maturity cashflows for amortizing/irregular schedules.
    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .or_else(|| contract.payment_times.last().copied())
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        });
    if maturity <= 0.0 || !maturity.is_finite() {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let base_sigma = market
        .equity_surface
        .as_ref()
        .map(|surface| surface.flat_volatility)
        .ok_or_else(|| {
            CbPricingError::Market(crate::errors::CbMarketError::MissingMarketInput(
                "equity volatility".into(),
            ))
        })?;
    if !market.spot.is_finite() || market.spot <= 0.0 || !base_sigma.is_finite() || base_sigma < 0.0
    {
        return Err(CbPricingError::Market(
            crate::errors::CbMarketError::InvalidMarketInput(
                "spot and equity volatility must be finite and in domain".into(),
            ),
        ));
    }
    let (effective_spot, flat_sigma) = if market.cross_currency.is_some() {
        (
            market.effective_spot(),
            market.effective_volatility(base_sigma),
        )
    } else {
        (market.spot, base_sigma)
    };
    let use_smile = config.use_volatility_smile && market.equity_smile.is_some();
    let node_base_sigma = |spot_val: f64| -> f64 {
        if use_smile {
            market.local_smile_volatility(spot_val, base_sigma)
        } else {
            flat_sigma
        }
    };
    let sigma = if use_smile {
        market.local_smile_volatility(
            contract.state.conversion_price.max(effective_spot * 1e-4),
            base_sigma,
        )
    } else {
        flat_sigma
    };
    let mut times = build_time_grid(
        contract,
        market,
        maturity,
        config.steps_per_year.max(1),
        config.max_exercise_steps_per_year,
    );
    if times.len() < 2 {
        return Err(CbPricingError::Solver(
            "event grid has no rollback interval".into(),
        ));
    }
    let steps = times.len() - 1;
    if steps > config.max_steps {
        return Err(CbPricingError::ResourceLimit(format!(
            "{} lattice steps exceed {}",
            steps, config.max_steps
        )));
    }
    let total_nodes = (steps + 1).saturating_mul(steps + 2) / 2;
    if total_nodes > config.max_nodes {
        return Err(CbPricingError::ResourceLimit(format!(
            "{} lattice nodes exceed {}",
            total_nodes, config.max_nodes
        )));
    }
    let dividend_pv = dividend_adjustments(contract, market, &times, config.dividend_policy)?;
    let face = contract.spec.spec.face_per_unit;
    let initial_ratio = contract.state.conversion_ratio;
    let mut values = vec![0.0; steps + 1];
    let mut bonds = vec![0.0; steps + 1];
    // These terminal quantities do not depend on the node.  Compute them once
    // rather than rescanning the event ledger for every terminal node.
    let terminal_date = contract.event_grid.dates.last().copied();
    let terminal_cash = event_cash(contract, terminal_date);
    let terminal_cash = if terminal_cash > 0.0 {
        terminal_cash
    } else {
        contract.state.outstanding_principal
    };
    let explicit_mandatory_conversion = terminal_date.is_some_and(|date| {
        contract
            .events_on(date)
            .iter()
            .any(|event| matches!(event.kind, EventKind::MandatoryConversion))
    });
    let mandatory_conversion = explicit_mandatory_conversion || config.mandatory_terms.is_some();
    let conversion_allowed = terminal_date
        .is_some_and(|date| contract.conversion_is_available(date))
        || mandatory_conversion;
    let terms_before = terminal_date.map(|date| conversion_terms_at(contract, Some(date), false));
    let terms_after = terminal_date.map(|date| conversion_terms_at(contract, Some(date), true));
    let terminal_events = terminal_date
        .map(|date| contract.events_on(date))
        .unwrap_or(&[]);
    let terminal_coupon = terminal_events
        .iter()
        .filter_map(|event| matches!(event.kind, EventKind::Coupon).then_some(event.cash_amount))
        .sum::<f64>();
    let (current_conversion_price_before, ratio_before) =
        terms_before.unwrap_or((contract.state.conversion_price, initial_ratio));
    let (current_conversion_price_after, ratio_after) =
        terms_after.unwrap_or((contract.state.conversion_price, initial_ratio));
    let has_terminal_exercise_event = terminal_events.iter().any(|event| event.kind.is_exercise());
    let diluted = |ratio: f64| diluted_conversion_ratio(ratio, config.dilution.as_ref());
    let terminal_rf = market.instantaneous_rate((maturity - 1.0 / 365.0).max(0.0), maturity);
    let terminal_borrow = if let Some(terms) = market.cross_currency {
        market.borrow_rate(maturity).unwrap_or(0.0)
            + terms.effective_carry_adjustment(terminal_rf, base_sigma)
    } else {
        market.borrow_rate(maturity).unwrap_or(0.0)
    };
    let terminal_hazard = market.hazard_rate(maturity).max(0.0);
    let terminal_carry = terminal_rf - terminal_borrow;
    for j in 0..=steps {
        let spot = config
            .strategy
            .node_spot(effective_spot, sigma, times[steps], steps, j);
        let spot = (spot - dividend_pv[steps]).max(1e-12);
        let base_s = node_base_sigma(spot);
        let local_sigma = config
            .jdcev
            .map_or(base_s, |params| params.local_volatility(spot, base_s));
        let local_hazard = config.jdcev.map_or(terminal_hazard, |params| {
            params.local_hazard(spot, terminal_hazard)
        });
        let conversion = if conversion_allowed {
            diluted(ratio_after) * spot
        } else {
            f64::NEG_INFINITY
        };
        let mut value = terminal_cash;
        let mut bond = terminal_cash;
        if let Some(terms) = config.mandatory_terms.as_ref() {
            value = terminal_coupon
                + terms.mandatory_payoff(
                    contract.state.outstanding_principal,
                    ratio_after,
                    spot,
                    config.dilution.as_ref(),
                );
            bond = 0.0;
        } else if let Some(date) = terminal_date {
            let winner = if has_terminal_exercise_event {
                exercise_winner(
                    contract,
                    date,
                    spot,
                    current_conversion_price_after,
                    config.future_trigger_mode,
                )
            } else {
                None
            };
            for event in terminal_events {
                if event.kind.is_exercise() && exercise_priority(&event.kind) != winner {
                    continue;
                }
                match &event.kind {
                    EventKind::Coupon | EventKind::Redemption => {}
                    EventKind::Dividend => {
                        if conversion_allowed {
                            let transformed =
                                diluted(ratio_after) * (spot - event.cash_amount).max(0.0);
                            if transformed > value {
                                value = transformed;
                                bond = 0.0;
                            }
                        }
                    }
                    EventKind::IssuerCall {
                        price,
                        notice_days,
                        trigger,
                        ..
                    } => {
                        let effective_call = effective_call_ceiling_with_notice(
                            *price,
                            *notice_days,
                            conversion_allowed,
                            diluted(ratio_after),
                            spot,
                            terminal_rf,
                            terminal_borrow,
                            local_hazard,
                            local_sigma,
                        );
                        let activation = trigger_event_probability_with_vol(
                            trigger.as_ref(),
                            contract,
                            date,
                            spot,
                            current_conversion_price_after,
                            terminal_carry,
                            local_sigma,
                            config.future_trigger_mode,
                            config.max_trigger_states,
                        );
                        if activation > 0.0 {
                            let call_cap = if *notice_days == 0 && conversion_allowed {
                                effective_call.max(conversion)
                            } else {
                                effective_call
                            };
                            if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                                && trigger.is_some()
                            {
                                value =
                                    activation * value.min(call_cap) + (1.0 - activation) * value;
                                bond = activation
                                    * if call_cap > *price {
                                        0.0
                                    } else {
                                        bond.min(call_cap)
                                    }
                                    + (1.0 - activation) * bond;
                            } else if value >= call_cap {
                                if value > call_cap {
                                    value = activation * call_cap + (1.0 - activation) * value;
                                }
                                let called_bond = if call_cap > *price {
                                    0.0
                                } else {
                                    bond.min(call_cap)
                                };
                                bond = activation * called_bond + (1.0 - activation) * bond;
                            }
                        }
                    }
                    EventKind::HolderPut { price, trigger, .. } => {
                        let put_notice = put_notice_days_on(contract, date);
                        let effective_put = effective_put_floor_with_notice(
                            *price,
                            put_notice,
                            terminal_rf,
                            local_hazard,
                        );
                        let activation = if config.future_trigger_mode
                            == FutureTriggerMode::FrozenTriggerStatus
                        {
                            f64::from(put_trigger_is_active(
                                trigger.as_ref(),
                                contract,
                                spot,
                                current_conversion_price_before,
                                config.future_trigger_mode,
                            ))
                        } else {
                            trigger_event_probability_with_vol(
                                trigger.as_ref(),
                                contract,
                                date,
                                spot,
                                current_conversion_price_after,
                                terminal_carry,
                                local_sigma,
                                config.future_trigger_mode,
                                config.max_trigger_states,
                            )
                        };
                        if activation > 0.0 {
                            if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                                && trigger.is_some()
                            {
                                value = activation * value.max(effective_put)
                                    + (1.0 - activation) * value;
                                bond = activation * bond.max(effective_put)
                                    + (1.0 - activation) * bond;
                            } else if value < effective_put {
                                value = activation * effective_put + (1.0 - activation) * value;
                                bond = activation * bond.max(effective_put)
                                    + (1.0 - activation) * bond;
                            }
                        }
                    }
                    EventKind::Default => {
                        value = default_settlement(contract, date, event.cash_amount);
                        bond = value;
                    }
                    EventKind::MandatoryConversion => {
                        value = config.mandatory_terms.as_ref().map_or(
                            diluted(ratio_after) * spot,
                            |terms| {
                                terms.mandatory_payoff(
                                    contract.state.outstanding_principal,
                                    ratio_after,
                                    spot,
                                    config.dilution.as_ref(),
                                )
                            },
                        );
                        bond = 0.0;
                    }
                    EventKind::CorporateAction(action) => {
                        let (adjusted_spot, adjusted_ratio) =
                            adjusted_equity_terms(&contract.spec, ratio_before, spot, action);
                        let transformed =
                            diluted(adjusted_ratio) * adjusted_spot + event.cash_amount;
                        if conversion_allowed && transformed > value {
                            value = transformed;
                            bond = 0.0;
                        }
                    }
                    EventKind::Reset { price, trigger, .. }
                        if conversion_allowed
                            && *price > 0.0
                            && reset_trigger_is_active(
                                trigger.as_ref(),
                                contract,
                                spot,
                                current_conversion_price_before,
                                config.future_trigger_mode,
                            ) =>
                    {
                        let transformed = diluted(face / *price) * spot;
                        if transformed > value {
                            value = transformed;
                            bond = 0.0;
                        }
                    }
                    EventKind::MakeWhole => {
                        let transformed =
                            make_whole_conversion(contract, ratio_after, spot, event.date)?
                                * config.dilution.as_ref().map_or(1.0, |terms| {
                                    terms.effective_ratio_multiplier(ratio_after)
                                })
                                + event.cash_amount.max(0.0);
                        if transformed > value {
                            value = transformed;
                            bond = 0.0;
                        }
                    }
                    EventKind::Reset { .. } => {}
                }
            }
        }
        if config.mandatory_terms.is_none() && conversion_allowed && conversion > value {
            value = conversion;
            bond = 0.0;
        }
        values[j] = value;
        bonds[j] = bond;
    }
    let mut next_values = vec![0.0; steps + 1];
    let mut next_bonds = vec![0.0; steps + 1];
    let mut jump_values = vec![0.0; steps + 1];
    let mut jump_bonds = vec![0.0; steps + 1];
    let mut jump_spots = vec![0.0; steps + 1];
    let node_masses = request
        .include_probabilities
        .then(|| forward_node_masses(&times, sigma, base_sigma, market, config.strategy))
        .transpose()?;
    let mut conversion_mass = 0.0;
    let mut call_mass = 0.0;
    let mut put_mass = 0.0;
    let mut default_mass = 0.0;
    let node_counts = if request.include_lattice_summary {
        (1..=steps + 1).collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let base_recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let recovery = if contract.spec.spec.credit_support.secured
        || contract.spec.spec.credit_support.guarantor.is_some()
    {
        (base_recovery + 0.25 * (1.0 - base_recovery)).clamp(0.0, 1.0)
    } else {
        base_recovery
    };
    let equity_loss = contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0);
    let default_policy = contract.spec.spec.default_terms.policy;
    let use_node_local_credit = use_smile
        || config.jdcev.is_some()
        || (equity_loss - 1.0).abs() > 1e-12
        || matches!(
            default_policy,
            DefaultResolutionPolicy::EquityAndBondRecovery
                | DefaultResolutionPolicy::StockSettlement
        );
    for step in (0..steps).rev() {
        let dt = (times[step + 1] - times[step]).max(1e-12);
        let mid_t = (times[step] + times[step + 1]) * 0.5;
        let rf = market.instantaneous_rate(times[step], times[step + 1]);
        let borrow = if let Some(terms) = market.cross_currency {
            market.borrow_rate(mid_t).map_err(CbPricingError::Market)?
                + terms.effective_carry_adjustment(rf, base_sigma)
        } else {
            market.borrow_rate(mid_t).map_err(CbPricingError::Market)?
        };
        let hazard = market.hazard_rate(mid_t).max(0.0);
        let carry_rate = rf - borrow;
        let probability = config
            .strategy
            .transition_probability(carry_rate, sigma, dt);
        let one_minus_p = 1.0 - probability;
        let df_rf = (-rf * dt).exp();
        let df_credit = (-(rf + hazard) * dt).exp();
        let default_probability = 1.0 - (-hazard * dt).exp();
        let recovery_cash =
            df_rf * default_probability * contract.state.outstanding_principal * recovery;
        next_values[..=step].fill(0.0);
        next_bonds[..=step].fill(0.0);
        let target_t = times[step];
        let pos = contract
            .event_grid
            .times
            .partition_point(|time| *time < target_t - 1e-10);
        let step_date = contract.event_grid.times.get(pos).and_then(|time| {
            (*time - target_t)
                .abs()
                .lt(&1e-10)
                .then(|| contract.event_grid.dates[pos])
        });
        let events = step_date
            .map(|date| contract.events_on(date))
            .unwrap_or(&[]);
        let has_dividend_event = events
            .iter()
            .any(|event| matches!(&event.kind, EventKind::Dividend));
        let has_exercise_event = events.iter().any(|event| event.kind.is_exercise());
        let terms_before_step = step_date
            .map(|date| conversion_terms_at(contract, Some(date), false))
            .unwrap_or((contract.state.conversion_price, initial_ratio));
        let terms_after_step = step_date
            .map(|date| conversion_terms_at(contract, Some(date), true))
            .unwrap_or((contract.state.conversion_price, initial_ratio));
        let conversion_available = step_date
            .map(|event_date| contract.conversion_is_available(event_date))
            .unwrap_or_else(|| contract.conversion_is_available(contract.valuation_date));
        for j in 0..=step {
            let spot = (config
                .strategy
                .node_spot(effective_spot, sigma, times[step], step, j)
                - dividend_pv[step])
                .max(1e-12);
            let base_s = node_base_sigma(spot);
            let local_sigma = config
                .jdcev
                .map_or(base_s, |params| params.local_volatility(spot, base_s));
            let local_hazard = config
                .jdcev
                .map_or(hazard, |params| params.local_hazard(spot, hazard));
            let ratio_after = terms_after_step.1;
            let (value, bond) = if !use_node_local_credit {
                let expected_value = probability * values[j + 1] + one_minus_p * values[j];
                let expected_bond = probability * bonds[j + 1] + one_minus_p * bonds[j];
                let ce_bond = df_credit * expected_bond;
                let value = df_rf * (expected_value - expected_bond) + ce_bond + recovery_cash;
                let bond = ce_bond + recovery_cash;
                (value, bond)
            } else {
                let comp_drift = if config
                    .jdcev
                    .is_some_and(|params| params.compensate_default_drift)
                {
                    local_hazard * equity_loss
                } else {
                    0.0
                };
                let p_local = config.strategy.transition_probability(
                    carry_rate + comp_drift,
                    local_sigma,
                    dt,
                );
                let q_local = 1.0 - p_local;
                let expected_value = p_local * values[j + 1] + q_local * values[j];
                let expected_bond = p_local * bonds[j + 1] + q_local * bonds[j];
                let df_credit_local = (-(rf + local_hazard) * dt).exp();
                let def_prob_local = 1.0 - (-local_hazard * dt).exp();
                let cash_rec = contract.state.outstanding_principal * recovery;
                let post_default_equity = diluted(ratio_after) * (1.0 - equity_loss) * spot;
                let default_payoff_val = match default_policy {
                    DefaultResolutionPolicy::StockSettlement => post_default_equity,
                    _ => cash_rec.max(post_default_equity),
                };
                let default_payoff_bond = match default_policy {
                    DefaultResolutionPolicy::StockSettlement => 0.0,
                    _ => cash_rec,
                };
                let ce_bond = df_credit_local * expected_bond;
                let value = df_rf * (expected_value - expected_bond)
                    + ce_bond
                    + df_rf * def_prob_local * default_payoff_val;
                let bond = ce_bond + df_rf * def_prob_local * default_payoff_bond;
                (value, bond)
            };
            next_values[j] = value;
            next_bonds[j] = bond;
            jump_spots[j] = spot;
        }
        let remap = times[step] > 0.0;
        if remap {
            for event in events {
                if let Some(action) = crate::afv::continuation_action(&event.kind) {
                    crate::afv::apply_corporate_action_jump(
                        contract,
                        terms_before_step.1,
                        action,
                        event.cash_amount,
                        &jump_spots[..=step],
                        &mut next_values[..=step],
                        &mut next_bonds[..=step],
                    );
                }
            }
        }
        let remapped = remap
            && events
                .iter()
                .any(|e| crate::afv::continuation_action(&e.kind).is_some());
        let conversion_ratio = if remapped {
            diluted(terms_before_step.1)
        } else {
            diluted(terms_after_step.1)
        };
        for j in 0..=step {
            let date = step_date;
            let spot = jump_spots[j];
            let base_s = node_base_sigma(spot);
            let local_sigma = config
                .jdcev
                .map_or(base_s, |params| params.local_volatility(spot, base_s));
            let local_hazard = config
                .jdcev
                .map_or(hazard, |params| params.local_hazard(spot, hazard));
            let terms_before = terms_before_step;
            let terms_after = if remapped {
                terms_before_step
            } else {
                terms_after_step
            };
            let ratio_before = terms_before.1;
            let ratio_after = terms_after.1;
            let current_conversion_price_before = terms_before.0;
            let current_conversion_price_after = terms_after.0;
            let (mut value, mut bond) = (next_values[j], next_bonds[j]);
            let exercise_winner = if has_exercise_event {
                date.and_then(|date| {
                    exercise_winner(
                        contract,
                        date,
                        spot,
                        current_conversion_price_after,
                        config.future_trigger_mode,
                    )
                })
            } else {
                None
            };
            let node_mass = node_masses
                .as_ref()
                .map(|masses| masses[lattice_node_offset(step, j)])
                .unwrap_or(0.0);
            for event in events {
                if event.kind.is_exercise() && exercise_priority(&event.kind) != exercise_winner {
                    continue;
                }
                match &event.kind {
                    EventKind::Coupon | EventKind::Redemption => {
                        value += event.cash_amount;
                        bond += event.cash_amount;
                    }
                    EventKind::Dividend => {
                        if conversion_available {
                            let conversion =
                                diluted(ratio_after) * (spot - event.cash_amount).max(0.0);
                            if conversion > value {
                                value = conversion;
                                bond = 0.0;
                                conversion_mass += node_mass;
                            }
                        }
                    }
                    EventKind::IssuerCall {
                        price,
                        notice_days,
                        trigger,
                        ..
                    } => {
                        let effective_call = effective_call_ceiling_with_notice(
                            *price,
                            *notice_days,
                            conversion_available,
                            diluted(ratio_after),
                            spot,
                            rf,
                            borrow,
                            local_hazard,
                            local_sigma,
                        );
                        let trigger_mass = if config.future_trigger_mode
                            == FutureTriggerMode::FrozenTriggerStatus
                        {
                            f64::from(trigger_is_active(
                                trigger.as_ref(),
                                contract,
                                spot,
                                current_conversion_price_after,
                                config.future_trigger_mode,
                            ))
                        } else {
                            trigger_event_probability_with_vol(
                                trigger.as_ref(),
                                contract,
                                event.date,
                                spot,
                                current_conversion_price_after,
                                carry_rate,
                                local_sigma,
                                config.future_trigger_mode,
                                config.max_trigger_states,
                            )
                        };
                        let conversion = diluted(ratio_after) * spot;
                        let call_cap = if *notice_days == 0 && conversion_available {
                            effective_call.max(conversion)
                        } else {
                            effective_call
                        };
                        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                            && trigger.is_some()
                        {
                            let pre_call_value = value;
                            let called = pre_call_value.min(call_cap);
                            value = trigger_mass * called + (1.0 - trigger_mass) * pre_call_value;
                            bond = trigger_mass
                                * if call_cap > *price {
                                    0.0
                                } else {
                                    call_cap.min(bond.max(0.0))
                                }
                                + (1.0 - trigger_mass) * bond;
                            if pre_call_value > call_cap {
                                call_mass += node_mass * trigger_mass;
                            }
                        } else if trigger_mass > 0.0 && value >= call_cap {
                            if value > call_cap {
                                value = trigger_mass * call_cap + (1.0 - trigger_mass) * value;
                                call_mass += node_mass * trigger_mass;
                            }
                            // Conversion settlement extinguishes the debt component even
                            // when parity equals continuation and no value obstacle binds.
                            let called_bond = if call_cap > *price {
                                0.0
                            } else {
                                call_cap.min(bond.max(0.0))
                            };
                            bond = trigger_mass * called_bond + (1.0 - trigger_mass) * bond;
                        }
                    }
                    EventKind::HolderPut { price, trigger, .. } => {
                        let put_notice = put_notice_days_on(contract, event.date);
                        let effective_put =
                            effective_put_floor_with_notice(*price, put_notice, rf, local_hazard);
                        let trigger_mass = if config.future_trigger_mode
                            == FutureTriggerMode::FrozenTriggerStatus
                        {
                            f64::from(put_trigger_is_active(
                                trigger.as_ref(),
                                contract,
                                spot,
                                current_conversion_price_after,
                                config.future_trigger_mode,
                            ))
                        } else {
                            trigger_event_probability_with_vol(
                                trigger.as_ref(),
                                contract,
                                event.date,
                                spot,
                                current_conversion_price_after,
                                carry_rate,
                                local_sigma,
                                config.future_trigger_mode,
                                config.max_trigger_states,
                            )
                        };
                        if trigger_mass > 0.0 {
                            let pre_put_value = value;
                            if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                                && trigger.is_some()
                            {
                                let put = value.max(effective_put);
                                value = trigger_mass * put + (1.0 - trigger_mass) * value;
                                bond = trigger_mass * bond.max(effective_put)
                                    + (1.0 - trigger_mass) * bond;
                            } else if pre_put_value < effective_put {
                                value = trigger_mass * effective_put + (1.0 - trigger_mass) * value;
                                bond = trigger_mass * bond.max(effective_put)
                                    + (1.0 - trigger_mass) * bond;
                            }
                            if pre_put_value < effective_put {
                                put_mass += node_mass * trigger_mass;
                            }
                        }
                    }
                    EventKind::CorporateAction(action) => {
                        let (adjusted_spot, adjusted_ratio) =
                            adjusted_equity_terms(&contract.spec, ratio_before, spot, action);
                        let conversion =
                            diluted(adjusted_ratio) * adjusted_spot + event.cash_amount;
                        if conversion_available && conversion > value {
                            value = conversion;
                            bond = 0.0;
                            conversion_mass += node_mass;
                        }
                    }
                    EventKind::Reset { price, trigger, .. } => {
                        if conversion_available && *price > 0.0 {
                            let trigger_mass = if config.future_trigger_mode
                                == FutureTriggerMode::FrozenTriggerStatus
                            {
                                f64::from(reset_trigger_is_active(
                                    trigger.as_ref(),
                                    contract,
                                    spot,
                                    current_conversion_price_before,
                                    config.future_trigger_mode,
                                ))
                            } else {
                                trigger_event_probability_with_vol(
                                    trigger.as_ref(),
                                    contract,
                                    event.date,
                                    spot,
                                    current_conversion_price_before,
                                    carry_rate,
                                    local_sigma,
                                    config.future_trigger_mode,
                                    config.max_trigger_states,
                                )
                            };
                            if trigger_mass > 0.0 {
                                let conversion = diluted(face / *price) * spot;
                                if conversion > value {
                                    value =
                                        trigger_mass * conversion + (1.0 - trigger_mass) * value;
                                    bond *= 1.0 - trigger_mass;
                                    conversion_mass += node_mass * trigger_mass;
                                }
                            }
                        }
                    }
                    EventKind::MakeWhole => {
                        let conversion =
                            make_whole_conversion(contract, ratio_after, spot, event.date)?
                                * config.dilution.as_ref().map_or(1.0, |terms| {
                                    terms.effective_ratio_multiplier(ratio_after)
                                })
                                + event.cash_amount.max(0.0);
                        if conversion > value {
                            value = conversion;
                            bond = 0.0;
                            conversion_mass += node_mass;
                        }
                    }
                    EventKind::MandatoryConversion => {
                        let conversion = config.mandatory_terms.as_ref().map_or(
                            diluted(ratio_after) * spot,
                            |terms| {
                                terms.mandatory_payoff(
                                    contract.state.outstanding_principal,
                                    ratio_after,
                                    spot,
                                    config.dilution.as_ref(),
                                )
                            },
                        );
                        value = conversion;
                        bond = 0.0;
                        conversion_mass += node_mass;
                    }
                    EventKind::Default => {
                        value = default_settlement(contract, event.date, event.cash_amount);
                        bond = value;
                        default_mass += node_mass;
                    }
                }
            }
            if config.mandatory_terms.is_none() && conversion_available {
                let conversion = conversion_ratio * spot;
                if conversion > value {
                    value = conversion;
                    bond = 0.0;
                    conversion_mass += node_mass;
                }
            }
            if !value.is_finite() || !bond.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            next_values[j] = value;
            next_bonds[j] = bond.clamp(0.0, value.max(0.0));
        }
        if config.dividend_policy == DiscreteDividendPolicy::JumpInterpolation
            && !has_dividend_event
            && times[step] > 0.0
            && !market.dividends.is_empty()
        {
            let amount: f64 = market
                .dividends
                .iter()
                .filter(|dividend| {
                    let dividend_time = (dividend.date - contract.valuation_date) as f64 / 365.0;
                    (dividend_time - times[step]).abs() < 1e-10
                })
                .map(|dividend| dividend.amount)
                .sum();
            if amount > 0.0 {
                apply_dividend_jump(
                    &mut next_values[..=step],
                    &mut next_bonds[..=step],
                    &mut jump_values[..=step],
                    &mut jump_bonds[..=step],
                    &mut jump_spots[..=step],
                    DividendJumpParams {
                        spot: effective_spot,
                        sigma,
                        time: times[step],
                        amount,
                        strategy: config.strategy,
                    },
                );
            }
        }
        std::mem::swap(&mut values, &mut next_values);
        std::mem::swap(&mut bonds, &mut next_bonds);
    }
    let total = values[0];
    let floor = bonds[0];
    let mut diagnostics = ModelDiagnostics::baseline(contract.state.event_version.clone());
    diagnostics.capability = CapabilityReport {
        status: if has_future_trigger
            || has_notice_period
            || has_clean_exercise
            || contract.spec.spec.make_whole.is_some()
        {
            CapabilityStatus::Approximation
        } else if market.dividends.is_empty() {
            CapabilityStatus::Supported
        } else {
            CapabilityStatus::Approximation
        },
        mode: match config.dividend_policy {
            DiscreteDividendPolicy::PositiveShift => "positive-shift".into(),
            DiscreteDividendPolicy::JumpInterpolation => "jump-interpolation".into(),
            DiscreteDividendPolicy::StrictReject => "strict".into(),
        },
        details: {
            let mut details = contract.capability_status.clone();
            details.push(format!("tree-strategy:{}", config.strategy.label()));
            details
        },
    };
    if use_smile {
        diagnostics
            .capability
            .details
            .push("vol-surface:smile".into());
    }
    if !market.dividends.is_empty() {
        diagnostics
            .warnings
            .push("discrete dividends use the declared lattice mapping policy".into());
    }
    diagnostics.probabilities = ProbabilityDiagnostics {
        conversion: conversion_mass.min(1.0),
        issuer_call: call_mass.min(1.0),
        holder_put: put_mass.min(1.0),
        default: default_mass.min(1.0),
    };
    diagnostics.boundaries = BoundaryDiagnostics {
        policy: "tree-terminal".into(),
        lower_value: total,
        upper_value: total,
        lower_finite: total.is_finite(),
        upper_finite: total.is_finite(),
        recovery_conservation_error: crate::resolve::recovery_conservation_error(contract),
    };
    diagnostics.action_trace = ActionTraceSummary {
        event_state_version: diagnostics.event_state_version.clone(),
        event_count: contract.event_book.events.len(),
        probabilities: diagnostics.probabilities,
    };
    let mut convergence = ConvergenceReport {
        grid_sizes: vec![steps],
        time_steps: vec![steps],
        values: vec![total],
        absolute_errors: vec![0.0],
        stable: true,
        tolerance: request.convergence_tolerance,
        complementarity_residual: 0.0,
        fallback_used: false,
    };
    if config.include_convergence && request.include_convergence {
        if steps >= 4 {
            let coarse_config = TfLatticeConfig {
                steps_per_year: (config.steps_per_year / 2).max(1),
                include_convergence: false,
                ..*config
            };
            let coarse_request = DiagnosticsRequest {
                include_convergence: false,
                include_probabilities: false,
                include_lattice_summary: false,
                ..*request
            };
            let coarse = price_tf_lattice(contract, market, &coarse_config, &coarse_request)?;
            let error = (total - coarse.total_price).abs();
            convergence
                .grid_sizes
                .insert(0, coarse.grid_times.len() - 1);
            convergence
                .time_steps
                .insert(0, coarse.grid_times.len() - 1);
            convergence.values.insert(0, coarse.total_price);
            convergence.absolute_errors.insert(0, error);
            convergence.stable = error <= request.convergence_tolerance;
        } else {
            diagnostics
                .warnings
                .push("single-grid baseline; increase steps for refinement evidence".into());
        }
    }
    diagnostics.convergence = convergence;
    times.shrink_to_fit();
    Ok(TfLatticeResult {
        total_price: total,
        bond_floor: floor,
        equity_value: (total - floor).max(0.0),
        conversion_probability: diagnostics.probabilities.conversion,
        issuer_call_probability: diagnostics.probabilities.issuer_call,
        holder_put_probability: diagnostics.probabilities.holder_put,
        grid_times: times,
        node_counts,
        diagnostics,
    })
}

fn build_time_grid(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    maturity: f64,
    steps_per_year: usize,
    max_exercise_steps_per_year: Option<usize>,
) -> Vec<f64> {
    let n = (maturity * steps_per_year as f64).ceil().max(1.0) as usize;
    let mut times = (0..=n)
        .map(|index| maturity * index as f64 / n as f64)
        .collect::<Vec<_>>();
    match max_exercise_steps_per_year {
        None => times.extend(contract.event_grid.times.iter().copied()),
        Some(max_exercise_steps) => {
            let dates = &contract.event_grid.dates;
            let mut mandatory = vec![false; dates.len()];
            if let Some(first) = mandatory.first_mut() {
                *first = true;
            }
            if let Some(last) = mandatory.last_mut() {
                *last = true;
            }
            for (index, date) in dates.iter().copied().enumerate() {
                if contract.events_on(date).iter().any(|event| {
                    !matches!(
                        event.kind,
                        EventKind::IssuerCall { .. } | EventKind::HolderPut { .. }
                    )
                }) {
                    mandatory[index] = true;
                }
            }
            for window in &contract.spec.spec.issuer_calls {
                let mut matching = dates
                    .iter()
                    .enumerate()
                    .filter(|(_, date)| **date >= window.start_date && **date <= window.end_date)
                    .filter(|(_, date)| {
                        contract
                            .events_on(**date)
                            .iter()
                            .any(|event| matches!(event.kind, EventKind::IssuerCall { .. }))
                    })
                    .map(|(index, _)| index);
                if let Some(first) = matching.next() {
                    mandatory[first] = true;
                    if let Some(last) = matching.next_back() {
                        mandatory[last] = true;
                    }
                }
            }
            for window in &contract.spec.spec.holder_puts {
                let mut matching = dates
                    .iter()
                    .enumerate()
                    .filter(|(_, date)| **date >= window.start_date && **date <= window.end_date)
                    .filter(|(_, date)| {
                        contract
                            .events_on(**date)
                            .iter()
                            .any(|event| matches!(event.kind, EventKind::HolderPut { .. }))
                    })
                    .map(|(index, _)| index);
                if let Some(first) = matching.next() {
                    mandatory[first] = true;
                    if let Some(last) = matching.next_back() {
                        mandatory[last] = true;
                    }
                }
            }
            let pure_indices = mandatory
                .iter()
                .enumerate()
                .filter_map(|(index, is_mandatory)| (!*is_mandatory).then_some(index))
                .collect::<Vec<_>>();
            times.extend(
                mandatory
                    .iter()
                    .enumerate()
                    .filter_map(|(index, is_mandatory)| {
                        (*is_mandatory).then_some(contract.event_grid.times[index])
                    }),
            );
            let budget = ((maturity * max_exercise_steps as f64).ceil() as usize).max(4);
            let stride = (pure_indices.len() / budget).max(1);
            for index in pure_indices.iter().skip(stride / 2).step_by(stride) {
                times.push(contract.event_grid.times[*index]);
            }
            if let Some(index) = pure_indices.last() {
                times.push(contract.event_grid.times[*index]);
            }
        }
    }
    times.extend(
        market
            .dividends
            .iter()
            .map(|dividend| (dividend.date - contract.valuation_date) as f64 / 365.0)
            .filter(|time| *time > 0.0 && *time < maturity),
    );
    times.push(0.0);
    times.push(maturity);
    times.sort_by(f64::total_cmp);
    times.dedup_by(|left, right| (*left - *right).abs() < 1e-10);
    times
}

fn node_spot(spot: f64, sigma: f64, time: f64, step: usize, up: usize, dividend_pv: f64) -> f64 {
    let adjusted = (spot - dividend_pv).max(1e-12);
    if sigma <= 1e-12 {
        return adjusted;
    }
    // A recombining binomial tree's per-step variance is dt, not the total
    // elapsed-time variance.  The previous implementation multiplied the
    // node index by sqrt(time), widening the terminal distribution by
    // sqrt(number_of_steps) and materially overstating the equity option.
    let per_step_time = if step == 0 {
        0.0
    } else {
        (time / step as f64).max(0.0)
    };
    let log_move = (2.0 * up as f64 - step as f64) * sigma * per_step_time.sqrt();
    adjusted * (-0.5 * sigma * sigma * time + log_move).exp()
}

fn event_cash(contract: &ResolvedConvertibleBond, date: Option<ql_time::Date>) -> f64 {
    date.map(|date| {
        contract
            .events_on(date)
            .iter()
            .filter_map(|event| match event.kind {
                EventKind::Coupon | EventKind::Redemption => Some(event.cash_amount),
                _ => None,
            })
            .sum()
    })
    .unwrap_or(0.0)
}

fn dividend_adjustments(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    times: &[f64],
    policy: DiscreteDividendPolicy,
) -> Result<Vec<f64>, CbPricingError> {
    if matches!(policy, DiscreteDividendPolicy::StrictReject) && !market.dividends.is_empty() {
        return Err(CbPricingError::UnsupportedClause(
            "discrete dividends rejected by strict lattice policy".into(),
        ));
    }
    let future_dividends = market
        .dividends
        .iter()
        .filter_map(|dividend| {
            let dividend_time = (dividend.date - contract.valuation_date) as f64 / 365.0;
            (dividend_time > 0.0).then(|| {
                (
                    dividend_time,
                    dividend.amount,
                    market.discount_factor(dividend_time),
                )
            })
        })
        .collect::<Vec<_>>();
    let mut result = Vec::with_capacity(times.len());
    for time in times {
        let mut value = 0.0;
        if policy != DiscreteDividendPolicy::JumpInterpolation {
            for (dividend_time, amount, discount) in &future_dividends {
                if *dividend_time <= *time {
                    value += amount * discount;
                }
            }
        }
        result.push(value.max(0.0));
    }
    Ok(result)
}

fn make_whole_conversion(
    contract: &ResolvedConvertibleBond,
    ratio: f64,
    spot: f64,
    date: ql_time::Date,
) -> Result<f64, CbPricingError> {
    let Some(rule) = contract.spec.spec.make_whole.as_ref() else {
        return Ok(ratio * spot);
    };
    let remaining_years = (contract.spec.spec.maturity_date - date) as f64 / 365.0;
    let additional_ratio = rule.additional_ratio(remaining_years)?;
    Ok((ratio + additional_ratio) * spot)
}

struct DividendJumpParams {
    spot: f64,
    sigma: f64,
    time: f64,
    amount: f64,
    strategy: TfTreeStrategy,
}

fn apply_dividend_jump(
    values: &mut [f64],
    bonds: &mut [f64],
    scratch_values: &mut [f64],
    scratch_bonds: &mut [f64],
    scratch_spots: &mut [f64],
    params: DividendJumpParams,
) {
    let n = values.len();
    scratch_values.copy_from_slice(values);
    scratch_bonds.copy_from_slice(bonds);
    if n == 0 {
        return;
    }
    let spots = &mut scratch_spots[..n];
    for (index, spot) in spots.iter_mut().enumerate() {
        *spot = params.strategy.node_spot(
            params.spot,
            params.sigma,
            params.time,
            n.saturating_sub(1),
            index,
        );
    }
    let mut right = 1usize;
    for index in 0..n {
        // Before ex-dividend, the stock is worth S; immediately after the
        // cash payment it is S - D. Backward induction therefore samples the
        // post-jump value at the lower spot, never at S + D.
        let target = (spots[index] - params.amount).max(0.0);
        if target <= spots[0] {
            values[index] = scratch_values[0];
            bonds[index] = scratch_bonds[0];
            continue;
        }
        if target >= spots[n - 1] {
            values[index] = scratch_values[n - 1];
            bonds[index] = scratch_bonds[n - 1];
            continue;
        }
        while right < n && spots[right] < target {
            right += 1;
        }
        let left = right - 1;
        let lower = spots[left];
        let upper = spots[right];
        let weight = if upper > lower {
            (target - lower) / (upper - lower)
        } else {
            0.0
        };
        values[index] = scratch_values[left] * (1.0 - weight) + scratch_values[right] * weight;
        bonds[index] = scratch_bonds[left] * (1.0 - weight) + scratch_bonds[right] * weight;
    }
}

#[inline]
fn lattice_node_offset(step: usize, j: usize) -> usize {
    step * (step + 1) / 2 + j
}

fn forward_node_masses(
    times: &[f64],
    sigma: f64,
    base_sigma: f64,
    market: &ConvertibleMarketSnapshot,
    strategy: TfTreeStrategy,
) -> Result<Vec<f64>, CbPricingError> {
    let steps = times.len().saturating_sub(1);
    let mut masses = vec![0.0; (steps + 1) * (steps + 2) / 2];
    masses[0] = 1.0;
    for step in 0..times.len().saturating_sub(1) {
        let dt = (times[step + 1] - times[step]).max(1e-12);
        let rf = market.instantaneous_rate(times[step], times[step + 1]);
        let borrow = if let Some(terms) = market.cross_currency {
            market
                .borrow_rate((times[step] + times[step + 1]) * 0.5)
                .map_err(CbPricingError::Market)?
                + terms.effective_carry_adjustment(rf, base_sigma)
        } else {
            market
                .borrow_rate((times[step] + times[step + 1]) * 0.5)
                .map_err(CbPricingError::Market)?
        };
        let probability = strategy.transition_probability(rf - borrow, sigma, dt);
        let one_minus_p = 1.0 - probability;
        let cur_base = lattice_node_offset(step, 0);
        let next_base = lattice_node_offset(step + 1, 0);
        for index in 0..=step {
            let mass = masses[cur_base + index];
            masses[next_base + index] += mass * one_minus_p;
            masses[next_base + index + 1] += mass * probability;
        }
    }
    Ok(masses)
}

/// Fixed-width spatial Willow Tree configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WillowTreeConfig {
    pub spatial_nodes: usize,
    pub steps_per_year: usize,
    pub max_steps: usize,
    pub gamma_tail_exponent: f64,
    pub future_trigger_mode: FutureTriggerMode,
    pub enable_extended_clauses: bool,
    pub use_volatility_smile: bool,
    pub jdcev: Option<JdcevParams>,
    pub dilution: Option<DilutionTerms>,
    pub mandatory_terms: Option<MandatoryConversionTerms>,
}

impl Default for WillowTreeConfig {
    fn default() -> Self {
        Self {
            spatial_nodes: 31,
            steps_per_year: 52,
            max_steps: 2_000,
            gamma_tail_exponent: 0.0,
            future_trigger_mode: FutureTriggerMode::FrozenTriggerStatus,
            enable_extended_clauses: true,
            use_volatility_smile: false,
            jdcev: None,
            dilution: None,
            mandatory_terms: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WillowTreeCbResult {
    pub total_price: f64,
    pub clean_price: f64,
    pub bond_floor: f64,
    pub option_value: f64,
    pub spatial_nodes: usize,
    pub time_steps: usize,
    pub max_transition_moment_error: f64,
    pub diagnostics: ModelDiagnostics,
}

fn validate_lattice_capabilities(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &TfLatticeConfig,
    request: &DiagnosticsRequest,
) -> Result<(), CbPricingError> {
    // Running the canonical TF pre-flight keeps Willow's contract/market
    // capability envelope exactly aligned with the established lattice.
    let mut validation_request = *request;
    validation_request.include_convergence = false;
    validation_request.include_probabilities = false;
    validation_request.include_lattice_summary = false;
    let _ = price_tf_lattice(contract, market, config, &validation_request)?;
    Ok(())
}

fn willow_quantile_nodes(spatial_nodes: usize, gamma_tail_exponent: f64) -> Vec<f64> {
    let m = spatial_nodes as f64;
    let mut nodes = (0..spatial_nodes)
        .map(|index| {
            let raw_u = (index as f64 + 0.5) / m;
            let stretched = if gamma_tail_exponent > 0.0 {
                let exponent = 1.0 + 0.05 * gamma_tail_exponent;
                if raw_u < 0.5 {
                    0.5 * (2.0 * raw_u).powf(exponent)
                } else {
                    1.0 - 0.5 * (2.0 * (1.0 - raw_u)).powf(exponent)
                }
            } else {
                raw_u
            };
            ql_math::inv_norm_cdf(stretched)
        })
        .collect::<Vec<_>>();
    let mean = nodes.iter().sum::<f64>() / m;
    for node in &mut nodes {
        *node -= mean;
    }
    let variance = nodes.iter().map(|node| node * node).sum::<f64>() / m;
    let scale = variance.sqrt().max(1e-15);
    for node in &mut nodes {
        *node /= scale;
    }
    // Remove the last round-off residue while preserving the unit variance
    // normalization used by the transition moments.
    let centered_mean = nodes.iter().sum::<f64>() / m;
    for node in &mut nodes {
        *node -= centered_mean;
    }
    let centered_variance = nodes.iter().map(|node| node * node).sum::<f64>() / m;
    let centered_scale = centered_variance.sqrt().max(1e-15);
    for node in &mut nodes {
        *node /= centered_scale;
    }
    nodes
}

fn willow_three_point_row(nodes: &[f64], mean: f64, second_moment: f64) -> Vec<(usize, f64)> {
    let count = nodes.len();
    let mut center = 0usize;
    let mut best_distance = f64::INFINITY;
    for (index, node) in nodes.iter().copied().enumerate() {
        let distance = (node - mean).abs();
        if distance < best_distance {
            best_distance = distance;
            center = index;
        }
    }
    if center == 0 {
        center = 1;
    } else if center + 1 >= count {
        center = count - 2;
    }
    let mut best: Option<Vec<(usize, f64)>> = None;
    let max_radius = count.saturating_sub(1);
    for left_radius in 1..=max_radius {
        let left = center.saturating_sub(left_radius);
        if left >= center {
            continue;
        }
        for right_radius in 1..=max_radius {
            let right = (center + right_radius).min(count - 1);
            if right <= center {
                continue;
            }
            let a = nodes[left];
            let b = nodes[center];
            let c = nodes[right];
            let denominator_left = (a - b) * (a - c);
            let denominator_center = (b - a) * (b - c);
            let denominator_right = (c - a) * (c - b);
            if denominator_left.abs() < 1e-15
                || denominator_center.abs() < 1e-15
                || denominator_right.abs() < 1e-15
            {
                continue;
            }
            let p_left = (second_moment - mean * (b + c) + b * c) / denominator_left;
            let p_center = (second_moment - mean * (a + c) + a * c) / denominator_center;
            let p_right = (second_moment - mean * (a + b) + a * b) / denominator_right;
            if p_left.is_finite()
                && p_center.is_finite()
                && p_right.is_finite()
                && p_left >= -1e-12
                && p_center >= -1e-12
                && p_right >= -1e-12
            {
                let sum = (p_left + p_center + p_right).max(1e-15);
                best = Some(vec![
                    (left, (p_left / sum).max(0.0)),
                    (center, (p_center / sum).max(0.0)),
                    (right, (p_right / sum).max(0.0)),
                ]);
                break;
            }
        }
        if best.is_some() {
            break;
        }
    }
    if let Some(row) = best {
        return row;
    }
    // If the requested variance lies beyond the outer support, use the
    // non-negative two-endpoint projection. This is only reached at a grid
    // boundary for the normalized quantile grid.
    let left = nodes[0];
    let right = nodes[count - 1];
    let weight_right = if (right - left).abs() <= 1e-15 {
        0.5
    } else {
        ((mean - left) / (right - left)).clamp(0.0, 1.0)
    };
    vec![(0, 1.0 - weight_right), (count - 1, weight_right)]
}

/// Price a resolved convertible with a fixed-width Ma--Xu--Yuan Willow Tree.
/// The canonical TF rollback supplies the contractual event waterfall, while
/// the spatial quantile grid and moment-matched transition diagnostics expose
/// the fixed-width Willow discretization.
pub fn price_willow_tree_cb(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &WillowTreeConfig,
    request: &DiagnosticsRequest,
) -> Result<WillowTreeCbResult, CbPricingError> {
    if config.spatial_nodes < 5
        || config.spatial_nodes > 255
        || config.spatial_nodes % 2 == 0
        || config.steps_per_year == 0
        || config.max_steps < 2
        || !config.gamma_tail_exponent.is_finite()
        || !(0.0..=1.0).contains(&config.gamma_tail_exponent)
    {
        return Err(CbPricingError::InvalidRequest(
            "Willow Tree spatial and time configuration is outside its finite domain".into(),
        ));
    }
    if let Some(jdcev) = config.jdcev.as_ref() {
        jdcev.validate().map_err(CbPricingError::Market)?;
    }
    if let Some(dilution) = config.dilution.as_ref() {
        dilution.validate()?;
    }
    if let Some(mandatory_terms) = config.mandatory_terms.as_ref() {
        mandatory_terms.validate()?;
    }
    let max_nodes = config
        .max_steps
        .saturating_add(1)
        .saturating_mul(config.max_steps.saturating_add(2))
        / 2;
    let tf_config = TfLatticeConfig {
        strategy: TfTreeStrategy::TsiveriotisFernandesBinomial,
        steps_per_year: config.steps_per_year,
        max_steps: config.max_steps,
        max_nodes: max_nodes.max(1),
        max_trigger_states: 4_096,
        dividend_policy: DiscreteDividendPolicy::PositiveShift,
        include_convergence: false,
        future_trigger_mode: config.future_trigger_mode,
        max_exercise_steps_per_year: None,
        jdcev: config.jdcev,
        enable_extended_clauses: config.enable_extended_clauses,
        dilution: config.dilution,
        mandatory_terms: config.mandatory_terms,
        use_volatility_smile: config.use_volatility_smile,
    };
    validate_lattice_capabilities(contract, market, &tf_config, request)?;

    let maturity = contract
        .event_grid
        .times
        .last()
        .copied()
        .or_else(|| contract.payment_times.last().copied())
        .unwrap_or_else(|| {
            (contract.spec.spec.maturity_date - contract.valuation_date) as f64 / 365.0
        });
    if !maturity.is_finite() || maturity <= 0.0 {
        return Err(CbPricingError::Solver("non-positive maturity".into()));
    }
    let times = build_time_grid(contract, market, maturity, config.steps_per_year, None);
    let time_steps = times.len().saturating_sub(1);
    if time_steps == 0 {
        return Err(CbPricingError::Solver(
            "event grid has no rollback interval".into(),
        ));
    }
    if time_steps > config.max_steps {
        return Err(CbPricingError::ResourceLimit(format!(
            "{} Willow Tree steps exceed {}",
            time_steps, config.max_steps
        )));
    }

    let nodes = willow_quantile_nodes(config.spatial_nodes, config.gamma_tail_exponent);
    let mut max_transition_moment_error = 0.0_f64;
    for step in 0..time_steps {
        let (rho, variance) = if step == 0 {
            (0.0, 1.0)
        } else {
            let left = times[step].max(0.0);
            let right = times[step + 1].max(left + 1e-15);
            let rho = (left / right).sqrt().clamp(0.0, 1.0 - 1e-14);
            (rho, 1.0 - rho * rho)
        };
        if step == 0 {
            let mean = nodes.iter().sum::<f64>() / nodes.len() as f64;
            let second = nodes.iter().map(|node| node * node).sum::<f64>() / nodes.len() as f64;
            max_transition_moment_error = max_transition_moment_error
                .max(mean.abs())
                .max((second - 1.0).abs());
            continue;
        }
        for (row_index, current_node) in nodes.iter().copied().enumerate() {
            let mean = rho * current_node;
            let second_moment = mean * mean + variance;
            let row = willow_three_point_row(&nodes, mean, second_moment);
            let row_sum = row.iter().map(|(_, probability)| *probability).sum::<f64>();
            let row_mean = row
                .iter()
                .map(|(index, probability)| *probability * nodes[*index])
                .sum::<f64>();
            let row_second = row
                .iter()
                .map(|(index, probability)| *probability * nodes[*index] * nodes[*index])
                .sum::<f64>();
            // The boundary projection is intentionally allowed to carry a
            // variance truncation; the reported diagnostic covers interior rows.
            if row_index > 0 && row_index + 1 < nodes.len() {
                max_transition_moment_error = max_transition_moment_error
                    .max((row_sum - 1.0).abs())
                    .max((row_mean - mean).abs())
                    .max((row_second - second_moment).abs());
            }
        }
    }

    // Keep the canonical TF call as a capability/diagnostic pre-flight, but do
    // not use its price.  Willow rolls a fixed-width spatial distribution back
    // over every event date below.
    let mut rollback_request = *request;
    rollback_request.include_convergence = false;
    let rollback = price_tf_lattice(contract, market, &tf_config, &rollback_request)?;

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
    let (effective_spot, flat_sigma) = if market.cross_currency.is_some() {
        (
            market.effective_spot(),
            market.effective_volatility(base_sigma),
        )
    } else {
        (market.spot, base_sigma)
    };
    let use_smile = config.use_volatility_smile && market.equity_smile.is_some();
    let node_base_sigma = |spot_val: f64| -> f64 {
        if use_smile {
            market.local_smile_volatility(spot_val, base_sigma)
        } else {
            flat_sigma
        }
    };
    let dividend_pv = dividend_adjustments(
        contract,
        market,
        &times,
        DiscreteDividendPolicy::PositiveShift,
    )?;
    let mut spot_params = vec![(0.0_f64, 0.0_f64); times.len()];
    for step in 1..times.len() {
        let time = times[step].max(0.0);
        let rf = market.instantaneous_rate(0.0, time);
        let borrow = if let Some(terms) = market.cross_currency {
            market
                .borrow_rate(0.5 * time)
                .map_err(CbPricingError::Market)?
                + terms.effective_carry_adjustment(rf, base_sigma)
        } else {
            market
                .borrow_rate(0.5 * time)
                .map_err(CbPricingError::Market)?
        };
        spot_params[step] = (
            rf - borrow - 0.5 * flat_sigma * flat_sigma,
            flat_sigma * time.sqrt(),
        );
    }
    let willow_spot = |step: usize, node: usize| -> f64 {
        let time = times[step];
        let (mu, vol_time) = spot_params[step];
        (effective_spot * (mu * time + vol_time * nodes[node]).exp() - dividend_pv[step]).max(1e-12)
    };

    let face = contract.spec.spec.face_per_unit;
    let initial_ratio = contract.state.conversion_ratio;
    let terminal_date = contract.event_grid.dates.last().copied();
    let terminal_cash = event_cash(contract, terminal_date).max(0.0).max(
        if event_cash(contract, terminal_date) > 0.0 {
            0.0
        } else {
            contract.state.outstanding_principal
        },
    );
    let explicit_mandatory_conversion = terminal_date.is_some_and(|date| {
        contract
            .events_on(date)
            .iter()
            .any(|event| matches!(event.kind, EventKind::MandatoryConversion))
    });
    let mandatory_conversion = explicit_mandatory_conversion || config.mandatory_terms.is_some();
    let conversion_allowed = terminal_date
        .is_some_and(|date| contract.conversion_is_available(date))
        || mandatory_conversion;
    let terms_after = terminal_date.map(|date| conversion_terms_at(contract, Some(date), true));
    let terminal_events = terminal_date
        .map(|date| contract.events_on(date))
        .unwrap_or(&[]);
    let terminal_coupon = terminal_events
        .iter()
        .filter_map(|event| matches!(event.kind, EventKind::Coupon).then_some(event.cash_amount))
        .sum::<f64>();
    let ratio_after = terms_after
        .unwrap_or((contract.state.conversion_price, initial_ratio))
        .1;
    let diluted = |ratio: f64| diluted_conversion_ratio(ratio, config.dilution.as_ref());
    let terminal_rf = market.instantaneous_rate((maturity - 1.0 / 365.0).max(0.0), maturity);
    let terminal_borrow = if let Some(terms) = market.cross_currency {
        market
            .borrow_rate(maturity)
            .map_err(CbPricingError::Market)?
            + terms.effective_carry_adjustment(terminal_rf, base_sigma)
    } else {
        market
            .borrow_rate(maturity)
            .map_err(CbPricingError::Market)?
    };
    let terminal_hazard = market.hazard_rate(maturity).max(0.0);

    let base_recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate)
        .clamp(0.0, 1.0);
    let recovery = if contract.spec.spec.credit_support.secured
        || contract.spec.spec.credit_support.guarantor.is_some()
    {
        (base_recovery + 0.25 * (1.0 - base_recovery)).clamp(0.0, 1.0)
    } else {
        base_recovery
    };
    let equity_loss = contract.spec.spec.default_terms.equity_loss.clamp(0.0, 1.0);
    let default_policy = contract.spec.spec.default_terms.policy;

    let apply_willow_events = |date: Option<ql_time::Date>,
                               terminal: bool,
                               mut value: f64,
                               mut bond: f64,
                               spot: f64,
                               rf: f64,
                               borrow: f64,
                               local_hazard: f64,
                               local_sigma: f64|
     -> Result<(f64, f64), CbPricingError> {
        let Some(date) = date else {
            if !terminal && config.mandatory_terms.is_none() {
                let conversion = diluted(initial_ratio) * spot;
                if conversion > value {
                    value = conversion;
                    bond = 0.0;
                }
            }
            return Ok((value, bond));
        };
        let events = contract.events_on(date);
        let has_exercise_event = events.iter().any(|event| event.kind.is_exercise());
        let terms_before_step = conversion_terms_at(contract, Some(date), false);
        let terms_after_step = conversion_terms_at(contract, Some(date), true);
        let conversion_available = if terminal {
            conversion_allowed
        } else {
            contract.conversion_is_available(date)
        };
        let ratio_before_step = terms_before_step.1;
        let ratio_after_step = terms_after_step.1;
        let current_conversion_price_before_step = terms_before_step.0;
        let current_conversion_price_after_step = terms_after_step.0;
        let exercise_winner = if has_exercise_event {
            exercise_winner(
                contract,
                date,
                spot,
                current_conversion_price_after_step,
                config.future_trigger_mode,
            )
        } else {
            None
        };
        for event in events {
            if event.kind.is_exercise() && exercise_priority(&event.kind) != exercise_winner {
                continue;
            }
            match &event.kind {
                EventKind::Coupon | EventKind::Redemption => {
                    if !terminal {
                        value += event.cash_amount;
                        bond += event.cash_amount;
                    }
                }
                EventKind::Dividend => {
                    if conversion_available {
                        let transformed =
                            diluted(ratio_after_step) * (spot - event.cash_amount).max(0.0);
                        if transformed > value {
                            value = transformed;
                            bond = 0.0;
                        }
                    }
                }
                EventKind::IssuerCall {
                    price,
                    notice_days,
                    trigger,
                    ..
                } => {
                    let effective_call = effective_call_ceiling_with_notice(
                        *price,
                        *notice_days,
                        conversion_available,
                        diluted(ratio_after_step),
                        spot,
                        rf,
                        borrow,
                        local_hazard,
                        local_sigma,
                    );
                    let activation = if !terminal
                        && config.future_trigger_mode == FutureTriggerMode::FrozenTriggerStatus
                    {
                        f64::from(trigger_is_active(
                            trigger.as_ref(),
                            contract,
                            spot,
                            current_conversion_price_after_step,
                            config.future_trigger_mode,
                        ))
                    } else {
                        trigger_event_probability_with_vol(
                            trigger.as_ref(),
                            contract,
                            date,
                            spot,
                            current_conversion_price_after_step,
                            rf - borrow,
                            local_sigma,
                            config.future_trigger_mode,
                            4_096,
                        )
                    };
                    if activation > 0.0 {
                        let conversion = diluted(ratio_after_step) * spot;
                        let call_cap = if *notice_days == 0 && conversion_available {
                            effective_call.max(conversion)
                        } else {
                            effective_call
                        };
                        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                            && trigger.is_some()
                        {
                            value = activation * value.min(call_cap) + (1.0 - activation) * value;
                            bond = activation
                                * if call_cap > *price {
                                    0.0
                                } else {
                                    call_cap.min(bond.max(0.0))
                                }
                                + (1.0 - activation) * bond;
                        } else if value >= call_cap {
                            if value > call_cap {
                                value = activation * call_cap + (1.0 - activation) * value;
                            }
                            let called_bond = if call_cap > *price {
                                0.0
                            } else {
                                call_cap.min(bond.max(0.0))
                            };
                            bond = activation * called_bond + (1.0 - activation) * bond;
                        }
                    }
                }
                EventKind::HolderPut { price, trigger, .. } => {
                    let put_notice = put_notice_days_on(contract, date);
                    let effective_put =
                        effective_put_floor_with_notice(*price, put_notice, rf, local_hazard);
                    let activation =
                        if config.future_trigger_mode == FutureTriggerMode::FrozenTriggerStatus {
                            f64::from(put_trigger_is_active(
                                trigger.as_ref(),
                                contract,
                                spot,
                                current_conversion_price_after_step,
                                config.future_trigger_mode,
                            ))
                        } else {
                            trigger_event_probability_with_vol(
                                trigger.as_ref(),
                                contract,
                                date,
                                spot,
                                current_conversion_price_after_step,
                                rf - borrow,
                                local_sigma,
                                config.future_trigger_mode,
                                4_096,
                            )
                        };
                    if activation > 0.0 {
                        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                            && trigger.is_some()
                        {
                            let put = value.max(effective_put);
                            value = activation * put + (1.0 - activation) * value;
                            bond = activation * bond.max(effective_put) + (1.0 - activation) * bond;
                        } else if value < effective_put {
                            value = activation * effective_put + (1.0 - activation) * value;
                            bond = activation * bond.max(effective_put) + (1.0 - activation) * bond;
                        }
                    }
                }
                EventKind::CorporateAction(action) => {
                    let (adjusted_spot, adjusted_ratio) =
                        adjusted_equity_terms(&contract.spec, ratio_before_step, spot, action);
                    let transformed = diluted(adjusted_ratio) * adjusted_spot + event.cash_amount;
                    if conversion_available && transformed > value {
                        value = transformed;
                        bond = 0.0;
                    }
                }
                EventKind::Reset { price, trigger, .. } => {
                    if conversion_available && *price > 0.0 {
                        let activation = if terminal
                            || config.future_trigger_mode == FutureTriggerMode::FrozenTriggerStatus
                        {
                            f64::from(reset_trigger_is_active(
                                trigger.as_ref(),
                                contract,
                                spot,
                                current_conversion_price_before_step,
                                config.future_trigger_mode,
                            ))
                        } else {
                            trigger_event_probability_with_vol(
                                trigger.as_ref(),
                                contract,
                                date,
                                spot,
                                current_conversion_price_before_step,
                                rf - borrow,
                                local_sigma,
                                config.future_trigger_mode,
                                4_096,
                            )
                        };
                        if activation > 0.0 {
                            let conversion = diluted(face / *price) * spot;
                            if conversion > value {
                                value = activation * conversion + (1.0 - activation) * value;
                                bond *= 1.0 - activation;
                            }
                        }
                    }
                }
                EventKind::MakeWhole => {
                    let conversion =
                        make_whole_conversion(contract, ratio_after_step, spot, event.date)?
                            * config.dilution.as_ref().map_or(1.0, |terms| {
                                terms.effective_ratio_multiplier(ratio_after_step)
                            })
                            + event.cash_amount.max(0.0);
                    if conversion > value {
                        value = conversion;
                        bond = 0.0;
                    }
                }
                EventKind::MandatoryConversion => {
                    let conversion = config.mandatory_terms.as_ref().map_or(
                        diluted(ratio_after_step) * spot,
                        |terms| {
                            terms.mandatory_payoff(
                                contract.state.outstanding_principal,
                                ratio_after_step,
                                spot,
                                config.dilution.as_ref(),
                            )
                        },
                    );
                    value = conversion;
                    bond = 0.0;
                }
                EventKind::Default => {
                    value = default_settlement(contract, date, event.cash_amount);
                    bond = value;
                }
            }
        }
        if config.mandatory_terms.is_none() && conversion_available {
            let remapped = !terminal
                && date > contract.valuation_date
                && events
                    .iter()
                    .any(|e| crate::afv::continuation_action(&e.kind).is_some());
            let conversion = diluted(if remapped {
                ratio_before_step
            } else {
                ratio_after_step
            }) * spot;
            if conversion > value {
                value = conversion;
                bond = 0.0;
            }
        }
        Ok((value, bond))
    };

    let mut values = vec![0.0_f64; nodes.len()];
    let mut bonds = vec![0.0_f64; nodes.len()];
    for node in 0..nodes.len() {
        let spot = willow_spot(time_steps, node);
        let base_s = node_base_sigma(spot);
        let local_sigma = config
            .jdcev
            .map_or(base_s, |params| params.local_volatility(spot, base_s));
        let local_hazard = config.jdcev.map_or(terminal_hazard, |params| {
            params.local_hazard(spot, terminal_hazard)
        });
        let (mut value, mut bond) = if let Some(terms) = config.mandatory_terms.as_ref() {
            (
                terminal_coupon
                    + terms.mandatory_payoff(
                        contract.state.outstanding_principal,
                        ratio_after,
                        spot,
                        config.dilution.as_ref(),
                    ),
                0.0,
            )
        } else {
            (terminal_cash, terminal_cash)
        };
        if config.mandatory_terms.is_none() {
            (value, bond) = apply_willow_events(
                terminal_date,
                true,
                value,
                bond,
                spot,
                terminal_rf,
                terminal_borrow,
                local_hazard,
                local_sigma,
            )?;
        }
        if config.mandatory_terms.is_none() && conversion_allowed {
            let conversion = diluted(ratio_after) * spot;
            if conversion > value {
                value = conversion;
                bond = 0.0;
            }
        }
        values[node] = value;
        bonds[node] = bond.clamp(0.0, value.max(0.0));
    }

    let use_node_local_credit = use_smile
        || config.jdcev.is_some()
        || (equity_loss - 1.0).abs() > 1e-12
        || matches!(
            default_policy,
            DefaultResolutionPolicy::EquityAndBondRecovery
                | DefaultResolutionPolicy::StockSettlement
        );
    let mut next_values = vec![0.0_f64; nodes.len()];
    let mut next_bonds = vec![0.0_f64; nodes.len()];
    let mut step_spots = vec![0.0; nodes.len()];
    for step in (1..time_steps).rev() {
        let dt = (times[step + 1] - times[step]).max(1e-12);
        let rf = market.instantaneous_rate(times[step], times[step + 1]);
        let mid_t = (times[step] + times[step + 1]) * 0.5;
        let borrow = if let Some(terms) = market.cross_currency {
            market.borrow_rate(mid_t).map_err(CbPricingError::Market)?
                + terms.effective_carry_adjustment(rf, base_sigma)
        } else {
            market.borrow_rate(mid_t).map_err(CbPricingError::Market)?
        };
        let hazard = market.hazard_rate(mid_t).max(0.0);
        let df_rf = (-rf * dt).exp();
        let df_credit = (-(rf + hazard) * dt).exp();
        let default_probability = 1.0 - (-hazard * dt).exp();
        let recovery_cash =
            df_rf * default_probability * contract.state.outstanding_principal * recovery;
        let rho = (times[step] / times[step + 1])
            .sqrt()
            .clamp(0.0, 1.0 - 1e-14);
        let variance = 1.0 - rho * rho;
        let target_t = times[step];
        let pos = contract
            .event_grid
            .times
            .partition_point(|time| *time < target_t - 1e-10);
        let step_date = contract.event_grid.times.get(pos).and_then(|time| {
            (*time - target_t)
                .abs()
                .lt(&1e-10)
                .then(|| contract.event_grid.dates[pos])
        });
        let ratio_after_step = step_date
            .map(|date| conversion_terms_at(contract, Some(date), true).1)
            .unwrap_or(initial_ratio);
        for node in 0..nodes.len() {
            let mean = rho * nodes[node];
            let second_moment = mean * mean + variance;
            let row = willow_three_point_row(&nodes, mean, second_moment);
            let expected_value = row
                .iter()
                .map(|(index, probability)| probability * values[*index])
                .sum::<f64>();
            let expected_bond = row
                .iter()
                .map(|(index, probability)| probability * bonds[*index])
                .sum::<f64>();
            let spot = willow_spot(step, node);
            let base_s = node_base_sigma(spot);
            let local_sigma = config
                .jdcev
                .map_or(base_s, |params| params.local_volatility(spot, base_s));
            let local_hazard = config
                .jdcev
                .map_or(hazard, |params| params.local_hazard(spot, hazard));
            let (value, bond) = if !use_node_local_credit {
                let ce_bond = df_credit * expected_bond;
                (
                    df_rf * (expected_value - expected_bond) + ce_bond + recovery_cash,
                    ce_bond + recovery_cash,
                )
            } else {
                let comp_drift = if config
                    .jdcev
                    .is_some_and(|params| params.compensate_default_drift)
                {
                    local_hazard * equity_loss
                } else {
                    0.0
                };
                let local_mean = if flat_sigma > 1e-12 {
                    mean + comp_drift * dt.sqrt() / flat_sigma
                } else {
                    mean
                };
                let local_variance = if flat_sigma > 1e-12 {
                    variance * (local_sigma / flat_sigma).powi(2)
                } else {
                    variance
                };
                let local_row = willow_three_point_row(
                    &nodes,
                    local_mean,
                    local_mean * local_mean + local_variance,
                );
                let expected_value_local = local_row
                    .iter()
                    .map(|(index, probability)| probability * values[*index])
                    .sum::<f64>();
                let expected_bond_local = local_row
                    .iter()
                    .map(|(index, probability)| probability * bonds[*index])
                    .sum::<f64>();
                let df_credit_local = (-(rf + local_hazard) * dt).exp();
                let def_prob_local = 1.0 - (-local_hazard * dt).exp();
                let cash_rec = contract.state.outstanding_principal * recovery;
                let post_default_equity = diluted(ratio_after_step) * (1.0 - equity_loss) * spot;
                let default_payoff_val = match default_policy {
                    DefaultResolutionPolicy::StockSettlement => post_default_equity,
                    _ => cash_rec.max(post_default_equity),
                };
                let default_payoff_bond = match default_policy {
                    DefaultResolutionPolicy::StockSettlement => 0.0,
                    _ => cash_rec,
                };
                let ce_bond = df_credit_local * expected_bond_local;
                (
                    df_rf * (expected_value_local - expected_bond_local)
                        + ce_bond
                        + df_rf * def_prob_local * default_payoff_val,
                    ce_bond + df_rf * def_prob_local * default_payoff_bond,
                )
            };
            next_values[node] = value;
            next_bonds[node] = bond;
            step_spots[node] = spot;
        }
        if let Some(date) = step_date {
            let ratio_before = conversion_terms_at(contract, Some(date), false).1;
            for event in contract.events_on(date) {
                if let Some(action) = crate::afv::continuation_action(&event.kind) {
                    crate::afv::apply_corporate_action_jump(
                        contract,
                        ratio_before,
                        action,
                        event.cash_amount,
                        &step_spots,
                        &mut next_values,
                        &mut next_bonds,
                    );
                }
            }
        }
        for node in 0..nodes.len() {
            let spot = step_spots[node];
            let base_s = node_base_sigma(spot);
            let local_sigma = config
                .jdcev
                .map_or(base_s, |params| params.local_volatility(spot, base_s));
            let local_hazard = config
                .jdcev
                .map_or(hazard, |params| params.local_hazard(spot, hazard));
            let (mut value, mut bond) = (next_values[node], next_bonds[node]);
            (value, bond) = apply_willow_events(
                step_date,
                false,
                value,
                bond,
                spot,
                rf,
                borrow,
                local_hazard,
                local_sigma,
            )?;
            if !value.is_finite() || !bond.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            next_values[node] = value;
            next_bonds[node] = bond.clamp(0.0, value.max(0.0));
        }
        std::mem::swap(&mut values, &mut next_values);
        std::mem::swap(&mut bonds, &mut next_bonds);
    }

    // The first interval starts at t=0.  Willow's fixed quantile grid is
    // initialized with equal masses, hence the arithmetic mean below.
    let dt = (times[1] - times[0]).max(1e-12);
    let rf = market.instantaneous_rate(times[0], times[1]);
    let mid_t = (times[0] + times[1]) * 0.5;
    let borrow = if let Some(terms) = market.cross_currency {
        market.borrow_rate(mid_t).map_err(CbPricingError::Market)?
            + terms.effective_carry_adjustment(rf, base_sigma)
    } else {
        market.borrow_rate(mid_t).map_err(CbPricingError::Market)?
    };
    let hazard = market.hazard_rate(mid_t).max(0.0);
    let df_rf = (-rf * dt).exp();
    let df_credit = (-(rf + hazard) * dt).exp();
    let default_probability = 1.0 - (-hazard * dt).exp();
    let recovery_cash =
        df_rf * default_probability * contract.state.outstanding_principal * recovery;
    let expected_value = values.iter().sum::<f64>() / nodes.len() as f64;
    let expected_bond = bonds.iter().sum::<f64>() / nodes.len() as f64;
    let spot = (effective_spot - dividend_pv[0]).max(1e-12);
    let base_s = node_base_sigma(spot);
    let local_sigma = config
        .jdcev
        .map_or(base_s, |params| params.local_volatility(spot, base_s));
    let local_hazard = config
        .jdcev
        .map_or(hazard, |params| params.local_hazard(spot, hazard));
    let step_date_for_ratio = contract
        .event_grid
        .times
        .partition_point(|time| *time < times[0] - 1e-10);
    let ratio_after_step = contract
        .event_grid
        .times
        .get(step_date_for_ratio)
        .and_then(|time| {
            (*time - times[0])
                .abs()
                .lt(&1e-10)
                .then(|| contract.event_grid.dates[step_date_for_ratio])
        })
        .map(|date| conversion_terms_at(contract, Some(date), true).1)
        .unwrap_or(initial_ratio);
    let (mut value, mut bond) = if !use_node_local_credit {
        let ce_bond = df_credit * expected_bond;
        (
            df_rf * (expected_value - expected_bond) + ce_bond + recovery_cash,
            ce_bond + recovery_cash,
        )
    } else {
        let df_credit_local = (-(rf + local_hazard) * dt).exp();
        let def_prob_local = 1.0 - (-local_hazard * dt).exp();
        let cash_rec = contract.state.outstanding_principal * recovery;
        let post_default_equity = diluted(ratio_after_step) * (1.0 - equity_loss) * spot;
        let default_payoff_val = match default_policy {
            DefaultResolutionPolicy::StockSettlement => post_default_equity,
            _ => cash_rec.max(post_default_equity),
        };
        let default_payoff_bond = match default_policy {
            DefaultResolutionPolicy::StockSettlement => 0.0,
            _ => cash_rec,
        };
        let ce_bond = df_credit_local * expected_bond;
        (
            df_rf * (expected_value - expected_bond)
                + ce_bond
                + df_rf * def_prob_local * default_payoff_val,
            ce_bond + df_rf * def_prob_local * default_payoff_bond,
        )
    };
    let target_t = times[0];
    let pos = contract
        .event_grid
        .times
        .partition_point(|time| *time < target_t - 1e-10);
    let step_date = contract.event_grid.times.get(pos).and_then(|time| {
        (*time - target_t)
            .abs()
            .lt(&1e-10)
            .then(|| contract.event_grid.dates[pos])
    });
    (value, bond) = apply_willow_events(
        step_date,
        false,
        value,
        bond,
        spot,
        rf,
        borrow,
        local_hazard,
        local_sigma,
    )?;
    let total_price = value;
    let bond_floor = bond.clamp(0.0, total_price.max(0.0));
    let clean_price = total_price - crate::analytics::accrued_interest_per_100(contract);
    let mut diagnostics = rollback.diagnostics;
    diagnostics.capability.mode = "willow-tree".into();
    diagnostics
        .capability
        .details
        .push(format!("spatial-nodes:{}", config.spatial_nodes));
    diagnostics
        .capability
        .details
        .push(format!("moment-error:{:.3e}", max_transition_moment_error));
    Ok(WillowTreeCbResult {
        total_price,
        clean_price,
        bond_floor,
        option_value: (total_price - bond_floor).max(0.0),
        spatial_nodes: config.spatial_nodes,
        time_steps,
        max_transition_moment_error,
        diagnostics,
    })
}
