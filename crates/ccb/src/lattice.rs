use crate::contract::{DefaultResolutionPolicy, DilutionTerms, MandatoryConversionTerms};
use crate::diagnostics::{
    ActionTraceSummary, BoundaryDiagnostics, CapabilityReport, CapabilityStatus, ConvergenceReport,
    DiagnosticsRequest, ModelDiagnostics, ProbabilityDiagnostics,
};
use crate::errors::CbPricingError;
use crate::events::EventKind;
use crate::market::{ConvertibleMarketSnapshot, JdcevParams};
use crate::resolve::{
    ResolvedConvertibleBond, adjusted_equity_terms, call_cash_component, conversion_terms_at,
    default_settlement, diluted_conversion_ratio, effective_call_ceiling_with_notice,
    effective_put_floor_with_notice, exercise_priority, exercise_winner, put_cash_component,
    put_notice_days_on, put_trigger_is_active, reset_trigger_is_active,
    trigger_event_probability_with_vol, trigger_is_active,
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
        if sigma <= 1e-12 || dt <= 0.0 {
            return 0.5;
        }
        let down = self.node_spot(1.0, sigma, dt, 1, 0);
        let up = self.node_spot(1.0, sigma, dt, 1, 1);
        (((rate * dt).exp() - down) / (up - down)).clamp(0.0, 1.0)
    }

    fn node_spot(&self, spot: f64, sigma: f64, time: f64, step: usize, up: usize) -> f64 {
        match self {
            Self::TsiveriotisFernandesBinomial | Self::CoxRossRubinstein | Self::Trigeorgis => {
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
            Self::JarrowRudd => node_spot(spot, sigma, time, step, up),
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
            // Irregular event grids use up to twice as many spatial nodes.
            max_nodes: 4_000_000,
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

fn validate_lattice_inputs(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &TfLatticeConfig,
    request: &DiagnosticsRequest,
) -> Result<(bool, bool), CbPricingError> {
    crate::pide::require_immediate_conversion(contract)?;
    market.validate_for_pricing()?;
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
    Ok((
        has_notice_period || has_put_notice_period,
        has_clean_exercise,
    ))
}

fn lattice_carry_rate(
    market: &ConvertibleMarketSnapshot,
    left: f64,
    right: f64,
    base_sigma: f64,
) -> Result<f64, CbPricingError> {
    let rf = market.instantaneous_rate(left, right);
    let borrow = market.average_borrow_rate(left, right);
    if !borrow.is_finite() {
        return Err(CbPricingError::Market(
            crate::errors::CbMarketError::InvalidMarketInput(
                "invalid interval borrow carry".into(),
            ),
        ));
    }
    let fx_carry = market
        .cross_currency
        .map_or(0.0, |fx| fx.effective_carry_adjustment(rf, base_sigma));
    Ok(rf - borrow - fx_carry)
}

struct LatticeGeometry {
    strategy: TfTreeStrategy,
    sigma: f64,
    spot: f64,
    times: Vec<f64>,
    carries: Vec<f64>,
    centers: Vec<f64>,
    spacing: Option<f64>,
    widths: Vec<usize>,
    offsets: Vec<usize>,
}

impl LatticeGeometry {
    fn new(
        times: &[f64],
        sigma: f64,
        spot: f64,
        base_sigma: f64,
        market: &ConvertibleMarketSnapshot,
        strategy: TfTreeStrategy,
        local_volatility: bool,
    ) -> Result<Self, CbPricingError> {
        let max_dt = times.windows(2).map(|w| w[1] - w[0]).fold(0.0, f64::max);
        let mut carries = Vec::with_capacity(times.len() - 1);
        let mut irregular = local_volatility;
        for w in times.windows(2) {
            let dt = w[1] - w[0];
            let carry = lattice_carry_rate(market, w[0], w[1], base_sigma)?;
            carries.push(carry);
            irregular |= (dt - max_dt).abs() > 1e-10
                || ((carry - 0.5 * sigma * sigma) * dt).abs() > 0.9 * sigma * dt.sqrt();
        }
        let spacing = (irregular && sigma > 1e-8).then_some(sigma * (3.0 * max_dt).sqrt());
        let mut centers = vec![0.0; times.len()];
        for k in 0..carries.len() {
            let drift = if sigma <= 1e-8 {
                carries[k]
            } else if spacing.is_some() {
                carries[k] - 0.5 * sigma * sigma
            } else {
                0.0
            };
            centers[k + 1] = centers[k] + drift * (times[k + 1] - times[k]);
        }
        Ok(Self {
            strategy,
            sigma,
            spot,
            times: times.to_vec(),
            carries,
            centers,
            spacing,
            widths: Vec::new(),
            offsets: Vec::new(),
        })
    }

    fn count(&self, step: usize) -> usize {
        if !self.widths.is_empty() {
            2 * self.widths[step] + 1
        } else if self.spacing.is_some() {
            2 * step + 1
        } else {
            step + 1
        }
    }

    fn offset(&self, step: usize) -> usize {
        if !self.offsets.is_empty() {
            self.offsets[step]
        } else if self.spacing.is_some() {
            step * step
        } else {
            step * (step + 1) / 2
        }
    }

    fn spot(&self, step: usize, node: usize) -> f64 {
        if let Some(h) = self.spacing {
            self.spot
                * (self.centers[step]
                    + (node as f64 - self.widths.get(step).copied().unwrap_or(step) as f64) * h)
                    .exp()
        } else if self.sigma <= 1e-8 {
            self.spot * self.centers[step].exp()
        } else {
            self.strategy
                .node_spot(self.spot, self.sigma, self.times[step], step, node)
        }
    }

    fn row(
        &self,
        step: usize,
        node: usize,
        carry: f64,
        sigma: f64,
    ) -> Result<[(usize, f64); 3], CbPricingError> {
        let dt = self.times[step + 1] - self.times[step];
        if let Some(h) = self.spacing {
            // Match E[S'/S] and E[(S'/S)^2] on the same spatial grid at every event step.
            let center = self.centers[step + 1] - self.centers[step];
            let mean = (carry * dt - center).exp_m1();
            let second = ((2.0 * carry + sigma * sigma) * dt - 2.0 * center).exp_m1() - 2.0 * mean;
            let width = self.widths.get(step).copied().unwrap_or(step);
            let next_width = self.widths.get(step + 1).copied().unwrap_or(step + 1);
            let center_node = node + next_width - width;
            let max_k = center_node.min(2 * next_width - center_node);
            for k in 1..=max_k {
                let up = (k as f64 * h).exp_m1();
                let down = (-(k as f64) * h).exp_m1();
                let pu = (second - down * mean) / (up * (up - down));
                let pd = (second - up * mean) / (down * (down - up));
                if pu >= 0.0 && pd >= 0.0 && pu + pd <= 1.0 {
                    return Ok([
                        (center_node - k, pd),
                        (center_node, 1.0 - pu - pd),
                        (center_node + k, pu),
                    ]);
                }
            }
            let target = self.spot(step, node) * (carry * dt).exp();
            let mut hi = 1;
            let count = self.count(step + 1);
            while hi + 1 < count && self.spot(step + 1, hi) < target {
                hi += 1;
            }
            let lo = self.spot(step + 1, hi - 1);
            let high = self.spot(step + 1, hi);
            let weight = (target - lo) / (high - lo);
            let min_second = (1.0 - weight) * (lo / self.spot(step, node)).powi(2)
                + weight * (high / self.spot(step, node)).powi(2);
            if (0.0..=1.0).contains(&weight)
                && min_second >= ((2.0 * carry + sigma * sigma) * dt).exp()
            {
                Ok([(hi - 1, 1.0 - weight), (hi, weight), (hi, 0.0)])
            } else {
                Err(CbPricingError::Solver(
                    "local variance moments are infeasible on the admitted stencil".into(),
                ))
            }
        } else {
            let p = if self.sigma <= 1e-8 {
                0.5
            } else if sigma == self.sigma {
                self.strategy.transition_probability(carry, sigma, dt)
            } else {
                let spot = self.spot(step, node);
                let down = self.spot(step + 1, node) / spot;
                let up = self.spot(step + 1, node + 1) / spot;
                ((carry * dt).exp() - down) / (up - down)
            };
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(CbPricingError::Solver(
                    "binomial mean is outside destination support".into(),
                ));
            }
            Ok([(node, 1.0 - p), (node + 1, p), (node + 1, 0.0)])
        }
    }
}

pub fn price_tf_lattice(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &TfLatticeConfig,
    request: &DiagnosticsRequest,
) -> Result<TfLatticeResult, CbPricingError> {
    let (has_notice_period, has_clean_exercise) =
        validate_lattice_inputs(contract, market, config, request)?;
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
    let canonical_dividends = canonical_dividends(contract, market);
    let mut canonical_market = market.clone();
    canonical_market.dividends = canonical_dividends;
    let market = &canonical_market;
    let principal_schedule = crate::afv::IntervalPrincipal::new(contract)?;
    let (mut times, geometry) = prepare_tf_geometry(
        contract,
        market,
        config,
        maturity,
        sigma,
        effective_spot,
        base_sigma,
        use_smile,
        node_base_sigma,
    )?;
    if needs_persistent_event_lattice(contract, market, config.future_trigger_mode) {
        return persistent_event_lattice(
            contract,
            market,
            config,
            request,
            &times,
            |k| {
                (0..geometry.count(k))
                    .map(|j| geometry.spot(k, j))
                    .collect()
            },
            |k, j, carry, local_sigma| geometry.row(k, j, carry, local_sigma).map(|r| r.to_vec()),
        );
    }
    let steps = times.len() - 1;
    let terminal_nodes = geometry.count(steps);
    let total_nodes = geometry.offset(steps + 1);
    let mut dividend_pv = dividend_adjustments(contract, market, &times, config.dividend_policy)?;
    if sigma <= 1e-8 {
        // A collapsed tree cannot interpolate a cash jump. Carry past dividends
        // along the deterministic path, leaving the ex-date node pre-dividend.
        for (k, time) in times.iter().copied().enumerate() {
            dividend_pv[k] = 0.0;
            for dividend in &market.dividends {
                let ex_time = (dividend.date - contract.valuation_date) as f64 / 365.0;
                if ex_time > 0.0 && ex_time < time - 1e-12 {
                    let carry = lattice_carry_rate(market, ex_time, time, base_sigma)?;
                    dividend_pv[k] += dividend.amount * (carry * (time - ex_time)).exp();
                }
            }
        }
    }
    let initial_ratio = contract.state.conversion_ratio;
    let mut stopping = request
        .include_probabilities
        .then(|| vec![[0.0; 4]; total_nodes]);
    let mut values = vec![0.0; terminal_nodes];
    let mut bonds = vec![0.0; terminal_nodes];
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
    let terminal_common = crate::resolve::common_due_cash(contract, terminal_events);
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
    for j in 0..terminal_nodes {
        let spot = geometry.spot(steps, j);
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
        if let Some(event) = terminal_events
            .iter()
            .find(|e| matches!(e.kind, EventKind::Default))
        {
            values[j] = default_settlement(contract, event.date, event.cash_amount);
            bonds[j] = values[j];
            record_stop(&mut stopping, geometry.offset(steps) + j, 3, 1.0);
            continue;
        }
        let mut value = terminal_cash - terminal_common;
        let mut bond = terminal_cash - terminal_common;
        if let Some(terms) = config.mandatory_terms.as_ref() {
            value = terms.mandatory_payoff(
                contract.state.outstanding_principal,
                ratio_after,
                spot,
                config.dilution.as_ref(),
            );
            bond = 0.0;
            record_stop(&mut stopping, geometry.offset(steps) + j, 0, 1.0);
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
                                record_stop(&mut stopping, geometry.offset(steps) + j, 0, 1.0);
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
                            if value > effective_call {
                                record_stop(
                                    &mut stopping,
                                    geometry.offset(steps) + j,
                                    1,
                                    activation,
                                );
                            }
                            let called_bond = call_cash_component(
                                value,
                                bond,
                                conversion_allowed,
                                conversion,
                                *price,
                                *notice_days,
                                effective_call,
                            );
                            if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                                && trigger.is_some()
                            {
                                value = activation * value.min(effective_call)
                                    + (1.0 - activation) * value;
                                bond = activation * called_bond + (1.0 - activation) * bond;
                            } else if value >= effective_call {
                                if value > effective_call {
                                    value =
                                        activation * effective_call + (1.0 - activation) * value;
                                }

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
                            if value < effective_put {
                                record_stop(
                                    &mut stopping,
                                    geometry.offset(steps) + j,
                                    2,
                                    activation,
                                );
                            }
                            let put_bond = put_cash_component(value, bond, effective_put);
                            if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                                && trigger.is_some()
                            {
                                value = activation * value.max(effective_put)
                                    + (1.0 - activation) * value;
                                bond = activation * put_bond + (1.0 - activation) * bond;
                            } else if value < effective_put {
                                value = activation * effective_put + (1.0 - activation) * value;
                                bond = activation * put_bond + (1.0 - activation) * bond;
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
                        record_stop(&mut stopping, geometry.offset(steps) + j, 0, 1.0);
                    }
                    EventKind::CorporateAction(action) => {
                        let (adjusted_spot, adjusted_ratio) = adjusted_equity_terms(
                            &contract.spec,
                            current_conversion_price_before,
                            ratio_before,
                            spot,
                            action,
                        );
                        let transformed =
                            diluted(adjusted_ratio) * adjusted_spot + event.cash_amount;
                        if conversion_allowed && transformed > value {
                            value = transformed;
                            bond = 0.0;
                            record_stop(&mut stopping, geometry.offset(steps) + j, 0, 1.0);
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
                        let transformed =
                            diluted(ratio_before * (current_conversion_price_before / *price))
                                * spot;
                        if transformed > value {
                            value = transformed;
                            bond = 0.0;
                            record_stop(&mut stopping, geometry.offset(steps) + j, 0, 1.0);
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
                            record_stop(&mut stopping, geometry.offset(steps) + j, 0, 1.0);
                        }
                    }
                    EventKind::Reset { .. } => {}
                }
            }
        }
        if config.mandatory_terms.is_none() && conversion_allowed && conversion > value {
            value = conversion;
            bond = 0.0;
            record_stop(&mut stopping, geometry.offset(steps) + j, 0, 1.0);
        }
        values[j] = value + terminal_common;
        bonds[j] = bond + terminal_common;
    }
    let mut next_values = vec![0.0; terminal_nodes];
    let mut next_bonds = vec![0.0; terminal_nodes];
    let mut jump_values = vec![0.0; terminal_nodes];
    let mut jump_bonds = vec![0.0; terminal_nodes];
    let mut jump_spots = vec![0.0; terminal_nodes];
    let node_counts = if request.include_lattice_summary {
        (0..=steps)
            .map(|step| geometry.count(step))
            .collect::<Vec<_>>()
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
    let mut max_second_moment_error = 0.0_f64;
    for step in (0..steps).rev() {
        let dt = times[step + 1] - times[step];
        let rf = market.instantaneous_rate(times[step], times[step + 1]);
        let borrow = rf - geometry.carries[step];
        let hazard = market
            .average_hazard_rate(times[step], times[step + 1])
            .max(0.0);
        let carry_rate = rf - borrow;
        let nodes = geometry.count(step);
        let df_rf = (-rf * dt).exp();
        let df_credit = (-(rf + hazard) * dt).exp();
        let default_probability = 1.0 - (-hazard * dt).exp();
        let recovery_cash =
            df_rf * default_probability * principal_schedule.at(times[step]) * recovery;
        next_values[..nodes].fill(0.0);
        next_bonds[..nodes].fill(0.0);
        let step_date = crate::afv::exact_event_date(contract, times[step]);
        let events = step_date
            .map(|date| contract.events_on(date))
            .unwrap_or(&[]);
        let has_exercise_event = events.iter().any(|event| event.kind.is_exercise());
        let conversion_date = crate::afv::conversion_eligibility_date(contract, times[step]);
        let terms_before_step =
            conversion_terms_at(contract, Some(conversion_date), step_date.is_none());
        let terms_after_step = conversion_terms_at(contract, Some(conversion_date), true);
        let conversion_available = contract.conversion_is_available(
            crate::afv::conversion_eligibility_date(contract, times[step]),
        );
        for j in 0..nodes {
            let spot = (geometry.spot(step, j) - dividend_pv[step]).max(1e-12);
            let base_s = node_base_sigma(spot);
            let local_sigma = config
                .jdcev
                .map_or(base_s, |params| params.local_volatility(spot, base_s));
            let local_hazard = config
                .jdcev
                .map_or(hazard, |params| params.local_hazard(spot, hazard));
            let ratio_after = terms_after_step.1;
            let (value, bond) = if !use_node_local_credit {
                let row = geometry.row(step, j, carry_rate, sigma)?;
                let expected_value = row.iter().map(|(k, p)| p * values[*k]).sum::<f64>();
                let expected_bond = row.iter().map(|(k, p)| p * bonds[*k]).sum::<f64>();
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
                let row = geometry.row(step, j, carry_rate + comp_drift, local_sigma)?;
                let actual_second = row
                    .iter()
                    .map(|(k, p)| {
                        p * (geometry.spot(step + 1, *k) / geometry.spot(step, j)).powi(2)
                    })
                    .sum::<f64>();
                let target_second =
                    ((2.0 * (carry_rate + comp_drift) + local_sigma * local_sigma) * dt).exp();
                max_second_moment_error =
                    max_second_moment_error.max((actual_second - target_second).abs());
                let expected_value = row.iter().map(|(k, p)| p * values[*k]).sum::<f64>();
                let expected_bond = row.iter().map(|(k, p)| p * bonds[*k]).sum::<f64>();
                let df_credit_local = (-(rf + local_hazard) * dt).exp();
                let def_prob_local = 1.0 - (-local_hazard * dt).exp();
                let cash_rec = principal_schedule.at(times[step]) * recovery;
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
                let equity_df = if config.jdcev.is_some_and(|p| p.compensate_default_drift) {
                    df_credit_local
                } else {
                    df_rf
                };
                let value = equity_df * (expected_value - expected_bond)
                    + ce_bond
                    + df_rf * def_prob_local * default_payoff_val;
                let bond = ce_bond + df_rf * def_prob_local * default_payoff_bond;
                (value, bond)
            };
            next_values[j] = value;
            next_bonds[j] = bond;
            jump_spots[j] = spot;
        }
        if sigma > 1e-8
            && config.dividend_policy == DiscreteDividendPolicy::JumpInterpolation
            && times[step] > 0.0
            && !market.dividends.is_empty()
        {
            let amount: f64 = market
                .dividends
                .iter()
                .filter(|dividend| {
                    let dividend_time = (dividend.date - contract.valuation_date) as f64 / 365.0;
                    dividend_time == times[step]
                })
                .map(|dividend| dividend.amount)
                .sum();
            if amount > 0.0 {
                crate::afv::apply_ex_dividend_jump(
                    &mut next_values[..nodes],
                    &mut next_bonds[..nodes],
                    &mut jump_values[..nodes],
                    &mut jump_bonds[..nodes],
                    &jump_spots[..nodes],
                    amount,
                );
            }
        }
        let remap = times[step] > 0.0;
        if remap && let Some(date) = step_date {
            crate::afv::apply_corporate_action_jumps(
                contract,
                date,
                &jump_spots[..nodes],
                &mut next_values[..nodes],
                &mut next_bonds[..nodes],
            );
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
        for j in 0..nodes {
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
            if let Some(event) = events.iter().find(|e| matches!(e.kind, EventKind::Default)) {
                next_values[j] = default_settlement(contract, event.date, event.cash_amount);
                next_bonds[j] = next_values[j];
                record_stop(&mut stopping, geometry.offset(step) + j, 3, 1.0);
                continue;
            }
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
            for event in events {
                if event.kind.is_exercise() && exercise_priority(&event.kind) != exercise_winner {
                    continue;
                }
                match &event.kind {
                    EventKind::Coupon | EventKind::Redemption => {
                        if !crate::resolve::is_common_due_cash(contract, event) {
                            value += event.cash_amount;
                            bond += event.cash_amount;
                        }
                    }
                    EventKind::Dividend => {
                        if conversion_available {
                            let conversion =
                                diluted(ratio_after) * (spot - event.cash_amount).max(0.0);
                            if conversion > value {
                                value = conversion;
                                bond = 0.0;
                                record_stop(&mut stopping, geometry.offset(step) + j, 0, 1.0);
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
                        let called_bond = call_cash_component(
                            value,
                            bond,
                            conversion_available,
                            conversion,
                            *price,
                            *notice_days,
                            effective_call,
                        );
                        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                            && trigger.is_some()
                        {
                            let pre_call_value = value;
                            let called = pre_call_value.min(effective_call);
                            value = trigger_mass * called + (1.0 - trigger_mass) * pre_call_value;
                            bond = trigger_mass * called_bond + (1.0 - trigger_mass) * bond;
                            if pre_call_value > effective_call {
                                record_stop(
                                    &mut stopping,
                                    geometry.offset(step) + j,
                                    1,
                                    trigger_mass,
                                );
                            }
                        } else if trigger_mass > 0.0 && value >= effective_call {
                            if value > effective_call {
                                value =
                                    trigger_mass * effective_call + (1.0 - trigger_mass) * value;
                                record_stop(
                                    &mut stopping,
                                    geometry.offset(step) + j,
                                    1,
                                    trigger_mass,
                                );
                            }
                            // Conversion settlement extinguishes the debt component even
                            // when parity equals continuation and no value obstacle binds.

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
                            let put_bond = put_cash_component(value, bond, effective_put);
                            if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                                && trigger.is_some()
                            {
                                let put = value.max(effective_put);
                                value = trigger_mass * put + (1.0 - trigger_mass) * value;
                                bond = trigger_mass * put_bond + (1.0 - trigger_mass) * bond;
                            } else if pre_put_value < effective_put {
                                value = trigger_mass * effective_put + (1.0 - trigger_mass) * value;
                                bond = trigger_mass * put_bond + (1.0 - trigger_mass) * bond;
                            }
                            if pre_put_value < effective_put {
                                record_stop(
                                    &mut stopping,
                                    geometry.offset(step) + j,
                                    2,
                                    trigger_mass,
                                );
                            }
                        }
                    }
                    EventKind::CorporateAction(action) => {
                        let (adjusted_spot, adjusted_ratio) = adjusted_equity_terms(
                            &contract.spec,
                            current_conversion_price_before,
                            ratio_before,
                            spot,
                            action,
                        );
                        let conversion =
                            diluted(adjusted_ratio) * adjusted_spot + event.cash_amount;
                        if conversion_available && conversion > value {
                            value = conversion;
                            bond = 0.0;
                            record_stop(&mut stopping, geometry.offset(step) + j, 0, 1.0);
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
                                let conversion = diluted(
                                    ratio_before * (current_conversion_price_before / *price),
                                ) * spot;
                                if conversion > value {
                                    value =
                                        trigger_mass * conversion + (1.0 - trigger_mass) * value;
                                    bond *= 1.0 - trigger_mass;
                                    record_stop(
                                        &mut stopping,
                                        geometry.offset(step) + j,
                                        0,
                                        trigger_mass,
                                    );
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
                            record_stop(&mut stopping, geometry.offset(step) + j, 0, 1.0);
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
                        record_stop(&mut stopping, geometry.offset(step) + j, 0, 1.0);
                    }
                    EventKind::Default => {
                        value = default_settlement(contract, event.date, event.cash_amount);
                        bond = value;
                        record_stop(&mut stopping, geometry.offset(step) + j, 3, 1.0);
                    }
                }
            }
            if config.mandatory_terms.is_none() && conversion_available {
                let conversion = conversion_ratio * spot;
                if conversion > value {
                    value = conversion;
                    bond = 0.0;
                    record_stop(&mut stopping, geometry.offset(step) + j, 0, 1.0);
                }
            }
            if !value.is_finite() || !bond.is_finite() {
                return Err(CbPricingError::NonFiniteResult);
            }
            let common = crate::resolve::common_due_cash(contract, events);
            value += common;
            bond += common;
            next_values[j] = value;
            next_bonds[j] = bond.clamp(0.0, value.max(0.0));
        }
        std::mem::swap(&mut values, &mut next_values);
        std::mem::swap(&mut bonds, &mut next_bonds);
    }
    let mut outcomes = [0.0; 4];
    if let Some(stopping) = stopping.as_ref() {
        let mut masses = vec![0.0; terminal_nodes];
        masses[0] = 1.0;
        for step in 0..=steps {
            let count = geometry.count(step);
            let mut live_mass = vec![0.0; count];
            for node in 0..count {
                let policy = stopping[geometry.offset(step) + node];
                for k in 0..4 {
                    outcomes[k] += masses[node] * policy[k];
                }
                live_mass[node] = masses[node] * (1.0 - policy.iter().sum::<f64>()).max(0.0);
            }
            if step == steps {
                break;
            }
            let spots: Vec<_> = (0..count)
                .map(|node| (geometry.spot(step, node) - dividend_pv[step]).max(1e-12))
                .collect();
            if step > 0 {
                if let Some(date) = crate::afv::exact_event_date(contract, times[step]) {
                    // Transpose the same pullback composition in forward order.
                    for event in contract.events_on(date) {
                        if let Some(action) = crate::afv::continuation_action(&event.kind) {
                            live_mass = forward_pullback_mass(&spots, &live_mass, |s| {
                                crate::resolve::corporate_action_spot(s, action)
                            });
                        }
                    }
                }
                if sigma > 1e-8
                    && config.dividend_policy == DiscreteDividendPolicy::JumpInterpolation
                {
                    let dividend: f64 = market
                        .dividends
                        .iter()
                        .filter(|d| {
                            (d.date - contract.valuation_date) as f64 / 365.0 == times[step]
                        })
                        .map(|d| d.amount)
                        .sum();
                    if dividend > 0.0 {
                        live_mass =
                            forward_pullback_mass(&spots, &live_mass, |s| (s - dividend).max(0.0));
                    }
                }
            }
            let mut next_mass = vec![0.0; terminal_nodes];
            let dt = times[step + 1] - times[step];
            let h0 = market.average_hazard_rate(times[step], times[step + 1]);
            for (node, &live) in live_mass.iter().enumerate() {
                if live == 0.0 {
                    continue;
                }
                let spot = spots[node];
                let h = config.jdcev.map_or(h0, |p| p.local_hazard(spot, h0));
                let base = node_base_sigma(spot);
                let vol = config
                    .jdcev
                    .map_or(base, |p| p.local_volatility(spot, base));
                let comp = if config.jdcev.is_some_and(|p| p.compensate_default_drift) {
                    h * equity_loss
                } else {
                    0.0
                };
                let survival = (-h * dt).exp();
                outcomes[3] += live * (1.0 - survival);
                for (j, p) in geometry.row(step, node, geometry.carries[step] + comp, vol)? {
                    next_mass[j] += live * survival * p;
                }
            }
            masses = next_mass;
        }
    }
    let [conversion_mass, call_mass, put_mass, default_mass] = outcomes;
    let total = values[0];
    let floor = bonds[0];
    let trigger_approximation =
        crate::conformance::trigger_approximation_reason(contract, config.future_trigger_mode);
    let mut diagnostics = ModelDiagnostics::baseline(contract.state.event_version.clone());
    diagnostics.capability = CapabilityReport {
        status: if trigger_approximation.is_some()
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
            if let Some(reason) = trigger_approximation {
                details.push(reason.into());
            }
            details
        },
    };
    if use_smile || config.jdcev.is_some_and(|p| p.cev_exponent != 0.0) {
        diagnostics.capability.status = CapabilityStatus::Approximation;
        diagnostics.capability.details.push("local-volatility moments on widened stencils; sub-grid advection uses stock-linear interpolation".into());
    }
    diagnostics.capability.details.push(format!(
        "max-transition-second-moment-defect:{max_second_moment_error:.6e}"
    ));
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
    if request.include_probabilities {
        diagnostics
            .capability
            .details
            .push("probabilities:absorbing-forward-policy".into());
    }
    diagnostics.probabilities = ProbabilityDiagnostics {
        conversion: conversion_mass,
        issuer_call: call_mass,
        holder_put: put_mass,
        default: default_mass,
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
        .map(|index| {
            if index == n {
                maturity
            } else {
                maturity * index as f64 / n as f64
            }
        })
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
            let windows = contract
                .spec
                .spec
                .issuer_calls
                .iter()
                .map(|window| (window.start_date, window.end_date, true))
                .chain(
                    contract
                        .spec
                        .spec
                        .holder_puts
                        .iter()
                        .map(|window| (window.start_date, window.end_date, false)),
                );
            for (start, end, call) in windows {
                let mut matching = dates
                    .iter()
                    .enumerate()
                    .filter(|(_, date)| **date >= start && **date <= end)
                    .filter(|(_, date)| {
                        contract.events_on(**date).iter().any(|event| {
                            if call {
                                matches!(event.kind, EventKind::IssuerCall { .. })
                            } else {
                                matches!(event.kind, EventKind::HolderPut { .. })
                            }
                        })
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
    times.extend(crate::afv::conversion_grid_times(contract, maturity));
    if contract
        .spec
        .spec
        .resets
        .iter()
        .any(|r| r.trigger.is_some())
    {
        for day in 1..=(maturity * 365.0).ceil() as i32 {
            let date = contract.valuation_date.add_days(day);
            if contract.calendar.is_business_day(date).unwrap_or(false) {
                times.push(day as f64 / 365.0);
            }
        }
    }
    times.extend(market.curve_knot_times(maturity));
    times.push(0.0);
    times.push(maturity);
    times.sort_by(f64::total_cmp);
    times.dedup();
    times
}

fn node_spot(spot: f64, sigma: f64, time: f64, step: usize, up: usize) -> f64 {
    let adjusted = spot.max(1e-12);
    if sigma <= 1e-12 {
        return adjusted;
    }
    // Jarrow--Rudd centering is paired with its exponential-matching probability.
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
            (dividend_time > 0.0).then_some((dividend_time, dividend.amount))
        })
        .collect::<Vec<_>>();
    let mut result = Vec::with_capacity(times.len());
    for time in times {
        let mut value = 0.0;
        if policy != DiscreteDividendPolicy::JumpInterpolation {
            for (dividend_time, amount) in &future_dividends {
                if *dividend_time < *time - 1e-12 {
                    let sigma = market
                        .equity_surface
                        .as_ref()
                        .map_or(0.0, |s| s.flat_volatility);
                    let carry = lattice_carry_rate(market, *dividend_time, *time, sigma)?;
                    // exp(∫(r-b_eff)) = P(0,t_i)/P(0,t) exp(-∫b_eff).
                    value += amount * (carry * (*time - *dividend_time)).exp();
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

fn forward_pullback_mass(spots: &[f64], masses: &[f64], target: impl Fn(f64) -> f64) -> Vec<f64> {
    let mut output = vec![0.0; masses.len()];
    for (i, &mass) in masses.iter().enumerate() {
        let x = target(spots[i]);
        if x <= spots[0] {
            output[0] += mass;
        } else if x >= spots[spots.len() - 1] {
            output[spots.len() - 1] += mass;
        } else {
            let hi = spots.partition_point(|s| *s < x).max(1);
            let w = (x - spots[hi - 1]) / (spots[hi] - spots[hi - 1]);
            output[hi - 1] += mass * (1.0 - w);
            output[hi] += mass * w;
        }
    }
    output
}

fn record_stop(
    stopping: &mut Option<Vec<[f64; 4]>>,
    index: usize,
    outcome: usize,
    probability: f64,
) {
    if let Some(stopping) = stopping {
        for weight in &mut stopping[index] {
            *weight *= 1.0 - probability;
        }
        stopping[index][outcome] += probability;
    }
}

impl TfLatticeResult {
    /// Mutually exclusive [conversion, call, put, default, redemption] outcomes.
    /// `None` when probability diagnostics were not requested.
    pub fn outcome_probabilities(&self) -> Option<[f64; 5]> {
        if !self
            .diagnostics
            .capability
            .details
            .iter()
            .any(|detail| detail == "probabilities:absorbing-forward-policy")
        {
            return None;
        }
        let p = self.diagnostics.probabilities;
        Some([
            p.conversion,
            p.issuer_call,
            p.holder_put,
            p.default,
            (1.0 - p.conversion - p.issuer_call - p.holder_put - p.default).max(0.0),
        ])
    }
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
                let sum = p_left.max(0.0) + p_center.max(0.0) + p_right.max(0.0);
                best = Some(vec![
                    (left, p_left.max(0.0) / sum),
                    (center, p_center.max(0.0) / sum),
                    (
                        right,
                        1.0 - (p_left.max(0.0) / sum + p_center.max(0.0) / sum),
                    ),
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

/// Checked nonnegative price-space quadrature; infeasible support is never a variance fallback.
pub fn try_willow_price_moment_row(
    nodes: &[f64],
    mean: f64,
    second: f64,
) -> Result<Vec<(usize, f64)>, CbPricingError> {
    if nodes.is_empty()
        || nodes.iter().any(|x| !x.is_finite() || *x <= 0.0)
        || nodes.windows(2).any(|w| w[0] > w[1])
        || !mean.is_finite()
        || !second.is_finite()
        || mean <= 0.0
        || second < mean * mean
    {
        return Err(CbPricingError::InvalidInput(
            "invalid Willow price moments".into(),
        ));
    }
    if second == mean * mean
        && let Some(i) = nodes
            .iter()
            .position(|&v| (v - mean).abs() <= 16.0 * f64::EPSILON * mean)
    {
        return Ok(vec![(i, 1.0)]);
    }
    if nodes.len() < 3 || nodes.windows(2).any(|w| w[0] == w[1]) {
        return Err(CbPricingError::InvalidInput(
            "degenerate Willow variance support".into(),
        ));
    }
    let row = willow_three_point_row(nodes, mean, second);
    let mass: f64 = row.iter().map(|(_, p)| p).sum();
    let m: f64 = row.iter().map(|(j, p)| p * nodes[*j]).sum();
    let v: f64 = row.iter().map(|(j, p)| p * nodes[*j] * nodes[*j]).sum();
    if row.iter().any(|(_, p)| *p < 0.0)
        || (mass - 1.0).abs() > 1e-12
        || (m - mean).abs() > 1e-11 * mean
        || (v - second).abs() > 1e-11 * second
    {
        return Err(CbPricingError::InvalidInput(
            "insufficient Willow price-moment support".into(),
        ));
    }
    Ok(row)
}

/// Price a resolved convertible with a fixed-width Ma--Xu--Yuan Willow Tree.
/// Shares TF input validation, but rolls its own quantile grid and event waterfall.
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
    let tf_config = TfLatticeConfig {
        steps_per_year: config.steps_per_year,
        max_steps: config.max_steps,
        future_trigger_mode: config.future_trigger_mode,
        jdcev: config.jdcev,
        enable_extended_clauses: config.enable_extended_clauses,
        dilution: config.dilution,
        mandatory_terms: config.mandatory_terms,
        use_volatility_smile: config.use_volatility_smile,
        ..TfLatticeConfig::default()
    };
    validate_lattice_inputs(contract, market, &tf_config, request)?;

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
    let canonical_dividends = canonical_dividends(contract, market);
    let mut canonical_market = market.clone();
    canonical_market.dividends = canonical_dividends;
    let market = &canonical_market;
    let principal_schedule = crate::afv::IntervalPrincipal::new(contract)?;
    check_time_count(maturity, config.steps_per_year, config.max_steps)?;
    let uniform_steps = (maturity * config.steps_per_year as f64).ceil().max(1.0) as usize;
    if uniform_steps
        .checked_add(1)
        .and_then(|n| n.checked_mul(config.spatial_nodes))
        .is_none_or(|n| n > 4_000_000)
    {
        return Err(CbPricingError::ResourceLimit(
            "Willow time/state grid exceeds resource bound before allocation".into(),
        ));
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
            let _ = row_index;
            {
                max_transition_moment_error = max_transition_moment_error
                    .max((row_sum - 1.0).abs())
                    .max((row_mean - mean).abs())
                    .max((row_second - second_moment).abs());
            }
        }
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
    let mut default_center = 0.0_f64;
    for step in 1..times.len() {
        let time = times[step].max(0.0);
        if config.jdcev.is_some_and(|p| p.compensate_default_drift) {
            let left = times[step - 1];
            let h = market.average_hazard_rate(left, time);
            let reference = effective_spot * default_center.exp();
            let h = config.jdcev.map_or(h, |p| p.local_hazard(reference, h));
            default_center += h * contract.spec.spec.default_terms.equity_loss * (time - left);
        }
        let carry = lattice_carry_rate(market, 0.0, time, base_sigma)? + default_center / time;
        spot_params[step] = (
            carry - 0.5 * flat_sigma * flat_sigma,
            flat_sigma * time.sqrt(),
        );
    }
    let willow_spot = |step: usize, node: usize| -> f64 {
        let time = times[step];
        let (mu, vol_time) = spot_params[step];
        (effective_spot * (mu * time + vol_time * nodes[node]).exp() - dividend_pv[step]).max(1e-12)
    };

    if needs_persistent_event_lattice(contract, market, config.future_trigger_mode) {
        let result = persistent_event_lattice(
            contract,
            market,
            &tf_config,
            request,
            &times,
            |k| {
                if k == 0 {
                    vec![effective_spot]
                } else {
                    let (mu, v) = spot_params[k];
                    nodes
                        .iter()
                        .map(|z| effective_spot * (mu * times[k] + v * z).exp())
                        .collect()
                }
            },
            |k, j, carry, local_sigma| {
                let dt = times[k + 1] - times[k];
                let raw_spot = |step: usize, node: usize| {
                    let (mu, vol_time) = spot_params[step];
                    effective_spot * (mu * times[step] + vol_time * nodes[node]).exp()
                };
                let destinations: Vec<_> = (0..nodes.len()).map(|i| raw_spot(k + 1, i)).collect();
                let spot = if k == 0 {
                    effective_spot
                } else {
                    raw_spot(k, j)
                };
                let forward = spot * (carry * dt).exp();
                try_willow_price_moment_row(
                    &destinations,
                    forward,
                    forward * forward * (local_sigma * local_sigma * dt).exp(),
                )
            },
        )?;
        return Ok(WillowTreeCbResult {
            total_price: result.total_price,
            clean_price: result.total_price
                - crate::analytics::accrued_interest_per_100(contract)
                    * contract.spec.spec.face_per_unit
                    / 100.0,
            bond_floor: result.bond_floor,
            option_value: result.equity_value,
            spatial_nodes: nodes.len(),
            time_steps,
            max_transition_moment_error,
            diagnostics: result.diagnostics,
        });
    }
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
    let terminal_common = crate::resolve::common_due_cash(contract, terminal_events);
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

    let apply_willow_events = |event_date: Option<ql_time::Date>,
                               time: f64,
                               terminal: bool,
                               mut value: f64,
                               mut bond: f64,
                               spot: f64,
                               rf: f64,
                               borrow: f64,
                               local_hazard: f64,
                               local_sigma: f64|
     -> Result<(f64, f64), CbPricingError> {
        let date = crate::afv::conversion_eligibility_date(contract, time);
        let events = event_date.map_or(&[][..], |date| contract.events_on(date));
        if let Some(event) = events.iter().find(|e| matches!(e.kind, EventKind::Default)) {
            let cash = default_settlement(contract, event.date, event.cash_amount);
            return Ok((cash, cash));
        }
        let has_exercise_event = events.iter().any(|event| event.kind.is_exercise());
        let terms_before_step = conversion_terms_at(contract, Some(date), false);
        let terms_after_step = conversion_terms_at(contract, Some(date), true);
        let conversion_available = if terminal {
            conversion_allowed
        } else {
            contract
                .conversion_is_available(crate::afv::conversion_eligibility_date(contract, time))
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
                    if !terminal && !crate::resolve::is_common_due_cash(contract, event) {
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
                        let called_bond = call_cash_component(
                            value,
                            bond,
                            conversion_available,
                            conversion,
                            *price,
                            *notice_days,
                            effective_call,
                        );
                        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                            && trigger.is_some()
                        {
                            value =
                                activation * value.min(effective_call) + (1.0 - activation) * value;
                            bond = activation * called_bond + (1.0 - activation) * bond;
                        } else if value >= effective_call {
                            if value > effective_call {
                                value = activation * effective_call + (1.0 - activation) * value;
                            }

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
                        let put_bond = put_cash_component(value, bond, effective_put);
                        if config.future_trigger_mode == FutureTriggerMode::ExactDiscreteState
                            && trigger.is_some()
                        {
                            let put = value.max(effective_put);
                            value = activation * put + (1.0 - activation) * value;
                            bond = activation * put_bond + (1.0 - activation) * bond;
                        } else if value < effective_put {
                            value = activation * effective_put + (1.0 - activation) * value;
                            bond = activation * put_bond + (1.0 - activation) * bond;
                        }
                    }
                }
                EventKind::CorporateAction(action) => {
                    let (adjusted_spot, adjusted_ratio) = adjusted_equity_terms(
                        &contract.spec,
                        current_conversion_price_before_step,
                        ratio_before_step,
                        spot,
                        action,
                    );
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
                            let conversion = diluted(
                                ratio_before_step * (current_conversion_price_before_step / *price),
                            ) * spot;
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
        let common = crate::resolve::common_due_cash(contract, events);
        Ok((value + common, bond + common))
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
                terms.mandatory_payoff(
                    contract.state.outstanding_principal,
                    ratio_after,
                    spot,
                    config.dilution.as_ref(),
                ),
                0.0,
            )
        } else {
            (
                terminal_cash - terminal_common,
                terminal_cash - terminal_common,
            )
        };
        {
            (value, bond) = apply_willow_events(
                terminal_date,
                maturity,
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
        let dt = times[step + 1] - times[step];
        let rf = market.instantaneous_rate(times[step], times[step + 1]);
        let borrow = rf - lattice_carry_rate(market, times[step], times[step + 1], base_sigma)?;
        let hazard = market
            .average_hazard_rate(times[step], times[step + 1])
            .max(0.0);
        let df_rf = (-rf * dt).exp();
        let df_credit = (-(rf + hazard) * dt).exp();
        let default_probability = 1.0 - (-hazard * dt).exp();
        let recovery_cash =
            df_rf * default_probability * principal_schedule.at(times[step]) * recovery;
        let rho = (times[step] / times[step + 1])
            .sqrt()
            .clamp(0.0, 1.0 - 1e-14);
        let variance = 1.0 - rho * rho;
        let step_date = crate::afv::exact_event_date(contract, times[step]);
        let ratio_after_step = conversion_terms_at(
            contract,
            Some(crate::afv::numerical_date(contract, times[step])),
            true,
        )
        .1;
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
                let destinations: Vec<_> =
                    (0..nodes.len()).map(|j| willow_spot(step + 1, j)).collect();
                let forward = spot * ((rf - borrow + comp_drift) * dt).exp();
                let local_row = willow_three_point_row(
                    &destinations,
                    forward,
                    forward * forward * (local_sigma * local_sigma * dt).exp(),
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
                let cash_rec = principal_schedule.at(times[step]) * recovery;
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
                    (if config.jdcev.is_some_and(|p| p.compensate_default_drift) {
                        df_credit_local
                    } else {
                        df_rf
                    }) * (expected_value_local - expected_bond_local)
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
            crate::afv::apply_corporate_action_jumps(
                contract,
                date,
                &step_spots,
                &mut next_values,
                &mut next_bonds,
            );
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
                times[step],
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
    let dt = times[1] - times[0];
    let rf = market.instantaneous_rate(times[0], times[1]);
    let borrow = rf - lattice_carry_rate(market, times[0], times[1], base_sigma)?;
    let hazard = market.average_hazard_rate(times[0], times[1]).max(0.0);
    let df_rf = (-rf * dt).exp();
    let df_credit = (-(rf + hazard) * dt).exp();
    let default_probability = 1.0 - (-hazard * dt).exp();
    let recovery_cash = df_rf * default_probability * principal_schedule.at(times[0]) * recovery;
    let spot = (effective_spot - dividend_pv[0]).max(1e-12);
    let base_s = node_base_sigma(spot);
    let local_sigma = config
        .jdcev
        .map_or(base_s, |params| params.local_volatility(spot, base_s));
    let local_hazard = config
        .jdcev
        .map_or(hazard, |params| params.local_hazard(spot, hazard));
    let compensation = if config.jdcev.is_some_and(|p| p.compensate_default_drift) {
        local_hazard * equity_loss
    } else {
        0.0
    };
    let forward = spot * ((rf - borrow + compensation) * dt).exp();
    let destinations: Vec<_> = (0..nodes.len()).map(|j| willow_spot(1, j)).collect();
    let root_row = if flat_sigma > 1e-12 {
        willow_three_point_row(
            &destinations,
            forward,
            forward * forward * (local_sigma * local_sigma * dt).exp(),
        )
    } else {
        vec![(nodes.len() / 2, 1.0)]
    };
    let expected_value = root_row.iter().map(|(j, p)| p * values[*j]).sum::<f64>();
    let expected_bond = root_row.iter().map(|(j, p)| p * bonds[*j]).sum::<f64>();
    let step_date = crate::afv::exact_event_date(contract, times[0]);
    let ratio_after_step = step_date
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
        let cash_rec = principal_schedule.at(times[0]) * recovery;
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
            (if config.jdcev.is_some_and(|p| p.compensate_default_drift) {
                df_credit_local
            } else {
                df_rf
            }) * (expected_value - expected_bond)
                + ce_bond
                + df_rf * def_prob_local * default_payoff_val,
            ce_bond + df_rf * def_prob_local * default_payoff_bond,
        )
    };
    (value, bond) = apply_willow_events(
        step_date,
        times[0],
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
    let clean_price = total_price
        - crate::analytics::accrued_interest_per_100(contract) * contract.spec.spec.face_per_unit
            / 100.0;
    let mut diagnostics = ModelDiagnostics::baseline(contract.state.event_version.clone());
    diagnostics.capability.status = CapabilityStatus::Approximation;
    diagnostics.capability.details = contract.capability_status.clone();
    if let Some(reason) =
        crate::conformance::trigger_approximation_reason(contract, config.future_trigger_mode)
    {
        diagnostics.capability.details.push(reason.into());
    }
    diagnostics.convergence.grid_sizes = vec![config.spatial_nodes];
    diagnostics.convergence.time_steps = vec![time_steps];
    diagnostics.convergence.values = vec![total_price];
    diagnostics.convergence.absolute_errors = vec![0.0];
    diagnostics.convergence.tolerance = request.convergence_tolerance;
    diagnostics.boundaries.policy = "willow-quantile".into();
    if request.include_probabilities {
        diagnostics
            .warnings
            .push("Willow exercise probabilities are not accumulated".into());
    }
    diagnostics.boundaries.lower_value = total_price;
    diagnostics.boundaries.upper_value = total_price;
    diagnostics.boundaries.lower_finite = total_price.is_finite();
    diagnostics.boundaries.upper_finite = total_price.is_finite();
    diagnostics.action_trace.event_count = contract.event_book.events.len();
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

fn check_time_count(
    maturity: f64,
    steps_per_year: usize,
    max_steps: usize,
) -> Result<(), CbPricingError> {
    let count = (maturity * steps_per_year as f64).ceil().max(1.0);
    if !count.is_finite() || count >= usize::MAX as f64 || count > max_steps as f64 {
        return Err(CbPricingError::ResourceLimit(
            "uniform lattice steps exceed max_steps before allocation".into(),
        ));
    }
    Ok(())
}

fn canonical_dividends(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
) -> Vec<crate::market::DiscreteDividend> {
    let mut dividends = market.dividends.clone();
    for event in &contract.event_book.events {
        if matches!(event.kind, EventKind::Dividend)
            && !market.dividends.iter().any(|d| d.date == event.date)
        {
            dividends.push(crate::market::DiscreteDividend {
                date: event.date,
                amount: event.cash_amount,
            });
        }
    }
    dividends.sort_by_key(|d| d.date);
    dividends
}

#[allow(clippy::too_many_arguments)]
fn prepare_tf_geometry(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &TfLatticeConfig,
    maturity: f64,
    sigma: f64,
    effective_spot: f64,
    base_sigma: f64,
    use_smile: bool,
    node_base_sigma: impl Fn(f64) -> f64,
) -> Result<(Vec<f64>, LatticeGeometry), CbPricingError> {
    check_time_count(maturity, config.steps_per_year, config.max_steps)?;
    let uniform_steps = (maturity * config.steps_per_year as f64).ceil().max(1.0) as usize;
    if uniform_steps
        .checked_add(1)
        .and_then(|n| uniform_steps.checked_add(2).and_then(|m| n.checked_mul(m)))
        .and_then(|n| n.checked_div(2))
        .is_none_or(|n| n > config.max_nodes)
    {
        return Err(CbPricingError::ResourceLimit(
            "uniform lattice nodes exceed max_nodes before allocation".into(),
        ));
    }
    let times = build_time_grid(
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
    let mut geometry = LatticeGeometry::new(
        &times,
        sigma,
        effective_spot,
        base_sigma,
        market,
        config.strategy,
        (use_smile
            && !matches!(
                market.equity_smile,
                Some(crate::market::EquityVolSmileSource::Flat(_))
            ))
            || config.jdcev.is_some(),
    )?;
    if sigma <= 1e-8 && config.jdcev.is_some_and(|p| p.compensate_default_drift) {
        for step in 0..steps {
            let dt = times[step + 1] - times[step];
            let h = market.average_hazard_rate(times[step], times[step + 1]);
            let spot = geometry.spot(step, 0);
            let h = config.jdcev.map_or(h, |p| p.local_hazard(spot, h));
            geometry.centers[step + 1] = geometry.centers[step]
                + (geometry.carries[step] + h * contract.spec.spec.default_terms.equity_loss) * dt;
        }
    }
    if let Some(h) = geometry.spacing {
        geometry.widths.push(0);
        geometry.offsets.push(0);
        for step in 0..steps {
            let dt = times[step + 1] - times[step];
            let hazard = market.average_hazard_rate(times[step], times[step + 1]);
            let center = geometry.centers[step + 1] - geometry.centers[step];
            let mut needed = 1usize;
            for node in 0..geometry.count(step) {
                let spot = geometry.spot(step, node);
                let base = node_base_sigma(spot);
                let vol = config
                    .jdcev
                    .map_or(base, |p| p.local_volatility(spot, base));
                let local_h = config
                    .jdcev
                    .map_or(hazard, |p| p.local_hazard(spot, hazard));
                let comp = if config.jdcev.is_some_and(|p| p.compensate_default_drift) {
                    local_h * contract.spec.spec.default_terms.equity_loss
                } else {
                    0.0
                };
                let mean = ((geometry.carries[step] + comp) * dt - center).exp_m1();
                let second = ((2.0 * (geometry.carries[step] + comp) + vol * vol) * dt
                    - 2.0 * center)
                    .exp_m1()
                    - 2.0 * mean;
                let mut k = ((vol * (3.0 * dt).sqrt()) / h).ceil().max(1.0) as usize;
                loop {
                    if k > config.max_steps || !second.is_finite() {
                        return Err(CbPricingError::ResourceLimit(
                            "local-variance stencil exceeds grid bound".into(),
                        ));
                    }
                    let up = (k as f64 * h).exp_m1();
                    let down = (-(k as f64) * h).exp_m1();
                    let pu = (second - down * mean) / (up * (up - down));
                    let pd = (second - up * mean) / (down * (down - up));
                    if pu >= 0.0 && pd >= 0.0 && pu + pd <= 1.0 {
                        break;
                    }
                    if pu < 0.0 || pd < 0.0 {
                        k = (mean.ln_1p().abs() / h).ceil() as usize + 1;
                        break;
                    }
                    k += 1;
                }
                needed = needed.max(k);
            }
            let next_width = geometry.widths[step]
                .checked_add(needed)
                .ok_or_else(|| CbPricingError::ResourceLimit("lattice width overflow".into()))?;
            let offset = geometry.offsets[step]
                .checked_add(geometry.count(step))
                .ok_or_else(|| {
                    CbPricingError::ResourceLimit("lattice node count overflow".into())
                })?;
            if next_width
                .saturating_mul(2)
                .saturating_add(1)
                .saturating_add(offset)
                > config.max_nodes
            {
                return Err(CbPricingError::ResourceLimit(
                    "widened lattice exceeds max_nodes".into(),
                ));
            }
            geometry.widths.push(next_width);
            geometry.offsets.push(offset);
        }
        geometry
            .offsets
            .push(geometry.offsets[steps] + geometry.count(steps));
    }
    let total_nodes = geometry.offset(steps + 1);
    if total_nodes > config.max_nodes {
        return Err(CbPricingError::ResourceLimit(format!(
            "{} lattice nodes exceed {}",
            total_nodes, config.max_nodes
        )));
    }
    Ok((times, geometry))
}

pub(crate) fn check_tf_geometry(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &TfLatticeConfig,
    maturity: f64,
) -> Result<(), CbPricingError> {
    let mut market = market.clone();
    market.dividends = canonical_dividends(contract, &market);
    let base = market.equity_surface.map_or(0.0, |s| s.flat_volatility);
    let flat = market.effective_volatility(base);
    let spot = market.effective_spot();
    let smile = config.use_volatility_smile && market.equity_smile.is_some();
    let local = |spot| {
        if smile {
            market.local_smile_volatility(spot, base)
        } else {
            flat
        }
    };
    let sigma = if smile {
        local(contract.state.conversion_price.max(spot * 1e-4))
    } else {
        flat
    };
    prepare_tf_geometry(
        contract, &market, config, maturity, sigma, spot, base, smile, local,
    )
    .map(|_| ())
}

fn needs_persistent_event_lattice(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    mode: FutureTriggerMode,
) -> bool {
    (mode == FutureTriggerMode::ExactDiscreteState
        && c.spec.spec.resets.iter().any(|r| r.trigger.is_some()))
        || c.event_grid
            .dates
            .iter()
            .any(|d| crate::resolve::passive_actions_on(c, m, *d).len() > 1)
}

/// Executed reset bits are distinct from rolling close histories. Each bit selects
/// a complete conversion-term layer, so later observations use the executed strike.
pub(crate) struct LatticeResetLayers {
    pub(crate) legal: crate::pide::LegalLayers,
    pub(crate) variants: Vec<ResolvedConvertibleBond>,
    pub(crate) resets: Vec<String>,
}
impl LatticeResetLayers {
    pub(crate) fn new(
        c: &ResolvedConvertibleBond,
        max: usize,
        exact: bool,
    ) -> Result<Self, CbPricingError> {
        let legal = if exact {
            crate::pide::LegalLayers::for_delivery(c, max)?
        } else {
            crate::pide::LegalLayers {
                triggers: vec![],
                count: 1,
                initial: 0,
            }
        };
        let resets: Vec<_> = c
            .event_book
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    EventKind::Reset {
                        trigger: Some(_),
                        ..
                    }
                ) && e.date >= c.valuation_date
            })
            .map(|e| e.source_id.clone())
            .collect();
        let count = 1usize
            .checked_shl(resets.len() as u32)
            .filter(|n| n.checked_mul(legal.count).is_some_and(|v| v <= max))
            .ok_or_else(|| {
                CbPricingError::ResourceLimit("persistent lattice reset/history product".into())
            })?;
        if count
            .checked_mul(c.event_book.events.len().max(1))
            .is_none_or(|n| n > 4_000_000)
        {
            return Err(CbPricingError::ResourceLimit(
                "persistent reset term storage".into(),
            ));
        }
        let mut variants = Vec::with_capacity(count);
        for mask in 0..count {
            let mut v = crate::pide::root_reset_anchor(c);
            v.state.reset_active = false;
            for event in &mut v.event_book.events {
                if let Some(j) = resets.iter().position(|id| *id == event.source_id)
                    && let EventKind::Reset { price, trigger, .. } = &mut event.kind
                {
                    if mask & (1 << j) == 0 {
                        *price = 0.0;
                    }
                    *trigger = None;
                }
            }
            variants.push(crate::pide::root_reset_anchor(&v));
        }
        Ok(Self {
            legal,
            variants,
            resets,
        })
    }
    pub(crate) fn terms(&self, mask: usize, date: ql_time::Date, close: bool) -> (f64, f64) {
        if !close {
            return conversion_terms_at(&self.variants[mask], Some(date), true);
        }
        let mut c = self.variants[mask].clone();
        for e in &mut c.event_book.events {
            if e.date == date && self.resets.contains(&e.source_id) {
                e.kind = EventKind::MakeWhole;
            }
        }
        conversion_terms_at(&c, Some(date), true)
    }
    pub(crate) fn notice_terms(
        &self,
        mask: usize,
        date: ql_time::Date,
        start: ql_time::Date,
        close: bool,
    ) -> (f64, f64) {
        let mut c = self.variants[mask].clone();
        for e in &mut c.event_book.events {
            if (e.date > start
                && matches!(
                    e.kind,
                    EventKind::Reset { .. }
                        | EventKind::CorporateAction(
                            crate::contract::CorporateAction::DownwardReset { .. }
                        )
                ))
                || (close && e.date == date && self.resets.contains(&e.source_id))
            {
                e.kind = EventKind::MakeWhole;
            }
        }
        conversion_terms_at(&c, Some(date), true)
    }
    pub(crate) fn active(
        &self,
        c: &ResolvedConvertibleBond,
        history: usize,
        e: &crate::events::ResolvedEvent,
        spot: f64,
        strike: f64,
        mode: FutureTriggerMode,
    ) -> Result<bool, CbPricingError> {
        let rule = match &e.kind {
            EventKind::Reset { trigger, .. }
            | EventKind::IssuerCall { trigger, .. }
            | EventKind::HolderPut { trigger, .. } => trigger.as_ref(),
            _ => None,
        };
        let Some(rule) = rule else {
            return Ok(true);
        };
        if mode == FutureTriggerMode::ExactDiscreteState {
            let owner = crate::resolve::clause_owner(c, e)?;
            let layer = self
                .legal
                .triggers
                .iter()
                .find(|t| t.owner == owner)
                .ok_or_else(|| {
                    CbPricingError::InvalidRequest("missing lattice clause owner".into())
                })?;
            Ok(layer
                .space
                .active(history / layer.stride % layer.space.state_count))
        } else if mode == FutureTriggerMode::FrozenTriggerStatus {
            crate::resolve::frozen_clause_active(c, e)
        } else {
            Ok(rule.qualifies(spot.max(f64::MIN_POSITIVE), strike))
        }
    }
}

#[derive(Clone, Copy, Default)]
struct LayerValue {
    value: f64,
    cash: f64,
    outcomes: [f64; 4],
}
impl LayerValue {
    fn stop(value: f64, cash: f64, action: usize) -> Self {
        let mut outcomes = [0.0; 4];
        outcomes[action] = 1.0;
        Self {
            value,
            cash,
            outcomes,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn persistent_event_lattice(
    c: &ResolvedConvertibleBond,
    m: &ConvertibleMarketSnapshot,
    cfg: &TfLatticeConfig,
    request: &DiagnosticsRequest,
    times: &[f64],
    spots: impl Fn(usize) -> Vec<f64>,
    row: impl Fn(usize, usize, f64, f64) -> Result<Vec<(usize, f64)>, CbPricingError>,
) -> Result<TfLatticeResult, CbPricingError> {
    if cfg.dividend_policy == DiscreteDividendPolicy::StrictReject && !m.dividends.is_empty() {
        return Err(CbPricingError::UnsupportedClause(
            "discrete dividends rejected by strict lattice policy".into(),
        ));
    }
    let layers = LatticeResetLayers::new(
        c,
        cfg.max_trigger_states,
        cfg.future_trigger_mode == FutureTriggerMode::ExactDiscreteState,
    )?;
    let states = layers.legal.count * layers.variants.len();
    let counts: Vec<_> = (0..times.len()).map(|k| spots(k).len()).collect();
    let nodes = counts.iter().try_fold(0usize, |a, n| a.checked_add(*n));
    if nodes
        .and_then(|n| n.checked_mul(states))
        .and_then(|n| n.checked_mul(6))
        .is_none_or(|n| n > cfg.max_nodes.saturating_mul(6))
    {
        return Err(CbPricingError::ResourceLimit(
            "lattice node/history/reset work product".into(),
        ));
    }
    let sigma = m.equity_surface.as_ref().unwrap().flat_volatility;
    let mut actions = std::collections::BTreeMap::new();
    for &t in times {
        let date = c.valuation_date.add_days((365.0 * t).round() as i32);
        if (date - c.valuation_date) as f64 / 365.0 == t && t > 0.0 {
            actions.insert(date, crate::resolve::passive_actions_on(c, m, date));
        }
    }
    // The coordinate map is carried forward once; no post-action term ever
    // multiplies a cum-action spot. Affine maps commute with deterministic carry.
    let interpolate_actions =
        cfg.dividend_policy == DiscreteDividendPolicy::JumpInterpolation && sigma > 1e-8;
    let mapped_spots = |k: usize, inclusive: bool| -> Result<Vec<f64>, CbPricingError> {
        let t = times[k];
        let mut out = spots(k);
        for (&date, maps) in &actions {
            let at = (date - c.valuation_date) as f64 / 365.0;
            if at > t || (!inclusive && at == t) {
                break;
            }
            if interpolate_actions && at < t {
                continue;
            }
            let growth = if t > at {
                (lattice_carry_rate(m, at, t, sigma)? * (t - at)).exp()
            } else {
                1.0
            };
            for s in &mut out {
                for a in maps {
                    *s = crate::resolve::corporate_action_spot(*s / growth, a) * growth;
                }
            }
        }
        Ok(out)
    };
    let base_recovery = m
        .credit_recovery
        .unwrap_or(c.spec.spec.default_terms.recovery_rate);
    let recovery =
        if c.spec.spec.credit_support.secured || c.spec.spec.credit_support.guarantor.is_some() {
            base_recovery + 0.25 * (1.0 - base_recovery)
        } else {
            base_recovery
        };
    let equity_loss = c.spec.spec.default_terms.equity_loss;
    let local_credit = cfg.use_volatility_smile && m.equity_smile.is_some()
        || cfg.jdcev.is_some()
        || equity_loss != 1.0
        || matches!(
            c.spec.spec.default_terms.policy,
            DefaultResolutionPolicy::StockSettlement
                | DefaultResolutionPolicy::EquityAndBondRecovery
        );
    let mut next = vec![LayerValue::default(); states * counts.last().copied().unwrap_or(1)];
    for k in (0..times.len()).rev() {
        let terminal = k + 1 == times.len();
        let t = times[k];
        let date = c.valuation_date.add_days((t * 365.0).round() as i32);
        let exact = (date - c.valuation_date) as f64 / 365.0 == t;
        let legal_date = crate::afv::conversion_eligibility_date(c, t);
        let events = if exact { c.events_on(date) } else { &[] };
        let stocks = mapped_spots(k, true)?;
        let raw = spots(k);
        let destinations = if !terminal && interpolate_actions {
            spots(k + 1)
        } else {
            vec![]
        };
        let pre_market = if exact
            && !events
                .iter()
                .any(|e| matches!(e.kind, EventKind::Dividend | EventKind::CorporateAction(_)))
            && m.dividends.iter().any(|d| d.date == date)
        {
            Some(mapped_spots(k, false)?)
        } else {
            None
        };
        let n = stocks.len();
        let mut current = vec![LayerValue::default(); states * n];
        let (dt, rf, h) = if terminal {
            (0.0, 0.0, 0.0)
        } else {
            (
                times[k + 1] - t,
                m.instantaneous_rate(t, times[k + 1]),
                m.average_hazard_rate(t, times[k + 1]),
            )
        };
        let df = (-rf * dt).exp();
        let carry = if terminal {
            0.0
        } else {
            lattice_carry_rate(m, t, times[k + 1], sigma)?
        };
        for mask in 0..layers.variants.len() {
            let observation_strike = layers.terms(mask, legal_date, true).0;
            for history in 0..layers.legal.count {
                for (j, &stock) in stocks.iter().enumerate() {
                    let observed = if exact && c.calendar.is_business_day(date)? {
                        layers
                            .legal
                            .observe(history, date, stock, observation_strike, k == 0)
                    } else {
                        history
                    };
                    let mut executed = mask;
                    for e in events {
                        if let Some(bit) = layers.resets.iter().position(|id| *id == e.source_id)
                            && layers.active(
                                c,
                                observed,
                                e,
                                stock,
                                observation_strike,
                                cfg.future_trigger_mode,
                            )?
                        {
                            executed |= 1 << bit;
                        }
                    }
                    let (strike, ratio) = layers.terms(executed, legal_date, false);
                    let base_sigma = if cfg.use_volatility_smile && m.equity_smile.is_some() {
                        m.local_smile_volatility(stock, sigma)
                    } else {
                        m.effective_volatility(sigma)
                    };
                    let local_sigma = cfg
                        .jdcev
                        .map_or(base_sigma, |p| p.local_volatility(stock, base_sigma));
                    let local_hazard = cfg.jdcev.map_or(h, |p| p.local_hazard(stock, h));
                    let survival = (-local_hazard * dt).exp();
                    let compensated = cfg.jdcev.is_some_and(|p| p.compensate_default_drift);
                    let drift = carry
                        + if compensated {
                            local_hazard * equity_loss
                        } else {
                            0.0
                        };
                    let idx = executed * layers.legal.count + observed;
                    let common = crate::resolve::common_due_cash(c, events);
                    let mut v = if terminal {
                        let cash = event_cash(c, Some(date)) - common;
                        LayerValue {
                            value: cash,
                            cash,
                            ..Default::default()
                        }
                    } else {
                        let mut v = LayerValue::default();
                        for (q, p) in row(k, j, drift, local_sigma)? {
                            let child = if interpolate_actions && stocks[j] != raw[j] {
                                interpolate_layer_value(
                                    &destinations,
                                    &next[idx * counts[k + 1]..(idx + 1) * counts[k + 1]],
                                    destinations[q] * stocks[j] / raw[j],
                                )
                            } else {
                                next[idx * counts[k + 1] + q]
                            };
                            v.value += p * child.value;
                            v.cash += p * child.cash;
                            for a in 0..4 {
                                v.outcomes[a] += p * child.outcomes[a] * survival;
                            }
                        }
                        let equity_df = if compensated { df * survival } else { df };
                        v.value = equity_df * (v.value - v.cash) + df * survival * v.cash;
                        v.cash *= df * survival;
                        let cash_rec = c.outstanding_principal_after_events_at(t) * recovery;
                        let stock_rec = diluted_conversion_ratio(ratio, cfg.dilution.as_ref())
                            * (1.0 - equity_loss)
                            * stock;
                        let (default_total, default_cash) = if matches!(
                            c.spec.spec.default_terms.policy,
                            DefaultResolutionPolicy::StockSettlement
                        ) {
                            (stock_rec, 0.0)
                        } else {
                            (
                                if local_credit {
                                    cash_rec.max(stock_rec)
                                } else {
                                    cash_rec
                                },
                                cash_rec,
                            )
                        };
                        v.value += df * (1.0 - survival) * default_total;
                        v.cash += df * (1.0 - survival) * default_cash;
                        v.outcomes[3] += 1.0 - survival;
                        v
                    };
                    if let Some(e) = events.iter().find(|e| matches!(e.kind, EventKind::Default)) {
                        let cash = default_settlement(c, date, e.cash_amount);
                        v = LayerValue::stop(cash, cash, 3);
                    } else {
                        let available = c.conversion_is_available(legal_date);
                        let parity = diluted_conversion_ratio(ratio, cfg.dilution.as_ref()) * stock;
                        let mut winner = None;
                        for priority in &c.event_book.conflict_policy.priority {
                            for e in events {
                                if exercise_priority(&e.kind) == Some(*priority)
                                    && layers.active(
                                        c,
                                        observed,
                                        e,
                                        stock,
                                        strike,
                                        cfg.future_trigger_mode,
                                    )?
                                {
                                    winner = Some(*priority);
                                    break;
                                }
                            }
                            if winner.is_some() {
                                break;
                            }
                        }
                        for e in events {
                            if !matches!(e.kind, EventKind::MakeWhole)
                                && exercise_priority(&e.kind) != winner
                            {
                                continue;
                            }
                            match &e.kind {
                                EventKind::MandatoryConversion => {
                                    v = LayerValue::stop(parity, 0.0, 0)
                                }
                                EventKind::IssuerCall {
                                    price, notice_days, ..
                                } => {
                                    let ceiling = effective_call_ceiling_with_notice(
                                        *price,
                                        *notice_days,
                                        available,
                                        diluted_conversion_ratio(ratio, cfg.dilution.as_ref()),
                                        stock,
                                        rf,
                                        m.borrow_rate(t)?,
                                        local_hazard,
                                        local_sigma,
                                    );
                                    if v.value >= ceiling {
                                        v = if available && parity >= ceiling {
                                            LayerValue::stop(ceiling, 0.0, 0)
                                        } else {
                                            LayerValue::stop(ceiling, ceiling, 1)
                                        };
                                    }
                                }
                                EventKind::MakeWhole if available => {
                                    let conversion = make_whole_conversion(c, ratio, stock, date)?
                                        * cfg.dilution.as_ref().map_or(1.0, |terms| {
                                            terms.effective_ratio_multiplier(ratio)
                                        })
                                        + e.cash_amount.max(0.0);
                                    if conversion > v.value {
                                        v = LayerValue::stop(conversion, 0.0, 0);
                                    }
                                }
                                EventKind::HolderPut { price, .. } => {
                                    let put = effective_put_floor_with_notice(
                                        *price,
                                        put_notice_days_on(c, date),
                                        rf,
                                        local_hazard,
                                    );
                                    if put > v.value {
                                        v = LayerValue::stop(put, put, 2);
                                    }
                                }
                                _ => {}
                            }
                        }
                        if available && parity > v.value {
                            v = LayerValue::stop(parity, 0.0, 0);
                        }
                        if let Some(terms) = cfg.mandatory_terms.as_ref().filter(|_| terminal) {
                            v = LayerValue::stop(
                                terms.mandatory_payoff(
                                    c.state.outstanding_principal,
                                    ratio,
                                    stock,
                                    cfg.dilution.as_ref(),
                                ),
                                0.0,
                                0,
                            );
                        }
                        if available && let Some(pre) = &pre_market {
                            let cum =
                                diluted_conversion_ratio(ratio, cfg.dilution.as_ref()) * pre[j];
                            if cum > v.value {
                                v = LayerValue::stop(cum, 0.0, 0);
                            }
                        }
                        v.value += common;
                        v.cash += common;
                    }
                    current[(mask * layers.legal.count + history) * n + j] = v;
                }
            }
        }
        next = current;
    }
    let v = next[layers.legal.initial * counts[0]];
    if !v.value.is_finite() || !v.cash.is_finite() {
        return Err(CbPricingError::NonFiniteResult);
    }
    let mut diagnostics = ModelDiagnostics::baseline(c.state.event_version.clone());
    diagnostics.capability.mode = match cfg.dividend_policy {
        DiscreteDividendPolicy::JumpInterpolation => "jump-interpolation",
        DiscreteDividendPolicy::PositiveShift => "positive-shift",
        DiscreteDividendPolicy::StrictReject => "strict",
    }
    .into();
    diagnostics.capability.status = CapabilityStatus::Approximation;
    if let Some(reason) =
        crate::conformance::trigger_approximation_reason(c, cfg.future_trigger_mode)
    {
        diagnostics.capability.details.push(reason.into());
    }
    diagnostics.capability.details.push(
        "composed passive equity maps; finite persistent reset and rolling-close layers".into(),
    );
    diagnostics.probabilities = ProbabilityDiagnostics {
        conversion: v.outcomes[0],
        issuer_call: v.outcomes[1],
        holder_put: v.outcomes[2],
        default: v.outcomes[3],
    };
    diagnostics.action_trace.event_count = c.event_book.events.len();
    diagnostics.action_trace.probabilities = diagnostics.probabilities;
    diagnostics.convergence.values = vec![v.value];
    diagnostics.convergence.grid_sizes = vec![*counts.last().unwrap()];
    diagnostics.convergence.time_steps = vec![times.len() - 1];
    diagnostics.convergence.tolerance = request.convergence_tolerance;
    Ok(TfLatticeResult {
        total_price: v.value,
        bond_floor: v.cash,
        equity_value: (v.value - v.cash).max(0.0),
        conversion_probability: v.outcomes[0],
        issuer_call_probability: v.outcomes[1],
        holder_put_probability: v.outcomes[2],
        grid_times: times.to_vec(),
        node_counts: if request.include_lattice_summary {
            counts
        } else {
            vec![]
        },
        diagnostics,
    })
}

fn interpolate_layer_value(spots: &[f64], values: &[LayerValue], target: f64) -> LayerValue {
    if target < spots[0] {
        let first = values[0];
        return LayerValue {
            value: first.cash + target.max(0.0) / spots[0] * (first.value - first.cash),
            ..first
        };
    }
    let hi = spots
        .partition_point(|s| *s < target)
        .clamp(1, spots.len() - 1);
    let lo = hi - 1;
    let w = (target - spots[lo]) / (spots[hi] - spots[lo]);
    let a = values[lo];
    let b = values[hi];
    LayerValue {
        value: a.value * (1.0 - w) + b.value * w,
        cash: a.cash * (1.0 - w) + b.cash * w,
        outcomes: std::array::from_fn(|i| {
            a.outcomes[i] * (1.0 - w.clamp(0.0, 1.0)) + b.outcomes[i] * w.clamp(0.0, 1.0)
        }),
    }
}
