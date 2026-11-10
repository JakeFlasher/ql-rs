//! Bounded, discrete-close reference games and self-financing hedge books.
//!
//! Histories are exact; the equity model is a lazy CRR chain (ordinary CRR for
//! equal time intervals). No independent trigger probabilities are multiplied.
//! Governance uses supplied legal floors/commitment lengths, not a legal calendar
//! approximation hidden in the solver. Prices and cashflows are per CB unit.

use crate::{
    CbPricingError, ConvertibleMarketSnapshot, CorporateAction, Date, EventKind,
    ExerciseConflictPriority, InstrumentClass, MissingObservationPolicy, ResolvedConvertibleBond,
    TriggerRule,
};
use std::collections::BTreeMap;

// Time-grid allocation bound; rollback itself uses an explicit work stack.
const MAX_GAME_STEPS: usize = 4096;

fn invalid(message: &str) -> CbPricingError {
    CbPricingError::InvalidRequest(message.into())
}

fn finite(values: &[f64]) -> Result<(), CbPricingError> {
    if values.iter().all(|x| x.is_finite()) {
        Ok(())
    } else {
        Err(CbPricingError::NonFiniteResult)
    }
}

fn valid_curve_nodes(times: &[f64], values: &[f64], positive: bool) -> bool {
    !times.is_empty()
        && times.len() == values.len()
        && times.iter().all(|x| x.is_finite() && *x > 0.0)
        && times.windows(2).all(|w| w[0] < w[1])
        && values
            .iter()
            .all(|x| x.is_finite() && if positive { *x > 0.0 } else { *x >= 0.0 })
}

#[derive(Clone, Debug, PartialEq)]
pub struct JointClauseReferenceConfig {
    /// Maximum nodes on the symmetric log-spot axis; never silently clips tails.
    pub spot_nodes: usize,
    pub max_window_days: u8,
    /// Total visited time/spot/strike/history/governance states, not a dense product.
    pub max_joint_states: usize,
    /// Minimum diffusion frequency; every exchange close is retained.
    /// At most 4096 intervals are admitted; reachable states have a separate budget.
    pub steps_per_year: usize,
}

impl Default for JointClauseReferenceConfig {
    fn default() -> Self {
        Self {
            spot_nodes: 513,
            max_window_days: 8,
            max_joint_states: 250_000,
            steps_per_year: 252,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointClauseReferenceResult {
    pub total_price: f64,
    pub cash_bond_component: f64,
    pub equity_component: f64,
    pub joint_state_count: usize,
    pub call_active_at_spot: bool,
    pub put_active_at_spot: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IssuerGovernanceAction {
    Continue,
    AnnounceCall,
    WaiveCall { waiver_trading_days: usize },
    ProposeReset { new_conversion_price: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HolderGovernanceAction {
    Continue,
    Convert,
    DeclarePut,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShareholderVoteStructure {
    /// Stakes are fractions of all existing shares. The controller attends.
    pub controlling_stake: f64,
    pub controlling_holds_cb: bool,
    pub minority_attending_stake: f64,
    /// Fraction of attending minority shares whose owners hold any of this CB.
    pub minority_holds_cb_fraction: f64,
}

impl Default for ShareholderVoteStructure {
    fn default() -> Self {
        Self {
            controlling_stake: 0.4,
            controlling_holds_cb: false,
            minority_attending_stake: 0.4,
            minority_holds_cb_fraction: 0.0,
        }
    }
}

impl ShareholderVoteStructure {
    fn eligible_stakes(&self) -> Result<[f64; 2], CbPricingError> {
        if [
            self.controlling_stake,
            self.minority_attending_stake,
            self.minority_holds_cb_fraction,
        ]
        .iter()
        .any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
            || self.controlling_stake + self.minority_attending_stake > 1.0 + 1e-12
        {
            return Err(invalid(
                "invalid shareholder attendance/CB ownership fractions",
            ));
        }
        Ok([
            if self.controlling_holds_cb {
                0.0
            } else {
                self.controlling_stake
            },
            self.minority_attending_stake * (1.0 - self.minority_holds_cb_fraction),
        ])
    }

    /// Art. 10 recusal removes CB owners from BOTH votes and the denominator.
    /// Indifference is a no vote; no eligible attendance cannot approve a reset.
    pub fn approves_reset(
        &self,
        controlling_wealth_gain: f64,
        minority_wealth_gain: f64,
    ) -> Result<bool, CbPricingError> {
        if !controlling_wealth_gain.is_finite() || !minority_wealth_gain.is_finite() {
            return Err(invalid("non-finite shareholder continuation wealth"));
        }
        Ok(vote_outcome(
            self.eligible_stakes()?,
            [controlling_wealth_gain > 0.0, minority_wealth_gain > 0.0],
        ))
    }
}

fn vote_outcome(stakes: [f64; 2], yes: [bool; 2]) -> bool {
    let attendance = stakes[0] + stakes[1];
    let support = stakes
        .iter()
        .zip(yes)
        .map(|(s, y)| if y { *s } else { 0.0 })
        .sum::<f64>();
    attendance > 0.0 && support >= (2.0 / 3.0) * attendance
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IssuerGovernanceObjective {
    /// Standard zero-sum callable/putable CB benchmark.
    MinimizeFinancingCost,
    /// Maximize discounted existing-shareholder wealth after dilution/distress.
    MaximizeExistingShareholderValue,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbGovernanceGameConfig {
    pub reference: JointClauseReferenceConfig,
    /// Exact governance histories may be longer than the eight-close reference.
    pub max_trigger_window_days: u8,
    pub issuer_objective: IssuerGovernanceObjective,
    pub allow_discretionary_reset: bool,
    pub allow_call_waiver: bool,
    /// Candidate commitments, in exchange sessions, in deterministic tie order.
    pub waiver_trading_days: Vec<usize>,
    /// Caller supplies the applicable commitment; 63 is only a session convention.
    pub minimum_waiver_trading_days: usize,
    /// Board-to-EGM lag. Zero permits a same-close two-stage benchmark.
    pub egm_notice_trading_days: usize,
    /// Empty uses the resolved reset price. Candidates are NEVER rounded below a floor.
    pub reset_conversion_prices: Vec<f64>,
    /// Supplied max(BPS, par, MA20, previous close) at the modeled EGM.
    /// Resolved prospectus/statutory floors also apply. Not an inferred future MA20.
    pub reset_floor_price: f64,
    pub shareholders: ShareholderVoteStructure,
    pub existing_shares: f64,
    pub outstanding_cb_units: f64,
    /// Firm assets follow S/S0; other debt is assumed already deducted.
    pub firm_asset_value: f64,
    pub available_redemption_cash: f64,
    /// Total firm penalty when a cash exit exceeds available_redemption_cash.
    pub distress_penalty: f64,
    pub annual_single_put_limit: bool,
    /// Zero-based interest year from the accrual anniversary, used before valuation.
    /// Declaring a put exits this entire unit, so it cannot exercise twice later.
    pub initial_put_used_interest_year: Option<usize>,
}

impl Default for CbGovernanceGameConfig {
    fn default() -> Self {
        Self {
            reference: JointClauseReferenceConfig::default(),
            max_trigger_window_days: 64,
            issuer_objective: IssuerGovernanceObjective::MinimizeFinancingCost,
            allow_discretionary_reset: true,
            allow_call_waiver: true,
            waiver_trading_days: vec![63, 126],
            minimum_waiver_trading_days: 63,
            egm_notice_trading_days: 1,
            reset_conversion_prices: vec![],
            reset_floor_price: 1.0,
            shareholders: ShareholderVoteStructure::default(),
            existing_shares: 100_000_000.0,
            outstanding_cb_units: 1_000_000.0,
            firm_asset_value: 1_100_000_000.0,
            available_redemption_cash: 100_000_000.0,
            distress_penalty: 0.0,
            annual_single_put_limit: true,
            initial_put_used_interest_year: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbGovernanceGameReport {
    pub holder_cb_value: f64,
    pub existing_shareholder_value_per_share: f64,
    pub initial_issuer_action: IssuerGovernanceAction,
    pub initial_holder_action: HolderGovernanceAction,
    /// True only for an approved EGM actually held at the initial close.
    pub egm_reset_approved_at_spot: bool,
    pub optimal_waiver_days_at_spot: Option<usize>,
    /// Maximum positive one-action gain across all evaluated subgames (incl. off-policy).
    pub max_unilateral_deviation_gain: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EndogenousBpsResetConfig {
    pub governance: CbGovernanceGameConfig,
    pub audited_bps_per_share: f64,
    /// Net retained earnings before modeled coupon expenses, per existing share/year.
    pub annual_retained_earnings_per_share: f64,
    pub par_floor: f64,
    /// Exactly 20 completed closes, oldest first, including the valuation close.
    /// EGMs take place immediately after a modeled close; that close is the
    /// previous close for the meeting, and is included in its MA20.
    pub initial_close_history: Vec<f64>,
}

impl Default for EndogenousBpsResetConfig {
    fn default() -> Self {
        Self {
            governance: CbGovernanceGameConfig {
                issuer_objective: IssuerGovernanceObjective::MaximizeExistingShareholderValue,
                ..Default::default()
            },
            audited_bps_per_share: 10.0,
            annual_retained_earnings_per_share: 0.0,
            par_floor: 1.0,
            initial_close_history: vec![10.0; 20],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EndogenousBpsResetReport {
    pub equilibrium_cb_price: f64,
    pub no_reset_cb_price: f64,
    /// Signed difference from the matched game with reset proposals disabled.
    pub reset_option_value: f64,
    pub existing_shareholder_value_per_share: f64,
    pub initial_statutory_floor: f64,
    pub initial_issuer_action: IssuerGovernanceAction,
    pub initial_holder_action: HolderGovernanceAction,
    pub egm_reset_approved_at_spot: bool,
    /// Q-chain probability of at least one approved EGM on the chosen policy.
    /// Votes themselves are deterministic, not independent approval coins.
    pub reset_approval_probability: f64,
    pub joint_state_count: usize,
    pub max_unilateral_deviation_gain: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Pending {
    deadline: usize,
    cash: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Histories {
    Short([u8; 3]),
    Long([u64; 3]),
}

impl Histories {
    fn get(self, kind: usize) -> u64 {
        match self {
            Self::Short(bits) => u64::from(bits[kind]),
            Self::Long(bits) => bits[kind],
        }
    }
    fn set(&mut self, kind: usize, value: u64) {
        match self {
            Self::Short(bits) => bits[kind] = value as u8,
            Self::Long(bits) => bits[kind] = value,
        }
    }
    fn clear(mut self, kinds: &[usize]) -> Self {
        for &kind in kinds {
            self.set(kind, 0);
        }
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GameState {
    step: usize,
    spot: i32,
    strike: usize,
    masks: Histories,
    call: Option<Pending>,
    put: Option<Pending>,
    waiver_until: usize,
    reset: Option<(usize, usize)>,
    // Zero in the legacy game; exact ordered closes in the dynamic-floor game.
    closes: [u64; 20],
}

enum EvaluationError {
    MissingState(GameState),
    Pricing(CbPricingError),
}

impl From<CbPricingError> for EvaluationError {
    fn from(error: CbPricingError) -> Self {
        Self::Pricing(error)
    }
}

#[derive(Clone, Copy)]
struct Outcome {
    cash: f64,
    equity: f64,
    shareholder: f64,
    issuer: IssuerGovernanceAction,
    holder: HolderGovernanceAction,
    approved: bool,
    reset_probability: f64,
}

impl Outcome {
    fn total(self) -> f64 {
        self.cash + self.equity
    }
    fn zero() -> Self {
        Self {
            cash: 0.0,
            equity: 0.0,
            shareholder: 0.0,
            issuer: IssuerGovernanceAction::Continue,
            holder: HolderGovernanceAction::Continue,
            approved: false,
            reset_probability: 0.0,
        }
    }
}

#[derive(Clone)]
struct Point {
    date: Option<Date>,
    time: f64,
    close: usize,
    scale: f64,
    probabilities: [f64; 3],
    discount: f64,
    cash_discount: f64,
    principal: f64,
    partial_cash: f64,
}

struct Game<'a> {
    contract: &'a ResolvedConvertibleBond,
    market: &'a ConvertibleMarketSnapshot,
    config: &'a CbGovernanceGameConfig,
    reference: bool,
    points: Vec<Point>,
    strikes: Vec<f64>,
    rules: [Option<TriggerRule>; 3],
    jump: f64,
    memo: BTreeMap<GameState, Outcome>,
    visited: usize,
    deviation: f64,
    bps: Option<&'a EndogenousBpsResetConfig>,
}

fn validate_grid(config: &JointClauseReferenceConfig) -> Result<(), CbPricingError> {
    if config.max_window_days > 8 {
        return Err(CbPricingError::ResourceLimit(
            "exact masks support at most eight closes".into(),
        ));
    }
    if config.max_window_days == 0
        || config.spot_nodes == 0
        || config.max_joint_states == 0
        || config.steps_per_year == 0
    {
        return Err(invalid(
            "positive history, spot, state and time-grid bounds required",
        ));
    }
    if config.spot_nodes > 100_001
        || config.max_joint_states > 2_000_000
        || config.steps_per_year > 100_000
    {
        return Err(CbPricingError::ResourceLimit(
            "reference grid exceeds allocation bounds".into(),
        ));
    }
    Ok(())
}

fn validate_game(config: &CbGovernanceGameConfig) -> Result<(), CbPricingError> {
    validate_grid(&config.reference)?;
    config.shareholders.eligible_stakes()?;
    if config.max_trigger_window_days == 0 {
        return Err(invalid("positive governance window required"));
    }
    if config.max_trigger_window_days > 64 {
        return Err(CbPricingError::ResourceLimit(
            "governance histories support at most 64 closes".into(),
        ));
    }
    if [
        config.existing_shares,
        config.firm_asset_value,
        config.reset_floor_price,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x <= 0.0)
        || [
            config.outstanding_cb_units,
            config.available_redemption_cash,
            config.distress_penalty,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
        || config
            .reset_conversion_prices
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
        || (config.allow_call_waiver
            && (config.minimum_waiver_trading_days == 0
                || config
                    .waiver_trading_days
                    .iter()
                    .any(|&x| x < config.minimum_waiver_trading_days)))
    {
        return Err(invalid(
            "invalid governance costs, reset prices or waiver commitments",
        ));
    }
    if config.waiver_trading_days.len() > 32
        || config.reset_conversion_prices.len() > 32
        || config.waiver_trading_days.iter().any(|&x| x > 100_000)
        || config.egm_notice_trading_days > 100_000
    {
        return Err(CbPricingError::ResourceLimit(
            "governance action grid is too large".into(),
        ));
    }
    Ok(())
}

fn is_partial_redemption(
    contract: &ResolvedConvertibleBond,
    event: &crate::events::ResolvedEvent,
) -> bool {
    contract.spec.spec.corporate_actions.iter().any(|action| {
        action.source_id() == event.source_id
            && matches!(action, CorporateAction::PartialRedemption { .. })
    })
}

impl<'a> Game<'a> {
    fn new(
        contract: &'a ResolvedConvertibleBond,
        market: &'a ConvertibleMarketSnapshot,
        config: &'a CbGovernanceGameConfig,
        reference: bool,
    ) -> Result<(Self, GameState), CbPricingError> {
        validate_game(config)?;
        market.validate()?;
        let spec = &contract.spec.spec;
        if !valid_curve_nodes(
            &market.discount_curve.times,
            &market.discount_curve.discounts,
            true,
        ) || market
            .credit_curve
            .as_ref()
            .is_some_and(|c| !valid_curve_nodes(&c.pillar_times, &c.hazard_rates, false))
        {
            return Err(invalid("invalid discount or credit curve nodes"));
        }
        if let Some(redemption) = contract.event_book.events.iter().find(|e| {
            matches!(e.kind, EventKind::Redemption) && !is_partial_redemption(contract, e)
        }) && contract
            .event_book
            .events
            .iter()
            .any(|e| e.date > redemption.date && matches!(e.kind, EventKind::Coupon))
        {
            return Err(CbPricingError::UnsupportedClause(
                "post-redemption coupon receivables need a separate cashflow state".into(),
            ));
        }
        if market.valuation_date != contract.valuation_date
            || market.venue != spec.venue
            || market.currency != spec.currency
            || market.discount_curve.reference_date != market.valuation_date
            || market
                .credit_curve
                .as_ref()
                .is_some_and(|x| x.reference_date != market.valuation_date)
            || !market.spot.is_finite()
            || market.spot <= 0.0
        {
            return Err(invalid(
                "market identity/spot does not match the resolved contract",
            ));
        }
        if !matches!(
            spec.instrument_class,
            InstrumentClass::PublicOffering | InstrumentClass::PrivatePlacement
        ) || market.cross_currency.is_some()
            || market.equity_smile.is_some()
            || !market.dividends.is_empty()
            || spec.make_whole.is_some()
            || spec.credit_support.secured
            || spec.credit_support.guarantor.is_some()
            || !spec.default_terms.policy.deterministic_supported()
            || spec.conversion.settlement_lag_days != 0
            || spec.conversion_settlement.settlement_lag_days != 0
            || contract.event_book.events.iter().any(|e| {
                e.date >= contract.valuation_date
                    && matches!(e.kind, EventKind::CorporateAction(_) | EventKind::Dividend)
            })
        {
            return Err(CbPricingError::UnsupportedClause(
                "reference games require flat-vol single-currency ordinary CBs, immediate conversion, no future corporate actions/discrete dividends or make-whole".into(),
            ));
        }
        let vol = market
            .equity_surface
            .as_ref()
            .ok_or_else(|| invalid("equity volatility is required"))?;
        vol.validate()?;
        if vol.valuation_date != market.valuation_date {
            return Err(invalid("volatility reference date mismatch"));
        }
        let end = contract
            .event_book
            .events
            .iter()
            .map(|e| e.date)
            .max()
            .unwrap_or(spec.maturity_date)
            .max(spec.maturity_date);
        let horizon = (end - contract.valuation_date) as f64 / 365.0;
        if horizon < 0.0 || horizon > vol.max_time || horizon < vol.min_time {
            return Err(invalid("reference horizon outside volatility domain"));
        }
        let mut dates = vec![contract.valuation_date];
        let mut date = contract.valuation_date.add_days(1);
        while date <= end {
            if contract.calendar.is_business_day(date)? {
                dates.push(date);
            }
            if dates.len() > MAX_GAME_STEPS + 1 {
                return Err(CbPricingError::ResourceLimit(
                    "reference supports at most 4096 diffusion intervals".into(),
                ));
            }
            date = date.add_days(1);
        }
        if dates.last() != Some(&end) {
            dates.push(end);
        }
        if contract
            .event_book
            .events
            .iter()
            .any(|e| e.date >= contract.valuation_date && dates.binary_search(&e.date).is_err())
        {
            return Err(CbPricingError::UnsupportedClause(
                "events must be resolved to exchange sessions".into(),
            ));
        }
        let mut points = vec![Point {
            date: Some(dates[0]),
            time: 0.0,
            close: 0,
            scale: 1.0,
            probabilities: [0.0; 3],
            discount: 1.0,
            cash_discount: 1.0,
            principal: contract.state.outstanding_principal,
            partial_cash: 0.0,
        }];
        for (close, pair) in dates.windows(2).enumerate() {
            let left = (pair[0] - contract.valuation_date) as f64 / 365.0;
            let right = (pair[1] - contract.valuation_date) as f64 / 365.0;
            let parts = ((right - left) * config.reference.steps_per_year as f64)
                .ceil()
                .max(1.0) as usize;
            if points.len() + parts > MAX_GAME_STEPS + 1 {
                return Err(CbPricingError::ResourceLimit(
                    "reference supports at most 4096 diffusion intervals".into(),
                ));
            }
            for part in 1..=parts {
                points.push(Point {
                    date: if part == parts { Some(pair[1]) } else { None },
                    time: left + (right - left) * part as f64 / parts as f64,
                    close: close + usize::from(part == parts),
                    scale: 1.0,
                    probabilities: [0.0; 3],
                    discount: 1.0,
                    cash_discount: 1.0,
                    principal: contract.state.outstanding_principal,
                    partial_cash: 0.0,
                });
            }
        }
        let mut principal = contract.state.outstanding_principal;
        for point in &mut points {
            if let Some(date) = point.date
                && date > contract.valuation_date
            {
                for event in contract.events_on(date) {
                    if let Some(CorporateAction::PartialRedemption { fraction, .. }) = contract
                        .spec
                        .spec
                        .corporate_actions
                        .iter()
                        .find(|action| action.source_id() == event.source_id)
                    {
                        principal *= 1.0 - fraction;
                        point.partial_cash += event.cash_amount;
                    }
                }
            }
            point.principal = principal;
        }
        let max_dt = points
            .windows(2)
            .map(|w| w[1].time - w[0].time)
            .fold(0.0, f64::max);
        let jump = vol.flat_volatility * max_dt.sqrt();
        let recovery = market
            .credit_recovery
            .unwrap_or(spec.default_terms.recovery_rate);
        if !recovery.is_finite() || !(0.0..=1.0).contains(&recovery) {
            return Err(invalid("invalid recovery"));
        }
        for i in 0..points.len().saturating_sub(1) {
            let dt = points[i + 1].time - points[i].time;
            let discount =
                market.discount_factor(points[i + 1].time) / market.discount_factor(points[i].time);
            let survival = market.survival_probability(points[i + 1].time)
                / market.survival_probability(points[i].time);
            let borrow = crate::structural::interval_borrow_rate(
                market,
                points[i].time,
                points[i + 1].time,
            )?;
            let forward = (-borrow * dt).exp() / discount;
            finite(&[discount, survival, forward])?;
            if discount <= 0.0 || survival <= 0.0 || survival > 1.0 + 1e-12 || forward <= 0.0 {
                return Err(invalid("invalid discount/survival transition"));
            }
            points[i].discount = discount;
            points[i].cash_discount = discount * survival.powf(1.0 - recovery);
            if jump == 0.0 {
                points[i].probabilities = [0.0, 1.0, 0.0];
                points[i + 1].scale = points[i].scale * forward;
            } else {
                let activity = if (dt / max_dt - 1.0).abs() < 1e-12 {
                    1.0
                } else {
                    dt / max_dt
                };
                let down = (-jump).exp();
                let up = jump.exp();
                let p_up = (forward - 1.0 - activity * (down - 1.0)) / (up - down);
                if !p_up.is_finite() || p_up < -1e-12 || p_up > activity + 1e-12 {
                    return Err(invalid(
                        "CRR carry outside branch bounds; refine steps_per_year",
                    ));
                }
                let p_up = p_up.clamp(0.0, activity);
                points[i].probabilities = [activity - p_up, 1.0 - activity, p_up];
            }
        }
        let mut rules = [None; 3];
        for (kind, rule) in spec
            .issuer_calls
            .iter()
            .filter_map(|x| x.trigger.map(|r| (0, r)))
            .chain(
                spec.holder_puts
                    .iter()
                    .filter_map(|x| x.trigger.map(|r| (1, r))),
            )
            .chain(spec.resets.iter().filter_map(|x| x.trigger.map(|r| (2, r))))
        {
            if rule.window_days
                > usize::from(if reference {
                    config.reference.max_window_days
                } else {
                    config.max_trigger_window_days
                })
            {
                return Err(CbPricingError::ResourceLimit(
                    "clause window exceeds configured exact mask bound".into(),
                ));
            }
            if rule.window_days == 0
                || rule.required_days == 0
                || rule.required_days > rule.window_days
                || !rule.threshold.is_finite()
                || rule.threshold <= 0.0
            {
                return Err(invalid("invalid exact trigger rule"));
            }
            if rules[kind].is_some_and(|r| r != rule) {
                return Err(CbPricingError::UnsupportedClause(
                    "one distinct rolling rule per clause kind is supported".into(),
                ));
            }
            rules[kind] = Some(rule);
        }
        for windows in [
            spec.issuer_calls
                .iter()
                .filter(|x| x.trigger.is_some())
                .map(|x| (x.start_date, x.end_date))
                .collect::<Vec<_>>(),
            spec.holder_puts
                .iter()
                .filter(|x| x.trigger.is_some())
                .map(|x| (x.start_date, x.end_date))
                .collect(),
        ] {
            if windows.windows(2).any(|w| w[0] != w[1]) {
                return Err(CbPricingError::UnsupportedClause(
                    "distinct observation windows require separate histories".into(),
                ));
            }
        }
        let mut masks = if reference {
            Histories::Short([0; 3])
        } else {
            Histories::Long([0; 3])
        };
        // Resolved counters are ordered call, reset, put, including duplicate rules.
        let expected: Vec<_> = spec
            .issuer_calls
            .iter()
            .filter_map(|x| x.trigger.map(|r| (0, r)))
            .chain(spec.resets.iter().filter_map(|x| x.trigger.map(|r| (2, r))))
            .chain(
                spec.holder_puts
                    .iter()
                    .filter_map(|x| x.trigger.map(|r| (1, r))),
            )
            .collect();
        let histories = &contract.state.trigger_counters;
        if histories.len() == expected.len()
            && histories
                .iter()
                .zip(&expected)
                .any(|(h, (_, rule))| h.rule != *rule)
        {
            return Err(invalid(
                "resolved histories are not in call/reset/put order",
            ));
        }
        for (kind, rule) in rules
            .iter()
            .enumerate()
            .filter_map(|(i, r)| r.map(|r| (i, r)))
        {
            if histories.len() != expected.len()
                && histories.iter().any(|h| h.rule == rule)
                && expected
                    .iter()
                    .any(|(other, r)| *other != kind && *r == rule)
            {
                return Err(invalid(
                    "shared trigger rules need separate resolved clause histories",
                ));
            }
            let matching: Vec<_> = if histories.len() == expected.len() {
                expected
                    .iter()
                    .zip(histories)
                    .filter(|((k, r), h)| *k == kind && *r == rule && h.rule == rule)
                    .map(|(_, h)| h)
                    .collect()
            } else {
                histories.iter().filter(|h| h.rule == rule).collect()
            };
            if matching
                .windows(2)
                .any(|w| w[0].window_qualifying_mask != w[1].window_qualifying_mask)
            {
                return Err(invalid("ambiguous duplicate trigger histories"));
            }
            let active_flag = [
                contract.state.soft_call_active,
                contract.state.conditional_put_active,
                contract.state.reset_active,
            ][kind];
            if matching.is_empty() && active_flag {
                return Err(invalid(
                    "an active flag alone does not specify ordered trigger history",
                ));
            }
            if let Some(history) = matching.first() {
                if history.window_observations != history.window_qualifying_mask.len()
                    || history.window_qualifying_mask.len() > rule.window_days
                    || history.window_qualifying_mask.iter().any(|&b| b > 3)
                    || history.qualifying_days
                        != history
                            .window_qualifying_mask
                            .iter()
                            .filter(|&&b| b == 3)
                            .count()
                    || history.active != (history.qualifying_days >= rule.required_days)
                {
                    return Err(invalid(
                        "exact history is missing, malformed or inconsistent",
                    ));
                }
                for &code in &history.window_qualifying_mask {
                    if code == 0 && rule.missing_policy == MissingObservationPolicy::Fail {
                        return Err(invalid("missing observation in exact history"));
                    }
                    if code != 0 || rule.missing_policy != MissingObservationPolicy::Skip {
                        masks.set(kind, advance_mask(masks.get(kind), code == 3, rule));
                    }
                }
            }
        }
        let mut strikes = vec![contract.state.conversion_price];
        strikes.extend(
            contract
                .event_book
                .events
                .iter()
                .filter_map(|e| match e.kind {
                    EventKind::Reset { price, .. } => Some(price),
                    _ => None,
                }),
        );
        strikes.extend(&config.reset_conversion_prices);
        if strikes.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || !contract.state.conversion_ratio.is_finite()
            || contract.state.conversion_ratio <= 0.0
            || !contract.state.outstanding_principal.is_finite()
            || contract.state.outstanding_principal <= 0.0
        {
            return Err(invalid("invalid resolved conversion/principal state"));
        }
        strikes.sort_by(f64::total_cmp);
        strikes.dedup();
        let strike = strikes
            .binary_search_by(|x| x.total_cmp(&contract.state.conversion_price))
            .map_err(|_| invalid("resolved conversion price is absent from strike grid"))?;
        let mut game = Self {
            contract,
            market,
            config,
            reference,
            points,
            strikes,
            rules,
            jump,
            memo: BTreeMap::new(),
            visited: 0,
            deviation: 0.0,
            bps: None,
        };
        let mut root = GameState {
            step: 0,
            spot: 0,
            strike,
            masks,
            call: None,
            put: None,
            waiver_until: 0,
            reset: None,
            closes: [0; 20],
        };
        for kind in 0..3 {
            if !game.observes(kind, contract.valuation_date) {
                root.masks.set(kind, 0);
            }
        }
        // Valuation is after the resolved historical close: never observe spot twice.
        game.check_spot(root)?;
        Ok((game, root))
    }

    fn check_spot(&mut self, state: GameState) -> Result<f64, CbPricingError> {
        if state.spot.unsigned_abs() as usize > (self.config.reference.spot_nodes - 1) / 2 {
            return Err(CbPricingError::ResourceLimit(
                "reachable spot exceeds spot_nodes; tails are not clipped".into(),
            ));
        }
        let spot = self.market.spot
            * self.points[state.step].scale
            * (self.jump * f64::from(state.spot)).exp();
        if !spot.is_finite() || spot <= 0.0 {
            return Err(CbPricingError::NonFiniteResult);
        }
        Ok(spot)
    }

    fn dynamic_floor(&self, state: GameState) -> Result<f64, CbPricingError> {
        let Some(config) = self.bps else {
            return Ok(0.0);
        };
        let time = self.points[state.step].time;
        let paid_coupons: f64 = self
            .contract
            .event_book
            .events
            .iter()
            .filter(|event| {
                event.date > self.contract.valuation_date
                    && (event.date - self.contract.valuation_date) as f64 / 365.0 <= time
                    && matches!(event.kind, EventKind::Coupon)
            })
            .map(|event| event.cash_amount)
            .sum();
        // Debt principal repayment reduces assets and liabilities equally;
        // coupons reduce book equity. Full conversion terminates this game,
        // increases book equity by the retired principal and dilutes ownership.
        let bps = config.audited_bps_per_share + config.annual_retained_earnings_per_share * time
            - paid_coupons * self.config.outstanding_cb_units / self.config.existing_shares;
        let ma20 = state.closes.iter().map(|&x| f64::from_bits(x)).sum::<f64>() / 20.0;
        let raw = bps
            .max(config.par_floor)
            .max(ma20)
            .max(f64::from_bits(state.closes[19]));
        finite(&[bps, ma20])?;
        crate::structural::legal_reset_tick(
            raw,
            self.contract.spec.spec.conversion_settlement.price_decimals,
        )
    }

    fn observes(&self, kind: usize, date: Date) -> bool {
        let spec = &self.contract.spec.spec;
        match kind {
            0 => {
                spec.issuer_calls
                    .iter()
                    .any(|c| date >= c.start_date && date <= c.end_date)
                    && !spec
                        .issuer_calls
                        .iter()
                        .flat_map(|c| &c.call_waivers)
                        .any(|w| date >= w.start_date && date <= w.end_date)
            }
            1 => spec
                .holder_puts
                .iter()
                .any(|p| date >= p.start_date && date <= p.end_date),
            _ => true,
        }
    }

    fn active(&self, state: GameState, kind: usize, rule: Option<TriggerRule>) -> bool {
        rule.is_none_or(|r| state.masks.get(kind).count_ones() as usize >= r.required_days)
    }

    fn interest_year(&self, date: Date) -> usize {
        let issue = self
            .contract
            .spec
            .spec
            .accrual_start_date
            .or_else(|| self.contract.coupons.first().map(|c| c.accrual_start))
            .unwrap_or(self.contract.spec.spec.issue_date);
        let years = (date.year() - issue.year()).max(0) as usize;
        let anniversary_day =
            if issue.month() == 2 && issue.day() == 29 && !Date::is_leap_year(date.year()) {
                28
            } else {
                issue.day()
            };
        years.saturating_sub(usize::from(
            (date.month(), date.day()) < (issue.month(), anniversary_day),
        ))
    }

    fn put_allowed(&self, date: Date) -> bool {
        !self.config.annual_single_put_limit
            || self.config.initial_put_used_interest_year != Some(self.interest_year(date))
    }

    fn deadline(&self, source: &str) -> Result<usize, CbPricingError> {
        let date = self
            .contract
            .exercise_schedules
            .iter()
            .find(|x| x.source_id == source)
            .ok_or_else(|| invalid("exercise event missing resolved schedule"))?
            .settlement_date;
        self.points
            .iter()
            .position(|p| p.date == Some(date))
            .ok_or_else(|| invalid("exercise deadline outside grid"))
    }

    fn egm_step(&self, state: GameState) -> Option<usize> {
        let close = self.points[state.step].close + self.config.egm_notice_trading_days;
        self.points
            .iter()
            .enumerate()
            .skip(state.step)
            .find(|(_, p)| p.date.is_some() && p.close == close)
            .map(|(i, _)| i)
    }

    fn shareholder_exit(&self, spot: f64, cash: f64, new_shares: f64) -> f64 {
        let c = self.config;
        let cash_out = cash * c.outstanding_cb_units;
        let distress = if cash_out > c.available_redemption_cash {
            c.distress_penalty
        } else {
            0.0
        };
        (c.firm_asset_value * spot / self.market.spot - cash_out)
            / (c.existing_shares + new_shares * c.outstanding_cb_units)
            - distress / c.existing_shares
    }

    fn cash_exit(&self, spot: f64, cash: f64) -> Outcome {
        Outcome {
            cash,
            shareholder: self.shareholder_exit(spot, cash, 0.0),
            ..Outcome::zero()
        }
    }

    fn conversion(&self, state: GameState, spot: f64, date: Date) -> Outcome {
        let ratio = self.contract.state.conversion_ratio * self.contract.state.conversion_price
            / self.strikes[state.strike]
            * self.points[state.step].principal
            / self.contract.state.outstanding_principal;
        let cash = if self.contract.spec.spec.conversion.accrued_interest
            || self
                .contract
                .spec
                .spec
                .conversion_settlement
                .accrued_interest_on_conversion
        {
            crate::cashflows::exercise_accrued_amount(
                &self.contract.coupons,
                date,
                self.contract.spec.spec.face_per_unit,
            )
        } else {
            0.0
        };
        Outcome {
            cash,
            equity: ratio * spot,
            shareholder: self.shareholder_exit(spot, cash, ratio),
            holder: HolderGovernanceAction::Convert,
            ..Outcome::zero()
        }
    }

    fn partial_scale(&self, step: usize) -> f64 {
        if step == 0 {
            1.0
        } else {
            self.points[step].principal / self.points[step - 1].principal.max(1e-12)
        }
    }

    fn continuation(&mut self, state: GameState) -> Result<Outcome, EvaluationError> {
        let point = self.points[state.step].clone();
        let mut result = Outcome::zero();
        if state.step + 1 == self.points.len() {
            return Ok(result);
        }
        for (branch, probability) in point.probabilities.into_iter().enumerate() {
            if probability <= 0.0 {
                continue;
            }
            let mut next = GameState {
                step: state.step + 1,
                spot: state.spot + branch as i32 - 1,
                ..state
            };
            let scale = self.partial_scale(next.step);
            if scale != 1.0 {
                for pending in [&mut next.call, &mut next.put].into_iter().flatten() {
                    pending.cash = (f64::from_bits(pending.cash) * scale).to_bits();
                }
            }
            let spot = self.check_spot(next)?;
            if let Some(date) = self.points[next.step].date {
                if self.bps.is_some() {
                    next.closes.rotate_left(1);
                    next.closes[19] = spot.to_bits();
                }
                for kind in 0..3 {
                    if let Some(rule) = self.rules[kind] {
                        if !self.observes(kind, date)
                            || (kind == 0 && self.points[next.step].close <= next.waiver_until)
                        {
                            next.masks.set(kind, 0);
                        } else {
                            next.masks.set(
                                kind,
                                advance_mask(
                                    next.masks.get(kind),
                                    rule.qualifies(spot, self.strikes[next.strike]),
                                    rule,
                                ),
                            );
                        }
                    }
                }
            }
            let value = *self
                .memo
                .get(&next)
                .ok_or(EvaluationError::MissingState(next))?;
            result.cash += probability * point.cash_discount * value.cash;
            result.equity += probability * point.discount * value.equity;
            result.shareholder += probability * point.discount * value.shareholder;
            result.reset_probability += probability * value.reset_probability;
        }
        Ok(result)
    }

    fn holder(&mut self, state: GameState) -> Result<Outcome, EvaluationError> {
        let Some(date) = self.points[state.step].date else {
            return self.continuation(state);
        };
        let spot = self.check_spot(state)?;
        let events = self.contract.events_on(date).to_vec();
        if let Some(e) = events.iter().find(|e| matches!(e.kind, EventKind::Default)) {
            return Ok(self.cash_exit(
                spot,
                crate::resolve::default_settlement(self.contract, date, e.cash_amount),
            ));
        }
        if events
            .iter()
            .any(|e| matches!(e.kind, EventKind::MandatoryConversion))
        {
            return Ok(self.conversion(state, spot, date));
        }
        if let Some(put) = state.put {
            let mut result = if put.deadline <= state.step {
                self.cash_exit(spot, f64::from_bits(put.cash))
            } else {
                self.continuation(state)?
            };
            result.holder = HolderGovernanceAction::Continue;
            return Ok(result);
        }
        let redemption = events
            .iter()
            .find(|e| {
                matches!(e.kind, EventKind::Redemption) && !is_partial_redemption(self.contract, e)
            })
            .map(|e| e.cash_amount);
        let call_due = state.call.filter(|p| p.deadline <= state.step);
        let mut hold = if let Some(call) = call_due {
            self.cash_exit(spot, f64::from_bits(call.cash))
        } else if let Some(cash) = redemption {
            self.cash_exit(spot, cash)
        } else {
            self.continuation(state)?
        };
        if call_due.is_none() {
            let coupon = events
                .iter()
                .filter(|e| matches!(e.kind, EventKind::Coupon))
                .map(|e| e.cash_amount)
                .sum::<f64>();
            hold.cash += coupon;
            hold.shareholder -=
                coupon * self.config.outstanding_cb_units / self.config.existing_shares;
        }
        let mut choices = vec![hold];
        if self.contract.conversion_is_available(date) {
            choices.push(self.conversion(state, spot, date));
        }
        let priority = &self.contract.event_book.conflict_policy.priority;
        let put_over_call = priority
            .iter()
            .position(|p| *p == ExerciseConflictPriority::HolderPut)
            < priority
                .iter()
                .position(|p| *p == ExerciseConflictPriority::IssuerCall);
        if state.call.is_none() || put_over_call {
            for event in &events {
                if let EventKind::HolderPut { price, trigger, .. } = event.kind
                    && self.active(state, 1, trigger)
                    && (trigger.is_none() || self.put_allowed(date))
                {
                    let price = price * self.partial_scale(state.step);
                    let deadline = self.deadline(&event.source_id)?;
                    let mut value = if deadline == state.step {
                        self.cash_exit(spot, price)
                    } else {
                        self.continuation(GameState {
                            put: Some(Pending {
                                deadline,
                                cash: price.to_bits(),
                            }),
                            call: None,
                            reset: None,
                            ..state
                        })?
                    };
                    value.holder = HolderGovernanceAction::DeclarePut;
                    choices.push(value);
                }
            }
        }
        let Some(best) = choices
            .iter()
            .copied()
            .reduce(|a, b| if b.total() > a.total() { b } else { a })
        else {
            return Err(EvaluationError::Pricing(invalid(
                "holder board produced no admissible action",
            )));
        };
        for value in choices {
            self.deviation = self.deviation.max(value.total() - best.total());
        }
        Ok(best)
    }

    fn reset_state(&self, state: GameState, strike: usize) -> GameState {
        GameState {
            strike,
            masks: state.masks.clear(&[0, 2]),
            reset: None,
            ..state
        }
    }

    fn vote(&mut self, rejected: Outcome, approved: Outcome) -> Result<Outcome, EvaluationError> {
        let stakes = self.config.shareholders.eligible_stakes()?;
        // Non-recused voters hold only existing equity; equal per-share preferences.
        let gain = approved.shareholder - rejected.shareholder;
        let yes = [gain > 0.0; 2];
        let passes = vote_outcome(stakes, yes);
        let selected = if passes { approved } else { rejected };
        for voter in 0..2 {
            if stakes[voter] == 0.0 {
                continue;
            }
            let mut alternative = yes;
            alternative[voter] = !alternative[voter];
            let deviation = if vote_outcome(stakes, alternative) {
                approved
            } else {
                rejected
            };
            self.deviation = self
                .deviation
                .max(stakes[voter] * (deviation.shareholder - selected.shareholder));
        }
        Ok(Outcome {
            approved: passes,
            reset_probability: if passes {
                1.0
            } else {
                selected.reset_probability
            },
            ..selected
        })
    }

    fn issuer_score(&self, value: Outcome) -> f64 {
        match self.config.issuer_objective {
            IssuerGovernanceObjective::MinimizeFinancingCost => -value.total(),
            IssuerGovernanceObjective::MaximizeExistingShareholderValue => value.shareholder,
        }
    }

    fn board(&mut self, state: GameState, can_propose: bool) -> Result<Outcome, EvaluationError> {
        let mut choices = vec![self.holder(state)?];
        let Some(date) = self.points[state.step].date else {
            return Ok(choices[0]);
        };
        if state.call.is_some() || state.put.is_some() {
            return Ok(choices[0]);
        }
        let events = self.contract.events_on(date).to_vec();
        if events
            .iter()
            .any(|e| matches!(e.kind, EventKind::Default | EventKind::MandatoryConversion))
        {
            return Ok(choices[0]);
        }
        for event in &events {
            if let EventKind::IssuerCall { price, trigger, .. } = event.kind
                && self.active(state, 0, trigger)
                && (state.waiver_until == 0 || self.points[state.step].close > state.waiver_until)
            {
                let price = price * self.partial_scale(state.step);
                let deadline = self.deadline(&event.source_id)?;
                let value = self.holder(GameState {
                    call: Some(Pending {
                        deadline,
                        cash: price.to_bits(),
                    }),
                    reset: None,
                    ..state
                })?;
                choices.push(Outcome {
                    issuer: IssuerGovernanceAction::AnnounceCall,
                    ..value
                });
                if !self.reference && self.config.allow_call_waiver {
                    for &days in &self.config.waiver_trading_days {
                        let value = self.holder(GameState {
                            waiver_until: self.points[state.step].close + days,
                            masks: state.masks.clear(&[0]),
                            ..state
                        })?;
                        choices.push(Outcome {
                            issuer: IssuerGovernanceAction::WaiveCall {
                                waiver_trading_days: days,
                            },
                            ..value
                        });
                    }
                }
            }
            if let EventKind::Reset {
                price,
                lower_bound,
                upper_bound,
                trigger,
            } = event.kind
                && !self.reference
                && can_propose
                && state.reset.is_none()
                && self.config.allow_discretionary_reset
                && self.active(state, 2, trigger)
                && let Some(vote_step) = self.egm_step(state)
            {
                let floor = self
                    .dynamic_floor(state)?
                    .max(self.config.reset_floor_price)
                    .max(lower_bound)
                    .max(
                        self.contract
                            .spec
                            .spec
                            .resets
                            .iter()
                            .filter(|r| {
                                self.contract
                                    .calendar
                                    .adjust(
                                        r.effective_date,
                                        ql_time::BusinessDayConvention::Following,
                                    )
                                    .ok()
                                    == Some(date)
                            })
                            .map(|r| {
                                r.effective_floor().max(
                                    r.floor_ratio.unwrap_or(0.0)
                                        * self.contract.spec.spec.conversion.initial_price,
                                )
                            })
                            .fold(0.0, f64::max),
                    );
                let candidates = if self.config.reset_conversion_prices.is_empty() {
                    vec![price]
                } else {
                    self.config.reset_conversion_prices.clone()
                };
                for candidate in candidates {
                    if candidate < floor
                        || candidate >= self.strikes[state.strike]
                        || upper_bound.is_some_and(|u| candidate > u)
                    {
                        continue;
                    }
                    let strike = self
                        .strikes
                        .binary_search_by(|x| x.total_cmp(&candidate))
                        .map_err(|_| {
                            EvaluationError::Pricing(invalid(
                                "reset candidate is absent from strike grid",
                            ))
                        })?;
                    let value = if vote_step == state.step {
                        let rejected = self.holder(state)?;
                        let approved = self.holder(self.reset_state(state, strike))?;
                        self.vote(rejected, approved)?
                    } else {
                        self.holder(GameState {
                            reset: Some((vote_step, strike)),
                            ..state
                        })?
                    };
                    choices.push(Outcome {
                        issuer: IssuerGovernanceAction::ProposeReset {
                            new_conversion_price: candidate,
                        },
                        ..value
                    });
                }
            }
        }
        let Some(best) = choices.iter().copied().reduce(|a, b| {
            if self.issuer_score(b) > self.issuer_score(a) {
                b
            } else {
                a
            }
        }) else {
            return Err(EvaluationError::Pricing(invalid(
                "issuer board produced no admissible action",
            )));
        };
        for value in choices {
            self.deviation = self
                .deviation
                .max(self.issuer_score(value) - self.issuer_score(best));
        }
        Ok(best)
    }

    fn evaluate(&mut self, mut state: GameState) -> Result<Outcome, EvaluationError> {
        self.check_spot(state)?;
        let mut result = if self.reference {
            if let Some(date) = self.points[state.step].date {
                for event in self.contract.events_on(date) {
                    if let EventKind::Reset { price, trigger, .. } = event.kind
                        && self.active(state, 2, trigger)
                        && price < self.strikes[state.strike]
                    {
                        let strike = self
                            .strikes
                            .binary_search_by(|x| x.total_cmp(&price))
                            .map_err(|_| {
                                EvaluationError::Pricing(invalid(
                                    "event reset price is absent from strike grid",
                                ))
                            })?;
                        state = self.reset_state(state, strike);
                    }
                }
            }
            self.board(state, false)?
        } else if let Some((deadline, strike)) = state.reset
            && deadline == state.step
        {
            let rejected = self.board(
                GameState {
                    reset: None,
                    ..state
                },
                false,
            )?;
            if self.strikes[strike] < self.dynamic_floor(state)? {
                // An announced proposal cannot override a floor that rose
                // during the board-to-EGM delay. Rejection leaves histories intact.
                rejected
            } else {
                let approved = self.board(self.reset_state(state, strike), false)?;
                self.vote(rejected, approved)?
            }
        } else {
            self.board(state, true)?
        };
        if self.points[state.step].date.is_none_or(|date| {
            !self
                .contract
                .events_on(date)
                .iter()
                .any(|e| matches!(e.kind, EventKind::Default))
        }) {
            let cash = self.points[state.step].partial_cash;
            result.cash += cash;
            result.shareholder -=
                cash * self.config.outstanding_cb_units / self.config.existing_shares;
        }
        finite(&[
            result.cash,
            result.equity,
            result.total(),
            result.shareholder,
            self.deviation,
            result.reset_probability,
        ])?;
        Ok(result)
    }

    fn value(&mut self, root: GameState) -> Result<Outcome, CbPricingError> {
        if let Some(value) = self.memo.get(&root) {
            return Ok(*value);
        }
        let mut work = vec![root];
        self.visited += 1;
        while let Some(&state) = work.last() {
            if self.visited > self.config.reference.max_joint_states {
                return Err(CbPricingError::ResourceLimit(
                    "visited joint states exceed max_joint_states".into(),
                ));
            }
            match self.evaluate(state) {
                Ok(value) => {
                    self.memo.insert(state, value);
                    work.pop();
                }
                Err(EvaluationError::MissingState(child)) => {
                    // Dependencies always advance time, so a pending state cannot
                    // be encountered again before its completed value is memoized.
                    work.push(child);
                    self.visited += 1;
                }
                Err(EvaluationError::Pricing(error)) => return Err(error),
            }
        }
        Ok(self.memo[&root])
    }
}

fn advance_mask(mask: u64, hit: bool, rule: TriggerRule) -> u64 {
    ((mask << 1) | u64::from(hit)) & (u64::MAX >> (64 - rule.window_days))
}

/// Exact history rollback on the stated bounded stock chain. Contractual resets
/// execute after the qualifying close; call/reset observations restart on reset.
/// Credit uses TF cash discount D * survival^(1-recovery); equity uses D.
pub fn price_joint_clause_reference(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &JointClauseReferenceConfig,
) -> Result<JointClauseReferenceResult, CbPricingError> {
    let game_config = CbGovernanceGameConfig {
        reference: config.clone(),
        allow_discretionary_reset: false,
        allow_call_waiver: false,
        annual_single_put_limit: false,
        ..Default::default()
    };
    let (mut game, state) = Game::new(contract, market, &game_config, true)?;
    let call_active_at_spot = contract.events_on(contract.valuation_date).iter().any(|e| {
        matches!(e.kind, EventKind::IssuerCall { trigger, .. } if game.active(state, 0, trigger))
    });
    let put_active_at_spot = contract.events_on(contract.valuation_date).iter().any(|e| {
        matches!(e.kind, EventKind::HolderPut { trigger, .. } if game.active(state, 1, trigger))
    });
    let result = game.value(state)?;
    Ok(JointClauseReferenceResult {
        total_price: result.total(),
        cash_bond_component: result.cash,
        equity_component: result.equity,
        joint_state_count: game.visited,
        call_active_at_spot,
        put_active_at_spot,
    })
}

/// Finite-action Markov/Stackelberg backward induction: board, EGM when due,
/// then holder, then the next exchange close. Dated reset events are proposal
/// opportunities here, not pre-approved amendments. Ties retain Continue.
pub fn solve_cb_governance_game(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &CbGovernanceGameConfig,
) -> Result<CbGovernanceGameReport, CbPricingError> {
    let (mut game, state) = Game::new(contract, market, config, false)?;
    let value = game.value(state)?;
    Ok(CbGovernanceGameReport {
        holder_cb_value: value.total(),
        existing_shareholder_value_per_share: value.shareholder,
        initial_issuer_action: value.issuer,
        initial_holder_action: value.holder,
        egm_reset_approved_at_spot: value.approved,
        optimal_waiver_days_at_spot: match value.issuer {
            IssuerGovernanceAction::WaiveCall {
                waiver_trading_days,
            } => Some(waiver_trading_days),
            _ => None,
        },
        max_unilateral_deviation_gain: game.deviation,
    })
}

/// One bounded backward pass per matched policy, using the existing board → EGM
/// → holder game. Non-recused equity holders compare dilution with future cash
/// exits/distress; approval needs two thirds of eligible attending shares.
/// Candidate strikes are supplied, tick-aligned, and tested against the dynamic
/// BPS/par/MA20/previous-close floor both at proposal and at the delayed EGM.
/// Book equity accrues supplied retained earnings less paid coupon expenses;
/// principal amortization is book-neutral. There are no partial conversions of
/// the modeled issue. EBs remain unsupported: their reset needs a pledge state.
/// Credit retains the reference game's TF convention, not physical vote odds.
pub fn evaluate_endogenous_bps_reset_equilibrium(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &EndogenousBpsResetConfig,
) -> Result<EndogenousBpsResetReport, crate::structural::CbError> {
    if !config.audited_bps_per_share.is_finite()
        || config.audited_bps_per_share < 0.0
        || !config.annual_retained_earnings_per_share.is_finite()
        || !config.par_floor.is_finite()
        || config.par_floor <= 0.0
        || config.initial_close_history.len() != 20
        || config
            .initial_close_history
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
        || config.initial_close_history.last().copied() != Some(market.spot)
    {
        return Err(invalid(
            "dynamic reset requires finite book inputs and 20 ordered closes ending at market spot",
        ));
    }
    let scale = 10.0_f64.powi(i32::from(
        contract.spec.spec.conversion_settlement.price_decimals,
    ));
    let candidates = config
        .governance
        .reset_conversion_prices
        .iter()
        .copied()
        .chain(
            contract
                .event_book
                .events
                .iter()
                .filter_map(|e| match e.kind {
                    EventKind::Reset { price, .. } => Some(price),
                    _ => None,
                }),
        );
    if candidates
        .into_iter()
        .any(|price| !price.is_finite() || ((price * scale).round() - price * scale).abs() > 1e-8)
    {
        return Err(invalid(
            "reset candidate strikes must be tick-aligned; floors are rounded upward",
        ));
    }
    let (mut game, mut root) = Game::new(contract, market, &config.governance, false)?;
    game.bps = Some(config);
    for (target, &close) in root.closes.iter_mut().zip(&config.initial_close_history) {
        *target = close.to_bits();
    }
    for point in &game.points {
        finite(&[
            config.audited_bps_per_share + config.annual_retained_earnings_per_share * point.time
        ])?;
    }
    let initial_statutory_floor = game
        .dynamic_floor(root)?
        .max(config.governance.reset_floor_price);
    finite(&[initial_statutory_floor])?;
    let value = game.value(root)?;
    let no_reset_config = CbGovernanceGameConfig {
        allow_discretionary_reset: false,
        ..config.governance.clone()
    };
    let (mut baseline, baseline_root) = Game::new(contract, market, &no_reset_config, false)?;
    let no_reset = baseline.value(baseline_root)?;
    Ok(EndogenousBpsResetReport {
        equilibrium_cb_price: value.total(),
        no_reset_cb_price: no_reset.total(),
        reset_option_value: value.total() - no_reset.total(),
        existing_shareholder_value_per_share: value.shareholder,
        initial_statutory_floor,
        initial_issuer_action: value.issuer,
        initial_holder_action: value.holder,
        egm_reset_approved_at_spot: value.approved,
        reset_approval_probability: value.reset_probability,
        joint_state_count: game.visited,
        max_unilateral_deviation_gain: game.deviation,
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CbHedgeInventoryState {
    pub cb_units: f64,
    pub sellable_shares: f64,
    pub locked_today_shares: f64,
    pub pending_conversion_shares: f64,
    pub short_borrowed_shares: f64,
    /// Total outstanding borrow ceiling, not unused capacity. Recall may leave
    /// outstanding borrow above this ceiling until a cover can actually fill.
    pub locate_capacity_shares: f64,
    pub cash: f64,
}

impl CbHedgeInventoryState {
    fn validate(&self) -> Result<(), CbPricingError> {
        if [
            self.cb_units,
            self.sellable_shares,
            self.locked_today_shares,
            self.pending_conversion_shares,
            self.short_borrowed_shares,
            self.locate_capacity_shares,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
            || !self.cash.is_finite()
        {
            return Err(invalid(
                "inventory must be finite and non-negative except cash",
            ));
        }
        Ok(())
    }
    fn net_shares(&self) -> f64 {
        self.sellable_shares + self.locked_today_shares + self.pending_conversion_shares
            - self.short_borrowed_shares
    }
    fn wealth(&self, spot: f64, cb: f64) -> f64 {
        self.cash + self.net_shares() * spot + self.cb_units * cb
    }
    fn next_session(&mut self) {
        self.sellable_shares += self.locked_today_shares + self.pending_conversion_shares;
        self.locked_today_shares = 0.0;
        self.pending_conversion_shares = 0.0;
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbMarketSessionBar {
    pub date: Date,
    pub stock_open: f64,
    pub stock_close: f64,
    pub cb_dirty_close: f64,
    /// Close delta, in shares per CB unit; never used to trade that day's open.
    pub cb_model_delta: f64,
    pub stock_dividend_per_share: f64,
    pub cb_coupon_per_unit: f64,
    /// Adverse-side zero depth: buys fail at limit-up, sells fail at limit-down.
    /// With no separate opening depth feed, the flag applies to both executions.
    pub limit_up_locked: bool,
    pub limit_down_locked: bool,
    pub borrow_recall_shares: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbHedgeExecutionConfig {
    pub stock_commission_bps: f64,
    pub stock_stamp_duty_sell_bps: f64,
    pub cb_commission_bps: f64,
    pub annual_borrow_rate: f64,
    pub annual_cash_rate: f64,
}

impl Default for CbHedgeExecutionConfig {
    fn default() -> Self {
        Self {
            stock_commission_bps: 0.0,
            stock_stamp_duty_sell_bps: 5.0,
            cb_commission_bps: 0.0,
            annual_borrow_rate: 0.0,
            annual_cash_rate: 0.0,
        }
    }
}

impl CbHedgeExecutionConfig {
    fn validate(&self) -> Result<(), CbPricingError> {
        if [
            self.stock_commission_bps,
            self.stock_stamp_duty_sell_bps,
            self.cb_commission_bps,
        ]
        .iter()
        .any(|x| !x.is_finite() || !(0.0..=10_000.0).contains(x))
            || self.stock_commission_bps + self.stock_stamp_duty_sell_bps > 10_000.0
            || !self.annual_borrow_rate.is_finite()
            || self.annual_borrow_rate < 0.0
            || !self.annual_cash_rate.is_finite()
        {
            return Err(invalid(
                "invalid hedge commissions, stamp duty or funding rates",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbHedgeReplayReport {
    pub final_state: CbHedgeInventoryState,
    pub final_total_wealth: f64,
    pub total_net_pnl: f64,
    /// Stock-only close-to-open PnL: the feed has no CB opening quote.
    pub overnight_gap_pnl: f64,
    /// Signed cost of unfilled sales specifically attributable to T+1 locks,
    /// over the following observed price move (positive loss, negative benefit).
    pub unhedged_t1_lock_slippage: f64,
    /// Counts partially or wholly unfilled orders, including outstanding recalls.
    pub blocked_trade_count: usize,
    pub session_pnls: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CbHedgeOrder {
    /// Signed units, executed at the session's dirty CB close (0.001 tick).
    TradeCb { units: f64 },
    /// CB principal is removed now; the delivered shares become sellable next session.
    ConvertCb {
        units: f64,
        face_per_unit: f64,
        conversion_price: f64,
    },
    /// Signed shares; buys first cover borrowed shares, remaining buys lock T+1.
    TradeStock { shares: f64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbHedgeSessionOrders {
    pub date: Date,
    /// Executed in order, permitting CB T+0 round trips but not stock round trips.
    pub close_orders: Vec<CbHedgeOrder>,
}

#[derive(Clone, Copy, Default)]
struct StockFill {
    filled: f64,
    blocked: bool,
    locked_residual: f64,
}

fn stock_trade(
    state: &mut CbHedgeInventoryState,
    shares: f64,
    price: f64,
    limits: (bool, bool),
    config: &CbHedgeExecutionConfig,
    relaxed: bool,
) -> StockFill {
    stock_trade_with_constraints(state, shares, price, limits, config, relaxed, relaxed)
}

fn stock_trade_with_constraints(
    state: &mut CbHedgeInventoryState,
    shares: f64,
    price: f64,
    limits: (bool, bool),
    config: &CbHedgeExecutionConfig,
    relax_t1: bool,
    relax_locate: bool,
) -> StockFill {
    if shares == 0.0 {
        return StockFill::default();
    }
    if (shares > 0.0 && limits.0) || (shares < 0.0 && limits.1) {
        return StockFill {
            blocked: true,
            ..StockFill::default()
        };
    }
    if shares > 0.0 {
        let cover = shares.min(state.short_borrowed_shares);
        state.short_borrowed_shares -= cover;
        state.locked_today_shares += shares - cover;
        state.cash -= shares * price * (1.0 + config.stock_commission_bps / 10_000.0);
        StockFill {
            filled: shares,
            ..StockFill::default()
        }
    } else {
        let requested = -shares;
        let sell = requested.min(state.sellable_shares);
        state.sellable_shares -= sell;
        let mut remaining = requested - sell;
        if relax_t1 {
            let locked = remaining.min(state.locked_today_shares);
            state.locked_today_shares -= locked;
            remaining -= locked;
            let pending = remaining.min(state.pending_conversion_shares);
            state.pending_conversion_shares -= pending;
            remaining -= pending;
        }
        let borrow = if relax_locate {
            remaining
        } else {
            remaining.min((state.locate_capacity_shares - state.short_borrowed_shares).max(0.0))
        };
        state.short_borrowed_shares += borrow;
        remaining -= borrow;
        let filled = requested - remaining;
        state.cash += filled
            * price
            * (1.0 - (config.stock_commission_bps + config.stock_stamp_duty_sell_bps) / 10_000.0);
        StockFill {
            filled: -filled,
            blocked: remaining > 1e-12,
            locked_residual: remaining
                .min(state.locked_today_shares + state.pending_conversion_shares),
        }
    }
}

fn cover_recall(
    state: &mut CbHedgeInventoryState,
    recall: &mut f64,
    price: f64,
    limits: (bool, bool),
    config: &CbHedgeExecutionConfig,
) -> StockFill {
    *recall = recall.min(state.short_borrowed_shares);
    let in_kind = recall.min(state.sellable_shares);
    state.sellable_shares -= in_kind;
    state.short_borrowed_shares -= in_kind;
    *recall -= in_kind;
    let fill = stock_trade(state, *recall, price, limits, config, false);
    *recall = (*recall - fill.filled).max(0.0);
    fill
}

/// Causal delta replay of a fixed CB book. At each open retry the previous
/// close's target; at each close target -cb_units * cb_model_delta. The initial
/// state is measured at the first open; its existing locks do NOT release until
/// the second supplied exchange session. Initial CB marking uses first dirty close.
/// Sessions must be a complete ordered exchange-session tape (no calendar is supplied).
pub fn replay_cb_t0_t1_hedge_book(
    initial: &CbHedgeInventoryState,
    sessions: &[CbMarketSessionBar],
    config: &CbHedgeExecutionConfig,
) -> Result<CbHedgeReplayReport, CbPricingError> {
    replay_book(initial, sessions, None, config)
}

/// Explicit execution variant: replaces automatic delta orders, not financing,
/// distributions or mandatory recall handling. No order is silently reordered.
pub fn replay_cb_t0_t1_hedge_book_with_orders(
    initial: &CbHedgeInventoryState,
    sessions: &[CbMarketSessionBar],
    orders: &[CbHedgeSessionOrders],
    config: &CbHedgeExecutionConfig,
) -> Result<CbHedgeReplayReport, CbPricingError> {
    replay_book(initial, sessions, Some(orders), config)
}

fn replay_book(
    initial: &CbHedgeInventoryState,
    sessions: &[CbMarketSessionBar],
    orders: Option<&[CbHedgeSessionOrders]>,
    config: &CbHedgeExecutionConfig,
) -> Result<CbHedgeReplayReport, CbPricingError> {
    initial.validate()?;
    config.validate()?;
    if sessions.is_empty() {
        return Err(invalid("replay requires at least one marked session"));
    }
    for (index, bar) in sessions.iter().enumerate() {
        if (index > 0 && bar.date <= sessions[index - 1].date)
            || [bar.stock_open, bar.stock_close, bar.cb_dirty_close]
                .iter()
                .any(|x| !x.is_finite() || *x <= 0.0)
            || [
                bar.stock_dividend_per_share,
                bar.cb_coupon_per_unit,
                bar.borrow_recall_shares,
            ]
            .iter()
            .any(|x| !x.is_finite() || *x < 0.0)
            || !(bar.cb_dirty_close * 1000.0).is_finite()
            || !bar.cb_model_delta.is_finite()
            || (bar.limit_up_locked && bar.limit_down_locked)
            || (bar.cb_dirty_close * 1000.0 - (bar.cb_dirty_close * 1000.0).round()).abs() > 1e-7
        {
            return Err(invalid(
                "invalid/unsorted session bar or off-tick dirty CB price",
            ));
        }
    }
    if let Some(orders) = orders {
        if orders.windows(2).any(|w| w[0].date >= w[1].date)
            || orders
                .iter()
                .any(|o| sessions.binary_search_by_key(&o.date, |s| s.date).is_err())
        {
            return Err(invalid(
                "orders must be chronological and match supplied sessions",
            ));
        }
        for order in orders.iter().flat_map(|x| &x.close_orders) {
            let valid = match *order {
                CbHedgeOrder::TradeCb { units } => units.is_finite(),
                CbHedgeOrder::TradeStock { shares } => shares.is_finite(),
                CbHedgeOrder::ConvertCb {
                    units,
                    face_per_unit,
                    conversion_price,
                } => {
                    units.is_finite()
                        && units >= 0.0
                        && face_per_unit.is_finite()
                        && face_per_unit > 0.0
                        && conversion_price.is_finite()
                        && conversion_price > 0.0
                }
            };
            if !valid {
                return Err(invalid("invalid hedge execution instruction"));
            }
        }
    }
    let initial_wealth = initial.wealth(sessions[0].stock_open, sessions[0].cb_dirty_close);
    let mut state = *initial;
    let mut previous_wealth = initial_wealth;
    let mut gap = 0.0;
    let mut slippage = 0.0;
    let mut prior_locked_residual = 0.0;
    let mut blocked = 0;
    let mut pnls = Vec::with_capacity(sessions.len());
    let mut recall = (state.short_borrowed_shares - state.locate_capacity_shares).max(0.0);
    for (index, bar) in sessions.iter().enumerate() {
        if index > 0 {
            let prior = &sessions[index - 1];
            let dt = (bar.date - prior.date) as f64 / 365.0;
            gap += state.net_shares() * (bar.stock_open - prior.stock_close);
            slippage -= prior_locked_residual * (bar.stock_open - prior.stock_close);
            state.cash = state.cash * (config.annual_cash_rate * dt).exp()
                - state.short_borrowed_shares * prior.stock_close * config.annual_borrow_rate * dt;
            state.next_session();
        }
        // Cash distributions precede today's executions; short stock owes its dividend.
        state.cash += (state.sellable_shares + state.locked_today_shares
            - state.short_borrowed_shares)
            * bar.stock_dividend_per_share
            + state.cb_units * bar.cb_coupon_per_unit;
        state.locate_capacity_shares =
            (state.locate_capacity_shares - bar.borrow_recall_shares).max(0.0);
        recall = (recall + bar.borrow_recall_shares)
            .min(state.short_borrowed_shares)
            .max((state.short_borrowed_shares - state.locate_capacity_shares).max(0.0));
        let fill = cover_recall(
            &mut state,
            &mut recall,
            bar.stock_open,
            (bar.limit_up_locked, bar.limit_down_locked),
            config,
        );
        blocked += usize::from(fill.blocked);
        let mut opening_lock = 0.0;
        if orders.is_none() && index > 0 {
            let requested =
                -state.cb_units * sessions[index - 1].cb_model_delta - state.net_shares();
            finite(&[requested])?;
            let fill = stock_trade(
                &mut state,
                requested,
                bar.stock_open,
                (bar.limit_up_locked, bar.limit_down_locked),
                config,
                false,
            );
            blocked += usize::from(fill.blocked);
            opening_lock = fill.locked_residual;
        }
        slippage -= opening_lock * (bar.stock_close - bar.stock_open);
        let fill = cover_recall(
            &mut state,
            &mut recall,
            bar.stock_close,
            (bar.limit_up_locked, bar.limit_down_locked),
            config,
        );
        blocked += usize::from(fill.blocked);
        prior_locked_residual = 0.0;
        if let Some(tape) = orders {
            if let Ok(i) = tape.binary_search_by_key(&bar.date, |o| o.date) {
                for order in &tape[i].close_orders {
                    match *order {
                        CbHedgeOrder::TradeStock { shares } => {
                            let fill = stock_trade(
                                &mut state,
                                shares,
                                bar.stock_close,
                                (bar.limit_up_locked, bar.limit_down_locked),
                                config,
                                false,
                            );
                            blocked += usize::from(fill.blocked);
                            prior_locked_residual += fill.locked_residual;
                        }
                        CbHedgeOrder::TradeCb { units } => {
                            let filled = cb_trade(&mut state, units, bar.cb_dirty_close, config);
                            blocked += usize::from(filled != units);
                        }
                        CbHedgeOrder::ConvertCb {
                            units,
                            face_per_unit,
                            conversion_price,
                        } => {
                            let filled = units.min(state.cb_units);
                            blocked += usize::from(filled != units);
                            state.cb_units -= filled;
                            state.pending_conversion_shares +=
                                filled * face_per_unit / conversion_price;
                        }
                    }
                }
            }
        } else {
            let requested = -state.cb_units * bar.cb_model_delta - state.net_shares();
            finite(&[requested])?;
            let fill = stock_trade(
                &mut state,
                requested,
                bar.stock_close,
                (bar.limit_up_locked, bar.limit_down_locked),
                config,
                false,
            );
            blocked += usize::from(fill.blocked);
            prior_locked_residual = fill.locked_residual;
        }
        prior_locked_residual =
            prior_locked_residual.min(state.locked_today_shares + state.pending_conversion_shares);
        state.validate()?;
        let wealth = state.wealth(bar.stock_close, bar.cb_dirty_close);
        finite(&[wealth, gap, slippage])?;
        pnls.push(wealth - previous_wealth);
        previous_wealth = wealth;
    }
    finite(&[initial_wealth, previous_wealth - initial_wealth])?;
    Ok(CbHedgeReplayReport {
        final_state: state,
        final_total_wealth: previous_wealth,
        total_net_pnl: previous_wealth - initial_wealth,
        overnight_gap_pnl: gap,
        unhedged_t1_lock_slippage: slippage,
        blocked_trade_count: blocked,
        session_pnls: pnls,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbConstrainedHedgeGridConfig {
    pub initial_stock_price: f64,
    pub annual_stock_volatility: f64,
    /// Physical drift for the expectation, not necessarily risk neutral.
    pub annual_stock_drift: f64,
    pub horizon_sessions: usize,
    /// At least two permits an intraday T+1 constraint; one is a close-only model.
    pub periods_per_session: usize,
    pub trading_sessions_per_year: usize,
    /// Strictly ordered signed SHARE orders, containing zero. Partial fills are
    /// inadmissible DP actions; the relaxation contains every constrained action.
    pub stock_trade_sizes: Vec<f64>,
    pub max_states: usize,
    pub execution: CbHedgeExecutionConfig,
    /// Terminal CB payoff max(redemption, conversion_ratio * S); no early exercise.
    pub terminal_cb_redemption: f64,
    pub terminal_conversion_ratio: f64,
    /// V_T = target_cash + target_cb_units * terminal CB payoff.
    /// Zero target_cb_units hedges an owned CB to a cash target; a positive value
    /// can instead represent a CB liability to replicate from cash/stock.
    pub target_cash: f64,
    pub target_cb_units: f64,
}

impl Default for CbConstrainedHedgeGridConfig {
    fn default() -> Self {
        Self {
            initial_stock_price: 10.0,
            annual_stock_volatility: 0.3,
            annual_stock_drift: 0.0,
            horizon_sessions: 2,
            periods_per_session: 2,
            trading_sessions_per_year: 252,
            stock_trade_sizes: vec![-10.0, 0.0, 10.0],
            max_states: 250_000,
            execution: CbHedgeExecutionConfig::default(),
            terminal_cb_redemption: 100.0,
            terminal_conversion_ratio: 10.0,
            target_cash: 100.0,
            target_cb_units: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbConstrainedHedgePolicyReport {
    pub min_expected_squared_hedging_error: f64,
    pub unconstrained_hedging_error: f64,
    /// Difference in MSE (includes bias), removing BOTH T+1 and locate constraints.
    pub t1_constraint_variance_penalty: f64,
    /// Shares bought positive / sold negative, selected at the initial node.
    pub optimal_initial_stock_trade: f64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HedgeKey {
    step: usize,
    spot: i32,
    inventory: [u64; 5],
}

struct HedgeDp<'a> {
    config: &'a CbConstrainedHedgeGridConfig,
    relaxed: bool,
    steps: usize,
    dt: f64,
    jump: f64,
    p_up: f64,
    memo: BTreeMap<HedgeKey, (f64, f64)>,
    visited: usize,
}

impl HedgeDp<'_> {
    fn value(
        &mut self,
        step: usize,
        spot_index: i32,
        state: CbHedgeInventoryState,
    ) -> Result<(f64, f64), CbPricingError> {
        let key = HedgeKey {
            step,
            spot: spot_index,
            inventory: [
                state.sellable_shares,
                state.locked_today_shares,
                state.pending_conversion_shares,
                state.short_borrowed_shares,
                state.cash,
            ]
            .map(|x| if x == 0.0 { 0 } else { x.to_bits() }),
        };
        if let Some(value) = self.memo.get(&key) {
            return Ok(*value);
        }
        self.visited += 1;
        if self.visited > self.config.max_states {
            return Err(CbPricingError::ResourceLimit(
                "hedge DP exceeds max_states".into(),
            ));
        }
        let spot = self.config.initial_stock_price
            * if self.jump == 0.0 {
                (self.config.annual_stock_drift * self.dt * step as f64).exp()
            } else {
                (self.jump * f64::from(spot_index)).exp()
            };
        finite(&[spot])?;
        if spot <= 0.0 {
            return Err(CbPricingError::NonFiniteResult);
        }
        if step == self.steps {
            let cb = self
                .config
                .terminal_cb_redemption
                .max(self.config.terminal_conversion_ratio * spot);
            let target = self.config.target_cash + self.config.target_cb_units * cb;
            let error = (state.wealth(spot, cb) - target).powi(2);
            finite(&[error])?;
            self.memo.insert(key, (error, 0.0));
            return Ok((error, 0.0));
        }
        let mut best = (f64::INFINITY, 0.0);
        // Zero first gives a stable no-turnover tie break.
        for trade in std::iter::once(0.0).chain(
            self.config
                .stock_trade_sizes
                .iter()
                .copied()
                .filter(|x| *x != 0.0),
        ) {
            // Including the original execution transition in the relaxation is
            // essential: a clipped action grid or forced netting is NOT a superset.
            for relax_execution in [false, true]
                .into_iter()
                .take(if self.relaxed { 2 } else { 1 })
            {
                let mut after = state;
                let fill = stock_trade(
                    &mut after,
                    trade,
                    spot,
                    (false, false),
                    &self.config.execution,
                    relax_execution,
                );
                if fill.blocked || fill.filled != trade {
                    continue;
                }
                after.cash = after.cash * (self.config.execution.annual_cash_rate * self.dt).exp()
                    - after.short_borrowed_shares
                        * spot
                        * self.config.execution.annual_borrow_rate
                        * self.dt;
                if (step + 1).is_multiple_of(self.config.periods_per_session) {
                    after.next_session();
                }
                after.validate()?;
                let error = if self.jump == 0.0 {
                    self.value(step + 1, spot_index, after)?.0
                } else {
                    let mut error = 0.0;
                    for (movement, probability) in [(-1, 1.0 - self.p_up), (1, self.p_up)] {
                        if probability > 0.0 {
                            error +=
                                probability * self.value(step + 1, spot_index + movement, after)?.0;
                        }
                    }
                    error
                };
                if error < best.0 {
                    best = (error, trade);
                }
            }
        }
        finite(&[best.0])?;
        self.memo.insert(key, best);
        Ok(best)
    }
}

/// Exact backward induction on a finite binomial/action grid, with inventory,
/// unsettled shares AND cash in the state. No continuous-hedge approximation or
/// fitted variance penalty. Both solves have the same cash/CB liability, fees and
/// action grid; only stock sellability/locate feasibility is relaxed.
pub fn solve_cb_t0_t1_constrained_hedge(
    initial: &CbHedgeInventoryState,
    config: &CbConstrainedHedgeGridConfig,
) -> Result<CbConstrainedHedgePolicyReport, CbPricingError> {
    let HedgeLaw {
        steps,
        dt,
        jump,
        p_up,
    } = hedge_law(initial, config, false)?;
    let solve = |relaxed| {
        HedgeDp {
            config,
            relaxed,
            steps,
            dt,
            jump,
            p_up,
            memo: BTreeMap::new(),
            visited: 0,
        }
        .value(0, 0, *initial)
    };
    let (error, trade) = solve(false)?;
    let unconstrained = solve(true)?.0;
    let penalty = error - unconstrained;
    if penalty < -1e-10 * (1.0 + error) {
        return Err(CbPricingError::Solver(
            "hedge relaxation did not contain constrained policies".into(),
        ));
    }
    Ok(CbConstrainedHedgePolicyReport {
        min_expected_squared_hedging_error: error,
        unconstrained_hedging_error: unconstrained,
        t1_constraint_variance_penalty: penalty.max(0.0),
        optimal_initial_stock_trade: trade,
    })
}

fn cb_trade(
    state: &mut CbHedgeInventoryState,
    units: f64,
    price: f64,
    config: &CbHedgeExecutionConfig,
) -> f64 {
    let filled = units.max(-state.cb_units);
    state.cb_units += filled;
    state.cash -= filled * price + filled.abs() * price * config.cb_commission_bps / 10_000.0;
    filled
}

#[derive(Clone, Copy)]
struct HedgeLaw {
    steps: usize,
    dt: f64,
    jump: f64,
    p_up: f64,
}

fn hedge_law(
    initial: &CbHedgeInventoryState,
    config: &CbConstrainedHedgeGridConfig,
    allow_recall: bool,
) -> Result<HedgeLaw, CbPricingError> {
    initial.validate()?;
    config.execution.validate()?;
    if !config.initial_stock_price.is_finite()
        || config.initial_stock_price <= 0.0
        || !config.annual_stock_volatility.is_finite()
        || config.annual_stock_volatility < 0.0
        || !config.annual_stock_drift.is_finite()
        || !config.target_cash.is_finite()
        || [
            config.terminal_cb_redemption,
            config.terminal_conversion_ratio,
            config.target_cb_units,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
        || config.horizon_sessions == 0
        || config.periods_per_session == 0
        || config.trading_sessions_per_year == 0
        || config.max_states == 0
        || config.stock_trade_sizes.iter().any(|x| !x.is_finite())
        || config.stock_trade_sizes.windows(2).any(|w| w[0] >= w[1])
        || !config.stock_trade_sizes.contains(&0.0)
        || (!allow_recall && initial.short_borrowed_shares > initial.locate_capacity_shares)
    {
        return Err(invalid(
            "invalid hedge DP law, action grid, liability or inventory",
        ));
    }
    let steps = config
        .horizon_sessions
        .checked_mul(config.periods_per_session)
        .ok_or_else(|| CbPricingError::ResourceLimit("hedge horizon overflow".into()))?;
    if steps > 64 || config.stock_trade_sizes.len() > 101 || config.max_states > 2_000_000 {
        return Err(CbPricingError::ResourceLimit(
            "hedge DP grid exceeds resource bounds".into(),
        ));
    }
    let dt = 1.0 / config.trading_sessions_per_year as f64 / config.periods_per_session as f64;
    let jump = config.annual_stock_volatility * dt.sqrt();
    let p_up = if jump == 0.0 {
        0.5
    } else {
        ((config.annual_stock_drift * dt).exp() - (-jump).exp()) / (jump.exp() - (-jump).exp())
    };
    if !p_up.is_finite() || !(0.0..=1.0).contains(&p_up) {
        return Err(invalid("hedge CRR drift outside branch bounds"));
    }
    Ok(HedgeLaw {
        steps,
        dt,
        jump,
        p_up,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct T0T1PolicyStateKey {
    pub step: usize,
    pub spot_node: i32,
    /// Pre-observation [CB, sellable, locked, pending, short, locate, cash].
    pub inventory_bits: [u64; 7],
}

impl T0T1PolicyStateKey {
    pub fn new(
        step: usize,
        spot_node: i32,
        state: &CbHedgeInventoryState,
    ) -> Result<Self, CbPricingError> {
        state.validate()?;
        Ok(Self {
            step,
            spot_node,
            inventory_bits: [
                state.cb_units,
                state.sellable_shares,
                state.locked_today_shares,
                state.pending_conversion_shares,
                state.short_borrowed_shares,
                state.locate_capacity_shares,
                state.cash,
            ]
            .map(|x| if x == 0.0 { 0 } else { x.to_bits() }),
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct T0T1HedgeAction {
    pub stock_shares: f64,
    pub cb_units: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct T0T1PolicyDecision {
    pub action_index: usize,
    pub expected_squared_error: f64,
    /// Same order as the exported actions; None is an infeasible complete fill.
    pub action_values: Vec<Option<f64>>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct T0T1NodeInput {
    pub cb_dirty_price: f64,
    pub cb_delta: f64,
    pub cb_gamma: f64,
    pub stock_dividend_per_share: f64,
    pub cb_coupon_per_unit: f64,
    /// Total available ceiling before this observation's recall.
    pub locate_capacity_shares: f64,
    pub borrow_recall_shares: f64,
    pub limit_up_locked: bool,
    pub limit_down_locked: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct T0T1PolicyConfig {
    /// Per world: grid.max_states and at most 20 million action-value cells.
    pub grid: CbConstrainedHedgeGridConfig,
    /// Strictly increasing signed CB orders containing zero; no CB shorting.
    pub cb_trade_sizes: Vec<f64>,
    /// Row k has k+1 nodes ordered down to up, including the terminal row.
    /// In the deterministic limit every entry describes the same spot.
    pub node_inputs: Vec<Vec<T0T1NodeInput>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct T0T1SolvedPolicy {
    pub initial: CbHedgeInventoryState,
    pub config: T0T1PolicyConfig,
    /// No-trade first, then declared stock-major/CB-minor Cartesian order.
    pub actions: Vec<T0T1HedgeAction>,
    pub policy: BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    pub t1_relaxed_policy: BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    pub no_proxy_policy: BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    pub constrained_expected_squared_error: f64,
    pub t1_relaxed_expected_squared_error: f64,
    pub no_proxy_expected_squared_error: f64,
    /// A, B, C respectively, including terminal states.
    pub state_counts: [usize; 3],
    pub infeasible_action_counts: [usize; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T0T1ReplayMode {
    OnGridExact,
    /// Spot-linear per-action values at identical inventory/cash and compatible
    /// node constraints/quotes. No cash/inventory extrapolation is supported.
    InterpolatedContinuation,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbHedgeSessionBar {
    pub step: usize,
    pub session_index: usize,
    pub stock_price: f64,
    pub node: T0T1NodeInput,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T0T1PolicyWorld {
    T1Relaxed,
    NoProxy,
    WithProxy,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T0T1ReplayExecution {
    pub step: usize,
    pub session_index: usize,
    pub world: T0T1PolicyWorld,
    pub action: T0T1HedgeAction,
    pub recall_covered_shares: f64,
    pub blocked_recall_shares: f64,
    /// Mandatory recalls may be blocked; selected discretionary orders fill fully.
    pub blocked_fill_count: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct T0T1OptimalReplayReport {
    /// Worlds A (T+1 relaxed), B (no proxy), C (with proxy).
    pub final_inventories: [CbHedgeInventoryState; 3],
    pub final_wealth: [f64; 3],
    pub realized_squared_errors: [f64; 3],
    pub executions: Vec<T0T1ReplayExecution>,
    pub delta_hedge_pnl: f64,
    pub gamma_scalping_pnl: f64,
    pub carry_and_fees_pnl: f64,
    pub model_revaluation_residual_pnl: f64,
    pub t1_lockup_cost: f64,
    pub t0_proxy_alpha: f64,
    pub net_pnl: f64,
    pub interpolation_count: usize,
}

const POLICY_WORLDS: [T0T1PolicyWorld; 3] = [
    T0T1PolicyWorld::T1Relaxed,
    T0T1PolicyWorld::NoProxy,
    T0T1PolicyWorld::WithProxy,
];

fn policy_spot(grid: &CbConstrainedHedgeGridConfig, law: HedgeLaw, step: usize, node: i32) -> f64 {
    grid.initial_stock_price
        * if law.jump == 0.0 {
            (grid.annual_stock_drift * law.dt * step as f64).exp()
        } else {
            (law.jump * f64::from(node)).exp()
        }
}

fn policy_payoff(grid: &CbConstrainedHedgeGridConfig, spot: f64) -> f64 {
    grid.terminal_cb_redemption
        .max(grid.terminal_conversion_ratio * spot)
}

fn policy_close(a: f64, b: f64) -> bool {
    a.is_finite()
        && b.is_finite()
        && (a - b).abs() <= 32.0 * f64::EPSILON * a.abs().max(b.abs()).max(1.0)
}

fn cb_quote_on_tick(price: f64) -> bool {
    let ticks = price * 1000.0;
    price > 0.0 && ticks.is_finite() && (ticks - ticks.round()).abs() <= 1e-7
}

fn validate_policy_node(node: &T0T1NodeInput, terminal: bool) -> Result<(), CbPricingError> {
    finite(&[node.cb_delta, node.cb_gamma])?;
    if [
        node.cb_dirty_price,
        node.stock_dividend_per_share,
        node.cb_coupon_per_unit,
        node.locate_capacity_shares,
        node.borrow_recall_shares,
    ]
    .iter()
    .any(|x| !x.is_finite() || *x < 0.0)
        || (!terminal && !cb_quote_on_tick(node.cb_dirty_price))
        || (node.limit_up_locked && node.limit_down_locked)
    {
        return Err(invalid(
            "invalid policy quote, tick, distribution, locate or execution limits",
        ));
    }
    Ok(())
}

fn validate_policy(
    initial: &CbHedgeInventoryState,
    config: &T0T1PolicyConfig,
) -> Result<HedgeLaw, CbPricingError> {
    let law = hedge_law(initial, &config.grid, true)?;
    if config.cb_trade_sizes.len() > 101 {
        return Err(CbPricingError::ResourceLimit(
            "CB action grid exceeds 101 orders".into(),
        ));
    }
    if !config.cb_trade_sizes.contains(&0.0)
        || config.cb_trade_sizes.iter().any(|x| !x.is_finite())
        || config.cb_trade_sizes.windows(2).any(|w| w[0] >= w[1])
        || config.node_inputs.len() != law.steps + 1
    {
        return Err(invalid(
            "invalid CB action grid or triangular observation horizon",
        ));
    }
    for (step, row) in config.node_inputs.iter().enumerate() {
        if row.len() != step + 1 {
            return Err(invalid("policy node inputs must have triangular shape"));
        }
        for (i, node) in row.iter().enumerate() {
            validate_policy_node(node, step == law.steps)?;
            let spot = policy_spot(&config.grid, law, step, 2 * i as i32 - step as i32);
            if !spot.is_finite() || spot <= 0.0 {
                return Err(CbPricingError::NonFiniteResult);
            }
            if step == law.steps
                && !policy_close(node.cb_dirty_price, policy_payoff(&config.grid, spot))
            {
                return Err(invalid(
                    "terminal CB quote must equal the specified terminal payoff",
                ));
            }
            if law.jump == 0.0 && *node != row[0] {
                return Err(invalid(
                    "deterministic node inputs must agree across each row",
                ));
            }
        }
    }
    Ok(law)
}

fn policy_node(
    config: &T0T1PolicyConfig,
    law: HedgeLaw,
    step: usize,
    spot_node: i32,
) -> T0T1NodeInput {
    config.node_inputs[step][if law.jump == 0.0 {
        0
    } else {
        ((spot_node + step as i32) / 2) as usize
    }]
}

// All node distributions precede orders. A failed recall remains encoded as
// short > locate until covered, even if a later quote offers fresh capacity.
fn prepare_policy_node(
    mut state: CbHedgeInventoryState,
    node: T0T1NodeInput,
    spot: f64,
    execution: &CbHedgeExecutionConfig,
    world: T0T1PolicyWorld,
) -> Result<(CbHedgeInventoryState, f64, f64), CbPricingError> {
    if world == T0T1PolicyWorld::T1Relaxed {
        state.next_session();
    }
    state.cash += (state.sellable_shares + state.locked_today_shares - state.short_borrowed_shares)
        * node.stock_dividend_per_share
        + state.cb_units * node.cb_coupon_per_unit;
    let old_short = state.short_borrowed_shares;
    let mut recall = ((old_short - state.locate_capacity_shares).max(0.0)
        + node.borrow_recall_shares)
        .min(old_short)
        .max((old_short - node.locate_capacity_shares).max(0.0));
    state.locate_capacity_shares = if recall > 0.0 {
        node.locate_capacity_shares
            .min((old_short - recall).max(0.0))
    } else {
        node.locate_capacity_shares
    };
    cover_recall(
        &mut state,
        &mut recall,
        spot,
        (node.limit_up_locked, node.limit_down_locked),
        execution,
    );
    state.validate()?;
    Ok((state, old_short - state.short_borrowed_shares, recall))
}

fn execute_policy_action(
    state: CbHedgeInventoryState,
    action: T0T1HedgeAction,
    spot: f64,
    node: T0T1NodeInput,
    execution: &CbHedgeExecutionConfig,
    world: T0T1PolicyWorld,
) -> Result<Option<CbHedgeInventoryState>, CbPricingError> {
    if (world != T0T1PolicyWorld::WithProxy && action.cb_units != 0.0)
        || action.cb_units < -state.cb_units
    {
        return Ok(None);
    }
    let mut after = state;
    let fill = stock_trade_with_constraints(
        &mut after,
        action.stock_shares,
        spot,
        (node.limit_up_locked, node.limit_down_locked),
        execution,
        world == T0T1PolicyWorld::T1Relaxed,
        false,
    );
    if fill.blocked || fill.filled != action.stock_shares {
        return Ok(None);
    }
    if cb_trade(&mut after, action.cb_units, node.cb_dirty_price, execution) != action.cb_units {
        return Ok(None);
    }
    after.validate()?;
    Ok(Some(after))
}

fn advance_policy_state(
    mut state: CbHedgeInventoryState,
    spot: f64,
    step: usize,
    config: &CbConstrainedHedgeGridConfig,
    law: HedgeLaw,
) -> Result<CbHedgeInventoryState, CbPricingError> {
    state.cash = state.cash * (config.execution.annual_cash_rate * law.dt).exp()
        - state.short_borrowed_shares * spot * config.execution.annual_borrow_rate * law.dt;
    if (step + 1).is_multiple_of(config.periods_per_session) {
        state.next_session();
    }
    state.validate()?;
    Ok(state)
}

struct PolicyDp<'a> {
    config: &'a T0T1PolicyConfig,
    actions: &'a [T0T1HedgeAction],
    world: T0T1PolicyWorld,
    law: HedgeLaw,
    policy: BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    visited: usize,
    infeasible: usize,
}

impl PolicyDp<'_> {
    fn value(
        &mut self,
        step: usize,
        spot_node: i32,
        state: CbHedgeInventoryState,
    ) -> Result<f64, CbPricingError> {
        let key = T0T1PolicyStateKey::new(step, spot_node, &state)?;
        if let Some(decision) = self.policy.get(&key) {
            return Ok(decision.expected_squared_error);
        }
        self.visited += 1;
        if self.visited > self.config.grid.max_states
            || self.visited.saturating_mul(self.actions.len()) > 20_000_000
        {
            return Err(CbPricingError::ResourceLimit(
                "policy exceeds state/action-value budget".into(),
            ));
        }
        let spot = policy_spot(&self.config.grid, self.law, step, spot_node);
        let node = policy_node(self.config, self.law, step, spot_node);
        let (state, _, _) =
            prepare_policy_node(state, node, spot, &self.config.grid.execution, self.world)?;
        let mut decision = T0T1PolicyDecision {
            action_index: 0,
            expected_squared_error: f64::INFINITY,
            action_values: vec![None; self.actions.len()],
        };
        if step == self.law.steps {
            let target = self.config.grid.target_cash
                + self.config.grid.target_cb_units * policy_payoff(&self.config.grid, spot);
            decision.expected_squared_error =
                (state.wealth(spot, node.cb_dirty_price) - target).powi(2);
            decision.action_values[0] = Some(decision.expected_squared_error);
        } else {
            for (i, &action) in self.actions.iter().enumerate() {
                let Some(after) = execute_policy_action(
                    state,
                    action,
                    spot,
                    node,
                    &self.config.grid.execution,
                    self.world,
                )?
                else {
                    self.infeasible += 1;
                    continue;
                };
                let after = advance_policy_state(after, spot, step, &self.config.grid, self.law)?;
                let value = if self.law.jump == 0.0 {
                    self.value(step + 1, spot_node, after)?
                } else {
                    let mut total = 0.0;
                    for (movement, p) in [(-1, 1.0 - self.law.p_up), (1, self.law.p_up)] {
                        if p > 0.0 {
                            total += p * self.value(step + 1, spot_node + movement, after)?;
                        }
                    }
                    total
                };
                finite(&[value])?;
                decision.action_values[i] = Some(value);
                if value < decision.expected_squared_error {
                    decision.action_index = i;
                    decision.expected_squared_error = value;
                }
            }
        }
        finite(&[decision.expected_squared_error])?;
        let value = decision.expected_squared_error;
        self.policy.insert(key, decision);
        Ok(value)
    }
}

/// Three matched finite-state Bellman solves. A removes only T+1 locks, B keeps
/// T+1 without CB trades, C also admits T+0 CB trades. The legacy solver's
/// both-constraints-relaxed comparison is intentionally a different API.
pub fn solve_cb_t0_t1_constrained_hedge_with_policy(
    initial: &CbHedgeInventoryState,
    config: &T0T1PolicyConfig,
) -> Result<T0T1SolvedPolicy, CbPricingError> {
    let law = validate_policy(initial, config)?;
    let actions = policy_actions(config);
    let mut maps = Vec::with_capacity(3);
    let mut values = [0.0; 3];
    let mut state_counts = [0; 3];
    let mut infeasible_action_counts = [0; 3];
    for (i, world) in POLICY_WORLDS.into_iter().enumerate() {
        let mut dp = PolicyDp {
            config,
            actions: &actions,
            world,
            law,
            policy: BTreeMap::new(),
            visited: 0,
            infeasible: 0,
        };
        values[i] = dp.value(0, 0, *initial)?;
        state_counts[i] = dp.visited;
        infeasible_action_counts[i] = dp.infeasible;
        maps.push(dp.policy);
    }
    let policy = maps.pop().unwrap();
    let no_proxy_policy = maps.pop().unwrap();
    let t1_relaxed_policy = maps.pop().unwrap();
    Ok(T0T1SolvedPolicy {
        initial: *initial,
        config: config.clone(),
        actions,
        policy,
        t1_relaxed_policy,
        no_proxy_policy,
        constrained_expected_squared_error: values[2],
        t1_relaxed_expected_squared_error: values[0],
        no_proxy_expected_squared_error: values[1],
        state_counts,
        infeasible_action_counts,
    })
}

fn policy_actions(config: &T0T1PolicyConfig) -> Vec<T0T1HedgeAction> {
    let mut actions = vec![T0T1HedgeAction::default()];
    for &stock_shares in &config.grid.stock_trade_sizes {
        for &cb_units in &config.cb_trade_sizes {
            if stock_shares != 0.0 || cb_units != 0.0 {
                actions.push(T0T1HedgeAction {
                    stock_shares,
                    cb_units,
                });
            }
        }
    }
    actions
}

fn check_policy_decision(
    decision: &T0T1PolicyDecision,
    actions: usize,
) -> Result<(), CbPricingError> {
    if decision.action_values.len() != actions
        || decision.action_index >= actions
        || !decision.expected_squared_error.is_finite()
        || decision.expected_squared_error < 0.0
        || decision
            .action_values
            .iter()
            .flatten()
            .any(|v| !v.is_finite() || *v < 0.0)
        || decision.action_values[decision.action_index] != Some(decision.expected_squared_error)
    {
        return Err(invalid("invalid stored policy decision/action values"));
    }
    Ok(())
}

fn unsupported_policy_domain() -> CbPricingError {
    CbPricingError::UnsupportedClause(
        "policy continuation has no compatible spot/inventory/cash/constraint stencil".into(),
    )
}

fn same_policy_constraints(a: T0T1NodeInput, b: T0T1NodeInput) -> bool {
    a.stock_dividend_per_share == b.stock_dividend_per_share
        && a.cb_coupon_per_unit == b.cb_coupon_per_unit
        && a.locate_capacity_shares == b.locate_capacity_shares
        && a.borrow_recall_shares == b.borrow_recall_shares
        && a.limit_up_locked == b.limit_up_locked
        && a.limit_down_locked == b.limit_down_locked
}

fn replay_decision(
    solved: &T0T1SolvedPolicy,
    map: &BTreeMap<T0T1PolicyStateKey, T0T1PolicyDecision>,
    before: CbHedgeInventoryState,
    prepared: CbHedgeInventoryState,
    bar: &CbHedgeSessionBar,
    law: HedgeLaw,
    world: T0T1PolicyWorld,
    mode: T0T1ReplayMode,
) -> Result<(usize, bool), CbPricingError> {
    let bits = T0T1PolicyStateKey::new(bar.step, 0, &before)?.inventory_bits;
    let mut lower = None;
    let mut upper = None;
    // Scan only the current time row; the map is also the complete exported cache.
    let start = T0T1PolicyStateKey {
        step: bar.step,
        spot_node: i32::MIN,
        inventory_bits: [0; 7],
    };
    let end = T0T1PolicyStateKey {
        step: bar.step,
        spot_node: i32::MAX,
        inventory_bits: [u64::MAX; 7],
    };
    for (key, value) in map.range(start..=end) {
        if key.inventory_bits != bits {
            continue;
        }
        if (law.jump == 0.0 && key.spot_node != 0)
            || (law.jump != 0.0
                && (key.spot_node < -(bar.step as i32)
                    || key.spot_node > bar.step as i32
                    || (key.spot_node + bar.step as i32) % 2 != 0))
        {
            return Err(invalid("invalid stored policy spot node"));
        }
        check_policy_decision(value, solved.actions.len())?;
        let node = policy_node(&solved.config, law, bar.step, key.spot_node);
        let spot = policy_spot(&solved.config.grid, law, bar.step, key.spot_node);
        if policy_close(spot, bar.stock_price) && node == bar.node {
            return Ok((value.action_index, false));
        }
        if !same_policy_constraints(node, bar.node) {
            continue;
        }
        if spot < bar.stock_price && lower.is_none_or(|(s, _, _)| spot > s) {
            lower = Some((spot, node, value));
        }
        if spot > bar.stock_price && upper.is_none_or(|(s, _, _)| spot < s) {
            upper = Some((spot, node, value));
        }
    }
    if mode == T0T1ReplayMode::OnGridExact {
        return Err(invalid(
            "observation or full inventory state is absent from the exact policy",
        ));
    }
    let (lo, hi) = lower.zip(upper).ok_or_else(unsupported_policy_domain)?;
    let w = (bar.stock_price - lo.0) / (hi.0 - lo.0);
    if !policy_close(
        bar.node.cb_dirty_price,
        lo.1.cb_dirty_price * (1.0 - w) + hi.1.cb_dirty_price * w,
    ) {
        return Err(unsupported_policy_domain());
    }
    let mut best = (0, f64::INFINITY);
    for (i, &action) in solved.actions.iter().enumerate() {
        if execute_policy_action(
            prepared,
            action,
            bar.stock_price,
            bar.node,
            &solved.config.grid.execution,
            world,
        )?
        .is_none()
        {
            continue;
        }
        let (a, b) =
            lo.2.action_values
                .get(i)
                .copied()
                .flatten()
                .zip(hi.2.action_values.get(i).copied().flatten())
                .ok_or_else(unsupported_policy_domain)?;
        let value = a * (1.0 - w) + b * w;
        finite(&[value])?;
        if value < best.1 {
            best = (i, value);
        }
    }
    if !best.1.is_finite() {
        return Err(unsupported_policy_domain());
    }
    Ok((best.0, true))
}

/// Observations, distributions and recalls are contemporaneous. Terminal marks
/// are post-distribution, with no terminal discretionary trade. Component P&L
/// uses A's prior-observation Greeks; B/C enter only through matched wealth gaps.
pub fn replay_cb_t0_t1_optimal_policy(
    solved: &T0T1SolvedPolicy,
    tape: &[CbHedgeSessionBar],
    mode: T0T1ReplayMode,
) -> Result<T0T1OptimalReplayReport, CbPricingError> {
    let law = validate_policy(&solved.initial, &solved.config)?;
    if tape.len() != law.steps + 1 || solved.actions != policy_actions(&solved.config) {
        return Err(invalid(
            "policy replay requires a complete horizon and the solved action grid",
        ));
    }
    let mut previous_node = 0;
    for (step, bar) in tape.iter().enumerate() {
        validate_policy_node(&bar.node, step == law.steps)?;
        if bar.step != step
            || bar.session_index != step / solved.config.grid.periods_per_session
            || !bar.stock_price.is_finite()
            || bar.stock_price <= 0.0
        {
            return Err(invalid(
                "unsorted policy observations or mismatched exchange sessions",
            ));
        }
        if step == law.steps
            && !policy_close(
                bar.node.cb_dirty_price,
                policy_payoff(&solved.config.grid, bar.stock_price),
            )
        {
            return Err(invalid("replay terminal mark differs from payoff"));
        }
        if mode == T0T1ReplayMode::OnGridExact {
            let node = if law.jump == 0.0 {
                0
            } else {
                (0..=step)
                    .map(|i| 2 * i as i32 - step as i32)
                    .find(|&z| {
                        policy_close(
                            bar.stock_price,
                            policy_spot(&solved.config.grid, law, step, z),
                        )
                    })
                    .ok_or_else(|| invalid("stock observation is off the solved grid"))?
            };
            if !policy_close(
                bar.stock_price,
                policy_spot(&solved.config.grid, law, step, node),
            ) || bar.node != policy_node(&solved.config, law, step, node)
                || (step > 0 && law.jump != 0.0 && (node - previous_node).abs() != 1)
                || (step > 0
                    && law.jump != 0.0
                    && ((node > previous_node && law.p_up == 0.0)
                        || (node < previous_node && law.p_up == 1.0)))
            {
                return Err(invalid(
                    "tape is not a reachable path of the solved observation law",
                ));
            }
            previous_node = node;
        } else {
            let low = policy_spot(&solved.config.grid, law, step, -(step as i32));
            let high = policy_spot(&solved.config.grid, law, step, step as i32);
            if (bar.stock_price < low && !policy_close(bar.stock_price, low))
                || (bar.stock_price > high && !policy_close(bar.stock_price, high))
            {
                return Err(unsupported_policy_domain());
            }
        }
    }
    let initial_wealth = solved
        .initial
        .wealth(tape[0].stock_price, tape[0].node.cb_dirty_price);
    let maps = [
        &solved.t1_relaxed_policy,
        &solved.no_proxy_policy,
        &solved.policy,
    ];
    let mut states = [solved.initial; 3];
    let mut executions = Vec::with_capacity(tape.len() * 3);
    let mut delta = 0.0;
    let mut gamma = 0.0;
    let mut carry = 0.0;
    let mut residual = 0.0;
    let mut interpolation_count = 0;
    for (step, bar) in tape.iter().enumerate() {
        if step > 0 {
            let prior = &tape[step - 1];
            let ds = bar.stock_price - prior.stock_price;
            delta += (states[0].net_shares() + states[0].cb_units * prior.node.cb_delta) * ds;
            let g = 0.5 * states[0].cb_units * prior.node.cb_gamma * ds * ds;
            gamma += g;
            residual += states[0].cb_units
                * (bar.node.cb_dirty_price - prior.node.cb_dirty_price - prior.node.cb_delta * ds)
                - g;
            let cash = states[0].cash;
            for state in &mut states {
                *state = advance_policy_state(
                    *state,
                    prior.stock_price,
                    step - 1,
                    &solved.config.grid,
                    law,
                )?;
            }
            carry += states[0].cash - cash;
        }
        for (i, world) in POLICY_WORLDS.into_iter().enumerate() {
            let before = states[i];
            let (prepared, covered, blocked) = prepare_policy_node(
                before,
                bar.node,
                bar.stock_price,
                &solved.config.grid.execution,
                world,
            )?;
            let (index, interpolated) =
                if step == law.steps && mode == T0T1ReplayMode::InterpolatedContinuation {
                    (0, false) // Terminal payoff is known analytically, not fitted.
                } else {
                    replay_decision(solved, maps[i], before, prepared, bar, law, world, mode)?
                };
            interpolation_count += usize::from(interpolated);
            let action = *solved
                .actions
                .get(index)
                .ok_or_else(|| invalid("policy action index is out of range"))?;
            if step == law.steps && index != 0 {
                return Err(invalid("terminal policy must not trade"));
            }
            states[i] = execute_policy_action(
                prepared,
                action,
                bar.stock_price,
                bar.node,
                &solved.config.grid.execution,
                world,
            )?
            .ok_or_else(|| invalid("stored policy action is infeasible"))?;
            if i == 0 {
                carry += states[i].wealth(bar.stock_price, bar.node.cb_dirty_price)
                    - before.wealth(bar.stock_price, bar.node.cb_dirty_price);
            }
            executions.push(T0T1ReplayExecution {
                step,
                session_index: bar.session_index,
                world,
                action,
                recall_covered_shares: covered,
                blocked_recall_shares: blocked,
                blocked_fill_count: usize::from(blocked > 0.0),
            });
        }
    }
    let last = &tape[law.steps];
    let wealth = states.map(|s| s.wealth(last.stock_price, last.node.cb_dirty_price));
    let target = solved.config.grid.target_cash
        + solved.config.grid.target_cb_units * policy_payoff(&solved.config.grid, last.stock_price);
    let errors = wealth.map(|w| (w - target).powi(2));
    finite(&wealth)?;
    finite(&errors)?;
    finite(&[initial_wealth, delta, gamma, carry, residual])?;
    finite(&[
        wealth[0] - wealth[1],
        wealth[2] - wealth[1],
        wealth[2] - initial_wealth,
    ])?;
    Ok(T0T1OptimalReplayReport {
        final_inventories: states,
        final_wealth: wealth,
        realized_squared_errors: errors,
        executions,
        delta_hedge_pnl: delta,
        gamma_scalping_pnl: gamma,
        carry_and_fees_pnl: carry,
        model_revaluation_residual_pnl: residual,
        t1_lockup_cost: wealth[0] - wealth[1],
        t0_proxy_alpha: wealth[2] - wealth[1],
        net_pnl: wealth[2] - initial_wealth,
        interpolation_count,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForcedRedemptionTailConfig {
    pub as_of: Date,
    pub last_trading_session: Date,
    pub last_conversion_session: Date,
    /// Listing of shares elected on as_of, not those elected at the cutoff.
    pub share_listing_session: Date,
    pub redemption_payment_session: Date,
    pub cb_units: f64,
    pub cb_dirty_bid: f64,
    pub stock_bid: f64,
    pub sellable_shares: f64,
    pub borrowed_shares: f64,
    pub locate_capacity_shares: f64,
    /// Conditional on delivery, before the notice supply-impact haircut.
    pub expected_unwind_stock_price: f64,
    pub stressed_unwind_stock_price: f64,
    /// Stress recall of newly located hedge shares before delivery. Existing
    /// borrow is an unchanged baseline liability, but consumes locate capacity.
    pub borrow_recall_shares: f64,
    /// No current sell depth; stress also leaves delivered shares unsold/marked.
    pub stock_limit_down_locked: bool,
    pub execution: CbHedgeExecutionConfig,
    pub notice: crate::RedemptionNoticeWindowConfig,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ForcedRedemptionTailAction {
    SellCbBeforeTradingStop,
    ConvertAndHedgeWithExistingOrLocate,
    ConvertUnhedgedNextDayUnwind,
    HoldInNoticeWindow,
    AcceptForcedRedemptionCash,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForcedRedemptionTailActionValue {
    pub action: ForcedRedemptionTailAction,
    pub feasible: bool,
    pub reason: Option<String>,
    pub expected_net_pv: Option<f64>,
    pub stressed_pnl: Option<f64>,
    pub actually_hedged_shares: f64,
    pub residual_unhedged_shares: f64,
    pub stressed_unhedged_shares: f64,
    pub stressed_unwind_blocked: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ForcedRedemptionTailReport {
    pub integer_share_entitlement: u64,
    pub residual_cash_entitlement: f64,
    pub residual_cash_payment_date: Date,
    pub actions: Vec<ForcedRedemptionTailActionValue>,
    pub best_feasible_action: Option<ForcedRedemptionTailAction>,
    pub notice: crate::RedemptionNoticeWindowReport,
}

fn tail_sessions(
    contract: &ResolvedConvertibleBond,
    left: Date,
    right: Date,
) -> Result<usize, CbPricingError> {
    let mut date = left;
    let mut count = 0;
    while date < right {
        if count == 512 {
            return Err(CbPricingError::ResourceLimit(
                "tail session horizon exceeds 512".into(),
            ));
        }
        date = contract.calendar.advance_business_days(date, 1)?;
        count += 1;
    }
    if date != right {
        return Err(invalid("tail endpoint is not an exchange session"));
    }
    Ok(count)
}

fn tail_no_conversion_contract(contract: &ResolvedConvertibleBond) -> ResolvedConvertibleBond {
    let mut cash = contract.clone();
    cash.spec
        .spec
        .conversion
        .suspension_windows
        .push(crate::ConversionSuspension {
            start_date: cash.spec.spec.conversion.window_start,
            end_date: cash.spec.spec.conversion.window_end,
        });
    cash
}

fn tail_cash_contract(
    contract: &ResolvedConvertibleBond,
) -> Result<ResolvedConvertibleBond, CbPricingError> {
    let mut cash = tail_no_conversion_contract(contract);
    cash.spec.spec.holder_puts.clear();
    cash.event_book = crate::ResolvedEventBook::new(
        cash.event_book
            .events
            .into_iter()
            .filter(|e| !matches!(e.kind, EventKind::HolderPut { .. }))
            .collect(),
        cash.event_book.conflict_policy,
    )?;
    Ok(cash)
}

/// Cash-financed-lot PV, relative to leaving the existing stock/borrow book
/// unchanged. Realized cash accrues at the execution cash rate to the later of
/// listing/payment, then discounts on the market curve. Holding uses the same
/// stock/default law with cash discounted at that account rate, and continuous
/// entitlements (not a promise of executable liquidity). The attached notice
/// report retains ordinary market discounting.
/// Conversion alternatives use integer whole-lot shares; stock substitution
/// consumes delivered shares to restore existing inventory, never free stock.
/// Stress is a scenario P&L, not an arbitrage guarantee. A limit-down remainder
/// is marked, not falsely reported as a completed sale.
pub fn evaluate_cb_forced_redemption_tail_unwind(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    config: &ForcedRedemptionTailConfig,
) -> Result<ForcedRedemptionTailReport, CbPricingError> {
    config.execution.validate()?;
    market.validate()?;
    if config.as_of != contract.valuation_date
        || config.as_of != market.valuation_date
        || config.last_trading_session < contract.spec.spec.listing_date
        || config.last_trading_session > config.last_conversion_session
        || config.last_conversion_session > config.redemption_payment_session
        || config.as_of > config.redemption_payment_session
        || config.share_listing_session <= config.as_of
        || config.borrowed_shares > config.locate_capacity_shares
        || !config.cb_units.is_finite()
        || config.cb_units <= 0.0
        || !cb_quote_on_tick(config.cb_dirty_bid)
        || !config.stock_bid.is_finite()
        || config.stock_bid <= 0.0
        || [
            config.sellable_shares,
            config.borrowed_shares,
            config.locate_capacity_shares,
            config.expected_unwind_stock_price,
            config.stressed_unwind_stock_price,
            config.borrow_recall_shares,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
    {
        return Err(invalid("invalid tail dates, lot, quotes or inventories"));
    }
    for date in [
        config.as_of,
        config.last_trading_session,
        config.last_conversion_session,
        config.share_listing_session,
        config.redemption_payment_session,
    ] {
        if !contract.calendar.is_business_day(date)? {
            return Err(invalid("tail dates must be resolved exchange sessions"));
        }
    }
    let election_end = config.last_conversion_session.max(config.as_of);
    let listing_lag = tail_sessions(contract, config.as_of, config.share_listing_session)?;
    if config.notice.notice_trade_sessions
        != tail_sessions(
            contract,
            config.as_of,
            config.last_trading_session.max(config.as_of),
        )?
        || config.notice.notice_conversion_sessions
            != tail_sessions(contract, config.as_of, election_end)?
        || config.notice.payment_settlement_sessions
            != tail_sessions(contract, election_end, config.redemption_payment_session)?
        || config.notice.t1_delivery_lag_sessions != listing_lag
        || listing_lag
            < contract
                .spec
                .spec
                .conversion
                .settlement_lag_days
                .max(contract.spec.spec.conversion_settlement.settlement_lag_days)
                as usize
    {
        return Err(invalid(
            "notice/listing dates disagree with supplied sessions or legal settlement lag",
        ));
    }
    let minimum = contract
        .spec
        .spec
        .conversion
        .minimum_units
        .max(contract.spec.spec.conversion_settlement.minimum_units);
    let may_convert = config.cb_units >= minimum
        && config.as_of <= config.last_conversion_session
        && contract.conversion_is_available(config.as_of);
    // Check the original support boundary before constructing any counterfactual.
    let original_notice =
        crate::evaluate_cb_redemption_notice_window(contract, market, &config.notice)?;
    let cash_contract = tail_cash_contract(contract)?;
    let no_conversion = tail_no_conversion_contract(contract);
    let held_contract = if config.cb_units < minimum {
        &no_conversion
    } else {
        contract
    };
    let cash_notice =
        crate::evaluate_cb_redemption_notice_window(&cash_contract, market, &config.notice)?;
    let funded_notice = |contract: &ResolvedConvertibleBond, market: &ConvertibleMarketSnapshot| {
        crate::structural::notice_window_with_cash_rate(
            contract,
            market,
            &config.notice,
            Some(config.execution.annual_cash_rate),
        )
    };
    let funded_hold = funded_notice(held_contract, market)?;
    let funded_cash = funded_notice(&cash_contract, market)?;
    let notice = if config.as_of > config.last_conversion_session {
        cash_notice
    } else if config.cb_units < minimum {
        crate::evaluate_cb_redemption_notice_window(held_contract, market, &config.notice)?
    } else {
        original_notice
    };
    let strike = contract.events_on(config.as_of).iter().fold(
        contract.state.conversion_price,
        |k, e| match e.kind {
            EventKind::Reset {
                price,
                trigger: None,
                ..
            } => k.min(price),
            _ => k,
        },
    );
    let principal = contract.state.outstanding_principal;
    let ratio = contract.state.conversion_ratio * (contract.state.conversion_price / strike);
    if !policy_close(ratio, principal / strike) {
        return Err(CbPricingError::UnsupportedClause("tail residual-principal cash formula requires the current principal/strike conversion ratio".into()));
    }
    let total_principal = config.cb_units * principal;
    let entitlement = total_principal / strike;
    finite(&[total_principal, entitlement])?;
    if entitlement >= (1_u64 << 53) as f64 {
        return Err(CbPricingError::ResourceLimit(
            "integer share entitlement exceeds exact f64 range".into(),
        ));
    }
    let shares = entitlement.floor();
    let residual = (total_principal - shares * strike).max(0.0);
    let residual = if policy_close(residual, 0.0) {
        0.0
    } else {
        residual
    };
    if residual > 0.0
        && !(contract.spec.spec.conversion.fractional_cash_in_lieu
            && contract
                .spec
                .spec
                .conversion_settlement
                .fractional_cash_in_lieu)
    {
        return Err(CbPricingError::UnsupportedClause(
            "fractional conversion without residual-principal cash settlement is not supported"
                .into(),
        ));
    }
    let t_listing = (config.share_listing_session - config.as_of) as f64 / 365.0;
    let t_payment = (config.redemption_payment_session - config.as_of) as f64 / 365.0;
    let horizon = t_listing.max(t_payment);
    let discount = market.discount_factor(horizon);
    let cash_pv = |cash: f64, t: f64| {
        cash * (config.execution.annual_cash_rate * (horizon - t)).exp() * discount
    };
    let initial_cost = cash_pv(config.cb_units * config.cb_dirty_bid, 0.0);
    let recovery = market
        .credit_recovery
        .unwrap_or(contract.spec.spec.default_terms.recovery_rate);
    let survival = |t: f64| market.survival_probability(t) / market.survival_probability(0.0);
    let delivery_survival = survival(t_listing);
    let residual_factor = survival(t_payment) + recovery * (1.0 - survival(t_payment));
    finite(&[discount, initial_cost, delivery_survival, residual_factor])?;
    if discount <= 0.0
        || !(0.0..=1.0).contains(&delivery_survival)
        || !(0.0..=1.0).contains(&residual_factor)
    {
        return Err(invalid("invalid tail discount/survival law"));
    }
    let accrued = if contract.spec.spec.conversion.accrued_interest
        || contract
            .spec
            .spec
            .conversion_settlement
            .accrued_interest_on_conversion
    {
        crate::cashflows::exercise_accrued_amount(
            &contract.coupons,
            config.as_of,
            contract.spec.spec.face_per_unit,
        ) * config.cb_units
    } else {
        0.0
    };
    let today_coupon: f64 = contract
        .events_on(config.as_of)
        .iter()
        .filter(|e| matches!(e.kind, EventKind::Coupon))
        .map(|e| e.cash_amount * config.cb_units)
        .sum();
    let sell_fee = (config.execution.stock_commission_bps
        + config.execution.stock_stamp_duty_sell_bps)
        / 10_000.0;
    let buy_fee = config.execution.stock_commission_bps / 10_000.0;
    let capacity =
        config.sellable_shares + (config.locate_capacity_shares - config.borrowed_shares).max(0.0);
    finite(&[capacity, accrued, today_coupon])?;
    let hedge = shares.min(capacity);
    let convert_value = |hedged: f64, stress: bool| -> Result<(f64, f64), CbPricingError> {
        let borrowed = (hedged - config.sellable_shares).max(0.0);
        let recalled = if stress {
            config.borrow_recall_shares.min(borrowed)
        } else {
            0.0
        };
        let remaining_hedge = hedged - recalled;
        let unwind = if stress {
            config.stressed_unwind_stock_price
        } else {
            config.expected_unwind_stock_price
        };
        let locked = stress && config.stock_limit_down_locked;
        let mut book = CbHedgeInventoryState {
            sellable_shares: config.sellable_shares,
            short_borrowed_shares: config.borrowed_shares,
            locate_capacity_shares: config.locate_capacity_shares,
            ..Default::default()
        };
        let fill = stock_trade(
            &mut book,
            -hedged,
            config.stock_bid,
            (false, config.stock_limit_down_locked),
            &config.execution,
            false,
        );
        if fill.blocked || fill.filled != -hedged {
            return Err(invalid("tail hedge exceeds executable inventory/locate"));
        }
        // A stress recall buys back new borrow now, exposing the matching
        // delivered shares again; the old borrow book is not credited as profit.
        stock_trade(
            &mut book,
            recalled,
            config.stock_bid,
            (false, false),
            &config.execution,
            false,
        );
        let survivor = (shares - remaining_hedge)
            * unwind
            * (1.0 - config.notice.conversion_supply_impact_bps / 10_000.0)
            * if locked { 1.0 } else { 1.0 - sell_fee };
        // Pending share default follows the notice receivable convention. Any
        // hedged stock still has to be replaced, including substitution stock.
        let default_cash = recovery * shares * unwind - remaining_hedge * unwind * (1.0 + buy_fee);
        let delivery = delivery_survival * survivor + (1.0 - delivery_survival) * default_cash;
        let borrow_fee = (borrowed - recalled)
            * config.stock_bid
            * config.execution.annual_borrow_rate
            * t_listing;
        let pv = cash_pv(book.cash + accrued + today_coupon, 0.0)
            + cash_pv(delivery - borrow_fee, t_listing)
            + cash_pv(residual * residual_factor, t_payment)
            - initial_cost;
        finite(&[pv])?;
        Ok((pv, shares - remaining_hedge))
    };
    let mut stress_market = market.clone();
    // Zero spot is a supported liquidation scenario, but not a market snapshot.
    // At zero stock, suppress conversion but preserve any senior put rights.
    let stressed_notice = if config.stressed_unwind_stock_price == 0.0 {
        funded_notice(&no_conversion, market)?
    } else {
        stress_market.spot = config.stressed_unwind_stock_price;
        if let Some(surface) = &mut stress_market.equity_surface {
            surface.spot = stress_market.spot;
        }
        funded_notice(held_contract, &stress_market)?
    };
    let mut actions = Vec::with_capacity(5);
    for action in [
        ForcedRedemptionTailAction::SellCbBeforeTradingStop,
        ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate,
        ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind,
        ForcedRedemptionTailAction::HoldInNoticeWindow,
        ForcedRedemptionTailAction::AcceptForcedRedemptionCash,
    ] {
        let reason = match action {
            ForcedRedemptionTailAction::SellCbBeforeTradingStop
                if config.as_of > config.last_trading_session
                    || contract.spec.spec.transfer_restrictions.restricted =>
            {
                Some("CB trading has stopped or transfers are restricted")
            }
            ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
            | ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind
                if !may_convert =>
            {
                Some("conversion cutoff, eligibility or minimum units prohibit this election")
            }
            ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
                if config.stock_limit_down_locked || hedge == 0.0 =>
            {
                Some("no executable stock sell depth or inventory/locate capacity")
            }
            ForcedRedemptionTailAction::HoldInNoticeWindow
                if config.as_of >= config.last_conversion_session =>
            {
                Some("no notice election sessions remain")
            }
            _ => None,
        };
        let mut row = ForcedRedemptionTailActionValue {
            action,
            feasible: reason.is_none(),
            reason: reason.map(str::to_owned),
            expected_net_pv: None,
            stressed_pnl: None,
            actually_hedged_shares: 0.0,
            residual_unhedged_shares: 0.0,
            stressed_unhedged_shares: 0.0,
            stressed_unwind_blocked: false,
        };
        if row.feasible {
            let (expected, stress) = match action {
                ForcedRedemptionTailAction::SellCbBeforeTradingStop => {
                    let mut book = CbHedgeInventoryState {
                        cb_units: config.cb_units,
                        ..Default::default()
                    };
                    cb_trade(
                        &mut book,
                        -config.cb_units,
                        config.cb_dirty_bid,
                        &config.execution,
                    );
                    let pv = cash_pv(book.cash, 0.0) - initial_cost;
                    (pv, pv)
                }
                ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
                | ForcedRedemptionTailAction::ConvertUnhedgedNextDayUnwind => {
                    let hedged = if action
                        == ForcedRedemptionTailAction::ConvertAndHedgeWithExistingOrLocate
                    {
                        hedge
                    } else {
                        0.0
                    };
                    let (expected, _) = convert_value(hedged, false)?;
                    let (stress, exposed) = convert_value(hedged, true)?;
                    row.actually_hedged_shares = hedged;
                    row.residual_unhedged_shares = shares - hedged;
                    row.stressed_unhedged_shares = exposed;
                    row.stressed_unwind_blocked = config.stock_limit_down_locked && exposed > 0.0;
                    (expected, stress)
                }
                ForcedRedemptionTailAction::HoldInNoticeWindow => (
                    cash_pv(config.cb_units * funded_hold.irrevocable_notice_price, 0.0)
                        - initial_cost,
                    cash_pv(
                        config.cb_units * stressed_notice.irrevocable_notice_price,
                        0.0,
                    ) - initial_cost,
                ),
                ForcedRedemptionTailAction::AcceptForcedRedemptionCash => {
                    let pv = cash_pv(config.cb_units * funded_cash.irrevocable_notice_price, 0.0)
                        - initial_cost;
                    (pv, pv)
                }
            };
            finite(&[expected, stress])?;
            row.expected_net_pv = Some(expected);
            row.stressed_pnl = Some(stress);
        }
        actions.push(row);
    }
    actions.sort_by(|a, b| match (a.expected_net_pv, b.expected_net_pv) {
        (Some(x), Some(y)) if x == y => a.action.cmp(&b.action),
        (Some(x), Some(y)) => y.total_cmp(&x),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.action.cmp(&b.action),
    });
    Ok(ForcedRedemptionTailReport {
        integer_share_entitlement: shares as u64,
        residual_cash_entitlement: residual,
        residual_cash_payment_date: config.redemption_payment_session,
        best_feasible_action: actions.iter().find(|a| a.feasible).map(|a| a.action),
        actions,
        notice,
    })
}
