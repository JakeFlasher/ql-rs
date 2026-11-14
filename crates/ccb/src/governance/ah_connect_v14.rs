//! A/H dual-listed and Stock Connect governance state machine (Wave 14).
//!
//! The module keeps exchange lines, route calendars, currencies and custody
//! claims distinct.  It deliberately uses the exact-rational V11 game engine;
//! no floating point quantity participates in an admission or allocation rule.
use super::*;
use crate::contract::Venue;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AhConnectRoleV14 {
    IssuerBoard,
    MainlandBlockHolder,
    CrossBorderArbHolder,
    Lender,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AhConnectLineV14 {
    MainlandA,
    HongKongH,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AhConnectRouteV14 {
    MainlandLocal,
    HongKongLocal,
    Northbound,
    Southbound,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AhConnectCurrencyV14 {
    CnyFen,
    HkdCent,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AhConnectClockV14 {
    MainlandTrading,
    HongKongTrading,
    NorthboundTrading,
    SouthboundTrading,
    MainlandRegistry,
    HksccRegistry,
    CnySettlement,
    HkdSettlement,
    NorthboundInstruction,
    SouthboundInstruction,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AhConnectCalendarRegimeV14 {
    LegacyBefore20230424,
    EnhancedFrom20230424,
}
#[derive(Clone, Debug)]
pub struct AhConnectSessionV14 {
    pub at: InstitutionalInstant,
    pub open: BTreeSet<AhConnectClockV14>,
    pub published_source_id: String,
}
#[derive(Clone, Debug)]
pub struct AhConnectCashV14 {
    pub minor_units: u128,
    pub residual_minor_units: ExactValueV11,
}
#[derive(Clone, Debug)]
pub struct AhConnectLotV14 {
    pub lot_id: String,
    pub line: AhConnectLineV14,
    pub route: AhConnectRouteV14,
    pub registered_holder: ActorIdV11,
    pub beneficial_owner: ActorIdV11,
    pub shares: u64,
    pub registered_at: InstitutionalInstant,
    pub sale_from: InstitutionalInstant,
    pub return_from: InstitutionalInstant,
    pub encumbrance_id: Option<String>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AhConnectRevisionRuleV14 {
    PublicDownward,
    TargetedMnaUpward,
    HContractApproval,
}
#[derive(Clone, Debug)]
pub struct AhConnectSeriesV14 {
    pub series_id: String,
    pub issuer_cash_actor: ActorIdV11,
    pub issue_end: Date,
    pub maturity: Date,
    pub revision_rule: AhConnectRevisionRuleV14,
    pub line: AhConnectLineV14,
    pub principal_currency: AhConnectCurrencyV14,
    pub principal_per_unit: ExactRatio,
    pub initial_strike_per_share: ExactRatio,
    pub conversion_from: InstitutionalInstant,
    pub conversion_through: InstitutionalInstant,
    pub notice_clock: AhConnectClockV14,
    pub registration_clock: AhConnectClockV14,
    pub registration_lag: u32,
    pub eligible_native_holders: BTreeSet<ActorIdV11>,
    pub opening_units: BTreeMap<ActorIdV11, u64>,
    pub permitted_delivery_routes: BTreeSet<AhConnectRouteV14>,
    pub prospectus_source_id: String,
}
#[derive(Clone, Debug)]
pub struct AhConnectDeliveryV14 {
    pub delivery_id: String,
    pub series_id: String,
    pub holder: ActorIdV11,
    pub route: AhConnectRouteV14,
    pub elected_at: InstitutionalInstant,
    pub register_at: InstitutionalInstant,
    pub sale_from: InstitutionalInstant,
    pub return_from: InstitutionalInstant,
    pub bond_units: u64,
    pub shares: u64,
    pub frozen_principal: ExactRatio,
    pub frozen_strike: ExactRatio,
    pub residual_cash: ExactRatio,
    pub registered: bool,
    pub residual_paid: bool,
}
#[derive(Clone, Debug)]
pub struct AhConnectDividendV14 {
    pub event_id: String,
    pub line: AhConnectLineV14,
    pub record_at: InstitutionalInstant,
    pub ex_at: InstitutionalInstant,
    pub issuer_pay_at: InstitutionalInstant,
    pub nominee_credit_at: InstitutionalInstant,
    pub investor_available_at: InstitutionalInstant,
    pub currency: AhConnectCurrencyV14,
    pub gross_per_share: ExactRatio,
    pub withholding_by_owner: BTreeMap<ActorIdV11, ExactRatio>,
    pub issuer_payer: ActorIdV11,
    pub tax_recipient: ActorIdV11,
    pub fx_fixing_id: Option<String>,
    pub source_id: String,
}
#[derive(Clone, Debug)]
pub struct AhConnectFruitClaimV14 {
    pub claim_id: String,
    pub event_id: String,
    pub owner: ActorIdV11,
    pub record_shares: u64,
    pub gross: ExactRatio,
    pub withholding: ExactRatio,
    pub net: ExactRatio,
    pub issuer_paid: bool,
    pub investor_paid: bool,
}
#[derive(Clone, Debug)]
pub struct AhConnectRightsV14 {
    pub event_id: String,
    pub line: AhConnectLineV14,
    pub record_at: InstitutionalInstant,
    pub ex_at: InstitutionalInstant,
    pub rights_per_old_share: ExactRatio,
    pub subscription_currency: AhConnectCurrencyV14,
    pub subscription_per_new_share: ExactRatio,
    pub instruction_deadline: InstitutionalInstant,
    pub delivery_at: InstitutionalInstant,
    pub sale_from: InstitutionalInstant,
    pub issuer_payer: ActorIdV11,
    pub source_id: String,
}
#[derive(Clone, Debug)]
pub struct AhConnectAntidilutionV14 {
    pub event_id: String,
    pub series_id: String,
    pub effective_at: InstitutionalInstant,
    pub cash_per_old_share: ExactRatio,
    pub bonus_per_old_share: ExactRatio,
    pub subscription_per_new_share: ExactRatio,
    pub new_shares_per_old_share: ExactRatio,
    pub tick: ExactRatio,
    pub minimum_strike: ExactRatio,
    pub source_id: String,
}
#[derive(Clone, Debug)]
pub struct AhConnectFxV14 {
    pub fixing_id: String,
    pub published_at: InstitutionalInstant,
    pub reference_at: InstitutionalInstant,
    pub execution_at: InstitutionalInstant,
    pub value_at: InstitutionalInstant,
    pub reference_cny_fen_per_hkd_cent: ExactRatio,
    pub buy_hkd_cny_fen_per_hkd_cent: ExactRatio,
    pub sell_hkd_cny_fen_per_hkd_cent: ExactRatio,
    pub bank: ActorIdV11,
    pub source_id: String,
}
#[derive(Clone, Debug)]
pub struct AhConnectQuoteV14 {
    pub quote_id: String,
    pub route: AhConnectRouteV14,
    pub line: AhConnectLineV14,
    pub counterparty: ActorIdV11,
    pub ask: bool,
    pub currency: AhConnectCurrencyV14,
    pub price_minor_per_share: ExactRatio,
    pub capacity_shares: u64,
    pub from: InstitutionalInstant,
    pub through: InstitutionalInstant,
    pub stock_value_at: InstitutionalInstant,
    pub cash_value_at: InstitutionalInstant,
    pub fx_fixing_id: Option<String>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AhConnectLoanPurposeV14 {
    CoveredShort,
    PreTradeCheck,
    NativeMarket,
}
#[derive(Clone, Debug)]
pub struct AhConnectLoanV14 {
    pub loan_id: String,
    pub lender: ActorIdV11,
    pub borrower: ActorIdV11,
    pub line: AhConnectLineV14,
    pub route: AhConnectRouteV14,
    pub purpose: AhConnectLoanPurposeV14,
    pub shares: u64,
    pub returned_shares: u64,
    pub start_at: InstitutionalInstant,
    pub recall_notice_at: InstitutionalInstant,
    pub recall_due_at: InstitutionalInstant,
    pub contractual_due_at: InstitutionalInstant,
    pub earliest_return_at: InstitutionalInstant,
    pub extension_due_at: Option<InstitutionalInstant>,
    pub extension_fee_fen: u128,
    pub restricted_proceeds_fen: u128,
    pub margin_fen: u128,
    pub buyin_charge_fen: u128,
    pub manufactured_dividend_per_event: BTreeMap<String, ExactRatio>,
    pub recalled: bool,
    pub extension_requested: bool,
    pub extension_accepted: bool,
    pub eligibility_source_id: String,
}
#[derive(Clone, Debug)]
pub struct AhConnectWindowV14 {
    pub rule_id: String,
    pub series_id: String,
    pub close_clock: AhConnectClockV14,
    pub m: usize,
    pub n: usize,
    pub threshold_multiple: ExactRatio,
    pub above_or_equal: bool,
}
#[derive(Clone, Debug)]
pub struct AhConnectObservationV14 {
    pub at: InstitutionalInstant,
    pub close: ExactRatio,
    pub strike: ExactRatio,
    pub qualifies: bool,
}
#[derive(Clone, Debug)]
pub struct AhConnectMeetingV14 {
    pub meeting_id: String,
    pub series_id: String,
    pub record_at: InstitutionalInstant,
    pub recusal_at: InstitutionalInstant,
    pub instruction_deadline: InstitutionalInstant,
    pub decision_at: InstitutionalInstant,
    pub proposed_strike: ExactRatio,
    pub effective_at: InstitutionalInstant,
    pub dated_market_floor: ExactRatio,
    pub exchange_approval_id: Option<String>,
    pub threshold: ExactRatio,
    pub threshold_inclusive: bool,
    pub source_id: String,
}
#[derive(Clone, Debug)]
pub struct AhConnectCallV14 {
    pub call_id: String,
    pub series_id: String,
    pub trigger_rule_id: String,
    pub announce_at: InstitutionalInstant,
    pub last_convert_at: InstitutionalInstant,
    pub record_at: InstitutionalInstant,
    pub funding_at: InstitutionalInstant,
    pub payment_at: InstitutionalInstant,
    pub redemption_per_unit: ExactRatio,
    pub source_id: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AhConnectActionV14 {
    Wait,
    AnnounceCall {
        call_id: String,
    },
    WaiveCall {
        call_id: String,
    },
    ProposeReset {
        meeting_id: String,
    },
    VoteReset {
        meeting_id: String,
        attends: bool,
        yes: bool,
    },
    Convert {
        series_id: String,
        units: u64,
        route: AhConnectRouteV14,
        delivery_id: String,
    },
    Trade {
        quote_id: String,
        shares: u64,
    },
    ExerciseRights {
        event_id: String,
        shares: u64,
    },
    RequestLoan {
        loan_id: String,
    },
    AcceptLoan {
        loan_id: String,
        accept: bool,
    },
    RecallLoan {
        loan_id: String,
    },
    RequestExtension {
        loan_id: String,
    },
    AcceptExtension {
        loan_id: String,
        accept: bool,
    },
    ReturnLoan {
        loan_id: String,
        shares: u64,
    },
    BuyToReturn {
        loan_id: String,
        quote_id: String,
        shares: u64,
    },
    ConvertFx {
        fixing_id: String,
        buy_hkd: bool,
        hkd_minor: u128,
    },
}
#[derive(Clone, Debug)]
pub struct AhConnectStageV14 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, AhConnectActionV14)>,
}
#[derive(Clone, Debug)]
pub struct AhConnectNodeV14 {
    pub session: AhConnectSessionV14,
    pub event_ids: Vec<String>,
    pub observed_closes: BTreeMap<String, ExactRatio>,
    pub quotes: Vec<AhConnectQuoteV14>,
    pub stages: Vec<AhConnectStageV14>,
    pub successors: Vec<ExactEdgeV11>,
    pub terminal_marks_cny_fen: BTreeMap<AhConnectLineV14, ExactRatio>,
    pub terminal_hkd_cent_in_cny_fen: ExactRatio,
}
#[derive(Clone, Debug)]
pub struct AhConnectStateV14 {
    pub last_at: Option<InstitutionalInstant>,
    pub cash: BTreeMap<(ActorIdV11, AhConnectCurrencyV14), AhConnectCashV14>,
    pub stock: Vec<AhConnectLotV14>,
    pub units: BTreeMap<(String, ActorIdV11), u64>,
    pub retired_units: BTreeMap<String, u64>,
    pub strikes: BTreeMap<String, ExactRatio>,
    pub deliveries: Vec<AhConnectDeliveryV14>,
    pub fruits: Vec<AhConnectFruitClaimV14>,
    pub loans: Vec<AhConnectLoanV14>,
    pub pending_cash: BTreeMap<
        String,
        (
            ActorIdV11,
            ActorIdV11,
            AhConnectCurrencyV14,
            ExactRatio,
            InstitutionalInstant,
        ),
    >,
    pub pending_stock: BTreeMap<String, (AhConnectLotV14, InstitutionalInstant)>,
    pub rights: BTreeMap<(String, ActorIdV11), ExactRatio>,
    pub windows: BTreeMap<String, Vec<AhConnectObservationV14>>,
    pub record_votes: BTreeMap<(String, ActorIdV11), u64>,
    pub recused: BTreeSet<(String, ActorIdV11)>,
    pub ballots: BTreeMap<(String, ActorIdV11), (bool, bool)>,
    pub proposals: BTreeSet<String>,
    pub announced_calls: BTreeSet<String>,
    pub waived_calls: BTreeSet<String>,
    pub used_quote_shares: BTreeMap<String, u64>,
    pub processed: BTreeSet<String>,
}
#[derive(Clone, Debug)]
pub struct AhConnectConfigV14 {
    pub calendar_regime: AhConnectCalendarRegimeV14,
    pub mainland_venue: Venue,
    pub sessions: Vec<AhConnectSessionV14>,
    pub roles: BTreeMap<AhConnectRoleV14, ActorIdV11>,
    pub allowed_routes: BTreeMap<ActorIdV11, BTreeSet<AhConnectRouteV14>>,
    pub series: Vec<AhConnectSeriesV14>,
    pub dividends: Vec<AhConnectDividendV14>,
    pub rights: Vec<AhConnectRightsV14>,
    pub antidilution: Vec<AhConnectAntidilutionV14>,
    pub fx: Vec<AhConnectFxV14>,
    pub windows: Vec<AhConnectWindowV14>,
    pub meetings: Vec<AhConnectMeetingV14>,
    pub calls: Vec<AhConnectCallV14>,
    pub loan_offers: Vec<AhConnectLoanV14>,
    pub opening: AhConnectStateV14,
    pub limits: ExactVerifyConfigV11,
    pub max_actions_per_stage: usize,
}
#[derive(Clone, Debug)]
pub struct AhConnectTransitionV14 {
    pub state: AhConnectStateV14,
    pub currency_residual: BTreeMap<AhConnectCurrencyV14, ExactValueV11>,
    pub share_residual: BTreeMap<AhConnectLineV14, i128>,
    pub bond_residual: BTreeMap<String, i128>,
    pub claim_residual: ExactValueV11,
}

fn ah_connect_input_error_v14(message: &str) -> CbPricingError {
    CbPricingError::InvalidInput(message.into())
}
fn action_error(message: &str) -> CbPricingError {
    inst_action(message)
}

pub fn ah_connect_settlement_instant_v14(
    sessions: &[AhConnectSessionV14],
    anchor: &InstitutionalInstant,
    clock: AhConnectClockV14,
    lag: u32,
) -> Result<InstitutionalInstant, CbPricingError> {
    if sessions.windows(2).any(|w| w[0].at >= w[1].at) {
        return Err(ah_connect_input_error_v14("unordered session table"));
    }
    if lag == 0 {
        return sessions
            .iter()
            .find(|row| row.at >= *anchor && row.open.contains(&clock))
            .map(|row| row.at.clone())
            .ok_or_else(|| CbPricingError::UnsupportedClause("uncovered settlement tail".into()));
    }
    let mut seen = 0u32;
    let mut last_date = None;
    for row in sessions {
        if row.at < *anchor
            || !row.open.contains(&clock)
            || row.at.date <= anchor.date
            || last_date == Some(row.at.date)
        {
            continue;
        }
        last_date = Some(row.at.date);
        seen = seen
            .checked_add(1)
            .ok_or_else(|| ah_connect_input_error_v14("settlement count overflow"))?;
        if seen == lag {
            return Ok(row.at.clone());
        }
    }
    Err(CbPricingError::UnsupportedClause(
        "uncovered settlement tail".into(),
    ))
}

pub fn ah_connect_split_cash_v14(value: &ExactRatio) -> Result<(u128, ExactRatio), CbPricingError> {
    let value = value.checked()?;
    let whole = value.floor()?;
    let residual = value.minus(&ExactRatio::integer(whole))?;
    Ok((whole, residual))
}

pub fn ah_connect_antidilution_price_v14(
    old: &ExactRatio,
    terms: &AhConnectAntidilutionV14,
) -> Result<ExactRatio, CbPricingError> {
    let old = old.checked()?;
    let tick = terms.tick.checked()?;
    if old.numerator == 0 || tick.numerator == 0 {
        return Err(ah_connect_input_error_v14("nonpositive strike or tick"));
    }
    let top = old
        .plus(
            &terms
                .new_shares_per_old_share
                .times(&terms.subscription_per_new_share)?,
        )?
        .minus(&terms.cash_per_old_share)?;
    let bottom = ExactRatio::integer(1)
        .plus(&terms.bonus_per_old_share)?
        .plus(&terms.new_shares_per_old_share)?;
    if bottom.numerator == 0 {
        return Err(ah_connect_input_error_v14(
            "invalid antidilution denominator",
        ));
    }
    let raw = top.times(&ExactRatio::new(bottom.denominator, bottom.numerator)?)?;
    let units = raw.times(&ExactRatio::new(tick.denominator, tick.numerator)?)?;
    let floor = terms
        .minimum_strike
        .times(&ExactRatio::new(tick.denominator, tick.numerator)?)?;
    let rem = units.numerator % units.denominator;
    let nearest = units
        .floor()?
        .checked_add(u128::from(rem.saturating_mul(2) >= units.denominator))
        .ok_or_else(|| ah_connect_input_error_v14("tick rounding overflow"))?;
    let legal_floor = floor
        .floor()?
        .checked_add(u128::from(floor.numerator % floor.denominator != 0))
        .ok_or_else(|| ah_connect_input_error_v14("tick floor overflow"))?;
    let rounded = tick.times(&ExactRatio::integer(nearest.max(legal_floor)))?;
    if rounded.numerator == 0 {
        return Err(ah_connect_input_error_v14("nonpositive adjusted strike"));
    }
    Ok(rounded)
}

fn validate_config(c: &AhConnectConfigV14) -> Result<(), CbPricingError> {
    if c.sessions.is_empty() || c.max_actions_per_stage == 0 {
        return Err(ah_connect_input_error_v14(
            "empty A/H session/menu geometry",
        ));
    }
    if c.sessions.windows(2).any(|w| w[0].at >= w[1].at) {
        return Err(ah_connect_input_error_v14(
            "sessions must be strictly ordered",
        ));
    }
    if c.sessions.iter().any(|s| s.published_source_id.is_empty()) {
        return Err(ah_connect_input_error_v14("session source is empty"));
    }
    inst_unique(c.series.iter().map(|x| x.series_id.as_str()))?;
    inst_unique(c.dividends.iter().map(|x| x.event_id.as_str()))?;
    inst_unique(c.rights.iter().map(|x| x.event_id.as_str()))?;
    inst_unique(c.fx.iter().map(|x| x.fixing_id.as_str()))?;
    inst_unique(c.antidilution.iter().map(|x| x.event_id.as_str()))?;
    inst_unique(c.windows.iter().map(|x| x.rule_id.as_str()))?;
    inst_unique(c.meetings.iter().map(|x| x.meeting_id.as_str()))?;
    inst_unique(c.calls.iter().map(|x| x.call_id.as_str()))?;
    inst_unique(c.loan_offers.iter().map(|x| x.loan_id.as_str()))?;
    for actor in c.roles.values() {
        if actor.0.is_empty() {
            return Err(ah_connect_input_error_v14("empty role actor"));
        }
    }
    for s in &c.series {
        if s.prospectus_source_id.is_empty()
            || s.principal_per_unit.checked()?.numerator == 0
            || s.initial_strike_per_share.checked()?.numerator == 0
            || s.maturity < s.issue_end.add_months(6, false)
            || s.conversion_from > s.conversion_through
            || s.opening_units
                .keys()
                .any(|a| !s.eligible_native_holders.contains(a))
        {
            return Err(ah_connect_input_error_v14(
                "invalid A/H series statutory window or holder",
            ));
        }
        if s.permitted_delivery_routes.is_empty() {
            return Err(ah_connect_input_error_v14(
                "series has no lawful delivery route",
            ));
        }
    }
    for w in &c.windows {
        if w.m == 0 || w.m > w.n || w.threshold_multiple.numerator == 0 {
            return Err(ah_connect_input_error_v14("invalid close window"));
        }
        if !c.series.iter().any(|s| s.series_id == w.series_id) {
            return Err(ah_connect_input_error_v14(
                "window references unknown series",
            ));
        }
    }
    for event in &c.antidilution {
        if event.source_id.is_empty()
            || !c
                .series
                .iter()
                .any(|series| series.series_id == event.series_id)
        {
            return Err(ah_connect_input_error_v14(
                "antidilution references unknown series/source",
            ));
        }
    }
    for dividend in &c.dividends {
        if dividend.source_id.is_empty() {
            return Err(ah_connect_input_error_v14("dividend source is empty"));
        }
    }
    for offer in &c.loan_offers {
        if offer.shares == 0
            || offer.returned_shares != 0
            || offer.eligibility_source_id.is_empty()
            || offer.start_at > offer.earliest_return_at
            || offer.recall_notice_at > offer.recall_due_at
            || offer.start_at > offer.contractual_due_at
            || !c
                .allowed_routes
                .get(&offer.lender)
                .is_some_and(|routes| routes.contains(&offer.route))
            || !c
                .allowed_routes
                .get(&offer.borrower)
                .is_some_and(|routes| routes.contains(&offer.route))
        {
            return Err(ah_connect_input_error_v14("invalid loan offer"));
        }
    }
    for rights in &c.rights {
        if rights.source_id.is_empty()
            || rights.rights_per_old_share.checked()?.numerator == 0
            || rights.subscription_per_new_share.checked()?.numerator == 0
            || rights.record_at > rights.instruction_deadline
            || rights.instruction_deadline > rights.delivery_at
            || rights.delivery_at > rights.sale_from
        {
            return Err(ah_connect_input_error_v14(
                "invalid rights issue chronology/ratio",
            ));
        }
    }
    for m in &c.meetings {
        if m.proposed_strike.checked()?.numerator == 0
            || m.dated_market_floor.checked()?.numerator == 0
            || m.threshold.checked()?.numerator == 0
            || m.threshold
                .checked()?
                .checked_cmp(&ExactRatio::integer(1))?
                .is_gt()
            || m.record_at > m.instruction_deadline
            || m.instruction_deadline > m.decision_at
            || m.decision_at > m.effective_at
            || !c.series.iter().any(|s| s.series_id == m.series_id)
        {
            return Err(ah_connect_input_error_v14(
                "invalid reset meeting chronology/floor",
            ));
        }
    }
    for fx in &c.fx {
        if fx.source_id.is_empty()
            || fx.bank.0.is_empty()
            || fx.execution_at > fx.value_at
            || !session_has_clock(c, &fx.value_at, AhConnectClockV14::CnySettlement)
            || !session_has_clock(c, &fx.value_at, AhConnectClockV14::HkdSettlement)
            || fx.reference_cny_fen_per_hkd_cent.numerator == 0
            || fx.buy_hkd_cny_fen_per_hkd_cent.numerator == 0
            || fx.sell_hkd_cny_fen_per_hkd_cent.numerator == 0
        {
            return Err(ah_connect_input_error_v14("nonpositive FX fixing"));
        }
    }
    Ok(())
}

pub fn initialize_ah_connect_governance_v14(
    c: &AhConnectConfigV14,
) -> Result<AhConnectStateV14, CbPricingError> {
    validate_config(c)?;
    let mut s = c.opening.clone();
    if !s.pending_cash.is_empty() || !s.pending_stock.is_empty() {
        return Err(ah_connect_input_error_v14(
            "opening A/H state contains unvalidated future settlement",
        ));
    }
    for lot in &s.stock {
        if lot.shares == 0
            || lot.sale_from < lot.registered_at
            || lot.return_from < lot.sale_from
            || !c
                .allowed_routes
                .get(&lot.beneficial_owner)
                .is_some_and(|routes| routes.contains(&lot.route))
        {
            return Err(ah_connect_input_error_v14("invalid opening A/H title lot"));
        }
    }
    s.strikes = c
        .series
        .iter()
        .map(|x| Ok((x.series_id.clone(), x.initial_strike_per_share.checked()?)))
        .collect::<Result<BTreeMap<_, _>, CbPricingError>>()?;
    for series in &c.series {
        for (actor, units) in &series.opening_units {
            let key = (series.series_id.clone(), actor.clone());
            let current = s.units.get(&key).copied();
            if current.is_some_and(|q| q != *units) {
                return Err(ah_connect_input_error_v14(
                    "opening bond supply does not match series",
                ));
            }
            if current.is_none() {
                s.units.insert(key, *units);
            }
        }
    }
    for cash in s.cash.values() {
        cash.residual_minor_units
            .checked_cmp(&ExactValueV11::from_fen(0)?)?;
    }
    Ok(s)
}

fn has_clock(n: &AhConnectNodeV14, clock: AhConnectClockV14) -> bool {
    n.session.open.contains(&clock)
}
fn session_has_clock(
    c: &AhConnectConfigV14,
    at: &InstitutionalInstant,
    clock: AhConnectClockV14,
) -> bool {
    c.sessions
        .iter()
        .find(|row| row.at == *at)
        .is_some_and(|row| row.open.contains(&clock))
}
fn route_clocks(route: AhConnectRouteV14) -> (AhConnectClockV14, AhConnectClockV14) {
    match route {
        AhConnectRouteV14::MainlandLocal => (
            AhConnectClockV14::MainlandTrading,
            AhConnectClockV14::CnySettlement,
        ),
        AhConnectRouteV14::HongKongLocal => (
            AhConnectClockV14::HongKongTrading,
            AhConnectClockV14::HkdSettlement,
        ),
        AhConnectRouteV14::Northbound => (
            AhConnectClockV14::NorthboundTrading,
            AhConnectClockV14::CnySettlement,
        ),
        AhConnectRouteV14::Southbound => (
            AhConnectClockV14::SouthboundTrading,
            AhConnectClockV14::HkdSettlement,
        ),
    }
}
fn route_open(c: &AhConnectConfigV14, n: &AhConnectNodeV14, q: &AhConnectQuoteV14) -> bool {
    let (trade_clock, money_clock) = route_clocks(q.route);
    if !has_clock(n, trade_clock) {
        return false;
    }
    match c.calendar_regime {
        AhConnectCalendarRegimeV14::LegacyBefore20230424 => {
            // The legacy Stock Connect regime required the money leg to be
            // open together with the trading leg.  Also bind the quoted
            // settlement window to a released money session.
            has_clock(n, money_clock) && session_has_clock(c, &q.cash_value_at, money_clock)
        }
        AhConnectCalendarRegimeV14::EnhancedFrom20230424 => {
            // Since 24 April 2023 the trading leg may execute first; only
            // the later cash-value session must be a released money session.
            let cross_border = matches!(
                q.route,
                AhConnectRouteV14::Northbound | AhConnectRouteV14::Southbound
            );
            (!cross_border || q.cash_value_at > n.session.at)
                && session_has_clock(c, &q.cash_value_at, money_clock)
        }
    }
}
fn series<'a>(
    c: &'a AhConnectConfigV14,
    id: &str,
) -> Result<&'a AhConnectSeriesV14, CbPricingError> {
    c.series
        .iter()
        .find(|x| x.series_id == id)
        .ok_or_else(|| ah_connect_input_error_v14("unknown A/H series"))
}
fn cash_key(
    actor: &ActorIdV11,
    currency: AhConnectCurrencyV14,
) -> (ActorIdV11, AhConnectCurrencyV14) {
    (actor.clone(), currency)
}
fn cash_available(
    s: &AhConnectStateV14,
    actor: &ActorIdV11,
    currency: AhConnectCurrencyV14,
) -> u128 {
    s.cash
        .get(&cash_key(actor, currency))
        .map_or(0, |x| x.minor_units)
}
fn debit_cash(
    s: &mut AhConnectStateV14,
    actor: &ActorIdV11,
    currency: AhConnectCurrencyV14,
    amount: u128,
) -> Result<(), CbPricingError> {
    let c = s
        .cash
        .get_mut(&cash_key(actor, currency))
        .ok_or_else(|| action_error("unknown cash account"))?;
    c.minor_units = c
        .minor_units
        .checked_sub(amount)
        .ok_or_else(|| action_error("unfunded cash"))?;
    Ok(())
}
fn credit_cash(
    s: &mut AhConnectStateV14,
    actor: &ActorIdV11,
    currency: AhConnectCurrencyV14,
    amount: u128,
) -> Result<(), CbPricingError> {
    let c = s
        .cash
        .get_mut(&cash_key(actor, currency))
        .ok_or_else(|| action_error("unknown cash account"))?;
    c.minor_units = c
        .minor_units
        .checked_add(amount)
        .ok_or_else(|| ah_connect_input_error_v14("cash overflow"))?;
    Ok(())
}
fn settle_due(
    c: &AhConnectConfigV14,
    s: &mut AhConnectStateV14,
    n: &AhConnectNodeV14,
) -> Result<(), CbPricingError> {
    let stock_ids = s
        .pending_stock
        .iter()
        .filter(|(_, (_, at))| *at <= n.session.at)
        .map(|(id, _)| id.clone())
        .collect::<Vec<_>>();
    for id in stock_ids {
        let (lot, _) = s
            .pending_stock
            .remove(&id)
            .ok_or_else(|| ah_connect_input_error_v14("pending stock disappeared"))?;
        if let Some(delivery) = s.deliveries.iter_mut().find(|x| x.delivery_id == id) {
            delivery.registered = true;
        }
        s.stock.push(lot);
    }
    let cash_ids = s
        .pending_cash
        .iter()
        .filter(|(_, (_, _, _, _, at))| *at <= n.session.at)
        .map(|(id, _)| id.clone())
        .collect::<Vec<_>>();
    for id in cash_ids {
        let (_from, to, currency, amount, _) = s
            .pending_cash
            .remove(&id)
            .ok_or_else(|| ah_connect_input_error_v14("pending cash disappeared"))?;
        let (whole, residual) = ah_connect_split_cash_v14(&amount)?;
        if whole > 0 {
            credit_cash(s, &to, currency, whole)?;
        }
        if residual.numerator > 0 {
            let key = cash_key(&to, currency);
            let x = s
                .cash
                .get_mut(&key)
                .ok_or_else(|| ah_connect_input_error_v14("missing residual account"))?;
            let claim = ExactValueV11::new(
                i128::try_from(residual.numerator).map_err(|_| v11_numeric())?,
                residual.denominator,
            )?;
            x.residual_minor_units = x.residual_minor_units.checked_add(&claim)?;
        }
        if let Some(delivery_id) = id.strip_prefix("residual:")
            && let Some(delivery) = s
                .deliveries
                .iter_mut()
                .find(|x| x.delivery_id == delivery_id)
        {
            delivery.residual_paid = true;
        }
    }
    let _ = c;
    Ok(())
}
fn enqueue_exact_cash_v14(
    s: &mut AhConnectStateV14,
    id: String,
    from: &ActorIdV11,
    to: &ActorIdV11,
    currency: AhConnectCurrencyV14,
    amount: &ExactRatio,
    value_at: InstitutionalInstant,
) -> Result<(), CbPricingError> {
    let (whole, residual) = ah_connect_split_cash_v14(amount)?;
    let destination = cash_key(to, currency);
    if !s.cash.contains_key(&destination) {
        return Err(action_error("missing cash destination account"));
    }
    if whole == 0 && residual.numerator == 0 {
        return Ok(());
    }
    if s.pending_cash.contains_key(&id) {
        return Err(action_error("duplicate pending cash"));
    }
    if whole > 0 {
        debit_cash(s, from, currency, whole)?;
    }
    if residual.numerator > 0 {
        let claim = ExactValueV11::new(
            i128::try_from(residual.numerator).map_err(|_| v11_numeric())?,
            residual.denominator,
        )?;
        let source = s
            .cash
            .get_mut(&cash_key(from, currency))
            .ok_or_else(|| action_error("missing cash source account"))?;
        source.residual_minor_units = source.residual_minor_units.checked_sub(&claim)?;
    }
    s.pending_cash.insert(
        id,
        (from.clone(), to.clone(), currency, amount.clone(), value_at),
    );
    Ok(())
}
fn move_exact_cash(
    s: &mut AhConnectStateV14,
    from: &ActorIdV11,
    to: &ActorIdV11,
    currency: AhConnectCurrencyV14,
    amount: &ExactRatio,
) -> Result<(), CbPricingError> {
    let (whole, residual) = ah_connect_split_cash_v14(amount)?;
    if whole > 0 {
        debit_cash(s, from, currency, whole)?;
        credit_cash(s, to, currency, whole)?;
    }
    if residual.numerator > 0 {
        let claim = ExactValueV11::new(
            i128::try_from(residual.numerator).map_err(|_| v11_numeric())?,
            residual.denominator,
        )?;
        let from_account = s
            .cash
            .get_mut(&cash_key(from, currency))
            .ok_or_else(|| action_error("missing cash source account"))?;
        from_account.residual_minor_units =
            from_account.residual_minor_units.checked_sub(&claim)?;
        let to_account = s
            .cash
            .get_mut(&cash_key(to, currency))
            .ok_or_else(|| action_error("missing cash destination account"))?;
        to_account.residual_minor_units = to_account.residual_minor_units.checked_add(&claim)?;
    }
    Ok(())
}
fn release_completed_loan_escrow(
    s: &mut AhConnectStateV14,
    index: usize,
) -> Result<(), CbPricingError> {
    let (borrower, amount) = {
        let loan = s
            .loans
            .get(index)
            .ok_or_else(|| ah_connect_input_error_v14("loan disappeared"))?;
        (
            loan.borrower.clone(),
            loan.restricted_proceeds_fen
                .checked_add(loan.margin_fen)
                .ok_or_else(|| ah_connect_input_error_v14("loan escrow overflow"))?,
        )
    };
    if amount > 0 {
        credit_cash(s, &borrower, AhConnectCurrencyV14::CnyFen, amount)?;
    }
    let loan = s
        .loans
        .get_mut(index)
        .ok_or_else(|| ah_connect_input_error_v14("loan disappeared"))?;
    loan.restricted_proceeds_fen = 0;
    loan.margin_fen = 0;
    Ok(())
}
fn process_antidilution(
    c: &AhConnectConfigV14,
    s: &mut AhConnectStateV14,
    n: &AhConnectNodeV14,
) -> Result<(), CbPricingError> {
    for terms in &c.antidilution {
        if terms.effective_at != n.session.at
            || !s
                .processed
                .insert(format!("antidilution:{}", terms.event_id))
        {
            continue;
        }
        let current = s
            .strikes
            .get(&terms.series_id)
            .cloned()
            .ok_or_else(|| ah_connect_input_error_v14("antidilution series strike missing"))?;
        let adjusted = ah_connect_antidilution_price_v14(&current, terms)?;
        s.strikes.insert(terms.series_id.clone(), adjusted);
    }
    Ok(())
}
fn process_calls(
    c: &AhConnectConfigV14,
    s: &mut AhConnectStateV14,
    n: &AhConnectNodeV14,
) -> Result<(), CbPricingError> {
    for call in &c.calls {
        if call.payment_at != n.session.at
            || !s.announced_calls.contains(&call.call_id)
            || s.waived_calls.contains(&call.call_id)
            || !s.processed.insert(format!("call:{}", call.call_id))
        {
            continue;
        }
        let x = series(c, &call.series_id)?;
        let keys = s
            .units
            .iter()
            .filter(|((id, _), units)| id == &call.series_id && **units > 0)
            .map(|(key, units)| (key.clone(), *units))
            .collect::<Vec<_>>();
        for ((series_id, holder), units) in keys {
            let amount = call
                .redemption_per_unit
                .times(&ExactRatio::integer(units.into()))?;
            move_exact_cash(
                s,
                &x.issuer_cash_actor,
                &holder,
                x.principal_currency,
                &amount,
            )?;
            if let Some(active) = s.units.get_mut(&(series_id, holder)) {
                *active = 0;
            }
            *s.retired_units.entry(call.series_id.clone()).or_default() += units;
        }
    }
    Ok(())
}
fn apply_events(
    c: &AhConnectConfigV14,
    s: &mut AhConnectStateV14,
    n: &AhConnectNodeV14,
) -> Result<(), CbPricingError> {
    if n.session.at < s.last_at.clone().unwrap_or_else(|| n.session.at.clone()) {
        return Err(ah_connect_input_error_v14("retroactive A/H node"));
    }
    process_antidilution(c, s, n)?;
    for w in &c.windows {
        if has_clock(n, w.close_clock)
            && let Some(close) = n.observed_closes.get(&w.rule_id)
        {
            let strike = s
                .strikes
                .get(&w.series_id)
                .cloned()
                .ok_or_else(|| ah_connect_input_error_v14("window strike missing"))?;
            let qualifies = if w.above_or_equal {
                close
                    .checked_cmp(&strike.times(&w.threshold_multiple)?)?
                    .is_ge()
            } else {
                close
                    .checked_cmp(&strike.times(&w.threshold_multiple)?)?
                    .is_le()
            };
            let row = s.windows.entry(w.rule_id.clone()).or_default();
            row.push(AhConnectObservationV14 {
                at: n.session.at.clone(),
                close: close.clone(),
                strike,
                qualifies,
            });
            while row.len() > w.n {
                row.remove(0);
            }
        }
    }
    for d in &c.dividends {
        let key = format!("record:{}", d.event_id);
        if n.session.at == d.record_at && s.processed.insert(key) {
            for lot in &s.stock {
                if lot.line != d.line || lot.shares == 0 {
                    continue;
                }
                let gross = d
                    .gross_per_share
                    .times(&ExactRatio::integer(lot.shares.into()))?;
                let rate = d
                    .withholding_by_owner
                    .get(&lot.beneficial_owner)
                    .cloned()
                    .unwrap_or_else(|| ExactRatio::integer(0));
                let withholding = gross.times(&rate)?;
                let net = gross.minus(&withholding)?;
                s.fruits.push(AhConnectFruitClaimV14 {
                    claim_id: format!("{}:{}", d.event_id, lot.lot_id),
                    event_id: d.event_id.clone(),
                    owner: lot.beneficial_owner.clone(),
                    record_shares: lot.shares,
                    gross,
                    withholding,
                    net,
                    issuer_paid: false,
                    investor_paid: false,
                });
            }
        }
        if n.session.at == d.issuer_pay_at && s.processed.insert(format!("issuer:{}", d.event_id)) {
            let indices = s
                .fruits
                .iter()
                .enumerate()
                .filter(|(_, x)| x.event_id == d.event_id)
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
            for i in indices {
                let fruit = s.fruits[i].clone();
                move_exact_cash(
                    s,
                    &d.issuer_payer,
                    &d.tax_recipient,
                    d.currency,
                    &fruit.withholding,
                )?;
                enqueue_exact_cash_v14(
                    s,
                    format!("dividend:{}:{}", d.event_id, fruit.claim_id),
                    &d.issuer_payer,
                    &fruit.owner,
                    d.currency,
                    &fruit.net,
                    d.investor_available_at.clone(),
                )?;
                s.fruits[i].issuer_paid = true;
            }
            let active_loans = s
                .loans
                .iter()
                .filter(|loan| {
                    loan.line == d.line
                        && loan.shares > loan.returned_shares
                        && loan.start_at <= d.record_at
                })
                .filter_map(|loan| {
                    loan.manufactured_dividend_per_event
                        .get(&d.event_id)
                        .filter(|per_share| {
                            per_share.checked().ok().is_some_and(|x| x.numerator > 0)
                        })
                        .map(|per_share| {
                            (
                                loan.loan_id.clone(),
                                loan.borrower.clone(),
                                loan.lender.clone(),
                                loan.shares - loan.returned_shares,
                                per_share.clone(),
                            )
                        })
                })
                .collect::<Vec<_>>();
            for (loan_id, borrower, lender, shares, per_share) in active_loans {
                let amount = per_share.times(&ExactRatio::integer(shares.into()))?;
                enqueue_exact_cash_v14(
                    s,
                    format!("manufactured-dividend:{loan_id}:{}", d.event_id),
                    &borrower,
                    &lender,
                    d.currency,
                    &amount,
                    d.investor_available_at.clone(),
                )?;
            }
        }
        if n.session.at == d.investor_available_at
            && s.processed.insert(format!("investor:{}", d.event_id))
        {
            let indices = s
                .fruits
                .iter()
                .enumerate()
                .filter(|(_, x)| x.event_id == d.event_id && x.issuer_paid)
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
            for i in indices {
                s.fruits[i].investor_paid = true;
            }
        }
    }
    for rights in &c.rights {
        if n.session.at == rights.record_at
            && s.processed
                .insert(format!("rights_record:{}", rights.event_id))
        {
            let mut owners = BTreeMap::<ActorIdV11, u64>::new();
            for lot in &s.stock {
                if lot.line == rights.line && lot.shares > 0 {
                    let entry = owners.entry(lot.beneficial_owner.clone()).or_default();
                    *entry = entry
                        .checked_add(lot.shares)
                        .ok_or_else(|| ah_connect_input_error_v14("rights share overflow"))?;
                }
            }
            for (owner, old_shares) in owners {
                let entitlement = rights
                    .rights_per_old_share
                    .times(&ExactRatio::integer(old_shares.into()))?;
                let key = (rights.event_id.clone(), owner);
                let next = s
                    .rights
                    .get(&key)
                    .cloned()
                    .unwrap_or_else(|| ExactRatio::integer(0))
                    .plus(&entitlement)?;
                s.rights.insert(key, next);
            }
        }
        if n.session.at > rights.instruction_deadline {
            let expired = s
                .rights
                .keys()
                .filter(|key| key.0 == rights.event_id)
                .cloned()
                .collect::<Vec<_>>();
            for key in expired {
                s.rights.remove(&key);
            }
        }
    }
    process_calls(c, s, n)?;
    settle_due(c, s, n)?;
    Ok(())
}
fn apply_action(
    c: &AhConnectConfigV14,
    s: &mut AhConnectStateV14,
    n: &AhConnectNodeV14,
    actor: &ActorIdV11,
    action: &AhConnectActionV14,
) -> Result<(), CbPricingError> {
    if !c.roles.values().any(|x| x == actor) {
        return Err(action_error("unknown strategic actor"));
    }
    match action {
        AhConnectActionV14::Wait => Ok(()),
        AhConnectActionV14::Convert {
            series_id,
            units,
            route,
            delivery_id,
        } => {
            let x = series(c, series_id)?;
            if *units == 0
                || !x.eligible_native_holders.contains(actor)
                || !x.permitted_delivery_routes.contains(route)
                || !c
                    .allowed_routes
                    .get(actor)
                    .is_some_and(|r| r.contains(route))
                || n.session.at < x.conversion_from
                || n.session.at > x.conversion_through
                || !has_clock(n, x.notice_clock)
            {
                return Err(action_error("conversion window/route closed"));
            }
            let key = (series_id.clone(), actor.clone());
            let available = s.units.get(&key).copied().unwrap_or(0);
            if *units > available {
                return Err(action_error("unreserved bond units unavailable"));
            }
            let principal = x
                .principal_per_unit
                .times(&ExactRatio::integer((*units).into()))?;
            let strike = s
                .strikes
                .get(series_id)
                .cloned()
                .unwrap_or_else(|| x.initial_strike_per_share.clone());
            let shares = principal
                .times(&ExactRatio::new(strike.denominator, strike.numerator)?)?
                .floor()?;
            let residual = principal.minus(&strike.times(&ExactRatio::integer(shares))?)?;
            if s.deliveries.iter().any(|d| d.delivery_id == *delivery_id)
                || s.pending_stock.contains_key(delivery_id)
            {
                return Err(action_error("duplicate delivery"));
            }
            *s.units.get_mut(&key).expect("checked units") -= *units;
            *s.retired_units.entry(series_id.clone()).or_default() += *units;
            let register_at = ah_connect_settlement_instant_v14(
                &c.sessions,
                &n.session.at,
                x.registration_clock,
                x.registration_lag.max(1),
            )?;
            let sale_from = register_at.clone();
            let return_from = register_at.clone();
            let lot = AhConnectLotV14 {
                lot_id: delivery_id.clone(),
                line: x.line,
                route: *route,
                registered_holder: actor.clone(),
                beneficial_owner: actor.clone(),
                shares: u64::try_from(shares).map_err(|_| v11_numeric())?,
                registered_at: register_at.clone(),
                sale_from: sale_from.clone(),
                return_from: return_from.clone(),
                encumbrance_id: None,
            };
            enqueue_exact_cash_v14(
                s,
                format!("residual:{delivery_id}"),
                &x.issuer_cash_actor,
                actor,
                x.principal_currency,
                &residual,
                register_at.clone(),
            )?;
            let residual_paid = residual.numerator == 0;
            s.pending_stock
                .insert(delivery_id.clone(), (lot, register_at.clone()));
            s.deliveries.push(AhConnectDeliveryV14 {
                delivery_id: delivery_id.clone(),
                series_id: series_id.clone(),
                holder: actor.clone(),
                route: *route,
                elected_at: n.session.at.clone(),
                register_at,
                sale_from,
                return_from,
                bond_units: *units,
                shares: u64::try_from(shares).map_err(|_| v11_numeric())?,
                frozen_principal: principal,
                frozen_strike: strike,
                residual_cash: residual,
                registered: false,
                residual_paid,
            });
            Ok(())
        }
        AhConnectActionV14::Trade { quote_id, shares } => {
            let q = n
                .quotes
                .iter()
                .find(|q| &q.quote_id == quote_id)
                .ok_or_else(|| action_error("unknown quote"))?;
            if *shares == 0
                || *shares
                    > q.capacity_shares
                        .saturating_sub(s.used_quote_shares.get(quote_id).copied().unwrap_or(0))
                || n.session.at < q.from
                || n.session.at > q.through
                || !route_open(c, n, q)
                || !c
                    .allowed_routes
                    .get(actor)
                    .is_some_and(|r| r.contains(&q.route))
            {
                return Err(action_error("quote route/capacity closed"));
            }
            let amount = q
                .price_minor_per_share
                .times(&ExactRatio::integer((*shares).into()))?;
            let (whole, _) = ah_connect_split_cash_v14(&amount)?;
            let (payer, payee, source_owner, destination_owner) = if q.ask {
                (
                    actor.clone(),
                    q.counterparty.clone(),
                    q.counterparty.clone(),
                    actor.clone(),
                )
            } else {
                (
                    q.counterparty.clone(),
                    actor.clone(),
                    actor.clone(),
                    q.counterparty.clone(),
                )
            };
            if cash_available(s, &payer, q.currency) < whole {
                return Err(action_error("unfunded trade"));
            }
            let source_index = s
                .stock
                .iter()
                .position(|l| {
                    l.beneficial_owner == source_owner
                        && l.line == q.line
                        && l.route == q.route
                        && l.shares >= *shares
                        && l.sale_from <= n.session.at
                        && l.return_from <= n.session.at
                        && l.encumbrance_id.is_none()
                })
                .ok_or_else(|| action_error("stock line unavailable"))?;
            s.stock[source_index].shares -= *shares;
            let delivery_id = format!(
                "trade:{quote_id}:{}",
                s.used_quote_shares.get(quote_id).copied().unwrap_or(0)
            );
            if s.pending_stock.contains_key(&delivery_id)
                || s.deliveries.iter().any(|d| d.delivery_id == delivery_id)
            {
                return Err(action_error("duplicate trade delivery"));
            }
            enqueue_exact_cash_v14(
                s,
                format!(
                    "cash:{quote_id}:{}",
                    s.used_quote_shares.get(quote_id).copied().unwrap_or(0)
                ),
                &payer,
                &payee,
                q.currency,
                &amount,
                q.cash_value_at.clone(),
            )?;
            let delivery = AhConnectLotV14 {
                lot_id: delivery_id.clone(),
                line: q.line,
                route: q.route,
                registered_holder: destination_owner.clone(),
                beneficial_owner: destination_owner,
                shares: *shares,
                registered_at: q.stock_value_at.clone(),
                sale_from: q.stock_value_at.clone(),
                return_from: q.stock_value_at.clone(),
                encumbrance_id: None,
            };
            s.pending_stock
                .insert(delivery_id, (delivery, q.stock_value_at.clone()));
            *s.used_quote_shares.entry(quote_id.clone()).or_default() += *shares;
            Ok(())
        }
        AhConnectActionV14::ConvertFx {
            fixing_id,
            buy_hkd,
            hkd_minor,
        } => {
            if *hkd_minor == 0 {
                return Err(action_error("FX conversion amount must be positive"));
            }
            let fx =
                c.fx.iter()
                    .find(|x| &x.fixing_id == fixing_id)
                    .ok_or_else(|| action_error("unknown FX fixing"))?;
            if n.session.at < fx.execution_at
                || n.session.at > fx.value_at
                || !has_clock(
                    n,
                    if *buy_hkd {
                        AhConnectClockV14::HkdSettlement
                    } else {
                        AhConnectClockV14::CnySettlement
                    },
                )
            {
                return Err(action_error("FX execution unavailable"));
            }
            let rate = if *buy_hkd {
                &fx.buy_hkd_cny_fen_per_hkd_cent
            } else {
                &fx.sell_hkd_cny_fen_per_hkd_cent
            };
            let cny = rate.times(&ExactRatio::integer(*hkd_minor))?;
            let direction = if *buy_hkd { "buy" } else { "sell" };
            if *buy_hkd {
                enqueue_exact_cash_v14(
                    s,
                    format!("fx:{fixing_id}:{}:{direction}:cny", actor.0),
                    actor,
                    &fx.bank,
                    AhConnectCurrencyV14::CnyFen,
                    &cny,
                    fx.value_at.clone(),
                )?;
                enqueue_exact_cash_v14(
                    s,
                    format!("fx:{fixing_id}:{}:{direction}:hkd", actor.0),
                    &fx.bank,
                    actor,
                    AhConnectCurrencyV14::HkdCent,
                    &ExactRatio::integer(*hkd_minor),
                    fx.value_at.clone(),
                )?;
            } else {
                enqueue_exact_cash_v14(
                    s,
                    format!("fx:{fixing_id}:{}:{direction}:hkd", actor.0),
                    actor,
                    &fx.bank,
                    AhConnectCurrencyV14::HkdCent,
                    &ExactRatio::integer(*hkd_minor),
                    fx.value_at.clone(),
                )?;
                enqueue_exact_cash_v14(
                    s,
                    format!("fx:{fixing_id}:{}:{direction}:cny", actor.0),
                    &fx.bank,
                    actor,
                    AhConnectCurrencyV14::CnyFen,
                    &cny,
                    fx.value_at.clone(),
                )?;
            }
            Ok(())
        }
        AhConnectActionV14::RequestLoan { loan_id } => {
            let offer = c
                .loan_offers
                .iter()
                .find(|l| &l.loan_id == loan_id)
                .ok_or_else(|| action_error("unknown loan"))?;
            if offer.borrower != *actor || s.loans.iter().any(|loan| loan.loan_id == *loan_id) {
                return Err(action_error("unknown loan"));
            }
            s.processed.insert(format!("loan:{loan_id}"));
            Ok(())
        }
        AhConnectActionV14::AcceptLoan { loan_id, accept } => {
            let offer = c
                .loan_offers
                .iter()
                .find(|l| &l.loan_id == loan_id)
                .ok_or_else(|| action_error("loan acceptance unavailable"))?;
            if !*accept
                || offer.lender != *actor
                || !s.processed.contains(&format!("loan:{loan_id}"))
                || s.loans.iter().any(|loan| loan.loan_id == *loan_id)
            {
                return Err(action_error("loan acceptance unavailable"));
            }
            if n.session.at < offer.start_at {
                return Err(action_error("loan acceptance is premature"));
            }
            if offer.line == AhConnectLineV14::MainlandA
                && offer.route == AhConnectRouteV14::Northbound
                && !has_clock(n, AhConnectClockV14::NorthboundInstruction)
            {
                return Err(action_error("northbound loan instruction closed"));
            }
            if offer.line == AhConnectLineV14::HongKongH
                && offer.route == AhConnectRouteV14::Southbound
                && !has_clock(n, AhConnectClockV14::SouthboundInstruction)
            {
                return Err(action_error("southbound loan instruction closed"));
            }
            let source_index = s
                .stock
                .iter()
                .position(|lot| {
                    lot.beneficial_owner == offer.lender
                        && lot.line == offer.line
                        && lot.route == offer.route
                        && lot.shares >= offer.shares
                        && lot.sale_from <= n.session.at
                        && lot.return_from <= n.session.at
                        && lot.encumbrance_id.is_none()
                })
                .ok_or_else(|| action_error("lender stock unavailable"))?;
            let escrow = offer
                .restricted_proceeds_fen
                .checked_add(offer.margin_fen)
                .ok_or_else(|| ah_connect_input_error_v14("loan escrow overflow"))?;
            if escrow > 0 {
                debit_cash(s, &offer.borrower, AhConnectCurrencyV14::CnyFen, escrow)?;
            }
            s.stock[source_index].shares -= offer.shares;
            s.stock.push(AhConnectLotV14 {
                lot_id: format!("loan:{loan_id}:borrow"),
                line: offer.line,
                route: offer.route,
                registered_holder: offer.borrower.clone(),
                beneficial_owner: offer.borrower.clone(),
                shares: offer.shares,
                registered_at: n.session.at.clone(),
                sale_from: n.session.at.clone(),
                return_from: offer.earliest_return_at.clone(),
                encumbrance_id: None,
            });
            s.loans.push(offer.clone());
            Ok(())
        }
        AhConnectActionV14::RecallLoan { loan_id } => {
            let l = s
                .loans
                .iter_mut()
                .find(|l| &l.loan_id == loan_id && l.lender == *actor)
                .ok_or_else(|| action_error("unknown lender loan"))?;
            if n.session.at < l.recall_notice_at {
                return Err(action_error("loan recall notice is premature"));
            }
            l.recalled = true;
            Ok(())
        }
        AhConnectActionV14::RequestExtension { loan_id } => {
            let l = s
                .loans
                .iter_mut()
                .find(|l| &l.loan_id == loan_id && l.borrower == *actor)
                .ok_or_else(|| action_error("unknown borrower loan"))?;
            if l.returned_shares >= l.shares || l.extension_due_at.is_none() {
                return Err(action_error("loan extension unavailable"));
            }
            l.extension_requested = true;
            Ok(())
        }
        AhConnectActionV14::AcceptExtension { loan_id, accept } => {
            let index = s
                .loans
                .iter()
                .position(|l| &l.loan_id == loan_id && l.lender == *actor)
                .ok_or_else(|| action_error("unknown lender loan"))?;
            let loan = s.loans[index].clone();
            if !loan.extension_requested
                || loan.extension_accepted
                || loan.returned_shares >= loan.shares
            {
                return Err(action_error("loan extension unavailable"));
            }
            if *accept {
                let ext_due = loan
                    .extension_due_at
                    .clone()
                    .ok_or_else(|| action_error("loan extension due date missing"))?;
                if ext_due < loan.contractual_due_at {
                    return Err(action_error("loan extension shortens contractual due date"));
                }
                if loan.extension_fee_fen > 0 {
                    debit_cash(
                        s,
                        &loan.borrower,
                        AhConnectCurrencyV14::CnyFen,
                        loan.extension_fee_fen,
                    )?;
                    credit_cash(
                        s,
                        &loan.lender,
                        AhConnectCurrencyV14::CnyFen,
                        loan.extension_fee_fen,
                    )?;
                }
                s.loans[index].contractual_due_at = ext_due;
                s.loans[index].extension_accepted = true;
            } else {
                s.loans[index].extension_requested = false;
            }
            Ok(())
        }
        AhConnectActionV14::ReturnLoan { loan_id, shares } => {
            let index = s
                .loans
                .iter()
                .position(|l| &l.loan_id == loan_id && l.borrower == *actor)
                .ok_or_else(|| action_error("unknown borrower loan"))?;
            let loan = s.loans[index].clone();
            if *shares == 0
                || *shares > loan.shares.saturating_sub(loan.returned_shares)
                || n.session.at < loan.earliest_return_at
            {
                return Err(action_error("loan return not eligible"));
            }
            if loan.line == AhConnectLineV14::MainlandA
                && loan.route == AhConnectRouteV14::Northbound
                && !has_clock(n, AhConnectClockV14::NorthboundInstruction)
            {
                return Err(action_error("northbound loan return instruction closed"));
            }
            if loan.line == AhConnectLineV14::HongKongH
                && loan.route == AhConnectRouteV14::Southbound
                && !has_clock(n, AhConnectClockV14::SouthboundInstruction)
            {
                return Err(action_error("southbound loan return instruction closed"));
            }
            let source_index = s
                .stock
                .iter()
                .position(|lot| {
                    lot.beneficial_owner == loan.borrower
                        && lot.line == loan.line
                        && lot.route == loan.route
                        && lot.shares >= *shares
                        && lot.return_from <= n.session.at
                        && lot.encumbrance_id.is_none()
                })
                .ok_or_else(|| action_error("borrower stock unavailable"))?;
            s.stock[source_index].shares -= *shares;
            let next_returned = loan
                .returned_shares
                .checked_add(*shares)
                .ok_or_else(|| ah_connect_input_error_v14("loan return overflow"))?;
            s.stock.push(AhConnectLotV14 {
                lot_id: format!("loan:{loan_id}:return:{next_returned}"),
                line: loan.line,
                route: loan.route,
                registered_holder: loan.lender.clone(),
                beneficial_owner: loan.lender.clone(),
                shares: *shares,
                registered_at: n.session.at.clone(),
                sale_from: n.session.at.clone(),
                return_from: n.session.at.clone(),
                encumbrance_id: None,
            });
            s.loans[index].returned_shares = next_returned;
            if next_returned == loan.shares {
                release_completed_loan_escrow(s, index)?;
            }
            Ok(())
        }
        AhConnectActionV14::BuyToReturn {
            loan_id,
            quote_id,
            shares,
        } => {
            let index = s
                .loans
                .iter()
                .position(|l| &l.loan_id == loan_id && l.borrower == *actor)
                .ok_or_else(|| action_error("unknown borrower loan"))?;
            let loan = s.loans[index].clone();
            if *shares == 0
                || *shares > loan.shares.saturating_sub(loan.returned_shares)
                || n.session.at < loan.earliest_return_at
                || (!loan.recalled
                    && n.session.at < loan.recall_due_at
                    && n.session.at < loan.contractual_due_at)
            {
                return Err(action_error("loan buy-in not eligible"));
            }
            let q = n
                .quotes
                .iter()
                .find(|q| &q.quote_id == quote_id && q.line == loan.line)
                .ok_or_else(|| action_error("wrong-line buy-in quote"))?;
            let used = s.used_quote_shares.get(quote_id).copied().unwrap_or(0);
            if !q.ask
                || *shares > q.capacity_shares.saturating_sub(used)
                || n.session.at < q.from
                || n.session.at > q.through
                || !route_open(c, n, q)
                || !c
                    .allowed_routes
                    .get(actor)
                    .is_some_and(|routes| routes.contains(&q.route))
                || !c
                    .allowed_routes
                    .get(&loan.lender)
                    .is_some_and(|routes| routes.contains(&q.route))
            {
                return Err(action_error("buy-in quote route/capacity closed"));
            }
            let source_index = s
                .stock
                .iter()
                .position(|lot| {
                    lot.beneficial_owner == q.counterparty
                        && lot.line == q.line
                        && lot.route == q.route
                        && lot.shares >= *shares
                        && lot.sale_from <= n.session.at
                        && lot.return_from <= n.session.at
                        && lot.encumbrance_id.is_none()
                })
                .ok_or_else(|| action_error("buy-in stock unavailable"))?;
            let amount = q
                .price_minor_per_share
                .times(&ExactRatio::integer((*shares).into()))?;
            let whole = ah_connect_split_cash_v14(&amount)?.0;
            let delivery_id = format!("buyin:{loan_id}:{quote_id}:{used}");
            if s.pending_stock.contains_key(&delivery_id)
                || s.deliveries.iter().any(|d| d.delivery_id == delivery_id)
            {
                return Err(action_error("duplicate buy-in delivery"));
            }
            let cash_id = format!("buyin_cash:{loan_id}:{quote_id}:{used}");
            if q.currency == AhConnectCurrencyV14::CnyFen {
                let take = whole.min(s.loans[index].restricted_proceeds_fen);
                if take > 0 {
                    credit_cash(s, actor, AhConnectCurrencyV14::CnyFen, take)?;
                    s.loans[index].restricted_proceeds_fen -= take;
                }
            }
            enqueue_exact_cash_v14(
                s,
                cash_id,
                actor,
                &q.counterparty,
                q.currency,
                &amount,
                q.cash_value_at.clone(),
            )?;
            if loan.buyin_charge_fen > 0 && s.processed.insert(format!("buyin_charge:{loan_id}")) {
                debit_cash(
                    s,
                    actor,
                    AhConnectCurrencyV14::CnyFen,
                    loan.buyin_charge_fen,
                )?;
                credit_cash(
                    s,
                    &loan.lender,
                    AhConnectCurrencyV14::CnyFen,
                    loan.buyin_charge_fen,
                )?;
            }
            s.stock[source_index].shares -= *shares;
            s.pending_stock.insert(
                delivery_id,
                (
                    AhConnectLotV14 {
                        lot_id: format!("buyin:{loan_id}:{quote_id}:{used}"),
                        line: q.line,
                        route: q.route,
                        registered_holder: loan.lender.clone(),
                        beneficial_owner: loan.lender.clone(),
                        shares: *shares,
                        registered_at: q.stock_value_at.clone(),
                        sale_from: q.stock_value_at.clone(),
                        return_from: q.stock_value_at.clone(),
                        encumbrance_id: None,
                    },
                    q.stock_value_at.clone(),
                ),
            );
            *s.used_quote_shares.entry(quote_id.clone()).or_default() += *shares;
            s.loans[index].returned_shares = s.loans[index]
                .returned_shares
                .checked_add(*shares)
                .ok_or_else(|| ah_connect_input_error_v14("loan return overflow"))?;
            if s.loans[index].returned_shares == loan.shares {
                release_completed_loan_escrow(s, index)?;
            }
            Ok(())
        }
        AhConnectActionV14::AnnounceCall { call_id } => {
            let call = c
                .calls
                .iter()
                .find(|x| &x.call_id == call_id)
                .ok_or_else(|| action_error("unknown call"))?;
            if call.announce_at != n.session.at
                || !s.windows.get(&call.trigger_rule_id).is_some_and(|rows| {
                    rows.iter().filter(|r| r.qualifies).count()
                        >= c.windows
                            .iter()
                            .find(|w| w.rule_id == call.trigger_rule_id)
                            .map_or(usize::MAX, |w| w.m)
                })
            {
                return Err(action_error("call trigger unavailable"));
            }
            s.announced_calls.insert(call_id.clone());
            Ok(())
        }
        AhConnectActionV14::WaiveCall { call_id } => {
            if !s.announced_calls.contains(call_id) {
                return Err(action_error("call not announced"));
            }
            s.waived_calls.insert(call_id.clone());
            Ok(())
        }
        AhConnectActionV14::ProposeReset { meeting_id } => {
            let m = c
                .meetings
                .iter()
                .find(|x| &x.meeting_id == meeting_id)
                .ok_or_else(|| action_error("unknown reset meeting"))?;
            if m.record_at != n.session.at {
                return Err(action_error("reset record instant"));
            }
            for lot in &s.stock {
                if lot.line == series(c, &m.series_id)?.line && lot.shares > 0 {
                    *s.record_votes
                        .entry((meeting_id.clone(), lot.beneficial_owner.clone()))
                        .or_default() += lot.shares;
                    if c.roles.get(&AhConnectRoleV14::IssuerBoard) == Some(&lot.beneficial_owner) {
                        s.recused
                            .insert((meeting_id.clone(), lot.beneficial_owner.clone()));
                    }
                }
            }
            s.proposals.insert(meeting_id.clone());
            Ok(())
        }
        AhConnectActionV14::VoteReset {
            meeting_id,
            attends,
            yes,
        } => {
            if !s.proposals.contains(meeting_id) || (*yes && !*attends) {
                return Err(action_error("invalid reset ballot"));
            }
            s.ballots
                .insert((meeting_id.clone(), actor.clone()), (*attends, *yes));
            let m = c
                .meetings
                .iter()
                .find(|x| &x.meeting_id == meeting_id)
                .ok_or_else(|| action_error("unknown reset meeting"))?;
            if n.session.at == m.decision_at {
                let mut attending = 0u128;
                let mut yes_votes = 0u128;
                for ((id, owner), (attends, yes)) in &s.ballots {
                    if id != meeting_id || s.recused.contains(&(id.clone(), owner.clone())) {
                        continue;
                    }
                    let votes = u128::from(
                        s.record_votes
                            .get(&(id.clone(), owner.clone()))
                            .copied()
                            .unwrap_or(0),
                    );
                    if *attends {
                        attending = attending
                            .checked_add(votes)
                            .ok_or_else(|| ah_connect_input_error_v14("vote overflow"))?;
                        if *yes {
                            yes_votes = yes_votes
                                .checked_add(votes)
                                .ok_or_else(|| ah_connect_input_error_v14("vote overflow"))?;
                        }
                    }
                }
                let support = if attending == 0 {
                    false
                } else {
                    let lhs = ExactRatio::new(yes_votes, attending)?;
                    if m.threshold_inclusive {
                        lhs.checked_cmp(&m.threshold)?.is_ge()
                    } else {
                        lhs.checked_cmp(&m.threshold)?.is_gt()
                    }
                };
                let current = s
                    .strikes
                    .get(&m.series_id)
                    .cloned()
                    .ok_or_else(|| action_error("reset series strike missing"))?;
                let direction_ok = match series(c, &m.series_id)?.revision_rule {
                    AhConnectRevisionRuleV14::PublicDownward => {
                        m.proposed_strike.checked_cmp(&current)?.is_le()
                    }
                    AhConnectRevisionRuleV14::TargetedMnaUpward => {
                        m.proposed_strike.checked_cmp(&current)?.is_gt()
                    }
                    AhConnectRevisionRuleV14::HContractApproval => true,
                };
                if support
                    && m.proposed_strike
                        .checked_cmp(&m.dated_market_floor)?
                        .is_ge()
                    && direction_ok
                    && (series(c, &m.series_id)?.line != AhConnectLineV14::HongKongH
                        || m.exchange_approval_id
                            .as_ref()
                            .is_some_and(|x| !x.is_empty()))
                {
                    s.strikes
                        .insert(m.series_id.clone(), m.proposed_strike.clone());
                }
            }
            Ok(())
        }
        AhConnectActionV14::ExerciseRights { event_id, shares } => {
            let r = c
                .rights
                .iter()
                .find(|x| &x.event_id == event_id)
                .ok_or_else(|| action_error("unknown rights event"))?;
            if *shares == 0 || n.session.at > r.instruction_deadline || n.session.at < r.record_at {
                return Err(action_error("rights deadline"));
            }
            let allowed = c
                .allowed_routes
                .get(actor)
                .ok_or_else(|| action_error("rights route unavailable"))?;
            let route = s
                .stock
                .iter()
                .find(|lot| {
                    lot.line == r.line
                        && lot.shares > 0
                        && lot.beneficial_owner == *actor
                        && allowed.contains(&lot.route)
                })
                .map(|lot| lot.route)
                .or_else(|| {
                    let candidates = match r.line {
                        AhConnectLineV14::MainlandA => [
                            AhConnectRouteV14::MainlandLocal,
                            AhConnectRouteV14::Northbound,
                        ],
                        AhConnectLineV14::HongKongH => [
                            AhConnectRouteV14::HongKongLocal,
                            AhConnectRouteV14::Southbound,
                        ],
                    };
                    candidates.into_iter().find(|route| allowed.contains(route))
                })
                .ok_or_else(|| action_error("rights route unavailable"))?;
            if route == AhConnectRouteV14::Northbound
                && !has_clock(n, AhConnectClockV14::NorthboundInstruction)
            {
                return Err(action_error("northbound rights instruction closed"));
            }
            if route == AhConnectRouteV14::Southbound
                && !has_clock(n, AhConnectClockV14::SouthboundInstruction)
            {
                return Err(action_error("southbound rights instruction closed"));
            }
            let key = (event_id.clone(), actor.clone());
            let available = s
                .rights
                .get(&key)
                .cloned()
                .ok_or_else(|| action_error("rights entitlement unavailable"))?;
            let exercised = ExactRatio::integer((*shares).into());
            if exercised.checked_cmp(&available)?.is_gt() {
                return Err(action_error("rights entitlement unavailable"));
            }
            let remaining = available.minus(&exercised)?;
            if remaining.numerator == 0 {
                s.rights.remove(&key);
            } else {
                s.rights.insert(key, remaining);
            }
            let cost = r
                .subscription_per_new_share
                .times(&ExactRatio::integer((*shares).into()))?;
            let seq = s
                .deliveries
                .iter()
                .filter(|delivery| {
                    delivery.series_id == format!("rights:{event_id}") && delivery.holder == *actor
                })
                .count();
            let delivery_id = format!("rights:{event_id}:{}:{seq}", actor.0);
            if s.pending_stock.contains_key(&delivery_id)
                || s.deliveries
                    .iter()
                    .any(|delivery| delivery.delivery_id == delivery_id)
            {
                return Err(action_error("duplicate rights delivery"));
            }
            enqueue_exact_cash_v14(
                s,
                format!("rights_cash:{event_id}:{}:{seq}", actor.0),
                actor,
                &r.issuer_payer,
                r.subscription_currency,
                &cost,
                r.delivery_at.clone(),
            )?;
            s.pending_stock.insert(
                delivery_id.clone(),
                (
                    AhConnectLotV14 {
                        lot_id: delivery_id.clone(),
                        line: r.line,
                        route,
                        registered_holder: actor.clone(),
                        beneficial_owner: actor.clone(),
                        shares: *shares,
                        registered_at: r.delivery_at.clone(),
                        sale_from: r.sale_from.clone(),
                        return_from: r.sale_from.clone(),
                        encumbrance_id: None,
                    },
                    r.delivery_at.clone(),
                ),
            );
            s.deliveries.push(AhConnectDeliveryV14 {
                delivery_id,
                series_id: format!("rights:{event_id}"),
                holder: actor.clone(),
                route,
                elected_at: n.session.at.clone(),
                register_at: r.delivery_at.clone(),
                sale_from: r.sale_from.clone(),
                return_from: r.sale_from.clone(),
                bond_units: 0,
                shares: *shares,
                frozen_principal: cost,
                frozen_strike: r.subscription_per_new_share.clone(),
                residual_cash: ExactRatio::integer(0),
                registered: false,
                residual_paid: true,
            });
            Ok(())
        }
    }
}

fn finish_state(
    c: &AhConnectConfigV14,
    s: &AhConnectStateV14,
    n: &AhConnectNodeV14,
) -> Result<AhConnectStateV14, CbPricingError> {
    let mut out = s.clone();
    out.last_at = Some(n.session.at.clone());
    settle_due(c, &mut out, n)?;
    Ok(out)
}

fn ah_exact_value_ratio(r: &ExactRatio) -> Result<ExactValueV11, CbPricingError> {
    ExactValueV11::new(
        i128::try_from(r.numerator).map_err(|_| v11_numeric())?,
        r.denominator,
    )
}
fn ah_cash_total(
    s: &AhConnectStateV14,
    currency: AhConnectCurrencyV14,
) -> Result<ExactValueV11, CbPricingError> {
    let mut total = ExactValueV11::from_fen(0)?;
    for ((_, ccy), account) in &s.cash {
        if *ccy == currency {
            total = total
                .checked_add(&ExactValueV11::from_fen(account.minor_units)?)?
                .checked_add(&account.residual_minor_units)?;
        }
    }
    for (_, _, ccy, amount, _) in s.pending_cash.values() {
        if *ccy == currency {
            total = total.checked_add(&ah_exact_value_ratio(amount)?)?;
        }
    }
    if currency == AhConnectCurrencyV14::CnyFen {
        for loan in &s.loans {
            let escrow = loan
                .restricted_proceeds_fen
                .checked_add(loan.margin_fen)
                .ok_or_else(|| ah_connect_input_error_v14("loan escrow overflow"))?;
            total = total.checked_add(&ExactValueV11::from_fen(escrow)?)?;
        }
    }
    Ok(total)
}
fn ah_stock_totals(s: &AhConnectStateV14) -> BTreeMap<AhConnectLineV14, i128> {
    let mut out = BTreeMap::from([
        (AhConnectLineV14::MainlandA, 0i128),
        (AhConnectLineV14::HongKongH, 0i128),
    ]);
    for lot in &s.stock {
        *out.get_mut(&lot.line).expect("known A/H line") += i128::from(lot.shares);
    }
    for (lot, _) in s.pending_stock.values() {
        *out.get_mut(&lot.line).expect("known A/H line") += i128::from(lot.shares);
    }
    out
}
fn ah_bond_totals(s: &AhConnectStateV14) -> BTreeMap<String, i128> {
    let mut out = BTreeMap::new();
    for ((series_id, _), units) in &s.units {
        *out.entry(series_id.clone()).or_insert(0) += i128::from(*units);
    }
    for (series_id, units) in &s.retired_units {
        *out.entry(series_id.clone()).or_insert(0) += i128::from(*units);
    }
    out
}
fn ah_delivery_shares_since(
    input: &AhConnectStateV14,
    output: &AhConnectStateV14,
) -> BTreeMap<AhConnectLineV14, i128> {
    let mut out = BTreeMap::new();
    for delivery in &output.deliveries {
        if input
            .deliveries
            .iter()
            .any(|old| old.delivery_id == delivery.delivery_id)
        {
            continue;
        }
        let line = output
            .pending_stock
            .get(&delivery.delivery_id)
            .map(|(lot, _)| lot.line)
            .or_else(|| {
                output
                    .stock
                    .iter()
                    .find(|lot| lot.lot_id == delivery.delivery_id)
                    .map(|lot| lot.line)
            });
        if let Some(line) = line {
            *out.entry(line).or_insert(0) += i128::from(delivery.shares);
        }
    }
    out
}
pub fn advance_ah_connect_governance_v14(
    c: &AhConnectConfigV14,
    input: &AhConnectStateV14,
    n: &AhConnectNodeV14,
    choices: &[(ActorIdV11, AhConnectActionV14)],
) -> Result<AhConnectTransitionV14, CbPricingError> {
    validate_config(c)?;
    let mut s = input.clone();
    apply_events(c, &mut s, n)?;
    for (actor, action) in choices {
        apply_action(c, &mut s, n, actor, action)?;
    }
    let state = finish_state(c, &s, n)?;
    let currency_residual = [AhConnectCurrencyV14::CnyFen, AhConnectCurrencyV14::HkdCent]
        .into_iter()
        .map(|currency| {
            let before = ah_cash_total(input, currency)?;
            let after = ah_cash_total(&state, currency)?;
            Ok((currency, after.checked_sub(&before)?))
        })
        .collect::<Result<BTreeMap<_, _>, CbPricingError>>()?;
    let before_stock = ah_stock_totals(input);
    let after_stock = ah_stock_totals(&state);
    let created = ah_delivery_shares_since(input, &state);
    let share_residual = [AhConnectLineV14::MainlandA, AhConnectLineV14::HongKongH]
        .into_iter()
        .map(|line| {
            (
                line,
                after_stock.get(&line).copied().unwrap_or(0)
                    - before_stock.get(&line).copied().unwrap_or(0)
                    - created.get(&line).copied().unwrap_or(0),
            )
        })
        .collect::<BTreeMap<_, _>>();
    let before_bonds = ah_bond_totals(input);
    let after_bonds = ah_bond_totals(&state);
    let mut bond_residual = BTreeMap::new();
    for id in before_bonds.keys().chain(after_bonds.keys()) {
        bond_residual.insert(
            id.clone(),
            after_bonds.get(id).copied().unwrap_or(0) - before_bonds.get(id).copied().unwrap_or(0),
        );
    }
    let claim_residual =
        state
            .fruits
            .iter()
            .try_fold(ExactValueV11::from_fen(0)?, |total, fruit| {
                let expected = fruit.withholding.plus(&fruit.net)?;
                total.checked_add(&ah_exact_value_ratio(&fruit.gross.minus(&expected)?)?)
            })?;
    Ok(AhConnectTransitionV14 {
        state,
        currency_residual,
        share_residual,
        bond_residual,
        claim_residual,
    })
}

struct AhGame<'a> {
    c: &'a AhConnectConfigV14,
    nodes: &'a [AhConnectNodeV14],
    initial: &'a AhConnectStateV14,
}
impl V11Game for AhGame<'_> {
    type State = AhConnectStateV14;
    fn initial(&self) -> Self::State {
        self.initial.clone()
    }
    fn len(&self) -> usize {
        self.nodes.len()
    }
    fn at(&self, n: usize) -> &InstitutionalInstant {
        &self.nodes[n].session.at
    }
    fn edges(&self, n: usize) -> &[ExactEdgeV11] {
        &self.nodes[n].successors
    }
    fn stages(&self, n: usize) -> usize {
        self.nodes[n].stages.len()
    }
    fn menu(&self, n: usize, k: usize) -> (&ActorIdV11, Vec<&str>) {
        let stage = &self.nodes[n].stages[k];
        (
            &stage.actor,
            stage.actions.iter().map(|x| x.0.as_str()).collect(),
        )
    }
    fn enter(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        let mut out = s.clone();
        apply_events(self.c, &mut out, &self.nodes[n])?;
        Ok(out)
    }
    fn action(
        &self,
        s: &Self::State,
        n: usize,
        k: usize,
        a: usize,
    ) -> Result<Self::State, CbPricingError> {
        let mut out = s.clone();
        let st = &self.nodes[n].stages[k];
        apply_action(
            self.c,
            &mut out,
            &self.nodes[n],
            &st.actor,
            &st.actions[a].1,
        )?;
        Ok(out)
    }
    fn finish(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        finish_state(self.c, s, &self.nodes[n])
    }
    fn terminal(&self, s: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        let node = &self.nodes[n];
        if !s.pending_cash.is_empty()
            || !s.pending_stock.is_empty()
            || s.deliveries
                .iter()
                .any(|d| !d.registered || !d.residual_paid)
            || s.loans.iter().any(|l| {
                l.returned_shares < l.shares || l.restricted_proceeds_fen > 0 || l.margin_fen > 0
            })
            || s.units.values().any(|units| *units > 0)
            || s.fruits.iter().any(|fruit| !fruit.investor_paid)
        {
            return Err(v11_tail(
                "A/H terminal has unresolved settlement, bond, fruit, or loan claims",
            ));
        }
        let hkd_live = s
            .cash
            .keys()
            .any(|(_, currency)| *currency == AhConnectCurrencyV14::HkdCent)
            || s.stock
                .iter()
                .any(|lot| lot.line == AhConnectLineV14::HongKongH);
        let hkd_rate = node.terminal_hkd_cent_in_cny_fen.checked()?;
        if hkd_live && hkd_rate.numerator == 0 {
            return Err(v11_tail(
                "A/H terminal lacks a positive HKD/CNY valuation reference",
            ));
        }
        let mut out = V11Values::new();
        for actor in self.c.roles.values() {
            let cash = s.cash.iter().filter(|((a, _), _)| a == actor).try_fold(
                ExactValueV11::from_fen(0)?,
                |v, ((_, currency), account)| {
                    let value = ExactValueV11::from_fen(account.minor_units)?
                        .checked_add(&account.residual_minor_units)?;
                    if *currency == AhConnectCurrencyV14::HkdCent {
                        value.scale(&hkd_rate).map(|x| v.checked_add(&x))?
                    } else {
                        v.checked_add(&value)
                    }
                },
            )?;
            let stock = s
                .stock
                .iter()
                .filter(|l| &l.beneficial_owner == actor)
                .try_fold(ExactValueV11::from_fen(0)?, |v, l| {
                    let mark = node
                        .terminal_marks_cny_fen
                        .get(&l.line)
                        .cloned()
                        .unwrap_or_else(|| ExactRatio::integer(0));
                    v.checked_add(&ExactValueV11::from_fen(u128::from(l.shares))?.checked_mul(
                        &ExactValueV11::new(
                            i128::try_from(mark.numerator).map_err(|_| v11_numeric())?,
                            mark.denominator,
                        )?,
                    )?)
                })?;
            out.insert(actor.clone(), cash.checked_add(&stock)?);
        }
        Ok(out)
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        self.c.roles.values().cloned().collect()
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        let session = &self.nodes[n].session;
        if !self
            .c
            .sessions
            .iter()
            .any(|x| x.at == session.at && x.open == session.open)
        {
            return Err(ah_connect_input_error_v14(
                "A/H node is not backed by a released session row",
            ));
        }
        for stage in &self.nodes[n].stages {
            if !self.c.roles.values().any(|actor| actor == &stage.actor) {
                return Err(ah_connect_input_error_v14("unknown A/H stage actor"));
            }
        }
        Ok(())
    }
}

pub fn solve_ah_connect_governance_game_v14(
    c: &AhConnectConfigV14,
    initial: &AhConnectStateV14,
    nodes: &[AhConnectNodeV14],
) -> Result<ExactGameResultV11, CbPricingError> {
    validate_config(c)?;
    if nodes.is_empty() {
        return Err(ah_connect_input_error_v14("empty A/H game"));
    }
    v11_solve(
        &AhGame { c, nodes, initial },
        &c.limits,
        c.max_actions_per_stage,
    )
}
pub fn verify_ah_connect_governance_deviation_v14(
    c: &AhConnectConfigV14,
    initial: &AhConnectStateV14,
    nodes: &[AhConnectNodeV14],
    profile: &ExactProfileV11,
    limits: &ExactVerifyConfigV11,
) -> Result<ExactCertificateV11, CbPricingError> {
    validate_config(c)?;
    if nodes.is_empty() {
        return Err(ah_connect_input_error_v14("empty A/H game"));
    }
    v11_verify(
        &AhGame { c, nodes, initial },
        limits,
        c.max_actions_per_stage,
        profile,
    )
}
pub fn ah_connect_max_deviation_fen_v14(
    cert: &ExactCertificateV11,
) -> Result<Option<ExactRatio>, CbPricingError> {
    if !matches!(cert.coverage, ExactCoverageV11::Complete) {
        return Ok(None);
    }
    if !matches!(cert.scope, CertificateScopeV11::RootAndEveryFeasibleSubgame)
        || cert.actors.is_empty()
    {
        return Err(ah_connect_input_error_v14("not an all-subgame certificate"));
    }
    cert.actors
        .iter()
        .map(|a| a.max_subgame_gain_fen.clone())
        .try_fold(Some(ExactRatio::integer(0)), |m, x| {
            let mut m = m.unwrap_or_else(|| ExactRatio::integer(0));
            if x.checked_cmp(&m)?.is_gt() {
                m = x;
            }
            Ok(Some(m))
        })
}
