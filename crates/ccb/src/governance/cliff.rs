//! Exact, finite executable-quote model; market marks never supply settlement cash.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbCliffRegimeV12 {
    SsePublic2022,
    SzsePublic2022,
    SsePublic2025,
    SzsePublic2025,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbCliffPhaseV12 {
    PreOpen,
    OpeningAuction,
    Continuous,
    TemporaryHalt,
    ResumptionAuction,
    ClosingAuction,
    PostCloseSettlement,
    ConversionOnly,
    RedemptionPayment,
    Closed,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct CbCliffInstantV12 {
    pub date: Date,
    pub minute: u16,
    pub phase_order: u16,
    pub sequence: u32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CbCliffScheduleV12 {
    pub record_at: CbCliffInstantV12,
    pub last_trade_at: CbCliffInstantV12,
    pub stop_trade_at: CbCliffInstantV12,
    pub last_conversion_at: CbCliffInstantV12,
    pub stop_conversion_at: CbCliffInstantV12,
    pub redemption_payment_at: CbCliffInstantV12,
    pub cash_funding_at: CbCliffInstantV12,
    pub last_trade_warning_from: CbCliffInstantV12,
}
#[derive(Clone, Debug)]
pub struct CbCliffTradingRulesV12 {
    pub regime: CbCliffRegimeV12,
    pub listing_date: Date,
    pub issue_price_fen: ExactRatio,
    /// Previous close after any resolved ex-interest adjustment.
    pub reference_price_fen: ExactRatio,
    pub cb_tick_fen: ExactRatio,
    pub stock_tick_fen: ExactRatio,
    pub bond_buy_lot: u64,
    pub odd_lot_sale: bool,
    pub conversion_lot: u64,
    pub allow_broker_inventory: bool,
    pub allow_historical_csf: bool,
    /// Threshold-triggered exchange instruction is an explicit scenario assumption.
    pub deterministic_halts: bool,
}
impl CbCliffTradingRulesV12 {
    /// Half-up rounding of derived exchange bounds; submitted prices are never repaired.
    pub fn round_derived_cb_bound_fen(
        &self,
        price: &ExactRatio,
    ) -> Result<ExactRatio, CbPricingError> {
        if self.cb_tick_fen.checked()? != ExactRatio::new(1, 10)? {
            return Err(invalid("invalid CB quote tick"));
        }
        rounded(price, &self.cb_tick_fen)
    }
}
#[derive(Clone, Debug)]
pub struct CbCliffHaltStateV12 {
    pub session_date: Date,
    pub up20: bool,
    pub down20: bool,
    pub up30: bool,
    pub down30: bool,
    pub reason: Option<String>,
    pub stopped_at: Option<CbCliffInstantV12>,
    pub resume_at: Option<CbCliffInstantV12>,
    pub phase: CbCliffPhaseV12,
    pub last_matched_price_fen: Option<ExactRatio>,
}
#[derive(Clone, Debug)]
pub struct CbCliffCashAccountV12 {
    pub free: ExactRatio,
    pub restricted: ExactRatio,
    pub margin: ExactRatio,
    pub clearing: ExactRatio,
    pub credit_principal: ExactRatio,
}
impl Default for CbCliffCashAccountV12 {
    fn default() -> Self {
        Self {
            free: z(),
            restricted: z(),
            margin: z(),
            clearing: z(),
            credit_principal: z(),
        }
    }
}
#[derive(Clone, Debug)]
pub struct CbCliffShareLotV12 {
    pub lot_id: String,
    pub owner: ActorIdV11,
    pub beneficial_owner: ActorIdV11,
    pub shares: u64,
    pub source: String,
    pub registered_at: CbCliffInstantV12,
    pub sale_eligible_at: CbCliffInstantV12,
    pub return_eligible_at: CbCliffInstantV12,
    pub encumbered: bool,
}
#[derive(Clone, Debug)]
pub struct CbCliffConversionV12 {
    pub election_id: String,
    pub owner: ActorIdV11,
    pub units: u64,
    pub principal_fen: ExactRatio,
    pub strike_fen: ExactRatio,
    pub shares: u64,
    pub fractional_cash_fen: ExactRatio,
    pub accepted_at: CbCliffInstantV12,
    pub registration_at: CbCliffInstantV12,
    pub sale_eligible_at: CbCliffInstantV12,
    pub return_eligible_at: CbCliffInstantV12,
    pub registered: bool,
    pub cash_paid: bool,
}
#[derive(Clone, Debug)]
pub struct CbCliffLoanV12 {
    pub loan_id: String,
    pub borrower: ActorIdV11,
    pub lender: ActorIdV11,
    pub source: CbLenderSource,
    pub shares: u64,
    pub returned: u64,
    pub restricted_proceeds_fen: ExactRatio,
    pub margin_fen: ExactRatio,
    pub earliest_return: CbCliffInstantV12,
    pub maturity_at: CbCliffInstantV12,
    pub decision_at: CbCliffInstantV12,
    pub recall_due: CbCliffInstantV12,
    pub extension_due: CbCliffInstantV12,
    pub extension_fee_fen: ExactRatio,
    pub service_actor: ActorIdV11,
    pub extension_service_fee_fen: ExactRatio,
    pub buyin_charge_fen: ExactRatio,
    pub recalled: bool,
    pub extended: bool,
    pub forced_buyin: bool,
    pub defaulted: bool,
}
/// Immediate-or-cancel limit order against one identified, finite executable quote.
#[derive(Clone, Debug)]
pub struct CbCliffOrderV12 {
    pub order_id: String,
    pub actor: ActorIdV11,
    pub quote_id: String,
    pub bond: bool,
    pub buy: bool,
    pub units: u64,
    pub limit_price_fen: ExactRatio,
    pub submitted_at: CbCliffInstantV12,
    pub remaining: u64,
    pub cancelled: bool,
}
#[derive(Clone, Debug)]
pub struct CbCliffQuoteV12 {
    pub quote_id: String,
    pub counterparty: ActorIdV11,
    pub bond: bool,
    /// True when the counterparty sells.
    pub ask: bool,
    pub price_fen: ExactRatio,
    pub depth: u64,
    pub from: CbCliffInstantV12,
    pub through: CbCliffInstantV12,
}
#[derive(Clone, Debug)]
pub struct CbCliffRedemptionClaimV12 {
    pub claim_id: String,
    pub owner: ActorIdV11,
    pub units: u64,
    pub gross_fen: ExactRatio,
    pub tax_fee_fen: ExactRatio,
    pub payable_at: CbCliffInstantV12,
    pub funded: bool,
    pub paid: bool,
}
#[derive(Clone, Debug)]
pub struct CbCliffPassiveBlockV12 {
    pub owner: ActorIdV11,
    pub units: u64,
    /// None is an explicitly inactive block, not a strategic wait policy.
    pub election_at: Option<CbCliffInstantV12>,
}
#[derive(Clone, Debug)]
pub enum CbCliffActionV12 {
    Wait,
    HitQuote {
        quote_id: String,
        units: u64,
    },
    SubmitOrder(CbCliffOrderV12),
    BuyToReturnLoan {
        loan_id: String,
        quote_id: String,
        shares: u64,
    },
    CancelOrder {
        order_id: String,
    },
    Convert {
        election_id: String,
        units: u64,
    },
    CancelConversion {
        election_id: String,
    },
    Borrow {
        loan_id: String,
    },
    Recall {
        loan_id: String,
    },
    Extend {
        loan_id: String,
    },
    Return {
        loan_id: String,
        shares: u64,
    },
    PostMargin {
        loan_id: String,
        amount_fen: ExactRatio,
    },
    DrawCredit {
        amount_fen: ExactRatio,
    },
    RepayCredit {
        amount_fen: ExactRatio,
    },
}
#[derive(Clone, Debug)]
pub struct CbCliffStageV12 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, CbCliffActionV12)>,
}
#[derive(Clone, Debug)]
pub struct CbCliffNodeV12 {
    pub at: CbCliffInstantV12,
    pub phase: CbCliffPhaseV12,
    pub bond_trading: bool,
    pub stock_trading: bool,
    pub conversion_open: bool,
    pub securities_open: bool,
    pub cash_open: bool,
    pub reference_price_fen: Option<ExactRatio>,
    /// Announced resume overrides the deterministic 30-minute scenario.
    pub announced_resume_at: Option<CbCliffInstantV12>,
    pub quotes: Vec<CbCliffQuoteV12>,
    pub buyin_quote_id: Option<String>,
    pub stock_mark_fen: ExactRatio,
    pub stages: Vec<CbCliffStageV12>,
    pub successors: Vec<ExactEdgeV11>,
}
#[derive(Clone, Debug)]
pub struct CbCliffStateV12 {
    pub last_at: Option<CbCliffInstantV12>,
    pub issued_bond_units: u64,
    pub active_units: BTreeMap<ActorIdV11, u64>,
    pub conversions: Vec<CbCliffConversionV12>,
    pub redemptions: Vec<CbCliffRedemptionClaimV12>,
    pub retired_converted: u64,
    pub retired_redeemed: u64,
    pub original_shares: u64,
    pub committed_new_shares: u64,
    pub share_lots: Vec<CbCliffShareLotV12>,
    pub loans: Vec<CbCliffLoanV12>,
    pub orders: Vec<CbCliffOrderV12>,
    pub quote_filled: BTreeMap<String, u64>,
    pub halt: CbCliffHaltStateV12,
    pub cash: BTreeMap<ActorIdV11, CbCliffCashAccountV12>,
    pub processed_events: BTreeSet<String>,
    pub passive_loss_fen: BTreeMap<ActorIdV11, ExactRatio>,
    pub unresolved: BTreeSet<String>,
}
#[derive(Clone, Debug)]
pub struct CbCliffConfigV12 {
    pub initial: CbCliffStateV12,
    pub rules: CbCliffTradingRulesV12,
    pub schedule: CbCliffScheduleV12,
    pub issuer: ActorIdV11,
    pub fee_recipient: ActorIdV11,
    pub actors: Vec<ActorIdV11>,
    pub passive_blocks: Vec<CbCliffPassiveBlockV12>,
    pub principal_per_unit_fen: ExactRatio,
    pub strike_fen: ExactRatio,
    pub redemption_per_unit_fen: ExactRatio,
    pub redemption_tax_fee_per_unit_fen: ExactRatio,
    /// Acceptance -> (registration, sale eligibility, return eligibility).
    pub conversion_clocks:
        BTreeMap<CbCliffInstantV12, (CbCliffInstantV12, CbCliffInstantV12, CbCliffInstantV12)>,
    pub loan_offers: Vec<CbCliffLoanV12>,
    /// Borrower -> funded lender and exact credit limit.
    pub credit_lines: BTreeMap<ActorIdV11, (ActorIdV11, ExactRatio)>,
    pub max_histories: usize,
    pub max_actions_per_stage: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug)]
pub struct CbCliffTransitionV12 {
    pub state: CbCliffStateV12,
    pub cash_residual_fen: ExactValueV11,
    pub title_residual: i128,
    pub bond_residual: i128,
    pub loan_residual: i128,
    pub passive_loss_fen: BTreeMap<ActorIdV11, ExactRatio>,
}
fn z() -> ExactRatio {
    ExactRatio::integer(0)
}
fn q(n: u128) -> ExactRatio {
    ExactRatio::integer(n)
}
fn cv(a: &ExactRatio) -> Result<ExactValueV11, CbPricingError> {
    ExactValueV11::magnitude(false, a.numerator, a.denominator)
}
fn div(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    a.times(&ExactRatio::new(b.denominator, b.numerator)?)
}
fn positive(a: &ExactRatio) -> Result<(), CbPricingError> {
    if a.checked()?.numerator == 0 {
        Err(invalid("positive cliff price required"))
    } else {
        Ok(())
    }
}
fn instant(at: &CbCliffInstantV12) -> Result<(), CbPricingError> {
    if at.minute >= 1440 {
        Err(invalid("invalid wall-clock minute"))
    } else {
        Ok(())
    }
}
fn ticks(price: &ExactRatio, tick: &ExactRatio) -> Result<(), CbPricingError> {
    positive(price)?;
    positive(tick)?;
    if div(price, tick)?.denominator != 1 {
        return Err(inst_action("off-tick quote"));
    }
    Ok(())
}
fn rounded(price: &ExactRatio, tick: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    let x = div(price, tick)?;
    let n = x.floor()?;
    let r = ExactRatio::new(x.numerator % x.denominator, x.denominator)?;
    tick.times(&q(v11_add(
        n,
        u128::from(!v11_ratio_cmp(&r, &ExactRatio::new(1, 2)?)?.is_lt()),
    )?))
}
fn bounds(
    p: &ExactRatio,
    base: &ExactRatio,
    lo: (u128, u128),
    hi: (u128, u128),
    tick: &ExactRatio,
) -> Result<(), CbPricingError> {
    let low = rounded(&base.times(&ExactRatio::new(lo.0, lo.1)?)?, tick)?;
    let high = rounded(&base.times(&ExactRatio::new(hi.0, hi.1)?)?, tick)?;
    if v11_ratio_cmp(p, &low)?.is_lt() || v11_ratio_cmp(p, &high)?.is_gt() {
        return Err(inst_action("quote outside valid-order band"));
    }
    Ok(())
}
pub fn build_cb_redemption_cliff_schedule_v12(
    calendar: &crate::ChinaExchangeCalendar,
    rules: &CbCliffTradingRulesV12,
    record_at: CbCliffInstantV12,
    funding_at: CbCliffInstantV12,
    payment_at: CbCliffInstantV12,
) -> Result<CbCliffScheduleV12, CbPricingError> {
    for t in [&record_at, &funding_at, &payment_at] {
        instant(t)?;
        if !calendar.is_business_day(t.date)? {
            return Err(invalid("cliff settlement requires an exchange session"));
        }
    }
    if funding_at < record_at || payment_at < funding_at || rules.listing_date > record_at.date {
        return Err(invalid("inconsistent cliff funding/payment clocks"));
    }
    let mut sessions = Vec::new();
    let mut date = record_at.date;
    while sessions.len() < 3 {
        let previous = date.add_days(-1);
        if previous >= date {
            return Err(invalid("cliff calendar underflow"));
        }
        date = previous;
        if calendar.is_business_day(date)? {
            sessions.push(date);
        }
    }
    let last = sessions[2];
    let next = sessions[1];
    let mut stop = record_at.clone();
    stop.sequence = stop.sequence.checked_add(1).ok_or_else(v11_numeric)?;
    Ok(CbCliffScheduleV12 {
        last_trade_at: CbCliffInstantV12 {
            date: last,
            minute: 930,
            phase_order: u16::MAX,
            sequence: u32::MAX,
        },
        stop_trade_at: CbCliffInstantV12 {
            date: next,
            minute: 0,
            phase_order: 0,
            sequence: 0,
        },
        last_trade_warning_from: CbCliffInstantV12 {
            date: last,
            minute: 0,
            phase_order: 0,
            sequence: 0,
        },
        last_conversion_at: record_at.clone(),
        stop_conversion_at: stop,
        record_at,
        cash_funding_at: funding_at,
        redemption_payment_at: payment_at,
    })
}
fn cash_total(s: &CbCliffStateV12) -> Result<ExactRatio, CbPricingError> {
    s.cash.values().try_fold(z(), |a, c| {
        a.plus(&c.free)?
            .plus(&c.restricted)?
            .plus(&c.margin)?
            .plus(&c.clearing)
    })
}
fn residuals(s: &CbCliffStateV12) -> Result<(i128, i128, i128), CbPricingError> {
    let pending = v11_sum(
        s.conversions
            .iter()
            .filter(|c| !c.registered)
            .map(|c| u128::from(c.shares)),
    )?;
    let title = inst_balance(
        &[
            v11_sum(s.share_lots.iter().map(|l| u128::from(l.shares)))?,
            pending,
        ],
        &[
            u128::from(s.original_shares),
            u128::from(s.committed_new_shares),
        ],
    )?;
    let bonds = inst_balance(
        &[
            v11_sum(s.active_units.values().map(|q| u128::from(*q)))?,
            v11_sum(
                s.conversions
                    .iter()
                    .filter(|c| !c.registered)
                    .map(|c| u128::from(c.units)),
            )?,
            v11_sum(
                s.redemptions
                    .iter()
                    .filter(|r| !r.paid)
                    .map(|r| u128::from(r.units)),
            )?,
            u128::from(s.retired_converted),
            u128::from(s.retired_redeemed),
        ],
        &[u128::from(s.issued_bond_units)],
    )?;
    // A live or partially returned loan is not itself a conservation error.
    // Every borrow creates loan-sourced lots and every return preserves that
    // provenance; compare the recorded loan title with the complete source
    // inventory instead of the tautology shares-returned-remaining.
    let loans = s.loans.iter().try_fold(0i128, |a, l| {
        if l.returned > l.shares {
            return Err(invalid("over-returned loan"));
        }
        let source = format!("loan:{}", l.loan_id);
        let tagged = s
            .share_lots
            .iter()
            .filter(|lot| lot.source == source)
            .collect::<Vec<_>>();
        // Legacy states may predate source provenance.  They are valid open
        // obligations; once any loan-tagged lot exists, however, its quantity
        // must close exactly against the recorded loan title.
        let mismatch = if tagged.is_empty() {
            0
        } else {
            let backed = tagged.iter().try_fold(0u64, |n, lot| {
                n.checked_add(lot.shares).ok_or_else(v11_numeric)
            })?;
            i128::from(l.shares) - i128::from(backed)
        };
        a.checked_add(mismatch).ok_or_else(v11_numeric)
    })?;
    Ok((title, bonds, loans))
}
fn conversion_clocks<'a>(
    c: &ResolvedConvertibleBond,
    cfg: &'a CbCliffConfigV12,
    accepted: &CbCliffInstantV12,
) -> Result<&'a (CbCliffInstantV12, CbCliffInstantV12, CbCliffInstantV12), CbPricingError> {
    let clocks = cfg
        .conversion_clocks
        .get(accepted)
        .ok_or_else(|| invalid("missing resolved conversion clocks"))?;
    let (reg, sale, ret) = clocks;
    for at in [accepted, reg, sale, ret] {
        instant(at)?;
    }
    if accepted > &cfg.schedule.last_conversion_at
        || !c.conversion_is_available(accepted.date)
        || !c.calendar.is_business_day(accepted.date)?
        || reg < accepted
        || reg.date
            < c.calendar
                .advance_business_days(accepted.date, c.effective_conversion_settlement_lag()?)?
        || sale < reg
        || ret < reg
        || sale.date < c.calendar.advance_business_days(accepted.date, 1)?
        || ret.date < c.calendar.advance_business_days(accepted.date, 1)?
        || !c.calendar.is_business_day(reg.date)?
        || !c.calendar.is_business_day(sale.date)?
        || !c.calendar.is_business_day(ret.date)?
    {
        return Err(invalid("conversion violates resolved registration/T+1"));
    }
    Ok(clocks)
}
fn lunch(c: &ResolvedConvertibleBond, minute: u16) -> bool {
    c.calendar
        .session
        .lunch_start_minute
        .zip(c.calendar.session.lunch_end_minute)
        .is_some_and(|(start, end)| (start..end).contains(&minute))
}
fn check(
    c: &ResolvedConvertibleBond,
    cfg: &CbCliffConfigV12,
    s: &CbCliffStateV12,
) -> Result<(), CbPricingError> {
    if s.issued_bond_units != cfg.initial.issued_bond_units
        || s.original_shares != cfg.initial.original_shares
    {
        return Err(invalid("cliff immutable supply mismatch"));
    }
    for at in [
        &cfg.schedule.record_at,
        &cfg.schedule.last_trade_at,
        &cfg.schedule.stop_trade_at,
        &cfg.schedule.last_conversion_at,
        &cfg.schedule.stop_conversion_at,
        &cfg.schedule.cash_funding_at,
        &cfg.schedule.redemption_payment_at,
    ] {
        instant(at)?;
    }
    if cfg.schedule.last_trade_at >= cfg.schedule.stop_trade_at
        || cfg.schedule.last_conversion_at >= cfg.schedule.stop_conversion_at
        || cfg.schedule.record_at != cfg.schedule.last_conversion_at
        || cfg.schedule.cash_funding_at < cfg.schedule.record_at
        || cfg.schedule.redemption_payment_at < cfg.schedule.cash_funding_at
    {
        return Err(invalid("cliff schedule ordering"));
    }
    for a in [
        &cfg.principal_per_unit_fen,
        &cfg.strike_fen,
        &cfg.redemption_per_unit_fen,
        &cfg.rules.issue_price_fen,
        &cfg.rules.reference_price_fen,
        &cfg.rules.stock_tick_fen,
    ] {
        positive(a)?;
    }
    if cfg.rules.cb_tick_fen.checked()? != ExactRatio::new(1, 10)?
        || cfg.rules.bond_buy_lot == 0
        || cfg.rules.conversion_lot == 0
    {
        return Err(invalid("invalid CB tick/quantity grid"));
    }
    inst_unique(cfg.actors.iter().map(|a| a.0.as_str()))?;
    inst_unique(s.share_lots.iter().map(|a| a.lot_id.as_str()))?;
    inst_unique(s.conversions.iter().map(|a| a.election_id.as_str()))?;
    inst_unique(s.redemptions.iter().map(|a| a.claim_id.as_str()))?;
    inst_unique(s.loans.iter().map(|a| a.loan_id.as_str()))?;
    if cfg
        .initial
        .loans
        .iter()
        .any(|l| !s.loans.iter().any(|x| x.loan_id == l.loan_id))
    {
        return Err(invalid("missing original stock-loan obligation"));
    }
    inst_unique(s.orders.iter().map(|a| a.order_id.as_str()))?;
    inst_unique(cfg.passive_blocks.iter().map(|a| a.owner.0.as_str()))?;
    for a in cfg
        .actors
        .iter()
        .chain([&cfg.issuer, &cfg.fee_recipient])
        .chain(s.active_units.keys())
        .chain(
            s.share_lots
                .iter()
                .flat_map(|l| [&l.owner, &l.beneficial_owner]),
        )
        .chain(
            s.loans
                .iter()
                .flat_map(|l| [&l.borrower, &l.lender, &l.service_actor]),
        )
    {
        if !s.cash.contains_key(a) {
            return Err(invalid("cliff actor has no funded account"));
        }
    }
    for p in &cfg.passive_blocks {
        if cfg.actors.contains(&p.owner) || cfg.initial.active_units.get(&p.owner) != Some(&p.units)
        {
            return Err(invalid("ambiguous passive/strategic ownership"));
        }
    }
    for pending in &s.conversions {
        conversion_clocks(c, cfg, &pending.accepted_at)?;
        let c = pending;
        if cfg.conversion_clocks.get(&c.accepted_at)
            != Some(&(
                c.registration_at.clone(),
                c.sale_eligible_at.clone(),
                c.return_eligible_at.clone(),
            ))
            || c.principal_fen.checked()?
                != cfg.principal_per_unit_fen.times(&q(u128::from(c.units)))?
            || c.strike_fen.checked()? != cfg.strike_fen.checked()?
            || c.shares
                != u64::try_from(div(&c.principal_fen, &c.strike_fen)?.floor()?)
                    .map_err(|_| v11_numeric())?
            || c.fractional_cash_fen.checked()?
                != c.principal_fen
                    .minus(&c.strike_fen.times(&q(u128::from(c.shares)))?)?
            || c.registration_at < c.accepted_at
            || c.sale_eligible_at < c.registration_at
            || c.return_eligible_at < c.registration_at
        {
            return Err(invalid("unauthenticated conversion entitlement/clock"));
        }
    }
    for l in &s.loans {
        let original = cfg
            .initial
            .loans
            .iter()
            .chain(&cfg.loan_offers)
            .find(|x| x.loan_id == l.loan_id)
            .ok_or_else(|| invalid("unknown checkpoint loan agreement"))?;
        if l.borrower != original.borrower
            || l.lender != original.lender
            || l.source != original.source
            || l.shares != original.shares
            || l.extension_fee_fen.checked()? != original.extension_fee_fen.checked()?
            || l.extension_service_fee_fen.checked()?
                != original.extension_service_fee_fen.checked()?
            || l.buyin_charge_fen.checked()? != original.buyin_charge_fen.checked()?
            || l.service_actor != original.service_actor
            || l.decision_at != original.decision_at
            || l.earliest_return != original.earliest_return
            || l.recall_due != original.recall_due
            || l.extension_due != original.extension_due
            || l.maturity_at
                != if l.recalled {
                    l.recall_due.clone()
                } else if l.extended {
                    l.extension_due.clone()
                } else {
                    original.maturity_at.clone()
                }
            || (l.recalled && l.extended)
        {
            return Err(invalid("mutated checkpoint loan agreement"));
        }
        if l.borrower == l.lender || l.shares == 0 || l.returned > l.shares {
            return Err(invalid("invalid cliff stock loan"));
        }
        for a in [
            &l.restricted_proceeds_fen,
            &l.margin_fen,
            &l.extension_fee_fen,
            &l.extension_service_fee_fen,
            &l.buyin_charge_fen,
        ] {
            a.checked()?;
        }
    }
    for (actor, cash) in &s.cash {
        let restricted = s
            .loans
            .iter()
            .filter(|l| &l.borrower == actor)
            .try_fold(z(), |sum, l| sum.plus(&l.restricted_proceeds_fen))?;
        let margin = s
            .loans
            .iter()
            .filter(|l| &l.borrower == actor)
            .try_fold(z(), |sum, l| sum.plus(&l.margin_fen))?;
        if restricted != cash.restricted.checked()? || margin != cash.margin.checked()? {
            return Err(invalid("loan cash tags do not close"));
        }
    }
    if v11_sum(s.conversions.iter().map(|c| u128::from(c.shares)))?
        != u128::from(s.committed_new_shares)
        || v11_sum(
            s.conversions
                .iter()
                .filter(|c| c.registered)
                .map(|c| u128::from(c.units)),
        )? != u128::from(s.retired_converted)
        || v11_sum(
            s.redemptions
                .iter()
                .filter(|r| r.paid)
                .map(|r| u128::from(r.units)),
        )? != u128::from(s.retired_redeemed)
    {
        return Err(invalid("cliff retirement/provenance does not close"));
    }
    for r in &s.redemptions {
        if r.gross_fen.checked()? != cfg.redemption_per_unit_fen.times(&q(u128::from(r.units)))?
            || r.tax_fee_fen.checked()?
                != cfg
                    .redemption_tax_fee_per_unit_fen
                    .times(&q(u128::from(r.units)))?
            || r.payable_at != cfg.schedule.redemption_payment_at
            || (r.paid && !r.funded)
        {
            return Err(invalid("unauthenticated redemption claim"));
        }
    }
    for c in s.cash.values() {
        for a in [
            &c.free,
            &c.restricted,
            &c.margin,
            &c.clearing,
            &c.credit_principal,
        ] {
            a.checked()?;
        }
    }
    if residuals(s)? != (0, 0, 0) {
        return Err(invalid("cliff bond/title/loan conservation"));
    }
    if !cash_total(s)?
        .checked_cmp(&cash_total(&cfg.initial)?)?
        .is_eq()
    {
        return Err(invalid("cliff immutable cash baseline"));
    }
    Ok(())
}
fn normalize(s: &mut CbCliffStateV12) -> Result<(), CbPricingError> {
    for c in s.cash.values_mut() {
        for q in [
            &mut c.free,
            &mut c.restricted,
            &mut c.margin,
            &mut c.clearing,
            &mut c.credit_principal,
        ] {
            *q = q.checked()?;
        }
    }
    for c in &mut s.conversions {
        for q in [
            &mut c.principal_fen,
            &mut c.strike_fen,
            &mut c.fractional_cash_fen,
        ] {
            *q = q.checked()?;
        }
    }
    for r in &mut s.redemptions {
        r.gross_fen = r.gross_fen.checked()?;
        r.tax_fee_fen = r.tax_fee_fen.checked()?;
    }
    for l in &mut s.loans {
        for q in [
            &mut l.restricted_proceeds_fen,
            &mut l.margin_fen,
            &mut l.extension_fee_fen,
            &mut l.extension_service_fee_fen,
            &mut l.buyin_charge_fen,
        ] {
            *q = q.checked()?;
        }
    }
    for o in &mut s.orders {
        o.limit_price_fen = o.limit_price_fen.checked()?;
    }
    for q in s.passive_loss_fen.values_mut() {
        *q = q.checked()?;
    }
    if let Some(p) = s.halt.last_matched_price_fen.as_mut() {
        *p = p.checked()?;
    }
    Ok(())
}
fn transfer(
    s: &mut CbCliffStateV12,
    from: &ActorIdV11,
    to: &ActorIdV11,
    amount: &ExactRatio,
) -> Result<(), CbPricingError> {
    if !s.cash.contains_key(to) {
        return Err(invalid("unknown cash recipient"));
    }
    let c = s
        .cash
        .get_mut(from)
        .ok_or_else(|| invalid("unknown cash payer"))?;
    if v11_ratio_cmp(&c.free, amount)?.is_lt() {
        return Err(inst_action("unfunded cliff cash transfer"));
    }
    c.free = c.free.minus(amount)?;
    let c = s.cash.get_mut(to).expect("checked recipient");
    c.free = c.free.plus(amount)?;
    Ok(())
}

fn cliff_calendar(
    regime: CbCliffRegimeV12,
) -> Result<crate::calendar::ChinaExchangeCalendar, CbPricingError> {
    match regime {
        CbCliffRegimeV12::SsePublic2022 | CbCliffRegimeV12::SsePublic2025 => {
            crate::calendar::ChinaExchangeCalendar::sse_2005_2035().map_err(CbPricingError::from)
        }
        CbCliffRegimeV12::SzsePublic2022 | CbCliffRegimeV12::SzsePublic2025 => {
            crate::calendar::ChinaExchangeCalendar::szse_2005_2035().map_err(CbPricingError::from)
        }
    }
}

struct TitleRequest<'a> {
    from: &'a ActorIdV11,
    to: &'a ActorIdV11,
    qty: u64,
    at: &'a CbCliffInstantV12,
    returning: bool,
    borrowed: bool,
    calendar: &'a crate::calendar::ChinaExchangeCalendar,
}

fn title(s: &mut CbCliffStateV12, request: &TitleRequest<'_>) -> Result<(), CbPricingError> {
    let mut indices = (0..s.share_lots.len()).collect::<Vec<_>>();
    indices.sort_by(|a, b| s.share_lots[*a].lot_id.cmp(&s.share_lots[*b].lot_id));
    let base_len = s.share_lots.len();
    let mut left = request.qty;
    let mut moved = vec![];
    for i in indices {
        let l = &mut s.share_lots[i];
        let eligible = if request.returning {
            &l.return_eligible_at
        } else {
            &l.sale_eligible_at
        };
        if &l.owner != request.from
            || l.encumbered
            || l.registered_at > *request.at
            || eligible > request.at
        {
            continue;
        }
        let take = left.min(l.shares);
        if take == 0 {
            continue;
        }
        l.shares -= take;
        left -= take;
        let mut lot = l.clone();
        lot.shares = take;
        lot.owner = request.to.clone();
        lot.beneficial_owner = request.to.clone();
        lot.lot_id = format!("{}:move:{}:{}", l.lot_id, base_len, moved.len());
        if !request.borrowed {
            let next_session = request
                .calendar
                .advance_business_days(request.at.date, 1)
                .map_err(CbPricingError::from)?;
            lot.sale_eligible_at = CbCliffInstantV12 {
                date: next_session,
                minute: 0,
                phase_order: 0,
                sequence: 0,
            };
            lot.return_eligible_at = request.at.clone();
        }
        moved.push(lot);
    }
    if left > 0 {
        return Err(inst_action(
            "insufficient eligible unencumbered share title",
        ));
    }
    s.share_lots.extend(moved);
    Ok(())
}
fn price_check(
    cfg: &CbCliffConfigV12,
    s: &CbCliffStateV12,
    n: &CbCliffNodeV12,
    p: &ExactRatio,
    bond: bool,
) -> Result<(), CbPricingError> {
    if !bond {
        return ticks(p, &cfg.rules.stock_tick_fen);
    }
    let r = &cfg.rules;
    ticks(p, &r.cb_tick_fen)?;
    let reference = n
        .reference_price_fen
        .as_ref()
        .unwrap_or(&r.reference_price_fen);
    if n.at.date != r.listing_date {
        ticks(reference, &r.cb_tick_fen)?;
        let mut low = rounded(&reference.times(&ExactRatio::new(4, 5)?)?, &r.cb_tick_fen)?;
        let mut high = rounded(&reference.times(&ExactRatio::new(6, 5)?)?, &r.cb_tick_fen)?;
        if !v11_ratio_cmp(&low, reference)?.is_lt() {
            low = reference.minus(&r.cb_tick_fen)?;
        }
        if v11_ratio_cmp(&low, &r.cb_tick_fen)?.is_lt() {
            low = r.cb_tick_fen.clone();
        }
        if !v11_ratio_cmp(&high, reference)?.is_gt() {
            high = reference.plus(&r.cb_tick_fen)?;
        }
        if v11_ratio_cmp(p, &low)?.is_lt() || v11_ratio_cmp(p, &high)?.is_gt() {
            return Err(inst_action("quote outside daily price band"));
        }
        return Ok(());
    }
    bounds(
        p,
        &r.issue_price_fen,
        (567, 1000),
        (1573, 1000),
        &r.cb_tick_fen,
    )?;
    let sz = matches!(
        r.regime,
        CbCliffRegimeV12::SzsePublic2022 | CbCliffRegimeV12::SzsePublic2025
    );
    let auction = matches!(n.phase, CbCliffPhaseV12::OpeningAuction)
        || (!sz
            && matches!(
                n.phase,
                CbCliffPhaseV12::ClosingAuction | CbCliffPhaseV12::ResumptionAuction
            ));
    if auction {
        return bounds(p, &r.issue_price_fen, (7, 10), (13, 10), &r.cb_tick_fen);
    }
    let last = s.halt.last_matched_price_fen.as_ref().unwrap_or(reference);
    if sz {
        return bounds(p, last, (9, 10), (11, 10), &r.cb_tick_fen);
    }
    let mut bid = None;
    let mut ask = None;
    for quote in n
        .quotes
        .iter()
        .filter(|x| x.bond && x.from <= n.at && x.through >= n.at)
    {
        let dest = if quote.ask { &mut ask } else { &mut bid };
        if dest.as_ref().is_none_or(|x| {
            v11_ratio_cmp(&quote.price_fen, x)
                .is_ok_and(|o| if quote.ask { o.is_lt() } else { o.is_gt() })
        }) {
            *dest = Some(quote.price_fen.clone());
        }
    }
    let bid = bid.unwrap_or_else(|| {
        ask.as_ref()
            .filter(|a| v11_ratio_cmp(a, last).is_ok_and(|o| o.is_lt()))
            .unwrap_or(last)
            .clone()
    });
    let ask = ask.unwrap_or_else(|| {
        if v11_ratio_cmp(&bid, last).is_ok_and(|o| o.is_gt()) {
            bid.clone()
        } else {
            last.clone()
        }
    });
    let low = bid.times(&ExactRatio::new(9, 10)?)?;
    let high = ask.times(&ExactRatio::new(11, 10)?)?;
    if v11_ratio_cmp(p, &low)?.is_lt() || v11_ratio_cmp(p, &high)?.is_gt() {
        return Err(inst_action("SSE dynamic valid-order band"));
    }
    bounds(
        p,
        &bid.plus(&ask)?.times(&ExactRatio::new(1, 2)?)?,
        (7, 10),
        (13, 10),
        &r.cb_tick_fen,
    )
}
fn halt(
    c: &ResolvedConvertibleBond,
    cfg: &CbCliffConfigV12,
    s: &mut CbCliffStateV12,
    n: &CbCliffNodeV12,
    p: &ExactRatio,
) -> Result<(), CbPricingError> {
    s.halt.last_matched_price_fen = Some(p.checked()?);
    if n.at.date != cfg.rules.listing_date {
        return Ok(());
    }
    let r = div(p, &cfg.rules.issue_price_fen)?;
    let hit = [
        !v11_ratio_cmp(&r, &ExactRatio::new(6, 5)?)?.is_lt(),
        !v11_ratio_cmp(&r, &ExactRatio::new(4, 5)?)?.is_gt(),
        !v11_ratio_cmp(&r, &ExactRatio::new(13, 10)?)?.is_lt(),
        !v11_ratio_cmp(&r, &ExactRatio::new(7, 10)?)?.is_gt(),
    ];
    let flags = [s.halt.up20, s.halt.down20, s.halt.up30, s.halt.down30];
    let twenty = (hit[0] && !flags[0]) || (hit[1] && !flags[1]);
    let thirty = (hit[2] && !flags[2]) || (hit[3] && !flags[3]);
    s.halt.up20 |= hit[0];
    s.halt.down20 |= hit[1];
    s.halt.up30 |= hit[2];
    s.halt.down30 |= hit[3];
    if (twenty || thirty) && n.at.minute < 897 {
        let resume = if let Some(t) = &n.announced_resume_at {
            t.clone()
        } else {
            if !cfg.rules.deterministic_halts
                || (!thirty && n.at.minute < 690 && n.at.minute + 30 > 690)
            {
                return Err(v11_tail(
                    "first-day halt needs resolved exchange/lunch instruction",
                ));
            }
            CbCliffInstantV12 {
                minute: if thirty {
                    897
                } else {
                    (n.at.minute + 30).min(897)
                },
                phase_order: 0,
                sequence: 0,
                ..n.at.clone()
            }
        };
        if resume <= n.at
            || resume.date != n.at.date
            || resume.minute > 897
            || lunch(c, resume.minute)
        {
            return Err(invalid("invalid announced halt resumption"));
        }
        s.halt.stopped_at = Some(n.at.clone());
        s.halt.resume_at = Some(resume);
        s.halt.reason = Some(if thirty { "30%" } else { "20%" }.into());
        s.halt.phase = CbCliffPhaseV12::TemporaryHalt;
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
fn fill(
    c: &ResolvedConvertibleBond,
    cfg: &CbCliffConfigV12,
    s: &mut CbCliffStateV12,
    n: &CbCliffNodeV12,
    actor: &ActorIdV11,
    id: &str,
    units: u64,
    forced: bool,
) -> Result<(), CbPricingError> {
    fill_inner(c, cfg, s, n, actor, id, units, forced, None)
}

#[allow(clippy::too_many_arguments)]
fn fill_inner(
    c: &ResolvedConvertibleBond,
    cfg: &CbCliffConfigV12,
    s: &mut CbCliffStateV12,
    n: &CbCliffNodeV12,
    actor: &ActorIdV11,
    id: &str,
    units: u64,
    forced: bool,
    forced_loan_id: Option<&str>,
) -> Result<(), CbPricingError> {
    let quote = n
        .quotes
        .iter()
        .find(|x| x.quote_id == id)
        .ok_or_else(|| invalid("unknown executable quote"))?;
    let used = s.quote_filled.get(id).copied().unwrap_or(0);
    if actor == &quote.counterparty
        || units == 0
        || units > quote.depth.saturating_sub(used)
        || quote.from > n.at
        || quote.through < n.at
        || !n.cash_open
        || !n.securities_open
        || (quote.bond
            && (!n.bond_trading
                || n.at > cfg.schedule.last_trade_at
                || s.halt.resume_at.as_ref().is_some_and(|t| t > &n.at)))
        || (!quote.bond && !n.stock_trading)
    {
        return Err(inst_action("closed/exhausted executable quote"));
    }
    if quote.bond {
        let time_ok = match n.phase {
            CbCliffPhaseV12::OpeningAuction => (555..=565).contains(&n.at.minute),
            CbCliffPhaseV12::Continuous => {
                (570..=690).contains(&n.at.minute) || (780..897).contains(&n.at.minute)
            }
            CbCliffPhaseV12::ResumptionAuction => {
                (570..=900).contains(&n.at.minute) && !lunch(c, n.at.minute)
            }
            CbCliffPhaseV12::ClosingAuction => (897..=900).contains(&n.at.minute),
            CbCliffPhaseV12::PostCloseSettlement => (905..=930).contains(&n.at.minute),
            _ => false,
        };
        if !time_ok {
            return Err(inst_action(
                "CB match outside its resolved matching session",
            ));
        }
    }
    price_check(cfg, s, n, &quote.price_fen, quote.bond)?;
    let (buyer, seller) = if quote.ask {
        (actor, &quote.counterparty)
    } else {
        (&quote.counterparty, actor)
    };
    let held = s.active_units.get(seller).copied().unwrap_or(0);
    if quote.bond
        && (units > 1_000_000
            || ((quote.ask && !units.is_multiple_of(cfg.rules.bond_buy_lot))
                || (!quote.ask
                    && !units.is_multiple_of(cfg.rules.bond_buy_lot)
                    && !(cfg.rules.odd_lot_sale && units == held))))
    {
        return Err(inst_action("invalid bond lot/odd-lot sale"));
    }
    let amount = quote.price_fen.times(&q(u128::from(units)))?;
    if forced {
        let loan_id = forced_loan_id
            .ok_or_else(|| invalid("compulsory buy-in must identify the due loan"))?;
        let loan_index = s
            .loans
            .iter()
            .position(|l| l.loan_id == loan_id && l.borrower == *actor)
            .ok_or_else(|| invalid("compulsory buy-in loan is not live"))?;
        let restricted_take = {
            let loan = &s.loans[loan_index];
            if v11_ratio_cmp(&loan.restricted_proceeds_fen, &amount)?.is_lt() {
                loan.restricted_proceeds_fen.clone()
            } else {
                amount.clone()
            }
        };
        let free_needed = amount.minus(&restricted_take)?;
        let account = s
            .cash
            .get_mut(actor)
            .ok_or_else(|| invalid("unknown buy-in actor"))?;
        if v11_ratio_cmp(&account.free, &free_needed)?.is_lt() {
            return Err(inst_action("compulsory buy-in lacks borrower free cash"));
        }
        account.restricted = account.restricted.minus(&restricted_take)?;
        account.free = account.free.plus(&restricted_take)?;
        s.loans[loan_index].restricted_proceeds_fen = s.loans[loan_index]
            .restricted_proceeds_fen
            .minus(&restricted_take)?;
    }
    transfer(s, buyer, seller, &amount)?;
    if quote.bond {
        if held < units {
            return Err(inst_action("bond units already sold or converted"));
        }
        s.active_units.insert(seller.clone(), held - units);
        let b = s.active_units.entry(buyer.clone()).or_default();
        *b = b.checked_add(units).ok_or_else(v11_numeric)?;
        halt(c, cfg, s, n, &quote.price_fen)?;
    } else {
        let calendar = cliff_calendar(cfg.rules.regime)?;
        let loan_titles = |state: &CbCliffStateV12| {
            let mut quantities = BTreeMap::<String, u64>::new();
            for lot in &state.share_lots {
                if lot.owner == *seller && lot.source.starts_with("loan:") {
                    let q = quantities.entry(lot.source.clone()).or_default();
                    *q = q.checked_add(lot.shares).ok_or_else(v11_numeric)?;
                }
            }
            Ok::<_, CbPricingError>(quantities)
        };
        let before_titles = loan_titles(s)?;
        title(
            s,
            &TitleRequest {
                from: seller,
                to: buyer,
                qty: units,
                at: &n.at,
                returning: false,
                borrowed: false,
                calendar: &calendar,
            },
        )?;
        let after_titles = loan_titles(s)?;
        for (source, before) in before_titles {
            let consumed = before
                .checked_sub(after_titles.get(&source).copied().unwrap_or(0))
                .ok_or_else(|| invalid("loan title increased during sale"))?;
            if consumed == 0 {
                continue;
            }
            let loan_id = source.strip_prefix("loan:").expect("filtered loan source");
            let loan = s
                .loans
                .iter_mut()
                .find(|loan| loan.loan_id == loan_id && &loan.borrower == seller)
                .ok_or_else(|| invalid("sold loan title lacks its loan"))?;
            let restricted = quote.price_fen.times(&q(u128::from(consumed)))?;
            let cash = s.cash.get_mut(seller).expect("validated seller");
            cash.free = cash.free.minus(&restricted)?;
            cash.restricted = cash.restricted.plus(&restricted)?;
            loan.restricted_proceeds_fen = loan.restricted_proceeds_fen.plus(&restricted)?;
        }
    }
    s.quote_filled
        .insert(id.into(), used.checked_add(units).ok_or_else(v11_numeric)?);
    Ok(())
}
fn settle(
    cfg: &CbCliffConfigV12,
    s: &mut CbCliffStateV12,
    n: &CbCliffNodeV12,
) -> Result<(), CbPricingError> {
    for i in 0..s.conversions.len() {
        let c = s.conversions[i].clone();
        if !c.cash_paid && n.cash_open && c.registration_at <= n.at {
            transfer(s, &cfg.issuer, &c.owner, &c.fractional_cash_fen)?;
            s.conversions[i].cash_paid = true;
        }
        if !c.registered && n.securities_open && c.registration_at <= n.at {
            s.share_lots.push(CbCliffShareLotV12 {
                lot_id: format!("conversion:{}", c.election_id),
                owner: c.owner.clone(),
                beneficial_owner: c.owner,
                shares: c.shares,
                source: c.election_id,
                registered_at: n.at.clone(),
                sale_eligible_at: c.sale_eligible_at.max(n.at.clone()),
                return_eligible_at: c.return_eligible_at.max(n.at.clone()),
                encumbered: false,
            });
            s.retired_converted = s
                .retired_converted
                .checked_add(c.units)
                .ok_or_else(v11_numeric)?;
            s.conversions[i].registered = true;
        }
    }
    if n.at >= cfg.schedule.cash_funding_at
        && s.processed_events.contains("record")
        && !s.processed_events.contains("redemption-funded")
    {
        let amount = s
            .redemptions
            .iter()
            .filter(|r| !r.paid)
            .try_fold(z(), |a, r| a.plus(&r.gross_fen))?;
        if !n.cash_open && amount.numerator > 0 {
            return Err(v11_tail("redemption funding requires open cash"));
        }
        let issuer = s
            .cash
            .get_mut(&cfg.issuer)
            .ok_or_else(|| invalid("missing issuer account"))?;
        if v11_ratio_cmp(&issuer.free, &amount)?.is_lt() {
            return Err(v11_tail("unfunded redemption"));
        }
        issuer.free = issuer.free.minus(&amount)?;
        issuer.clearing = issuer.clearing.plus(&amount)?;
        for r in &mut s.redemptions {
            r.funded = true;
        }
        s.processed_events.insert("redemption-funded".into());
    }
    for i in 0..s.redemptions.len() {
        let r = s.redemptions[i].clone();
        if r.paid || r.payable_at > n.at {
            continue;
        }
        if !n.cash_open || !r.funded {
            return Err(v11_tail("unsettled redemption payment"));
        }
        let issuer = s.cash.get_mut(&cfg.issuer).expect("checked issuer");
        issuer.clearing = issuer.clearing.minus(&r.gross_fen)?;
        issuer.free = issuer.free.plus(&r.gross_fen)?;
        transfer(
            s,
            &cfg.issuer,
            &r.owner,
            &r.gross_fen.minus(&r.tax_fee_fen)?,
        )?;
        transfer(s, &cfg.issuer, &cfg.fee_recipient, &r.tax_fee_fen)?;
        s.redemptions[i].paid = true;
        s.retired_redeemed = s
            .retired_redeemed
            .checked_add(r.units)
            .ok_or_else(v11_numeric)?;
    }
    Ok(())
}
fn enter(
    c: &ResolvedConvertibleBond,
    cfg: &CbCliffConfigV12,
    input: &CbCliffStateV12,
    n: &CbCliffNodeV12,
) -> Result<CbCliffStateV12, CbPricingError> {
    check(c, cfg, input)?;
    node_check(cfg, n)?;
    if n.announced_resume_at
        .as_ref()
        .is_some_and(|t| lunch(c, t.minute))
    {
        return Err(invalid("resumption inside resolved lunch break"));
    }
    if input.last_at.as_ref().is_some_and(|t| t >= &n.at)
        || n.at.date < c.valuation_date
        || ((n.cash_open
            || n.securities_open
            || n.bond_trading
            || n.stock_trading
            || n.conversion_open)
            && !c.calendar.is_business_day(n.at.date)?)
    {
        return Err(invalid("invalid cliff clock/capability"));
    }
    if !c.spec.spec.coupons.is_empty()
        || !c.spec.spec.corporate_actions.is_empty()
        || !c.spec.spec.resets.is_empty()
        || c.spec.spec.make_whole.is_some()
    {
        return Err(v11_tail(
            "cliff requires resolved constant-principal/strike cash terms",
        ));
    }
    let sse = matches!(
        cfg.rules.regime,
        CbCliffRegimeV12::SsePublic2022 | CbCliffRegimeV12::SsePublic2025
    );
    if c.spec.spec.currency != crate::Currency::Cny
        || c.spec.spec.venue
            != if sse {
                crate::Venue::Sse
            } else {
                crate::Venue::Szse
            }
        || cfg.principal_per_unit_fen.checked()? != q(10000)
        || c.spec.spec.instrument_class != InstrumentClass::PublicOffering
        || inst_decimal(c.spec.spec.face_per_unit)?.times(&q(100))?
            != cfg.principal_per_unit_fen.checked()?
        || inst_decimal(c.spec.spec.conversion.initial_price)?.times(&q(100))?
            != cfg.strike_fen.checked()?
    {
        return Err(invalid("cliff contract principal/strike/class mismatch"));
    }
    let built = build_cb_redemption_cliff_schedule_v12(
        &c.calendar,
        &cfg.rules,
        cfg.schedule.record_at.clone(),
        cfg.schedule.cash_funding_at.clone(),
        cfg.schedule.redemption_payment_at.clone(),
    )?;
    if built != cfg.schedule {
        return Err(invalid("cliff schedule does not match exchange sessions"));
    }
    let mut s = input.clone();
    normalize(&mut s)?;
    if s.halt.session_date != n.at.date {
        s.halt = CbCliffHaltStateV12 {
            session_date: n.at.date,
            up20: false,
            down20: false,
            up30: false,
            down30: false,
            reason: None,
            stopped_at: None,
            resume_at: None,
            phase: n.phase,
            last_matched_price_fen: None,
        };
    } else if s.halt.resume_at.is_some()
        && let Some(at) = &n.announced_resume_at
    {
        instant(at)?;
        if at.date != n.at.date
            || at.minute > 897
            || s.halt.stopped_at.as_ref().is_some_and(|stop| at < stop)
        {
            return Err(invalid("invalid updated exchange resumption"));
        }
        s.halt.resume_at = Some(at.clone());
    }
    if s.halt.resume_at.as_ref().is_some_and(|t| t <= &n.at) {
        s.halt.resume_at = None;
        s.halt.reason = None;
        s.halt.phase = n.phase;
    }
    settle(cfg, &mut s, n)?;
    for p in &cfg.passive_blocks {
        if p.election_at.as_ref() == Some(&n.at) {
            act(
                c,
                cfg,
                &mut s,
                n,
                &p.owner,
                &CbCliffActionV12::Convert {
                    election_id: format!("passive:{}", p.owner.0),
                    units: p.units,
                },
            )?;
        }
    }
    Ok(s)
}
fn return_loan(
    s: &mut CbCliffStateV12,
    n: &CbCliffNodeV12,
    i: usize,
    shares: u64,
    regime: CbCliffRegimeV12,
) -> Result<(), CbPricingError> {
    return_loan_release(s, n, i, shares, None, regime)
}
fn return_loan_release(
    s: &mut CbCliffStateV12,
    n: &CbCliffNodeV12,
    i: usize,
    shares: u64,
    proceeds_release: Option<ExactRatio>,
    regime: CbCliffRegimeV12,
) -> Result<(), CbPricingError> {
    let l = s.loans[i].clone();
    let left = l.shares - l.returned;
    if !n.securities_open
        || !n.cash_open
        || n.at < l.earliest_return
        || shares == 0
        || shares > left
    {
        return Err(inst_action("unavailable loan return"));
    }
    let calendar = cliff_calendar(regime)?;
    title(
        s,
        &TitleRequest {
            from: &l.borrower,
            to: &l.lender,
            qty: shares,
            at: &n.at,
            returning: true,
            borrowed: true,
            calendar: &calendar,
        },
    )?;
    let f = ExactRatio::new(u128::from(shares), u128::from(left))?;
    let r = proceeds_release.unwrap_or(l.restricted_proceeds_fen.times(&f)?);
    let m = l.margin_fen.times(&f)?;
    let a = s.cash.get_mut(&l.borrower).expect("validated borrower");
    a.restricted = a.restricted.minus(&r)?;
    a.margin = a.margin.minus(&m)?;
    a.free = a.free.plus(&r)?.plus(&m)?;
    s.loans[i].restricted_proceeds_fen = l.restricted_proceeds_fen.minus(&r)?;
    s.loans[i].margin_fen = l.margin_fen.minus(&m)?;
    s.loans[i].returned += shares;
    Ok(())
}
fn loan_charge(
    s: &mut CbCliffStateV12,
    i: usize,
    amount: &ExactRatio,
    recipient: &ActorIdV11,
) -> Result<(), CbPricingError> {
    let borrower = s.loans[i].borrower.clone();
    let free = s.cash[&borrower].free.clone();
    if v11_ratio_cmp(&free, amount)?.is_lt() {
        let needed = amount.minus(&free)?;
        if v11_ratio_cmp(&s.loans[i].restricted_proceeds_fen, &needed)?.is_lt() {
            return Err(inst_action("unfunded contractual loan charge"));
        }
        s.loans[i].restricted_proceeds_fen = s.loans[i].restricted_proceeds_fen.minus(&needed)?;
        let account = s.cash.get_mut(&borrower).expect("checked borrower");
        account.restricted = account.restricted.minus(&needed)?;
        account.free = account.free.plus(&needed)?;
    }
    transfer(s, &borrower, recipient, amount)
}
fn act(
    c: &ResolvedConvertibleBond,
    cfg: &CbCliffConfigV12,
    s: &mut CbCliffStateV12,
    n: &CbCliffNodeV12,
    a: &ActorIdV11,
    action: &CbCliffActionV12,
) -> Result<(), CbPricingError> {
    if !s.cash.contains_key(a) {
        return Err(invalid("unknown cliff actor"));
    }
    match action {
        CbCliffActionV12::Wait => {}
        CbCliffActionV12::HitQuote { quote_id, units } => {
            fill(c, cfg, s, n, a, quote_id, *units, false)?
        }
        CbCliffActionV12::SubmitOrder(o) => {
            if &o.actor != a
                || o.submitted_at != n.at
                || o.cancelled
                || o.remaining != o.units
                || s.orders.iter().any(|x| x.order_id == o.order_id)
            {
                return Err(inst_action("invalid/duplicate IOC order"));
            }
            let quote = n
                .quotes
                .iter()
                .find(|x| x.quote_id == o.quote_id)
                .ok_or_else(|| invalid("unknown IOC quote"))?;
            if quote.bond != o.bond || quote.ask != o.buy {
                return Err(inst_action("IOC side/asset mismatch"));
            }
            price_check(cfg, s, n, &o.limit_price_fen, o.bond)?;
            let held = s.active_units.get(a).copied().unwrap_or(0);
            if o.units == 0
                || (o.bond
                    && (o.units > 1_000_000
                        || (o.units % cfg.rules.bond_buy_lot != 0
                            && !(!o.buy && cfg.rules.odd_lot_sale && o.units == held))))
            {
                return Err(inst_action("invalid IOC admission lot"));
            }
            let cmp = v11_ratio_cmp(&quote.price_fen, &o.limit_price_fen)?;
            let marketable = !((o.buy && cmp.is_gt()) || (!o.buy && cmp.is_lt()));
            let available = quote
                .depth
                .saturating_sub(s.quote_filled.get(&o.quote_id).copied().unwrap_or(0));
            let mut exec_units = if marketable {
                o.units.min(available)
            } else {
                0
            };
            if o.bond && !(cfg.rules.odd_lot_sale && !o.buy && exec_units == held) {
                exec_units -= exec_units % cfg.rules.bond_buy_lot;
            }
            if exec_units > 0 {
                fill(c, cfg, s, n, a, &o.quote_id, exec_units, false)?;
            }
            let mut done = o.clone();
            // A cancelled IOC retains its unfilled quantity; it is never a live order.
            done.remaining = o.units - exec_units;
            done.cancelled = done.remaining > 0;
            s.orders.push(done);
        }
        CbCliffActionV12::BuyToReturnLoan {
            loan_id,
            quote_id,
            shares,
        } => {
            let i = s
                .loans
                .iter()
                .position(|l| &l.loan_id == loan_id)
                .ok_or_else(|| invalid("unknown buy-to-return loan"))?;
            let l = s.loans[i].clone();
            let quote = n
                .quotes
                .iter()
                .find(|q| &q.quote_id == quote_id)
                .ok_or_else(|| invalid("unknown buy-to-return quote"))?;
            if &l.borrower != a
                || *shares == 0
                || *shares > l.shares - l.returned
                || n.at < l.earliest_return
                || quote.bond
                || !quote.ask
            {
                return Err(inst_action("unavailable loan-bound buy-to-return"));
            }
            let amount = quote.price_fen.times(&q(u128::from(*shares)))?;
            let take = if v11_ratio_cmp(&amount, &l.restricted_proceeds_fen)?.is_lt() {
                amount
            } else {
                l.restricted_proceeds_fen.clone()
            };
            let cash = s.cash.get_mut(a).expect("validated borrower");
            cash.restricted = cash.restricted.minus(&take)?;
            cash.free = cash.free.plus(&take)?;
            s.loans[i].restricted_proceeds_fen = l.restricted_proceeds_fen.minus(&take)?;
            fill(c, cfg, s, n, a, quote_id, *shares, false)?;
            let allocation = l.restricted_proceeds_fen.times(&ExactRatio::new(
                u128::from(*shares),
                u128::from(l.shares - l.returned),
            )?)?;
            let release = if v11_ratio_cmp(&allocation, &take)?.is_gt() {
                allocation.minus(&take)?
            } else {
                z()
            };
            return_loan_release(s, n, i, *shares, Some(release), cfg.rules.regime)?;
        }
        CbCliffActionV12::CancelOrder { .. } => {
            return Err(inst_action("IOC order has no live cancellation"));
        }
        CbCliffActionV12::CancelConversion { .. } => {
            return Err(inst_action(
                "accepted conversion is irrevocable in public-CB profile",
            ));
        }
        CbCliffActionV12::Convert { election_id, units } => {
            let held = s.active_units.get(a).copied().unwrap_or(0);
            if !n.conversion_open
                || n.at > cfg.schedule.last_conversion_at
                || !c.conversion_is_available(n.at.date)
                || *units == 0
                || *units > held
                || units % cfg.rules.conversion_lot != 0
                || u128::from(*units)
                    < v11_ceil(&inst_decimal(
                        c.spec
                            .spec
                            .conversion
                            .minimum_units
                            .max(c.spec.spec.conversion_settlement.minimum_units),
                    )?)?
                || election_id.is_empty()
                || s.conversions.iter().any(|x| &x.election_id == election_id)
            {
                return Err(inst_action("unavailable conversion election"));
            }
            let (reg, sale, ret) = conversion_clocks(c, cfg, &n.at)?;
            let principal = cfg.principal_per_unit_fen.times(&q(u128::from(*units)))?;
            let shares = u64::try_from(div(&principal, &cfg.strike_fen)?.floor()?)
                .map_err(|_| v11_numeric())?;
            let remainder = principal.minus(&cfg.strike_fen.times(&q(u128::from(shares)))?)?;
            s.active_units.insert(a.clone(), held - units);
            s.committed_new_shares = s
                .committed_new_shares
                .checked_add(shares)
                .ok_or_else(v11_numeric)?;
            s.conversions.push(CbCliffConversionV12 {
                election_id: election_id.clone(),
                owner: a.clone(),
                units: *units,
                principal_fen: principal,
                strike_fen: cfg.strike_fen.checked()?,
                shares,
                fractional_cash_fen: remainder,
                accepted_at: n.at.clone(),
                registration_at: reg.clone(),
                sale_eligible_at: sale.clone(),
                return_eligible_at: ret.clone(),
                registered: false,
                cash_paid: false,
            });
        }
        CbCliffActionV12::Borrow { loan_id } => {
            let l = cfg
                .loan_offers
                .iter()
                .find(|x| &x.loan_id == loan_id)
                .ok_or_else(|| invalid("unknown funded loan offer"))?;
            if &l.borrower != a
                || s.loans.iter().any(|x| &x.loan_id == loan_id)
                || l.returned != 0
                || l.restricted_proceeds_fen.numerator != 0
                || l.margin_fen.numerator != 0
                || n.at > l.maturity_at
                || !n.securities_open
            {
                return Err(inst_action("unavailable stock loan offer"));
            }
            let csf = matches!(l.source, CbLenderSource::CsfTransfer);
            if (csf
                && (!cfg.rules.allow_historical_csf
                    || n.at.date >= Date::from_ymd(2024, 7, 11).expect("valid suspension date")))
                || (!csf && !cfg.rules.allow_broker_inventory)
            {
                return Err(inst_action("stock-loan source suspended"));
            }
            let before_lots = s.share_lots.len();
            let calendar = cliff_calendar(cfg.rules.regime)?;
            title(
                s,
                &TitleRequest {
                    from: &l.lender,
                    to: a,
                    qty: l.shares,
                    at: &n.at,
                    returning: false,
                    borrowed: true,
                    calendar: &calendar,
                },
            )?;
            for lot in &mut s.share_lots[before_lots..] {
                lot.source = format!("loan:{loan_id}");
            }
            s.loans.push(l.clone());
        }
        CbCliffActionV12::Recall { loan_id } | CbCliffActionV12::Extend { loan_id } => {
            let i = s
                .loans
                .iter()
                .position(|x| &x.loan_id == loan_id)
                .ok_or_else(|| invalid("unknown loan"))?;
            let l = s.loans[i].clone();
            if &l.lender != a || l.decision_at != n.at || l.recalled || l.extended {
                return Err(inst_action("unavailable recall/extension"));
            }
            if matches!(action, CbCliffActionV12::Recall { .. }) {
                s.loans[i].maturity_at = l.recall_due;
                s.loans[i].recalled = true;
            } else {
                if !n.cash_open {
                    return Err(inst_action("closed extension fee settlement"));
                }
                loan_charge(s, i, &l.extension_fee_fen, &l.lender)?;
                transfer(s, &l.lender, &l.service_actor, &l.extension_service_fee_fen)?;
                s.loans[i].maturity_at = l.extension_due;
                s.loans[i].extended = true;
            }
        }
        CbCliffActionV12::Return { loan_id, shares } => {
            let i = s
                .loans
                .iter()
                .position(|x| &x.loan_id == loan_id && &x.borrower == a)
                .ok_or_else(|| inst_action("unknown borrower loan"))?;
            return_loan(s, n, i, *shares, cfg.rules.regime)?;
        }
        CbCliffActionV12::PostMargin {
            loan_id,
            amount_fen,
        } => {
            let i = s
                .loans
                .iter()
                .position(|x| &x.loan_id == loan_id && &x.borrower == a && x.returned < x.shares)
                .ok_or_else(|| inst_action("unknown margin loan"))?;
            if !n.cash_open {
                return Err(inst_action("closed margin settlement"));
            }
            let cash = s.cash.get_mut(a).expect("checked actor");
            cash.free = cash.free.minus(amount_fen)?;
            cash.margin = cash.margin.plus(amount_fen)?;
            s.loans[i].margin_fen = s.loans[i].margin_fen.plus(amount_fen)?;
        }
        CbCliffActionV12::DrawCredit { amount_fen }
        | CbCliffActionV12::RepayCredit { amount_fen } => {
            if !n.cash_open {
                return Err(inst_action("closed credit settlement"));
            }
            let (lender, limit) = cfg
                .credit_lines
                .get(a)
                .ok_or_else(|| inst_action("no funded credit line"))?;
            let debt = s.cash[a].credit_principal.clone();
            let new = if matches!(action, CbCliffActionV12::DrawCredit { .. }) {
                let new = debt.plus(amount_fen)?;
                if v11_ratio_cmp(&new, limit)?.is_gt() {
                    return Err(inst_action("credit limit exceeded"));
                }
                transfer(s, lender, a, amount_fen)?;
                new
            } else {
                let new = debt.minus(amount_fen)?;
                transfer(s, a, lender, amount_fen)?;
                new
            };
            s.cash.get_mut(a).expect("checked actor").credit_principal = new;
        }
    }
    Ok(())
}
fn finish(
    c: &ResolvedConvertibleBond,
    cfg: &CbCliffConfigV12,
    input: &CbCliffStateV12,
    n: &CbCliffNodeV12,
) -> Result<CbCliffStateV12, CbPricingError> {
    let mut s = input.clone();
    if n.at >= cfg.schedule.record_at && !s.processed_events.contains("record") {
        if n.at != cfg.schedule.record_at {
            return Err(v11_tail("skipped redemption ownership record"));
        }
        for (a, units) in std::mem::take(&mut s.active_units) {
            if units == 0 {
                continue;
            }
            let gross = cfg.redemption_per_unit_fen.times(&q(u128::from(units)))?;
            if cfg.passive_blocks.iter().any(|p| p.owner == a) {
                let principal = cfg.principal_per_unit_fen.times(&q(u128::from(units)))?;
                let shares = div(&principal, &cfg.strike_fen)?.floor()?;
                let conversion = n
                    .stock_mark_fen
                    .times(&q(shares))?
                    .plus(&principal.minus(&cfg.strike_fen.times(&q(shares))?)?)?;
                s.passive_loss_fen.insert(
                    a.clone(),
                    if v11_ratio_cmp(&conversion, &gross)?.is_gt() {
                        conversion.minus(&gross)?
                    } else {
                        z()
                    },
                );
            }
            s.redemptions.push(CbCliffRedemptionClaimV12 {
                claim_id: format!("redemption:{}", a.0),
                owner: a,
                units,
                gross_fen: gross,
                tax_fee_fen: cfg
                    .redemption_tax_fee_per_unit_fen
                    .times(&q(u128::from(units)))?,
                payable_at: cfg.schedule.redemption_payment_at.clone(),
                funded: false,
                paid: false,
            });
        }
        s.processed_events.insert("record".into());
    }
    settle(cfg, &mut s, n)?;
    for i in 0..s.loans.len() {
        let l = s.loans[i].clone();
        if l.returned == l.shares || l.maturity_at > n.at {
            continue;
        }
        let qty = l.shares - l.returned;
        let mut attempt = s.clone();
        if return_loan(&mut attempt, n, i, qty, cfg.rules.regime).is_ok() {
            s = attempt;
            continue;
        }
        let id = n
            .buyin_quote_id
            .as_deref()
            .ok_or_else(|| v11_tail("due stock loan lacks funded buy-in continuation"))?;
        let quote = n
            .quotes
            .iter()
            .find(|q| q.quote_id == id)
            .ok_or_else(|| invalid("unknown buy-in book"))?;
        if quote.bond || !quote.ask {
            return Err(invalid("buy-in requires stock ask"));
        }
        fill_inner(
            c,
            cfg,
            &mut s,
            n,
            &l.borrower,
            id,
            qty,
            true,
            Some(&l.loan_id),
        )
        .map_err(|_| v11_tail("unfunded/exhausted mandatory buy-in"))?;
        return_loan(&mut s, n, i, qty, cfg.rules.regime)
            .map_err(|_| v11_tail("buy-in title cannot meet return"))?;
        transfer(&mut s, &l.borrower, &l.service_actor, &l.buyin_charge_fen)
            .map_err(|_| v11_tail("unfunded buy-in charge"))?;
        s.loans[i].forced_buyin = true;
    }
    s.last_at = Some(n.at.clone());
    normalize(&mut s)?;
    check(c, cfg, &s)?;
    if !cash_total(&s)?.checked_cmp(&cash_total(input)?)?.is_eq() {
        return Err(invalid("cliff committed-node cash conservation"));
    }
    Ok(s)
}
pub fn advance_cb_redemption_cliff_state_v12(
    c: &ResolvedConvertibleBond,
    cfg: &CbCliffConfigV12,
    input: &CbCliffStateV12,
    n: &CbCliffNodeV12,
    choices: &[(ActorIdV11, CbCliffActionV12)],
) -> Result<CbCliffTransitionV12, CbPricingError> {
    let before = cash_total(input)?;
    let mut s = enter(c, cfg, input, n)?;
    for (a, action) in choices {
        if !cfg.actors.contains(a) {
            return Err(invalid("passive/unadmitted cliff decision actor"));
        }
        act(c, cfg, &mut s, n, a, action)?;
    }
    let state = finish(c, cfg, &s, n)?;
    let cash_residual_fen = cv(&cash_total(&state)?)?.checked_sub(&cv(&before)?)?;
    let (title_residual, bond_residual, loan_residual) = residuals(&state)?;
    if cash_residual_fen.numerator != 0 {
        return Err(invalid("cliff cash conservation"));
    }
    Ok(CbCliffTransitionV12 {
        passive_loss_fen: state.passive_loss_fen.clone(),
        state,
        cash_residual_fen,
        title_residual,
        bond_residual,
        loan_residual,
    })
}
struct CliffGame<'a> {
    c: &'a ResolvedConvertibleBond,
    cfg: &'a CbCliffConfigV12,
    nodes: &'a [CbCliffNodeV12],
    ats: Vec<InstitutionalInstant>,
}
impl V11Game for CliffGame<'_> {
    type State = CbCliffStateV12;
    fn initial(&self) -> Self::State {
        self.cfg.initial.clone()
    }
    fn len(&self) -> usize {
        self.nodes.len()
    }
    fn at(&self, n: usize) -> &InstitutionalInstant {
        &self.ats[n]
    }
    fn edges(&self, n: usize) -> &[ExactEdgeV11] {
        &self.nodes[n].successors
    }
    fn stages(&self, n: usize) -> usize {
        self.nodes[n].stages.len()
    }
    fn menu(&self, n: usize, k: usize) -> (&ActorIdV11, Vec<&str>) {
        let s = &self.nodes[n].stages[k];
        (&s.actor, s.actions.iter().map(|a| a.0.as_str()).collect())
    }
    fn enter(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        enter(self.c, self.cfg, s, &self.nodes[n])
    }
    fn action(
        &self,
        s: &Self::State,
        n: usize,
        k: usize,
        a: usize,
    ) -> Result<Self::State, CbPricingError> {
        let mut s = s.clone();
        let stage = &self.nodes[n].stages[k];
        act(
            self.c,
            self.cfg,
            &mut s,
            &self.nodes[n],
            &stage.actor,
            &stage.actions[a].1,
        )?;
        Ok(s)
    }
    fn finish(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        finish(self.c, self.cfg, s, &self.nodes[n])
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        self.cfg
            .actors
            .iter()
            .chain(self.cfg.initial.cash.keys())
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }
    fn terminal(&self, s: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        if s.active_units.values().any(|q| *q > 0)
            || s.conversions.iter().any(|c| !c.registered || !c.cash_paid)
            || s.redemptions.iter().any(|r| !r.paid)
            || s.loans.iter().any(|l| l.returned < l.shares || l.defaulted)
            || s.cash.values().any(|a| {
                a.credit_principal.numerator > 0
                    || a.margin.numerator > 0
                    || a.restricted.numerator > 0
                    || a.clearing.numerator > 0
            })
            || s.orders.iter().any(|o| o.remaining > 0 && !o.cancelled)
            || !s.unresolved.is_empty()
        {
            return Err(v11_tail("unresolved cliff cash/title/loan/default tail"));
        }
        let mut v = s
            .cash
            .iter()
            .map(|(a, c)| Ok((a.clone(), cv(&c.free)?)))
            .collect::<Result<V11Values, CbPricingError>>()?;
        for l in &s.share_lots {
            if l.shares > 0 && (l.encumbered || l.registered_at > self.nodes[n].at) {
                return Err(v11_tail("unvalued cliff title"));
            }
            let value = self.nodes[n]
                .stock_mark_fen
                .times(&q(u128::from(l.shares)))?;
            let old = v
                .get(&l.beneficial_owner)
                .ok_or_else(|| invalid("missing title owner"))?;
            v.insert(l.beneficial_owner.clone(), old.checked_add(&cv(&value)?)?);
        }
        Ok(v)
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        node_check(self.cfg, &self.nodes[n])
    }
}
fn node_check(cfg: &CbCliffConfigV12, node: &CbCliffNodeV12) -> Result<(), CbPricingError> {
    instant(&node.at)?;
    node.stock_mark_fen.checked()?;
    inst_unique(node.quotes.iter().map(|q| q.quote_id.as_str()))?;
    for stage in &node.stages {
        if !cfg.actors.contains(&stage.actor) {
            return Err(invalid("passive/unknown cliff strategic actor"));
        }
    }
    for quote in &node.quotes {
        instant(&quote.from)?;
        instant(&quote.through)?;
        ticks(
            &quote.price_fen,
            if quote.bond {
                &cfg.rules.cb_tick_fen
            } else {
                &cfg.rules.stock_tick_fen
            },
        )?;
        if quote.from > quote.through || !cfg.initial.cash.contains_key(&quote.counterparty) {
            return Err(invalid("invalid quote geometry/counterparty"));
        }
    }
    Ok(())
}
fn game<'a>(
    c: &'a ResolvedConvertibleBond,
    cfg: &'a CbCliffConfigV12,
    nodes: &'a [CbCliffNodeV12],
) -> Result<CliffGame<'a>, CbPricingError> {
    check(c, cfg, &cfg.initial)?;
    let mut times = nodes.iter().map(|n| n.at.clone()).collect::<Vec<_>>();
    times.sort();
    times.dedup();
    let ats = nodes
        .iter()
        .map(|n| {
            let index = times
                .iter()
                .filter(|t| t.date == n.at.date && *t < &n.at)
                .count();
            Ok(InstitutionalInstant {
                date: n.at.date,
                phase: 0,
                sequence: u32::try_from(index).map_err(|_| v11_numeric())?,
            })
        })
        .collect::<Result<Vec<_>, CbPricingError>>()?;
    Ok(CliffGame { c, cfg, nodes, ats })
}
pub fn solve_cb_redemption_cliff_unwind_game_v12(
    c: &ResolvedConvertibleBond,
    cfg: &CbCliffConfigV12,
    nodes: &[CbCliffNodeV12],
) -> Result<ExactGameResultV11, CbPricingError> {
    v11_solve(
        &game(c, cfg, nodes)?,
        &ExactVerifyConfigV11 {
            scope: CertificateScopeV11::Root,
            epsilon_fen: z(),
            max_histories: cfg.max_histories,
            max_action_evaluations: cfg.max_histories,
            max_depth: cfg.max_depth,
        },
        cfg.max_actions_per_stage,
    )
}
pub fn verify_cb_redemption_cliff_deviation_v12(
    c: &ResolvedConvertibleBond,
    cfg: &CbCliffConfigV12,
    nodes: &[CbCliffNodeV12],
    profile: &ExactProfileV11,
    limits: &ExactVerifyConfigV11,
) -> Result<ExactCertificateV11, CbPricingError> {
    v11_verify(
        &game(c, cfg, nodes)?,
        limits,
        cfg.max_actions_per_stage,
        profile,
    )
}

pub type CbCliffRegime = CbCliffRegimeV12;
pub type CbCliffPhase = CbCliffPhaseV12;
pub type CbCliffSchedule = CbCliffScheduleV12;
pub type CbCliffAction = CbCliffActionV12;
pub type CbCliffStage = CbCliffStageV12;
pub type CbCliffNode = CbCliffNodeV12;
pub type CbCliffState = CbCliffStateV12;
pub type CbCliffConfig = CbCliffConfigV12;
pub type CbCliffTransition = CbCliffTransitionV12;

pub use self::advance_cb_redemption_cliff_state_v12 as advance_cb_redemption_cliff_state;
pub use self::build_cb_redemption_cliff_schedule_v12 as build_cb_redemption_cliff_schedule;
pub use self::solve_cb_redemption_cliff_unwind_game_v12 as solve_cb_redemption_cliff_unwind_game;
pub use self::verify_cb_redemption_cliff_deviation_v12 as verify_cb_redemption_cliff_deviation;
