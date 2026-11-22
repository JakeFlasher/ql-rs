//! Exact segregated-title, funded-cash and CSDC-priority settlement adapter.
use super::*;
use crate::governance::{JointFacilityOfferV11, V11Game, v11_mul, v11_solve, v11_verify};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbTrustRegimeV13 {
    SsePublic,
    SsePrivate,
    SzsePublic,
    SzsePrivate,
}
#[derive(Clone, Debug)]
pub struct EbTrustRolesV13 {
    pub sponsor: ActorIdV11,
    pub trustee: ActorIdV11,
    pub trust_account: ActorIdV11,
    pub dividend_payer: ActorIdV11,
    pub tax_recipient: ActorIdV11,
}
#[derive(Clone, Debug)]
pub struct EbTrustTrancheV13 {
    pub tranche_id: String,
    pub principal_per_unit_fen: ExactRatio,
    pub exchange_price_fen: ExactRatio,
    pub issue_date: Date,
    pub exchange_from: Date,
    pub exchange_through: Date,
    pub put_from: Date,
    pub put_through: Date,
    pub put_per_unit_fen: Fen,
    pub holdings: BTreeMap<ActorIdV11, u64>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EbTrustPropertyDomainV13 {
    SegregatedTrust(String),
    SponsorOwn,
    HolderDelivered(ActorIdV11),
    BuyerDelivered(ActorIdV11),
}
#[derive(Clone, Debug)]
pub struct EbTrustLotV13 {
    pub property: EbPropertyIntervalV10,
    pub domain: EbTrustPropertyDomainV13,
    pub registered_owner: ActorIdV11,
    pub residual_owner: ActorIdV11,
    pub registered_at: InstitutionalInstant,
    pub sale_from: Date,
    pub security_id: Option<String>,
    pub perfected_at: Option<InstitutionalInstant>,
    pub eligible: bool,
}
#[derive(Clone, Debug)]
pub struct EbTrustMaintenanceTermsV13 {
    pub trigger: ExactRatio,
    pub target: ExactRatio,
    pub haircut: ExactRatio,
    pub include_cash: bool,
    pub trigger_on_equal: bool,
    pub required_hits: usize,
    pub window: usize,
    pub cure_business_days: u32,
    pub permit_cash: bool,
    pub permit_shares: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbTrustCallStatusV13 {
    Open,
    Cured,
    Defaulted,
}
#[derive(Clone, Debug)]
pub struct EbTrustMarginCallV13 {
    pub call_id: String,
    pub triggered_at: InstitutionalInstant,
    pub due_at: InstitutionalInstant,
    pub deficit_fen: ExactRatio,
    pub target_fen: ExactRatio,
    pub status: EbTrustCallStatusV13,
    pub cured_at: Option<InstitutionalInstant>,
}
#[derive(Clone, Debug)]
pub struct EbTrustDividendTermsV13 {
    pub event_id: String,
    pub record_at: InstitutionalInstant,
    pub ex_at: InstitutionalInstant,
    pub pay_at: InstitutionalInstant,
    pub gross_per_share_fen: Fen,
    pub tax_per_share_fen: Fen,
    /// Resolved record-date beneficial slices for a multi-holder pass-through.
    pub record_beneficiaries: Vec<(EbPropertyIntervalV10, ActorIdV11)>,
    pub rule: EbGameDividendRule,
}
#[derive(Clone, Debug)]
pub struct EbTrustDividendClaimV13 {
    pub event_id: String,
    pub source: EbPropertyIntervalV10,
    pub recipient: ActorIdV11,
    pub gross_fen: Fen,
    pub tax_fen: Fen,
    pub paid: bool,
    pub controlling_orders: BTreeSet<String>,
    pub recorded_in_trust: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbTrustElectionKindV13 {
    Put,
    Exchange,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbTrustElectionStatusV13 {
    Requested,
    Reserved,
    Delivered,
    Failed,
    Cancelled,
}
#[derive(Clone, Debug)]
pub struct EbTrustElectionV13 {
    pub election_id: String,
    pub holder: ActorIdV11,
    pub tranche_id: String,
    pub kind: EbTrustElectionKindV13,
    pub units: u64,
    pub elected_at: InstitutionalInstant,
    pub settle_at: InstitutionalInstant,
    pub frozen_strike_fen: ExactRatio,
    pub frozen_principal_fen: ExactRatio,
    pub reserved: Vec<EbPropertyIntervalV10>,
    pub cash_fen: Fen,
    pub status: EbTrustElectionStatusV13,
}
#[derive(Clone, Debug)]
pub struct EbTrustDebtLedgerV13 {
    pub tranche_id: String,
    pub holdings: BTreeMap<ActorIdV11, u64>,
    pub retired_cash: u64,
    pub retired_exchange: u64,
    pub paid_principal_fen: ExactRatio,
    pub exchange_credit_fen: ExactRatio,
    pub discharged_fen: ExactRatio,
    pub remaining_fen: ExactRatio,
}
#[derive(Clone, Debug)]
pub struct EbTrustAuthorityV13 {
    pub authority_id: String,
    pub at: InstitutionalInstant,
    pub property: Vec<EbPropertyIntervalV10>,
    pub statutory_trust_exception: bool,
    pub court_claim_ids: BTreeSet<String>,
    pub events: Vec<EbJudicialLegalEventV10>,
}
#[derive(Clone, Debug)]
pub struct EbTrustTradeV13 {
    pub trade_id: String,
    pub buyer: ActorIdV11,
    pub property: Vec<EbPropertyIntervalV10>,
    pub total_fen: Fen,
    pub at: InstitutionalInstant,
}
#[derive(Clone, Debug)]
pub struct EbTrustStateV13 {
    pub last_at: Option<InstitutionalInstant>,
    pub lots: Vec<EbTrustLotV13>,
    pub registry: EbJudicialRegistryCoreV13,
    pub debts: BTreeMap<String, EbTrustDebtLedgerV13>,
    pub strikes: BTreeMap<String, ExactRatio>,
    pub elections: Vec<EbTrustElectionV13>,
    pub cash: BTreeMap<ActorIdV11, Fen>,
    pub observations: Vec<(InstitutionalInstant, bool)>,
    pub calls: Vec<EbTrustMarginCallV13>,
    pub dividend_claims: Vec<EbTrustDividendClaimV13>,
    pub processed: BTreeSet<String>,
    pub facility_requests: BTreeSet<String>,
    pub funded_facilities: BTreeSet<String>,
    pub repaid_facilities: BTreeSet<String>,
    pub lender_debt_fen: BTreeMap<String, Fen>,
    pub pending_trades: BTreeSet<String>,
    pub pending_custody: Vec<(String, ActorIdV11, ActorIdV11)>,
    pub defaulted: bool,
    pub closed: bool,
}
#[derive(Clone, Debug)]
pub enum EbTrustActionV13 {
    Wait,
    PostShares {
        topup_id: String,
    },
    PostCash {
        amount_fen: Fen,
    },
    RequestFacility {
        facility_id: String,
    },
    AcceptFacility {
        facility_id: String,
        accept: bool,
    },
    RepayFacility {
        facility_id: String,
    },
    Elect {
        election_id: String,
        tranche_id: String,
        kind: EbTrustElectionKindV13,
        units: u64,
        settle_at: InstitutionalInstant,
    },
    CancelElection {
        election_id: String,
    },
    Realize {
        trade_id: String,
    },
    CustodyTransfer {
        tranche_id: String,
        to: ActorIdV11,
    },
    DeclareDefault,
}
#[derive(Clone, Debug)]
pub struct EbTrustStageV13 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, EbTrustActionV13)>,
}
#[derive(Clone, Debug)]
pub struct EbTrustNodeV13 {
    pub at: InstitutionalInstant,
    pub cash_open: bool,
    pub securities_open: bool,
    pub exchange_open: bool,
    pub observe: bool,
    pub mark_fen: ExactRatio,
    pub authority_ids: Vec<String>,
    pub stages: Vec<EbTrustStageV13>,
    pub successors: Vec<ExactEdgeV11>,
    pub require_closed: bool,
    pub sponsor_going_concern_fen: ExactRatio,
}
#[derive(Clone, Debug)]
pub struct EbTrustConfigV13 {
    pub regime: EbTrustRegimeV13,
    pub rule_date: Date,
    pub csdc_profile: String,
    pub trust_id: String,
    pub calendar: ChinaExchangeCalendar,
    pub roles: EbTrustRolesV13,
    pub tranches: Vec<EbTrustTrancheV13>,
    pub opening_lots: Vec<EbTrustLotV13>,
    pub opening_cash: BTreeMap<ActorIdV11, Fen>,
    pub maintenance: EbTrustMaintenanceTermsV13,
    pub dividends: Vec<EbTrustDividendTermsV13>,
    pub authorities: Vec<EbTrustAuthorityV13>,
    pub expiry_rows: Vec<EbActivationExpiryRowV10>,
    /// Identified source intervals and actual perfection instant, not a promise.
    pub share_topups: BTreeMap<String, (Vec<EbPropertyIntervalV10>, InstitutionalInstant)>,
    pub facilities: Vec<JointFacilityOfferV11>,
    pub trades: Vec<EbTrustTradeV13>,
    pub default_trade_id: Option<String>,
    pub default_discharge_authority: Option<String>,
    pub put_trade_id: Option<String>,
    pub processing_fee_fen: Fen,
    pub max_histories: usize,
    pub max_actions_per_stage: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug)]
pub struct EbTrustTransitionV13 {
    pub state: EbTrustStateV13,
    pub cash_residual_fen: i128,
    pub physical_share_residual: i128,
    pub bond_residual: i128,
    pub claim_residual_fen: ExactValueV11,
    pub dividend_residual_fen: i128,
    pub value_coverage_fen: ExactRatio,
    pub required_value_fen: ExactRatio,
    pub deliverable_shares: u64,
    pub required_shares: u64,
}
fn q(n: u128) -> ExactRatio {
    ExactRatio::integer(n)
}
fn div(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    a.times(&ExactRatio::new(b.denominator, b.numerator)?)
}
fn val(x: &ExactRatio) -> Result<ExactValueV11, CbPricingError> {
    ExactValueV11::new(
        i128::try_from(x.numerator).map_err(|_| v11_numeric())?,
        x.denominator,
    )
}
fn cash(
    s: &mut EbTrustStateV13,
    from: &ActorIdV11,
    to: &ActorIdV11,
    amount: Fen,
) -> Result<(), CbPricingError> {
    if !s.cash.contains_key(to) {
        return Err(invalid("unknown EB cash recipient"));
    }
    let source = s
        .cash
        .get_mut(from)
        .ok_or_else(|| invalid("unknown EB cash payer"))?;
    if *source < amount {
        return Err(inst_action("unfunded EB settlement"));
    }
    *source -= amount;
    let dest = s.cash.get_mut(to).expect("checked account");
    *dest = v11_add(*dest, amount)?;
    Ok(())
}
fn tranche<'a>(c: &'a EbTrustConfigV13, id: &str) -> Result<&'a EbTrustTrancheV13, CbPricingError> {
    c.tranches
        .iter()
        .find(|t| t.tranche_id == id)
        .ok_or_else(|| invalid("unknown EB tranche"))
}
fn trust(c: &EbTrustConfigV13, l: &EbTrustLotV13) -> bool {
    l.domain == EbTrustPropertyDomainV13::SegregatedTrust(c.trust_id.clone())
}
fn blocked(s: &EbTrustStateV13, p: &EbPropertyIntervalV10) -> bool {
    s.registry.activations.iter().any(|a| {
        !matches!(a.status, EbOrderStatusV10::Waiting { .. }) && eb10_overlap(&a.property, p)
    })
}
fn eligible(
    c: &EbTrustConfigV13,
    s: &EbTrustStateV13,
    at: &InstitutionalInstant,
) -> Vec<EbPropertyIntervalV10> {
    let physical = s
        .lots
        .iter()
        .filter(|l| {
            trust(c, l)
                && l.eligible
                && l.registered_at <= *at
                && l.sale_from <= at.date
                && l.perfected_at.as_ref().is_some_and(|t| t <= at)
        })
        .map(|l| l.property.clone())
        .collect::<Vec<_>>();
    let frozen = s
        .registry
        .activations
        .iter()
        .filter(|a| !matches!(a.status, EbOrderStatusV10::Waiting { .. }))
        .map(|a| a.property.clone())
        .collect::<Vec<_>>();
    eb10_subtract(&physical, &frozen)
}

fn split_fruit_scope(
    scope: &EbPropertyIntervalV10,
    boundaries: &[EbPropertyIntervalV10],
) -> Vec<EbPropertyIntervalV10> {
    let mut cuts = vec![scope.start, scope.end];
    for boundary in boundaries {
        if boundary.lot_id == scope.lot_id {
            if boundary.start > scope.start && boundary.start < scope.end {
                cuts.push(boundary.start);
            }
            if boundary.end > scope.start && boundary.end < scope.end {
                cuts.push(boundary.end);
            }
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    cuts.windows(2)
        .filter(|w| w[0] < w[1])
        .map(|w| EbPropertyIntervalV10 {
            lot_id: scope.lot_id.clone(),
            start: w[0],
            end: w[1],
        })
        .collect()
}
fn debt(s: &EbTrustStateV13) -> Result<ExactRatio, CbPricingError> {
    s.debts
        .values()
        .try_fold(q(0), |x, d| x.plus(&d.remaining_fen))
}
fn adequacy(
    c: &EbTrustConfigV13,
    s: &EbTrustStateV13,
    mark: &ExactRatio,
    at: &InstitutionalInstant,
) -> Result<(ExactRatio, ExactRatio, u64, u64), CbPricingError> {
    let shares = eb10_count(&eligible(c, s, at))?;
    let mut value = mark
        .times(&q(shares.into()))?
        .times(&c.maintenance.haircut)?;
    if c.maintenance.include_cash {
        value = value.plus(&q(s.cash[&c.roles.trust_account]))?;
    }
    let required = c.maintenance.target.times(&debt(s)?)?;
    let need = c.tranches.iter().try_fold(0u64, |sum, t| {
        // One resolved aggregate election per tranche. Reservations remain in this total.
        let units = v11_sum(
            s.debts[&t.tranche_id]
                .holdings
                .values()
                .map(|u| u128::from(*u)),
        )?;
        let count = u64::try_from(
            div(
                &t.principal_per_unit_fen.times(&q(units))?,
                &s.strikes[&t.tranche_id],
            )?
            .floor()?,
        )
        .map_err(|_| v11_numeric())?;
        sum.checked_add(count).ok_or_else(v11_numeric)
    })?;
    Ok((value, required, shares, need))
}
fn relocate(
    s: &mut EbTrustStateV13,
    scope: &[EbPropertyIntervalV10],
    domain: EbTrustPropertyDomainV13,
    owner: &ActorIdV11,
    at: &InstitutionalInstant,
    security: Option<&str>,
) -> Result<(), CbPricingError> {
    eb10_disjoint(scope)?;
    let covered = s
        .lots
        .iter()
        .map(|l| l.property.clone())
        .collect::<Vec<_>>();
    if !eb10_subtract(scope, &covered).is_empty() {
        return Err(invalid("EB transfer exceeds physical title"));
    }
    let mut lots = vec![];
    for l in &s.lots {
        for p in eb10_subtract(std::slice::from_ref(&l.property), scope) {
            let mut part = l.clone();
            part.property = p;
            lots.push(part);
        }
        for p in scope.iter().filter(|p| eb10_overlap(p, &l.property)) {
            let mut part = l.clone();
            part.property.start = p.start.max(l.property.start);
            part.property.end = p.end.min(l.property.end);
            part.domain = domain.clone();
            part.registered_owner = owner.clone();
            part.registered_at = at.clone();
            if let Some(id) = security {
                part.security_id = Some(id.into());
                part.perfected_at = Some(at.clone());
            } else {
                part.security_id = None;
                part.perfected_at = None;
            }
            lots.push(part);
        }
    }
    s.lots = lots;
    Ok(())
}
type OpeningBooks = (
    BTreeMap<String, EbTrustDebtLedgerV13>,
    BTreeMap<String, ExactRatio>,
);

fn opening_books(c: &EbTrustConfigV13) -> Result<OpeningBooks, CbPricingError> {
    inst_unique(c.tranches.iter().map(|t| t.tranche_id.as_str()))?;
    inst_unique(c.dividends.iter().map(|e| e.event_id.as_str()))?;
    inst_unique(c.authorities.iter().map(|e| e.authority_id.as_str()))?;
    inst_unique(c.facilities.iter().map(|f| f.facility_id.as_str()))?;
    inst_unique(c.trades.iter().map(|t| t.trade_id.as_str()))?;
    if c.trust_id.is_empty()
        || c.csdc_profile.is_empty()
        || c.maintenance.window == 0
        || c.maintenance.required_hits == 0
        || c.maintenance.required_hits > c.maintenance.window
        || c.maintenance.haircut.checked()?.numerator == 0
        || v11_ratio_cmp(&c.maintenance.haircut, &q(1))?.is_gt()
        || c.maintenance.trigger.checked()?.numerator == 0
        || c.maintenance.target.checked()?.numerator == 0
        || v11_ratio_cmp(&c.maintenance.target, &c.maintenance.trigger)?.is_lt()
    {
        return Err(invalid("invalid EB regime/maintenance terms"));
    }
    for a in [
        &c.roles.sponsor,
        &c.roles.trustee,
        &c.roles.trust_account,
        &c.roles.dividend_payer,
        &c.roles.tax_recipient,
    ] {
        if !c.opening_cash.contains_key(a) {
            return Err(invalid("unfunded EB role account"));
        }
    }
    let mut debts = BTreeMap::new();
    let mut strikes = BTreeMap::new();
    for t in &c.tranches {
        let months = if matches!(
            c.regime,
            EbTrustRegimeV13::SsePublic | EbTrustRegimeV13::SzsePublic
        ) {
            12
        } else {
            6
        };
        if t.exchange_from < t.issue_date.add_months(months, false)
            || t.exchange_through < t.exchange_from
            || t.exchange_price_fen.checked()?.numerator == 0
            || t.principal_per_unit_fen.checked()?.numerator == 0
            || t.put_from > t.put_through
            || t.put_per_unit_fen == 0
            || t.holdings.keys().any(|a| !c.opening_cash.contains_key(a))
        {
            return Err(invalid("invalid EB exchange/holder terms"));
        }
        debts.insert(
            t.tranche_id.clone(),
            EbTrustDebtLedgerV13 {
                tranche_id: t.tranche_id.clone(),
                holdings: t.holdings.clone(),
                retired_cash: 0,
                retired_exchange: 0,
                paid_principal_fen: q(0),
                exchange_credit_fen: q(0),
                discharged_fen: q(0),
                remaining_fen: t
                    .principal_per_unit_fen
                    .times(&q(v11_sum(t.holdings.values().map(|q| u128::from(*q)))?))?,
            },
        );
        strikes.insert(t.tranche_id.clone(), t.exchange_price_fen.clone());
    }
    for e in &c.dividends {
        if e.record_at > e.ex_at
            || e.ex_at > e.pay_at
            || e.tax_per_share_fen > e.gross_per_share_fen
        {
            return Err(invalid("invalid dividend clocks/tax"));
        }
    }
    for e in &c.dividends {
        eb10_disjoint(
            &e.record_beneficiaries
                .iter()
                .map(|(p, _)| p.clone())
                .collect::<Vec<_>>(),
        )?;
        if e.record_beneficiaries
            .iter()
            .any(|(_, a)| !c.opening_cash.contains_key(a))
        {
            return Err(invalid("unknown record-date dividend beneficiary"));
        }
    }
    if [
        &c.roles.sponsor,
        &c.roles.trustee,
        &c.roles.dividend_payer,
        &c.roles.tax_recipient,
    ]
    .contains(&&c.roles.trust_account)
    {
        return Err(invalid("segregated trust cash must have its own account"));
    }
    for f in &c.facilities {
        if !c.opening_cash.contains_key(&f.borrower)
            || !c.opening_cash.contains_key(&f.lender)
            || f.repayment_fen < f.advance_fen
            || f.repayment_at < f.funding_at
        {
            return Err(invalid("invalid funded EB facility terms"));
        }
    }
    for t in &c.trades {
        if !c.opening_cash.contains_key(&t.buyer) || t.total_fen == 0 {
            return Err(invalid("unknown funded EB buyer"));
        }
        eb10_disjoint(&t.property)?;
    }
    Ok((debts, strikes))
}
fn validate(c: &EbTrustConfigV13, s: &EbTrustStateV13) -> Result<(), CbPricingError> {
    opening_books(c)?;
    let original = c
        .opening_lots
        .iter()
        .map(|l| l.property.clone())
        .collect::<Vec<_>>();
    let current = s
        .lots
        .iter()
        .map(|l| l.property.clone())
        .collect::<Vec<_>>();
    eb10_disjoint(&original)?;
    eb10_disjoint(&current)?;
    if eb10_count(&original)? != eb10_count(&current)?
        || !eb10_subtract(&original, &current).is_empty()
        || !eb10_subtract(&current, &original).is_empty()
    {
        return Err(invalid("EB physical partition does not close"));
    }
    if s.cash.keys().ne(c.opening_cash.keys())
        || v11_sum(s.cash.values().copied())? != v11_sum(c.opening_cash.values().copied())?
    {
        return Err(invalid("EB cash conservation"));
    }
    if s.debts.len() != c.tranches.len() || s.strikes.len() != c.tranches.len() {
        return Err(invalid("missing EB debt/strike"));
    }
    inst_unique(s.elections.iter().map(|e| e.election_id.as_str()))?;
    let reserved = s
        .elections
        .iter()
        .filter(|e| e.status == EbTrustElectionStatusV13::Reserved)
        .flat_map(|e| e.reserved.iter().cloned())
        .collect::<Vec<_>>();
    eb10_disjoint(&reserved)?;
    if v11_sum(
        s.elections
            .iter()
            .filter(|e| e.status == EbTrustElectionStatusV13::Reserved)
            .map(|e| e.cash_fen),
    )? > s.cash[&c.roles.trust_account]
    {
        return Err(invalid("unfunded EB cash reservations"));
    }
    for e in &s.elections {
        let t = tranche(c, &e.tranche_id)?;
        let mut strike = t.exchange_price_fen.clone();
        for d in c.dividends.iter().filter(|d| {
            d.ex_at <= e.elected_at && d.rule == EbGameDividendRule::ConversionPriceAdjust
        }) {
            strike = strike.minus(&q(d.gross_per_share_fen))?;
        }
        if e.frozen_strike_fen != strike
            || (matches!(
                e.status,
                EbTrustElectionStatusV13::Failed | EbTrustElectionStatusV13::Cancelled
            ) && (!e.reserved.is_empty() || e.cash_fen > 0))
        {
            return Err(invalid("mutated frozen/cancelled EB entitlement"));
        }
        if e.units == 0
            || e.frozen_principal_fen != t.principal_per_unit_fen
            || e.frozen_strike_fen.checked()?.numerator == 0
            || e.settle_at < e.elected_at
        {
            return Err(invalid("mutated EB election terms"));
        }
        if matches!(
            e.status,
            EbTrustElectionStatusV13::Reserved | EbTrustElectionStatusV13::Delivered
        ) && e.kind == EbTrustElectionKindV13::Exchange
        {
            let principal = e.frozen_principal_fen.times(&q(e.units.into()))?;
            if e.frozen_strike_fen
                .times(&q(eb10_count(&e.reserved)?.into()))?
                .plus(&q(e.cash_fen))?
                != principal
            {
                return Err(invalid("exchange title/face/cash reservation mismatch"));
            }
            for p in &e.reserved {
                let domain = if e.status == EbTrustElectionStatusV13::Reserved {
                    EbTrustPropertyDomainV13::SegregatedTrust(c.trust_id.clone())
                } else {
                    EbTrustPropertyDomainV13::HolderDelivered(e.holder.clone())
                };
                let title = s
                    .lots
                    .iter()
                    .filter(|l| l.domain == domain)
                    .map(|l| l.property.clone())
                    .collect::<Vec<_>>();
                if !eb10_subtract(std::slice::from_ref(p), &title).is_empty() {
                    return Err(invalid("missing reserved/delivered EB title"));
                }
            }
        }
    }
    for t in &c.tranches {
        let d = s
            .debts
            .get(&t.tranche_id)
            .ok_or_else(|| invalid("missing EB tranche"))?;
        let active = v11_sum(d.holdings.values().map(|q| u128::from(*q)))?;
        let issued = v11_sum(t.holdings.values().map(|q| u128::from(*q)))?;
        if d.tranche_id != t.tranche_id
            || v11_add(
                active,
                v11_add(d.retired_cash.into(), d.retired_exchange.into())?,
            )? != issued
            || d.remaining_fen != t.principal_per_unit_fen.times(&q(active))?
            || d.paid_principal_fen
                .plus(&d.exchange_credit_fen)?
                .plus(&d.discharged_fen)?
                .plus(&d.remaining_fen)?
                != t.principal_per_unit_fen.times(&q(issued))?
        {
            return Err(invalid("EB debt/bond ledger does not close"));
        }
        let exchanged = v11_sum(
            s.elections
                .iter()
                .filter(|e| {
                    e.tranche_id == t.tranche_id
                        && e.kind == EbTrustElectionKindV13::Exchange
                        && e.status == EbTrustElectionStatusV13::Delivered
                })
                .map(|e| u128::from(e.units)),
        )?;
        if exchanged != u128::from(d.retired_exchange) {
            return Err(invalid("altered delivered EB counter"));
        }
        let mut strike = t.exchange_price_fen.clone();
        for event in &c.dividends {
            if s.processed.contains(&format!("ex:{}", event.event_id))
                && event.rule == EbGameDividendRule::ConversionPriceAdjust
            {
                strike = strike.minus(&q(event.gross_per_share_fen))?;
            }
        }
        if s.strikes.get(&t.tranche_id) != Some(&strike) || strike.numerator == 0 {
            return Err(invalid("unbound EB strike adjustment"));
        }
    }
    for l in &s.lots {
        if !s.cash.contains_key(&l.registered_owner) || !s.cash.contains_key(&l.residual_owner) {
            return Err(invalid("unknown EB title account"));
        }
        if trust(c, l) {
            if l.registered_owner != c.roles.trustee {
                return Err(invalid(
                    "segregated trust title must be registered to trustee",
                ));
            }
            let original = c
                .opening_lots
                .iter()
                .find(|x| eb10_inside(&l.property, &x.property) && trust(c, x));
            let expected = original.and_then(|x| x.perfected_at.as_ref()).or_else(|| {
                c.share_topups
                    .values()
                    .find(|(p, _)| p.iter().any(|x| eb10_inside(&l.property, x)))
                    .map(|(_, at)| at)
            });
            if l.security_id.as_deref() != Some(c.trust_id.as_str())
                || l.perfected_at.as_ref() != expected
                || l.perfected_at
                    .as_ref()
                    .is_none_or(|at| s.last_at.as_ref().is_some_and(|last| at > last))
            {
                return Err(invalid("forged EB trust perfection"));
            }
        }
    }
    for f in &c.facilities {
        let funded = s.funded_facilities.contains(&f.facility_id);
        let repaid = s.repaid_facilities.contains(&f.facility_id);
        if repaid && !funded
            || s.lender_debt_fen.get(&f.facility_id).copied().unwrap_or(0)
                != if funded && !repaid {
                    f.repayment_fen
                } else {
                    0
                }
        {
            return Err(invalid("missing EB funded lender debt"));
        }
    }
    if s.lender_debt_fen
        .keys()
        .any(|id| !c.facilities.iter().any(|f| &f.facility_id == id))
    {
        return Err(invalid("unknown EB lender debt"));
    }
    for event in &c.dividends {
        let claims = s
            .dividend_claims
            .iter()
            .filter(|claim| claim.event_id == event.event_id)
            .collect::<Vec<_>>();
        if s.processed.contains(&format!("record:{}", event.event_id)) {
            let source = claims
                .iter()
                .map(|claim| claim.source.clone())
                .collect::<Vec<_>>();
            eb10_disjoint(&source)?;
            if eb10_count(&source)? != eb10_count(&original)?
                || !eb10_subtract(&original, &source).is_empty()
            {
                return Err(invalid("missing dividend record-date source"));
            }
        } else if !claims.is_empty() {
            return Err(invalid("dividend claims without record event"));
        }
        if s.processed.contains(&format!("pay:{}", event.event_id))
            != (!claims.is_empty() && claims.iter().all(|c| c.paid))
        {
            return Err(invalid("dividend payment source checkpoint mismatch"));
        }
    }
    for claim in &s.dividend_claims {
        let e = c
            .dividends
            .iter()
            .find(|e| e.event_id == claim.event_id)
            .ok_or_else(|| invalid("unknown dividend claim"))?;
        if claim.gross_fen != v11_mul(eb10_quantity(&claim.source)?.into(), e.gross_per_share_fen)?
            || claim.tax_fen != v11_mul(eb10_quantity(&claim.source)?.into(), e.tax_per_share_fen)?
        {
            return Err(invalid("mutated dividend source claim"));
        }
    }
    for call in &s.calls {
        if call.due_at.date
            != c.calendar
                .advance_business_days(call.triggered_at.date, c.maintenance.cure_business_days)?
            || call
                .cured_at
                .as_ref()
                .is_some_and(|at| at < &call.triggered_at || at > &call.due_at)
        {
            return Err(invalid("mutated margin call clock"));
        }
    }
    Ok(())
}
pub fn initialize_eb_trust_margin_state_v13(
    c: &EbTrustConfigV13,
) -> Result<EbTrustStateV13, CbPricingError> {
    let (debts, strikes) = opening_books(c)?;
    let s = EbTrustStateV13 {
        last_at: None,
        lots: c.opening_lots.clone(),
        registry: EbJudicialRegistryCoreV13::default(),
        debts,
        strikes,
        elections: vec![],
        cash: c.opening_cash.clone(),
        observations: vec![],
        calls: vec![],
        dividend_claims: vec![],
        processed: BTreeSet::new(),
        facility_requests: BTreeSet::new(),
        funded_facilities: BTreeSet::new(),
        repaid_facilities: BTreeSet::new(),
        lender_debt_fen: BTreeMap::new(),
        pending_trades: BTreeSet::new(),
        pending_custody: vec![],
        defaulted: false,
        closed: false,
    };
    validate(c, &s)?;
    Ok(s)
}
fn dividends(
    c: &EbTrustConfigV13,
    s: &mut EbTrustStateV13,
    n: &EbTrustNodeV13,
) -> Result<(), CbPricingError> {
    for e in &c.dividends {
        let record = format!("record:{}", e.event_id);
        let ex = format!("ex:{}", e.event_id);
        let payment = format!("pay:{}", e.event_id);
        if n.at >= e.record_at && !s.processed.contains(&record) {
            if n.at != e.record_at {
                return Err(v11_tail("skipped EB dividend record"));
            }
            for l in &s.lots {
                let pass = trust(c, l)
                    && matches!(
                        e.rule,
                        EbGameDividendRule::FullPassThrough
                            | EbGameDividendRule::CumulativeExcess { .. }
                    );
                let recipients = if pass && !e.record_beneficiaries.is_empty() {
                    let parts = e
                        .record_beneficiaries
                        .iter()
                        .filter(|(p, _)| eb10_overlap(p, &l.property))
                        .map(|(p, a)| {
                            (
                                EbPropertyIntervalV10 {
                                    lot_id: p.lot_id.clone(),
                                    start: p.start.max(l.property.start),
                                    end: p.end.min(l.property.end),
                                },
                                a.clone(),
                            )
                        })
                        .collect::<Vec<_>>();
                    let scopes = parts.iter().map(|(p, _)| p.clone()).collect::<Vec<_>>();
                    eb10_disjoint(&scopes)?;
                    if eb10_count(&scopes)? != eb10_quantity(&l.property)?
                        || parts.iter().any(|(_, a)| {
                            !s.debts
                                .values()
                                .any(|d| d.holdings.get(a).copied().unwrap_or(0) > 0)
                        })
                    {
                        return Err(invalid("unbound record-date dividend allocation"));
                    }
                    parts
                } else {
                    let recipient = if pass {
                        let holders = s
                            .debts
                            .values()
                            .flat_map(|d| d.holdings.iter())
                            .filter(|(_, q)| **q > 0)
                            .map(|(a, _)| a.clone())
                            .collect::<BTreeSet<_>>();
                        if holders.len() != 1 {
                            return Err(v11_tail(
                                "multi-holder dividend requires resolved record-date slices",
                            ));
                        }
                        holders.into_iter().next().expect("one holder")
                    } else if trust(c, l) {
                        c.roles.trust_account.clone()
                    } else {
                        match &l.domain {
                            EbTrustPropertyDomainV13::HolderDelivered(a)
                            | EbTrustPropertyDomainV13::BuyerDelivered(a) => a.clone(),
                            _ => l.residual_owner.clone(),
                        }
                    };
                    vec![(l.property.clone(), recipient)]
                };
                let fruit_boundaries = s
                    .registry
                    .activations
                    .iter()
                    .filter(|a| {
                        s.registry
                            .orders
                            .iter()
                            .any(|o| o.order_id == a.order_id && o.freezes_fruits)
                    })
                    .map(|a| a.property.clone())
                    .collect::<Vec<_>>();
                for (source, recipient) in recipients {
                    for fragment in split_fruit_scope(&source, &fruit_boundaries) {
                        let controlling_orders = s
                            .registry
                            .activations
                            .iter()
                            .filter(|a| {
                                eb10_inside(&fragment, &a.property)
                                    && !matches!(a.status, EbOrderStatusV10::Waiting { .. })
                                    && s.registry
                                        .orders
                                        .iter()
                                        .any(|o| o.order_id == a.order_id && o.freezes_fruits)
                            })
                            .map(|a| a.order_id.clone())
                            .collect();
                        s.dividend_claims.push(EbTrustDividendClaimV13 {
                            event_id: e.event_id.clone(),
                            gross_fen: v11_mul(
                                eb10_quantity(&fragment)?.into(),
                                e.gross_per_share_fen,
                            )?,
                            tax_fen: v11_mul(
                                eb10_quantity(&fragment)?.into(),
                                e.tax_per_share_fen,
                            )?,
                            source: fragment,
                            recipient: recipient.clone(),
                            paid: false,
                            controlling_orders,
                            recorded_in_trust: trust(c, l),
                        });
                    }
                }
            }
            s.processed.insert(record);
        }
        if n.at >= e.ex_at && !s.processed.contains(&ex) {
            if n.at != e.ex_at {
                return Err(v11_tail("skipped EB dividend ex event"));
            }
            if e.rule == EbGameDividendRule::ConversionPriceAdjust {
                for strike in s.strikes.values_mut() {
                    *strike = strike.minus(&q(e.gross_per_share_fen))?;
                    if strike.numerator == 0 {
                        return Err(invalid("nonpositive dividend-adjusted strike"));
                    }
                }
            }
            s.processed.insert(ex);
        }
        if n.at >= e.pay_at && !s.processed.contains(&payment) {
            if !n.cash_open {
                return Err(v11_tail("closed EB dividend payment"));
            }
            for i in 0..s.dividend_claims.len() {
                let claim = s.dividend_claims[i].clone();
                if claim.event_id != e.event_id || claim.paid {
                    continue;
                }
                // Release of the stock overlay is not authority to release detached fruit cash.
                if !claim.controlling_orders.is_empty() {
                    return Err(v11_tail("detached fruit requires court cash authority"));
                }
                cash(
                    s,
                    &c.roles.dividend_payer,
                    &c.roles.tax_recipient,
                    claim.tax_fen,
                )?;
                let net = claim.gross_fen - claim.tax_fen;
                let passed = if let EbGameDividendRule::CumulativeExcess {
                    threshold_minor_units_per_share,
                } = e.rule.clone()
                {
                    if !claim.recorded_in_trust {
                        net
                    } else {
                        let prior = c
                            .dividends
                            .iter()
                            .filter(|x| x.record_at < e.record_at)
                            .try_fold(0u128, |a, x| v11_add(a, x.gross_per_share_fen))?;
                        let excess = v11_add(prior, e.gross_per_share_fen)?
                            .saturating_sub(threshold_minor_units_per_share)
                            - prior.saturating_sub(threshold_minor_units_per_share);
                        v11_mul(excess, eb10_quantity(&claim.source)?.into())?.min(net)
                    }
                } else {
                    net
                };
                cash(s, &c.roles.dividend_payer, &claim.recipient, passed)?;
                cash(
                    s,
                    &c.roles.dividend_payer,
                    &c.roles.trust_account,
                    net - passed,
                )?;
                s.dividend_claims[i].paid = true;
            }
            s.processed.insert(payment);
        }
    }
    Ok(())
}
fn enter(
    c: &EbTrustConfigV13,
    input: &EbTrustStateV13,
    n: &EbTrustNodeV13,
) -> Result<EbTrustStateV13, CbPricingError> {
    validate(c, input)?;
    if input.last_at.as_ref().is_some_and(|at| at >= &n.at)
        || ((n.cash_open || n.securities_open || n.exchange_open)
            && !c.calendar.is_business_day(n.at.date)?)
    {
        return Err(invalid("EB clock/capability"));
    }
    n.mark_fen.checked()?;
    let mut s = input.clone();
    let physical = s
        .lots
        .iter()
        .map(|l| l.property.clone())
        .collect::<Vec<_>>();
    let claims = c
        .authorities
        .iter()
        .flat_map(|a| a.court_claim_ids.iter().cloned())
        .collect();
    s.registry = advance_eb_judicial_registry_core_v13(
        &s.registry,
        &n.at,
        &c.expiry_rows,
        &physical,
        &claims,
        &[],
        true,
    )?;
    for id in &n.authority_ids {
        let a = c
            .authorities
            .iter()
            .find(|a| &a.authority_id == id)
            .ok_or_else(|| invalid("unknown EB judicial authority"))?;
        if a.at != n.at || !s.processed.insert(format!("court:{id}")) {
            return Err(invalid("replayed/misdated court instruction"));
        }
        if !a.statutory_trust_exception
            && a.property.iter().any(|p| {
                s.lots.iter().any(|l| {
                    l.domain != EbTrustPropertyDomainV13::SponsorOwn && eb10_overlap(p, &l.property)
                })
            })
        {
            return Err(invalid(
                "ordinary sponsor process cannot freeze segregated trust",
            ));
        }
        for event in &a.events {
            let scope = match event {
                EbJudicialLegalEventV10::Issue(o) => &o.scope,
                EbJudicialLegalEventV10::Release { scope, .. }
                | EbJudicialLegalEventV10::Renew { scope, .. } => scope,
                _ => {
                    return Err(v11_tail(
                        "cash/disposal authority requires resolved settlement",
                    ));
                }
            };
            if !eb10_subtract(scope, &a.property).is_empty() {
                return Err(invalid("judicial event exceeds authorized scope"));
            }
        }
        s.registry = advance_eb_judicial_registry_core_v13(
            &s.registry,
            &n.at,
            &c.expiry_rows,
            &physical,
            &claims,
            &a.events,
            false,
        )?;
    }
    s.registry = advance_eb_judicial_registry_core_v13(
        &s.registry,
        &n.at,
        &c.expiry_rows,
        &physical,
        &claims,
        &[],
        false,
    )?;
    dividends(c, &mut s, n)?;
    for call in &mut s.calls {
        if call.status == EbTrustCallStatusV13::Open && n.at > call.due_at {
            call.status = EbTrustCallStatusV13::Defaulted;
        }
    }
    if n.observe && debt(&s)?.numerator > 0 {
        let (value, target, _, _) = adequacy(c, &s, &n.mark_fen, &n.at)?;
        let cmp = v11_ratio_cmp(&value, &c.maintenance.trigger.times(&debt(&s)?)?)?;
        s.observations.push((
            n.at.clone(),
            cmp.is_lt() || (cmp.is_eq() && c.maintenance.trigger_on_equal),
        ));
        if s.observations.len() > c.maintenance.window {
            s.observations.remove(0);
        }
        if s.observations.iter().filter(|(_, hit)| *hit).count() >= c.maintenance.required_hits
            && !s
                .calls
                .iter()
                .any(|x| x.status == EbTrustCallStatusV13::Open)
        {
            let mut due = n.at.clone();
            due.date = c
                .calendar
                .advance_business_days(n.at.date, c.maintenance.cure_business_days)?;
            s.calls.push(EbTrustMarginCallV13 {
                call_id: format!("call:{}", s.calls.len()),
                triggered_at: n.at.clone(),
                due_at: due,
                deficit_fen: if v11_ratio_cmp(&target, &value)?.is_gt() {
                    target.minus(&value)?
                } else {
                    q(0)
                },
                target_fen: target,
                status: EbTrustCallStatusV13::Open,
                cured_at: None,
            });
        }
    }
    Ok(s)
}
fn act(
    c: &EbTrustConfigV13,
    s: &mut EbTrustStateV13,
    n: &EbTrustNodeV13,
    a: &ActorIdV11,
    x: &EbTrustActionV13,
) -> Result<(), CbPricingError> {
    if !s.cash.contains_key(a) {
        return Err(invalid("unknown EB actor"));
    }
    match x {
        EbTrustActionV13::Wait => {}
        EbTrustActionV13::PostShares { topup_id } => {
            let (p, at) = c
                .share_topups
                .get(topup_id)
                .ok_or_else(|| invalid("unknown physical top-up"))?;
            if a != &c.roles.sponsor
                || !n.securities_open
                || at != &n.at
                || !c.maintenance.permit_shares
                || s.calls
                    .iter()
                    .any(|x| x.status == EbTrustCallStatusV13::Defaulted)
                || p.iter().any(|p| {
                    blocked(s, p)
                        || !s.lots.iter().any(|l| {
                            l.domain == EbTrustPropertyDomainV13::SponsorOwn
                                && l.eligible
                                && eb10_inside(p, &l.property)
                        })
                })
            {
                return Err(inst_action("unavailable perfected share cure"));
            }
            relocate(
                s,
                p,
                EbTrustPropertyDomainV13::SegregatedTrust(c.trust_id.clone()),
                &c.roles.trustee,
                &n.at,
                Some(&c.trust_id),
            )?;
        }
        EbTrustActionV13::PostCash { amount_fen } => {
            if a != &c.roles.sponsor
                || !n.cash_open
                || !c.maintenance.permit_cash
                || s.calls
                    .iter()
                    .any(|x| x.status == EbTrustCallStatusV13::Defaulted)
            {
                return Err(inst_action("unavailable cash cure"));
            }
            cash(s, a, &c.roles.trust_account, *amount_fen)?;
        }
        EbTrustActionV13::RequestFacility { facility_id } => {
            let f = c
                .facilities
                .iter()
                .find(|f| &f.facility_id == facility_id)
                .ok_or_else(|| invalid("unknown EB facility"))?;
            if &f.borrower != a
                || n.at > f.funding_at
                || !s.facility_requests.insert(facility_id.clone())
            {
                return Err(inst_action("unavailable EB facility request"));
            }
        }
        EbTrustActionV13::AcceptFacility {
            facility_id,
            accept,
        } => {
            let f = c
                .facilities
                .iter()
                .find(|f| &f.facility_id == facility_id)
                .ok_or_else(|| invalid("unknown EB facility"))?;
            if a != &f.lender
                || !s.facility_requests.contains(facility_id)
                || n.at != f.funding_at
                || !n.cash_open
                || s.funded_facilities.contains(facility_id)
            {
                return Err(inst_action("unavailable funded facility"));
            }
            if *accept {
                cash(s, a, &f.borrower, f.advance_fen)?;
                cash(s, &f.borrower, &c.roles.trust_account, f.advance_fen)?;
                s.funded_facilities.insert(facility_id.clone());
                s.lender_debt_fen
                    .insert(facility_id.clone(), f.repayment_fen);
            } else {
                s.defaulted = true;
            }
        }
        EbTrustActionV13::RepayFacility { facility_id } => {
            let f = c
                .facilities
                .iter()
                .find(|f| &f.facility_id == facility_id)
                .ok_or_else(|| invalid("unknown EB facility"))?;
            if &f.borrower != a
                || !n.cash_open
                || n.at < f.repayment_at
                || !s.funded_facilities.contains(facility_id)
                || s.repaid_facilities.contains(facility_id)
            {
                return Err(inst_action("unavailable facility repayment"));
            }
            cash(s, a, &f.lender, f.repayment_fen)?;
            s.lender_debt_fen.remove(facility_id);
            s.repaid_facilities.insert(facility_id.clone());
        }
        EbTrustActionV13::Elect {
            election_id,
            tranche_id,
            kind,
            units,
            settle_at,
        } => {
            let t = tranche(c, tranche_id)?;
            if *kind == EbTrustElectionKindV13::Exchange {
                let (_, _, have, need) = adequacy(c, s, &n.mark_fen, &n.at)?;
                if have < need {
                    return Err(inst_action("non-waivable EB physical delivery floor"));
                }
            }
            if s.defaulted
                || s.closed
                || *units == 0
                || !n.exchange_open
                || settle_at < &n.at
                || s.elections.iter().any(|e| &e.election_id == election_id)
                || s.debts[tranche_id].holdings.get(a).copied().unwrap_or(0) < *units
            {
                return Err(inst_action("unavailable EB election"));
            }
            let (from, through) = if *kind == EbTrustElectionKindV13::Put {
                (t.put_from, t.put_through)
            } else {
                (t.exchange_from, t.exchange_through)
            };
            if n.at.date < from || n.at.date > through {
                return Err(inst_action("EB election window closed"));
            }
            s.elections.push(EbTrustElectionV13 {
                election_id: election_id.clone(),
                holder: a.clone(),
                tranche_id: tranche_id.clone(),
                kind: *kind,
                units: *units,
                elected_at: n.at.clone(),
                settle_at: settle_at.clone(),
                frozen_strike_fen: s.strikes[tranche_id].clone(),
                frozen_principal_fen: t.principal_per_unit_fen.clone(),
                reserved: vec![],
                cash_fen: 0,
                status: EbTrustElectionStatusV13::Requested,
            });
        }
        EbTrustActionV13::CancelElection { election_id } => {
            let e = s
                .elections
                .iter_mut()
                .find(|e| &e.election_id == election_id)
                .ok_or_else(|| invalid("unknown election"))?;
            if &e.holder != a
                || !matches!(
                    e.status,
                    EbTrustElectionStatusV13::Requested | EbTrustElectionStatusV13::Reserved
                )
            {
                return Err(inst_action("election already settled"));
            }
            e.status = EbTrustElectionStatusV13::Cancelled;
            e.reserved.clear();
            e.cash_fen = 0;
        }
        EbTrustActionV13::Realize { trade_id } => {
            if a != &c.roles.sponsor {
                return Err(inst_action("not EB disposition sponsor"));
            }
            s.pending_trades.insert(trade_id.clone());
        }
        EbTrustActionV13::CustodyTransfer { tranche_id, to } => {
            if s.debts
                .get(tranche_id)
                .is_none_or(|d| d.holdings.get(a).copied().unwrap_or(0) == 0)
                || !s.cash.contains_key(to)
                || !n.securities_open
                || s.defaulted
            {
                return Err(inst_action("unavailable custody instruction"));
            }
            if s.registry.activations.iter().any(|activation| {
                !matches!(activation.status, EbOrderStatusV10::Waiting { .. })
                    && s.lots.iter().any(|lot| {
                        lot.domain == EbTrustPropertyDomainV13::SegregatedTrust(c.trust_id.clone())
                            && eb10_overlap(&lot.property, &activation.property)
                    })
            }) {
                return Err(inst_action("custody title is judicially frozen"));
            }
            s.pending_custody
                .push((tranche_id.clone(), a.clone(), to.clone()));
        }
        EbTrustActionV13::DeclareDefault => {
            if a != &c.roles.sponsor {
                return Err(inst_action("not EB sponsor"));
            }
            if !s
                .calls
                .iter()
                .any(|call| call.status == EbTrustCallStatusV13::Open)
            {
                return Err(inst_action("default requires active margin call"));
            }
            s.defaulted = true;
        }
    }
    Ok(())
}
fn trade(
    c: &EbTrustConfigV13,
    s: &mut EbTrustStateV13,
    n: &EbTrustNodeV13,
    id: &str,
) -> Result<(), CbPricingError> {
    let t = c
        .trades
        .iter()
        .find(|t| t.trade_id == id)
        .ok_or_else(|| invalid("unknown funded EB trade"))?;
    if t.total_fen == 0
        || !n.cash_open
        || !n.securities_open
        || t.at != n.at
        || s.processed.contains(&format!("trade:{id}"))
        || !eb10_subtract(&t.property, &eligible(c, s, &n.at)).is_empty()
        || t.property.iter().any(|p| {
            blocked(s, p)
                || s.elections.iter().any(|e| {
                    e.status == EbTrustElectionStatusV13::Reserved
                        && e.reserved.iter().any(|r| eb10_overlap(p, r))
                })
                || !s
                    .lots
                    .iter()
                    .any(|l| trust(c, l) && eb10_inside(p, &l.property))
        })
    {
        return Err(inst_action("unavailable funded trust disposition"));
    }
    eb13_disposal_authority(&s.registry.activations, &t.property, None, &n.at)?;
    cash(s, &t.buyer, &c.roles.trust_account, t.total_fen)?;
    relocate(
        s,
        &t.property,
        EbTrustPropertyDomainV13::BuyerDelivered(t.buyer.clone()),
        &t.buyer,
        &n.at,
        None,
    )?;
    s.processed.insert(format!("trade:{id}"));
    Ok(())
}
fn settle(
    c: &EbTrustConfigV13,
    s: &mut EbTrustStateV13,
    n: &EbTrustNodeV13,
) -> Result<(), CbPricingError> {
    // CSDC: transactions, put, exchange, then custody transfer. Stage order cannot reverse this.
    for id in std::mem::take(&mut s.pending_trades) {
        trade(c, s, n, &id)?;
    }
    let mut order = (0..s.elections.len())
        .filter(|i| {
            matches!(
                s.elections[*i].status,
                EbTrustElectionStatusV13::Requested | EbTrustElectionStatusV13::Reserved
            )
        })
        .collect::<Vec<_>>();
    order.sort_by_key(|i| {
        (
            if s.elections[*i].kind == EbTrustElectionKindV13::Put {
                0
            } else {
                1
            },
            s.elections[*i].elected_at.clone(),
            s.elections[*i].election_id.clone(),
        )
    });
    for i in order {
        let e = s.elections[i].clone();
        let held = s.debts[&e.tranche_id]
            .holdings
            .get(&e.holder)
            .copied()
            .unwrap_or(0);
        let other_reserved = v11_sum(
            s.elections
                .iter()
                .enumerate()
                .filter(|(j, x)| {
                    *j != i
                        && x.status == EbTrustElectionStatusV13::Reserved
                        && x.tranche_id == e.tranche_id
                        && x.holder == e.holder
                })
                .map(|(_, x)| u128::from(x.units)),
        )?;
        if u128::from(held) < v11_add(other_reserved, e.units.into())? || s.defaulted {
            s.elections[i].status = EbTrustElectionStatusV13::Failed;
            s.elections[i].reserved.clear();
            s.elections[i].cash_fen = 0;
            continue;
        }
        let principal = e.frozen_principal_fen.times(&q(e.units.into()))?;
        if e.status == EbTrustElectionStatusV13::Requested {
            if !n.cash_open || !n.securities_open {
                return Err(v11_tail("closed EB reservation"));
            }
            let reserved_cash = v11_sum(
                s.elections
                    .iter()
                    .filter(|e| e.status == EbTrustElectionStatusV13::Reserved)
                    .map(|e| e.cash_fen),
            )?;
            let due = if e.kind == EbTrustElectionKindV13::Put {
                v11_mul(tranche(c, &e.tranche_id)?.put_per_unit_fen, e.units.into())?
            } else {
                let shares = u64::try_from(div(&principal, &e.frozen_strike_fen)?.floor()?)
                    .map_err(|_| v11_numeric())?;
                let tail = principal.minus(&e.frozen_strike_fen.times(&q(shares.into()))?)?;
                if tail.denominator != 1 {
                    return Err(v11_tail(
                        "sub-fen exchange tail requires explicit settlement convention",
                    ));
                }
                let reserved = s
                    .elections
                    .iter()
                    .filter(|e| e.status == EbTrustElectionStatusV13::Reserved)
                    .flat_map(|e| e.reserved.iter().cloned())
                    .collect::<Vec<_>>();
                let free = eb10_subtract(&eligible(c, s, &n.at), &reserved);
                if eb10_count(&free)? < shares {
                    s.elections[i].status = EbTrustElectionStatusV13::Failed;
                    continue;
                }
                s.elections[i].reserved = eb10_take(&free, shares)?;
                tail.numerator
            };
            if e.kind == EbTrustElectionKindV13::Put
                && s.cash[&c.roles.trust_account] < v11_add(due, reserved_cash)?
            {
                trade(
                    c,
                    s,
                    n,
                    c.put_trade_id
                        .as_deref()
                        .ok_or_else(|| v11_tail("put lacks funded realization"))?,
                )?;
            }
            if s.cash[&c.roles.trust_account] < v11_add(due, reserved_cash)? {
                return Err(v11_tail("unfunded provisional EB cash reservation"));
            }
            s.elections[i].cash_fen = due;
            s.elections[i].status = EbTrustElectionStatusV13::Reserved;
        }
        if e.settle_at > n.at {
            continue;
        }
        if !n.cash_open || !n.securities_open {
            return Err(v11_tail("closed atomic EB delivery"));
        }
        let reserved = s.elections[i].reserved.clone();
        if reserved.iter().any(|p| blocked(s, p)) {
            s.elections[i].status = EbTrustElectionStatusV13::Failed;
            s.elections[i].reserved.clear();
            s.elections[i].cash_fen = 0;
            continue;
        }
        cash(
            s,
            &c.roles.trust_account,
            &e.holder,
            s.elections[i].cash_fen,
        )?;
        if e.kind == EbTrustElectionKindV13::Put {
            let d = s.debts.get_mut(&e.tranche_id).expect("tranche");
            d.retired_cash = d
                .retired_cash
                .checked_add(e.units)
                .ok_or_else(v11_numeric)?;
            d.paid_principal_fen = d.paid_principal_fen.plus(&principal)?;
        } else {
            relocate(
                s,
                &reserved,
                EbTrustPropertyDomainV13::HolderDelivered(e.holder.clone()),
                &e.holder,
                &n.at,
                None,
            )?;
            let d = s.debts.get_mut(&e.tranche_id).expect("tranche");
            d.retired_exchange = d
                .retired_exchange
                .checked_add(e.units)
                .ok_or_else(v11_numeric)?;
            d.exchange_credit_fen = d.exchange_credit_fen.plus(&principal)?;
        }
        let d = s.debts.get_mut(&e.tranche_id).expect("tranche");
        if held == e.units {
            d.holdings.remove(&e.holder);
        } else {
            d.holdings.insert(e.holder, held - e.units);
        }
        d.remaining_fen = d.remaining_fen.minus(&principal)?;
        s.elections[i].status = EbTrustElectionStatusV13::Delivered;
    }
    for (id, source, to) in std::mem::take(&mut s.pending_custody) {
        if !n.securities_open || s.defaulted {
            s.pending_custody.push((id, source, to));
            continue;
        }
        if s.registry.activations.iter().any(|activation| {
            !matches!(activation.status, EbOrderStatusV10::Waiting { .. })
                && s.lots.iter().any(|lot| {
                    lot.domain == EbTrustPropertyDomainV13::SegregatedTrust(c.trust_id.clone())
                        && eb10_overlap(&lot.property, &activation.property)
                })
        }) {
            s.pending_custody.push((id, source, to));
            continue;
        }
        let d = s
            .debts
            .get_mut(&id)
            .ok_or_else(|| invalid("unknown custody tranche"))?;
        let held = d.holdings.get(&source).copied().unwrap_or(0);
        let reserved = u64::try_from(v11_sum(
            s.elections
                .iter()
                .filter(|e| {
                    e.tranche_id == id
                        && e.holder == source
                        && e.status == EbTrustElectionStatusV13::Reserved
                })
                .map(|e| u128::from(e.units)),
        )?)
        .map_err(|_| v11_numeric())?;
        let units = held
            .checked_sub(reserved)
            .ok_or_else(|| invalid("custody double-spends reserved EB units"))?;
        d.holdings.insert(source, reserved);
        let target = d.holdings.entry(to).or_default();
        *target = target.checked_add(units).ok_or_else(v11_numeric)?;
    }
    Ok(())
}
fn default_close(
    c: &EbTrustConfigV13,
    s: &mut EbTrustStateV13,
    n: &EbTrustNodeV13,
) -> Result<(), CbPricingError> {
    if debt(s)?.numerator == 0 {
        return Ok(());
    }
    let id = c
        .default_trade_id
        .as_deref()
        .ok_or_else(|| v11_tail("EB default requires funded disposition and resolved discharge"))?;
    trade(c, s, n, id)?;
    // Reuse the original exact same-rank allocation, with one linked claim per holder/tranche.
    let domain = PropertyDomainV11::EbTrust(c.trust_id.clone());
    let mut book = ReorgStateV11 {
        last_processed: None,
        phase: ReorgPhaseV11::Execution,
        domain_cash_fen: BTreeMap::from([(domain.clone(), s.cash[&c.roles.trust_account])]),
        actor_cash_fen: c.opening_cash.keys().cloned().map(|a| (a, 0)).collect(),
        claims: vec![],
        asset_realized: BTreeSet::new(),
        selected_plan_id: None,
        ballots: vec![],
        voting_claims_fen: BTreeMap::new(),
        investment_escrow_fen: BTreeMap::new(),
        confirmed_plan_id: None,
        issued_equity_units: BTreeMap::new(),
        extinguished_fen_by_claim: BTreeMap::new(),
    };
    for t in &c.tranches {
        for (a, u) in s.debts[&t.tranche_id]
            .holdings
            .iter()
            .filter(|(_, u)| **u > 0)
        {
            let due = t.principal_per_unit_fen.times(&q((*u).into()))?;
            if due.denominator != 1 {
                return Err(v11_tail("fractional default principal"));
            }
            book.claims.push(ReorgClaimV11 {
                claim_id: format!("{}:{}", t.tranche_id, a.0),
                creditor: a.clone(),
                debtor_id: c.trust_id.clone(),
                class: ReorgClassV11::Ordinary,
                admitted_fen: due.numerator,
                collateral_asset_ids: vec![],
                prior_recovered_fen: 0,
                deficiency_to_ordinary: false,
                voting_eligible: false,
            });
        }
    }
    if v11_sum(book.claims.iter().map(|c| c.admitted_fen))? > s.cash[&c.roles.trust_account]
        && c.default_discharge_authority
            .as_ref()
            .is_none_or(|a| a.is_empty())
    {
        return Err(v11_tail(
            "default deficiency lacks resolved discharge authority",
        ));
    }
    let ids = book
        .claims
        .iter()
        .map(|x| x.claim_id.clone())
        .collect::<Vec<_>>();
    let mut paid = BTreeMap::new();
    reorg_allocate(&mut book, &domain, &ids, Fen::MAX, &mut paid)?;
    for t in &c.tranches {
        let holdings = s.debts[&t.tranche_id].holdings.clone();
        for (a, u) in holdings {
            let amount = paid
                .get(&format!("{}:{}", t.tranche_id, a.0))
                .copied()
                .unwrap_or(0);
            cash(s, &c.roles.trust_account, &a, amount)?;
            let d = s.debts.get_mut(&t.tranche_id).expect("tranche");
            let principal = t.principal_per_unit_fen.times(&q(u.into()))?;
            d.retired_cash = d.retired_cash.checked_add(u).ok_or_else(v11_numeric)?;
            d.paid_principal_fen = d.paid_principal_fen.plus(&q(amount))?;
            d.discharged_fen = d.discharged_fen.plus(&principal.minus(&q(amount))?)?;
            d.remaining_fen = d.remaining_fen.minus(&principal)?;
            d.holdings.remove(&a);
        }
    }
    Ok(())
}
fn finish(
    c: &EbTrustConfigV13,
    input: &EbTrustStateV13,
    n: &EbTrustNodeV13,
) -> Result<EbTrustStateV13, CbPricingError> {
    let mut s = input.clone();
    let (value, target, shares, need) = adequacy(c, &s, &n.mark_fen, &n.at)?;
    if !v11_ratio_cmp(&value, &target)?.is_lt() && shares >= need {
        for call in &mut s.calls {
            if call.status == EbTrustCallStatusV13::Open && n.at <= call.due_at {
                call.status = EbTrustCallStatusV13::Cured;
                call.cured_at = Some(n.at.clone());
            }
        }
    }
    if n.require_closed
        && s.calls
            .iter()
            .any(|call| call.status == EbTrustCallStatusV13::Defaulted)
    {
        s.defaulted = true;
    }
    settle(c, &mut s, n)?;
    if n.require_closed && debt(&s)?.numerator > 0 {
        s.defaulted = true;
    }
    if s.defaulted && !s.closed {
        default_close(c, &mut s, n)?;
    }
    if debt(&s)?.numerator == 0 && !s.closed {
        // Full payment/exchange removes the secured debt; an open cure period
        // must not be shortened to its trigger merely because this is a leaf.
        if !s.defaulted {
            for call in &mut s.calls {
                if call.status == EbTrustCallStatusV13::Open && n.at <= call.due_at {
                    call.status = EbTrustCallStatusV13::Cured;
                    call.cured_at = Some(n.at.clone());
                }
            }
        }
        let remaining = s
            .lots
            .iter()
            .filter(|l| trust(c, l))
            .map(|l| l.property.clone())
            .collect::<Vec<_>>();
        if remaining.iter().any(|p| blocked(&s, p)) {
            return Err(v11_tail("EB surplus remains judicially restrained"));
        }
        relocate(
            &mut s,
            &remaining,
            EbTrustPropertyDomainV13::SponsorOwn,
            &c.roles.sponsor,
            &n.at,
            None,
        )?;
        let amount = s.cash[&c.roles.trust_account];
        cash(&mut s, &c.roles.trust_account, &c.roles.sponsor, amount)?;
        if !s.defaulted {
            cash(
                &mut s,
                &c.roles.sponsor,
                &c.roles.trustee,
                c.processing_fee_fen,
            )?;
        }
        for f in &c.facilities {
            if s.funded_facilities.contains(&f.facility_id)
                && !s.repaid_facilities.contains(&f.facility_id)
            {
                if n.at < f.repayment_at {
                    return Err(v11_tail("live EB facility at closure"));
                }
                cash(&mut s, &f.borrower, &f.lender, f.repayment_fen)?;
                s.repaid_facilities.insert(f.facility_id.clone());
                s.lender_debt_fen.remove(&f.facility_id);
            }
        }
        s.closed = true;
    }
    if s.closed
        && s.dividend_claims.iter().all(|claim| claim.paid)
        && s.cash[&c.roles.trust_account] > 0
    {
        let surplus = s.cash[&c.roles.trust_account];
        cash(&mut s, &c.roles.trust_account, &c.roles.sponsor, surplus)?;
    }
    s.last_at = Some(n.at.clone());
    validate(c, &s)?;
    Ok(s)
}
pub fn advance_eb_trust_margin_state_v13(
    c: &EbTrustConfigV13,
    input: &EbTrustStateV13,
    n: &EbTrustNodeV13,
    choices: &[(ActorIdV11, EbTrustActionV13)],
) -> Result<EbTrustTransitionV13, CbPricingError> {
    let mut s = enter(c, input, n)?;
    for (a, x) in choices {
        act(c, &mut s, n, a, x)?;
    }
    let state = finish(c, &s, n)?;
    let (value_coverage_fen, required_value_fen, deliverable_shares, required_shares) =
        adequacy(c, &state, &n.mark_fen, &n.at)?;
    Ok(EbTrustTransitionV13 {
        state,
        cash_residual_fen: 0,
        physical_share_residual: 0,
        bond_residual: 0,
        claim_residual_fen: ExactValueV11::from_fen(0)?,
        dividend_residual_fen: 0,
        value_coverage_fen,
        required_value_fen,
        deliverable_shares,
        required_shares,
    })
}
struct EbTrustGameV13<'a> {
    c: &'a EbTrustConfigV13,
    initial: &'a EbTrustStateV13,
    nodes: &'a [EbTrustNodeV13],
}
impl V11Game for EbTrustGameV13<'_> {
    type State = EbTrustStateV13;
    fn initial(&self) -> Self::State {
        self.initial.clone()
    }
    fn len(&self) -> usize {
        self.nodes.len()
    }
    fn at(&self, n: usize) -> &InstitutionalInstant {
        &self.nodes[n].at
    }
    fn edges(&self, n: usize) -> &[ExactEdgeV11] {
        &self.nodes[n].successors
    }
    fn stages(&self, n: usize) -> usize {
        self.nodes[n].stages.len()
    }
    fn menu(&self, n: usize, k: usize) -> (&ActorIdV11, Vec<&str>) {
        let s = &self.nodes[n].stages[k];
        (&s.actor, s.actions.iter().map(|x| x.0.as_str()).collect())
    }
    fn enter(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        enter(self.c, s, &self.nodes[n])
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
            &mut s,
            &self.nodes[n],
            &stage.actor,
            &stage.actions[a].1,
        )?;
        Ok(s)
    }
    fn finish(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        finish(self.c, s, &self.nodes[n])
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        self.c
            .opening_cash
            .keys()
            .filter(|a| *a != &self.c.roles.trust_account)
            .cloned()
            .collect()
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        if self.nodes[n]
            .stages
            .iter()
            .any(|s| !self.actors().contains(&s.actor))
        {
            return Err(invalid("unknown/nominal EB decision actor"));
        }
        Ok(())
    }
    fn terminal(&self, s: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        if !s.closed
            || self
                .c
                .dividends
                .iter()
                .any(|d| !s.processed.contains(&format!("pay:{}", d.event_id)))
            || !s.lender_debt_fen.is_empty()
            || s.dividend_claims.iter().any(|c| !c.paid)
            || s.elections.iter().any(|e| {
                matches!(
                    e.status,
                    EbTrustElectionStatusV13::Requested | EbTrustElectionStatusV13::Reserved
                )
            })
        {
            return Err(v11_tail("unresolved EB debt/delivery/dividend"));
        }
        let mut values = self
            .actors()
            .into_iter()
            .map(|a| Ok((a.clone(), ExactValueV11::from_fen(s.cash[&a])?)))
            .collect::<Result<V11Values, CbPricingError>>()?;
        for l in &s.lots {
            let owner = match &l.domain {
                EbTrustPropertyDomainV13::SponsorOwn => &l.residual_owner,
                EbTrustPropertyDomainV13::HolderDelivered(a)
                | EbTrustPropertyDomainV13::BuyerDelivered(a) => a,
                EbTrustPropertyDomainV13::SegregatedTrust(_) => {
                    return Err(v11_tail("unreleased trust title"));
                }
            };
            let v = values
                .get_mut(owner)
                .ok_or_else(|| invalid("unknown beneficial EB owner"))?;
            *v = v.checked_add(&val(&self.nodes[n]
                .mark_fen
                .times(&q(eb10_quantity(&l.property)?.into()))?)?)?;
        }
        if !s.defaulted {
            let v = values.get_mut(&self.c.roles.sponsor).expect("sponsor");
            *v = v.checked_add(&val(&self.nodes[n].sponsor_going_concern_fen)?)?;
        }
        Ok(values)
    }
}
pub fn solve_eb_trust_margin_game_v13(
    c: &EbTrustConfigV13,
    initial: &EbTrustStateV13,
    nodes: &[EbTrustNodeV13],
) -> Result<ExactGameResultV11, CbPricingError> {
    validate(c, initial)?;
    v11_solve(
        &EbTrustGameV13 { c, initial, nodes },
        &ExactVerifyConfigV11 {
            scope: CertificateScopeV11::Root,
            epsilon_fen: q(0),
            max_histories: c.max_histories,
            max_action_evaluations: c.max_histories,
            max_depth: c.max_depth,
        },
        c.max_actions_per_stage,
    )
}
pub fn verify_eb_trust_margin_deviation_v13(
    c: &EbTrustConfigV13,
    initial: &EbTrustStateV13,
    nodes: &[EbTrustNodeV13],
    profile: &ExactProfileV11,
    limits: &ExactVerifyConfigV11,
) -> Result<ExactCertificateV11, CbPricingError> {
    validate(c, initial)?;
    v11_verify(
        &EbTrustGameV13 { c, initial, nodes },
        limits,
        c.max_actions_per_stage,
        profile,
    )
}

pub type EbTrustConfig = EbTrustConfigV13;
pub type EbTrustState = EbTrustStateV13;
pub type EbTrustNode = EbTrustNodeV13;
pub type EbTrustStage = EbTrustStageV13;
pub type EbTrustAction = EbTrustActionV13;
pub type EbTrustTransition = EbTrustTransitionV13;

pub use self::advance_eb_trust_margin_state_v13 as advance_eb_trust_margin_state;
pub use self::initialize_eb_trust_margin_state_v13 as initialize_eb_trust_margin_state;
pub use self::solve_eb_trust_margin_game_v13 as solve_eb_trust_margin_game;
pub use self::solve_eb_trust_margin_game_v13 as solve_eb_trust_margin_judicial_put_game;
pub use self::verify_eb_trust_margin_deviation_v13 as verify_eb_trust_margin_deviation;
pub use self::verify_eb_trust_margin_deviation_v13 as verify_eb_trust_margin_judicial_put_deviation;

#[cfg(test)]
mod tests {
    use super::*;
    fn a(id: &str) -> ActorIdV11 {
        ActorIdV11(id.into())
    }
    fn at(day: u8) -> InstitutionalInstant {
        InstitutionalInstant {
            date: Date::from_ymd(2025, 1, day).unwrap(),
            phase: 0,
            sequence: 0,
        }
    }
    fn p(start: i64, end: i64) -> EbPropertyIntervalV10 {
        EbPropertyIntervalV10 {
            lot_id: "stock".into(),
            start,
            end,
        }
    }
    fn node(day: u8) -> EbTrustNodeV13 {
        EbTrustNodeV13 {
            at: at(day),
            cash_open: true,
            securities_open: true,
            exchange_open: true,
            observe: true,
            mark_fen: q(130),
            authority_ids: vec![],
            stages: vec![],
            successors: vec![],
            require_closed: false,
            sponsor_going_concern_fen: q(6000),
        }
    }
    fn fixture() -> EbTrustConfigV13 {
        let lot = |scope, trust| EbTrustLotV13 {
            property: scope,
            domain: if trust {
                EbTrustPropertyDomainV13::SegregatedTrust("trust".into())
            } else {
                EbTrustPropertyDomainV13::SponsorOwn
            },
            registered_owner: a(if trust { "T" } else { "S" }),
            residual_owner: a("S"),
            registered_at: at(2),
            sale_from: at(2).date,
            security_id: if trust { Some("trust".into()) } else { None },
            perfected_at: if trust { Some(at(2)) } else { None },
            eligible: true,
        };
        EbTrustConfigV13 {
            regime: EbTrustRegimeV13::SzsePublic,
            rule_date: Date::from_ymd(2026, 1, 30).unwrap(),
            csdc_profile: "2025/36".into(),
            trust_id: "trust".into(),
            calendar: ChinaExchangeCalendar::sse_2024().unwrap(),
            roles: EbTrustRolesV13 {
                sponsor: a("S"),
                trustee: a("T"),
                trust_account: a("trust"),
                dividend_payer: a("payer"),
                tax_recipient: a("tax"),
            },
            tranches: vec![EbTrustTrancheV13 {
                tranche_id: "eb".into(),
                principal_per_unit_fen: q(10000),
                exchange_price_fen: q(100),
                issue_date: Date::from_ymd(2023, 1, 1).unwrap(),
                exchange_from: at(2).date,
                exchange_through: Date::from_ymd(2025, 12, 31).unwrap(),
                put_from: at(2).date,
                put_through: Date::from_ymd(2025, 12, 31).unwrap(),
                put_per_unit_fen: 10000,
                holdings: BTreeMap::from([(a("H"), 1)]),
            }],
            opening_lots: vec![lot(p(0, 100), true), lot(p(100, 120), false)],
            opening_cash: BTreeMap::from([
                (a("S"), 100),
                (a("L"), 2000),
                (a("H"), 0),
                (a("T"), 0),
                (a("trust"), 0),
                (a("buyer"), 20000),
                (a("payer"), 10000),
                (a("tax"), 0),
            ]),
            maintenance: EbTrustMaintenanceTermsV13 {
                trigger: ExactRatio::new(3, 2).unwrap(),
                target: ExactRatio::new(3, 2).unwrap(),
                haircut: q(1),
                include_cash: true,
                trigger_on_equal: false,
                required_hits: 1,
                window: 1,
                cure_business_days: 1,
                permit_cash: true,
                permit_shares: true,
            },
            dividends: vec![],
            authorities: vec![],
            expiry_rows: vec![],
            share_topups: BTreeMap::from([("16".into(), (vec![p(100, 116)], at(3)))]),
            facilities: vec![JointFacilityOfferV11 {
                facility_id: "facility".into(),
                lender: a("L"),
                borrower: a("S"),
                advance_fen: 2000,
                repayment_fen: 2020,
                funding_at: at(3),
                repayment_at: at(3),
                collateral_lots: vec![],
                max_ltv: q(1),
            }],
            trades: vec![
                EbTrustTradeV13 {
                    trade_id: "default".into(),
                    buyer: a("buyer"),
                    property: vec![p(0, 100)],
                    total_fen: 12000,
                    at: at(3),
                },
                EbTrustTradeV13 {
                    trade_id: "put".into(),
                    buyer: a("buyer"),
                    property: vec![p(0, 100)],
                    total_fen: 13000,
                    at: at(3),
                },
            ],
            default_trade_id: Some("default".into()),
            default_discharge_authority: Some("resolved-final-enforcement".into()),
            put_trade_id: Some("put".into()),
            processing_fee_fen: 10,
            max_histories: 100000,
            max_actions_per_stage: 16,
            max_depth: 128,
        }
    }
    fn election(kind: EbTrustElectionKindV13, id: &str, day: u8) -> EbTrustActionV13 {
        EbTrustActionV13::Elect {
            election_id: id.into(),
            tranche_id: "eb".into(),
            kind,
            units: 1,
            settle_at: at(day),
        }
    }
    fn limits() -> ExactVerifyConfigV11 {
        ExactVerifyConfigV11 {
            scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
            epsilon_fen: q(0),
            max_histories: 100000,
            max_action_evaluations: 100000,
            max_depth: 128,
        }
    }
    #[test]
    fn funded_cures_exact_payoffs_and_three_role_game() {
        let c = fixture();
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let (value, required, have, need) = adequacy(&c, &s, &q(130), &at(3)).unwrap();
        assert_eq!(
            (value, required, have, need),
            (q(13000), q(15000), 100, 100)
        );
        assert_eq!(
            crate::governance::v11_ceil(&ExactRatio::new(2000, 130).unwrap()).unwrap(),
            16
        );
        let mut n = node(3);
        n.require_closed = true;
        n.stages = vec![
            EbTrustStageV13 {
                actor: a("S"),
                actions: vec![
                    (
                        "shares".into(),
                        EbTrustActionV13::PostShares {
                            topup_id: "16".into(),
                        },
                    ),
                    (
                        "cash".into(),
                        EbTrustActionV13::RequestFacility {
                            facility_id: "facility".into(),
                        },
                    ),
                    ("default".into(), EbTrustActionV13::DeclareDefault),
                ],
            },
            EbTrustStageV13 {
                actor: a("L"),
                actions: vec![
                    (
                        "accept".into(),
                        EbTrustActionV13::AcceptFacility {
                            facility_id: "facility".into(),
                            accept: true,
                        },
                    ),
                    (
                        "reject".into(),
                        EbTrustActionV13::AcceptFacility {
                            facility_id: "facility".into(),
                            accept: false,
                        },
                    ),
                    ("wait".into(), EbTrustActionV13::Wait),
                ],
            },
            EbTrustStageV13 {
                actor: a("H"),
                actions: vec![
                    (
                        "exchange".into(),
                        election(EbTrustElectionKindV13::Exchange, "exchange", 3),
                    ),
                    (
                        "put".into(),
                        election(EbTrustElectionKindV13::Put, "put", 3),
                    ),
                    ("wait".into(), EbTrustActionV13::Wait),
                ],
            },
        ];
        for (mode, want) in [("shares", 8690), ("cash", 8670), ("default", 4700)] {
            let mut choices = vec![(
                a("S"),
                match mode {
                    "shares" => EbTrustActionV13::PostShares {
                        topup_id: "16".into(),
                    },
                    "cash" => EbTrustActionV13::RequestFacility {
                        facility_id: "facility".into(),
                    },
                    _ => EbTrustActionV13::DeclareDefault,
                },
            )];
            if mode == "cash" {
                choices.push((
                    a("L"),
                    EbTrustActionV13::AcceptFacility {
                        facility_id: "facility".into(),
                        accept: true,
                    },
                ));
            }
            if mode != "default" {
                choices.push((a("H"), election(EbTrustElectionKindV13::Exchange, "e", 3)));
            }
            let t = advance_eb_trust_margin_state_v13(&c, &s, &n, &choices).unwrap();
            let nodes = [n.clone()];
            let game = EbTrustGameV13 {
                c: &c,
                initial: &s,
                nodes: &nodes,
            };
            let values = game.terminal(&t.state, 0).unwrap();
            assert_eq!(values[&a("S")], ExactValueV11::new(want, 1).unwrap());
            assert_eq!(
                (
                    t.cash_residual_fen,
                    t.physical_share_residual,
                    t.bond_residual,
                    t.dividend_residual_fen
                ),
                (0, 0, 0, 0)
            );
            if mode != "default" {
                assert_eq!(values[&a("H")], ExactValueV11::new(13000, 1).unwrap());
                assert_eq!(
                    t.state.cash[&a("S")] + t.state.cash[&a("L")] + t.state.cash[&a("T")],
                    2100
                );
            }
        }
        let solved = solve_eb_trust_margin_game_v13(&c, &s, &[n.clone()]).unwrap();
        assert_eq!(
            solved.values_fen[&a("S")],
            ExactValueV11::new(8690, 1).unwrap()
        );
        assert_eq!(
            verify_eb_trust_margin_deviation_v13(&c, &s, &[n.clone()], &solved.policy, &limits())
                .unwrap()
                .epsilon_equilibrium,
            Some(true)
        );
        let mut bad = solved.policy.clone();
        for (k, v) in &mut bad.choices {
            if k.actor == a("S") {
                *v = "default".into();
            }
        }
        let cert =
            verify_eb_trust_margin_deviation_v13(&c, &s, &[n.clone()], &bad, &limits()).unwrap();
        assert_eq!(
            cert.actors
                .iter()
                .find(|d| d.actor == a("S"))
                .unwrap()
                .root_gain_fen,
            q(3990)
        );
        let mut bad = solved.policy.clone();
        for (k, v) in &mut bad.choices {
            if k.actor == a("L") && v == "accept" {
                *v = "reject".into();
            }
        }
        let cert =
            verify_eb_trust_margin_deviation_v13(&c, &s, &[n.clone()], &bad, &limits()).unwrap();
        let lender = cert.actors.iter().find(|d| d.actor == a("L")).unwrap();
        assert_eq!(lender.root_gain_fen, q(0));
        assert_eq!(lender.max_subgame_gain_fen, q(20));
        let mut lower = n.clone();
        lower.mark_fen = q(80);
        let lower_solved = solve_eb_trust_margin_game_v13(&c, &s, &[lower.clone()]).unwrap();
        assert_eq!(
            lower_solved.values_fen[&a("H")],
            ExactValueV11::new(10000, 1).unwrap()
        );
        assert_eq!(
            lower_solved.values_fen[&a("S")],
            ExactValueV11::new(10690, 1).unwrap()
        );
        assert_eq!(
            verify_eb_trust_margin_deviation_v13(&c, &s, &[lower], &lower_solved.policy, &limits())
                .unwrap()
                .epsilon_equilibrium,
            Some(true)
        );
        let mut budget = limits();
        budget.max_histories = 1;
        assert!(
            verify_eb_trust_margin_deviation_v13(&c, &s, &[n], &solved.policy, &budget)
                .unwrap()
                .epsilon_equilibrium
                .is_none()
        );
    }
    #[test]
    fn value_cure_cannot_replace_deliverable_stock_and_clocks_stay_distinct() {
        let mut c = fixture();
        c.tranches[0].exchange_price_fen = q(80);
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let n = node(3);
        let t = advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &n,
            &[
                (
                    a("S"),
                    EbTrustActionV13::RequestFacility {
                        facility_id: "facility".into(),
                    },
                ),
                (
                    a("L"),
                    EbTrustActionV13::AcceptFacility {
                        facility_id: "facility".into(),
                        accept: true,
                    },
                ),
            ],
        )
        .unwrap();
        assert_eq!((t.deliverable_shares, t.required_shares), (100, 125));
        assert_eq!(t.value_coverage_fen, t.required_value_fen);
        assert_eq!(t.state.calls[0].status, EbTrustCallStatusV13::Open);
        let mut bad = t.state.clone();
        bad.lender_debt_fen.clear();
        assert!(advance_eb_trust_margin_state_v13(&c, &bad, &node(6), &[]).is_err());
        bad = t.state.clone();
        bad.lots[0].perfected_at = Some(at(3));
        assert!(advance_eb_trust_margin_state_v13(&c, &bad, &node(6), &[]).is_err());
        let mut later = node(7);
        later.observe = false;
        let expired = advance_eb_trust_margin_state_v13(&c, &t.state, &later, &[]).unwrap();
        assert_eq!(
            expired.state.calls[0].status,
            EbTrustCallStatusV13::Defaulted
        );
        assert!(
            advance_eb_trust_margin_state_v13(
                &c,
                &expired.state,
                &node(8),
                &[(a("S"), EbTrustActionV13::PostCash { amount_fen: 1 })]
            )
            .is_err()
        );
    }
    #[test]
    fn put_precedes_exchange_and_custody_without_double_retirement() {
        let c = fixture();
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let t = advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &node(3),
            &[
                (
                    a("H"),
                    election(EbTrustElectionKindV13::Exchange, "exchange-first", 3),
                ),
                (
                    a("H"),
                    election(EbTrustElectionKindV13::Put, "put-second", 3),
                ),
                (
                    a("H"),
                    EbTrustActionV13::CustodyTransfer {
                        tranche_id: "eb".into(),
                        to: a("L"),
                    },
                ),
            ],
        )
        .unwrap();
        assert_eq!(t.state.debts["eb"].retired_cash, 1);
        assert_eq!(t.state.debts["eb"].retired_exchange, 0);
        assert_eq!(
            t.state.elections[0].status,
            EbTrustElectionStatusV13::Failed
        );
        assert_eq!(t.state.cash[&a("H")], 10000);
        let mut bad = t.state;
        bad.debts.get_mut("eb").unwrap().retired_exchange += 1;
        assert!(advance_eb_trust_margin_state_v13(&c, &bad, &node(6), &[]).is_err());
    }
    #[test]
    fn trust_scope_and_exact_overlap_promotion_share_the_v10_core() {
        let mut c = fixture();
        let order = |id: &str, scope, status| EbJudicialOrderV10 {
            order_id: id.into(),
            claim_id: "court".into(),
            registered_at: at(3),
            scope: vec![scope],
            requested_shares: 60,
            initial_status: status,
            expiry: EbFreezeExpiryV10::Never,
            freezes_fruits: false,
        };
        let first = order("first", p(0, 60), EbOrderStatusV10::EffectiveFreeze);
        let mut second = order(
            "second",
            p(40, 80),
            EbOrderStatusV10::Waiting { queue_order: 2 },
        );
        second.requested_shares = 40;
        c.authorities = vec![EbTrustAuthorityV13 {
            authority_id: "issue".into(),
            at: at(3),
            property: vec![p(0, 80)],
            statutory_trust_exception: false,
            court_claim_ids: BTreeSet::from(["court".into()]),
            events: vec![
                EbJudicialLegalEventV10::Issue(first),
                EbJudicialLegalEventV10::Issue(second),
            ],
        }];
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let mut n = node(3);
        n.authority_ids = vec!["issue".into()];
        assert!(advance_eb_trust_margin_state_v13(&c, &s, &n, &[]).is_err());
        c.authorities[0].statutory_trust_exception = true;
        let t = advance_eb_trust_margin_state_v13(&c, &s, &n, &[]).unwrap();
        assert_eq!(t.deliverable_shares, 20);
        assert!(
            t.state
                .registry
                .activations
                .iter()
                .any(|a| a.order_id == "second"
                    && a.property == p(60, 80)
                    && matches!(a.status, EbOrderStatusV10::EffectiveFreeze))
        );
        c.authorities.push(EbTrustAuthorityV13 {
            authority_id: "release".into(),
            at: at(6),
            property: vec![p(0, 50)],
            statutory_trust_exception: true,
            court_claim_ids: BTreeSet::from(["court".into()]),
            events: vec![EbJudicialLegalEventV10::Release {
                order_id: "first".into(),
                scope: vec![p(0, 50)],
            }],
        });
        let mut n = node(6);
        n.authority_ids = vec!["release".into()];
        let u = advance_eb_trust_margin_state_v13(&c, &t.state, &n, &[]).unwrap();
        assert!(
            u.state
                .registry
                .activations
                .iter()
                .any(|a| a.order_id == "second"
                    && a.property == p(40, 50)
                    && matches!(a.status, EbOrderStatusV10::EffectiveFreeze))
        );
        assert_eq!(u.physical_share_residual, 0);
        let mut n = node(7);
        n.authority_ids = vec!["release".into()];
        assert!(advance_eb_trust_margin_state_v13(&c, &u.state, &n, &[]).is_err());
        let mut c = fixture();
        let mut excess = order("own", p(100, 120), EbOrderStatusV10::EffectiveFreeze);
        excess.requested_shares = 20;
        c.authorities = vec![EbTrustAuthorityV13 {
            authority_id: "excess".into(),
            at: at(3),
            property: vec![p(100, 120)],
            statutory_trust_exception: false,
            court_claim_ids: BTreeSet::from(["court".into()]),
            events: vec![EbJudicialLegalEventV10::Issue(excess)],
        }];
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let mut n = node(3);
        n.authority_ids = vec!["excess".into()];
        let t = advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &n,
            &[(a("H"), election(EbTrustElectionKindV13::Exchange, "e", 3))],
        )
        .unwrap();
        assert_eq!(t.state.debts["eb"].retired_exchange, 1);
    }
    #[test]
    fn dividend_record_entitlement_survives_exchange_and_all_source_cash_closes() {
        for rule in [
            EbGameDividendRule::FullPassThrough,
            EbGameDividendRule::EscrowRetention,
            EbGameDividendRule::ConversionPriceAdjust,
            EbGameDividendRule::CumulativeExcess {
                threshold_minor_units_per_share: 1,
            },
        ] {
            let mut c = fixture();
            c.dividends = vec![EbTrustDividendTermsV13 {
                event_id: "div".into(),
                record_at: at(3),
                ex_at: at(3),
                pay_at: at(6),
                gross_per_share_fen: 2,
                tax_per_share_fen: 0,
                record_beneficiaries: vec![],
                rule: rule.clone(),
            }];
            c.opening_cash.insert(a("trust"), 1000);
            let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
            let t = advance_eb_trust_margin_state_v13(
                &c,
                &s,
                &node(3),
                &[
                    (
                        a("S"),
                        EbTrustActionV13::PostShares {
                            topup_id: "16".into(),
                        },
                    ),
                    (
                        a("H"),
                        election(EbTrustElectionKindV13::Exchange, "exchange", 3),
                    ),
                ],
            )
            .unwrap();
            let before = t.state.cash[&a("H")];
            let u = advance_eb_trust_margin_state_v13(&c, &t.state, &node(6), &[]).unwrap();
            assert!(u.state.dividend_claims.iter().all(|c| c.paid));
            assert_eq!(u.state.cash[&a("payer")], 9760);
            match rule {
                EbGameDividendRule::FullPassThrough => {
                    assert_eq!(u.state.cash[&a("H")] - before, 200)
                }
                EbGameDividendRule::CumulativeExcess { .. } => {
                    assert_eq!(u.state.cash[&a("H")] - before, 100)
                }
                _ => assert_eq!(u.state.cash[&a("H")] - before, 0),
            }
            let again = advance_eb_trust_margin_state_v13(&c, &u.state, &node(7), &[]).unwrap();
            assert_eq!(again.state.cash, u.state.cash);
            assert_eq!(again.dividend_residual_fen, 0);
        }
    }
    #[test]
    fn equal_rank_default_uses_stable_id_fractional_allocation() {
        let mut c = fixture();
        c.tranches[0].holdings = BTreeMap::from([(a("H"), 1), (a("L"), 1)]);
        c.trades[0].total_fen = 10001;
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let t = advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &node(3),
            &[(a("S"), EbTrustActionV13::DeclareDefault)],
        )
        .unwrap();
        assert_eq!(t.state.cash[&a("H")], 5001);
        assert_eq!(t.state.cash[&a("L")] - 2000, 5000);
        assert_eq!(t.state.debts["eb"].discharged_fen, q(9999));
        assert_eq!(t.claim_residual_fen.numerator, 0);
    }
    #[test]
    fn provisional_delivery_cancellation_and_checkpoint_completeness() {
        let c = fixture();
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let n = node(3);
        let pending = EbTrustActionV13::Elect {
            election_id: "pending".into(),
            tranche_id: "eb".into(),
            kind: EbTrustElectionKindV13::Exchange,
            units: 1,
            settle_at: at(7),
        };
        let t = advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &n,
            &[
                (
                    a("S"),
                    EbTrustActionV13::PostShares {
                        topup_id: "16".into(),
                    },
                ),
                (a("H"), pending),
            ],
        )
        .unwrap();
        assert_eq!(
            t.state.elections[0].status,
            EbTrustElectionStatusV13::Reserved
        );
        assert_eq!(eb10_count(&t.state.elections[0].reserved).unwrap(), 100);
        assert_eq!(t.state.debts["eb"].retired_exchange, 0);
        let u = advance_eb_trust_margin_state_v13(
            &c,
            &t.state,
            &node(6),
            &[(
                a("H"),
                EbTrustActionV13::CancelElection {
                    election_id: "pending".into(),
                },
            )],
        )
        .unwrap();
        assert!(u.state.elections[0].reserved.is_empty());
        assert_eq!(u.state.debts["eb"].holdings[&a("H")], 1);
        let done = advance_eb_trust_margin_state_v13(&c, &t.state, &node(7), &[]).unwrap();
        assert_eq!(done.state.debts["eb"].retired_exchange, 1);
        let mut broken = t.state.clone();
        broken.elections[0].reserved.clear();
        assert!(advance_eb_trust_margin_state_v13(&c, &broken, &node(6), &[]).is_err());
        let mut c = fixture();
        c.dividends = vec![EbTrustDividendTermsV13 {
            event_id: "d".into(),
            record_at: at(3),
            ex_at: at(3),
            pay_at: at(6),
            gross_per_share_fen: 1,
            tax_per_share_fen: 0,
            record_beneficiaries: vec![],
            rule: EbGameDividendRule::EscrowRetention,
        }];
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let mut t = advance_eb_trust_margin_state_v13(&c, &s, &node(3), &[])
            .unwrap()
            .state;
        t.dividend_claims.pop();
        assert!(advance_eb_trust_margin_state_v13(&c, &t, &node(6), &[]).is_err());
    }
    #[test]
    fn role_aliases_zero_probability_and_exact_epsilon_boundary() {
        let mut c = fixture();
        c.tranches[0].holdings = BTreeMap::from([(a("S"), 1)]);
        c.facilities[0].lender = a("S");
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let t = advance_eb_trust_margin_state_v13(
            &c,
            &s,
            &node(3),
            &[
                (
                    a("S"),
                    EbTrustActionV13::PostShares {
                        topup_id: "16".into(),
                    },
                ),
                (
                    a("S"),
                    election(EbTrustElectionKindV13::Exchange, "self", 3),
                ),
            ],
        )
        .unwrap();
        let nodes = [node(3)];
        let game = EbTrustGameV13 {
            c: &c,
            initial: &s,
            nodes: &nodes,
        };
        let values = game.terminal(&t.state, 0).unwrap();
        assert_eq!(values[&a("S")], ExactValueV11::new(21690, 1).unwrap());
        let mut c = fixture();
        c.maintenance.trigger = q(1);
        c.maintenance.target = q(1);
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let mut root = node(2);
        root.observe = false;
        root.successors = vec![
            ExactEdgeV11 {
                child: 1,
                probability: q(0),
                discount: q(1),
            },
            ExactEdgeV11 {
                child: 2,
                probability: q(1),
                discount: q(1),
            },
        ];
        let mut poison = node(3);
        poison.cash_open = false;
        poison.require_closed = true;
        let mut choice = node(3);
        choice.require_closed = true;
        choice.stages = vec![EbTrustStageV13 {
            actor: a("H"),
            actions: vec![
                (
                    "exchange".into(),
                    election(EbTrustElectionKindV13::Exchange, "e", 3),
                ),
                ("put".into(), election(EbTrustElectionKindV13::Put, "p", 3)),
            ],
        }];
        let nodes = [root, poison, choice];
        let solved = solve_eb_trust_margin_game_v13(&c, &s, &nodes).unwrap();
        let mut bad = solved.policy.clone();
        for x in bad.choices.values_mut() {
            *x = "put".into();
        }
        let mut l = limits();
        l.epsilon_fen = q(3000);
        let cert = verify_eb_trust_margin_deviation_v13(&c, &s, &nodes, &bad, &l).unwrap();
        assert_eq!(cert.epsilon_equilibrium, Some(true));
        assert_eq!(
            cert.actors
                .iter()
                .find(|d| d.actor == a("H"))
                .unwrap()
                .root_gain_fen,
            q(3000)
        );
        l.epsilon_fen = q(2999);
        assert_eq!(
            verify_eb_trust_margin_deviation_v13(&c, &s, &nodes, &bad, &l)
                .unwrap()
                .epsilon_equilibrium,
            Some(false)
        );
    }
    #[test]
    fn multi_holder_dividends_use_resolved_record_slices() {
        let mut c = fixture();
        c.tranches[0].holdings = BTreeMap::from([(a("H"), 1), (a("L"), 1)]);
        c.dividends = vec![EbTrustDividendTermsV13 {
            event_id: "split".into(),
            record_at: at(3),
            ex_at: at(3),
            pay_at: at(6),
            gross_per_share_fen: 2,
            tax_per_share_fen: 0,
            record_beneficiaries: vec![(p(0, 50), a("H")), (p(50, 100), a("L"))],
            rule: EbGameDividendRule::FullPassThrough,
        }];
        let s = initialize_eb_trust_margin_state_v13(&c).unwrap();
        let t = advance_eb_trust_margin_state_v13(&c, &s, &node(3), &[]).unwrap();
        let paid = advance_eb_trust_margin_state_v13(&c, &t.state, &node(6), &[]).unwrap();
        assert_eq!(paid.state.cash[&a("H")], 100);
        assert_eq!(paid.state.cash[&a("L")], 2100);
        assert_eq!(paid.state.cash[&a("payer")], 9760);
    }
}
