use super::*;

// Share title intervals stay single-counted; permissions do not replace queue occupancy.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct EbPropertyIntervalV10 {
    pub lot_id: String,
    pub start: i64,
    pub end: i64,
}
#[derive(Clone, Debug)]
pub enum EbFreezeExpiryV10 {
    Never,
    Absolute {
        legal_through: Date,
        registry_release_at: InstitutionalInstant,
    },
    ActivationRelative {
        rule_id: String,
    },
}
#[derive(Clone, Debug)]
pub struct EbActivationExpiryRowV10 {
    pub rule_id: String,
    pub activated_at: InstitutionalInstant,
    pub legal_through: Date,
    pub registry_release_at: InstitutionalInstant,
}
#[derive(Clone, Debug)]
pub enum EbOrderStatusV10 {
    Waiting { queue_order: u32 },
    EffectiveFreeze,
    JudicialMark,
}
#[derive(Clone, Debug)]
pub struct EbJudicialOrderV10 {
    pub order_id: String,
    pub claim_id: String,
    pub registered_at: InstitutionalInstant,
    pub scope: Vec<EbPropertyIntervalV10>,
    pub requested_shares: u64,
    pub initial_status: EbOrderStatusV10,
    pub expiry: EbFreezeExpiryV10,
    pub freezes_fruits: bool,
}
#[derive(Clone, Debug)]
pub struct EbOrderActivationV10 {
    pub order_id: String,
    pub property: EbPropertyIntervalV10,
    pub status: EbOrderStatusV10,
    pub activated_at: Option<InstitutionalInstant>,
    pub legal_through: Option<Date>,
    pub registry_release_at: Option<InstitutionalInstant>,
}
#[derive(Clone, Debug)]
pub struct EbCourtClaimV10 {
    pub claim_id: String,
    pub creditor_id: String,
    pub cap_fen: Fen,
    pub recovered_fen: Fen,
}
#[derive(Clone, Debug)]
pub enum EbCashClaimRefV10 {
    Tranche(usize),
    CourtClaim(String),
    SponsorSurplus,
}
#[derive(Clone, Debug)]
pub struct EbControlledProceedsRuleV10 {
    pub instruction_id: String,
    pub controlling_order_id: String,
    pub property: Vec<EbPropertyIntervalV10>,
    pub ranked_claim_groups: Vec<Vec<EbCashClaimRefV10>>,
}
#[derive(Clone, Debug)]
pub enum EbJudicialLegalEventV10 {
    Issue(EbJudicialOrderV10),
    Release {
        order_id: String,
        scope: Vec<EbPropertyIntervalV10>,
    },
    Renew {
        order_id: String,
        scope: Vec<EbPropertyIntervalV10>,
        registered_at: InstitutionalInstant,
        expiry: EbFreezeExpiryV10,
    },
    AuthorizeDisposal(EbControlledProceedsRuleV10),
    ResolveFruitProceeds {
        cash_id: String,
        rule: EbControlledProceedsRuleV10,
    },
    ReleaseControlledCash {
        cash_id: String,
        amount_fen: Fen,
        instruction_id: String,
    },
}
#[derive(Clone, Debug)]
pub enum EbNodeKindV10 {
    ExchangeSession,
    LegalOnly,
    SettlementOnly,
}
#[derive(Clone, Debug)]
pub struct EbAuctionBookV10 {
    pub auction_id: String,
    pub sequence: u32,
    pub bids: Vec<EbJudicialAuctionBid>,
    pub settlement_deadline: InstitutionalInstant,
    pub earliest_court_release: InstitutionalInstant,
    pub cost_per_settled_share_fen: Fen,
    pub nonrefundable_cost_fen: Fen,
}
#[derive(Clone, Debug)]
pub struct EbDisposalRequestV10 {
    pub auction_id: String,
    pub property: Vec<EbPropertyIntervalV10>,
    pub reserve_price_fen: Fen,
    pub authorization_id: Option<String>,
}
#[derive(Clone, Debug)]
pub struct EbAuctionAwardV10 {
    pub award_id: String,
    pub auction_id: String,
    pub bidder_id: String,
    pub property: Vec<EbPropertyIntervalV10>,
    pub uniform_price_fen: Fen,
    pub deadline: InstitutionalInstant,
    pub earliest_court_release: InstitutionalInstant,
    pub proceeds_rule: Option<EbControlledProceedsRuleV10>,
}
#[derive(Clone, Debug)]
pub struct EbAuctionSettlementV10 {
    pub award_id: String,
    pub settled_property: Vec<EbPropertyIntervalV10>,
    pub cash_paid_fen: Fen,
    pub final_attempt: bool,
}
#[derive(Clone, Debug)]
pub struct EbBidderAccountV10 {
    pub bidder_id: String,
    pub cash_fen: Fen,
    pub committed_cash_fen: Fen,
    pub purchased_property: Vec<EbPropertyIntervalV10>,
}
#[derive(Clone, Debug)]
pub struct EbFruitEntitlementV10 {
    pub event_id: String,
    pub record_at: InstitutionalInstant,
    pub payment_at: InstitutionalInstant,
    pub property: Vec<EbPropertyIntervalV10>,
    pub amount_fen: Fen,
    pub restraining_orders: Vec<String>,
    pub proceeds_rule: Option<EbControlledProceedsRuleV10>,
}
#[derive(Clone, Debug)]
pub struct EbControlledCashV10 {
    pub cash_id: String,
    pub balance_fen: Fen,
    pub earliest_release: InstitutionalInstant,
    pub restraining_orders: Vec<String>,
    pub proceeds_rule: Option<EbControlledProceedsRuleV10>,
}
#[derive(Clone, Debug)]
pub struct EbRefinancingPackageV10 {
    pub package_id: String,
    pub offers: Vec<EbRolloverFacilityOffer>,
    pub consent_order: Vec<InstitutionalActor>,
    pub eligible_collateral: Vec<EbPropertyIntervalV10>,
    pub joint_max_ltv: ExactRatio,
}
#[derive(Clone, Debug)]
pub struct EbSponsorPlanV10 {
    pub cash_topup_fen: Fen,
    pub share_topups: Vec<EbPropertyIntervalV10>,
    pub fee_fen: Fen,
    pub strategic_default: bool,
    pub disposals: Vec<EbDisposalRequestV10>,
    pub financing_package_id: Option<String>,
}
#[derive(Clone, Debug)]
pub enum EbJudicialActionV10 {
    Sponsor(EbSponsorPlanV10),
    Consent {
        actor: InstitutionalActor,
        package_id: String,
        accept: bool,
    },
    Exchange {
        tranche: usize,
        units: u64,
    },
}
#[derive(Clone, Debug)]
pub struct EbJudicialStageV10 {
    pub actor: InstitutionalActor,
    pub actions: Vec<(String, EbJudicialActionV10)>,
}
#[derive(Clone, Debug)]
pub struct EbHolderDeliveredLotV10 {
    pub property: EbPropertyIntervalV10,
    pub delivered_at: InstitutionalInstant,
    pub sale_eligible_date: Date,
}
#[derive(Clone, Debug)]
pub struct EbJudicialFreezeRolloverStateV10 {
    /// Detached dividend creditors, keyed by configured event and tranche.
    pub dividend_payees: BTreeMap<(usize, usize), InstitutionalActor>,
    pub pool: EbGamePoolState,
    pub tranches: Vec<EbTrancheTerms>,
    pub slices: Vec<EbShareSlice>,
    pub unpledged_slices: Vec<EbShareSlice>,
    pub orders: Vec<EbJudicialOrderV10>,
    pub activations: Vec<EbOrderActivationV10>,
    pub permissions: Vec<EbControlledProceedsRuleV10>,
    pub court_claims: BTreeMap<String, EbCourtClaimV10>,
    pub court_cash: Vec<EbControlledCashV10>,
    pub fruit_entitlements: Vec<EbFruitEntitlementV10>,
    pub awards: Vec<EbAuctionAwardV10>,
    pub bidder_accounts: BTreeMap<String, EbBidderAccountV10>,
    pub lender_cash_fen: BTreeMap<String, Fen>,
    pub refinancing_lenders: BTreeMap<usize, String>,
    pub holder_cash_accounts_fen: Vec<Fen>,
    pub holder_delivered_property: Vec<Vec<EbHolderDeliveredLotV10>>,
    pub last_processed: Option<InstitutionalInstant>,
    pub last_interest_accrual_date: Date,
    pub rolls: usize,
}
#[derive(Clone, Debug)]
pub struct EbJudicialFreezeRolloverNodeV10 {
    pub at: InstitutionalInstant,
    pub kind: EbNodeKindV10,
    pub exchange_session: Option<EbPoolSession>,
    pub observed_mark_fen: ExactRatio,
    pub issuer_default: bool,
    pub underlying_default: bool,
    pub cash_settlement_open: bool,
    pub securities_settlement_open: bool,
    pub cash_account_gross_growth: ExactRatio,
    pub legal_events: Vec<EbJudicialLegalEventV10>,
    pub auctions: Vec<EbAuctionBookV10>,
    pub auction_settlements: Vec<EbAuctionSettlementV10>,
    pub facilities: Vec<EbRefinancingPackageV10>,
    pub stages: Vec<EbJudicialStageV10>,
    pub successors: Vec<(usize, f64)>,
}
#[derive(Clone, Debug)]
pub struct EbJudicialFreezeRolloverGameConfigV10 {
    pub base: EbJudicialFreezeRolloverTerms,
    pub initial: EbJudicialFreezeRolloverStateV10,
    pub activation_expiry_table: Vec<EbActivationExpiryRowV10>,
    pub max_auctions_per_node: usize,
    pub max_awards: usize,
    pub max_actions_per_stage: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug)]
pub struct EbJudicialFreezeRolloverTransitionV10 {
    pub state: EbJudicialFreezeRolloverStateV10,
    pub cash_transfers: Vec<InstitutionalCashTransfer>,
    pub newly_settled_shares: u64,
    pub cash_residual_fen: i128,
    pub title_residual: i128,
    pub debt_residual_fen: i128,
}
#[derive(Clone, Debug)]
pub struct EbJudicialFreezeRolloverGameReportV10 {
    pub actor_values_cny: BTreeMap<InstitutionalActor, f64>,
    pub policy: FrozenInstitutionalPolicy,
    pub explored_histories: usize,
    pub independent_deviation_residual: Option<f64>,
}
pub enum EbJudicialDeviationProblem<'a> {
    Wave9 {
        config: &'a EbJudicialFreezeRolloverGameConfig,
        nodes: &'a [EbJudicialFreezeRolloverNode],
        policy: &'a [EbJudicialFreezeRolloverPolicyEntry],
    },
    Extended {
        config: &'a EbJudicialFreezeRolloverGameConfigV10,
        nodes: &'a [EbJudicialFreezeRolloverNodeV10],
        policy: &'a FrozenInstitutionalPolicy,
    },
}

pub(super) fn eb10_property(s: &EbShareSlice) -> EbPropertyIntervalV10 {
    EbPropertyIntervalV10 {
        lot_id: s.lot_id.clone(),
        start: s.share_start,
        end: s.share_end,
    }
}
pub(super) fn eb10_quantity(p: &EbPropertyIntervalV10) -> Result<u64, CbPricingError> {
    if p.start < 0 || p.end < p.start {
        return Err(invalid("invalid physical interval"));
    }
    u64::try_from(p.end - p.start).map_err(|_| invalid("property quantity overflow"))
}
pub(crate) fn eb10_count(p: &[EbPropertyIntervalV10]) -> Result<u64, CbPricingError> {
    p.iter().try_fold(0u64, |a, p| {
        a.checked_add(eb10_quantity(p)?)
            .ok_or_else(|| invalid("property sum overflow"))
    })
}
pub(super) fn eb10_overlap(a: &EbPropertyIntervalV10, b: &EbPropertyIntervalV10) -> bool {
    a.lot_id == b.lot_id && a.start < b.end && b.start < a.end
}
pub(super) fn eb10_inside(a: &EbPropertyIntervalV10, b: &EbPropertyIntervalV10) -> bool {
    a.lot_id == b.lot_id && a.start >= b.start && a.end <= b.end
}
pub(super) fn eb10_disjoint(p: &[EbPropertyIntervalV10]) -> Result<(), CbPricingError> {
    for (i, a) in p.iter().enumerate() {
        eb10_quantity(a)?;
        if p[..i].iter().any(|b| eb10_overlap(a, b)) {
            return Err(invalid("duplicate/overlapping physical intervals"));
        }
    }
    Ok(())
}
pub(super) fn eb10_subtract(
    p: &[EbPropertyIntervalV10],
    cuts: &[EbPropertyIntervalV10],
) -> Vec<EbPropertyIntervalV10> {
    let mut parts = p.to_vec();
    for cut in cuts {
        let mut next = vec![];
        for a in parts {
            if !eb10_overlap(&a, cut) {
                next.push(a);
                continue;
            }
            if a.start < cut.start {
                next.push(EbPropertyIntervalV10 {
                    end: cut.start,
                    ..a.clone()
                });
            }
            if cut.end < a.end {
                next.push(EbPropertyIntervalV10 {
                    start: cut.end,
                    ..a
                });
            }
        }
        parts = next;
    }
    parts
}
pub(super) fn eb10_take(
    p: &[EbPropertyIntervalV10],
    mut q: u64,
) -> Result<Vec<EbPropertyIntervalV10>, CbPricingError> {
    let mut out = vec![];
    for a in p {
        let take = q.min(eb10_quantity(a)?);
        if take > 0 {
            out.push(EbPropertyIntervalV10 {
                end: a.start + i64::try_from(take).map_err(|_| invalid("interval overflow"))?,
                ..a.clone()
            });
            q -= take;
        }
    }
    if q > 0 {
        return Err(invalid("physical allocation shortfall"));
    }
    Ok(out)
}
fn eb10_legacy(s: &EbJudicialFreezeRolloverStateV10) -> EbJudicialFreezeRolloverState {
    EbJudicialFreezeRolloverState {
        pool: s.pool.clone(),
        tranches: s.tranches.clone(),
        slices: s.slices.clone(),
        orders: vec![],
        court_cash: vec![],
        auction_receivables: vec![],
        lender_cash_fen: s.lender_cash_fen.clone(),
        refinancing_lenders: s.refinancing_lenders.clone(),
        competing_creditor_recoveries_fen: BTreeMap::new(),
        order_recoveries_fen: BTreeMap::new(),
        paid_by_tranche_fen: s.holder_cash_accounts_fen.clone(),
        rolls: s.rolls,
    }
}
fn eb10_partition(
    s: &mut EbJudicialFreezeRolloverStateV10,
    p: &[EbPropertyIntervalV10],
    max: usize,
) -> Result<(), CbPricingError> {
    let mut legacy = eb10_legacy(s);
    for a in p {
        let ids = legacy
            .slices
            .iter()
            .filter(|x| eb10_overlap(&eb10_property(x), a))
            .map(|x| x.slice_id.clone())
            .collect::<Vec<_>>();
        for id in ids {
            judicial_split(&mut legacy, &id, &[a.start, a.end], max)?;
        }
    }
    s.pool = legacy.pool;
    s.slices = legacy.slices;
    Ok(())
}
fn eb10_physical(s: &EbJudicialFreezeRolloverStateV10) -> Result<u128, CbPricingError> {
    let mut all = s
        .slices
        .iter()
        .chain(&s.unpledged_slices)
        .map(eb10_property)
        .collect::<Vec<_>>();
    for h in &s.holder_delivered_property {
        all.extend(h.iter().map(|l| l.property.clone()));
    }
    for b in s.bidder_accounts.values() {
        all.extend(b.purchased_property.clone());
    }
    eb10_disjoint(&all)?;
    Ok(u128::from(eb10_count(&all)?))
}
fn eb10_cash(s: &EbJudicialFreezeRolloverStateV10) -> Result<Fen, CbPricingError> {
    let mut total = inst_add(
        s.pool.pool.collateral_cash_minor_units,
        s.pool.pool.sponsor_free_cash_minor_units,
    )?;
    for q in s
        .lender_cash_fen
        .values()
        .chain(&s.holder_cash_accounts_fen)
    {
        total = inst_add(total, *q)?;
    }
    for c in &s.court_cash {
        total = inst_add(total, c.balance_fen)?;
    }
    for b in s.bidder_accounts.values() {
        total = inst_add(total, b.cash_fen)?;
    }
    for r in &s.pool.dividend_receivables {
        total = inst_add(total, r.funded_shortfall_minor_units)?;
    }
    Ok(total)
}
fn eb10_debt(s: &EbJudicialFreezeRolloverStateV10) -> Result<Fen, CbPricingError> {
    judicial_claims(&eb10_legacy(s))
}
fn eb10_log(
    log: &mut Vec<InstitutionalCashTransfer>,
    id: &str,
    at: &InstitutionalInstant,
    payer: InstitutionalCashParty,
    payee: InstitutionalCashParty,
    q: Fen,
) {
    if q > 0 {
        log.push(InstitutionalCashTransfer {
            source_id: id.into(),
            at: at.clone(),
            payer,
            payee,
            amount_fen: q,
        });
    }
}
fn eb10_sponsor() -> InstitutionalCashParty {
    InstitutionalCashParty::Actor(InstitutionalActor::EbSponsor)
}
fn eb10_pay_tranche(
    s: &mut EbJudicialFreezeRolloverStateV10,
    i: usize,
    q: Fen,
    at: &InstitutionalInstant,
    log: &mut Vec<InstitutionalCashTransfer>,
) -> Result<(), CbPricingError> {
    let payee = if let Some(id) = s.refinancing_lenders.get(&i) {
        let cash = s
            .lender_cash_fen
            .get_mut(id)
            .ok_or_else(|| invalid("missing lender account"))?;
        *cash = inst_add(*cash, q)?;
        InstitutionalCashParty::Actor(InstitutionalActor::EbLender(id.clone()))
    } else {
        let cash = s
            .holder_cash_accounts_fen
            .get_mut(i)
            .ok_or_else(|| invalid("missing holder account"))?;
        *cash = inst_add(*cash, q)?;
        InstitutionalCashParty::Actor(InstitutionalActor::EbHolder(i))
    };
    eb10_log(log, "tranche payment", at, eb10_sponsor(), payee, q);
    Ok(())
}
fn eb10_validate(
    s: &EbJudicialFreezeRolloverStateV10,
    cfg: &EbJudicialFreezeRolloverGameConfigV10,
) -> Result<(), CbPricingError> {
    let n = s.tranches.len();
    if s.pool.pool.active_units.len() != n
        || s.pool.pool.liquidation_claims_minor_units.len() != n
        || s.holder_cash_accounts_fen.len() != n
        || s.holder_delivered_property.len() != n
        || s.slices.len() != s.pool.pool.lots.len()
        || s.unpledged_slices.len() != s.pool.unpledged_lots.len()
    {
        return Err(invalid("V10 pool/account dimensions"));
    }
    if s.slices.len() > cfg.base.max_slices || s.awards.len() > cfg.max_awards {
        return Err(CbPricingError::ResourceLimit(
            "V10 slice/award budget".into(),
        ));
    }
    for (i, a) in s.orders.iter().enumerate() {
        for b in &s.orders[..i] {
            if let (
                EbOrderStatusV10::Waiting { queue_order: x },
                EbOrderStatusV10::Waiting { queue_order: y },
            ) = (&a.initial_status, &b.initial_status)
                && x == y
                && a.registered_at == b.registered_at
                && a.scope
                    .iter()
                    .any(|p| b.scope.iter().any(|q| eb10_overlap(p, q)))
            {
                return Err(invalid("ambiguous overlapping waiting freeze priority"));
            }
        }
    }
    for r in &s.pool.dividend_receivables {
        if r.event_index >= cfg.base.pool.dividends.len() || r.holder_cash_minor_units.len() != n {
            return Err(invalid("invalid dividend receivable"));
        }
        for (k, q) in r.holder_cash_minor_units.iter().enumerate() {
            if *q > 0
                && !matches!(
                    s.dividend_payees.get(&(r.event_index, k)),
                    Some(InstitutionalActor::EbHolder(_) | InstitutionalActor::EbLender(_))
                )
            {
                return Err(invalid("resumed dividend requires frozen payee"));
            }
        }
    }
    inst_unique(s.orders.iter().map(|o| o.order_id.as_str()))?;
    inst_unique(s.permissions.iter().map(|p| p.instruction_id.as_str()))?;
    inst_unique(s.awards.iter().map(|a| a.award_id.as_str()))?;
    inst_unique(s.court_cash.iter().map(|c| c.cash_id.as_str()))?;
    for (p, l) in s
        .slices
        .iter()
        .zip(&s.pool.pool.lots)
        .chain(s.unpledged_slices.iter().zip(&s.pool.unpledged_lots))
    {
        if eb10_quantity(&eb10_property(p))? != l.pledged_shares {
            return Err(invalid("physical slice disagrees with pool inventory"));
        }
    }
    eb10_physical(s)?;
    eb10_cash(s)?;
    eb10_debt(s)?;
    for (id, c) in &s.court_claims {
        if id.is_empty()
            || c.creditor_id.is_empty()
            || id != &c.claim_id
            || c.recovered_fen > c.cap_fen
        {
            return Err(invalid("invalid shared court claim cap"));
        }
    }
    for (id, b) in &s.bidder_accounts {
        if id.is_empty() || id != &b.bidder_id || b.committed_cash_fen > b.cash_fen {
            return Err(invalid("invalid funded bidder account"));
        }
        let commitments = s
            .awards
            .iter()
            .filter(|a| a.bidder_id == *id)
            .try_fold(0, |q, a| {
                inst_add(
                    q,
                    inst_mul(u128::from(eb10_count(&a.property)?), a.uniform_price_fen)?,
                )
            })?;
        if commitments != b.committed_cash_fen {
            return Err(invalid("award commitments do not match bidder account"));
        }
    }
    for a in &s.activations {
        if !s.orders.iter().any(|o| o.order_id == a.order_id) {
            return Err(invalid("activation names unknown registration"));
        }
        eb10_quantity(&a.property)?;
        if !matches!(a.status, EbOrderStatusV10::Waiting { .. }) && a.activated_at.is_none() {
            return Err(invalid("active fragment lacks its activation clock"));
        }
        if matches!(a.status, EbOrderStatusV10::Waiting { .. })
            && (a.activated_at.is_some()
                || a.registry_release_at.is_some()
                || a.legal_through.is_some())
        {
            return Err(invalid(
                "waiting fragment must not run an active expiry clock",
            ));
        }
    }
    Ok(())
}
/// Exact judicial registry overlay shared across EB custody and trust engines; title and cash remain separate.
#[derive(Clone, Debug, Default)]
pub struct EbJudicialRegistryCoreV13 {
    pub orders: Vec<EbJudicialOrderV10>,
    pub activations: Vec<EbOrderActivationV10>,
    pub last_processed: Option<InstitutionalInstant>,
}
fn eb10_expiry(
    rule: &EbFreezeExpiryV10,
    at: &InstitutionalInstant,
    rows: &[EbActivationExpiryRowV10],
) -> Result<(Option<Date>, Option<InstitutionalInstant>), CbPricingError> {
    let clocks = match rule {
        EbFreezeExpiryV10::Never => (None, None),
        EbFreezeExpiryV10::Absolute {
            legal_through,
            registry_release_at,
        } => (Some(*legal_through), Some(registry_release_at.clone())),
        EbFreezeExpiryV10::ActivationRelative { rule_id } => {
            let rows = rows
                .iter()
                .filter(|r| r.rule_id == *rule_id && r.activated_at == *at)
                .collect::<Vec<_>>();
            if rows.len() != 1 {
                return Err(CbPricingError::UnsupportedClause(
                    "missing/ambiguous activation-relative expiry row".into(),
                ));
            }
            (
                Some(rows[0].legal_through),
                Some(rows[0].registry_release_at.clone()),
            )
        }
    };
    if clocks.0.is_some_and(|d| d < at.date)
        || clocks
            .1
            .as_ref()
            .is_some_and(|d| d <= at || clocks.0.is_some_and(|t| d.date < t))
    {
        return Err(invalid("invalid legal/registry expiry clocks"));
    }
    Ok(clocks)
}
fn eb13_promote(
    s: &mut EbJudicialRegistryCoreV13,
    at: &InstitutionalInstant,
    rows: &[EbActivationExpiryRowV10],
) -> Result<(), CbPricingError> {
    let mut waiting = s
        .activations
        .iter()
        .filter(|a| matches!(a.status, EbOrderStatusV10::Waiting { .. }))
        .cloned()
        .collect::<Vec<_>>();
    if waiting
        .iter()
        .any(|a| !s.orders.iter().any(|o| o.order_id == a.order_id))
    {
        return Err(invalid("waiting activation names unknown registration"));
    }
    s.activations
        .retain(|a| !matches!(a.status, EbOrderStatusV10::Waiting { .. }));
    waiting.sort_by(|a, b| {
        let key = |a: &EbOrderActivationV10| {
            let registered_at = s
                .orders
                .iter()
                .find(|o| o.order_id == a.order_id)
                .map(|order| order.registered_at.clone())
                .unwrap_or_else(|| at.clone());
            (
                match a.status {
                    EbOrderStatusV10::Waiting { queue_order } => queue_order,
                    _ => 0,
                },
                registered_at,
                a.property.clone(),
            )
        };
        key(a).cmp(&key(b))
    });
    for a in waiting {
        let occupied = s
            .activations
            .iter()
            .filter(|x| {
                matches!(
                    x.status,
                    EbOrderStatusV10::EffectiveFreeze | EbOrderStatusV10::JudicialMark
                )
            })
            .map(|x| x.property.clone())
            .collect::<Vec<_>>();
        let mut free = eb10_subtract(std::slice::from_ref(&a.property), &occupied);
        let o = s
            .orders
            .iter()
            .find(|o| o.order_id == a.order_id)
            .ok_or_else(|| invalid("missing waiting order"))?;
        let active = s
            .activations
            .iter()
            .filter(|x| {
                x.order_id == a.order_id && !matches!(x.status, EbOrderStatusV10::Waiting { .. })
            })
            .try_fold(0u64, |q, x| {
                q.checked_add(eb10_quantity(&x.property)?)
                    .ok_or_else(|| invalid("activation count overflow"))
            })?;
        let admitted = eb10_count(&free)?.min(o.requested_shares.saturating_sub(active));
        free = eb10_take(&free, admitted)?;
        for p in eb10_subtract(std::slice::from_ref(&a.property), &free) {
            s.activations.push(EbOrderActivationV10 {
                property: p,
                ..a.clone()
            });
        }
        if !free.is_empty() {
            let (legal, release) = eb10_expiry(&o.expiry, at, rows)?;
            for p in free {
                s.activations.push(EbOrderActivationV10 {
                    order_id: a.order_id.clone(),
                    property: p,
                    status: EbOrderStatusV10::EffectiveFreeze,
                    activated_at: Some(at.clone()),
                    legal_through: legal,
                    registry_release_at: release.clone(),
                });
            }
        }
    }
    Ok(())
}
fn eb13_validate_issue(
    s: &EbJudicialRegistryCoreV13,
    at: &InstitutionalInstant,
    physical: &[EbPropertyIntervalV10],
    claims: &BTreeSet<String>,
    o: &EbJudicialOrderV10,
) -> Result<(), CbPricingError> {
    if o.registered_at != *at
        || s.orders.iter().any(|x| x.order_id == o.order_id)
        || !claims.contains(&o.claim_id)
        || o.requested_shares == 0
        || o.requested_shares > eb10_count(&o.scope)?
    {
        return Err(invalid("unknown/duplicate/misdated judicial registration"));
    }
    eb10_disjoint(&o.scope)?;
    if let EbOrderStatusV10::Waiting { queue_order } = &o.initial_status
        && s.activations.iter().any(|a| {
            matches!(a.status, EbOrderStatusV10::Waiting { queue_order: q } if q == *queue_order)
                && o.scope.iter().any(|p| eb10_overlap(&a.property, p))
                && s.orders.iter().any(|old| {
                    old.order_id == a.order_id
                        && old.registered_at == o.registered_at
                        && matches!(old.initial_status, EbOrderStatusV10::Waiting { .. })
                })
        })
    {
        return Err(invalid(
            "overlapping waiting orders have unresolved equal priority",
        ));
    }
    for p in &o.scope {
        let covered = physical
            .iter()
            .filter(|x| eb10_overlap(x, p))
            .cloned()
            .map(|x| EbPropertyIntervalV10 {
                start: x.start.max(p.start),
                end: x.end.min(p.end),
                lot_id: x.lot_id,
            })
            .collect::<Vec<_>>();
        if eb10_count(&covered)? != eb10_quantity(p)? {
            return Err(invalid("order scope exceeds surviving property"));
        }
    }
    Ok(())
}
pub(crate) fn advance_eb_judicial_registry_core_v13(
    input: &EbJudicialRegistryCoreV13,
    at: &InstitutionalInstant,
    rows: &[EbActivationExpiryRowV10],
    physical: &[EbPropertyIntervalV10],
    claims: &BTreeSet<String>,
    events: &[EbJudicialLegalEventV10],
    expire: bool,
) -> Result<EbJudicialRegistryCoreV13, CbPricingError> {
    let mut state = input.clone();
    let s = &mut state;
    let waiting = s
        .orders
        .iter()
        .filter_map(|o| match &o.initial_status {
            EbOrderStatusV10::Waiting { queue_order } => Some((
                o.order_id.as_str(),
                *queue_order,
                o.registered_at.clone(),
                o.scope.clone(),
            )),
            _ => None,
        })
        .collect::<Vec<_>>();
    for (i, (_, queue, at_i, scope_i)) in waiting.iter().enumerate() {
        if waiting
            .iter()
            .skip(i + 1)
            .any(|(_, other_queue, at_j, scope_j)| {
                queue == other_queue
                    && at_i == at_j
                    && scope_i
                        .iter()
                        .any(|p| scope_j.iter().any(|q| eb10_overlap(p, q)))
            })
        {
            return Err(invalid(
                "overlapping waiting orders have unresolved equal priority",
            ));
        }
    }
    if expire {
        s.activations
            .retain(|a| a.registry_release_at.as_ref().is_none_or(|d| d > at));
        eb13_promote(s, at, rows)?;
    }
    for event in events {
        match event {
            EbJudicialLegalEventV10::Issue(o) => {
                eb13_validate_issue(s, at, physical, claims, o)?;
                let scope = if matches!(o.initial_status, EbOrderStatusV10::Waiting { .. }) {
                    o.scope.clone()
                } else {
                    eb10_take(&o.scope, o.requested_shares)?
                };
                let (legal, release) =
                    if matches!(o.initial_status, EbOrderStatusV10::Waiting { .. }) {
                        (None, None)
                    } else {
                        eb10_expiry(&o.expiry, at, rows)?
                    };
                for p in scope {
                    if matches!(o.initial_status, EbOrderStatusV10::EffectiveFreeze)
                        && s.activations.iter().any(|a| {
                            matches!(a.status, EbOrderStatusV10::EffectiveFreeze)
                                && eb10_overlap(&a.property, &p)
                        })
                    {
                        return Err(invalid("competing effective freeze registration"));
                    }
                    s.activations.push(EbOrderActivationV10 {
                        order_id: o.order_id.clone(),
                        property: p,
                        status: o.initial_status.clone(),
                        activated_at: (!matches!(
                            o.initial_status,
                            EbOrderStatusV10::Waiting { .. }
                        ))
                        .then(|| at.clone()),
                        legal_through: legal,
                        registry_release_at: release.clone(),
                    });
                }
                s.orders.push(o.clone());
            }
            EbJudicialLegalEventV10::Release { order_id, scope } => {
                eb10_disjoint(scope)?;
                let existing = s
                    .activations
                    .iter()
                    .filter(|a| a.order_id == *order_id)
                    .map(|a| a.property.clone())
                    .collect::<Vec<_>>();
                if scope.is_empty() || eb10_count(&eb10_subtract(scope, &existing))? > 0 {
                    return Err(invalid("release names unknown live order scope"));
                }
                let mut fragments = vec![];
                for a in std::mem::take(&mut s.activations) {
                    if a.order_id == *order_id {
                        for p in eb10_subtract(std::slice::from_ref(&a.property), scope) {
                            fragments.push(EbOrderActivationV10 {
                                property: p,
                                ..a.clone()
                            });
                        }
                    } else {
                        fragments.push(a);
                    }
                }
                s.activations = fragments;
            }
            EbJudicialLegalEventV10::Renew {
                order_id,
                scope,
                registered_at,
                expiry,
            } => {
                if registered_at != at {
                    return Err(CbPricingError::UnsupportedClause(
                        "retrospective renewal requires replay from its registration instant"
                            .into(),
                    ));
                }
                eb10_disjoint(scope)?;
                let live = s
                    .activations
                    .iter()
                    .filter(|a| {
                        a.order_id == *order_id
                            && !matches!(a.status, EbOrderStatusV10::Waiting { .. })
                    })
                    .map(|a| a.property.clone())
                    .collect::<Vec<_>>();
                if scope.is_empty() || eb10_count(&eb10_subtract(scope, &live))? > 0 {
                    return Err(invalid("renewal cannot resurrect released/unknown scope"));
                }
                let (legal, release) = eb10_expiry(expiry, registered_at, rows)?;
                let mut fragments = vec![];
                for a in std::mem::take(&mut s.activations) {
                    if a.order_id != *order_id {
                        fragments.push(a);
                        continue;
                    }
                    for p in eb10_subtract(std::slice::from_ref(&a.property), scope) {
                        fragments.push(EbOrderActivationV10 {
                            property: p,
                            ..a.clone()
                        });
                    }
                    for p in scope.iter().filter(|p| eb10_overlap(p, &a.property)) {
                        if a.legal_through.is_some_and(|d| registered_at.date > d)
                            || a.registry_release_at
                                .as_ref()
                                .is_some_and(|d| registered_at >= d)
                        {
                            return Err(invalid("renewal registered after legal cutoff"));
                        }
                        fragments.push(EbOrderActivationV10 {
                            property: EbPropertyIntervalV10 {
                                lot_id: p.lot_id.clone(),
                                start: p.start.max(a.property.start),
                                end: p.end.min(a.property.end),
                            },
                            legal_through: legal,
                            registry_release_at: release.clone(),
                            ..a.clone()
                        });
                    }
                }
                s.activations = fragments;
            }
            _ => {
                return Err(invalid(
                    "cash/disposition event requires its settlement wrapper",
                ));
            }
        }
    }
    if events.is_empty() && !expire {
        eb13_promote(s, at, rows)?;
    }
    s.last_processed = Some(at.clone());
    Ok(state)
}
fn eb10_registry(
    s: &mut EbJudicialFreezeRolloverStateV10,
    at: &InstitutionalInstant,
    cfg: &EbJudicialFreezeRolloverGameConfigV10,
    events: &[EbJudicialLegalEventV10],
    expire: bool,
) -> Result<(), CbPricingError> {
    let core = EbJudicialRegistryCoreV13 {
        orders: s.orders.clone(),
        activations: s.activations.clone(),
        last_processed: None,
    };
    let physical = s.slices.iter().map(eb10_property).collect::<Vec<_>>();
    let claims = s.court_claims.keys().cloned().collect();
    let core = advance_eb_judicial_registry_core_v13(
        &core,
        at,
        &cfg.activation_expiry_table,
        &physical,
        &claims,
        events,
        expire,
    )?;
    s.orders = core.orders;
    s.activations = core.activations;
    Ok(())
}
fn eb10_rule(
    s: &EbJudicialFreezeRolloverStateV10,
    r: &EbControlledProceedsRuleV10,
) -> Result<(), CbPricingError> {
    if r.instruction_id.is_empty()
        || !s
            .orders
            .iter()
            .any(|o| o.order_id == r.controlling_order_id)
        || r.ranked_claim_groups.is_empty()
    {
        return Err(invalid("unknown/empty proceeds authority"));
    }
    eb10_disjoint(&r.property)?;
    let mut keys = std::collections::BTreeSet::new();
    for group in &r.ranked_claim_groups {
        if group.is_empty() {
            return Err(invalid("empty proceeds priority group"));
        }
        for c in group {
            let key = match c {
                EbCashClaimRefV10::Tranche(i) => {
                    if *i >= s.tranches.len() {
                        return Err(invalid("unknown proceeds tranche"));
                    }
                    format!("tranche:{i}")
                }
                EbCashClaimRefV10::CourtClaim(id) => {
                    if !s.court_claims.contains_key(id) {
                        return Err(invalid("unknown substantive court claim"));
                    }
                    format!("court:{id}")
                }
                EbCashClaimRefV10::SponsorSurplus => "surplus".into(),
            };
            if !keys.insert(key) {
                return Err(invalid("duplicate proceeds claim"));
            }
        }
    }
    Ok(())
}
fn eb10_release_cash(
    s: &mut EbJudicialFreezeRolloverStateV10,
    id: &str,
    q: Fen,
    instruction: &str,
    at: &InstitutionalInstant,
    log: &mut Vec<InstitutionalCashTransfer>,
) -> Result<Fen, CbPricingError> {
    let i = s
        .court_cash
        .iter()
        .position(|c| c.cash_id == id)
        .ok_or_else(|| invalid("unknown controlled cash"))?;
    let cash = s.court_cash[i].clone();
    if q == 0 || q > cash.balance_fen || *at < cash.earliest_release {
        return Err(invalid("invalid controlled cash release amount/time"));
    }
    let rule = cash.proceeds_rule.ok_or_else(|| {
        CbPricingError::UnsupportedClause(
            "restrained proceeds require explicit distribution authority".into(),
        )
    })?;
    eb10_rule(s, &rule)?;
    if rule.instruction_id != instruction {
        return Err(invalid("wrong release authority"));
    }
    let mut left = q;
    let mut retired = 0;
    for (group_index, group) in rule.ranked_claim_groups.iter().enumerate() {
        if group
            .iter()
            .any(|claim| matches!(claim, EbCashClaimRefV10::SponsorSurplus))
            && group_index + 1 != rule.ranked_claim_groups.len()
        {
            return Err(invalid("sponsor surplus must be the final waterfall rank"));
        }
        let mandatory_remaining = rule.ranked_claim_groups[..group_index]
            .iter()
            .flat_map(|rank| rank.iter())
            .any(|claim| match claim {
                EbCashClaimRefV10::CourtClaim(id) => s
                    .court_claims
                    .get(id)
                    .is_some_and(|c| c.cap_fen > c.recovered_fen),
                EbCashClaimRefV10::Tranche(i) => {
                    s.pool.pool.active_units[*i] > 0
                        || s.pool.pool.liquidation_claims_minor_units[*i] > 0
                }
                EbCashClaimRefV10::SponsorSurplus => false,
            });
        let mut ordered = group.iter().collect::<Vec<_>>();
        ordered.sort_by(|a, b| {
            let key = |claim: &&EbCashClaimRefV10| match claim {
                EbCashClaimRefV10::CourtClaim(id) => format!("court:{id}"),
                EbCashClaimRefV10::Tranche(i) => format!("tranche:{i:020}"),
                EbCashClaimRefV10::SponsorSurplus => String::from("surplus"),
            };
            key(a).cmp(&key(b))
        });
        let mut demands = vec![];
        for claim in &ordered {
            let cap = match claim {
                EbCashClaimRefV10::CourtClaim(id) => {
                    let c = &s.court_claims[id];
                    c.cap_fen - c.recovered_fen
                }
                EbCashClaimRefV10::Tranche(i) => s
                    .pool
                    .pool
                    .pending_deliveries
                    .iter()
                    .filter(|p| p.tranche == *i && !p.residual_paid)
                    .try_fold(
                        inst_add(
                            inst_mul(
                                u128::from(s.pool.pool.active_units[*i]),
                                s.tranches[*i].principal_minor_units,
                            )?,
                            s.pool.pool.liquidation_claims_minor_units[*i],
                        )?,
                        |a, p| inst_add(a, p.residual_minor_units),
                    )?,
                EbCashClaimRefV10::SponsorSurplus => {
                    if mandatory_remaining {
                        0
                    } else {
                        left
                    }
                }
            };
            demands.push(cap);
        }
        let total = demands.iter().try_fold(0, |a, q| inst_add(a, *q))?;
        let pay = left.min(total);
        let mut allocation = vec![0; ordered.len()];
        let mut exact = vec![ExactRatio::integer(0); ordered.len()];
        if total > 0 {
            for ((a, x), d) in allocation.iter_mut().zip(&mut exact).zip(&demands) {
                *x = ExactRatio::new(pay, total)?.times(&ExactRatio::integer(*d))?;
                *a = x.floor()?;
            }
            let used = allocation.iter().try_fold(0, |a, q| inst_add(a, *q))?;
            let mut rem = pay - used;
            let mut order = exact
                .iter()
                .enumerate()
                .filter_map(|(i, x)| {
                    (x.numerator % x.denominator != 0).then_some((
                        i,
                        x.numerator % x.denominator,
                        x.denominator,
                    ))
                })
                .collect::<Vec<_>>();
            order.sort_by(|a, b| {
                v11_unsigned_cmp(b.1, b.2, a.1, a.2)
                    .expect("positive denominators")
                    .then_with(|| a.0.cmp(&b.0))
            });
            for (i, _, _) in order {
                if rem == 0 {
                    break;
                }
                if allocation[i] < demands[i] {
                    allocation[i] += 1;
                    rem -= 1;
                }
            }
            if rem != 0 {
                return Err(invalid("rank remainder failed"));
            }
        }
        for (claim, amount) in ordered.into_iter().zip(allocation) {
            if amount == 0 {
                continue;
            }
            match claim {
                EbCashClaimRefV10::CourtClaim(id) => {
                    let c = s
                        .court_claims
                        .get_mut(id)
                        .ok_or_else(|| invalid("lost court claim"))?;
                    c.recovered_fen = inst_add(c.recovered_fen, amount)?;
                    eb10_log(
                        log,
                        id,
                        at,
                        eb10_sponsor(),
                        InstitutionalCashParty::External(format!(
                            "court creditor:{}",
                            c.creditor_id
                        )),
                        amount,
                    );
                }
                EbCashClaimRefV10::Tranche(i) => {
                    let mut remaining = amount;
                    for p in s
                        .pool
                        .pool
                        .pending_deliveries
                        .iter_mut()
                        .filter(|p| p.tranche == *i && !p.residual_paid)
                    {
                        let pay = remaining.min(p.residual_minor_units);
                        p.residual_minor_units -= pay;
                        p.residual_paid = p.residual_minor_units == 0;
                        remaining -= pay;
                    }
                    if remaining > 0 {
                        let debt = inst_add(
                            inst_mul(
                                u128::from(s.pool.pool.active_units[*i]),
                                s.tranches[*i].principal_minor_units,
                            )?,
                            s.pool.pool.liquidation_claims_minor_units[*i],
                        )?;
                        s.pool.pool.active_units[*i] = 0;
                        s.pool.pool.liquidation_claims_minor_units[*i] = inst_sub(debt, remaining)?;
                    }
                    s.pool.reserved_cash_minor_units = eb_reserved_cash(&s.pool.pool)?;
                    eb10_pay_tranche(s, *i, amount, at, log)?;
                    retired = inst_add(retired, amount)?;
                }
                EbCashClaimRefV10::SponsorSurplus => {
                    s.pool.pool.sponsor_free_cash_minor_units =
                        inst_add(s.pool.pool.sponsor_free_cash_minor_units, amount)?;
                }
            }
        }
        left -= pay;
    }
    if left != 0 {
        return Err(CbPricingError::UnsupportedClause(
            "distribution plan leaves unclassified surplus".into(),
        ));
    }
    s.court_cash[i].balance_fen -= q;
    Ok(retired)
}

fn eb10_clip_permissions(s: &mut EbJudicialFreezeRolloverStateV10, at: &InstitutionalInstant) {
    for r in &mut s.permissions {
        let active = s
            .activations
            .iter()
            .filter(|a| {
                a.order_id == r.controlling_order_id
                    && matches!(a.status, EbOrderStatusV10::EffectiveFreeze)
                    && a.legal_through.is_none_or(|d| at.date <= d)
            })
            .map(|a| a.property.clone())
            .collect::<Vec<_>>();
        let removed = eb10_subtract(&r.property, &active);
        r.property = eb10_subtract(&r.property, &removed);
    }
    s.permissions.retain(|r| !r.property.is_empty());
}
fn eb10_disposal_authority(
    s: &EbJudicialFreezeRolloverStateV10,
    property: &[EbPropertyIntervalV10],
    rule: Option<&EbControlledProceedsRuleV10>,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    eb13_disposal_authority(&s.activations, property, rule, at)
}
pub(super) fn eb13_disposal_authority(
    activations: &[EbOrderActivationV10],
    property: &[EbPropertyIntervalV10],
    rule: Option<&EbControlledProceedsRuleV10>,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    for p in property {
        if let Some(r) = rule {
            let active = activations
                .iter()
                .filter(|a| {
                    a.order_id == r.controlling_order_id
                        && matches!(a.status, EbOrderStatusV10::EffectiveFreeze)
                        && a.legal_through.is_none_or(|d| at.date <= d)
                })
                .map(|a| a.property.clone())
                .collect::<Vec<_>>();
            if !eb10_subtract(std::slice::from_ref(p), &r.property).is_empty()
                || !eb10_subtract(std::slice::from_ref(p), &active).is_empty()
            {
                return Err(inst_action("stale disposal controller or scope"));
            }
        } else if activations.iter().any(|a| eb10_overlap(&a.property, p)) {
            return Err(inst_action("court has not authorized disposal scope"));
        }
    }
    Ok(())
}

fn eb10_legal(
    s: &mut EbJudicialFreezeRolloverStateV10,
    cfg: &EbJudicialFreezeRolloverGameConfigV10,
    node: &EbJudicialFreezeRolloverNodeV10,
    log: &mut Vec<InstitutionalCashTransfer>,
) -> Result<Fen, CbPricingError> {
    let at = &node.at;
    let mut retired = 0;
    // Registry effects precede new applications at the supplied instant.
    eb10_registry(s, at, cfg, &[], true)?;
    eb10_clip_permissions(s, at);
    for event in &node.legal_events {
        match event {
            EbJudicialLegalEventV10::Issue(o) => {
                let core = EbJudicialRegistryCoreV13 {
                    orders: s.orders.clone(),
                    activations: s.activations.clone(),
                    last_processed: None,
                };
                eb13_validate_issue(
                    &core,
                    at,
                    &s.slices.iter().map(eb10_property).collect::<Vec<_>>(),
                    &s.court_claims.keys().cloned().collect(),
                    o,
                )?;
                // Preserve the original partition-before-activation error ordering.
                eb10_partition(s, &o.scope, cfg.base.max_slices)?;
                eb10_registry(s, at, cfg, std::slice::from_ref(event), false)?;
                eb10_validate(s, cfg)?;
            }
            EbJudicialLegalEventV10::Release { scope, .. } => {
                eb10_registry(s, at, cfg, std::slice::from_ref(event), false)?;
                eb10_clip_permissions(s, at);
                eb10_partition(s, scope, cfg.base.max_slices)?;
            }
            EbJudicialLegalEventV10::Renew { .. } => {
                eb10_registry(s, at, cfg, std::slice::from_ref(event), false)?;
            }
            EbJudicialLegalEventV10::AuthorizeDisposal(rule) => {
                eb10_rule(s, rule)?;
                if s.permissions
                    .iter()
                    .any(|p| p.instruction_id == rule.instruction_id)
                {
                    return Err(invalid("repeated disposal authorization"));
                }
                eb10_disposal_authority(s, &rule.property, Some(rule), at)?;
                s.permissions.push(rule.clone());
            }
            EbJudicialLegalEventV10::ResolveFruitProceeds { cash_id, rule } => {
                eb10_rule(s, rule)?;
                let cash = s
                    .court_cash
                    .iter_mut()
                    .find(|c| c.cash_id == *cash_id)
                    .ok_or_else(|| invalid("unknown fruit cash"))?;
                if cash.proceeds_rule.is_some() {
                    return Err(invalid("fruit authority already resolved"));
                }
                cash.proceeds_rule = Some(rule.clone());
            }
            EbJudicialLegalEventV10::ReleaseControlledCash {
                cash_id,
                amount_fen,
                instruction_id,
            } => {
                if !node.cash_settlement_open {
                    return Err(invalid("cash settlement closed"));
                }
                retired = inst_add(
                    retired,
                    eb10_release_cash(s, cash_id, *amount_fen, instruction_id, at, log)?,
                )?;
            }
        }
    }
    eb10_registry(s, at, cfg, &[], false)?;
    eb10_clip_permissions(s, at);
    Ok(retired)
}
fn eb10_dispose(
    s: &mut EbJudicialFreezeRolloverStateV10,
    cfg: &EbJudicialFreezeRolloverGameConfigV10,
    node: &EbJudicialFreezeRolloverNodeV10,
    requests: &[EbDisposalRequestV10],
    log: &mut Vec<InstitutionalCashTransfer>,
) -> Result<(), CbPricingError> {
    if !requests.is_empty() && !matches!(node.kind, EbNodeKindV10::ExchangeSession) {
        return Err(inst_action("auction requires an exchange session"));
    }
    inst_unique(node.auctions.iter().map(|b| b.auction_id.as_str()))?;
    let mut sequences = std::collections::BTreeSet::new();
    if node.auctions.len() > cfg.max_auctions_per_node
        || node.auctions.iter().any(|b| !sequences.insert(b.sequence))
    {
        return Err(invalid("auction sequence/budget invalid"));
    }
    let mut books = vec![];
    for r in requests {
        let book = node
            .auctions
            .iter()
            .find(|b| b.auction_id == r.auction_id)
            .ok_or_else(|| invalid("unknown auction book"))?;
        books.push((book, r));
    }
    books.sort_by_key(|(b, _)| b.sequence);
    let mut reserved = s
        .awards
        .iter()
        .flat_map(|a| a.property.clone())
        .collect::<Vec<_>>();
    for (b, r) in books {
        if s.awards.iter().any(|a| a.auction_id == r.auction_id)
            || b.settlement_deadline < node.at
            || b.earliest_court_release < b.settlement_deadline
        {
            return Err(invalid("reused/misdated auction book"));
        }
        eb10_disjoint(&r.property)?;
        let rule = if let Some(id) = &r.authorization_id {
            Some(
                s.permissions
                    .iter()
                    .find(|p| p.instruction_id == *id)
                    .ok_or_else(|| inst_action("unknown auction permission"))?
                    .clone(),
            )
        } else {
            None
        };
        eb10_disposal_authority(s, &r.property, rule.as_ref(), &node.at)?;
        for p in &r.property {
            if reserved.iter().any(|x| eb10_overlap(x, p)) {
                return Err(inst_action("overlapping auction reservations"));
            }
            let available = s
                .slices
                .iter()
                .enumerate()
                .filter(|(_, x)| eb10_overlap(&eb10_property(x), p))
                .try_fold(0u64, |q, (i, x)| {
                    if x.restricted_until.is_some_and(|d| d > node.at.date)
                        || s.pool.pool.lots[i].reserved_shares > 0
                    {
                        return Err(inst_action("auction property locked/reserved"));
                    }
                    let part = EbPropertyIntervalV10 {
                        lot_id: p.lot_id.clone(),
                        start: p.start.max(x.share_start),
                        end: p.end.min(x.share_end),
                    };
                    q.checked_add(eb10_quantity(&part)?)
                        .ok_or_else(|| invalid("auction property overflow"))
                })?;
            if available != eb10_quantity(p)? {
                return Err(inst_action("auction exceeds remaining title"));
            }
            if s.activations.iter().any(|a| eb10_overlap(&a.property, p))
                && rule
                    .as_ref()
                    .is_none_or(|r| !r.property.iter().any(|x| eb10_inside(p, x)))
            {
                return Err(inst_action("court has not authorized disposal scope"));
            }
        }
        let mut bids = b.bids.clone();
        bids.sort_by(|a, b| {
            b.price_fen
                .cmp(&a.price_fen)
                .then(a.bidder_id.cmp(&b.bidder_id))
        });
        inst_unique(bids.iter().map(|b| b.bidder_id.as_str()))?;
        let mut left = eb10_count(&r.property)?;
        let mut fills = vec![];
        let mut clearing = 0;
        for bid in bids {
            if bid.price_fen == 0 {
                return Err(invalid("zero auction bid"));
            }
            if bid.price_fen < r.reserve_price_fen || left == 0 {
                continue;
            }
            let account = s
                .bidder_accounts
                .get(&bid.bidder_id)
                .ok_or_else(|| invalid("bidder has no persistent funded account"))?;
            let free = account.cash_fen - account.committed_cash_fen;
            let funded = (free.min(bid.funded_cash_fen) / bid.price_fen).min(u128::from(u64::MAX));
            let q = left.min(bid.quantity).min(funded as u64);
            if q > 0 {
                left -= q;
                clearing = bid.price_fen;
                fills.push((bid.bidder_id, q));
            }
        }
        if b.cost_per_settled_share_fen > clearing && !fills.is_empty() {
            return Err(inst_action("settled-share fee exceeds auction price"));
        }
        s.pool.pool.sponsor_free_cash_minor_units = inst_sub(
            s.pool.pool.sponsor_free_cash_minor_units,
            b.nonrefundable_cost_fen,
        )?;
        eb10_log(
            log,
            &b.auction_id,
            &node.at,
            eb10_sponsor(),
            InstitutionalCashParty::External("auction arrangement cost".into()),
            b.nonrefundable_cost_fen,
        );
        let mut property = r.property.clone();
        property.sort();
        for (bidder, q) in fills {
            let parts = eb10_take(&property, q)?;
            property = eb10_subtract(&property, &parts);
            let commitment = inst_mul(u128::from(q), clearing)?;
            let account = s
                .bidder_accounts
                .get_mut(&bidder)
                .ok_or_else(|| invalid("lost bidder"))?;
            account.committed_cash_fen = inst_add(account.committed_cash_fen, commitment)?;
            // The API has no award fee field: freeze the variable fee in the stable
            // award identity, so later installments cannot replace its economics.
            let award_id = format!(
                "{}:{}:fee={}",
                b.auction_id, bidder, b.cost_per_settled_share_fen
            );
            s.awards.push(EbAuctionAwardV10 {
                award_id,
                auction_id: b.auction_id.clone(),
                bidder_id: bidder,
                property: parts.clone(),
                uniform_price_fen: clearing,
                deadline: b.settlement_deadline.clone(),
                earliest_court_release: b.earliest_court_release.clone(),
                proceeds_rule: rule.clone(),
            });
            reserved.extend(parts);
        }
        if s.awards.len() > cfg.max_awards {
            return Err(CbPricingError::ResourceLimit("award budget".into()));
        }
    }
    Ok(())
}
fn eb10_auction_settle(
    s: &mut EbJudicialFreezeRolloverStateV10,
    cfg: &EbJudicialFreezeRolloverGameConfigV10,
    node: &EbJudicialFreezeRolloverNodeV10,
    log: &mut Vec<InstitutionalCashTransfer>,
) -> Result<u64, CbPricingError> {
    let mut settled = 0u64;
    let mut ids = std::collections::BTreeSet::new();
    for payment in &node.auction_settlements {
        if !ids.insert(&payment.award_id) {
            return Err(invalid("repeated award installment at one instant"));
        }
        let i = s
            .awards
            .iter()
            .position(|a| a.award_id == payment.award_id)
            .ok_or_else(|| invalid("unknown auction award"))?;
        let a = s.awards[i].clone();
        eb10_disjoint(&payment.settled_property)?;
        if a.property.is_empty()
            || eb10_count(&eb10_subtract(&payment.settled_property, &a.property))? > 0
            || node.at > a.deadline
        {
            return Err(invalid("duplicate/late/out-of-scope auction installment"));
        }
        eb10_disposal_authority(
            s,
            &payment.settled_property,
            a.proceeds_rule.as_ref(),
            &node.at,
        )?;
        let q = eb10_count(&payment.settled_property)?;
        let gross = inst_mul(u128::from(q), a.uniform_price_fen)?;
        if gross != payment.cash_paid_fen
            || (q > 0 && (!node.cash_settlement_open || !node.securities_settlement_open))
        {
            return Err(invalid(
                "DVP requires matching cash and both settlement systems open",
            ));
        }
        let fee = a
            .award_id
            .rsplit_once(":fee=")
            .and_then(|(_, x)| x.parse::<u128>().ok())
            .ok_or_else(|| invalid("award lacks frozen settled-share fee"))?;
        let cost = inst_mul(u128::from(q), fee)?;
        eb10_partition(s, &payment.settled_property, cfg.base.max_slices)?;
        for p in &payment.settled_property {
            for (j, slice) in s.slices.iter_mut().enumerate() {
                if eb10_inside(&eb10_property(slice), p) {
                    if s.pool.pool.lots[j].reserved_shares > 0 {
                        return Err(invalid("auction title overlaps exchange reservation"));
                    }
                    s.pool.pool.lots[j].pledged_shares = 0;
                    slice.share_end = slice.share_start;
                }
            }
        }
        let account = s
            .bidder_accounts
            .get_mut(&a.bidder_id)
            .ok_or_else(|| invalid("missing award bidder"))?;
        account.cash_fen = inst_sub(account.cash_fen, gross)?;
        account.committed_cash_fen = inst_sub(account.committed_cash_fen, gross)?;
        account
            .purchased_property
            .extend(payment.settled_property.clone());
        let rest = eb10_subtract(&a.property, &payment.settled_property);
        if payment.final_attempt {
            account.committed_cash_fen = inst_sub(
                account.committed_cash_fen,
                inst_mul(u128::from(eb10_count(&rest)?), a.uniform_price_fen)?,
            )?;
            s.awards[i].property.clear();
        } else {
            s.awards[i].property = rest;
        }
        for x in &mut s.orders {
            x.scope = eb10_subtract(&x.scope, &payment.settled_property);
        }
        let mut activations = vec![];
        for active in std::mem::take(&mut s.activations) {
            for p in eb10_subtract(
                std::slice::from_ref(&active.property),
                &payment.settled_property,
            ) {
                activations.push(EbOrderActivationV10 {
                    property: p,
                    ..active.clone()
                });
            }
        }
        s.activations = activations;
        if gross > 0 {
            if let Some(rule) = a.proceeds_rule {
                let cash_id = format!(
                    "auction:{}:{}:{}:{}",
                    a.award_id,
                    node.at.date.days(),
                    node.at.phase,
                    node.at.sequence
                );
                s.court_cash.push(EbControlledCashV10 {
                    cash_id,
                    balance_fen: inst_sub(gross, cost)?,
                    earliest_release: a.earliest_court_release,
                    restraining_orders: vec![rule.controlling_order_id.clone()],
                    proceeds_rule: Some(rule),
                });
            } else {
                s.pool.pool.collateral_cash_minor_units = inst_add(
                    s.pool.pool.collateral_cash_minor_units,
                    inst_sub(gross, cost)?,
                )?;
            }
        }
        eb10_log(
            log,
            &a.award_id,
            &node.at,
            InstitutionalCashParty::External(format!("funded bidder:{}", a.bidder_id)),
            eb10_sponsor(),
            gross,
        );
        eb10_log(
            log,
            &a.award_id,
            &node.at,
            eb10_sponsor(),
            InstitutionalCashParty::External("auction variable cost".into()),
            cost,
        );
        settled = settled
            .checked_add(q)
            .ok_or_else(|| invalid("settled shares overflow"))?;
    }
    Ok(settled)
}

fn eb10_package(
    s: &mut EbJudicialFreezeRolloverStateV10,
    cfg: &EbJudicialFreezeRolloverGameConfigV10,
    node: &EbJudicialFreezeRolloverNodeV10,
    package: &EbRefinancingPackageV10,
    consents: &[(InstitutionalActor, String, bool)],
    log: &mut Vec<InstitutionalCashTransfer>,
) -> Result<(Fen, Fen), CbPricingError> {
    if s.rolls >= cfg.base.max_rolls || s.pool.pool.liquidation_started || node.issuer_default {
        return Err(inst_action("financing unavailable"));
    }
    package.joint_max_ltv.checked()?;
    if package.joint_max_ltv.numerator > package.joint_max_ltv.denominator {
        return Err(invalid("invalid joint LTV"));
    }
    eb10_disjoint(&package.eligible_collateral)?;
    if consents.len() != package.consent_order.len()
        || consents
            .iter()
            .zip(&package.consent_order)
            .any(|((a, id, _), b)| a != b || *id != package.package_id)
    {
        return Err(inst_action(
            "package consent stages incomplete/out of order",
        ));
    }
    if consents.iter().any(|(_, _, yes)| !*yes) {
        return Ok((0, 0));
    }
    if !node.cash_settlement_open
        && package
            .offers
            .iter()
            .any(|o| o.advance_fen > 0 || o.fee_fen > 0)
    {
        return Err(inst_action("funded facility requires open cash settlement"));
    }
    let mut indices = std::collections::BTreeSet::new();
    let mut funding: BTreeMap<String, u128> = BTreeMap::new();
    let mut new_debt = 0;
    let mut old_replaced = 0;
    let mut fees = 0;
    inst_unique(package.offers.iter().map(|o| o.offer_id.as_str()))?;
    for o in &package.offers {
        if o.tranche >= s.tranches.len()
            || !indices.insert(o.tranche)
            || o.new_maturity <= node.at.date
            || o.repayment_fen == 0
            || s.pool.pool.active_units[o.tranche] == 0
            || s.pool.pool.liquidation_claims_minor_units[o.tranche] > 0
            || s.pool
                .pool
                .pending_deliveries
                .iter()
                .any(|p| p.tranche == o.tranche)
        {
            return Err(inst_action(
                "invalid/duplicate financed tranche or maturity",
            ));
        }
        if o.kind == EbRolloverFacilityKind::Refinancing
            && !package
                .consent_order
                .contains(&InstitutionalActor::EbLender(o.lender_id.clone()))
        {
            return Err(invalid("missing funding lender consent"));
        }
        let old_actor = s
            .refinancing_lenders
            .get(&o.tranche)
            .map_or(InstitutionalActor::EbHolder(o.tranche), |id| {
                InstitutionalActor::EbLender(id.clone())
            });
        if o.kind == EbRolloverFacilityKind::Rollover && !package.consent_order.contains(&old_actor)
        {
            return Err(invalid("rollover lacks current creditor consent"));
        }
        if o.waterfall_rank != s.tranches[o.tranche].waterfall_rank {
            for (i, q) in s.pool.pool.active_units.iter().enumerate() {
                if *q > 0 {
                    let a = s
                        .refinancing_lenders
                        .get(&i)
                        .map_or(InstitutionalActor::EbHolder(i), |id| {
                            InstitutionalActor::EbLender(id.clone())
                        });
                    if !package.consent_order.contains(&a) {
                        return Err(invalid("rank change lacks affected creditor consent"));
                    }
                }
            }
        }
        let due = inst_mul(
            u128::from(s.pool.pool.active_units[o.tranche]),
            s.tranches[o.tranche].principal_minor_units,
        )?;
        old_replaced = inst_add(old_replaced, due)?;
        new_debt = inst_add(new_debt, o.repayment_fen)?;
        fees = inst_add(fees, o.fee_fen)?;
        match o.kind {
            EbRolloverFacilityKind::Refinancing => {
                if o.advance_fen != due {
                    return Err(inst_action(
                        "refinancing advance must retire old debt exactly",
                    ));
                }
                let b = funding.entry(o.lender_id.clone()).or_default();
                *b = inst_add(*b, due)?;
            }
            EbRolloverFacilityKind::Rollover => {
                if o.advance_fen != 0 {
                    return Err(invalid("rollover cannot create cash"));
                }
                if let Some(id) = s.refinancing_lenders.get(&o.tranche)
                    && id != &o.lender_id
                {
                    return Err(invalid(
                        "rollover cannot change current lender identity without cash substitution",
                    ));
                }
            }
        }
    }
    for (id, q) in funding {
        if s.lender_cash_fen.get(&id).copied().unwrap_or(0) < q {
            return Err(inst_action("joint lender package funding exhausted"));
        }
    }
    let reserved = s
        .awards
        .iter()
        .flat_map(|a| &a.property)
        .collect::<Vec<_>>();
    let mut q = 0;
    for p in &package.eligible_collateral {
        if reserved.iter().any(|a| eb10_overlap(a, p))
            || s.activations.iter().any(|a| eb10_overlap(&a.property, p))
        {
            return Err(inst_action("collateral already reserved/restrained"));
        }
        let covered = s
            .slices
            .iter()
            .enumerate()
            .filter(|(_, x)| eb10_overlap(&eb10_property(x), p))
            .try_fold(0u64, |a, (i, x)| {
                if x.restricted_until.is_some_and(|d| d > node.at.date)
                    || s.pool.pool.lots[i].reserved_shares > 0
                {
                    return Err(inst_action("collateral unavailable/provisional"));
                }
                a.checked_add(eb10_quantity(&EbPropertyIntervalV10 {
                    lot_id: p.lot_id.clone(),
                    start: p.start.max(x.share_start),
                    end: p.end.min(x.share_end),
                })?)
                .ok_or_else(|| invalid("collateral overflow"))
            })?;
        if covered != eb10_quantity(p)? {
            return Err(inst_action("collateral property missing"));
        }
        q = inst_add(q, u128::from(covered))?;
    }
    let mark = if s.pool.pool.underlying_defaulted || node.underlying_default {
        ExactRatio::integer(0)
    } else {
        node.observed_mark_fen.checked()?
    };
    let capacity = mark
        .times(&ExactRatio::integer(q))?
        .times(&package.joint_max_ltv)?
        .floor()?;
    // Underwrite current principal advanced/amended, not future promised
    // interest; the full repayment remains dated debt in the conservation ledger.
    let exposure = inst_add(inst_sub(eb10_debt(s)?, old_replaced)?, old_replaced)?;
    if exposure > capacity {
        return Err(inst_action(
            "aggregate replacement package exceeds joint LTV",
        ));
    }
    for offer in &package.offers {
        if !offer.max_ltv.is_finite() || !(0.0..=1.0).contains(&offer.max_ltv) {
            return Err(invalid("invalid lender LTV constraint"));
        }
        let (a, b) = crate::state::decimal_ratio(offer.max_ltv)
            .ok_or_else(|| invalid("invalid lender LTV ratio"))?;
        let cap = mark
            .times(&ExactRatio::integer(q))?
            .times(&ExactRatio::new(a, b)?)?
            .floor()?;
        if exposure > cap {
            return Err(inst_action(
                "package exceeds a funding lender's LTV constraint",
            ));
        }
    }
    s.pool.pool.sponsor_free_cash_minor_units =
        inst_sub(s.pool.pool.sponsor_free_cash_minor_units, fees)?;
    eb10_log(
        log,
        &package.package_id,
        &node.at,
        eb10_sponsor(),
        InstitutionalCashParty::External("financing fees".into()),
        fees,
    );
    for o in &package.offers {
        let due = inst_mul(
            u128::from(s.pool.pool.active_units[o.tranche]),
            s.tranches[o.tranche].principal_minor_units,
        )?;
        if o.kind == EbRolloverFacilityKind::Refinancing {
            let cash = s
                .lender_cash_fen
                .get_mut(&o.lender_id)
                .ok_or_else(|| invalid("missing lender funding account"))?;
            *cash = inst_sub(*cash, due)?;
            eb10_log(
                log,
                &o.offer_id,
                &node.at,
                InstitutionalCashParty::Actor(InstitutionalActor::EbLender(o.lender_id.clone())),
                eb10_sponsor(),
                due,
            );
            eb10_pay_tranche(s, o.tranche, due, &node.at, log)?;
            s.refinancing_lenders.insert(o.tranche, o.lender_id.clone());
        }
        s.pool.pool.active_units[o.tranche] = 1;
        s.tranches[o.tranche].principal_minor_units = o.repayment_fen;
        s.tranches[o.tranche].units = 1;
        s.tranches[o.tranche].maturity_date = o.new_maturity;
        s.tranches[o.tranche].waterfall_rank = o.waterfall_rank;
        s.tranches[o.tranche].conversion_start = o.new_maturity;
        s.tranches[o.tranche].conversion_end = o.new_maturity;
        s.tranches[o.tranche].exchange_price_minor_units = u64::MAX;
        s.pool.exchange_prices_minor_units[o.tranche] = u64::MAX;
    }
    s.rolls += 1;
    // Rollover replaces debt without a cash leg; record both sides of substitution.
    Ok((old_replaced, new_debt))
}
fn eb10_fruits(
    s: &mut EbJudicialFreezeRolloverStateV10,
    cfg: &EbJudicialFreezeRolloverGameConfigV10,
    node: &EbJudicialFreezeRolloverNodeV10,
    log: &mut Vec<InstitutionalCashTransfer>,
) -> Result<(), CbPricingError> {
    let endpoints = s
        .activations
        .iter()
        .map(|a| a.property.clone())
        .chain(s.permissions.iter().flat_map(|r| r.property.clone()))
        .collect::<Vec<_>>();
    eb10_partition(s, &endpoints, cfg.base.max_slices)?;
    for (i, e) in cfg.base.pool.dividends.iter().enumerate() {
        let id = format!("dividend:{i}");
        if e.record_date < node.at.date
            && e.payment_date >= node.at.date
            && !s.fruit_entitlements.iter().any(|f| f.event_id == id)
            && !s
                .pool
                .dividend_receivables
                .iter()
                .any(|r| r.event_index == i)
        {
            return Err(invalid("past fruit record requires a seeded entitlement"));
        }

        if e.record_date == node.at.date
            && !s.fruit_entitlements.iter().any(|x| x.event_id == id)
            && !s
                .court_cash
                .iter()
                .any(|x| x.cash_id.starts_with(&format!("{id}:")))
        {
            for p in s
                .slices
                .iter()
                .map(eb10_property)
                .filter(|p| p.start < p.end)
            {
                let mut restraints = s
                    .activations
                    .iter()
                    .filter(|a| {
                        eb10_overlap(&a.property, &p)
                            && s.orders
                                .iter()
                                .any(|o| o.order_id == a.order_id && o.freezes_fruits)
                    })
                    .map(|a| a.order_id.clone())
                    .collect::<Vec<_>>();
                restraints.sort();
                restraints.dedup();
                let amount = inst_mul(u128::from(eb10_quantity(&p)?), e.minor_units_per_share)?;
                let rule = s
                    .permissions
                    .iter()
                    .find(|r| r.property.iter().any(|x| eb10_inside(&p, x)))
                    .cloned();
                s.fruit_entitlements.push(EbFruitEntitlementV10 {
                    event_id: id.clone(),
                    record_at: node.at.clone(),
                    payment_at: InstitutionalInstant {
                        date: e.payment_date,
                        phase: node.at.phase,
                        sequence: node.at.sequence,
                    },
                    property: vec![p],
                    amount_fen: amount,
                    restraining_orders: restraints,
                    proceeds_rule: rule,
                });
            }
            let mut payouts = vec![0; s.tranches.len()];
            for (k, t) in s.tranches.iter().enumerate() {
                let previous = s.pool.cumulative_dividends_minor_units_per_share[k];
                let cumulative = inst_add(previous, e.minor_units_per_share)?;
                let pass = match cfg
                    .base
                    .pool
                    .dividend_rules
                    .get(k)
                    .unwrap_or(&EbGameDividendRule::EscrowRetention)
                {
                    EbGameDividendRule::FullPassThrough => e.minor_units_per_share,
                    EbGameDividendRule::CumulativeExcess {
                        threshold_minor_units_per_share: h,
                    } => cumulative.saturating_sub(*h) - previous.saturating_sub(*h),
                    _ => 0,
                };
                let active = u128::from(eb_entitlement(t, s.pool.pool.active_units[k])?.0);
                let pending = s
                    .pool
                    .pool
                    .pending_deliveries
                    .iter()
                    .filter(|p| p.tranche == k && !p.shares_delivered)
                    .try_fold(0, |a, p| {
                        p.lot_shares
                            .iter()
                            .try_fold(a, |a, (_, q)| inst_add(a, u128::from(*q)))
                    })?;
                payouts[k] = inst_mul(inst_add(active, pending)?, pass)?;
                if payouts[k] > 0 {
                    let payee = s
                        .refinancing_lenders
                        .get(&k)
                        .map_or(InstitutionalActor::EbHolder(k), |id| {
                            InstitutionalActor::EbLender(id.clone())
                        });
                    s.dividend_payees.insert((i, k), payee);
                }
                s.pool.cumulative_dividends_minor_units_per_share[k] = cumulative;
            }
            let total = payouts.iter().try_fold(0, |a, q| inst_add(a, *q))?;
            let free = s
                .fruit_entitlements
                .iter()
                .filter(|f| f.event_id == id && f.restraining_orders.is_empty())
                .try_fold(0, |a, f| inst_add(a, f.amount_fen))?;
            let short = total.saturating_sub(free);
            if short > 0 && !cfg.base.pool.fund_dividend_shortfall_from_sponsor {
                return Err(invalid("restrained fruits cannot fund holder pass-through"));
            }
            s.pool.pool.sponsor_free_cash_minor_units =
                inst_sub(s.pool.pool.sponsor_free_cash_minor_units, short)?;
            let mut allocate = total - short;
            for f in s
                .fruit_entitlements
                .iter_mut()
                .filter(|f| f.event_id == id && f.restraining_orders.is_empty())
            {
                let take = allocate.min(f.amount_fen);
                f.amount_fen -= take;
                allocate -= take;
            }
            let unpledged = s.unpledged_slices.iter().try_fold(0, |a, p| {
                inst_add(a, u128::from(eb10_quantity(&eb10_property(p))?))
            })?;
            let sponsor_source = inst_mul(unpledged, e.minor_units_per_share)?;
            if total > 0 || sponsor_source > 0 {
                s.pool.dividend_receivables.push(EbGameDividendReceivable {
                    event_index: i,
                    pool_source_minor_units: total - short,
                    sponsor_source_minor_units: sponsor_source,
                    funded_shortfall_minor_units: short,
                    holder_cash_minor_units: payouts,
                });
            }
            // A zero-amount record still prevents a later phase from taking a new snapshot.
            if !s.fruit_entitlements.iter().any(|f| f.event_id == id) {
                s.fruit_entitlements.push(EbFruitEntitlementV10 {
                    event_id: id.clone(),
                    record_at: node.at.clone(),
                    payment_at: node.at.clone(),
                    property: vec![],
                    amount_fen: 0,
                    restraining_orders: vec![],
                    proceeds_rule: None,
                });
            }
        }
        let ex_id = format!("ex:{i}");
        if e.ex_date == node.at.date && !s.fruit_entitlements.iter().any(|f| f.event_id == ex_id) {
            for (k, rule) in cfg.base.pool.dividend_rules.iter().enumerate() {
                if *rule == EbGameDividendRule::ConversionPriceAdjust {
                    let dividend = u64::try_from(e.minor_units_per_share)
                        .map_err(|_| invalid("EB ex-price overflow"))?;
                    s.pool.exchange_prices_minor_units[k] = s.pool.exchange_prices_minor_units[k]
                        .checked_sub(dividend)
                        .filter(|p| *p > 0)
                        .ok_or_else(|| invalid("dividend exhausts exchange strike"))?;
                    s.tranches[k].exchange_price_minor_units =
                        s.pool.exchange_prices_minor_units[k];
                }
            }
            s.fruit_entitlements.push(EbFruitEntitlementV10 {
                event_id: ex_id,
                record_at: node.at.clone(),
                payment_at: node.at.clone(),
                property: vec![],
                amount_fen: 0,
                restraining_orders: vec![],
                proceeds_rule: None,
            });
        }
    }
    for (i, fruit) in s.fruit_entitlements.iter_mut().enumerate() {
        if fruit.payment_at <= node.at && fruit.amount_fen > 0 {
            if !node.cash_settlement_open {
                return Err(invalid("fruit payment requires open cash settlement"));
            }
            let cash_id = format!("{}:{i}", fruit.event_id);
            let amount = fruit.amount_fen;
            if fruit.restraining_orders.is_empty() {
                s.pool.pool.collateral_cash_minor_units =
                    inst_add(s.pool.pool.collateral_cash_minor_units, amount)?;
            } else {
                s.court_cash.push(EbControlledCashV10 {
                    cash_id: cash_id.clone(),
                    balance_fen: amount,
                    earliest_release: node.at.clone(),
                    restraining_orders: fruit.restraining_orders.clone(),
                    proceeds_rule: fruit.proceeds_rule.clone(),
                });
            }
            eb10_log(
                log,
                &cash_id,
                &node.at,
                InstitutionalCashParty::External("underlying dividend payer".into()),
                eb10_sponsor(),
                amount,
            );
            fruit.amount_fen = 0;
        }
    }
    let receipts = std::mem::take(&mut s.pool.dividend_receivables);
    for r in receipts {
        if cfg.base.pool.dividends[r.event_index].payment_date <= node.at.date
            && node.cash_settlement_open
        {
            for (k, q) in r.holder_cash_minor_units.into_iter().enumerate() {
                if q == 0 {
                    continue;
                }
                let payee = s
                    .dividend_payees
                    .remove(&(r.event_index, k))
                    .ok_or_else(|| invalid("dividend missing frozen payee"))?;
                let cash = match &payee {
                    InstitutionalActor::EbHolder(i) => s.holder_cash_accounts_fen.get_mut(*i),
                    InstitutionalActor::EbLender(id) => s.lender_cash_fen.get_mut(id),
                    _ => None,
                }
                .ok_or_else(|| invalid("unknown dividend creditor"))?;
                *cash = inst_add(*cash, q)?;
                eb10_log(
                    log,
                    "detached dividend",
                    &node.at,
                    eb10_sponsor(),
                    InstitutionalCashParty::Actor(payee),
                    q,
                );
            }
            s.pool.pool.sponsor_free_cash_minor_units = inst_add(
                s.pool.pool.sponsor_free_cash_minor_units,
                r.sponsor_source_minor_units,
            )?;
            eb10_log(
                log,
                "dividend pass-through",
                &node.at,
                InstitutionalCashParty::External("underlying dividend payer".into()),
                eb10_sponsor(),
                inst_add(r.pool_source_minor_units, r.sponsor_source_minor_units)?,
            );
        } else {
            s.pool.dividend_receivables.push(r);
        }
    }
    Ok(())
}
/// Transactional legal/registry/auction adapter. Only ExchangeSession nodes call
/// the exchange core; legal/settlement-only nodes never manufacture a close.
pub fn advance_eb_judicial_freeze_rollover_state_v10(
    config: &EbJudicialFreezeRolloverGameConfigV10,
    input: &EbJudicialFreezeRolloverStateV10,
    node: &EbJudicialFreezeRolloverNodeV10,
    ordered_actions: &[EbJudicialActionV10],
    calendar: &ChinaExchangeCalendar,
) -> Result<EbJudicialFreezeRolloverTransitionV10, CbPricingError> {
    eb10_validate(input, config)?;
    let mut admitted = config.base.pool.clone();
    admitted.pool.tranches = input.tranches.clone();
    admitted
        .dividend_rules
        .resize(input.tranches.len(), EbGameDividendRule::EscrowRetention);
    eb_game_terms(&admitted, &input.pool)?;
    node.observed_mark_fen.checked()?;
    node.cash_account_gross_growth.checked()?;
    if input.last_processed.as_ref().is_some_and(|t| *t >= node.at)
        || node.at.date < input.last_interest_accrual_date
    {
        return Err(invalid(
            "nonincreasing institutional instant/accrual cursor",
        ));
    }
    let exchange = matches!(node.kind, EbNodeKindV10::ExchangeSession);
    if exchange != node.exchange_session.is_some()
        || exchange && !calendar.is_business_day(node.at.date)?
        || node
            .exchange_session
            .as_ref()
            .is_some_and(|s| s.date != node.at.date)
    {
        return Err(invalid("exchange/closed-day node mismatch"));
    }
    if let Some(last) = &input.last_processed {
        let skipped = |d: &InstitutionalInstant| last < d && d < &node.at;
        if input
            .activations
            .iter()
            .any(|a| a.registry_release_at.as_ref().is_some_and(skipped))
            || input
                .awards
                .iter()
                .any(|a| !a.property.is_empty() && skipped(&a.deadline))
            || input
                .fruit_entitlements
                .iter()
                .any(|f| f.amount_fen > 0 && skipped(&f.payment_at))
            || input.tranches.iter().enumerate().any(|(i, t)| {
                input.pool.pool.active_units[i] > 0
                    && last.date < t.maturity_date
                    && t.maturity_date < node.at.date
            })
            || input
                .pool
                .pool
                .cure_deadline
                .is_some_and(|d| last.date < d && d < node.at.date)
        {
            return Err(invalid(
                "V10 edge skips live registry/settlement/debt clock",
            ));
        }
    }
    for (i, e) in config.base.pool.dividends.iter().enumerate() {
        let record = input
            .fruit_entitlements
            .iter()
            .any(|f| f.event_id == format!("dividend:{i}"))
            || input
                .pool
                .dividend_receivables
                .iter()
                .any(|r| r.event_index == i);
        let ex = input
            .fruit_entitlements
            .iter()
            .any(|f| f.event_id == format!("ex:{i}"));
        if (e.record_date < node.at.date && !record)
            || (e.ex_date < node.at.date && !ex)
            || input.last_processed.as_ref().is_some_and(|last| {
                [e.record_date, e.ex_date, e.payment_date]
                    .iter()
                    .any(|d| last.date < *d && *d < node.at.date)
            })
        {
            return Err(invalid(
                "V10 dividend tape skips required record/ex/payment date",
            ));
        }
    }
    let mut s = input.clone();
    let before_cash = eb10_cash(&s)?;
    let before_title = eb10_physical(&s)?;
    let before_debt = eb10_debt(&s)?;
    let mut log = vec![];
    let mut retired = 0;
    let mut new_debt = 0;
    if node.at.date == s.last_interest_accrual_date
        && node.cash_account_gross_growth != ExactRatio::integer(1)
    {
        return Err(invalid("intraday phase cannot accrue a calendar day twice"));
    }
    if node.at.date > s.last_interest_accrual_date {
        let old = eb10_cash(&s)?;
        let grow = |x: u128| {
            ExactRatio::integer(x)
                .times(&node.cash_account_gross_growth)?
                .floor()
        };
        s.pool.pool.collateral_cash_minor_units = grow(s.pool.pool.collateral_cash_minor_units)?;
        s.pool.pool.sponsor_free_cash_minor_units =
            grow(s.pool.pool.sponsor_free_cash_minor_units)?;
        for x in s
            .lender_cash_fen
            .values_mut()
            .chain(&mut s.holder_cash_accounts_fen)
        {
            *x = grow(*x)?;
        }
        let now = eb10_cash(&s)?;
        if now >= old {
            eb10_log(
                &mut log,
                "account growth",
                &node.at,
                InstitutionalCashParty::External("cash interest".into()),
                eb10_sponsor(),
                now - old,
            );
        } else {
            eb10_log(
                &mut log,
                "account growth",
                &node.at,
                eb10_sponsor(),
                InstitutionalCashParty::External("cash interest".into()),
                old - now,
            );
        }
        s.last_interest_accrual_date = node.at.date;
    }
    retired = inst_add(retired, eb10_legal(&mut s, config, node, &mut log)?)?;
    let mut plan = None;
    let mut consents = vec![];
    let mut submissions = vec![];
    let mut stage = 0;
    for a in ordered_actions {
        match a {
            EbJudicialActionV10::Sponsor(p) => {
                if stage > 0 || plan.is_some() {
                    return Err(invalid("sponsor proposal must precede consent/election"));
                }
                plan = Some(p.clone());
            }
            EbJudicialActionV10::Consent {
                actor,
                package_id,
                accept,
            } => {
                if stage > 1 {
                    return Err(invalid("consent after holder election"));
                }
                stage = 1;
                consents.push((actor.clone(), package_id.clone(), *accept));
            }
            EbJudicialActionV10::Exchange { tranche, units } => {
                stage = 2;
                if !exchange {
                    return Err(inst_action("legal-only node cannot elect exchange"));
                }
                if *tranche >= s.tranches.len() {
                    return Err(invalid("unknown holder tranche"));
                }
                if *units > s.pool.pool.active_units[*tranche] {
                    return Err(inst_action("exchange units exceed live holder inventory"));
                }
                submissions.push(EbExchangeSubmission {
                    date: node.at.date,
                    sequence: submissions.len() as u64,
                    tranche: *tranche,
                    units: *units,
                });
            }
        }
    }
    let mut cure = EbSponsorCureAction::Defer;
    if let Some(p) = plan {
        if !exchange
            && (p.cash_topup_fen > 0
                || !p.share_topups.is_empty()
                || !p.disposals.is_empty()
                || p.strategic_default)
        {
            return Err(inst_action("legal-only node cannot trade/cure"));
        }
        if !node.cash_settlement_open && (p.cash_topup_fen > 0 || p.fee_fen > 0) {
            return Err(inst_action("cash cure/fee requires open settlement"));
        }
        if inst_add(p.cash_topup_fen, p.fee_fen)? > s.pool.pool.sponsor_free_cash_minor_units {
            return Err(inst_action("unfunded sponsor cure plan"));
        }
        if p.strategic_default {
            cure = EbSponsorCureAction::StrategicDefault;
        } else if p.cash_topup_fen > 0 || p.fee_fen > 0 {
            cure = EbSponsorCureAction::TopUp {
                cash_minor_units: p.cash_topup_fen,
                share_lots: vec![],
                fee_minor_units: p.fee_fen,
            };
        }
        if !p.share_topups.is_empty() {
            eb10_disjoint(&p.share_topups)?;
            for part in &p.share_topups {
                let i = s
                    .unpledged_slices
                    .iter()
                    .position(|x| eb10_property(x) == *part)
                    .ok_or_else(|| {
                        inst_action("topup must name a complete identified unpledged slice")
                    })?;
                s.slices.push(s.unpledged_slices.remove(i));
                s.pool.pool.lots.push(s.pool.unpledged_lots.remove(i));
            }
        }
        eb10_dispose(&mut s, config, node, &p.disposals, &mut log)?;
        if let Some(id) = p.financing_package_id {
            let package = node
                .facilities
                .iter()
                .find(|p| p.package_id == id)
                .ok_or_else(|| invalid("unknown financing package"))?;
            let relevant = consents
                .iter()
                .filter(|(actor, package_id, _)| {
                    package_id == &id && package.consent_order.contains(actor)
                })
                .cloned()
                .collect::<Vec<_>>();
            let (old, new) = eb10_package(&mut s, config, node, package, &relevant, &mut log)?;
            retired = inst_add(retired, old)?;
            new_debt = inst_add(new_debt, new)?;
        }
    }
    let mut settled = eb10_auction_settle(&mut s, config, node, &mut log)?;
    eb10_fruits(&mut s, config, node, &mut log)?;
    s.pool.pool.underlying_defaulted |= node.underlying_default;
    if exchange {
        let partitions = s
            .activations
            .iter()
            .map(|a| a.property.clone())
            .chain(s.awards.iter().flat_map(|a| a.property.clone()))
            .collect::<Vec<_>>();
        eb10_partition(&mut s, &partitions, config.base.max_slices)?;
        for (i, p) in s.slices.iter().enumerate() {
            let property = eb10_property(p);
            s.pool.pool.lots[i].judicially_frozen = s
                .activations
                .iter()
                .any(|a| eb10_overlap(&a.property, &property))
                || s.awards
                    .iter()
                    .any(|a| a.property.iter().any(|x| eb10_overlap(x, &property)));
            s.pool.pool.lots[i].freeze_release_date = None;
        }
        let mut terms = config.base.pool.clone();
        terms.pool.tranches = s.tranches.clone();
        terms.dividends.clear();
        terms
            .dividend_rules
            .resize(s.tranches.len(), EbGameDividendRule::EscrowRetention);
        let mut session = node
            .exchange_session
            .clone()
            .ok_or_else(|| invalid("missing exchange session"))?;
        session.max_sale_shares = 0;
        session.stock_price = if s.pool.pool.underlying_defaulted {
            0.0
        } else {
            node.observed_mark_fen.numerator as f64
                / node.observed_mark_fen.denominator as f64
                / 100.0
        };
        session.dividend_minor_units_per_share = 0;
        let pending_fruits = std::mem::take(&mut s.pool.dividend_receivables);
        let mut deliveries = vec![];
        let transition = advance_eb_pool_with_action_recorded(
            &terms,
            &s.pool,
            &EbPoolScenarioNode {
                session: session.clone(),
                submissions,
                issuer_default: node.issuer_default,
                underlying_default: node.underlying_default,
                successors: vec![],
            },
            &cure,
            calendar,
            (node.cash_settlement_open, node.securities_settlement_open),
            &mut deliveries,
        )?;
        s.pool = transition.state;
        s.pool.dividend_receivables = pending_fruits;
        let mut delivered_basis = 0;
        for &(tranche, lot, quantity, strike) in &deliveries {
            let slice = &mut s.slices[lot];
            let end = slice
                .share_start
                .checked_add(
                    i64::try_from(quantity).map_err(|_| invalid("delivery range overflow"))?,
                )
                .ok_or_else(|| invalid("delivery range overflow"))?;
            if end > slice.share_end {
                return Err(invalid("delivery exceeds identified physical interval"));
            }
            s.holder_delivered_property[tranche].push(EbHolderDeliveredLotV10 {
                property: EbPropertyIntervalV10 {
                    lot_id: slice.lot_id.clone(),
                    start: slice.share_start,
                    end,
                },
                delivered_at: node.at.clone(),
                sale_eligible_date: calendar.advance_business_days(node.at.date, 1)?,
            });
            slice.share_start = end;
            settled = settled
                .checked_add(quantity)
                .ok_or_else(|| invalid("delivered quantity overflow"))?;
            delivered_basis = inst_add(
                delivered_basis,
                inst_mul(u128::from(quantity), u128::from(strike))?,
            )?;
        }
        for i in 0..s.tranches.len() {
            eb10_pay_tranche(
                &mut s,
                i,
                inst_add(
                    transition.pool_transition.cash_paid_minor_units_by_tranche[i],
                    transition.dividend_cash_by_tranche_minor_units[i],
                )?,
                &node.at,
                &mut log,
            )?;
        }
        eb10_log(
            &mut log,
            "unsecured issuer funds",
            &node.at,
            InstitutionalCashParty::External("EB issuer".into()),
            eb10_sponsor(),
            session.unsecured_cash_minor_units,
        );
        eb10_log(
            &mut log,
            "cure fee",
            &node.at,
            eb10_sponsor(),
            InstitutionalCashParty::External("cure arrangement".into()),
            transition.sponsor_fee_minor_units,
        );
        let principal_cash = transition
            .pool_transition
            .cash_paid_minor_units_by_tranche
            .iter()
            .try_fold(0, |a, q| inst_add(a, *q))?;
        retired = inst_add(retired, inst_add(principal_cash, delivered_basis)?)?;
    } else {
        let partitions = s
            .activations
            .iter()
            .map(|a| a.property.clone())
            .collect::<Vec<_>>();
        eb10_partition(&mut s, &partitions, config.base.max_slices)?;
        let (paid, delivered) = eb10_settlement_only(&mut s, config, node, calendar, &mut log)?;
        retired = inst_add(retired, paid)?;
        settled = settled
            .checked_add(delivered)
            .ok_or_else(|| invalid("settlement total overflow"))?;
    }
    s.last_processed = Some(node.at.clone());
    eb10_validate(&s, config)?;
    let mut sources = 0;
    let mut uses = 0;
    for t in &log {
        let internal = |p: &InstitutionalCashParty| match p {
            InstitutionalCashParty::Actor(_) => true,
            InstitutionalCashParty::External(id) => id.starts_with("funded bidder:"),
        };
        if !internal(&t.payer) && internal(&t.payee) {
            sources = inst_add(sources, t.amount_fen)?;
        }
        if internal(&t.payer) && !internal(&t.payee) {
            uses = inst_add(uses, t.amount_fen)?;
        }
    }
    let cash_residual = inst_balance(&[eb10_cash(&s)?, uses], &[before_cash, sources])?;
    let title_residual = inst_balance(&[eb10_physical(&s)?], &[before_title])?;
    let debt_residual = inst_balance(&[eb10_debt(&s)?, retired], &[before_debt, new_debt])?;
    if cash_residual != 0 || title_residual != 0 || debt_residual != 0 {
        return Err(invalid("V10 cash/title/debt conservation failure"));
    }
    Ok(EbJudicialFreezeRolloverTransitionV10 {
        state: s,
        cash_transfers: log,
        newly_settled_shares: settled,
        cash_residual_fen: cash_residual,
        title_residual,
        debt_residual_fen: debt_residual,
    })
}

struct Eb10Game<'a> {
    cfg: &'a EbJudicialFreezeRolloverGameConfigV10,
    nodes: &'a [EbJudicialFreezeRolloverNodeV10],
    calendar: &'a ChinaExchangeCalendar,
}
impl InstitutionalFiniteGame for Eb10Game<'_> {
    type State = EbJudicialFreezeRolloverStateV10;
    fn initial(&self) -> Self::State {
        self.cfg.initial.clone()
    }
    fn len(&self) -> usize {
        self.nodes.len()
    }
    fn at(&self, n: usize) -> InstitutionalInstant {
        self.nodes[n].at.clone()
    }
    fn successors(&self, n: usize) -> &[(usize, f64)] {
        &self.nodes[n].successors
    }
    fn stages(&self, n: usize) -> usize {
        self.nodes[n].stages.len()
    }
    fn menu(&self, n: usize, k: usize) -> (InstitutionalActor, Vec<String>) {
        let s = &self.nodes[n].stages[k];
        (
            s.actor.clone(),
            s.actions.iter().map(|(id, _)| id.clone()).collect(),
        )
    }
    fn advance(
        &self,
        s: &Self::State,
        n: usize,
        choices: &[usize],
    ) -> Result<Self::State, CbPricingError> {
        let mut actions = vec![];
        for (stage, k) in self.nodes[n].stages.iter().zip(choices) {
            let a = &stage.actions[*k].1;
            let actor = match a {
                EbJudicialActionV10::Sponsor(_) => InstitutionalActor::EbSponsor,
                EbJudicialActionV10::Consent { actor, .. } => actor.clone(),
                EbJudicialActionV10::Exchange { tranche, .. } => {
                    InstitutionalActor::EbHolder(*tranche)
                }
            };
            if actor != stage.actor {
                return Err(invalid("judicial stage actor does not own action"));
            }
            actions.push(a.clone());
        }
        Ok(advance_eb_judicial_freeze_rollover_state_v10(
            self.cfg,
            s,
            &self.nodes[n],
            &actions,
            self.calendar,
        )?
        .state)
    }
    fn terminal(&self, s: &Self::State, n: usize) -> Result<InstValues, CbPricingError> {
        let positive = !s.pool.pool.underlying_defaulted;
        let tail = s.pool.pool.active_units.iter().any(|q| *q > 0)
            || !s.pool.pool.pending_deliveries.is_empty()
            || s.court_cash.iter().any(|c| c.balance_fen > 0)
            || s.awards.iter().any(|a| !a.property.is_empty())
            || s.fruit_entitlements.iter().any(|f| f.amount_fen > 0)
            || !s.pool.dividend_receivables.is_empty();
        let outstanding = s
            .pool
            .pool
            .liquidation_claims_minor_units
            .iter()
            .any(|q| *q > 0);
        if tail
            || (outstanding && (positive || s.pool.pool.collateral_cash_minor_units > 0))
            || positive
                && s.activations.iter().any(|a| {
                    s.orders
                        .iter()
                        .find(|o| o.order_id == a.order_id)
                        .and_then(|o| s.court_claims.get(&o.claim_id))
                        .is_some_and(|c| c.recovered_fen < c.cap_fen)
                        && s.slices
                            .iter()
                            .any(|p| eb10_overlap(&eb10_property(p), &a.property))
                })
        {
            return Err(CbPricingError::UnsupportedClause(
                "judicial terminal has an unresolved valuable legal/financing tail".into(),
            ));
        }
        let mark = if positive {
            ValueInterval::rounded(self.nodes[n].observed_mark_fen.numerator as f64)
                .scale(&ValueInterval::rounded(
                    1.0 / self.nodes[n].observed_mark_fen.denominator as f64,
                ))
                .scale(&ValueInterval::rounded(0.01))
        } else {
            ValueInterval::exact(0.0)
        };
        let mut v = BTreeMap::new();
        for (i, cash) in s.holder_cash_accounts_fen.iter().enumerate() {
            let q = s.holder_delivered_property[i]
                .iter()
                .try_fold(0u128, |a, l| {
                    inst_add(a, u128::from(eb10_quantity(&l.property)?))
                })?;
            v.insert(
                InstitutionalActor::EbHolder(i),
                ValueInterval::fen(*cash).plus(&mark.scale(&ValueInterval::rounded(q as f64))),
            );
        }
        for (id, cash) in &s.lender_cash_fen {
            v.insert(
                InstitutionalActor::EbLender(id.clone()),
                ValueInterval::fen(*cash),
            );
        }
        let shares = s
            .slices
            .iter()
            .chain(&s.unpledged_slices)
            .try_fold(0u128, |a, p| {
                inst_add(a, u128::from(eb10_quantity(&eb10_property(p))?))
            })?;
        v.insert(
            InstitutionalActor::EbSponsor,
            ValueInterval::fen(inst_add(
                s.pool.pool.sponsor_free_cash_minor_units,
                s.pool.pool.collateral_cash_minor_units,
            )?)
            .plus(&mark.scale(&ValueInterval::rounded(shares as f64))),
        );
        Ok(v)
    }
    fn actors(&self) -> Vec<InstitutionalActor> {
        let mut actors = std::collections::BTreeSet::new();
        actors.insert(InstitutionalActor::EbSponsor);
        for i in 0..self.cfg.initial.tranches.len() {
            actors.insert(InstitutionalActor::EbHolder(i));
        }
        for id in self.cfg.initial.lender_cash_fen.keys() {
            actors.insert(InstitutionalActor::EbLender(id.clone()));
        }
        for n in self.nodes {
            for s in &n.stages {
                actors.insert(s.actor.clone());
            }
        }
        actors.into_iter().collect()
    }
}
fn eb10_admit_game(
    contracts: &[ResolvedConvertibleBond],
    market: &ConvertibleMarketSnapshot,
    config: &EbJudicialFreezeRolloverGameConfigV10,
    nodes: &[EbJudicialFreezeRolloverNodeV10],
) -> Result<(), CbPricingError> {
    let root = nodes
        .first()
        .ok_or_else(|| invalid("empty judicial scenario"))?;
    let mut pool = config.base.pool.pool.clone();
    pool.initial = config.initial.pool.pool.clone();
    // Contract admission only: no exchange transition or synthetic business day.
    let observation = EbPoolScenarioNode {
        session: EbPoolSession {
            date: root.at.date,
            stock_price: market.spot,
            max_sale_shares: 0,
            liquidation_haircut: 0.0,
            impact_per_float: 0.0,
            free_float_shares: 1,
            dividend_minor_units_per_share: 0,
            unsecured_cash_minor_units: 0,
        },
        submissions: vec![],
        issuer_default: false,
        underlying_default: false,
        successors: vec![],
    };
    eb_validate_pricing(contracts, market, &pool, &[observation])
}
pub fn solve_eb_judicial_freeze_disposal_and_rollover_game_v10(
    contracts: &[ResolvedConvertibleBond],
    market: &ConvertibleMarketSnapshot,
    config: &EbJudicialFreezeRolloverGameConfigV10,
    nodes: &[EbJudicialFreezeRolloverNodeV10],
) -> Result<EbJudicialFreezeRolloverGameReportV10, CbPricingError> {
    eb10_admit_game(contracts, market, config, nodes)?;
    if contracts.len() != config.initial.tranches.len() {
        return Err(invalid("judicial contracts/tranches dimension mismatch"));
    }
    let calendar = &contracts
        .first()
        .ok_or_else(|| invalid("empty judicial contracts"))?
        .calendar;
    let game = Eb10Game {
        cfg: config,
        nodes,
        calendar,
    };
    let budget = InstitutionalDeviationConfig {
        scope: DeviationScope::RootOnly,
        epsilon_cny: 0.0,
        max_histories: config.base.max_explored_states,
        max_action_evaluations: config.base.max_explored_states,
        max_depth: config.max_depth,
    };
    let tree = inst_tree(&game, market, &budget, config.max_actions_per_stage)?;
    let (values, policy) = inst_solve(&tree);
    Ok(EbJudicialFreezeRolloverGameReportV10 {
        actor_values_cny: values.into_iter().map(|(a, v)| (a, v.midpoint())).collect(),
        policy,
        explored_histories: tree.len(),
        independent_deviation_residual: None,
    })
}
pub fn verify_eb_judicial_freeze_rollover_equilibrium_deviation(
    contracts: &[ResolvedConvertibleBond],
    market: &ConvertibleMarketSnapshot,
    problem: EbJudicialDeviationProblem<'_>,
    config: &InstitutionalDeviationConfig,
) -> Result<InstitutionalDeviationReport, CbPricingError> {
    match problem {
        EbJudicialDeviationProblem::Wave9 { .. } => Ok(inst_incomplete(
            config,
            "Wave9 policy lacks history-complete holder and lender consent stages".into(),
            vec![InstitutionalHistoryStep::Arrive { node: 0 }],
        )),
        EbJudicialDeviationProblem::Extended {
            config: cfg,
            nodes,
            policy,
        } => {
            eb10_admit_game(contracts, market, cfg, nodes)?;
            let calendar = &contracts
                .first()
                .ok_or_else(|| invalid("empty judicial contracts"))?
                .calendar;
            let game = Eb10Game {
                cfg,
                nodes,
                calendar,
            };
            match inst_tree(&game, market, config, cfg.max_actions_per_stage) {
                Ok(tree) => inst_verify(&tree, &game.actors(), policy, config),
                Err(CbPricingError::ResourceLimit(e) | CbPricingError::UnsupportedClause(e)) => {
                    Ok(inst_incomplete(
                        config,
                        e,
                        vec![InstitutionalHistoryStep::Arrive { node: 0 }],
                    ))
                }
                Err(e) => Err(e),
            }
        }
    }
}

fn eb10_settlement_only(
    s: &mut EbJudicialFreezeRolloverStateV10,
    cfg: &EbJudicialFreezeRolloverGameConfigV10,
    node: &EbJudicialFreezeRolloverNodeV10,
    calendar: &ChinaExchangeCalendar,
    log: &mut Vec<InstitutionalCashTransfer>,
) -> Result<(Fen, u64), CbPricingError> {
    let mut retired = 0;
    let mut delivered = 0u64;
    if node.issuer_default {
        s.pool.pool.liquidation_started = true;
    }
    if !s.pool.pool.liquidation_started {
        let mut due = s.tranches.iter().enumerate().try_fold(0, |a, (i, t)| {
            inst_add(
                a,
                if t.maturity_date <= node.at.date {
                    inst_mul(
                        u128::from(s.pool.pool.active_units[i]),
                        t.principal_minor_units,
                    )?
                } else {
                    0
                },
            )
        })?;
        if due > 0 {
            if !node.cash_settlement_open {
                return Err(invalid(
                    "maturity requires a resolved open cash payment instant",
                ));
            }
            for p in &s.pool.pool.pending_deliveries {
                if p.shares_delivered && !p.residual_paid && p.residual_payment_date <= node.at.date
                {
                    due = inst_add(due, p.residual_minor_units)?;
                }
            }
            if due
                > s.pool
                    .pool
                    .collateral_cash_minor_units
                    .saturating_sub(eb_reserved_cash(&s.pool.pool)?)
            {
                s.pool.pool.liquidation_started = true;
            }
        }
    }
    if s.pool.pool.liquidation_started {
        for f in std::mem::take(&mut s.pool.provisional_exchanges) {
            let i = s
                .pool
                .pool
                .pending_deliveries
                .iter()
                .position(|p| f.matches(p))
                .ok_or_else(|| invalid("lost provisional settlement claim"))?;
            let p = s.pool.pool.pending_deliveries.remove(i);
            if p.shares_delivered {
                return Err(invalid("cannot restore delivered provisional claim"));
            }
            for (lot, q) in p.lot_shares {
                s.pool.pool.lots[lot].reserved_shares = s.pool.pool.lots[lot]
                    .reserved_shares
                    .checked_sub(q)
                    .ok_or_else(|| invalid("provisional reserve mismatch"))?;
            }
            s.pool.pool.active_units[f.tranche] = s.pool.pool.active_units[f.tranche]
                .checked_add(f.units)
                .ok_or_else(|| invalid("provisional principal overflow"))?;
        }
        for (i, t) in s.tranches.iter().enumerate() {
            s.pool.pool.liquidation_claims_minor_units[i] = inst_add(
                s.pool.pool.liquidation_claims_minor_units[i],
                inst_mul(
                    u128::from(s.pool.pool.active_units[i]),
                    t.principal_minor_units,
                )?,
            )?;
            s.pool.pool.active_units[i] = 0;
        }
    }
    let pending = std::mem::take(&mut s.pool.pool.pending_deliveries);
    for mut p in pending {
        let frozen = s
            .pool
            .frozen_entitlements
            .iter()
            .find(|f| f.matches(&p))
            .ok_or_else(|| invalid("missing frozen settlement basis"))?
            .clone();
        let authorized = p.lot_shares.iter().all(|(i, _)| {
            let property = eb10_property(&s.slices[*i]);
            s.slices[*i]
                .restricted_until
                .is_none_or(|d| d <= node.at.date)
                && !s
                    .activations
                    .iter()
                    .any(|a| eb10_overlap(&a.property, &property))
                && !s
                    .awards
                    .iter()
                    .flat_map(|a| &a.property)
                    .any(|a| eb10_overlap(a, &property))
        });
        if !p.shares_delivered
            && p.delivery_date <= node.at.date
            && node.securities_settlement_open
            && authorized
            && (p.residual_paid
                || (node.cash_settlement_open
                    && p.residual_payment_date <= node.at.date
                    && p.residual_minor_units <= s.pool.pool.collateral_cash_minor_units))
        {
            for &(i, q) in &p.lot_shares {
                let lot = &mut s.pool.pool.lots[i];
                lot.reserved_shares = lot
                    .reserved_shares
                    .checked_sub(q)
                    .ok_or_else(|| invalid("settlement reserve underflow"))?;
                lot.pledged_shares = lot
                    .pledged_shares
                    .checked_sub(q)
                    .ok_or_else(|| invalid("settlement title underflow"))?;
                let slice = &mut s.slices[i];
                let start = slice.share_start;
                let end = start
                    .checked_add(
                        i64::try_from(q).map_err(|_| invalid("settlement title overflow"))?,
                    )
                    .ok_or_else(|| invalid("settlement title overflow"))?;
                if end > slice.share_end {
                    return Err(invalid("settlement exceeds identified interval"));
                }
                s.holder_delivered_property[p.tranche].push(EbHolderDeliveredLotV10 {
                    property: EbPropertyIntervalV10 {
                        lot_id: slice.lot_id.clone(),
                        start,
                        end,
                    },
                    delivered_at: node.at.clone(),
                    sale_eligible_date: calendar.advance_business_days(node.at.date, 1)?,
                });
                slice.share_start = end;
                delivered = delivered
                    .checked_add(q)
                    .ok_or_else(|| invalid("delivery sum overflow"))?;
                retired = inst_add(
                    retired,
                    inst_mul(u128::from(q), u128::from(frozen.exchange_price_minor_units))?,
                )?;
            }
            if !p.residual_paid {
                s.pool.pool.collateral_cash_minor_units -= p.residual_minor_units;
                eb10_pay_tranche(s, p.tranche, p.residual_minor_units, &node.at, log)?;
                retired = inst_add(retired, p.residual_minor_units)?;
                p.residual_minor_units = 0;
                p.residual_paid = true;
            }
            p.shares_delivered = true;
        }
        if !p.shares_delivered || !p.residual_paid {
            s.pool.pool.pending_deliveries.push(p);
        }
    }
    if node.cash_settlement_open {
        if !s.pool.pool.liquidation_started {
            let due = s
                .tranches
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    if t.maturity_date <= node.at.date {
                        inst_mul(
                            u128::from(s.pool.pool.active_units[i]),
                            t.principal_minor_units,
                        )
                    } else {
                        Ok(0)
                    }
                })
                .collect::<Result<Vec<_>, _>>()?;
            let total = due.iter().try_fold(0, |a, q| inst_add(a, *q))?;
            if total
                <= s.pool
                    .pool
                    .collateral_cash_minor_units
                    .saturating_sub(eb_reserved_cash(&s.pool.pool)?)
            {
                for (i, q) in due.into_iter().enumerate() {
                    if q > 0 {
                        s.pool.pool.collateral_cash_minor_units -= q;
                        s.pool.pool.active_units[i] = 0;
                        eb10_pay_tranche(s, i, q, &node.at, log)?;
                        retired = inst_add(retired, q)?;
                    }
                }
            } else {
                for (i, t) in s.tranches.iter().enumerate() {
                    s.pool.pool.liquidation_claims_minor_units[i] = inst_add(
                        s.pool.pool.liquidation_claims_minor_units[i],
                        inst_mul(
                            u128::from(s.pool.pool.active_units[i]),
                            t.principal_minor_units,
                        )?,
                    )?;
                    s.pool.pool.active_units[i] = 0;
                }
                s.pool.pool.liquidation_started = true;
            }
        }
        let mut terms = cfg.base.pool.pool.clone();
        terms.tranches = s.tranches.clone();
        let mut paid = vec![0; s.tranches.len()];
        eb_waterfall(&terms, &mut s.pool.pool, &mut paid, node.at.date)?;
        for (i, q) in paid.into_iter().enumerate() {
            eb10_pay_tranche(s, i, q, &node.at, log)?;
            retired = inst_add(retired, q)?;
        }
    } else if s
        .tranches
        .iter()
        .enumerate()
        .any(|(i, t)| t.maturity_date <= node.at.date && s.pool.pool.active_units[i] > 0)
    {
        return Err(invalid(
            "maturity cash system closed; supply the separately resolved payment instant",
        ));
    }
    s.pool
        .pool
        .pending_deliveries
        .retain(|p| !p.shares_delivered || !p.residual_paid);
    s.pool
        .frozen_entitlements
        .retain(|f| s.pool.pool.pending_deliveries.iter().any(|p| f.matches(p)));
    s.pool.provisional_exchanges.retain(|f| {
        s.pool
            .pool
            .pending_deliveries
            .iter()
            .any(|p| f.matches(p) && !p.shares_delivered)
    });
    s.pool.reserved_cash_minor_units = eb_reserved_cash(&s.pool.pool)?;
    Ok((retired, delivered))
}
