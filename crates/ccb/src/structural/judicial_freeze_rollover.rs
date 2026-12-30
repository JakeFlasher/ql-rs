use super::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbShareSlice {
    pub slice_id: String,
    pub lot_id: String,
    pub share_start: i64,
    pub share_end: i64,
    pub restricted_until: Option<Date>,
    pub pledge_registration_rank: u32,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EbJudicialOrderKind {
    EffectiveFreeze,
    WaitingFreeze { queue_order: u32 },
    JudicialMark { disposal_authorized: bool },
    SalePermittedWithControlledProceeds,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbJudicialExpiryRule {
    Never,
    Through(Date),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbJudicialOrder {
    pub order_id: String,
    pub slice_id: String,
    pub share_range: (i64, i64),
    pub creditor_id: String,
    pub kind: EbJudicialOrderKind,
    pub claim_cap_fen: u128,
    pub freezes_fruits: bool,
    pub pledgee_priority_recognized: bool,
    pub expiry: EbJudicialExpiryRule,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EbJudicialLegalEvent {
    Issue(EbJudicialOrder),
    Release {
        order_id: String,
        share_range: (i64, i64),
    },
    Renew {
        order_id: String,
        expiry: EbJudicialExpiryRule,
    },
    AuthorizeDisposal {
        order_id: String,
        pledgee_priority_recognized: bool,
    },
    ReleaseControlledCash {
        cash_id: String,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbCourtControlledCash {
    pub cash_id: String,
    pub order_id: String,
    pub controlled_proceeds_fen: u128,
    /// Earliest court-authorized release; an explicit release instruction is required.
    pub settlement_date: Date,
    pub creditor_id: String,
    pub claim_cap_fen: u128,
    pub pledgee_priority_recognized: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbJudicialAuctionBid {
    pub bidder_id: String,
    pub quantity: u64,
    pub price_fen: u128,
    pub funded_cash_fen: u128,
    pub pays_on_settlement: bool,
}
/// Atomic auction batch: title/cash settle only if every winning bid pays.
/// A failed batch leaves property in the pool for a later executable auction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbJudicialAuctionReceivable {
    pub auction_id: String,
    pub slice_id: String,
    pub quantity: u64,
    pub gross_fen: u128,
    pub cost_fen: u128,
    pub settlement_date: Date,
    pub court_release_date: Date,
    pub will_settle: bool,
    pub controlling_order: Option<EbJudicialOrder>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbRolloverFacilityKind {
    Rollover,
    Refinancing,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbRolloverFacilityOffer {
    pub offer_id: String,
    pub lender_id: String,
    pub tranche: usize,
    pub kind: EbRolloverFacilityKind,
    pub advance_fen: u128,
    pub repayment_fen: u128,
    /// External arrangement expense, not an additional lender repayment.
    pub fee_fen: u128,
    pub max_ltv: f64,
    pub spread_bps: u32,
    pub new_maturity: Date,
    pub waterfall_rank: u16,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverState {
    pub pool: EbGamePoolState,
    pub tranches: Vec<EbTrancheTerms>,
    /// One slice per pool lot, in the same order. Zero-length consumed slices remain
    /// as stable references; orders on them cannot create physical inventory.
    pub slices: Vec<EbShareSlice>,
    pub orders: Vec<EbJudicialOrder>,
    pub court_cash: Vec<EbCourtControlledCash>,
    pub auction_receivables: Vec<EbJudicialAuctionReceivable>,
    pub lender_cash_fen: std::collections::BTreeMap<String, u128>,
    pub refinancing_lenders: std::collections::BTreeMap<usize, String>,
    pub competing_creditor_recoveries_fen: std::collections::BTreeMap<String, u128>,
    pub order_recoveries_fen: std::collections::BTreeMap<String, u128>,
    pub paid_by_tranche_fen: Vec<u128>,
    pub rolls: usize,
}
impl EbJudicialFreezeRolloverState {
    pub fn from_pool(config: &EbTopupDividendGameConfig) -> Result<Self, CbPricingError> {
        let mut slices = Vec::new();
        for l in &config.initial.pool.lots {
            if l.judicially_frozen {
                return Err(invalid(
                    "identified judicial state requires orders, not an ambiguous initial freeze bit",
                ));
            }
            slices.push(EbShareSlice {
                slice_id: l.id.clone(),
                lot_id: l.id.clone(),
                share_start: 0,
                share_end: i64::try_from(l.pledged_shares)
                    .map_err(|_| invalid("judicial range overflow"))?,
                restricted_until: l.unlock_date,
                pledge_registration_rank: 0,
            });
        }
        Ok(Self {
            pool: config.initial.clone(),
            tranches: config.pool.tranches.clone(),
            slices,
            orders: Vec::new(),
            court_cash: Vec::new(),
            auction_receivables: Vec::new(),
            lender_cash_fen: Default::default(),
            refinancing_lenders: Default::default(),
            competing_creditor_recoveries_fen: Default::default(),
            order_recoveries_fen: Default::default(),
            paid_by_tranche_fen: vec![0; config.pool.tranches.len()],
            rolls: 0,
        })
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverTerms {
    pub pool: EbTopupDividendGameConfig,
    pub max_slices: usize,
    pub max_rolls: usize,
    pub max_explored_states: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverNode {
    pub pool_node: EbPoolScenarioNode,
    pub legal_events: Vec<EbJudicialLegalEvent>,
    pub auction_bids: Vec<EbJudicialAuctionBid>,
    pub auction_settlement_date: Date,
    pub court_release_date: Date,
    pub authorized_disposal_cost_fen: u128,
    pub rollover_market_open: bool,
    pub facility_offers: Vec<EbRolloverFacilityOffer>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverAction {
    pub action_id: String,
    pub cure: EbSponsorCureAction,
    /// One authorized uniform-price auction per close; zero means no disposal.
    pub disposal_slice_id: Option<String>,
    pub disposal_quantity: u64,
    pub reserve_price_fen: u128,
    pub facility_offer_id: Option<String>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverTransition {
    pub state: EbJudicialFreezeRolloverState,
    pub pool_transition: EbGamePoolTransition,
    pub auction_fills: Vec<(String, u64)>,
    pub settled_auction_fen: u128,
    pub auction_costs_fen: u128,
    pub refinanced_principal_fen: u128,
    pub financing_fees_fen: u128,
    pub promoted_shares: u64,
    pub cash_conservation_residual_fen: i128,
    pub share_conservation_residual: i128,
    pub debt_conservation_residual_fen: i128,
}
fn judicial_total_cash(s: &EbJudicialFreezeRolloverState) -> Result<u128, CbPricingError> {
    let mut cash = eb_add(
        s.pool.pool.collateral_cash_minor_units,
        s.pool.pool.sponsor_free_cash_minor_units,
    )?;
    for c in &s.court_cash {
        cash = eb_add(cash, c.controlled_proceeds_fen)?;
    }
    for c in s
        .lender_cash_fen
        .values()
        .chain(s.competing_creditor_recoveries_fen.values())
        .chain(&s.paid_by_tranche_fen)
    {
        cash = eb_add(cash, *c)?;
    }
    // Record-date dividend prefunding remains an asset until the payment phase.
    for r in &s.pool.dividend_receivables {
        cash = eb_add(cash, r.funded_shortfall_minor_units)?;
    }
    Ok(cash)
}
pub(super) fn judicial_claims(s: &EbJudicialFreezeRolloverState) -> Result<u128, CbPricingError> {
    let mut total = 0;
    for (i, t) in s.tranches.iter().enumerate() {
        total = eb_add(
            total,
            eb_add(
                eb_mul(
                    u128::from(s.pool.pool.active_units[i]),
                    t.principal_minor_units,
                )?,
                s.pool.pool.liquidation_claims_minor_units[i],
            )?,
        )?;
    }
    for p in &s.pool.pool.pending_deliveries {
        if !p.shares_delivered {
            let f = s
                .pool
                .frozen_entitlements
                .iter()
                .find(|f| f.matches(p))
                .ok_or_else(|| invalid("missing frozen claim basis"))?;
            let shares = p
                .lot_shares
                .iter()
                .try_fold(0, |a, (_, q)| eb_add(a, u128::from(*q)))?;
            total = eb_add(
                total,
                eb_mul(shares, u128::from(f.exchange_price_minor_units))?,
            )?;
        }
        if !p.residual_paid {
            total = eb_add(total, p.residual_minor_units)?;
        }
    }
    Ok(total)
}
fn authorized_sale(order: &EbJudicialOrder) -> bool {
    matches!(
        order.kind,
        EbJudicialOrderKind::SalePermittedWithControlledProceeds
            | EbJudicialOrderKind::JudicialMark {
                disposal_authorized: true
            }
    )
}

fn judicial_validate(
    s: &EbJudicialFreezeRolloverState,
    terms: &EbJudicialFreezeRolloverTerms,
) -> Result<(), CbPricingError> {
    if s.slices.len() != s.pool.pool.lots.len()
        || s.slices.len() > terms.max_slices
        || s.rolls > terms.max_rolls
        || s.tranches.len() != terms.pool.pool.tranches.len() + s.refinancing_lenders.len()
        || s.refinancing_lenders.iter().any(|(i, lender)| {
            *i < terms.pool.pool.tranches.len()
                || *i >= s.tranches.len()
                || !s.lender_cash_fen.contains_key(lender)
        })
        || s.tranches
            .iter()
            .zip(&terms.pool.pool.tranches)
            .any(|(t, old)| t.id != old.id)
        || s.pool.pool.active_units.len() != s.tranches.len()
        || s.pool.pool.liquidation_claims_minor_units.len() != s.tranches.len()
        || s.pool.exchange_prices_minor_units.len() != s.tranches.len()
        || s.paid_by_tranche_fen.len() != s.tranches.len()
    {
        return Err(invalid("judicial slice/claim shape"));
    }
    let mut ids = std::collections::BTreeSet::new();
    for (i, slice) in s.slices.iter().enumerate() {
        if slice.slice_id.is_empty()
            || slice.lot_id.is_empty()
            || s.pool.pool.lots[i].id != slice.slice_id
            || s.pool.pool.lots[i].reserved_shares > s.pool.pool.lots[i].pledged_shares
            || !ids.insert(&slice.slice_id)
            || eb10_quantity(&eb10_property(slice))? != s.pool.pool.lots[i].pledged_shares
            || s.slices[..i].iter().any(|p| {
                p.lot_id == slice.lot_id
                    && p.share_start < slice.share_end
                    && slice.share_start < p.share_end
            })
        {
            return Err(invalid("invalid/overlapping judicial property ranges"));
        }
    }
    for (i, o) in s.orders.iter().enumerate() {
        if o.order_id.is_empty()
            || o.creditor_id.is_empty()
            || o.share_range.0 < 0
            || o.share_range.0 >= o.share_range.1
            || !s.slices.iter().any(|p| {
                p.slice_id == o.slice_id
                    && p.share_start <= o.share_range.0
                    && p.share_end >= o.share_range.1
            })
            || s.orders[..i].iter().any(|p| {
                p.order_id == o.order_id
                    && p.slice_id == o.slice_id
                    && p.share_range.0 < o.share_range.1
                    && o.share_range.0 < p.share_range.1
            })
        {
            return Err(invalid("invalid/duplicate judicial order scope"));
        }
    }
    inst_unique(
        s.court_cash
            .iter()
            .map(|cash| cash.cash_id.as_str())
            .chain(s.auction_receivables.iter().map(|a| a.auction_id.as_str())),
    )?;
    inst_unique(s.auction_receivables.iter().map(|a| a.slice_id.as_str()))?;
    for a in &s.auction_receivables {
        let i = s
            .slices
            .iter()
            .position(|p| p.slice_id == a.slice_id)
            .ok_or_else(|| invalid("auction lost property"))?;
        let lot = &s.pool.pool.lots[i];
        if a.quantity == 0
            || a.quantity > lot.pledged_shares - lot.reserved_shares
            || a.gross_fen == 0
            || a.cost_fen > a.gross_fen
            || a.court_release_date < a.settlement_date
            || s.pool
                .pool
                .last_session
                .is_some_and(|last| a.settlement_date <= last)
            || a.controlling_order.as_ref().is_some_and(|o| {
                o.order_id.is_empty()
                    || o.creditor_id.is_empty()
                    || o.slice_id != a.slice_id
                    || o.share_range != (s.slices[i].share_start, s.slices[i].share_end)
                    || !authorized_sale(o)
            })
        {
            return Err(invalid("invalid auction receivable"));
        }
    }
    for cash in &s.court_cash {
        let mut live = false;
        for o in s.orders.iter().filter(|o| o.order_id == cash.order_id) {
            live = true;
            if o.creditor_id != cash.creditor_id
                || o.claim_cap_fen != cash.claim_cap_fen
                || o.pledgee_priority_recognized != cash.pledgee_priority_recognized
            {
                return Err(invalid("controlled cash differs from its court order"));
            }
        }
        let recovered = s.order_recoveries_fen.get(&cash.order_id);
        // Older ledgers first recorded recoveries at release. A full
        // disposal leaves a consumed slice as the receipt's reference.
        let consumed = || {
            cash.cash_id.rsplit_once(':').is_some_and(|(source, day)| {
                day.parse::<i32>().is_ok_and(|d| {
                    d <= cash.settlement_date.days()
                        && s.pool
                            .pool
                            .last_session
                            .is_some_and(|last| d <= last.days())
                }) && s.slices.iter().any(|p| {
                    p.share_start == p.share_end
                        && (p.slice_id == source
                            || source.strip_prefix("fruit:") == Some(&p.slice_id))
                })
            })
        };
        if cash.order_id.is_empty()
            || cash.creditor_id.is_empty()
            || recovered.is_some_and(|q| *q > cash.claim_cap_fen)
            || (!live && recovered.is_none() && !consumed())
        {
            return Err(invalid("inconsistent controlled cash claim"));
        }
    }
    Ok(())
}
// Split physical property and remap every pending/frozen/provisional claim in the
// same transaction. Waiting quantities are attributes, never extra shares.
pub(super) fn judicial_split(
    s: &mut EbJudicialFreezeRolloverState,
    slice_id: &str,
    cuts: &[i64],
    max: usize,
) -> Result<(), CbPricingError> {
    let index = s
        .slices
        .iter()
        .position(|x| x.slice_id == slice_id)
        .ok_or_else(|| invalid("unknown judicial slice"))?;
    let original = s.slices[index].clone();
    let mut bounds = vec![original.share_start, original.share_end];
    bounds.extend(
        cuts.iter()
            .copied()
            .filter(|x| *x > original.share_start && *x < original.share_end),
    );
    bounds.sort_unstable();
    bounds.dedup();
    if bounds.len() <= 2 {
        return Ok(());
    }
    if s.auction_receivables.iter().any(|a| a.slice_id == slice_id) {
        return Err(invalid(
            "cannot repartition property awaiting auction title settlement",
        ));
    }
    let count = bounds.len() - 1;
    if s.slices.len() + count - 1 > max {
        return Err(CbPricingError::ResourceLimit(
            "judicial slice budget".into(),
        ));
    }
    let old_pending = s.pool.pool.pending_deliveries.clone();
    let mut fragments = Vec::new();
    let mut lots = Vec::new();
    for w in bounds.windows(2) {
        let mut f = original.clone();
        f.share_start = w[0];
        f.share_end = w[1];
        f.slice_id = format!("{}@{}:{}", original.lot_id, w[0], w[1]);
        let mut lot = s.pool.pool.lots[index].clone();
        lot.id = f.slice_id.clone();
        lot.pledged_shares = (w[1] - w[0]) as u64;
        lot.reserved_shares = 0;
        fragments.push(f);
        lots.push(lot);
    }
    let mut free = lots.iter().map(|l| l.pledged_shares).collect::<Vec<_>>();
    for p in &mut s.pool.pool.pending_deliveries {
        let mut mapped = Vec::new();
        for &(old, q) in &p.lot_shares {
            if old < index {
                mapped.push((old, q));
            } else if old > index {
                mapped.push((old + count - 1, q));
            } else if p.shares_delivered {
                mapped.push((index, q)); // Historical title is not a fresh physical reservation.
            } else {
                let mut left = q;
                for (k, available) in free.iter_mut().enumerate() {
                    let take = left.min(*available);
                    left -= take;
                    *available -= take;
                    if take > 0 {
                        mapped.push((index + k, take));
                        lots[k].reserved_shares += take;
                    }
                }
                if left != 0 {
                    return Err(invalid("judicial reservation partition overflow"));
                }
            }
        }
        p.lot_shares = mapped;
    }
    for f in s
        .pool
        .frozen_entitlements
        .iter_mut()
        .chain(&mut s.pool.provisional_exchanges)
    {
        let i = old_pending
            .iter()
            .position(|p| f.matches(p))
            .ok_or_else(|| invalid("lost judicial pending claim"))?;
        f.lot_shares = s.pool.pool.pending_deliveries[i].lot_shares.clone();
    }
    let mut orders = Vec::new();
    for o in s.orders.drain(..) {
        if o.slice_id != slice_id {
            orders.push(o);
            continue;
        }
        for f in &fragments {
            let start = o.share_range.0.max(f.share_start);
            let end = o.share_range.1.min(f.share_end);
            if start < end {
                let mut part = o.clone();
                part.slice_id = f.slice_id.clone();
                part.share_range = (start, end);
                orders.push(part);
            }
        }
    }
    s.orders = orders;
    s.slices.splice(index..=index, fragments);
    s.pool.pool.lots.splice(index..=index, lots);
    Ok(())
}
fn judicial_promote(s: &mut EbJudicialFreezeRolloverState) -> Result<u64, CbPricingError> {
    let mut promoted = 0u64;
    for slice in &s.slices {
        // SPC 2021 opinions, arts. 3–4. A mark occupies the property
        // until its release, just like an effective freeze in this profile.
        let mut active = false;
        let mut queue = BTreeMap::new();
        for (i, o) in s
            .orders
            .iter()
            .enumerate()
            .filter(|(_, o)| o.slice_id == slice.slice_id)
        {
            if let EbJudicialOrderKind::WaitingFreeze { queue_order } = o.kind {
                if queue.insert(queue_order, i).is_some() {
                    return Err(CbPricingError::UnsupportedClause(
                        "overlapping waiting freezes require distinct queue priority".into(),
                    ));
                }
            } else if active {
                return Err(invalid(
                    "multiple effective freezes on one property interval",
                ));
            } else {
                active = true;
            }
        }
        if !active && let Some((_, &i)) = queue.first_key_value() {
            s.orders[i].kind = EbJudicialOrderKind::EffectiveFreeze;
            promoted = promoted
                .checked_add((slice.share_end - slice.share_start) as u64)
                .ok_or_else(|| invalid("promotion overflow"))?;
        }
    }
    Ok(promoted)
}
fn judicial_settle_auctions(
    s: &mut EbJudicialFreezeRolloverState,
    date: Date,
) -> Result<(u128, u128, u64), CbPricingError> {
    let mut proceeds = 0;
    let mut costs = 0;
    let mut shares = 0u64;
    let pending = std::mem::take(&mut s.auction_receivables);
    for a in pending {
        if a.settlement_date > date {
            s.auction_receivables.push(a);
            continue;
        }
        if !a.will_settle {
            continue;
        }
        let i = s
            .slices
            .iter()
            .position(|p| p.slice_id == a.slice_id)
            .ok_or_else(|| invalid("auction lost property"))?;
        if a.quantity > s.pool.pool.lots[i].pledged_shares - s.pool.pool.lots[i].reserved_shares {
            return Err(invalid("auction overlaps protected property"));
        }
        if s.orders.iter().any(|o| {
            o.slice_id == a.slice_id
                && !matches!(o.kind, EbJudicialOrderKind::WaitingFreeze { .. })
                && a.controlling_order.as_ref().is_none_or(|frozen| {
                    !authorized_sale(o)
                        || frozen.order_id != o.order_id
                        || frozen.creditor_id != o.creditor_id
                        || frozen.claim_cap_fen != o.claim_cap_fen
                        || frozen.pledgee_priority_recognized != o.pledgee_priority_recognized
                })
        }) {
            return Err(invalid(
                "auction authority conflicts with intervening restraint",
            ));
        }
        s.pool.pool.lots[i].pledged_shares -= a.quantity;
        s.slices[i].share_end -= a.quantity as i64;
        for o in &mut s.orders {
            if o.slice_id == a.slice_id {
                o.share_range.1 = o.share_range.1.min(s.slices[i].share_end);
            }
        }
        s.orders.retain(|o| o.share_range.0 < o.share_range.1);
        shares = shares
            .checked_add(a.quantity)
            .ok_or_else(|| invalid("auction shares overflow"))?;
        proceeds = eb_add(proceeds, a.gross_fen)?;
        costs = eb_add(costs, a.cost_fen)?;
        let net = a
            .gross_fen
            .checked_sub(a.cost_fen)
            .ok_or_else(|| invalid("auction costs exceed funded receipts"))?;
        if let Some(o) = a.controlling_order {
            s.order_recoveries_fen
                .entry(o.order_id.clone())
                .or_default();
            s.court_cash.push(EbCourtControlledCash {
                cash_id: a.auction_id,
                order_id: o.order_id,
                controlled_proceeds_fen: net,
                settlement_date: a.court_release_date,
                creditor_id: o.creditor_id,
                claim_cap_fen: o.claim_cap_fen,
                pledgee_priority_recognized: o.pledgee_priority_recognized,
            });
        } else {
            s.pool.pool.collateral_cash_minor_units =
                eb_add(s.pool.pool.collateral_cash_minor_units, net)?;
        }
    }
    Ok((proceeds, costs, shares))
}
fn judicial_terms(
    terms: &EbJudicialFreezeRolloverTerms,
    s: &EbJudicialFreezeRolloverState,
) -> EbTopupDividendGameConfig {
    let mut cfg = terms.pool.clone();
    cfg.pool.tranches = s.tranches.clone();
    cfg.dividend_rules
        .resize(s.tranches.len(), EbGameDividendRule::EscrowRetention);
    cfg
}
/// Identified legal instructions precede promotion, funding, reservations and the
/// common EB atomic-settlement barrier. Auctions create receivables, not cash.
pub fn advance_eb_judicial_freeze_rollover_state(
    terms: &EbJudicialFreezeRolloverTerms,
    input: &EbJudicialFreezeRolloverState,
    node: &EbJudicialFreezeRolloverNode,
    action: &EbJudicialFreezeRolloverAction,
    calendar: &crate::ChinaExchangeCalendar,
) -> Result<EbJudicialFreezeRolloverTransition, CbPricingError> {
    judicial_validate(input, terms)?;
    inst_unique(node.facility_offers.iter().map(|f| f.offer_id.as_str()))?;
    eb_game_terms(&judicial_terms(terms, input), &input.pool)?;
    let date = node.pool_node.session.date;
    eb_check_cure_edge(&input.pool.pool, date)?;
    if !terms.pool.pool.legal_events.is_empty() {
        return Err(invalid(
            "identified judicial kernel does not mix unnamed legal freezes",
        ));
    }
    if let EbSponsorCureAction::TopUp { share_lots, .. } = &action.cure
        && !share_lots.is_empty()
    {
        return Err(invalid(
            "judicial share topups require pre-identified property slices",
        ));
    }
    if let Some(last) = input.pool.pool.last_session
        && (date <= last
            || input
                .auction_receivables
                .iter()
                .any(|a| last < a.settlement_date && a.settlement_date < date)
            || input.orders.iter().any(|o| match o.expiry {
                EbJudicialExpiryRule::Never => false,
                EbJudicialExpiryRule::Through(d) => calendar
                    .advance_business_days(d, 1)
                    .is_ok_and(|e| last < e && e < date),
            }))
    {
        return Err(invalid(
            "judicial scenario skips an expiry/auction settlement",
        ));
    }
    let mut state = input.clone();
    // Carry the order identity beyond the sale or expiry of the last
    // affected share. Zero is registered cash with no recovery yet.
    for receipt in &input.court_cash {
        state
            .order_recoveries_fen
            .entry(receipt.order_id.clone())
            .or_default();
    }
    let scopes = state
        .slices
        .iter()
        .map(|slice| {
            let cuts = state
                .orders
                .iter()
                .filter(|o| o.slice_id == slice.slice_id)
                .flat_map(|o| [o.share_range.0, o.share_range.1])
                .collect::<Vec<_>>();
            (slice.slice_id.clone(), cuts)
        })
        .collect::<Vec<_>>();
    for (id, cuts) in scopes {
        if !cuts.is_empty() {
            judicial_split(&mut state, &id, &cuts, terms.max_slices)?;
        }
    }
    let cash_before = judicial_total_cash(&state)?;
    let debt_before = judicial_claims(&state)?;
    let shares_before = state
        .pool
        .pool
        .lots
        .iter()
        .try_fold(0u128, |a, l| eb_add(a, u128::from(l.pledged_shares)))?;
    // Renewal represents a timely pre-resolved instruction rather than its disclosure date.
    // It cannot revive an order removed by an already processed promotion.
    for e in &node.legal_events {
        if let EbJudicialLegalEvent::Renew { order_id, expiry } = e {
            if matches!(expiry,EbJudicialExpiryRule::Through(d) if *d<date) {
                return Err(invalid("renewal already expired"));
            }
            let mut found = false;
            for o in &mut state.orders {
                if o.order_id == *order_id {
                    o.expiry = *expiry;
                    found = true;
                }
            }
            if !found {
                return Err(invalid("renewal names unknown order"));
            }
        }
    }
    state.orders.retain(|o| match o.expiry {
        EbJudicialExpiryRule::Never => true,
        EbJudicialExpiryRule::Through(d) => date <= d,
    });
    for event in &node.legal_events {
        match event {
            EbJudicialLegalEvent::Issue(order) => {
                if order.order_id.is_empty()
                    || order.creditor_id.is_empty()
                    || matches!(order.expiry,EbJudicialExpiryRule::Through(d) if d<date)
                    || state.orders.iter().any(|o| o.order_id == order.order_id)
                    || state
                        .court_cash
                        .iter()
                        .any(|c| c.order_id == order.order_id)
                    || state.order_recoveries_fen.contains_key(&order.order_id)
                    || state.auction_receivables.iter().any(|a| {
                        a.controlling_order
                            .as_ref()
                            .is_some_and(|o| o.order_id == order.order_id)
                    })
                {
                    return Err(invalid("duplicate issued judicial order identity"));
                }
                let lot_id = state
                    .slices
                    .iter()
                    .find(|s| s.slice_id == order.slice_id)
                    .map(|s| s.lot_id.clone())
                    .or_else(|| {
                        state
                            .slices
                            .iter()
                            .find(|s| s.lot_id == order.slice_id)
                            .map(|s| s.lot_id.clone())
                    })
                    .ok_or_else(|| invalid("order names unknown slice/physical lot"))?;
                let targets = state
                    .slices
                    .iter()
                    .filter(|s| {
                        s.lot_id == lot_id
                            && s.share_start < order.share_range.1
                            && order.share_range.0 < s.share_end
                    })
                    .map(|s| s.slice_id.clone())
                    .collect::<Vec<_>>();
                let covered = state
                    .slices
                    .iter()
                    .filter(|s| targets.contains(&s.slice_id))
                    .map(|s| {
                        s.share_end.min(order.share_range.1)
                            - s.share_start.max(order.share_range.0)
                    })
                    .sum::<i64>();
                if order.share_range.0 < 0
                    || order.share_range.1 <= order.share_range.0
                    || covered != order.share_range.1 - order.share_range.0
                {
                    return Err(invalid(
                        "judicial order exceeds remaining physical property",
                    ));
                }
                for id in targets {
                    judicial_split(
                        &mut state,
                        &id,
                        &[order.share_range.0, order.share_range.1],
                        terms.max_slices,
                    )?;
                }
                for s in &state.slices {
                    if s.lot_id == lot_id
                        && s.share_start >= order.share_range.0
                        && s.share_end <= order.share_range.1
                        && s.share_end > s.share_start
                    {
                        let mut part = order.clone();
                        part.slice_id = s.slice_id.clone();
                        part.share_range = (s.share_start, s.share_end);
                        state.orders.push(part);
                    }
                }
            }
            EbJudicialLegalEvent::Release {
                order_id,
                share_range,
            } => {
                if share_range.0 < 0 || share_range.0 >= share_range.1 {
                    return Err(invalid("empty judicial release scope"));
                }
                let scopes = state
                    .orders
                    .iter()
                    .filter(|o| {
                        o.order_id == *order_id
                            && o.share_range.0 < share_range.1
                            && share_range.0 < o.share_range.1
                    })
                    .map(|o| o.slice_id.clone())
                    .collect::<Vec<_>>();
                if scopes.is_empty() {
                    return Err(invalid("release names no live order scope"));
                }
                for id in scopes {
                    judicial_split(
                        &mut state,
                        &id,
                        &[share_range.0, share_range.1],
                        terms.max_slices,
                    )?;
                }
                state.orders.retain(|o| {
                    !(o.order_id == *order_id
                        && o.share_range.0 >= share_range.0
                        && o.share_range.1 <= share_range.1)
                });
            }
            EbJudicialLegalEvent::AuthorizeDisposal {
                order_id,
                pledgee_priority_recognized,
            } => {
                let mut found = false;
                for o in &mut state.orders {
                    if o.order_id == *order_id {
                        if matches!(o.kind, EbJudicialOrderKind::WaitingFreeze { .. }) {
                            return Err(invalid("unpromoted freeze cannot authorize sale"));
                        }
                        found = true;
                        o.kind = EbJudicialOrderKind::SalePermittedWithControlledProceeds;
                        o.pledgee_priority_recognized = *pledgee_priority_recognized;
                    }
                }
                if !found {
                    return Err(invalid("disposal authorization names unknown order"));
                }
            }
            _ => {}
        }
    }
    let promoted = judicial_promote(&mut state)?;
    let (mut proceeds, mut costs, mut auctioned) = judicial_settle_auctions(&mut state, date)?;
    let mut fills = Vec::new();
    if action.disposal_quantity > 0 {
        let id = action
            .disposal_slice_id
            .as_ref()
            .ok_or_else(|| invalid("disposal needs identified property"))?;
        let i = state
            .slices
            .iter()
            .position(|s| s.slice_id == *id)
            .ok_or_else(|| invalid("unknown disposal slice"))?;
        let slice = &state.slices[i];
        let lot = &state.pool.pool.lots[i];
        if slice.restricted_until.is_some_and(|d| date < d)
            || action.disposal_quantity > lot.pledged_shares - lot.reserved_shares
            || state.auction_receivables.iter().any(|a| a.slice_id == *id)
            || node.auction_settlement_date < date
            || !calendar.is_business_day(node.auction_settlement_date)?
            || node.court_release_date < node.auction_settlement_date
        {
            return Err(invalid(
                "disposal is restricted, reserved or has invalid settlement clocks",
            ));
        }
        let controlling = state
            .orders
            .iter()
            .find(|o| {
                o.slice_id == *id && !matches!(o.kind, EbJudicialOrderKind::WaitingFreeze { .. })
            })
            .cloned();
        if controlling.as_ref().is_some_and(|o| !authorized_sale(o)) {
            return Err(invalid(
                "court has not authorized disposal of this interval",
            ));
        }
        let mut bids = node.auction_bids.clone();
        bids.sort_by(|a, b| {
            b.price_fen
                .cmp(&a.price_fen)
                .then_with(|| a.bidder_id.cmp(&b.bidder_id))
        });
        let mut ids = std::collections::BTreeSet::new();
        let mut left = action.disposal_quantity;
        let mut clearing = 0;
        let mut will_settle = true;
        for bid in bids {
            if bid.bidder_id.is_empty() || !ids.insert(bid.bidder_id.clone()) || bid.price_fen == 0
            {
                return Err(invalid("invalid/duplicate auction bid"));
            }
            if bid.price_fen < action.reserve_price_fen || left == 0 {
                continue;
            }
            let funded = (bid.funded_cash_fen / bid.price_fen).min(u128::from(u64::MAX)) as u64;
            let q = left.min(bid.quantity).min(funded);
            if q > 0 {
                left -= q;
                clearing = bid.price_fen;
                fills.push((bid.bidder_id, q));
                will_settle &= bid.pays_on_settlement;
            }
        }
        let quantity = action.disposal_quantity - left;
        if quantity > 0 {
            let gross = eb_mul(u128::from(quantity), clearing)?;
            if node.authorized_disposal_cost_fen > gross {
                return Err(invalid("auction costs exceed funded receipts"));
            }
            state.auction_receivables.push(EbJudicialAuctionReceivable {
                auction_id: format!("{}:{}", id, date.days()),
                slice_id: id.clone(),
                quantity,
                gross_fen: gross,
                cost_fen: node.authorized_disposal_cost_fen,
                settlement_date: node.auction_settlement_date,
                court_release_date: node.court_release_date,
                will_settle,
                controlling_order: controlling,
            });
            let (p, c, q) = judicial_settle_auctions(&mut state, date)?;
            proceeds = eb_add(proceeds, p)?;
            costs = eb_add(costs, c)?;
            auctioned = auctioned
                .checked_add(q)
                .ok_or_else(|| invalid("auction quantity overflow"))?;
        }
    }
    for e in &node.legal_events {
        if let EbJudicialLegalEvent::ReleaseControlledCash { cash_id } = e {
            let i = state
                .court_cash
                .iter()
                .position(|c| c.cash_id == *cash_id)
                .ok_or_else(|| invalid("unknown controlled cash release"))?;
            let cash = state
                .court_cash
                .get(i)
                .cloned()
                .ok_or_else(|| invalid("controlled cash row disappeared"))?;
            if cash.cash_id.starts_with("fruit:")
                && state.orders.iter().any(|o| {
                    o.freezes_fruits
                        && o.order_id != cash.order_id
                        && o.creditor_id != cash.creditor_id
                        && state
                            .orders
                            .iter()
                            .any(|c| c.order_id == cash.order_id && c.slice_id == o.slice_id)
                })
            {
                return Err(CbPricingError::UnsupportedClause(
                    "competing fruit restraints require resolved distribution authority".into(),
                ));
            }
            if date < cash.settlement_date {
                return Err(invalid("court cash is not yet releasable"));
            }
            state.court_cash.remove(i);
            let debt = state.tranches.iter().enumerate().try_fold(0, |a, (i, t)| {
                eb_add(
                    a,
                    eb_add(
                        eb_mul(
                            u128::from(state.pool.pool.active_units[i]),
                            t.principal_minor_units,
                        )?,
                        state.pool.pool.liquidation_claims_minor_units[i],
                    )?,
                )
            })?;
            let debt = state
                .pool
                .provisional_exchanges
                .iter()
                .try_fold(debt, |a, f| {
                    eb_add(
                        a,
                        eb_mul(
                            u128::from(f.units),
                            state.tranches[f.tranche].principal_minor_units,
                        )?,
                    )
                })?;
            let secured = if cash.pledgee_priority_recognized {
                cash.controlled_proceeds_fen
                    .min(debt.saturating_sub(state.pool.pool.collateral_cash_minor_units))
            } else {
                0
            };
            let creditor = (cash.controlled_proceeds_fen - secured).min(
                cash.claim_cap_fen
                    .saturating_sub(*state.order_recoveries_fen.get(&cash.order_id).unwrap_or(&0)),
            );
            let order_paid = state.order_recoveries_fen.entry(cash.order_id).or_default();
            *order_paid = eb_add(*order_paid, creditor)?;
            let recovery = state
                .competing_creditor_recoveries_fen
                .entry(cash.creditor_id)
                .or_default();
            *recovery = eb_add(*recovery, creditor)?;
            state.pool.pool.collateral_cash_minor_units = eb_add(
                state.pool.pool.collateral_cash_minor_units,
                cash.controlled_proceeds_fen - creditor,
            )?;
        }
    }
    let mut refinanced = 0;
    let mut financing_fees = 0;
    let mut promised_increment = 0;
    if let Some(id) = &action.facility_offer_id {
        let offer = node
            .facility_offers
            .iter()
            .find(|o| o.offer_id == *id)
            .ok_or_else(|| invalid("unknown funded facility offer"))?;
        if !node.rollover_market_open
            || state.rolls >= terms.max_rolls
            || offer.tranche >= state.tranches.len()
            || !offer.max_ltv.is_finite()
            || !(0.0..=1.0).contains(&offer.max_ltv)
            || offer.new_maturity <= date
            || !calendar.is_business_day(offer.new_maturity)?
            || state.pool.pool.liquidation_started
            || node.pool_node.issuer_default
            || state
                .pool
                .pool
                .pending_deliveries
                .iter()
                .any(|p| p.tranche == offer.tranche)
        {
            return Err(invalid(
                "unavailable rollover/financing terms or pending tranche",
            ));
        }
        let index = offer.tranche;
        let units = state.pool.pool.active_units[index];
        let due = eb_mul(
            u128::from(units),
            state.tranches[index].principal_minor_units,
        )?;
        if units == 0 || state.tranches[index].maturity_date > date {
            return Err(invalid("facility must refinance a due live claim"));
        }
        let mut eligible = 0u64;
        for (i, s) in state.slices.iter().enumerate() {
            if s.restricted_until.is_none_or(|d| d <= date)
                && !state
                    .auction_receivables
                    .iter()
                    .any(|a| a.slice_id == s.slice_id)
                && !state
                    .orders
                    .iter()
                    .any(|o| o.slice_id == s.slice_id && !o.pledgee_priority_recognized)
            {
                eligible = eligible
                    .checked_add(
                        state.pool.pool.lots[i].pledged_shares
                            - state.pool.pool.lots[i].reserved_shares,
                    )
                    .ok_or_else(|| invalid("LTV share overflow"))?;
            }
        }
        let collateral_spot =
            if state.pool.pool.underlying_defaulted || node.pool_node.underlying_default {
                0.0
            } else {
                node.pool_node.session.stock_price
            };
        let collateral = crate::state::cash_proceeds_fen(eligible, collateral_spot, 0.0)
            .ok_or_else(|| invalid("LTV collateral overflow"))?;
        let (ln, ld) =
            crate::state::decimal_ratio(offer.max_ltv).ok_or_else(|| invalid("LTV ratio"))?;
        let cap = crate::state::rational_product_floor(&[collateral, ln], &[ld])
            .ok_or_else(|| invalid("LTV overflow"))?;
        let other_debt = state
            .tranches
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != index)
            .try_fold(0, |a, (i, t)| {
                eb_add(
                    a,
                    eb_add(
                        eb_mul(
                            u128::from(state.pool.pool.active_units[i]),
                            t.principal_minor_units,
                        )?,
                        state.pool.pool.liquidation_claims_minor_units[i],
                    )?,
                )
            })?;
        let cap = cap.saturating_sub(other_debt);
        if offer.waterfall_rank != state.tranches[index].waterfall_rank {
            return Err(invalid(
                "refinancing may not change other creditors' secured priority without consent",
            ));
        }
        let promise_base = if offer.kind == EbRolloverFacilityKind::Rollover {
            due
        } else {
            offer.advance_fen
        };
        let spread = crate::state::rational_product_floor(
            &[
                promise_base,
                u128::from(offer.spread_bps),
                (offer.new_maturity - date) as u128,
            ],
            &[3_650_000],
        )
        .ok_or_else(|| invalid("facility spread overflow"))?;
        if offer.repayment_fen < eb_add(promise_base, spread)?
            || promise_base > cap
            || offer.fee_fen > state.pool.pool.sponsor_free_cash_minor_units
        {
            return Err(invalid(
                "unfunded fee, spread or insufficient unencumbered LTV",
            ));
        }
        state.pool.pool.sponsor_free_cash_minor_units -= offer.fee_fen;
        financing_fees = offer.fee_fen;
        promised_increment = if offer.kind == EbRolloverFacilityKind::Refinancing {
            offer.repayment_fen
        } else {
            offer.repayment_fen - promise_base
        };
        match offer.kind {
            EbRolloverFacilityKind::Rollover => {
                if offer.advance_fen != 0
                    || offer.repayment_fen % u128::from(units) != 0
                    || offer.waterfall_rank != state.tranches[index].waterfall_rank
                {
                    return Err(invalid(
                        "rollover is an exact amendment, not new cash or unilateral rank change",
                    ));
                }
                state.tranches[index].principal_minor_units =
                    offer.repayment_fen / u128::from(units);
                state.tranches[index].maturity_date = offer.new_maturity;
            }
            EbRolloverFacilityKind::Refinancing => {
                let funds = state
                    .lender_cash_fen
                    .get_mut(&offer.lender_id)
                    .ok_or_else(|| invalid("facility lacks identified lender cash"))?;
                if offer.advance_fen != due || *funds < due {
                    return Err(invalid("refinancing must actually fund old principal"));
                }
                *funds -= due;
                if let Some(lender) = state.refinancing_lenders.get(&index) {
                    let cash = state.lender_cash_fen.entry(lender.clone()).or_default();
                    *cash = eb_add(*cash, due)?;
                } else {
                    state.paid_by_tranche_fen[index] =
                        eb_add(state.paid_by_tranche_fen[index], due)?;
                }
                state.pool.pool.active_units[index] = 0;
                refinanced = due;
                let new = state.tranches.len();
                state
                    .refinancing_lenders
                    .insert(new, offer.lender_id.clone());
                state.tranches.push(EbTrancheTerms {
                    id: format!("facility:{}", offer.offer_id),
                    units: 1,
                    principal_minor_units: offer.repayment_fen,
                    exchange_price_minor_units: u64::MAX,
                    conversion_start: offer.new_maturity,
                    conversion_end: offer.new_maturity,
                    maturity_date: offer.new_maturity,
                    delivery_lag_sessions: 0,
                    waterfall_rank: offer.waterfall_rank,
                });
                state.pool.pool.active_units.push(1);
                state.pool.pool.liquidation_claims_minor_units.push(0);
                state.pool.exchange_prices_minor_units.push(u64::MAX);
                state
                    .pool
                    .cumulative_dividends_minor_units_per_share
                    .push(0);
                for r in &mut state.pool.dividend_receivables {
                    r.holder_cash_minor_units.push(0);
                }
                state.paid_by_tranche_fen.push(0);
            }
        }
        state.rolls += 1;
    }
    // Marks and waiting restraints never authorize exchange. Authorized auction
    // property also remains unavailable until title/cash settlement completes.
    for (i, slice) in state.slices.iter().enumerate() {
        state.pool.pool.lots[i].judicially_frozen =
            state.orders.iter().any(|o| o.slice_id == slice.slice_id)
                || state
                    .auction_receivables
                    .iter()
                    .any(|a| a.slice_id == slice.slice_id);
        state.pool.pool.lots[i].freeze_release_date = None;
        state.pool.pool.lots[i].unlock_date = slice.restricted_until;
    }
    // Frozen fruits are tracked as court cash, not usable covenant/maturity cash.
    let mut pool_node = node.pool_node.clone();
    if !terms.pool.dividends.is_empty() && state.orders.iter().any(|o| o.freezes_fruits) {
        return Err(CbPricingError::UnsupportedClause("judicial frozen fruits require session cash dividends, not overlapping record/pay events".into()));
    }
    let dividend = pool_node.session.dividend_minor_units_per_share;
    let mut dividend_sources = 0;
    if dividend > 0 {
        for (i, slice) in state.slices.iter().enumerate() {
            let cash = eb_mul(u128::from(state.pool.pool.lots[i].pledged_shares), dividend)?;
            dividend_sources = eb_add(dividend_sources, cash)?;
            let creditors = state
                .orders
                .iter()
                .filter(|o| o.slice_id == slice.slice_id && o.freezes_fruits)
                .map(|o| &o.creditor_id)
                .collect::<std::collections::BTreeSet<_>>();
            if cash > 0 && creditors.len() > 1 {
                // Single-item cash ledgers cannot disambiguate multiple record-date restraints;
                // reject overlapping fruit freezes unless distribution authority is supplied.
                return Err(CbPricingError::UnsupportedClause(
                    "competing fruit restraints require resolved distribution authority".into(),
                ));
            }
            if let Some(o) = state
                .orders
                .iter()
                .filter(|o| o.slice_id == slice.slice_id && o.freezes_fruits)
                .min_by_key(|o| {
                    (
                        match o.kind {
                            EbJudicialOrderKind::EffectiveFreeze
                            | EbJudicialOrderKind::SalePermittedWithControlledProceeds => (0, 0),
                            EbJudicialOrderKind::JudicialMark { .. } => (1, 0),
                            EbJudicialOrderKind::WaitingFreeze { queue_order } => (2, queue_order),
                        },
                        &o.order_id,
                    )
                })
            {
                state
                    .order_recoveries_fen
                    .entry(o.order_id.clone())
                    .or_default();
                state.court_cash.push(EbCourtControlledCash {
                    cash_id: format!("fruit:{}:{}", slice.slice_id, date.days()),
                    order_id: o.order_id.clone(),
                    controlled_proceeds_fen: cash,
                    settlement_date: date,
                    creditor_id: o.creditor_id.clone(),
                    claim_cap_fen: o.claim_cap_fen,
                    pledgee_priority_recognized: o.pledgee_priority_recognized,
                });
            } else {
                state.pool.pool.collateral_cash_minor_units =
                    eb_add(state.pool.pool.collateral_cash_minor_units, cash)?;
            }
        }
        pool_node.session.dividend_minor_units_per_share = 0;
    }
    pool_node.session.max_sale_shares = 0; // Only the explicit executable auction sells.
    let cfg = judicial_terms(terms, &state);
    let transition =
        advance_eb_pool_with_action(&cfg, &state.pool, &pool_node, &action.cure, calendar)?;
    let before_lots = state.pool.pool.lots.clone();
    let before_pool = state.pool.clone();
    state.pool = transition.state.clone();
    let mut delivered = 0u128;
    for (i, slice) in state.slices.iter_mut().enumerate() {
        let removed = before_lots[i].pledged_shares - state.pool.pool.lots[i].pledged_shares;
        slice.share_end -= removed as i64;
        delivered = eb_add(delivered, u128::from(removed))?;
    }
    for o in &mut state.orders {
        let slice = state
            .slices
            .iter()
            .find(|s| s.slice_id == o.slice_id)
            .ok_or_else(|| invalid("order lost slice"))?;
        o.share_range.1 = o.share_range.1.min(slice.share_end);
    }
    state.orders.retain(|o| o.share_range.0 < o.share_range.1);
    for i in 0..state.tranches.len() {
        let paid = transition.pool_transition.cash_paid_minor_units_by_tranche[i];
        let paid = eb_add(paid, transition.dividend_cash_by_tranche_minor_units[i])?;
        if let Some(lender) = state.refinancing_lenders.get(&i) {
            let cash = state.lender_cash_fen.entry(lender.clone()).or_default();
            *cash = eb_add(*cash, paid)?;
        } else {
            state.paid_by_tranche_fen[i] = eb_add(state.paid_by_tranche_fen[i], paid)?;
        }
    }
    let cash_after = judicial_total_cash(&state)?;
    let external_sources = eb_add(
        eb_add(proceeds, dividend_sources)?,
        eb_add(
            transition.dividend_source_minor_units,
            pool_node.session.unsecured_cash_minor_units,
        )?,
    )?;
    let external_costs = eb_add(
        eb_add(costs, financing_fees)?,
        transition.sponsor_fee_minor_units,
    )?;
    let cash_residual = crate::state::exact_balance_residual(
        &[cash_after, external_costs],
        &[cash_before, external_sources],
    )
    .ok_or_else(|| invalid("judicial cash balance overflow"))?;
    let shares_after = state
        .pool
        .pool
        .lots
        .iter()
        .try_fold(0u128, |a, l| eb_add(a, u128::from(l.pledged_shares)))?;
    let share_residual = crate::state::exact_balance_residual(
        &[shares_after, delivered, u128::from(auctioned)],
        &[shares_before],
    )
    .ok_or_else(|| invalid("judicial share balance overflow"))?;
    let mut delivery_principal = 0;
    let mut old_delivered = vec![0u64; state.tranches.len()];
    for p in before_pool
        .pool
        .pending_deliveries
        .iter()
        .filter(|p| !p.shares_delivered)
    {
        let f = before_pool
            .frozen_entitlements
            .iter()
            .find(|f| f.matches(p))
            .ok_or_else(|| invalid("missing delivery basis"))?;
        let restored = state.pool.pool.liquidation_started
            && before_pool
                .provisional_exchanges
                .iter()
                .any(|f| f.matches(p));
        let still_pending = state
            .pool
            .pool
            .pending_deliveries
            .iter()
            .any(|q| f.matches(q) && !q.shares_delivered);
        if !restored && !still_pending {
            old_delivered[p.tranche] = old_delivered[p.tranche]
                .checked_add(f.original_shares)
                .ok_or_else(|| invalid("delivery count overflow"))?;
            delivery_principal = eb_add(
                delivery_principal,
                eb_mul(
                    u128::from(f.original_shares),
                    u128::from(f.exchange_price_minor_units),
                )?,
            )?;
        }
    }
    for (i, &q) in transition
        .pool_transition
        .shares_delivered_by_tranche
        .iter()
        .enumerate()
    {
        let newly_delivered = q
            .checked_sub(old_delivered[i])
            .ok_or_else(|| invalid("duplicate delivered title"))?;
        delivery_principal = eb_add(
            delivery_principal,
            eb_mul(
                u128::from(newly_delivered),
                u128::from(state.pool.exchange_prices_minor_units[i]),
            )?,
        )?;
    }
    let debt_cash = transition
        .pool_transition
        .cash_paid_minor_units_by_tranche
        .iter()
        .try_fold(refinanced, |a, p| eb_add(a, *p))?;
    let debt_residual = crate::state::exact_balance_residual(
        &[judicial_claims(&state)?, debt_cash, delivery_principal],
        &[debt_before, promised_increment],
    )
    .ok_or_else(|| invalid("judicial debt balance overflow"))?;
    if cash_residual != 0 || share_residual != 0 || debt_residual != 0 {
        return Err(invalid("judicial cash/title/debt conservation failure"));
    }
    judicial_validate(&state, terms)?;
    Ok(EbJudicialFreezeRolloverTransition {
        state,
        pool_transition: transition,
        auction_fills: fills,
        settled_auction_fen: proceeds,
        auction_costs_fen: costs,
        refinanced_principal_fen: refinanced,
        financing_fees_fen: financing_fees,
        promoted_shares: promoted,
        cash_conservation_residual_fen: cash_residual,
        share_conservation_residual: share_residual,
        debt_conservation_residual_fen: debt_residual,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverGameConfig {
    pub terms: EbJudicialFreezeRolloverTerms,
    pub initial: EbJudicialFreezeRolloverState,
    pub sponsor_actions: Vec<Vec<EbJudicialFreezeRolloverAction>>,
    pub max_actions_per_state: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverPolicyEntry {
    pub node: usize,
    pub state: EbJudicialFreezeRolloverState,
    pub action: EbJudicialFreezeRolloverAction,
    pub facility_accepted: bool,
    pub holder_submissions: Vec<EbExchangeSubmission>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct EbJudicialFreezeRolloverGameReport {
    pub value_by_tranche: Vec<f64>,
    pub sponsor_wealth: f64,
    pub lender_wealth: std::collections::BTreeMap<String, f64>,
    pub policy: Vec<EbJudicialFreezeRolloverPolicyEntry>,
    pub explored_states: usize,
    pub independent_deviation_residual: Option<f64>,
}
#[derive(Clone)]
struct JudicialGameValue {
    holders: Vec<f64>,
    sponsor: f64,
    lenders: std::collections::BTreeMap<String, f64>,
    action: EbJudicialFreezeRolloverAction,
    submissions: Vec<EbExchangeSubmission>,
    accepted: bool,
}
/// Bounded sponsor proposal -> creditor/lender consent -> sequential holder game.
/// Auction demand is executable input, not a claim of strategic bidder equilibrium.
pub fn solve_eb_judicial_freeze_disposal_and_rollover_game(
    contracts: &[ResolvedConvertibleBond],
    market: &ConvertibleMarketSnapshot,
    config: &EbJudicialFreezeRolloverGameConfig,
    nodes: &[EbJudicialFreezeRolloverNode],
) -> Result<EbJudicialFreezeRolloverGameReport, CbPricingError> {
    if nodes.is_empty()
        || config.sponsor_actions.len() != nodes.len()
        || contracts.len() != config.terms.pool.pool.tranches.len()
        || contracts.is_empty()
        || config.max_depth == 0
        || config.max_depth > 128
        || config.terms.max_explored_states == 0
        || nodes[0].pool_node.session.date != market.valuation_date
    {
        return Err(invalid("invalid judicial game shape/market anchor"));
    }
    judicial_validate(&config.initial, &config.terms)?;
    eb_game_terms(
        &judicial_terms(&config.terms, &config.initial),
        &config.initial.pool,
    )?;
    // Reuse the existing contract/tranche/calendar and joint-law admission checks.
    let base_nodes = nodes
        .iter()
        .map(|n| n.pool_node.clone())
        .collect::<Vec<_>>();
    eb_validate_pricing(contracts, market, &config.terms.pool.pool, &base_nodes)?;
    let horizon = nodes
        .iter()
        .map(|n| n.pool_node.session.date)
        .max()
        .ok_or_else(|| invalid("empty judicial horizon"))?;
    for (i, node) in nodes.iter().enumerate() {
        if config.sponsor_actions[i].is_empty()
            || config.sponsor_actions[i].len() > config.max_actions_per_state
            || node
                .facility_offers
                .iter()
                .any(|o| o.new_maturity > horizon)
        {
            return Err(invalid(
                "judicial finite menu or unvalued refinancing maturity",
            ));
        }
        let mut ids = std::collections::BTreeSet::new();
        if config.sponsor_actions[i]
            .iter()
            .any(|a| a.action_id.is_empty() || !ids.insert(&a.action_id))
        {
            return Err(invalid("duplicate sponsor action ID"));
        }
    }
    let choices = &config.terms.pool.holder_submission_choices;
    let order = &config.terms.pool.holder_move_order;
    if !choices.is_empty()
        && (choices.len() != contracts.len()
            || order.len() != contracts.len()
            || order
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != contracts.len()
            || order.iter().any(|i| *i >= contracts.len())
            || choices
                .iter()
                .any(|v| v.is_empty() || v.len() > config.max_actions_per_state))
    {
        return Err(invalid("invalid sequential judicial holder menus"));
    }
    struct Game<'a> {
        config: &'a EbJudicialFreezeRolloverGameConfig,
        nodes: &'a [EbJudicialFreezeRolloverNode],
        market: &'a ConvertibleMarketSnapshot,
        calendar: &'a crate::ChinaExchangeCalendar,
        count: usize,
        policy: Vec<EbJudicialFreezeRolloverPolicyEntry>,
    }
    impl Game<'_> {
        fn holders(
            &mut self,
            _i: usize,
            s: &EbJudicialFreezeRolloverState,
            a: &EbJudicialFreezeRolloverAction,
            node: EbJudicialFreezeRolloverNode,
            rank: usize,
            depth: usize,
        ) -> Result<JudicialGameValue, CbPricingError> {
            self.count += 1;
            if self.count > self.config.terms.max_explored_states || depth > self.config.max_depth {
                return Err(CbPricingError::ResourceLimit(
                    "judicial extensive-form state/depth budget".into(),
                ));
            }
            let cfg = &self.config.terms.pool;
            if !cfg.holder_submission_choices.is_empty() && rank < cfg.holder_move_order.len() {
                let tranche = cfg.holder_move_order[rank];
                let mut best: Option<JudicialGameValue> = None;
                for &units in &cfg.holder_submission_choices[tranche] {
                    if units > s.pool.pool.active_units[tranche] {
                        continue;
                    }
                    let mut next = node.clone();
                    if units > 0 {
                        next.pool_node.submissions.push(EbExchangeSubmission {
                            date: node.pool_node.session.date,
                            sequence: rank as u64,
                            tranche,
                            units,
                        });
                    }
                    let value = self.holders(_i, s, a, next, rank + 1, depth)?;
                    if best
                        .as_ref()
                        .is_none_or(|v| value.holders[tranche] > v.holders[tranche])
                    {
                        best = Some(value);
                    }
                }
                return best.ok_or_else(|| invalid("no lawful judicial holder election"));
            }
            let t = advance_eb_judicial_freeze_rollover_state(
                &self.config.terms,
                s,
                &node,
                a,
                self.calendar,
            )?;
            let next = t.state;
            let n = self.config.terms.pool.pool.tranches.len();
            let mut v = JudicialGameValue {
                holders: vec![0.0; n],
                sponsor: 0.0,
                lenders: Default::default(),
                action: a.clone(),
                submissions: node.pool_node.submissions.clone(),
                accepted: a.facility_offer_id.is_some(),
            };
            if node.pool_node.successors.is_empty() {
                let valuable = !next.pool.pool.underlying_defaulted
                    && next.slices.iter().any(|s| s.share_end > s.share_start);
                if next.pool.pool.active_units.iter().any(|q| *q > 0)
                    || !next.pool.pool.pending_deliveries.is_empty()
                    || !next.pool.dividend_receivables.is_empty()
                    || !next.court_cash.is_empty()
                    || !next.auction_receivables.is_empty()
                    || (next
                        .pool
                        .pool
                        .liquidation_claims_minor_units
                        .iter()
                        .any(|q| *q > 0)
                        && (valuable || next.pool.pool.collateral_cash_minor_units > 0))
                {
                    return Err(CbPricingError::UnsupportedClause(
                        "judicial horizon contains a valuable realization/financing tail".into(),
                    ));
                }
                if !next.pool.pool.underlying_defaulted
                    && node.pool_node.session.stock_price > 0.0
                    && next.orders.iter().any(|o| {
                        o.claim_cap_fen
                            > next
                                .order_recoveries_fen
                                .get(&o.order_id)
                                .copied()
                                .unwrap_or(0)
                            && next.slices.iter().any(|s| {
                                s.slice_id == o.slice_id
                                    && s.share_start < o.share_range.1
                                    && o.share_range.0 < s.share_end
                            })
                    })
                {
                    return Err(CbPricingError::UnsupportedClause(
                        "terminal sponsor property remains under an unresolved competing judicial freeze claim".into()));
                }
                for (h, p) in v.holders.iter_mut().zip(&next.paid_by_tranche_fen) {
                    *h = *p as f64 / 100.0;
                }
                let stock = if next.pool.pool.underlying_defaulted {
                    0.0
                } else {
                    node.pool_node.session.stock_price
                };
                let shares = next
                    .pool
                    .pool
                    .lots
                    .iter()
                    .chain(&next.pool.unpledged_lots)
                    .map(|l| l.pledged_shares as f64)
                    .sum::<f64>();
                v.sponsor = (next.pool.pool.sponsor_free_cash_minor_units as f64
                    + next.pool.pool.collateral_cash_minor_units as f64)
                    / 100.0
                    + shares * stock;
                v.lenders = next
                    .lender_cash_fen
                    .iter()
                    .map(|(k, c)| (k.clone(), *c as f64 / 100.0))
                    .collect();
            } else {
                for &(j, p) in &node.pool_node.successors {
                    if p == 0.0 {
                        continue;
                    }
                    let child = self.value(j, &next, depth + 1)?;
                    let df = self.market.discount_factor(
                        (self.nodes[j].pool_node.session.date - self.market.valuation_date) as f64
                            / 365.0,
                    ) / self.market.discount_factor(
                        (node.pool_node.session.date - self.market.valuation_date) as f64 / 365.0,
                    );
                    // Paid cash is carried in state. Discount only incremental future
                    // receipts, not money already paid at this node.
                    for k in 0..n {
                        let now = next.paid_by_tranche_fen[k] as f64 / 100.0;
                        v.holders[k] += p * (now + df * (child.holders[k] - now));
                    }
                    v.sponsor += p * df * child.sponsor;
                    for (k, c) in child.lenders {
                        *v.lenders.entry(k).or_default() += p * df * c;
                    }
                }
            }
            // Physical share transfers are terminal holder wealth as well as cash.
            // Add this node's deliveries once; descendants retain only residual pool property.
            for (i, q) in t
                .pool_transition
                .pool_transition
                .shares_delivered_by_tranche
                .iter()
                .take(n)
                .enumerate()
            {
                v.holders[i] += *q as f64
                    * if next.pool.pool.underlying_defaulted || node.pool_node.underlying_default {
                        0.0
                    } else {
                        node.pool_node.session.stock_price
                    };
            }
            finite(&[v.sponsor])?;
            finite(&v.holders)?;
            if v.lenders.values().any(|x| !x.is_finite()) {
                return Err(CbPricingError::NonFiniteResult);
            }
            Ok(v)
        }
        fn value(
            &mut self,
            i: usize,
            s: &EbJudicialFreezeRolloverState,
            depth: usize,
        ) -> Result<JudicialGameValue, CbPricingError> {
            let mut actions = self.config.sponsor_actions[i].clone();
            actions.sort_by(|a, b| a.action_id.cmp(&b.action_id));
            let mut best: Option<JudicialGameValue> = None;
            for a in actions {
                let mut node = self.nodes[i].clone();
                if !self.config.terms.pool.holder_submission_choices.is_empty() {
                    node.pool_node.submissions.clear();
                }
                let accepted = self.holders(i, s, &a, node.clone(), 0, depth);
                let mut value = match accepted {
                    Ok(v) => v,
                    Err(CbPricingError::InvalidInput(_)) => continue,
                    Err(e) => return Err(e),
                };
                if let Some(id) = &a.facility_offer_id {
                    let offer = self.nodes[i]
                        .facility_offers
                        .iter()
                        .find(|o| o.offer_id == *id)
                        .ok_or_else(|| invalid("missing facility"))?;
                    let mut reject = a.clone();
                    reject.facility_offer_id = None;
                    let outside = self.holders(i, s, &reject, node, 0, depth)?;
                    let (accept_value, reject_value) = if offer.kind
                        == EbRolloverFacilityKind::Rollover
                        && offer.tranche < value.holders.len()
                    {
                        (value.holders[offer.tranche], outside.holders[offer.tranche])
                    } else if offer.kind == EbRolloverFacilityKind::Rollover {
                        let lender = s
                            .refinancing_lenders
                            .get(&offer.tranche)
                            .ok_or_else(|| invalid("unknown rollover creditor"))?;
                        (
                            *value.lenders.get(lender).unwrap_or(&0.0),
                            *outside.lenders.get(lender).unwrap_or(&0.0),
                        )
                    } else {
                        (
                            *value.lenders.get(&offer.lender_id).unwrap_or(&0.0),
                            *outside.lenders.get(&offer.lender_id).unwrap_or(&0.0),
                        )
                    };
                    if accept_value < reject_value {
                        value = outside;
                        value.accepted = false;
                    }
                }
                if best.as_ref().is_none_or(|v| value.sponsor > v.sponsor) {
                    best = Some(value);
                }
            }
            let best = best.ok_or_else(|| invalid("no lawful funded judicial sponsor action"))?;
            self.policy.push(EbJudicialFreezeRolloverPolicyEntry {
                node: i,
                state: s.clone(),
                action: best.action.clone(),
                facility_accepted: best.accepted,
                holder_submissions: best.submissions.clone(),
            });
            Ok(best)
        }
    }
    let mut game = Game {
        config,
        nodes,
        market,
        calendar: &contracts[0].calendar,
        count: 0,
        policy: Vec::new(),
    };
    let value = game.value(0, &config.initial, 0)?;
    Ok(EbJudicialFreezeRolloverGameReport {
        value_by_tranche: value.holders,
        sponsor_wealth: value.sponsor,
        lender_wealth: value.lenders,
        policy: game.policy,
        explored_states: game.count,
        independent_deviation_residual: None,
    })
}
