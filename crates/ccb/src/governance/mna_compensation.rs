//! Asset-purchase convertible terms, exact compensation credit, and inherited title locks.
//! Date profiles and Floor/Ceiling cash conventions are scenario terms; extended
//! contexts separate compensation-only releases from partial market-sale tier
//! unlocks and preserve exact unpaid fractional claims.
use super::*;
use crate::calendar::ChinaExchangeCalendar;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MnaCbRegimeV13 {
    AssetPurchaseCsrc2023,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MnaCbLockClassV13 {
    Ordinary,
    ControllerOrControlAcquisition,
    RestructuringListing,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MnaCbAssetKindV13 {
    Bond,
    Share,
    TreasuryShare,
    Cash,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MnaCbRatchetKindV13 {
    PreRegistrationOnce,
    ContractualUpward,
    CorporateActionAdjustment,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MnaCbCompensationModeV13 {
    RepurchaseAndCancel,
    GratisEligibleShareTransfer,
    CashShortfall,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MnaCbCashRoundingV13 {
    Exact,
    Floor,
    Ceiling,
}
#[derive(Clone, Debug)]
pub struct MnaCbRolesV13 {
    pub acquirer: ActorIdV11,
    pub board: ActorIdV11,
    pub vendors: BTreeMap<String, ActorIdV11>,
    pub lenders: BTreeMap<String, ActorIdV11>,
    pub batch_decision_actor: ActorIdV11,
    pub eligible_gift_weights: BTreeMap<ActorIdV11, u64>,
    pub recused: BTreeSet<ActorIdV11>,
}
#[derive(Clone, Debug)]
pub struct MnaCbConsiderationV13 {
    pub lineage_id: String,
    pub target_asset_id: String,
    pub vendor_id: String,
    pub target_stake: ExactRatio,
    pub agreed_fen: ExactRatio,
    pub bond_units: u64,
    pub bond_issue_credit_fen: ExactRatio,
    pub principal_per_unit_fen: ExactRatio,
    pub shares: u64,
    pub share_issue_credit_fen: ExactRatio,
    pub cash_fen: Fen,
}
#[derive(Clone, Debug)]
pub struct MnaCbVendorTermsV13 {
    pub vendor_id: String,
    pub issue_end: InstitutionalInstant,
    pub asset_owned_from: Date,
    pub lock_class: MnaCbLockClassV13,
    pub maturity: Date,
    pub commitment_end: Date,
    pub cumulative_targets: Vec<ExactValueV11>,
    pub total_commitment: ExactRatio,
    pub weights: Vec<ExactRatio>,
    pub cap_fen: ExactRatio,
    pub profit_basis_id: String,
    pub priority: Vec<MnaCbAssetKindV13>,
}
#[derive(Clone, Debug)]
pub struct MnaCbAuditV13 {
    pub audit_id: String,
    pub vendor_id: String,
    pub period: usize,
    pub period_end: Date,
    pub effective_at: InstitutionalInstant,
    pub cumulative_actual: ExactValueV11,
    pub report_id: String,
    pub basis_id: String,
}
#[derive(Clone, Debug)]
pub struct MnaCbImpairmentV13 {
    pub test_id: String,
    pub vendor_id: String,
    pub at: InstitutionalInstant,
    pub agreed_fen: ExactRatio,
    pub appraised_fen: ExactRatio,
    pub adjustments_fen: ExactValueV11,
    pub resolved_fen: ExactRatio,
    pub report_id: String,
}
#[derive(Clone, Debug)]
pub struct MnaCbUnlockTierV13 {
    pub vendor_id: String,
    pub tier_id: String,
    pub original_fraction: ExactRatio,
    pub statutory_not_before: Date,
    pub required_audits: Vec<String>,
    pub required_batches: Vec<String>,
    pub conditions: BTreeSet<String>,
    pub registry_release_at: InstitutionalInstant,
}
#[derive(Clone, Debug)]
pub struct MnaCbRatchetV13 {
    pub ratchet_id: String,
    pub kind: MnaCbRatchetKindV13,
    pub decision_at: InstitutionalInstant,
    pub effective_at: InstitutionalInstant,
    pub price_fen: ExactRatio,
    pub authorized: bool,
    pub trigger_met: bool,
    pub authority_id: String,
}
#[derive(Clone, Debug)]
pub struct MnaCbPledgeTermsV13 {
    pub agreement_id: String,
    pub lender_id: String,
    pub lineages: BTreeSet<String>,
    pub prohibit_before_unlock: bool,
    pub compensation_priority_acknowledged: bool,
    pub perfection_at: InstitutionalInstant,
    pub release_at: InstitutionalInstant,
    pub substitute_cash_fen: Fen,
}
#[derive(Clone, Debug)]
pub struct MnaCbCompensationBatchV13 {
    pub batch_id: String,
    pub vendor_id: String,
    pub assessed_fen: ExactRatio,
    pub delivered_fen: ExactRatio,
    pub remaining_fen: ExactRatio,
    pub reserved: BTreeMap<String, u64>,
    pub buyback_paid_fen: Fen,
    pub completed: bool,
}
#[derive(Clone, Debug)]
pub struct MnaCbLotV13 {
    pub lot_id: String,
    /// None denotes pre-existing non-consideration shares.
    pub lineage_id: Option<String>,
    pub kind: MnaCbAssetKindV13,
    pub quantity: u64,
    pub registered_owner: ActorIdV11,
    pub beneficial_owner: ActorIdV11,
    pub basis_fen: ExactRatio,
    pub tiers: BTreeSet<String>,
    pub registered_at: InstitutionalInstant,
    pub pledge_id: Option<String>,
    pub judicially_blocked: bool,
}
#[derive(Clone, Debug)]
pub struct MnaCbStateV13 {
    pub last_at: Option<InstitutionalInstant>,
    pub lots: Vec<MnaCbLotV13>,
    pub cash: BTreeMap<ActorIdV11, Fen>,
    pub fractional_payables: BTreeMap<ActorIdV11, ExactRatio>,
    pub current_strike_fen: ExactRatio,
    pub used_ratchets: BTreeSet<String>,
    pub converted_bonds: u64,
    pub compensated_bonds: u64,
    pub new_shares: u64,
    pub cancelled_shares: u64,
    pub retired_basis_fen: BTreeMap<String, ExactRatio>,
    pub profit_assessed: BTreeMap<String, ExactRatio>,
    pub assessed: BTreeMap<String, ExactRatio>,
    pub batches: BTreeMap<String, MnaCbCompensationBatchV13>,
    pub completed_audits: BTreeSet<String>,
    pub completed_tests: BTreeSet<String>,
    pub released_tiers: BTreeSet<String>,
    pub pledge_releases: BTreeSet<String>,
    pub completed_transfers: BTreeSet<String>,
    pub ballots: BTreeMap<String, bool>,
}
#[derive(Clone, Debug)]
pub enum MnaCbActionV13 {
    Wait,
    ProposePrice {
        ratchet_id: String,
    },
    Convert {
        lot_id: String,
        units: u64,
        new_lot_id: String,
    },
    ConvertFromTreasury {
        lot_id: String,
        units: u64,
        new_lot_id: String,
        treasury_lot_id: String,
    },
    TenderLots {
        batch_id: String,
        lots: Vec<(String, u64)>,
    },
    TenderCash {
        batch_id: String,
        amount_fen: Fen,
    },
    Vote {
        batch_id: String,
        approve: bool,
    },
    ExecuteBatch {
        batch_id: String,
        mode: MnaCbCompensationModeV13,
    },
    Unlock {
        tier_id: String,
    },
    Pledge {
        lot_id: String,
        agreement_id: String,
    },
    FundSubstitute {
        agreement_id: String,
    },
    ReleasePledge {
        agreement_id: String,
    },
    SettleFraction,
    PayTransfer {
        transfer_id: String,
    },
}
#[derive(Clone, Debug)]
pub struct MnaCbStageV13 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, MnaCbActionV13)>,
}
#[derive(Clone, Debug)]
pub struct MnaCbNodeV13 {
    pub at: InstitutionalInstant,
    pub cash_open: bool,
    pub securities_open: bool,
    pub audit_ids: Vec<String>,
    pub impairment_ids: Vec<String>,
    pub conditions: BTreeSet<String>,
    pub transfer_ids: BTreeSet<String>,
    pub stages: Vec<MnaCbStageV13>,
    pub successors: Vec<ExactEdgeV11>,
    /// Excludes entity cash: shareholders receive that cash exactly once.
    pub entity_noncash_value_fen: ExactRatio,
}
#[derive(Clone, Debug)]
pub struct MnaCbConfigV13 {
    pub regime: MnaCbRegimeV13,
    pub venue: crate::contract::Venue,
    pub rule_date: Date,
    pub registration_at: InstitutionalInstant,
    pub calendar: ChinaExchangeCalendar,
    pub roles: MnaCbRolesV13,
    pub consideration: Vec<MnaCbConsiderationV13>,
    pub vendors: Vec<MnaCbVendorTermsV13>,
    pub audits: Vec<MnaCbAuditV13>,
    pub impairments: Vec<MnaCbImpairmentV13>,
    pub tiers: Vec<MnaCbUnlockTierV13>,
    pub ratchets: Vec<MnaCbRatchetV13>,
    pub pledges: Vec<MnaCbPledgeTermsV13>,
    pub opening_lots: Vec<MnaCbLotV13>,
    pub opening_cash: BTreeMap<ActorIdV11, Fen>,
    pub opening_strike_fen: ExactRatio,
    pub price_tick_fen: ExactRatio,
    pub buyback_total_fen: Fen,
    pub cash_rounding: MnaCbCashRoundingV13,
    pub transfers: BTreeMap<String, (ActorIdV11, ActorIdV11, Fen)>,
    pub max_histories: usize,
    pub max_actions_per_stage: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug)]
pub struct MnaCbTransitionV13 {
    pub state: MnaCbStateV13,
    pub cash_residual_fen: i128,
    pub bond_residual: i128,
    pub share_residual: i128,
    pub consideration_residual_fen: ExactValueV11,
    pub compensation_residual_fen: ExactValueV11,
}
fn q(n: u128) -> ExactRatio {
    ExactRatio::integer(n)
}
fn value(q: &ExactRatio) -> Result<ExactValueV11, CbPricingError> {
    ExactValueV11::new(
        i128::try_from(q.numerator).map_err(|_| v11_numeric())?,
        q.denominator,
    )
}
fn div(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    a.times(&ExactRatio::new(b.denominator, b.numerator)?)
}
fn max(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    Ok(if v11_ratio_cmp(a, b)?.is_lt() { b } else { a }.clone())
}
fn min(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    Ok(if v11_ratio_cmp(a, b)?.is_gt() { b } else { a }.clone())
}
fn sum<'a>(mut xs: impl Iterator<Item = &'a ExactRatio>) -> Result<ExactRatio, CbPricingError> {
    xs.try_fold(q(0), |a, b| a.plus(b))
}

fn largest_remainder_gift_allocations(
    units: u64,
    weights: &BTreeMap<ActorIdV11, u64>,
    recused: &BTreeSet<ActorIdV11>,
    vendors: &BTreeSet<ActorIdV11>,
) -> Result<BTreeMap<ActorIdV11, u64>, CbPricingError> {
    let eligible = weights
        .iter()
        .filter(|(actor, weight)| {
            **weight > 0 && !recused.contains(*actor) && !vendors.contains(*actor)
        })
        .collect::<Vec<_>>();
    let total_weight = v11_sum(eligible.iter().map(|(_, weight)| u128::from(**weight)))?;
    if total_weight == 0 {
        return Err(invalid("empty eligible gift snapshot"));
    }
    // Every quota has the same denominator. The product of two u64
    // quantities fits exactly, so order the unreduced remainders directly.
    let mut rows = eligible
        .into_iter()
        .map(|(actor, weight)| {
            let n = u128::from(units) * u128::from(*weight);
            (actor.clone(), n % total_weight, n / total_weight)
        })
        .collect::<Vec<_>>();
    let mut left = v11_sub(u128::from(units), v11_sum(rows.iter().map(|row| row.2))?)?;
    rows.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    for (_, remainder, floor) in &mut rows {
        if left > 0 && *remainder != 0 {
            *floor += 1;
            left -= 1;
        }
    }
    if left != 0 {
        return Err(invalid("gift largest-remainder allocation did not close"));
    }
    rows.into_iter()
        .map(|(actor, _, floor)| Ok((actor, u64::try_from(floor).map_err(|_| v11_numeric())?)))
        .collect()
}
fn vendor<'a>(c: &'a MnaCbConfigV13, id: &str) -> Result<&'a MnaCbVendorTermsV13, CbPricingError> {
    c.vendors
        .iter()
        .find(|v| v.vendor_id == id)
        .ok_or_else(|| invalid("unknown M&A vendor"))
}

fn strict_tier_lock(c: &MnaCbConfigV13) -> bool {
    c.rule_date >= Date::from_ymd(2024, 1, 1).expect("valid tier regime boundary")
}

fn vendor_consideration_quantity(
    c: &MnaCbConfigV13,
    s: &MnaCbStateV13,
    terms: &MnaCbVendorTermsV13,
    lot: &MnaCbLotV13,
    owner: &ActorIdV11,
    at: &InstitutionalInstant,
    context: Option<&MnaCbContextV16>,
) -> Result<u64, CbPricingError> {
    if lot.quantity == 0
        || lot.beneficial_owner != *owner
        || lot.registered_at > *at
        || lot.judicially_blocked
        || lot.pledge_id.is_some()
        || s.batches
            .values()
            .any(|b| b.reserved.contains_key(&lot.lot_id))
        || !c.consideration.iter().any(|x| {
            x.vendor_id == terms.vendor_id && Some(&x.lineage_id) == lot.lineage_id.as_ref()
        })
    {
        return Ok(0);
    }
    if let Some(context) = context
        && let Some(available) = context.transferable_quantity(lot, &s.released_tiers)?
    {
        return Ok(available);
    }
    Ok(
        if !strict_tier_lock(c)
            || (lot.tiers.is_subset(&s.released_tiers)
                && c.tiers
                    .iter()
                    .filter(|tier| {
                        tier.vendor_id == terms.vendor_id && lot.tiers.contains(&tier.tier_id)
                    })
                    .all(|tier| {
                        at.date >= tier.statutory_not_before && at >= &tier.registry_release_at
                    }))
        {
            lot.quantity
        } else {
            0
        },
    )
}
fn consideration(c: &MnaCbConfigV13, id: &str) -> Result<ExactRatio, CbPricingError> {
    sum(c
        .consideration
        .iter()
        .filter(|x| x.vendor_id == id)
        .map(|x| &x.agreed_fen))
}
fn pay(
    s: &mut MnaCbStateV13,
    from: &ActorIdV11,
    to: &ActorIdV11,
    amount: Fen,
) -> Result<(), CbPricingError> {
    if !s.cash.contains_key(to) {
        return Err(invalid("unknown cash recipient"));
    }
    let cash = s
        .cash
        .get_mut(from)
        .ok_or_else(|| invalid("unknown cash payer"))?;
    if *cash < amount {
        return Err(inst_action("unfunded M&A cash flow"));
    }
    *cash -= amount;
    let cash = s.cash.get_mut(to).expect("checked account");
    *cash = v11_add(*cash, amount)?;
    Ok(())
}
fn assess(
    c: &MnaCbConfigV13,
    s: &mut MnaCbStateV13,
    id: &str,
    v: &str,
    amount: ExactRatio,
    profit: bool,
) -> Result<(), CbPricingError> {
    let old = s.assessed.get(v).cloned().unwrap_or_else(|| q(0));
    let amount = min(&vendor(c, v)?.cap_fen, &max(&old, &amount)?)?;
    if profit {
        s.profit_assessed.insert(v.into(), amount.clone());
    }
    let increment = amount.minus(&old)?;
    s.assessed.insert(v.into(), amount);
    let batch_id = format!("{v}:{id}");
    if s.batches.contains_key(&batch_id) {
        return Err(invalid("duplicate assessment"));
    }
    s.batches.insert(
        batch_id.clone(),
        MnaCbCompensationBatchV13 {
            batch_id,
            vendor_id: v.into(),
            assessed_fen: increment.clone(),
            delivered_fen: q(0),
            remaining_fen: increment.clone(),
            reserved: BTreeMap::new(),
            buyback_paid_fen: 0,
            completed: increment.numerator == 0,
        },
    );
    Ok(())
}
fn audit(
    c: &MnaCbConfigV13,
    s: &mut MnaCbStateV13,
    a: &MnaCbAuditV13,
) -> Result<(), CbPricingError> {
    let v = vendor(c, &a.vendor_id)?;
    let target = v
        .cumulative_targets
        .get(a.period)
        .ok_or_else(|| invalid("unknown audit period"))?;
    if a.report_id.is_empty()
        || a.basis_id != v.profit_basis_id
        || a.period_end > a.effective_at.date
        || s.completed_audits.contains(&a.audit_id)
        || c.audits.iter().any(|x| {
            x.vendor_id == a.vendor_id
                && x.period < a.period
                && !s.completed_audits.contains(&x.audit_id)
        })
    {
        return Err(invalid("duplicate/out-of-order/unbound profit audit"));
    }
    let loss = target.checked_sub(&a.cumulative_actual)?;
    let shortfall = ExactRatio::new(loss.numerator.max(0) as u128, loss.denominator)?;
    let amount = div(
        &v.weights
            .get(a.period)
            .ok_or_else(|| invalid("missing assessment weight"))?
            .times(&consideration(c, &a.vendor_id)?)?
            .times(&shortfall)?,
        &v.total_commitment,
    )?;
    assess(c, s, &a.audit_id, &a.vendor_id, amount, true)?;
    s.completed_audits.insert(a.audit_id.clone());
    Ok(())
}
fn impairment(
    c: &MnaCbConfigV13,
    s: &mut MnaCbStateV13,
    i: &MnaCbImpairmentV13,
) -> Result<(), CbPricingError> {
    let raw = value(&i.agreed_fen)?
        .checked_sub(&value(&i.appraised_fen)?)?
        .checked_add(&i.adjustments_fen)?;
    if i.report_id.is_empty()
        || i.agreed_fen != consideration(c, &i.vendor_id)?
        || i.resolved_fen != ExactRatio::new(raw.numerator.max(0) as u128, raw.denominator)?
        || c.audits
            .iter()
            .any(|a| a.vendor_id == i.vendor_id && !s.completed_audits.contains(&a.audit_id))
        || s.completed_tests.contains(&i.test_id)
    {
        return Err(invalid("unbound terminal impairment"));
    }
    assess(
        c,
        s,
        &i.test_id,
        &i.vendor_id,
        i.resolved_fen.clone(),
        false,
    )?;
    s.completed_tests.insert(i.test_id.clone());
    Ok(())
}
fn opening(c: &MnaCbConfigV13) -> MnaCbStateV13 {
    MnaCbStateV13 {
        last_at: None,
        lots: c.opening_lots.clone(),
        cash: c.opening_cash.clone(),
        fractional_payables: BTreeMap::new(),
        current_strike_fen: c.opening_strike_fen.clone(),
        used_ratchets: BTreeSet::new(),
        converted_bonds: 0,
        compensated_bonds: 0,
        new_shares: 0,
        cancelled_shares: 0,
        retired_basis_fen: BTreeMap::new(),
        profit_assessed: BTreeMap::new(),
        assessed: BTreeMap::new(),
        batches: BTreeMap::new(),
        completed_audits: BTreeSet::new(),
        completed_tests: BTreeSet::new(),
        released_tiers: BTreeSet::new(),
        pledge_releases: BTreeSet::new(),
        completed_transfers: BTreeSet::new(),
        ballots: BTreeMap::new(),
    }
}
pub fn initialize_mna_cb_compensation_state_v13(
    c: &MnaCbConfigV13,
) -> Result<MnaCbStateV13, CbPricingError> {
    let s = opening(c);
    validate(c, &s)?;
    Ok(s)
}
fn validate_terms(c: &MnaCbConfigV13) -> Result<(), CbPricingError> {
    inst_unique(c.consideration.iter().map(|x| x.lineage_id.as_str()))?;
    inst_unique(c.vendors.iter().map(|x| x.vendor_id.as_str()))?;
    inst_unique(c.tiers.iter().map(|x| x.tier_id.as_str()))?;
    inst_unique(c.audits.iter().map(|x| x.audit_id.as_str()))?;
    inst_unique(c.impairments.iter().map(|x| x.test_id.as_str()))?;
    inst_unique(c.ratchets.iter().map(|x| x.ratchet_id.as_str()))?;
    inst_unique(c.pledges.iter().map(|x| x.agreement_id.as_str()))?;
    for v in &c.vendors {
        if v.total_commitment.checked()?.numerator == 0
            || v.weights.len() != v.cumulative_targets.len()
            || v.maturity < v.commitment_end.add_months(6, false)
            || !c.roles.vendors.contains_key(&v.vendor_id)
        {
            return Err(invalid("invalid M&A commitment/maturity"));
        }
        let months = if v.lock_class == MnaCbLockClassV13::ControllerOrControlAcquisition
            || v.asset_owned_from.add_months(12, false) > v.issue_end.date
        {
            36
        } else if v.lock_class == MnaCbLockClassV13::RestructuringListing {
            24
        } else {
            12
        };
        if v.asset_owned_from > v.issue_end.date
            || c.tiers
                .iter()
                .filter(|t| t.vendor_id == v.vendor_id)
                .any(|t| t.statutory_not_before < v.issue_end.date.add_months(months, false))
        {
            return Err(invalid("asset-purchase CB statutory lock too short"));
        }
        let tiers = sum(c
            .tiers
            .iter()
            .filter(|t| t.vendor_id == v.vendor_id)
            .map(|t| &t.original_fraction))?;
        if tiers != q(1) {
            return Err(invalid("unlock tiers must partition original entitlement"));
        }
        let periods = c
            .audits
            .iter()
            .filter(|a| a.vendor_id == v.vendor_id)
            .map(|a| a.period)
            .collect::<BTreeSet<_>>();
        if periods.len()
            != c.audits
                .iter()
                .filter(|a| a.vendor_id == v.vendor_id)
                .count()
        {
            return Err(invalid("audit revision needs explicit supersession"));
        }
    }
    for x in &c.consideration {
        vendor(c, &x.vendor_id)?;
        let basis = x
            .bond_issue_credit_fen
            .times(&q(x.bond_units.into()))?
            .plus(&x.share_issue_credit_fen.times(&q(x.shares.into()))?)?
            .plus(&q(x.cash_fen))?;
        if basis != x.agreed_fen.checked()?
            || (x.bond_units > 0 && x.principal_per_unit_fen.checked()?.numerator == 0)
            || x.target_stake.checked()?.numerator == 0
            || v11_ratio_cmp(&x.target_stake, &q(1))?.is_gt()
        {
            return Err(invalid("consideration contract does not reconcile"));
        }
        let lots = c
            .opening_lots
            .iter()
            .filter(|l| l.lineage_id.as_ref() == Some(&x.lineage_id))
            .collect::<Vec<_>>();
        if v11_sum(
            lots.iter()
                .filter(|l| l.kind == MnaCbAssetKindV13::Bond)
                .map(|l| u128::from(l.quantity)),
        )? != u128::from(x.bond_units)
            || v11_sum(
                lots.iter()
                    .filter(|l| l.kind != MnaCbAssetKindV13::Bond)
                    .map(|l| u128::from(l.quantity)),
            )? != u128::from(x.shares)
        {
            return Err(invalid("consideration title mismatch"));
        }
    }
    if c.opening_strike_fen.checked()?.numerator == 0 || c.price_tick_fen.checked()?.numerator == 0
    {
        return Err(invalid("positive M&A strike/tick required"));
    }
    for actor in [
        &c.roles.acquirer,
        &c.roles.board,
        &c.roles.batch_decision_actor,
    ]
    .into_iter()
    .chain(c.roles.vendors.values())
    .chain(c.roles.lenders.values())
    .chain(c.roles.eligible_gift_weights.keys())
    {
        if !c.opening_cash.contains_key(actor) {
            return Err(invalid("M&A role has no account"));
        }
    }
    if c.roles.board == c.roles.acquirer || c.roles.batch_decision_actor == c.roles.acquirer {
        return Err(invalid("entity cash is not a shareholder decision mandate"));
    }
    for (from, to, _) in c.transfers.values() {
        if !c.opening_cash.contains_key(from) || !c.opening_cash.contains_key(to) {
            return Err(invalid("unbound contractual transfer accounts"));
        }
    }
    let mut stakes = BTreeMap::<String, ExactRatio>::new();
    for x in &c.consideration {
        let total = stakes.entry(x.target_asset_id.clone()).or_insert(q(0));
        *total = total.plus(&x.target_stake)?;
        if v11_ratio_cmp(total, &q(1))?.is_gt() {
            return Err(invalid("target ownership exceeds acquired asset"));
        }
    }
    for v in &c.vendors {
        v.cap_fen.checked()?;
        for weight in &v.weights {
            weight.checked()?;
        }
    }
    Ok(())
}
fn validate(c: &MnaCbConfigV13, s: &MnaCbStateV13) -> Result<(), CbPricingError> {
    validate_terms(c)?;
    let due_audits = c
        .audits
        .iter()
        .filter(|a| s.last_at.as_ref().is_some_and(|at| &a.effective_at <= at))
        .map(|a| a.audit_id.clone())
        .collect::<BTreeSet<_>>();
    let due_tests = c
        .impairments
        .iter()
        .filter(|i| s.last_at.as_ref().is_some_and(|at| &i.at <= at))
        .map(|i| i.test_id.clone())
        .collect::<BTreeSet<_>>();
    if due_audits != s.completed_audits || due_tests != s.completed_tests {
        return Err(invalid(
            "missing/misdated mandatory M&A assessment checkpoint",
        ));
    }
    inst_unique(s.lots.iter().map(|l| l.lot_id.as_str()))?;
    if s.cash.keys().ne(c.opening_cash.keys())
        || v11_sum(s.cash.values().copied())? != v11_sum(c.opening_cash.values().copied())?
    {
        return Err(invalid("M&A cash conservation"));
    }
    for (owner, claim) in &s.fractional_payables {
        claim.checked()?;
        if !s.cash.contains_key(owner) {
            return Err(invalid("fractional M&A payable has no economic owner"));
        }
    }
    let mut expected = opening(c);
    let mut audits = c
        .audits
        .iter()
        .filter(|a| s.completed_audits.contains(&a.audit_id))
        .collect::<Vec<_>>();
    audits.sort_by_key(|a| &a.effective_at);
    for a in audits {
        audit(c, &mut expected, a)?;
    }
    for i in c
        .impairments
        .iter()
        .filter(|i| s.completed_tests.contains(&i.test_id))
    {
        impairment(c, &mut expected, i)?;
    }
    if expected.completed_audits != s.completed_audits
        || expected.completed_tests != s.completed_tests
        || expected.assessed != s.assessed
        || expected.profit_assessed != s.profit_assessed
        || expected.batches.keys().ne(s.batches.keys())
    {
        return Err(invalid("missing/mutated M&A assessment checkpoint"));
    }
    if c.opening_lots.iter().any(|old| {
        !s.lots.iter().any(|l| {
            l.lot_id == old.lot_id
                && l.lineage_id == old.lineage_id
                && l.kind == old.kind
                && l.beneficial_owner == old.beneficial_owner
                && l.registered_owner == old.registered_owner
                && l.registered_at == old.registered_at
                && l.quantity <= old.quantity
        })
    }) {
        return Err(invalid("missing/mutated original M&A title checkpoint"));
    }
    let mut strike = c.opening_strike_fen.clone();
    let mut ratchets = c
        .ratchets
        .iter()
        .filter(|r| s.used_ratchets.contains(&r.ratchet_id))
        .collect::<Vec<_>>();
    ratchets.sort_by_key(|r| (&r.effective_at, &r.ratchet_id));
    if ratchets.len() != s.used_ratchets.len()
        || ratchets
            .iter()
            .filter(|r| r.kind == MnaCbRatchetKindV13::PreRegistrationOnce)
            .count()
            > 1
    {
        return Err(invalid("unknown/repeated M&A price adjustment"));
    }
    for r in ratchets {
        if !r.authorized
            || !r.trigger_met
            || r.authority_id.is_empty()
            || s.last_at.as_ref().is_none_or(|last| last < &r.effective_at)
            || (r.kind == MnaCbRatchetKindV13::PreRegistrationOnce
                && r.effective_at >= c.registration_at)
            || (r.kind == MnaCbRatchetKindV13::ContractualUpward
                && !v11_ratio_cmp(&r.price_fen, &strike)?.is_gt())
        {
            return Err(invalid("unbound M&A price checkpoint"));
        }
        strike = r.price_fen.clone();
    }
    if s.current_strike_fen != strike {
        return Err(invalid("mutated M&A strike"));
    }
    for id in &s.released_tiers {
        let t = c
            .tiers
            .iter()
            .find(|t| &t.tier_id == id)
            .ok_or_else(|| invalid("unknown released tier"))?;
        if s.last_at
            .as_ref()
            .is_none_or(|at| at.date < t.statutory_not_before || at < &t.registry_release_at)
            || t.required_audits
                .iter()
                .any(|id| !s.completed_audits.contains(id))
            || t.required_batches
                .iter()
                .any(|id| !s.batches.get(id).is_some_and(|b| b.completed))
        {
            return Err(invalid("unearned M&A tier checkpoint"));
        }
    }
    let mut reserved_lots = BTreeSet::new();
    if v11_sum(s.batches.values().map(|b| b.buyback_paid_fen))? > c.buyback_total_fen {
        return Err(invalid("M&A repurchases exceed deal consideration"));
    }
    for (id, b) in &s.batches {
        if b.batch_id != *id
            || b.vendor_id != expected.batches[id].vendor_id
            || b.assessed_fen != expected.batches[id].assessed_fen
            || b.delivered_fen.plus(&b.remaining_fen)? != b.assessed_fen
            || b.completed != (b.remaining_fen.numerator == 0)
        {
            return Err(invalid("compensation claim does not close"));
        }
        if (b.completed && !b.reserved.is_empty())
            || b.reserved.keys().any(|id| !reserved_lots.insert(id))
            || v11_ratio_cmp(&reserved_credit(c, s, b)?, &b.remaining_fen)?.is_gt()
        {
            return Err(invalid("unbacked or excessive compensation reservation"));
        }
    }
    for x in &c.consideration {
        let basis = sum(s
            .lots
            .iter()
            .filter(|l| l.lineage_id.as_ref() == Some(&x.lineage_id))
            .map(|l| &l.basis_fen))?
        .plus(s.retired_basis_fen.get(&x.lineage_id).unwrap_or(&q(0)))?
        .plus(&q(x.cash_fen))?;
        if basis != x.agreed_fen {
            return Err(invalid("consideration basis lineage does not close"));
        }
    }
    for l in &s.lots {
        if l.kind == MnaCbAssetKindV13::Cash {
            return Err(invalid("cash cannot be a physical consideration lot"));
        }
        if !s.cash.contains_key(&l.beneficial_owner) || !s.cash.contains_key(&l.registered_owner) {
            return Err(invalid("unknown M&A title owner"));
        }
        if let Some(id) = &l.lineage_id {
            let x = c
                .consideration
                .iter()
                .find(|x| &x.lineage_id == id)
                .ok_or_else(|| invalid("unknown basis lineage"))?;
            let tiers = c
                .tiers
                .iter()
                .filter(|t| t.vendor_id == x.vendor_id)
                .map(|t| t.tier_id.clone())
                .collect::<BTreeSet<_>>();
            if l.tiers != tiers {
                return Err(invalid("conversion lost lock lineage"));
            }
        } else if l.basis_fen.numerator != 0 {
            return Err(invalid("basis without consideration lineage"));
        }
    }
    let bonds = v11_sum(
        s.lots
            .iter()
            .filter(|l| l.kind == MnaCbAssetKindV13::Bond)
            .map(|l| u128::from(l.quantity)),
    )?;
    let shares = v11_sum(
        s.lots
            .iter()
            .filter(|l| l.kind != MnaCbAssetKindV13::Bond)
            .map(|l| u128::from(l.quantity)),
    )?;
    if v11_add(
        v11_add(bonds, s.converted_bonds.into())?,
        s.compensated_bonds.into(),
    )? != v11_sum(
        c.opening_lots
            .iter()
            .filter(|l| l.kind == MnaCbAssetKindV13::Bond)
            .map(|l| u128::from(l.quantity)),
    )? || v11_add(shares, s.cancelled_shares.into())?
        != v11_add(
            v11_sum(
                c.opening_lots
                    .iter()
                    .filter(|l| l.kind != MnaCbAssetKindV13::Bond)
                    .map(|l| u128::from(l.quantity)),
            )?,
            s.new_shares.into(),
        )?
    {
        return Err(invalid("M&A securities conservation"));
    }
    Ok(())
}
fn enter(
    c: &MnaCbConfigV13,
    input: &MnaCbStateV13,
    n: &MnaCbNodeV13,
) -> Result<MnaCbStateV13, CbPricingError> {
    validate(c, input)?;
    if input.last_at.as_ref().is_some_and(|at| at >= &n.at)
        || ((n.cash_open || n.securities_open) && !c.calendar.is_business_day(n.at.date)?)
    {
        return Err(invalid("M&A clock/capability"));
    }
    let mut s = input.clone();
    for id in &n.audit_ids {
        let a = c
            .audits
            .iter()
            .find(|a| &a.audit_id == id)
            .ok_or_else(|| invalid("unknown audit"))?;
        if a.effective_at != n.at {
            return Err(invalid("misdated audit"));
        }
        audit(c, &mut s, a)?;
    }
    for id in &n.impairment_ids {
        let i = c
            .impairments
            .iter()
            .find(|i| &i.test_id == id)
            .ok_or_else(|| invalid("unknown impairment"))?;
        if i.at != n.at {
            return Err(invalid("misdated impairment"));
        }
        impairment(c, &mut s, i)?;
    }
    Ok(s)
}
fn lot_index(s: &MnaCbStateV13, id: &str) -> Result<usize, CbPricingError> {
    s.lots
        .iter()
        .position(|l| l.lot_id == id)
        .ok_or_else(|| invalid("unknown M&A lot"))
}
fn reserved_credit(
    c: &MnaCbConfigV13,
    s: &MnaCbStateV13,
    batch: &MnaCbCompensationBatchV13,
) -> Result<ExactRatio, CbPricingError> {
    batch.reserved.iter().try_fold(q(0), |total, (id, &units)| {
        let lot = &s.lots[lot_index(s, id)?];
        if units == 0
            || units > lot.quantity
            || c.roles.vendors.get(&batch.vendor_id) != Some(&lot.beneficial_owner)
            || !c.consideration.iter().any(|x| {
                x.vendor_id == batch.vendor_id && Some(&x.lineage_id) == lot.lineage_id.as_ref()
            })
        {
            return Err(invalid("missing compensation reservation"));
        }
        total.plus(
            &lot.basis_fen
                .times(&ExactRatio::new(units.into(), lot.quantity.into())?)?,
        )
    })
}

fn take_lot(s: &mut MnaCbStateV13, id: &str, units: u64) -> Result<MnaCbLotV13, CbPricingError> {
    let i = lot_index(s, id)?;
    let mut part = s.lots[i].clone();
    if units == 0 || units > part.quantity {
        return Err(inst_action("insufficient whole securities"));
    }
    part.basis_fen = part
        .basis_fen
        .times(&ExactRatio::new(units.into(), part.quantity.into())?)?;
    part.quantity = units;
    s.lots[i].basis_fen = s.lots[i].basis_fen.minus(&part.basis_fen)?;
    s.lots[i].quantity -= units;
    Ok(part)
}
fn retire_basis(s: &mut MnaCbStateV13, l: &MnaCbLotV13) -> Result<(), CbPricingError> {
    if let Some(id) = &l.lineage_id {
        let old = s.retired_basis_fen.entry(id.clone()).or_insert(q(0));
        *old = old.plus(&l.basis_fen)?;
    }
    Ok(())
}
fn delivered(s: &mut MnaCbStateV13, id: &str, credit: &ExactRatio) -> Result<(), CbPricingError> {
    let b = s
        .batches
        .get_mut(id)
        .ok_or_else(|| invalid("unknown compensation batch"))?;
    b.remaining_fen = b.remaining_fen.minus(credit)?;
    b.delivered_fen = b.delivered_fen.plus(credit)?;
    b.completed = b.remaining_fen.numerator == 0;
    Ok(())
}
fn act(
    c: &MnaCbConfigV13,
    s: &mut MnaCbStateV13,
    n: &MnaCbNodeV13,
    a: &ActorIdV11,
    x: &MnaCbActionV13,
) -> Result<(), CbPricingError> {
    act_with_context(c, s, n, a, x, None)
}
fn act_with_context(
    c: &MnaCbConfigV13,
    s: &mut MnaCbStateV13,
    n: &MnaCbNodeV13,
    a: &ActorIdV11,
    action: &MnaCbActionV13,
    mut context: Option<&mut MnaCbContextV16>,
) -> Result<(), CbPricingError> {
    if !s.cash.contains_key(a) {
        return Err(invalid("unknown M&A actor"));
    }
    match action {
        MnaCbActionV13::Wait => {}
        MnaCbActionV13::ProposePrice { ratchet_id } => {
            let r = c
                .ratchets
                .iter()
                .find(|r| &r.ratchet_id == ratchet_id)
                .ok_or_else(|| invalid("unknown ratchet"))?;
            if a != &c.roles.board
                || !r.authorized
                || !r.trigger_met
                || r.authority_id.is_empty()
                || r.decision_at > r.effective_at
                || r.effective_at != n.at
                || r.price_fen.checked()?.numerator == 0
                || div(&r.price_fen, &c.price_tick_fen)?.denominator != 1
                || s.used_ratchets.contains(ratchet_id)
            {
                return Err(inst_action("unavailable authorized price adjustment"));
            }
            match r.kind {
                MnaCbRatchetKindV13::PreRegistrationOnce => {
                    if n.at >= c.registration_at
                        || s.used_ratchets.iter().any(|id| {
                            c.ratchets.iter().any(|x| {
                                &x.ratchet_id == id
                                    && x.kind == MnaCbRatchetKindV13::PreRegistrationOnce
                            })
                        })
                    {
                        return Err(inst_action("pre-registration adjustment exhausted"));
                    }
                }
                MnaCbRatchetKindV13::ContractualUpward => {
                    if !v11_ratio_cmp(&r.price_fen, &s.current_strike_fen)?.is_gt() {
                        return Err(inst_action("post-issuance downward revision prohibited"));
                    }
                }
                MnaCbRatchetKindV13::CorporateActionAdjustment => {}
            }
            s.current_strike_fen = r.price_fen.clone();
            s.used_ratchets.insert(ratchet_id.clone());
        }
        MnaCbActionV13::Convert {
            lot_id,
            units,
            new_lot_id,
        } => {
            let l = &s.lots[lot_index(s, lot_id)?];
            let lineage = l
                .lineage_id
                .as_ref()
                .ok_or_else(|| invalid("conversion lacks consideration lineage"))?;
            let terms = vendor(
                c,
                &c.consideration
                    .iter()
                    .find(|x| &x.lineage_id == lineage)
                    .ok_or_else(|| invalid("conversion lacks original basis"))?
                    .vendor_id,
            )?;
            if !n.securities_open
                || n.at < c.registration_at
                || n.at < l.registered_at
                || n.at.date < terms.issue_end.date.add_months(6, false)
                || n.at.date > terms.maturity
                || l.beneficial_owner != *a
                || l.kind != MnaCbAssetKindV13::Bond
                || l.judicially_blocked
                || l.pledge_id.is_some()
                || s.lots.iter().any(|l| &l.lot_id == new_lot_id)
                || s.batches.values().any(|b| b.reserved.contains_key(lot_id))
            {
                return Err(inst_action("unavailable M&A conversion"));
            }
            let x = c
                .consideration
                .iter()
                .find(|x| Some(&x.lineage_id) == l.lineage_id.as_ref())
                .ok_or_else(|| invalid("conversion lacks original basis"))?;
            if *units > 0 && x.principal_per_unit_fen.checked()?.numerator == 0 {
                return Err(inst_action(
                    "positive bond units require positive principal",
                ));
            }
            let principal = x.principal_per_unit_fen.times(&q((*units).into()))?;
            let shares = u64::try_from(div(&principal, &s.current_strike_fen)?.floor()?)
                .map_err(|_| v11_numeric())?;
            let remainder = principal.minus(&s.current_strike_fen.times(&q(shares.into()))?)?;
            let mut part = take_lot(s, lot_id, *units)?;
            let cash_basis = part.basis_fen.times(&div(&remainder, &principal)?)?;
            part.basis_fen = part.basis_fen.minus(&cash_basis)?;
            let old = s
                .retired_basis_fen
                .entry(x.lineage_id.clone())
                .or_insert(q(0));
            *old = old.plus(&cash_basis)?;
            if remainder.numerator > 0 {
                let old = s.fractional_payables.entry(a.clone()).or_insert(q(0));
                *old = old.plus(&remainder)?;
            }
            part.lot_id = new_lot_id.clone();
            part.kind = MnaCbAssetKindV13::Share;
            part.quantity = shares;
            part.registered_at = n.at.clone();
            s.lots.push(part);
            s.converted_bonds = s
                .converted_bonds
                .checked_add(*units)
                .ok_or_else(v11_numeric)?;
            s.new_shares = s.new_shares.checked_add(shares).ok_or_else(v11_numeric)?;
        }
        MnaCbActionV13::ConvertFromTreasury {
            lot_id,
            units,
            new_lot_id,
            treasury_lot_id,
        } => {
            let treasury = &s.lots[lot_index(s, treasury_lot_id)?];
            if treasury.kind != MnaCbAssetKindV13::TreasuryShare
                || treasury.beneficial_owner != c.roles.acquirer
                || treasury.registered_at > n.at
                || treasury.basis_fen.numerator != 0
                || treasury.pledge_id.is_some()
                || treasury.judicially_blocked
            {
                return Err(inst_action("unavailable treasury conversion stock"));
            }
            act(
                c,
                s,
                n,
                a,
                &MnaCbActionV13::Convert {
                    lot_id: lot_id.clone(),
                    units: *units,
                    new_lot_id: new_lot_id.clone(),
                },
            )?;
            let shares = s.lots[lot_index(s, new_lot_id)?].quantity;
            if shares > 0 {
                take_lot(s, treasury_lot_id, shares)?;
            }
            s.new_shares = s.new_shares.checked_sub(shares).ok_or_else(v11_numeric)?;
        }
        MnaCbActionV13::TenderLots { batch_id, lots } => {
            let b = s
                .batches
                .get(batch_id)
                .ok_or_else(|| invalid("unknown batch"))?
                .clone();
            if c.roles.vendors.get(&b.vendor_id) != Some(a)
                || b.completed
                || lots.is_empty()
                || !b.reserved.is_empty()
            {
                return Err(inst_action("unavailable compensation tender"));
            }
            inst_unique(lots.iter().map(|l| l.0.as_str()))?;
            let terms = vendor(c, &b.vendor_id)?;
            let mut credit = q(0);
            for (id, units) in lots {
                let l = &s.lots[lot_index(s, id)?];
                if *units == 0
                    || *units > l.quantity
                    || l.registered_at > n.at
                    || l.beneficial_owner != *a
                    || l.judicially_blocked
                    || l.pledge_id.is_some()
                    || !compensation_title_available(
                        c,
                        s,
                        l,
                        batch_id,
                        *units,
                        &n.at,
                        context.as_deref(),
                    )?
                    || s.batches.values().any(|b| b.reserved.contains_key(id))
                {
                    return Err(inst_action("compensation title unavailable"));
                }
                let x = c
                    .consideration
                    .iter()
                    .find(|x| Some(&x.lineage_id) == l.lineage_id.as_ref())
                    .ok_or_else(|| invalid("unbound compensation basis"))?;
                if x.vendor_id != b.vendor_id {
                    return Err(inst_action("wrong vendor lineage"));
                }
                let rank = terms
                    .priority
                    .iter()
                    .position(|k| k == &l.kind)
                    .ok_or_else(|| invalid("asset omitted from compensation waterfall"))?;
                for other in &s.lots {
                    let available = vendor_consideration_quantity(
                        c,
                        s,
                        terms,
                        other,
                        a,
                        &n.at,
                        context.as_deref(),
                    )?;
                    if available > 0
                        && terms.priority[..rank].contains(&other.kind)
                        && !lots
                            .iter()
                            .any(|(id, q)| id == &other.lot_id && *q >= available)
                    {
                        return Err(inst_action("contractual compensation priority"));
                    }
                }
                credit = credit.plus(
                    &l.basis_fen
                        .times(&ExactRatio::new((*units).into(), l.quantity.into())?)?,
                )?;
            }
            if v11_ratio_cmp(&credit, &b.remaining_fen)?.is_gt() {
                return Err(inst_action("over-tendered compensation"));
            }
            s.batches.get_mut(batch_id).expect("batch").reserved = lots.iter().cloned().collect();
        }
        MnaCbActionV13::TenderCash {
            batch_id,
            amount_fen,
        } => {
            let b = s
                .batches
                .get(batch_id)
                .ok_or_else(|| invalid("unknown batch"))?;
            if !n.cash_open
                || c.roles.vendors.get(&b.vendor_id) != Some(a)
                || v11_ratio_cmp(
                    &q(*amount_fen),
                    &b.remaining_fen.minus(&reserved_credit(c, s, b)?)?,
                )?
                .is_gt()
            {
                return Err(inst_action("unavailable compensation cash"));
            }
            let terms = vendor(c, &b.vendor_id)?;
            let rank = terms
                .priority
                .iter()
                .position(|k| *k == MnaCbAssetKindV13::Cash)
                .unwrap_or(terms.priority.len());
            for l in &s.lots {
                if vendor_consideration_quantity(c, s, terms, l, a, &n.at, context.as_deref())? > 0
                    && terms.priority[..rank].contains(&l.kind)
                    && !v11_ratio_cmp(&div(&l.basis_fen, &q(l.quantity.into()))?, &b.remaining_fen)?
                        .is_gt()
                {
                    return Err(inst_action(
                        "cash bypasses contractual security compensation priority",
                    ));
                }
            }
            pay(s, a, &c.roles.acquirer, *amount_fen)?;
            delivered(s, batch_id, &q(*amount_fen))?;
        }
        MnaCbActionV13::Vote { batch_id, approve } => {
            if a != &c.roles.batch_decision_actor
                || c.roles.recused.contains(a)
                || !s.batches.contains_key(batch_id)
                || s.ballots.insert(batch_id.clone(), *approve).is_some()
            {
                return Err(inst_action("ineligible/repeated resolved pivotal vote"));
            }
        }
        MnaCbActionV13::ExecuteBatch { batch_id, mode } => {
            let b = s
                .batches
                .get(batch_id)
                .ok_or_else(|| invalid("unknown batch"))?
                .clone();
            if *mode == MnaCbCompensationModeV13::CashShortfall {
                if a != &c.roles.batch_decision_actor || b.completed || !b.reserved.is_empty() {
                    return Err(inst_action("unavailable cash-shortfall execution"));
                }
                if b.remaining_fen.denominator != 1 {
                    return Err(v11_tail("fractional compensation credit remains payable"));
                }
                return act_with_context(
                    c,
                    s,
                    n,
                    &c.roles.vendors[&b.vendor_id],
                    &MnaCbActionV13::TenderCash {
                        batch_id: batch_id.clone(),
                        amount_fen: b.remaining_fen.numerator,
                    },
                    context,
                );
            }
            if !n.securities_open
                || !n.cash_open
                || a != &c.roles.batch_decision_actor
                || b.reserved.is_empty()
                || b.completed
            {
                return Err(inst_action("unavailable batch execution"));
            }
            if (*mode == MnaCbCompensationModeV13::RepurchaseAndCancel
                && s.ballots.get(batch_id) != Some(&true))
                || (*mode == MnaCbCompensationModeV13::GratisEligibleShareTransfer
                    && s.ballots.get(batch_id) != Some(&false))
            {
                return Err(inst_action("unapproved compensation mode"));
            }
            if b.buyback_paid_fen == 0 && *mode == MnaCbCompensationModeV13::RepurchaseAndCancel {
                let paid_total = s.batches.values().try_fold(0u128, |total, batch| {
                    total
                        .checked_add(batch.buyback_paid_fen)
                        .ok_or_else(v11_numeric)
                })?;
                let remaining = c
                    .buyback_total_fen
                    .checked_sub(paid_total)
                    .ok_or_else(v11_numeric)?;
                pay(
                    s,
                    &c.roles.acquirer,
                    &c.roles.vendors[&b.vendor_id],
                    remaining,
                )?;
                s.batches.get_mut(batch_id).expect("batch").buyback_paid_fen = remaining;
            }
            let mut gift_remaining =
                if *mode == MnaCbCompensationModeV13::GratisEligibleShareTransfer {
                    let total_units = b.reserved.values().try_fold(0u64, |total, units| {
                        total.checked_add(*units).ok_or_else(v11_numeric)
                    })?;
                    largest_remainder_gift_allocations(
                        total_units,
                        &c.roles.eligible_gift_weights,
                        &c.roles.recused,
                        &c.roles.vendors.values().cloned().collect(),
                    )?
                } else {
                    BTreeMap::new()
                };
            for (id, units) in &b.reserved {
                let current = &s.lots[lot_index(s, id)?];
                if current.pledge_id.is_some()
                    || current.judicially_blocked
                    || current.registered_at > n.at
                    || !compensation_title_available(
                        c,
                        s,
                        current,
                        batch_id,
                        *units,
                        &n.at,
                        context.as_deref(),
                    )?
                {
                    return Err(inst_action("reserved compensation title requires release"));
                }
                let mut tier_quantities = if let Some(x) = context.as_deref_mut() {
                    let authorized =
                        x.consume_authority(current, &s.released_tiers, batch_id, *units, &n.at)?;
                    x.take_tier_quantities(current, &s.released_tiers, *units, authorized)?
                } else {
                    None
                };
                let l = take_lot(s, id, *units)?;
                retire_basis(s, &l)?;
                delivered(s, batch_id, &l.basis_fen)?;
                if *mode == MnaCbCompensationModeV13::GratisEligibleShareTransfer {
                    if l.kind == MnaCbAssetKindV13::Bond {
                        return Err(inst_action("gratis CB recipients not resolved"));
                    }
                    let owners = gift_remaining.keys().cloned().collect::<Vec<_>>();
                    let mut left = *units;
                    for owner in owners {
                        if left == 0 {
                            break;
                        }
                        let available = gift_remaining.get(&owner).copied().unwrap_or(0);
                        let qty = available.min(left);
                        if qty == 0 {
                            continue;
                        }
                        let mut gift = l.clone();
                        gift.lot_id = format!("gift:{batch_id}:{id}:{}", owner.0);
                        gift.quantity = qty;
                        gift.basis_fen = q(0);
                        gift.registered_at = n.at.clone();
                        gift.registered_owner = owner.clone();
                        gift.beneficial_owner = owner.clone();
                        if let (Some(x), Some(quantities)) =
                            (context.as_deref_mut(), tier_quantities.as_mut())
                        {
                            x.assign_tier_quantities(&gift.lot_id, qty, quantities);
                        }
                        s.lots.push(gift);
                        gift_remaining.insert(owner, available - qty);
                        left -= qty;
                    }
                    if left != 0 {
                        return Err(inst_action("gift allocation did not close"));
                    }
                } else if l.kind == MnaCbAssetKindV13::Bond {
                    s.compensated_bonds = s
                        .compensated_bonds
                        .checked_add(*units)
                        .ok_or_else(v11_numeric)?;
                } else {
                    s.cancelled_shares = s
                        .cancelled_shares
                        .checked_add(*units)
                        .ok_or_else(v11_numeric)?;
                }
            }
            s.batches.get_mut(batch_id).expect("batch").reserved.clear();
        }
        MnaCbActionV13::Unlock { tier_id } => {
            let t = c
                .tiers
                .iter()
                .find(|t| &t.tier_id == tier_id)
                .ok_or_else(|| invalid("unknown unlock tier"))?;
            if c.roles.vendors.get(&t.vendor_id) != Some(a)
                || n.at.date < t.statutory_not_before
                || n.at < t.registry_release_at
                || !n.securities_open
                || t.required_audits
                    .iter()
                    .any(|id| !s.completed_audits.contains(id))
                || t.required_batches
                    .iter()
                    .any(|id| !s.batches.get(id).is_some_and(|b| b.completed))
                || !t.conditions.is_subset(&n.conditions)
            {
                return Err(inst_action(
                    "tier requires date, audit, performance and registry release",
                ));
            }
            s.released_tiers.insert(tier_id.clone());
        }
        MnaCbActionV13::Pledge {
            lot_id,
            agreement_id,
        } => {
            let p = c
                .pledges
                .iter()
                .find(|p| &p.agreement_id == agreement_id)
                .ok_or_else(|| invalid("unknown pledge"))?;
            let i = lot_index(s, lot_id)?;
            let l = &s.lots[i];
            if l.beneficial_owner != *a
                || l.pledge_id.is_some()
                || l.judicially_blocked
                || l.registered_at > n.at
                || !n.securities_open
                || n.at < p.perfection_at
                || s.batches.values().any(|b| b.reserved.contains_key(lot_id))
                || s.pledge_releases.contains(agreement_id)
                || !p.compensation_priority_acknowledged
                || l.lineage_id
                    .as_ref()
                    .is_none_or(|id| !p.lineages.contains(id))
                || (p.prohibit_before_unlock && !l.tiers.is_subset(&s.released_tiers))
            {
                return Err(inst_action("unavailable compensation-bound pledge"));
            }
            s.lots[i].pledge_id = Some(agreement_id.clone());
        }
        MnaCbActionV13::FundSubstitute { agreement_id } => {
            let p = c
                .pledges
                .iter()
                .find(|p| &p.agreement_id == agreement_id)
                .ok_or_else(|| invalid("unknown pledge"))?;
            if !n.cash_open
                || s.pledge_releases.contains(agreement_id)
                || !s
                    .lots
                    .iter()
                    .any(|l| l.pledge_id.as_ref() == Some(agreement_id) && l.beneficial_owner == *a)
            {
                return Err(inst_action("unavailable pledge substitution"));
            }
            let lender = c
                .roles
                .lenders
                .get(&p.lender_id)
                .ok_or_else(|| invalid("unknown lender"))?;
            pay(s, a, lender, p.substitute_cash_fen)?;
            s.pledge_releases.insert(agreement_id.clone());
        }
        MnaCbActionV13::ReleasePledge { agreement_id } => {
            let p = c
                .pledges
                .iter()
                .find(|p| &p.agreement_id == agreement_id)
                .ok_or_else(|| invalid("unknown pledge"))?;
            if c.roles.lenders.get(&p.lender_id) != Some(a)
                || !n.securities_open
                || (n.at < p.release_at && !s.pledge_releases.contains(agreement_id))
            {
                return Err(inst_action("unavailable pledge release"));
            }
            for l in &mut s.lots {
                if l.pledge_id.as_ref() == Some(agreement_id) {
                    l.pledge_id = None;
                }
            }
            s.pledge_releases.insert(agreement_id.clone());
        }
        MnaCbActionV13::SettleFraction => {
            if !n.cash_open {
                return Err(inst_action("closed fractional settlement"));
            }
            let due = s.fractional_payables.get(a).cloned().unwrap_or(q(0));
            let cash = match c.cash_rounding {
                MnaCbCashRoundingV13::Exact => {
                    if due.denominator != 1 {
                        return Err(v11_tail("sub-fen cash requires resolved rounding"));
                    }
                    due.numerator
                }
                MnaCbCashRoundingV13::Floor => due.floor()?,
                MnaCbCashRoundingV13::Ceiling => v11_ceil(&due)?,
            };
            pay(s, &c.roles.acquirer, a, cash)?;
            s.fractional_payables.remove(a);
        }
        MnaCbActionV13::PayTransfer { transfer_id } => {
            let (from, to, amount) = c
                .transfers
                .get(transfer_id)
                .ok_or_else(|| invalid("unknown funded fee"))?;
            if (from != a && !(to == a && c.roles.lenders.values().any(|l| l == a)))
                || !n.cash_open
                || !n.transfer_ids.contains(transfer_id)
                || !s.completed_transfers.insert(transfer_id.clone())
            {
                return Err(inst_action("unavailable fee transfer"));
            }
            pay(s, from, to, *amount)?;
        }
    }
    Ok(())
}
fn finish(
    c: &MnaCbConfigV13,
    s: &MnaCbStateV13,
    n: &MnaCbNodeV13,
) -> Result<MnaCbStateV13, CbPricingError> {
    let mut s = s.clone();
    s.last_at = Some(n.at.clone());
    validate(c, &s)?;
    Ok(s)
}
pub fn advance_mna_cb_compensation_state_v13(
    c: &MnaCbConfigV13,
    input: &MnaCbStateV13,
    n: &MnaCbNodeV13,
    choices: &[(ActorIdV11, MnaCbActionV13)],
) -> Result<MnaCbTransitionV13, CbPricingError> {
    let mut s = enter(c, input, n)?;
    for (a, x) in choices {
        act(c, &mut s, n, a, x)?;
    }
    let state = finish(c, &s, n)?;
    Ok(MnaCbTransitionV13 {
        state,
        cash_residual_fen: 0,
        bond_residual: 0,
        share_residual: 0,
        consideration_residual_fen: ExactValueV11::from_fen(0)?,
        compensation_residual_fen: ExactValueV11::from_fen(0)?,
    })
}
struct MnaCbGameV13<'a> {
    c: &'a MnaCbConfigV13,
    initial: &'a MnaCbStateV13,
    nodes: &'a [MnaCbNodeV13],
}
impl V11Game for MnaCbGameV13<'_> {
    crate::governance::impl_v11_game_header!(MnaCbStateV13);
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
            .filter(|a| *a != &self.c.roles.acquirer)
            .cloned()
            .collect()
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        if self.nodes[n]
            .stages
            .iter()
            .any(|s| !self.actors().contains(&s.actor))
        {
            return Err(invalid("unknown/nominal M&A decision actor"));
        }
        Ok(())
    }
    fn terminal(&self, s: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        if s.completed_audits.len() != self.c.audits.len()
            || s.completed_tests.len() != self.c.impairments.len()
            || s.batches.values().any(|b| !b.completed)
            || s.fractional_payables.values().any(|q| q.numerator > 0)
            || s.lots.iter().any(|l| {
                l.quantity > 0
                    && (l.kind == MnaCbAssetKindV13::Bond
                        || l.pledge_id.is_some()
                        || l.judicially_blocked)
            })
        {
            return Err(v11_tail("unsettled M&A compensation/title/cash"));
        }
        let mut values = self
            .actors()
            .into_iter()
            .map(|a| Ok((a.clone(), ExactValueV11::from_fen(s.cash[&a])?)))
            .collect::<Result<V11Values, CbPricingError>>()?;
        let total = v11_sum(
            s.lots
                .iter()
                .filter(|l| l.kind == MnaCbAssetKindV13::Share)
                .map(|l| u128::from(l.quantity)),
        )?;
        let equity = self.nodes[n]
            .entity_noncash_value_fen
            .plus(&q(s.cash[&self.c.roles.acquirer]))?;
        if total == 0 && equity.numerator > 0 {
            return Err(invalid("entity equity has no shares"));
        }
        for l in s
            .lots
            .iter()
            .filter(|l| l.quantity > 0 && l.kind == MnaCbAssetKindV13::Share)
        {
            let mark = value(&equity)?.scale(&ExactRatio::new(l.quantity.into(), total)?)?;
            let v = values
                .get_mut(&l.beneficial_owner)
                .ok_or_else(|| invalid("treasury/unknown terminal beneficial owner"))?;
            *v = v.checked_add(&mark)?;
        }
        Ok(values)
    }
}
pub fn solve_mna_cb_compensation_game_v13(
    c: &MnaCbConfigV13,
    initial: &MnaCbStateV13,
    nodes: &[MnaCbNodeV13],
) -> Result<ExactGameResultV11, CbPricingError> {
    validate(c, initial)?;
    v11_solve(
        &MnaCbGameV13 { c, initial, nodes },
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
pub fn verify_mna_cb_compensation_deviation_v13(
    c: &MnaCbConfigV13,
    initial: &MnaCbStateV13,
    nodes: &[MnaCbNodeV13],
    profile: &ExactProfileV11,
    limits: &ExactVerifyConfigV11,
) -> Result<ExactCertificateV11, CbPricingError> {
    validate(c, initial)?;
    v11_verify(
        &MnaCbGameV13 { c, initial, nodes },
        limits,
        c.max_actions_per_stage,
        profile,
    )
}

/// A resolved release for compensation, not a release for ordinary market sale.
#[derive(Clone, Debug)]
pub struct MnaCbCompensationAuthorityV16 {
    pub batch_id: String,
    pub lot_id: String,
    pub maximum_units: u64,
    pub from: InstitutionalInstant,
    pub through: InstitutionalInstant,
    pub authority_source: String,
}
#[derive(Clone, Debug)]
pub struct MnaCbConversionBasisV16 {
    pub owner: ActorIdV11,
    pub lineage_id: String,
    pub bond_units: u64,
    pub principal_fen: ExactRatio,
    pub frozen_strike_fen: ExactRatio,
    pub delivered_shares: u64,
    pub residual_fen: ExactRatio,
}
/// Additive transfer actions preserving [`MnaCbActionV13`] compatibility.
#[derive(Clone, Debug)]
pub enum MnaCbActionV16 {
    Legacy(MnaCbActionV13),
    /// A resolved market transfer with simultaneous, fully funded consideration.
    TransferShares {
        lot_id: String,
        units: u64,
        new_lot_id: String,
        recipient: ActorIdV11,
        consideration_fen: Fen,
    },
}
/// Economic provenance for strict transitions. Existing converted checkpoints
/// cannot manufacture this context from an unsupported aggregate payable.
#[derive(Clone, Debug)]
pub struct MnaCbContextV16 {
    authorities: Vec<MnaCbCompensationAuthorityV16>,
    buyback_by_vendor: BTreeMap<String, Fen>,
    conversions: Vec<MnaCbConversionBasisV16>,
    fractional_due: BTreeMap<ActorIdV11, ExactRatio>,
    paid_fractional: BTreeMap<ActorIdV11, Fen>,
    lot_tier_quantities: BTreeMap<(String, String), u64>,
}
fn invalid_tier_quantity(message: &str) -> CbPricingError {
    CbPricingError::InvalidInput(format!("M&A tier quantity: {message}"))
}
impl MnaCbContextV16 {
    pub fn conversions(&self) -> &[MnaCbConversionBasisV16] {
        &self.conversions
    }
    /// References and per-lot totals are validated against the state on advance.
    pub fn with_lot_tier_quantities(
        mut self,
        allocations: Vec<(String, String, u64)>,
    ) -> Result<Self, CbPricingError> {
        for (lot, tier, quantity) in allocations {
            if self
                .lot_tier_quantities
                .insert((lot, tier), quantity)
                .is_some()
            {
                return Err(invalid_tier_quantity("duplicate lot/tier allocation"));
            }
        }
        Ok(self)
    }
    pub fn lot_tier_quantities(&self) -> &BTreeMap<(String, String), u64> {
        &self.lot_tier_quantities
    }
    fn validate_lot_tier_quantities(
        &self,
        c: &MnaCbConfigV13,
        state: &MnaCbStateV13,
    ) -> Result<(), CbPricingError> {
        let mut totals = BTreeMap::<&str, u64>::new();
        for ((lot_id, tier_id), quantity) in &self.lot_tier_quantities {
            let lot = state
                .lots
                .iter()
                .find(|lot| &lot.lot_id == lot_id)
                .ok_or_else(|| invalid_tier_quantity("unknown lot"))?;
            let tier = c
                .tiers
                .iter()
                .find(|tier| &tier.tier_id == tier_id)
                .ok_or_else(|| invalid_tier_quantity("unknown tier"))?;
            if lot.kind != MnaCbAssetKindV13::Share
                || !lot.tiers.contains(tier_id)
                || lot.lineage_id.as_ref().is_some_and(|lineage| {
                    c.consideration
                        .iter()
                        .find(|basis| &basis.lineage_id == lineage)
                        .is_none_or(|basis| basis.vendor_id != tier.vendor_id)
                })
            {
                return Err(invalid_tier_quantity(
                    "allocation lacks restricted vendor title",
                ));
            }
            let total = totals.entry(lot_id).or_default();
            *total = total
                .checked_add(*quantity)
                .filter(|total| *total <= lot.quantity)
                .ok_or_else(|| invalid_tier_quantity("allocations exceed lot quantity"))?;
        }
        Ok(())
    }
    fn transferable_quantity(
        &self,
        lot: &MnaCbLotV13,
        released: &BTreeSet<String>,
    ) -> Result<Option<u64>, CbPricingError> {
        let mut configured = false;
        let mut locked = 0u64;
        for ((lot_id, tier), quantity) in &self.lot_tier_quantities {
            if lot_id == &lot.lot_id {
                configured = true;
                if !released.contains(tier) {
                    locked = locked
                        .checked_add(*quantity)
                        .ok_or_else(|| invalid_tier_quantity("locked allocation overflow"))?;
                }
            }
        }
        if configured {
            Ok(Some(lot.quantity.checked_sub(locked).ok_or_else(|| {
                invalid_tier_quantity("locked allocations exceed remaining lot quantity")
            })?))
        } else {
            Ok(None)
        }
    }
    fn take_tier_quantities(
        &mut self,
        lot: &MnaCbLotV13,
        released: &BTreeSet<String>,
        units: u64,
        allow_locked: bool,
    ) -> Result<Option<BTreeMap<String, u64>>, CbPricingError> {
        let mut taken = self
            .lot_tier_quantities
            .keys()
            .filter(|(id, _)| id == &lot.lot_id)
            .map(|(_, tier)| (tier.clone(), 0))
            .collect::<BTreeMap<_, _>>();
        if taken.is_empty() {
            return Ok(None);
        }
        let allocated = self
            .lot_tier_quantities
            .iter()
            .filter(|((id, _), _)| id == &lot.lot_id)
            .try_fold(0u64, |sum, (_, qty)| sum.checked_add(*qty))
            .ok_or_else(|| invalid_tier_quantity("allocation overflow"))?;
        let unallocated = lot
            .quantity
            .checked_sub(allocated)
            .ok_or_else(|| invalid_tier_quantity("allocations exceed lot quantity"))?;
        let mut left = units;
        // Compensation consumes locked slices first; market transfers cannot touch them.
        // Within each class, BTreeMap order fixes which tier is consumed.
        for locked in [true, false] {
            if locked && !allow_locked {
                continue;
            }
            if !locked {
                left -= left.min(unallocated);
            }
            for ((id, tier), quantity) in &mut self.lot_tier_quantities {
                if id == &lot.lot_id && released.contains(tier) != locked {
                    let consumed = left.min(*quantity);
                    *quantity -= consumed;
                    *taken.get_mut(tier).expect("configured tier") += consumed;
                    left -= consumed;
                }
            }
        }
        if left != 0 {
            return Err(inst_action("M&A transfer exceeds unlocked tier quantity"));
        }
        // Keep zero entries so a depleted allocation never reverts to legacy lot locks.
        Ok(Some(taken))
    }
    fn assign_tier_quantities(
        &mut self,
        lot: &str,
        mut units: u64,
        quantities: &mut BTreeMap<String, u64>,
    ) {
        for (tier, quantity) in quantities {
            let assigned = units.min(*quantity);
            self.lot_tier_quantities
                .insert((lot.into(), tier.clone()), assigned);
            *quantity -= assigned;
            units -= assigned;
        }
    }
    // Reservation leaves the release available. Execution consumes only
    // the locked slice, so installments cannot reuse a quantity-limited grant.
    fn consume_authority(
        &mut self,
        lot: &MnaCbLotV13,
        released: &BTreeSet<String>,
        batch: &str,
        units: u64,
        at: &InstitutionalInstant,
    ) -> Result<bool, CbPricingError> {
        let Some(i) = self.authority_index(batch, &lot.lot_id, units, at) else {
            return Ok(false);
        };
        let available = self.transferable_quantity(lot, released)?.unwrap_or(
            if lot.tiers.is_subset(released) {
                lot.quantity
            } else {
                0
            },
        );
        self.authorities[i].maximum_units -= units.min(lot.quantity - available);
        Ok(true)
    }
    fn authority_index(
        &self,
        batch: &str,
        lot: &str,
        units: u64,
        at: &InstitutionalInstant,
    ) -> Option<usize> {
        self.authorities.iter().position(|x| {
            x.batch_id == batch
                && x.lot_id == lot
                && units <= x.maximum_units
                && x.from <= *at
                && *at <= x.through
                && !x.authority_source.is_empty()
        })
    }
}
fn compensation_title_available(
    c: &MnaCbConfigV13,
    state: &MnaCbStateV13,
    lot: &MnaCbLotV13,
    batch: &str,
    units: u64,
    at: &InstitutionalInstant,
    context: Option<&MnaCbContextV16>,
) -> Result<bool, CbPricingError> {
    if let Some(context) = context {
        if context
            .authority_index(batch, &lot.lot_id, units, at)
            .is_some()
        {
            return Ok(true);
        }
        if let Some(available) = context.transferable_quantity(lot, &state.released_tiers)? {
            return Ok(units <= available);
        }
    }
    Ok(!strict_tier_lock(c)
        || (lot.tiers.is_subset(&state.released_tiers)
            && c.tiers
                .iter()
                .filter(|t| lot.tiers.contains(&t.tier_id))
                .all(|t| at.date >= t.statutory_not_before && at >= &t.registry_release_at)))
}
pub fn initialize_mna_cb_context_v16(
    c: &MnaCbConfigV13,
    state: &MnaCbStateV13,
    authorities: Vec<MnaCbCompensationAuthorityV16>,
    buyback_by_vendor: BTreeMap<String, Fen>,
) -> Result<MnaCbContextV16, CbPricingError> {
    validate(c, state)?;
    if state.converted_bonds > 0 || state.fractional_payables.values().any(|r| r.numerator > 0) {
        return Err(CbPricingError::UnsupportedClause(
            "converted checkpoint requires original conversion provenance".into(),
        ));
    }
    if buyback_by_vendor
        .keys()
        .any(|v| !c.roles.vendors.contains_key(v))
        || v11_sum(buyback_by_vendor.values().copied())? != c.buyback_total_fen
    {
        return Err(invalid("deal-wide consideration allocation"));
    }
    for x in &authorities {
        if x.maximum_units == 0
            || x.from > x.through
            || x.authority_source.is_empty()
            || !state
                .lots
                .iter()
                .any(|l| l.lot_id == x.lot_id && x.maximum_units <= l.quantity)
        {
            return Err(invalid("compensation release authority"));
        }
    }
    for tier in &c.tiers {
        for batch in &tier.required_batches {
            for lot in state
                .lots
                .iter()
                .filter(|l| l.tiers.contains(&tier.tier_id))
            {
                if !authorities
                    .iter()
                    .any(|x| x.batch_id == *batch && x.lot_id == lot.lot_id)
                {
                    return Err(CbPricingError::UnsupportedClause(
                        "circular compensation/unlock requires quantity-bound release authority"
                            .into(),
                    ));
                }
            }
        }
    }
    let context = MnaCbContextV16 {
        authorities,
        buyback_by_vendor,
        conversions: Vec::new(),
        fractional_due: BTreeMap::new(),
        paid_fractional: BTreeMap::new(),
        lot_tier_quantities: BTreeMap::new(),
    };
    context.validate_lot_tier_quantities(c, state)?;
    Ok(context)
}
/// Exact hard-cap installments retain every unpaid sub-fen claim. Legacy
/// Floor/Ceiling entry points continue to implement their resolved rounding rule.
pub fn advance_mna_cb_with_context_v16(
    c: &MnaCbConfigV13,
    input: &MnaCbStateV13,
    context: &MnaCbContextV16,
    n: &MnaCbNodeV13,
    choices: &[(ActorIdV11, MnaCbActionV13)],
) -> Result<(MnaCbTransitionV13, MnaCbContextV16), CbPricingError> {
    let choices = choices
        .iter()
        .map(|(actor, action)| (actor.clone(), MnaCbActionV16::Legacy(action.clone())))
        .collect::<Vec<_>>();
    advance_mna_cb_actions_with_context_v16(c, input, context, n, &choices)
}
/// Mixed legacy and market-transfer actions with exact per-lot tier accounting.
pub fn advance_mna_cb_actions_with_context_v16(
    c: &MnaCbConfigV13,
    input: &MnaCbStateV13,
    context: &MnaCbContextV16,
    n: &MnaCbNodeV13,
    choices: &[(ActorIdV11, MnaCbActionV16)],
) -> Result<(MnaCbTransitionV13, MnaCbContextV16), CbPricingError> {
    context.validate_lot_tier_quantities(c, input)?;
    let converted = context.conversions.iter().try_fold(0u64, |n, x| {
        n.checked_add(x.bond_units).ok_or_else(v11_numeric)
    })?;
    let same_claims = input
        .fractional_payables
        .keys()
        .eq(context.fractional_due.keys())
        && input
            .fractional_payables
            .iter()
            .try_fold(true, |equal, (owner, amount)| {
                Ok::<_, CbPricingError>(
                    equal && amount.checked_cmp(&context.fractional_due[owner])?.is_eq(),
                )
            })?;
    if converted != input.converted_bonds || !same_claims {
        return Err(invalid("conversion/fractional-payable provenance mismatch"));
    }
    let mut x = context.clone();
    let mut state = enter(c, input, n)?;
    for (actor, action) in choices {
        let action = match action {
            MnaCbActionV16::Legacy(action) => action,
            MnaCbActionV16::TransferShares {
                lot_id,
                units,
                new_lot_id,
                recipient,
                consideration_fen,
            } => {
                let lot = &state.lots[lot_index(&state, lot_id)?];
                let available = x
                    .transferable_quantity(lot, &state.released_tiers)?
                    .unwrap_or(if lot.tiers.is_subset(&state.released_tiers) {
                        lot.quantity
                    } else {
                        0
                    });
                if !n.securities_open
                    || (*consideration_fen > 0 && !n.cash_open)
                    || lot.kind != MnaCbAssetKindV13::Share
                    || lot.registered_owner != *actor
                    || lot.beneficial_owner != *actor
                    || lot.registered_at > n.at
                    || lot.pledge_id.is_some()
                    || lot.judicially_blocked
                    || *units == 0
                    || *units > available
                    || actor == recipient
                    || recipient == &c.roles.acquirer
                    || new_lot_id.is_empty()
                    || state.lots.iter().any(|l| &l.lot_id == new_lot_id)
                    || state
                        .batches
                        .values()
                        .any(|b| b.reserved.contains_key(lot_id))
                {
                    return Err(inst_action("unavailable unlocked M&A market shares"));
                }
                let quantities =
                    x.take_tier_quantities(lot, &state.released_tiers, *units, false)?;
                let mut part = take_lot(&mut state, lot_id, *units)?;
                pay(&mut state, recipient, actor, *consideration_fen)?;
                part.lot_id = new_lot_id.clone();
                part.registered_owner = recipient.clone();
                part.beneficial_owner = recipient.clone();
                part.registered_at = n.at.clone();
                if let Some(mut quantities) = quantities {
                    x.assign_tier_quantities(new_lot_id, *units, &mut quantities);
                }
                state.lots.push(part);
                x.validate_lot_tier_quantities(c, &state)?;
                continue;
            }
        };
        let conversion = match action {
            MnaCbActionV13::Convert { lot_id, units, .. }
            | MnaCbActionV13::ConvertFromTreasury { lot_id, units, .. } => {
                let lot = &state.lots[lot_index(&state, lot_id)?];
                let lineage = lot
                    .lineage_id
                    .as_ref()
                    .ok_or_else(|| invalid("conversion lineage"))?;
                let terms = c
                    .consideration
                    .iter()
                    .find(|b| &b.lineage_id == lineage)
                    .ok_or_else(|| invalid("conversion basis"))?;
                let principal = terms.principal_per_unit_fen.times(&q(u128::from(*units)))?;
                let shares = u64::try_from(div(&principal, &state.current_strike_fen)?.floor()?)
                    .map_err(|_| v11_numeric())?;
                Some(MnaCbConversionBasisV16 {
                    owner: actor.clone(),
                    lineage_id: lineage.clone(),
                    bond_units: *units,
                    principal_fen: principal.clone(),
                    frozen_strike_fen: state.current_strike_fen.clone(),
                    delivered_shares: shares,
                    residual_fen: principal
                        .minus(&state.current_strike_fen.times(&q(u128::from(shares)))?)?,
                })
            }
            _ => None,
        };
        if matches!(action, MnaCbActionV13::SettleFraction) {
            if !n.cash_open {
                return Err(inst_action("closed exact fractional installment"));
            }
            let due = state
                .fractional_payables
                .get(actor)
                .cloned()
                .unwrap_or_else(|| q(0));
            let cash = due.floor()?;
            pay(&mut state, &c.roles.acquirer, actor, cash)?;
            let remaining = due.minus(&q(cash))?;
            if remaining.numerator == 0 {
                state.fractional_payables.remove(actor);
            } else {
                state.fractional_payables.insert(actor.clone(), remaining);
            }
            let paid = x.paid_fractional.entry(actor.clone()).or_default();
            *paid = paid.checked_add(cash).ok_or_else(v11_numeric)?;
        } else {
            let mut terms = c.clone();
            if let MnaCbActionV13::ExecuteBatch {
                batch_id,
                mode: MnaCbCompensationModeV13::RepurchaseAndCancel,
            } = action
            {
                let batch = state
                    .batches
                    .get(batch_id)
                    .ok_or_else(|| invalid("compensation batch"))?;
                let allocation = x
                    .buyback_by_vendor
                    .get(&batch.vendor_id)
                    .copied()
                    .ok_or_else(|| invalid("vendor allocation missing"))?;
                let paid = state
                    .batches
                    .values()
                    .filter(|b| b.vendor_id == batch.vendor_id)
                    .try_fold(0u128, |n, b| {
                        n.checked_add(b.buyback_paid_fen).ok_or_else(v11_numeric)
                    })?;
                let remaining = allocation.checked_sub(paid).ok_or_else(v11_numeric)?;
                terms.buyback_total_fen =
                    v11_sum(state.batches.values().map(|b| b.buyback_paid_fen))?
                        .checked_add(remaining)
                        .ok_or_else(v11_numeric)?;
            }
            act_with_context(&terms, &mut state, n, actor, action, Some(&mut x))?;
        }
        x.validate_lot_tier_quantities(c, &state)?;
        if let Some(record) = conversion {
            x.conversions.push(record);
        }
    }
    x.fractional_due = state.fractional_payables.clone();
    for owner in x
        .conversions
        .iter()
        .map(|r| &r.owner)
        .collect::<BTreeSet<_>>()
    {
        let original = x
            .conversions
            .iter()
            .filter(|r| &r.owner == owner)
            .try_fold(q(0), |n, r| n.plus(&r.residual_fen))?;
        let remaining = x.fractional_due.get(owner).cloned().unwrap_or_else(|| q(0));
        let paid = q(*x.paid_fractional.get(owner).unwrap_or(&0));
        if !original.checked_cmp(&remaining.plus(&paid)?)?.is_eq() {
            return Err(invalid("exact conversion residual satisfaction identity"));
        }
    }
    let state = finish(c, &state, n)?;
    x.validate_lot_tier_quantities(c, &state)?;
    Ok((
        MnaCbTransitionV13 {
            state,
            cash_residual_fen: 0,
            bond_residual: 0,
            share_residual: 0,
            consideration_residual_fen: ExactValueV11::from_fen(0)?,
            compensation_residual_fen: ExactValueV11::from_fen(0)?,
        },
        x,
    ))
}

pub type MnaCbConfig = MnaCbConfigV13;
pub type MnaCbState = MnaCbStateV13;
pub type MnaCbNode = MnaCbNodeV13;
pub type MnaCbStage = MnaCbStageV13;
pub type MnaCbAction = MnaCbActionV13;
pub type MnaCbTransition = MnaCbTransitionV13;
pub type MnaCbContext = MnaCbContextV16;

pub use self::advance_mna_cb_compensation_state_v13 as advance_mna_cb_compensation_state;
pub use self::advance_mna_cb_with_context_v16 as advance_mna_cb_with_context;
pub use self::initialize_mna_cb_compensation_state_v13 as initialize_mna_cb_compensation_state;
pub use self::initialize_mna_cb_context_v16 as initialize_mna_cb_context;
pub use self::solve_mna_cb_compensation_game_v13 as solve_mna_cb_compensation_game;
pub use self::solve_mna_cb_compensation_game_v13 as solve_mna_cb_compensation_unlocking_game;
pub use self::verify_mna_cb_compensation_deviation_v13 as verify_mna_cb_compensation_deviation;
pub use self::verify_mna_cb_compensation_deviation_v13 as verify_mna_cb_compensation_unlocking_deviation;
