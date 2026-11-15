//! Wave 15 K3A: exact issuer buyback, capital-reduction and conversion ledger.
//!
//! The module is deliberately self contained.  It uses the exact V11 game
//! primitives from `governance.rs`; no market mark is ever used as settlement
//! cash and no floating point value participates in a state transition.

use super::*;
use crate::calendar::ChinaExchangeCalendar;
use crate::contract::Venue;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum W15K3aPurposeV15 {
    CapitalReduction,
    CbConversion,
    ValueMaintenance,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum W15K3aStrikeMoveV15 {
    Downward,
    Upward,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum W15K3aConversionSourceV15 {
    TreasuryFirst,
    NewIssue,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum W15K3aCreditorChoiceV15 {
    Wait,
    DemandRepayment,
    DemandGuarantee,
    Waive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum W15K3aNodeKindV15 {
    /// Separate EGM, CSRC and exchange records use distinct actions.
    Resolution,
    CreditorNotice,
    Announcement,
    CreditorDemand,
    Buyback,
    Vote,
    Conversion,
    Cancellation,
    Settlement,
    Terminal,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3aActorsV15 {
    pub issuer: ActorIdV11,
    pub board: ActorIdV11,
    pub creditor: ActorIdV11,
    pub shareholders: BTreeMap<ActorIdV11, u64>,
    pub cb_holders: BTreeMap<ActorIdV11, u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3aClocksV15 {
    pub issue_at: InstitutionalInstant,
    pub issue_end: InstitutionalInstant,
    pub resolution_at: InstitutionalInstant,
    pub notice_by: Date,
    pub announcement_by: Date,
    pub creditor_notice_deadline: Date,
    pub creditor_announcement_deadline: Date,
    pub convert_open_at: InstitutionalInstant,
    pub conversion_from: InstitutionalInstant,
    pub conversion_through: InstitutionalInstant,
    pub maturity: InstitutionalInstant,
    pub last_convert_at: InstitutionalInstant,
    pub call_cutoff_at: Option<InstitutionalInstant>,
    pub vote_at: InstitutionalInstant,
    pub buyback_at: InstitutionalInstant,
    pub cancel_by: Date,
    pub treasury_dispose_by: Date,
    pub effective_at: InstitutionalInstant,
    pub settlement_at: InstitutionalInstant,
}

#[derive(Clone, Debug, PartialEq)]
pub struct W15K3aConfigV15 {
    pub calendar: ChinaExchangeCalendar,
    pub venue: Venue,
    pub purpose: W15K3aPurposeV15,
    pub actors: W15K3aActorsV15,
    pub clocks: W15K3aClocksV15,
    pub initial_cb_units: u64,
    pub initial_registered_shares: BTreeMap<ActorIdV11, u64>,
    pub initial_cash_fen: BTreeMap<ActorIdV11, Fen>,
    pub initial_creditor_claim_fen: ExactRatio,
    pub principal_per_cb_fen: ExactRatio,
    pub initial_strike_fen: ExactRatio,
    pub terminal_share_mark_fen: ExactRatio,
    pub terminal_cb_mark_fen: ExactRatio,
    pub limits: ExactVerifyConfigV11,
    pub max_actions_per_stage: usize,
    /// Issued-share baseline and the balance-sheet/property snapshot recorded
    /// by the EGM resolution.  The baseline is not inferred from a later lot.
    pub issued_shares: u64,
    pub balance_sheet_fen: ExactRatio,
    pub property_snapshot: BTreeMap<String, ExactRatio>,
    pub reduction_target_shares: u64,
    pub reduction_denominator: u64,
    pub initial_treasury_lots: BTreeMap<String, u64>,
    /// A capital reduction is effective only after all three one-shot records.
    pub egm_resolution_id: String,
    pub csrc_filing_id: String,
    pub exchange_filing_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3aGuaranteeEscrowV15 {
    pub guarantor: ActorIdV11,
    pub beneficiary: ActorIdV11,
    pub locked_fen: ExactRatio,
    pub released_fen: ExactRatio,
    pub locked: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct W15K3aStateV15 {
    pub last_at: Option<InstitutionalInstant>,
    pub cash_fen: BTreeMap<ActorIdV11, Fen>,
    pub cash_residual_fen: BTreeMap<ActorIdV11, ExactValueV11>,
    pub live_cb_units: BTreeMap<ActorIdV11, u64>,
    pub retired_cb_units: u64,
    pub converted_cb_units: u64,
    pub registered_shares: BTreeMap<ActorIdV11, u64>,
    pub treasury_shares: u64,
    pub treasury_lots: BTreeMap<String, u64>,
    pub cancelled_shares: u64,
    pub conversion_delivered_shares: u64,
    pub conversion_treasury_shares: u64,
    pub conversion_new_shares: u64,
    pub strike_fen: ExactRatio,
    pub pending_strike_fen: Option<ExactRatio>,
    pub creditor_claim_fen: ExactRatio,
    pub creditor_paid_fen: ExactRatio,
    pub guarantee_fen: ExactRatio,
    pub unresolved_claim_fen: ExactRatio,
    pub guarantee_escrow_fen: ExactRatio,
    pub guarantee_escrow: Option<W15K3aGuaranteeEscrowV15>,
    pub notice_sent: bool,
    pub announcement_published: bool,
    pub egm_resolved: bool,
    pub csrc_filed: bool,
    pub exchange_filed: bool,
    pub shareholder_yes: u128,
    pub shareholder_attending: u128,
    pub cb_recused: BTreeSet<ActorIdV11>,
    pub record_shareholders: BTreeMap<ActorIdV11, u64>,
    pub record_cb_holders: BTreeMap<ActorIdV11, u64>,
    pub ballots: BTreeMap<ActorIdV11, bool>,
    pub ballot_closed: bool,
    pub creditor_choice: Option<W15K3aCreditorChoiceV15>,
    pub buyback_paid_fen: Fen,
    /// Conversion cash-in-lieu, separate from cash_fen and cash_residual_fen.
    pub cash_residual_by_holder: BTreeMap<ActorIdV11, ExactValueV11>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum W15K3aActionV15 {
    Wait,
    ResolveCapitalReduction,
    FileCsrcCapitalReduction,
    FileExchangeCapitalReduction,
    SendCreditorNotice,
    PublishAnnouncement,
    Demand(W15K3aCreditorChoiceV15),
    Buyback {
        owner: ActorIdV11,
        shares: u64,
        price_fen: Fen,
    },
    CancelTreasury {
        shares: u64,
    },
    OfferGuarantee {
        fen: Fen,
    },
    PayCreditor {
        fen: Fen,
    },
    VoteDownward {
        yes: bool,
    },
    AdjustStrike {
        movement: W15K3aStrikeMoveV15,
    },
    Convert {
        holder: ActorIdV11,
        units: u64,
        source: W15K3aConversionSourceV15,
    },
    EarlyRepay,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3aStageV15 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, W15K3aActionV15)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct W15K3aNodeV15 {
    pub at: InstitutionalInstant,
    pub kind: W15K3aNodeKindV15,
    pub stages: Vec<W15K3aStageV15>,
    pub successors: Vec<ExactEdgeV11>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct W15K3aDeviationReportV15 {
    pub certificate: ExactCertificateV11,
    pub max_unilateral_deviation_fen: ExactRatio,
}

fn k3a_invalid(message: &str) -> CbPricingError {
    CbPricingError::InvalidInput(message.into())
}

fn ratio_positive(x: &ExactRatio) -> Result<(), CbPricingError> {
    if x.checked()?.numerator == 0 {
        return Err(k3a_invalid("positive exact ratio required"));
    }
    Ok(())
}

fn ratio_exact_value(x: &ExactRatio) -> Result<ExactValueV11, CbPricingError> {
    let x = x.checked()?;
    let n = i128::try_from(x.numerator).map_err(|_| v11_numeric())?;
    ExactValueV11::new(n, x.denominator)
}

fn ratio_add(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    a.plus(b)
}

fn sum_u64<I: IntoIterator<Item = u64>>(values: I) -> Result<u64, CbPricingError> {
    values
        .into_iter()
        .try_fold(0u64, |a, b| a.checked_add(b).ok_or_else(v11_numeric))
}

fn sum_fen<I: IntoIterator<Item = Fen>>(values: I) -> Result<Fen, CbPricingError> {
    values
        .into_iter()
        .try_fold(0u128, |a, b| a.checked_add(b).ok_or_else(v11_numeric))
}

fn reduction_allocations(c: &W15K3aConfigV15) -> Result<BTreeMap<ActorIdV11, u64>, CbPricingError> {
    if c.purpose != W15K3aPurposeV15::CapitalReduction || c.reduction_target_shares == 0 {
        return Ok(BTreeMap::new());
    }
    let mut rows = c
        .initial_registered_shares
        .iter()
        .map(|(actor, shares)| {
            let numerator = u128::from(*shares)
                .checked_mul(u128::from(c.reduction_target_shares))
                .ok_or_else(v11_numeric)?;
            Ok((
                actor.clone(),
                numerator / u128::from(c.reduction_denominator),
                numerator % u128::from(c.reduction_denominator),
            ))
        })
        .collect::<Result<Vec<_>, CbPricingError>>()?;
    let mut allocated = rows.iter().try_fold(0u128, |total, (_, floor, _)| {
        total.checked_add(*floor).ok_or_else(v11_numeric)
    })?;
    let mut remaining = u128::from(c.reduction_target_shares)
        .checked_sub(allocated)
        .ok_or_else(|| k3a_invalid("reduction quotas exceed target"))?;
    rows.sort_by(|left, right| {
        let order = right.2.cmp(&left.2);
        if order == std::cmp::Ordering::Equal {
            left.0.cmp(&right.0)
        } else {
            order
        }
    });
    for (_, floor, _) in &mut rows {
        if remaining > 0 {
            *floor = floor.checked_add(1).ok_or_else(v11_numeric)?;
            allocated = allocated.checked_add(1).ok_or_else(v11_numeric)?;
            remaining -= 1;
        }
    }
    if remaining != 0 || allocated != u128::from(c.reduction_target_shares) {
        return Err(k3a_invalid(
            "reduction largest-remainder allocation did not close",
        ));
    }
    rows.into_iter()
        .map(|(actor, floor, _)| Ok((actor, u64::try_from(floor).map_err(|_| v11_numeric())?)))
        .collect()
}

fn actor_union(
    c: &W15K3aConfigV15,
    state: &W15K3aStateV15,
    nodes: &[W15K3aNodeV15],
) -> BTreeSet<ActorIdV11> {
    let mut actors = BTreeSet::new();
    actors.insert(c.actors.issuer.clone());
    actors.insert(c.actors.board.clone());
    actors.insert(c.actors.creditor.clone());
    actors.extend(c.actors.shareholders.keys().cloned());
    actors.extend(c.actors.cb_holders.keys().cloned());
    actors.extend(c.initial_cash_fen.keys().cloned());
    actors.extend(state.cash_fen.keys().cloned());
    actors.extend(state.live_cb_units.keys().cloned());
    actors.extend(state.registered_shares.keys().cloned());
    actors.extend(state.record_shareholders.keys().cloned());
    actors.extend(state.record_cb_holders.keys().cloned());
    for n in nodes {
        for stage in &n.stages {
            actors.insert(stage.actor.clone());
            for (_, action) in &stage.actions {
                match action {
                    W15K3aActionV15::Buyback { owner, .. }
                    | W15K3aActionV15::Convert { holder: owner, .. } => {
                        actors.insert(owner.clone());
                    }
                    _ => {}
                }
            }
        }
    }
    actors
}

fn state_cash_total(s: &W15K3aStateV15) -> Result<ExactValueV11, CbPricingError> {
    let mut total = ExactValueV11::from_fen(sum_fen(s.cash_fen.values().copied())?)?;
    for value in s
        .cash_residual_fen
        .values()
        .chain(s.cash_residual_by_holder.values())
    {
        total = total.checked_add(value)?;
    }
    if s.guarantee_escrow_fen.numerator > 0 {
        total = total.checked_add(&ratio_exact_value(&s.guarantee_escrow_fen)?)?;
    }
    Ok(total)
}

fn cash_exact(s: &W15K3aStateV15, actor: &ActorIdV11) -> Result<ExactValueV11, CbPricingError> {
    let whole = *s
        .cash_fen
        .get(actor)
        .ok_or_else(|| k3a_invalid("cash account is missing"))?;
    let residual = s
        .cash_residual_fen
        .get(actor)
        .cloned()
        .unwrap_or(ExactValueV11::from_fen(0)?);
    ExactValueV11::from_fen(whole)?.checked_add(&residual)
}

fn set_cash_exact(
    s: &mut W15K3aStateV15,
    actor: &ActorIdV11,
    value: &ExactValueV11,
) -> Result<(), CbPricingError> {
    if value.numerator < 0 {
        return Err(k3a_invalid("unfunded cash"));
    }
    let denominator = value.denominator;
    let numerator = u128::try_from(value.numerator).map_err(|_| v11_numeric())?;
    let whole = numerator / denominator;
    let residual = numerator % denominator;
    if !s.cash_fen.contains_key(actor) {
        return Err(k3a_invalid("cash account is missing"));
    }
    let whole_fen = s
        .cash_fen
        .get_mut(actor)
        .ok_or_else(|| k3a_invalid("cash account is missing"))?;
    *whole_fen = whole;
    s.cash_residual_fen.insert(
        actor.clone(),
        ExactValueV11::new(
            i128::try_from(residual).map_err(|_| v11_numeric())?,
            denominator,
        )?,
    );
    Ok(())
}

fn mutate_cash(
    s: &mut W15K3aStateV15,
    from: &ActorIdV11,
    to: &ActorIdV11,
    amount_fen: &ExactRatio,
) -> Result<(), CbPricingError> {
    if from == to {
        return Ok(());
    }
    let amount = amount_fen.checked()?;
    let amount_value = ExactValueV11::new(
        i128::try_from(amount.numerator).map_err(|_| v11_numeric())?,
        amount.denominator,
    )?;
    let source_after = cash_exact(s, from)?.checked_sub(&amount_value)?;
    let destination_after = cash_exact(s, to)?.checked_add(&amount_value)?;
    set_cash_exact(s, from, &source_after)?;
    set_cash_exact(s, to, &destination_after)?;
    Ok(())
}

fn consume_treasury(s: &mut W15K3aStateV15, mut shares: u64) -> Result<u64, CbPricingError> {
    let mut consumed = 0u64;
    let ids = s.treasury_lots.keys().cloned().collect::<Vec<_>>();
    for id in ids {
        if shares == 0 {
            break;
        }
        let lot = s
            .treasury_lots
            .get_mut(&id)
            .ok_or_else(|| k3a_invalid("treasury lot disappeared"))?;
        let take = (*lot).min(shares);
        *lot -= take;
        shares -= take;
        consumed = consumed.checked_add(take).ok_or_else(v11_numeric)?;
    }
    if shares != 0 {
        return Err(k3a_invalid("insufficient treasury shares"));
    }
    s.treasury_shares = s
        .treasury_shares
        .checked_sub(consumed)
        .ok_or_else(|| k3a_invalid("treasury inventory underflow"))?;
    Ok(consumed)
}

fn freeze_record(c: &W15K3aConfigV15, s: &mut W15K3aStateV15) {
    if !s.record_shareholders.is_empty() || !s.record_cb_holders.is_empty() {
        if s.cb_recused.is_empty() {
            s.cb_recused = s
                .record_cb_holders
                .keys()
                .filter(|id| s.record_shareholders.contains_key(*id))
                .cloned()
                .collect();
        }
        return;
    }
    s.record_shareholders = c.actors.shareholders.clone();
    s.record_cb_holders = c.actors.cb_holders.clone();
    s.cb_recused = s
        .record_cb_holders
        .keys()
        .filter(|id| s.record_shareholders.contains_key(*id))
        .cloned()
        .collect();
}

fn tally(c: &W15K3aConfigV15, s: &mut W15K3aStateV15) -> Result<(), CbPricingError> {
    freeze_record(c, s);
    let mut attending = 0u128;
    let mut yes = 0u128;
    for (holder, shares) in &s.record_shareholders {
        if s.cb_recused.contains(holder) {
            continue;
        }
        attending = attending
            .checked_add(u128::from(*shares))
            .ok_or_else(v11_numeric)?;
        if s.ballots.get(holder).copied().unwrap_or(false) {
            yes = yes
                .checked_add(u128::from(*shares))
                .ok_or_else(v11_numeric)?;
        }
    }
    s.shareholder_attending = attending;
    s.shareholder_yes = yes;
    s.ballot_closed = true;
    Ok(())
}

pub fn validate_w15_k3a_config(c: &W15K3aConfigV15) -> Result<(), CbPricingError> {
    if c.venue != c.calendar.version.venue
        || c.max_actions_per_stage == 0
        || c.issued_shares == 0
        || c.reduction_denominator == 0
        || c.property_snapshot.is_empty()
        || c.actors.issuer == c.actors.board
        || c.actors.issuer == c.actors.creditor
        || c.actors.board == c.actors.creditor
        || (c.purpose == W15K3aPurposeV15::CapitalReduction
            && (c.egm_resolution_id.is_empty()
                || c.csrc_filing_id.is_empty()
                || c.exchange_filing_id.is_empty()))
    {
        return Err(k3a_invalid(
            "invalid K3A identity, venue or resolution record",
        ));
    }
    if c.purpose == W15K3aPurposeV15::CapitalReduction && c.reduction_target_shares == 0 {
        return Err(k3a_invalid("capital reduction target is empty"));
    }
    if c.reduction_target_shares > c.reduction_denominator {
        return Err(k3a_invalid("reduction target exceeds its denominator"));
    }
    for actor in [&c.actors.issuer, &c.actors.board, &c.actors.creditor]
        .into_iter()
        .chain(c.actors.shareholders.keys())
        .chain(c.actors.cb_holders.keys())
        .chain(c.initial_cash_fen.keys())
    {
        if actor.0.is_empty() {
            return Err(k3a_invalid("empty K3A actor"));
        }
    }
    for strategic in [&c.actors.issuer, &c.actors.board, &c.actors.creditor] {
        if c.actors.shareholders.contains_key(strategic)
            || c.actors.cb_holders.contains_key(strategic)
        {
            return Err(k3a_invalid("strategic actor overlaps an economic holder"));
        }
    }
    inst_unique(c.initial_treasury_lots.keys().map(String::as_str))?;
    if c.initial_cb_units == 0
        || c.initial_registered_shares.values().any(|q| *q == 0)
        || c.initial_cash_fen.values().any(|q| *q == 0)
        || c.actors.shareholders.values().any(|q| *q == 0)
        || c.actors.cb_holders.values().any(|q| *q == 0)
    {
        return Err(k3a_invalid("zero K3A title or cash quantity"));
    }
    for x in [
        &c.initial_creditor_claim_fen,
        &c.principal_per_cb_fen,
        &c.initial_strike_fen,
        &c.terminal_share_mark_fen,
        &c.terminal_cb_mark_fen,
        &c.balance_sheet_fen,
    ] {
        ratio_positive(x)?;
    }
    for property in c.property_snapshot.values() {
        ratio_positive(property)?;
    }
    let cl = &c.clocks;
    if cl.issue_at > cl.issue_end
        || cl.issue_end > cl.conversion_from
        || cl.conversion_from > cl.conversion_through
        || cl.conversion_through > cl.maturity
        || cl.conversion_from.date < cl.issue_at.date.add_months(6, false)
        || cl.convert_open_at < cl.conversion_from
        || cl.last_convert_at < cl.conversion_from
        || cl.last_convert_at > cl.maturity
        || cl.vote_at < cl.resolution_at
        || cl.buyback_at < cl.resolution_at
        || cl.effective_at <= cl.vote_at
        || cl.settlement_at < cl.effective_at
        || cl.notice_by > cl.resolution_at.date.add_days(10)
        || cl.announcement_by > cl.resolution_at.date.add_days(30)
        || cl.creditor_notice_deadline != cl.notice_by.add_days(30)
        || cl.creditor_announcement_deadline != cl.announcement_by.add_days(45)
        || cl.cancel_by != cl.buyback_at.date.add_days(10)
        || cl.treasury_dispose_by < cl.buyback_at.date
    {
        return Err(k3a_invalid("invalid K3A statutory clock"));
    }
    if let Some(cutoff) = &cl.call_cutoff_at
        && (cutoff < &cl.issue_at || cutoff > &cl.maturity)
    {
        return Err(k3a_invalid("invalid call cutoff"));
    }
    let registered = sum_u64(c.initial_registered_shares.values().copied())?;
    let treasury = sum_u64(c.initial_treasury_lots.values().copied())?;
    let cb_units = sum_u64(c.actors.cb_holders.values().copied())?;
    let shareholder_register = sum_u64(c.actors.shareholders.values().copied())?;
    if cb_units != c.initial_cb_units
        || shareholder_register > c.issued_shares
        || registered.checked_add(treasury).ok_or_else(v11_numeric)? != c.issued_shares
        || u128::from(treasury)
            .checked_mul(10)
            .ok_or_else(v11_numeric)?
            > u128::from(c.issued_shares)
        || c.reduction_target_shares > c.issued_shares
    {
        return Err(k3a_invalid("issued-share or treasury cap does not close"));
    }
    c.limits.epsilon_fen.checked()?;
    if c.limits.max_depth == 0
        || c.limits.max_depth > 256
        || c.limits.max_histories == 0
        || c.limits.max_action_evaluations == 0
    {
        return Err(k3a_invalid("invalid K3A V11 limits"));
    }
    Ok(())
}

pub fn validate_w15_k3a_state(
    c: &W15K3aConfigV15,
    s: &W15K3aStateV15,
) -> Result<(), CbPricingError> {
    validate_w15_k3a_config(c)?;
    if c.initial_cash_fen
        .keys()
        .any(|actor| !s.cash_fen.contains_key(actor))
        || s.cash_fen
            .keys()
            .any(|actor| !c.initial_cash_fen.contains_key(actor))
    {
        return Err(k3a_invalid("K3A cash account set changed"));
    }
    if (s.csrc_filed && !s.egm_resolved) || (s.exchange_filed && !s.csrc_filed) {
        return Err(k3a_invalid("K3A statutory records are out of order"));
    }
    s.strike_fen.checked()?;
    for x in [
        &s.creditor_claim_fen,
        &s.creditor_paid_fen,
        &s.guarantee_fen,
        &s.unresolved_claim_fen,
        &s.guarantee_escrow_fen,
    ] {
        x.checked()?;
    }
    let live = sum_u64(s.live_cb_units.values().copied())?;
    if live
        .checked_add(s.retired_cb_units)
        .and_then(|x| x.checked_add(s.converted_cb_units))
        .ok_or_else(v11_numeric)?
        != c.initial_cb_units
    {
        return Err(k3a_invalid("CB register does not close"));
    }
    let reg = sum_u64(s.registered_shares.values().copied())?;
    let initial_reg = sum_u64(c.initial_registered_shares.values().copied())?;
    if initial_reg
        .checked_add(s.conversion_new_shares)
        .ok_or_else(v11_numeric)?
        != reg
            .checked_add(s.treasury_shares)
            .and_then(|x| x.checked_add(s.cancelled_shares))
            .ok_or_else(v11_numeric)?
        || s.conversion_delivered_shares
            != s.conversion_treasury_shares
                .checked_add(s.conversion_new_shares)
                .ok_or_else(v11_numeric)?
    {
        return Err(k3a_invalid("share register does not close"));
    }
    let lots = sum_u64(s.treasury_lots.values().copied())?;
    let issued_after = c
        .issued_shares
        .checked_add(s.conversion_new_shares)
        .and_then(|x| x.checked_sub(s.cancelled_shares))
        .ok_or_else(v11_numeric)?;
    if lots != s.treasury_shares
        || u128::from(s.treasury_shares)
            .checked_mul(10)
            .ok_or_else(v11_numeric)?
            > u128::from(issued_after)
    {
        return Err(k3a_invalid("treasury lot ledger/cap does not close"));
    }
    if c.initial_treasury_lots
        .iter()
        .any(|(id, quantity)| s.treasury_lots.get(id).copied().unwrap_or(0) > *quantity)
    {
        return Err(k3a_invalid("treasury lot provenance was increased"));
    }
    if s.creditor_claim_fen
        != ratio_add(
            &ratio_add(&s.creditor_paid_fen, &s.guarantee_fen)?,
            &s.unresolved_claim_fen,
        )?
    {
        return Err(k3a_invalid("creditor claim/escrow ledger does not close"));
    }
    if let Some(escrow) = &s.guarantee_escrow {
        if escrow.guarantor.0.is_empty()
            || escrow.beneficiary != c.actors.creditor
            || escrow.locked_fen != s.guarantee_escrow_fen
            || escrow.released_fen.checked_cmp(&escrow.locked_fen)?.is_gt()
            || (!escrow.locked && escrow.released_fen != escrow.locked_fen)
        {
            return Err(k3a_invalid("invalid guarantee escrow ledger"));
        }
    } else if s.guarantee_escrow_fen.numerator > 0 {
        return Err(k3a_invalid("guarantee escrow account is missing"));
    }
    for actor in s
        .cash_residual_fen
        .keys()
        .chain(s.cash_residual_by_holder.keys())
    {
        if !s.cash_fen.contains_key(actor) {
            return Err(k3a_invalid("K3A residual lacks a cash account"));
        }
    }
    for claim in s
        .cash_residual_fen
        .values()
        .chain(s.cash_residual_by_holder.values())
    {
        if claim.numerator < 0 {
            return Err(k3a_invalid("negative cash residual"));
        }
    }
    let one_fen = ExactValueV11::from_fen(1)?;
    for claim in s.cash_residual_fen.values() {
        if claim.checked_cmp(&one_fen)?.is_ge() {
            return Err(k3a_invalid("cash residual is not canonical"));
        }
    }
    let cash_total = state_cash_total(s)?;
    let initial_cash_total =
        ExactValueV11::from_fen(sum_fen(c.initial_cash_fen.values().copied())?)?;
    if cash_total != initial_cash_total {
        return Err(k3a_invalid("K3A exact cash conservation"));
    }
    Ok(())
}

fn action_kind_allowed(kind: W15K3aNodeKindV15, action: &W15K3aActionV15) -> bool {
    match kind {
        W15K3aNodeKindV15::Resolution => matches!(
            action,
            W15K3aActionV15::ResolveCapitalReduction
                | W15K3aActionV15::FileCsrcCapitalReduction
                | W15K3aActionV15::FileExchangeCapitalReduction
        ),
        W15K3aNodeKindV15::CreditorNotice => matches!(action, W15K3aActionV15::SendCreditorNotice),
        W15K3aNodeKindV15::Announcement => matches!(action, W15K3aActionV15::PublishAnnouncement),
        W15K3aNodeKindV15::CreditorDemand => {
            matches!(action, W15K3aActionV15::Demand(_))
        }
        W15K3aNodeKindV15::Buyback => matches!(action, W15K3aActionV15::Buyback { .. }),
        W15K3aNodeKindV15::Vote => matches!(
            action,
            W15K3aActionV15::VoteDownward { .. } | W15K3aActionV15::AdjustStrike { .. }
        ),
        W15K3aNodeKindV15::Conversion => matches!(action, W15K3aActionV15::Convert { .. }),
        W15K3aNodeKindV15::Cancellation => matches!(
            action,
            W15K3aActionV15::CancelTreasury { .. } | W15K3aActionV15::OfferGuarantee { .. }
        ),
        W15K3aNodeKindV15::Settlement => matches!(
            action,
            W15K3aActionV15::PayCreditor { .. } | W15K3aActionV15::EarlyRepay
        ),
        W15K3aNodeKindV15::Terminal => matches!(action, W15K3aActionV15::Wait),
    }
}

fn apply_k3a_action(
    c: &W15K3aConfigV15,
    s: &mut W15K3aStateV15,
    node: &W15K3aNodeV15,
    actor: &ActorIdV11,
    action: &W15K3aActionV15,
) -> Result<(), CbPricingError> {
    if !action_kind_allowed(node.kind, action) {
        return Err(inst_action("action is not lawful at this K3A node"));
    }
    let is_board = actor == &c.actors.issuer || actor == &c.actors.board;
    match action {
        W15K3aActionV15::Wait => Ok(()),
        W15K3aActionV15::ResolveCapitalReduction => {
            if !is_board
                || node.kind != W15K3aNodeKindV15::Resolution
                || node.at < c.clocks.resolution_at
                || s.egm_resolved
            {
                return Err(inst_action("EGM resolution authority/clock"));
            }
            s.egm_resolved = true;
            Ok(())
        }
        W15K3aActionV15::FileCsrcCapitalReduction => {
            if !is_board
                || node.kind != W15K3aNodeKindV15::Resolution
                || node.at < c.clocks.resolution_at
                || !s.egm_resolved
                || s.csrc_filed
                || c.csrc_filing_id.is_empty()
            {
                return Err(inst_action("CSRC filing authority/clock/prerequisite"));
            }
            s.csrc_filed = true;
            Ok(())
        }
        W15K3aActionV15::FileExchangeCapitalReduction => {
            if !is_board
                || node.kind != W15K3aNodeKindV15::Resolution
                || node.at < c.clocks.resolution_at
                || !s.egm_resolved
                || !s.csrc_filed
                || s.exchange_filed
                || c.exchange_filing_id.is_empty()
            {
                return Err(inst_action("exchange filing authority/clock/prerequisite"));
            }
            s.exchange_filed = true;
            Ok(())
        }
        W15K3aActionV15::SendCreditorNotice => {
            if !is_board
                || node.kind != W15K3aNodeKindV15::CreditorNotice
                || !s.egm_resolved
                || node.at.date > c.clocks.notice_by
            {
                return Err(inst_action("creditor notice authority/clock"));
            }
            s.notice_sent = true;
            Ok(())
        }
        W15K3aActionV15::PublishAnnouncement => {
            if !is_board
                || node.kind != W15K3aNodeKindV15::Announcement
                || !s.notice_sent
                || node.at.date > c.clocks.announcement_by
            {
                return Err(inst_action("announcement authority/clock"));
            }
            s.announcement_published = true;
            Ok(())
        }
        W15K3aActionV15::Demand(choice) => {
            if actor != &c.actors.creditor
                || node.kind != W15K3aNodeKindV15::CreditorDemand
                || !s.announcement_published
                || node.at.date > c.clocks.creditor_announcement_deadline
            {
                return Err(inst_action("creditor demand authority/clock"));
            }
            s.creditor_choice = Some(*choice);
            if matches!(
                choice,
                W15K3aCreditorChoiceV15::DemandRepayment | W15K3aCreditorChoiceV15::DemandGuarantee
            ) {
                s.unresolved_claim_fen = s.creditor_claim_fen.clone();
            }
            Ok(())
        }
        W15K3aActionV15::Buyback {
            owner,
            shares,
            price_fen,
        } => {
            if node.kind != W15K3aNodeKindV15::Buyback
                || (actor != owner && !is_board)
                || !s.announcement_published
                || *shares == 0
                || *price_fen == 0
                || node.at < c.clocks.buyback_at
                || !c.actors.shareholders.contains_key(owner)
            {
                return Err(inst_action("buyback authority/clock/quantity"));
            }
            let available = s
                .registered_shares
                .get_mut(owner)
                .ok_or_else(|| inst_action("shareholder register missing"))?;
            if c.purpose == W15K3aPurposeV15::CapitalReduction {
                let allocations = reduction_allocations(c)?;
                let initial = c.initial_registered_shares.get(owner).copied().unwrap_or(0);
                let bought = initial.saturating_sub(*available);
                if bought
                    .checked_add(*shares)
                    .is_none_or(|total| total > allocations.get(owner).copied().unwrap_or(0))
                {
                    return Err(inst_action("buyback exceeds exact proportional allocation"));
                }
            }
            *available = available
                .checked_sub(*shares)
                .ok_or_else(|| inst_action("insufficient shareholder shares"))?;
            s.treasury_shares = s
                .treasury_shares
                .checked_add(*shares)
                .ok_or_else(v11_numeric)?;
            let lot_id = format!("treasury:{}:{:08}", owner.0, s.treasury_lots.len());
            s.treasury_lots.insert(lot_id, *shares);
            let amount = ExactRatio::integer(
                u128::from(*shares)
                    .checked_mul(*price_fen)
                    .ok_or_else(v11_numeric)?,
            );
            mutate_cash(s, &c.actors.issuer, owner, &amount)?;
            s.buyback_paid_fen = s
                .buyback_paid_fen
                .checked_add(amount.floor()?)
                .ok_or_else(v11_numeric)?;
            Ok(())
        }
        W15K3aActionV15::CancelTreasury { shares } => {
            if !is_board
                || node.kind != W15K3aNodeKindV15::Cancellation
                || !s.announcement_published
                || node.at.date > c.clocks.cancel_by
                || (c.purpose == W15K3aPurposeV15::CapitalReduction
                    && (!s.egm_resolved
                        || !s.csrc_filed
                        || !s.exchange_filed
                        || node.at.date <= c.clocks.creditor_notice_deadline
                        || node.at.date <= c.clocks.creditor_announcement_deadline))
                || s.creditor_choice.is_some_and(|x| {
                    matches!(
                        x,
                        W15K3aCreditorChoiceV15::DemandRepayment
                            | W15K3aCreditorChoiceV15::DemandGuarantee
                    ) && s.unresolved_claim_fen.numerator > 0
                })
                || s.cancelled_shares
                    .checked_add(*shares)
                    .is_none_or(|total| total > c.reduction_target_shares)
            {
                return Err(inst_action("treasury cancellation blocked"));
            }
            consume_treasury(s, *shares)?;
            s.cancelled_shares = s
                .cancelled_shares
                .checked_add(*shares)
                .ok_or_else(v11_numeric)?;
            Ok(())
        }
        W15K3aActionV15::OfferGuarantee { fen } => {
            if !is_board
                || node.kind != W15K3aNodeKindV15::Cancellation
                || *fen == 0
                || !s
                    .creditor_choice
                    .is_some_and(|x| x == W15K3aCreditorChoiceV15::DemandGuarantee)
            {
                return Err(inst_action("guarantee offer blocked"));
            }
            let amount = ExactRatio::integer(*fen);
            let source = s
                .cash_fen
                .get_mut(&c.actors.issuer)
                .ok_or_else(|| k3a_invalid("issuer cash account is missing"))?;
            *source = source
                .checked_sub(*fen)
                .ok_or_else(|| inst_action("unfunded guarantee escrow"))?;
            s.guarantee_fen = s.guarantee_fen.plus(&amount)?;
            s.unresolved_claim_fen = s.unresolved_claim_fen.minus(&amount)?;
            s.guarantee_escrow_fen = s.guarantee_escrow_fen.plus(&amount)?;
            s.guarantee_escrow = Some(W15K3aGuaranteeEscrowV15 {
                guarantor: c.actors.issuer.clone(),
                beneficiary: c.actors.creditor.clone(),
                locked_fen: s.guarantee_escrow_fen.clone(),
                released_fen: ExactRatio::integer(0),
                locked: true,
            });
            Ok(())
        }
        W15K3aActionV15::PayCreditor { fen } => {
            if !is_board || node.kind != W15K3aNodeKindV15::Settlement || *fen == 0 {
                return Err(inst_action("creditor settlement authority/clock"));
            }
            let amount = ExactRatio::integer(*fen);
            mutate_cash(s, &c.actors.issuer, &c.actors.creditor, &amount)?;
            s.creditor_paid_fen = s.creditor_paid_fen.plus(&amount)?;
            s.unresolved_claim_fen = s.unresolved_claim_fen.minus(&amount)?;
            Ok(())
        }
        W15K3aActionV15::VoteDownward { yes } => {
            if node.kind != W15K3aNodeKindV15::Vote
                || node.at < c.clocks.vote_at
                || actor == &c.actors.creditor
                || !c.actors.shareholders.contains_key(actor)
                || s.ballot_closed
                || s.ballots.contains_key(actor)
            {
                return Err(inst_action("shareholder ballot authority/clock"));
            }
            freeze_record(c, s);
            if s.cb_recused.contains(actor) {
                return Err(inst_action("CB holder is mandatorily recused"));
            }
            s.ballots.insert(actor.clone(), *yes);
            Ok(())
        }
        W15K3aActionV15::AdjustStrike { movement } => {
            if !is_board || node.kind != W15K3aNodeKindV15::Vote {
                return Err(inst_action("strike adjustment authority/clock"));
            }
            if s.cancelled_shares >= c.issued_shares && s.cancelled_shares > 0 {
                return Err(k3a_invalid("anti-dilution denominator is zero"));
            }
            let issued_after = c
                .issued_shares
                .checked_add(s.conversion_new_shares)
                .and_then(|x| x.checked_sub(s.cancelled_shares))
                .ok_or_else(v11_numeric)?;
            if issued_after == 0 {
                return Err(k3a_invalid("strike adjustment has no issued shares"));
            }
            let next = if s.cancelled_shares > 0 && s.cancelled_shares < c.issued_shares {
                // Mechanical anti-dilution at cancellation: P1 =
                // (P0*N0 - buyback consideration)/(N0-cancelled).
                let numerator = s
                    .strike_fen
                    .times(&ExactRatio::integer(u128::from(c.issued_shares)))?;
                if numerator
                    .checked_cmp(&ExactRatio::integer(s.buyback_paid_fen))?
                    .is_le()
                {
                    return Err(k3a_invalid("anti-dilution strike is non-positive"));
                }
                let numerator = numerator.minus(&ExactRatio::integer(s.buyback_paid_fen))?;
                let denominator = u128::from(c.issued_shares - s.cancelled_shares);
                let next = numerator.times(&ExactRatio::new(1, denominator)?)?;
                let direction = next.checked_cmp(&s.strike_fen)?;
                let correct = match movement {
                    W15K3aStrikeMoveV15::Downward => direction.is_lt(),
                    W15K3aStrikeMoveV15::Upward => direction.is_gt(),
                };
                if !correct {
                    return Err(inst_action("anti-dilution strike direction mismatch"));
                }
                next
            } else {
                if *movement != W15K3aStrikeMoveV15::Downward {
                    return Err(inst_action("upward reset requires a buyback cancellation"));
                }
                if !s.ballot_closed && node.at >= c.clocks.effective_at {
                    tally(c, s)?;
                }
                if !s.ballot_closed
                    || s.shareholder_attending == 0
                    || s.shareholder_yes.checked_mul(3).ok_or_else(v11_numeric)?
                        < s.shareholder_attending
                            .checked_mul(2)
                            .ok_or_else(v11_numeric)?
                {
                    return Err(inst_action("strike vote is not approved"));
                }
                let bps_floor = c
                    .balance_sheet_fen
                    .times(&ExactRatio::new(1, u128::from(issued_after))?)?;
                let floor = if c.terminal_share_mark_fen.checked_cmp(&bps_floor)?.is_ge() {
                    c.terminal_share_mark_fen.clone()
                } else {
                    bps_floor
                };
                if floor.numerator == 0 || floor.checked_cmp(&s.strike_fen)?.is_gt() {
                    return Err(inst_action("downward reset floor is above strike"));
                }
                floor
            };
            s.pending_strike_fen = Some(next);
            if node.at >= c.clocks.effective_at {
                s.strike_fen = s
                    .pending_strike_fen
                    .take()
                    .ok_or_else(|| k3a_invalid("pending strike disappeared"))?;
            }
            Ok(())
        }
        W15K3aActionV15::Convert {
            holder,
            units,
            source,
        } => {
            if node.kind != W15K3aNodeKindV15::Conversion
                || actor != holder
                || *units == 0
                || node.at < c.clocks.convert_open_at
                || node.at > c.clocks.last_convert_at
                || c.clocks
                    .call_cutoff_at
                    .as_ref()
                    .is_some_and(|cut| &node.at > cut)
                || !c.actors.cb_holders.contains_key(holder)
            {
                return Err(inst_action("conversion authority/clock"));
            }
            let key = holder.clone();
            let live = s
                .live_cb_units
                .get_mut(&key)
                .ok_or_else(|| inst_action("CB holder register missing"))?;
            *live = live
                .checked_sub(*units)
                .ok_or_else(|| inst_action("insufficient CB units"))?;
            s.converted_cb_units = s
                .converted_cb_units
                .checked_add(*units)
                .ok_or_else(v11_numeric)?;
            let principal = c
                .principal_per_cb_fen
                .times(&ExactRatio::integer(u128::from(*units)))?;
            let shares = principal
                .times(&ExactRatio::new(
                    s.strike_fen.denominator,
                    s.strike_fen.numerator,
                )?)?
                .floor()?;
            let shares = u64::try_from(shares).map_err(|_| v11_numeric())?;
            let share_cost = s
                .strike_fen
                .times(&ExactRatio::integer(u128::from(shares)))?;
            let rem_fen = principal.minus(&share_cost)?;
            if rem_fen.checked_cmp(&s.strike_fen)?.is_ge() {
                return Err(k3a_invalid("conversion residual exceeds one share"));
            }
            let (from_treasury, from_new) = match source {
                W15K3aConversionSourceV15::TreasuryFirst => {
                    let from_treasury = shares.min(s.treasury_shares);
                    (from_treasury, shares - from_treasury)
                }
                W15K3aConversionSourceV15::NewIssue => (0, shares),
            };
            consume_treasury(s, from_treasury)?;
            s.conversion_treasury_shares = s
                .conversion_treasury_shares
                .checked_add(from_treasury)
                .ok_or_else(v11_numeric)?;
            s.conversion_new_shares = s
                .conversion_new_shares
                .checked_add(from_new)
                .ok_or_else(v11_numeric)?;
            let entry = s.registered_shares.entry(holder.clone()).or_default();
            *entry = entry.checked_add(shares).ok_or_else(v11_numeric)?;
            s.conversion_delivered_shares = s
                .conversion_delivered_shares
                .checked_add(shares)
                .ok_or_else(v11_numeric)?;
            if rem_fen.numerator > 0 {
                let lieu = ratio_exact_value(&rem_fen)?;
                let remaining = cash_exact(s, &c.actors.issuer)?.checked_sub(&lieu)?;
                set_cash_exact(s, &c.actors.issuer, &remaining)?;
                let prior = s
                    .cash_residual_by_holder
                    .get(holder)
                    .cloned()
                    .unwrap_or(ExactValueV11::from_fen(0)?);
                s.cash_residual_by_holder
                    .insert(holder.clone(), prior.checked_add(&lieu)?);
            }
            Ok(())
        }
        W15K3aActionV15::EarlyRepay => {
            if !is_board
                || node.kind != W15K3aNodeKindV15::Settlement
                || node.at < c.clocks.settlement_at
            {
                return Err(inst_action("early repayment authority/clock"));
            }
            if s.unresolved_claim_fen.numerator > 0 {
                let amount = s.unresolved_claim_fen.clone();
                mutate_cash(s, &c.actors.issuer, &c.actors.creditor, &amount)?;
                s.creditor_paid_fen = s.creditor_paid_fen.plus(&amount)?;
                s.unresolved_claim_fen = ExactRatio::integer(0);
            }
            Ok(())
        }
    }
}

pub fn advance_w15_k3a(
    c: &W15K3aConfigV15,
    state: &W15K3aStateV15,
    node: &W15K3aNodeV15,
    choices: &BTreeMap<ActorIdV11, W15K3aActionV15>,
) -> Result<W15K3aStateV15, CbPricingError> {
    validate_w15_k3a_state(c, state)?;
    if state.last_at.as_ref().is_some_and(|at| at >= &node.at) {
        return Err(k3a_invalid("K3A node is not strictly chronological"));
    }
    let mut next = state.clone();
    if let Some(pending) = next.pending_strike_fen.clone()
        && node.at >= c.clocks.effective_at
    {
        next.strike_fen = pending;
        next.pending_strike_fen = None;
    }
    let mut seen = BTreeSet::new();
    for stage in &node.stages {
        if !seen.insert(stage.actor.clone()) {
            return Err(k3a_invalid("duplicate K3A stage actor"));
        }
        let action = choices
            .get(&stage.actor)
            .ok_or_else(|| k3a_invalid("missing K3A stage choice"))?;
        if !stage
            .actions
            .iter()
            .any(|(_, candidate)| candidate == action)
        {
            return Err(inst_action("choice is not in the stage menu"));
        }
        apply_k3a_action(c, &mut next, node, &stage.actor, action)?;
    }
    if node.at >= c.clocks.effective_at && !next.ballot_closed {
        tally(c, &mut next)?;
    }
    next.last_at = Some(node.at.clone());
    validate_w15_k3a_state(c, &next)?;
    Ok(next)
}

struct W15K3aGame<'a> {
    c: &'a W15K3aConfigV15,
    nodes: &'a [W15K3aNodeV15],
    initial: W15K3aStateV15,
    actors: Vec<ActorIdV11>,
}

impl V11Game for W15K3aGame<'_> {
    type State = W15K3aStateV15;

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
        let stage = &self.nodes[n].stages[k];
        (
            stage.actor_ref(),
            stage.actions.iter().map(|(id, _)| id.as_str()).collect(),
        )
    }

    fn enter(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        if n >= self.nodes.len() {
            return Err(k3a_invalid("K3A node out of range"));
        }
        if state
            .last_at
            .as_ref()
            .is_some_and(|at| at >= &self.nodes[n].at)
        {
            return Err(k3a_invalid("K3A predecessor chronology"));
        }
        let mut next = state.clone();
        if let Some(pending) = next.pending_strike_fen.clone()
            && self.nodes[n].at >= self.c.clocks.effective_at
        {
            next.strike_fen = pending;
            next.pending_strike_fen = None;
        }
        Ok(next)
    }

    fn action(
        &self,
        state: &Self::State,
        n: usize,
        k: usize,
        a: usize,
    ) -> Result<Self::State, CbPricingError> {
        let stage = &self.nodes[n].stages[k];
        let (_, action) = stage
            .actions
            .get(a)
            .ok_or_else(|| k3a_invalid("K3A action index"))?;
        let mut next = state.clone();
        apply_k3a_action(self.c, &mut next, &self.nodes[n], &stage.actor, action)?;
        Ok(next)
    }

    fn finish(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        let mut next = state.clone();
        if self.nodes[n].kind == W15K3aNodeKindV15::Vote
            && self.nodes[n].at >= self.c.clocks.effective_at
        {
            tally(self.c, &mut next)?;
        }
        next.last_at = Some(self.nodes[n].at.clone());
        validate_w15_k3a_state(self.c, &next)?;
        Ok(next)
    }

    fn terminal(&self, state: &Self::State, _n: usize) -> Result<V11Values, CbPricingError> {
        let shares_mark = ratio_exact_value(&self.c.terminal_share_mark_fen)?;
        let cb_mark = ratio_exact_value(&self.c.terminal_cb_mark_fen)?;
        let mut values = BTreeMap::new();
        for actor in &self.actors {
            let mut cash = ExactValueV11::from_fen(*state.cash_fen.get(actor).unwrap_or(&0))?;
            for residual in state
                .cash_residual_fen
                .get(actor)
                .into_iter()
                .chain(state.cash_residual_by_holder.get(actor))
            {
                cash = cash.checked_add(residual)?;
            }
            if actor == &self.c.actors.creditor {
                let claim = state.guarantee_fen.plus(&state.unresolved_claim_fen)?;
                cash = cash.checked_add(&ratio_exact_value(&claim)?)?;
            }
            if actor == &self.c.actors.issuer {
                cash = cash.checked_sub(&ratio_exact_value(&state.unresolved_claim_fen)?)?;
            }
            let shares = u128::from(*state.registered_shares.get(actor).unwrap_or(&0));
            let units = u128::from(*state.live_cb_units.get(actor).unwrap_or(&0));
            let share_value = shares_mark.checked_mul(&ExactValueV11::from_fen(shares)?)?;
            let cb_value = cb_mark.checked_mul(&ExactValueV11::from_fen(units)?)?;
            values.insert(
                actor.clone(),
                cash.checked_add(&share_value)?.checked_add(&cb_value)?,
            );
        }
        if !values.contains_key(&self.c.actors.creditor) {
            values.insert(
                self.c.actors.creditor.clone(),
                ratio_exact_value(&state.creditor_paid_fen)?,
            );
        }
        Ok(values)
    }

    fn actors(&self) -> Vec<ActorIdV11> {
        self.actors.clone()
    }
}

trait K3aStageActor {
    fn actor_ref(&self) -> &ActorIdV11;
}
impl K3aStageActor for W15K3aStageV15 {
    fn actor_ref(&self) -> &ActorIdV11 {
        &self.actor
    }
}

fn validate_nodes(c: &W15K3aConfigV15, nodes: &[W15K3aNodeV15]) -> Result<(), CbPricingError> {
    if nodes.is_empty() || nodes[0].at != c.clocks.resolution_at {
        return Err(k3a_invalid("K3A root must be the resolution instant"));
    }
    for pair in nodes.windows(2) {
        if pair[0].at >= pair[1].at {
            return Err(k3a_invalid("K3A nodes must be strictly chronological"));
        }
    }
    for node in nodes {
        inst_unique(node.stages.iter().map(|s| s.actor.0.as_str()))?;
        for stage in &node.stages {
            if stage.actions.is_empty() || stage.actions.iter().any(|(id, _)| id.is_empty()) {
                return Err(k3a_invalid("K3A stage menu is empty or unnamed"));
            }
            inst_unique(stage.actions.iter().map(|(id, _)| id.as_str()))?;
            if !stage
                .actions
                .windows(2)
                .all(|window| window[0].0 < window[1].0)
            {
                return Err(k3a_invalid(
                    "K3A action IDs must be strictly lexicographically sorted",
                ));
            }
        }
    }
    let actors = actor_union(
        c,
        &W15K3aStateV15 {
            last_at: None,
            cash_fen: c.initial_cash_fen.clone(),
            cash_residual_fen: BTreeMap::new(),
            live_cb_units: c.actors.cb_holders.clone(),
            retired_cb_units: 0,
            converted_cb_units: 0,
            registered_shares: c.initial_registered_shares.clone(),
            treasury_shares: sum_u64(c.initial_treasury_lots.values().copied())?,
            treasury_lots: c.initial_treasury_lots.clone(),
            cancelled_shares: 0,
            conversion_delivered_shares: 0,
            conversion_treasury_shares: 0,
            conversion_new_shares: 0,
            strike_fen: c.initial_strike_fen.clone(),
            pending_strike_fen: None,
            creditor_claim_fen: c.initial_creditor_claim_fen.clone(),
            creditor_paid_fen: ExactRatio::integer(0),
            guarantee_fen: ExactRatio::integer(0),
            unresolved_claim_fen: c.initial_creditor_claim_fen.clone(),
            guarantee_escrow_fen: ExactRatio::integer(0),
            guarantee_escrow: None,
            notice_sent: false,
            announcement_published: false,
            egm_resolved: false,
            csrc_filed: false,
            exchange_filed: false,
            shareholder_yes: 0,
            shareholder_attending: 0,
            cb_recused: BTreeSet::new(),
            record_shareholders: BTreeMap::new(),
            record_cb_holders: BTreeMap::new(),
            ballots: BTreeMap::new(),
            ballot_closed: false,
            creditor_choice: None,
            buyback_paid_fen: 0,
            cash_residual_by_holder: BTreeMap::new(),
        },
        nodes,
    );
    if actors.is_empty() {
        return Err(k3a_invalid("K3A actor union is empty"));
    }
    Ok(())
}

pub fn solve_w15_k3a(
    c: &W15K3aConfigV15,
    initial: &W15K3aStateV15,
    nodes: &[W15K3aNodeV15],
) -> Result<ExactGameResultV11, CbPricingError> {
    validate_w15_k3a_config(c)?;
    validate_w15_k3a_state(c, initial)?;
    validate_nodes(c, nodes)?;
    let actors = actor_union(c, initial, nodes)
        .into_iter()
        .collect::<Vec<_>>();
    let game = W15K3aGame {
        c,
        nodes,
        initial: initial.clone(),
        actors,
    };
    v11_solve(&game, &c.limits, c.max_actions_per_stage)
}

pub fn verify_w15_k3a_deviation(
    c: &W15K3aConfigV15,
    initial: &W15K3aStateV15,
    nodes: &[W15K3aNodeV15],
    profile: &ExactProfileV11,
) -> Result<W15K3aDeviationReportV15, CbPricingError> {
    validate_w15_k3a_config(c)?;
    validate_w15_k3a_state(c, initial)?;
    validate_nodes(c, nodes)?;
    let actors = actor_union(c, initial, nodes)
        .into_iter()
        .collect::<Vec<_>>();
    if actors.is_empty() {
        return Err(k3a_invalid("K3A actor union is empty"));
    }
    let mut limits = c.limits.clone();
    limits.scope = CertificateScopeV11::RootAndEveryFeasibleSubgame;
    limits.epsilon_fen = ExactRatio::integer(0);
    let game = W15K3aGame {
        c,
        nodes,
        initial: initial.clone(),
        actors: actors.clone(),
    };
    let certificate = v11_verify(&game, &limits, c.max_actions_per_stage, profile)?;
    if !matches!(certificate.coverage, ExactCoverageV11::Complete)
        || !matches!(
            certificate.scope,
            CertificateScopeV11::RootAndEveryFeasibleSubgame
        )
        || certificate.epsilon_equilibrium != Some(true)
    {
        return Err(k3a_invalid("K3A deviation certificate is incomplete"));
    }
    let mut max_gain = ExactRatio::integer(0);
    for deviation in &certificate.actors {
        if v11_ratio_cmp(&deviation.max_subgame_gain_fen, &max_gain)?.is_gt() {
            max_gain = deviation.max_subgame_gain_fen.clone();
        }
    }
    if max_gain != ExactRatio::integer(0) {
        return Err(k3a_invalid(
            "K3A profile has a positive unilateral deviation",
        ));
    }
    Ok(W15K3aDeviationReportV15 {
        certificate,
        max_unilateral_deviation_fen: max_gain,
    })
}

pub fn solve_w15_k3a_v15(
    c: &W15K3aConfigV15,
    initial: &W15K3aStateV15,
    nodes: &[W15K3aNodeV15],
) -> Result<ExactGameResultV11, CbPricingError> {
    solve_w15_k3a(c, initial, nodes)
}

pub fn verify_w15_k3a_deviation_v15(
    c: &W15K3aConfigV15,
    initial: &W15K3aStateV15,
    nodes: &[W15K3aNodeV15],
    profile: &ExactProfileV11,
) -> Result<W15K3aDeviationReportV15, CbPricingError> {
    verify_w15_k3a_deviation(c, initial, nodes, profile)
}
