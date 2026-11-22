//! Actual performance is distinct from a confirmed promise or conditional haircut.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReorgExecutionRegimeV12 {
    GeneralEbl2018,
    ListedEbl2018And2025,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReorgExecutionPhaseV12 {
    Confirmed,
    Performing,
    ModificationRequested,
    ModificationPermitted,
    ReplacementVoting,
    ReplacementConfirmed,
    FailedByCourt,
    Liquidating,
    Completed,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionClaimV12 {
    pub claim_id: String,
    pub creditor: ActorIdV11,
    pub debtor_id: String,
    pub class: ReorgClassV11,
    pub admitted_fen: Fen,
    pub cash_satisfied_fen: Fen,
    pub noncash_satisfied_fen: Fen,
    pub discharged_fen: Fen,
    pub restorable_fen: Fen,
    pub promised_fen: Fen,
    pub unpaid_promise_fen: Fen,
    pub conditional_reduction_fen: Fen,
    /// Same-rank original participation basis, excluding separate security receipts.
    pub catch_up_basis_fen: Fen,
    pub catch_up_received_fen: Fen,
    pub deficiency_to_ordinary: bool,
    pub voting_eligible: bool,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionCashV12 {
    pub actors: BTreeMap<ActorIdV11, Fen>,
    pub operating: BTreeMap<PropertyDomainV11, Fen>,
    pub trusts: BTreeMap<String, Fen>,
    pub escrow: BTreeMap<(String, ActorIdV11), Fen>,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionAssetV12 {
    pub asset_id: String,
    pub domain: PropertyDomainV11,
    pub residual_owner: ActorIdV11,
    pub gross_fen: Fen,
    pub costs_fen: Fen,
    pub rank_groups: Vec<Vec<String>>,
    pub realized: bool,
    pub secured_paid_fen: Fen,
    pub residual_transferred_fen: Fen,
    pub remaining_proceeds_fen: Fen,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionInstallmentV12 {
    pub obligation_id: String,
    pub version: String,
    /// Estate operating account or an explicitly funded security trust.
    pub payer: PropertyDomainV11,
    /// Empty only for an identified administrative-cost recipient.
    pub claim_id: String,
    pub beneficiary_actor: Option<ActorIdV11>,
    pub cash_fen: Fen,
    pub due_at: InstitutionalInstant,
    pub cure_through: Date,
    pub predecessors: Vec<String>,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionEquityLotV12 {
    pub lot_id: String,
    pub owner: ActorIdV11,
    pub units: u64,
    pub retained: bool,
    pub claim_id: Option<String>,
    pub satisfaction_credit_fen: Fen,
    pub subscription_required_fen: Fen,
    pub registration_at: InstitutionalInstant,
    pub locked_through: Date,
    pub transferable_from: Date,
    pub registered: bool,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionSecurityV12 {
    pub security_id: String,
    pub provider: ActorIdV11,
    pub trustee: ActorIdV11,
    pub beneficiary_claim_ids: Vec<String>,
    pub obligation_ids: Vec<String>,
    pub property_ids: Vec<String>,
    pub required_cash_fen: Fen,
    pub posted_cash_fen: Fen,
    pub paid_cash_fen: Fen,
    pub released_cash_fen: Fen,
    pub perfection_at: InstitutionalInstant,
    pub perfected: bool,
    pub judicially_blocked: bool,
    pub survives_failure: bool,
    /// Original third-party security is not released by the debtor's plan haircut.
    pub secures_original_claim: bool,
    pub release_consented: bool,
    /// A pre-resolved substitution must be funded/perfected before release.
    pub permitted_substitute: Option<String>,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionModificationV12 {
    pub old_version: String,
    pub new_version: String,
    pub applicant: ActorIdV11,
    pub exceptional_ground: bool,
    pub authority_id: String,
    pub meeting_at: InstitutionalInstant,
    pub affected_classes: BTreeSet<ReorgClassV11>,
    pub installments: Vec<ReorgExecutionInstallmentV12>,
    pub equity_lots: Vec<ReorgExecutionEquityLotV12>,
    pub equity_value_fen: ExactRatio,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionVoteRecordV12 {
    pub version: String,
    pub permission_meeting: bool,
    pub completed: bool,
    pub claims: BTreeMap<(ReorgClassV11, ActorIdV11), Fen>,
    pub ballots: Vec<ReorgBallotV11>,
    pub recused_equity: BTreeSet<ActorIdV11>,
    pub prior_approvals: BTreeMap<ReorgClassV11, bool>,
}
#[derive(Clone, Debug)]
pub enum ReorgExecutionCourtEventV12 {
    PermitModification {
        version: String,
        at: InstitutionalInstant,
        authority_id: String,
    },
    ApproveReplacement {
        version: String,
        at: InstitutionalInstant,
        authority_id: String,
        protected_floors_satisfied: bool,
    },
    RejectModification {
        version: String,
        at: InstitutionalInstant,
        authority_id: String,
    },
    TerminateExecutionAndDeclareBankruptcy {
        version: String,
        at: InstitutionalInstant,
        authority_id: String,
    },
}
#[derive(Clone, Debug)]
pub enum ReorgExecutionActionV12 {
    Wait,
    FundInvestment,
    DeclineOptionalInvestment,
    Perform {
        obligation_id: String,
    },
    RegisterEquity {
        lot_id: String,
    },
    PostSecurity {
        security_id: String,
    },
    ConsentRelease {
        security_id: String,
        approve: bool,
    },
    ReleaseSecurity {
        security_id: String,
    },
    ProposeModification {
        version: String,
    },
    ApplyModification,
    Vote {
        class: ReorgClassV11,
        attends: bool,
        yes: bool,
    },
    RequestTermination,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionStageV12 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, ReorgExecutionActionV12)>,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionNodeV12 {
    pub at: InstitutionalInstant,
    pub phase: ReorgExecutionPhaseV12,
    pub cash_open: bool,
    pub securities_open: bool,
    pub realize_assets: Vec<String>,
    pub court: Option<ReorgExecutionCourtEventV12>,
    pub complete_if_performed: bool,
    pub operating_conditions_met: bool,
    pub stages: Vec<ReorgExecutionStageV12>,
    pub successors: Vec<ExactEdgeV11>,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionStateV12 {
    pub last_at: Option<InstitutionalInstant>,
    pub phase: ReorgExecutionPhaseV12,
    pub confirmed_plan_id: String,
    pub active_version: String,
    pub cash: ReorgExecutionCashV12,
    pub claims: Vec<ReorgExecutionClaimV12>,
    pub assets: Vec<ReorgExecutionAssetV12>,
    pub installments: Vec<ReorgExecutionInstallmentV12>,
    pub performed: BTreeSet<String>,
    pub equity_lots: Vec<ReorgExecutionEquityLotV12>,
    pub securities: Vec<ReorgExecutionSecurityV12>,
    pub investment_funded_fen: BTreeMap<ActorIdV11, Fen>,
    pub modification_used: bool,
    pub proposed_version: Option<String>,
    pub application_at: Option<InstitutionalInstant>,
    pub permission_at: Option<InstitutionalInstant>,
    pub votes: Vec<ReorgExecutionVoteRecordV12>,
    pub termination_requested: bool,
    pub liquidation_complete: bool,
    pub equity_value_fen: ExactRatio,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionConfigV12 {
    pub base: ReorgConfigV11,
    pub confirmed_plan_id: String,
    pub regime: ReorgExecutionRegimeV12,
    pub installments: Vec<ReorgExecutionInstallmentV12>,
    pub equity_lots: Vec<ReorgExecutionEquityLotV12>,
    /// Explicit per-asset checkpoint evidence; never reconstructed from pooled cash.
    pub assets: Vec<ReorgExecutionAssetV12>,
    pub securities: Vec<ReorgExecutionSecurityV12>,
    pub modifications: Vec<ReorgExecutionModificationV12>,
    pub optional_investment: bool,
    pub performance_actors: BTreeMap<String, ActorIdV11>,
    pub listed_reference_price_fen: Option<ExactRatio>,
    pub listed_subscription_price_fen: Option<ExactRatio>,
    pub listed_reserve_units: Option<u64>,
    pub listed_original_shares: Option<u64>,
    pub listed_control_actors: BTreeSet<ActorIdV11>,
    pub equity_recused: BTreeSet<ActorIdV11>,
    pub actors: Vec<ActorIdV11>,
    pub cost_recipient: ActorIdV11,
    pub max_histories: usize,
    pub max_actions_per_stage: usize,
    pub max_depth: usize,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionTransitionV12 {
    pub state: ReorgExecutionStateV12,
    pub paid_fen_by_claim: BTreeMap<String, Fen>,
    pub reinstated_fen_by_claim: BTreeMap<String, Fen>,
    pub class_passes: BTreeMap<ReorgClassV11, bool>,
    pub cash_residual_fen: i128,
    pub claim_residual_fen: i128,
    pub asset_residual_fen: i128,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionWaterfallV12 {
    pub state: ReorgExecutionStateV12,
    pub security_paid_fen: BTreeMap<String, Fen>,
    pub estate_paid_fen: BTreeMap<String, Fen>,
    pub catch_up_targets_fen: BTreeMap<String, ExactRatio>,
    pub remaining_debt_fen: BTreeMap<String, Fen>,
    pub cash_residual_fen: i128,
    pub recovery_residual_fen: i128,
}
fn total(s: &ReorgExecutionStateV12) -> Result<Fen, CbPricingError> {
    v11_sum(
        s.cash
            .actors
            .values()
            .copied()
            .chain(s.cash.operating.values().copied())
            .chain(s.cash.trusts.values().copied())
            .chain(s.cash.escrow.values().copied())
            .chain(s.assets.iter().map(|a| a.remaining_proceeds_fen)),
    )
}
fn estate(cfg: &ReorgExecutionConfigV12) -> PropertyDomainV11 {
    PropertyDomainV11::DebtorEstate(cfg.base.debtor_id.clone())
}
fn plan(cfg: &ReorgExecutionConfigV12) -> Result<&ReorgPlanV11, CbPricingError> {
    cfg.base
        .plans
        .iter()
        .find(|p| p.plan_id == cfg.confirmed_plan_id)
        .ok_or_else(|| invalid("unknown confirmed execution plan"))
}
fn claim_index(s: &ReorgExecutionStateV12, id: &str) -> Result<usize, CbPricingError> {
    s.claims
        .iter()
        .position(|c| c.claim_id == id)
        .ok_or_else(|| invalid("unknown execution claim"))
}
fn credit(s: &mut ReorgExecutionStateV12, a: &ActorIdV11, q: Fen) -> Result<(), CbPricingError> {
    let cash = s
        .cash
        .actors
        .get_mut(a)
        .ok_or_else(|| invalid("unknown execution cash actor"))?;
    *cash = v11_add(*cash, q)?;
    Ok(())
}
fn debit(s: &mut ReorgExecutionStateV12, a: &ActorIdV11, q: Fen) -> Result<(), CbPricingError> {
    let cash = s
        .cash
        .actors
        .get_mut(a)
        .ok_or_else(|| invalid("unknown execution cash actor"))?;
    if *cash < q {
        return Err(inst_action("unfunded execution contribution"));
    }
    *cash -= q;
    Ok(())
}
fn account<'a>(s: &'a mut ReorgExecutionStateV12, p: &PropertyDomainV11) -> &'a mut Fen {
    match p {
        PropertyDomainV11::DebtorEstate(_) => s.cash.operating.entry(p.clone()).or_default(),
        PropertyDomainV11::EbTrust(id) => s.cash.trusts.entry(id.clone()).or_default(),
    }
}
fn residuals(s: &ReorgExecutionStateV12) -> Result<(i128, i128), CbPricingError> {
    let mut claim = 0i128;
    let mut asset = 0i128;
    for c in &s.claims {
        claim = claim
            .checked_add(inst_balance(
                &[c.admitted_fen],
                &[
                    c.cash_satisfied_fen,
                    c.noncash_satisfied_fen,
                    c.discharged_fen,
                    c.restorable_fen,
                ],
            )?)
            .ok_or_else(v11_numeric)?;
    }
    for a in s.assets.iter().filter(|a| a.realized) {
        asset = asset
            .checked_add(inst_balance(
                &[a.gross_fen],
                &[
                    a.costs_fen,
                    a.secured_paid_fen,
                    a.residual_transferred_fen,
                    a.remaining_proceeds_fen,
                ],
            )?)
            .ok_or_else(v11_numeric)?;
    }
    Ok((claim, asset))
}
fn validate(
    cfg: &ReorgExecutionConfigV12,
    s: &ReorgExecutionStateV12,
) -> Result<(), CbPricingError> {
    let p = plan(cfg)?;
    if s.confirmed_plan_id != cfg.confirmed_plan_id
        || !s.cash.actors.contains_key(&cfg.cost_recipient)
    {
        return Err(invalid("execution confirmation/cost identity mismatch"));
    }
    inst_unique(cfg.actors.iter().map(|a| a.0.as_str()))?;
    inst_unique(s.claims.iter().map(|c| c.claim_id.as_str()))?;
    inst_unique(s.assets.iter().map(|c| c.asset_id.as_str()))?;
    inst_unique(s.installments.iter().map(|c| c.obligation_id.as_str()))?;
    inst_unique(s.equity_lots.iter().map(|c| c.lot_id.as_str()))?;
    inst_unique(s.securities.iter().map(|c| c.security_id.as_str()))?;
    inst_unique(cfg.modifications.iter().map(|c| c.new_version.as_str()))?;
    if s.claims.len() != cfg.base.initial.claims.len() {
        return Err(invalid("lost original execution claim"));
    }
    for c in &s.claims {
        let old = cfg
            .base
            .initial
            .claims
            .iter()
            .find(|o| o.claim_id == c.claim_id)
            .ok_or_else(|| invalid("invented claim"))?;
        if c.admitted_fen != old.admitted_fen
            || c.creditor != old.creditor
            || c.debtor_id != old.debtor_id
            || c.class != old.class
            || c.catch_up_received_fen > c.catch_up_basis_fen
            || c.cash_satisfied_fen
                .checked_add(c.noncash_satisfied_fen)
                .and_then(|paid| paid.checked_sub(c.catch_up_received_fen))
                .and_then(|separate| c.admitted_fen.checked_sub(separate))
                != Some(c.catch_up_basis_fen)
            || c.conditional_reduction_fen > c.restorable_fen
            || (s.phase != ReorgExecutionPhaseV12::Completed && c.discharged_fen > 0)
            || inst_balance(
                &[c.admitted_fen],
                &[
                    c.cash_satisfied_fen,
                    c.noncash_satisfied_fen,
                    c.discharged_fen,
                    c.restorable_fen,
                ],
            )? != 0
        {
            return Err(invalid("original claim/performance decomposition mismatch"));
        }
    }
    if s.assets.len() != cfg.assets.len() || s.securities.len() != cfg.securities.len() {
        return Err(invalid("missing property/security checkpoint ledger"));
    }
    let replacement = if s.active_version == p.plan_id {
        None
    } else {
        let m = cfg
            .modifications
            .iter()
            .find(|m| m.new_version == s.active_version && m.old_version == p.plan_id)
            .ok_or_else(|| invalid("unknown active replacement lineage"))?;
        if m.affected_classes.is_empty()
            && m.installments.iter().any(|replacement| {
                cfg.installments.iter().any(|original| {
                    original.claim_id == replacement.claim_id
                        && (original.due_at != replacement.due_at
                            || original.cure_through != replacement.cure_through)
                })
            })
        {
            return Err(invalid(
                "intermediate installment delay requires affected creditor class",
            ));
        }
        let vote = s
            .votes
            .iter()
            .find(|r| r.version == m.new_version && !r.permission_meeting)
            .ok_or_else(|| invalid("replacement lacks approval vote evidence"))?;
        if !s.modification_used
            || s.proposed_version.as_ref() != Some(&m.new_version)
            || s.application_at.is_none()
            || s.permission_at.is_none()
            || s.application_at > s.permission_at
            || s.permission_at > s.last_at
            || m.affected_classes
                .iter()
                .any(|c| passes(cfg, vote).ok().and_then(|p| p.get(c).copied()) != Some(true))
            || s.equity_value_fen.checked()? != m.equity_value_fen.checked()?
        {
            return Err(invalid("unapproved active replacement checkpoint"));
        }
        Some(m)
    };
    let expected = cfg
        .installments
        .iter()
        .filter(|o| replacement.is_none() || s.performed.contains(&o.obligation_id))
        .chain(replacement.into_iter().flat_map(|m| m.installments.iter()))
        .collect::<Vec<_>>();
    inst_unique(expected.iter().map(|o| o.obligation_id.as_str()))?;
    if expected.len() != s.installments.len()
        || expected.iter().any(|o| {
            !s.installments
                .iter()
                .any(|x| x.obligation_id == o.obligation_id)
        })
    {
        return Err(invalid("incomplete active execution obligations"));
    }
    let lots = cfg
        .equity_lots
        .iter()
        .filter(|l| {
            replacement.is_none()
                || l.registered
                || s.equity_lots
                    .iter()
                    .any(|x| x.lot_id == l.lot_id && x.registered)
        })
        .chain(replacement.into_iter().flat_map(|m| m.equity_lots.iter()))
        .collect::<Vec<_>>();
    inst_unique(lots.iter().map(|l| l.lot_id.as_str()))?;
    if lots.len() != s.equity_lots.len()
        || lots
            .iter()
            .any(|l| !s.equity_lots.iter().any(|x| x.lot_id == l.lot_id))
    {
        return Err(invalid("incomplete active execution equity"));
    }
    for o in &s.installments {
        if o.claim_id.is_empty() {
            if o.beneficiary_actor.as_ref() != Some(&cfg.cost_recipient) || o.payer != estate(cfg) {
                return Err(invalid("unbound administrative installment"));
            }
        } else {
            claim_index(s, &o.claim_id)?;
            if o.beneficiary_actor.is_some() {
                return Err(invalid("ambiguous installment beneficiary"));
            }
        }
        let known = expected.iter().any(|base| {
            base.obligation_id == o.obligation_id
                && base.version == o.version
                && base.claim_id == o.claim_id
                && base.beneficiary_actor == o.beneficiary_actor
                && base.cash_fen == o.cash_fen
                && base.payer == o.payer
                && base.due_at == o.due_at
                && base.cure_through == o.cure_through
                && base.predecessors == o.predecessors
        });
        if !known || o.cure_through < o.due_at.date {
            return Err(invalid("unbound execution installment"));
        }
    }
    if s.performed
        .iter()
        .any(|id| !s.installments.iter().any(|o| &o.obligation_id == id))
    {
        return Err(invalid("unknown performed obligation"));
    }
    for a in &s.assets {
        let old = cfg
            .assets
            .iter()
            .find(|o| o.asset_id == a.asset_id)
            .ok_or_else(|| invalid("unknown asset ledger"))?;
        if a.gross_fen != old.gross_fen
            || a.costs_fen != old.costs_fen
            || a.domain != old.domain
            || a.rank_groups != old.rank_groups
            || a.residual_owner != old.residual_owner
            || a.costs_fen > a.gross_fen
            || (!a.realized
                && (a.remaining_proceeds_fen > 0
                    || a.secured_paid_fen > 0
                    || a.residual_transferred_fen > 0))
            || (a.realized
                && inst_balance(
                    &[a.gross_fen],
                    &[
                        a.costs_fen,
                        a.secured_paid_fen,
                        a.residual_transferred_fen,
                        a.remaining_proceeds_fen,
                    ],
                )? != 0)
        {
            return Err(invalid("asset proceeds ledger mismatch"));
        }
        for ids in &a.rank_groups {
            inst_unique(ids.iter().map(String::as_str))?;
            for id in ids {
                claim_index(s, id)?;
            }
        }
    }
    let mut pledged = BTreeSet::new();
    for sec in &s.securities {
        let old = cfg
            .securities
            .iter()
            .find(|x| x.security_id == sec.security_id)
            .ok_or_else(|| invalid("unknown security agreement"))?;
        if sec.provider != old.provider
            || sec.trustee != old.trustee
            || sec.beneficiary_claim_ids != old.beneficiary_claim_ids
            || sec.obligation_ids != old.obligation_ids
            || sec.property_ids != old.property_ids
            || sec.required_cash_fen != old.required_cash_fen
            || sec.perfection_at != old.perfection_at
            || sec.judicially_blocked != old.judicially_blocked
            || sec.survives_failure != old.survives_failure
            || sec.secures_original_claim != old.secures_original_claim
            || sec.permitted_substitute != old.permitted_substitute
        {
            return Err(invalid("mutated security agreement"));
        }
        if sec.permitted_substitute.as_deref() == Some(sec.security_id.as_str()) {
            return Err(invalid("security cannot substitute for itself"));
        }
        if !s.cash.actors.contains_key(&sec.provider)
            || !s.cash.actors.contains_key(&sec.trustee)
            || !sec.survives_failure
            || sec.posted_cash_fen > sec.required_cash_fen
            || v11_add(sec.paid_cash_fen, sec.released_cash_fen)? > sec.posted_cash_fen
            || s.cash.trusts.get(&sec.security_id).copied().unwrap_or(0)
                != sec.posted_cash_fen - sec.paid_cash_fen - sec.released_cash_fen
        {
            return Err(invalid("unfunded/non-surviving execution security"));
        }
        for id in &sec.property_ids {
            if !pledged.insert(id) || !s.assets.iter().any(|a| &a.asset_id == id) {
                return Err(invalid("duplicate/missing exclusive security property"));
            }
        }
        for id in &sec.beneficiary_claim_ids {
            claim_index(s, id)?;
        }
        inst_unique(sec.beneficiary_claim_ids.iter().map(String::as_str))?;
    }
    for l in &s.equity_lots {
        let known = lots.iter().any(|old| {
            old.lot_id == l.lot_id
                && old.owner == l.owner
                && old.units == l.units
                && old.retained == l.retained
                && old.claim_id == l.claim_id
                && old.satisfaction_credit_fen == l.satisfaction_credit_fen
                && old.subscription_required_fen == l.subscription_required_fen
                && old.registration_at == l.registration_at
                && old.locked_through == l.locked_through
                && old.transferable_from == l.transferable_from
        });
        if !known {
            return Err(invalid("unbound execution equity lot"));
        }
        if !s.cash.actors.contains_key(&l.owner)
            || l.transferable_from <= l.locked_through
            || l.locked_through < l.registration_at.date
            || (l.claim_id.is_none() && l.satisfaction_credit_fen > 0)
            || (l.registered
                && !l.retained
                && l.subscription_required_fen
                    > s.investment_funded_fen.get(&l.owner).copied().unwrap_or(0))
        {
            return Err(invalid("invalid execution cap table/funding/lock"));
        }
    }
    if cfg.regime == ReorgExecutionRegimeV12::ListedEbl2018And2025 {
        let reference = cfg
            .listed_reference_price_fen
            .as_ref()
            .ok_or_else(|| v11_tail("missing listed reference price"))?;
        let subscription = cfg
            .listed_subscription_price_fen
            .as_ref()
            .ok_or_else(|| v11_tail("missing listed subscription price"))?;
        let reserve = v11_sum(
            s.equity_lots
                .iter()
                .filter(|l| !l.retained)
                .map(|l| u128::from(l.units)),
        )?;
        if reference.numerator == 0
            || subscription.numerator == 0
            || v11_ratio_cmp(subscription, &reference.times(&ExactRatio::new(1, 2)?)?)?.is_lt()
            || cfg
                .listed_reserve_units
                .is_none_or(|q| reserve > u128::from(q))
        {
            return Err(invalid("unresolved listed price/reserve constraints"));
        }
        let original = cfg
            .listed_original_shares
            .ok_or_else(|| v11_tail("missing listed original share basis"))?;
        if v11_unsigned_cmp(reserve, u128::from(original), 3, 2)?.is_gt() {
            return Err(invalid(
                "listed reserve capitalization exceeds fifteen per ten",
            ));
        }
        let investor_units = v11_sum(
            s.equity_lots
                .iter()
                .filter(|l| !l.retained && l.claim_id.is_none())
                .map(|l| u128::from(l.units)),
        )?;
        if investor_units > 0
            && v11_ratio_cmp(
                &ExactRatio::new(p.new_money_fen, investor_units)?,
                subscription,
            )?
            .is_ne()
        {
            return Err(invalid(
                "listed subscription price disagrees with actual consideration",
            ));
        }
        for l in &s.equity_lots {
            let controlling = cfg.listed_control_actors.contains(&l.owner);
            if !controlling && (l.retained || l.claim_id.is_some()) {
                continue;
            }
            let months = if controlling { 36 } else { 12 };
            let start = if l.retained {
                cfg.base
                    .initial
                    .last_processed
                    .as_ref()
                    .ok_or_else(|| v11_tail("missing confirmation lock date"))?
                    .date
            } else {
                l.registration_at.date
            };
            if l.locked_through < start.add_months(months, false) {
                return Err(invalid("listed investor/control lock too short"));
            }
        }
    }
    for c in &s.claims {
        let fixed_credit = v11_sum(
            s.equity_lots
                .iter()
                .filter(|l| l.registered && l.claim_id.as_ref() == Some(&c.claim_id))
                .map(|l| l.satisfaction_credit_fen),
        )?;
        let performed_cash = v11_sum(
            s.installments
                .iter()
                .filter(|o| o.claim_id == c.claim_id && s.performed.contains(&o.obligation_id))
                .map(|o| o.cash_fen),
        )?;
        if fixed_credit != c.noncash_satisfied_fen || performed_cash > c.cash_satisfied_fen {
            return Err(invalid("checkpoint lacks actual cash/noncash performance"));
        }
    }
    if s.phase == ReorgExecutionPhaseV12::Completed
        && (s
            .installments
            .iter()
            .any(|o| !s.performed.contains(&o.obligation_id))
            || s.equity_lots.iter().any(|l| !l.registered)
            || s.claims
                .iter()
                .any(|c| c.restorable_fen > 0 || c.unpaid_promise_fen > 0)
            || s.investment_funded_fen
                .get(&p.investor)
                .copied()
                .unwrap_or(0)
                < p.new_money_fen)
    {
        return Err(invalid(
            "completion checkpoint lacks actual plan performance",
        ));
    }
    if s.active_version == p.plan_id
        && s.equity_value_fen.checked()? != p.post_plan_equity_value_fen.checked()?
    {
        return Err(invalid("unbound execution equity valuation"));
    }
    residuals(s)?;
    total(s)?;
    Ok(())
}
pub fn import_confirmed_reorg_execution_state_v12(
    cfg: &ReorgExecutionConfigV12,
    confirmed: &ReorgStateV11,
) -> Result<ReorgExecutionStateV12, CbPricingError> {
    import_execution(cfg, confirmed, &[])
}
fn import_execution(
    cfg: &ReorgExecutionConfigV12,
    confirmed: &ReorgStateV11,
    splits: &[ReorgPriorReceiptSplitV12],
) -> Result<ReorgExecutionStateV12, CbPricingError> {
    reorg_validate(&cfg.base, confirmed)?;
    if confirmed.confirmed_plan_id.as_deref() != Some(cfg.confirmed_plan_id.as_str())
        || !matches!(confirmed.phase, ReorgPhaseV11::CourtDecision)
        || confirmed.last_processed.is_none()
        || confirmed
            .selected_plan_id
            .as_ref()
            .is_some_and(|id| id != &cfg.confirmed_plan_id)
        || !confirmed.issued_equity_units.is_empty()
        || confirmed.extinguished_fen_by_claim.values().any(|q| *q > 0)
    {
        return Err(invalid(
            "import requires confirmed, not atomically executed V11 evidence",
        ));
    }
    let p = plan(cfg)?;
    if cfg.equity_lots.iter().any(|l| l.registered && !l.retained) {
        return Err(invalid(
            "unexecuted V11 import lacks new plan-title performance evidence",
        ));
    }
    if v11_sum(
        cfg.installments
            .iter()
            .filter(|o| o.beneficiary_actor.is_some())
            .map(|o| o.cash_fen),
    )? != p.administrative_cost_fen
    {
        return Err(invalid("execution schedule omits administrative costs"));
    }
    for d in &p.distributions {
        let cash = v11_sum(
            cfg.installments
                .iter()
                .filter(|o| o.claim_id == d.claim_id)
                .map(|o| o.cash_fen),
        )?;
        let units = v11_sum(
            cfg.equity_lots
                .iter()
                .filter(|l| l.claim_id.as_ref() == Some(&d.claim_id))
                .map(|l| u128::from(l.units)),
        )?;
        if cash != d.cash_fen || units != u128::from(d.new_equity_units) {
            return Err(invalid(
                "execution schedule does not implement confirmed distributions",
            ));
        }
    }
    if v11_sum(
        cfg.equity_lots
            .iter()
            .filter(|l| l.retained)
            .map(|l| u128::from(l.units)),
    )? != u128::from(p.retained_equity_units)
        || v11_sum(
            cfg.equity_lots
                .iter()
                .filter(|l| !l.retained && l.claim_id.is_none())
                .map(|l| u128::from(l.units)),
        )? != u128::from(p.investor_equity_units)
    {
        return Err(invalid(
            "execution subscription/retained cap table mismatch",
        ));
    }
    for o in &cfg.installments {
        if o.version != p.plan_id
            || (!o.claim_id.is_empty() && !p.distributions.iter().any(|d| d.claim_id == o.claim_id))
        {
            return Err(invalid("extra/unapproved execution obligation"));
        }
    }
    for l in &cfg.equity_lots {
        let owner = if let Some(id) = &l.claim_id {
            if l.retained || !p.distributions.iter().any(|d| &d.claim_id == id) {
                return Err(invalid("extra/unapproved claim equity"));
            }
            &confirmed
                .claims
                .iter()
                .find(|c| &c.claim_id == id)
                .ok_or_else(|| invalid("unknown equity claim"))?
                .creditor
        } else if l.retained {
            &cfg.base.proposer
        } else {
            &p.investor
        };
        if &l.owner != owner {
            return Err(invalid("execution equity beneficiary mismatch"));
        }
    }
    inst_unique(splits.iter().map(|x| x.claim_id.as_str()))?;
    if splits
        .iter()
        .any(|x| !confirmed.claims.iter().any(|c| c.claim_id == x.claim_id))
    {
        return Err(invalid("unknown prior-receipt split"));
    }
    let mut claims = vec![];
    for c in &confirmed.claims {
        let promise = v11_add(
            p.distributions
                .iter()
                .find(|d| d.claim_id == c.claim_id)
                .map_or(0, |d| d.cash_fen),
            v11_sum(
                cfg.equity_lots
                    .iter()
                    .filter(|l| l.claim_id.as_ref() == Some(&c.claim_id))
                    .map(|l| l.satisfaction_credit_fen),
            )?,
        )?;
        let remaining = v11_sub(c.admitted_fen, c.prior_recovered_fen)?;
        if promise > remaining {
            return Err(invalid("promise exceeds original remaining claim"));
        }
        let evidence = cfg
            .assets
            .iter()
            .filter(|a| a.realized && c.collateral_asset_ids.contains(&a.asset_id))
            .try_fold(0, |sum, a| {
                if a.secured_paid_fen > 0
                    && a.rank_groups.iter().flatten().any(|id| id != &c.claim_id)
                {
                    return Err(invalid("ambiguous per-claim collateral receipts"));
                }
                v11_add(sum, a.secured_paid_fen)
            })?;
        let (collateral, group) =
            if let Some(split) = splits.iter().find(|x| x.claim_id == c.claim_id) {
                if v11_add(split.collateral_fen, split.group_fen)? != c.prior_recovered_fen
                    || split.collateral_fen != evidence
                {
                    return Err(invalid("prior-receipt split disagrees with asset evidence"));
                }
                (split.collateral_fen, split.group_fen)
            } else if c.collateral_asset_ids.is_empty() {
                (0, c.prior_recovered_fen)
            } else {
                if evidence != c.prior_recovered_fen {
                    return Err(invalid(
                        "mixed prior receipts require explicit decomposition",
                    ));
                }
                (evidence, 0)
            };
        claims.push(ReorgExecutionClaimV12 {
            claim_id: c.claim_id.clone(),
            creditor: c.creditor.clone(),
            debtor_id: c.debtor_id.clone(),
            class: c.class.clone(),
            admitted_fen: c.admitted_fen,
            cash_satisfied_fen: c.prior_recovered_fen,
            noncash_satisfied_fen: 0,
            discharged_fen: 0,
            restorable_fen: remaining,
            promised_fen: promise,
            unpaid_promise_fen: promise,
            conditional_reduction_fen: remaining - promise,
            catch_up_basis_fen: v11_sub(c.admitted_fen, collateral)?,
            catch_up_received_fen: group,
            deficiency_to_ordinary: c.deficiency_to_ordinary,
            voting_eligible: c.voting_eligible,
        });
    }
    let assets = cfg.assets.clone();
    if assets.len() != cfg.base.assets.len() {
        return Err(invalid("missing per-asset import evidence"));
    }
    for a in &assets {
        let base = cfg
            .base
            .assets
            .iter()
            .find(|b| b.asset_id == a.asset_id)
            .ok_or_else(|| invalid("unknown imported asset"))?;
        if a.realized != confirmed.asset_realized.contains(&a.asset_id)
            || a.gross_fen != base.cash_realization_fen
            || a.costs_fen != base.disposal_cost_fen
            || a.domain != base.domain
            || a.rank_groups != base.resolved_rank_groups
            || (a.realized && a.remaining_proceeds_fen != 0)
        {
            return Err(invalid("ambiguous V11 realized-asset checkpoint"));
        }
    }
    let mut trusts = BTreeMap::new();
    for sec in &cfg.securities {
        if sec.posted_cash_fen > 0 {
            return Err(invalid(
                "V11 importer cannot invent prior supplemental cash",
            ));
        }
        trusts.insert(sec.security_id.clone(), 0);
    }
    let mut s = ReorgExecutionStateV12 {
        last_at: confirmed.last_processed.clone(),
        phase: ReorgExecutionPhaseV12::Confirmed,
        confirmed_plan_id: cfg.confirmed_plan_id.clone(),
        active_version: cfg.confirmed_plan_id.clone(),
        cash: ReorgExecutionCashV12 {
            actors: confirmed.actor_cash_fen.clone(),
            operating: confirmed.domain_cash_fen.clone(),
            trusts,
            escrow: confirmed.investment_escrow_fen.clone(),
        },
        claims,
        assets,
        installments: cfg.installments.clone(),
        performed: BTreeSet::new(),
        equity_lots: cfg.equity_lots.clone(),
        securities: cfg.securities.clone(),
        investment_funded_fen: BTreeMap::new(),
        modification_used: false,
        proposed_version: None,
        application_at: None,
        permission_at: None,
        votes: vec![],
        termination_requested: false,
        liquidation_complete: false,
        equity_value_fen: p.post_plan_equity_value_fen.checked()?,
    };
    for ((id, a), cash) in &s.cash.escrow {
        if id == &cfg.confirmed_plan_id {
            s.investment_funded_fen.insert(a.clone(), *cash);
        }
    }
    s.votes.push(ReorgExecutionVoteRecordV12 {
        version: cfg.confirmed_plan_id.clone(),
        permission_meeting: false,
        completed: true,
        claims: BTreeMap::new(),
        ballots: vec![],
        recused_equity: cfg.equity_recused.clone(),
        prior_approvals: reorg_votes(&cfg.base, confirmed, &cfg.confirmed_plan_id)?,
    });
    validate(cfg, &s)?;
    Ok(s)
}
fn paid(
    s: &mut ReorgExecutionStateV12,
    id: &str,
    q: Fen,
    security: bool,
) -> Result<(), CbPricingError> {
    let i = claim_index(s, id)?;
    let c = &mut s.claims[i];
    if q > c.restorable_fen {
        return Err(invalid("execution recovery exceeds shared claim cap"));
    }
    c.cash_satisfied_fen = v11_add(c.cash_satisfied_fen, q)?;
    c.restorable_fen -= q;
    c.conditional_reduction_fen = c.conditional_reduction_fen.min(c.restorable_fen);
    if security {
        c.catch_up_basis_fen = v11_sub(c.catch_up_basis_fen, q)?;
    } else {
        c.catch_up_received_fen = v11_add(c.catch_up_received_fen, q)?;
    }
    let a = c.creditor.clone();
    credit(s, &a, q)
}
// Exact active-set Art. 93 equalization, followed by eligible fractional-only rounding.
#[allow(clippy::type_complexity)]
fn catch_up(
    s: &ReorgExecutionStateV12,
    ids: &[String],
    cash: Fen,
) -> Result<(BTreeMap<String, Fen>, BTreeMap<String, ExactRatio>), CbPricingError> {
    let mut rows = vec![];
    for id in ids {
        let c = &s.claims[claim_index(s, id)?];
        if c.catch_up_basis_fen > 0
            && c.catch_up_received_fen < c.catch_up_basis_fen
            && c.restorable_fen > 0
        {
            let cap = v11_sub(c.catch_up_basis_fen, c.catch_up_received_fen)?.min(c.restorable_fen);
            if cap != c.catch_up_basis_fen - c.catch_up_received_fen {
                return Err(invalid("catch-up basis exceeds legally remaining cap"));
            }
            rows.push((
                id.clone(),
                c.catch_up_basis_fen,
                c.catch_up_received_fen,
                cap,
            ));
        }
    }
    rows.sort_by(|a, b| {
        v11_unsigned_cmp(a.2, a.1, b.2, b.1)
            .expect("positive participation basis")
            .then_with(|| a.0.cmp(&b.0))
    });
    let available = cash.min(v11_sum(rows.iter().map(|r| r.3))?);
    if available == 0 {
        return Ok((BTreeMap::new(), BTreeMap::new()));
    }
    let mut basis = 0;
    let mut receipts = 0;
    let mut lambda = ExactRatio::integer(0);
    for (i, row) in rows.iter().enumerate() {
        basis = v11_add(basis, row.1)?;
        receipts = v11_add(receipts, row.2)?;
        lambda = ExactRatio::new(v11_add(available, receipts)?, basis)?;
        if let Some(next) = rows.get(i + 1)
            && v11_unsigned_cmp(lambda.numerator, lambda.denominator, next.2, next.1)?.is_gt()
        {
            continue;
        }
        break;
    }
    let mut targets = BTreeMap::new();
    let mut amounts = BTreeMap::new();
    let mut fraction = BTreeMap::new();
    for (id, a, r, cap) in rows {
        let level = lambda.times(&ExactRatio::integer(a))?;
        let target = if v11_ratio_cmp(&level, &ExactRatio::integer(r))?.is_gt() {
            level.minus(&ExactRatio::integer(r))?
        } else {
            ExactRatio::integer(0)
        };
        if v11_ratio_cmp(&target, &ExactRatio::integer(cap))?.is_gt() {
            return Err(invalid("catch-up water level exceeds cap"));
        }
        let floor = target.floor()?;
        fraction.insert(id.clone(), (target.numerator % target.denominator > 0, cap));
        amounts.insert(id.clone(), floor);
        targets.insert(id, target);
    }
    let mut remainder = v11_sub(available, v11_sum(amounts.values().copied())?)?;
    let mut order = targets
        .iter()
        .filter(|(_, q)| q.numerator % q.denominator != 0)
        .map(|(id, q)| (id.clone(), q.numerator % q.denominator, q.denominator))
        .collect::<Vec<_>>();
    order.sort_by(|a, b| {
        v11_unsigned_cmp(b.1, b.2, a.1, a.2)
            .expect("positive denominators")
            .then_with(|| a.0.cmp(&b.0))
    });
    for (id, _, _) in order {
        let q = amounts.get_mut(&id).expect("target has an amount");
        if remainder > 0 && *q < fraction[&id].1 {
            *q = v11_add(*q, 1)?;
            remainder -= 1;
        }
    }
    if remainder != 0 {
        return Err(invalid("catch-up fractional remainder cannot be allocated"));
    }
    Ok((amounts, targets))
}
fn asset_realize(
    cfg: &ReorgExecutionConfigV12,
    s: &mut ReorgExecutionStateV12,
    id: &str,
) -> Result<(), CbPricingError> {
    let i = s
        .assets
        .iter()
        .position(|a| a.asset_id == id)
        .ok_or_else(|| invalid("unknown execution realization"))?;
    let a = s.assets[i].clone();
    if a.realized {
        return Err(invalid("duplicate execution asset realization"));
    }
    s.assets[i].realized = true;
    s.assets[i].remaining_proceeds_fen = a.gross_fen - a.costs_fen;
    credit(s, &cfg.cost_recipient, a.costs_fen)?;
    Ok(())
}
fn distribute_asset(
    s: &mut ReorgExecutionStateV12,
    i: usize,
    report: &mut BTreeMap<String, Fen>,
) -> Result<(), CbPricingError> {
    let asset = s.assets[i].clone();
    if !asset.realized {
        return Err(invalid("cannot distribute unrealized property"));
    }
    for group in &asset.rank_groups {
        let cash = s.assets[i].remaining_proceeds_fen;
        let mut demands = group
            .iter()
            .map(|id| Ok((id.clone(), s.claims[claim_index(s, id)?].restorable_fen)))
            .collect::<Result<Vec<_>, CbPricingError>>()?;
        demands.sort_by(|a, b| a.0.cmp(&b.0));
        let total = v11_sum(demands.iter().map(|x| x.1))?;
        if total == 0 {
            continue;
        }
        let budget = cash.min(total);
        let ratio_demands = demands
            .iter()
            .map(|(id, q)| (id.clone(), ExactRatio::integer(*q)))
            .collect::<BTreeMap<_, _>>();
        let (amounts, _) = super::exact_largest_remainder(budget, &ratio_demands)?;
        for (id, _) in &demands {
            let q = *amounts
                .get(id)
                .ok_or_else(|| invalid("asset rank allocation row missing"))?;
            paid(s, id, q, true)?;
            let old = report.entry(id.clone()).or_default();
            *old = v11_add(*old, q)?;
        }
        s.assets[i].remaining_proceeds_fen -= budget;
        s.assets[i].secured_paid_fen = v11_add(s.assets[i].secured_paid_fen, budget)?;
    }
    let left = s.assets[i].remaining_proceeds_fen;
    if left > 0 {
        match &asset.domain {
            PropertyDomainV11::DebtorEstate(_) => {
                let a = account(s, &asset.domain);
                *a = v11_add(*a, left)?;
            }
            PropertyDomainV11::EbTrust(_) => credit(s, &asset.residual_owner, left)?,
        }
        s.assets[i].remaining_proceeds_fen = 0;
        s.assets[i].residual_transferred_fen = v11_add(s.assets[i].residual_transferred_fen, left)?;
    }
    Ok(())
}
fn passes(
    cfg: &ReorgExecutionConfigV12,
    r: &ReorgExecutionVoteRecordV12,
) -> Result<BTreeMap<ReorgClassV11, bool>, CbPricingError> {
    let mut imported_ballot_keys = BTreeSet::new();
    for ballot in &r.ballots {
        if ballot.yes && !ballot.attends {
            return Err(invalid("imported ballot votes yes without attendance"));
        }
        if !imported_ballot_keys.insert((ballot.class.clone(), ballot.creditor.clone())) {
            return Err(invalid("duplicate imported reorganization ballot"));
        }
    }
    let mut out = r.prior_approvals.clone();
    let classes = r
        .claims
        .keys()
        .map(|(c, _)| c.clone())
        .collect::<BTreeSet<_>>();
    for class in classes {
        let mut total = 0;
        let mut attending = 0;
        let mut yes = 0;
        let mut heads = 0;
        let mut yesheads = 0;
        let mut seen_ballots = BTreeSet::new();
        for ((g, a), q) in &r.claims {
            if g != &class || (class == ReorgClassV11::Equity && r.recused_equity.contains(a)) {
                continue;
            }
            total = v11_add(total, *q)?;
            let b = r.ballots.iter().find(|b| &b.class == g && &b.creditor == a);
            if let Some(b) = b {
                if b.yes && !b.attends {
                    return Err(invalid("imported ballot votes yes without attendance"));
                }
                if !seen_ballots.insert((b.class.clone(), b.creditor.clone())) {
                    return Err(invalid("duplicate imported reorganization ballot"));
                }
                if b.attends {
                    attending = v11_add(attending, *q)?;
                    heads += 1;
                    if b.yes {
                        yes = v11_add(yes, *q)?;
                        yesheads += 1;
                    }
                }
            }
        }
        let pass = if class == ReorgClassV11::Equity {
            attending > 0
                && !v11_unsigned_cmp(
                    yes,
                    attending,
                    cfg.base.equity_pass_fraction.numerator,
                    cfg.base.equity_pass_fraction.denominator,
                )?
                .is_lt()
        } else {
            heads > 0
                && total > 0
                && v11_unsigned_cmp(yesheads, heads, 1, 2)?.is_gt()
                && !v11_unsigned_cmp(yes, total, 2, 3)?.is_lt()
        };
        out.insert(class, pass);
    }
    Ok(out)
}
fn permission_passes(r: &ReorgExecutionVoteRecordV12) -> Result<bool, CbPricingError> {
    // Art. 64 permission meeting: distinct attending creditor headcount, and
    // strict majority of the total unsecured admitted voting amount.
    let mut claims = BTreeMap::<ActorIdV11, Fen>::new();
    let mut unsecured = BTreeMap::<ActorIdV11, Fen>::new();
    for ((class, a), q) in &r.claims {
        if *class == ReorgClassV11::Equity {
            continue;
        }
        let x = claims.entry(a.clone()).or_default();
        *x = v11_add(*x, *q)?;
        if !matches!(class, ReorgClassV11::Secured(_)) {
            let x = unsecured.entry(a.clone()).or_default();
            *x = v11_add(*x, *q)?;
        }
    }
    let mut heads = 0;
    let mut yesheads = 0;
    let mut yes = 0;
    for a in claims.keys() {
        let ballots = r
            .ballots
            .iter()
            .filter(|b| &b.creditor == a && b.class != ReorgClassV11::Equity)
            .collect::<Vec<_>>();
        if ballots.iter().any(|b| b.attends) {
            heads += 1;
        }
        if !ballots.is_empty() && ballots.iter().all(|b| b.yes) {
            yesheads += 1;
            yes = v11_add(yes, unsecured.get(a).copied().unwrap_or(0))?;
        }
    }
    let total = v11_sum(unsecured.values().copied())?;
    Ok(heads > 0
        && total > 0
        && v11_unsigned_cmp(yesheads, heads, 1, 2)?.is_gt()
        && v11_unsigned_cmp(yes, total, 1, 2)?.is_gt())
}
fn modification<'a>(
    cfg: &'a ReorgExecutionConfigV12,
    s: &ReorgExecutionStateV12,
) -> Result<&'a ReorgExecutionModificationV12, CbPricingError> {
    cfg.modifications
        .iter()
        .find(|m| Some(&m.new_version) == s.proposed_version.as_ref())
        .ok_or_else(|| invalid("unknown proposed replacement"))
}
fn vote_record(
    cfg: &ReorgExecutionConfigV12,
    s: &ReorgExecutionStateV12,
    m: &ReorgExecutionModificationV12,
    permission: bool,
) -> Result<ReorgExecutionVoteRecordV12, CbPricingError> {
    let mut claims = BTreeMap::new();
    for c in &s.claims {
        if c.voting_eligible
            && c.class != ReorgClassV11::NonVotingSocialInsurance
            && (permission || m.affected_classes.contains(&c.class))
        {
            let q = claims
                .entry((c.class.clone(), c.creditor.clone()))
                .or_insert(0u128);
            *q = v11_add(*q, c.restorable_fen)?;
        }
    }
    if !permission && m.affected_classes.contains(&ReorgClassV11::Equity) {
        for (a, q) in &cfg.base.old_equity_votes {
            claims.insert((ReorgClassV11::Equity, a.clone()), u128::from(*q));
        }
    }
    let prior = s
        .votes
        .iter()
        .rev()
        .find(|r| !r.permission_meeting && r.version == s.active_version)
        .map(|r| r.prior_approvals.clone())
        .unwrap_or_default();
    Ok(ReorgExecutionVoteRecordV12 {
        version: m.new_version.clone(),
        permission_meeting: permission,
        completed: false,
        claims,
        ballots: vec![],
        recused_equity: cfg.equity_recused.clone(),
        prior_approvals: prior
            .into_iter()
            .filter(|(c, _)| !m.affected_classes.contains(c))
            .collect(),
    })
}
fn enter(
    cfg: &ReorgExecutionConfigV12,
    input: &ReorgExecutionStateV12,
    n: &ReorgExecutionNodeV12,
    cal: &ChinaExchangeCalendar,
) -> Result<ReorgExecutionStateV12, CbPricingError> {
    validate(cfg, input)?;
    if input.last_at.as_ref().is_some_and(|t| t >= &n.at)
        || ((n.cash_open || n.securities_open) && !cal.is_business_day(n.at.date)?)
    {
        return Err(invalid("invalid execution instant/capability"));
    }
    let mut s = input.clone();
    if s.phase == ReorgExecutionPhaseV12::Completed {
        return Ok(s);
    }
    inst_unique(n.realize_assets.iter().map(String::as_str))?;
    let mut ids = n.realize_assets.clone();
    ids.sort();
    for id in ids {
        if !n.cash_open {
            return Err(inst_action("closed asset realization cash"));
        }
        asset_realize(cfg, &mut s, &id)?;
        let i = s
            .assets
            .iter()
            .position(|a| a.asset_id == id)
            .expect("realized asset");
        distribute_asset(&mut s, i, &mut BTreeMap::new())?;
    }
    if n.phase == ReorgExecutionPhaseV12::ReplacementVoting
        && s.phase == ReorgExecutionPhaseV12::ModificationPermitted
    {
        let m = modification(cfg, &s)?;
        s.votes.push(vote_record(cfg, &s, m, false)?);
        s.phase = ReorgExecutionPhaseV12::ReplacementVoting;
    }
    Ok(s)
}
fn perform(
    cfg: &ReorgExecutionConfigV12,
    s: &mut ReorgExecutionStateV12,
    n: &ReorgExecutionNodeV12,
    id: &str,
) -> Result<(), CbPricingError> {
    let o = s
        .installments
        .iter()
        .find(|o| o.obligation_id == id)
        .ok_or_else(|| invalid("unknown installment"))?
        .clone();
    if s.performed.contains(id)
        || o.version != s.active_version
        || n.at < o.due_at
        || n.at.date > o.cure_through
        || !n.cash_open
        || o.predecessors.iter().any(|id| !s.performed.contains(id))
    {
        return Err(inst_action("unavailable/duplicate installment"));
    }
    if let PropertyDomainV11::DebtorEstate(_) = o.payer {
        let p = plan(cfg)?;
        let key = (cfg.confirmed_plan_id.clone(), p.investor.clone());
        let escrow = s.cash.escrow.remove(&key).unwrap_or(0);
        let a = account(s, &estate(cfg));
        *a = v11_add(*a, escrow)?;
    }
    let a = account(s, &o.payer);
    if *a < o.cash_fen {
        return Err(inst_action("installment lacks actual funded cash"));
    }
    *a -= o.cash_fen;
    let security = if let PropertyDomainV11::EbTrust(id) = &o.payer {
        let sec = s
            .securities
            .iter_mut()
            .find(|x| &x.security_id == id)
            .ok_or_else(|| invalid("unknown performance trust"))?;
        if !sec.perfected
            || sec.judicially_blocked
            || !sec.beneficiary_claim_ids.contains(&o.claim_id)
        {
            return Err(inst_action("unavailable security performance"));
        }
        sec.paid_cash_fen = v11_add(sec.paid_cash_fen, o.cash_fen)?;
        true
    } else {
        false
    };
    if let Some(a) = &o.beneficiary_actor {
        credit(s, a, o.cash_fen)?;
    } else {
        paid(s, &o.claim_id, o.cash_fen, security)?;
    }
    s.performed.insert(id.into());
    Ok(())
}
fn act(
    cfg: &ReorgExecutionConfigV12,
    s: &mut ReorgExecutionStateV12,
    n: &ReorgExecutionNodeV12,
    a: &ActorIdV11,
    action: &ReorgExecutionActionV12,
) -> Result<(), CbPricingError> {
    if !cfg.actors.contains(a) || !s.cash.actors.contains_key(a) {
        return Err(invalid("unknown execution strategic actor"));
    }
    if matches!(
        s.phase,
        ReorgExecutionPhaseV12::Completed
            | ReorgExecutionPhaseV12::FailedByCourt
            | ReorgExecutionPhaseV12::Liquidating
    ) && !matches!(
        action,
        ReorgExecutionActionV12::Wait
            | ReorgExecutionActionV12::ConsentRelease { .. }
            | ReorgExecutionActionV12::ReleaseSecurity { .. }
    ) {
        return Err(inst_action("absorbing execution phase"));
    }
    match action {
        ReorgExecutionActionV12::Wait => {}
        ReorgExecutionActionV12::FundInvestment => {
            let p = plan(cfg)?;
            if a != &p.investor
                || !n.cash_open
                || s.investment_funded_fen.get(a).copied().unwrap_or(0) > 0
            {
                return Err(inst_action("unavailable investment subscription"));
            }
            debit(s, a, p.new_money_fen)?;
            s.cash
                .escrow
                .insert((cfg.confirmed_plan_id.clone(), a.clone()), p.new_money_fen);
            s.investment_funded_fen.insert(a.clone(), p.new_money_fen);
        }
        ReorgExecutionActionV12::DeclineOptionalInvestment => {
            if a != &plan(cfg)?.investor
                || !cfg.optional_investment
                || s.investment_funded_fen.get(a).copied().unwrap_or(0) > 0
            {
                return Err(inst_action("binding investment cannot be declined"));
            }
        }
        ReorgExecutionActionV12::Perform { obligation_id } => {
            if a != &cfg.base.proposer
                && cfg.performance_actors.get(obligation_id) != Some(a)
                && !s
                    .securities
                    .iter()
                    .any(|x| &x.trustee == a && x.obligation_ids.contains(obligation_id))
            {
                return Err(inst_action("no installment performance authority"));
            }
            perform(cfg, s, n, obligation_id)?;
        }
        ReorgExecutionActionV12::RegisterEquity { lot_id } => {
            let i = s
                .equity_lots
                .iter()
                .position(|l| &l.lot_id == lot_id)
                .ok_or_else(|| invalid("unknown equity lot"))?;
            let l = s.equity_lots[i].clone();
            if (a != &cfg.base.proposer && a != &l.owner)
                || !n.securities_open
                || l.registered
                || n.at < l.registration_at
                || s.investment_funded_fen.get(&l.owner).copied().unwrap_or(0)
                    < l.subscription_required_fen
            {
                return Err(inst_action("unfunded/closed/premature equity registration"));
            }
            if let Some(id) = &l.claim_id {
                let i = claim_index(s, id)?;
                let c = &mut s.claims[i];
                c.restorable_fen = v11_sub(c.restorable_fen, l.satisfaction_credit_fen)?;
                c.noncash_satisfied_fen =
                    v11_add(c.noncash_satisfied_fen, l.satisfaction_credit_fen)?;
                c.catch_up_received_fen =
                    v11_add(c.catch_up_received_fen, l.satisfaction_credit_fen)?;
                c.conditional_reduction_fen = c.conditional_reduction_fen.min(c.restorable_fen);
            }
            s.equity_lots[i].registered = true;
        }
        ReorgExecutionActionV12::PostSecurity { security_id } => {
            let i = s
                .securities
                .iter()
                .position(|x| &x.security_id == security_id)
                .ok_or_else(|| invalid("unknown performance security"))?;
            let sec = s.securities[i].clone();
            if a != &sec.provider
                || sec.perfected
                || sec.posted_cash_fen > 0
                || sec.judicially_blocked
                || n.at < sec.perfection_at
                || !n.cash_open
                || !n.securities_open
            {
                return Err(inst_action("unavailable/perfected security contribution"));
            }
            debit(s, a, sec.required_cash_fen)?;
            s.cash
                .trusts
                .insert(sec.security_id.clone(), sec.required_cash_fen);
            s.securities[i].posted_cash_fen = sec.required_cash_fen;
            s.securities[i].perfected = true;
        }
        ReorgExecutionActionV12::ConsentRelease {
            security_id,
            approve,
        } => {
            let sec = s
                .securities
                .iter_mut()
                .find(|x| &x.security_id == security_id)
                .ok_or_else(|| invalid("unknown security consent"))?;
            if a != &sec.trustee {
                return Err(inst_action("no trustee release mandate"));
            }
            sec.release_consented = *approve;
        }
        ReorgExecutionActionV12::ReleaseSecurity { security_id } => {
            let i = s
                .securities
                .iter()
                .position(|x| &x.security_id == security_id)
                .ok_or_else(|| invalid("unknown security release"))?;
            let sec = s.securities[i].clone();
            let original_satisfied = sec.beneficiary_claim_ids.iter().all(|id| {
                s.claims.iter().any(|c| {
                    &c.claim_id == id
                        && c.cash_satisfied_fen.checked_add(c.noncash_satisfied_fen)
                            == Some(c.admitted_fen)
                })
            });
            let done = original_satisfied
                || (!sec.secures_original_claim
                    && !sec.obligation_ids.is_empty()
                    && sec.obligation_ids.iter().all(|id| s.performed.contains(id)));
            let protection = if sec.secures_original_claim {
                sec.beneficiary_claim_ids.iter().try_fold(0, |sum, id| {
                    let c = &s.claims[claim_index(s, id)?];
                    v11_add(
                        sum,
                        v11_sub(
                            v11_sub(c.admitted_fen, c.cash_satisfied_fen)?,
                            c.noncash_satisfied_fen,
                        )?,
                    )
                })?
            } else {
                v11_sum(
                    s.installments
                        .iter()
                        .filter(|o| {
                            sec.obligation_ids.contains(&o.obligation_id)
                                && !s.performed.contains(&o.obligation_id)
                        })
                        .map(|o| o.cash_fen),
                )?
            };
            let substituted = sec.permitted_substitute.as_ref().is_some_and(|id| {
                id != security_id
                    && !s.securities.iter().any(|x| {
                        x.security_id != sec.security_id
                            && x.permitted_substitute.as_deref() == Some(id.as_str())
                    })
                    && s.securities.iter().any(|x| {
                        &x.security_id == id
                            && x.perfected
                            && !x.judicially_blocked
                            && x.beneficiary_claim_ids == sec.beneficiary_claim_ids
                            && x.posted_cash_fen
                                .saturating_sub(x.paid_cash_fen)
                                .saturating_sub(x.released_cash_fen)
                                >= protection
                    })
            });
            if a != &sec.provider
                || !n.cash_open
                || !n.securities_open
                || !sec.release_consented
                || sec.judicially_blocked
                || sec.permitted_substitute.as_deref() == Some(sec.security_id.as_str())
                || (!done && !substituted)
            {
                return Err(inst_action("unprotected/closed security release"));
            }
            let cash = s.cash.trusts.remove(security_id).unwrap_or(0);
            credit(s, a, cash)?;
            s.securities[i].released_cash_fen = v11_add(sec.released_cash_fen, cash)?;
        }
        ReorgExecutionActionV12::ProposeModification { version } => {
            let m = cfg
                .modifications
                .iter()
                .find(|m| &m.new_version == version)
                .ok_or_else(|| invalid("unknown replacement proposal"))?;
            if s.modification_used
                || a != &m.applicant
                || m.old_version != s.active_version
                || !m.exceptional_ground
                || m.authority_id.is_empty()
                || n.at != m.meeting_at
            {
                return Err(inst_action(
                    "modification lacks exceptional one-use authority",
                ));
            }
            s.modification_used = true;
            s.proposed_version = Some(version.clone());
            s.votes.push(vote_record(cfg, s, m, true)?);
            s.phase = ReorgExecutionPhaseV12::ModificationRequested;
        }
        ReorgExecutionActionV12::ApplyModification => {
            let m = modification(cfg, s)?;
            let r = s
                .votes
                .iter()
                .rev()
                .find(|r| r.version == m.new_version && r.permission_meeting)
                .ok_or_else(|| v11_tail("missing permission vote"))?;
            if a != &m.applicant
                || s.application_at.is_some()
                || n.at.date > m.meeting_at.date.add_days(10)
                || !permission_passes(r)?
            {
                return Err(inst_action(
                    "untimely/unapproved court modification application",
                ));
            }
            s.application_at = Some(n.at.clone());
        }
        ReorgExecutionActionV12::Vote {
            class,
            attends,
            yes,
        } => {
            let r = s
                .votes
                .last_mut()
                .ok_or_else(|| inst_action("no execution vote record"))?;
            if r.completed
                || (*yes && !*attends)
                || r.claims
                    .get(&(class.clone(), a.clone()))
                    .copied()
                    .unwrap_or(0)
                    == 0
                || (*class == ReorgClassV11::Equity && r.recused_equity.contains(a))
                || r.ballots
                    .iter()
                    .any(|b| b.class == *class && b.creditor == *a)
            {
                return Err(inst_action("ineligible/duplicate execution ballot"));
            }
            r.ballots.push(ReorgBallotV11 {
                plan_id: r.version.clone(),
                round: 1,
                class: class.clone(),
                creditor: a.clone(),
                attends: *attends,
                yes: *yes,
            });
        }
        ReorgExecutionActionV12::RequestTermination => s.termination_requested = true,
    }
    Ok(())
}
fn court(
    submission: Option<&InstitutionalInstant>,
    cfg: &ReorgExecutionConfigV12,
    s: &mut ReorgExecutionStateV12,
    n: &ReorgExecutionNodeV12,
) -> Result<(), CbPricingError> {
    let Some(event) = &n.court else {
        return Ok(());
    };
    if s.phase == ReorgExecutionPhaseV12::Completed {
        return Ok(());
    }
    let (version, at, authority) = match event {
        ReorgExecutionCourtEventV12::PermitModification {
            version,
            at,
            authority_id,
        }
        | ReorgExecutionCourtEventV12::ApproveReplacement {
            version,
            at,
            authority_id,
            ..
        }
        | ReorgExecutionCourtEventV12::RejectModification {
            version,
            at,
            authority_id,
        }
        | ReorgExecutionCourtEventV12::TerminateExecutionAndDeclareBankruptcy {
            version,
            at,
            authority_id,
        } => (version, at, authority_id),
    };
    if at != &n.at || authority.is_empty() {
        return Err(invalid("unbound execution court order"));
    }
    match event {
        ReorgExecutionCourtEventV12::TerminateExecutionAndDeclareBankruptcy { .. } => {
            if version != &s.active_version {
                return Err(invalid("termination bound to wrong plan"));
            }
            s.phase = ReorgExecutionPhaseV12::FailedByCourt;
            for c in &mut s.claims {
                c.conditional_reduction_fen = 0;
                c.discharged_fen = 0;
                c.restorable_fen = v11_sub(
                    v11_sub(c.admitted_fen, c.cash_satisfied_fen)?,
                    c.noncash_satisfied_fen,
                )?;
            }
        }
        ReorgExecutionCourtEventV12::PermitModification { .. } => {
            let m = modification(cfg, s)?;
            if version != &m.new_version
                || s.application_at
                    .as_ref()
                    .is_none_or(|t| t > at || t.date > m.meeting_at.date.add_days(10))
                || s.permission_at.is_some()
            {
                return Err(invalid("court permission lacks timely application"));
            }
            s.permission_at = Some(n.at.clone());
            s.phase = ReorgExecutionPhaseV12::ModificationPermitted;
        }
        ReorgExecutionCourtEventV12::ApproveReplacement {
            protected_floors_satisfied,
            ..
        } => {
            let m = modification(cfg, s)?.clone();
            let deadline = s
                .permission_at
                .as_ref()
                .ok_or_else(|| invalid("replacement lacks court permission"))?
                .date
                .add_months(6, false);
            let r = s
                .votes
                .iter()
                .rev()
                .find(|r| r.version == m.new_version && !r.permission_meeting)
                .ok_or_else(|| v11_tail("missing affected-class revote"))?;
            let passes = passes(cfg, r)?;
            if version != &m.new_version
                || submission.unwrap_or(&n.at).date > deadline
                || submission.unwrap_or(&n.at) > &n.at
                || s.permission_at
                    .as_ref()
                    .is_some_and(|t| submission.unwrap_or(&n.at) < t)
                || !*protected_floors_satisfied
                || m.affected_classes
                    .iter()
                    .any(|c| passes.get(c) != Some(&true))
            {
                return Err(invalid("unapproved/late replacement plan"));
            }
            for c in &s.claims {
                let old = s
                    .installments
                    .iter()
                    .filter(|o| o.claim_id == c.claim_id && !s.performed.contains(&o.obligation_id))
                    .collect::<Vec<_>>();
                let new = m
                    .installments
                    .iter()
                    .filter(|o| o.claim_id == c.claim_id)
                    .collect::<Vec<_>>();
                let old_cash = v11_sum(old.iter().map(|o| o.cash_fen))?;
                let new_cash = v11_sum(new.iter().map(|o| o.cash_fen))?;
                let old_credit = v11_sum(
                    s.equity_lots
                        .iter()
                        .filter(|l| l.claim_id.as_ref() == Some(&c.claim_id) && !l.registered)
                        .map(|l| l.satisfaction_credit_fen),
                )?;
                let new_credit = v11_sum(
                    m.equity_lots
                        .iter()
                        .filter(|l| l.claim_id.as_ref() == Some(&c.claim_id))
                        .map(|l| l.satisfaction_credit_fen),
                )?;
                let mut instants = old
                    .iter()
                    .map(|o| o.due_at.clone())
                    .chain(new.iter().map(|o| o.due_at.clone()))
                    .collect::<Vec<_>>();
                instants.extend(
                    s.equity_lots
                        .iter()
                        .filter(|l| l.claim_id.as_ref() == Some(&c.claim_id))
                        .map(|l| l.registration_at.clone()),
                );
                instants.extend(
                    m.equity_lots
                        .iter()
                        .filter(|l| l.claim_id.as_ref() == Some(&c.claim_id))
                        .map(|l| l.registration_at.clone()),
                );
                instants.extend(
                    s.equity_lots
                        .iter()
                        .filter(|l| l.claim_id.as_ref() == Some(&c.claim_id))
                        .flat_map(|l| {
                            [
                                InstitutionalInstant {
                                    date: l.locked_through,
                                    phase: 0,
                                    sequence: 0,
                                },
                                InstitutionalInstant {
                                    date: l.transferable_from,
                                    phase: 0,
                                    sequence: 0,
                                },
                            ]
                        }),
                );
                instants.extend(
                    m.equity_lots
                        .iter()
                        .filter(|l| l.claim_id.as_ref() == Some(&c.claim_id))
                        .flat_map(|l| {
                            [
                                InstitutionalInstant {
                                    date: l.locked_through,
                                    phase: 0,
                                    sequence: 0,
                                },
                                InstitutionalInstant {
                                    date: l.transferable_from,
                                    phase: 0,
                                    sequence: 0,
                                },
                            ]
                        }),
                );
                instants.sort();
                instants.dedup();
                let cumulative_decrease = instants.iter().any(|instant| {
                    let old_cash_at = old
                        .iter()
                        .filter(|o| &o.due_at <= instant)
                        .try_fold(0u128, |sum, o| sum.checked_add(o.cash_fen));
                    let new_cash_at = new
                        .iter()
                        .filter(|o| &o.due_at <= instant)
                        .try_fold(0u128, |sum, o| sum.checked_add(o.cash_fen));
                    let old_equity_at = s
                        .equity_lots
                        .iter()
                        .filter(|l| {
                            l.claim_id.as_ref() == Some(&c.claim_id)
                                && &l.registration_at <= instant
                        })
                        .try_fold(0u128, |sum, l| sum.checked_add(l.satisfaction_credit_fen));
                    let new_equity_at = s
                        .equity_lots
                        .iter()
                        .filter(|l| {
                            l.registered
                                && l.claim_id.as_ref() == Some(&c.claim_id)
                                && &l.registration_at <= instant
                        })
                        .chain(m.equity_lots.iter().filter(|l| {
                            l.claim_id.as_ref() == Some(&c.claim_id)
                                && &l.registration_at <= instant
                        }))
                        .try_fold(0u128, |sum, l| sum.checked_add(l.satisfaction_credit_fen));
                    let old_transfer_at = s
                        .equity_lots
                        .iter()
                        .filter(|l| {
                            l.claim_id.as_ref() == Some(&c.claim_id)
                                && l.transferable_from <= instant.date
                        })
                        .try_fold(0u128, |sum, l| sum.checked_add(l.satisfaction_credit_fen));
                    let new_transfer_at = s
                        .equity_lots
                        .iter()
                        .filter(|l| {
                            l.registered
                                && l.claim_id.as_ref() == Some(&c.claim_id)
                                && l.transferable_from <= instant.date
                        })
                        .chain(m.equity_lots.iter().filter(|l| {
                            l.claim_id.as_ref() == Some(&c.claim_id)
                                && l.transferable_from <= instant.date
                        }))
                        .try_fold(0u128, |sum, l| sum.checked_add(l.satisfaction_credit_fen));
                    match (old_cash_at, new_cash_at, old_equity_at, new_equity_at) {
                        (Some(oc), Some(nc), Some(oe), Some(ne)) => {
                            nc < oc
                                || ne < oe
                                || matches!(
                                    (old_transfer_at, new_transfer_at),
                                    (Some(ot), Some(nt)) if nt < ot
                                )
                        }
                        _ => true,
                    }
                });
                if (new_cash < old_cash || new_credit < old_credit || cumulative_decrease)
                    && !m.affected_classes.contains(&c.class)
                {
                    return Err(invalid(
                        "adversely changed class omitted from replacement revote",
                    ));
                }
            }
            let performed = s
                .installments
                .iter()
                .filter(|o| s.performed.contains(&o.obligation_id))
                .cloned()
                .collect::<Vec<_>>();
            for o in &m.installments {
                if o.version != m.new_version
                    || performed.iter().any(|p| p.obligation_id == o.obligation_id)
                {
                    return Err(invalid("replacement rewrites past performance"));
                }
            }
            let mut lots = s
                .equity_lots
                .iter()
                .filter(|l| l.registered)
                .cloned()
                .collect::<Vec<_>>();
            for l in &m.equity_lots {
                if l.registered || lots.iter().any(|old| old.lot_id == l.lot_id) {
                    return Err(invalid("replacement rewrites registered title"));
                }
                lots.push(l.clone());
            }
            s.installments = performed.into_iter().chain(m.installments).collect();
            s.equity_lots = lots;
            s.active_version = m.new_version;
            s.equity_value_fen = m.equity_value_fen.checked()?;
            s.phase = ReorgExecutionPhaseV12::ReplacementConfirmed;
        }
        ReorgExecutionCourtEventV12::RejectModification { .. } => {
            if Some(version) != s.proposed_version.as_ref() {
                return Err(invalid("rejection bound to wrong modification"));
            }
            // Rejection alone is not an Art. 93 bankruptcy declaration.
            s.termination_requested = true;
        }
    }
    Ok(())
}
fn complete(
    cfg: &ReorgExecutionConfigV12,
    s: &mut ReorgExecutionStateV12,
    n: &ReorgExecutionNodeV12,
) -> Result<(), CbPricingError> {
    if matches!(
        s.phase,
        ReorgExecutionPhaseV12::ModificationRequested
            | ReorgExecutionPhaseV12::ModificationPermitted
            | ReorgExecutionPhaseV12::ReplacementVoting
    ) {
        return Ok(());
    }
    if !n.complete_if_performed
        || !n.operating_conditions_met
        || matches!(
            s.phase,
            ReorgExecutionPhaseV12::FailedByCourt
                | ReorgExecutionPhaseV12::Liquidating
                | ReorgExecutionPhaseV12::Completed
        )
    {
        return Ok(());
    }
    let p = plan(cfg)?;
    if s.installments
        .iter()
        .any(|o| !s.performed.contains(&o.obligation_id))
        || s.equity_lots.iter().any(|l| !l.registered)
        || s.investment_funded_fen
            .get(&p.investor)
            .copied()
            .unwrap_or(0)
            < p.new_money_fen
    {
        return Ok(());
    }
    if s.cash.escrow.values().any(|q| *q > 0) {
        if !n.cash_open {
            return Err(inst_action(
                "completion escrow movement requires cash settlement",
            ));
        }
        for ((id, a), q) in std::mem::take(&mut s.cash.escrow) {
            if id == cfg.confirmed_plan_id && a == p.investor {
                let c = account(s, &estate(cfg));
                *c = v11_add(*c, q)?;
            } else {
                credit(s, &a, q)?;
            }
        }
    }
    if s.equity_lots.is_empty() {
        let cash = *account(s, &estate(cfg));
        if cash > 0 {
            if !n.cash_open {
                return Err(inst_action("closed completion surplus payment"));
            }
            let total = v11_sum(cfg.base.old_equity_votes.values().map(|q| u128::from(*q)))?;
            if total == 0 {
                return Err(v11_tail("completion surplus lacks old-equity ownership"));
            }
            let demands = cfg
                .base
                .old_equity_votes
                .iter()
                .map(|(a, q)| (a.0.clone(), ExactRatio::integer(u128::from(*q))))
                .collect::<BTreeMap<_, _>>();
            let (amounts, _) = super::exact_weight_apportionment(cash, &demands)?;
            for a in cfg.base.old_equity_votes.keys() {
                let q = *amounts
                    .get(&a.0)
                    .ok_or_else(|| invalid("completion surplus row missing"))?;
                credit(s, a, q)?;
            }
            *account(s, &estate(cfg)) = 0;
        }
    } else if *account(s, &estate(cfg)) > 0 {
        return Err(v11_tail(
            "completion retains estate cash without a residual equity owner",
        ));
    }
    for c in &mut s.claims {
        c.discharged_fen = c.restorable_fen;
        c.restorable_fen = 0;
        c.conditional_reduction_fen = 0;
    }
    s.phase = ReorgExecutionPhaseV12::Completed;
    Ok(())
}
fn finish(
    cfg: &ReorgExecutionConfigV12,
    input: &ReorgExecutionStateV12,
    n: &ReorgExecutionNodeV12,
) -> Result<ReorgExecutionStateV12, CbPricingError> {
    finish_with_submission(cfg, input, n, None)
}
fn finish_with_submission(
    cfg: &ReorgExecutionConfigV12,
    input: &ReorgExecutionStateV12,
    n: &ReorgExecutionNodeV12,
    submission: Option<&InstitutionalInstant>,
) -> Result<ReorgExecutionStateV12, CbPricingError> {
    let mut s = input.clone();
    court(submission, cfg, &mut s, n)?;
    complete(cfg, &mut s, n)?;
    for c in &mut s.claims {
        c.promised_fen = v11_add(
            v11_sum(
                s.installments
                    .iter()
                    .filter(|o| o.claim_id == c.claim_id)
                    .map(|o| o.cash_fen),
            )?,
            v11_sum(
                s.equity_lots
                    .iter()
                    .filter(|l| l.claim_id.as_ref() == Some(&c.claim_id))
                    .map(|l| l.satisfaction_credit_fen),
            )?,
        )?;
        c.unpaid_promise_fen = v11_add(
            v11_sum(
                s.installments
                    .iter()
                    .filter(|o| o.claim_id == c.claim_id && !s.performed.contains(&o.obligation_id))
                    .map(|o| o.cash_fen),
            )?,
            v11_sum(
                s.equity_lots
                    .iter()
                    .filter(|l| l.claim_id.as_ref() == Some(&c.claim_id) && !l.registered)
                    .map(|l| l.satisfaction_credit_fen),
            )?,
        )?;
        if !matches!(
            s.phase,
            ReorgExecutionPhaseV12::FailedByCourt
                | ReorgExecutionPhaseV12::Liquidating
                | ReorgExecutionPhaseV12::Completed
        ) {
            c.conditional_reduction_fen = c.restorable_fen.saturating_sub(c.unpaid_promise_fen);
        }
    }
    if let Some(r) = s.votes.last_mut() {
        r.completed = true;
    }
    s.last_at = Some(n.at.clone());
    validate(cfg, &s)?;
    Ok(s)
}
pub fn advance_cb_eb_reorg_execution_state_v12(
    cfg: &ReorgExecutionConfigV12,
    input: &ReorgExecutionStateV12,
    node: &ReorgExecutionNodeV12,
    choices: &[(ActorIdV11, ReorgExecutionActionV12)],
    calendar: &ChinaExchangeCalendar,
) -> Result<ReorgExecutionTransitionV12, CbPricingError> {
    let before = total(input)?;
    let mut s = enter(cfg, input, node, calendar)?;
    for (a, action) in choices {
        act(cfg, &mut s, node, a, action)?;
    }
    let state = finish(cfg, &s, node)?;
    let realized = v11_sum(
        state
            .assets
            .iter()
            .filter(|a| {
                a.realized
                    && !input
                        .assets
                        .iter()
                        .any(|b| b.asset_id == a.asset_id && b.realized)
            })
            .map(|a| a.gross_fen),
    )?;
    let cash_residual_fen = inst_balance(&[total(&state)?], &[before, realized])?;
    let (claim_residual_fen, asset_residual_fen) = residuals(&state)?;
    if cash_residual_fen != 0 {
        return Err(invalid("execution cash conservation"));
    }
    let mut paid_fen_by_claim = BTreeMap::new();
    let mut reinstated_fen_by_claim = BTreeMap::new();
    for c in &state.claims {
        let old = &input.claims[claim_index(input, &c.claim_id)?];
        paid_fen_by_claim.insert(
            c.claim_id.clone(),
            v11_sub(c.cash_satisfied_fen, old.cash_satisfied_fen)?,
        );
        if state.phase == ReorgExecutionPhaseV12::FailedByCourt {
            reinstated_fen_by_claim.insert(c.claim_id.clone(), c.restorable_fen);
        }
    }
    let class_passes = state
        .votes
        .last()
        .map(|r| passes(cfg, r))
        .transpose()?
        .unwrap_or_default();
    Ok(ReorgExecutionTransitionV12 {
        state,
        paid_fen_by_claim,
        reinstated_fen_by_claim,
        class_passes,
        cash_residual_fen,
        claim_residual_fen,
        asset_residual_fen,
    })
}
pub fn liquidate_failed_reorg_execution_v12(
    cfg: &ReorgExecutionConfigV12,
    input: &ReorgExecutionStateV12,
    at: &InstitutionalInstant,
    calendar: &ChinaExchangeCalendar,
) -> Result<ReorgExecutionWaterfallV12, CbPricingError> {
    liquidate_with_recourse(cfg, input, at, calendar, &[], &mut BTreeMap::new())
}
fn liquidate_with_recourse(
    cfg: &ReorgExecutionConfigV12,
    input: &ReorgExecutionStateV12,
    at: &InstitutionalInstant,
    calendar: &ChinaExchangeCalendar,
    recourse: &[ReorgSecurityRecourseTermsV12],
    recovered: &mut BTreeMap<String, Fen>,
) -> Result<ReorgExecutionWaterfallV12, CbPricingError> {
    validate(cfg, input)?;
    if !matches!(
        input.phase,
        ReorgExecutionPhaseV12::FailedByCourt | ReorgExecutionPhaseV12::Liquidating
    ) || input.last_at.as_ref().is_some_and(|t| t > at)
        || !calendar.is_business_day(at.date)?
    {
        return Err(invalid(
            "liquidation requires dated court failure and open settlement",
        ));
    }
    let mut s = input.clone();
    let before = total(&s)?;
    let mut sources = 0;
    let mut security_paid_fen = BTreeMap::new();
    let mut estate_paid_fen = BTreeMap::new();
    let mut targets = BTreeMap::new();
    if !s.liquidation_complete {
        let p = plan(cfg)?;
        if !cfg.optional_investment
            && s.investment_funded_fen
                .get(&p.investor)
                .copied()
                .unwrap_or(0)
                < p.new_money_fen
        {
            return Err(v11_tail("unresolved binding investor funding claim"));
        }
        for ((_, a), q) in std::mem::take(&mut s.cash.escrow) {
            credit(&mut s, &a, q)?;
        }
        let mut indices = (0..s.assets.len()).collect::<Vec<_>>();
        indices.sort_by(|a, b| s.assets[*a].asset_id.cmp(&s.assets[*b].asset_id));
        for i in indices {
            if !s.assets[i].realized {
                let a = s.assets[i].clone();
                sources = v11_add(sources, a.gross_fen)?;
                asset_realize(cfg, &mut s, &a.asset_id)?;
            }
            distribute_asset(&mut s, i, &mut security_paid_fen)?;
        }
        let mut indices = (0..s.securities.len()).collect::<Vec<_>>();
        indices.sort_by(|a, b| {
            s.securities[*a]
                .security_id
                .cmp(&s.securities[*b].security_id)
        });
        for i in indices {
            let sec = s.securities[i].clone();
            let mut cash = s.cash.trusts.get(&sec.security_id).copied().unwrap_or(0);
            if cash == 0 {
                continue;
            }
            if !sec.perfected || sec.judicially_blocked {
                return Err(v11_tail(
                    "security realization requires resolved perfection/judicial release",
                ));
            }
            let mut ids = sec.beneficiary_claim_ids.clone();
            ids.sort();
            let demands = ids
                .iter()
                .map(|id| Ok((id.clone(), s.claims[claim_index(&s, id)?].restorable_fen)))
                .collect::<Result<Vec<_>, CbPricingError>>()?;
            let total = v11_sum(demands.iter().map(|(_, q)| *q))?;
            let budget = cash.min(total);
            let ratio_demands = demands
                .iter()
                .map(|(id, demand)| (id.clone(), ExactRatio::integer(*demand)))
                .collect::<BTreeMap<_, _>>();
            let (amounts, _) = super::exact_largest_remainder(budget, &ratio_demands)?;
            for (id, _) in &demands {
                let amount = *amounts
                    .get(id)
                    .ok_or_else(|| invalid("security rank allocation row missing"))?;
                paid(&mut s, id, amount, true)?;
                s.securities[i].paid_cash_fen = v11_add(s.securities[i].paid_cash_fen, amount)?;
                let p = security_paid_fen.entry(id.clone()).or_default();
                *p = v11_add(*p, amount)?;
            }
            cash -= budget;
            s.cash.trusts.insert(sec.security_id.clone(), 0);
            if cash > 0 {
                credit(&mut s, &sec.provider, cash)?;
                s.securities[i].released_cash_fen =
                    v11_add(s.securities[i].released_cash_fen, cash)?;
            }
        }
        let domain = estate(cfg);
        let cost = cfg.base.liquidation_estate_cost_fen;
        let cash = account(&mut s, &domain);
        if *cash < cost {
            return Err(v11_tail("unfunded liquidation cost"));
        }
        *cash -= cost;
        credit(&mut s, &cfg.cost_recipient, cost)?;
        for tier in 0..3 {
            let ids = s
                .claims
                .iter()
                .filter(|c| match tier {
                    0 => c.class == ReorgClassV11::Employee,
                    1 => matches!(
                        c.class,
                        ReorgClassV11::Tax | ReorgClassV11::NonVotingSocialInsurance
                    ),
                    _ => {
                        matches!(
                            c.class,
                            ReorgClassV11::Ordinary | ReorgClassV11::SmallOrdinary(_)
                        ) || c.deficiency_to_ordinary
                    }
                })
                .map(|c| c.claim_id.clone())
                .collect::<Vec<_>>();
            let cash = *account(&mut s, &domain);
            // A recourse guarantor substitutes in the original participation, never
            // alongside a duplicate estate claim. Partial satisfaction refunds excess.
            let mut participation = s.clone();
            for r in recourse {
                let sec = s
                    .securities
                    .iter()
                    .find(|x| x.security_id == r.security_id)
                    .ok_or_else(|| invalid("unknown recourse security"))?;
                let refund = recovered.get(&r.security_id).copied().unwrap_or(0);
                let i = claim_index(&participation, &r.claim_id)?;
                let c = &mut participation.claims[i];
                c.catch_up_basis_fen = v11_add(c.catch_up_basis_fen, sec.paid_cash_fen)?;
                c.catch_up_received_fen = v11_add(c.catch_up_received_fen, refund)?;
                c.restorable_fen = v11_add(c.restorable_fen, v11_sub(sec.paid_cash_fen, refund)?)?;
            }
            let (amounts, exact) = catch_up(&participation, &ids, cash)?;
            targets.extend(exact);
            for (id, q) in amounts {
                *account(&mut s, &domain) -= q;
                let creditor_payment = q.min(s.claims[claim_index(&s, &id)?].restorable_fen);
                paid(&mut s, &id, creditor_payment, false)?;
                if q > creditor_payment {
                    let r = recourse
                        .iter()
                        .find(|r| r.claim_id == id)
                        .ok_or_else(|| invalid("excess estate receipt lacks recourse owner"))?;
                    let provider = s
                        .securities
                        .iter()
                        .find(|x| x.security_id == r.security_id)
                        .expect("validated recourse")
                        .provider
                        .clone();
                    let refund = q - creditor_payment;
                    credit(&mut s, &provider, refund)?;
                    let paid = recovered.entry(r.security_id.clone()).or_default();
                    *paid = v11_add(*paid, refund)?;
                }
                estate_paid_fen.insert(id, q);
            }
        }
        let cash = *account(&mut s, &domain);
        *account(&mut s, &domain) = 0;
        let total_votes = v11_sum(cfg.base.old_equity_votes.values().map(|q| u128::from(*q)))?;
        if cash > 0 && total_votes == 0 {
            return Err(v11_tail("liquidation surplus lacks old-equity ownership"));
        }
        if cash > 0 {
            let demands = cfg
                .base
                .old_equity_votes
                .iter()
                .map(|(actor, votes)| (actor.0.clone(), ExactRatio::integer(u128::from(*votes))))
                .collect::<BTreeMap<_, _>>();
            let (amounts, _) = super::exact_weight_apportionment(cash, &demands)?;
            for actor in cfg.base.old_equity_votes.keys() {
                let amount = *amounts
                    .get(&actor.0)
                    .ok_or_else(|| invalid("liquidation surplus row missing"))?;
                credit(&mut s, actor, amount)?;
            }
        }
        s.phase = ReorgExecutionPhaseV12::Liquidating;
        s.liquidation_complete = true;
    }
    s.last_at = Some(at.clone());
    validate(cfg, &s)?;
    let cash_residual_fen = inst_balance(&[total(&s)?], &[before, sources])?;
    let recovery_residual_fen = residuals(&s)?.0;
    if cash_residual_fen != 0 {
        return Err(invalid("failure waterfall cash conservation"));
    }
    let remaining_debt_fen = s
        .claims
        .iter()
        .map(|c| (c.claim_id.clone(), c.restorable_fen))
        .collect();
    Ok(ReorgExecutionWaterfallV12 {
        state: s,
        security_paid_fen,
        estate_paid_fen,
        catch_up_targets_fen: targets,
        remaining_debt_fen,
        cash_residual_fen,
        recovery_residual_fen,
    })
}
struct ExecutionGame<'a> {
    cfg: &'a ReorgExecutionConfigV12,
    initial: &'a ReorgExecutionStateV12,
    nodes: &'a [ReorgExecutionNodeV12],
    calendar: &'a ChinaExchangeCalendar,
}
impl V11Game for ExecutionGame<'_> {
    type State = ReorgExecutionStateV12;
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
        (&s.actor, s.actions.iter().map(|a| a.0.as_str()).collect())
    }
    fn enter(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        enter(self.cfg, s, &self.nodes[n], self.calendar)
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
            self.cfg,
            &mut s,
            &self.nodes[n],
            &stage.actor,
            &stage.actions[a].1,
        )?;
        Ok(s)
    }
    fn finish(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        let node = &self.nodes[n];
        let s = finish(self.cfg, s, node)?;
        if node.phase == ReorgExecutionPhaseV12::Liquidating
            && s.phase == ReorgExecutionPhaseV12::FailedByCourt
        {
            if !node.cash_open || !node.securities_open {
                return Err(v11_tail("closed failure settlement"));
            }
            Ok(liquidate_failed_reorg_execution_v12(self.cfg, &s, &node.at, self.calendar)?.state)
        } else {
            Ok(s)
        }
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        self.cfg
            .actors
            .iter()
            .chain(self.initial.cash.actors.keys())
            .chain(self.initial.claims.iter().map(|c| &c.creditor))
            .chain(self.initial.equity_lots.iter().map(|l| &l.owner))
            .chain(
                self.initial
                    .securities
                    .iter()
                    .flat_map(|x| [&x.provider, &x.trustee]),
            )
            .chain(self.cfg.base.old_equity_votes.keys())
            .chain(std::iter::once(&self.cfg.cost_recipient))
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }
    fn terminal(&self, s: &Self::State, _: usize) -> Result<V11Values, CbPricingError> {
        let completed = s.phase == ReorgExecutionPhaseV12::Completed;
        if (!completed && (!s.liquidation_complete || s.cash.operating.values().any(|q| *q > 0)))
            || s.cash.escrow.values().any(|q| *q > 0)
            || s.cash.trusts.values().any(|q| *q > 0)
            || s.assets
                .iter()
                .any(|a| a.remaining_proceeds_fen > 0 || (!a.realized && !completed))
        {
            return Err(v11_tail(
                "execution has unresolved performance/security/property tails",
            ));
        }
        let mut values = s
            .cash
            .actors
            .iter()
            .map(|(a, q)| Ok((a.clone(), ExactValueV11::from_fen(*q)?)))
            .collect::<Result<V11Values, CbPricingError>>()?;
        for actor in self.actors() {
            values.entry(actor).or_insert(ExactValueV11::from_fen(0)?);
        }
        if completed {
            let total = v11_sum(s.equity_lots.iter().map(|l| u128::from(l.units)))?;
            if total == 0 && s.equity_value_fen.numerator > 0 {
                return Err(invalid("equity mark lacks title"));
            }
            for l in &s.equity_lots {
                if !l.registered {
                    return Err(v11_tail("pending execution equity"));
                }
                let value = ExactValueV11::from_fen(u128::from(l.units))?
                    .scale(&s.equity_value_fen)?
                    .scale(&ExactRatio::new(1, total)?)?;
                let old = values
                    .get(&l.owner)
                    .ok_or_else(|| invalid("unknown execution equity owner"))?;
                values.insert(l.owner.clone(), old.checked_add(&value)?);
            }
        }
        Ok(values)
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        let node = &self.nodes[n];
        for stage in &node.stages {
            if !self.cfg.actors.contains(&stage.actor) {
                return Err(invalid("unknown execution stage actor"));
            }
        }
        if (node.cash_open || node.securities_open)
            && !self.calendar.is_business_day(node.at.date)?
        {
            return Err(invalid("closed execution settlement calendar"));
        }
        Ok(())
    }
}
pub fn solve_cb_eb_reorg_execution_game_v12(
    cfg: &ReorgExecutionConfigV12,
    initial: &ReorgExecutionStateV12,
    nodes: &[ReorgExecutionNodeV12],
    calendar: &ChinaExchangeCalendar,
) -> Result<ExactGameResultV11, CbPricingError> {
    validate(cfg, initial)?;
    v11_solve(
        &ExecutionGame {
            cfg,
            initial,
            nodes,
            calendar,
        },
        &ExactVerifyConfigV11 {
            scope: CertificateScopeV11::Root,
            epsilon_fen: ExactRatio::integer(0),
            max_histories: cfg.max_histories,
            max_action_evaluations: cfg.max_histories,
            max_depth: cfg.max_depth,
        },
        cfg.max_actions_per_stage,
    )
}
pub fn verify_cb_eb_reorg_execution_deviation_v12(
    cfg: &ReorgExecutionConfigV12,
    initial: &ReorgExecutionStateV12,
    nodes: &[ReorgExecutionNodeV12],
    calendar: &ChinaExchangeCalendar,
    profile: &ExactProfileV11,
    limits: &ExactVerifyConfigV11,
) -> Result<ExactCertificateV11, CbPricingError> {
    validate(cfg, initial)?;
    v11_verify(
        &ExecutionGame {
            cfg,
            initial,
            nodes,
            calendar,
        },
        limits,
        cfg.max_actions_per_stage,
        profile,
    )
}

/// Explicit source split; aggregate V11 receipts alone cannot identify a mixed history.
#[derive(Clone, Debug)]
pub struct ReorgPriorReceiptSplitV12 {
    pub claim_id: String,
    pub collateral_fen: Fen,
    pub group_fen: Fen,
}
/// Timely asserted Art. 51 substitution and excess-receipt refund rights.
/// One resolved beneficiary per security avoids guessing allocation of past payments.
#[derive(Clone, Debug)]
pub struct ReorgSecurityRecourseTermsV12 {
    pub security_id: String,
    pub claim_id: String,
    pub authority_id: String,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionExtendedConfigV12 {
    pub base: ReorgExecutionConfigV12,
    pub prior_receipts: Vec<ReorgPriorReceiptSplitV12>,
    pub recourse: Vec<ReorgSecurityRecourseTermsV12>,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionExtendedStateV12 {
    pub execution: ReorgExecutionStateV12,
    pub replacement_submissions: BTreeMap<String, InstitutionalInstant>,
    pub recourse_recovered_fen: BTreeMap<String, Fen>,
}
#[derive(Clone, Debug)]
pub struct ReorgExecutionExtendedWaterfallV12 {
    pub state: ReorgExecutionExtendedStateV12,
    pub waterfall: ReorgExecutionWaterfallV12,
}
pub fn import_confirmed_reorg_execution_state_with_court_v12(
    cfg: &ReorgExecutionConfigV12,
    confirmed: &ReorgStateV11,
    court: &ResolvedCourtAssessmentV11,
) -> Result<ReorgExecutionStateV12, CbPricingError> {
    if court.authority_id.is_empty()
        || !court.approves
        || !court.business_feasible
        || !court.equity_adjustment_fair
        || court.plan_id != cfg.confirmed_plan_id
        || confirmed.last_processed.as_ref() != Some(&court.at)
    {
        return Err(invalid(
            "confirmation order does not bind trusted V11 checkpoint",
        ));
    }
    import_confirmed_reorg_execution_state_v12(cfg, confirmed)
}
pub(super) fn validate_extended(
    cfg: &ReorgExecutionExtendedConfigV12,
    s: &ReorgExecutionExtendedStateV12,
) -> Result<(), CbPricingError> {
    validate(&cfg.base, &s.execution)?;
    inst_unique(cfg.recourse.iter().map(|r| r.security_id.as_str()))?;
    inst_unique(cfg.recourse.iter().map(|r| r.claim_id.as_str()))?;
    for r in &cfg.recourse {
        let sec = s
            .execution
            .securities
            .iter()
            .find(|x| x.security_id == r.security_id)
            .ok_or_else(|| invalid("unknown recourse security"))?;
        if r.authority_id.is_empty()
            || sec.beneficiary_claim_ids != [r.claim_id.clone()]
            || s.recourse_recovered_fen
                .get(&r.security_id)
                .copied()
                .unwrap_or(0)
                > sec.paid_cash_fen
        {
            return Err(invalid("unresolved recourse allocation/authority"));
        }
    }
    if s.recourse_recovered_fen
        .keys()
        .any(|id| !cfg.recourse.iter().any(|r| &r.security_id == id))
        || (s.execution.phase == ReorgExecutionPhaseV12::Completed
            && s.recourse_recovered_fen.values().any(|v| *v > 0))
    {
        return Err(invalid("unknown or post-completion recourse"));
    }
    for (version, at) in &s.replacement_submissions {
        let permission = s
            .execution
            .permission_at
            .as_ref()
            .ok_or_else(|| invalid("submission lacks permission"))?;
        if Some(version) != s.execution.proposed_version.as_ref()
            || !cfg
                .base
                .modifications
                .iter()
                .any(|m| &m.new_version == version)
            || at < permission
            || at.date > permission.date.add_months(6, false)
            || s.execution.last_at.as_ref().is_none_or(|last| at > last)
        {
            return Err(invalid("invalid version-bound replacement submission"));
        }
    }
    Ok(())
}
pub fn import_confirmed_reorg_execution_state_extended_v12(
    cfg: &ReorgExecutionExtendedConfigV12,
    confirmed: &ReorgStateV11,
) -> Result<ReorgExecutionExtendedStateV12, CbPricingError> {
    let s = ReorgExecutionExtendedStateV12 {
        execution: import_execution(&cfg.base, confirmed, &cfg.prior_receipts)?,
        replacement_submissions: BTreeMap::new(),
        recourse_recovered_fen: BTreeMap::new(),
    };
    validate_extended(cfg, &s)?;
    Ok(s)
}
pub fn submit_reorg_replacement_plan_v12(
    cfg: &ReorgExecutionExtendedConfigV12,
    input: &ReorgExecutionExtendedStateV12,
    version: &str,
    at: &InstitutionalInstant,
) -> Result<ReorgExecutionExtendedStateV12, CbPricingError> {
    validate_extended(cfg, input)?;
    let mut s = input.clone();
    if s.replacement_submissions.contains_key(version)
        || s.execution.last_at.as_ref().is_some_and(|t| at < t)
        || !matches!(
            s.execution.phase,
            ReorgExecutionPhaseV12::ModificationPermitted
                | ReorgExecutionPhaseV12::ReplacementVoting
        )
    {
        return Err(invalid("duplicate/retroactive replacement submission"));
    }
    s.replacement_submissions.insert(version.into(), at.clone());
    s.execution.last_at = Some(at.clone());
    validate_extended(cfg, &s)?;
    Ok(s)
}
pub fn advance_reorg_execution_state_extended_v12(
    cfg: &ReorgExecutionExtendedConfigV12,
    input: &ReorgExecutionExtendedStateV12,
    node: &ReorgExecutionNodeV12,
    choices: &[(ActorIdV11, ReorgExecutionActionV12)],
    calendar: &ChinaExchangeCalendar,
) -> Result<ReorgExecutionExtendedStateV12, CbPricingError> {
    validate_extended(cfg, input)?;
    let mut s = input.clone();
    let mut execution = enter(&cfg.base, &s.execution, node, calendar)?;
    for (actor, action) in choices {
        act(&cfg.base, &mut execution, node, actor, action)?;
    }
    let submission = execution
        .proposed_version
        .as_ref()
        .and_then(|v| s.replacement_submissions.get(v));
    s.execution = finish_with_submission(&cfg.base, &execution, node, submission)?;
    validate_extended(cfg, &s)?;
    Ok(s)
}
pub fn liquidate_failed_reorg_execution_extended_v12(
    cfg: &ReorgExecutionExtendedConfigV12,
    input: &ReorgExecutionExtendedStateV12,
    at: &InstitutionalInstant,
    calendar: &ChinaExchangeCalendar,
) -> Result<ReorgExecutionExtendedWaterfallV12, CbPricingError> {
    validate_extended(cfg, input)?;
    let mut state = input.clone();
    let waterfall = liquidate_with_recourse(
        &cfg.base,
        &state.execution,
        at,
        calendar,
        &cfg.recourse,
        &mut state.recourse_recovered_fen,
    )?;
    state.execution = waterfall.state.clone();
    validate_extended(cfg, &state)?;
    Ok(ReorgExecutionExtendedWaterfallV12 { state, waterfall })
}

pub type ReorgExecutionConfig = ReorgExecutionConfigV12;
pub type ReorgExecutionState = ReorgExecutionStateV12;
pub type ReorgExecutionNode = ReorgExecutionNodeV12;
pub type ReorgExecutionStage = ReorgExecutionStageV12;
pub type ReorgExecutionAction = ReorgExecutionActionV12;
pub type ReorgExecutionTransition = ReorgExecutionTransitionV12;
pub type ReorgExecutionWaterfall = ReorgExecutionWaterfallV12;

pub use self::advance_cb_eb_reorg_execution_state_v12 as advance_cb_eb_reorg_execution_state;
pub use self::import_confirmed_reorg_execution_state_v12 as import_confirmed_reorg_execution_state;
pub use self::liquidate_failed_reorg_execution_v12 as liquidate_failed_reorg_execution;
pub use self::solve_cb_eb_reorg_execution_game_v12 as solve_cb_eb_reorg_execution_game;
pub use self::verify_cb_eb_reorg_execution_deviation_v12 as verify_cb_eb_reorg_execution_deviation;
