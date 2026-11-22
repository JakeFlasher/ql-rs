//! Substantive-consolidation and EB trust-custody reorganization ledger.
//!
//! The kernel deliberately keeps the legal ledgers in exact arithmetic.  In
//! particular, a remainder below one fen is a signed claim ledger entry; it is
//! never silently rounded into spendable cash.  The public state is intentionally
//! independent of earlier hand-off state types so the hand-off adapters can reject
//! a lossy import instead of manufacturing a balance.

use crate::calendar::ChinaExchangeCalendar;
use crate::errors::CbPricingError;
use crate::governance::{
    ActorIdV11, CertificateScopeV11, ExactCertificateV11, ExactCoverageV11, ExactEdgeV11,
    ExactGameResultV11, ExactProfileV11, ExactRatio, ExactValueV11, ExactVerifyConfigV11, Fen,
    HistoryStepV11, InstitutionalInstant, V11Game, V11Values, v11_numeric, v11_ratio_cmp,
    v11_solve, v11_verify,
};
use crate::structural::{CbError, EbPropertyIntervalV10, ExactFenAllocationV15};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum W15K3bRegimeV15 {
    SeparateReorganization,
    SubstantiveConsolidation,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum W15K3bDomainV15 {
    ParentEstate(String),
    SubsidiaryEstate(String),
    EbTrust(String),
    CbReserve(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum W15K3bPriorityV15 {
    TrustReturn,
    BankruptcyExpense,
    Secured,
    Employee,
    TaxSocial,
    Ordinary,
    Equity,
    EquityResidual,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum W15K3bNodeKindV15 {
    Acceptance,
    TrustSegregation,
    FruitAndTax,
    Claims,
    PlanVote,
    CourtConfirmation,
    Waterfall,
    Execution,
    Failure,
    Terminal,
    /// Art. 18 election.  Kept separate from `Claims` so that an election can
    /// only be made once at its deadline.
    ContinueReject,
    /// Art. 37 pledge redemption/release gate.
    PledgeRedemption,
    TrustReturn,
    BankruptcyExpense,
    Secured,
    Employee,
    TaxSocial,
    Ordinary,
    EquityResidual,
    Performance,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum W15K3bPhaseV15 {
    PreAcceptance,
    TransferReview,
    Accepted,
    PlanVoting,
    Confirmed,
    Performing,
    FailedByCourt,
    Liquidating,
    Completed,
}

/// Legacy conjunctive resolved court-factor profile, not a statutory four-factor test.
/// Findings are frozen once the court order is issued.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct W15K3bConsolidationFactorsV15 {
    pub durable_commingling: bool,
    pub abuse_or_evasion: bool,
    pub unfair_or_impossible_separate_case: bool,
    pub materially_better_collective_recovery: bool,
}

impl W15K3bConsolidationFactorsV15 {
    pub fn sufficient(self) -> bool {
        self.durable_commingling
            && self.abuse_or_evasion
            && self.unfair_or_impossible_separate_case
            && self.materially_better_collective_recovery
    }
}

/// Court-issued one-shot order authorising substantive consolidation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3bConsolidationOrderV15 {
    pub order_id: String,
    pub court: ActorIdV11,
    pub issued_at: InstitutionalInstant,
    pub parent_id: String,
    pub subsidiary_id: String,
    pub evidence_id: String,
    pub factors: W15K3bConsolidationFactorsV15,
    pub effective: bool,
}

/// Short aliases for the substantive-consolidation court order and factor profile.
pub type ConsolidationOrderV15 = W15K3bConsolidationOrderV15;
pub type ConsolidationFactorsV15 = W15K3bConsolidationFactorsV15;

impl W15K3bConsolidationOrderV15 {
    pub fn validate(&self, c: &W15K3bConfigV15) -> Result<(), CbPricingError> {
        if self.order_id.is_empty()
            || self.court != c.court
            || self.parent_id != c.parent_id
            || self.subsidiary_id != c.subsidiary_id
            || self.issued_at != c.acceptance_at
            || !self.effective
            || !c.consolidation_evidence.contains(&self.evidence_id)
            || !self.factors.sufficient()
        {
            return Err(error("invalid/frozen court consolidation order"));
        }
        Ok(())
    }
}

pub fn issue_w15_consolidation_order_v15(
    c: &W15K3bConfigV15,
    order_id: String,
    evidence_id: String,
    factors: W15K3bConsolidationFactorsV15,
) -> Result<W15K3bConsolidationOrderV15, CbPricingError> {
    let order = W15K3bConsolidationOrderV15 {
        order_id,
        court: c.court.clone(),
        issued_at: c.acceptance_at.clone(),
        parent_id: c.parent_id.clone(),
        subsidiary_id: c.subsidiary_id.clone(),
        evidence_id,
        factors,
        effective: true,
    };
    order.validate(c)?;
    Ok(order)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum W15K3bTrustExceptionV15 {
    PreTrustPriorityRight,
    TrustAdministrationDebt,
    TrustPropertyTax,
    OtherStatutory,
}

/// A claim-scoped court finding, not a blanket licence to sweep a trust.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3bTrustEnforcementFindingV15 {
    pub court: ActorIdV11,
    pub evidence_id: String,
    /// None denotes a proven EBL Arts. 31-33 revocation (including a sham trust).
    pub exception: Option<W15K3bTrustExceptionV15>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3bTrustRegistryBindingV15 {
    pub trust_id: String,
    pub registry_id: String,
    pub registered: bool,
    pub settlor: ActorIdV11,
    pub trustee: ActorIdV11,
    pub beneficiary: ActorIdV11,
    pub segregated: bool,
    pub segregated_account_id: String,
    pub exceptions: BTreeSet<W15K3bTrustExceptionV15>,
    /// Claim IDs, or fruit IDs for taxes on detached trust fruit.
    pub enforcement_findings: BTreeMap<String, W15K3bTrustEnforcementFindingV15>,
}

pub type TrustRegistryBindingV15 = W15K3bTrustRegistryBindingV15;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3bGuaranteeV15 {
    pub guarantee_id: String,
    pub principal_claim_id: String,
    pub guarantor: W15K3bDomainV15,
    pub guaranteed_fen: ExactRatio,
    pub paid_fen: ExactRatio,
    pub recourse_claim_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3bClaimV15 {
    pub claim_id: String,
    pub root_debt_id: String,
    pub creditor: ActorIdV11,
    pub debtor: W15K3bDomainV15,
    pub priority: W15K3bPriorityV15,
    pub admitted_fen: ExactRatio,
    pub cash_satisfied_fen: ExactRatio,
    pub noncash_satisfied_fen: ExactRatio,
    pub discharged_fen: ExactRatio,
    pub remaining_fen: ExactRatio,
    pub estate_participation_basis_fen: ExactRatio,
    pub estate_receipts_fen: ExactRatio,
    pub security_receipts_fen: ExactRatio,
    pub collateral_fen: ExactRatio,
    pub intercompany_pair_id: Option<String>,
    pub guarantee_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3bTrustLotV15 {
    pub lot_id: String,
    pub trust_id: String,
    pub listed_subsidiary: ActorIdV11,
    pub property: Vec<EbPropertyIntervalV10>,
    pub principal_fen: Fen,
    pub cash_fen: Fen,
    pub cb_reserve_fen: Fen,
    pub eb_units_issued: u64,
    pub eb_units_retired: u64,
    pub eb_units_outstanding: u64,
    pub cb_units_issued: u64,
    pub cb_units_retired: u64,
    pub cb_units_outstanding: u64,
    pub beneficiary_claim_ids: BTreeSet<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3bDetachedFruitV15 {
    pub fruit_id: String,
    pub source_lot_id: String,
    pub origin: W15K3bDomainV15,
    pub gross_fen: ExactRatio,
    pub tax_fen: ExactRatio,
    pub net_fen: ExactRatio,
    pub beneficiary: ActorIdV11,
    pub tax_recipient: ActorIdV11,
    pub paid: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3bIntercompanyProofV15 {
    pub pair_id: String,
    pub debit_claim_id: String,
    pub credit_claim_id: String,
    pub admitted_debit_fen: ExactRatio,
    pub admitted_credit_fen: ExactRatio,
    pub extinguished_fen: ExactRatio,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum W15K3bActionV15 {
    Wait,
    ChooseSeparate,
    ChooseConsolidate {
        evidence_id: String,
    },
    SegregateTrust {
        lot_id: String,
    },
    ReturnTrustProperty {
        lot_id: String,
        fen: Fen,
    },
    /// Interval-aware form used when title (rather than cash) is returned.
    ReturnTrustPropertyInterval {
        lot_id: String,
        property: EbPropertyIntervalV10,
        beneficiary: ActorIdV11,
    },
    ResolveFruit {
        fruit_id: String,
    },
    ProveGuarantee {
        claim_id: String,
        fen: ExactRatio,
    },
    PayGuarantee {
        guarantee_id: String,
        fen: Fen,
    },
    ExtinguishIntercompany {
        pair_id: String,
    },
    PayRank {
        claim_id: String,
        fen: Fen,
    },
    ExerciseRecourse {
        recourse_claim_id: String,
        fen: Fen,
    },
    ContinueContract {
        contract_id: String,
    },
    RejectContract {
        contract_id: String,
        damage_claim_id: String,
    },
    RedeemPledge {
        claim_id: String,
        fen: Fen,
    },
    ReleasePledge {
        claim_id: String,
    },
    Vote {
        plan_id: String,
        class: W15K3bPriorityV15,
        attends: bool,
        yes: bool,
        admitted_fen: ExactRatio,
    },
    ConfirmPlan {
        plan_id: String,
    },
    Perform {
        obligation_id: String,
        fen: Fen,
    },
    RequestFailure {
        plan_id: String,
    },
    Finish,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3bStageV15 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, W15K3bActionV15)>,
}

#[derive(Clone, Debug)]
pub struct W15K3bNodeV15 {
    pub at: InstitutionalInstant,
    pub kind: W15K3bNodeKindV15,
    pub stages: Vec<W15K3bStageV15>,
    pub successors: Vec<ExactEdgeV11>,
    pub equity_mark_fen: ExactRatio,
}

impl PartialEq for W15K3bNodeV15 {
    fn eq(&self, other: &Self) -> bool {
        self.at == other.at
            && self.kind == other.kind
            && self.stages == other.stages
            && self.equity_mark_fen == other.equity_mark_fen
            && self.successors.len() == other.successors.len()
            && self.successors.iter().zip(&other.successors).all(|(a, b)| {
                a.child == b.child && a.probability == b.probability && a.discount == b.discount
            })
    }
}
impl Eq for W15K3bNodeV15 {}

#[derive(Clone, Debug)]
pub struct W15K3bConfigV15 {
    pub calendar: ChinaExchangeCalendar,
    pub parent_id: String,
    pub subsidiary_id: String,
    pub court: ActorIdV11,
    pub administrator: ActorIdV11,
    pub trustee: ActorIdV11,
    pub acceptance_at: InstitutionalInstant,
    pub administrator_election_deadline: InstitutionalInstant,
    pub trust_return_at: InstitutionalInstant,
    pub fruit_record_at: InstitutionalInstant,
    pub fruit_pay_at: InstitutionalInstant,
    pub plan_vote_at: InstitutionalInstant,
    pub plan_confirmation_at: InstitutionalInstant,
    pub first_due_at: InstitutionalInstant,
    pub cure_through_at: InstitutionalInstant,
    pub liquidation_at: InstitutionalInstant,
    pub consolidation_evidence: BTreeSet<String>,
    /// Court orders are keyed by a stable order id (callers may also use the
    /// evidence id as the key).  Selection always matches the order's typed
    /// `evidence_id`, never a substring convention.
    pub consolidation_orders: BTreeMap<String, W15K3bConsolidationOrderV15>,
    pub trust_registry_bindings: BTreeMap<String, W15K3bTrustRegistryBindingV15>,
    pub initial: W15K3bStateV15,
    pub nodes: Vec<W15K3bNodeV15>,
    pub limits: ExactVerifyConfigV11,
    pub max_actions_per_stage: usize,
}

impl PartialEq for W15K3bConfigV15 {
    fn eq(&self, other: &Self) -> bool {
        self.calendar == other.calendar
            && self.parent_id == other.parent_id
            && self.subsidiary_id == other.subsidiary_id
            && self.court == other.court
            && self.administrator == other.administrator
            && self.trustee == other.trustee
            && self.acceptance_at == other.acceptance_at
            && self.administrator_election_deadline == other.administrator_election_deadline
            && self.trust_return_at == other.trust_return_at
            && self.fruit_record_at == other.fruit_record_at
            && self.fruit_pay_at == other.fruit_pay_at
            && self.plan_vote_at == other.plan_vote_at
            && self.plan_confirmation_at == other.plan_confirmation_at
            && self.first_due_at == other.first_due_at
            && self.cure_through_at == other.cure_through_at
            && self.liquidation_at == other.liquidation_at
            && self.consolidation_evidence == other.consolidation_evidence
            && self.consolidation_orders == other.consolidation_orders
            && self.trust_registry_bindings == other.trust_registry_bindings
            && self.initial == other.initial
            && self.nodes == other.nodes
            && self.limits.scope as u8 == other.limits.scope as u8
            && self.limits.epsilon_fen == other.limits.epsilon_fen
            && self.limits.max_histories == other.limits.max_histories
            && self.limits.max_action_evaluations == other.limits.max_action_evaluations
            && self.limits.max_depth == other.limits.max_depth
            && self.max_actions_per_stage == other.max_actions_per_stage
    }
}
impl Eq for W15K3bConfigV15 {}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct W15K3bStateV15 {
    pub last_at: Option<InstitutionalInstant>,
    pub regime: Option<W15K3bRegimeV15>,
    pub active_consolidation_order_id: Option<String>,
    pub domain_cash_fen: BTreeMap<W15K3bDomainV15, Fen>,
    pub domain_residual_fen: BTreeMap<W15K3bDomainV15, ExactValueV11>,
    pub trust_lots: Vec<W15K3bTrustLotV15>,
    pub returned_trust_property: Vec<(ActorIdV11, EbPropertyIntervalV10)>,
    pub fruits: Vec<W15K3bDetachedFruitV15>,
    pub claims: Vec<W15K3bClaimV15>,
    pub guarantees: Vec<W15K3bGuaranteeV15>,
    pub intercompany: Vec<W15K3bIntercompanyProofV15>,
    pub payments: BTreeMap<(String, W15K3bDomainV15), Fen>,
    pub elected_contracts: BTreeMap<String, bool>,
    pub released_pledges: BTreeSet<String>,
    pub plan_ballots: BTreeMap<(String, W15K3bPriorityV15, ActorIdV11), (bool, bool, ExactRatio)>,
    pub confirmed_plan: Option<String>,
    pub plan_failed: bool,
    pub tax_paid_fen: Fen,
    pub finished: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W15K3bTransitionV15 {
    pub state: W15K3bStateV15,
    pub cash_residual_fen: ExactValueV11,
    pub trust_residual_fen: ExactValueV11,
    pub title_residual: i128,
    pub claim_residual_fen: ExactValueV11,
}

#[derive(Clone, Debug)]
pub struct W15K3bDeviationReportV15 {
    pub certificate: ExactCertificateV11,
    pub max_unilateral_deviation_fen: ExactRatio,
}

impl PartialEq for W15K3bDeviationReportV15 {
    fn eq(&self, other: &Self) -> bool {
        self.max_unilateral_deviation_fen == other.max_unilateral_deviation_fen
            && self.certificate == other.certificate
    }
}
impl Eq for W15K3bDeviationReportV15 {}

fn error(message: &str) -> CbPricingError {
    CbPricingError::InvalidInput(message.into())
}

fn ratio_zero() -> ExactRatio {
    ExactRatio::integer(0)
}

fn ratio_is_zero(r: &ExactRatio) -> bool {
    r.numerator == 0
}

fn ratio_positive(r: &ExactRatio) -> bool {
    r.numerator > 0
}

fn ratio_le(a: &ExactRatio, b: &ExactRatio) -> Result<bool, CbPricingError> {
    Ok(a.checked_cmp(b)? != Ordering::Greater)
}

fn ratio_div(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    let a = a.checked()?;
    let b = b.checked()?;
    if b.numerator == 0 {
        return Err(error("exact ratio division by zero"));
    }
    ExactRatio::new(
        a.numerator
            .checked_mul(b.denominator)
            .ok_or_else(v11_numeric)?,
        a.denominator
            .checked_mul(b.numerator)
            .ok_or_else(v11_numeric)?,
    )
}

fn value_ratio(r: &ExactRatio) -> Result<ExactValueV11, CbPricingError> {
    let r = r.checked()?;
    ExactValueV11::new(
        i128::try_from(r.numerator).map_err(|_| v11_numeric())?,
        r.denominator,
    )
}

fn interval_overlap(a: &EbPropertyIntervalV10, b: &EbPropertyIntervalV10) -> bool {
    a.lot_id == b.lot_id && a.start < b.end && b.start < a.end
}

fn interval_quantity(p: &EbPropertyIntervalV10) -> Result<i128, CbPricingError> {
    if p.lot_id.is_empty() || p.start < 0 || p.end <= p.start {
        return Err(error("invalid trust property interval"));
    }
    let width = p.end.checked_sub(p.start).ok_or_else(v11_numeric)?;
    Ok(i128::from(width))
}

fn validate_intervals<'a>(
    intervals: impl IntoIterator<Item = &'a EbPropertyIntervalV10>,
) -> Result<(), CbPricingError> {
    let original = intervals.into_iter().collect::<Vec<_>>();
    let mut rows = original.clone();
    rows.sort_by(|a, b| (&a.lot_id, a.start, a.end).cmp(&(&b.lot_id, b.start, b.end)));
    if rows != original {
        return Err(error("title intervals are not deterministically sorted"));
    }
    for pair in rows.windows(2) {
        if interval_overlap(pair[0], pair[1]) {
            return Err(error("overlapping title intervals"));
        }
    }
    for p in rows {
        interval_quantity(p)?;
    }
    Ok(())
}

fn claim<'a>(s: &'a W15K3bStateV15, id: &str) -> Result<&'a W15K3bClaimV15, CbPricingError> {
    s.claims
        .iter()
        .find(|c| c.claim_id == id)
        .ok_or_else(|| invalid_action("unknown W15-K3B claim"))
}

fn claim_mut<'a>(
    s: &'a mut W15K3bStateV15,
    id: &str,
) -> Result<&'a mut W15K3bClaimV15, CbPricingError> {
    s.claims
        .iter_mut()
        .find(|c| c.claim_id == id)
        .ok_or_else(|| invalid_action("unknown W15-K3B claim"))
}

fn debit_domain(s: &mut W15K3bStateV15, d: &W15K3bDomainV15, q: Fen) -> Result<(), CbPricingError> {
    let x = s
        .domain_cash_fen
        .get_mut(d)
        .ok_or_else(|| error("unknown estate/trust cash account"))?;
    *x = x
        .checked_sub(q)
        .ok_or_else(|| error("unfunded estate/trust cash"))?;
    Ok(())
}

fn credit_domain(
    s: &mut W15K3bStateV15,
    d: &W15K3bDomainV15,
    q: Fen,
) -> Result<(), CbPricingError> {
    let x = s.domain_cash_fen.entry(d.clone()).or_default();
    *x = x.checked_add(q).ok_or_else(v11_numeric)?;
    Ok(())
}

fn move_ratio(
    s: &mut W15K3bStateV15,
    from: &W15K3bDomainV15,
    to: &W15K3bDomainV15,
    amount: &ExactRatio,
) -> Result<(), CbPricingError> {
    let whole = amount.floor()?;
    if whole > 0 {
        debit_domain(s, from, whole)?;
        credit_domain(s, to, whole)?;
    }
    let residual = amount.minus(&ExactRatio::integer(whole))?;
    if residual.numerator > 0 {
        let value = value_ratio(&residual)?;
        let old_from = s
            .domain_residual_fen
            .get(from)
            .cloned()
            .unwrap_or(ExactValueV11::from_fen(0)?);
        s.domain_residual_fen
            .insert(from.clone(), old_from.checked_sub(&value)?);
        let old_to = s
            .domain_residual_fen
            .get(to)
            .cloned()
            .unwrap_or(ExactValueV11::from_fen(0)?);
        s.domain_residual_fen
            .insert(to.clone(), old_to.checked_add(&value)?);
    }
    Ok(())
}

fn invalid_action(message: &str) -> CbPricingError {
    error(&format!("InvalidAction: {message}"))
}

fn authorization_error() -> CbPricingError {
    error("Authorization: actor does not own this W15-K3B role, claim or property")
}

fn domain_id(domain: &W15K3bDomainV15) -> &str {
    match domain {
        W15K3bDomainV15::ParentEstate(id)
        | W15K3bDomainV15::SubsidiaryEstate(id)
        | W15K3bDomainV15::EbTrust(id)
        | W15K3bDomainV15::CbReserve(id) => id,
    }
}

fn trust_binding<'a>(
    c: &'a W15K3bConfigV15,
    trust_id: &str,
) -> Result<&'a W15K3bTrustRegistryBindingV15, CbPricingError> {
    c.trust_registry_bindings
        .get(trust_id)
        .ok_or_else(|| invalid_action("trust has no registry binding"))
}

fn lot_binding<'a>(
    c: &'a W15K3bConfigV15,
    s: &W15K3bStateV15,
    lot_id: &str,
) -> Result<&'a W15K3bTrustRegistryBindingV15, CbPricingError> {
    let lot = s
        .trust_lots
        .iter()
        .find(|lot| lot.lot_id == lot_id)
        .ok_or_else(|| invalid_action("unknown trust lot"))?;
    trust_binding(c, &lot.trust_id)
}

fn domain_trust_binding<'a>(
    c: &'a W15K3bConfigV15,
    domain: &W15K3bDomainV15,
) -> Result<Option<&'a W15K3bTrustRegistryBindingV15>, CbPricingError> {
    if let W15K3bDomainV15::EbTrust(id) = domain {
        return trust_binding(c, id).map(Some);
    }
    // A different domain tag must not launder a segregated trust account.
    Ok(c.trust_registry_bindings.values().find(|binding| {
        binding.segregated_account_id == domain_id(domain) || binding.trust_id == domain_id(domain)
    }))
}

fn require_trust_enforcement(
    binding: &W15K3bTrustRegistryBindingV15,
    claim_id: &str,
) -> Result<(), CbPricingError> {
    if !binding.registered || binding.enforcement_findings.contains_key(claim_id) {
        return Ok(());
    }
    Err(invalid_action(
        "Trust Law Arts. 15-17: trust property is bankruptcy-remote; no claim-specific exception or revocation finding",
    ))
}

fn check_trust_claim_movement(
    c: &W15K3bConfigV15,
    s: &W15K3bStateV15,
    domain: &W15K3bDomainV15,
    claim_id: &str,
) -> Result<(), CbPricingError> {
    if let Some(binding) = domain_trust_binding(c, domain)? {
        let target = claim(s, claim_id)?;
        let beneficiary_return = binding.registered
            && binding.segregated
            && target.priority == W15K3bPriorityV15::TrustReturn
            && target.creditor == binding.beneficiary
            && s.trust_lots.iter().any(|lot| {
                lot.trust_id == binding.trust_id && lot.beneficiary_claim_ids.contains(claim_id)
            });
        if !beneficiary_return {
            require_trust_enforcement(binding, claim_id)?;
        }
    }
    Ok(())
}

fn check_trust_extinguishment(
    c: &W15K3bConfigV15,
    s: &W15K3bStateV15,
    claim_id: &str,
) -> Result<(), CbPricingError> {
    let target = claim(s, claim_id)?;
    let owner = W15K3bDomainV15::CbReserve(target.creditor.0.clone());
    for domain in [&target.debtor, &owner] {
        if let Some(binding) = domain_trust_binding(c, domain)? {
            require_trust_enforcement(binding, claim_id)?;
        }
    }
    Ok(())
}

fn debit_claim_domain(
    c: &W15K3bConfigV15,
    s: &mut W15K3bStateV15,
    domain: &W15K3bDomainV15,
    claim_id: &str,
    fen: Fen,
) -> Result<(), CbPricingError> {
    check_trust_claim_movement(c, s, domain, claim_id)?;
    if s.regime == Some(W15K3bRegimeV15::SubstantiveConsolidation)
        && matches!(
            domain,
            W15K3bDomainV15::ParentEstate(_) | W15K3bDomainV15::SubsidiaryEstate(_)
        )
    {
        let sources = s
            .domain_cash_fen
            .keys()
            .filter(|d| same_estate(s, d, domain))
            .cloned()
            .collect::<Vec<_>>();
        let mut left = fen;
        for source in sources {
            let q = left.min(s.domain_cash_fen.get(&source).copied().unwrap_or(0));
            debit_domain(s, &source, q)?;
            left -= q;
        }
        if left != 0 {
            return Err(invalid_action("consolidated estate lacks cash"));
        }
        Ok(())
    } else {
        debit_domain(s, domain, fen)
    }
}

fn node_accepts_action(
    kind: W15K3bNodeKindV15,
    action: &W15K3bActionV15,
    s: &W15K3bStateV15,
) -> Result<bool, CbPricingError> {
    use W15K3bActionV15 as A;
    use W15K3bNodeKindV15 as N;
    Ok(match kind {
        N::Acceptance => matches!(
            action,
            A::Wait | A::ChooseSeparate | A::ChooseConsolidate { .. }
        ),
        N::TrustSegregation => matches!(action, A::Wait | A::SegregateTrust { .. }),
        N::TrustReturn => {
            matches!(
                action,
                A::Wait
                    | A::SegregateTrust { .. }
                    | A::ReturnTrustProperty { .. }
                    | A::ReturnTrustPropertyInterval { .. }
            ) || matches!(action, A::PayRank { claim_id, .. }
            if claim(s, claim_id)?.priority == W15K3bPriorityV15::TrustReturn)
        }
        N::FruitAndTax => matches!(action, A::Wait | A::ResolveFruit { .. }),
        N::Claims => matches!(
            action,
            A::Wait
                | A::ProveGuarantee { .. }
                | A::PayGuarantee { .. }
                | A::ExtinguishIntercompany { .. }
                | A::ExerciseRecourse { .. }
        ),
        N::PlanVote => matches!(action, A::Wait | A::Vote { .. }),
        N::CourtConfirmation => matches!(action, A::Wait | A::ConfirmPlan { .. }),
        N::Waterfall | N::Execution => matches!(
            action,
            A::Wait | A::PayRank { .. } | A::PayGuarantee { .. } | A::ExerciseRecourse { .. }
        ),
        N::Failure => matches!(action, A::Wait | A::RequestFailure { .. }),
        N::Terminal => matches!(action, A::Wait | A::Finish),
        N::ContinueReject => matches!(
            action,
            A::Wait | A::ContinueContract { .. } | A::RejectContract { .. }
        ),
        N::PledgeRedemption => matches!(
            action,
            A::Wait | A::RedeemPledge { .. } | A::ReleasePledge { .. }
        ),
        N::BankruptcyExpense
        | N::Secured
        | N::Employee
        | N::TaxSocial
        | N::Ordinary
        | N::EquityResidual => {
            matches!(action, A::Wait)
                || matches!(action, A::PayRank { claim_id, .. } if {
                    let priority = claim(s, claim_id)?.priority;
                    matches!((kind, priority),
                        (N::BankruptcyExpense, W15K3bPriorityV15::BankruptcyExpense)
                        | (N::Secured, W15K3bPriorityV15::Secured)
                        | (N::Employee, W15K3bPriorityV15::Employee)
                        | (N::TaxSocial, W15K3bPriorityV15::TaxSocial)
                        | (N::Ordinary, W15K3bPriorityV15::Ordinary)
                        | (N::EquityResidual, W15K3bPriorityV15::Equity | W15K3bPriorityV15::EquityResidual))
                })
        }
        N::Performance => matches!(action, A::Wait | A::Perform { .. }),
    })
}

fn actor_authorized(
    c: &W15K3bConfigV15,
    s: &W15K3bStateV15,
    actor: &ActorIdV11,
    kind: W15K3bNodeKindV15,
    action: &W15K3bActionV15,
) -> Result<bool, CbPricingError> {
    use W15K3bActionV15 as A;
    use W15K3bNodeKindV15 as N;
    Ok(match action {
        A::Wait => match kind {
            N::Acceptance | N::CourtConfirmation | N::Failure => actor == &c.court,
            N::TrustSegregation | N::TrustReturn => {
                actor == &c.administrator
                    || c.trust_registry_bindings
                        .values()
                        .any(|binding| actor == &binding.trustee)
            }
            N::Claims | N::Waterfall | N::Execution => {
                actor == &c.administrator
                    || s.claims.iter().any(|claim| actor == &claim.creditor)
                    || s.guarantees
                        .iter()
                        .any(|guarantee| actor.0 == domain_id(&guarantee.guarantor))
            }
            N::PlanVote => s.claims.iter().any(|claim| actor == &claim.creditor),
            N::PledgeRedemption => s
                .claims
                .iter()
                .any(|claim| actor == &claim.creditor && ratio_positive(&claim.collateral_fen)),
            N::FruitAndTax
            | N::ContinueReject
            | N::BankruptcyExpense
            | N::Secured
            | N::Employee
            | N::TaxSocial
            | N::Ordinary
            | N::EquityResidual
            | N::Performance
            | N::Terminal => actor == &c.administrator,
        },
        A::ChooseSeparate
        | A::ChooseConsolidate { .. }
        | A::ConfirmPlan { .. }
        | A::RequestFailure { .. } => actor == &c.court,
        A::SegregateTrust { lot_id } | A::ReturnTrustProperty { lot_id, .. } => {
            actor == &lot_binding(c, s, lot_id)?.trustee || actor == &c.administrator
        }
        A::ReturnTrustPropertyInterval { lot_id, .. } => {
            actor == &lot_binding(c, s, lot_id)?.trustee
        }
        A::ResolveFruit { .. }
        | A::ExtinguishIntercompany { .. }
        | A::PayRank { .. }
        | A::ContinueContract { .. }
        | A::RejectContract { .. }
        | A::Perform { .. }
        | A::Finish => actor == &c.administrator,
        A::ProveGuarantee { claim_id, .. } => actor == &claim(s, claim_id)?.creditor,
        A::PayGuarantee { guarantee_id, .. } => s.guarantees.iter().any(|guarantee| {
            guarantee.guarantee_id == *guarantee_id && actor.0 == domain_id(&guarantee.guarantor)
        }),
        A::ExerciseRecourse {
            recourse_claim_id, ..
        } => {
            actor == &claim(s, recourse_claim_id)?.creditor
                && s.guarantees.iter().any(|guarantee| {
                    guarantee.recourse_claim_id == *recourse_claim_id
                        && actor.0 == domain_id(&guarantee.guarantor)
                })
        }
        A::RedeemPledge { claim_id, .. } | A::ReleasePledge { claim_id } => {
            let claim = claim(s, claim_id)?;
            actor == &claim.creditor && ratio_positive(&claim.collateral_fen)
        }
        A::Vote { class, .. } => s
            .claims
            .iter()
            .any(|claim| actor == &claim.creditor && claim.priority == *class),
    })
}

fn validate_claim(
    c: &W15K3bConfigV15,
    s: &W15K3bStateV15,
    x: &W15K3bClaimV15,
) -> Result<(), CbPricingError> {
    if x.claim_id.is_empty()
        || x.root_debt_id.is_empty()
        || x.creditor.0.is_empty()
        || !ratio_positive(&x.admitted_fen)
    {
        return Err(error("invalid admitted W15-K3B claim"));
    }
    x.admitted_fen.checked()?;
    x.cash_satisfied_fen.checked()?;
    x.noncash_satisfied_fen.checked()?;
    x.discharged_fen.checked()?;
    x.remaining_fen.checked()?;
    x.estate_participation_basis_fen.checked()?;
    x.estate_receipts_fen.checked()?;
    x.security_receipts_fen.checked()?;
    x.collateral_fen.checked()?;
    let sum = x
        .cash_satisfied_fen
        .plus(&x.noncash_satisfied_fen)?
        .plus(&x.discharged_fen)?
        .plus(&x.remaining_fen)?;
    if sum != x.admitted_fen {
        return Err(error("claim decomposition does not conserve admitted debt"));
    }
    if x.estate_receipts_fen != x.cash_satisfied_fen.plus(&x.noncash_satisfied_fen)? {
        return Err(error(
            "estate receipts must retain both cash and noncash satisfaction",
        ));
    }
    if !ratio_le(&x.estate_receipts_fen, &x.estate_participation_basis_fen)?
        || !ratio_le(&x.security_receipts_fen, &x.collateral_fen)?
    {
        return Err(error(
            "claim receipt exceeds its participation/security cap",
        ));
    }
    if matches!(x.debtor, W15K3bDomainV15::ParentEstate(ref id) if id != &c.parent_id)
        || matches!(x.debtor, W15K3bDomainV15::SubsidiaryEstate(ref id) if id != &c.subsidiary_id)
    {
        return Err(error(
            "claim debtor is not bound to configured legal entity",
        ));
    }
    if let Some(pair) = &x.intercompany_pair_id
        && pair.is_empty()
    {
        return Err(error("empty intercompany pair id"));
    }
    if let Some(gid) = &x.guarantee_id
        && !s
            .guarantees
            .iter()
            .any(|g| &g.guarantee_id == gid && g.principal_claim_id == x.claim_id)
    {
        return Err(authorization_error());
    }
    Ok(())
}

fn validate_trust_registry(c: &W15K3bConfigV15, s: &W15K3bStateV15) -> Result<(), CbPricingError> {
    let mut accounts = BTreeSet::new();
    let mut registries = BTreeSet::new();
    for (trust_id, binding) in &c.trust_registry_bindings {
        if trust_id.trim().is_empty()
            || trust_id != &binding.trust_id
            || binding.settlor.0.trim().is_empty()
            || binding.trustee.0.trim().is_empty()
            || binding.beneficiary.0.trim().is_empty()
            || binding.segregated_account_id.trim().is_empty()
            || !accounts.insert(&binding.segregated_account_id)
            || binding.registered
                && (binding.registry_id.trim().is_empty()
                    || !registries.insert(&binding.registry_id))
            || binding.segregated
                && [
                    &binding.settlor.0,
                    &binding.trustee.0,
                    &binding.beneficiary.0,
                    &c.parent_id,
                    &c.subsidiary_id,
                ]
                .contains(&&binding.segregated_account_id)
            || trust_id == &c.parent_id
            || trust_id == &c.subsidiary_id
        {
            return Err(error(
                "invalid trust registry identity/registration/segregated account binding",
            ));
        }
        let mut proven_exceptions = BTreeSet::new();
        for (scope, finding) in &binding.enforcement_findings {
            if finding.court != c.court || finding.evidence_id.trim().is_empty() {
                return Err(authorization_error());
            }
            let bound_claim = s.claims.iter().any(|claim| claim.claim_id == *scope);
            let bound_tax = finding.exception == Some(W15K3bTrustExceptionV15::TrustPropertyTax)
                && s.fruits.iter().any(|fruit| {
                    fruit.fruit_id == *scope
                        && s.trust_lots.iter().any(|lot| {
                            lot.lot_id == fruit.source_lot_id && lot.trust_id == *trust_id
                        })
                });
            if scope.is_empty()
                || !bound_claim && !bound_tax
                || bound_claim && s.fruits.iter().any(|fruit| fruit.fruit_id == *scope)
            {
                return Err(error(
                    "trust enforcement finding has no claim/fruit binding",
                ));
            }
            if let Some(exception) = finding.exception {
                proven_exceptions.insert(exception);
            }
        }
        if binding.exceptions != proven_exceptions {
            return Err(error(
                "Art. 17 exception lacks a claim-scoped court finding",
            ));
        }
    }
    for binding in c.trust_registry_bindings.values() {
        if binding.segregated_account_id != binding.trust_id && accounts.contains(&binding.trust_id)
        {
            return Err(error("trust account aliases another trust identity"));
        }
    }
    for domain in s
        .domain_cash_fen
        .keys()
        .chain(s.domain_residual_fen.keys())
        .chain(s.claims.iter().map(|claim| &claim.debtor))
        .chain(s.guarantees.iter().map(|guarantee| &guarantee.guarantor))
        .chain(s.payments.keys().map(|(_, domain)| domain))
    {
        if domain_id(domain).trim().is_empty() {
            return Err(error("empty estate/trust account owner"));
        }
        domain_trust_binding(c, domain)?;
    }
    Ok(())
}

/// Validate the substantive-consolidation ledger and statutory clock geometry.
pub fn validate_w15_k3b(c: &W15K3bConfigV15, s: &W15K3bStateV15) -> Result<(), CbPricingError> {
    if c.parent_id.is_empty()
        || c.subsidiary_id.is_empty()
        || c.parent_id == c.subsidiary_id
        || c.court.0.is_empty()
        || c.administrator.0.is_empty()
        || c.trustee.0.is_empty()
        || c.max_actions_per_stage == 0
        || c.nodes.is_empty()
    {
        return Err(error("invalid W15-K3B identity/menu"));
    }
    if c.nodes[0].at != c.acceptance_at {
        return Err(error("root node must occur at acceptance_at"));
    }
    if c.acceptance_at > c.administrator_election_deadline
        || c.administrator_election_deadline > c.trust_return_at
        || c.trust_return_at > c.fruit_record_at
        || c.fruit_record_at > c.fruit_pay_at
        || c.fruit_pay_at > c.plan_vote_at
        || c.plan_vote_at > c.plan_confirmation_at
        || c.plan_confirmation_at > c.first_due_at
        || c.first_due_at > c.cure_through_at
        || c.cure_through_at > c.liquidation_at
    {
        return Err(error("non-monotone civil/court W15-K3B clocks"));
    }
    for node in &c.nodes {
        for edge in &node.successors {
            if c.nodes
                .get(edge.child)
                .is_none_or(|child| child.at <= node.at)
            {
                return Err(error("W15-K3B edges must be strictly chronological"));
            }
        }
    }
    c.limits.epsilon_fen.checked()?;
    if c.limits.max_depth == 0
        || c.limits.max_histories == 0
        || c.limits.max_action_evaluations == 0
    {
        return Err(error("invalid W15 exact solver limits"));
    }
    if c.consolidation_orders.keys().any(String::is_empty) {
        return Err(error("consolidation order key is empty"));
    }
    match (&s.regime, &s.active_consolidation_order_id) {
        (Some(W15K3bRegimeV15::SubstantiveConsolidation), Some(order_id)) => {
            let order = c
                .consolidation_orders
                .iter()
                .find(|(key, order)| *key == order_id || order.order_id == *order_id)
                .map(|(_, order)| order)
                .ok_or_else(|| error("active consolidation order is not registered"))?;
            order.validate(c)?;
        }
        (Some(W15K3bRegimeV15::SubstantiveConsolidation), None) => {
            if c.consolidation_evidence.is_empty()
                || !c
                    .consolidation_orders
                    .values()
                    .any(|order| order.validate(c).is_ok())
            {
                return Err(error("substantive consolidation lacks a valid court order"));
            }
        }
        (None, Some(_)) => return Err(error("consolidation order selected before regime")),
        _ => {}
    }
    validate_trust_registry(c, s)?;
    for (d, r) in &s.domain_residual_fen {
        if domain_id(d).is_empty() || r.denominator == 0 {
            return Err(error("invalid signed residual ledger"));
        }
    }
    let mut lot_ids = BTreeSet::new();
    let mut all_intervals = Vec::new();
    for lot in &s.trust_lots {
        if lot.lot_id.is_empty()
            || lot.trust_id.is_empty()
            || lot.listed_subsidiary.0.is_empty()
            || !lot_ids.insert(lot.lot_id.clone())
        {
            return Err(error("empty/duplicate trust lot"));
        }
        if lot.eb_units_issued
            != lot
                .eb_units_retired
                .checked_add(lot.eb_units_outstanding)
                .ok_or_else(v11_numeric)?
            || lot.cb_units_issued
                != lot
                    .cb_units_retired
                    .checked_add(lot.cb_units_outstanding)
                    .ok_or_else(v11_numeric)?
        {
            return Err(error("EB/CB issued units do not conserve"));
        }
        trust_binding(c, &lot.trust_id)?;
        if lot
            .property
            .iter()
            .any(|property| property.lot_id != lot.lot_id)
        {
            return Err(error("trust property is not bound to its registered lot"));
        }
        validate_intervals(&lot.property)?;
        all_intervals.extend(lot.property.iter());
    }
    validate_intervals(all_intervals)?;
    let returned = s.returned_trust_property.clone();
    let returned_sorted = {
        let mut sorted = returned.clone();
        sorted.sort_by(|a, b| {
            (&a.0, &a.1.lot_id, a.1.start, a.1.end).cmp(&(&b.0, &b.1.lot_id, b.1.start, b.1.end))
        });
        sorted
    };
    if returned != returned_sorted {
        return Err(error(
            "returned title intervals are not deterministically sorted",
        ));
    }
    for (beneficiary, property) in &returned {
        if beneficiary.0.is_empty() || !lot_ids.contains(&property.lot_id) {
            return Err(error(
                "returned title interval has no trust beneficiary/lot",
            ));
        }
        if beneficiary != &lot_binding(c, s, &property.lot_id)?.beneficiary {
            return Err(authorization_error());
        }
        interval_quantity(property)?;
        if s.trust_lots.iter().any(|lot| {
            lot.property
                .iter()
                .any(|owned| interval_overlap(owned, property))
        }) {
            return Err(error(
                "returned title interval remains in trust lot property",
            ));
        }
    }
    for (i, (_, left)) in returned.iter().enumerate() {
        for (_, right) in returned.iter().skip(i + 1) {
            if interval_overlap(left, right) {
                return Err(error("overlapping returned title intervals"));
            }
        }
    }
    for contract_id in s.elected_contracts.keys() {
        if contract_id.is_empty() {
            return Err(error("empty elected contract id"));
        }
    }
    if s.released_pledges.iter().any(String::is_empty) {
        return Err(error("empty released pledge id"));
    }
    for ((plan_id, class, actor), (attends, yes, admitted_fen)) in &s.plan_ballots {
        if plan_id.is_empty()
            || actor.0.is_empty()
            || (!attends && *yes)
            || !ratio_positive(admitted_fen)
        {
            return Err(error("invalid stored plan ballot"));
        }
        let held = s
            .claims
            .iter()
            .filter(|claim| claim.creditor == *actor && claim.priority == *class)
            .try_fold(ratio_zero(), |total, claim| total.plus(&claim.admitted_fen))?;
        // Ballots are frozen; later guarantee payments can increase recourse holdings.
        if !ratio_le(admitted_fen, &held)? {
            return Err(authorization_error());
        }
    }
    if let Some(plan_id) = &s.confirmed_plan
        && plan_id.is_empty()
    {
        return Err(error("empty confirmed plan id"));
    }
    if s.plan_failed && s.confirmed_plan.is_none() {
        return Err(error("plan failure requires a confirmed plan"));
    }
    let mut ids = BTreeSet::new();
    for x in &s.claims {
        if !ids.insert(x.claim_id.clone()) {
            return Err(error("duplicate W15 claim id"));
        }
        validate_claim(c, s, x)?;
    }
    for lot in &s.trust_lots {
        let binding = trust_binding(c, &lot.trust_id)?;
        for claim_id in &lot.beneficiary_claim_ids {
            if claim(s, claim_id)?.creditor != binding.beneficiary {
                return Err(authorization_error());
            }
        }
    }
    let mut gids = BTreeSet::new();
    for g in &s.guarantees {
        if g.guarantee_id.is_empty()
            || !gids.insert(g.guarantee_id.clone())
            || !ids.contains(&g.principal_claim_id)
        {
            return Err(error("unbound guarantee"));
        }
        g.guaranteed_fen.checked()?;
        g.paid_fen.checked()?;
        if !ratio_le(&g.paid_fen, &g.guaranteed_fen)? {
            return Err(error("guarantee paid slice exceeds admitted cap"));
        }
        if g.recourse_claim_id.is_empty() {
            return Err(error("guarantee recourse claim is empty"));
        }
        let principal = claim(s, &g.principal_claim_id)?;
        let recourse = claim(s, &g.recourse_claim_id)?;
        if g.principal_claim_id == g.recourse_claim_id
            || principal.guarantee_id.as_deref() != Some(g.guarantee_id.as_str())
            || recourse.creditor.0 != domain_id(&g.guarantor)
            || recourse.root_debt_id != principal.root_debt_id
        {
            return Err(authorization_error());
        }
        let covered = g
            .paid_fen
            .plus(&recourse.admitted_fen)?
            .plus(&principal.remaining_fen)?;
        if covered.checked_cmp(&principal.admitted_fen)?.is_gt() {
            return Err(error(
                "guarantee proof/recourse/residual exceeds admitted debt",
            ));
        }
    }
    let mut pids = BTreeSet::new();
    for p in &s.intercompany {
        if p.pair_id.is_empty()
            || !pids.insert(p.pair_id.clone())
            || p.debit_claim_id == p.credit_claim_id
        {
            return Err(error("invalid intercompany proof"));
        }
        p.admitted_debit_fen.checked()?;
        p.admitted_credit_fen.checked()?;
        p.extinguished_fen.checked()?;
        if ratio_positive(&p.extinguished_fen) {
            for id in [&p.debit_claim_id, &p.credit_claim_id] {
                check_trust_extinguishment(c, s, id)?;
            }
        }
        let lesser = if v11_ratio_cmp(&p.admitted_debit_fen, &p.admitted_credit_fen)?.is_le() {
            &p.admitted_debit_fen
        } else {
            &p.admitted_credit_fen
        };
        if matches!(s.regime, Some(W15K3bRegimeV15::SubstantiveConsolidation))
            && p.extinguished_fen != *lesser
        {
            return Err(error(
                "consolidated intercompany extinguishment must be lesser-of",
            ));
        }
        if matches!(s.regime, Some(W15K3bRegimeV15::SeparateReorganization))
            && p.extinguished_fen.numerator > 0
        {
            return Err(error(
                "separate estates cannot extinguish intercompany debt",
            ));
        }
    }
    let mut fids = BTreeSet::new();
    for f in &s.fruits {
        if f.fruit_id.is_empty() || !fids.insert(f.fruit_id.clone()) || f.source_lot_id.is_empty() {
            return Err(error("invalid detached fruit identity"));
        }
        if f.gross_fen != f.tax_fen.plus(&f.net_fen)? {
            return Err(error("gross/net/tax fruit ledger mismatch"));
        }
        f.gross_fen.checked()?;
        f.tax_fen.checked()?;
        f.net_fen.checked()?;
        let binding = lot_binding(c, s, &f.source_lot_id)?;
        if f.beneficiary != binding.beneficiary || f.tax_recipient.0.trim().is_empty() {
            return Err(authorization_error());
        }
        if let Some(origin) = domain_trust_binding(c, &f.origin)?
            && origin.trust_id != binding.trust_id
        {
            return Err(error("fruit origin belongs to another trust"));
        }
    }
    Ok(())
}

/// Shared exact largest-remainder rank allocator. Fractional rows are ordered by
/// descending exact remainder and then stable id; each row receives at most one
/// residual fen.
pub fn allocate_w15_rank_v15(
    budget_fen: Fen,
    demands: &BTreeMap<String, ExactRatio>,
) -> Result<ExactFenAllocationV15, CbPricingError> {
    super::exact_largest_remainder(budget_fen, demands)
}

fn total_exact_cash(s: &W15K3bStateV15) -> Result<ExactValueV11, CbPricingError> {
    let integer = s
        .domain_cash_fen
        .values()
        .try_fold(0u128, |a, q| a.checked_add(*q).ok_or_else(v11_numeric))?;
    let mut total = ExactValueV11::from_fen(integer)?;
    for lot in &s.trust_lots {
        total = total
            .checked_add(&ExactValueV11::from_fen(lot.cash_fen)?)?
            .checked_add(&ExactValueV11::from_fen(lot.cb_reserve_fen)?)?;
    }
    for value in s.domain_residual_fen.values() {
        total = total.checked_add(value)?;
    }
    for q in s.payments.values() {
        total = total.checked_add(&ExactValueV11::from_fen(*q)?)?;
    }
    Ok(total)
}

fn total_trust(s: &W15K3bStateV15) -> Result<ExactValueV11, CbPricingError> {
    let is_trust = |d: &W15K3bDomainV15| {
        matches!(d, W15K3bDomainV15::EbTrust(_))
            || matches!(d,W15K3bDomainV15::CbReserve(id) if s.trust_lots.iter().any(|l|&l.trust_id==id))
    };
    let mut total = ExactValueV11::from_fen(0)?;
    for (d, q) in &s.domain_cash_fen {
        if is_trust(d) {
            total = total.checked_add(&ExactValueV11::from_fen(*q)?)?;
        }
    }
    for (d, q) in &s.domain_residual_fen {
        if is_trust(d) {
            total = total.checked_add(q)?;
        }
    }
    for ((_, d), q) in &s.payments {
        if is_trust(d) {
            total = total.checked_add(&ExactValueV11::from_fen(*q)?)?;
        }
    }
    for lot in &s.trust_lots {
        for q in [lot.principal_fen, lot.cash_fen, lot.cb_reserve_fen] {
            total = total.checked_add(&ExactValueV11::from_fen(q)?)?;
        }
    }
    Ok(total)
}

fn total_claim_ledger(s: &W15K3bStateV15) -> Result<ExactValueV11, CbPricingError> {
    s.claims
        .iter()
        .try_fold(ExactValueV11::from_fen(0)?, |total, claim| {
            total.checked_add(&value_ratio(&claim.admitted_fen)?)
        })
}

fn title_units(s: &W15K3bStateV15) -> Result<i128, CbPricingError> {
    let lots = s.trust_lots.iter().try_fold(0i128, |a, l| {
        let p = l.property.iter().try_fold(0i128, |x, p| {
            Ok::<_, CbPricingError>(x + interval_quantity(p)?)
        })?;
        let units = i128::from(l.eb_units_issued)
            .checked_add(i128::from(l.cb_units_issued))
            .ok_or_else(v11_numeric)?;
        a.checked_add(p)
            .and_then(|x| x.checked_add(units))
            .ok_or_else(v11_numeric)
    })?;
    s.returned_trust_property
        .iter()
        .try_fold(lots, |total, (_, property)| {
            total
                .checked_add(interval_quantity(property)?)
                .ok_or_else(v11_numeric)
        })
}

/// Signed exact deltas across all ledgers.  A valid transition returns zero in
/// every component; nonzero deltas are retained for callers to diagnose rather
/// than cast into an unsigned Fen balance.
pub fn audit_w15_conservation(
    before: &W15K3bStateV15,
    after: &W15K3bStateV15,
) -> Result<(ExactValueV11, ExactValueV11, i128, ExactValueV11), CbPricingError> {
    let cash = total_exact_cash(after)?.checked_sub(&total_exact_cash(before)?)?;
    let trust = total_trust(after)?.checked_sub(&total_trust(before)?)?;
    let title = title_units(after)?
        .checked_sub(title_units(before)?)
        .ok_or_else(v11_numeric)?;
    let claim = total_claim_ledger(after)?.checked_sub(&total_claim_ledger(before)?)?;
    Ok((cash, trust, title, claim))
}

fn check_node_clocks(c: &W15K3bConfigV15, n: &W15K3bNodeV15) -> Result<(), CbPricingError> {
    let exchange_required = matches!(
        n.kind,
        W15K3bNodeKindV15::TrustSegregation
            | W15K3bNodeKindV15::TrustReturn
            | W15K3bNodeKindV15::FruitAndTax
            | W15K3bNodeKindV15::PledgeRedemption
            | W15K3bNodeKindV15::Waterfall
            | W15K3bNodeKindV15::Execution
            | W15K3bNodeKindV15::Performance
    );
    if exchange_required && !c.calendar.is_business_day(n.at.date)? {
        return Err(error("W15-K3B exchange action falls on a closed session"));
    }
    match n.kind {
        W15K3bNodeKindV15::Acceptance if n.at != c.acceptance_at => {
            Err(error("acceptance node clock mismatch"))
        }
        W15K3bNodeKindV15::ContinueReject if n.at > c.administrator_election_deadline => {
            Err(error("Art. 18 election deadline passed"))
        }
        W15K3bNodeKindV15::TrustSegregation | W15K3bNodeKindV15::TrustReturn
            if n.at < c.trust_return_at =>
        {
            Err(error("trust return clock not released"))
        }
        W15K3bNodeKindV15::FruitAndTax if n.at < c.fruit_pay_at => {
            Err(error("fruit payment clock not released"))
        }
        W15K3bNodeKindV15::PlanVote if n.at < c.plan_vote_at => {
            Err(error("plan vote clock not released"))
        }
        W15K3bNodeKindV15::CourtConfirmation if n.at < c.plan_confirmation_at => {
            Err(error("court confirmation clock not released"))
        }
        W15K3bNodeKindV15::Failure if n.at < c.liquidation_at => {
            Err(error("failure requires court liquidation clock"))
        }
        _ => Ok(()),
    }
}

fn same_estate(s: &W15K3bStateV15, a: &W15K3bDomainV15, b: &W15K3bDomainV15) -> bool {
    a == b
        || (s.regime == Some(W15K3bRegimeV15::SubstantiveConsolidation)
            && matches!(
                a,
                W15K3bDomainV15::ParentEstate(_) | W15K3bDomainV15::SubsidiaryEstate(_)
            )
            && matches!(
                b,
                W15K3bDomainV15::ParentEstate(_) | W15K3bDomainV15::SubsidiaryEstate(_)
            ))
}

fn check_rank_order(s: &W15K3bStateV15, target: &W15K3bClaimV15) -> Result<(), CbPricingError> {
    for c in &s.claims {
        if same_estate(s, &c.debtor, &target.debtor)
            && c.priority < target.priority
            && ratio_positive(&c.remaining_fen)
        {
            return Err(error("junior waterfall payment while senior claim remains"));
        }
    }
    Ok(())
}

fn apply_action(
    c: &W15K3bConfigV15,
    s: &mut W15K3bStateV15,
    node: &W15K3bNodeV15,
    actor: &ActorIdV11,
    action: &W15K3bActionV15,
) -> Result<(), CbPricingError> {
    if actor.0.is_empty() || !actor_authorized(c, s, actor, node.kind, action)? {
        return Err(authorization_error());
    }
    if !node_accepts_action(node.kind, action, s)? {
        return Err(invalid_action(
            "action is not permitted at this statutory node",
        ));
    }
    match action {
        W15K3bActionV15::Wait => Ok(()),
        W15K3bActionV15::ChooseSeparate => {
            if s.regime.is_some() {
                return Err(error("reorganization regime is already frozen"));
            }
            s.regime = Some(W15K3bRegimeV15::SeparateReorganization);
            Ok(())
        }
        W15K3bActionV15::ChooseConsolidate { evidence_id } => {
            if s.regime.is_some() {
                return Err(error("consolidation order is not a one-shot court action"));
            }
            if evidence_id.is_empty() || !c.consolidation_evidence.contains(evidence_id) {
                return Err(error("consolidation evidence is not court-authorized"));
            }
            let (_, order) = c
                .consolidation_orders
                .iter()
                .find(|(_, order)| order.evidence_id == *evidence_id)
                .ok_or_else(|| error("no typed consolidation order matches evidence"))?;
            order.validate(c)?;
            if c.consolidation_orders
                .values()
                .filter(|x| x.evidence_id == *evidence_id && x.effective)
                .count()
                != 1
            {
                return Err(error("ambiguous effective consolidation order"));
            }
            let pairs = s.intercompany.clone();
            for p in &pairs {
                for (id, amount) in [
                    (&p.debit_claim_id, &p.admitted_debit_fen),
                    (&p.credit_claim_id, &p.admitted_credit_fen),
                ] {
                    let row = claim(s, id)?;
                    let reciprocal_owner = match &row.debtor {
                        W15K3bDomainV15::ParentEstate(_) => &c.subsidiary_id,
                        W15K3bDomainV15::SubsidiaryEstate(_) => &c.parent_id,
                        _ => return Err(error("nonmember intercompany obligation")),
                    };
                    if &row.creditor.0 != reciprocal_owner
                        || row.intercompany_pair_id.as_ref() != Some(&p.pair_id)
                        || row.admitted_fen.checked_cmp(amount)?.is_ne()
                    {
                        return Err(error("unbound internal obligation"));
                    }
                }
                for id in [&p.debit_claim_id, &p.credit_claim_id] {
                    let row = claim_mut(s, id)?;
                    row.discharged_fen = row.discharged_fen.plus(&row.remaining_fen)?;
                    row.remaining_fen = ratio_zero();
                }
            }
            for p in &mut s.intercompany {
                p.extinguished_fen = if p
                    .admitted_debit_fen
                    .checked_cmp(&p.admitted_credit_fen)?
                    .is_le()
                {
                    p.admitted_debit_fen.clone()
                } else {
                    p.admitted_credit_fen.clone()
                };
            }
            s.regime = Some(W15K3bRegimeV15::SubstantiveConsolidation);
            s.active_consolidation_order_id = Some(order.order_id.clone());
            Ok(())
        }
        W15K3bActionV15::SegregateTrust { lot_id } => {
            let lot = s
                .trust_lots
                .iter()
                .find(|l| &l.lot_id == lot_id)
                .ok_or_else(|| error("unknown trust lot"))?;
            let binding = trust_binding(c, &lot.trust_id)?;
            if !binding.registered || !binding.segregated || lot.property.is_empty() {
                return Err(invalid_action(
                    "trust registration/segregation is defective",
                ));
            }
            validate_intervals(&lot.property)
        }
        W15K3bActionV15::ReturnTrustProperty { lot_id, fen } => {
            let binding = lot_binding(c, s, lot_id)?;
            if !binding.registered || !binding.segregated {
                return Err(invalid_action(
                    "defective trust return requires a court enforcement finding",
                ));
            }
            let i = s
                .trust_lots
                .iter()
                .position(|l| &l.lot_id == lot_id)
                .ok_or_else(|| error("unknown trust lot"))?;
            if *fen == 0 || *fen > s.trust_lots[i].cash_fen {
                return Err(error("trust return exceeds registered trust cash"));
            }
            s.trust_lots[i].cash_fen -= *fen;
            let d = W15K3bDomainV15::EbTrust(s.trust_lots[i].trust_id.clone());
            let key = (format!("trust-return:{lot_id}"), d);
            let old = s.payments.get(&key).copied().unwrap_or(0);
            s.payments
                .insert(key, old.checked_add(*fen).ok_or_else(v11_numeric)?);
            Ok(())
        }
        W15K3bActionV15::ReturnTrustPropertyInterval {
            lot_id,
            property,
            beneficiary,
        } => {
            let binding = lot_binding(c, s, lot_id)?;
            if beneficiary != &binding.beneficiary {
                return Err(authorization_error());
            }
            if !binding.registered || !binding.segregated {
                return Err(invalid_action(
                    "defective title return requires a court enforcement finding",
                ));
            }
            if property.lot_id != *lot_id {
                return Err(error("returned title interval lot mismatch"));
            }
            interval_quantity(property)?;
            let i = s
                .trust_lots
                .iter()
                .position(|l| &l.lot_id == lot_id)
                .ok_or_else(|| error("unknown trust lot"))?;
            let old_property = s.trust_lots[i].property.clone();
            let containing = old_property.iter().position(|p| {
                p.lot_id == property.lot_id && p.start <= property.start && property.end <= p.end
            });
            let containing = containing
                .ok_or_else(|| error("returned title interval is not a trust sub-interval"))?;
            let mut replacement = Vec::with_capacity(old_property.len() + 1);
            for (j, interval) in old_property.into_iter().enumerate() {
                if j != containing {
                    replacement.push(interval);
                    continue;
                }
                if interval.start < property.start {
                    replacement.push(EbPropertyIntervalV10 {
                        lot_id: interval.lot_id.clone(),
                        start: interval.start,
                        end: property.start,
                    });
                }
                if property.end < interval.end {
                    replacement.push(EbPropertyIntervalV10 {
                        lot_id: interval.lot_id,
                        start: property.end,
                        end: interval.end,
                    });
                }
            }
            replacement
                .sort_by(|a, b| (&a.lot_id, a.start, a.end).cmp(&(&b.lot_id, b.start, b.end)));
            validate_intervals(&replacement)?;
            s.trust_lots[i].property = replacement;
            let entry = (beneficiary.clone(), property.clone());
            if s.returned_trust_property.iter().any(|(_, p)| p == property) {
                return Err(error("trust title interval was already returned"));
            }
            s.returned_trust_property.push(entry);
            s.returned_trust_property.sort_by(|a, b| {
                (&a.0, &a.1.lot_id, a.1.start, a.1.end).cmp(&(
                    &b.0,
                    &b.1.lot_id,
                    b.1.start,
                    b.1.end,
                ))
            });
            Ok(())
        }
        W15K3bActionV15::ResolveFruit { fruit_id } => {
            let i = s
                .fruits
                .iter()
                .position(|f| &f.fruit_id == fruit_id)
                .ok_or_else(|| error("unknown detached fruit"))?;
            if s.fruits[i].paid {
                return Err(error("detached fruit was already settled"));
            }
            let fruit = s.fruits[i].clone();
            let payer = fruit.origin.clone();
            if let Some(binding) = domain_trust_binding(c, &payer)? {
                if !binding.registered || !binding.segregated {
                    require_trust_enforcement(binding, fruit_id)?;
                }
                if ratio_positive(&fruit.tax_fen) {
                    let finding = binding.enforcement_findings.get(fruit_id);
                    if binding.registered
                        && !finding.is_some_and(|finding| {
                            finding.exception == Some(W15K3bTrustExceptionV15::TrustPropertyTax)
                                || finding.exception.is_none()
                        })
                    {
                        return Err(invalid_action(
                            "trust fruit tax lacks an Art. 17(3) finding",
                        ));
                    }
                }
            }
            let beneficiary_domain = W15K3bDomainV15::CbReserve(fruit.beneficiary.0.clone());
            let tax_domain = W15K3bDomainV15::CbReserve(fruit.tax_recipient.0.clone());
            move_ratio(s, &payer, &beneficiary_domain, &fruit.net_fen)?;
            move_ratio(s, &payer, &tax_domain, &fruit.tax_fen)?;
            s.tax_paid_fen = s
                .tax_paid_fen
                .checked_add(fruit.tax_fen.floor()?)
                .ok_or_else(v11_numeric)?;
            s.fruits[i].paid = true;
            Ok(())
        }
        W15K3bActionV15::ProveGuarantee { claim_id, fen } => {
            let i = s
                .claims
                .iter()
                .position(|x| &x.claim_id == claim_id)
                .ok_or_else(|| error("unknown guarantee principal claim"))?;
            if *fen == ExactRatio::integer(0) || !ratio_le(fen, &s.claims[i].admitted_fen)? {
                return Err(error("guarantee proof exceeds admitted principal"));
            }
            let gid = s.claims[i]
                .guarantee_id
                .clone()
                .ok_or_else(|| error("claim is not guaranteed"))?;
            let guarantor = s
                .guarantees
                .iter()
                .find(|guarantee| guarantee.guarantee_id == gid)
                .ok_or_else(|| error("unknown guarantee"))?
                .guarantor
                .clone();
            check_trust_claim_movement(c, s, &guarantor, claim_id)?;
            let g = s
                .guarantees
                .iter_mut()
                .find(|x| x.guarantee_id == gid)
                .ok_or_else(|| error("unknown guarantee"))?;
            // Proof alone posts no cash receipt; root substitution requires an explicit transfer.
            if !ratio_le(fen, &g.guaranteed_fen)? {
                return Err(error("guarantee proof exceeds guarantee cap"));
            }
            Ok(())
        }
        W15K3bActionV15::PayGuarantee { guarantee_id, .. } => {
            let g = s
                .guarantees
                .iter()
                .find(|g| &g.guarantee_id == guarantee_id)
                .ok_or_else(|| error("unknown guarantee"))?;
            check_trust_claim_movement(c, s, &g.guarantor, &g.principal_claim_id)?;
            Err(CbPricingError::UnsupportedClause(
                "legacy guarantee proof/payment epoch is ambiguous; use the V16 root ledger".into(),
            ))
        }
        W15K3bActionV15::ExtinguishIntercompany { pair_id } => {
            if s.regime != Some(W15K3bRegimeV15::SubstantiveConsolidation) {
                return Err(error(
                    "intercompany extinguishment requires a court consolidation",
                ));
            }
            let p = s
                .intercompany
                .iter()
                .find(|p| &p.pair_id == pair_id)
                .ok_or_else(|| error("unknown intercompany pair"))?;
            let debit_id = p.debit_claim_id.clone();
            let credit_id = p.credit_claim_id.clone();
            for id in [&debit_id, &credit_id] {
                check_trust_extinguishment(c, s, id)?;
            }
            let lesser = if v11_ratio_cmp(&p.admitted_debit_fen, &p.admitted_credit_fen)?.is_le() {
                p.admitted_debit_fen.clone()
            } else {
                p.admitted_credit_fen.clone()
            };
            if p.extinguished_fen != ratio_zero() {
                return Err(error("intercompany pair was already extinguished"));
            }
            if let Some(proof) = s.intercompany.iter_mut().find(|x| &x.pair_id == pair_id) {
                proof.extinguished_fen = lesser.clone();
            }
            for id in [&debit_id, &credit_id] {
                let c = claim_mut(s, id)?;
                let q = if v11_ratio_cmp(&lesser, &c.remaining_fen)?.is_le() {
                    lesser.clone()
                } else {
                    c.remaining_fen.clone()
                };
                c.remaining_fen = c.remaining_fen.minus(&q)?;
                c.discharged_fen = c.discharged_fen.plus(&q)?;
            }
            Ok(())
        }
        W15K3bActionV15::PayRank { claim_id, fen } => {
            let current = claim(s, claim_id)?.clone();
            if *fen == 0 || !ratio_le(&ExactRatio::integer(*fen), &current.remaining_fen)? {
                return Err(error("rank payment exceeds remaining claim"));
            }
            check_rank_order(s, &current)?;
            check_trust_claim_movement(c, s, &current.debtor, claim_id)?;
            let peers = s
                .claims
                .iter()
                .filter(|x| {
                    same_estate(s, &x.debtor, &current.debtor)
                        && x.priority == current.priority
                        && ratio_positive(&x.remaining_fen)
                        && check_trust_claim_movement(c, s, &x.debtor, &x.claim_id).is_ok()
                })
                .cloned()
                .collect::<Vec<_>>();
            let mut amounts = BTreeMap::from([(claim_id.clone(), *fen)]);
            if peers.len() > 1 {
                if peers
                    .iter()
                    .map(|x| &x.root_debt_id)
                    .collect::<BTreeSet<_>>()
                    .len()
                    != peers.len()
                {
                    return Err(CbPricingError::UnsupportedClause(
                        "legacy rank duplicates a root participation; use V16 root routing".into(),
                    ));
                }
                let available = s
                    .domain_cash_fen
                    .iter()
                    .filter(|(d, _)| same_estate(s, d, &current.debtor))
                    .try_fold(0u128, |a, (_, q)| a.checked_add(*q).ok_or_else(v11_numeric))?;
                let demands = peers
                    .iter()
                    .map(|x| (x.claim_id.clone(), x.remaining_fen.clone()))
                    .collect();
                amounts = super::exact_largest_remainder(available, &demands)?.0;
                if amounts.get(claim_id) != Some(fen) {
                    return Err(error(
                        "partial pool payment must use complete pari-passu rank allocation",
                    ));
                }
            }
            for (id, paid) in amounts {
                if paid == 0 {
                    continue;
                }
                let row = claim(s, &id)?.clone();
                let q = ExactRatio::integer(paid);
                if row.priority == W15K3bPriorityV15::Secured
                    && q.checked_cmp(&row.collateral_fen.minus(&row.security_receipts_fen)?)?
                        .is_gt()
                {
                    return Err(error(
                        "secured payment exceeds collateral cap; resolve ordinary deficiency",
                    ));
                }
                debit_claim_domain(c, s, &row.debtor, &id, paid)?;
                let target = claim_mut(s, &id)?;
                target.remaining_fen = target.remaining_fen.minus(&q)?;
                target.cash_satisfied_fen = target.cash_satisfied_fen.plus(&q)?;
                target.estate_receipts_fen = target.estate_receipts_fen.plus(&q)?;
                if target.priority == W15K3bPriorityV15::Secured {
                    target.security_receipts_fen = target.security_receipts_fen.plus(&q)?;
                    if target
                        .security_receipts_fen
                        .checked_cmp(&target.collateral_fen)?
                        .is_eq()
                        && ratio_positive(&target.remaining_fen)
                    {
                        target.priority = W15K3bPriorityV15::Ordinary;
                    }
                }
                let old = s.payments.entry((id, row.debtor)).or_default();
                *old = old.checked_add(paid).ok_or_else(v11_numeric)?;
            }
            Ok(())
        }
        W15K3bActionV15::ExerciseRecourse {
            recourse_claim_id,
            fen,
        } => {
            let i = s
                .claims
                .iter()
                .position(|c| &c.claim_id == recourse_claim_id)
                .ok_or_else(|| error("unknown recourse claim"))?;
            let q = ExactRatio::integer(*fen);
            if !ratio_le(&q, &s.claims[i].remaining_fen)? {
                return Err(error("recourse exceeds paid guarantee slice"));
            }
            let current = s.claims[i].clone();
            check_trust_claim_movement(c, s, &current.debtor, recourse_claim_id)?;
            check_rank_order(s, &current)?;
            if s.claims.iter().any(|x| {
                x.root_debt_id == current.root_debt_id
                    && x.claim_id != current.claim_id
                    && ratio_positive(&x.remaining_fen)
            }) {
                return Err(error(
                    "unpaid original creditor precedes guarantor recourse",
                ));
            }
            let debtor = s.claims[i].debtor.clone();
            debit_claim_domain(c, s, &debtor, recourse_claim_id, *fen)?;
            s.claims[i].remaining_fen = s.claims[i].remaining_fen.minus(&q)?;
            s.claims[i].cash_satisfied_fen = s.claims[i].cash_satisfied_fen.plus(&q)?;
            s.claims[i].estate_receipts_fen = s.claims[i].estate_receipts_fen.plus(&q)?;
            let key = (recourse_claim_id.clone(), debtor.clone());
            let old = s.payments.get(&key).copied().unwrap_or(0);
            s.payments
                .insert(key, old.checked_add(*fen).ok_or_else(v11_numeric)?);
            Ok(())
        }
        W15K3bActionV15::ContinueContract { contract_id } => {
            if contract_id.is_empty() {
                return Err(invalid_action(
                    "Art. 18 continuation requires a contract id",
                ));
            }
            if s.elected_contracts.contains_key(contract_id) {
                return Err(error("Art. 18 contract election is one-shot"));
            }
            s.elected_contracts.insert(contract_id.clone(), true);
            Ok(())
        }
        W15K3bActionV15::RejectContract {
            contract_id,
            damage_claim_id,
        } => {
            if contract_id.is_empty() || damage_claim_id.is_empty() {
                return Err(invalid_action(
                    "Art. 18 rejection requires contract and damage claim ids",
                ));
            }
            if s.elected_contracts.contains_key(contract_id) {
                return Err(error("Art. 18 contract election is one-shot"));
            }
            if claim(s, damage_claim_id)?.priority != W15K3bPriorityV15::Ordinary {
                return Err(error("Art. 53 rejection damage must be an ordinary claim"));
            }
            s.elected_contracts.insert(contract_id.clone(), false);
            Ok(())
        }
        W15K3bActionV15::RedeemPledge { claim_id, fen } => {
            if *fen == 0 {
                return Err(error("invalid Art. 37 pledge redemption"));
            }
            let x = claim(s, claim_id)?.clone();
            let q = ExactRatio::integer(*fen);
            if !ratio_le(&q, &x.remaining_fen)? {
                return Err(error("pledge redemption exceeds secured claim/collateral"));
            }
            let protected = if v11_ratio_cmp(&x.collateral_fen, &x.remaining_fen)?.is_lt() {
                x.collateral_fen.clone()
            } else {
                x.remaining_fen.clone()
            };
            if v11_ratio_cmp(&q, &protected)?.is_lt() {
                return Err(error("pledge redemption below protected collateral value"));
            }
            let available_security = x.collateral_fen.minus(&x.security_receipts_fen)?;
            if !ratio_le(&q, &available_security)? {
                return Err(error("pledge redemption exceeds collateral receipt cap"));
            }
            debit_claim_domain(c, s, &x.debtor, claim_id, *fen)?;
            let fully_redeemed = {
                let c = claim_mut(s, claim_id)?;
                c.remaining_fen = c.remaining_fen.minus(&q)?;
                c.cash_satisfied_fen = c.cash_satisfied_fen.plus(&q)?;
                c.security_receipts_fen = c.security_receipts_fen.plus(&q)?;
                c.estate_receipts_fen = c.estate_receipts_fen.plus(&q)?;
                c.security_receipts_fen.checked_cmp(&protected)?.is_ge()
            };
            let key = (claim_id.clone(), x.debtor.clone());
            let old = s.payments.get(&key).copied().unwrap_or(0);
            s.payments
                .insert(key, old.checked_add(*fen).ok_or_else(v11_numeric)?);
            if fully_redeemed {
                s.released_pledges.insert(claim_id.clone());
            }
            Ok(())
        }
        W15K3bActionV15::ReleasePledge { claim_id } => {
            let x = claim(s, claim_id)?;
            check_trust_claim_movement(c, s, &x.debtor, claim_id)?;
            if !ratio_is_zero(&x.remaining_fen) {
                return Err(error("pledge cannot release while claim remains"));
            }
            if s.released_pledges.contains(claim_id) {
                return Err(error("pledge release is one-shot"));
            }
            s.released_pledges.insert(claim_id.clone());
            Ok(())
        }
        W15K3bActionV15::Vote {
            plan_id,
            class,
            attends,
            yes,
            admitted_fen,
        } => {
            if plan_id.is_empty()
                || !*attends && *yes
                || s.confirmed_plan.is_some()
                || !ratio_positive(admitted_fen)
            {
                return Err(error("invalid Art. 82-87 ballot"));
            }
            let key = (plan_id.clone(), *class, actor.clone());
            if s.plan_ballots.contains_key(&key) {
                return Err(error("plan ballot is one-shot per creditor/class"));
            }
            let held = s
                .claims
                .iter()
                .filter(|x| x.creditor == *actor && x.priority == *class)
                .try_fold(ExactRatio::integer(0), |sum, x| sum.plus(&x.admitted_fen))?;
            if v11_ratio_cmp(&held, admitted_fen)?.is_ne() {
                return Err(error("ballot amount does not match admitted claim holding"));
            }
            s.plan_ballots
                .insert(key, (*attends, *yes, admitted_fen.clone()));
            Ok(())
        }
        W15K3bActionV15::ConfirmPlan { plan_id } => {
            if plan_id.is_empty() {
                return Err(invalid_action("plan confirmation requires a plan id"));
            }
            if s.confirmed_plan.is_some() {
                return Err(error("plan confirmation is one-shot"));
            }
            let estates = s
                .claims
                .iter()
                .filter(|x| ratio_positive(&x.remaining_fen))
                .map(|x| &x.debtor)
                .collect::<BTreeSet<_>>();
            if s.regime != Some(W15K3bRegimeV15::SubstantiveConsolidation) && estates.len() > 1 {
                return Err(CbPricingError::UnsupportedClause(
                    "legacy ballot lacks estate key; use V16 register".into(),
                ));
            }
            let ballots = s
                .plan_ballots
                .iter()
                .filter(|((id, _, _), _)| id == plan_id)
                .collect::<Vec<_>>();
            if ballots.is_empty() {
                return Err(error("cannot confirm a plan without ballots"));
            }
            let mut classes =
                BTreeMap::<W15K3bPriorityV15, (u128, u128, ExactRatio, ExactRatio)>::new();
            for claim in s.claims.iter().filter(|x| ratio_positive(&x.remaining_fen)) {
                let row =
                    classes
                        .entry(claim.priority)
                        .or_insert((0, 0, ratio_zero(), ratio_zero()));
                row.2 = row.2.plus(&claim.admitted_fen)?;
            }
            for ((_, class, _), (attends, yes, amount)) in ballots {
                let row = classes
                    .entry(*class)
                    .or_insert((0, 0, ratio_zero(), ratio_zero()));
                if *attends {
                    row.0 = row.0.checked_add(1).ok_or_else(v11_numeric)?;
                    if *yes {
                        row.1 = row.1.checked_add(1).ok_or_else(v11_numeric)?;
                        row.3 = row.3.plus(amount)?;
                    }
                }
            }
            for (class, (attending_heads, yes_heads, total_class, yes_amount)) in classes {
                let equity = class >= W15K3bPriorityV15::Equity;
                let denominator = if equity {
                    s.plan_ballots
                        .iter()
                        .filter(|((id, g, _), (attends, _, _))| {
                            id == plan_id && *g == class && *attends
                        })
                        .try_fold(ratio_zero(), |sum, (_, (_, _, amount))| sum.plus(amount))?
                } else {
                    total_class
                };
                if attending_heads == 0
                    || (!equity
                        && yes_heads.checked_mul(2).ok_or_else(v11_numeric)? <= attending_heads)
                    || denominator.numerator == 0
                    || ratio_div(&yes_amount, &denominator)?
                        .checked_cmp(&ExactRatio::new(2, 3)?)?
                        .is_lt()
                {
                    return Err(error("EBL Arts. 84-86 class voting thresholds not met"));
                }
            }
            s.confirmed_plan = Some(plan_id.clone());
            Ok(())
        }
        W15K3bActionV15::Perform { obligation_id, fen } => {
            if obligation_id.is_empty()
                || *fen == 0
                || node.at < c.first_due_at
                || node.at > c.cure_through_at
                || s.confirmed_plan.is_none()
                || s.plan_failed
            {
                return Err(error("unfunded/early plan performance"));
            }
            let target = claim(s, obligation_id)?.clone();
            let q = ExactRatio::integer(*fen);
            if !ratio_le(&q, &target.remaining_fen)? {
                return Err(error("plan performance exceeds remaining claim"));
            }
            debit_claim_domain(c, s, &target.debtor, obligation_id, *fen)?;
            let c = claim_mut(s, obligation_id)?;
            c.remaining_fen = c.remaining_fen.minus(&q)?;
            c.cash_satisfied_fen = c.cash_satisfied_fen.plus(&q)?;
            c.estate_receipts_fen = c.estate_receipts_fen.plus(&q)?;
            let key = (obligation_id.clone(), target.debtor.clone());
            let old = s.payments.get(&key).copied().unwrap_or(0);
            s.payments
                .insert(key, old.checked_add(*fen).ok_or_else(v11_numeric)?);
            Ok(())
        }
        W15K3bActionV15::RequestFailure { plan_id } => {
            if plan_id.is_empty() {
                return Err(invalid_action("plan failure requires a plan id"));
            }
            if s.confirmed_plan.as_deref() != Some(plan_id.as_str()) || s.plan_failed {
                return Err(error("plan failure is not bound to the confirmed plan"));
            }
            if !s.claims.iter().any(|x| ratio_positive(&x.remaining_fen)) {
                return Err(error("plan has no unpaid claim after cure"));
            }
            s.plan_failed = true;
            Ok(())
        }
        W15K3bActionV15::Finish => {
            if s.trust_lots
                .iter()
                .any(|l| l.eb_units_outstanding > 0 || l.cb_units_outstanding > 0)
            {
                return Err(CbPricingError::UnsupportedClause(
                    "live EB/CB obligations survive mere restitution; continuation required".into(),
                ));
            }
            s.finished = true;
            Ok(())
        }
    }
}

fn validate_stages(c: &W15K3bConfigV15, node: &W15K3bNodeV15) -> Result<(), CbPricingError> {
    let mut actors = BTreeSet::new();
    for stage in &node.stages {
        if stage.actor.0.trim().is_empty() || !actors.insert(&stage.actor) {
            return Err(authorization_error());
        }
        if stage.actions.is_empty() || stage.actions.len() > c.max_actions_per_stage {
            return Err(invalid_action("empty/oversized W15-K3B action menu"));
        }
        let mut ids = BTreeSet::new();
        for (id, _) in &stage.actions {
            if id.is_empty() || !ids.insert(id) {
                return Err(invalid_action("empty/duplicate W15-K3B action id"));
            }
        }
    }
    Ok(())
}

fn validate_choices(
    c: &W15K3bConfigV15,
    node: &W15K3bNodeV15,
    choices: &BTreeMap<ActorIdV11, W15K3bActionV15>,
) -> Result<(), CbPricingError> {
    validate_stages(c, node)?;
    let actors = node
        .stages
        .iter()
        .map(|x| x.actor.clone())
        .collect::<BTreeSet<_>>();
    for actor in choices.keys() {
        if !actors.contains(actor) {
            return Err(authorization_error());
        }
    }
    for stage in &node.stages {
        if let Some(action) = choices.get(&stage.actor)
            && !stage.actions.iter().any(|(_, a)| a == action)
        {
            return Err(invalid_action("choice is not in the actor's action menu"));
        }
    }
    Ok(())
}

/// Composable single-node transition.  The current state is never replaced by
/// `cfg.initial`; strict predecessor chronology is therefore preserved across a
/// sequence of calls.
pub fn advance_w15_k3b(
    c: &W15K3bConfigV15,
    state: &W15K3bStateV15,
    node: &W15K3bNodeV15,
    choices: &BTreeMap<ActorIdV11, W15K3bActionV15>,
) -> Result<W15K3bStateV15, CbError> {
    validate_w15_k3b(c, state)?;
    check_node_clocks(c, node)?;
    if let Some(previous) = &state.last_at
        && *previous >= node.at
    {
        return Err(error("non-increasing W15-K3B predecessor clock"));
    }
    validate_choices(c, node, choices)?;
    let mut out = state.clone();
    for stage in &node.stages {
        if let Some(action) = choices.get(&stage.actor) {
            apply_action(c, &mut out, node, &stage.actor, action)?;
        }
    }
    out.last_at = Some(node.at.clone());
    if node.kind == W15K3bNodeKindV15::Terminal && !out.finished {
        return Err(error("terminal node requires Finish"));
    }
    validate_w15_k3b(c, &out)?;
    Ok(out)
}

/// Transition report variant used by callers that need signed residuals.  The
/// frozen public `advance_w15_k3b` remains state-returning for composability.
pub fn advance_w15_k3b_transition(
    c: &W15K3bConfigV15,
    state: &W15K3bStateV15,
    node: &W15K3bNodeV15,
    choices: &BTreeMap<ActorIdV11, W15K3bActionV15>,
) -> Result<W15K3bTransitionV15, CbPricingError> {
    let out = advance_w15_k3b(c, state, node, choices)?;
    let (cash, trust, title, claim) = audit_w15_conservation(state, &out)?;
    Ok(W15K3bTransitionV15 {
        state: out,
        cash_residual_fen: cash,
        trust_residual_fen: trust,
        title_residual: title,
        claim_residual_fen: claim,
    })
}

struct W15K3bGame<'a> {
    cfg: &'a W15K3bConfigV15,
}

impl V11Game for W15K3bGame<'_> {
    type State = W15K3bStateV15;

    fn initial(&self) -> Self::State {
        self.cfg.initial.clone()
    }
    fn len(&self) -> usize {
        self.cfg.nodes.len()
    }
    fn at(&self, n: usize) -> &InstitutionalInstant {
        &self.cfg.nodes[n].at
    }
    fn edges(&self, n: usize) -> &[ExactEdgeV11] {
        &self.cfg.nodes[n].successors
    }
    fn stages(&self, n: usize) -> usize {
        self.cfg.nodes[n].stages.len()
    }
    fn menu(&self, n: usize, k: usize) -> (&ActorIdV11, Vec<&str>) {
        let stage = &self.cfg.nodes[n].stages[k];
        (
            &stage.actor,
            stage.actions.iter().map(|(id, _)| id.as_str()).collect(),
        )
    }
    fn enter(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        validate_w15_k3b(self.cfg, state)?;
        check_node_clocks(self.cfg, &self.cfg.nodes[n])?;
        if let Some(last) = &state.last_at
            && *last >= self.cfg.nodes[n].at
        {
            return Err(error("non-increasing W15-K3B game edge"));
        }
        Ok(state.clone())
    }
    fn action(
        &self,
        state: &Self::State,
        n: usize,
        k: usize,
        a: usize,
    ) -> Result<Self::State, CbPricingError> {
        let stage = &self.cfg.nodes[n].stages[k];
        let action = stage
            .actions
            .get(a)
            .ok_or_else(|| error("unknown W15 action menu index"))?;
        let mut out = state.clone();
        apply_action(
            self.cfg,
            &mut out,
            &self.cfg.nodes[n],
            &stage.actor,
            &action.1,
        )?;
        Ok(out)
    }
    fn finish(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        if self.cfg.nodes[n].kind == W15K3bNodeKindV15::Terminal && !state.finished {
            return Err(invalid_action("terminal node requires Finish"));
        }
        let mut out = state.clone();
        out.last_at = Some(self.cfg.nodes[n].at.clone());
        validate_w15_k3b(self.cfg, &out)?;
        Ok(out)
    }
    fn terminal(&self, state: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        let mut actors = self.actors();
        let mark = self.cfg.nodes[n].equity_mark_fen.clone();
        let mut values = BTreeMap::new();
        for actor in actors.drain(..) {
            values.insert(actor, ExactValueV11::from_fen(0)?);
        }
        let mut add_ratio =
            |actor: &ActorIdV11, amount: &ExactRatio| -> Result<(), CbPricingError> {
                let value = value_ratio(amount)?;
                let current = values
                    .get(actor)
                    .cloned()
                    .unwrap_or(ExactValueV11::from_fen(0)?);
                values.insert(actor.clone(), current.checked_add(&value)?);
                Ok(())
            };
        for claim in &state.claims {
            add_ratio(
                &claim.creditor,
                &claim
                    .cash_satisfied_fen
                    .plus(&claim.noncash_satisfied_fen)?,
            )?;
        }
        for lot in &state.trust_lots {
            let trust_domain = W15K3bDomainV15::EbTrust(lot.trust_id.clone());
            let returned_fen = state
                .payments
                .iter()
                .filter(|((id, domain), _)| {
                    id == &format!("trust-return:{}", lot.lot_id) && domain == &trust_domain
                })
                .try_fold(0u128, |sum, (_, fen)| {
                    sum.checked_add(*fen).ok_or_else(v11_numeric)
                })?;
            if returned_fen == 0 {
                continue;
            }
            add_ratio(
                &trust_binding(self.cfg, &lot.trust_id)?.beneficiary,
                &ExactRatio::integer(returned_fen),
            )?;
        }
        if !state.returned_trust_property.is_empty() {
            return Err(CbPricingError::UnsupportedClause(
                "per-security mark required for returned title; use V16".into(),
            ));
        }
        for (domain, cash) in &state.domain_cash_fen {
            let owner = domain_trust_binding(self.cfg, domain)?
                .map(|binding| binding.beneficiary.clone())
                .unwrap_or_else(|| ActorIdV11(domain_id(domain).into()));
            add_ratio(&owner, &ExactRatio::integer(*cash))?;
        }
        for lot in &state.trust_lots {
            add_ratio(
                &trust_binding(self.cfg, &lot.trust_id)?.beneficiary,
                &ExactRatio::integer(
                    lot.cash_fen
                        .checked_add(lot.cb_reserve_fen)
                        .ok_or_else(v11_numeric)?,
                ),
            )?;
        }
        let equity_domains = state
            .claims
            .iter()
            .filter(|x| x.priority >= W15K3bPriorityV15::Equity)
            .map(|x| &x.debtor)
            .collect::<BTreeSet<_>>();
        if mark.numerator > 0
            && state.regime != Some(W15K3bRegimeV15::SubstantiveConsolidation)
            && equity_domains.len() > 1
        {
            return Err(CbPricingError::UnsupportedClause(
                "one legacy aggregate mark cannot value separate estates; use V16 marks".into(),
            ));
        }
        let senior_clear = state
            .claims
            .iter()
            .filter(|claim| {
                claim.priority < W15K3bPriorityV15::Equity
                    && equity_domains
                        .iter()
                        .any(|domain| same_estate(state, &claim.debtor, domain))
            })
            .all(|claim| ratio_is_zero(&claim.remaining_fen));
        if mark.numerator > 0 && senior_clear {
            let total_equity_admitted = state
                .claims
                .iter()
                .filter(|claim| claim.priority >= W15K3bPriorityV15::Equity)
                .try_fold(ExactRatio::integer(0), |sum, claim| {
                    sum.plus(&claim.admitted_fen)
                })?;
            if ratio_positive(&total_equity_admitted) {
                for claim in state
                    .claims
                    .iter()
                    .filter(|claim| claim.priority >= W15K3bPriorityV15::Equity)
                {
                    let weighted = mark.times(&claim.admitted_fen)?;
                    let share = ratio_div(&weighted, &total_equity_admitted)?;
                    add_ratio(&claim.creditor, &share)?;
                }
            }
        }
        for (domain, residual) in &state.domain_residual_fen {
            let owner = domain_trust_binding(self.cfg, domain)?
                .map(|binding| binding.beneficiary.clone())
                .unwrap_or_else(|| ActorIdV11(domain_id(domain).into()));
            let old = values
                .get_mut(&owner)
                .ok_or_else(|| error("missing residual economic owner"))?;
            *old = old.checked_add(residual)?;
        }
        if values.is_empty() {
            return Err(error("empty W15-K3B terminal actor set"));
        }
        Ok(values)
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        let mut set = BTreeSet::from([
            self.cfg.court.clone(),
            self.cfg.administrator.clone(),
            self.cfg.trustee.clone(),
            ActorIdV11(self.cfg.parent_id.clone()),
            ActorIdV11(self.cfg.subsidiary_id.clone()),
        ]);
        for order in self.cfg.consolidation_orders.values() {
            set.extend([
                order.court.clone(),
                ActorIdV11(order.parent_id.clone()),
                ActorIdV11(order.subsidiary_id.clone()),
            ]);
        }
        let initial = &self.cfg.initial;
        for domain in initial
            .domain_cash_fen
            .keys()
            .chain(initial.domain_residual_fen.keys())
            .chain(initial.claims.iter().map(|claim| &claim.debtor))
            .chain(
                initial
                    .guarantees
                    .iter()
                    .map(|guarantee| &guarantee.guarantor),
            )
            .chain(initial.fruits.iter().map(|fruit| &fruit.origin))
            .chain(initial.payments.keys().map(|(_, domain)| domain))
        {
            set.insert(ActorIdV11(domain_id(domain).into()));
        }
        for binding in self.cfg.trust_registry_bindings.values() {
            set.extend([
                binding.settlor.clone(),
                binding.trustee.clone(),
                binding.beneficiary.clone(),
                ActorIdV11(binding.trust_id.clone()),
                ActorIdV11(binding.segregated_account_id.clone()),
            ]);
            set.extend(
                binding
                    .enforcement_findings
                    .values()
                    .map(|finding| finding.court.clone()),
            );
        }
        for claim in &initial.claims {
            set.insert(claim.creditor.clone());
        }
        for lot in &initial.trust_lots {
            set.insert(lot.listed_subsidiary.clone());
        }
        for fruit in &initial.fruits {
            set.insert(fruit.beneficiary.clone());
            set.insert(fruit.tax_recipient.clone());
        }
        for (beneficiary, _) in &initial.returned_trust_property {
            set.insert(beneficiary.clone());
        }
        for (_, _, actor) in initial.plan_ballots.keys() {
            set.insert(actor.clone());
        }
        for stage in self.cfg.nodes.iter().flat_map(|node| &node.stages) {
            set.insert(stage.actor.clone());
            for (_, action) in &stage.actions {
                if let W15K3bActionV15::ReturnTrustPropertyInterval { beneficiary, .. } = action {
                    set.insert(beneficiary.clone());
                }
            }
        }
        set.into_iter().collect()
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        self.cfg.nodes[n].equity_mark_fen.checked()?;
        validate_stages(self.cfg, &self.cfg.nodes[n])
    }
}

pub fn solve_w15_k3b_game_v15(c: &W15K3bConfigV15) -> Result<ExactGameResultV11, CbPricingError> {
    validate_w15_k3b(c, &c.initial)?;
    if (W15K3bGame { cfg: c }).actors().is_empty() {
        return Err(error("empty W15-K3B actor union"));
    }
    v11_solve(&W15K3bGame { cfg: c }, &c.limits, c.max_actions_per_stage)
}

pub fn verify_w15_k3b_deviation_v15(
    c: &W15K3bConfigV15,
    profile: &ExactProfileV11,
) -> Result<W15K3bDeviationReportV15, CbPricingError> {
    let solved = solve_w15_k3b_game_v15(c)?;
    if profile
        .choices
        .keys()
        .any(|k| !solved.policy.choices.contains_key(k))
    {
        return Err(error(
            "profile contains an extraneous/uncovered decision key",
        ));
    }
    let cert = v11_verify(
        &W15K3bGame { cfg: c },
        &ExactVerifyConfigV11 {
            scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
            epsilon_fen: ExactRatio::integer(0),
            max_histories: c.limits.max_histories,
            max_action_evaluations: c.limits.max_action_evaluations,
            max_depth: c.limits.max_depth,
        },
        c.max_actions_per_stage,
        profile,
    )?;
    let max = max_unilateral_deviation_fen_v15(&cert)?;
    if !matches!(cert.coverage, ExactCoverageV11::Complete)
        || !matches!(cert.scope, CertificateScopeV11::RootAndEveryFeasibleSubgame)
        || cert.epsilon_equilibrium != Some(true)
        || !ratio_is_zero(&max)
    {
        return Err(error(
            "W15-K3B profile is not an exact zero-deviation equilibrium",
        ));
    }
    Ok(W15K3bDeviationReportV15 {
        certificate: cert,
        max_unilateral_deviation_fen: max,
    })
}

pub fn max_unilateral_deviation_fen_v15(
    certificate: &ExactCertificateV11,
) -> Result<ExactRatio, CbPricingError> {
    certificate
        .actors
        .iter()
        .map(|a| a.max_subgame_gain_fen.clone())
        .try_fold(ExactRatio::integer(0), |best, x| {
            if v11_ratio_cmp(&x, &best)?.is_gt() {
                Ok(x)
            } else {
                Ok(best)
            }
        })
}

// Keep the imported names exercised by the exact game implementation.  This
// also prevents accidental replacement with floating-point arithmetic in later
// repairs.
const _: Option<HistoryStepV11> = None;
const _: Option<ExactGameResultV11> = None;
const _: Option<Fen> = None;

pub type SubstantiveConsolidationRegime = W15K3bRegimeV15;
pub type SubstantiveConsolidationDomain = W15K3bDomainV15;
pub type SubstantiveConsolidationPriority = W15K3bPriorityV15;
pub type SubstantiveConsolidationNodeKind = W15K3bNodeKindV15;
pub type SubstantiveConsolidationPhase = W15K3bPhaseV15;
pub type SubstantiveConsolidationFactors = W15K3bConsolidationFactorsV15;
pub type SubstantiveConsolidationOrder = W15K3bConsolidationOrderV15;
pub type SubstantiveConsolidationTrustException = W15K3bTrustExceptionV15;
pub type SubstantiveConsolidationTrustFinding = W15K3bTrustEnforcementFindingV15;
pub type SubstantiveConsolidationTrustRegistryBinding = W15K3bTrustRegistryBindingV15;
pub type SubstantiveConsolidationGuarantee = W15K3bGuaranteeV15;
pub type SubstantiveConsolidationClaim = W15K3bClaimV15;
pub type SubstantiveConsolidationTrustLot = W15K3bTrustLotV15;
pub type SubstantiveConsolidationDetachedFruit = W15K3bDetachedFruitV15;
pub type SubstantiveConsolidationIntercompanyProof = W15K3bIntercompanyProofV15;
pub type SubstantiveConsolidationAction = W15K3bActionV15;
pub type SubstantiveConsolidationStage = W15K3bStageV15;
pub type SubstantiveConsolidationNode = W15K3bNodeV15;
pub type SubstantiveConsolidationConfig = W15K3bConfigV15;
pub type SubstantiveConsolidationState = W15K3bStateV15;
pub type SubstantiveConsolidationTransition = W15K3bTransitionV15;
pub type SubstantiveConsolidationDeviationReport = W15K3bDeviationReportV15;

pub use self::advance_w15_k3b as advance_substantive_consolidation;
pub use self::advance_w15_k3b_transition as advance_substantive_consolidation_transition;
pub use self::allocate_w15_rank_v15 as allocate_substantive_consolidation_rank;
pub use self::audit_w15_conservation as audit_substantive_consolidation_conservation;
pub use self::issue_w15_consolidation_order_v15 as issue_substantive_consolidation_order;
pub use self::max_unilateral_deviation_fen_v15 as max_unilateral_deviation_fen;
pub use self::solve_w15_k3b_game_v15 as solve_substantive_consolidation_game;
pub use self::validate_w15_k3b as validate_substantive_consolidation;
pub use self::verify_w15_k3b_deviation_v15 as verify_substantive_consolidation_deviation;
