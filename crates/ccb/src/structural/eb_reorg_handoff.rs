//! Exact EB trust-to-reorganization handoff and court-cash waterfall.
use super::reorg_execution::{
    ScheduleCoverage, refresh_execution_promises, validate_plan_delivery, validate_plan_schedule,
};
use super::*;
use crate::governance::ExactCoverageV11;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EbReorgRoleV14 {
    SponsorAdministrator,
    EbTrusteeHolderClass,
    CompetingFreezeCreditor,
    GuarantorSubrogee,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbReorgPhaseV14 {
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
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EbReorgDomainV14 {
    DebtorEstate(String),
    IndependentTrust(String),
    ThirdParty(String),
    Disputed(String),
    Delivered(ActorIdV11),
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EbReorgAccountV14 {
    Actor(ActorIdV11),
    Court(String),
    Trust(String),
    Estate(String),
    Escrow(String),
}
#[derive(Clone, Debug)]
pub struct EbReorgCashBalanceV14 {
    pub fen: u128,
    pub residual_claim_fen: ExactValueV11, // signed claim, not spendable cash
}
#[derive(Clone, Debug)]
pub struct EbReorgPropertyV14 {
    pub property: EbPropertyIntervalV10,
    pub domain: EbReorgDomainV14,
    pub registered_holder: ActorIdV11,
    pub residual_beneficiary: ActorIdV11,
    pub registered_at: InstitutionalInstant,
    pub transferable_from: InstitutionalInstant,
    pub security_ids: BTreeSet<String>,
    pub parent_fruit_event: Option<String>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EbReorgTrustExceptionV14 {
    PreTrustPriorityRight,
    TrustAdministrationDebt,
    TrustPropertyTax,
    OtherStatutory,
}
#[derive(Clone, Debug)]
pub struct EbReorgRankV14 {
    pub rank: u32,
    pub claim_ids: Vec<String>, // this group is explicitly pari passu
    pub authority_id: String,
}
#[derive(Clone, Debug)]
pub struct EbReorgSecurityV14 {
    pub security_id: String,
    pub provider: ActorIdV11,
    pub trust_id: Option<String>,
    pub property: Vec<EbPropertyIntervalV10>,
    pub principal_claim_ids: BTreeSet<String>,
    pub claim_caps_fen: BTreeMap<String, ExactRatio>,
    pub redemption_value_fen: ExactRatio,
    pub redemption_value_at: InstitutionalInstant,
    pub ranks: Vec<EbReorgRankV14>,
    pub perfected_at: InstitutionalInstant,
    pub survives_acceptance: bool,
    pub survives_plan_failure: bool,
    pub release_authority_id: Option<String>,
    pub accepted_substitute_ids: BTreeSet<String>,
    pub exception: Option<EbReorgTrustExceptionV14>,
}
#[derive(Clone, Debug)]
pub struct EbReorgClaimV14 {
    pub claim_id: String,
    pub root_debt_id: String,
    pub creditor: ActorIdV11,
    pub debtor_id: String,
    pub class: ReorgClassV11,
    pub admitted_fen: ExactRatio,
    pub cash_satisfied_fen: ExactRatio,
    pub noncash_satisfied_fen: ExactRatio,
    pub discharged_fen: ExactRatio,
    pub remaining_fen: ExactRatio,
    pub estate_participation_basis_fen: ExactRatio,
    pub estate_receipts_fen: ExactRatio,
    pub security_receipts_fen: ExactRatio,
    pub voting_eligible: bool,
    pub deficiency_to_ordinary: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EbReorgReceiptV14 {
    pub receipt_id: String,
    pub pool_id: String,
    pub security_id: Option<String>,
    pub claim_id: String,
    pub recipient: ActorIdV11,
    pub paid_at: InstitutionalInstant,
    pub paid_fen: u128,
    pub residual_claim_delta_fen: ExactValueV11,
    pub collateral_receipt: bool,
}
#[derive(Clone, Debug)]
pub struct EbReorgCourtPoolV14 {
    pub pool_id: String,
    pub cash_account: EbReorgAccountV14,
    pub source_property: Vec<EbPropertyIntervalV10>,
    pub origin_domain: EbReorgDomainV14,
    pub controlling_order_ids: BTreeSet<String>,
    pub realized_at: InstitutionalInstant,
    pub already_delivered_before_handoff: bool,
    pub ranks: Vec<EbReorgRankV14>,
    pub allocated_cost_claim_ids: BTreeSet<String>,
    pub residual_domain: EbReorgDomainV14,
}
#[derive(Clone, Debug)]
pub enum EbReorgFruitKindV14 {
    Cash {
        gross_fen: ExactRatio,
        tax_fen: ExactRatio,
    },
    Stock {
        property: Vec<EbPropertyIntervalV10>,
    },
}
#[derive(Clone, Debug)]
pub struct EbReorgFruitV14 {
    pub fruit_id: String,
    pub source_property: EbPropertyIntervalV10,
    pub record_at: InstitutionalInstant,
    pub detached_at: InstitutionalInstant,
    pub payable_at: InstitutionalInstant,
    pub origin_domain: EbReorgDomainV14,
    pub resolved_domain: EbReorgDomainV14,
    pub beneficiary: ActorIdV11,
    pub payer: ActorIdV11,
    pub controlling_order_ids: BTreeSet<String>,
    pub kind: EbReorgFruitKindV14,
    pub funded_pool_id: Option<String>,
    pub paid: bool,
    pub classification_authority_id: String,
}
#[derive(Clone, Debug)]
pub struct EbReorgCashInstructionV14 {
    pub instruction_id: String,
    pub pool_id: String,
    pub valid_from: InstitutionalInstant,
    pub valid_through: InstitutionalInstant,
    pub ranks: Vec<EbReorgRankV14>,
    pub maximum_fen: u128,
    pub residual_destination: EbReorgAccountV14,
    pub bankruptcy_court_authority: bool,
    pub applicable_exception: Option<EbReorgTrustExceptionV14>,
    pub authority_id: String,
}
#[derive(Clone, Debug)]
pub struct EbReorgAcceptanceV14 {
    pub event_id: String,
    pub debtor_id: String,
    pub at: InstitutionalInstant,
    pub administrator: ActorIdV11,
    pub estate_property: Vec<EbPropertyIntervalV10>,
    pub preserved_trust_property: Vec<EbPropertyIntervalV10>,
    pub disputed_property: Vec<EbPropertyIntervalV10>,
    pub estate_pool_ids: BTreeSet<String>,
    pub trust_pool_ids: BTreeSet<String>,
    pub disputed_pool_ids: BTreeSet<String>,
    pub authority_id: String,
}
#[derive(Clone, Debug)]
pub struct EbReorgContract18V14 {
    pub contract_id: String,
    pub counterparty: ActorIdV11,
    pub demand_received_at: Option<InstitutionalInstant>,
    pub acceptance_at: InstitutionalInstant,
    pub decision_deadline: InstitutionalInstant,
    pub continuation_security_id: Option<String>,
    pub terminated_damage_claim_id: String,
    pub continued: Option<bool>,
    pub source_id: String,
}
#[derive(Clone, Debug)]
pub struct EbReorgRecourseV14 {
    pub recourse_id: String,
    pub root_debt_id: String,
    pub creditor_claim_id: String,
    pub guarantor: ActorIdV11,
    pub maximum_fen: ExactRatio,
    pub guaranteed_paid_fen: ExactRatio,
    pub estate_recovered_fen: ExactRatio,
    pub future_claim_admitted: bool,
    pub authority_id: String,
}
#[derive(Clone, Debug)]
pub enum EbReorgCourtEventV14 {
    TransferForReview {
        event_id: String,
        at: InstitutionalInstant,
        authority_id: String,
    },
    Accept(EbReorgAcceptanceV14),
    RejectAcceptance {
        event_id: String,
        at: InstitutionalInstant,
        authority_id: String,
    },
    ClassifyFruit {
        fruit_id: String,
        domain: EbReorgDomainV14,
        authority_id: String,
    },
    PermitCash(EbReorgCashInstructionV14),
    ReleaseTrust {
        security_id: String,
        scope: Vec<EbPropertyIntervalV10>,
        authority_id: String,
    },
    RestoreSecurityExercise {
        security_id: String,
        authority_id: String,
    },
    PlanAssessment(ResolvedCourtAssessmentV11),
    ExecutionAssessment(ReorgExecutionCourtEventV12),
}
#[derive(Clone, Debug)]
pub enum EbReorgActionV14 {
    Wait,
    CureCash {
        security_id: String,
        fen: u128,
    },
    CureShares {
        security_id: String,
        property: Vec<EbPropertyIntervalV10>,
    },
    RequestDisposal {
        trade_id: String,
    },
    RequestCashRelease {
        instruction_id: String,
    },
    RequestAcceptance {
        application_id: String,
    },
    ObjectClassification {
        dispute_id: String,
    },
    ContinueContract {
        contract_id: String,
        continue_performance: bool,
    },
    RedeemPledge {
        security_id: String,
        cash_fen: u128,
    },
    ReplacePledge {
        security_id: String,
        replacement_security_id: String,
    },
    ProposePlan {
        plan_id: String,
    },
    FundPlan {
        plan_id: String,
    },
    Vote {
        plan_id: String,
        round: u8,
        class: ReorgClassV11,
        attends: bool,
        yes: bool,
    },
    PayGuarantee {
        recourse_id: String,
        fen: u128,
    },
    Perform {
        obligation_id: String,
    },
    RegisterEquity {
        lot_id: String,
    },
    RequestFailure {
        plan_id: String,
    },
}
#[derive(Clone, Debug)]
pub struct EbReorgStageV14 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, EbReorgActionV14)>,
}
#[derive(Clone, Debug)]
pub struct EbReorgNodeV14 {
    pub at: InstitutionalInstant,
    pub cash_open: bool,
    pub securities_open: bool,
    pub court_events: Vec<EbReorgCourtEventV14>,
    pub fruit_event_ids: Vec<String>,
    pub stages: Vec<EbReorgStageV14>,
    pub successors: Vec<ExactEdgeV11>,
    pub equity_value_fen: ExactRatio,
    pub complete_if_performed: bool,
}
#[derive(Clone, Debug)]
pub struct EbReorgHandoffStateV14 {
    pub last_at: Option<InstitutionalInstant>,
    pub phase: EbReorgPhaseV14,
    pub cash: BTreeMap<EbReorgAccountV14, EbReorgCashBalanceV14>,
    pub property: Vec<EbReorgPropertyV14>,
    pub registry: EbJudicialRegistryCoreV13,
    pub stayed_orders: BTreeSet<String>,
    pub accepted_event_id: Option<String>,
    pub pools: Vec<EbReorgCourtPoolV14>,
    pub fruits: Vec<EbReorgFruitV14>,
    pub claims: Vec<EbReorgClaimV14>,
    pub receipts: Vec<EbReorgReceiptV14>,
    pub securities: Vec<EbReorgSecurityV14>,
    pub recourse: Vec<EbReorgRecourseV14>,
    pub contracts18: Vec<EbReorgContract18V14>,
    pub pending_elections: Vec<EbTrustElectionV13>,
    pub requested_applications: BTreeSet<String>,
    pub disputes: BTreeSet<String>,
    pub cash_permissions: BTreeMap<String, EbReorgCashInstructionV14>,
    pub selected_plan_id: Option<String>,
    pub confirmed_plan_id: Option<String>,
    pub ballots: Vec<ReorgBallotV11>,
    pub voting_claims: BTreeMap<(String, u8, ReorgClassV11, ActorIdV11), ExactRatio>,
    pub installments: Vec<ReorgExecutionInstallmentV12>,
    pub equity_lots: Vec<ReorgExecutionEquityLotV12>,
    pub performed: BTreeSet<String>,
    pub processed: BTreeSet<String>,
}
#[derive(Clone, Debug)]
pub struct EbReorgHandoffConfigV14 {
    pub debtor_id: String,
    pub sponsor: ActorIdV11,
    pub administrator: ActorIdV11,
    pub roles: BTreeMap<EbReorgRoleV14, ActorIdV11>,
    pub calendar: ChinaExchangeCalendar,
    pub eb_terms: EbTrustConfigV13,
    pub reorg_terms: ReorgConfigV11,
    pub execution_terms: ReorgExecutionExtendedConfigV12,
    pub opening: EbReorgHandoffStateV14,
    pub legal_events: BTreeMap<String, EbReorgCourtEventV14>,
    pub authorized_disposals: BTreeMap<String, EbTrustTradeV13>,
    pub liquidation_equity_units: BTreeMap<ActorIdV11, u64>,
    pub residual_ownership_authority_id: String,
    pub limits: ExactVerifyConfigV11,
    pub max_actions_per_stage: usize,
}
#[derive(Clone, Debug)]
pub struct EbReorgHandoffTransitionV14 {
    pub state: EbReorgHandoffStateV14,
    pub total_inflow_fen: u128,
    pub total_outflow_fen: u128,
    pub residual_claim_sum_fen: ExactValueV11,
    pub physical_share_residual: i128,
    pub debt_residual_fen: ExactValueV11,
    pub priority_residual_fen: ExactRatio,
}
#[derive(Clone, Debug)]
pub struct EbReorgRankedPaymentV14 {
    pub paid_fen: BTreeMap<String, u128>,
    pub exact_entitlement_fen: BTreeMap<String, ExactRatio>,
    pub fractional_adjustment_fen: BTreeMap<String, ExactValueV11>,
    pub remaining_pool_fen: u128,
}

fn handoff_error(message: &str) -> CbPricingError {
    CbPricingError::InvalidInput(message.into())
}
fn handoff_action_error(message: &str) -> CbPricingError {
    inst_action(message)
}
fn exact_value_ratio(r: &ExactRatio) -> Result<ExactValueV11, CbPricingError> {
    ExactValueV11::new(
        i128::try_from(r.numerator).map_err(|_| v11_numeric())?,
        r.denominator,
    )
}
fn account_balance(s: &EbReorgHandoffStateV14, a: &EbReorgAccountV14) -> u128 {
    s.cash.get(a).map_or(0, |x| x.fen)
}
fn account_credit(
    s: &mut EbReorgHandoffStateV14,
    a: &EbReorgAccountV14,
    q: u128,
) -> Result<(), CbPricingError> {
    let x = s
        .cash
        .get_mut(a)
        .ok_or_else(|| handoff_error("unknown handoff cash account"))?;
    x.fen = x.fen.checked_add(q).ok_or_else(v11_numeric)?;
    Ok(())
}
fn account_debit(
    s: &mut EbReorgHandoffStateV14,
    a: &EbReorgAccountV14,
    q: u128,
) -> Result<(), CbPricingError> {
    let x = s
        .cash
        .get_mut(a)
        .ok_or_else(|| handoff_error("unknown handoff cash account"))?;
    x.fen = x
        .fen
        .checked_sub(q)
        .ok_or_else(|| handoff_error("unfunded handoff cash"))?;
    Ok(())
}
impl EbReorgContract18V14 {
    fn election_deadline(&self) -> InstitutionalInstant {
        let mut end = self.acceptance_at.clone();
        end.date = end.date.add_months(2, false);
        if let Some(demand) = &self.demand_received_at {
            let mut due = demand.clone();
            due.date = due.date.add_days(30);
            end = end.min(due);
        }
        end.min(self.decision_deadline.clone())
    }
}
fn funded(s: &EbReorgHandoffStateV14, p: &ReorgPlanV11) -> bool {
    p.new_money_fen == 0
        || s.processed
            .contains(&format!("fund:{}:{}", p.plan_id.len(), p.plan_id))
}
fn confirmed_plan<'a>(
    c: &'a EbReorgHandoffConfigV14,
    s: &EbReorgHandoffStateV14,
) -> Option<&'a ReorgPlanV11> {
    c.reorg_terms
        .plans
        .iter()
        .find(|p| Some(&p.plan_id) == s.confirmed_plan_id.as_ref())
}
pub(super) fn validate_handoff(
    c: &EbReorgHandoffConfigV14,
    s: &EbReorgHandoffStateV14,
) -> Result<(), CbPricingError> {
    if c.debtor_id.is_empty() || c.administrator.0.is_empty() || c.max_actions_per_stage == 0 {
        return Err(handoff_error("invalid handoff identity/menu"));
    }
    inst_unique(s.pools.iter().map(|x| x.pool_id.as_str()))?;
    inst_unique(s.claims.iter().map(|x| x.claim_id.as_str()))?;
    inst_unique(s.receipts.iter().map(|x| x.receipt_id.as_str()))?;
    inst_unique(s.securities.iter().map(|x| x.security_id.as_str()))?;
    inst_unique(s.recourse.iter().map(|x| x.recourse_id.as_str()))?;
    inst_unique(s.fruits.iter().map(|x| x.fruit_id.as_str()))?;
    inst_unique(s.contracts18.iter().map(|x| x.contract_id.as_str()))?;
    inst_unique(s.equity_lots.iter().map(|x| x.lot_id.as_str()))?;
    inst_unique(s.installments.iter().map(|x| x.obligation_id.as_str()))?;
    eb10_disjoint(
        &s.property
            .iter()
            .map(|p| p.property.clone())
            .collect::<Vec<_>>(),
    )?;
    for contract in &s.contracts18 {
        if contract.source_id.is_empty()
            || contract.contract_id.is_empty()
            || !s.claims.iter().any(|x| {
                x.claim_id == contract.terminated_damage_claim_id
                    && x.class == ReorgClassV11::Ordinary
            })
        {
            return Err(handoff_error(
                "executory contract lacks bound ordinary damage claim/source",
            ));
        }
    }
    for claim in &s.claims {
        if claim.claim_id.is_empty()
            || claim.debtor_id != c.debtor_id
            || claim.admitted_fen.numerator == 0
        {
            return Err(handoff_error("invalid handoff claim"));
        }
        let sum = claim
            .cash_satisfied_fen
            .plus(&claim.noncash_satisfied_fen)?
            .plus(&claim.discharged_fen)?
            .plus(&claim.remaining_fen)?;
        if claim
            .estate_receipts_fen
            .checked_cmp(
                &claim
                    .cash_satisfied_fen
                    .plus(&claim.noncash_satisfied_fen)?,
            )?
            .is_gt()
        {
            return Err(handoff_error("estate receipts exceed actual performance"));
        }
        if sum.checked_cmp(&claim.admitted_fen)?.is_ne() {
            return Err(handoff_error("handoff claim decomposition mismatch"));
        }
    }
    for pool in &s.pools {
        if pool.pool_id.is_empty()
            || pool
                .ranks
                .iter()
                .any(|r| r.claim_ids.is_empty() || r.authority_id.is_empty())
        {
            return Err(handoff_error("unresolved court pool rank"));
        }
    }
    let mut receipt_by_claim = BTreeMap::<String, u128>::new();
    let mut receipt_by_security = BTreeMap::<(&str, &str), u128>::new();
    for receipt in &s.receipts {
        ExactValueV11::new(
            receipt.residual_claim_delta_fen.numerator,
            receipt.residual_claim_delta_fen.denominator,
        )?;
        if receipt.receipt_id.is_empty()
            || receipt.recipient.0.is_empty()
            || receipt.paid_fen == 0 && receipt.residual_claim_delta_fen.numerator == 0
            || !s.pools.iter().any(|p| p.pool_id == receipt.pool_id)
            || s.claims
                .iter()
                .find(|c| c.claim_id == receipt.claim_id)
                .is_none_or(|c| c.creditor != receipt.recipient)
        {
            return Err(handoff_error(
                "historical receipt is not bound to one claim",
            ));
        }
        if let Some(security_id) = &receipt.security_id
            && !s.securities.iter().any(|security| {
                &security.security_id == security_id
                    && security.principal_claim_ids.contains(&receipt.claim_id)
            })
        {
            return Err(handoff_error(
                "historical security receipt lacks beneficiary binding",
            ));
        }
        if let Some(security_id) = &receipt.security_id {
            let total = receipt_by_security
                .entry((security_id.as_str(), receipt.claim_id.as_str()))
                .or_default();
            *total = total
                .checked_add(receipt.paid_fen)
                .ok_or_else(v11_numeric)?;
        }
        let total = receipt_by_claim
            .entry(receipt.claim_id.clone())
            .or_default();
        *total = total
            .checked_add(receipt.paid_fen)
            .ok_or_else(v11_numeric)?;
    }
    for (claim_id, paid) in receipt_by_claim {
        let claim = s
            .claims
            .iter()
            .find(|claim| claim.claim_id == claim_id)
            .ok_or_else(|| handoff_error("receipt claim missing"))?;
        if ExactRatio::integer(paid)
            .checked_cmp(&claim.admitted_fen)?
            .is_gt()
        {
            return Err(handoff_error("aggregate receipts exceed admitted claim"));
        }
    }
    for ((security_id, claim_id), paid) in receipt_by_security {
        let security = s
            .securities
            .iter()
            .find(|security| security.security_id == security_id)
            .ok_or_else(|| handoff_error("receipt security missing"))?;
        if let Some(cap) = security.claim_caps_fen.get(claim_id)
            && ExactRatio::integer(paid).checked_cmp(cap)?.is_gt()
        {
            return Err(handoff_error(
                "historical security receipts exceed claim collateral cap",
            ));
        }
    }
    for sec in &s.securities {
        if sec.security_id.is_empty()
            || sec.ranks.iter().any(|r| r.claim_ids.is_empty())
            || (sec.property.is_empty()
                && !s.processed.contains(&format!(
                    "released:{}:{}",
                    sec.security_id.len(),
                    sec.security_id
                )))
            || sec.principal_claim_ids.is_empty()
            || sec
                .claim_caps_fen
                .keys()
                .any(|id| !sec.principal_claim_ids.contains(id))
            || sec.claim_caps_fen.iter().any(|(id, cap)| {
                match s.claims.iter().find(|claim| &claim.claim_id == id) {
                    None => true,
                    Some(claim) => cap
                        .checked_cmp(&claim.admitted_fen)
                        .map_or(true, |order| order.is_gt()),
                }
            })
            || sec.ranks.windows(2).any(|x| x[0].rank >= x[1].rank)
        {
            return Err(handoff_error("unresolved security rank"));
        }
    }
    for recourse in &s.recourse {
        recourse.maximum_fen.checked()?;
        recourse.guaranteed_paid_fen.checked()?;
        recourse.estate_recovered_fen.checked()?;
        let root = s
            .claims
            .iter()
            .find(|x| x.claim_id == recourse.creditor_claim_id);
        if recourse.root_debt_id.is_empty()
            || recourse.guarantor.0.is_empty()
            || recourse.authority_id.is_empty()
            || root.is_none_or(|x| x.root_debt_id != recourse.root_debt_id)
            || recourse
                .guaranteed_paid_fen
                .checked_cmp(&recourse.maximum_fen)?
                .is_gt()
            || recourse
                .estate_recovered_fen
                .checked_cmp(&recourse.guaranteed_paid_fen)?
                .is_gt()
        {
            return Err(handoff_error("unbound or excessive guarantee recourse"));
        }
        let id = format!("subrogation:{}", recourse.recourse_id);
        if let Some(sub) = s.claims.iter().find(|x| x.claim_id == id)
            && (sub.creditor != recourse.guarantor
                || sub.root_debt_id != recourse.root_debt_id
                || sub
                    .admitted_fen
                    .checked_cmp(&recourse.guaranteed_paid_fen)?
                    .is_ne()
                || sub
                    .estate_receipts_fen
                    .checked_cmp(&recourse.estate_recovered_fen)?
                    .is_ne())
        {
            return Err(handoff_error(
                "recourse claim differs from actual guarantee performance",
            ));
        }
    }
    Ok(())
}

fn handoff_account_move_ratio(
    s: &mut EbReorgHandoffStateV14,
    from: &EbReorgAccountV14,
    to: &EbReorgAccountV14,
    amount: &ExactRatio,
) -> Result<(), CbPricingError> {
    let amount = amount.checked()?;
    let whole = amount.floor()?;
    if whole > 0 {
        account_debit(s, from, whole).map_err(|_| handoff_action_error("unfunded handoff cash"))?;
        account_credit(s, to, whole)?;
    }
    let residual = amount.minus(&ExactRatio::integer(whole))?;
    if residual.numerator > 0 {
        let claim = exact_value_ratio(&residual)?;
        let source = s
            .cash
            .get_mut(from)
            .ok_or_else(|| handoff_error("unknown handoff cash source"))?;
        source.residual_claim_fen = source.residual_claim_fen.checked_sub(&claim)?;
        let destination = s
            .cash
            .get_mut(to)
            .ok_or_else(|| handoff_error("unknown handoff cash destination"))?;
        destination.residual_claim_fen = destination.residual_claim_fen.checked_add(&claim)?;
    }
    Ok(())
}

fn property_intersection(
    a: &EbPropertyIntervalV10,
    b: &EbPropertyIntervalV10,
) -> Option<EbPropertyIntervalV10> {
    if !eb10_overlap(a, b) {
        return None;
    }
    Some(EbPropertyIntervalV10 {
        lot_id: a.lot_id.clone(),
        start: a.start.max(b.start),
        end: a.end.min(b.end),
    })
}

fn relabel_property(
    s: &mut EbReorgHandoffStateV14,
    cuts: &[EbPropertyIntervalV10],
    domain: EbReorgDomainV14,
) {
    let mut replacement = Vec::with_capacity(s.property.len());
    for old in std::mem::take(&mut s.property) {
        let affected = cuts
            .iter()
            .filter_map(|cut| property_intersection(&old.property, cut))
            .collect::<Vec<_>>();
        if affected.is_empty() {
            replacement.push(old);
            continue;
        }
        for free in eb10_subtract(std::slice::from_ref(&old.property), &affected) {
            let mut part = old.clone();
            part.property = free;
            replacement.push(part);
        }
        for part in affected {
            let mut moved = old.clone();
            moved.property = part;
            moved.domain = domain.clone();
            replacement.push(moved);
        }
    }
    s.property = replacement;
}

fn fruit_destination(
    s: &EbReorgHandoffStateV14,
    f: &EbReorgFruitV14,
) -> Result<EbReorgAccountV14, CbPricingError> {
    if let Some(id) = &f.funded_pool_id {
        let pool = s
            .pools
            .iter()
            .find(|pool| &pool.pool_id == id)
            .ok_or_else(|| handoff_error("unknown funded fruit pool"))?;
        if !f.controlling_order_ids.is_empty()
            && pool
                .controlling_order_ids
                .is_disjoint(&f.controlling_order_ids)
        {
            return Err(handoff_error(
                "funded fruit pool does not match the controlling order",
            ));
        }
        return Ok(pool.cash_account.clone());
    }
    let mut matched = s.pools.iter().filter(|pool| {
        !pool
            .controlling_order_ids
            .is_disjoint(&f.controlling_order_ids)
    });
    if let Some(pool) = matched.next() {
        if matched.next().is_some() {
            return Err(v11_tail(
                "ambiguous fruit destination requires an explicit funded pool",
            ));
        }
        return Ok(pool.cash_account.clone());
    }
    Ok(domain_account(&f.resolved_domain))
}

fn domain_account(domain: &EbReorgDomainV14) -> EbReorgAccountV14 {
    match domain {
        EbReorgDomainV14::DebtorEstate(id) => EbReorgAccountV14::Estate(id.clone()),
        EbReorgDomainV14::IndependentTrust(id) => EbReorgAccountV14::Trust(id.clone()),
        EbReorgDomainV14::ThirdParty(id) | EbReorgDomainV14::Disputed(id) => {
            EbReorgAccountV14::Court(id.clone())
        }
        EbReorgDomainV14::Delivered(actor) => EbReorgAccountV14::Actor(actor.clone()),
    }
}

fn process_fruit_event(
    s: &mut EbReorgHandoffStateV14,
    fruit_id: &str,
    node: &EbReorgNodeV14,
    tax_recipient: &ActorIdV11,
) -> Result<(), CbPricingError> {
    let index = s
        .fruits
        .iter()
        .position(|f| f.fruit_id == fruit_id)
        .ok_or_else(|| handoff_error("unknown detached fruit"))?;
    if s.fruits[index].paid {
        return Ok(());
    }
    if s.processed.contains(&format!("fruit:{fruit_id}")) {
        return Err(handoff_error("stale fruit payment marker"));
    }
    let fruit = s.fruits[index].clone();
    let at = &node.at;
    if fruit.record_at > fruit.detached_at
        || fruit.detached_at > fruit.payable_at
        || fruit.payable_at > *at
    {
        return Err(handoff_error("fruit entered before payable instant"));
    }
    match &fruit.kind {
        EbReorgFruitKindV14::Cash { gross_fen, tax_fen } => {
            if !node.cash_open {
                return Err(handoff_error("fruit cash session closed"));
            }
            let net = gross_fen.minus(tax_fen)?;
            let destination = fruit_destination(s, &fruit)?;
            if !s.cash.contains_key(&destination) {
                if matches!(destination, EbReorgAccountV14::Court(_)) {
                    s.cash.insert(
                        destination.clone(),
                        EbReorgCashBalanceV14 {
                            fen: 0,
                            residual_claim_fen: ExactValueV11::from_fen(0)?,
                        },
                    );
                } else {
                    return Err(handoff_error("fruit destination account is missing"));
                }
            }
            handoff_account_move_ratio(
                s,
                &EbReorgAccountV14::Actor(fruit.payer.clone()),
                &destination,
                &net,
            )?;
            if tax_fen.numerator > 0 {
                let tax_account = EbReorgAccountV14::Actor(tax_recipient.clone());
                if !s.cash.contains_key(&tax_account) {
                    s.cash.insert(
                        tax_account.clone(),
                        EbReorgCashBalanceV14 {
                            fen: 0,
                            residual_claim_fen: ExactValueV11::from_fen(0)?,
                        },
                    );
                }
                handoff_account_move_ratio(
                    s,
                    &EbReorgAccountV14::Actor(fruit.payer.clone()),
                    &tax_account,
                    tax_fen,
                )?;
            }
        }
        EbReorgFruitKindV14::Stock { property } => {
            if !node.securities_open {
                return Err(handoff_error("fruit securities session closed"));
            }
            eb10_disjoint(property)?;
            if property.iter().any(|p| {
                s.property
                    .iter()
                    .any(|owned| eb10_overlap(p, &owned.property))
            }) {
                return Err(handoff_error("stock fruit title overlaps existing custody"));
            }
            for p in property {
                s.property.push(EbReorgPropertyV14 {
                    property: p.clone(),
                    domain: fruit.resolved_domain.clone(),
                    registered_holder: fruit.beneficiary.clone(),
                    residual_beneficiary: fruit.beneficiary.clone(),
                    registered_at: at.clone(),
                    transferable_from: at.clone(),
                    security_ids: BTreeSet::new(),
                    parent_fruit_event: Some(fruit.fruit_id.clone()),
                });
            }
        }
    }
    s.fruits[index].paid = true;
    s.processed.insert(format!("fruit:{fruit_id}"));
    Ok(())
}

fn total_physical_property(s: &EbReorgHandoffStateV14) -> Result<u128, CbPricingError> {
    let mut rows = s
        .property
        .iter()
        .map(|p| p.property.clone())
        .chain(s.securities.iter().flat_map(|sec| sec.property.clone()))
        .collect::<Vec<_>>();
    rows.sort_by(|a, b| (&a.lot_id, a.start, a.end).cmp(&(&b.lot_id, b.start, b.end)));
    let mut last: Option<EbPropertyIntervalV10> = None;
    let mut total = 0u128;
    for p in rows {
        eb10_quantity(&p)?;
        if let Some(old) = last.as_mut()
            && old.lot_id == p.lot_id
            && p.start <= old.end
        {
            old.end = old.end.max(p.end);
            continue;
        }
        if let Some(old) = last.replace(p) {
            total = total
                .checked_add(u128::from(eb10_quantity(&old)?))
                .ok_or_else(v11_numeric)?;
        }
    }
    if let Some(old) = last {
        total = total
            .checked_add(u128::from(eb10_quantity(&old)?))
            .ok_or_else(v11_numeric)?;
    }
    Ok(total)
}

fn finish_handoff(
    c: &EbReorgHandoffConfigV14,
    s: &mut EbReorgHandoffStateV14,
    node: &EbReorgNodeV14,
) -> Result<(), CbPricingError> {
    for contract in &mut s.contracts18 {
        let deadline = contract.election_deadline();
        if node.at > deadline && contract.continued.is_none() {
            contract.continued = Some(false);
        }
    }
    if node.complete_if_performed
        && matches!(
            s.phase,
            EbReorgPhaseV14::Confirmed | EbReorgPhaseV14::Performing
        )
        && s.equity_lots.iter().all(|l| l.registered)
        && s.installments
            .iter()
            .all(|o| s.performed.contains(&o.obligation_id))
        && let Some(plan) = confirmed_plan(c, s)
        && funded(s, plan)
    {
        let amounts = validate_plan_schedule(
            plan,
            &c.reorg_terms.proposer,
            &c.execution_terms.base.cost_recipient,
            &s.installments,
            &s.equity_lots,
            ScheduleCoverage::Complete,
        )?;
        // Art. 94 makes the approved reduction permanent only after actual
        // delivery. A paid flag alone cannot discharge the rest of the debt.
        for d in &plan.distributions {
            let claim = s
                .claims
                .iter_mut()
                .find(|x| x.claim_id == d.claim_id)
                .ok_or_else(|| handoff_error("confirmed distribution lacks admitted claim"))?;
            let equity = amounts
                .get(d.claim_id.as_str())
                .copied()
                .unwrap_or_default()
                .equity_fen()?;
            let approved = ExactRatio::integer(d.debt_extinguished_fen);
            let schedule = ExactRatio::integer(v11_add(d.cash_fen, equity)?);
            if claim
                .cash_satisfied_fen
                .checked_cmp(&ExactRatio::integer(d.cash_fen))?
                .is_lt()
                || claim
                    .noncash_satisfied_fen
                    .checked_cmp(&ExactRatio::integer(equity))?
                    .is_lt()
                || approved.checked_cmp(&claim.admitted_fen)?.is_gt()
                || schedule
                    .plus(&claim.remaining_fen)?
                    .checked_cmp(&approved)?
                    .is_gt()
            {
                return Err(handoff_error(
                    "handoff performance or discharge conflicts with confirmed debt",
                ));
            }
            claim.discharged_fen = claim.discharged_fen.plus(&claim.remaining_fen)?;
            claim.remaining_fen = ExactRatio::integer(0);
        }
        if s.claims
            .iter()
            .any(|claim| claim.remaining_fen.numerator > 0)
        {
            return Err(v11_tail(
                "completion leaves claims outside the confirmed plan",
            ));
        }
        s.phase = EbReorgPhaseV14::Completed;
    }
    s.last_at = Some(node.at.clone());
    validate_handoff(c, s)
}

pub fn initialize_eb_reorg_handoff_v14(
    c: &EbReorgHandoffConfigV14,
) -> Result<EbReorgHandoffStateV14, CbPricingError> {
    let s = c.opening.clone();
    validate_handoff(c, &s)?;
    Ok(s)
}

pub fn import_eb_trust_handoff_v14(
    c: &EbReorgHandoffConfigV14,
    legacy: &EbTrustStateV13,
    pools: &[EbReorgCourtPoolV14],
    fruits: &[EbReorgFruitV14],
    receipts: &[EbReorgReceiptV14],
) -> Result<EbReorgHandoffStateV14, CbPricingError> {
    import_eb_trust_handoff_with_epoch_v16(c, legacy, pools, fruits, receipts, true)
}

/// `true` retains the legacy original-face receipt convention. `false` imports
/// an outstanding-only trust balance and restores historical face exactly once.
pub fn import_eb_trust_handoff_with_epoch_v16(
    c: &EbReorgHandoffConfigV14,
    legacy: &EbTrustStateV13,
    pools: &[EbReorgCourtPoolV14],
    fruits: &[EbReorgFruitV14],
    receipts: &[EbReorgReceiptV14],
    original_face_receipt_epoch: bool,
) -> Result<EbReorgHandoffStateV14, CbPricingError> {
    if legacy.elections.iter().any(|e| {
        matches!(
            e.status,
            EbTrustElectionStatusV13::Requested | EbTrustElectionStatusV13::Reserved
        )
    }) {
        return Err(v11_tail("settle frozen EB elections before legacy handoff"));
    }
    let mut s = c.opening.clone();
    s.last_at = s.last_at.max(legacy.last_at.clone());
    s.phase = EbReorgPhaseV14::TransferReview;
    s.pools = pools.to_vec();
    s.fruits = fruits.to_vec();
    s.receipts = receipts.to_vec();
    s.registry = legacy.registry.clone();
    s.pending_elections = legacy.elections.clone();
    s.property = legacy
        .lots
        .iter()
        .map(|l| EbReorgPropertyV14 {
            property: l.property.clone(),
            domain: match &l.domain {
                EbTrustPropertyDomainV13::SegregatedTrust(id) => {
                    EbReorgDomainV14::IndependentTrust(id.clone())
                }
                EbTrustPropertyDomainV13::SponsorOwn => {
                    EbReorgDomainV14::DebtorEstate(c.debtor_id.clone())
                }
                EbTrustPropertyDomainV13::HolderDelivered(a)
                | EbTrustPropertyDomainV13::BuyerDelivered(a) => {
                    EbReorgDomainV14::Delivered(a.clone())
                }
            },
            registered_holder: l.registered_owner.clone(),
            residual_beneficiary: l.residual_owner.clone(),
            registered_at: l.registered_at.clone(),
            transferable_from: InstitutionalInstant {
                date: l.sale_from,
                phase: 0,
                sequence: 0,
            },
            security_ids: l.security_id.iter().cloned().collect(),
            parent_fruit_event: None,
        })
        .collect();
    for (actor, amount) in &legacy.cash {
        let key = EbReorgAccountV14::Actor(actor.clone());
        if let Some(existing) = s.cash.get(&key)
            && existing.fen != 0
            && existing.fen != *amount
        {
            return Err(handoff_error(
                "legacy cash conflicts with opening handoff cash",
            ));
        }
        if let Some(existing) = s.cash.get_mut(&key) {
            existing.fen = *amount;
        } else {
            s.cash.insert(
                key,
                EbReorgCashBalanceV14 {
                    fen: *amount,
                    residual_claim_fen: ExactValueV11::from_fen(0)?,
                },
            );
        }
    }
    s.claims.clear();
    for (tranche_id, debt) in &legacy.debts {
        let total_units = v11_sum(debt.holdings.values().map(|x| u128::from(*x)))?;
        for (creditor, units) in debt.holdings.iter().filter(|(_, units)| **units > 0) {
            let admitted = debt
                .remaining_fen
                .times(&ExactRatio::new(u128::from(*units), total_units)?)?;
            s.claims.push(EbReorgClaimV14 {
                claim_id: format!("{tranche_id}:{}", creditor.0),
                root_debt_id: tranche_id.clone(),
                creditor: creditor.clone(),
                debtor_id: c.debtor_id.clone(),
                class: ReorgClassV11::Ordinary,
                admitted_fen: admitted.clone(),
                cash_satisfied_fen: ExactRatio::integer(0),
                noncash_satisfied_fen: ExactRatio::integer(0),
                discharged_fen: ExactRatio::integer(0),
                remaining_fen: admitted.clone(),
                estate_participation_basis_fen: admitted,
                estate_receipts_fen: ExactRatio::integer(0),
                security_receipts_fen: ExactRatio::integer(0),
                voting_eligible: true,
                deficiency_to_ordinary: false,
            });
        }
    }
    let mut receipt_totals = BTreeMap::<String, (u128, u128)>::new();
    for receipt in receipts {
        let totals = receipt_totals.entry(receipt.claim_id.clone()).or_default();
        let total = if receipt.security_id.is_some() || receipt.collateral_receipt {
            &mut totals.1
        } else {
            &mut totals.0
        };
        *total = total
            .checked_add(receipt.paid_fen)
            .ok_or_else(v11_numeric)?;
    }
    for (claim_id, (cash, security)) in receipt_totals {
        let claim = s
            .claims
            .iter_mut()
            .find(|claim| claim.claim_id == claim_id)
            .ok_or_else(|| handoff_error("import receipt is not bound to an admitted claim"))?;
        let cash = ExactRatio::integer(cash);
        let security = ExactRatio::integer(security);
        let total = cash.plus(&security)?;
        if original_face_receipt_epoch {
            if total.checked_cmp(&claim.admitted_fen)?.is_gt() {
                return Err(handoff_error(
                    "aggregate historical receipts exceed admitted claim",
                ));
            }
        } else {
            claim.admitted_fen = claim.admitted_fen.plus(&total)?;
            claim.estate_participation_basis_fen = claim.admitted_fen.clone();
        }
        claim.cash_satisfied_fen = cash;
        claim.noncash_satisfied_fen = security.clone();
        claim.security_receipts_fen = security;
        claim.estate_receipts_fen = total.clone();
        claim.remaining_fen = claim.admitted_fen.minus(&total)?;
        claim.deficiency_to_ordinary =
            claim.security_receipts_fen.numerator > 0 && claim.remaining_fen.numerator > 0;
    }
    validate_handoff(c, &s)?;
    // Opening balances may already include this history on a round-trip import.
    // Never discard a prior receipt or replay its signed residual a second time.
    for previous in &c.opening.receipts {
        let old_source = c
            .opening
            .pools
            .iter()
            .find(|pool| pool.pool_id == previous.pool_id)
            .map(|pool| &pool.cash_account);
        let source = s
            .pools
            .iter()
            .find(|pool| pool.pool_id == previous.pool_id)
            .map(|pool| &pool.cash_account);
        if !receipts.contains(previous) || old_source != source {
            return Err(handoff_error(
                "import would discard or change a historical receipt/source",
            ));
        }
    }
    for receipt in receipts {
        if c.opening.receipts.contains(receipt) || receipt.residual_claim_delta_fen.numerator == 0 {
            continue;
        }
        let source = s
            .pools
            .iter()
            .find(|pool| pool.pool_id == receipt.pool_id)
            .ok_or_else(|| handoff_error("receipt pool missing"))?
            .cash_account
            .clone();
        let delta = &receipt.residual_claim_delta_fen;
        let balance = s.cash.entry(source).or_insert(EbReorgCashBalanceV14 {
            fen: 0,
            residual_claim_fen: ExactValueV11::from_fen(0)?,
        });
        balance.residual_claim_fen = balance.residual_claim_fen.checked_sub(delta)?;
        let balance = s
            .cash
            .entry(EbReorgAccountV14::Actor(receipt.recipient.clone()))
            .or_insert(EbReorgCashBalanceV14 {
                fen: 0,
                residual_claim_fen: ExactValueV11::from_fen(0)?,
            });
        balance.residual_claim_fen = balance.residual_claim_fen.checked_add(delta)?;
    }
    Ok(s)
}

pub fn allocate_eb_reorg_integer_rank_v14(
    cash: u128,
    demands: &BTreeMap<String, u128>,
) -> Result<EbReorgRankedPaymentV14, CbPricingError> {
    inst_unique(demands.keys().map(String::as_str))?;
    let total = demands
        .values()
        .try_fold(0u128, |a, x| a.checked_add(*x).ok_or_else(v11_numeric))?;
    let budget = cash.min(total);
    let ratio_demands = demands
        .iter()
        .map(|(id, q)| (id.clone(), ExactRatio::integer(*q)))
        .collect::<BTreeMap<_, _>>();
    let (paid, adjustment) = super::exact_largest_remainder(budget, &ratio_demands)?;
    let mut exact = BTreeMap::new();
    for (id, demand) in demands {
        let x = if total == 0 {
            ExactRatio::integer(0)
        } else {
            ExactRatio::new(budget, total)?.times(&ExactRatio::integer(*demand))?
        };
        exact.insert(id.clone(), x);
    }
    Ok(EbReorgRankedPaymentV14 {
        paid_fen: paid,
        exact_entitlement_fen: exact,
        fractional_adjustment_fen: adjustment,
        remaining_pool_fen: cash - budget,
    })
}

fn lift_stays(
    stayed: &mut BTreeSet<String>,
    orders: &[EbJudicialOrderV10],
    scope: &[EbPropertyIntervalV10],
) -> Result<(), CbPricingError> {
    // This state represents stays by whole order ID. Never free unrelated
    // title when a court releases only part of the order.
    for order in orders {
        if stayed.contains(&order.order_id)
            && order
                .scope
                .iter()
                .any(|old| scope.iter().any(|new| eb10_overlap(old, new)))
        {
            if !eb10_subtract(&order.scope, scope).is_empty() {
                return Err(v11_tail(
                    "partial stay release requires separately scoped court orders",
                ));
            }
            stayed.remove(&order.order_id);
        }
    }
    Ok(())
}

fn permission_pool<'a>(
    s: &'a EbReorgHandoffStateV14,
    i: &EbReorgCashInstructionV14,
    at: &InstitutionalInstant,
) -> Result<&'a EbReorgCourtPoolV14, CbPricingError> {
    if i.instruction_id.is_empty()
        || i.authority_id.is_empty()
        || i.valid_from > *at
        || *at > i.valid_through
    {
        return Err(handoff_error("cash permission outside authority"));
    }
    let pool = s
        .pools
        .iter()
        .find(|p| p.pool_id == i.pool_id)
        .ok_or_else(|| handoff_error("cash permission references unknown pool"))?;
    if i.ranks.is_empty() || i.maximum_fen == 0 {
        return Err(handoff_error("nonzero cash permission needs bound ranks"));
    }
    inst_unique(
        i.ranks
            .iter()
            .flat_map(|r| r.claim_ids.iter().map(String::as_str)),
    )?;
    let mut previous = 0;
    for rank in &i.ranks {
        if rank.rank <= previous || rank.claim_ids.is_empty() || rank.authority_id.is_empty() {
            return Err(handoff_error("cash permission rank order is invalid"));
        }
        previous = rank.rank;
        if rank
            .claim_ids
            .iter()
            .any(|id| !s.claims.iter().any(|claim| &claim.claim_id == id))
        {
            return Err(handoff_error(
                "cash permission rank references unknown claim",
            ));
        }
    }
    if matches!(pool.origin_domain, EbReorgDomainV14::IndependentTrust(_))
        && matches!(pool.residual_domain, EbReorgDomainV14::DebtorEstate(_))
        && i.applicable_exception.is_none()
    {
        return Err(handoff_error(
            "trust-to-estate cash transfer lacks statutory exception",
        ));
    }
    if i.residual_destination != domain_account(&pool.residual_domain) {
        return Err(handoff_error(
            "court cash residual destination conflicts with ownership",
        ));
    }
    Ok(pool)
}

fn process_court_event(
    c: &EbReorgHandoffConfigV14,
    s: &mut EbReorgHandoffStateV14,
    e: &EbReorgCourtEventV14,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    match e {
        EbReorgCourtEventV14::TransferForReview {
            event_id,
            at: event_at,
            authority_id,
        } => {
            if !matches!(
                s.phase,
                EbReorgPhaseV14::PreAcceptance | EbReorgPhaseV14::TransferReview
            ) || event_at != at
                || authority_id.is_empty()
                || event_id.is_empty()
                || !s.processed.insert(format!("court:{event_id}"))
            {
                return Err(handoff_error("invalid transfer-review order"));
            }
            s.phase = EbReorgPhaseV14::TransferReview;
            for o in &s.registry.orders {
                // Judicial stays are estate/disputed-domain instructions.  A
                // registered segregated-trust title remains outside the estate
                // unless the order carries a proved statutory exception.
                let trust_overlap = !o.scope.is_empty()
                    && o.scope.iter().any(|scope| {
                        s.property.iter().any(|property| {
                            matches!(property.domain, EbReorgDomainV14::IndependentTrust(_))
                                && eb10_overlap(scope, &property.property)
                        })
                    });
                let estate_overlap = o.scope.iter().any(|scope| {
                    s.property.iter().any(|p| {
                        !matches!(p.domain, EbReorgDomainV14::IndependentTrust(_))
                            && eb10_overlap(scope, &p.property)
                    })
                });
                if trust_overlap && estate_overlap {
                    return Err(v11_tail(
                        "mixed trust/estate stay requires separately scoped orders",
                    ));
                }
                if !trust_overlap {
                    s.stayed_orders.insert(o.order_id.clone());
                }
            }
        }
        EbReorgCourtEventV14::Accept(a) => {
            if a.at != *at
                || !matches!(
                    s.phase,
                    EbReorgPhaseV14::PreAcceptance | EbReorgPhaseV14::TransferReview
                )
                || a.event_id.is_empty()
                || a.debtor_id != c.debtor_id
                || a.administrator != c.administrator
                || a.authority_id.is_empty()
                || s.accepted_event_id.is_some()
            {
                return Err(handoff_error("invalid/replayed acceptance"));
            }
            if a.estate_property
                .iter()
                .chain(a.preserved_trust_property.iter())
                .chain(a.disputed_property.iter())
                .any(|p| !s.property.iter().any(|old| eb10_inside(p, &old.property)))
            {
                return Err(handoff_error(
                    "acceptance classification exceeds physical title",
                ));
            }
            let all_cuts = a
                .estate_property
                .iter()
                .chain(a.preserved_trust_property.iter())
                .chain(a.disputed_property.iter())
                .cloned()
                .collect::<Vec<_>>();
            eb10_disjoint(&all_cuts)?;
            for old in &s.property {
                if !eb10_subtract(std::slice::from_ref(&old.property), &all_cuts).is_empty() {
                    return Err(handoff_error(
                        "acceptance classification is not an exact property partition",
                    ));
                }
            }
            let pool_sets = [&a.estate_pool_ids, &a.trust_pool_ids, &a.disputed_pool_ids];
            for (i, left) in pool_sets.iter().enumerate() {
                for right in pool_sets.iter().skip(i + 1) {
                    if left.iter().any(|id| right.contains(id)) {
                        return Err(handoff_error("acceptance pool sets overlap"));
                    }
                }
            }
            if s.pending_elections.iter().any(|e| {
                matches!(
                    e.status,
                    EbTrustElectionStatusV13::Requested | EbTrustElectionStatusV13::Reserved
                )
            }) {
                return Err(v11_tail("unsettled frozen EB election"));
            }
            if s.pools.iter().any(|pool| {
                let memberships = pool_sets
                    .iter()
                    .filter(|set| set.contains(&pool.pool_id))
                    .count();
                memberships != 1
            }) {
                return Err(handoff_error(
                    "acceptance does not classify every court pool exactly once",
                ));
            }
            if pool_sets
                .iter()
                .flat_map(|set| set.iter())
                .any(|id| !s.pools.iter().any(|pool| &pool.pool_id == id))
            {
                return Err(handoff_error("acceptance references an unknown court pool"));
            }
            if a.estate_property.iter().any(|cut| {
                s.property.iter().any(|old| {
                    matches!(old.domain, EbReorgDomainV14::IndependentTrust(_))
                        && eb10_overlap(cut, &old.property)
                })
            }) {
                return Err(v11_tail(
                    "trust reclassification requires resolved revocation/property scope",
                ));
            }
            s.phase = EbReorgPhaseV14::Accepted;
            s.accepted_event_id = Some(a.event_id.clone());
            relabel_property(
                s,
                &a.estate_property,
                EbReorgDomainV14::DebtorEstate(a.debtor_id.clone()),
            );
            relabel_property(
                s,
                &a.preserved_trust_property,
                EbReorgDomainV14::IndependentTrust(c.eb_terms.trust_id.clone()),
            );
            relabel_property(
                s,
                &a.disputed_property,
                EbReorgDomainV14::Disputed(a.event_id.clone()),
            );
            for pool in &mut s.pools {
                if a.estate_pool_ids.contains(&pool.pool_id) {
                    pool.residual_domain = EbReorgDomainV14::DebtorEstate(a.debtor_id.clone());
                } else if a.trust_pool_ids.contains(&pool.pool_id) {
                    pool.residual_domain =
                        EbReorgDomainV14::IndependentTrust(c.eb_terms.trust_id.clone());
                } else if a.disputed_pool_ids.contains(&pool.pool_id) {
                    pool.residual_domain = EbReorgDomainV14::Disputed(a.event_id.clone());
                }
            }
        }
        EbReorgCourtEventV14::RejectAcceptance {
            event_id,
            at: event_at,
            authority_id,
        } => {
            if !matches!(
                s.phase,
                EbReorgPhaseV14::PreAcceptance | EbReorgPhaseV14::TransferReview
            ) || event_at != at
                || authority_id.is_empty()
                || event_id.is_empty()
                || !s.processed.insert(format!("court:{event_id}"))
            {
                return Err(handoff_error("invalid acceptance rejection"));
            }
            s.phase = EbReorgPhaseV14::TransferReview;
        }
        EbReorgCourtEventV14::ClassifyFruit {
            fruit_id,
            domain,
            authority_id,
        } => {
            let f = s
                .fruits
                .iter_mut()
                .find(|x| &x.fruit_id == fruit_id)
                .ok_or_else(|| handoff_error("unknown fruit"))?;
            if f.paid
                || authority_id.is_empty()
                || (authority_id != &c.residual_ownership_authority_id
                    && authority_id != &c.administrator.0)
            {
                return Err(handoff_error("missing fruit authority"));
            }
            f.resolved_domain = domain.clone();
            f.classification_authority_id = authority_id.clone();
        }
        EbReorgCourtEventV14::PermitCash(i) => {
            permission_pool(s, i, at)?;
            s.cash_permissions
                .insert(i.instruction_id.clone(), i.clone());
        }
        EbReorgCourtEventV14::ReleaseTrust {
            security_id,
            scope,
            authority_id,
        } => {
            let security = s
                .securities
                .iter_mut()
                .find(|security| security.security_id == *security_id)
                .ok_or_else(|| handoff_error("unknown trust security"))?;
            if authority_id.is_empty()
                || security
                    .release_authority_id
                    .as_ref()
                    .is_some_and(|old| old != authority_id)
            {
                return Err(handoff_error("invalid trust-release authority"));
            }
            if scope.is_empty()
                || eb10_disjoint(scope).is_err()
                || scope.iter().any(|part| {
                    !security
                        .property
                        .iter()
                        .any(|owned| eb10_inside(part, owned))
                })
            {
                return Err(handoff_error(
                    "trust release scope is not a nonempty property subset",
                ));
            }
            security.release_authority_id = Some(authority_id.clone());
            lift_stays(&mut s.stayed_orders, &s.registry.orders, scope)?;
        }
        EbReorgCourtEventV14::RestoreSecurityExercise {
            security_id,
            authority_id,
        } => {
            let security = s
                .securities
                .iter_mut()
                .find(|security| security.security_id == *security_id)
                .ok_or_else(|| handoff_error("unknown security exercise"))?;
            if authority_id.is_empty() {
                return Err(handoff_error("missing exercise-restoration authority"));
            }
            security.release_authority_id = Some(authority_id.clone());
            lift_stays(&mut s.stayed_orders, &s.registry.orders, &security.property)?;
        }
        EbReorgCourtEventV14::PlanAssessment(assessment) => {
            if s.phase != EbReorgPhaseV14::PlanVoting
                || assessment.at != *at
                || assessment.authority_id.is_empty()
                || !assessment.approves
                || !assessment.business_feasible
                || !assessment.equity_adjustment_fair
                || assessment.security_unimpaired.iter().any(|(id, ok)| {
                    !ok && assessment
                        .secured_delay_compensation_fen
                        .get(id)
                        .is_none_or(|fen| *fen == 0)
                })
                || s.selected_plan_id.as_ref() != Some(&assessment.plan_id)
            {
                return Err(handoff_error("plan assessment criteria not satisfied"));
            }
            let mut voting = c.reorg_terms.initial.clone();
            voting.ballots = s.ballots.clone();
            voting.voting_claims_fen = s
                .voting_claims
                .iter()
                .map(|(key, q)| {
                    let q = q.checked()?;
                    if q.denominator != 1 {
                        return Err(v11_tail(
                            "fractional legacy class register requires native evaluator",
                        ));
                    }
                    Ok((key.clone(), q.numerator))
                })
                .collect::<Result<_, CbPricingError>>()?;
            let passes = reorg_votes(&c.reorg_terms, &voting, &assessment.plan_id)?;
            let required = s
                .claims
                .iter()
                .filter(|x| {
                    x.voting_eligible
                        && x.remaining_fen.numerator > 0
                        && x.class != ReorgClassV11::NonVotingSocialInsurance
                })
                .map(|x| x.class.clone())
                .collect::<BTreeSet<_>>();
            if required.is_empty() || required.iter().any(|class| !passes.contains_key(class)) {
                return Err(handoff_error("missing required class register/ballots"));
            }
            let plan = c
                .reorg_terms
                .plans
                .iter()
                .find(|p| p.plan_id == assessment.plan_id)
                .ok_or_else(|| handoff_error("unknown assessed plan"))?;
            if !funded(s, plan) {
                return Err(handoff_error("plan lacks actual investor funding"));
            }
            if passes.values().any(|x| !x)
                && !reorg_protections(&c.reorg_terms, &voting, plan, assessment, &passes)?
            {
                return Err(handoff_error("class approval/cramdown protection failed"));
            }
            s.confirmed_plan_id = Some(assessment.plan_id.clone());
            s.phase = EbReorgPhaseV14::Confirmed;
        }
        EbReorgCourtEventV14::ExecutionAssessment(assessment) => {
            let (version, event_at, authority) = match assessment {
                ReorgExecutionCourtEventV12::PermitModification {
                    version,
                    at,
                    authority_id,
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
                }
                | ReorgExecutionCourtEventV12::ApproveReplacement {
                    version,
                    at,
                    authority_id,
                    ..
                } => (version, at, authority_id),
            };
            if !matches!(
                s.phase,
                EbReorgPhaseV14::Confirmed | EbReorgPhaseV14::Performing
            ) || event_at != at
                || authority.is_empty()
                || s.confirmed_plan_id.as_ref() != Some(version)
            {
                return Err(handoff_error("execution assessment is not bound to plan"));
            }
            match assessment {
                // Refusal of a modification is distinct from an Art. 93 order.
                ReorgExecutionCourtEventV12::RejectModification { .. } => {}
                ReorgExecutionCourtEventV12::TerminateExecutionAndDeclareBankruptcy { .. } => {
                    s.phase = EbReorgPhaseV14::FailedByCourt;
                }
                ReorgExecutionCourtEventV12::PermitModification { .. } => {
                    s.phase = EbReorgPhaseV14::Performing;
                }
                ReorgExecutionCourtEventV12::ApproveReplacement {
                    protected_floors_satisfied,
                    ..
                } => {
                    if !protected_floors_satisfied {
                        return Err(handoff_error(
                            "replacement protected floors are unsatisfied",
                        ));
                    }
                    s.phase = EbReorgPhaseV14::Performing;
                }
            }
        }
    }
    Ok(())
}

// SPC Security Interpretation Art. 23 applies to debtor-estate cash and
// equity. A third party's pre-acceptance transfer is a separate payment.
fn check_estate_subrogation(s: &EbReorgHandoffStateV14, id: &str) -> Result<(), CbPricingError> {
    if let Some(key) = id.strip_prefix("subrogation:")
        && let Some(r) = s.recourse.iter().find(|r| r.recourse_id == key)
        && s.claims
            .iter()
            .any(|claim| claim.claim_id == r.creditor_claim_id && claim.remaining_fen.numerator > 0)
    {
        return Err(v11_tail(
            "estate recourse requires prior satisfaction of the original creditor",
        ));
    }
    Ok(())
}

fn credit_claim(
    s: &mut EbReorgHandoffStateV14,
    index: usize,
    fen: Fen,
    noncash: bool,
) -> Result<(), CbPricingError> {
    let q = ExactRatio::integer(fen);
    let claim = &mut s.claims[index];
    if q.checked_cmp(&claim.remaining_fen)?.is_gt() {
        return Err(handoff_action_error("execution exceeds admitted residual"));
    }
    let paid = if noncash {
        &mut claim.noncash_satisfied_fen
    } else {
        &mut claim.cash_satisfied_fen
    };
    *paid = paid.plus(&q)?;
    claim.remaining_fen = claim.remaining_fen.minus(&q)?;
    claim.estate_receipts_fen = claim.estate_receipts_fen.plus(&q)?;
    if let Some(id) = claim.claim_id.strip_prefix("subrogation:")
        && let Some(r) = s.recourse.iter_mut().find(|r| r.recourse_id == id)
    {
        r.estate_recovered_fen = claim.estate_receipts_fen.clone();
    }
    Ok(())
}

fn handoff_transition_summary(
    initial: &EbReorgHandoffStateV14,
    s: EbReorgHandoffStateV14,
) -> Result<EbReorgHandoffTransitionV14, CbPricingError> {
    let before_cash = &initial.cash;
    let before_physical = total_physical_property(initial)?;
    let total_inflow_fen = s.cash.iter().try_fold(0u128, |total, (account, balance)| {
        let before = before_cash.get(account).map_or(0, |x| x.fen);
        if balance.fen >= before {
            total
                .checked_add(balance.fen - before)
                .ok_or_else(v11_numeric)
        } else {
            Ok(total)
        }
    })?;
    let total_outflow_fen = before_cash
        .iter()
        .try_fold(0u128, |total, (account, before)| {
            let after = s.cash.get(account).map_or(0, |x| x.fen);
            if before.fen >= after {
                total
                    .checked_add(before.fen - after)
                    .ok_or_else(v11_numeric)
            } else {
                Ok(total)
            }
        })?;
    let residual_claim_sum_fen = s
        .cash
        .values()
        .try_fold(ExactValueV11::from_fen(0)?, |total, balance| {
            total.checked_add(&balance.residual_claim_fen)
        })?;
    let debt_residual_fen =
        s.claims
            .iter()
            .try_fold(ExactValueV11::from_fen(0)?, |total, claim| {
                let decomposition = claim
                    .cash_satisfied_fen
                    .plus(&claim.noncash_satisfied_fen)?
                    .plus(&claim.discharged_fen)?
                    .plus(&claim.remaining_fen)?;
                total.checked_add(&exact_value_ratio(
                    &decomposition.minus(&claim.admitted_fen)?,
                )?)
            })?;
    let after_physical = total_physical_property(&s)?;
    let newly_detached_stock = s
        .fruits
        .iter()
        .filter(|fruit| {
            fruit.paid
                && initial
                    .fruits
                    .iter()
                    .find(|old| old.fruit_id == fruit.fruit_id)
                    .is_none_or(|old| !old.paid)
        })
        .try_fold(0u128, |total, fruit| match &fruit.kind {
            EbReorgFruitKindV14::Stock { property } => {
                property.iter().try_fold(total, |total, p| {
                    total
                        .checked_add(u128::from(eb10_quantity(p)?))
                        .ok_or_else(v11_numeric)
                })
            }
            EbReorgFruitKindV14::Cash { .. } => Ok(total),
        })?;
    let physical_share_residual = i128::try_from(after_physical).map_err(|_| v11_numeric())?
        - i128::try_from(before_physical).map_err(|_| v11_numeric())?
        - i128::try_from(newly_detached_stock).map_err(|_| v11_numeric())?;
    let priority_residual_fen = if s.pools.is_empty() {
        ExactRatio::integer(0)
    } else {
        let rank_claims = s
            .pools
            .iter()
            .flat_map(|pool| pool.ranks.iter().flat_map(|rank| rank.claim_ids.iter()))
            .collect::<BTreeSet<_>>();
        s.claims
            .iter()
            .filter(|claim| !rank_claims.contains(&claim.claim_id))
            .try_fold(ExactRatio::integer(0), |total, claim| {
                total.plus(&claim.remaining_fen)
            })?
    };
    Ok(EbReorgHandoffTransitionV14 {
        state: s,
        total_inflow_fen,
        total_outflow_fen,
        residual_claim_sum_fen,
        physical_share_residual,
        debt_residual_fen,
        priority_residual_fen,
    })
}

fn disburse_internal(
    c: &EbReorgHandoffConfigV14,
    s: &mut EbReorgHandoffStateV14,
    instruction_id: &str,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    validate_handoff(c, s)?;
    if s.processed.contains(&format!("cash:{instruction_id}")) {
        return Err(handoff_error(
            "court-cash instruction was already disbursed",
        ));
    }
    let instruction = s
        .cash_permissions
        .get(instruction_id)
        .cloned()
        .ok_or_else(|| handoff_error("unknown cash permission"))?;
    if s.last_at.as_ref().is_some_and(|last| last > at)
        || instruction.instruction_id != instruction_id
        || !instruction.bankruptcy_court_authority
    {
        return Err(handoff_error("cash release is not court-authorized"));
    }
    let p = permission_pool(s, &instruction, at)?;
    if *at < p.realized_at {
        return Err(handoff_error("court cash precedes pool realization"));
    }
    let estate_distribution = matches!(p.origin_domain, EbReorgDomainV14::DebtorEstate(_))
        && !matches!(
            s.phase,
            EbReorgPhaseV14::PreAcceptance | EbReorgPhaseV14::TransferReview
        );
    if instruction.ranks.len() != p.ranks.len()
        || instruction.ranks.iter().zip(&p.ranks).any(|(a, b)| {
            a.rank != b.rank
                || a.claim_ids.iter().collect::<BTreeSet<_>>()
                    != b.claim_ids.iter().collect::<BTreeSet<_>>()
        })
    {
        return Err(handoff_error(
            "cash instruction must retain the complete canonical rank schedule",
        ));
    }
    if matches!(p.origin_domain, EbReorgDomainV14::IndependentTrust(_))
        && instruction.applicable_exception.is_none()
    {
        let beneficiaries = s
            .securities
            .iter()
            .filter(|sec| {
                sec.property
                    .iter()
                    .any(|part| p.source_property.iter().any(|x| eb10_overlap(part, x)))
            })
            .flat_map(|sec| sec.principal_claim_ids.iter())
            .collect::<BTreeSet<_>>();
        if instruction
            .ranks
            .iter()
            .flat_map(|r| &r.claim_ids)
            .any(|id| !beneficiaries.contains(id))
        {
            return Err(v11_tail(
                "trust cash requires bound beneficiary/enforcement scope",
            ));
        }
    }
    let source = p.cash_account.clone();
    let available = account_balance(s, &source).min(instruction.maximum_fen);
    let mut outflow = 0u128;
    let mut senior_remaining = false;
    for rank in &instruction.ranks {
        if estate_distribution && outflow < available {
            for id in &rank.claim_ids {
                check_estate_subrogation(s, id)?;
            }
        }
        let demands = rank
            .claim_ids
            .iter()
            .map(|id| {
                let claim = s
                    .claims
                    .iter()
                    .find(|x| &x.claim_id == id)
                    .ok_or_else(|| handoff_error("unknown ranked claim"))?;
                Ok((id.clone(), claim.remaining_fen.clone()))
            })
            .collect::<Result<BTreeMap<_, _>, CbPricingError>>()?;
        if demands.is_empty() {
            continue;
        }
        let pay_budget = available.checked_sub(outflow).ok_or_else(v11_numeric)?;
        let (paid_fen, _) = super::exact_largest_remainder(pay_budget, &demands)?;
        let used = paid_fen
            .values()
            .try_fold(0u128, |a, q| a.checked_add(*q).ok_or_else(v11_numeric))?;
        if used > 0 {
            account_debit(s, &source, used)?;
            outflow += used;
        }
        for (id, q) in paid_fen {
            if q == 0 {
                continue;
            }
            let i = s
                .claims
                .iter()
                .position(|x| x.claim_id == id)
                .ok_or_else(|| handoff_error("ranked claim disappeared"))?;
            let owner = s.claims[i].creditor.clone();
            account_credit(s, &EbReorgAccountV14::Actor(owner.clone()), q)?;
            credit_claim(s, i, q, false)?;
            s.receipts.push(EbReorgReceiptV14 {
                receipt_id: format!("{instruction_id}:{id}:{q}"),
                pool_id: instruction.pool_id.clone(),
                security_id: None,
                claim_id: id.clone(),
                recipient: owner.clone(),
                paid_at: at.clone(),
                paid_fen: q,
                residual_claim_delta_fen: ExactValueV11::from_fen(0)?,
                collateral_receipt: false,
            });
        }
        // A sub-fen senior tail still blocks the next rank.
        senior_remaining = rank.claim_ids.iter().any(|id| {
            s.claims
                .iter()
                .any(|x| &x.claim_id == id && x.remaining_fen.numerator > 0)
        });
        if senior_remaining {
            break;
        }
    }
    if outflow < available && !senior_remaining {
        let q = available - outflow;
        account_debit(s, &source, q)?;
        account_credit(s, &instruction.residual_destination, q)?;
    }
    s.processed.insert(format!("cash:{instruction_id}"));
    Ok(())
}

pub fn disburse_eb_reorg_court_cash_v14(
    c: &EbReorgHandoffConfigV14,
    initial: &EbReorgHandoffStateV14,
    instruction_id: &str,
    at: &InstitutionalInstant,
) -> Result<EbReorgHandoffTransitionV14, CbPricingError> {
    let mut s = initial.clone();
    disburse_internal(c, &mut s, instruction_id, at)?;
    s.last_at = Some(at.clone());
    validate_handoff(c, &s)?;
    handoff_transition_summary(initial, s)
}

pub fn advance_eb_reorg_handoff_v14(
    c: &EbReorgHandoffConfigV14,
    initial: &EbReorgHandoffStateV14,
    node: &EbReorgNodeV14,
    choices: &[(ActorIdV11, EbReorgActionV14)],
) -> Result<EbReorgHandoffTransitionV14, CbPricingError> {
    let mut s = enter_handoff(c, initial, node, !choices.is_empty())?;
    apply_handoff_actions(
        c,
        &mut s,
        node,
        choices.iter().map(|(actor, action)| (actor, action)),
    )?;
    finish_handoff(c, &mut s, node)?;
    handoff_transition_summary(initial, s)
}

fn enter_handoff(
    c: &EbReorgHandoffConfigV14,
    initial: &EbReorgHandoffStateV14,
    node: &EbReorgNodeV14,
    action_stage: bool,
) -> Result<EbReorgHandoffStateV14, CbPricingError> {
    validate_handoff(c, initial)?;
    let mut s = initial.clone();
    let same_node_stage = action_stage
        && node.court_events.is_empty()
        && node.fruit_event_ids.is_empty()
        && node.stages.is_empty()
        && s.last_at.as_ref() == Some(&node.at);
    if s.last_at.as_ref().is_some_and(|x| x >= &node.at) && !same_node_stage {
        return Err(handoff_error("non-increasing handoff instant"));
    }
    for event in &node.court_events {
        process_court_event(c, &mut s, event, &node.at)?;
    }
    for fruit_id in &node.fruit_event_ids {
        process_fruit_event(&mut s, fruit_id, node, &c.eb_terms.roles.tax_recipient)?;
    }
    Ok(s)
}
fn return_pledged_title(
    s: &mut EbReorgHandoffStateV14,
    id: &str,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    let security = s
        .securities
        .iter_mut()
        .find(|x| x.security_id == id)
        .ok_or_else(|| handoff_error("unknown security"))?;
    let provider = &security.provider;
    for property in security.property.drain(..) {
        s.property.push(EbReorgPropertyV14 {
            property,
            domain: EbReorgDomainV14::Delivered(provider.clone()),
            registered_holder: provider.clone(),
            residual_beneficiary: provider.clone(),
            registered_at: at.clone(),
            transferable_from: at.clone(),
            security_ids: BTreeSet::new(),
            parent_fruit_event: None,
        });
    }
    s.processed.insert(format!("released:{}:{}", id.len(), id));
    Ok(())
}
fn apply_handoff_actions<'a>(
    c: &EbReorgHandoffConfigV14,
    s: &mut EbReorgHandoffStateV14,
    node: &EbReorgNodeV14,
    choices: impl IntoIterator<Item = (&'a ActorIdV11, &'a EbReorgActionV14)>,
) -> Result<(), CbPricingError> {
    let mut schedule_checked = false;
    for (actor, action) in choices {
        if !c.roles.values().any(|x| x == actor) {
            return Err(handoff_error("unknown handoff actor"));
        }
        if !schedule_checked
            && matches!(
                action,
                EbReorgActionV14::Perform { .. } | EbReorgActionV14::RegisterEquity { .. }
            )
        {
            let plan = confirmed_plan(c, s)
                .ok_or_else(|| handoff_action_error("unknown execution plan"))?;
            if !matches!(
                s.phase,
                EbReorgPhaseV14::Confirmed | EbReorgPhaseV14::Performing
            ) || !funded(s, plan)
                || plan.debtor_id != c.debtor_id
            {
                return Err(handoff_action_error("execution is not in a funded phase"));
            }
            validate_plan_schedule(
                plan,
                &c.reorg_terms.proposer,
                &c.execution_terms.base.cost_recipient,
                &s.installments,
                &s.equity_lots,
                ScheduleCoverage::Partial,
            )?;
            schedule_checked = true;
        }
        match action {
            EbReorgActionV14::Wait => {}
            EbReorgActionV14::RequestAcceptance { application_id } => {
                if !c.legal_events.contains_key(application_id) {
                    return Err(handoff_action_error("unknown acceptance application"));
                }
                s.requested_applications.insert(application_id.clone());
            }
            EbReorgActionV14::RequestCashRelease { instruction_id } => {
                if !s.cash_permissions.contains_key(instruction_id) {
                    return Err(handoff_action_error("unknown cash instruction"));
                }
                if !node.cash_open {
                    return Err(handoff_action_error("court cash session is closed"));
                }
                if s.processed.contains(&format!("cash:{instruction_id}")) {
                    return Err(handoff_action_error(
                        "court-cash instruction was already disbursed",
                    ));
                }
                disburse_internal(c, s, instruction_id, &node.at)?;
            }
            EbReorgActionV14::RequestDisposal { trade_id } => {
                let trade = c
                    .authorized_disposals
                    .get(trade_id)
                    .ok_or_else(|| handoff_action_error("unresolved disposal authority"))?;
                if !node.cash_open
                    || !node.securities_open
                    || trade.trade_id != *trade_id
                    || trade.property.is_empty()
                    || trade.at != node.at
                    || s.processed.contains(&format!("trade:{trade_id}"))
                    || (*actor != c.sponsor && *actor != c.administrator)
                {
                    return Err(handoff_action_error("unavailable authorized disposal"));
                }
                eb10_disjoint(&trade.property)?;
                if s.registry.orders.iter().any(|order| {
                    s.stayed_orders.contains(&order.order_id)
                        && trade
                            .property
                            .iter()
                            .any(|p| order.scope.iter().any(|scope| eb10_overlap(p, scope)))
                }) {
                    return Err(handoff_action_error("disposal property is stayed"));
                }
                if trade.property.iter().any(|p| {
                    !s.property.iter().any(|owned| {
                        eb10_inside(p, &owned.property)
                            && owned.registered_at <= node.at
                            && owned.transferable_from <= node.at
                            && !matches!(owned.domain, EbReorgDomainV14::Disputed(_))
                    })
                }) {
                    return Err(handoff_action_error("disposal property unavailable"));
                }
                let domains = s
                    .property
                    .iter()
                    .filter(|owned| {
                        trade
                            .property
                            .iter()
                            .any(|p| eb10_inside(p, &owned.property))
                    })
                    .map(|owned| &owned.domain)
                    .collect::<BTreeSet<_>>();
                if domains.len() != 1 {
                    return Err(v11_tail(
                        "mixed-domain disposal requires separately priced legs",
                    ));
                }
                let account = match domains.first().copied() {
                    Some(EbReorgDomainV14::DebtorEstate(id)) => {
                        EbReorgAccountV14::Estate(id.clone())
                    }
                    Some(EbReorgDomainV14::IndependentTrust(id)) => {
                        EbReorgAccountV14::Trust(id.clone())
                    }
                    _ => EbReorgAccountV14::Trust(c.eb_terms.trust_id.clone()),
                };
                handoff_account_move_ratio(
                    s,
                    &EbReorgAccountV14::Actor(trade.buyer.clone()),
                    &account,
                    &ExactRatio::integer(trade.total_fen),
                )?;
                s.property = s
                    .property
                    .iter()
                    .flat_map(|owned| {
                        let remaining =
                            eb10_subtract(std::slice::from_ref(&owned.property), &trade.property);
                        let mut pieces = Vec::new();
                        for p in remaining {
                            let mut x = owned.clone();
                            x.property = p;
                            pieces.push(x);
                        }
                        pieces
                    })
                    .collect();
                for p in &trade.property {
                    s.property.push(EbReorgPropertyV14 {
                        property: p.clone(),
                        domain: EbReorgDomainV14::Delivered(trade.buyer.clone()),
                        registered_holder: trade.buyer.clone(),
                        residual_beneficiary: trade.buyer.clone(),
                        registered_at: node.at.clone(),
                        transferable_from: node.at.clone(),
                        security_ids: BTreeSet::new(),
                        parent_fruit_event: None,
                    });
                }
                s.processed.insert(format!("trade:{trade_id}"));
            }
            EbReorgActionV14::ObjectClassification { dispute_id } => {
                if !s.fruits.iter().any(|fruit| fruit.fruit_id == *dispute_id)
                    && !s.pools.iter().any(|pool| pool.pool_id == *dispute_id)
                {
                    return Err(handoff_action_error("unknown classification dispute"));
                }
                s.disputes.insert(dispute_id.clone());
            }
            EbReorgActionV14::ContinueContract {
                contract_id,
                continue_performance,
            } => {
                if *actor != c.administrator
                    || !matches!(
                        s.phase,
                        EbReorgPhaseV14::Accepted
                            | EbReorgPhaseV14::PlanVoting
                            | EbReorgPhaseV14::Confirmed
                            | EbReorgPhaseV14::Performing
                    )
                {
                    return Err(handoff_action_error(
                        "EBL Art.18 election requires administrator after acceptance",
                    ));
                }
                let x = s
                    .contracts18
                    .iter_mut()
                    .find(|x| &x.contract_id == contract_id)
                    .ok_or_else(|| handoff_action_error("unknown EBL Art.18 contract"))?;
                if node.at > x.election_deadline()
                    || (*continue_performance
                        && x.continuation_security_id.as_ref().is_some_and(|id| {
                            !s.securities
                                .iter()
                                .any(|sec| &sec.security_id == id && !sec.property.is_empty())
                        }))
                {
                    return Err(handoff_action_error(
                        "Art.18 deadline or requested security unmet",
                    ));
                }
                if node.at < x.acceptance_at
                    || x.continued.is_some()
                    || (!*continue_performance && x.terminated_damage_claim_id.is_empty())
                {
                    return Err(handoff_action_error(
                        "EBL Art.18 election is late/unsecured",
                    ));
                }
                x.continued = Some(*continue_performance);
            }
            EbReorgActionV14::Vote {
                plan_id,
                round,
                class,
                attends,
                yes,
            } => {
                if *yes && !*attends {
                    return Err(handoff_action_error("yes vote without attendance"));
                }
                if s.selected_plan_id.as_ref() != Some(plan_id)
                    || s.phase != EbReorgPhaseV14::PlanVoting
                    || !s.voting_claims.contains_key(&(
                        plan_id.clone(),
                        *round,
                        class.clone(),
                        actor.clone(),
                    ))
                    || s.ballots.iter().any(|ballot| {
                        ballot.plan_id == *plan_id
                            && ballot.round == *round
                            && ballot.class == *class
                            && ballot.creditor == *actor
                    })
                {
                    return Err(handoff_action_error(
                        "ballot is not bound to one admitted class claim/plan round",
                    ));
                }
                s.ballots.push(ReorgBallotV11 {
                    plan_id: plan_id.clone(),
                    round: *round,
                    class: class.clone(),
                    creditor: actor.clone(),
                    attends: *attends,
                    yes: *yes,
                });
            }
            EbReorgActionV14::FundPlan { plan_id } | EbReorgActionV14::ProposePlan { plan_id } => {
                if s.confirmed_plan_id.is_some()
                    || !matches!(
                        s.phase,
                        EbReorgPhaseV14::Accepted
                            | EbReorgPhaseV14::PreAcceptance
                            | EbReorgPhaseV14::PlanVoting
                    )
                {
                    return Err(handoff_action_error("plan selection is closed"));
                }
                let plan = c
                    .reorg_terms
                    .plans
                    .iter()
                    .find(|p| &p.plan_id == plan_id)
                    .ok_or_else(|| handoff_error("unknown plan"))?;
                if matches!(action, EbReorgActionV14::FundPlan { .. }) {
                    let key = format!("fund:{}:{}", plan_id.len(), plan_id);
                    if s.selected_plan_id.as_ref() != Some(plan_id)
                        || actor != &plan.investor
                        || !node.cash_open
                        || !s.processed.insert(key)
                    {
                        return Err(handoff_action_error(
                            "unavailable/repeated investor funding",
                        ));
                    }
                    account_debit(
                        s,
                        &EbReorgAccountV14::Actor(actor.clone()),
                        plan.new_money_fen,
                    )?;
                    account_credit(
                        s,
                        &EbReorgAccountV14::Estate(c.debtor_id.clone()),
                        plan.new_money_fen,
                    )?;
                } else {
                    if s.selected_plan_id.is_some()
                        || s.voting_claims.keys().any(|(id, _, _, _)| id == plan_id)
                        || actor != &c.administrator && actor != &c.sponsor
                    {
                        return Err(handoff_action_error("proposal authority missing"));
                    }
                    s.selected_plan_id = Some(plan_id.clone());
                    s.phase = EbReorgPhaseV14::PlanVoting;
                    for claim in s.claims.iter().filter(|x| {
                        x.voting_eligible
                            && x.remaining_fen.numerator > 0
                            && x.class != ReorgClassV11::NonVotingSocialInsurance
                    }) {
                        let amount = s
                            .voting_claims
                            .entry((
                                plan_id.clone(),
                                1,
                                claim.class.clone(),
                                claim.creditor.clone(),
                            ))
                            .or_insert(ExactRatio::integer(0));
                        *amount = amount.plus(&claim.admitted_fen)?;
                    }
                }
            }
            EbReorgActionV14::PayGuarantee { recourse_id, fen } => {
                let i = s
                    .recourse
                    .iter()
                    .position(|x| &x.recourse_id == recourse_id)
                    .ok_or_else(|| handoff_action_error("unknown recourse"))?;
                let r = s.recourse[i].clone();
                let cap = r.maximum_fen.checked()?;
                if !node.cash_open
                    || r.guarantor != *actor
                    || *fen == 0
                    || ExactRatio::integer(*fen)
                        .plus(&r.guaranteed_paid_fen)?
                        .checked_cmp(&cap)?
                        .is_gt()
                {
                    return Err(handoff_action_error("guarantee payment exceeds cap"));
                }
                let claim_index = s
                    .claims
                    .iter()
                    .position(|claim| claim.claim_id == r.creditor_claim_id)
                    .ok_or_else(|| handoff_action_error("guarantee creditor claim missing"))?;
                if ExactRatio::integer(*fen)
                    .checked_cmp(&s.claims[claim_index].remaining_fen)?
                    .is_gt()
                {
                    return Err(handoff_action_error(
                        "guarantee exceeds creditor deficiency",
                    ));
                }
                if ExactRatio::integer(*fen)
                    .checked_cmp(&s.claims[claim_index].estate_participation_basis_fen)?
                    .is_gt()
                {
                    return Err(handoff_action_error(
                        "guarantee paid slice exceeds estate participation basis",
                    ));
                }
                account_debit(s, &EbReorgAccountV14::Actor(actor.clone()), *fen)
                    .map_err(|_| handoff_action_error("unfunded guarantee payment"))?;
                let creditor = s.claims[claim_index].creditor.clone();
                account_credit(s, &EbReorgAccountV14::Actor(creditor), *fen)?;
                s.claims[claim_index].cash_satisfied_fen = s.claims[claim_index]
                    .cash_satisfied_fen
                    .plus(&ExactRatio::integer(*fen))?;
                s.claims[claim_index].remaining_fen = s.claims[claim_index]
                    .remaining_fen
                    .minus(&ExactRatio::integer(*fen))?;
                s.claims[claim_index].estate_participation_basis_fen = s.claims[claim_index]
                    .estate_participation_basis_fen
                    .minus(&ExactRatio::integer(*fen))?;
                s.recourse[i].guaranteed_paid_fen = s.recourse[i]
                    .guaranteed_paid_fen
                    .plus(&ExactRatio::integer(*fen))?;
                s.recourse[i].future_claim_admitted = true;
                let subrogation_id = format!("subrogation:{recourse_id}");
                let payment = ExactRatio::integer(*fen);
                if let Some(sub) = s
                    .claims
                    .iter_mut()
                    .find(|claim| claim.claim_id == subrogation_id)
                {
                    sub.admitted_fen = sub.admitted_fen.plus(&payment)?;
                    sub.remaining_fen = sub.remaining_fen.plus(&payment)?;
                    sub.estate_participation_basis_fen =
                        sub.estate_participation_basis_fen.plus(&payment)?;
                } else {
                    s.claims.push(EbReorgClaimV14 {
                        claim_id: subrogation_id,
                        root_debt_id: r.root_debt_id.clone(),
                        creditor: actor.clone(),
                        debtor_id: c.debtor_id.clone(),
                        class: s.claims[claim_index].class.clone(),
                        admitted_fen: ExactRatio::integer(*fen),
                        cash_satisfied_fen: ExactRatio::integer(0),
                        noncash_satisfied_fen: ExactRatio::integer(0),
                        discharged_fen: ExactRatio::integer(0),
                        remaining_fen: ExactRatio::integer(*fen),
                        estate_participation_basis_fen: ExactRatio::integer(*fen),
                        estate_receipts_fen: ExactRatio::integer(0),
                        security_receipts_fen: ExactRatio::integer(0),
                        voting_eligible: false,
                        deficiency_to_ordinary: false,
                    });
                }
            }
            EbReorgActionV14::Perform { obligation_id } => {
                let installment = s
                    .installments
                    .iter()
                    .find(|installment| installment.obligation_id == *obligation_id)
                    .cloned()
                    .ok_or_else(|| handoff_action_error("unknown execution obligation"))?;
                if s.performed.contains(obligation_id)
                    || !node.cash_open
                    || (*actor != c.administrator
                        && c.execution_terms.base.performance_actors.get(obligation_id)
                            != Some(actor))
                    || node.at < installment.due_at
                    || node.at.date > installment.cure_through
                    || installment
                        .predecessors
                        .iter()
                        .any(|p| !s.performed.contains(p))
                {
                    return Err(handoff_action_error(
                        "execution obligation is not due/cured",
                    ));
                }
                let payer = match installment.payer {
                    PropertyDomainV11::DebtorEstate(ref id) => {
                        if installment.cash_fen > 0 {
                            check_estate_subrogation(s, &installment.claim_id)?;
                        }
                        EbReorgAccountV14::Estate(id.clone())
                    }
                    PropertyDomainV11::EbTrust(ref id) => EbReorgAccountV14::Trust(id.clone()),
                };
                account_debit(s, &payer, installment.cash_fen)
                    .map_err(|_| handoff_action_error("unfunded execution payer"))?;
                if let Some(beneficiary) = installment.beneficiary_actor.clone() {
                    account_credit(
                        s,
                        &EbReorgAccountV14::Actor(beneficiary),
                        installment.cash_fen,
                    )?;
                } else if !installment.claim_id.is_empty() {
                    let i = s
                        .claims
                        .iter()
                        .position(|claim| claim.claim_id == installment.claim_id)
                        .ok_or_else(|| {
                            handoff_action_error("execution beneficiary claim missing")
                        })?;
                    let beneficiary = s.claims[i].creditor.clone();
                    account_credit(
                        s,
                        &EbReorgAccountV14::Actor(beneficiary),
                        installment.cash_fen,
                    )?;
                    credit_claim(s, i, installment.cash_fen, false)?;
                }
                s.performed.insert(obligation_id.clone());
                s.phase = EbReorgPhaseV14::Performing;
            }
            EbReorgActionV14::RegisterEquity { lot_id } => {
                let i = s
                    .equity_lots
                    .iter()
                    .position(|x| x.lot_id == *lot_id)
                    .ok_or_else(|| handoff_action_error("unknown reorganization equity lot"))?;
                let lot = s.equity_lots[i].clone();
                if (lot.owner != *actor && *actor != c.administrator)
                    || !node.securities_open
                    || lot.registered
                    || node.at < lot.registration_at
                {
                    return Err(handoff_action_error(
                        "unfunded/premature equity registration",
                    ));
                }
                if let Some(id) = &lot.claim_id {
                    check_estate_subrogation(s, id)?;
                    let index = s
                        .claims
                        .iter()
                        .position(|x| &x.claim_id == id)
                        .ok_or_else(|| handoff_error("missing equity claim"))?;
                    credit_claim(s, index, lot.satisfaction_credit_fen, true)?;
                }
                s.equity_lots[i].registered = true;
            }
            EbReorgActionV14::RequestFailure { plan_id } => {
                if *actor != c.administrator
                    || s.selected_plan_id.as_ref() != Some(plan_id)
                    || c.execution_terms
                        .base
                        .base
                        .initial
                        .last_processed
                        .as_ref()
                        .is_some_and(|last| node.at < *last)
                    || !s.installments.iter().any(|installment| {
                        installment.due_at <= node.at
                            && !s.performed.contains(&installment.obligation_id)
                            && installment.cure_through < node.at.date
                    })
                {
                    return Err(handoff_action_error(
                        "failure requires a bound court default event after cure",
                    ));
                }
                s.requested_applications
                    .insert(format!("failure:{}:{}", plan_id.len(), plan_id));
            }
            EbReorgActionV14::CureCash { security_id, fen } => {
                if !node.cash_open || *fen == 0 {
                    return Err(handoff_action_error("cash cure session/amount invalid"));
                }
                let security = s
                    .securities
                    .iter()
                    .find(|security| security.security_id == *security_id)
                    .ok_or_else(|| handoff_action_error("unknown cure security"))?;
                let destination = security.trust_id.as_ref().map_or_else(
                    || EbReorgAccountV14::Actor(security.provider.clone()),
                    |id| EbReorgAccountV14::Trust(id.clone()),
                );
                account_debit(s, &EbReorgAccountV14::Actor(actor.clone()), *fen)
                    .map_err(|_| handoff_action_error("unfunded cash cure"))?;
                account_credit(s, &destination, *fen)?;
            }
            EbReorgActionV14::CureShares {
                security_id,
                property,
            } => {
                if !node.securities_open || property.is_empty() {
                    return Err(handoff_action_error(
                        "securities cure session/property invalid",
                    ));
                }
                let security = s
                    .securities
                    .iter_mut()
                    .find(|security| security.security_id == *security_id)
                    .ok_or_else(|| handoff_action_error("unknown shares cure security"))?;
                eb10_disjoint(property)?;
                if property.iter().any(|p| {
                    !s.property.iter().any(|owned| {
                        eb10_inside(p, &owned.property)
                            && owned.registered_at <= node.at
                            && owned.transferable_from <= node.at
                            && (owned.residual_beneficiary == *actor
                                || owned.registered_holder == *actor)
                            && !matches!(owned.domain, EbReorgDomainV14::Disputed(_))
                    })
                }) {
                    return Err(handoff_action_error("shares cure property unavailable"));
                }
                s.property = s
                    .property
                    .iter()
                    .flat_map(|owned| {
                        eb10_subtract(std::slice::from_ref(&owned.property), property)
                            .into_iter()
                            .map(|p| {
                                let mut x = owned.clone();
                                x.property = p;
                                x
                            })
                    })
                    .collect();
                if security
                    .property
                    .iter()
                    .any(|old| property.iter().any(|new| eb10_overlap(old, new)))
                {
                    return Err(handoff_action_error(
                        "security cure property overlaps existing collateral",
                    ));
                }
                security.property.extend(property.clone());
                if security.principal_claim_ids.is_empty() {
                    return Err(handoff_action_error(
                        "security cure lacks a pre-resolved principal-claim binding",
                    ));
                }
            }
            EbReorgActionV14::RedeemPledge {
                security_id,
                cash_fen,
            } => {
                if !node.cash_open || !node.securities_open || *cash_fen == 0 {
                    return Err(handoff_action_error(
                        "pledge redemption session/amount invalid",
                    ));
                }
                let security = s
                    .securities
                    .iter()
                    .find(|security| security.security_id == *security_id)
                    .ok_or_else(|| handoff_action_error("unknown pledge security"))?;
                if *actor != security.provider && *actor != c.administrator {
                    return Err(handoff_action_error(
                        "pledge redemption lacks security standing",
                    ));
                }
                if ExactRatio::integer(*cash_fen)
                    .checked_cmp(&security.redemption_value_fen)?
                    .is_lt()
                {
                    return Err(handoff_action_error(
                        "pledge redemption is below protected value",
                    ));
                }
                if security.property.is_empty()
                    || security.principal_claim_ids.len() != 1
                    || node.at < security.redemption_value_at
                    || node.at < security.perfected_at
                {
                    return Err(v11_tail(
                        "redemption requires live title and one resolved creditor allocation",
                    ));
                }
                let claim_id = security
                    .principal_claim_ids
                    .first()
                    .cloned()
                    .ok_or_else(|| handoff_error("missing secured claim"))?;
                let claim_index = s
                    .claims
                    .iter()
                    .position(|x| x.claim_id == claim_id)
                    .ok_or_else(|| handoff_error("missing secured claim"))?;
                let q = ExactRatio::integer(*cash_fen);
                if q.checked_cmp(&s.claims[claim_index].remaining_fen)?.is_gt() {
                    return Err(handoff_action_error("redemption exceeds remaining debt"));
                }
                if let Some(cap) = security.claim_caps_fen.get(&claim_id) {
                    let prior = v11_sum(
                        s.receipts
                            .iter()
                            .filter(|r| {
                                r.security_id.as_ref() == Some(security_id)
                                    && r.claim_id == claim_id
                            })
                            .map(|r| r.paid_fen),
                    )?;
                    if q.plus(&ExactRatio::integer(prior))?
                        .checked_cmp(cap)?
                        .is_gt()
                    {
                        return Err(handoff_action_error(
                            "redemption exceeds the claim's collateral cap",
                        ));
                    }
                }
                let destination = EbReorgAccountV14::Actor(s.claims[claim_index].creditor.clone());
                account_debit(s, &EbReorgAccountV14::Actor(actor.clone()), *cash_fen)?;
                account_credit(s, &destination, *cash_fen)?;
                let claim = &mut s.claims[claim_index];
                claim.remaining_fen = claim.remaining_fen.minus(&q)?;
                claim.cash_satisfied_fen = claim.cash_satisfied_fen.plus(&q)?;
                claim.security_receipts_fen = claim.security_receipts_fen.plus(&q)?;
                claim.estate_participation_basis_fen =
                    claim.estate_participation_basis_fen.minus(&q)?;
                claim.deficiency_to_ordinary = claim.remaining_fen.numerator > 0;
                return_pledged_title(s, security_id, &node.at)?;
            }
            EbReorgActionV14::ReplacePledge {
                security_id,
                replacement_security_id,
            } => {
                if !node.securities_open || security_id == replacement_security_id {
                    return Err(handoff_action_error("pledge cannot replace itself"));
                }
                let old = s
                    .securities
                    .iter()
                    .find(|security| security.security_id == *security_id)
                    .cloned()
                    .ok_or_else(|| handoff_action_error("unknown pledged security"))?;
                if !old
                    .accepted_substitute_ids
                    .contains(replacement_security_id)
                {
                    return Err(handoff_action_error("unapproved pledge substitution"));
                }
                let replacement = s
                    .securities
                    .iter()
                    .position(|security| security.security_id == *replacement_security_id)
                    .ok_or_else(|| handoff_action_error("unknown replacement security"))?;
                if s.securities[replacement].provider != *actor {
                    return Err(handoff_action_error(
                        "replacement security provider mismatch",
                    ));
                }
                if old.property.is_empty()
                    || s.securities[replacement].property.is_empty()
                    || s.securities[replacement].perfected_at > node.at
                    || s.securities[replacement]
                        .property
                        .iter()
                        .any(|p| s.property.iter().any(|old| eb10_overlap(p, &old.property)))
                {
                    return Err(handoff_action_error(
                        "replacement security is not open/unencumbered",
                    ));
                }
                s.securities[replacement].principal_claim_ids = old.principal_claim_ids.clone();
                s.securities[replacement].claim_caps_fen = old.claim_caps_fen.clone();
                return_pledged_title(s, security_id, &node.at)?;
            }
        }
    }
    Ok(())
}

pub fn export_confirmed_eb_reorg_execution_v14(
    c: &EbReorgHandoffConfigV14,
    state: &EbReorgHandoffStateV14,
) -> Result<ReorgExecutionExtendedStateV12, CbPricingError> {
    validate_handoff(c, state)?;
    let phase = match state.phase {
        EbReorgPhaseV14::Confirmed => ReorgExecutionPhaseV12::Confirmed,
        EbReorgPhaseV14::Performing => ReorgExecutionPhaseV12::Performing,
        EbReorgPhaseV14::Completed => ReorgExecutionPhaseV12::Completed,
        _ => return Err(handoff_error("export requires confirmed handoff plan")),
    };
    if state.confirmed_plan_id.is_none() {
        return Err(handoff_error("export requires confirmed handoff plan"));
    }
    if state.pending_elections.iter().any(|e| {
        matches!(
            e.status,
            EbTrustElectionStatusV13::Requested | EbTrustElectionStatusV13::Reserved
        )
    }) {
        return Err(v11_tail("pending frozen election cannot export"));
    }
    let mut cash = ReorgExecutionCashV12 {
        actors: BTreeMap::new(),
        operating: BTreeMap::new(),
        trusts: BTreeMap::new(),
        escrow: BTreeMap::new(),
    };
    for (a, x) in &state.cash {
        if x.residual_claim_fen.numerator != 0 {
            return Err(v11_tail(
                "V12 export cannot silently drop a signed sub-fen cash ledger",
            ));
        }
        match a {
            EbReorgAccountV14::Actor(id) => {
                cash.actors.insert(id.clone(), x.fen);
            }
            EbReorgAccountV14::Estate(id) => {
                cash.operating
                    .insert(PropertyDomainV11::DebtorEstate(id.clone()), x.fen);
            }
            EbReorgAccountV14::Trust(id) => {
                cash.trusts.insert(id.clone(), x.fen);
            }
            EbReorgAccountV14::Escrow(id) => {
                cash.escrow
                    .insert((id.clone(), c.administrator.clone()), x.fen);
            }
            EbReorgAccountV14::Court(_) if x.fen != 0 || x.residual_claim_fen.numerator != 0 => {
                return Err(v11_tail(
                    "undisbursed court pool cash cannot be silently dropped on export",
                ));
            }
            EbReorgAccountV14::Court(_) => {}
        }
    }
    if !c.execution_terms.base.assets.is_empty()
        || !state.property.is_empty()
        || state
            .cash
            .iter()
            .any(|(a, q)| matches!(a, EbReorgAccountV14::Escrow(_)) && q.fen > 0)
    {
        return Err(v11_tail(
            "legacy V12 export needs explicit physical-title/escrow mapping",
        ));
    }
    let whole = |r: &ExactRatio| -> Result<u128, CbPricingError> {
        let r = r.checked()?;
        if r.denominator != 1 {
            return Err(v11_tail("V12 export cannot represent a sub-fen claim"));
        }
        Ok(r.numerator)
    };
    let claims = state
        .claims
        .iter()
        .map(|x| -> Result<ReorgExecutionClaimV12, CbPricingError> {
            Ok(ReorgExecutionClaimV12 {
                claim_id: x.claim_id.clone(),
                creditor: x.creditor.clone(),
                debtor_id: x.debtor_id.clone(),
                class: x.class.clone(),
                admitted_fen: whole(&x.admitted_fen)?,
                cash_satisfied_fen: whole(&x.cash_satisfied_fen)?,
                noncash_satisfied_fen: whole(&x.noncash_satisfied_fen)?,
                discharged_fen: whole(&x.discharged_fen)?,
                restorable_fen: whole(&x.remaining_fen)?,
                promised_fen: 0,
                unpaid_promise_fen: 0,
                conditional_reduction_fen: 0,
                catch_up_basis_fen: whole(&x.estate_participation_basis_fen)?,
                catch_up_received_fen: whole(&x.estate_receipts_fen)?,
                deficiency_to_ordinary: x.deficiency_to_ordinary,
                voting_eligible: x.voting_eligible,
            })
        })
        .collect::<Result<Vec<_>, CbPricingError>>()?;
    let securities = state
        .securities
        .iter()
        .map(|security| {
            Ok(ReorgExecutionSecurityV12 {
                security_id: security.security_id.clone(),
                provider: security.provider.clone(),
                trustee: c.eb_terms.roles.trustee.clone(),
                beneficiary_claim_ids: security.principal_claim_ids.iter().cloned().collect(),
                obligation_ids: Vec::new(),
                property_ids: security.property.iter().map(|p| p.lot_id.clone()).collect(),
                required_cash_fen: whole(&security.redemption_value_fen)?,
                posted_cash_fen: 0,
                paid_cash_fen: 0,
                released_cash_fen: 0,
                perfection_at: security.perfected_at.clone(),
                perfected: security.survives_acceptance,
                judicially_blocked: false,
                survives_failure: security.survives_plan_failure,
                secures_original_claim: true,
                release_consented: false,
                permitted_substitute: security.accepted_substitute_ids.iter().next().cloned(),
            })
        })
        .collect::<Result<Vec<_>, CbPricingError>>()?;
    let plan =
        confirmed_plan(c, state).ok_or_else(|| handoff_error("confirmed source plan missing"))?;
    let target = c
        .execution_terms
        .base
        .base
        .plans
        .iter()
        .find(|p| p.plan_id == plan.plan_id)
        .ok_or_else(|| v11_tail("confirmed target plan missing"))?;
    let execution_terms = &c.execution_terms.base;
    validate_plan_delivery(execution_terms, target, &execution_terms.base.initial)?;
    if plan.debtor_id != c.debtor_id
        || target.debtor_id != plan.debtor_id
        || target.investor != plan.investor
        || target.new_money_fen != plan.new_money_fen
        || target.retained_equity_units != plan.retained_equity_units
        || target.investor_equity_units != plan.investor_equity_units
        || target.administrative_cost_fen != plan.administrative_cost_fen
        || target.distributions.len() != plan.distributions.len()
        || target.distributions.iter().any(|expected| {
            !plan.distributions.iter().any(|d| {
                d.claim_id == expected.claim_id
                    && d.debt_extinguished_fen == expected.debt_extinguished_fen
                    && d.cash_fen == expected.cash_fen
                    && d.new_equity_units == expected.new_equity_units
            })
        })
        || target
            .post_plan_equity_value_fen
            .checked_cmp(&plan.post_plan_equity_value_fen)?
            .is_ne()
    {
        return Err(v11_tail("source and target plan consideration differ"));
    }
    let mut investment_funded_fen = BTreeMap::new();
    if plan.new_money_fen > 0 && funded(state, plan) {
        investment_funded_fen.insert(plan.investor.clone(), plan.new_money_fen);
    }
    let mut execution = ReorgExecutionStateV12 {
        last_at: state.last_at.clone(),
        phase,
        confirmed_plan_id: plan.plan_id.clone(),
        active_version: plan.plan_id.clone(),
        cash,
        claims,
        assets: c.execution_terms.base.assets.clone(),
        installments: state.installments.clone(),
        performed: state.performed.clone(),
        equity_lots: state.equity_lots.clone(),
        securities,
        investment_funded_fen,
        modification_used: false,
        proposed_version: None,
        application_at: None,
        permission_at: None,
        votes: vec![],
        termination_requested: false,
        liquidation_complete: false,
        equity_value_fen: plan.post_plan_equity_value_fen.checked()?,
    };
    refresh_execution_promises(&mut execution)?;
    let out = ReorgExecutionExtendedStateV12 {
        execution,
        replacement_submissions: BTreeMap::new(),
        recourse_recovered_fen: state
            .recourse
            .iter()
            .map(|r| Ok((r.recourse_id.clone(), whole(&r.estate_recovered_fen)?)))
            .collect::<Result<BTreeMap<_, _>, CbPricingError>>()?,
    };
    super::reorg_execution::validate_extended(&c.execution_terms, &out)?;
    Ok(out)
}

struct HandoffGame<'a> {
    c: &'a EbReorgHandoffConfigV14,
    nodes: &'a [EbReorgNodeV14],
    initial: &'a EbReorgHandoffStateV14,
}
impl V11Game for HandoffGame<'_> {
    crate::governance::impl_v11_game_header!(EbReorgHandoffStateV14);
    fn enter(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        enter_handoff(self.c, s, &self.nodes[n], false)
    }
    fn action(
        &self,
        s: &Self::State,
        n: usize,
        k: usize,
        a: usize,
    ) -> Result<Self::State, CbPricingError> {
        let stage = &self.nodes[n].stages[k];
        let mut out = s.clone();
        apply_handoff_actions(
            self.c,
            &mut out,
            &self.nodes[n],
            [(&stage.actor, &stage.actions[a].1)],
        )?;
        Ok(out)
    }
    fn finish(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        let mut out = s.clone();
        finish_handoff(self.c, &mut out, &self.nodes[n])?;
        Ok(out)
    }
    fn terminal(&self, s: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        if s.pending_elections.iter().any(|e| {
            matches!(
                e.status,
                EbTrustElectionStatusV13::Requested | EbTrustElectionStatusV13::Reserved
            )
        }) {
            return Err(v11_tail("unsettled frozen EB election"));
        }
        if s.pools.iter().any(|pool| {
            (matches!(pool.origin_domain, EbReorgDomainV14::Disputed(_))
                || matches!(pool.residual_domain, EbReorgDomainV14::Disputed(_)))
                && (!pool.already_delivered_before_handoff
                    || !pool.source_property.is_empty()
                    || account_balance(s, &pool.cash_account) != 0)
        }) || s
            .installments
            .iter()
            .any(|installment| !s.performed.contains(&installment.obligation_id))
            || s.contracts18
                .iter()
                .any(|contract| contract.continued.is_none())
        {
            return Err(v11_tail(
                "handoff terminal has unresolved disputed pool or required obligation",
            ));
        }
        let equity_value = self.nodes[n].equity_value_fen.checked()?;
        let registered_equity = s.equity_lots.iter().filter(|lot| lot.registered).try_fold(
            BTreeMap::<ActorIdV11, ExactValueV11>::new(),
            |mut values, lot| -> Result<_, CbPricingError> {
                let beneficiary = if let Some(claim_id) = &lot.claim_id {
                    &s.claims
                        .iter()
                        .find(|claim| claim.claim_id == *claim_id)
                        .ok_or_else(|| v11_tail("registered equity lot references unknown claim"))?
                        .creditor
                } else {
                    &lot.owner
                };
                let lot_value =
                    ExactValueV11::from_fen(u128::from(lot.units))?.scale(&equity_value)?;
                let total = values
                    .remove(beneficiary)
                    .unwrap_or(ExactValueV11::from_fen(0)?);
                values.insert(beneficiary.clone(), total.checked_add(&lot_value)?);
                Ok(values)
            },
        )?;
        let mut out = V11Values::new();
        for actor in self.actors() {
            let cash = s
                .cash
                .get(&EbReorgAccountV14::Actor(actor.clone()))
                .map_or(ExactValueV11::from_fen(0), |x| {
                    ExactValueV11::from_fen(x.fen)?.checked_add(&x.residual_claim_fen)
                })?;
            let delivered = s
                .property
                .iter()
                .filter(|property| property.domain == EbReorgDomainV14::Delivered(actor.clone()))
                .try_fold(ExactValueV11::from_fen(0)?, |value, property| {
                    let units = eb10_quantity(&property.property)?;
                    value.checked_add(
                        &ExactValueV11::from_fen(u128::from(units))?.scale(&equity_value)?,
                    )
                })?;
            let registered_equity = registered_equity
                .get(&actor)
                .cloned()
                .unwrap_or(ExactValueV11::from_fen(0)?);
            out.insert(
                actor.clone(),
                cash.checked_add(&delivered)?
                    .checked_add(&registered_equity)?,
            );
        }
        Ok(out)
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        self.c
            .roles
            .values()
            .chain(self.initial.claims.iter().map(|c| &c.creditor))
            .chain(
                self.initial
                    .property
                    .iter()
                    .map(|p| &p.residual_beneficiary),
            )
            .chain(self.initial.equity_lots.iter().map(|l| &l.owner))
            .chain(self.initial.cash.keys().filter_map(|a| {
                if let EbReorgAccountV14::Actor(id) = a {
                    Some(id)
                } else {
                    None
                }
            }))
            .chain(
                self.initial
                    .fruits
                    .iter()
                    .flat_map(|f| [&f.payer, &f.beneficiary]),
            )
            .chain(self.initial.fruits.iter().filter_map(|f| {
                matches!(&f.kind,EbReorgFruitKindV14::Cash{tax_fen,..} if tax_fen.numerator>0)
                    .then_some(&self.c.eb_terms.roles.tax_recipient)
            }))
            .chain(self.initial.recourse.iter().map(|r| &r.guarantor))
            .chain(
                self.nodes
                    .iter()
                    .flat_map(|n| n.stages.iter().map(|s| &s.actor)),
            )
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        if self.nodes[n].at.date < self.c.eb_terms.rule_date {
            return Err(handoff_error("handoff node precedes resolved rule profile"));
        }
        for stage in &self.nodes[n].stages {
            if !self.c.roles.values().any(|actor| actor == &stage.actor) {
                return Err(handoff_error("unknown handoff stage actor"));
            }
        }
        Ok(())
    }
}
pub fn solve_eb_reorg_handoff_game_v14(
    c: &EbReorgHandoffConfigV14,
    initial: &EbReorgHandoffStateV14,
    nodes: &[EbReorgNodeV14],
) -> Result<ExactGameResultV11, CbPricingError> {
    validate_handoff(c, initial)?;
    if nodes.is_empty() {
        return Err(handoff_error("empty handoff game"));
    }
    v11_solve(
        &HandoffGame { c, nodes, initial },
        &c.limits,
        c.max_actions_per_stage,
    )
}
pub fn verify_eb_reorg_handoff_deviation_v14(
    c: &EbReorgHandoffConfigV14,
    initial: &EbReorgHandoffStateV14,
    nodes: &[EbReorgNodeV14],
    profile: &ExactProfileV11,
    limits: &ExactVerifyConfigV11,
) -> Result<ExactCertificateV11, CbPricingError> {
    validate_handoff(c, initial)?;
    if nodes.is_empty() {
        return Err(handoff_error("empty handoff game"));
    }
    v11_verify(
        &HandoffGame { c, nodes, initial },
        limits,
        c.max_actions_per_stage,
        profile,
    )
}
pub fn eb_reorg_max_deviation_fen_v14(
    cert: &ExactCertificateV11,
) -> Result<Option<ExactRatio>, CbPricingError> {
    if !matches!(cert.coverage, ExactCoverageV11::Complete) {
        return Ok(None);
    }
    if !matches!(cert.scope, CertificateScopeV11::RootAndEveryFeasibleSubgame)
        || cert.actors.is_empty()
    {
        return Err(handoff_error("not an all-subgame certificate"));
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

pub type EbReorgHandoffConfig = EbReorgHandoffConfigV14;
pub type EbReorgHandoffState = EbReorgHandoffStateV14;
pub type EbReorgNode = EbReorgNodeV14;
pub type EbReorgStage = EbReorgStageV14;
pub type EbReorgAction = EbReorgActionV14;
pub type EbReorgHandoffTransition = EbReorgHandoffTransitionV14;

pub use self::advance_eb_reorg_handoff_v14 as advance_eb_reorg_handoff;
pub use self::eb_reorg_max_deviation_fen_v14 as eb_reorg_max_deviation_fen;
pub use self::export_confirmed_eb_reorg_execution_v14 as export_confirmed_eb_reorg_execution;
pub use self::import_eb_trust_handoff_v14 as import_eb_trust_handoff;
pub use self::initialize_eb_reorg_handoff_v14 as initialize_eb_reorg_handoff;
pub use self::solve_eb_reorg_handoff_game_v14 as solve_eb_reorg_handoff_game;
pub use self::verify_eb_reorg_handoff_deviation_v14 as verify_eb_reorg_handoff_deviation;
