//! Listed-company pre-reorganization and exact capital-reserve conversion ledger.
//! Resolved 2019 Minutes paragraph 115; Joint Minutes 法〔2024〕309号;
//! Guideline 11; EBL / Civil Code / Guarantee Interpretation. Not automatic approval.
#![forbid(unsafe_code)]
use crate::governance::{
    CertificateScopeV11, ExactCoverageV11, HistoryStepV11, V11Game, V11Values, v11_numeric,
    v11_solve, v11_verify,
};
use crate::{
    ActorIdV11, CbPricingError, ChinaExchangeCalendar, Date, EbPropertyIntervalV10,
    EbReorgAccountV14, EbReorgHandoffConfigV14, EbReorgHandoffStateV14, ExactCertificateV11,
    ExactEdgeV11, ExactGameResultV11, ExactProfileV11, ExactRatio, ExactValueV11,
    ExactVerifyConfigV11, HistoryV11, InstitutionalInstant, ReorgClassV11,
    ReorgExecutionExtendedConfigV12, ReorgExecutionExtendedStateV12, Venue,
};
use ql_time::{Period, Weekday};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

macro_rules! lr_ids {
    ($($name:ident),+ $(,)?) => {$(
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
        pub struct $name(pub String);
    )+};
}
lr_ids!(
    ListedReorgDebtorIdV16,
    ListedReorgSecurityIdV16,
    ListedReorgPlanIdV16,
    ListedReorgRootIdV16,
    ListedReorgRightIdV16,
    ListedReorgAccountIdV16
);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListedReorgPhaseV16 {
    Negotiating,
    Accepted,
    Voting,
    Confirmed,
    Performing,
    FailedByCourt,
    Liquidating,
    Completed,
    PreReorgEnded,
}
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ListedReorgDomainV16 {
    Estate(ListedReorgDebtorIdV16),
    Trust(String),
    InvestorEscrow(String),
    Actor(ActorIdV11),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListedReorgClearanceKindV16 {
    CsrcOpinion,
    SpcHierarchicalReview,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListedReorgClearanceStatusV16 {
    Pending,
    Positive,
    Conditional,
    Adverse,
    Withdrawn,
    Superseded,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgClearanceV16 {
    pub id: String,
    pub kind: ListedReorgClearanceKindV16,
    pub case_id: String,
    pub debtor: ListedReorgDebtorIdV16,
    pub covered_plans: BTreeSet<ListedReorgPlanIdV16>,
    pub material_scope: String,
    pub status: ListedReorgClearanceStatusV16,
    pub effective_at: InstitutionalInstant,
    pub through: Option<InstitutionalInstant>,
    pub required_conditions: BTreeSet<String>,
    pub authority_source: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgDisclosureV16 {
    pub id: String,
    pub plan: ListedReorgPlanIdV16,
    pub available_at: InstitutionalInstant,
    pub notified_parties: BTreeSet<ActorIdV11>,
    pub complete_and_accurate: bool,
    pub material_information_id: String,
    pub source: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgDueCashV16 {
    pub due_at: InstitutionalInstant,
    pub fen: ExactRatio,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgTreatmentV16 {
    pub right: ListedReorgRightIdV16,
    pub root: ListedReorgRootIdV16,
    pub party: ActorIdV11,
    pub class: ReorgClassV11,
    pub voting_fen: ExactRatio,
    pub cash: Vec<ListedReorgDueCashV16>,
    pub shares: u64,
    pub security: Option<ListedReorgSecurityIdV16>,
    pub share_credit_fen: ExactRatio,
    pub appraised_recovery_fen: ExactRatio,
    pub register_at: Option<InstitutionalInstant>,
    pub transferable_from: Option<Date>,
    pub retained_fen: ExactRatio,
    pub conditional_reduction_fen: ExactRatio,
    pub guarantee_ids: BTreeSet<String>,
    pub collateral_ids: BTreeSet<String>,
    pub conditions: BTreeSet<String>,
    pub valuation_basis: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgConsentV16 {
    pub party: ActorIdV11,
    pub right: ListedReorgRightIdV16,
    pub agreed_plan: ListedReorgPlanIdV16,
    pub disclosure_id: String,
    pub at: InstitutionalInstant,
    pub affirmative: bool,
    pub authority_source: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgCarryDecisionV16 {
    pub party: ActorIdV11,
    pub right: ListedReorgRightIdV16,
    pub formal_plan: ListedReorgPlanIdV16,
    pub carried: bool,
    pub reasons: Vec<String>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListedReorgInvestorRoleV16 {
    Industrial,
    Financial,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListedReorgReferenceWindowV16 {
    Sessions20,
    Sessions60,
    Sessions120,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgTradingRowV16 {
    pub date: Date,
    pub turnover_fen: ExactRatio,
    pub shares: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgControlV16 {
    pub controls_after: bool,
    pub concert_with_controller: bool,
    pub control_unchanged: bool,
    pub no_controller_after: bool,
    pub largest_shareholder: bool,
    pub post_holding_fraction: ExactRatio,
    pub prohibited_control_vehicle: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgInvestorV16 {
    pub offer_id: String,
    pub actor: ActorIdV11,
    pub role: ListedReorgInvestorRoleV16,
    pub account: ListedReorgAccountIdV16,
    pub agreement_at: InstitutionalInstant,
    pub selected_window: ListedReorgReferenceWindowV16,
    pub reference_rows: Vec<ListedReorgTradingRowV16>,
    pub shares: u64,
    pub subscription_fen: ExactRatio,
    pub price_fen_per_share: ExactRatio,
    pub deposit_fen: ExactRatio,
    pub escrow_account: ListedReorgAccountIdV16,
    pub funding_due: InstitutionalInstant,
    pub control: ListedReorgControlV16,
    pub contractual_lock_months: u32,
    pub source: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgLockupV16 {
    pub owner: ActorIdV11,
    pub security: ListedReorgSecurityIdV16,
    pub original_shares: bool,
    pub is_reorg_investor: bool,
    pub approval_at: InstitutionalInstant,
    pub acquired_at: InstitutionalInstant,
    pub control: ListedReorgControlV16,
    pub commercial_role: ListedReorgInvestorRoleV16,
    pub contractual_months: u32,
    pub inclusive_last_day: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgLockupResultV16 {
    pub statutory_months: u32,
    pub required_months: u32,
    pub start: Date,
    pub civil_end: Date,
    pub first_transfer_date: Date,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgCapitalizationV16 {
    pub id: String,
    pub security: ListedReorgSecurityIdV16,
    pub pre_mint_shares: u64,
    pub audited_reserve_fen: ExactRatio,
    pub par_fen_per_share: ExactRatio,
    pub paid_in_capital_fen: ExactRatio,
    pub debt_shares: u64,
    pub investor_shares: u64,
    pub gratuitous_shares: u64,
    pub reserved_shares: u64,
    pub audit_report_id: String,
    pub at: InstitutionalInstant,
    pub suspense_account: ListedReorgAccountIdV16,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListedReorgTickRoundingV16 {
    Floor,
    Ceiling,
    NearestHalfUp,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgExRightsV16 {
    pub capitalization_id: String,
    pub previous_close_fen: ExactRatio,
    pub dividend_per_old_share_fen: ExactRatio,
    pub actual_debt_offset_fen: ExactRatio,
    pub actual_issuer_subscription_fen: ExactRatio,
    pub tick_fen: ExactRatio,
    pub rounding: ListedReorgTickRoundingV16,
    pub disclosed_no_adjustment: bool,
    pub no_adjustment_price_basis_fen: Option<ExactRatio>,
    pub disclosure_source: String,
    pub adviser_opinion_source: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgExRightsResultV16 {
    pub raw_fen_per_share: ExactRatio,
    pub published_fen_per_share: ExactRatio,
    pub rounding_delta_fen_per_share: ExactValueV11,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgCashBandV16 {
    pub cumulative_debt_through_fen: Option<ExactRatio>,
    pub cash_fraction: ExactRatio,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgCbSettlementV16 {
    pub creditor: ActorIdV11,
    pub root_ids: BTreeSet<ListedReorgRootIdV16>,
    pub admitted_fen: ExactRatio,
    pub cash_bands: Vec<ListedReorgCashBandV16>,
    pub debt_offset_fen_per_share: ExactRatio,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgCbQuoteV16 {
    pub cash_fen: ExactRatio,
    pub shares: u64,
    pub share_credit_fen: ExactRatio,
    pub residual_claim_fen: ExactRatio,
    pub unissued_beneficial_share_fraction: ExactRatio,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgRootV16 {
    pub id: ListedReorgRootIdV16,
    pub debtor: ListedReorgDebtorIdV16,
    pub creditor: ActorIdV11,
    pub principal_fen: ExactRatio,
    pub accepted_interest_fen: ExactRatio,
    pub class: ReorgClassV11,
    pub root_participation_fen: ExactRatio,
    pub debtor_performed_fen: ExactRatio,
    pub nonrecourse_satisfaction_fen: ExactRatio,
    pub effective_discharge_fen: ExactRatio,
    pub creditor_remaining_fen: ExactRatio,
    pub guarantor_slices_fen: BTreeMap<String, ExactRatio>,
    pub guarantee_receipts_fen: ExactRatio,
    pub estate_to_creditor_fen: ExactRatio,
    pub estate_to_guarantor_fen: ExactRatio,
    pub other_creditor_recovery_fen: ExactRatio,
    pub refunded_to_guarantors_fen: ExactRatio,
    pub same_estate_catchup_fen: ExactRatio,
    pub bond_series: Option<ListedReorgSecurityIdV16>,
    pub outstanding_bond_units: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgAcceptanceDebtV16 {
    pub root: ListedReorgRootIdV16,
    pub acceptance_at: InstitutionalInstant,
    pub principal_fen: ExactRatio,
    pub interest_fen: ExactRatio,
    pub source: String,
    pub original_maturity: Date,
    pub conversion_through: Option<InstitutionalInstant>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgGuaranteeV16 {
    pub id: String,
    pub root: ListedReorgRootIdV16,
    pub guarantor: ActorIdV11,
    pub account: ListedReorgAccountIdV16,
    pub lifetime_cap_fen: ExactRatio,
    pub actual_paid_fen: ExactRatio,
    pub recovered_fen: ExactRatio,
    pub recourse_survives_completion: bool,
    pub authority_source: String,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListedReorgTrustStatusV16 {
    EffectiveRegistered,
    EffectiveRegistrationNotRequired,
    RegistrationPending,
    ResolvedInvalid,
    ResolvedRevoked,
    SoleSettlorBeneficiaryTerminated,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgTrustV16 {
    pub id: String,
    pub settlor: ActorIdV11,
    pub trustee: ActorIdV11,
    pub beneficiaries: BTreeMap<ActorIdV11, ExactRatio>,
    pub status: ListedReorgTrustStatusV16,
    pub effective_at: InstitutionalInstant,
    pub account: ListedReorgAccountIdV16,
    pub source: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgPropertyV16 {
    pub security: ListedReorgSecurityIdV16,
    pub interval: EbPropertyIntervalV10,
    pub account: ListedReorgAccountIdV16,
    pub domain: ListedReorgDomainV16,
    pub registered_at: InstitutionalInstant,
    pub transferable_from: Date,
    pub lockup: Option<ListedReorgLockupV16>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgCollateralV16 {
    pub id: String,
    pub root: ListedReorgRootIdV16,
    pub property: Vec<(ListedReorgSecurityIdV16, EbPropertyIntervalV10)>,
    pub protected_fen: ExactRatio,
    pub redemption_fen: ExactRatio,
    pub release_recipient: ListedReorgAccountIdV16,
    pub perfected_at: InstitutionalInstant,
    pub survives_plan: bool,
    pub survives_failure: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgEnforcementV16 {
    pub id: String,
    pub trust_id: String,
    pub collateral_id: String,
    pub root: ListedReorgRootIdV16,
    pub maximum_fen: ExactRatio,
    pub property: Vec<(ListedReorgSecurityIdV16, EbPropertyIntervalV10)>,
    pub from: InstitutionalInstant,
    pub through: InstitutionalInstant,
    pub authority_source: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgVotingRowV16 {
    pub debtor: ListedReorgDebtorIdV16,
    pub plan: ListedReorgPlanIdV16,
    pub round: u8,
    pub class: ReorgClassV11,
    pub creditor: ActorIdV11,
    pub amount_or_equity_votes: ExactRatio,
    pub rights: BTreeSet<ListedReorgRightIdV16>,
    pub eligible: bool,
    pub equity_recused: bool,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgBallotV16 {
    pub debtor: ListedReorgDebtorIdV16,
    pub plan: ListedReorgPlanIdV16,
    pub round: u8,
    pub class: ReorgClassV11,
    pub voter: ActorIdV11,
    pub attends: bool,
    pub yes: bool,
    pub carried_consent: Option<ListedReorgRightIdV16>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgProtectionV16 {
    pub right: ListedReorgRightIdV16,
    pub liquidation_floor_fen: ExactRatio,
    pub protected_value_fen: ExactRatio,
    pub promised_economic_value_fen: ExactRatio,
    pub delay_compensation_required_fen: ExactRatio,
    pub delay_compensation_fen: ExactRatio,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgPlanV16 {
    pub id: ListedReorgPlanIdV16,
    pub disclosure_id: String,
    pub treatments: Vec<ListedReorgTreatmentV16>,
    pub investors: Vec<String>,
    pub cb_settlements: Vec<ListedReorgCbSettlementV16>,
    pub capitalization: ListedReorgCapitalizationV16,
    pub ex_rights: ListedReorgExRightsV16,
    pub voting_register: Vec<ListedReorgVotingRowV16>,
    pub protections: Vec<ListedReorgProtectionV16>,
    /// Legacy document label does not substitute for group-bound evidence.
    pub second_vote_or_refusal_source: Option<String>,
    pub failed_group_retry_sources: BTreeMap<(ListedReorgDebtorIdV16, ReorgClassV11), String>,
    pub minimum_supporting_groups: usize,
    pub feasible_operations_source: String,
    pub fair_equity_adjustment_source: String,
    pub required_completion_conditions: BTreeSet<String>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgObligationV16 {
    pub id: String,
    pub plan: ListedReorgPlanIdV16,
    pub root: Option<ListedReorgRootIdV16>,
    pub payer: ListedReorgAccountIdV16,
    pub beneficiary: ListedReorgAccountIdV16,
    pub cash_fen: ExactRatio,
    pub property: Vec<ListedReorgPropertyV16>,
    pub satisfaction_credit_fen: ExactRatio,
    pub retired_bond_units: u64,
    pub due_at: InstitutionalInstant,
    pub cure_through: Date,
    pub predecessors: BTreeSet<String>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgAccountV16 {
    pub id: ListedReorgAccountIdV16,
    pub owner: ActorIdV11,
    pub domain: ListedReorgDomainV16,
    pub opening_whole_fen: u128,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgOpeningV16 {
    pub at: InstitutionalInstant,
    pub accounts: Vec<ListedReorgAccountV16>,
    pub roots: Vec<ListedReorgRootV16>,
    pub property: Vec<ListedReorgPropertyV16>,
    pub guarantees: Vec<ListedReorgGuaranteeV16>,
    pub consents: Vec<ListedReorgConsentV16>,
    pub bond_issued_units: BTreeMap<ListedReorgSecurityIdV16, u64>,
    pub bond_retired_units: BTreeMap<ListedReorgSecurityIdV16, u64>,
    pub outstanding_fractional_claims:
        BTreeMap<(ListedReorgAccountIdV16, ListedReorgAccountIdV16, String), ExactValueV11>,
}
#[derive(Clone, Debug, PartialEq)]
pub struct W16K3bConfigV16 {
    pub case_id: String,
    pub debtor: ListedReorgDebtorIdV16,
    pub venue: Venue,
    pub calendar: ChinaExchangeCalendar,
    pub court: ActorIdV11,
    pub administrator: ActorIdV11,
    pub debtor_account: ListedReorgAccountIdV16,
    pub prereorg_instrument: String,
    pub linkage_instrument: String,
    pub disclosures: Vec<ListedReorgDisclosureV16>,
    pub clearances: Vec<ListedReorgClearanceV16>,
    pub plans: Vec<ListedReorgPlanV16>,
    pub investors: Vec<ListedReorgInvestorV16>,
    pub acceptance_debts: Vec<ListedReorgAcceptanceDebtV16>,
    pub cb_clocks: Vec<ListedReorgCbClockV16>,
    pub obligations: Vec<ListedReorgObligationV16>,
    pub trusts: Vec<ListedReorgTrustV16>,
    pub collateral: Vec<ListedReorgCollateralV16>,
    pub enforcement: Vec<ListedReorgEnforcementV16>,
    pub opening: ListedReorgOpeningV16,
    pub utility_owner_weights: BTreeMap<ActorIdV11, BTreeMap<ActorIdV11, ExactRatio>>,
    pub limits: ExactVerifyConfigV11,
    pub max_actions_per_stage: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ListedReorgPublicEventV16 {
    Clearance {
        record_id: String,
    },
    PublishDisclosure {
        disclosure_id: String,
    },
    SatisfyCondition {
        condition: String,
        source: String,
    },
    Acceptance {
        at: InstitutionalInstant,
        plan: ListedReorgPlanIdV16,
        csrc_opinion: String,
        spc_review: String,
        authority: String,
    },
    Approval {
        at: InstitutionalInstant,
        plan: ListedReorgPlanIdV16,
        cramdown: bool,
        authority: String,
    },
    TerminateAndDeclareBankruptcy {
        at: InstitutionalInstant,
        plan: ListedReorgPlanIdV16,
        authority: String,
    },
    EndPreReorganization {
        at: InstitutionalInstant,
        authority: String,
    },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ListedReorgActionV16 {
    Wait,
    SubmitOffer {
        offer_id: String,
    },
    SelectPlan {
        plan: ListedReorgPlanIdV16,
    },
    Deposit {
        offer_id: String,
    },
    Fund {
        offer_id: String,
    },
    PreConsent {
        plan: ListedReorgPlanIdV16,
        right: ListedReorgRightIdV16,
        yes: bool,
    },
    Vote {
        debtor: ListedReorgDebtorIdV16,
        plan: ListedReorgPlanIdV16,
        round: u8,
        class: ReorgClassV11,
        attends: bool,
        yes: bool,
    },
    Capitalize {
        capitalization_id: String,
    },
    Perform {
        obligation_id: String,
    },
    PayGuarantee {
        guarantee_id: String,
        fen: ExactRatio,
    },
    RedeemCollateral {
        collateral_id: String,
        payer: ListedReorgAccountIdV16,
    },
    Enforce {
        enforcement_id: String,
        fen: ExactRatio,
    },
    RequestFailure {
        plan: ListedReorgPlanIdV16,
    },
    Liquidate {
        pool_id: String,
    },
    Complete,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgStageV16 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, ListedReorgActionV16)>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgChoiceV16 {
    pub stage: usize,
    pub action_id: String,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgPoolV16 {
    pub id: String,
    pub source: ListedReorgAccountIdV16,
    pub domain: ListedReorgDomainV16,
    pub available_fen: u128,
    pub ordered_root_ranks: Vec<Vec<ListedReorgRootIdV16>>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgNodeV16 {
    pub index: usize,
    pub at: InstitutionalInstant,
    pub cash_open: bool,
    pub securities_open: bool,
    pub events: Vec<ListedReorgPublicEventV16>,
    pub stages: Vec<ListedReorgStageV16>,
    pub successors: Vec<ExactEdgeV11>,
    pub pools: Vec<ListedReorgPoolV16>,
    pub security_prices_fen: BTreeMap<ListedReorgSecurityIdV16, ExactRatio>,
    pub total_equity_fen: BTreeMap<ListedReorgDebtorIdV16, ExactRatio>,
    pub exact_continuation_fen: Option<BTreeMap<HistoryV11, BTreeMap<ActorIdV11, ExactValueV11>>>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgSnapshotV16 {
    pub at: InstitutionalInstant,
    pub phase: ListedReorgPhaseV16,
    pub selected_plan: Option<ListedReorgPlanIdV16>,
    pub accepted_at: Option<InstitutionalInstant>,
    pub cash_fen: BTreeMap<ListedReorgAccountIdV16, u128>,
    pub fractional_claims:
        BTreeMap<(ListedReorgAccountIdV16, ListedReorgAccountIdV16, String), ExactValueV11>,
    pub roots: BTreeMap<ListedReorgRootIdV16, ListedReorgRootV16>,
    pub guarantees: BTreeMap<String, ListedReorgGuaranteeV16>,
    pub property: Vec<ListedReorgPropertyV16>,
    pub consents: Vec<ListedReorgConsentV16>,
    pub ballots: Vec<ListedReorgBallotV16>,
    pub carried: Vec<ListedReorgCarryDecisionV16>,
    pub active_clearances: BTreeSet<String>,
    pub published_disclosures: BTreeSet<String>,
    pub performed: BTreeSet<String>,
    pub funded_fen: BTreeMap<String, ExactRatio>,
    pub satisfied_conditions: BTreeSet<String>,
    pub reserve_fen: ExactRatio,
    pub paid_in_capital_fen: ExactRatio,
    pub minted_shares: BTreeMap<ListedReorgSecurityIdV16, u64>,
    pub retired_bond_units: BTreeMap<ListedReorgSecurityIdV16, u64>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W16K3bStateV16 {
    snapshot: ListedReorgSnapshotV16,
    processed: BTreeSet<String>,
    history: HistoryV11,
    selected_terms: Option<ListedReorgPlanV16>,
    enforced_fen: BTreeMap<String, ExactRatio>,
}
impl W16K3bStateV16 {
    pub fn snapshot(&self) -> &ListedReorgSnapshotV16 {
        &self.snapshot
    }
    pub fn history(&self) -> &HistoryV11 {
        &self.history
    }
    pub fn has_processed_event(&self, id: &str) -> bool {
        self.processed.contains(id)
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W16K3bTransitionV16 {
    pub state: W16K3bStateV16,
    pub currency_residual: ExactValueV11,
    pub share_residual: BTreeMap<ListedReorgSecurityIdV16, i128>,
    pub bond_residual: BTreeMap<ListedReorgSecurityIdV16, i128>,
    pub root_debt_residual_fen: BTreeMap<ListedReorgRootIdV16, ExactValueV11>,
    pub capital_residual_fen: ExactValueV11,
    pub fractional_claim_residual_fen: ExactValueV11,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct W16K3bDeviationReportV16 {
    pub certificate: ExactCertificateV11,
    pub max_unilateral_deviation_fen: Option<ExactRatio>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgLegacyBindingsV16 {
    pub original_face_receipt_epoch: bool,
    pub claims: BTreeMap<String, ListedReorgRootIdV16>,
    pub accounts: BTreeMap<EbReorgAccountV14, ListedReorgAccountIdV16>,
    pub securities: BTreeMap<String, ListedReorgSecurityIdV16>,
    pub recourse_to_security: BTreeMap<String, String>,
    pub interval_to_asset: BTreeMap<(ListedReorgSecurityIdV16, String, i64, i64), String>,
    pub escrow_investors: BTreeMap<String, ActorIdV11>,
}
/// Joint 2024 Minutes paragraph 19. Surviving exercise requires a separate finite conversion adapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedReorgCbClockV16 {
    pub series: ListedReorgSecurityIdV16,
    pub cb_trading_cutoff: InstitutionalInstant,
    pub conversion_cutoff: InstitutionalInstant,
    pub claim_filing_cutoff: InstitutionalInstant,
    pub special_prospectus_source: Option<String>,
    pub rights_resolved_at: InstitutionalInstant,
    pub resolution_source: String,
}

fn invalid(message: &str) -> CbPricingError {
    CbPricingError::InvalidInput(message.into())
}
fn unsupported(message: &str) -> CbPricingError {
    CbPricingError::UnsupportedClause(message.into())
}
fn unavailable(message: &str) -> CbPricingError {
    CbPricingError::InvalidInput(format!("infeasible institutional action: {message}"))
}
fn zero() -> ExactRatio {
    ExactRatio::integer(0)
}
fn value(q: &ExactRatio) -> Result<ExactValueV11, CbPricingError> {
    let q = q.checked()?;
    ExactValueV11::new(
        i128::try_from(q.numerator).map_err(|_| v11_numeric())?,
        q.denominator,
    )
}
fn whole(q: &ExactRatio) -> Result<u128, CbPricingError> {
    let q = q.checked()?;
    if q.denominator != 1 {
        return Err(unsupported(
            "unsettled sub-fen obligation is not spendable cash",
        ));
    }
    Ok(q.numerator)
}
fn div(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    let b = b.checked()?;
    if b.numerator == 0 {
        return Err(invalid("zero divisor"));
    }
    a.times(&ExactRatio::new(b.denominator, b.numerator)?)
}
fn sum<'a>(xs: impl IntoIterator<Item = &'a ExactRatio>) -> Result<ExactRatio, CbPricingError> {
    xs.into_iter().try_fold(zero(), |a, b| a.plus(b))
}
fn same(a: &ExactRatio, b: &ExactRatio) -> Result<bool, CbPricingError> {
    Ok(a.checked_cmp(b)? == Ordering::Equal)
}
fn nonempty(s: &str) -> Result<(), CbPricingError> {
    if s.trim().is_empty() {
        Err(invalid("missing resolved identity/source"))
    } else {
        Ok(())
    }
}
fn tag(kind: &str, id: &str) -> String {
    format!("{kind}:{}:{id}", id.len())
}
fn minted(c: &ListedReorgCapitalizationV16) -> Result<u64, CbPricingError> {
    [
        c.debt_shares,
        c.investor_shares,
        c.gratuitous_shares,
        c.reserved_shares,
    ]
    .into_iter()
    .try_fold(0u64, |a, b| a.checked_add(b).ok_or_else(v11_numeric))
}

/// Additional whole shares; neither reserve capitalization nor a stock mark creates cash.
pub fn listed_reorg_mint_cap_v16(c: &ListedReorgCapitalizationV16) -> Result<u64, CbPricingError> {
    nonempty(&c.id)?;
    nonempty(&c.audit_report_id)?;
    if c.pre_mint_shares == 0 {
        return Err(invalid("capitalization lacks original shares"));
    }
    let ratio_cap = u128::from(c.pre_mint_shares) * 3 / 2;
    let backed = div(&c.audited_reserve_fen, &c.par_fen_per_share)?.floor()?;
    let cap = u64::try_from(ratio_cap.min(backed)).map_err(|_| v11_numeric())?;
    if minted(c)? > cap {
        return Err(invalid(
            "capital reserve issuance exceeds ratio or par backing",
        ));
    }
    c.pre_mint_shares
        .checked_add(minted(c)?)
        .ok_or_else(v11_numeric)?;
    c.paid_in_capital_fen.plus(
        &c.par_fen_per_share
            .times(&ExactRatio::integer(u128::from(minted(c)?)))?,
    )?;
    Ok(cap)
}

/// Resolved disclosed Art.39 adjusted formula, not a universal exchange formula.
pub fn listed_reorg_ex_rights_v16(
    c: &ListedReorgCapitalizationV16,
    t: &ListedReorgExRightsV16,
) -> Result<ListedReorgExRightsResultV16, CbPricingError> {
    listed_reorg_mint_cap_v16(c)?;
    nonempty(&t.disclosure_source)?;
    nonempty(&t.adviser_opinion_source)?;
    if t.capitalization_id != c.id {
        return Err(invalid("ex-rights capitalization mismatch"));
    }
    let raw = div(
        &t.previous_close_fen
            .minus(&t.dividend_per_old_share_fen)?
            .times(&ExactRatio::integer(u128::from(c.pre_mint_shares)))?
            .plus(&t.actual_debt_offset_fen)?
            .plus(&t.actual_issuer_subscription_fen)?,
        &ExactRatio::integer(u128::from(c.pre_mint_shares) + u128::from(minted(c)?)),
    )?;
    let basis = if t.disclosed_no_adjustment {
        let basis = t
            .no_adjustment_price_basis_fen
            .as_ref()
            .ok_or_else(|| invalid("no-adjustment factual basis missing"))?;
        if basis.checked_cmp(&t.previous_close_fen)?.is_lt()
            || raw.checked_cmp(&t.previous_close_fen)?.is_lt()
        {
            return Err(invalid("no-adjustment price condition not met"));
        }
        t.previous_close_fen.clone()
    } else {
        raw.clone()
    };
    let ticks = div(&basis, &t.tick_fen)?;
    let mut count = ticks.floor()?;
    let rem = ExactRatio::new(ticks.numerator % ticks.denominator, ticks.denominator)?;
    let up = match t.rounding {
        ListedReorgTickRoundingV16::Floor => false,
        ListedReorgTickRoundingV16::Ceiling => rem.numerator > 0,
        ListedReorgTickRoundingV16::NearestHalfUp => {
            rem.checked_cmp(&ExactRatio::new(1, 2)?)?.is_ge()
        }
    };
    if up {
        count = count.checked_add(1).ok_or_else(v11_numeric)?;
    }
    let published = t.tick_fen.times(&ExactRatio::integer(count))?;
    Ok(ListedReorgExRightsResultV16 {
        rounding_delta_fen_per_share: value(&published)?.checked_sub(&value(&raw)?)?,
        raw_fen_per_share: raw,
        published_fen_per_share: published,
    })
}

pub fn quote_listed_reorg_cb_settlement_v16(
    t: &ListedReorgCbSettlementV16,
) -> Result<ListedReorgCbQuoteV16, CbPricingError> {
    nonempty(&t.creditor.0)?;
    if t.root_ids.is_empty() || t.cash_bands.is_empty() {
        return Err(invalid("missing settlement roots/bands"));
    }
    t.admitted_fen.checked()?;
    let mut previous = zero();
    let mut cash = zero();
    let mut unbounded = false;
    for band in &t.cash_bands {
        if unbounded
            || band
                .cash_fraction
                .checked_cmp(&ExactRatio::integer(1))?
                .is_gt()
        {
            return Err(invalid("invalid cash tier coverage/rate"));
        }
        let end = match &band.cumulative_debt_through_fen {
            Some(end) => {
                if end.checked_cmp(&previous)?.is_le() {
                    return Err(invalid("cash bands not increasing"));
                }
                end.clone()
            }
            None => {
                unbounded = true;
                t.admitted_fen.clone()
            }
        };
        let clipped = if end.checked_cmp(&t.admitted_fen)?.is_lt() {
            end.clone()
        } else {
            t.admitted_fen.clone()
        };
        if clipped.checked_cmp(&previous)?.is_gt() {
            cash = cash.plus(&clipped.minus(&previous)?.times(&band.cash_fraction)?)?;
        }
        previous = end;
    }
    if !unbounded && previous.checked_cmp(&t.admitted_fen)?.is_lt() {
        return Err(invalid("cash tiers leave uncovered debt"));
    }
    let remainder = t.admitted_fen.minus(&cash)?;
    let units = div(&remainder, &t.debt_offset_fen_per_share)?;
    let shares = u64::try_from(units.floor()?).map_err(|_| v11_numeric())?;
    let credit = t
        .debt_offset_fen_per_share
        .times(&ExactRatio::integer(u128::from(shares)))?;
    let tail = remainder.minus(&credit)?;
    Ok(ListedReorgCbQuoteV16 {
        cash_fen: cash,
        shares,
        share_credit_fen: credit,
        unissued_beneficial_share_fraction: div(&tail, &t.debt_offset_fen_per_share)?,
        residual_claim_fen: tail,
    })
}
fn session(calendar: &ChinaExchangeCalendar, date: Date) -> Result<bool, CbPricingError> {
    Ok(
        !matches!(date.weekday(), Weekday::Saturday | Weekday::Sunday)
            && calendar.is_business_day(date)?,
    )
}
fn controller(c: &ListedReorgControlV16) -> Result<bool, CbPricingError> {
    if c.prohibited_control_vehicle
        || c.controls_after && c.no_controller_after
        || c.post_holding_fraction
            .checked_cmp(&ExactRatio::integer(1))?
            .is_gt()
    {
        return Err(invalid("invalid investor control structure"));
    }
    Ok(c.controls_after
        || c.concert_with_controller
        || (c.no_controller_after
            && c.largest_shareholder
            && c.post_holding_fraction
                .checked_cmp(&ExactRatio::new(1, 20)?)?
                .is_ge()))
}
pub fn listed_reorg_lockup_v16(
    t: &ListedReorgLockupV16,
    calendar: &ChinaExchangeCalendar,
) -> Result<ListedReorgLockupResultV16, CbPricingError> {
    let controls = controller(&t.control)?;
    let statutory = if controls {
        36
    } else if t.is_reorg_investor {
        12
    } else {
        0
    };
    let contractual =
        if t.is_reorg_investor && t.commercial_role == ListedReorgInvestorRoleV16::Industrial {
            36
        } else {
            0
        };
    let months = statutory.max(contractual).max(t.contractual_months);
    let start = if t.original_shares && controls && t.control.control_unchanged {
        t.approval_at.date
    } else {
        t.acquired_at.date
    };
    let end = start.add_period(
        Period::Months(i32::try_from(months).map_err(|_| v11_numeric())?),
        false,
    );
    let mut first = if t.inclusive_last_day && months > 0 {
        end.add_days(1)
    } else {
        end
    };
    while !session(calendar, first)? {
        first = first.add_days(1);
    }
    Ok(ListedReorgLockupResultV16 {
        statutory_months: statutory,
        required_months: months,
        start,
        civil_end: end,
        first_transfer_date: first,
    })
}

pub fn listed_reorg_subscription_reference_v16(
    t: &ListedReorgInvestorV16,
    calendar: &ChinaExchangeCalendar,
) -> Result<ExactRatio, CbPricingError> {
    nonempty(&t.source)?;
    controller(&t.control)?;
    let count = match t.selected_window {
        ListedReorgReferenceWindowV16::Sessions20 => 20,
        ListedReorgReferenceWindowV16::Sessions60 => 60,
        ListedReorgReferenceWindowV16::Sessions120 => 120,
    };
    if t.reference_rows.len() != count || t.shares == 0 {
        return Err(invalid("incomplete selected trading window"));
    }
    let mut expected = t.agreement_at.date.add_days(-1);
    let mut turnover = zero();
    let mut volume = 0u128;
    for row in t.reference_rows.iter().rev() {
        while !session(calendar, expected)? {
            expected = expected.add_days(-1);
        }
        if row.date != expected || (row.shares == 0 && row.turnover_fen.numerator != 0) {
            return Err(invalid(
                "reference observations must cover every prior selected session",
            ));
        }
        turnover = turnover.plus(&row.turnover_fen)?;
        volume = volume
            .checked_add(u128::from(row.shares))
            .ok_or_else(v11_numeric)?;
        expected = expected.add_days(-1);
    }
    let reference = div(&turnover, &ExactRatio::integer(volume))?;
    if reference.numerator == 0
        || t.price_fen_per_share
            .times(&ExactRatio::integer(2))?
            .checked_cmp(&reference)?
            .is_lt()
        || !same(
            &t.subscription_fen,
            &t.price_fen_per_share
                .times(&ExactRatio::integer(u128::from(t.shares)))?,
        )?
        || t.deposit_fen.checked_cmp(&t.subscription_fen)?.is_gt()
        || t.funding_due < t.agreement_at
    {
        return Err(invalid(
            "subscription violates price floor or attributable funding identity",
        ));
    }
    Ok(reference)
}
fn plan<'a>(
    c: &'a W16K3bConfigV16,
    id: &ListedReorgPlanIdV16,
) -> Result<&'a ListedReorgPlanV16, CbPricingError> {
    c.plans
        .iter()
        .find(|p| &p.id == id)
        .ok_or_else(|| invalid("unknown plan"))
}
fn account<'a>(
    c: &'a W16K3bConfigV16,
    id: &ListedReorgAccountIdV16,
) -> Result<&'a ListedReorgAccountV16, CbPricingError> {
    c.opening
        .accounts
        .iter()
        .find(|a| &a.id == id)
        .ok_or_else(|| invalid("unknown account"))
}
fn treatment_same(
    a: &ListedReorgTreatmentV16,
    b: &ListedReorgTreatmentV16,
) -> Result<bool, CbPricingError> {
    if a.right != b.right
        || a.root != b.root
        || a.party != b.party
        || a.class != b.class
        || a.shares != b.shares
        || a.security != b.security
        || a.register_at != b.register_at
        || a.transferable_from != b.transferable_from
        || a.guarantee_ids != b.guarantee_ids
        || a.collateral_ids != b.collateral_ids
        || a.conditions != b.conditions
        || a.valuation_basis != b.valuation_basis
    {
        return Ok(false);
    }
    for (x, y) in [
        (&a.voting_fen, &b.voting_fen),
        (&a.share_credit_fen, &b.share_credit_fen),
        (&a.appraised_recovery_fen, &b.appraised_recovery_fen),
        (&a.retained_fen, &b.retained_fen),
        (&a.conditional_reduction_fen, &b.conditional_reduction_fen),
    ] {
        if !same(x, y)? {
            return Ok(false);
        }
    }
    let cash = |t: &ListedReorgTreatmentV16| -> Result<BTreeMap<InstitutionalInstant, ExactRatio>, CbPricingError> {
        let mut map = BTreeMap::new();
        for x in &t.cash { let old = map.entry(x.due_at.clone()).or_insert(zero()); *old = old.plus(&x.fen)?; }
        Ok(map)
    };
    Ok(cash(a)? == cash(b)?)
}
pub fn carry_listed_prereorg_consent_v16(
    c: &W16K3bConfigV16,
    consent: &ListedReorgConsentV16,
    formal: &ListedReorgPlanIdV16,
) -> Result<ListedReorgCarryDecisionV16, CbPricingError> {
    let old = plan(c, &consent.agreed_plan)?;
    let new = plan(c, formal)?;
    let a = old
        .treatments
        .iter()
        .find(|t| t.right == consent.right && t.party == consent.party);
    let b = new
        .treatments
        .iter()
        .find(|t| t.right == consent.right && t.party == consent.party);
    let d = c.disclosures.iter().find(|d| d.id == consent.disclosure_id);
    let n = c.disclosures.iter().find(|d| d.id == new.disclosure_id);
    let mut reasons = Vec::new();
    if !consent.affirmative || consent.authority_source.trim().is_empty() {
        reasons.push("no genuine authorized affirmative consent".into());
    }
    if c.linkage_instrument.trim().is_empty() {
        reasons.push("no resolved linkage basis".into());
    }
    if let (Some(d), Some(n)) = (d, n) {
        if d.plan != old.id
            || d.available_at > consent.at
            || !d.complete_and_accurate
            || !n.complete_and_accurate
            || !d.notified_parties.contains(&consent.party)
            || !n.notified_parties.contains(&consent.party)
            || d.material_information_id != n.material_information_id
        {
            reasons.push("disclosure/information changed or incomplete".into());
        }
    } else {
        reasons.push("missing disclosure".into());
    }
    if let (Some(a), Some(b)) = (a, b) {
        if !treatment_same(a, b)? {
            reasons.push("material rights/timing/valuation differ; fresh vote required".into());
        }
    } else {
        reasons.push("right/party mapping missing".into());
    }
    Ok(ListedReorgCarryDecisionV16 {
        party: consent.party.clone(),
        right: consent.right.clone(),
        formal_plan: formal.clone(),
        carried: reasons.is_empty(),
        reasons,
    })
}

fn unique<'a>(ids: impl IntoIterator<Item = &'a str>) -> Result<(), CbPricingError> {
    let mut set = BTreeSet::new();
    for id in ids {
        nonempty(id)?;
        if !set.insert(id) {
            return Err(invalid("duplicate identity"));
        }
    }
    Ok(())
}
fn quantity(p: &EbPropertyIntervalV10) -> Result<u128, CbPricingError> {
    nonempty(&p.lot_id)?;
    if p.start < 0 || p.end <= p.start {
        return Err(invalid("invalid physical share interval"));
    }
    u128::try_from(i128::from(p.end) - i128::from(p.start)).map_err(|_| v11_numeric())
}
fn inventory(
    ps: &[ListedReorgPropertyV16],
) -> Result<BTreeMap<ListedReorgSecurityIdV16, u128>, CbPricingError> {
    let mut totals = BTreeMap::new();
    for (i, p) in ps.iter().enumerate() {
        let total = totals.entry(p.security.clone()).or_insert(0u128);
        *total = total
            .checked_add(quantity(&p.interval)?)
            .ok_or_else(v11_numeric)?;
        if ps[..i].iter().any(|q| {
            p.security == q.security
                && p.interval.lot_id == q.interval.lot_id
                && p.interval.start < q.interval.end
                && q.interval.start < p.interval.end
        }) {
            return Err(invalid(
                "overlapping physical title; pledge is only an overlay",
            ));
        }
    }
    Ok(totals)
}
fn root_residual(r: &ListedReorgRootV16) -> Result<ExactValueV11, CbPricingError> {
    let debt = r.principal_fen.plus(&r.accepted_interest_fen)?;
    let accounted = r
        .debtor_performed_fen
        .plus(&r.nonrecourse_satisfaction_fen)?
        .plus(&r.effective_discharge_fen)?
        .plus(&r.creditor_remaining_fen)?
        .plus(&sum(r.guarantor_slices_fen.values())?)?;
    let creditor = r
        .guarantee_receipts_fen
        .plus(&r.estate_to_creditor_fen)?
        .plus(&r.other_creditor_recovery_fen)?
        .minus(&r.refunded_to_guarantors_fen)?;
    if creditor.checked_cmp(&debt)?.is_gt()
        || r.estate_to_guarantor_fen
            .plus(&r.refunded_to_guarantors_fen)?
            .checked_cmp(&r.guarantee_receipts_fen)?
            .is_gt()
        || r.estate_to_creditor_fen
            .plus(&r.estate_to_guarantor_fen)?
            .checked_cmp(&r.debtor_performed_fen)?
            .is_gt()
        || r.same_estate_catchup_fen
            .checked_cmp(&r.debtor_performed_fen)?
            .is_gt()
        || r.root_participation_fen.checked_cmp(&debt)?.is_gt()
    {
        return Err(invalid("root recovery/participation cap violated"));
    }
    value(&debt)?.checked_sub(&value(&accounted)?)
}
fn validate_plan(c: &W16K3bConfigV16, p: &ListedReorgPlanV16) -> Result<(), CbPricingError> {
    listed_reorg_mint_cap_v16(&p.capitalization)?;
    listed_reorg_ex_rights_v16(&p.capitalization, &p.ex_rights)?;
    if inventory(&c.opening.property)?
        .get(&p.capitalization.security)
        .copied()
        .unwrap_or(0)
        != u128::from(p.capitalization.pre_mint_shares)
    {
        return Err(invalid(
            "audited pre-mint share basis differs from physical opening supply",
        ));
    }
    account(c, &p.capitalization.suspense_account)?;
    unique(p.treatments.iter().map(|t| t.right.0.as_str()))?;
    unique(p.investors.iter().map(String::as_str))?;
    let mut roots = BTreeSet::new();
    for t in &p.treatments {
        let root = c
            .opening
            .roots
            .iter()
            .find(|r| r.id == t.root)
            .ok_or_else(|| invalid("treatment root missing"))?;
        if root.creditor != t.party || root.class != t.class || !roots.insert(t.root.clone()) {
            return Err(invalid("duplicate root/right or mismapped treatment"));
        }
        let debt = c
            .acceptance_debts
            .iter()
            .find(|d| d.root == root.id)
            .map(|d| d.principal_fen.plus(&d.interest_fen))
            .unwrap_or_else(|| root.principal_fen.plus(&root.accepted_interest_fen))?;
        let cash = sum(t.cash.iter().map(|x| &x.fen))?;
        if !same(
            &cash
                .plus(&t.share_credit_fen)?
                .plus(&t.retained_fen)?
                .plus(&t.conditional_reduction_fen)?,
            &debt,
        )? || (t.shares > 0
            && (t.security.is_none() || t.register_at.is_none() || t.transferable_from.is_none()))
        {
            return Err(invalid(
                "treatment buckets do not close against admitted debt",
            ));
        }
        let obligations = c
            .obligations
            .iter()
            .filter(|o| o.plan == p.id && o.root.as_ref() == Some(&root.id))
            .collect::<Vec<_>>();
        if !same(&sum(obligations.iter().map(|o| &o.cash_fen))?, &cash)?
            || !same(
                &sum(obligations.iter().map(|o| &o.satisfaction_credit_fen))?,
                &cash.plus(&t.share_credit_fen)?,
            )?
        {
            return Err(invalid("actual obligations do not match treatment promise"));
        }
        let shares = obligations
            .iter()
            .flat_map(|o| &o.property)
            .try_fold(0u128, |a, p| {
                a.checked_add(quantity(&p.interval)?)
                    .ok_or_else(v11_numeric)
            })?;
        if shares != u128::from(t.shares) {
            return Err(invalid("treatment physical share promise mismatch"));
        }
        for due in &t.cash {
            if !same(
                &sum(obligations
                    .iter()
                    .filter(|o| o.due_at == due.due_at)
                    .map(|o| &o.cash_fen))?,
                &sum(t
                    .cash
                    .iter()
                    .filter(|x| x.due_at == due.due_at)
                    .map(|x| &x.fen))?,
            )? {
                return Err(invalid(
                    "obligation cash due-date schedule differs from treatment",
                ));
            }
        }
        for o in obligations {
            if account(c, &o.beneficiary)?.owner != t.party
                || o.property.iter().any(|p| {
                    Some(&p.security) != t.security.as_ref()
                        || Some(&p.registered_at) != t.register_at.as_ref()
                        || Some(p.transferable_from) != t.transferable_from
                })
                || o.cash_fen.numerator > 0 && !t.cash.iter().any(|x| x.due_at == o.due_at)
            {
                return Err(invalid("obligation creditor/due-date mismatch"));
            }
        }
    }
    if roots.len() != c.opening.roots.len() {
        return Err(invalid("plan omits admitted rights"));
    }
    let mut settled = BTreeSet::new();
    let mut creditors = BTreeSet::new();
    let mut debt_shares = 0u64;
    for terms in &p.cb_settlements {
        if !creditors.insert(terms.creditor.clone()) {
            return Err(invalid("small-claim benefit split across accounts"));
        }
        let quote = quote_listed_reorg_cb_settlement_v16(terms)?;
        let mut amount = zero();
        let mut cash = zero();
        let mut credit = zero();
        let mut tail = zero();
        let mut shares = 0u64;
        for root in &terms.root_ids {
            if !settled.insert(root.clone()) {
                return Err(invalid("duplicate settlement root"));
            }
            let t = p
                .treatments
                .iter()
                .find(|t| &t.root == root && t.party == terms.creditor)
                .ok_or_else(|| invalid("settlement root/creditor binding missing"))?;
            amount = amount.plus(&t.voting_fen)?;
            cash = cash.plus(&sum(t.cash.iter().map(|x| &x.fen))?)?;
            credit = credit.plus(&t.share_credit_fen)?;
            tail = tail.plus(&t.retained_fen)?;
            shares = shares.checked_add(t.shares).ok_or_else(v11_numeric)?;
        }
        if p.treatments.iter().any(|t| {
            t.party == terms.creditor
                && matches!(
                    t.class,
                    ReorgClassV11::Ordinary | ReorgClassV11::SmallOrdinary(_)
                )
                && !terms.root_ids.contains(&t.root)
        }) || !same(&amount, &terms.admitted_fen)?
            || !same(&cash, &quote.cash_fen)?
            || !same(&credit, &quote.share_credit_fen)?
            || !same(&tail, &quote.residual_claim_fen)?
            || shares != quote.shares
        {
            return Err(invalid("creditor-level cash/D2E quote not reconciled"));
        }
        debt_shares = debt_shares.checked_add(shares).ok_or_else(v11_numeric)?;
    }
    if debt_shares != p.capitalization.debt_shares {
        return Err(invalid("capitalization debt bucket mismatch"));
    }
    let mut investor_shares = 0u64;
    for id in &p.investors {
        let offer = c
            .investors
            .iter()
            .find(|i| &i.offer_id == id)
            .ok_or_else(|| invalid("unknown investor offer"))?;
        listed_reorg_subscription_reference_v16(offer, &c.calendar)?;
        investor_shares = investor_shares
            .checked_add(offer.shares)
            .ok_or_else(v11_numeric)?;
    }
    if investor_shares != p.capitalization.investor_shares {
        return Err(invalid("investor mint bucket mismatch"));
    }
    let mut rows = BTreeSet::new();
    for row in &p.voting_register {
        row.amount_or_equity_votes.checked()?;
        if row.plan != p.id
            || row.debtor != c.debtor
            || ![1, 2].contains(&row.round)
            || !rows.insert((
                row.debtor.clone(),
                row.round,
                row.class.clone(),
                row.creditor.clone(),
            ))
        {
            return Err(invalid("invalid/duplicate frozen voting row"));
        }
        if row.class != ReorgClassV11::Equity {
            let ts = p
                .treatments
                .iter()
                .filter(|t| t.party == row.creditor && t.class == row.class)
                .collect::<Vec<_>>();
            if row.rights != ts.iter().map(|t| t.right.clone()).collect()
                || !same(
                    &row.amount_or_equity_votes,
                    &sum(ts.iter().map(|t| &t.voting_fen))?,
                )?
            {
                return Err(invalid("voting register amount/right mismatch"));
            }
        }
    }
    for t in &p.treatments {
        if t.class != ReorgClassV11::NonVotingSocialInsurance
            && !p.voting_register.iter().any(|r| {
                r.round == 1
                    && r.creditor == t.party
                    && r.class == t.class
                    && r.rights.contains(&t.right)
                    && r.eligible
            })
        {
            return Err(invalid("missing complete voting-class member"));
        }
    }
    unique(p.protections.iter().map(|x| x.right.0.as_str()))?;
    Ok(())
}

pub fn initialize_listed_prereorg_v16(
    c: &W16K3bConfigV16,
) -> Result<W16K3bStateV16, CbPricingError> {
    nonempty(&c.case_id)?;
    nonempty(&c.debtor.0)?;
    nonempty(&c.court.0)?;
    nonempty(&c.administrator.0)?;
    nonempty(&c.prereorg_instrument)?;
    if !matches!(c.venue, Venue::Sse | Venue::Szse) {
        return Err(unsupported(
            "listed reorganization supports SSE/SZSE CNY settlement only",
        ));
    }
    if c.max_actions_per_stage == 0 {
        return Err(invalid("empty action bound"));
    }
    unique(c.opening.accounts.iter().map(|x| x.id.0.as_str()))?;
    unique(c.opening.roots.iter().map(|x| x.id.0.as_str()))?;
    unique(c.opening.guarantees.iter().map(|x| x.id.as_str()))?;
    unique(c.plans.iter().map(|x| x.id.0.as_str()))?;
    unique(c.clearances.iter().map(|x| x.id.as_str()))?;
    unique(c.disclosures.iter().map(|x| x.id.as_str()))?;
    unique(c.investors.iter().map(|x| x.offer_id.as_str()))?;
    unique(c.obligations.iter().map(|x| x.id.as_str()))?;
    unique(c.trusts.iter().map(|x| x.id.as_str()))?;
    unique(c.collateral.iter().map(|x| x.id.as_str()))?;
    unique(c.enforcement.iter().map(|x| x.id.as_str()))?;
    unique(c.acceptance_debts.iter().map(|x| x.root.0.as_str()))?;
    unique(c.cb_clocks.iter().map(|x| x.series.0.as_str()))?;
    if account(c, &c.debtor_account)?.domain != ListedReorgDomainV16::Estate(c.debtor.clone()) {
        return Err(invalid("debtor account domain mismatch"));
    }
    for p in &c.plans {
        validate_plan(c, p)?;
    }
    for a in &c.opening.accounts {
        nonempty(&a.owner.0)?;
    }
    for t in &c.trusts {
        nonempty(&t.source)?;
        nonempty(&t.settlor.0)?;
        nonempty(&t.trustee.0)?;
        if account(c, &t.account)?.domain != ListedReorgDomainV16::Trust(t.id.clone())
            || !same(&sum(t.beneficiaries.values())?, &ExactRatio::integer(1))?
        {
            return Err(invalid("trust ownership/account mismatch"));
        }
    }
    for i in &c.investors {
        if account(c, &i.account)?.owner != i.actor
            || account(c, &i.escrow_account)?.domain
                != ListedReorgDomainV16::InvestorEscrow(i.offer_id.clone())
        {
            return Err(invalid("investor source/escrow mismatch"));
        }
    }
    for o in &c.obligations {
        account(c, &o.payer)?;
        account(c, &o.beneficiary)?;
        plan(c, &o.plan)?;
        if o.cure_through < o.due_at.date
            || o.predecessors.contains(&o.id)
            || o.predecessors.iter().any(|id| {
                !c.obligations
                    .iter()
                    .any(|x| &x.id == id && x.plan == o.plan && x.due_at <= o.due_at)
            })
        {
            return Err(invalid("invalid obligation dependency/deadline"));
        }
        o.cash_fen.checked()?;
        o.satisfaction_credit_fen.checked()?;
    }
    let s = W16K3bStateV16 {
        snapshot: ListedReorgSnapshotV16 {
            at: c.opening.at.clone(),
            phase: ListedReorgPhaseV16::Negotiating,
            selected_plan: None,
            accepted_at: None,
            cash_fen: c
                .opening
                .accounts
                .iter()
                .map(|a| (a.id.clone(), a.opening_whole_fen))
                .collect(),
            fractional_claims: c.opening.outstanding_fractional_claims.clone(),
            roots: c
                .opening
                .roots
                .iter()
                .map(|r| (r.id.clone(), r.clone()))
                .collect(),
            guarantees: c
                .opening
                .guarantees
                .iter()
                .map(|g| (g.id.clone(), g.clone()))
                .collect(),
            property: c.opening.property.clone(),
            consents: c.opening.consents.clone(),
            ballots: Vec::new(),
            carried: Vec::new(),
            active_clearances: BTreeSet::new(),
            published_disclosures: BTreeSet::new(),
            performed: BTreeSet::new(),
            funded_fen: BTreeMap::new(),
            satisfied_conditions: BTreeSet::new(),
            reserve_fen: zero(),
            paid_in_capital_fen: zero(),
            minted_shares: BTreeMap::new(),
            retired_bond_units: c.opening.bond_retired_units.clone(),
        },
        processed: BTreeSet::new(),
        history: Vec::new(),
        selected_terms: None,
        enforced_fen: BTreeMap::new(),
    };
    validate_listed_prereorg_v16(c, &s)?;
    Ok(s)
}

pub fn validate_listed_prereorg_v16(
    c: &W16K3bConfigV16,
    s: &W16K3bStateV16,
) -> Result<(), CbPricingError> {
    let x = &s.snapshot;
    if let Some(id) = &x.selected_plan {
        if s.selected_terms.as_ref() != Some(plan(c, id)?) {
            return Err(invalid(
                "selected material plan version changed after freeze",
            ));
        }
    } else if s.selected_terms.is_some() {
        return Err(invalid("unselected frozen plan"));
    }

    if x.cash_fen.keys().collect::<BTreeSet<_>>()
        != c.opening.accounts.iter().map(|a| &a.id).collect()
    {
        return Err(invalid("cash account set changed"));
    }
    let cash = x
        .cash_fen
        .values()
        .try_fold(0u128, |a, b| a.checked_add(*b).ok_or_else(v11_numeric))?;
    let opening = c.opening.accounts.iter().try_fold(0u128, |a, b| {
        a.checked_add(b.opening_whole_fen).ok_or_else(v11_numeric)
    })?;
    if cash != opening {
        return Err(invalid("currency residual is nonzero"));
    }
    for ((payer, owner, id), q) in &x.fractional_claims {
        account(c, payer)?;
        account(c, owner)?;
        nonempty(id)?;
        ExactValueV11::new(q.numerator, q.denominator)?;
        if payer == owner {
            return Err(invalid("self-owned fractional claim"));
        }
    }
    if x.roots.keys().collect::<BTreeSet<_>>() != c.opening.roots.iter().map(|r| &r.id).collect() {
        return Err(invalid("root population changed"));
    }
    for r in x.roots.values() {
        if root_residual(r)?.numerator != 0 {
            return Err(invalid("root debt residual is nonzero"));
        }
        let initial = c
            .opening
            .roots
            .iter()
            .find(|o| o.id == r.id)
            .ok_or_else(|| invalid("unknown root"))?;
        let baseline = if let Some(at) = &x.accepted_at {
            let d = c
                .acceptance_debts
                .iter()
                .find(|d| d.root == r.id && &d.acceptance_at == at)
                .ok_or_else(|| invalid("missing acceptance debt"))?;
            d.principal_fen.plus(&d.interest_fen)?
        } else {
            initial.principal_fen.plus(&initial.accepted_interest_fen)?
        };
        if !same(&r.principal_fen.plus(&r.accepted_interest_fen)?, &baseline)?
            || r.creditor != initial.creditor
            || r.debtor != initial.debtor
            || r.bond_series != initial.bond_series
            || r.class != initial.class
        {
            return Err(invalid("root identity/admission baseline changed"));
        }
    }
    for g in x.guarantees.values() {
        let old = c
            .opening
            .guarantees
            .iter()
            .find(|o| o.id == g.id)
            .ok_or_else(|| invalid("invented guarantee"))?;
        if old.root != g.root
            || old.account != g.account
            || old.guarantor != g.guarantor
            || !same(&old.lifetime_cap_fen, &g.lifetime_cap_fen)?
            || old.recourse_survives_completion != g.recourse_survives_completion
        {
            return Err(invalid("guarantee terms changed"));
        }
        nonempty(&g.authority_source)?;
        if account(c, &g.account)?.owner != g.guarantor
            || !x.roots.contains_key(&g.root)
            || g.actual_paid_fen.checked_cmp(&g.lifetime_cap_fen)?.is_gt()
            || g.recovered_fen.checked_cmp(&g.actual_paid_fen)?.is_gt()
        {
            return Err(invalid("guarantee ownership/lifetime cap mismatch"));
        }
    }
    for r in x.roots.values() {
        if !same(
            &sum(x
                .guarantees
                .values()
                .filter(|g| g.root == r.id)
                .map(|g| &g.actual_paid_fen))?,
            &r.guarantee_receipts_fen,
        )? {
            return Err(invalid("guarantee receipts disagree with funded history"));
        }
        for id in r.guarantor_slices_fen.keys() {
            if x.guarantees.get(id).is_none_or(|g| g.root != r.id) {
                return Err(invalid("unbound guarantor slice"));
            }
        }
    }
    let mut expected = inventory(&c.opening.property)?;
    for (security, n) in &x.minted_shares {
        let total = expected.entry(security.clone()).or_insert(0);
        *total = total.checked_add(u128::from(*n)).ok_or_else(v11_numeric)?;
    }
    if inventory(&x.property)? != expected {
        return Err(invalid("per-security share residual is nonzero"));
    }
    for p in &x.property {
        if account(c, &p.account)?.domain != p.domain {
            return Err(invalid("physical title/account domain mismatch"));
        }
        if let Some(lock) = &p.lockup
            && (lock.security != p.security
                || lock.owner != account(c, &p.account)?.owner
                || p.transferable_from
                    < listed_reorg_lockup_v16(lock, &c.calendar)?.first_transfer_date)
        {
            return Err(invalid("registration bypasses control/contractual lockup"));
        }
    }
    for (series, issued) in &c.opening.bond_issued_units {
        let live = x
            .roots
            .values()
            .filter(|r| r.bond_series.as_ref() == Some(series))
            .try_fold(0u64, |a, r| {
                a.checked_add(r.outstanding_bond_units)
                    .ok_or_else(v11_numeric)
            })?;
        if live.checked_add(*x.retired_bond_units.get(series).unwrap_or(&0)) != Some(*issued) {
            return Err(invalid("bond series units do not conserve"));
        }
    }
    if x.retired_bond_units
        .keys()
        .any(|id| !c.opening.bond_issued_units.contains_key(id))
    {
        return Err(invalid("unknown retired bond series"));
    }
    if let Some(id) = &x.selected_plan {
        let cap = &plan(c, id)?.capitalization;
        if !same(
            &x.reserve_fen.plus(&x.paid_in_capital_fen)?,
            &cap.audited_reserve_fen.plus(&cap.paid_in_capital_fen)?,
        )? {
            return Err(invalid("capital account residual is nonzero"));
        }
    } else if !x.minted_shares.is_empty() {
        return Err(invalid("mint without selected plan"));
    }
    Ok(())
}

fn group_passes(
    p: &ListedReorgPlanV16,
    s: &ListedReorgSnapshotV16,
) -> Result<BTreeMap<(ListedReorgDebtorIdV16, ReorgClassV11), bool>, CbPricingError> {
    let groups = p
        .voting_register
        .iter()
        .filter(|r| {
            r.eligible
                && !r.equity_recused
                && r.amount_or_equity_votes.numerator > 0
                && r.class != ReorgClassV11::NonVotingSocialInsurance
        })
        .map(|r| (r.debtor.clone(), r.class.clone()))
        .collect::<BTreeSet<_>>();
    let mut out = BTreeMap::new();
    for (debtor, class) in groups {
        let round = if s
            .ballots
            .iter()
            .any(|b| b.plan == p.id && b.debtor == debtor && b.class == class && b.round == 2)
        {
            2
        } else {
            1
        };
        let rows = p
            .voting_register
            .iter()
            .filter(|r| {
                r.debtor == debtor
                    && r.class == class
                    && r.round == round
                    && r.eligible
                    && !r.equity_recused
            })
            .collect::<Vec<_>>();
        let round_two_used = p
            .voting_register
            .iter()
            .any(|r| r.plan == p.id && r.debtor == debtor && r.class == class && r.round == 2)
            || s.ballots
                .iter()
                .any(|b| b.plan == p.id && b.debtor == debtor && b.class == class && b.round == 2);
        if round_two_used {
            let register = |round: u8| {
                p.voting_register
                    .iter()
                    .filter(|r| {
                        r.plan == p.id
                            && r.debtor == debtor
                            && r.class == class
                            && r.round == round
                            && r.eligible
                            && !r.equity_recused
                    })
                    .map(|r| {
                        (
                            r.creditor.clone(),
                            r.rights.clone(),
                            r.amount_or_equity_votes.numerator,
                            r.amount_or_equity_votes.denominator,
                        )
                    })
                    .collect::<BTreeSet<_>>()
            };
            if register(1) != register(2) {
                return Err(invalid(
                    "round-two register must close round-one denominator",
                ));
            }
        }
        let total = sum(rows.iter().map(|r| &r.amount_or_equity_votes))?;
        let mut heads = 0u128;
        let mut yes_heads = 0u128;
        let mut attended = zero();
        let mut yes = zero();
        for row in rows {
            let ballots = s
                .ballots
                .iter()
                .filter(|b| {
                    b.plan == p.id
                        && b.debtor == debtor
                        && b.class == class
                        && b.round == round
                        && b.voter == row.creditor
                })
                .collect::<Vec<_>>();
            if ballots.len() > 1 {
                return Err(invalid("duplicate creditor ballot"));
            }
            if let Some(b) = ballots.first() {
                if b.yes && !b.attends {
                    return Err(invalid("yes without attendance"));
                }
                if b.attends {
                    heads += 1;
                    attended = attended.plus(&row.amount_or_equity_votes)?;
                }
                if b.yes {
                    yes_heads += 1;
                    yes = yes.plus(&row.amount_or_equity_votes)?;
                }
            }
        }
        let pass = if class == ReorgClassV11::Equity {
            attended.numerator > 0
                && div(&yes, &attended)?
                    .checked_cmp(&ExactRatio::new(2, 3)?)?
                    .is_ge()
        } else {
            heads > 0
                && yes_heads * 2 > heads
                && total.numerator > 0
                && div(&yes, &total)?
                    .checked_cmp(&ExactRatio::new(2, 3)?)?
                    .is_ge()
        };
        out.insert((debtor, class), pass);
    }
    Ok(out)
}
fn approve(
    c: &W16K3bConfigV16,
    s: &mut W16K3bStateV16,
    id: &ListedReorgPlanIdV16,
    cramdown: bool,
) -> Result<(), CbPricingError> {
    if s.snapshot.selected_plan.as_ref() != Some(id)
        || !matches!(
            s.snapshot.phase,
            ListedReorgPhaseV16::Accepted | ListedReorgPhaseV16::Voting
        )
    {
        return Err(invalid("approval outside accepted voting case"));
    }
    let p = plan(c, id)?;
    let passes = group_passes(p, &s.snapshot)?;
    if passes.is_empty() && !p.treatments.is_empty() {
        return Err(invalid("missing required voting groups"));
    }
    if passes.values().any(|v| !v) && !cramdown {
        return Err(invalid("ordinary approval requires every class"));
    }
    if cramdown {
        nonempty(&p.feasible_operations_source)?;
        nonempty(&p.fair_equity_adjustment_source)?;
        let creditors = passes
            .iter()
            .filter(|((_, class), _)| *class != ReorgClassV11::Equity)
            .collect::<Vec<_>>();
        let approving_creditors = creditors.iter().filter(|(_, pass)| **pass).count();
        if creditors.is_empty()
            || approving_creditors == 0
            || approving_creditors < p.minimum_supporting_groups
            || p.minimum_supporting_groups > creditors.len()
        {
            return Err(invalid(
                "cramdown lacks required supporting creditor groups",
            ));
        }
        for (group, passed) in &passes {
            if !passed {
                let second_failed = p
                    .voting_register
                    .iter()
                    .any(|r| r.debtor == group.0 && r.class == group.1 && r.round == 2)
                    && s.snapshot.ballots.iter().any(|b| {
                        b.plan == p.id && b.debtor == group.0 && b.class == group.1 && b.round == 2
                    });
                if !second_failed
                    && p.failed_group_retry_sources
                        .get(group)
                        .is_none_or(|s| s.trim().is_empty())
                {
                    return Err(invalid(
                        "failed voting group lacks its own second vote/refusal",
                    ));
                }
            }
        }
    }
    let mut rates = BTreeMap::new();
    for t in &p.treatments {
        let cash = sum(t.cash.iter().map(|x| &x.fen))?;
        if t.class == ReorgClassV11::NonVotingSocialInsurance {
            if !same(&cash, &t.voting_fen)? {
                return Err(invalid("nonvoting social insurance requires full cash"));
            }
            continue;
        }
        if !cramdown {
            continue;
        }
        let protection = p
            .protections
            .iter()
            .find(|x| x.right == t.right)
            .ok_or_else(|| invalid("missing individual protection valuation"))?;
        let passed = passes
            .get(&(c.debtor.clone(), t.class.clone()))
            .copied()
            .unwrap_or(false);
        let round = if s
            .snapshot
            .ballots
            .iter()
            .any(|b| b.plan == p.id && b.class == t.class && b.round == 2)
        {
            2
        } else {
            1
        };
        let assented = s.snapshot.ballots.iter().any(|b| {
            b.plan == p.id && b.class == t.class && b.voter == t.party && b.round == round && b.yes
        });
        if !same(
            &protection.promised_economic_value_fen,
            &t.appraised_recovery_fen,
        )? || (!assented
            && t.appraised_recovery_fen
                .checked_cmp(&protection.liquidation_floor_fen)?
                .is_lt())
        {
            return Err(invalid("dissenting member liquidation interest impaired"));
        }
        if !passed {
            let floor = match t.class {
                ReorgClassV11::Employee | ReorgClassV11::Tax => t.voting_fen.clone(),
                ReorgClassV11::Secured(_) => protection
                    .protected_value_fen
                    .plus(&protection.delay_compensation_required_fen)?,
                _ => protection.liquidation_floor_fen.clone(),
            };
            if t.appraised_recovery_fen.checked_cmp(&floor)?.is_lt()
                || protection
                    .delay_compensation_fen
                    .checked_cmp(&protection.delay_compensation_required_fen)?
                    .is_lt()
            {
                return Err(invalid("failed-class statutory protection floor not met"));
            }
        }
        if t.voting_fen.numerator > 0 {
            let rate = div(&t.appraised_recovery_fen, &t.voting_fen)?;
            if let Some(previous) = rates.insert(t.class.clone(), rate.clone())
                && !same(&previous, &rate)?
            {
                return Err(invalid("unequal treatment within voting class"));
            }
        }
    }
    s.snapshot.phase = ListedReorgPhaseV16::Confirmed;
    Ok(())
}
fn move_cash(
    s: &mut ListedReorgSnapshotV16,
    from: &ListedReorgAccountIdV16,
    to: &ListedReorgAccountIdV16,
    q: u128,
) -> Result<(), CbPricingError> {
    if from == to && q != 0 {
        return Err(invalid("self-payment is not performance"));
    }
    let a = *s
        .cash_fen
        .get(from)
        .ok_or_else(|| invalid("missing payer"))?;
    let b = *s
        .cash_fen
        .get(to)
        .ok_or_else(|| invalid("missing recipient"))?;
    if a < q {
        return Err(unavailable("insufficient actual cash"));
    }
    if from != to {
        s.cash_fen.insert(from.clone(), a - q);
        s.cash_fen
            .insert(to.clone(), b.checked_add(q).ok_or_else(v11_numeric)?);
    }
    Ok(())
}
fn creditor_account(
    c: &W16K3bConfigV16,
    owner: &ActorIdV11,
) -> Result<ListedReorgAccountIdV16, CbPricingError> {
    let rows = c
        .opening
        .accounts
        .iter()
        .filter(|a| a.owner == *owner && a.domain == ListedReorgDomainV16::Actor(owner.clone()))
        .collect::<Vec<_>>();
    if rows.len() != 1 {
        return Err(invalid("creditor needs one resolved settlement account"));
    }
    Ok(rows[0].id.clone())
}
fn transfer_title(
    s: &mut ListedReorgSnapshotV16,
    from: &ListedReorgAccountIdV16,
    target: &ListedReorgPropertyV16,
) -> Result<InstitutionalInstant, CbPricingError> {
    let i = s
        .property
        .iter()
        .position(|p| {
            &p.account == from
                && p.security == target.security
                && p.interval.lot_id == target.interval.lot_id
                && p.interval.start <= target.interval.start
                && p.interval.end >= target.interval.end
        })
        .ok_or_else(|| unavailable("unowned physical interval"))?;
    let original = s.property.remove(i);
    if original.transferable_from > s.at.date {
        return Err(unavailable("title remains transfer locked"));
    }
    let registered_at = original.registered_at.clone();
    if original.interval.start < target.interval.start {
        let mut p = original.clone();
        p.interval.end = target.interval.start;
        s.property.push(p);
    }
    if original.interval.end > target.interval.end {
        let mut p = original;
        p.interval.start = target.interval.end;
        s.property.push(p);
    }
    s.property.push(target.clone());
    s.property.sort_by(|a, b| {
        (
            &a.security,
            &a.interval.lot_id,
            a.interval.start,
            &a.account,
        )
            .cmp(&(
                &b.security,
                &b.interval.lot_id,
                b.interval.start,
                &b.account,
            ))
    });
    Ok(registered_at)
}

// Funding and issuance alone do not deliver an investor's shares. Only
// completed transfers of new title outside the debt settlement count.
fn settled_subscriptions(
    c: &W16K3bConfigV16,
    s: &ListedReorgSnapshotV16,
    p: &ListedReorgPlanV16,
) -> Result<ExactRatio, CbPricingError> {
    let mut due = BTreeMap::<&ActorIdV11, u64>::new();
    let mut paid = zero();
    for id in &p.investors {
        let offer = c
            .investors
            .iter()
            .find(|i| i.offer_id == *id)
            .ok_or_else(|| invalid("unknown investor offer"))?;
        let shares = due.entry(&offer.actor).or_default();
        *shares = shares.checked_add(offer.shares).ok_or_else(v11_numeric)?;
        let funding = s
            .funded_fen
            .get(id)
            .ok_or_else(|| unavailable("missing subscription"))?;
        if !same(funding, &offer.subscription_fen)? {
            return Err(invalid("investor subscription changed after funding"));
        }
        paid = paid.plus(funding)?;
    }
    let cap = &p.capitalization;
    let lot = tag("capitalization", &cap.id);
    for o in c.obligations.iter().filter(|o| {
        o.plan == p.id
            && o.root.is_none()
            && o.payer == cap.suspense_account
            && s.performed.contains(&o.id)
    }) {
        if let Some(shares) = due.get_mut(&account(c, &o.beneficiary)?.owner) {
            for title in &o.property {
                if title.security == cap.security && title.interval.lot_id == lot {
                    // The same owner can also receive gratuitous shares.
                    *shares = shares.saturating_sub(
                        u64::try_from(quantity(&title.interval)?).map_err(|_| v11_numeric())?,
                    );
                }
            }
        }
    }
    if due.values().any(|q| *q > 0) {
        return Err(unavailable("undelivered subscribed shares"));
    }
    Ok(paid)
}
fn perform_credit(
    s: &mut ListedReorgSnapshotV16,
    root: &ListedReorgRootIdV16,
    q: &ExactRatio,
    guarantor: Option<&str>,
) -> Result<(), CbPricingError> {
    let r = s
        .roots
        .get_mut(root)
        .ok_or_else(|| invalid("unknown performance root"))?;
    if let Some(id) = guarantor {
        if r.creditor_remaining_fen.numerator > 0 {
            return Err(unavailable("original creditor precedes subrogation"));
        }
        let slice = r
            .guarantor_slices_fen
            .get_mut(id)
            .ok_or_else(|| invalid("unowned recourse"))?;
        *slice = slice.minus(q)?;
        r.estate_to_guarantor_fen = r.estate_to_guarantor_fen.plus(q)?;
        let g = s
            .guarantees
            .get_mut(id)
            .ok_or_else(|| invalid("missing guarantor"))?;
        g.recovered_fen = g.recovered_fen.plus(q)?;
    } else {
        r.creditor_remaining_fen = r.creditor_remaining_fen.minus(q)?;
        r.estate_to_creditor_fen = r.estate_to_creditor_fen.plus(q)?;
    }
    r.debtor_performed_fen = r.debtor_performed_fen.plus(q)?;
    r.same_estate_catchup_fen = r.same_estate_catchup_fen.plus(q)?;
    Ok(())
}
fn process_event(
    c: &W16K3bConfigV16,
    s: &mut W16K3bStateV16,
    cash_open: bool,
    e: &ListedReorgPublicEventV16,
) -> Result<(), CbPricingError> {
    match e {
        ListedReorgPublicEventV16::Clearance { record_id } => {
            let r = c
                .clearances
                .iter()
                .find(|r| &r.id == record_id)
                .ok_or_else(|| invalid("unknown clearance"))?;
            if r.effective_at > s.snapshot.at || r.case_id != c.case_id || r.debtor != c.debtor {
                return Err(invalid("clearance case/time mismatch"));
            }
            nonempty(&r.authority_source)?;
            s.snapshot.active_clearances.retain(|id| {
                c.clearances
                    .iter()
                    .find(|r| &r.id == id)
                    .is_some_and(|old| old.kind != r.kind || old.material_scope != r.material_scope)
            });
            s.snapshot.active_clearances.insert(record_id.clone());
        }
        ListedReorgPublicEventV16::PublishDisclosure { disclosure_id } => {
            let d = c
                .disclosures
                .iter()
                .find(|d| &d.id == disclosure_id)
                .ok_or_else(|| invalid("unknown disclosure"))?;
            if d.available_at > s.snapshot.at || !d.complete_and_accurate {
                return Err(invalid("unavailable/incomplete disclosure"));
            }
            nonempty(&d.source)?;
            s.snapshot
                .published_disclosures
                .insert(disclosure_id.clone());
        }
        ListedReorgPublicEventV16::SatisfyCondition { condition, source } => {
            nonempty(source)?;
            nonempty(condition)?;
            s.snapshot.satisfied_conditions.insert(condition.clone());
        }
        ListedReorgPublicEventV16::Acceptance {
            at,
            plan: id,
            csrc_opinion,
            spc_review,
            authority,
        } => {
            nonempty(authority)?;
            if at != &s.snapshot.at
                || s.snapshot.phase != ListedReorgPhaseV16::Negotiating
                || s.snapshot.selected_plan.as_ref() != Some(id)
            {
                return Err(invalid("acceptance is a distinct one-shot court event"));
            }
            for (id, kind) in [
                (csrc_opinion, ListedReorgClearanceKindV16::CsrcOpinion),
                (
                    spc_review,
                    ListedReorgClearanceKindV16::SpcHierarchicalReview,
                ),
            ] {
                let r = c
                    .clearances
                    .iter()
                    .find(|r| &r.id == id)
                    .ok_or_else(|| invalid("missing dual clearance"))?;
                if !s.snapshot.active_clearances.contains(id)
                    || r.kind != kind
                    || r.case_id != c.case_id
                    || r.debtor != c.debtor
                    || !r.covered_plans.contains(
                        s.snapshot
                            .selected_plan
                            .as_ref()
                            .ok_or_else(|| invalid("missing selected plan"))?,
                    )
                    || r.material_scope
                        != plan(
                            c,
                            s.snapshot
                                .selected_plan
                                .as_ref()
                                .ok_or_else(|| invalid("missing plan"))?,
                        )?
                        .id
                        .0
                    || r.effective_at > *at
                    || r.through.as_ref().is_some_and(|t| t < at)
                    || !matches!(
                        r.status,
                        ListedReorgClearanceStatusV16::Positive
                            | ListedReorgClearanceStatusV16::Conditional
                    )
                    || !r
                        .required_conditions
                        .is_subset(&s.snapshot.satisfied_conditions)
                {
                    return Err(invalid("inapplicable/withdrawn/unfulfilled dual clearance"));
                }
            }
            for r in s.snapshot.roots.values_mut() {
                let d = c
                    .acceptance_debts
                    .iter()
                    .find(|d| d.root == r.id && d.acceptance_at == *at)
                    .ok_or_else(|| invalid("missing date-bound Art.46 debt"))?;
                nonempty(&d.source)?;
                if let Some(series) = &r.bond_series {
                    let clock = c
                        .cb_clocks
                        .iter()
                        .find(|x| &x.series == series)
                        .ok_or_else(|| invalid("missing listed-CB cutoff chain"))?;
                    if clock.cb_trading_cutoff > clock.conversion_cutoff
                        || (clock
                            .special_prospectus_source
                            .as_ref()
                            .is_none_or(|s| s.trim().is_empty())
                            && clock.conversion_cutoff > clock.claim_filing_cutoff)
                    {
                        return Err(invalid("CB trading <= conversion <= filing required"));
                    }
                    if d.conversion_through.as_ref() != Some(&clock.conversion_cutoff) {
                        return Err(invalid("accepted CB conversion cutoff mismatch"));
                    }
                    if clock.rights_resolved_at > *at || clock.resolution_source.trim().is_empty() {
                        return Err(unsupported(
                            "surviving post-acceptance conversion needs a finite exercise adapter",
                        ));
                    }
                } else if d.conversion_through.is_some() {
                    return Err(invalid("conversion cutoff without bond series"));
                }
                let old = r.principal_fen.plus(&r.accepted_interest_fen)?;
                let debt = d.principal_fen.plus(&d.interest_fen)?;
                r.creditor_remaining_fen = if debt.checked_cmp(&old)?.is_ge() {
                    r.creditor_remaining_fen.plus(&debt.minus(&old)?)?
                } else {
                    r.creditor_remaining_fen.minus(&old.minus(&debt)?)?
                };
                r.principal_fen = d.principal_fen.clone();
                r.accepted_interest_fen = d.interest_fen.clone();
                r.root_participation_fen = debt;
            }
            s.snapshot.accepted_at = Some(at.clone());
            s.snapshot.phase = ListedReorgPhaseV16::Accepted;
            let p = plan(c, id)?;
            for consent in s.snapshot.consents.clone() {
                let decision = carry_listed_prereorg_consent_v16(c, &consent, id)?;
                if !s
                    .snapshot
                    .published_disclosures
                    .contains(&consent.disclosure_id)
                    || !s.snapshot.published_disclosures.contains(&p.disclosure_id)
                {
                    continue;
                }
                if !s.snapshot.carried.iter().any(|x| {
                    x.party == decision.party
                        && x.right == decision.right
                        && x.formal_plan == decision.formal_plan
                }) {
                    s.snapshot.carried.push(decision);
                }
            }
            for row in p.voting_register.iter().filter(|r| {
                r.round == 1
                    && r.eligible
                    && !r.equity_recused
                    && r.class != ReorgClassV11::Equity
                    && r.class != ReorgClassV11::NonVotingSocialInsurance
            }) {
                if !row.rights.is_empty()
                    && row.rights.iter().all(|right| {
                        s.snapshot.carried.iter().any(|d| {
                            d.carried
                                && d.right == *right
                                && d.party == row.creditor
                                && d.formal_plan == p.id
                        })
                    })
                {
                    s.snapshot.ballots.push(ListedReorgBallotV16 {
                        debtor: row.debtor.clone(),
                        plan: p.id.clone(),
                        round: 1,
                        class: row.class.clone(),
                        voter: row.creditor.clone(),
                        attends: true,
                        yes: true,
                        carried_consent: row.rights.first().cloned(),
                    });
                }
            }
        }
        ListedReorgPublicEventV16::Approval {
            at,
            plan,
            cramdown,
            authority,
        } => {
            nonempty(authority)?;
            if at != &s.snapshot.at {
                return Err(invalid("approval clock mismatch"));
            }
            approve(c, s, plan, *cramdown)?;
        }
        ListedReorgPublicEventV16::TerminateAndDeclareBankruptcy {
            at,
            plan,
            authority,
        } => {
            nonempty(authority)?;
            if at != &s.snapshot.at
                || s.snapshot.selected_plan.as_ref() != Some(plan)
                || !matches!(
                    s.snapshot.phase,
                    ListedReorgPhaseV16::Confirmed | ListedReorgPhaseV16::Performing
                )
            {
                return Err(invalid(
                    "court termination lacks active confirmed execution",
                ));
            }
            s.snapshot.phase = ListedReorgPhaseV16::FailedByCourt;
        }
        ListedReorgPublicEventV16::EndPreReorganization { at, authority } => {
            nonempty(authority)?;
            if at != &s.snapshot.at || s.snapshot.phase != ListedReorgPhaseV16::Negotiating {
                return Err(invalid("pre-reorganization already ended"));
            }
            for i in &c.investors {
                let q = *s
                    .snapshot
                    .cash_fen
                    .get(&i.escrow_account)
                    .ok_or_else(|| invalid("missing escrow"))?;
                if q > 0 && !cash_open {
                    return Err(unavailable("escrow refund requires open cash settlement"));
                }
                move_cash(&mut s.snapshot, &i.escrow_account, &i.account, q)?;
                if !s.processed.contains(&tag("fund", &i.offer_id)) {
                    s.snapshot.funded_fen.remove(&i.offer_id);
                }
            }
            s.snapshot.phase = ListedReorgPhaseV16::PreReorgEnded;
        }
    }
    Ok(())
}

fn act(
    c: &W16K3bConfigV16,
    s: &mut W16K3bStateV16,
    n: &ListedReorgNodeV16,
    actor: &ActorIdV11,
    a: &ListedReorgActionV16,
) -> Result<(), CbPricingError> {
    if matches!(
        s.snapshot.phase,
        ListedReorgPhaseV16::Completed | ListedReorgPhaseV16::PreReorgEnded
    ) && !matches!(
        a,
        ListedReorgActionV16::Wait | ListedReorgActionV16::PayGuarantee { .. }
    ) {
        return Err(unavailable("absorbing completion"));
    }
    match a {
        ListedReorgActionV16::Wait => {}
        ListedReorgActionV16::SubmitOffer { offer_id }
        | ListedReorgActionV16::Deposit { offer_id }
        | ListedReorgActionV16::Fund { offer_id } => {
            let i = c
                .investors
                .iter()
                .find(|i| &i.offer_id == offer_id)
                .ok_or_else(|| invalid("unknown offer"))?;
            listed_reorg_subscription_reference_v16(i, &c.calendar)?;
            if actor != &i.actor || n.at < i.agreement_at {
                return Err(unavailable("offer actor/agreement clock"));
            }
            let submit = tag("offer", offer_id);
            let deposited = tag("deposit", offer_id);
            let funded = tag("fund", offer_id);
            match a {
                ListedReorgActionV16::SubmitOffer { .. } => {
                    if s.snapshot.phase != ListedReorgPhaseV16::Negotiating
                        || !s.processed.insert(submit)
                    {
                        return Err(unavailable("offer submission is one-shot"));
                    }
                }
                ListedReorgActionV16::Deposit { .. } => {
                    if !n.cash_open
                        || !s.processed.contains(&submit)
                        || s.processed.contains(&funded)
                        || !s.processed.insert(deposited)
                    {
                        return Err(unavailable("deposit unavailable"));
                    }
                    move_cash(
                        &mut s.snapshot,
                        &i.account,
                        &i.escrow_account,
                        whole(&i.deposit_fen)?,
                    )?;
                    s.snapshot
                        .funded_fen
                        .insert(offer_id.clone(), i.deposit_fen.clone());
                }
                _ => {
                    let p = plan(
                        c,
                        s.snapshot
                            .selected_plan
                            .as_ref()
                            .ok_or_else(|| unavailable("funding lacks selected plan"))?,
                    )?;
                    if !n.cash_open
                        || n.at > i.funding_due
                        || !p.investors.contains(offer_id)
                        || !s.processed.contains(&submit)
                        || !s.processed.insert(funded)
                    {
                        return Err(unavailable("subscription unavailable"));
                    }
                    let paid = s
                        .snapshot
                        .funded_fen
                        .get(offer_id)
                        .cloned()
                        .unwrap_or(zero());
                    move_cash(
                        &mut s.snapshot,
                        &i.account,
                        &c.debtor_account,
                        whole(&i.subscription_fen.minus(&paid)?)?,
                    )?;
                    move_cash(
                        &mut s.snapshot,
                        &i.escrow_account,
                        &c.debtor_account,
                        whole(&paid)?,
                    )?;
                    s.snapshot
                        .funded_fen
                        .insert(offer_id.clone(), i.subscription_fen.clone());
                }
            }
        }
        ListedReorgActionV16::SelectPlan { plan: id } => {
            if actor != &c.administrator
                || s.snapshot.phase != ListedReorgPhaseV16::Negotiating
                || s.snapshot.selected_plan.is_some()
            {
                return Err(unavailable("plan selection unavailable"));
            }
            let p = plan(c, id)?;
            if !s.snapshot.published_disclosures.contains(&p.disclosure_id) {
                return Err(invalid("selected plan disclosure not published"));
            }
            s.snapshot.reserve_fen = p.capitalization.audited_reserve_fen.clone();
            s.snapshot.paid_in_capital_fen = p.capitalization.paid_in_capital_fen.clone();
            s.snapshot.selected_plan = Some(id.clone());
            s.selected_terms = Some(p.clone());
        }
        ListedReorgActionV16::PreConsent {
            plan: id,
            right,
            yes,
        } => {
            let p = plan(c, id)?;
            if s.snapshot.phase != ListedReorgPhaseV16::Negotiating
                || !p
                    .treatments
                    .iter()
                    .any(|t| &t.right == right && &t.party == actor)
                || !s.snapshot.published_disclosures.contains(&p.disclosure_id)
                || s.snapshot
                    .consents
                    .iter()
                    .any(|x| x.party == *actor && x.right == *right && x.agreed_plan == *id)
            {
                return Err(unavailable("pre-consent unavailable"));
            }
            s.snapshot.consents.push(ListedReorgConsentV16 {
                party: actor.clone(),
                right: right.clone(),
                agreed_plan: id.clone(),
                disclosure_id: p.disclosure_id.clone(),
                at: n.at.clone(),
                affirmative: *yes,
                authority_source: c.linkage_instrument.clone(),
            });
        }
        ListedReorgActionV16::Vote {
            debtor,
            plan: id,
            round,
            class,
            attends,
            yes,
        } => {
            let p = plan(c, id)?;
            if !matches!(
                s.snapshot.phase,
                ListedReorgPhaseV16::Accepted | ListedReorgPhaseV16::Voting
            ) || s.snapshot.selected_plan.as_ref() != Some(id)
                || (*yes && !*attends)
                || *class == ReorgClassV11::NonVotingSocialInsurance
                || !p.voting_register.iter().any(|r| {
                    &r.debtor == debtor
                        && &r.creditor == actor
                        && &r.class == class
                        && r.round == *round
                        && r.eligible
                        && !r.equity_recused
                })
                || s.snapshot.ballots.iter().any(|b| {
                    b.plan == *id
                        && b.debtor == *debtor
                        && b.round == *round
                        && b.class == *class
                        && b.voter == *actor
                })
            {
                return Err(unavailable("voting eligibility/duplicate ballot"));
            }
            s.snapshot.ballots.push(ListedReorgBallotV16 {
                debtor: debtor.clone(),
                plan: id.clone(),
                round: *round,
                class: class.clone(),
                voter: actor.clone(),
                attends: *attends,
                yes: *yes,
                carried_consent: None,
            });
            s.snapshot.phase = ListedReorgPhaseV16::Voting;
        }
        ListedReorgActionV16::Capitalize { capitalization_id } => {
            let p = plan(
                c,
                s.snapshot
                    .selected_plan
                    .as_ref()
                    .ok_or_else(|| unavailable("missing selected plan"))?,
            )?;
            let cap = &p.capitalization;
            if actor != &c.administrator
                || !n.securities_open
                || !matches!(
                    s.snapshot.phase,
                    ListedReorgPhaseV16::Confirmed | ListedReorgPhaseV16::Performing
                )
                || &cap.id != capitalization_id
                || n.at < cap.at
                || !s.processed.insert(tag("capitalization", capitalization_id))
            {
                return Err(unavailable("capitalization authority/time/replay"));
            }
            listed_reorg_mint_cap_v16(cap)?;
            let units = minted(cap)?;
            let debit = cap
                .par_fen_per_share
                .times(&ExactRatio::integer(u128::from(units)))?;
            s.snapshot.reserve_fen = s.snapshot.reserve_fen.minus(&debit)?;
            s.snapshot.paid_in_capital_fen = s.snapshot.paid_in_capital_fen.plus(&debit)?;
            s.snapshot.minted_shares.insert(cap.security.clone(), units);
            if units > 0 {
                s.snapshot.property.push(ListedReorgPropertyV16 {
                    security: cap.security.clone(),
                    interval: EbPropertyIntervalV10 {
                        lot_id: tag("capitalization", &cap.id),
                        start: 0,
                        end: i64::try_from(units).map_err(|_| v11_numeric())?,
                    },
                    account: cap.suspense_account.clone(),
                    domain: account(c, &cap.suspense_account)?.domain.clone(),
                    registered_at: n.at.clone(),
                    transferable_from: n.at.date,
                    lockup: None,
                });
            }
        }
        ListedReorgActionV16::Perform { obligation_id } => {
            let o = c
                .obligations
                .iter()
                .find(|o| &o.id == obligation_id)
                .ok_or_else(|| invalid("unknown obligation"))?;
            if actor != &c.administrator && actor != &account(c, &o.payer)?.owner {
                return Err(unavailable("performance mandate missing"));
            }
            if !matches!(
                s.snapshot.phase,
                ListedReorgPhaseV16::Confirmed | ListedReorgPhaseV16::Performing
            ) || s.snapshot.selected_plan.as_ref() != Some(&o.plan)
                || s.snapshot.performed.contains(obligation_id)
                || n.at < o.due_at
                || n.at.date > o.cure_through
                || !o.predecessors.is_subset(&s.snapshot.performed)
                || (o.cash_fen.numerator > 0 && !n.cash_open)
                || (!o.property.is_empty() && !n.securities_open)
            {
                return Err(unavailable("performance deadline/version/replay/session"));
            }
            let p = plan(c, &o.plan)?;
            if p.investors
                .iter()
                .any(|id| !s.processed.contains(&tag("fund", id)))
            {
                return Err(unavailable("required actual investor funding missing"));
            }
            if matches!(account(c, &o.payer)?.domain, ListedReorgDomainV16::Trust(_)) {
                return Err(unsupported(
                    "trust performance requires scoped enforcement, not ordinary estate payment",
                ));
            }
            let beneficiary = account(c, &o.beneficiary)?;
            let investor = c
                .investors
                .iter()
                .find(|i| i.actor == beneficiary.owner && p.investors.contains(&i.offer_id));
            for title in &o.property {
                if o.payer == o.beneficiary
                    || title.account != o.beneficiary
                    || title.registered_at != n.at
                    || title.domain != beneficiary.domain
                {
                    return Err(invalid("registration account/time mismatch"));
                }
                let source_registration = transfer_title(&mut s.snapshot, &o.payer, title)?;
                if let Some(i) = investor {
                    let lock = title.lockup.as_ref().ok_or_else(|| {
                        invalid("investor registration lacks transfer/indirect-management lock")
                    })?;
                    let minted = title.interval.lot_id
                        == tag("capitalization", &p.capitalization.id)
                        && title.security == p.capitalization.security;
                    if lock.control != i.control
                        || lock.commercial_role != i.role
                        || lock.contractual_months < i.contractual_lock_months
                        || !lock.is_reorg_investor
                        || minted
                            && (lock.original_shares
                                || lock.acquired_at < source_registration
                                || lock.acquired_at > title.registered_at)
                    {
                        return Err(invalid("investor lock terms mismatch"));
                    }
                }
            }
            move_cash(
                &mut s.snapshot,
                &o.payer,
                &o.beneficiary,
                whole(&o.cash_fen)?,
            )?;
            if let Some(root) = &o.root {
                let r = s
                    .snapshot
                    .roots
                    .get(root)
                    .ok_or_else(|| invalid("unknown root"))?;
                if account(c, &o.beneficiary)?.owner != r.creditor
                    || !same(&o.satisfaction_credit_fen, &o.cash_fen)? && o.property.is_empty()
                {
                    return Err(invalid("unfunded/nonphysical debt credit"));
                }
                perform_credit(&mut s.snapshot, root, &o.satisfaction_credit_fen, None)?;
                let r = s
                    .snapshot
                    .roots
                    .get_mut(root)
                    .ok_or_else(|| invalid("missing root"))?;
                if o.retired_bond_units > 0 {
                    let series = r
                        .bond_series
                        .as_ref()
                        .ok_or_else(|| invalid("retirement without series"))?;
                    r.outstanding_bond_units = r
                        .outstanding_bond_units
                        .checked_sub(o.retired_bond_units)
                        .ok_or_else(v11_numeric)?;
                    let retired = s
                        .snapshot
                        .retired_bond_units
                        .entry(series.clone())
                        .or_default();
                    *retired = retired
                        .checked_add(o.retired_bond_units)
                        .ok_or_else(v11_numeric)?;
                }
            } else if o.satisfaction_credit_fen.numerator > 0 || o.retired_bond_units > 0 {
                return Err(invalid("debt credit without root"));
            }
            s.snapshot.performed.insert(obligation_id.clone());
            s.snapshot.phase = ListedReorgPhaseV16::Performing;
        }
        ListedReorgActionV16::PayGuarantee { guarantee_id, fen } => {
            let g = s
                .snapshot
                .guarantees
                .get(guarantee_id)
                .cloned()
                .ok_or_else(|| invalid("unknown guarantee"))?;
            if actor != &g.guarantor
                || !n.cash_open
                || fen.numerator == 0
                || g.actual_paid_fen
                    .plus(fen)?
                    .checked_cmp(&g.lifetime_cap_fen)?
                    .is_gt()
            {
                return Err(unavailable("guarantee authority/lifetime cap"));
            }
            let root = s
                .snapshot
                .roots
                .get(&g.root)
                .ok_or_else(|| invalid("missing root"))?;
            let received = root
                .guarantee_receipts_fen
                .plus(&root.estate_to_creditor_fen)?
                .plus(&root.other_creditor_recovery_fen)?
                .minus(&root.refunded_to_guarantors_fen)?;
            let owed = root
                .principal_fen
                .plus(&root.accepted_interest_fen)?
                .minus(&received)?;
            if fen.checked_cmp(&owed)?.is_gt() {
                return Err(unavailable("creditor aggregate recovery cap"));
            }
            let to = creditor_account(c, &root.creditor)?;
            move_cash(&mut s.snapshot, &g.account, &to, whole(fen)?)?;
            let r = s
                .snapshot
                .roots
                .get_mut(&g.root)
                .ok_or_else(|| invalid("missing root"))?;
            if s.snapshot.phase != ListedReorgPhaseV16::Completed {
                r.creditor_remaining_fen = r.creditor_remaining_fen.minus(fen)?;
                let slice = r.guarantor_slices_fen.entry(g.id.clone()).or_insert(zero());
                *slice = slice.plus(fen)?;
            } else if g.recourse_survives_completion {
                return Err(unsupported(
                    "post-completion surviving recourse needs its resolved debtor treatment",
                ));
            }
            r.guarantee_receipts_fen = r.guarantee_receipts_fen.plus(fen)?;
            s.snapshot
                .guarantees
                .get_mut(guarantee_id)
                .ok_or_else(|| invalid("missing guarantee"))?
                .actual_paid_fen = g.actual_paid_fen.plus(fen)?;
        }
        ListedReorgActionV16::RedeemCollateral {
            collateral_id,
            payer,
        } => {
            let col = c
                .collateral
                .iter()
                .find(|x| &x.id == collateral_id)
                .ok_or_else(|| invalid("unknown collateral"))?;
            let root = s
                .snapshot
                .roots
                .get(&col.root)
                .cloned()
                .ok_or_else(|| invalid("missing collateral root"))?;
            if actor != &account(c, payer)?.owner
                || !n.cash_open
                || !n.securities_open
                || !s.processed.insert(tag("released", collateral_id))
            {
                return Err(unavailable(
                    "collateral redemption authority/replay/session",
                ));
            }
            let q = &col.redemption_fen;
            if q.checked_cmp(&col.protected_fen)?.is_lt()
                || q.checked_cmp(&root.creditor_remaining_fen)?.is_gt()
            {
                return Err(unavailable("redemption protection/cap"));
            }
            let to = creditor_account(c, &root.creditor)?;
            move_cash(&mut s.snapshot, payer, &to, whole(q)?)?;
            if account(c, payer)?.domain == ListedReorgDomainV16::Estate(root.debtor.clone()) {
                perform_credit(&mut s.snapshot, &root.id, q, None)?;
            } else {
                let r = s
                    .snapshot
                    .roots
                    .get_mut(&root.id)
                    .ok_or_else(|| invalid("missing root"))?;
                r.creditor_remaining_fen = r.creditor_remaining_fen.minus(q)?;
                r.nonrecourse_satisfaction_fen = r.nonrecourse_satisfaction_fen.plus(q)?;
                r.other_creditor_recovery_fen = r.other_creditor_recovery_fen.plus(q)?;
            }
            for (security, part) in &col.property {
                let old = s
                    .snapshot
                    .property
                    .iter()
                    .find(|p| {
                        p.security == *security
                            && p.interval.lot_id == part.lot_id
                            && p.interval.start <= part.start
                            && p.interval.end >= part.end
                    })
                    .cloned()
                    .ok_or_else(|| invalid("missing collateral title"))?;
                let target = ListedReorgPropertyV16 {
                    interval: part.clone(),
                    account: col.release_recipient.clone(),
                    domain: account(c, &col.release_recipient)?.domain.clone(),
                    registered_at: n.at.clone(),
                    ..old.clone()
                };
                transfer_title(&mut s.snapshot, &old.account, &target)?;
            }
        }
        ListedReorgActionV16::Enforce {
            enforcement_id,
            fen,
        } => {
            let e = c
                .enforcement
                .iter()
                .find(|e| &e.id == enforcement_id)
                .ok_or_else(|| invalid("unknown enforcement"))?;
            let col = c
                .collateral
                .iter()
                .find(|x| x.id == e.collateral_id && x.root == e.root)
                .ok_or_else(|| invalid("enforcement collateral/root mismatch"))?;
            let trust = c
                .trusts
                .iter()
                .find(|t| t.id == e.trust_id)
                .ok_or_else(|| invalid("unknown trust"))?;
            nonempty(&e.authority_source)?;
            if actor != &trust.trustee
                || !n.cash_open
                || n.at < e.from
                || n.at > e.through
                || fen.checked_cmp(&e.maximum_fen)?.is_gt()
                || e.property != col.property
                || !s.processed.insert(tag("enforcement", enforcement_id))
            {
                return Err(unavailable("enforcement scope/time/amount/replay"));
            }
            if !matches!(
                trust.status,
                ListedReorgTrustStatusV16::EffectiveRegistered
                    | ListedReorgTrustStatusV16::EffectiveRegistrationNotRequired
            ) {
                return Err(unsupported(
                    "unresolved trust status is not estate inclusion",
                ));
            }
            let paid = s
                .enforced_fen
                .get(&col.id)
                .cloned()
                .unwrap_or(zero())
                .plus(fen)?;
            if paid.checked_cmp(&col.protected_fen)?.is_gt()
                || col.perfected_at > n.at
                || trust.effective_at > n.at
                || e.property.iter().any(|(security, interval)| {
                    !s.snapshot.property.iter().any(|p| {
                        p.security == *security
                            && p.account == trust.account
                            && p.interval.lot_id == interval.lot_id
                            && p.interval.start <= interval.start
                            && p.interval.end >= interval.end
                    })
                })
            {
                return Err(invalid(
                    "enforcement exceeds perfected trust property/aggregate collateral cap",
                ));
            }
            s.enforced_fen.insert(col.id.clone(), paid);
            let r = s
                .snapshot
                .roots
                .get(&e.root)
                .cloned()
                .ok_or_else(|| invalid("missing root"))?;
            let to = creditor_account(c, &r.creditor)?;
            move_cash(&mut s.snapshot, &trust.account, &to, whole(fen)?)?;
            let r = s
                .snapshot
                .roots
                .get_mut(&e.root)
                .ok_or_else(|| invalid("missing root"))?;
            r.creditor_remaining_fen = r.creditor_remaining_fen.minus(fen)?;
            r.nonrecourse_satisfaction_fen = r.nonrecourse_satisfaction_fen.plus(fen)?;
            r.other_creditor_recovery_fen = r.other_creditor_recovery_fen.plus(fen)?;
        }
        ListedReorgActionV16::RequestFailure { plan } => {
            if actor != &c.administrator
                || s.snapshot.selected_plan.as_ref() != Some(plan)
                || !matches!(
                    s.snapshot.phase,
                    ListedReorgPhaseV16::Confirmed | ListedReorgPhaseV16::Performing
                )
            {
                return Err(unavailable("failure request outside execution"));
            }
            if !c.obligations.iter().any(|o| {
                &o.plan == plan
                    && o.cure_through < n.at.date
                    && !s.snapshot.performed.contains(&o.id)
            }) {
                return Err(unavailable("no uncured mandatory obligation"));
            }
            s.processed.insert(tag("failure-request", &plan.0));
        }
        ListedReorgActionV16::Liquidate { pool_id } => {
            if actor != &c.administrator
                || !n.cash_open
                || !matches!(
                    s.snapshot.phase,
                    ListedReorgPhaseV16::FailedByCourt | ListedReorgPhaseV16::Liquidating
                )
            {
                return Err(unavailable("liquidation without effective court failure"));
            }
            let pool = n
                .pools
                .iter()
                .find(|p| &p.id == pool_id)
                .ok_or_else(|| invalid("unknown pool"))?;
            if !s.processed.insert(tag("pool", pool_id)) {
                return Err(unavailable("pool already distributed"));
            }
            liquidate(c, &mut s.snapshot, pool)?;
            s.snapshot.phase = ListedReorgPhaseV16::Liquidating;
        }
        ListedReorgActionV16::Complete => {
            if actor != &c.administrator
                || !matches!(
                    s.snapshot.phase,
                    ListedReorgPhaseV16::Confirmed | ListedReorgPhaseV16::Performing
                )
            {
                return Err(unavailable("completion requires confirmed performance"));
            }
            let p = plan(
                c,
                s.snapshot
                    .selected_plan
                    .as_ref()
                    .ok_or_else(|| invalid("missing plan"))?,
            )?;
            if !p
                .required_completion_conditions
                .is_subset(&s.snapshot.satisfied_conditions)
                || c.obligations
                    .iter()
                    .filter(|o| o.plan == p.id)
                    .any(|o| !s.snapshot.performed.contains(&o.id))
                || p.investors
                    .iter()
                    .any(|id| !s.processed.contains(&tag("fund", id)))
                || (minted(&p.capitalization)? > 0
                    && !s
                        .processed
                        .contains(&tag("capitalization", &p.capitalization.id)))
            {
                return Err(unavailable("unperformed completion conditions"));
            }
            let actual_credit = sum(p.treatments.iter().map(|t| &t.share_credit_fen))?;
            let actual_cash = settled_subscriptions(c, &s.snapshot, p)?;
            if !same(&actual_credit, &p.ex_rights.actual_debt_offset_fen)?
                || !same(&actual_cash, &p.ex_rights.actual_issuer_subscription_fen)?
            {
                return Err(invalid(
                    "ex-rights numerator differs from actual stock credit/subscription",
                ));
            }
            for t in &p.treatments {
                let r = s
                    .snapshot
                    .roots
                    .get_mut(&t.root)
                    .ok_or_else(|| invalid("missing root"))?;
                // Debtor discharge does not change guarantees or their lifetime recovery caps.
                if r.guarantor_slices_fen.values().any(|q| q.numerator > 0)
                    && t.conditional_reduction_fen.numerator > 0
                {
                    return Err(unsupported(
                        "completion with outstanding recourse requires resolved successor treatment",
                    ));
                }
                r.creditor_remaining_fen = r
                    .creditor_remaining_fen
                    .minus(&t.conditional_reduction_fen)?;
                r.effective_discharge_fen = r
                    .effective_discharge_fen
                    .plus(&t.conditional_reduction_fen)?;
            }
            if s.snapshot.roots.values().any(|r| {
                r.outstanding_bond_units > 0
                    && r.creditor_remaining_fen.numerator == 0
                    && r.guarantor_slices_fen.values().all(|q| q.numerator == 0)
            }) {
                return Err(invalid("completed bond satisfaction lacks unit retirement"));
            }
            s.snapshot.phase = ListedReorgPhaseV16::Completed;
        }
    }
    Ok(())
}

fn rank(class: &ReorgClassV11) -> u8 {
    match class {
        ReorgClassV11::Secured(_) => 0,
        ReorgClassV11::Employee => 1,
        ReorgClassV11::NonVotingSocialInsurance | ReorgClassV11::Tax => 2,
        ReorgClassV11::Ordinary | ReorgClassV11::SmallOrdinary(_) => 3,
        ReorgClassV11::Equity => 4,
    }
}
fn liquidate(
    c: &W16K3bConfigV16,
    s: &mut ListedReorgSnapshotV16,
    p: &ListedReorgPoolV16,
) -> Result<(), CbPricingError> {
    if account(c, &p.source)?.domain != p.domain
        || p.domain != ListedReorgDomainV16::Estate(c.debtor.clone())
    {
        return Err(unsupported(
            "free estate liquidation cannot sweep trust/other estate cash",
        ));
    }
    let expected = s
        .roots
        .values()
        .filter(|r| r.debtor == c.debtor && r.class != ReorgClassV11::Equity)
        .map(|r| r.id.clone())
        .collect::<BTreeSet<_>>();
    let mut seen = BTreeSet::new();
    let mut last = None;
    for ids in &p.ordered_root_ranks {
        if ids.is_empty() {
            return Err(invalid("empty root rank"));
        }
        let mut current = None;
        for id in ids {
            let r = s
                .roots
                .get(id)
                .ok_or_else(|| invalid("unknown liquidation root"))?;
            if !seen.insert(id.clone()) || r.debtor != c.debtor {
                return Err(invalid("duplicate/cross-estate participation"));
            }
            let priority = rank(&r.class);
            if matches!(r.class, ReorgClassV11::Secured(_))
                && r.creditor_remaining_fen.numerator > 0
            {
                return Err(unsupported(
                    "resolve collateral and ordinary deficiency before free-estate liquidation",
                ));
            }
            if current.is_some_and(|x| x != priority) || last.is_some_and(|x| x >= priority) {
                return Err(invalid("noncanonical rank partition"));
            }
            current = Some(priority);
        }
        last = current;
    }
    if seen != expected {
        return Err(invalid("liquidation omits required root/rank"));
    }
    let mut budget = p.available_fen.min(
        *s.cash_fen
            .get(&p.source)
            .ok_or_else(|| invalid("missing pool cash"))?,
    );
    for ids in &p.ordered_root_ranks {
        let mut rows = Vec::new();
        let mut total = zero();
        for id in ids {
            let r = &s.roots[id];
            let owed = r
                .creditor_remaining_fen
                .plus(&sum(r.guarantor_slices_fen.values())?)?;
            if owed.numerator == 0 {
                continue;
            }
            let basis = r
                .root_participation_fen
                .minus(&r.nonrecourse_satisfaction_fen)?;
            if basis.numerator == 0 {
                return Err(invalid("live debt has zero root participation"));
            }
            rows.push((
                id.clone(),
                basis.clone(),
                r.same_estate_catchup_fen.clone(),
                div(&r.same_estate_catchup_fen, &basis)?,
            ));
            total = total.plus(&owed)?;
        }
        if rows.is_empty() {
            continue;
        }
        rows.sort_by(|a, b| {
            a.3.checked_cmp(&b.3)
                .expect("validated ratios")
                .then_with(|| a.0.cmp(&b.0))
        });
        let available = budget.min(total.floor()?);
        let mut basis = zero();
        let mut received = zero();
        let mut level = zero();
        for (i, row) in rows.iter().enumerate() {
            basis = basis.plus(&row.1)?;
            received = received.plus(&row.2)?;
            level = div(&ExactRatio::integer(available).plus(&received)?, &basis)?;
            if rows
                .get(i + 1)
                .is_none_or(|next| level.checked_cmp(&next.3).is_ok_and(|o| o.is_le()))
            {
                break;
            }
        }
        let mut targets = BTreeMap::new();
        for (id, b, r, _) in rows {
            let q = level.times(&b)?;
            targets.insert(
                id.0,
                if q.checked_cmp(&r)?.is_gt() {
                    q.minus(&r)?
                } else {
                    zero()
                },
            );
        }
        let (amounts, _) = super::exact_weight_apportionment(available, &targets)?;
        for (id, q) in amounts {
            if q == 0 {
                continue;
            }
            let key = ListedReorgRootIdV16(id);
            let r = s.roots[&key].clone();
            let q = q.min(
                r.creditor_remaining_fen
                    .plus(&sum(r.guarantor_slices_fen.values())?)?
                    .floor()?,
            );
            let mut left = q;
            let creditor = q.min(r.creditor_remaining_fen.floor()?);
            if creditor > 0 {
                let to = creditor_account(c, &r.creditor)?;
                move_cash(s, &p.source, &to, creditor)?;
                perform_credit(s, &key, &ExactRatio::integer(creditor), None)?;
                left -= creditor;
            }
            if left > 0 && s.roots[&key].creditor_remaining_fen.numerator == 0 {
                for (gid, slice) in r.guarantor_slices_fen {
                    let pay = left.min(slice.floor()?);
                    if pay > 0 {
                        let to = s.guarantees[&gid].account.clone();
                        move_cash(s, &p.source, &to, pay)?;
                        perform_credit(s, &key, &ExactRatio::integer(pay), Some(&gid))?;
                        left -= pay;
                    }
                }
            }
            budget = budget.checked_sub(q - left).ok_or_else(v11_numeric)?;
        }
        if ids.iter().any(|id| {
            s.roots[id].creditor_remaining_fen.numerator > 0
                || s.roots[id]
                    .guarantor_slices_fen
                    .values()
                    .any(|q| q.numerator > 0)
        }) {
            break;
        }
    }
    Ok(())
}

/// Authorized balanced apportionment: the signed compensation replaces, rather than
/// duplicates, the difference between exact debt satisfaction and whole cash paid.
pub fn listed_reorg_balanced_allocation_v16(
    budget: u128,
    demands: &BTreeMap<String, ExactRatio>,
) -> Result<super::ExactFenAllocationV15, CbPricingError> {
    let available = budget.min(sum(demands.values())?.floor()?);
    super::exact_weight_apportionment(available, demands)
}
fn validate_node(c: &W16K3bConfigV16, n: &ListedReorgNodeV16) -> Result<(), CbPricingError> {
    if (n.cash_open || n.securities_open) && !session(&c.calendar, n.at.date)? {
        return Err(invalid("settlement on closed exchange session"));
    }
    for stage in &n.stages {
        nonempty(&stage.actor.0)?;
        if stage.actions.is_empty() || stage.actions.len() > c.max_actions_per_stage {
            return Err(invalid("empty/oversized explicit menu"));
        }
        unique(stage.actions.iter().map(|a| a.0.as_str()))?;
    }
    unique(n.pools.iter().map(|p| p.id.as_str()))?;
    for q in n
        .security_prices_fen
        .values()
        .chain(n.total_equity_fen.values())
    {
        q.checked()?;
    }
    Ok(())
}
fn enter(
    c: &W16K3bConfigV16,
    s: &W16K3bStateV16,
    n: &ListedReorgNodeV16,
) -> Result<W16K3bStateV16, CbPricingError> {
    validate_listed_prereorg_v16(c, s)?;
    validate_node(c, n)?;
    if n.at < s.snapshot.at || (!s.history.is_empty() && n.at <= s.snapshot.at) {
        return Err(invalid("non-increasing event clock"));
    }
    let mut out = s.clone();
    out.snapshot.at = n.at.clone();
    out.history.push(HistoryStepV11::Arrive { node: n.index });
    for e in &n.events {
        if !matches!(e, ListedReorgPublicEventV16::Approval { .. }) {
            process_event(c, &mut out, n.cash_open, e)?;
        }
    }
    validate_listed_prereorg_v16(c, &out)?;
    Ok(out)
}
fn choose(
    c: &W16K3bConfigV16,
    s: &W16K3bStateV16,
    n: &ListedReorgNodeV16,
    k: usize,
    a: usize,
) -> Result<W16K3bStateV16, CbPricingError> {
    let stage = n.stages.get(k).ok_or_else(|| invalid("unknown stage"))?;
    let (id, action) = stage
        .actions
        .get(a)
        .ok_or_else(|| invalid("unknown action"))?;
    let mut out = s.clone();
    act(c, &mut out, n, &stage.actor, action)?;
    out.history.push(HistoryStepV11::Choose {
        node: n.index,
        stage: k,
        actor: stage.actor.clone(),
        action_id: id.clone(),
    });
    validate_listed_prereorg_v16(c, &out)?;
    Ok(out)
}
fn finish(
    c: &W16K3bConfigV16,
    s: &W16K3bStateV16,
    n: &ListedReorgNodeV16,
) -> Result<W16K3bStateV16, CbPricingError> {
    let mut out = s.clone();
    for e in &n.events {
        if matches!(e, ListedReorgPublicEventV16::Approval { .. }) {
            process_event(c, &mut out, n.cash_open, e)?;
        }
    }
    validate_listed_prereorg_v16(c, &out)?;
    Ok(out)
}
pub fn advance_listed_prereorg_v16(
    c: &W16K3bConfigV16,
    s: &W16K3bStateV16,
    n: &ListedReorgNodeV16,
    choices: &[ListedReorgChoiceV16],
) -> Result<W16K3bTransitionV16, CbPricingError> {
    if choices.len() != n.stages.len()
        || choices
            .iter()
            .map(|x| x.stage)
            .collect::<BTreeSet<_>>()
            .len()
            != choices.len()
    {
        return Err(invalid("choose every stage exactly once"));
    }
    let mut out = enter(c, s, n)?;
    for k in 0..n.stages.len() {
        let choice = choices
            .iter()
            .find(|x| x.stage == k)
            .ok_or_else(|| invalid("missing explicit stage choice"))?;
        let index = n.stages[k]
            .actions
            .iter()
            .position(|(id, _)| id == &choice.action_id)
            .ok_or_else(|| invalid("choice outside explicit menu"))?;
        out = choose(c, &out, n, k, index)?;
    }
    out = finish(c, &out, n)?;
    let zero = ExactValueV11::from_fen(0)?;
    let shares = inventory(&out.snapshot.property)?
        .keys()
        .map(|id| (id.clone(), 0))
        .collect();
    let bonds = c
        .opening
        .bond_issued_units
        .keys()
        .map(|id| (id.clone(), 0))
        .collect();
    let roots = out
        .snapshot
        .roots
        .iter()
        .map(|(id, r)| Ok((id.clone(), root_residual(r)?)))
        .collect::<Result<_, CbPricingError>>()?;
    Ok(W16K3bTransitionV16 {
        state: out,
        currency_residual: zero.clone(),
        share_residual: shares,
        bond_residual: bonds,
        root_debt_residual_fen: roots,
        capital_residual_fen: zero.clone(),
        fractional_claim_residual_fen: zero,
    })
}
fn actors(c: &W16K3bConfigV16, nodes: &[ListedReorgNodeV16]) -> Vec<ActorIdV11> {
    let mut set = BTreeSet::from([c.court.clone(), c.administrator.clone()]);
    set.extend(c.opening.accounts.iter().map(|a| a.owner.clone()));
    set.extend(c.opening.roots.iter().map(|r| r.creditor.clone()));
    set.extend(c.opening.guarantees.iter().map(|g| g.guarantor.clone()));
    set.extend(c.investors.iter().map(|i| i.actor.clone()));
    for trust in &c.trusts {
        set.extend([trust.settlor.clone(), trust.trustee.clone()]);
        set.extend(trust.beneficiaries.keys().cloned());
    }
    set.extend(
        c.plans
            .iter()
            .flat_map(|p| p.voting_register.iter().map(|r| r.creditor.clone())),
    );
    set.extend(
        nodes
            .iter()
            .flat_map(|n| n.stages.iter().map(|s| s.actor.clone())),
    );
    set.extend(c.utility_owner_weights.keys().cloned());
    set.extend(
        c.utility_owner_weights
            .values()
            .flat_map(|m| m.keys().cloned()),
    );
    set.into_iter().collect()
}
fn add_owned(
    c: &W16K3bConfigV16,
    values: &mut V11Values,
    a: &ListedReorgAccountIdV16,
    q: &ExactValueV11,
) -> Result<(), CbPricingError> {
    let a = account(c, a)?;
    let owners = if let ListedReorgDomainV16::Trust(id) = &a.domain {
        c.trusts
            .iter()
            .find(|t| &t.id == id)
            .ok_or_else(|| invalid("missing beneficial trust ownership"))?
            .beneficiaries
            .clone()
    } else {
        BTreeMap::from([(a.owner.clone(), ExactRatio::integer(1))])
    };
    for (owner, weight) in owners {
        let old = values
            .get_mut(&owner)
            .ok_or_else(|| invalid("missing economic actor"))?;
        *old = old.checked_add(&q.scale(&weight)?)?;
    }
    Ok(())
}
struct ListedGame<'a> {
    cfg: &'a W16K3bConfigV16,
    initial: &'a W16K3bStateV16,
    nodes: &'a [ListedReorgNodeV16],
}
impl V11Game for ListedGame<'_> {
    crate::governance::impl_v11_game_header!(W16K3bStateV16);
    fn enter(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        enter(self.cfg, s, &self.nodes[n])
    }
    fn action(
        &self,
        s: &Self::State,
        n: usize,
        k: usize,
        a: usize,
    ) -> Result<Self::State, CbPricingError> {
        choose(self.cfg, s, &self.nodes[n], k, a)
    }
    fn finish(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        finish(self.cfg, s, &self.nodes[n])
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        actors(self.cfg, self.nodes)
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        if self.nodes[n].index != n {
            return Err(invalid("node index differs from graph position"));
        }
        validate_node(self.cfg, &self.nodes[n])
    }
    fn terminal(&self, s: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        validate_listed_prereorg_v16(self.cfg, s)?;
        let node = &self.nodes[n];
        let expected = self.actors().into_iter().collect::<BTreeSet<_>>();
        if matches!(
            s.snapshot.phase,
            ListedReorgPhaseV16::Confirmed | ListedReorgPhaseV16::Performing
        ) {
            let id = s
                .snapshot
                .selected_plan
                .as_ref()
                .ok_or_else(|| invalid("execution lacks selected plan"))?;
            if self.cfg.obligations.iter().any(|o| {
                &o.plan == id
                    && o.cure_through < node.at.date
                    && !s.snapshot.performed.contains(&o.id)
            }) || self.cfg.investors.iter().any(|i| {
                plan(self.cfg, id).is_ok_and(|p| p.investors.contains(&i.offer_id))
                    && i.funding_due < node.at
                    && !s.processed.contains(&tag("fund", &i.offer_id))
            }) {
                return Err(unsupported(
                    "a continuation cannot cure an unfunded mandatory obligation",
                ));
            }
        }
        if let Some(map) = &node.exact_continuation_fen {
            let values = map
                .get(&s.history)
                .ok_or_else(|| unsupported("continuation lacks complete terminal history"))?;
            if values.keys().cloned().collect::<BTreeSet<_>>() != expected {
                return Err(invalid(
                    "continuation actor set differs from complete economic union",
                ));
            }
            for q in values.values() {
                ExactValueV11::new(q.numerator, q.denominator)?;
            }
            return Ok(values.clone());
        }
        if !matches!(
            s.snapshot.phase,
            ListedReorgPhaseV16::Completed
                | ListedReorgPhaseV16::PreReorgEnded
                | ListedReorgPhaseV16::Liquidating
        ) && (!s.snapshot.roots.is_empty() || s.snapshot.selected_plan.is_some())
        {
            return Err(unsupported(
                "unresolved execution requires exact history-specific continuation",
            ));
        }
        if s.snapshot.roots.values().any(|r| {
            r.creditor_remaining_fen.numerator > 0
                || r.guarantor_slices_fen.values().any(|q| q.numerator > 0)
        }) {
            return Err(unsupported(
                "unvalued debt/recourse tail requires continuation",
            ));
        }
        for g in s.snapshot.guarantees.values() {
            let r = &s.snapshot.roots[&g.root];
            if g.actual_paid_fen.checked_cmp(&g.lifetime_cap_fen)?.is_lt()
                && r.guarantee_receipts_fen
                    .plus(&r.estate_to_creditor_fen)?
                    .plus(&r.other_creditor_recovery_fen)?
                    .checked_cmp(&r.principal_fen.plus(&r.accepted_interest_fen)?)?
                    .is_lt()
            {
                return Err(unsupported(
                    "surviving co-obligor rights require continuation",
                ));
            }
        }
        let mut values = expected
            .into_iter()
            .map(|a| Ok((a, ExactValueV11::from_fen(0)?)))
            .collect::<Result<V11Values, CbPricingError>>()?;
        for (a, q) in &s.snapshot.cash_fen {
            add_owned(self.cfg, &mut values, a, &ExactValueV11::from_fen(*q)?)?;
        }
        for ((payer, owner, _), q) in &s.snapshot.fractional_claims {
            add_owned(self.cfg, &mut values, owner, q)?;
            add_owned(
                self.cfg,
                &mut values,
                payer,
                &ExactValueV11::from_fen(0)?.checked_sub(q)?,
            )?;
        }
        for p in &s.snapshot.property {
            let price = node
                .security_prices_fen
                .get(&p.security)
                .ok_or_else(|| unsupported("missing per-security economic price"))?;
            add_owned(
                self.cfg,
                &mut values,
                &p.account,
                &ExactValueV11::from_fen(quantity(&p.interval)?)?.scale(price)?,
            )?;
        }
        // Aggregate marks are consistency checks, never a second valuation of registered stock.
        if let Some(id) = &s.snapshot.selected_plan {
            let p = plan(self.cfg, id)?;
            if let Some(total) = node.total_equity_fen.get(&self.cfg.debtor) {
                let price = node
                    .security_prices_fen
                    .get(&p.capitalization.security)
                    .ok_or_else(|| {
                        unsupported("aggregate equity needs per-security reconciliation")
                    })?;
                let supply = u128::from(p.capitalization.pre_mint_shares)
                    + u128::from(
                        *s.snapshot
                            .minted_shares
                            .get(&p.capitalization.security)
                            .unwrap_or(&0),
                    );
                if !same(total, &price.times(&ExactRatio::integer(supply))?)? {
                    return Err(invalid("inconsistent aggregate/per-security equity marks"));
                }
            }
        }
        let wealth = values.clone();
        for (actor, weights) in &self.cfg.utility_owner_weights {
            let mut utility = ExactValueV11::from_fen(0)?;
            for (owner, w) in weights {
                utility = utility.checked_add(
                    &wealth
                        .get(owner)
                        .ok_or_else(|| invalid("delegated owner omitted"))?
                        .scale(w)?,
                )?;
            }
            values.insert(actor.clone(), utility);
        }
        Ok(values)
    }
}
fn exact_limits(c: &W16K3bConfigV16) -> ExactVerifyConfigV11 {
    ExactVerifyConfigV11 {
        scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
        epsilon_fen: zero(),
        ..c.limits.clone()
    }
}
fn checked_certificate(
    certificate: &ExactCertificateV11,
    expected: &[ActorIdV11],
) -> Result<Option<ExactRatio>, CbPricingError> {
    if !matches!(certificate.coverage, ExactCoverageV11::Complete) {
        return Ok(None);
    }
    if certificate.scope != CertificateScopeV11::RootAndEveryFeasibleSubgame
        || certificate
            .actors
            .iter()
            .map(|r| r.actor.clone())
            .collect::<Vec<_>>()
            != expected
    {
        return Err(invalid("certificate actor/scope closure failed"));
    }
    let mut max = zero();
    for row in &certificate.actors {
        for gain in [&row.root_gain_fen, &row.max_subgame_gain_fen] {
            if gain.checked_cmp(&max)?.is_gt() {
                max = gain.checked()?;
            }
        }
    }
    Ok(Some(max))
}
pub fn solve_listed_prereorg_game_v16(
    c: &W16K3bConfigV16,
    initial: &W16K3bStateV16,
    nodes: &[ListedReorgNodeV16],
) -> Result<ExactGameResultV11, CbPricingError> {
    validate_listed_prereorg_v16(c, initial)?;
    let game = ListedGame {
        cfg: c,
        initial,
        nodes,
    };
    let limits = exact_limits(c);
    let mut result = v11_solve(&game, &limits, c.max_actions_per_stage)?;
    let certificate = v11_verify(&game, &limits, c.max_actions_per_stage, &result.policy)?;
    if checked_certificate(&certificate, &game.actors())?.is_none_or(|g| g.numerator != 0)
        || certificate.epsilon_equilibrium != Some(true)
    {
        return Err(unsupported("not a complete exact all-subgame equilibrium"));
    }
    result.certificate = Some(certificate);
    Ok(result)
}
pub fn verify_listed_prereorg_deviation_v16(
    c: &W16K3bConfigV16,
    initial: &W16K3bStateV16,
    nodes: &[ListedReorgNodeV16],
    profile: &ExactProfileV11,
) -> Result<W16K3bDeviationReportV16, CbPricingError> {
    validate_listed_prereorg_v16(c, initial)?;
    let game = ListedGame {
        cfg: c,
        initial,
        nodes,
    };
    let limits = exact_limits(c);
    let certificate = v11_verify(&game, &limits, c.max_actions_per_stage, profile)?;
    if matches!(certificate.coverage, ExactCoverageV11::Complete) {
        let solved = v11_solve(&game, &limits, c.max_actions_per_stage)?;
        if profile.choices.keys().collect::<BTreeSet<_>>() != solved.policy.choices.keys().collect()
        {
            return Err(invalid(
                "profile has missing/extraneous feasible history keys",
            ));
        }
    }
    let max = checked_certificate(&certificate, &game.actors())?;
    Ok(W16K3bDeviationReportV16 {
        certificate,
        max_unilateral_deviation_fen: max,
    })
}

pub fn import_listed_prereorg_handoff_v16(
    c: &W16K3bConfigV16,
    legacy_cfg: &EbReorgHandoffConfigV14,
    legacy: &EbReorgHandoffStateV14,
    bindings: &ListedReorgLegacyBindingsV16,
) -> Result<W16K3bStateV16, CbPricingError> {
    // The import is an explicit opening/checkpoint reconciliation, never a reset to cfg.assets.
    if legacy_cfg.debtor_id != c.debtor.0
        || !matches!(
            legacy.phase,
            crate::EbReorgPhaseV14::PreAcceptance | crate::EbReorgPhaseV14::TransferReview
        )
    {
        return Err(unsupported(
            "native opening import cannot reset a formal acceptance/execution",
        ));
    }
    super::eb_reorg_handoff::validate_handoff(legacy_cfg, legacy)?;
    if legacy.pending_elections.iter().any(|e| {
        matches!(
            e.status,
            crate::EbTrustElectionStatusV13::Requested | crate::EbTrustElectionStatusV13::Reserved
        )
    }) {
        return Err(unsupported(
            "pending frozen EB election must settle before native import",
        ));
    }
    if !legacy.recourse.is_empty()
        || !legacy.equity_lots.is_empty()
        || !legacy.installments.is_empty()
        || legacy.contracts18.iter().any(|x| x.continued.is_none())
    {
        return Err(unsupported(
            "unmapped legacy recourse, execution title, promise or executory-contract tail",
        ));
    }
    let state = initialize_listed_prereorg_v16(c)?;
    if bindings.claims.len() != legacy.claims.len() || bindings.accounts.len() != legacy.cash.len()
    {
        return Err(invalid("incomplete legacy economic bindings"));
    }
    let mut roots = BTreeSet::new();
    let mut accounts = BTreeSet::new();
    for old in &legacy.claims {
        let id = bindings
            .claims
            .get(&old.claim_id)
            .ok_or_else(|| invalid("unmapped legacy claim"))?;
        let r = state
            .snapshot
            .roots
            .get(id)
            .ok_or_else(|| invalid("unmapped native root"))?;
        if !roots.insert(id) || r.creditor != old.creditor {
            return Err(invalid("duplicate/misowned legacy claim mapping"));
        }
        let expected = if bindings.original_face_receipt_epoch {
            old.admitted_fen.clone()
        } else {
            old.remaining_fen.clone()
        };
        if !same(&r.principal_fen.plus(&r.accepted_interest_fen)?, &expected)?
            || !same(&r.creditor_remaining_fen, &old.remaining_fen)?
        {
            return Err(invalid("legacy receipt epoch would subtract history twice"));
        }
    }
    for (old, balance) in &legacy.cash {
        let id = bindings
            .accounts
            .get(old)
            .ok_or_else(|| invalid("unmapped legacy account"))?;
        if !accounts.insert(id)
            || state.snapshot.cash_fen.get(id) != Some(&balance.fen)
            || balance.residual_claim_fen.numerator != 0
        {
            return Err(unsupported(
                "legacy cash/fractional mapping is not lossless",
            ));
        }
    }
    let mut mapped = Vec::new();
    for p in &legacy.property {
        let native = state
            .snapshot
            .property
            .iter()
            .find(|q| {
                q.interval == p.property
                    && account(c, &q.account).is_ok_and(|a| a.owner == p.residual_beneficiary)
            })
            .ok_or_else(|| invalid("legacy physical title/beneficiary not mapped"))?;
        if !bindings
            .securities
            .values()
            .any(|id| id == &native.security)
        {
            return Err(invalid("unmapped legacy security"));
        }
        mapped.push(native.clone());
    }
    if inventory(&mapped)? != inventory(&state.snapshot.property)?
        || legacy.securities.iter().any(|s| !s.property.is_empty())
    {
        return Err(unsupported(
            "legacy pledge overlays require explicit native collateral reconciliation",
        ));
    }
    Ok(state)
}

pub fn try_export_listed_prereorg_execution_v12(
    c: &W16K3bConfigV16,
    state: &W16K3bStateV16,
    target: &ReorgExecutionExtendedConfigV12,
    bindings: &ListedReorgLegacyBindingsV16,
) -> Result<ReorgExecutionExtendedStateV12, CbPricingError> {
    validate_listed_prereorg_v16(c, state)?;
    if !state.snapshot.fractional_claims.is_empty()
        || !state.snapshot.guarantees.is_empty()
        || !c.collateral.is_empty()
    {
        return Err(unsupported(
            "V12 export needs exact fractional/guarantee/security mapping",
        ));
    }
    let id = state
        .snapshot
        .selected_plan
        .as_ref()
        .ok_or_else(|| invalid("export lacks selected plan"))?;
    if id.0 != target.base.confirmed_plan_id
        || !matches!(
            state.snapshot.phase,
            ListedReorgPhaseV16::Confirmed
                | ListedReorgPhaseV16::Performing
                | ListedReorgPhaseV16::Completed
        )
    {
        return Err(invalid("export lacks matching confirmed execution"));
    }
    if !state.snapshot.performed.is_empty()
        || state.snapshot.phase != ListedReorgPhaseV16::Confirmed
    {
        return Err(unsupported(
            "post-performance export needs mapped V12 performance/source decomposition",
        ));
    }
    let selected = plan(c, id)?;
    if minted(&selected.capitalization)?
        != *state
            .snapshot
            .minted_shares
            .get(&selected.capitalization.security)
            .unwrap_or(&0)
    {
        return Err(unsupported(
            "pending native capitalization cannot be dropped at V12 handoff",
        ));
    }
    let mut mapped = BTreeSet::new();
    for property in &state.snapshot.property {
        let key = (
            property.security.clone(),
            property.interval.lot_id.clone(),
            property.interval.start,
            property.interval.end,
        );
        let asset = bindings
            .interval_to_asset
            .get(&key)
            .ok_or_else(|| invalid("unmapped physical interval/lock"))?;
        if !mapped.insert(asset.clone()) {
            return Err(invalid("duplicate interval-to-asset mapping"));
        }
        if let Some(lot) = target.base.equity_lots.iter().find(|l| &l.lot_id == asset) {
            if property.security != selected.capitalization.security
                || lot.owner != account(c, &property.account)?.owner
                || u128::from(lot.units) != quantity(&property.interval)?
                || lot.registration_at != property.registered_at
                || lot.transferable_from != property.transferable_from
                || !lot.registered
                || !lot.retained
            {
                return Err(unsupported(
                    "target retained title/beneficiary/registration differs",
                ));
            }
        } else if let Some(asset) = target.base.assets.iter().find(|x| &x.asset_id == asset) {
            let domain = match &property.domain {
                ListedReorgDomainV16::Estate(id) => {
                    crate::PropertyDomainV11::DebtorEstate(id.0.clone())
                }
                ListedReorgDomainV16::Trust(id) => crate::PropertyDomainV11::EbTrust(id.clone()),
                _ => {
                    return Err(unsupported(
                        "delivered title is not an unrealized estate asset",
                    ));
                }
            };
            if asset.domain != domain
                || asset.residual_owner != account(c, &property.account)?.owner
                || asset.realized
                || property.lockup.is_some()
            {
                return Err(unsupported("target asset title/domain/lock mismatch"));
            }
        } else {
            return Err(invalid("mapped physical asset missing from V12 target"));
        }
    }
    if mapped
        != target
            .base
            .assets
            .iter()
            .map(|a| a.asset_id.clone())
            .chain(target.base.equity_lots.iter().map(|l| l.lot_id.clone()))
            .collect()
    {
        return Err(invalid("target would fabricate unmapped title"));
    }
    let mut base = target.base.base.initial.clone();
    base.selected_plan_id = Some(id.0.clone());
    base.confirmed_plan_id = Some(id.0.clone());
    base.phase = crate::ReorgPhaseV11::CourtDecision;
    base.last_processed = Some(state.snapshot.at.clone());
    base.actor_cash_fen.clear();
    base.domain_cash_fen.clear();
    base.investment_escrow_fen.clear();
    for (old, native) in &bindings.accounts {
        let q = *state
            .snapshot
            .cash_fen
            .get(native)
            .ok_or_else(|| invalid("unknown mapped cash"))?;
        match old {
            EbReorgAccountV14::Actor(a) => {
                if account(c, native)?.owner != *a
                    || account(c, native)?.domain != ListedReorgDomainV16::Actor(a.clone())
                {
                    return Err(invalid("export actor cash ownership mismatch"));
                }
                base.actor_cash_fen.insert(a.clone(), q);
            }
            EbReorgAccountV14::Estate(d) => {
                if account(c, native)?.domain
                    != ListedReorgDomainV16::Estate(ListedReorgDebtorIdV16(d.clone()))
                {
                    return Err(invalid("export estate cash domain mismatch"));
                }
                base.domain_cash_fen
                    .insert(crate::PropertyDomainV11::DebtorEstate(d.clone()), q);
            }
            _ => {
                return Err(unsupported(
                    "cash kind/escrow mapping not representable by integral export",
                ));
            }
        }
    }
    if bindings.accounts.len() != state.snapshot.cash_fen.len()
        || bindings.accounts.values().collect::<BTreeSet<_>>()
            != state.snapshot.cash_fen.keys().collect()
    {
        return Err(invalid("cash mapping incomplete/noninjective"));
    }
    if bindings.claims.len() != state.snapshot.roots.len()
        || bindings.claims.values().collect::<BTreeSet<_>>()
            != state.snapshot.roots.keys().collect()
        || bindings.claims.keys().collect::<BTreeSet<_>>()
            != base.claims.iter().map(|r| &r.claim_id).collect()
    {
        return Err(invalid("root-to-claim export mapping is not bijective"));
    }
    for old in &mut base.claims {
        let root = bindings
            .claims
            .get(&old.claim_id)
            .and_then(|id| state.snapshot.roots.get(id))
            .ok_or_else(|| invalid("unmapped export root"))?;
        if whole(&root.principal_fen.plus(&root.accepted_interest_fen)?)? != old.admitted_fen
            || old.creditor != root.creditor
            || old.debtor_id != root.debtor.0
            || old.class != root.class
            || root.nonrecourse_satisfaction_fen.numerator > 0
            || root.effective_discharge_fen.numerator > 0
        {
            return Err(unsupported(
                "target V12 root baseline/performance mapping differs",
            ));
        }
        old.prior_recovered_fen = whole(&root.debtor_performed_fen)?;
    }
    let mut out = crate::import_confirmed_reorg_execution_state_extended_v12(target, &base)?;
    out.execution.performed = state.snapshot.performed.clone();
    out.execution.last_at = Some(state.snapshot.at.clone());
    super::reorg_execution::validate_extended(target, &out)?;
    Ok(out)
}

pub type ListedPrereorgConfig = W16K3bConfigV16;
pub type ListedPrereorgState = W16K3bStateV16;
pub type ListedPrereorgTransition = W16K3bTransitionV16;
pub type ListedPrereorgDeviationReport = W16K3bDeviationReportV16;
pub type ListedReorgNode = ListedReorgNodeV16;
pub type ListedReorgStage = ListedReorgStageV16;
pub type ListedReorgChoice = ListedReorgChoiceV16;
pub type ListedReorgAction = ListedReorgActionV16;
pub type ListedReorgSnapshot = ListedReorgSnapshotV16;

pub use self::advance_listed_prereorg_v16 as advance_listed_prereorg;
pub use self::import_listed_prereorg_handoff_v16 as import_listed_prereorg_handoff;
pub use self::initialize_listed_prereorg_v16 as initialize_listed_prereorg;
pub use self::solve_listed_prereorg_game_v16 as solve_listed_prereorg_game;
pub use self::try_export_listed_prereorg_execution_v12 as try_export_listed_prereorg_execution;
pub use self::validate_listed_prereorg_v16 as validate_listed_prereorg;
pub use self::verify_listed_prereorg_deviation_v16 as verify_listed_prereorg_deviation;
