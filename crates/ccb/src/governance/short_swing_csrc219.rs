//! Securities Law Art. 44 and CSRC Announcement〔2026〕No. 4 short-swing ledger.
//! Note: CSRC Order 219 `[2023]` governs futures exchanges rather than short-swing
//! disgorgement; the `csrc219` module suffix is retained for API compatibility, and
//! `HypotheticalCrossSecurity` models counterfactual cross-security pairing.
//!
//! [Official provisions](https://www.csrc.gov.cn/csrc/c101954/c7618648/content.shtml)
//! apply from 2026-04-07. Inputs are resolved legal facts, not legal advice.
//! Price-priority pairing is the explicitly supplied calculation convention;
//! Announcement 4 does not itself prescribe a universal recovery formula.
//! Exact certificates cover finite public histories, menus and supplied utilities,
//! not private information, coalitions or an unmodeled continuation.
use super::{
    CertificateScopeV11, ExactCoverageV11, HistoryStepV11, V11Game, V11Values, inst_action,
    v11_numeric, v11_solve, v11_verify,
};
use crate::{
    ActorIdV11, CbPricingError, ChinaExchangeCalendar, Date, ExactCertificateV11, ExactEdgeV11,
    ExactGameResultV11, ExactProfileV11, ExactRatio, ExactValueV11, ExactVerifyConfigV11,
    HistoryV11, InstitutionalInstant,
};
use std::collections::{BTreeMap, BTreeSet};

macro_rules! ss_ids {
    ($($name:ident),+ $(,)?) => {$(
        #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
        pub struct $name(pub String);
    )+};
}
ss_ids!(
    ShortSwingAccountIdV16,
    ShortSwingSecurityIdV16,
    ShortSwingProductIdV16,
    ShortSwingSubjectIdV16,
    ShortSwingTradeIdV16,
    ShortSwingRecoveryIdV16,
    ShortSwingMeetingIdV16
);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchingProfileV16 {
    PrcSameVariety,
    HypotheticalCrossSecurity,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ShortSwingCurrencyV16 {
    CnyFen,
    HkdCent,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ShortSwingVarietyV16 {
    Stock,
    DepositaryReceipt,
    ConvertibleBond,
    ExchangeableBond,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ShortSwingSideV16 {
    Buy,
    Sell,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShortSwingPairingV16 {
    FeasibleHighSellLowBuy,
    Fifo,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShortSwingArticle6V16 {
    PreferredConversion,
    EbExchangeRedemptionPut,
    CbConversionRedemptionPut,
    EtfAndExactIndexTracking,
    NonTradingTransfer,
    GratuitousStateTransfer,
    EquityIncentive,
    StandbyUnderwriting,
    CompliantMarketMaking,
    OrderedRepurchaseArt24,
    ViolationBuyback,
    FinancialStability,
    OtherCsrc,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShortSwingProductKindV16 {
    SocialPensionAnnuityInsurance,
    PublicSecuritiesFund,
    CollectivePrivateAssetManagement,
    PrivateSecuritiesFund,
    QfiiRqfiiPublicFund,
    NorthboundPublicFund,
    NonQualifying,
}
#[derive(Clone, Debug)]
pub struct ShortSwingWindowV16 {
    pub legal_basis: String,
    pub inclusive_corresponding_day: bool,
    pub holiday_extensions: BTreeMap<Date, Date>,
}
#[derive(Clone, Debug)]
pub struct ShortSwingProductV16 {
    pub id: ShortSwingProductIdV16,
    pub kind: ShortSwingProductKindV16,
    pub valid_from: InstitutionalInstant,
    pub valid_through: InstitutionalInstant,
    pub manager: ActorIdV11,
    pub controller: ActorIdV11,
    pub separate_lawful_account: bool,
    pub independently_operated: bool,
    pub unified_decision: bool,
    pub common_actual_control: bool,
    pub conflicts_or_violations: bool,
    pub qualification_source: String,
}
#[derive(Clone, Debug)]
pub struct ShortSwingAccountV16 {
    pub id: ShortSwingAccountIdV16,
    pub beneficial_owner: ActorIdV11,
    pub decision_actor: ActorIdV11,
    pub registered_holder: ActorIdV11,
    pub product: Option<ShortSwingProductIdV16>,
    pub nominee_only: bool,
}
#[derive(Clone, Debug)]
pub struct ShortSwingAttributionV16 {
    pub account: ShortSwingAccountIdV16,
    pub issuer: ActorIdV11,
    pub subject: ShortSwingSubjectIdV16,
    pub valid_from: InstitutionalInstant,
    pub valid_through: InstitutionalInstant,
    pub authority_source: String,
    pub foreign_investor_id: Option<String>,
    pub product_ring_fence: bool,
}
#[derive(Clone, Debug)]
pub struct ShortSwingIdentityV16 {
    pub subject: ShortSwingSubjectIdV16,
    pub issuer: ActorIdV11,
    pub valid_from: InstitutionalInstant,
    pub valid_through: InstitutionalInstant,
    pub insider: bool,
    pub external_registered_shares: u64,
    pub source: String,
}
#[derive(Clone, Debug)]
pub struct ShortSwingIssuerV16 {
    pub issuer: ActorIdV11,
    pub board: ActorIdV11,
    pub cash_account: ShortSwingAccountIdV16,
    pub opening_issued_shares: u64,
}
#[derive(Clone, Debug)]
pub struct ShortSwingSecurityV16 {
    pub id: ShortSwingSecurityIdV16,
    pub obligor: ActorIdV11,
    pub art44_issuer: ActorIdV11,
    pub underlying: Option<ShortSwingSecurityIdV16>,
    pub variety: ShortSwingVarietyV16,
    pub currency: ShortSwingCurrencyV16,
    pub comparable_unit_basis: String,
    pub opening_units: u64,
    pub bond_terms: Option<ShortSwingBondTermsV16>,
}
#[derive(Clone, Debug)]
pub struct ShortSwingBondTermsV16 {
    pub principal_per_unit: ExactRatio,
    pub opening_strike: ExactRatio,
    pub issue_end: Date,
    pub conversion_from: InstitutionalInstant,
    pub conversion_through: InstitutionalInstant,
    pub issuer_account: ShortSwingAccountIdV16,
    pub exchange_source_account: Option<ShortSwingAccountIdV16>,
    pub delivery_schedule: BTreeMap<InstitutionalInstant, (InstitutionalInstant, Date)>,
    pub put_schedule: BTreeMap<InstitutionalInstant, (ExactRatio, InstitutionalInstant)>,
}
#[derive(Clone, Debug)]
pub struct ShortSwingExclusionV16 {
    pub clause: ShortSwingArticle6V16,
    pub underlying_event_id: String,
    pub factual_basis: String,
    pub anti_abuse_exception_applies: bool,
}
#[derive(Clone, Debug)]
pub struct ShortSwingTradeV16 {
    pub id: ShortSwingTradeIdV16,
    pub account: ShortSwingAccountIdV16,
    pub counterparty: ShortSwingAccountIdV16,
    pub security: ShortSwingSecurityIdV16,
    pub side: ShortSwingSideV16,
    pub executed_at: InstitutionalInstant,
    pub registered_at: InstitutionalInstant,
    pub native_units: u64,
    pub consideration_minor: ExactRatio,
    pub currency: ShortSwingCurrencyV16,
    pub subject: ShortSwingSubjectIdV16,
    pub covered_at_registration: bool,
    pub same_variety_units_per_native: ExactRatio,
    pub frozen_share_equivalents_per_native: ExactRatio,
    pub comparison_fen_per_minor: ExactRatio,
    pub price_includes_accrual: bool,
    pub exclusion: Option<ShortSwingExclusionV16>,
}
#[derive(Clone, Debug)]
pub struct ShortSwingOfferV16 {
    pub offer_id: String,
    pub decision_actor: ActorIdV11,
    pub account: ShortSwingAccountIdV16,
    pub counterparty: ShortSwingAccountIdV16,
    pub security: ShortSwingSecurityIdV16,
    pub side: ShortSwingSideV16,
    pub units: u64,
    pub consideration_minor: ExactRatio,
    pub at: InstitutionalInstant,
    pub register_at: InstitutionalInstant,
    pub sale_from: Date,
    pub binding_counterparty_authority: String,
    pub same_variety_units_per_native: ExactRatio,
    pub frozen_share_equivalents_per_native: ExactRatio,
    pub comparison_fen_per_minor: ExactRatio,
    pub price_includes_accrual: bool,
}
#[derive(Clone, Debug)]
pub struct ShortSwingCashFlowV16 {
    pub id: String,
    pub from: ShortSwingAccountIdV16,
    pub to: ShortSwingAccountIdV16,
    pub currency: ShortSwingCurrencyV16,
    pub amount: ExactRatio,
    pub record_at: Option<InstitutionalInstant>,
    pub pay_at: InstitutionalInstant,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShortSwingEarningsKindV16 {
    DeductibleCost,
    IncludedFruit,
    RecoveryInterest,
}
#[derive(Clone, Debug)]
pub struct ShortSwingEarningsV16 {
    pub flow_id: String,
    pub trade: ShortSwingTradeIdV16,
    pub kind: ShortSwingEarningsKindV16,
    pub fraction: ExactRatio,
    pub legal_basis: String,
}
#[derive(Clone, Debug)]
pub struct ShortSwingObservationV16 {
    pub date: Date,
    pub turnover_fen: ExactRatio,
    pub volume_shares: u64,
}
#[derive(Clone, Debug)]
pub struct ShortSwingResetV16 {
    pub id: ShortSwingMeetingIdV16,
    pub series: ShortSwingSecurityIdV16,
    pub record_at: InstitutionalInstant,
    pub recusal_at: InstitutionalInstant,
    pub instructions_through: InstitutionalInstant,
    pub decision_at: InstitutionalInstant,
    pub effective_at: InstitutionalInstant,
    pub proposed_strike: ExactRatio,
    pub preceding_sessions: Vec<ShortSwingObservationV16>,
    pub contractual_floor: ExactRatio,
    pub authority_source: String,
    pub voting_mandates: BTreeMap<ShortSwingAccountIdV16, ActorIdV11>,
}
#[derive(Clone, Debug)]
pub struct ShortSwingCallV16 {
    pub id: String,
    pub series: ShortSwingSecurityIdV16,
    pub announce_at: InstitutionalInstant,
    pub last_convert_at: InstitutionalInstant,
    pub waiver_through: InstitutionalInstant,
    pub pay_at: InstitutionalInstant,
    pub redemption_per_unit: ExactRatio,
    pub trigger_evidence: String,
    pub trigger_satisfied_at: InstitutionalInstant,
}
#[derive(Clone, Debug)]
pub struct ShortSwingRecoveryV16 {
    pub id: ShortSwingRecoveryIdV16,
    pub subject: ShortSwingSubjectIdV16,
    pub issuer: ActorIdV11,
    pub assessed_fen: ExactRatio,
    pub finalized_fen: ExactRatio,
    pub paid_fen: ExactRatio,
    pub outstanding_fen: ExactRatio,
    pub refund_fen: ExactRatio,
    pub obligor_accounts: BTreeSet<ShortSwingAccountIdV16>,
    pub demand_received_at: Option<InstitutionalInstant>,
    pub board_executed_at: Option<InstitutionalInstant>,
    pub shareholder_suit: Option<ActorIdV11>,
}
#[derive(Clone, Debug)]
pub struct ShortSwingJudgmentV16 {
    pub id: String,
    pub recovery: ShortSwingRecoveryIdV16,
    pub at: InstitutionalInstant,
    pub collectible_fen: ExactRatio,
    pub jointly_liable_accounts: BTreeSet<ShortSwingAccountIdV16>,
    pub authority_source: String,
}
#[derive(Clone, Debug)]
pub struct ShortSwingCollectionAuthorityV16 {
    pub recovery: ShortSwingRecoveryIdV16,
    pub payer: ShortSwingAccountIdV16,
    pub from: InstitutionalInstant,
    pub through: InstitutionalInstant,
    pub maximum_fen: ExactRatio,
    pub authority_source: String,
}
#[derive(Clone, Debug)]
pub struct ShortSwingDeliveryV16 {
    pub id: String,
    pub owner: ShortSwingAccountIdV16,
    pub security: ShortSwingSecurityIdV16,
    pub quantity: u64,
    pub register_at: InstitutionalInstant,
    pub sale_from: Date,
    pub frozen_strike: ExactRatio,
    pub retired_bond_units: u64,
    pub residual_minor: ExactRatio,
}
#[derive(Clone, Debug)]
pub struct ShortSwingTitleLotV16 {
    pub id: String,
    pub account: ShortSwingAccountIdV16,
    pub security: ShortSwingSecurityIdV16,
    pub units: u64,
    pub registered_at: InstitutionalInstant,
    pub sale_from: Date,
}
#[derive(Clone, Debug)]
pub struct ShortSwingRedemptionV16 {
    pub id: String,
    pub account: ShortSwingAccountIdV16,
    pub series: ShortSwingSecurityIdV16,
    pub reserved_units: u64,
    pub cash_per_unit: ExactRatio,
    pub pay_at: InstitutionalInstant,
}
#[derive(Clone, Debug)]
pub struct ShortSwingOpeningV16 {
    pub at: InstitutionalInstant,
    pub cash: BTreeMap<(ShortSwingAccountIdV16, ShortSwingCurrencyV16), ExactRatio>,
    pub lots: Vec<ShortSwingTitleLotV16>,
    pub history: Vec<ShortSwingTradeV16>,
    pub seeded_cash_flows: Vec<ShortSwingCashFlowV16>,
    pub recovery_checkpoints: Vec<ShortSwingRecoveryV16>,
}
#[derive(Clone, Debug)]
pub struct ShortSwingUtilityV16 {
    pub actor: ActorIdV11,
    pub economic_owner_weights: BTreeMap<ActorIdV11, ExactRatio>,
    pub explicit_constant_fen: ExactValueV11,
}
#[derive(Clone, Debug)]
pub struct W16K3aConfigV16 {
    pub matching: MatchingProfileV16,
    pub pairing: ShortSwingPairingV16,
    pub calculation_basis: String,
    pub effective_from: Date,
    pub window: ShortSwingWindowV16,
    pub board_demand_holiday_extensions: BTreeMap<Date, Date>,
    pub reassessment_refund_authority: String,
    pub calendar: ChinaExchangeCalendar,
    pub accounts: Vec<ShortSwingAccountV16>,
    pub products: Vec<ShortSwingProductV16>,
    pub issuers: Vec<ShortSwingIssuerV16>,
    pub securities: Vec<ShortSwingSecurityV16>,
    pub attribution: Vec<ShortSwingAttributionV16>,
    pub identities: Vec<ShortSwingIdentityV16>,
    pub offers: Vec<ShortSwingOfferV16>,
    pub cash_flows: Vec<ShortSwingCashFlowV16>,
    pub earnings: Vec<ShortSwingEarningsV16>,
    pub resets: Vec<ShortSwingResetV16>,
    pub calls: Vec<ShortSwingCallV16>,
    pub judgments: Vec<ShortSwingJudgmentV16>,
    pub collection_authorities: Vec<ShortSwingCollectionAuthorityV16>,
    pub utilities: Vec<ShortSwingUtilityV16>,
    pub opening: ShortSwingOpeningV16,
    pub limits: ExactVerifyConfigV11,
    pub max_actions_per_stage: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShortSwingActionV16 {
    Wait,
    Trade {
        offer_id: String,
    },
    Convert {
        account: ShortSwingAccountIdV16,
        series: ShortSwingSecurityIdV16,
        units: u64,
        delivery_id: String,
    },
    Put {
        account: ShortSwingAccountIdV16,
        series: ShortSwingSecurityIdV16,
        units: u64,
        election_id: String,
    },
    ProposeReset {
        meeting: ShortSwingMeetingIdV16,
    },
    VoteReset {
        meeting: ShortSwingMeetingIdV16,
        attends: bool,
        yes: bool,
    },
    AnnounceCall {
        call_id: String,
    },
    WaiveCall {
        call_id: String,
    },
    Remit {
        recovery: ShortSwingRecoveryIdV16,
        payer: ShortSwingAccountIdV16,
        fen: ExactRatio,
    },
    BoardCollect {
        recovery: ShortSwingRecoveryIdV16,
        payer: ShortSwingAccountIdV16,
        fen: ExactRatio,
    },
    Refund {
        recovery: ShortSwingRecoveryIdV16,
        payee: ShortSwingAccountIdV16,
        fen: ExactRatio,
    },
    DemandRecovery {
        recovery: ShortSwingRecoveryIdV16,
    },
    SueForIssuer {
        recovery: ShortSwingRecoveryIdV16,
        cost_flow_id: String,
    },
}
#[derive(Clone, Debug)]
pub struct ShortSwingStageV16 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, ShortSwingActionV16)>,
}
#[derive(Clone, Debug)]
pub struct ShortSwingChoiceV16 {
    pub stage: usize,
    pub action_id: String,
}
#[derive(Clone, Debug)]
pub enum ShortSwingMarkV16 {
    FixedPerUnitFen(ExactRatio),
    ResidualEquity {
        issuer: ActorIdV11,
        operating_assets_ex_cash_fen: ExactRatio,
    },
}
#[derive(Clone, Debug)]
pub struct ShortSwingNodeV16 {
    pub index: usize,
    pub at: InstitutionalInstant,
    pub stages: Vec<ShortSwingStageV16>,
    pub successors: Vec<ExactEdgeV11>,
    pub judgment_ids: Vec<String>,
    pub terminal_prices_fen: BTreeMap<ShortSwingSecurityIdV16, ShortSwingMarkV16>,
    pub terminal_fx_fen: BTreeMap<ShortSwingCurrencyV16, ExactRatio>,
    pub exact_continuation_fen: Option<BTreeMap<HistoryV11, BTreeMap<ActorIdV11, ExactValueV11>>>,
}
#[derive(Clone, Debug)]
pub struct ShortSwingMatchV16 {
    pub buy: ShortSwingTradeIdV16,
    pub sell: ShortSwingTradeIdV16,
    pub quantity: ExactRatio,
    pub gain_fen: ExactRatio,
    pub allocated_cost_fen: ExactRatio,
    pub allocated_fruit_fen: ExactRatio,
}
#[derive(Clone, Debug)]
pub struct ShortSwingAssessmentV16 {
    pub profile: MatchingProfileV16,
    pub method: ShortSwingPairingV16,
    pub pairs: Vec<ShortSwingMatchV16>,
    pub by_subject_fen: BTreeMap<(ActorIdV11, ShortSwingSubjectIdV16), ExactRatio>,
    pub unmatched: BTreeMap<ShortSwingTradeIdV16, ExactRatio>,
}
#[derive(Clone, Debug)]
pub struct ShortSwingSnapshotV16 {
    pub last_at: InstitutionalInstant,
    pub cash: BTreeMap<(ShortSwingAccountIdV16, ShortSwingCurrencyV16), ExactRatio>,
    pub lots: Vec<ShortSwingTitleLotV16>,
    pub pending_redemptions: Vec<ShortSwingRedemptionV16>,
    pub pending: Vec<ShortSwingDeliveryV16>,
    pub trades: Vec<ShortSwingTradeV16>,
    pub strikes: BTreeMap<ShortSwingSecurityIdV16, ExactRatio>,
    pub recoveries: BTreeMap<ShortSwingRecoveryIdV16, ShortSwingRecoveryV16>,
    pub retired: BTreeMap<ShortSwingSecurityIdV16, u64>,
    pub issued: BTreeMap<ShortSwingSecurityIdV16, u64>,
    pub votes: BTreeMap<(ShortSwingMeetingIdV16, ActorIdV11), u64>,
    pub recused: BTreeSet<(ShortSwingMeetingIdV16, ActorIdV11)>,
    pub ballots: BTreeMap<(ShortSwingMeetingIdV16, ActorIdV11), (bool, bool)>,
    pub proposed: BTreeSet<ShortSwingMeetingIdV16>,
    pub approved_resets: BTreeSet<ShortSwingMeetingIdV16>,
    pub live_calls: BTreeSet<String>,
    pub shareholder_demands: BTreeMap<(ShortSwingRecoveryIdV16, ActorIdV11), InstitutionalInstant>,
}
#[derive(Clone, Debug)]
pub struct W16K3aStateV16 {
    snapshot: ShortSwingSnapshotV16,
    processed: BTreeSet<String>,
    history: HistoryV11,
    refund_paid: BTreeMap<ShortSwingRecoveryIdV16, ExactRatio>,
    paid_by: BTreeMap<(ShortSwingRecoveryIdV16, ShortSwingAccountIdV16), ExactRatio>,
    refunded_by: BTreeMap<(ShortSwingRecoveryIdV16, ShortSwingAccountIdV16), ExactRatio>,
    demand_scope: BTreeMap<ShortSwingRecoveryIdV16, ExactRatio>,
    suit_scope: BTreeMap<ShortSwingRecoveryIdV16, ExactRatio>,
    judged_base: BTreeMap<ShortSwingRecoveryIdV16, (ExactRatio, ExactRatio)>,
    entitlements: BTreeMap<String, (InstitutionalInstant, InstitutionalInstant)>,
    finalized_pairs: BTreeMap<ShortSwingRecoveryIdV16, Vec<ShortSwingMatchV16>>,
    transferors: BTreeMap<String, ShortSwingAccountIdV16>,
    litigation_flows: BTreeSet<String>,
}
impl W16K3aStateV16 {
    pub fn snapshot(&self) -> &ShortSwingSnapshotV16 {
        &self.snapshot
    }
    pub fn history(&self) -> &HistoryV11 {
        &self.history
    }
    /// Conversion election and legal entitlement, independent of physical registration.
    pub fn conversion_entitlement(
        &self,
        id: &str,
    ) -> Option<&(InstitutionalInstant, InstitutionalInstant)> {
        self.entitlements.get(id)
    }
    /// Funded integer minor units plus an exact sub-unit balance.
    pub fn cash_parts(
        &self,
        account: &ShortSwingAccountIdV16,
        currency: ShortSwingCurrencyV16,
    ) -> Result<(u128, ExactValueV11), CbPricingError> {
        let balance = self
            .snapshot
            .cash
            .get(&(account.clone(), currency))
            .cloned()
            .unwrap_or_else(zero);
        let whole = balance.floor()?;
        Ok((whole, value(&balance.minus(&ExactRatio::integer(whole))?)?))
    }
    pub fn has_processed_event(&self, id: &str) -> bool {
        self.processed.contains(id)
    }
}
#[derive(Clone, Debug)]
pub struct W16K3aTransitionV16 {
    pub state: W16K3aStateV16,
    pub currency_residual: BTreeMap<ShortSwingCurrencyV16, ExactValueV11>,
    pub share_residual: BTreeMap<ShortSwingSecurityIdV16, i128>,
    pub bond_residual: BTreeMap<ShortSwingSecurityIdV16, i128>,
    pub claim_residual_fen: ExactValueV11,
}
#[derive(Clone, Debug)]
pub struct W16K3aDeviationReportV16 {
    pub certificate: ExactCertificateV11,
    pub max_unilateral_deviation_fen: Option<ExactRatio>,
}

fn bad(message: &str) -> CbPricingError {
    CbPricingError::InvalidInput(message.into())
}
fn unresolved(message: &str) -> CbPricingError {
    CbPricingError::UnsupportedClause(message.into())
}
fn zero() -> ExactRatio {
    ExactRatio::integer(0)
}
fn value(r: &ExactRatio) -> Result<ExactValueV11, CbPricingError> {
    let r = r.checked()?;
    ExactValueV11::new(
        i128::try_from(r.numerator).map_err(|_| v11_numeric())?,
        r.denominator,
    )
}
fn positive(r: &ExactRatio) -> Result<(), CbPricingError> {
    if r.checked()?.numerator == 0 {
        return Err(bad("positive exact amount required"));
    }
    Ok(())
}
fn ratio(v: &ExactValueV11) -> Result<ExactRatio, CbPricingError> {
    ExactRatio::new(
        u128::try_from(v.numerator).map_err(|_| bad("negative balance"))?,
        v.denominator,
    )
}
fn divide(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    positive(b)?;
    a.times(&ExactRatio::new(b.denominator, b.numerator)?)
}
fn minimum(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    Ok(if a.checked_cmp(b)?.is_le() {
        a.clone()
    } else {
        b.clone()
    })
}
fn tag(kind: &str, parts: &[&str]) -> String {
    let mut id = kind.to_owned();
    for p in parts {
        id.push_str(&format!("{}:{p}", p.len()));
    }
    id
}
fn account<'a>(
    c: &'a W16K3aConfigV16,
    id: &ShortSwingAccountIdV16,
) -> Result<&'a ShortSwingAccountV16, CbPricingError> {
    c.accounts
        .iter()
        .find(|a| &a.id == id)
        .ok_or_else(|| bad("unknown short-swing account"))
}
fn security<'a>(
    c: &'a W16K3aConfigV16,
    id: &ShortSwingSecurityIdV16,
) -> Result<&'a ShortSwingSecurityV16, CbPricingError> {
    c.securities
        .iter()
        .find(|a| &a.id == id)
        .ok_or_else(|| bad("unknown short-swing security"))
}
fn issuer<'a>(
    c: &'a W16K3aConfigV16,
    id: &ActorIdV11,
) -> Result<&'a ShortSwingIssuerV16, CbPricingError> {
    c.issuers
        .iter()
        .find(|a| &a.issuer == id)
        .ok_or_else(|| bad("unknown Art.44 issuer"))
}
fn unique<'a>(ids: impl Iterator<Item = &'a str>) -> Result<(), CbPricingError> {
    let mut seen = BTreeSet::new();
    for id in ids {
        if id.is_empty() || !seen.insert(id) {
            return Err(bad("empty/duplicate economic identifier"));
        }
    }
    Ok(())
}

/// Civil six-month test, not an exchange-session adjustment or a 180-day test.
pub fn within_short_swing_window_v16(
    first: Date,
    second: Date,
    terms: &ShortSwingWindowV16,
) -> Result<bool, CbPricingError> {
    if terms.legal_basis.is_empty() || terms.holiday_extensions.iter().any(|(a, b)| b < a) {
        return Err(bad("unresolved civil window convention"));
    }
    let (first, second) = if first <= second {
        (first, second)
    } else {
        (second, first)
    };
    let raw = first.add_months(6, false);
    let end = terms.holiday_extensions.get(&raw).copied().unwrap_or(raw);
    Ok(if terms.inclusive_corresponding_day {
        second <= end
    } else {
        second < end
    })
}
fn attribution<'a>(
    c: &'a W16K3aConfigV16,
    id: &ShortSwingAccountIdV16,
    issuer: &ActorIdV11,
    at: &InstitutionalInstant,
) -> Result<&'a ShortSwingAttributionV16, CbPricingError> {
    let mut rows = c.attribution.iter().filter(|a| {
        &a.account == id && &a.issuer == issuer && &a.valid_from <= at && at <= &a.valid_through
    });
    let row = rows
        .next()
        .ok_or_else(|| unresolved("missing dated Art.8/10 attribution"))?;
    if rows.next().is_some() || row.authority_source.is_empty() {
        return Err(bad("ambiguous attribution"));
    }
    Ok(row)
}
fn qualified_product(
    c: &W16K3aConfigV16,
    a: &ShortSwingAccountV16,
    at: &InstitutionalInstant,
) -> bool {
    a.product
        .as_ref()
        .and_then(|id| c.products.iter().find(|p| &p.id == id))
        .is_some_and(|p| {
            p.kind != ShortSwingProductKindV16::NonQualifying
                && p.valid_from <= *at
                && *at <= p.valid_through
                && p.separate_lawful_account
                && p.independently_operated
                && !p.unified_decision
                && !p.common_actual_control
                && !p.conflicts_or_violations
                && !p.qualification_source.is_empty()
        })
}
fn subject(
    c: &W16K3aConfigV16,
    id: &ShortSwingAccountIdV16,
    issuer: &ActorIdV11,
    at: &InstitutionalInstant,
) -> Result<ShortSwingSubjectIdV16, CbPricingError> {
    let row = attribution(c, id, issuer, at)?;
    if row.product_ring_fence {
        if !qualified_product(c, account(c, id)?, at) {
            return Err(bad("unqualified Art.9 ring fence"));
        }
        return Ok(row.subject.clone());
    }
    // Art.10 crosses custody channels, never property ownership.
    Ok(if let Some(foreign) = &row.foreign_investor_id {
        c.attribution
            .iter()
            .filter(|r| {
                r.issuer == *issuer
                    && r.foreign_investor_id.as_ref() == Some(foreign)
                    && !r.product_ring_fence
                    && r.valid_from <= *at
                    && *at <= r.valid_through
            })
            .map(|r| r.subject.clone())
            .min()
            .unwrap_or_else(|| row.subject.clone())
    } else {
        row.subject.clone()
    })
}
fn entitled_units(
    s: &W16K3aStateV16,
    id: &ShortSwingAccountIdV16,
    sec: &ShortSwingSecurityIdV16,
    at: &InstitutionalInstant,
) -> Result<u64, CbPricingError> {
    let mut total = 0u64;
    for lot in &s.snapshot.lots {
        let entitled = s
            .entitlements
            .get(&lot.id)
            .map_or(&lot.registered_at, |(_, e)| e);
        let legal_owner = if at < &lot.registered_at {
            s.transferors.get(&lot.id)
        } else {
            Some(&lot.account)
        };
        let vested =
            entitled <= at || (at < &lot.registered_at && s.transferors.contains_key(&lot.id));
        if legal_owner == Some(id) && &lot.security == sec && vested {
            total = total.checked_add(lot.units).ok_or_else(v11_numeric)?;
        }
    }
    for d in &s.snapshot.pending {
        if &d.owner == id
            && &d.security == sec
            && s.entitlements.get(&d.id).is_some_and(|(_, e)| e <= at)
        {
            total = total.checked_add(d.quantity).ok_or_else(v11_numeric)?;
        }
    }
    Ok(total)
}
fn same_variety_equivalent_units(
    trade: &ShortSwingTradeV16,
    native_units: u64,
) -> Result<u64, CbPricingError> {
    let ratio = ExactRatio::integer(u128::from(native_units))
        .times(&trade.same_variety_units_per_native)?;
    ratio
        .whole()
        .map_err(|_| unresolved("same-variety stock quantity is fractional"))
}

fn coverage_with_sold(
    c: &W16K3aConfigV16,
    s: &W16K3aStateV16,
    who: &ShortSwingSubjectIdV16,
    iss: &ActorIdV11,
    at: &InstitutionalInstant,
    sold: u64,
) -> Result<bool, CbPricingError> {
    let rows: Vec<_> = c
        .identities
        .iter()
        .filter(|r| {
            &r.subject == who && &r.issuer == iss && &r.valid_from <= at && at <= &r.valid_through
        })
        .collect();
    if rows.len() != 1 || rows[0].source.is_empty() {
        return Err(unresolved("missing/ambiguous registered identity snapshot"));
    }
    if rows[0].insider {
        return Ok(true);
    }
    let mut shares = u128::from(rows[0].external_registered_shares)
        .checked_add(u128::from(sold))
        .ok_or_else(v11_numeric)?;
    let mut issued = u128::from(issuer(c, iss)?.opening_issued_shares);
    for sec in c
        .securities
        .iter()
        .filter(|sec| &sec.art44_issuer == iss && sec.variety == ShortSwingVarietyV16::Stock)
    {
        issued = issued
            .checked_add(u128::from(
                s.snapshot.issued.get(&sec.id).copied().unwrap_or(0),
            ))
            .ok_or_else(v11_numeric)?;
        for a in &c.accounts {
            if !a.nominee_only
                && c.attribution.iter().any(|r| {
                    r.account == a.id
                        && &r.issuer == iss
                        && r.valid_from <= *at
                        && *at <= r.valid_through
                })
                && subject(c, &a.id, iss, at)? == *who
            {
                shares = shares
                    .checked_add(u128::from(entitled_units(s, &a.id, &sec.id, at)?))
                    .ok_or_else(v11_numeric)?;
            }
        }
    }
    if issued == 0 || shares > issued {
        return Err(bad(
            "invalid domestic plus overseas issued-share denominator",
        ));
    }
    Ok(shares.checked_mul(20).ok_or_else(v11_numeric)? >= issued)
}
// Reconstruct the registered stock balance at an opening historical leg from
// the closing register and subsequent registered movements, not today's stake.
fn historical_coverage(
    c: &W16K3aConfigV16,
    s: &W16K3aStateV16,
    trade: &ShortSwingTradeV16,
) -> Result<bool, CbPricingError> {
    let iss = &security(c, &trade.security)?.art44_issuer;
    let rows: Vec<_> = c
        .identities
        .iter()
        .filter(|r| {
            r.subject == trade.subject
                && r.issuer == *iss
                && r.valid_from <= trade.registered_at
                && trade.registered_at <= r.valid_through
        })
        .collect();
    if rows.len() != 1 || rows[0].source.is_empty() {
        return Err(unresolved("historical identity evidence missing/ambiguous"));
    }
    if rows[0].insider {
        return Ok(true);
    }
    let mut total = i128::from(rows[0].external_registered_shares);
    for sec in c
        .securities
        .iter()
        .filter(|sec| sec.art44_issuer == *iss && sec.variety == ShortSwingVarietyV16::Stock)
    {
        for account in &c.accounts {
            if account.nominee_only
                || !c.attribution.iter().any(|r| {
                    r.account == account.id
                        && r.issuer == *iss
                        && r.valid_from <= trade.registered_at
                        && trade.registered_at <= r.valid_through
                })
                || subject(c, &account.id, iss, &trade.registered_at)? != trade.subject
            {
                continue;
            }
            let mut held = i128::from(entitled_units(
                s,
                &account.id,
                &sec.id,
                &s.snapshot.last_at,
            )?);
            for movement in s.snapshot.trades.iter().filter(|t| {
                t.account == account.id
                    && t.security == sec.id
                    && t.registered_at > trade.registered_at
                    && t.registered_at <= s.snapshot.last_at
            }) {
                let delta = i128::from(same_variety_equivalent_units(
                    movement,
                    movement.native_units,
                )?);
                held = if movement.side == ShortSwingSideV16::Buy {
                    held.checked_sub(delta)
                } else {
                    held.checked_add(delta)
                }
                .ok_or_else(v11_numeric)?;
            }
            if trade.account == account.id
                && trade.security == sec.id
                && trade.side == ShortSwingSideV16::Sell
                && subject(c, &trade.counterparty, iss, &trade.registered_at)? != trade.subject
            {
                held = held
                    .checked_add(i128::from(same_variety_equivalent_units(
                        trade,
                        trade.native_units,
                    )?))
                    .ok_or_else(v11_numeric)?;
            }
            if held < 0 {
                return Err(unresolved(
                    "opening history cannot reconstruct a nonnegative registered holding",
                ));
            }
            total = total.checked_add(held).ok_or_else(v11_numeric)?;
        }
    }
    let issued = i128::from(issuer(c, iss)?.opening_issued_shares);
    if total > issued {
        return Err(bad("historical holding exceeds issued denominator"));
    }
    Ok(total.checked_mul(20).ok_or_else(v11_numeric)? >= issued)
}
fn validate_config(c: &W16K3aConfigV16) -> Result<(), CbPricingError> {
    if c.calculation_basis.is_empty()
        || c.window.legal_basis.is_empty()
        || c.max_actions_per_stage == 0
        || c.effective_from != Date::from_ymd(2026, 4, 7).expect("valid statutory date")
    {
        return Err(unresolved(
            "resolved calculation basis/effective version required",
        ));
    }
    c.calendar.validate_exchange_only_v16()?;
    if c.board_demand_holiday_extensions.iter().any(|(a, b)| b < a) {
        return Err(bad("invalid civil demand extension"));
    }
    unique(c.accounts.iter().map(|x| x.id.0.as_str()))?;
    unique(c.products.iter().map(|x| x.id.0.as_str()))?;
    unique(c.issuers.iter().map(|x| x.issuer.0.as_str()))?;
    unique(c.securities.iter().map(|x| x.id.0.as_str()))?;
    unique(c.offers.iter().map(|x| x.offer_id.as_str()))?;
    unique(
        c.cash_flows
            .iter()
            .chain(&c.opening.seeded_cash_flows)
            .map(|x| x.id.as_str()),
    )?;
    unique(c.resets.iter().map(|x| x.id.0.as_str()))?;
    unique(c.calls.iter().map(|x| x.id.as_str()))?;
    unique(c.judgments.iter().map(|x| x.id.as_str()))?;
    for a in &c.accounts {
        if [
            a.beneficial_owner.0.as_str(),
            a.decision_actor.0.as_str(),
            a.registered_holder.0.as_str(),
        ]
        .iter()
        .any(|id| id.is_empty())
            || a.product
                .as_ref()
                .is_some_and(|id| !c.products.iter().any(|p| &p.id == id))
        {
            return Err(bad("invalid account ownership/controller"));
        }
    }
    for i in &c.issuers {
        account(c, &i.cash_account)?;
        let modeled = c
            .securities
            .iter()
            .filter(|s| s.art44_issuer == i.issuer && s.variety == ShortSwingVarietyV16::Stock)
            .try_fold(0u128, |n, s| {
                n.checked_add(u128::from(s.opening_units))
                    .ok_or_else(v11_numeric)
            })?;
        if modeled > u128::from(i.opening_issued_shares) {
            return Err(bad(
                "modeled shares exceed issued domestic/overseas denominator",
            ));
        }
        if i.opening_issued_shares == 0 || i.board.0.is_empty() {
            return Err(bad("invalid issuer"));
        }
    }
    for sec in &c.securities {
        issuer(c, &sec.art44_issuer)?;
        if sec.comparable_unit_basis.is_empty() {
            return Err(unresolved("same-variety comparable unit evidence required"));
        }
        if let Some(t) = &sec.bond_terms {
            positive(&t.principal_per_unit)?;
            positive(&t.opening_strike)?;
            account(c, &t.issuer_account)?;
            let underlying = security(
                c,
                sec.underlying
                    .as_ref()
                    .ok_or_else(|| bad("bond underlying missing"))?,
            )?;
            if underlying.currency != sec.currency {
                return Err(unresolved(
                    "cross-currency conversion needs resolved principal/strike FX",
                ));
            }
            if underlying.variety != ShortSwingVarietyV16::Stock
                || underlying.art44_issuer != sec.art44_issuer
                || t.conversion_from > t.conversion_through
                || t.conversion_from.date < t.issue_end.add_months(6, false)
            {
                return Err(bad("invalid bond conversion terms"));
            }
            if sec.variety == ShortSwingVarietyV16::ExchangeableBond {
                account(
                    c,
                    t.exchange_source_account
                        .as_ref()
                        .ok_or_else(|| bad("EB existing-stock source missing"))?,
                )?;
            }
            for (e, (r, sale)) in &t.delivery_schedule {
                if e < &t.conversion_from || e > &t.conversion_through || r < e || *sale < r.date {
                    return Err(bad("invalid delivery clocks"));
                }
            }
        } else if matches!(
            sec.variety,
            ShortSwingVarietyV16::ConvertibleBond | ShortSwingVarietyV16::ExchangeableBond
        ) {
            return Err(unresolved("bond terms required"));
        }
    }
    for a in &c.attribution {
        account(c, &a.account)?;
        issuer(c, &a.issuer)?;
        if a.valid_from > a.valid_through || a.authority_source.is_empty() || a.subject.0.is_empty()
        {
            return Err(bad("invalid attribution period"));
        }
        if a.product_ring_fence {
            if !qualified_product(c, account(c, &a.account)?, &a.valid_from)
                || !qualified_product(c, account(c, &a.account)?, &a.valid_through)
            {
                return Err(bad("invalid product independence"));
            }
            for b in &c.attribution {
                if b.subject == a.subject
                    && b.issuer == a.issuer
                    && b.valid_from <= a.valid_through
                    && a.valid_from <= b.valid_through
                    && account(c, &b.account)?.product != account(c, &a.account)?.product
                {
                    return Err(bad("independent products need distinct subjects"));
                }
            }
        }
    }
    for f in c.cash_flows.iter().chain(&c.opening.seeded_cash_flows) {
        account(c, &f.from)?;
        account(c, &f.to)?;
        f.amount.checked()?;
        if f.record_at.as_ref().is_some_and(|r| r > &f.pay_at) || f.pay_at < c.opening.at {
            return Err(bad("cash flow chronology"));
        }
    }
    for o in &c.offers {
        account(c, &o.account)?;
        account(c, &o.counterparty)?;
        security(c, &o.security)?;
        positive(&o.consideration_minor)?;
        positive(&o.same_variety_units_per_native)?;
        positive(&o.frozen_share_equivalents_per_native)?;
        positive(&o.comparison_fen_per_minor)?;
        if o.units == 0
            || o.register_at < o.at
            || o.sale_from < o.register_at.date
            || o.binding_counterparty_authority.is_empty()
            || account(c, &o.account)?.decision_actor != o.decision_actor
        {
            return Err(bad("invalid binding executable offer"));
        }
    }
    for identity in &c.identities {
        let issuer = issuer(c, &identity.issuer)?;
        if identity.subject.0.is_empty()
            || identity.source.is_empty()
            || identity.valid_from > identity.valid_through
            || identity.external_registered_shares > issuer.opening_issued_shares
        {
            return Err(bad("invalid dated identity evidence"));
        }
    }
    for e in &c.earnings {
        let f = c
            .cash_flows
            .iter()
            .chain(&c.opening.seeded_cash_flows)
            .find(|f| f.id == e.flow_id)
            .ok_or_else(|| bad("earnings cash flow missing"))?;
        if e.legal_basis.is_empty() || e.fraction.checked_cmp(&ExactRatio::integer(1))?.is_gt() {
            return Err(bad("invalid earnings allocation"));
        }
        let allocated = c
            .earnings
            .iter()
            .filter(|x| x.flow_id == e.flow_id)
            .try_fold(zero(), |n, x| n.plus(&x.fraction))?;
        if allocated.checked_cmp(&ExactRatio::integer(1))?.is_gt() {
            return Err(bad("earnings cash flow allocated twice"));
        }
        for offer in &c.offers {
            if ["buy", "sell"]
                .iter()
                .any(|side| e.trade.0 == tag("trade", &[&offer.offer_id, side]))
                && f.pay_at < offer.at
            {
                return Err(bad("trade fee precedes execution"));
            }
        }
    }
    for mandate in &c.collection_authorities {
        account(c, &mandate.payer)?;
        positive(&mandate.maximum_fen)?;
        if mandate.recovery.0.is_empty()
            || mandate.authority_source.is_empty()
            || mandate.from > mandate.through
        {
            return Err(bad("invalid collection authority"));
        }
    }
    for judgment in &c.judgments {
        judgment.collectible_fen.checked()?;
        if judgment.authority_source.is_empty() {
            return Err(bad("judgment authority absent"));
        }
        for payer in &judgment.jointly_liable_accounts {
            account(c, payer)?;
        }
    }
    for u in &c.utilities {
        ExactValueV11::new(
            u.explicit_constant_fen.numerator,
            u.explicit_constant_fen.denominator,
        )?;
        for w in u.economic_owner_weights.values() {
            w.checked()?;
        }
    }
    unique(c.utilities.iter().map(|u| u.actor.0.as_str()))?;
    for m in &c.resets {
        if m.authority_source.is_empty()
            || m.record_at > m.recusal_at
            || m.recusal_at > m.instructions_through
            || m.instructions_through > m.decision_at
            || m.decision_at > m.effective_at
        {
            return Err(bad("reset chronology/authority"));
        }
        positive(&m.proposed_strike)?;
        m.contractual_floor.checked()?;
        if security(c, &m.series)?.variety != ShortSwingVarietyV16::ConvertibleBond {
            return Err(unresolved("public CB reset required"));
        }
        if m.preceding_sessions.len() != 20 {
            return Err(unresolved("twenty dated trading averages required"));
        }
        let mut previous = m.decision_at.date;
        for o in m.preceding_sessions.iter().rev() {
            if o.date >= previous || !c.calendar.is_business_day(o.date)? || o.volume_shares == 0 {
                return Err(bad("invalid reset market observations"));
            }
            let next = c.calendar.advance_business_days(o.date, 1)?;
            if next != previous {
                return Err(bad("reset observations omit preceding trading session"));
            }
            o.turnover_fen.checked()?;
            previous = o.date;
        }
        for (a, actor) in &m.voting_mandates {
            account(c, a)?;
            if actor.0.is_empty() {
                return Err(bad("empty voting mandate"));
            }
        }
    }
    for call in &c.calls {
        security(c, &call.series)?;
        positive(&call.redemption_per_unit)?;
        if call.trigger_evidence.is_empty()
            || call.trigger_satisfied_at > call.announce_at
            || call.announce_at > call.last_convert_at
            || call.last_convert_at > call.pay_at
            || call.waiver_through > call.pay_at
        {
            return Err(bad("invalid call evidence/clocks"));
        }
    }
    Ok(())
}

/// Initialize validated, immutable opening facts. Historical cash is already settled.
pub fn initialize_short_swing_v16(c: &W16K3aConfigV16) -> Result<W16K3aStateV16, CbPricingError> {
    validate_config(c)?;
    if c.opening.at.date < c.effective_from {
        return Err(unresolved(
            "pre-effective transaction transition profile required",
        ));
    }
    let mut s = W16K3aStateV16 {
        snapshot: ShortSwingSnapshotV16 {
            last_at: c.opening.at.clone(),
            cash: c.opening.cash.clone(),
            lots: c.opening.lots.clone(),
            pending_redemptions: vec![],
            pending: vec![],
            trades: c.opening.history.clone(),
            strikes: c
                .securities
                .iter()
                .filter_map(|s| {
                    s.bond_terms
                        .as_ref()
                        .map(|t| (s.id.clone(), t.opening_strike.clone()))
                })
                .collect(),
            recoveries: BTreeMap::new(),
            retired: BTreeMap::new(),
            issued: BTreeMap::new(),
            votes: BTreeMap::new(),
            recused: BTreeSet::new(),
            ballots: BTreeMap::new(),
            proposed: BTreeSet::new(),
            approved_resets: BTreeSet::new(),
            live_calls: BTreeSet::new(),
            shareholder_demands: BTreeMap::new(),
        },
        processed: BTreeSet::new(),
        history: vec![],
        refund_paid: BTreeMap::new(),
        paid_by: BTreeMap::new(),
        refunded_by: BTreeMap::new(),
        demand_scope: BTreeMap::new(),
        suit_scope: BTreeMap::new(),
        judged_base: BTreeMap::new(),
        entitlements: BTreeMap::new(),
        finalized_pairs: BTreeMap::new(),
        transferors: BTreeMap::new(),
        litigation_flows: BTreeSet::new(),
    };
    // Imported paid roots need payer-level cash provenance, not a guessed payer.
    for r in &c.opening.recovery_checkpoints {
        if r.demand_received_at.is_some()
            || r.board_executed_at.is_some()
            || r.shareholder_suit.is_some()
        {
            return Err(unresolved(
                "procedural checkpoint requires amount/scope provenance",
            ));
        }
        if r.paid_fen.checked()?.numerator != 0 || r.refund_fen.checked()?.numerator != 0 {
            return Err(unresolved(
                "paid checkpoint requires payer/refund provenance",
            ));
        }
        if s.snapshot
            .recoveries
            .insert(r.id.clone(), r.clone())
            .is_some()
        {
            return Err(bad("duplicate recovery root"));
        }
    }
    s.snapshot.lots.sort_by(|a, b| a.id.cmp(&b.id));
    s.snapshot.trades.sort_by(|a, b| a.id.cmp(&b.id));
    validate_short_swing_v16(c, &s)?;
    for t in &s.snapshot.trades {
        if t.covered_at_registration != historical_coverage(c, &s, t)? {
            return Err(bad("historical identity self-certification mismatch"));
        }
    }
    reassess(c, &mut s)?;
    Ok(s)
}

fn totals(
    s: &W16K3aStateV16,
) -> Result<BTreeMap<ShortSwingCurrencyV16, ExactValueV11>, CbPricingError> {
    let mut out = BTreeMap::new();
    for ((_, ccy), cash) in &s.snapshot.cash {
        let old = out.entry(*ccy).or_insert(ExactValueV11::from_fen(0)?);
        *old = old.checked_add(&value(cash)?)?;
    }
    Ok(out)
}
fn recovery_id(iss: &ActorIdV11, who: &ShortSwingSubjectIdV16) -> ShortSwingRecoveryIdV16 {
    ShortSwingRecoveryIdV16(tag("recovery", &[&iss.0, &who.0]))
}
fn balances(r: &mut ShortSwingRecoveryV16, refund_paid: &ExactRatio) -> Result<(), CbPricingError> {
    let net = r.paid_fen.minus(refund_paid)?;
    if r.finalized_fen.checked_cmp(&net)?.is_ge() {
        r.outstanding_fen = r.finalized_fen.minus(&net)?;
        r.refund_fen = zero();
    } else {
        r.outstanding_fen = zero();
        r.refund_fen = net.minus(&r.finalized_fen)?;
    }
    Ok(())
}
/// Validate every physical and monetary baseline; a continuation cannot bypass it.
pub fn validate_short_swing_v16(
    c: &W16K3aConfigV16,
    s: &W16K3aStateV16,
) -> Result<(), CbPricingError> {
    unique(
        s.snapshot
            .lots
            .iter()
            .map(|l| l.id.as_str())
            .chain(s.snapshot.pending.iter().map(|l| l.id.as_str())),
    )?;
    unique(s.snapshot.trades.iter().map(|t| t.id.0.as_str()))?;
    for ((a, _), cash) in &s.snapshot.cash {
        account(c, a)?;
        value(cash)?;
    }
    let mut expected = BTreeMap::new();
    for ((a, ccy), cash) in &c.opening.cash {
        account(c, a)?;
        let old = expected.entry(*ccy).or_insert(ExactValueV11::from_fen(0)?);
        *old = old.checked_add(&value(cash)?)?;
    }
    if totals(s)? != expected {
        return Err(bad("per-currency cash conservation"));
    }
    for l in &s.snapshot.lots {
        account(c, &l.account)?;
        let instrument = security(c, &l.security)?;
        if l.units > 0
            && instrument.variety == ShortSwingVarietyV16::Stock
            && account(c, &l.account)?.beneficial_owner == instrument.art44_issuer
        {
            return Err(unresolved(
                "issuer-owned stock requires purpose-tagged treasury context; use the V15/V16 context ledger",
            ));
        }
        if l.sale_from < l.registered_at.date {
            return Err(bad("invalid physical title clocks"));
        }
    }
    for sec in &c.securities {
        let held = s
            .snapshot
            .lots
            .iter()
            .filter(|l| l.security == sec.id)
            .try_fold(0u128, |n, l| {
                n.checked_add(u128::from(l.units)).ok_or_else(v11_numeric)
            })?;
        let pending = s
            .snapshot
            .pending
            .iter()
            .filter(|l| l.security == sec.id)
            .try_fold(0u128, |n, l| {
                n.checked_add(u128::from(l.quantity))
                    .ok_or_else(v11_numeric)
            })?;
        let reserved = s
            .snapshot
            .pending_redemptions
            .iter()
            .filter(|r| r.series == sec.id)
            .try_fold(0u128, |n, r| {
                n.checked_add(u128::from(r.reserved_units))
                    .ok_or_else(v11_numeric)
            })?;
        let retired = u128::from(s.snapshot.retired.get(&sec.id).copied().unwrap_or(0));
        let issued = u128::from(s.snapshot.issued.get(&sec.id).copied().unwrap_or(0));
        if u128::from(sec.opening_units)
            .checked_add(issued)
            .ok_or_else(v11_numeric)?
            != held
                .checked_add(pending)
                .and_then(|n| n.checked_add(reserved))
                .and_then(|n| n.checked_add(retired))
                .ok_or_else(v11_numeric)?
        {
            return Err(bad("per-security physical supply conservation"));
        }
        if let Some(strike) = s.snapshot.strikes.get(&sec.id) {
            positive(strike)?;
        }
    }
    for e in &c.earnings {
        if !s.snapshot.trades.iter().any(|t| t.id == e.trade)
            && !c.offers.iter().any(|o| {
                ["buy", "sell"]
                    .iter()
                    .any(|side| e.trade.0 == tag("trade", &[&o.offer_id, side]))
            })
        {
            return Err(bad("earnings trade absent"));
        }
    }
    for t in &s.snapshot.trades {
        let sec = security(c, &t.security)?;
        account(c, &t.account)?;
        account(c, &t.counterparty)?;
        if t.native_units == 0
            || t.executed_at > t.registered_at
            || t.registered_at.date < c.effective_from
            || t.currency != sec.currency
        {
            return Err(unresolved("invalid or pre-effective registered trade"));
        }
        positive(&t.same_variety_units_per_native)?;
        positive(&t.frozen_share_equivalents_per_native)?;
        positive(&t.comparison_fen_per_minor)?;
        t.consideration_minor.checked()?;
        if t.subject != subject(c, &t.account, &sec.art44_issuer, &t.registered_at)? {
            return Err(bad("historical trade attribution mismatch"));
        }

        if let Some(e) = &t.exclusion
            && (e.underlying_event_id.is_empty() || e.factual_basis.is_empty())
        {
            return Err(unresolved("Art.6 resolved underlying event required"));
        }
    }
    for r in s.snapshot.recoveries.values() {
        issuer(c, &r.issuer)?;
        let gross = s
            .paid_by
            .iter()
            .filter(|((id, _), _)| id == &r.id)
            .try_fold(zero(), |n, (_, q)| n.plus(q))?;
        let refunded = s
            .refunded_by
            .iter()
            .filter(|((id, _), _)| id == &r.id)
            .try_fold(zero(), |n, (_, q)| n.plus(q))?;
        if !gross.checked_cmp(&r.paid_fen)?.is_eq()
            || !refunded
                .checked_cmp(s.refund_paid.get(&r.id).unwrap_or(&zero()))?
                .is_eq()
        {
            return Err(bad("payer-level gross collection/refund provenance"));
        }
        let mut expected = r.clone();
        balances(&mut expected, s.refund_paid.get(&r.id).unwrap_or(&zero()))?;
        if !expected
            .outstanding_fen
            .checked_cmp(&r.outstanding_fen)?
            .is_eq()
            || !expected.refund_fen.checked_cmp(&r.refund_fen)?.is_eq()
        {
            return Err(bad("recovery gross-paid/refund-paid identity"));
        }
        for a in &r.obligor_accounts {
            account(c, a)?;
        }
    }
    Ok(())
}

fn capacity(c: &W16K3aConfigV16, t: &ShortSwingTradeV16) -> Result<ExactRatio, CbPricingError> {
    ExactRatio::integer(u128::from(t.native_units)).times(match c.matching {
        MatchingProfileV16::PrcSameVariety => &t.same_variety_units_per_native,
        MatchingProfileV16::HypotheticalCrossSecurity => &t.frozen_share_equivalents_per_native,
    })
}
fn price(c: &W16K3aConfigV16, t: &ShortSwingTradeV16) -> Result<ExactRatio, CbPricingError> {
    divide(
        &t.consideration_minor.times(&t.comparison_fen_per_minor)?,
        &capacity(c, t)?,
    )
}
fn compatible(
    c: &W16K3aConfigV16,
    b: &ShortSwingTradeV16,
    s: &ShortSwingTradeV16,
) -> Result<bool, CbPricingError> {
    let bs = security(c, &b.security)?;
    let ss = security(c, &s.security)?;
    if b.subject != s.subject || bs.art44_issuer != ss.art44_issuer {
        return Ok(false);
    }
    if c.matching == MatchingProfileV16::PrcSameVariety {
        if bs.variety != ss.variety {
            return Ok(false);
        }
        if bs.comparable_unit_basis != ss.comparable_unit_basis {
            return Err(unresolved(
                "same-variety series require a resolved comparable basis",
            ));
        }
    }
    let identity = if b.registered_at <= s.registered_at {
        b.covered_at_registration || s.covered_at_registration
    } else {
        s.covered_at_registration
    };
    Ok(identity
        && within_short_swing_window_v16(b.registered_at.date, s.registered_at.date, &c.window)?)
}
fn earnings(
    c: &W16K3aConfigV16,
    t: &ShortSwingTradeV16,
    q: &ExactRatio,
) -> Result<(ExactRatio, ExactRatio), CbPricingError> {
    let mut cost = zero();
    let mut fruit = zero();
    for e in c.earnings.iter().filter(|e| e.trade == t.id) {
        let f = c
            .cash_flows
            .iter()
            .chain(&c.opening.seeded_cash_flows)
            .find(|f| f.id == e.flow_id)
            .ok_or_else(|| bad("earnings flow missing"))?;
        if e.legal_basis.is_empty()
            || e.fraction.checked_cmp(&ExactRatio::integer(1))?.is_gt()
            || f.currency != t.currency
        {
            return Err(bad("invalid cost/fruit binding"));
        }
        let total = c
            .earnings
            .iter()
            .filter(|x| x.flow_id == e.flow_id)
            .try_fold(zero(), |n, x| n.plus(&x.fraction))?;
        if total.checked_cmp(&ExactRatio::integer(1))?.is_gt() {
            return Err(bad("cash flow allocated more than once"));
        }
        let amount = f
            .amount
            .times(&e.fraction)?
            .times(&divide(q, &capacity(c, t)?)?)?
            .times(&t.comparison_fen_per_minor)?;
        match e.kind {
            ShortSwingEarningsKindV16::DeductibleCost => {
                if f.from != t.account {
                    return Err(bad("cost payer mismatch"));
                }
                cost = cost.plus(&amount)?;
            }
            ShortSwingEarningsKindV16::IncludedFruit => {
                if f.to != t.account || t.price_includes_accrual {
                    return Err(bad("fruit owner mismatch or dirty-price double counting"));
                }
                fruit = fruit.plus(&amount)?;
            }
            ShortSwingEarningsKindV16::RecoveryInterest => {
                return Err(unresolved(
                    "recovery interest requires a separate judgment root",
                ));
            }
        }
    }
    Ok((cost, fruit))
}
/// Exact feasible highest-sell/lowest-buy priority, not a global maximum-gain theorem.
/// HypotheticalCrossSecurity is counterfactual and never a statutory compliance result.
pub fn assess_short_swing_v16(
    c: &W16K3aConfigV16,
    s: &W16K3aStateV16,
) -> Result<ShortSwingAssessmentV16, CbPricingError> {
    let trades: Vec<_> = s
        .snapshot
        .trades
        .iter()
        .filter(|t| {
            t.registered_at <= s.snapshot.last_at
                && t.exclusion
                    .as_ref()
                    .is_none_or(|e| e.anti_abuse_exception_applies)
        })
        .collect();
    let mut remaining = BTreeMap::new();
    for t in &trades {
        remaining.insert(t.id.clone(), capacity(c, t)?);
    }
    let mut buys = Vec::new();
    let mut sells = Vec::new();
    for t in trades {
        let row = (t, price(c, t)?);
        if t.side == ShortSwingSideV16::Buy {
            buys.push(row)
        } else {
            sells.push(row)
        }
    }
    // Insertion sort propagates arithmetic errors instead of sorting on a fallback ID.
    for rows in [&mut buys, &mut sells] {
        for i in 1..rows.len() {
            let mut j = i;
            while j > 0 {
                let a = &rows[j - 1];
                let b = &rows[j];
                let cmp = if c.pairing == ShortSwingPairingV16::Fifo {
                    std::cmp::Ordering::Equal
                } else if a.0.side == ShortSwingSideV16::Sell {
                    b.1.checked_cmp(&a.1)?
                } else {
                    a.1.checked_cmp(&b.1)?
                };
                let cmp = cmp.then_with(|| {
                    (&a.0.registered_at, &a.0.executed_at, &a.0.id).cmp(&(
                        &b.0.registered_at,
                        &b.0.executed_at,
                        &b.0.id,
                    ))
                });
                if !cmp.is_gt() {
                    break;
                }
                rows.swap(j - 1, j);
                j -= 1;
            }
        }
    }
    let mut pairs = vec![];
    let mut by_subject_fen = BTreeMap::new();
    for frozen in s.finalized_pairs.values() {
        for p in frozen {
            let buy = s
                .snapshot
                .trades
                .iter()
                .find(|t| t.id == p.buy)
                .ok_or_else(|| bad("finalized buy absent"))?;
            let sell = s
                .snapshot
                .trades
                .iter()
                .find(|t| t.id == p.sell)
                .ok_or_else(|| bad("finalized sell absent"))?;
            if !compatible(c, buy, sell)? {
                return Err(bad("finalized pair no longer has legal capacity"));
            }
            for id in [&p.buy, &p.sell] {
                let capacity = remaining
                    .get_mut(id)
                    .ok_or_else(|| bad("finalized excluded capacity"))?;
                *capacity = capacity.minus(&p.quantity)?;
            }
            let total = by_subject_fen
                .entry((
                    security(c, &buy.security)?.art44_issuer.clone(),
                    buy.subject.clone(),
                ))
                .or_insert(zero());
            *total = total.plus(&p.gain_fen)?;
            pairs.push(p.clone());
        }
    }
    for (sell, sp) in &sells {
        for (buy, bp) in &buys {
            if !compatible(c, buy, sell)? {
                continue;
            }
            let q = minimum(&remaining[&buy.id], &remaining[&sell.id])?;
            if q.numerator == 0 {
                continue;
            }
            let (bc, bf) = earnings(c, buy, &q)?;
            let (sc, sf) = earnings(c, sell, &q)?;
            let cost = bc.plus(&sc)?;
            let fruit = bf.plus(&sf)?;
            let gain = value(&q)?
                .checked_mul(&value(sp)?.checked_sub(&value(bp)?)?)?
                .checked_sub(&value(&cost)?)?
                .checked_add(&value(&fruit)?)?;
            let gain = if gain.numerator > 0 {
                ratio(&gain)?
            } else {
                zero()
            };
            remaining.insert(buy.id.clone(), remaining[&buy.id].minus(&q)?);
            remaining.insert(sell.id.clone(), remaining[&sell.id].minus(&q)?);
            let key = (
                security(c, &buy.security)?.art44_issuer.clone(),
                buy.subject.clone(),
            );
            let total = by_subject_fen.entry(key).or_insert(zero());
            *total = total.plus(&gain)?;
            pairs.push(ShortSwingMatchV16 {
                buy: buy.id.clone(),
                sell: sell.id.clone(),
                quantity: q,
                gain_fen: gain,
                allocated_cost_fen: cost,
                allocated_fruit_fen: fruit,
            });
        }
    }
    Ok(ShortSwingAssessmentV16 {
        profile: c.matching,
        method: c.pairing,
        pairs,
        by_subject_fen,
        unmatched: remaining,
    })
}
fn reassess(c: &W16K3aConfigV16, s: &mut W16K3aStateV16) -> Result<(), CbPricingError> {
    let assessment = assess_short_swing_v16(c, s)?;
    for ((iss, who), amount) in &assessment.by_subject_fen {
        let id = recovery_id(iss, who);
        if !s.snapshot.recoveries.contains_key(&id) {
            let mut obligor_accounts = BTreeSet::new();
            for t in &s.snapshot.trades {
                if t.subject == *who && security(c, &t.security)?.art44_issuer == *iss {
                    obligor_accounts.insert(t.account.clone());
                }
            }
            s.snapshot.recoveries.insert(
                id.clone(),
                ShortSwingRecoveryV16 {
                    id: id.clone(),
                    subject: who.clone(),
                    issuer: iss.clone(),
                    assessed_fen: zero(),
                    finalized_fen: zero(),
                    paid_fen: zero(),
                    outstanding_fen: zero(),
                    refund_fen: zero(),
                    obligor_accounts,
                    demand_received_at: None,
                    board_executed_at: None,
                    shareholder_suit: None,
                },
            );
        }
        let r = s
            .snapshot
            .recoveries
            .get_mut(&id)
            .expect("inserted recovery");
        r.assessed_fen = amount.clone();
        r.finalized_fen = if let Some((assessed, finalized)) = s.judged_base.get(&id) {
            finalized.plus(&amount.minus(assessed)?)?
        } else {
            amount.clone()
        };
        balances(r, s.refund_paid.get(&id).unwrap_or(&zero()))?;
    }
    Ok(())
}

fn transfer(
    c: &W16K3aConfigV16,
    s: &mut W16K3aStateV16,
    from: &ShortSwingAccountIdV16,
    to: &ShortSwingAccountIdV16,
    ccy: ShortSwingCurrencyV16,
    amount: &ExactRatio,
) -> Result<(), CbPricingError> {
    account(c, from)?;
    account(c, to)?;
    amount.checked()?;
    let a = (from.clone(), ccy);
    let b = (to.clone(), ccy);
    let balance = s.snapshot.cash.get(&a).cloned().unwrap_or_else(zero);
    if balance.checked_cmp(amount)?.is_lt() {
        return Err(inst_action("unfunded short-swing account"));
    }
    if a == b {
        return Ok(());
    }
    let dest = s
        .snapshot
        .cash
        .get(&b)
        .cloned()
        .unwrap_or_else(zero)
        .plus(amount)?;
    s.snapshot.cash.insert(a, balance.minus(amount)?);
    s.snapshot.cash.insert(b, dest);
    Ok(())
}
fn consume(
    s: &mut W16K3aStateV16,
    owner: &ShortSwingAccountIdV16,
    sec: &ShortSwingSecurityIdV16,
    units: u64,
    at: &InstitutionalInstant,
    sale: bool,
) -> Result<(), CbPricingError> {
    let mut remaining = units;
    for l in &mut s.snapshot.lots {
        if &l.account == owner
            && &l.security == sec
            && l.registered_at <= *at
            && (!sale || l.sale_from <= at.date)
        {
            let q = l.units.min(remaining);
            l.units -= q;
            remaining -= q;
        }
    }
    if remaining > 0 {
        return Err(inst_action("insufficient registered deliverable title"));
    }
    Ok(())
}
fn add_units(
    map: &mut BTreeMap<ShortSwingSecurityIdV16, u64>,
    sec: &ShortSwingSecurityIdV16,
    units: u64,
) -> Result<(), CbPricingError> {
    let n = map.entry(sec.clone()).or_default();
    *n = n.checked_add(units).ok_or_else(v11_numeric)?;
    Ok(())
}
fn owns(
    c: &W16K3aConfigV16,
    actor: &ActorIdV11,
    id: &ShortSwingAccountIdV16,
) -> Result<(), CbPricingError> {
    if &account(c, id)?.decision_actor != actor {
        return Err(inst_action("account decision authority"));
    }
    Ok(())
}
fn board(c: &W16K3aConfigV16, actor: &ActorIdV11, iss: &ActorIdV11) -> Result<(), CbPricingError> {
    if &issuer(c, iss)?.board != actor {
        return Err(inst_action("issuer board authority"));
    }
    Ok(())
}
fn shareholder(
    c: &W16K3aConfigV16,
    s: &W16K3aStateV16,
    actor: &ActorIdV11,
    iss: &ActorIdV11,
    at: &InstitutionalInstant,
) -> Result<bool, CbPricingError> {
    for a in c
        .accounts
        .iter()
        .filter(|a| &a.beneficial_owner == actor && !a.nominee_only)
    {
        for sec in c
            .securities
            .iter()
            .filter(|x| &x.art44_issuer == iss && x.variety == ShortSwingVarietyV16::Stock)
        {
            if entitled_units(s, &a.id, &sec.id, at)? > 0 {
                return Ok(true);
            }
        }
    }
    Ok(false)
}
fn record(
    c: &W16K3aConfigV16,
    s: &mut W16K3aStateV16,
    m: &ShortSwingResetV16,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    let iss = &security(c, &m.series)?.art44_issuer;
    if at == &m.record_at && s.processed.insert(tag("record", &[&m.id.0])) {
        for a in &c.accounts {
            let actor = m.voting_mandates.get(&a.id).unwrap_or(&a.beneficial_owner);
            for sec in c
                .securities
                .iter()
                .filter(|x| &x.art44_issuer == iss && x.variety == ShortSwingVarietyV16::Stock)
            {
                let q = entitled_units(s, &a.id, &sec.id, at)?;
                let votes = s
                    .snapshot
                    .votes
                    .entry((m.id.clone(), actor.clone()))
                    .or_default();
                *votes = votes.checked_add(q).ok_or_else(v11_numeric)?;
            }
        }
    }
    if at == &m.recusal_at && s.processed.insert(tag("recusal", &[&m.id.0])) {
        let mut owners = BTreeSet::new();
        for a in &c.accounts {
            for sec in c.securities.iter().filter(|x| {
                &x.art44_issuer == iss && x.variety == ShortSwingVarietyV16::ConvertibleBond
            }) {
                if entitled_units(s, &a.id, &sec.id, at)? > 0 {
                    owners.insert(a.beneficial_owner.clone());
                }
            }
        }
        for a in &c.accounts {
            if owners.contains(&a.beneficial_owner) {
                s.snapshot.recused.insert((
                    m.id.clone(),
                    m.voting_mandates
                        .get(&a.id)
                        .unwrap_or(&a.beneficial_owner)
                        .clone(),
                ));
            }
        }
    }
    Ok(())
}
fn tally(
    c: &W16K3aConfigV16,
    s: &mut W16K3aStateV16,
    m: &ShortSwingResetV16,
) -> Result<(), CbPricingError> {
    if !s.snapshot.proposed.contains(&m.id) || !s.processed.insert(tag("tally", &[&m.id.0])) {
        return Ok(());
    }
    let mut attendance = 0u128;
    let mut yes = 0u128;
    for ((id, a), (attends, support)) in &s.snapshot.ballots {
        if *id == m.id && *attends && !s.snapshot.recused.contains(&(id.clone(), a.clone())) {
            let q = u128::from(
                *s.snapshot
                    .votes
                    .get(&(id.clone(), a.clone()))
                    .ok_or_else(|| bad("ballot without record"))?,
            );
            attendance = attendance.checked_add(q).ok_or_else(v11_numeric)?;
            if *support {
                yes = yes.checked_add(q).ok_or_else(v11_numeric)?;
            }
        }
    }
    let turnover = m
        .preceding_sessions
        .iter()
        .try_fold(zero(), |n, o| n.plus(&o.turnover_fen))?;
    let volume = m.preceding_sessions.iter().try_fold(0u128, |n, o| {
        n.checked_add(u128::from(o.volume_shares))
            .ok_or_else(v11_numeric)
    })?;
    let average = divide(&turnover, &ExactRatio::integer(volume))?;
    let last = m
        .preceding_sessions
        .last()
        .ok_or_else(|| unresolved("reset observation tail"))?;
    let last = divide(
        &last.turnover_fen,
        &ExactRatio::integer(u128::from(last.volume_shares)),
    )?;
    let current = s
        .snapshot
        .strikes
        .get(&m.series)
        .ok_or_else(|| bad("reset strike absent"))?;
    let lawful = m.proposed_strike.checked_cmp(&average)?.is_ge()
        && m.proposed_strike.checked_cmp(&last)?.is_ge()
        && m.proposed_strike.checked_cmp(&m.contractual_floor)?.is_ge()
        && m.proposed_strike.checked_cmp(current)?.is_le();
    if attendance > 0
        && yes.checked_mul(3).ok_or_else(v11_numeric)?
            >= attendance.checked_mul(2).ok_or_else(v11_numeric)?
        && lawful
    {
        s.snapshot.approved_resets.insert(m.id.clone());
    } else {
        s.snapshot.approved_resets.remove(&m.id);
    }
    // c is deliberately used to keep the final tally bound to the same legal issuer.
    security(c, &m.series)?;
    Ok(())
}
fn effective(s: &mut W16K3aStateV16, m: &ShortSwingResetV16, at: &InstitutionalInstant) {
    if m.effective_at <= *at
        && s.snapshot.approved_resets.contains(&m.id)
        && s.processed.insert(tag("effective", &[&m.id.0]))
    {
        s.snapshot
            .strikes
            .insert(m.series.clone(), m.proposed_strike.clone());
    }
}
fn mandatory_transfer(
    c: &W16K3aConfigV16,
    s: &mut W16K3aStateV16,
    f: &ShortSwingCashFlowV16,
) -> Result<(), CbPricingError> {
    transfer(c, s, &f.from, &f.to, f.currency, &f.amount).map_err(|e| match e {
        CbPricingError::InvalidInput(m) if m.starts_with("infeasible institutional action:") => {
            unresolved("unfunded mandatory cash obligation")
        }
        other => other,
    })
}
fn pay_redemptions(
    c: &W16K3aConfigV16,
    s: &mut W16K3aStateV16,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    let due: Vec<_> = s
        .snapshot
        .pending_redemptions
        .iter()
        .filter(|r| r.pay_at <= *at)
        .cloned()
        .collect();
    for r in due {
        let sec = security(c, &r.series)?;
        let t = sec
            .bond_terms
            .as_ref()
            .ok_or_else(|| bad("redemption bond terms"))?;
        let f = ShortSwingCashFlowV16 {
            id: r.id.clone(),
            from: t.issuer_account.clone(),
            to: r.account.clone(),
            currency: sec.currency,
            amount: r
                .cash_per_unit
                .times(&ExactRatio::integer(u128::from(r.reserved_units)))?,
            record_at: None,
            pay_at: r.pay_at.clone(),
        };
        mandatory_transfer(c, s, &f)?;
        add_units(&mut s.snapshot.retired, &r.series, r.reserved_units)?;
        s.snapshot.pending_redemptions.retain(|x| x.id != r.id);
    }
    Ok(())
}
fn register_trades(
    c: &W16K3aConfigV16,
    s: &mut W16K3aStateV16,
    at: &InstitutionalInstant,
) -> Result<(), CbPricingError> {
    let pending: Vec<_> = s
        .snapshot
        .trades
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            t.registered_at <= *at
                && !c.opening.history.iter().any(|h| h.id == t.id)
                && !s.processed.contains(&tag("registered-trade", &[&t.id.0]))
        })
        .map(|(i, t)| (i, t.clone()))
        .collect();
    for (i, t) in pending {
        let sec = security(c, &t.security)?;
        let sold = if t.side == ShortSwingSideV16::Sell
            && sec.variety == ShortSwingVarietyV16::Stock
            && subject(c, &t.counterparty, &sec.art44_issuer, &t.registered_at)? != t.subject
        {
            same_variety_equivalent_units(&t, t.native_units)?
        } else {
            0
        };
        s.snapshot.trades[i].covered_at_registration =
            coverage_with_sold(c, s, &t.subject, &sec.art44_issuer, &t.registered_at, sold)?;
        s.processed.insert(tag("registered-trade", &[&t.id.0]));
    }
    Ok(())
}
fn flow_is_due(c: &W16K3aConfigV16, s: &W16K3aStateV16, f: &ShortSwingCashFlowV16) -> bool {
    if s.litigation_flows.contains(&f.id) {
        return false;
    }
    let linked: Vec<_> = c.earnings.iter().filter(|e| e.flow_id == f.id).collect();
    linked.is_empty()
        || linked
            .iter()
            .any(|e| s.snapshot.trades.iter().any(|t| t.id == e.trade))
}
fn events(
    c: &W16K3aConfigV16,
    s: &mut W16K3aStateV16,
    at: &InstitutionalInstant,
    finish: bool,
) -> Result<(), CbPricingError> {
    let due: Vec<_> = s
        .snapshot
        .pending
        .iter()
        .filter(|d| d.register_at <= *at)
        .cloned()
        .collect();
    for d in due {
        s.snapshot.lots.push(ShortSwingTitleLotV16 {
            id: d.id.clone(),
            account: d.owner,
            security: d.security,
            units: d.quantity,
            registered_at: d.register_at,
            sale_from: d.sale_from,
        });
        s.snapshot.pending.retain(|x| x.id != d.id);
    }
    register_trades(c, s, at)?;
    for f in c.cash_flows.iter().chain(&c.opening.seeded_cash_flows) {
        if f.pay_at == *at && flow_is_due(c, s, f) && s.processed.insert(tag("flow", &[&f.id])) {
            mandatory_transfer(c, s, f)?;
        }
    }
    for m in &c.resets {
        record(c, s, m, at)?;
        if finish && m.decision_at == *at {
            tally(c, s, m)?;
        }
        effective(s, m, at);
    }
    for call in &c.calls {
        if call.pay_at == *at
            && s.snapshot.live_calls.contains(&call.id)
            && s.processed.insert(tag("callpay", &[&call.id]))
        {
            if s.snapshot
                .lots
                .iter()
                .any(|l| l.security == call.series && l.units > 0 && l.registered_at > *at)
            {
                return Err(unresolved(
                    "call requires resolution of pending bond registration",
                ));
            }
            let rows: Vec<_> = s
                .snapshot
                .lots
                .iter()
                .filter(|l| l.security == call.series && l.units > 0)
                .map(|l| (l.account.clone(), l.units))
                .collect();
            for (a, q) in rows {
                consume(s, &a, &call.series, q, at, false)?;
                s.snapshot
                    .pending_redemptions
                    .push(ShortSwingRedemptionV16 {
                        id: tag("call", &[&call.id, &a.0]),
                        account: a,
                        series: call.series.clone(),
                        reserved_units: q,
                        cash_per_unit: call.redemption_per_unit.clone(),
                        pay_at: at.clone(),
                    });
            }
        }
    }
    pay_redemptions(c, s, at)?;
    s.snapshot.lots.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(())
}
fn enter(
    c: &W16K3aConfigV16,
    input: &W16K3aStateV16,
    n: &ShortSwingNodeV16,
) -> Result<W16K3aStateV16, CbPricingError> {
    validate_short_swing_v16(c, input)?;
    if n.at < input.snapshot.last_at
        || (!input.history.is_empty() && n.at <= input.snapshot.last_at)
    {
        return Err(bad("short-swing node chronology"));
    }
    let mut s = input.clone();
    for action in n
        .stages
        .iter()
        .flat_map(|st| st.actions.iter().map(|(_, a)| a))
    {
        if let ShortSwingActionV16::SueForIssuer { cost_flow_id, .. } = action {
            s.litigation_flows.insert(cost_flow_id.clone());
        }
    }
    let mut dates = BTreeSet::from([n.at.clone()]);
    for f in c.cash_flows.iter().chain(&c.opening.seeded_cash_flows) {
        dates.insert(f.pay_at.clone());
    }
    for m in &c.resets {
        dates.extend([
            m.record_at.clone(),
            m.recusal_at.clone(),
            m.decision_at.clone(),
            m.effective_at.clone(),
        ]);
    }
    dates.extend(s.snapshot.pending.iter().map(|d| d.register_at.clone()));
    dates.extend(s.snapshot.trades.iter().map(|t| t.registered_at.clone()));
    dates.extend(
        s.snapshot
            .pending_redemptions
            .iter()
            .map(|r| r.pay_at.clone()),
    );
    dates.extend(c.calls.iter().map(|call| call.pay_at.clone()));
    for at in dates
        .into_iter()
        .filter(|at| at >= &input.snapshot.last_at && at <= &n.at)
    {
        events(c, &mut s, &at, at < n.at)?;
    }
    s.history.push(HistoryStepV11::Arrive { node: n.index });
    s.snapshot.last_at = n.at.clone();
    reassess(c, &mut s)?;
    Ok(s)
}
fn trade(
    c: &W16K3aConfigV16,
    s: &mut W16K3aStateV16,
    n: &ShortSwingNodeV16,
    a: &ActorIdV11,
    id: &str,
) -> Result<(), CbPricingError> {
    let o = c
        .offers
        .iter()
        .find(|o| o.offer_id == id)
        .ok_or_else(|| bad("offer absent"))?;
    if &o.decision_actor != a
        || o.at != n.at
        || !s.processed.insert(tag("offer", &[id]))
        || !c.calendar.is_business_day(n.at.date)?
    {
        return Err(inst_action("offer authority/time/replay"));
    }
    let sec = security(c, &o.security)?;
    let (buyer, seller) = if o.side == ShortSwingSideV16::Buy {
        (&o.account, &o.counterparty)
    } else {
        (&o.counterparty, &o.account)
    };
    consume(s, seller, &o.security, o.units, &n.at, true)?;
    transfer(c, s, buyer, seller, sec.currency, &o.consideration_minor)?;
    let lotid = tag("trade-title", &[id]);
    s.transferors.insert(lotid.clone(), seller.clone());
    s.snapshot.lots.push(ShortSwingTitleLotV16 {
        id: lotid,
        account: buyer.clone(),
        security: o.security.clone(),
        units: o.units,
        registered_at: o.register_at.clone(),
        sale_from: o.sale_from,
    });
    for (leg, side, name) in [
        (buyer, ShortSwingSideV16::Buy, "buy"),
        (seller, ShortSwingSideV16::Sell, "sell"),
    ] {
        let who = subject(c, leg, &sec.art44_issuer, &o.register_at)?;
        let covered = false; // Frozen by the registration event, not execution or later reset.
        s.snapshot.trades.push(ShortSwingTradeV16 {
            id: ShortSwingTradeIdV16(tag("trade", &[id, name])),
            account: leg.clone(),
            counterparty: if side == ShortSwingSideV16::Buy {
                seller.clone()
            } else {
                buyer.clone()
            },
            security: o.security.clone(),
            side,
            executed_at: o.at.clone(),
            registered_at: o.register_at.clone(),
            native_units: o.units,
            consideration_minor: o.consideration_minor.clone(),
            currency: sec.currency,
            subject: who,
            covered_at_registration: covered,
            same_variety_units_per_native: o.same_variety_units_per_native.clone(),
            frozen_share_equivalents_per_native: o.frozen_share_equivalents_per_native.clone(),
            comparison_fen_per_minor: o.comparison_fen_per_minor.clone(),
            price_includes_accrual: o.price_includes_accrual,
            exclusion: None,
        });
    }
    register_trades(c, s, &n.at)?;
    s.snapshot.trades.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(())
}
struct Conversion<'a> {
    account: &'a ShortSwingAccountIdV16,
    series: &'a ShortSwingSecurityIdV16,
    units: u64,
    id: &'a str,
}
fn convert(
    c: &W16K3aConfigV16,
    s: &mut W16K3aStateV16,
    n: &ShortSwingNodeV16,
    a: &ActorIdV11,
    e: Conversion<'_>,
) -> Result<(), CbPricingError> {
    owns(c, a, e.account)?;
    let sec = security(c, e.series)?;
    let t = sec
        .bond_terms
        .as_ref()
        .ok_or_else(|| bad("conversion terms missing"))?;
    if e.units == 0
        || e.id.is_empty()
        || n.at < t.conversion_from
        || n.at > t.conversion_through
        || !c.calendar.is_business_day(n.at.date)?
        || c.calls.iter().any(|call| {
            call.series == *e.series
                && s.snapshot.live_calls.contains(&call.id)
                && n.at > call.last_convert_at
        })
        || !s.processed.insert(tag("delivery", &[e.id]))
    {
        return Err(inst_action("conversion clock/quantity/call"));
    }
    let (registered, sale) = t
        .delivery_schedule
        .get(&n.at)
        .ok_or_else(|| unresolved("missing resolved delivery schedule"))?;
    let entitled = InstitutionalInstant {
        date: c.calendar.advance_business_days(n.at.date, 1)?,
        phase: 0,
        sequence: 0,
    };
    if registered < &entitled {
        return Err(unresolved(
            "registration precedes resolved next-session entitlement",
        ));
    }
    let strike = s.snapshot.strikes[e.series].clone();
    let principal = t
        .principal_per_unit
        .times(&ExactRatio::integer(u128::from(e.units)))?;
    let q = u64::try_from(divide(&principal, &strike)?.floor()?).map_err(|_| v11_numeric())?;
    let residual = principal.minus(&strike.times(&ExactRatio::integer(u128::from(q)))?)?;
    consume(s, e.account, e.series, e.units, &n.at, false)?;
    add_units(&mut s.snapshot.retired, e.series, e.units)?;
    let underlying = sec
        .underlying
        .as_ref()
        .ok_or_else(|| bad("conversion underlying"))?;
    if sec.variety == ShortSwingVarietyV16::ExchangeableBond {
        consume(
            s,
            t.exchange_source_account
                .as_ref()
                .ok_or_else(|| bad("EB source"))?,
            underlying,
            q,
            &n.at,
            false,
        )?;
    } else {
        add_units(&mut s.snapshot.issued, underlying, q)?;
    }
    transfer(c, s, &t.issuer_account, e.account, sec.currency, &residual)?;
    s.entitlements
        .insert(e.id.to_owned(), (n.at.clone(), entitled));
    s.snapshot.pending.push(ShortSwingDeliveryV16 {
        id: e.id.to_owned(),
        owner: e.account.clone(),
        security: underlying.clone(),
        quantity: q,
        register_at: registered.clone(),
        sale_from: *sale,
        frozen_strike: strike,
        retired_bond_units: e.units,
        residual_minor: residual,
    });
    Ok(())
}
struct Collection<'a> {
    id: &'a ShortSwingRecoveryIdV16,
    payer: &'a ShortSwingAccountIdV16,
    amount: &'a ExactRatio,
    by_board: bool,
}
fn collect(
    c: &W16K3aConfigV16,
    s: &mut W16K3aStateV16,
    n: &ShortSwingNodeV16,
    a: &ActorIdV11,
    payment: Collection<'_>,
) -> Result<(), CbPricingError> {
    let Collection {
        id,
        payer,
        amount,
        by_board,
    } = payment;
    positive(amount)?;
    let r = s
        .snapshot
        .recoveries
        .get(id)
        .cloned()
        .ok_or_else(|| bad("recovery root absent"))?;
    if !r.obligor_accounts.contains(payer) || amount.checked_cmp(&r.outstanding_fen)?.is_gt() {
        return Err(inst_action("recovery root cap/payer"));
    }
    if by_board {
        board(c, a, &r.issuer)?;
        let collected = s
            .paid_by
            .get(&(id.clone(), payer.clone()))
            .cloned()
            .unwrap_or_else(zero)
            .plus(amount)?;
        let mut authorized = false;
        for mandate in c.collection_authorities.iter().filter(|m| {
            m.recovery == *id
                && m.payer == *payer
                && m.from <= n.at
                && n.at <= m.through
                && !m.authority_source.is_empty()
        }) {
            if collected.checked_cmp(&mandate.maximum_fen)?.is_le() {
                authorized = true;
            }
        }
        if !authorized {
            return Err(inst_action(
                "no effective payer/amount-bound collection mandate",
            ));
        }
    } else {
        owns(c, a, payer)?;
    }
    transfer(
        c,
        s,
        payer,
        &issuer(c, &r.issuer)?.cash_account,
        ShortSwingCurrencyV16::CnyFen,
        amount,
    )?;
    let assessment = assess_short_swing_v16(c, s)?;
    s.finalized_pairs.insert(
        id.clone(),
        assessment
            .pairs
            .into_iter()
            .filter(|p| {
                s.snapshot.trades.iter().any(|t| {
                    t.id == p.buy
                        && t.subject == r.subject
                        && security(c, &t.security).is_ok_and(|sec| sec.art44_issuer == r.issuer)
                })
            })
            .collect(),
    );
    let paid = s
        .paid_by
        .entry((id.clone(), payer.clone()))
        .or_insert(zero());
    *paid = paid.plus(amount)?;
    let r = s
        .snapshot
        .recoveries
        .get_mut(id)
        .expect("existing recovery");
    r.paid_fen = r.paid_fen.plus(amount)?;
    if let Some(scope) = s.demand_scope.get_mut(id) {
        *scope = scope.minus(&minimum(scope, amount)?)?;
    }
    if let Some(scope) = s.suit_scope.get_mut(id) {
        *scope = scope.minus(&minimum(scope, amount)?)?;
    }
    balances(r, s.refund_paid.get(id).unwrap_or(&zero()))?;
    if by_board && r.outstanding_fen.numerator == 0 {
        r.board_executed_at = Some(n.at.clone());
    }
    Ok(())
}
fn apply(
    c: &W16K3aConfigV16,
    s: &mut W16K3aStateV16,
    n: &ShortSwingNodeV16,
    stage: usize,
    action: usize,
) -> Result<(), CbPricingError> {
    let st = &n.stages[stage];
    let (id, act) = &st.actions[action];
    let a = &st.actor;
    match act {
        ShortSwingActionV16::Wait => {}
        ShortSwingActionV16::Trade { offer_id } => trade(c, s, n, a, offer_id)?,
        ShortSwingActionV16::Convert {
            account,
            series,
            units,
            delivery_id,
        } => convert(
            c,
            s,
            n,
            a,
            Conversion {
                account,
                series,
                units: *units,
                id: delivery_id,
            },
        )?,
        ShortSwingActionV16::Put {
            account,
            series,
            units,
            election_id,
        } => {
            owns(c, a, account)?;
            let sec = security(c, series)?;
            let t = sec.bond_terms.as_ref().ok_or_else(|| bad("put terms"))?;
            let (cash, pay) = t
                .put_schedule
                .get(&n.at)
                .ok_or_else(|| inst_action("put window closed"))?;
            if *units == 0 || !s.processed.insert(tag("put", &[election_id])) {
                return Err(inst_action("put replay/quantity"));
            }
            consume(s, account, series, *units, &n.at, false)?;
            s.snapshot
                .pending_redemptions
                .push(ShortSwingRedemptionV16 {
                    id: election_id.clone(),
                    account: account.clone(),
                    series: series.clone(),
                    reserved_units: *units,
                    cash_per_unit: cash.clone(),
                    pay_at: pay.clone(),
                });
        }
        ShortSwingActionV16::ProposeReset { meeting } => {
            let m = c
                .resets
                .iter()
                .find(|m| &m.id == meeting)
                .ok_or_else(|| bad("meeting absent"))?;
            board(c, a, &security(c, &m.series)?.art44_issuer)?;
            if n.at > m.instructions_through || !s.snapshot.proposed.insert(meeting.clone()) {
                return Err(inst_action("reset proposal clock/replay"));
            }
        }
        ShortSwingActionV16::VoteReset {
            meeting,
            attends,
            yes,
        } => {
            let m = c
                .resets
                .iter()
                .find(|m| &m.id == meeting)
                .ok_or_else(|| bad("meeting absent"))?;
            let key = (meeting.clone(), a.clone());
            if !s.snapshot.proposed.contains(meeting)
                || n.at < m.recusal_at
                || n.at > m.instructions_through
                || (*yes && !*attends)
                || !s.snapshot.votes.contains_key(&key)
                || s.snapshot.recused.contains(&key)
                || s.snapshot.ballots.contains_key(&key)
            {
                return Err(inst_action("reset ballot authority/clock"));
            }
            s.snapshot.ballots.insert(key, (*attends, *yes));
        }
        ShortSwingActionV16::AnnounceCall { call_id }
        | ShortSwingActionV16::WaiveCall { call_id } => {
            let call = c
                .calls
                .iter()
                .find(|x| &x.id == call_id)
                .ok_or_else(|| bad("call absent"))?;
            board(c, a, &security(c, &call.series)?.art44_issuer)?;
            if matches!(act, ShortSwingActionV16::AnnounceCall { .. }) {
                if n.at != call.announce_at
                    || !s.processed.insert(tag("callannounce", &[call_id]))
                    || s.processed.contains(&tag("callwaive", &[call_id]))
                {
                    return Err(inst_action("call announcement clock/replay"));
                }
                s.snapshot.live_calls.insert(call_id.clone());
            } else {
                if n.at > call.waiver_through || !s.snapshot.live_calls.remove(call_id) {
                    return Err(inst_action("call waiver clock"));
                }
                s.processed.insert(tag("callwaive", &[call_id]));
            }
        }
        ShortSwingActionV16::Remit {
            recovery,
            payer,
            fen,
        }
        | ShortSwingActionV16::BoardCollect {
            recovery,
            payer,
            fen,
        } => collect(
            c,
            s,
            n,
            a,
            Collection {
                id: recovery,
                payer,
                amount: fen,
                by_board: matches!(act, ShortSwingActionV16::BoardCollect { .. }),
            },
        )?,
        ShortSwingActionV16::Refund {
            recovery,
            payee,
            fen,
        } => {
            positive(fen)?;
            let r = s
                .snapshot
                .recoveries
                .get(recovery)
                .cloned()
                .ok_or_else(|| bad("refund root absent"))?;
            board(c, a, &r.issuer)?;
            if c.reassessment_refund_authority.is_empty() || fen.checked_cmp(&r.refund_fen)?.is_gt()
            {
                return Err(inst_action("refund amount/authority"));
            }
            let key = (recovery.clone(), payee.clone());
            let refunded = s.refunded_by.get(&key).cloned().unwrap_or_else(zero);
            let paid = s
                .paid_by
                .get(&key)
                .cloned()
                .unwrap_or_else(zero)
                .minus(&refunded)?;
            if fen.checked_cmp(&paid)?.is_gt() {
                return Err(inst_action("refund exceeds actual payer contribution"));
            }
            transfer(
                c,
                s,
                &issuer(c, &r.issuer)?.cash_account,
                payee,
                ShortSwingCurrencyV16::CnyFen,
                fen,
            )?;
            s.refunded_by.insert(key, refunded.plus(fen)?);
            let f = s.refund_paid.entry(recovery.clone()).or_insert(zero());
            *f = f.plus(fen)?;
            balances(s.snapshot.recoveries.get_mut(recovery).expect("root"), f)?;
        }
        ShortSwingActionV16::DemandRecovery { recovery } => {
            let r = s
                .snapshot
                .recoveries
                .get(recovery)
                .cloned()
                .ok_or_else(|| bad("demand root absent"))?;
            if !shareholder(c, s, a, &r.issuer, &n.at)? || r.outstanding_fen.numerator == 0 {
                return Err(inst_action("Art.44 shareholder demand standing/scope"));
            }
            s.snapshot
                .shareholder_demands
                .entry((recovery.clone(), a.clone()))
                .or_insert(n.at.clone());
            let r = s.snapshot.recoveries.get_mut(recovery).expect("root");
            if r.demand_received_at.is_none()
                || s.demand_scope
                    .get(recovery)
                    .is_some_and(|q| q.numerator == 0)
            {
                r.demand_received_at = Some(n.at.clone());
                s.demand_scope
                    .insert(recovery.clone(), r.outstanding_fen.clone());
            }
        }
        ShortSwingActionV16::SueForIssuer {
            recovery,
            cost_flow_id,
        } => {
            let r = s
                .snapshot
                .recoveries
                .get(recovery)
                .cloned()
                .ok_or_else(|| bad("suit root absent"))?;
            let received = r
                .demand_received_at
                .as_ref()
                .ok_or_else(|| inst_action("no received board demand"))?;
            let raw = received.date.add_days(30);
            let deadline = c
                .board_demand_holiday_extensions
                .get(&raw)
                .copied()
                .unwrap_or(raw);
            if n.at.date <= deadline
                || r.outstanding_fen.numerator == 0
                || s.demand_scope
                    .get(recovery)
                    .is_none_or(|q| q.numerator == 0)
                || r.shareholder_suit.is_some()
                || !shareholder(c, s, a, &r.issuer, &n.at)?
            {
                return Err(inst_action("Art.44 suit deadline/scope/standing"));
            }
            let f = c
                .cash_flows
                .iter()
                .find(|f| &f.id == cost_flow_id)
                .ok_or_else(|| bad("litigation cost flow missing"))?;
            owns(c, a, &f.from)?;
            if f.pay_at != n.at
                || c.earnings.iter().any(|e| &e.flow_id == cost_flow_id)
                || !s.processed.insert(tag("litigation", &[cost_flow_id]))
            {
                return Err(unresolved("unique action-bound litigation cost required"));
            }
            transfer(c, s, &f.from, &f.to, f.currency, &f.amount)?;
            s.processed.insert(tag("flow", &[cost_flow_id]));
            s.snapshot
                .recoveries
                .get_mut(recovery)
                .expect("root")
                .shareholder_suit = Some(a.clone());
            s.suit_scope.insert(
                recovery.clone(),
                minimum(&r.outstanding_fen, &s.demand_scope[recovery])?,
            );
        }
    }
    s.history.push(HistoryStepV11::Choose {
        node: n.index,
        stage,
        actor: a.clone(),
        action_id: id.clone(),
    });
    Ok(())
}
fn finish(
    c: &W16K3aConfigV16,
    input: &W16K3aStateV16,
    n: &ShortSwingNodeV16,
) -> Result<W16K3aStateV16, CbPricingError> {
    let mut s = input.clone();
    events(c, &mut s, &n.at, true)?;
    reassess(c, &mut s)?;
    let matched = assess_short_swing_v16(c, &s)?;
    for id in &n.judgment_ids {
        let j = c
            .judgments
            .iter()
            .find(|j| &j.id == id)
            .ok_or_else(|| bad("judgment absent"))?;
        if j.at != n.at
            || j.authority_source.is_empty()
            || !s.processed.insert(tag("judgment", &[id]))
        {
            return Err(bad("judgment chronology/replay/authority"));
        }
        j.collectible_fen.checked()?;
        let r = s
            .snapshot
            .recoveries
            .get_mut(&j.recovery)
            .ok_or_else(|| bad("judgment root absent"))?;
        if j.collectible_fen.checked_cmp(&r.finalized_fen)?.is_lt()
            && c.reassessment_refund_authority.is_empty()
        {
            return Err(unresolved(
                "downward reassessment requires refund authority",
            ));
        }
        r.finalized_fen = j.collectible_fen.clone();
        r.obligor_accounts
            .extend(j.jointly_liable_accounts.iter().cloned());
        balances(r, s.refund_paid.get(&r.id).unwrap_or(&zero()))?;
        s.judged_base.insert(
            j.recovery.clone(),
            (r.assessed_fen.clone(), r.finalized_fen.clone()),
        );
        let scope_issuer = r.issuer.clone();
        let scope_subject = r.subject.clone();
        s.finalized_pairs.insert(
            j.recovery.clone(),
            matched
                .pairs
                .iter()
                .filter(|p| {
                    s.snapshot.trades.iter().any(|t| {
                        t.id == p.buy
                            && t.subject == scope_subject
                            && security(c, &t.security)
                                .is_ok_and(|sec| sec.art44_issuer == scope_issuer)
                    })
                })
                .cloned()
                .collect(),
        );
    }
    validate_short_swing_v16(c, &s)?;
    Ok(s)
}
fn check_node(c: &W16K3aConfigV16, n: &ShortSwingNodeV16) -> Result<(), CbPricingError> {
    for st in &n.stages {
        if st.actor.0.is_empty() || st.actions.len() > c.max_actions_per_stage {
            return Err(bad("stage actor/menu bound"));
        }
        unique(st.actions.iter().map(|x| x.0.as_str()))?;
    }
    unique(n.judgment_ids.iter().map(String::as_str))?;
    Ok(())
}
/// Replay exactly one selected action per stage through the same kernel as the game.
pub fn advance_short_swing_v16(
    c: &W16K3aConfigV16,
    s: &W16K3aStateV16,
    n: &ShortSwingNodeV16,
    choices: &[ShortSwingChoiceV16],
) -> Result<W16K3aTransitionV16, CbPricingError> {
    validate_config(c)?;
    check_node(c, n)?;
    let mut chosen = BTreeMap::new();
    for choice in choices {
        if chosen.insert(choice.stage, &choice.action_id).is_some() {
            return Err(bad("duplicate stage choice"));
        }
    }
    if chosen.len() != n.stages.len() || chosen.keys().any(|k| *k >= n.stages.len()) {
        return Err(bad("missing/extraneous stage choice"));
    }
    let mut next = enter(c, s, n)?;
    for (k, st) in n.stages.iter().enumerate() {
        let a = st
            .actions
            .iter()
            .position(|x| &x.0 == chosen[&k])
            .ok_or_else(|| bad("unknown menu action"))?;
        apply(c, &mut next, n, k, a)?;
    }
    let state = finish(c, &next, n)?;
    let before = totals(s)?;
    let currency_residual = totals(&state)?
        .into_iter()
        .map(|(ccy, v)| {
            Ok((
                ccy,
                v.checked_sub(before.get(&ccy).unwrap_or(&ExactValueV11::from_fen(0)?))?,
            ))
        })
        .collect::<Result<_, CbPricingError>>()?;
    let mut share_residual = BTreeMap::new();
    let mut bond_residual = BTreeMap::new();
    for sec in &c.securities {
        if sec.bond_terms.is_some() {
            bond_residual.insert(sec.id.clone(), 0);
        } else {
            share_residual.insert(sec.id.clone(), 0);
        }
    }
    Ok(W16K3aTransitionV16 {
        state,
        currency_residual,
        share_residual,
        bond_residual,
        claim_residual_fen: ExactValueV11::from_fen(0)?,
    })
}

fn actors(c: &W16K3aConfigV16, nodes: &[ShortSwingNodeV16]) -> Vec<ActorIdV11> {
    let mut out = BTreeSet::new();
    for a in &c.accounts {
        out.extend([
            a.beneficial_owner.clone(),
            a.decision_actor.clone(),
            a.registered_holder.clone(),
        ]);
    }
    for p in &c.products {
        out.extend([p.manager.clone(), p.controller.clone()]);
    }
    for i in &c.issuers {
        out.extend([i.issuer.clone(), i.board.clone()]);
    }
    for sec in &c.securities {
        out.insert(sec.obligor.clone());
    }
    for m in &c.resets {
        out.extend(m.voting_mandates.values().cloned());
    }
    for u in &c.utilities {
        out.insert(u.actor.clone());
        out.extend(u.economic_owner_weights.keys().cloned());
    }
    for n in nodes {
        out.extend(n.stages.iter().map(|s| s.actor.clone()));
    }
    out.into_iter().collect()
}
fn terminal(
    c: &W16K3aConfigV16,
    s: &W16K3aStateV16,
    n: &ShortSwingNodeV16,
    actors: &[ActorIdV11],
) -> Result<V11Values, CbPricingError> {
    validate_short_swing_v16(c, s)?;
    if let Some(tails) = &n.exact_continuation_fen {
        let v = tails
            .get(&s.history)
            .ok_or_else(|| unresolved("missing exact terminal-history continuation"))?;
        if v.keys().cloned().collect::<BTreeSet<_>>() != actors.iter().cloned().collect() {
            return Err(bad("continuation actor set incomplete"));
        }
        for x in v.values() {
            ExactValueV11::new(x.numerator, x.denominator)?;
        }
        return Ok(v.clone());
    }
    if !s.snapshot.pending.is_empty()
        || s.snapshot
            .lots
            .iter()
            .any(|l| l.units > 0 && l.registered_at > n.at)
        || c.calls.iter().any(|call| {
            s.snapshot.live_calls.contains(&call.id)
                && !s.processed.contains(&tag("callpay", &[&call.id]))
        })
        || c.resets.iter().any(|m| {
            s.snapshot.proposed.contains(&m.id)
                && (!s.processed.contains(&tag("tally", &[&m.id.0]))
                    || (s.snapshot.approved_resets.contains(&m.id)
                        && !s.processed.contains(&tag("effective", &[&m.id.0]))))
        })
        || !s.snapshot.pending_redemptions.is_empty()
        || c.cash_flows
            .iter()
            .chain(&c.opening.seeded_cash_flows)
            .any(|f| flow_is_due(c, s, f) && !s.processed.contains(&tag("flow", &[&f.id])))
        || s.snapshot
            .recoveries
            .values()
            .any(|r| r.outstanding_fen.numerator > 0 || r.refund_fen.numerator > 0)
        || s.snapshot.trades.iter().any(|t| {
            t.exclusion
                .as_ref()
                .is_none_or(|e| e.anti_abuse_exception_applies)
                && within_short_swing_window_v16(t.registered_at.date, n.at.date, &c.window)
                    .unwrap_or(true)
        })
    {
        return Err(unresolved(
            "unclosed title/cash/recovery/matching tail needs exact history continuation",
        ));
    }
    let mut wealth: V11Values = actors
        .iter()
        .map(|a| Ok((a.clone(), ExactValueV11::from_fen(0)?)))
        .collect::<Result<_, CbPricingError>>()?;
    let fx = |ccy: &ShortSwingCurrencyV16| -> Result<ExactRatio, CbPricingError> {
        if *ccy == ShortSwingCurrencyV16::CnyFen {
            Ok(ExactRatio::integer(1))
        } else {
            let x = n
                .terminal_fx_fen
                .get(ccy)
                .ok_or_else(|| unresolved("terminal FX mark missing"))?;
            positive(x)?;
            Ok(x.clone())
        }
    };
    for ((id, ccy), cash) in &s.snapshot.cash {
        let a = &account(c, id)?.beneficial_owner;
        let v = wealth.get_mut(a).ok_or_else(|| bad("cash owner omitted"))?;
        *v = v.checked_add(&value(cash)?.scale(&fx(ccy)?)?)?;
    }
    let mut marks = BTreeMap::new();
    for sec in &c.securities {
        let held = s
            .snapshot
            .lots
            .iter()
            .filter(|l| l.security == sec.id)
            .any(|l| l.units > 0);
        if !held {
            continue;
        }
        let mark = n
            .terminal_prices_fen
            .get(&sec.id)
            .ok_or_else(|| unresolved("terminal security mark missing"))?;
        let price = match mark {
            ShortSwingMarkV16::FixedPerUnitFen(p) => p.checked()?,
            ShortSwingMarkV16::ResidualEquity {
                issuer: iss,
                operating_assets_ex_cash_fen,
            } => {
                if sec.variety != ShortSwingVarietyV16::Stock || sec.art44_issuer != *iss {
                    return Err(bad("residual equity mark issuer/security mismatch"));
                }
                if c.securities
                    .iter()
                    .filter(|x| x.art44_issuer == *iss && x.variety == ShortSwingVarietyV16::Stock)
                    .count()
                    != 1
                {
                    return Err(unresolved(
                        "multi-line residual equity needs resolved mark allocation",
                    ));
                }
                let i = issuer(c, iss)?;
                let mut assets = value(operating_assets_ex_cash_fen)?;
                for ((a, ccy), cash) in &s.snapshot.cash {
                    if *a == i.cash_account {
                        assets = assets.checked_add(&value(cash)?.scale(&fx(ccy)?)?)?;
                    }
                }
                for bond in c
                    .securities
                    .iter()
                    .filter(|b| b.obligor == *iss && b.bond_terms.is_some())
                {
                    let live = s
                        .snapshot
                        .lots
                        .iter()
                        .filter(|l| l.security == bond.id)
                        .try_fold(0u128, |n, l| {
                            n.checked_add(u128::from(l.units)).ok_or_else(v11_numeric)
                        })?;
                    if live > 0 {
                        let Some(ShortSwingMarkV16::FixedPerUnitFen(p)) =
                            n.terminal_prices_fen.get(&bond.id)
                        else {
                            return Err(unresolved("issuer debt mark required"));
                        };
                        assets =
                            assets.checked_sub(&value(&p.times(&ExactRatio::integer(live))?)?)?;
                    }
                }
                let denominator = u128::from(i.opening_issued_shares)
                    .checked_add(u128::from(*s.snapshot.issued.get(&sec.id).unwrap_or(&0)))
                    .ok_or_else(v11_numeric)?;
                divide(&ratio(&assets)?, &ExactRatio::integer(denominator))?
            }
        };
        marks.insert(sec.id.clone(), price);
    }
    for lot in &s.snapshot.lots {
        if lot.units > 0 {
            let a = &account(c, &lot.account)?.beneficial_owner;
            let v = wealth
                .get_mut(a)
                .ok_or_else(|| bad("title owner omitted"))?;
            *v = v.checked_add(&value(
                &marks[&lot.security].times(&ExactRatio::integer(u128::from(lot.units)))?,
            )?)?;
        }
    }
    let mut values = wealth.clone();
    for u in &c.utilities {
        let mut v = u.explicit_constant_fen.clone();
        for (owner, w) in &u.economic_owner_weights {
            v = v.checked_add(
                &wealth
                    .get(owner)
                    .ok_or_else(|| bad("utility economic owner omitted"))?
                    .scale(w)?,
            )?;
        }
        values.insert(u.actor.clone(), v);
    }
    Ok(values)
}
struct ShortSwingGame<'a> {
    cfg: &'a W16K3aConfigV16,
    initial: &'a W16K3aStateV16,
    nodes: &'a [ShortSwingNodeV16],
    actors: Vec<ActorIdV11>,
}
impl V11Game for ShortSwingGame<'_> {
    type State = W16K3aStateV16;
    fn initial(&self) -> Self::State {
        self.initial.clone()
    }
    fn initial_history(&self) -> HistoryV11 {
        self.initial.history.clone()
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
        let st = &self.nodes[n].stages[k];
        (&st.actor, st.actions.iter().map(|a| a.0.as_str()).collect())
    }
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
        let mut next = s.clone();
        apply(self.cfg, &mut next, &self.nodes[n], k, a)?;
        Ok(next)
    }
    fn finish(&self, s: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        finish(self.cfg, s, &self.nodes[n])
    }
    fn terminal(&self, s: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        terminal(self.cfg, s, &self.nodes[n], &self.actors)
    }
    fn actors(&self) -> Vec<ActorIdV11> {
        self.actors.clone()
    }
    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        if self.nodes[n].index != n {
            return Err(bad("node index mismatch"));
        }
        check_node(self.cfg, &self.nodes[n])
    }
}
fn exact_limits(c: &W16K3aConfigV16) -> ExactVerifyConfigV11 {
    ExactVerifyConfigV11 {
        scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
        epsilon_fen: zero(),
        ..c.limits.clone()
    }
}
/// Solve the finite public-history game and attach its exact all-subgame certificate.
pub fn solve_short_swing_game_v16(
    c: &W16K3aConfigV16,
    initial: &W16K3aStateV16,
    nodes: &[ShortSwingNodeV16],
) -> Result<ExactGameResultV11, CbPricingError> {
    validate_config(c)?;
    validate_short_swing_v16(c, initial)?;
    let g = ShortSwingGame {
        cfg: c,
        initial,
        nodes,
        actors: actors(c, nodes),
    };
    let limits = exact_limits(c);
    let mut result = v11_solve(&g, &limits, c.max_actions_per_stage)?;
    let certificate = v11_verify(&g, &limits, c.max_actions_per_stage, &result.policy)?;
    if certificate.coverage != ExactCoverageV11::Complete
        || certificate.epsilon_equilibrium != Some(true)
        || certificate
            .actors
            .iter()
            .any(|d| d.root_gain_fen.numerator != 0 || d.max_subgame_gain_fen.numerator != 0)
    {
        return Err(unresolved(
            "exact whole-strategy certificate incomplete/nonzero",
        ));
    }
    result.certificate = Some(certificate);
    Ok(result)
}
/// Incomplete verification returns `None`, never a fabricated zero deviation.
pub fn verify_short_swing_deviation_v16(
    c: &W16K3aConfigV16,
    initial: &W16K3aStateV16,
    nodes: &[ShortSwingNodeV16],
    profile: &ExactProfileV11,
) -> Result<W16K3aDeviationReportV16, CbPricingError> {
    validate_config(c)?;
    validate_short_swing_v16(c, initial)?;
    let g = ShortSwingGame {
        cfg: c,
        initial,
        nodes,
        actors: actors(c, nodes),
    };
    let certificate = v11_verify(&g, &exact_limits(c), c.max_actions_per_stage, profile)?;
    let max_unilateral_deviation_fen = if certificate.coverage == ExactCoverageV11::Complete {
        let mut maximum = zero();
        for d in &certificate.actors {
            if d.max_subgame_gain_fen.checked_cmp(&maximum)?.is_gt() {
                maximum = d.max_subgame_gain_fen.clone();
            }
        }
        Some(maximum)
    } else {
        None
    };
    Ok(W16K3aDeviationReportV16 {
        certificate,
        max_unilateral_deviation_fen,
    })
}

pub type ShortSwingCsrc219Config = W16K3aConfigV16;
pub type ShortSwingCsrc219State = W16K3aStateV16;
pub type ShortSwingCsrc219Transition = W16K3aTransitionV16;
pub type ShortSwingCsrc219DeviationReport = W16K3aDeviationReportV16;
pub type ShortSwingNode = ShortSwingNodeV16;
pub type ShortSwingStage = ShortSwingStageV16;
pub type ShortSwingChoice = ShortSwingChoiceV16;
pub type ShortSwingAction = ShortSwingActionV16;
pub type ShortSwingAssessment = ShortSwingAssessmentV16;

pub use self::advance_short_swing_v16 as advance_short_swing_csrc219;
pub use self::assess_short_swing_v16 as assess_short_swing_csrc219;
pub use self::initialize_short_swing_v16 as initialize_short_swing_csrc219;
pub use self::solve_short_swing_game_v16 as solve_short_swing_csrc219_game;
pub use self::validate_short_swing_v16 as validate_short_swing_csrc219;
pub use self::verify_short_swing_deviation_v16 as verify_short_swing_csrc219_deviation;
