//! SPC Fa-Shi (2022) No. 2 securities-misrepresentation and EBL ledgers.
//!
//! The module deliberately keeps the legal ledger in exact rational arithmetic.  It is
//! an event-book adapter (rather than a market-pricing model): invalid clocks, evidence,
//! title, or rank transitions are rejected before a transition is made.

use super::exact_largest_remainder;
use crate::calendar::ChinaExchangeCalendar;
use crate::errors::CbPricingError;
use crate::governance::Fen;
use crate::governance::{
    ActorIdV11, CertificateScopeV11, ExactCertificateV11, ExactCoverageV11, ExactEdgeV11,
    ExactGameResultV11, ExactProfileV11, ExactRatio, ExactValueV11, ExactVerifyConfigV11,
    HistoryStepV11, HistoryV11, V11Game, V11Values,
};
use ql_time::{BusinessDayConvention, Date};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

fn invalid(message: impl Into<String>) -> CbPricingError {
    CbPricingError::InvalidInput(message.into())
}

fn zero() -> ExactRatio {
    ExactRatio::integer(0)
}

fn positive(x: &ExactRatio) -> bool {
    x.numerator != 0
}

fn le(a: &ExactRatio, b: &ExactRatio) -> Result<bool, CbPricingError> {
    Ok(a.checked_cmp(b)? != Ordering::Greater)
}

fn eq(a: &ExactRatio, b: &ExactRatio) -> Result<bool, CbPricingError> {
    Ok(a.checked_cmp(b)? == Ordering::Equal)
}

fn sub(a: &ExactRatio, b: &ExactRatio) -> Result<ExactRatio, CbPricingError> {
    if !le(b, a)? {
        return Err(invalid("negative exact ledger balance"));
    }
    a.minus(b)
}

fn ratio_sum<I>(xs: I) -> Result<ExactRatio, CbPricingError>
where
    I: IntoIterator<Item = ExactRatio>,
{
    xs.into_iter().try_fold(zero(), |a, b| a.plus(&b))
}

fn nonempty(s: &str, what: &str) -> Result<(), CbPricingError> {
    if s.is_empty() {
        Err(invalid(format!("empty {what}")))
    } else {
        Ok(())
    }
}

fn unique<I>(ids: I, what: &str) -> Result<(), CbPricingError>
where
    I: IntoIterator<Item = String>,
{
    let mut seen = BTreeSet::new();
    for id in ids {
        if id.is_empty() || !seen.insert(id) {
            return Err(invalid(format!("empty/duplicate {what} id")));
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Spc2022StatementKindV17 {
    FalseRecord,
    Misleading,
    Omission,
    LateDisclosure,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Spc2022TradeSideV17 {
    Buy,
    Sell,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Spc2022ExclusionFlagV17 {
    PreStatement,
    PostDisclosure,
    PostCorrection,
    KnowledgeOrInsider,
    UnrelatedEvent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Spc2022LiabilityRoleV17 {
    Issuer,
    Controller,
    DirectorSupervisorOfficer,
    Sponsor,
    Underwriter,
    Auditor,
    SecuritiesServiceProvider,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Spc2022ClaimOriginV17 {
    OriginalCbDebt,
    ConvertedShareTort,
    OrdinaryShareholderTort,
    GuaranteeRecourse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Spc2022ClaimRankV17 {
    TrustPropertyAdministration,
    SecuredCbCollateral,
    EmployeeTaxSocial,
    OrdinaryCbTort,
    EquityConvertedShare,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Spc2022ActionV17 {
    Wait,
    DiscloseCorrect { statement_id: String },
    SubmitEvidence { evidence_id: String },
    ElectAcceptAdvance { advance_id: String, accept: bool },
    OptOut { representative_id: String },
    AuthorizeRegisterSra { representative_id: String },
    AdmitContestCausation { finding_id: String, admit: bool },
    PostSponsorAuditorPayment { party: ActorIdV11, fen: ExactRatio },
    AllocateWaterfall { pool_id: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022FalseStatementV17 {
    pub id: String,
    pub security_or_series: String,
    pub issuer: ActorIdV11,
    pub kind: Spc2022StatementKindV17,
    pub materiality_evidence: String,
    pub implementation_at: crate::governance::InstitutionalInstant,
    pub disclosure_at: Option<crate::governance::InstitutionalInstant>,
    pub correction_at: Option<crate::governance::InstitutionalInstant>,
    pub source_authority: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022MarketRowV17 {
    pub date: Date,
    pub close_fen: ExactRatio,
    pub traded_volume_units: u64,
    pub free_float_units: u64,
    pub expected_benchmark_close_fen: Option<ExactRatio>,
    pub source: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022TradeV17 {
    pub id: String,
    pub investor: ActorIdV11,
    pub account: ActorIdV11,
    pub security_or_series: String,
    pub side: Spc2022TradeSideV17,
    pub at: crate::governance::InstitutionalInstant,
    pub units: u64,
    pub unit_price_fen: ExactRatio,
    pub commission_fen: ExactRatio,
    pub stamp_tax_fen: ExactRatio,
    pub source: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022ConversionV17 {
    pub bond_id: String,
    pub holder: ActorIdV11,
    pub conversion_at: crate::governance::InstitutionalInstant,
    pub face_fen: ExactRatio,
    pub conversion_price_fen: ExactRatio,
    pub whole_shares: u64,
    pub cash_tail_fen: ExactRatio,
    pub economic_exposure_id: String,
    pub cb_acquisition_basis_fen: ExactRatio,
    pub conversion_date_cb_mark_fen: ExactRatio,
    pub carried_share_basis_per_share_fen: ExactRatio,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022CausationFindingV17 {
    pub statement_id: String,
    pub investor: ActorIdV11,
    pub linked_trade_ids: Vec<String>,
    pub transaction_causation: bool,
    pub exclusion_flags: BTreeSet<Spc2022ExclusionFlagV17>,
    pub loss_causation_evidence: String,
    pub economic_exposure_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022ProvedDeductionsV17 {
    pub market_deduction_fen: ExactRatio,
    pub index_deduction_fen: ExactRatio,
    pub industry_deduction_fen: ExactRatio,
    pub issuer_event_deduction_fen: ExactRatio,
    pub other_cause_deduction_fen: ExactRatio,
    pub evidence_source: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022LossV17 {
    pub economic_exposure_id: String,
    pub gross_investment_difference_fen: ExactRatio,
    pub commission_tax_fen: ExactRatio,
    pub market_deduction_fen: ExactRatio,
    pub index_deduction_fen: ExactRatio,
    pub industry_deduction_fen: ExactRatio,
    pub issuer_event_deduction_fen: ExactRatio,
    pub other_cause_deduction_fen: ExactRatio,
    pub recoverable_loss_fen: ExactRatio,
    pub conversion_credit_fen: ExactRatio,
    pub advance_fen: ExactRatio,
    pub residual_claim_fen: ExactRatio,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022LiabilityPartyV17 {
    pub party: ActorIdV11,
    pub role: Spc2022LiabilityRoleV17,
    pub professional_scope_evidence: String,
    pub fault_evidence: String,
    pub diligence_evidence: String,
    pub proportional_fraction: ExactRatio,
    pub joint_liability_cap_fen: ExactRatio,
    pub recourse_paid_fen: ExactRatio,
    pub no_fault_defense_proved: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022LiabilityAllocationV17 {
    pub recoverable_loss_fen: ExactRatio,
    pub external_joint_cap_fen: BTreeMap<ActorIdV11, ExactRatio>,
    pub party_share_fen: BTreeMap<ActorIdV11, ExactRatio>,
    pub recourse_fen: BTreeMap<ActorIdV11, ExactRatio>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022AdvanceV17 {
    pub advance_id: String,
    pub payer: ActorIdV11,
    pub investor_protection_institution: ActorIdV11,
    pub mandate: String,
    pub covered_loss_ids: Vec<String>,
    pub offered_at: crate::governance::InstitutionalInstant,
    pub accepted_at: Option<crate::governance::InstitutionalInstant>,
    pub escrow_account: ActorIdV11,
    pub paid_fen: ExactRatio,
    pub subrogated_fen: ExactRatio,
    pub recourse_source: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022SpecialRepresentativeV17 {
    pub representative_id: String,
    pub institution: ActorIdV11,
    pub court_case_id: String,
    pub registered_investors: BTreeSet<ActorIdV11>,
    pub homogeneous_security_period_causation_class: String,
    pub opt_out: BTreeSet<ActorIdV11>,
    pub judgment_or_settlement: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022ClaimV17 {
    pub claim_id: String,
    pub debtor: ActorIdV11,
    pub origin: Spc2022ClaimOriginV17,
    pub rank: Spc2022ClaimRankV17,
    pub collateral_id: Option<String>,
    pub admitted_loss_fen: ExactRatio,
    pub recoverable_loss_fen: ExactRatio,
    pub paid_fen: Fen,
    pub residual_fen: ExactRatio,
    pub discharged_fen: ExactRatio,
    pub receipts_fen: ExactRatio,
    pub economic_exposure_id: String,
    pub source_claim_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022WaterfallPoolV17 {
    pub pool_id: String,
    pub opening_cash_fen: Fen,
    pub advance_funding_fen: Fen,
    pub realised_proceeds_fen: Fen,
    pub admin_cost_fen: Fen,
    pub whole_fen_paid: Fen,
    pub residual_cash_fen: Fen,
    pub claims: Vec<Spc2022ClaimV17>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022StageV17 {
    pub actor: ActorIdV11,
    pub actions: Vec<(String, Spc2022ActionV17)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022ChoiceV17 {
    pub stage: usize,
    pub action_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022NodeV17 {
    pub index: usize,
    pub at: crate::governance::InstitutionalInstant,
    pub stages: Vec<Spc2022StageV17>,
    pub successors: Vec<ExactEdgeV11>,
    pub terminal_marks_fen: BTreeMap<ActorIdV11, ExactRatio>,
    pub terminal: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Spc2022ConfigV17 {
    pub issuer: ActorIdV11,
    pub controller: ActorIdV11,
    pub administrator: ActorIdV11,
    pub court: ActorIdV11,
    pub trustee: ActorIdV11,
    pub investor_protection_institution: ActorIdV11,
    pub calendar: ChinaExchangeCalendar,
    pub statements: Vec<Spc2022FalseStatementV17>,
    pub trades: Vec<Spc2022TradeV17>,
    pub market: Vec<Spc2022MarketRowV17>,
    pub conversions: Vec<Spc2022ConversionV17>,
    pub liability_parties: Vec<Spc2022LiabilityPartyV17>,
    pub advances: Vec<Spc2022AdvanceV17>,
    pub representatives: Vec<Spc2022SpecialRepresentativeV17>,
    pub claims: Vec<Spc2022ClaimV17>,
    pub pools: Vec<Spc2022WaterfallPoolV17>,
    pub opening_cash_fen: BTreeMap<ActorIdV11, Fen>,
    pub limits: ExactVerifyConfigV11,
    pub max_actions_per_stage: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022StateV17 {
    pub last_at: Option<crate::governance::InstitutionalInstant>,
    pub cash_fen: BTreeMap<ActorIdV11, Fen>,
    pub cash_residual: BTreeMap<ActorIdV11, ExactValueV11>,
    pub findings: Vec<Spc2022CausationFindingV17>,
    pub losses: Vec<Spc2022LossV17>,
    pub liabilities: Vec<Spc2022LiabilityAllocationV17>,
    pub advances: Vec<Spc2022AdvanceV17>,
    pub representatives: Vec<Spc2022SpecialRepresentativeV17>,
    pub claims: Vec<Spc2022ClaimV17>,
    pub pools: Vec<Spc2022WaterfallPoolV17>,
    pub conversions: Vec<Spc2022ConversionV17>,
    pub processed_ids: BTreeSet<String>,
    pub history: HistoryV11,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022TransitionV17 {
    pub state: Spc2022StateV17,
    pub cash_residual_fen: ExactValueV11,
    pub claim_residual_fen: ExactValueV11,
    pub liability_residual_fen: ExactValueV11,
    pub conversion_residual_fen: ExactValueV11,
    pub rank_residual_fen: BTreeMap<Spc2022ClaimRankV17, ExactValueV11>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spc2022DeviationReportV17 {
    pub certificate: ExactCertificateV11,
    pub max_unilateral_deviation_fen: Option<ExactRatio>,
}

fn statement_cutoff(
    statement: &Spc2022FalseStatementV17,
) -> Result<&crate::governance::InstitutionalInstant, CbPricingError> {
    match (&statement.disclosure_at, &statement.correction_at) {
        (None, None) => Err(invalid("statement needs disclosure or correction date")),
        (Some(a), None) => Ok(a),
        (None, Some(a)) => Ok(a),
        (Some(a), Some(b)) => Ok(if a <= b { a } else { b }),
    }
}

fn effective_cutoff_v17(
    calendar: &ChinaExchangeCalendar,
    statement: &Spc2022FalseStatementV17,
) -> Result<crate::governance::InstitutionalInstant, CbPricingError> {
    let mut cutoff = statement_cutoff(statement)?.clone();
    if !calendar
        .is_business_day(cutoff.date)
        .map_err(|e| invalid(e.to_string()))?
    {
        cutoff.date = calendar
            .adjust(cutoff.date, BusinessDayConvention::Following)
            .map_err(|e| invalid(e.to_string()))?;
        cutoff.phase = 0;
        cutoff.sequence = 0;
    }
    Ok(cutoff)
}

fn validate_statement(
    calendar: &ChinaExchangeCalendar,
    s: &Spc2022FalseStatementV17,
) -> Result<(), CbPricingError> {
    nonempty(&s.id, "statement")?;
    nonempty(&s.security_or_series, "security/series")?;
    nonempty(&s.materiality_evidence, "materiality evidence")?;
    nonempty(&s.source_authority, "statement authority")?;
    nonempty(&s.issuer.0, "issuer")?;
    let cutoff = effective_cutoff_v17(calendar, s)?;
    if s.implementation_at >= cutoff {
        return Err(invalid("implementation must precede disclosure/correction"));
    }
    Ok(())
}

fn validate_market(
    calendar: &ChinaExchangeCalendar,
    market: &[Spc2022MarketRowV17],
) -> Result<(), CbPricingError> {
    let mut previous = None;
    for row in market {
        if previous.is_some_and(|d| d >= row.date)
            || row.close_fen.numerator == 0
            || row.free_float_units == 0
        {
            return Err(invalid("market rows must be ordered with positive data"));
        }
        calendar
            .is_business_day(row.date)
            .map_err(|e| invalid(e.to_string()))?;
        row.close_fen.checked()?;
        if let Some(expected) = &row.expected_benchmark_close_fen {
            expected.checked()?;
        }
        nonempty(&row.source, "market source")?;
        previous = Some(row.date);
    }
    Ok(())
}

fn validate_conversion(x: &Spc2022ConversionV17) -> Result<(), CbPricingError> {
    nonempty(&x.bond_id, "bond")?;
    nonempty(&x.holder.0, "conversion holder")?;
    nonempty(&x.economic_exposure_id, "economic exposure")?;
    for q in [
        &x.face_fen,
        &x.conversion_price_fen,
        &x.cash_tail_fen,
        &x.cb_acquisition_basis_fen,
        &x.conversion_date_cb_mark_fen,
        &x.carried_share_basis_per_share_fen,
    ] {
        q.checked()?;
    }
    if !positive(&x.face_fen) || !positive(&x.conversion_price_fen) {
        return Err(invalid("conversion face and price must be positive"));
    }
    let shares = ExactRatio::integer(u128::from(x.whole_shares));
    let converted = shares
        .times(&x.conversion_price_fen)?
        .plus(&x.cash_tail_fen)?;
    if !eq(&converted, &x.face_fen)? {
        return Err(invalid("conversion share/tail does not conserve face"));
    }
    let carried = x
        .carried_share_basis_per_share_fen
        .times(&shares)?
        .plus(&x.cash_tail_fen)?;
    if !eq(&carried, &x.cb_acquisition_basis_fen)? {
        return Err(invalid(
            "conversion carried basis does not conserve exposure",
        ));
    }
    Ok(())
}

fn validate_trade(t: &Spc2022TradeV17) -> Result<(), CbPricingError> {
    nonempty(&t.id, "trade")?;
    nonempty(&t.investor.0, "investor")?;
    nonempty(&t.account.0, "account")?;
    nonempty(&t.security_or_series, "trade security")?;
    nonempty(&t.source, "trade source")?;
    if t.units == 0 || !positive(&t.unit_price_fen) {
        return Err(invalid("trade units/price must be positive"));
    }
    t.unit_price_fen.checked()?;
    t.commission_fen.checked()?;
    t.stamp_tax_fen.checked()?;
    Ok(())
}

fn rank_compatible(c: &Spc2022ClaimV17) -> Result<(), CbPricingError> {
    if c.claim_id.is_empty() || c.debtor.0.is_empty() || c.economic_exposure_id.is_empty() {
        return Err(invalid("claim identity is empty"));
    }
    c.admitted_loss_fen.checked()?;
    c.recoverable_loss_fen.checked()?;
    c.residual_fen.checked()?;
    c.discharged_fen.checked()?;
    c.receipts_fen.checked()?;
    if !le(&c.recoverable_loss_fen, &c.admitted_loss_fen)? {
        return Err(invalid("recoverable claim exceeds admitted loss"));
    }
    if !le(&c.receipts_fen, &c.recoverable_loss_fen)? {
        return Err(invalid("claim receipts exceed recoverable loss"));
    }
    let settled = ExactRatio::integer(c.paid_fen)
        .plus(&c.residual_fen)?
        .plus(&c.discharged_fen)?;
    if !eq(&settled, &c.admitted_loss_fen)? {
        return Err(invalid("claim paid/residual/discharged identity fails"));
    }
    match c.origin {
        Spc2022ClaimOriginV17::OriginalCbDebt => {
            if !matches!(
                c.rank,
                Spc2022ClaimRankV17::SecuredCbCollateral | Spc2022ClaimRankV17::OrdinaryCbTort
            ) {
                return Err(invalid("original CB debt has incompatible rank"));
            }
            if c.rank == Spc2022ClaimRankV17::SecuredCbCollateral && c.collateral_id.is_none() {
                return Err(invalid("secured CB debt requires collateral"));
            }
        }
        Spc2022ClaimOriginV17::GuaranteeRecourse => {
            if c.rank != Spc2022ClaimRankV17::OrdinaryCbTort || c.source_claim_id.is_none() {
                return Err(invalid(
                    "guarantee recourse must be subordinated ordinary tort",
                ));
            }
        }
        Spc2022ClaimOriginV17::ConvertedShareTort
        | Spc2022ClaimOriginV17::OrdinaryShareholderTort => {
            if !matches!(
                c.rank,
                Spc2022ClaimRankV17::OrdinaryCbTort | Spc2022ClaimRankV17::EquityConvertedShare
            ) {
                return Err(invalid("shareholder tort has incompatible rank"));
            }
        }
    }
    Ok(())
}

fn validate_recourse_subordination(
    claims: &[Spc2022ClaimV17],
    missing_msg: &str,
) -> Result<(), CbPricingError> {
    for c in claims {
        if let Some(source_id) = &c.source_claim_id {
            let source = claims
                .iter()
                .find(|x| &x.claim_id == source_id)
                .ok_or_else(|| invalid(missing_msg))?;
            if c.origin == Spc2022ClaimOriginV17::GuaranteeRecourse
                && (source.origin != Spc2022ClaimOriginV17::OriginalCbDebt
                    || ((c.paid_fen > 0 || positive(&c.receipts_fen))
                        && positive(&source.residual_fen)))
            {
                return Err(invalid("guarantor subrogation leaps unpaid original debt"));
            }
        }
    }
    Ok(())
}

fn validate_pool(pool: &Spc2022WaterfallPoolV17) -> Result<(), CbPricingError> {
    nonempty(&pool.pool_id, "pool")?;
    unique(pool.claims.iter().map(|c| c.claim_id.clone()), "claim")?;
    for c in &pool.claims {
        rank_compatible(c)?;
    }
    validate_recourse_subordination(&pool.claims, "recourse source claim is absent from pool")?;
    let lhs = pool
        .opening_cash_fen
        .checked_add(pool.advance_funding_fen)
        .and_then(|x| x.checked_add(pool.realised_proceeds_fen))
        .ok_or_else(|| invalid("waterfall cash overflow"))?;
    let rhs = pool
        .admin_cost_fen
        .checked_add(pool.whole_fen_paid)
        .and_then(|x| x.checked_add(pool.residual_cash_fen))
        .ok_or_else(|| invalid("waterfall cash overflow"))?;
    if lhs != rhs {
        return Err(invalid("waterfall cash conservation fails"));
    }
    Ok(())
}

fn validate_representative(r: &Spc2022SpecialRepresentativeV17) -> Result<(), CbPricingError> {
    nonempty(&r.representative_id, "representative")?;
    nonempty(&r.institution.0, "representative institution")?;
    nonempty(&r.court_case_id, "court case")?;
    nonempty(
        &r.homogeneous_security_period_causation_class,
        "homogeneous class",
    )?;
    nonempty(&r.judgment_or_settlement, "judgment/settlement")?;
    if !r.opt_out.is_subset(&r.registered_investors)
        || r.registered_investors.len().saturating_sub(r.opt_out.len()) < 50
    {
        return Err(invalid(
            "special representative requires 50 participating investors",
        ));
    }
    Ok(())
}

pub fn validate_spc2022_config_v17(c: &Spc2022ConfigV17) -> Result<(), CbPricingError> {
    for actor in [
        &c.issuer,
        &c.controller,
        &c.administrator,
        &c.court,
        &c.trustee,
        &c.investor_protection_institution,
    ] {
        nonempty(&actor.0, "config actor")?;
    }
    if c.max_actions_per_stage == 0 {
        return Err(invalid("max_actions_per_stage must be positive"));
    }
    unique(c.statements.iter().map(|s| s.id.clone()), "statement")?;
    unique(c.trades.iter().map(|t| t.id.clone()), "trade")?;
    unique(
        c.conversions.iter().map(|x| x.bond_id.clone()),
        "conversion",
    )?;
    unique(
        c.conversions.iter().map(|x| x.economic_exposure_id.clone()),
        "economic exposure",
    )?;
    unique(c.advances.iter().map(|x| x.advance_id.clone()), "advance")?;
    unique(
        c.representatives
            .iter()
            .map(|x| x.representative_id.clone()),
        "representative",
    )?;
    unique(c.claims.iter().map(|x| x.claim_id.clone()), "claim")?;
    unique(
        c.claims.iter().map(|x| x.economic_exposure_id.clone()),
        "claim economic exposure",
    )?;
    unique(c.pools.iter().map(|x| x.pool_id.clone()), "pool")?;
    for s in &c.statements {
        validate_statement(&c.calendar, s)?;
        if s.issuer != c.issuer {
            return Err(invalid("statement issuer differs from config issuer"));
        }
    }
    validate_market(&c.calendar, &c.market)?;
    for t in &c.trades {
        validate_trade(t)?;
    }
    for x in &c.conversions {
        validate_conversion(x)?;
    }
    let mut parties = BTreeSet::new();
    for p in &c.liability_parties {
        if p.party.0.is_empty() || !parties.insert(p.party.clone()) {
            return Err(invalid("duplicate/empty liability party"));
        }
        p.proportional_fraction.checked()?;
        p.joint_liability_cap_fen.checked()?;
        p.recourse_paid_fen.checked()?;
    }
    for a in &c.advances {
        nonempty(&a.advance_id, "advance")?;
        nonempty(&a.mandate, "advance mandate")?;
        nonempty(&a.recourse_source, "advance recourse source")?;
        if a.escrow_account.0.is_empty() || a.investor_protection_institution.0.is_empty() {
            return Err(invalid("advance ownership/institution is empty"));
        }
        a.paid_fen.checked()?;
        a.subrogated_fen.checked()?;
    }
    for r in &c.representatives {
        validate_representative(r)?;
    }
    for cl in &c.claims {
        rank_compatible(cl)?;
    }
    validate_recourse_subordination(&c.claims, "claim source id is unknown")?;
    for p in &c.pools {
        validate_pool(p)?;
    }
    let mut pool_claim_ids = BTreeSet::new();
    for p in &c.pools {
        for cl in &p.claims {
            if !pool_claim_ids.insert(cl.claim_id.clone()) {
                return Err(invalid("claim id occurs in multiple rank partitions"));
            }
        }
    }
    Ok(())
}

pub fn initialize_spc2022_v17(c: &Spc2022ConfigV17) -> Result<Spc2022StateV17, CbPricingError> {
    validate_spc2022_config_v17(c)?;
    let state = Spc2022StateV17 {
        last_at: None,
        cash_fen: c.opening_cash_fen.clone(),
        cash_residual: c
            .opening_cash_fen
            .keys()
            .map(|a| {
                (
                    a.clone(),
                    ExactValueV11::from_fen(0).expect("zero exact value"),
                )
            })
            .collect(),
        findings: Vec::new(),
        losses: Vec::new(),
        liabilities: Vec::new(),
        advances: Vec::new(),
        representatives: Vec::new(),
        claims: c.claims.clone(),
        pools: c.pools.clone(),
        conversions: c.conversions.clone(),
        processed_ids: BTreeSet::new(),
        history: Vec::new(),
    };
    validate_spc2022_state_v17(c, &state)?;
    Ok(state)
}

pub fn validate_spc2022_state_v17(
    c: &Spc2022ConfigV17,
    s: &Spc2022StateV17,
) -> Result<(), CbPricingError> {
    for x in &s.conversions {
        if !c.conversions.iter().any(|y| y.bond_id == x.bond_id) {
            return Err(invalid("state contains unknown conversion"));
        }
        validate_conversion(x)?;
    }
    for actor in s.cash_residual.keys() {
        if !s.cash_fen.contains_key(actor) {
            return Err(invalid("cash residual has unknown account"));
        }
    }
    unique(
        s.findings.iter().map(|f| f.economic_exposure_id.clone()),
        "causation finding",
    )?;
    unique(
        s.advances.iter().map(|a| a.advance_id.clone()),
        "state advance",
    )?;
    for a in &s.advances {
        if a.investor_protection_institution != c.investor_protection_institution
            || a.paid_fen.checked_cmp(&a.subrogated_fen)? != Ordering::Equal
        {
            return Err(invalid("state advance institution/subrogation mismatch"));
        }
    }
    unique(
        s.representatives
            .iter()
            .map(|r| r.representative_id.clone()),
        "state representative",
    )?;
    for r in &s.representatives {
        validate_representative(r)?;
        if r.institution != c.investor_protection_institution {
            return Err(invalid("state representative institution mismatch"));
        }
    }
    unique(
        s.losses.iter().map(|x| x.economic_exposure_id.clone()),
        "loss exposure",
    )?;
    for l in &s.losses {
        let deductions = ratio_sum([
            l.market_deduction_fen.clone(),
            l.index_deduction_fen.clone(),
            l.industry_deduction_fen.clone(),
            l.issuer_event_deduction_fen.clone(),
            l.other_cause_deduction_fen.clone(),
            l.conversion_credit_fen.clone(),
        ])?;
        let rhs = deductions.plus(&l.recoverable_loss_fen)?;
        if !eq(&rhs, &l.gross_investment_difference_fen)?
            || !eq(
                &l.advance_fen.plus(&l.residual_claim_fen)?,
                &l.recoverable_loss_fen,
            )?
        {
            return Err(invalid("loss conservation identity fails"));
        }
    }
    unique(s.claims.iter().map(|x| x.claim_id.clone()), "state claim")?;
    unique(
        s.claims.iter().map(|x| x.economic_exposure_id.clone()),
        "state claim economic exposure",
    )?;
    for cl in &s.claims {
        rank_compatible(cl)?;
    }
    validate_recourse_subordination(&s.claims, "state claim source id is unknown")?;
    for p in &s.pools {
        validate_pool(p)?;
    }
    let mut pool_claim_ids = BTreeSet::new();
    for p in &s.pools {
        for cl in &p.claims {
            if !pool_claim_ids.insert(cl.claim_id.clone()) {
                return Err(invalid("state claim id occurs in multiple ranks"));
            }
        }
    }
    Ok(())
}

fn benchmark_price_v17(
    calendar: &ChinaExchangeCalendar,
    cutoff: &crate::governance::InstitutionalInstant,
    market: &[Spc2022MarketRowV17],
) -> Result<ExactRatio, CbPricingError> {
    let mut rows: Vec<&Spc2022MarketRowV17> =
        market.iter().filter(|r| r.date >= cutoff.date).collect();
    rows.sort_by_key(|r| r.date);
    if rows.is_empty() {
        return Err(invalid("market has no post-cutoff sessions"));
    }
    for row in &rows {
        calendar
            .is_business_day(row.date)
            .map_err(|e| invalid(e.to_string()))?;
    }
    let free_float = rows[0].free_float_units;
    if free_float == 0
        || rows
            .iter()
            .take(30)
            .any(|r| r.free_float_units != free_float)
    {
        return Err(invalid("inconsistent free-float benchmark basis"));
    }
    let mut cumulative: u128 = 0;
    let mut k = None;
    for (i, row) in rows.iter().take(30).enumerate() {
        cumulative = cumulative
            .checked_add(u128::from(row.traded_volume_units))
            .ok_or_else(|| invalid("turnover overflow"))?;
        if cumulative >= u128::from(free_float) {
            k = Some(i + 1);
            break;
        }
    }
    let day = match k {
        Some(n) if n <= 10 => 10,
        Some(n) => n,
        None => 30,
    };
    if rows.len() < day {
        return Err(invalid("insufficient rows for statutory benchmark"));
    }
    let mean = rows[..day]
        .iter()
        .try_fold(zero(), |a, r| a.plus(&r.close_fen))?
        .times(&ExactRatio::new(1, day as u128)?)?;
    for row in &rows[..day] {
        if let Some(expected) = &row.expected_benchmark_close_fen
            && !eq(expected, &mean)?
        {
            return Err(invalid("benchmark close does not match expected evidence"));
        }
    }
    Ok(mean)
}

pub fn compute_spc2022_loss_v17(
    calendar: &ChinaExchangeCalendar,
    statement: &Spc2022FalseStatementV17,
    finding: &Spc2022CausationFindingV17,
    trades: &[Spc2022TradeV17],
    market: &[Spc2022MarketRowV17],
    conversion: Option<&Spc2022ConversionV17>,
    deductions: &Spc2022ProvedDeductionsV17,
) -> Result<Spc2022LossV17, CbPricingError> {
    validate_statement(calendar, statement)?;
    validate_market(calendar, market)?;
    if finding.statement_id != statement.id
        || finding.investor.0.is_empty()
        || finding.economic_exposure_id.is_empty()
    {
        return Err(invalid(
            "causation finding is not bound to statement/exposure",
        ));
    }
    nonempty(&finding.loss_causation_evidence, "loss causation evidence")?;
    let finding_eligible = finding.transaction_causation && finding.exclusion_flags.is_empty();
    unique(finding.linked_trade_ids.clone(), "linked trade")?;
    let cutoff = effective_cutoff_v17(calendar, statement)?;
    let mut eligible: Vec<&Spc2022TradeV17> = Vec::new();
    for id in &finding.linked_trade_ids {
        let t = trades
            .iter()
            .find(|t| &t.id == id)
            .ok_or_else(|| invalid("finding references unknown trade"))?;
        validate_trade(t)?;
        if t.investor != finding.investor || t.security_or_series != statement.security_or_series {
            return Err(invalid("trade investor/security mismatch"));
        }
        // Art. 34 endpoint is strict.  A boundary or excluded trade simply contributes no units.
        if finding_eligible && t.at > statement.implementation_at && t.at < cutoff {
            eligible.push(t);
        }
    }
    let benchmark = benchmark_price_v17(calendar, &cutoff, market)?;
    eligible.sort_by(|a, b| a.at.cmp(&b.at).then_with(|| a.id.cmp(&b.id)));
    let mut acquired_units = 0u128;
    let mut disposed_units = 0u128;
    let mut acquisition_basis = zero();
    let mut disposal_proceeds = zero();
    let mut commission_tax = zero();
    for t in eligible {
        commission_tax = commission_tax
            .plus(&t.commission_fen)?
            .plus(&t.stamp_tax_fen)?;
        match t.side {
            Spc2022TradeSideV17::Buy => {
                acquired_units = acquired_units
                    .checked_add(u128::from(t.units))
                    .ok_or_else(|| invalid("acquisition units overflow"))?;
                acquisition_basis = acquisition_basis.plus(
                    &t.unit_price_fen
                        .times(&ExactRatio::integer(u128::from(t.units)))?,
                )?;
            }
            Spc2022TradeSideV17::Sell => {
                disposed_units = disposed_units
                    .checked_add(u128::from(t.units))
                    .ok_or_else(|| invalid("disposal units overflow"))?;
                disposal_proceeds = disposal_proceeds.plus(
                    &t.unit_price_fen
                        .times(&ExactRatio::integer(u128::from(t.units)))?,
                )?;
            }
        }
    }
    if disposed_units > acquired_units {
        return Err(invalid("sale exceeds chronological acquisitions"));
    }
    let remaining_units = acquired_units - disposed_units;
    let remaining_mark = benchmark.times(&ExactRatio::integer(remaining_units))?;
    let basis_after_disposal = acquisition_basis.minus(&disposal_proceeds)?;
    let principal_loss = if basis_after_disposal.checked_cmp(&remaining_mark)?.is_gt() {
        basis_after_disposal.minus(&remaining_mark)?
    } else {
        zero()
    };
    let gross = principal_loss.plus(&commission_tax)?;
    for q in [
        &deductions.market_deduction_fen,
        &deductions.index_deduction_fen,
        &deductions.industry_deduction_fen,
        &deductions.issuer_event_deduction_fen,
        &deductions.other_cause_deduction_fen,
    ] {
        q.checked()?;
        if positive(q) && deductions.evidence_source.is_empty() {
            return Err(invalid("proved deduction needs evidence source"));
        }
    }
    let deduction_total = ratio_sum([
        deductions.market_deduction_fen.clone(),
        deductions.index_deduction_fen.clone(),
        deductions.industry_deduction_fen.clone(),
        deductions.issuer_event_deduction_fen.clone(),
        deductions.other_cause_deduction_fen.clone(),
    ])?;
    if !le(&deduction_total, &gross)? {
        return Err(invalid("proved deductions exceed gross loss"));
    }
    let conversion_credit = if let Some(x) = conversion {
        validate_conversion(x)?;
        if x.holder != finding.investor || x.economic_exposure_id != finding.economic_exposure_id {
            return Err(invalid("conversion exposure/holder mismatch"));
        }
        // The mark is the bond-side value of the single economic exposure;
        // conversion shares and the exact cash tail are already bound by the
        // face-conservation check above and must not be multiplied again.
        let basis = x.conversion_date_cb_mark_fen.clone();
        if !le(&basis, &gross)? {
            return Err(invalid("conversion credit exceeds gross loss"));
        }
        basis
    } else {
        zero()
    };
    let used = deduction_total.plus(&conversion_credit)?;
    if !le(&used, &gross)? {
        return Err(invalid(
            "conversion credit and deductions exceed gross loss",
        ));
    }
    let recoverable = gross.minus(&used)?;
    Ok(Spc2022LossV17 {
        economic_exposure_id: finding.economic_exposure_id.clone(),
        gross_investment_difference_fen: gross,
        commission_tax_fen: commission_tax,
        market_deduction_fen: deductions.market_deduction_fen.clone(),
        index_deduction_fen: deductions.index_deduction_fen.clone(),
        industry_deduction_fen: deductions.industry_deduction_fen.clone(),
        issuer_event_deduction_fen: deductions.issuer_event_deduction_fen.clone(),
        other_cause_deduction_fen: deductions.other_cause_deduction_fen.clone(),
        recoverable_loss_fen: recoverable.clone(),
        conversion_credit_fen: conversion_credit,
        advance_fen: zero(),
        residual_claim_fen: recoverable,
    })
}

pub fn allocate_spc2022_liability_v17(
    loss: &Spc2022LossV17,
    parties: &[Spc2022LiabilityPartyV17],
) -> Result<Spc2022LiabilityAllocationV17, CbPricingError> {
    loss.gross_investment_difference_fen.checked()?;
    if !eq(
        &loss.advance_fen.plus(&loss.residual_claim_fen)?,
        &loss.recoverable_loss_fen,
    )? {
        return Err(invalid("loss advance/residual identity fails"));
    }
    if parties.is_empty() {
        return Err(invalid("liability allocation requires parties"));
    }
    let mut external = BTreeMap::new();
    let mut liable = Vec::new();
    for p in parties {
        if p.party.0.is_empty() || p.proportional_fraction.checked()?.numerator == 0 {
            return Err(invalid("invalid liability party identity/fraction"));
        }
        p.joint_liability_cap_fen.checked()?;
        p.recourse_paid_fen.checked()?;
        let cap = match p.role {
            Spc2022LiabilityRoleV17::Issuer => {
                if p.no_fault_defense_proved {
                    return Err(invalid("issuer cannot plead no-fault defense"));
                }
                loss.recoverable_loss_fen.clone()
            }
            Spc2022LiabilityRoleV17::Controller
            | Spc2022LiabilityRoleV17::DirectorSupervisorOfficer
            | Spc2022LiabilityRoleV17::Sponsor
            | Spc2022LiabilityRoleV17::Underwriter => {
                if p.no_fault_defense_proved {
                    if p.diligence_evidence.is_empty() {
                        return Err(invalid("no-fault defense requires diligence evidence"));
                    }
                    zero()
                } else {
                    if matches!(p.role, Spc2022LiabilityRoleV17::Sponsor)
                        && (p.professional_scope_evidence.is_empty() || p.fault_evidence.is_empty())
                    {
                        return Err(invalid("sponsor liability needs scope and fault evidence"));
                    }
                    loss.recoverable_loss_fen.clone()
                }
            }
            Spc2022LiabilityRoleV17::Auditor
            | Spc2022LiabilityRoleV17::SecuritiesServiceProvider => {
                if p.no_fault_defense_proved {
                    if p.diligence_evidence.is_empty() {
                        return Err(invalid(
                            "service-provider no-fault defense needs diligence evidence",
                        ));
                    }
                    zero()
                } else {
                    if p.professional_scope_evidence.is_empty() || p.fault_evidence.is_empty() {
                        return Err(invalid(
                            "service-provider liability needs scope and fault evidence",
                        ));
                    }
                    if p.joint_liability_cap_fen
                        .checked_cmp(&loss.recoverable_loss_fen)?
                        .is_gt()
                    {
                        loss.recoverable_loss_fen.clone()
                    } else {
                        p.joint_liability_cap_fen.clone()
                    }
                }
            }
        };
        if cap.numerator != 0 {
            liable.push((p, cap.clone()));
        }
        external.insert(p.party.clone(), cap);
    }
    if !parties
        .iter()
        .any(|p| matches!(p.role, Spc2022LiabilityRoleV17::Issuer))
        || !parties
            .iter()
            .any(|p| matches!(p.role, Spc2022LiabilityRoleV17::Controller))
    {
        return Err(invalid(
            "issuer and controller responsibility are mandatory",
        ));
    }
    if liable.is_empty() {
        return Err(invalid("no liable party remains"));
    }
    let total_fraction = ratio_sum(liable.iter().map(|(p, _)| p.proportional_fraction.clone()))?;
    let mut shares = BTreeMap::new();
    for (p, cap) in liable {
        let share = loss
            .recoverable_loss_fen
            .times(&p.proportional_fraction)?
            .times(&ExactRatio::new(
                total_fraction.denominator,
                total_fraction.numerator,
            )?)?;
        if !le(&share, &cap)? || !le(&share, &loss.recoverable_loss_fen)? {
            return Err(invalid("internal party share exceeds statutory cap"));
        }
        shares.insert(p.party.clone(), share);
    }
    let sum_share = ratio_sum(shares.values().cloned())?;
    if !eq(&sum_share, &loss.recoverable_loss_fen)? {
        return Err(invalid("party shares do not conserve recoverable loss"));
    }
    let mut recourse = BTreeMap::new();
    for p in parties {
        let share = shares.get(&p.party).cloned().unwrap_or_else(zero);
        recourse.insert(
            p.party.clone(),
            sub(&p.recourse_paid_fen, &share).unwrap_or_else(|_| zero()),
        );
    }
    Ok(Spc2022LiabilityAllocationV17 {
        recoverable_loss_fen: loss.recoverable_loss_fen.clone(),
        external_joint_cap_fen: external,
        party_share_fen: shares,
        recourse_fen: recourse,
    })
}

pub fn offer_spc2022_advance_compensation_v17(
    config: &Spc2022ConfigV17,
    state: &mut Spc2022StateV17,
    loss: &Spc2022LossV17,
    advance: &Spc2022AdvanceV17,
) -> Result<(), CbPricingError> {
    validate_spc2022_state_v17(config, state)?;
    nonempty(&advance.advance_id, "advance")?;
    nonempty(&advance.mandate, "advance mandate")?;
    if advance.investor_protection_institution != config.investor_protection_institution
        || (advance.escrow_account != advance.payer
            && advance.escrow_account != config.investor_protection_institution
            && advance.escrow_account != config.trustee)
        || advance.accepted_at.is_none()
        || advance.paid_fen.checked_cmp(&advance.subrogated_fen)? != Ordering::Equal
        || !advance
            .covered_loss_ids
            .iter()
            .any(|id| id == &loss.economic_exposure_id)
        || state.processed_ids.contains(&advance.advance_id)
        || state
            .advances
            .iter()
            .any(|a| a.advance_id == advance.advance_id)
    {
        return Err(invalid(
            "advance is unauthorized, unaccepted, or already processed",
        ));
    }
    if advance.payer != config.investor_protection_institution
        && advance.payer != config.issuer
        && !config
            .liability_parties
            .iter()
            .any(|p| p.party == advance.payer)
    {
        return Err(invalid("advance payer is not authorized"));
    }
    if !le(&advance.paid_fen, &loss.residual_claim_fen)? {
        return Err(invalid("advance exceeds residual claim"));
    }
    let pos = state
        .losses
        .iter()
        .position(|l| l.economic_exposure_id == loss.economic_exposure_id);
    if let Some(i) = pos {
        if !le(&advance.paid_fen, &state.losses[i].residual_claim_fen)? {
            return Err(invalid("advance exceeds already-reduced residual"));
        }
        state.losses[i].advance_fen = state.losses[i].advance_fen.plus(&advance.paid_fen)?;
        state.losses[i].residual_claim_fen = state.losses[i]
            .residual_claim_fen
            .minus(&advance.paid_fen)?;
    } else {
        let mut l = loss.clone();
        l.advance_fen = advance.paid_fen.clone();
        l.residual_claim_fen = l.residual_claim_fen.minus(&advance.paid_fen)?;
        state.losses.push(l);
    }
    state.advances.push(advance.clone());
    state.processed_ids.insert(advance.advance_id.clone());
    Ok(())
}

pub fn register_spc2022_special_representative_v17(
    config: &Spc2022ConfigV17,
    state: &mut Spc2022StateV17,
    representative: &Spc2022SpecialRepresentativeV17,
) -> Result<(), CbPricingError> {
    validate_representative(representative)?;
    if representative.institution != config.investor_protection_institution
        || state
            .processed_ids
            .contains(&representative.representative_id)
    {
        return Err(invalid(
            "special representative institution or identity invalid",
        ));
    }
    for investor in &representative.registered_investors {
        if !state.findings.iter().any(|f| &f.investor == investor)
            && !state
                .claims
                .iter()
                .any(|c| &c.debtor == investor || c.economic_exposure_id == investor.0)
        {
            return Err(invalid(
                "registered investor lacks homogeneous finding/claim",
            ));
        }
    }
    state.representatives.push(representative.clone());
    state
        .processed_ids
        .insert(representative.representative_id.clone());
    Ok(())
}

fn allocate_pool(pool: &mut Spc2022WaterfallPoolV17) -> Result<(), CbPricingError> {
    let mut available = pool
        .opening_cash_fen
        .checked_add(pool.advance_funding_fen)
        .and_then(|x| x.checked_add(pool.realised_proceeds_fen))
        .ok_or_else(|| invalid("waterfall cash overflow"))?;
    available = available
        .checked_sub(pool.admin_cost_fen)
        .and_then(|x| x.checked_sub(pool.whole_fen_paid))
        .ok_or_else(|| invalid("admin cost exceeds pool"))?;
    let mut paid_total = pool.whole_fen_paid;
    for rank in [
        Spc2022ClaimRankV17::TrustPropertyAdministration,
        Spc2022ClaimRankV17::SecuredCbCollateral,
        Spc2022ClaimRankV17::EmployeeTaxSocial,
        Spc2022ClaimRankV17::OrdinaryCbTort,
        Spc2022ClaimRankV17::EquityConvertedShare,
    ] {
        for subordinated_recourse in [false, true] {
            if subordinated_recourse && rank != Spc2022ClaimRankV17::OrdinaryCbTort {
                continue;
            }
            let mut demands = BTreeMap::new();
            for c in &pool.claims {
                let is_recourse = c.origin == Spc2022ClaimOriginV17::GuaranteeRecourse;
                if c.rank != rank || is_recourse != subordinated_recourse {
                    continue;
                }
                if is_recourse
                    && let Some(source_id) = &c.source_claim_id
                    && pool
                        .claims
                        .iter()
                        .any(|s| &s.claim_id == source_id && positive(&s.residual_fen))
                {
                    continue;
                }
                demands.insert(c.claim_id.clone(), c.residual_fen.clone());
            }
            if demands.is_empty() {
                continue;
            }
            let (payments, _) = exact_largest_remainder(available, &demands)?;
            for c in &mut pool.claims {
                if let Some(q) = payments.get(&c.claim_id) {
                    c.paid_fen = c
                        .paid_fen
                        .checked_add(*q)
                        .ok_or_else(|| invalid("claim payment overflow"))?;
                    c.residual_fen = c.residual_fen.minus(&ExactRatio::integer(*q))?;
                    paid_total = paid_total
                        .checked_add(*q)
                        .ok_or_else(|| invalid("claim payment overflow"))?;
                }
            }
            available = available
                .checked_sub(payments.values().copied().sum())
                .ok_or_else(|| invalid("waterfall payment overflow"))?;
        }
    }
    pool.whole_fen_paid = paid_total;
    pool.residual_cash_fen = available;
    Ok(())
}

fn exact_zero_value() -> ExactValueV11 {
    ExactValueV11::from_fen(0).expect("zero exact value")
}

fn apply_action_v17(
    config: &Spc2022ConfigV17,
    state: &Spc2022StateV17,
    action: &Spc2022ActionV17,
    actor: Option<&ActorIdV11>,
) -> Result<Spc2022StateV17, CbPricingError> {
    let mut next = state.clone();
    match action {
        Spc2022ActionV17::Wait => {}
        Spc2022ActionV17::DiscloseCorrect { statement_id }
        | Spc2022ActionV17::SubmitEvidence {
            evidence_id: statement_id,
        }
        | Spc2022ActionV17::AdmitContestCausation {
            finding_id: statement_id,
            ..
        } => {
            if !config.statements.iter().any(|s| &s.id == statement_id)
                && !next
                    .findings
                    .iter()
                    .any(|f| &f.statement_id == statement_id)
            {
                return Err(invalid("action references unknown evidence/statement"));
            }
            if !next.processed_ids.insert(statement_id.clone()) {
                return Err(invalid("duplicate event action"));
            }
        }
        Spc2022ActionV17::ElectAcceptAdvance { advance_id, accept } => {
            let a = config
                .advances
                .iter()
                .find(|a| &a.advance_id == advance_id)
                .ok_or_else(|| invalid("unknown advance"))?;
            if *accept {
                let loss = next
                    .losses
                    .iter()
                    .find(|l| {
                        a.covered_loss_ids
                            .iter()
                            .any(|id| id == &l.economic_exposure_id)
                    })
                    .cloned()
                    .ok_or_else(|| invalid("advance has no state loss"))?;
                offer_spc2022_advance_compensation_v17(config, &mut next, &loss, a)?;
            } else if !next.processed_ids.insert(advance_id.clone()) {
                return Err(invalid("duplicate advance election"));
            }
        }
        Spc2022ActionV17::OptOut { representative_id } => {
            let r = next
                .representatives
                .iter_mut()
                .find(|r| &r.representative_id == representative_id)
                .ok_or_else(|| invalid("unknown representative"))?;
            let investor = actor.ok_or_else(|| invalid("opt-out requires stage actor"))?;
            if !r.registered_investors.contains(investor) {
                return Err(invalid("opt-out actor is not registered"));
            }
            if !r.opt_out.insert(investor.clone()) {
                return Err(invalid("duplicate opt-out"));
            }
            if r.opt_out.len() >= r.registered_investors.len() {
                return Err(invalid("all SRA participants opted out"));
            }
            next.processed_ids
                .insert(format!("optout:{}:{}", representative_id, investor.0));
        }
        Spc2022ActionV17::AuthorizeRegisterSra { representative_id } => {
            let r = config
                .representatives
                .iter()
                .find(|r| &r.representative_id == representative_id)
                .ok_or_else(|| invalid("unknown representative"))?;
            register_spc2022_special_representative_v17(config, &mut next, r)?;
        }
        Spc2022ActionV17::PostSponsorAuditorPayment { party, fen } => {
            if !config.liability_parties.iter().any(|p| &p.party == party)
                || actor.is_some_and(|a| a != party)
                || !positive(fen)
            {
                return Err(invalid("invalid external liability receipt"));
            }
            next.processed_ids.insert(format!("liability:{}", party.0));
        }
        Spc2022ActionV17::AllocateWaterfall { pool_id } => {
            let p = next
                .pools
                .iter_mut()
                .find(|p| &p.pool_id == pool_id)
                .ok_or_else(|| invalid("unknown waterfall pool"))?;
            allocate_pool(p)?;
            next.processed_ids.insert(pool_id.clone());
        }
    }
    Ok(next)
}

pub fn advance_spc2022_v17(
    c: &Spc2022ConfigV17,
    input: &Spc2022StateV17,
    n: &Spc2022NodeV17,
    choices: &[Spc2022ChoiceV17],
) -> Result<Spc2022TransitionV17, CbPricingError> {
    validate_spc2022_config_v17(c)?;
    validate_spc2022_state_v17(c, input)?;
    if input.last_at.as_ref().is_some_and(|at| *at >= n.at) {
        return Err(invalid("node clock is not strictly increasing"));
    }
    if choices.len() != n.stages.len() {
        return Err(invalid("every game stage requires exactly one choice"));
    }
    let mut state = input.clone();
    let mut seen_stages = BTreeSet::new();
    for choice in choices {
        if !seen_stages.insert(choice.stage) || choice.stage >= n.stages.len() {
            return Err(invalid("duplicate/unknown stage choice"));
        }
        let stage = &n.stages[choice.stage];
        let (_, action) = stage
            .actions
            .iter()
            .find(|(id, _)| id == &choice.action_id)
            .ok_or_else(|| invalid("action id is not in stage menu"))?;
        state = apply_action_v17(c, &state, action, Some(&stage.actor))?;
    }
    state.last_at = Some(n.at.clone());
    state.history.push(HistoryStepV11::Arrive { node: n.index });
    validate_spc2022_state_v17(c, &state)?;
    let claim_residual = state
        .claims
        .iter()
        .map(|x| x.residual_fen.clone())
        .try_fold(zero(), |a, b| a.plus(&b))?;
    let cash_residual =
        ExactValueV11::from_fen(state.pools.iter().map(|p| p.residual_cash_fen).try_fold(
            0u128,
            |a, b| {
                a.checked_add(b)
                    .ok_or_else(|| invalid("cash residual overflow"))
            },
        )?)?;
    let liability_residual = ExactValueV11::from_fen(0)?;
    let conversion_residual = ExactValueV11::from_fen(0)?;
    let rank_residual_fen = [
        Spc2022ClaimRankV17::TrustPropertyAdministration,
        Spc2022ClaimRankV17::SecuredCbCollateral,
        Spc2022ClaimRankV17::EmployeeTaxSocial,
        Spc2022ClaimRankV17::OrdinaryCbTort,
        Spc2022ClaimRankV17::EquityConvertedShare,
    ]
    .into_iter()
    .map(|rank| {
        let q = state
            .claims
            .iter()
            .filter(|c| c.rank == rank)
            .map(|c| c.residual_fen.clone())
            .try_fold(zero(), |a, b| a.plus(&b))?;
        Ok((
            rank,
            ExactValueV11::new(
                i128::try_from(q.numerator).map_err(|_| invalid("rank residual overflow"))?,
                q.denominator,
            )?,
        ))
    })
    .collect::<Result<BTreeMap<_, _>, CbPricingError>>()?;
    if n.terminal
        && (claim_residual.numerator != 0
            || cash_residual.numerator != 0
            || state
                .losses
                .iter()
                .any(|l| l.residual_claim_fen.numerator != 0))
    {
        return Err(invalid("terminal transition has nonzero legal residual"));
    }
    Ok(Spc2022TransitionV17 {
        state,
        cash_residual_fen: cash_residual,
        claim_residual_fen: ExactValueV11::new(
            i128::try_from(claim_residual.numerator)
                .map_err(|_| invalid("claim residual overflow"))?,
            claim_residual.denominator,
        )?,
        liability_residual_fen: liability_residual,
        conversion_residual_fen: conversion_residual,
        rank_residual_fen,
    })
}

struct Spc2022GameV17<'a> {
    config: &'a Spc2022ConfigV17,
    initial: &'a Spc2022StateV17,
    nodes: &'a [Spc2022NodeV17],
}

impl V11Game for Spc2022GameV17<'_> {
    type State = Spc2022StateV17;

    fn initial(&self) -> Self::State {
        self.initial.clone()
    }

    fn len(&self) -> usize {
        self.nodes.len()
    }

    fn at(&self, n: usize) -> &crate::governance::InstitutionalInstant {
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
            &stage.actor,
            stage.actions.iter().map(|(id, _)| id.as_str()).collect(),
        )
    }

    fn enter(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        if n >= self.nodes.len() {
            return Err(invalid("game node out of range"));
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
        let action = self.nodes[n]
            .stages
            .get(k)
            .and_then(|s| s.actions.get(a))
            .ok_or_else(|| invalid("game action out of range"))?;
        apply_action_v17(
            self.config,
            state,
            &action.1,
            Some(&self.nodes[n].stages[k].actor),
        )
    }

    fn finish(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        if self.nodes[n].terminal {
            validate_spc2022_state_v17(self.config, state)?;
            if state.claims.iter().any(|c| c.residual_fen.numerator != 0)
                || state.pools.iter().any(|p| p.residual_cash_fen != 0)
                || state
                    .losses
                    .iter()
                    .any(|l| l.residual_claim_fen.numerator != 0)
            {
                return Err(invalid("terminal game node has nonzero residual"));
            }
        }
        Ok(state.clone())
    }

    fn terminal(&self, _state: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        if !self.nodes[n].terminal {
            return Err(invalid("nonterminal game node has no terminal value"));
        }
        let mut marks = BTreeMap::new();
        for (actor, value) in &self.nodes[n].terminal_marks_fen {
            marks.insert(
                actor.clone(),
                ExactValueV11::new(
                    i128::try_from(value.numerator)
                        .map_err(|_| invalid("terminal mark overflow"))?,
                    value.denominator,
                )?,
            );
        }
        for actor in self.actors() {
            marks.entry(actor).or_insert_with(exact_zero_value);
        }
        Ok(marks)
    }

    fn actors(&self) -> Vec<ActorIdV11> {
        let mut actors = BTreeSet::new();
        for a in [
            &self.config.issuer,
            &self.config.controller,
            &self.config.administrator,
            &self.config.court,
            &self.config.trustee,
            &self.config.investor_protection_institution,
        ] {
            actors.insert((*a).clone());
        }
        for p in &self.config.liability_parties {
            actors.insert(p.party.clone());
        }
        for t in &self.config.trades {
            actors.insert(t.investor.clone());
            actors.insert(t.account.clone());
        }
        for n in self.nodes {
            for s in &n.stages {
                actors.insert(s.actor.clone());
            }
        }
        actors.into_iter().collect()
    }
}

fn game_limits(c: &Spc2022ConfigV17) -> ExactVerifyConfigV11 {
    ExactVerifyConfigV11 {
        scope: CertificateScopeV11::RootAndEveryFeasibleSubgame,
        epsilon_fen: zero(),
        max_histories: c.limits.max_histories,
        max_action_evaluations: c.limits.max_action_evaluations,
        max_depth: c.limits.max_depth,
    }
}

pub fn solve_spc2022_game_v17(
    c: &Spc2022ConfigV17,
    initial: &Spc2022StateV17,
    nodes: &[Spc2022NodeV17],
) -> Result<ExactGameResultV11, CbPricingError> {
    validate_spc2022_config_v17(c)?;
    validate_spc2022_state_v17(c, initial)?;
    if nodes.is_empty() || nodes.iter().enumerate().any(|(i, n)| n.index != i) {
        return Err(invalid(
            "game nodes must be nonempty and canonically indexed",
        ));
    }
    let game = Spc2022GameV17 {
        config: c,
        initial,
        nodes,
    };
    let limits = game_limits(c);
    let mut result = crate::governance::v11_solve(&game, &limits, c.max_actions_per_stage)?;
    let cert =
        crate::governance::v11_verify(&game, &limits, c.max_actions_per_stage, &result.policy)?;
    if !matches!(cert.coverage, ExactCoverageV11::Complete)
        || cert.epsilon_equilibrium != Some(true)
    {
        return Err(invalid(
            "SPC game certificate is incomplete or not zero-deviation",
        ));
    }
    result.certificate = Some(cert);
    Ok(result)
}

pub fn verify_spc2022_deviation_v17(
    c: &Spc2022ConfigV17,
    initial: &Spc2022StateV17,
    nodes: &[Spc2022NodeV17],
    profile: &ExactProfileV11,
) -> Result<Spc2022DeviationReportV17, CbPricingError> {
    validate_spc2022_config_v17(c)?;
    validate_spc2022_state_v17(c, initial)?;
    if nodes.is_empty() || nodes.iter().enumerate().any(|(i, n)| n.index != i) {
        return Err(invalid(
            "game nodes must be nonempty and canonically indexed",
        ));
    }
    let game = Spc2022GameV17 {
        config: c,
        initial,
        nodes,
    };
    let cert =
        crate::governance::v11_verify(&game, &game_limits(c), c.max_actions_per_stage, profile)?;
    if !matches!(cert.coverage, ExactCoverageV11::Complete) {
        return Err(invalid("incomplete deviation certificate"));
    }
    let mut max = None;
    for actor in &cert.actors {
        if max.as_ref().is_none_or(|m: &ExactRatio| {
            actor
                .max_subgame_gain_fen
                .checked_cmp(m)
                .is_ok_and(|o| o == Ordering::Greater)
        }) {
            max = Some(actor.max_subgame_gain_fen.clone());
        }
    }
    if cert.epsilon_equilibrium != Some(true) || max.as_ref().is_some_and(|m| m.numerator != 0) {
        return Err(invalid("nonzero unilateral deviation"));
    }
    Ok(Spc2022DeviationReportV17 {
        certificate: cert,
        max_unilateral_deviation_fen: Some(max.unwrap_or_else(zero)),
    })
}

/// Computes the SPC 2022 judicial interpretation Article 26 post-disclosure
/// turnover-based benchmark price (`10`..=`30` trading days) in fen.
pub fn compute_spc2022_benchmark_price(
    calendar: &ChinaExchangeCalendar,
    statement: &Spc2022FalseStatementV17,
    market: &[Spc2022MarketRowV17],
) -> Result<ExactRatio, CbPricingError> {
    validate_statement(calendar, statement)?;
    validate_market(calendar, market)?;
    let cutoff = effective_cutoff_v17(calendar, statement)?;
    benchmark_price_v17(calendar, &cutoff, market)
}

pub type Spc2022StatementKind = Spc2022StatementKindV17;
pub type Spc2022TradeSide = Spc2022TradeSideV17;
pub type Spc2022ExclusionFlag = Spc2022ExclusionFlagV17;
pub type Spc2022LiabilityRole = Spc2022LiabilityRoleV17;
pub type Spc2022ClaimOrigin = Spc2022ClaimOriginV17;
pub type Spc2022ClaimRank = Spc2022ClaimRankV17;
pub type Spc2022Action = Spc2022ActionV17;
pub type Spc2022FalseStatement = Spc2022FalseStatementV17;
pub type Spc2022MarketRow = Spc2022MarketRowV17;
pub type Spc2022Trade = Spc2022TradeV17;
pub type Spc2022Conversion = Spc2022ConversionV17;
pub type Spc2022CausationFinding = Spc2022CausationFindingV17;
pub type Spc2022ProvedDeductions = Spc2022ProvedDeductionsV17;
pub type Spc2022Loss = Spc2022LossV17;
pub type Spc2022LiabilityParty = Spc2022LiabilityPartyV17;
pub type Spc2022LiabilityAllocation = Spc2022LiabilityAllocationV17;
pub type Spc2022Advance = Spc2022AdvanceV17;
pub type Spc2022SpecialRepresentative = Spc2022SpecialRepresentativeV17;
pub type Spc2022Claim = Spc2022ClaimV17;
pub type Spc2022WaterfallPool = Spc2022WaterfallPoolV17;
pub type Spc2022Stage = Spc2022StageV17;
pub type Spc2022Choice = Spc2022ChoiceV17;
pub type Spc2022Node = Spc2022NodeV17;
pub type Spc2022Config = Spc2022ConfigV17;
pub type Spc2022State = Spc2022StateV17;
pub type Spc2022Transition = Spc2022TransitionV17;
pub type Spc2022DeviationReport = Spc2022DeviationReportV17;

pub use self::advance_spc2022_v17 as advance_spc2022_misrep;
pub use self::allocate_spc2022_liability_v17 as allocate_spc2022_liability;
pub use self::compute_spc2022_loss_v17 as assess_investor_misrep_claim;
pub use self::compute_spc2022_loss_v17 as compute_spc2022_loss;
pub use self::initialize_spc2022_v17 as initialize_spc2022;
pub use self::offer_spc2022_advance_compensation_v17 as offer_spc2022_advance_compensation;
pub use self::register_spc2022_special_representative_v17 as register_spc2022_special_representative;
pub use self::solve_spc2022_game_v17 as solve_spc2022_misrep_game;
pub use self::validate_spc2022_config_v17 as validate_spc2022_config;
pub use self::validate_spc2022_state_v17 as validate_spc2022_state;
pub use self::verify_spc2022_deviation_v17 as verify_spc2022_misrep_deviation;
