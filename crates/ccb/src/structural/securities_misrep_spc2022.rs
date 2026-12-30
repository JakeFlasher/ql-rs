//! SPC Fa-Shi (2022) No. 2 securities-misrepresentation and EBL ledgers.
//!
//! All monetary fields are in fen. Dates are supplied legal findings, including
//! adjustments for after-close publication. Supply ex-rights adjusted prices and
//! quantities and one investor identity per person or investment product.

use super::exact_largest_remainder;
use crate::calendar::ChinaExchangeCalendar;
use crate::errors::CbPricingError;
use crate::governance::{
    ActorIdV11, CertificateScopeV11, ExactCertificateV11, ExactCoverageV11, ExactEdgeV11,
    ExactGameResultV11, ExactProfileV11, ExactRatio, ExactValueV11, ExactVerifyConfigV11,
    HistoryStepV11, HistoryV11, V11Game, V11Values,
};
use crate::governance::{Fen, inst_action as action_error};
use ql_time::{BusinessDayConvention, Date};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

fn invalid(message: impl Into<String>) -> CbPricingError {
    CbPricingError::InvalidInput(message.into())
}

fn exact_value(q: &ExactRatio) -> Result<ExactValueV11, CbPricingError> {
    let v = q.checked()?;
    ExactValueV11::new(
        i128::try_from(v.numerator).map_err(|_| crate::governance::v11_numeric())?,
        v.denominator,
    )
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

fn unique<'a>(ids: impl IntoIterator<Item = &'a str>, what: &str) -> Result<(), CbPricingError> {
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
    DiscloseCorrect {
        statement_id: String,
    },
    SubmitEvidence {
        evidence_id: String,
    },
    ElectAcceptAdvance {
        advance_id: String,
        accept: bool,
    },
    OptOut {
        representative_id: String,
    },
    AuthorizeRegisterSra {
        representative_id: String,
    },
    AdmitContestCausation {
        finding_id: String,
        admit: bool,
    },
    /// Unsupported for actual settlement. This action lacks a recipient and
    /// exposure, and a direct receipt cannot be booked as an advance.
    /// Use the resolved claim receipts and independent terminal marks.
    PostSponsorAuditorPayment {
        party: ActorIdV11,
        fen: ExactRatio,
    },
    AllocateWaterfall {
        pool_id: String,
    },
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
    /// Supplied loss-related commission and stamp tax for the full execution.
    /// Partial qualifying quantities take the same proportion of each charge.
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
    /// All-in value of the converted position, including the fractional tail.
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
    /// Includes the separate commission/tax component, before credits and deductions.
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
    /// Recoveries outside this pool, distinct from whole-fen disbursements.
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
    /// Actor-level wealth overrides. Absent actors retain their wallet balance.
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
    /// Outstanding claims on assessed losses after accepted advances.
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

fn validate_statement(
    calendar: &ChinaExchangeCalendar,
    s: &Spc2022FalseStatementV17,
) -> Result<Date, CbPricingError> {
    nonempty(&s.id, "statement")?;
    nonempty(&s.security_or_series, "security/series")?;
    nonempty(&s.materiality_evidence, "materiality evidence")?;
    nonempty(&s.source_authority, "statement authority")?;
    nonempty(&s.issuer.0, "issuer")?;
    let cutoff = statement_cutoff(s)?.date;
    if s.implementation_at.date >= cutoff {
        return Err(invalid("implementation must precede disclosure/correction"));
    }
    calendar
        .is_business_day(s.implementation_at.date)
        .map_err(|e| invalid(e.to_string()))?;
    calendar
        .adjust(cutoff, BusinessDayConvention::Following)
        .map_err(|e| invalid(e.to_string()))
}

fn check_session(calendar: &ChinaExchangeCalendar, date: Date) -> Result<(), CbPricingError> {
    if !calendar
        .is_business_day(date)
        .map_err(|e| invalid(e.to_string()))?
    {
        return Err(invalid(
            "market execution or close outside trading sessions",
        ));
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
        check_session(calendar, row.date)?;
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
    if !positive(&x.face_fen)
        || !positive(&x.conversion_price_fen)
        || !positive(&x.cb_acquisition_basis_fen)
        || x.cash_tail_fen
            .checked_cmp(&x.conversion_price_fen)?
            .is_ge()
    {
        return Err(invalid(
            "invalid conversion face, basis, price or sub-share cash tail",
        ));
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
    if !le(
        &c.receipts_fen.plus(&ExactRatio::integer(c.paid_fen))?,
        &c.recoverable_loss_fen,
    )? {
        return Err(invalid(
            "claim receipts and payments exceed recoverable loss",
        ));
    }
    if c.collateral_id.as_ref().is_some_and(String::is_empty)
        || c.source_claim_id
            .as_ref()
            .is_some_and(|id| id.is_empty() || id == &c.claim_id)
    {
        return Err(invalid("invalid collateral or source claim identity"));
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
                    || source.debtor != c.debtor
                    || ((c.paid_fen > 0 || positive(&c.receipts_fen))
                        && positive(&source.residual_fen)))
            {
                return Err(invalid("guarantor subrogation leaps unpaid original debt"));
            }
        }
    }
    Ok(())
}

fn claim_due(c: &Spc2022ClaimV17) -> Result<ExactRatio, CbPricingError> {
    let cap = c
        .recoverable_loss_fen
        .minus(&c.receipts_fen)?
        .minus(&ExactRatio::integer(c.paid_fen))?;
    Ok(if le(&c.residual_fen, &cap)? {
        c.residual_fen.clone()
    } else {
        cap
    })
}

fn validate_pool(pool: &Spc2022WaterfallPoolV17) -> Result<(), CbPricingError> {
    nonempty(&pool.pool_id, "pool")?;
    let order =
        |c: &Spc2022ClaimV17| (c.rank, c.origin == Spc2022ClaimOriginV17::GuaranteeRecourse);
    let last_paid = pool
        .claims
        .iter()
        .filter(|c| c.paid_fen > 0)
        .map(order)
        .max();
    for c in &pool.claims {
        rank_compatible(c)?;
        if last_paid.is_some_and(|rank| rank > order(c)) && claim_due(c)?.floor()? > 0 {
            return Err(invalid("pool skips unpaid senior rank"));
        }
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
    if lhs != rhs
        || crate::governance::v11_sum(pool.claims.iter().map(|cl| cl.paid_fen))?
            != pool.whole_fen_paid
    {
        return Err(invalid("waterfall cash conservation fails"));
    }
    Ok(())
}

fn validate_representative(
    r: &Spc2022SpecialRepresentativeV17,
    initial: bool,
) -> Result<(), CbPricingError> {
    nonempty(&r.representative_id, "representative")?;
    nonempty(&r.institution.0, "representative institution")?;
    nonempty(&r.court_case_id, "court case")?;
    nonempty(
        &r.homogeneous_security_period_causation_class,
        "homogeneous class",
    )?;
    nonempty(&r.judgment_or_settlement, "judgment/settlement")?;
    if r.registered_investors.iter().any(|id| id.0.is_empty())
        || !r.opt_out.is_subset(&r.registered_investors)
        || r.registered_investors.len() < 50
        || initial && r.registered_investors.len().saturating_sub(r.opt_out.len()) < 50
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
    c.limits.epsilon_fen.checked()?;
    if c.max_actions_per_stage == 0
        || !(1..=256).contains(&c.limits.max_depth)
        || c.limits.max_histories == 0
        || c.limits.max_action_evaluations == 0
    {
        return Err(invalid("invalid SPC game limits"));
    }
    if c.opening_cash_fen.keys().any(|a| a.0.is_empty()) {
        return Err(invalid("empty cash account"));
    }
    unique(c.statements.iter().map(|s| s.id.as_str()), "statement")?;
    trade_index(&c.trades)?;
    unique(
        c.conversions.iter().map(|x| x.bond_id.as_str()),
        "conversion",
    )?;
    unique(
        c.conversions
            .iter()
            .map(|x| x.economic_exposure_id.as_str()),
        "economic exposure",
    )?;
    unique(c.advances.iter().map(|x| x.advance_id.as_str()), "advance")?;
    unique(
        c.representatives
            .iter()
            .map(|x| x.representative_id.as_str()),
        "representative",
    )?;
    let claims = c
        .claims
        .iter()
        .chain(c.pools.iter().flat_map(|p| &p.claims));
    unique(claims.clone().map(|x| x.claim_id.as_str()), "claim")?;
    unique(
        claims.map(|x| x.economic_exposure_id.as_str()),
        "claim economic exposure",
    )?;
    unique(c.pools.iter().map(|x| x.pool_id.as_str()), "pool")?;
    for s in &c.statements {
        validate_statement(&c.calendar, s)?;
        if s.issuer != c.issuer {
            return Err(invalid("statement issuer differs from config issuer"));
        }
    }
    validate_market(&c.calendar, &c.market)?;
    for t in &c.trades {
        validate_trade(t)?;
        check_session(&c.calendar, t.at.date)?;
    }
    for x in &c.conversions {
        validate_conversion(x)?;
        check_session(&c.calendar, x.conversion_at.date)?;
    }
    let mut parties = BTreeSet::new();
    for p in &c.liability_parties {
        if p.party.0.is_empty() || !parties.insert(p.party.clone()) {
            return Err(invalid("duplicate/empty liability party"));
        }
        if p.proportional_fraction.checked()?.numerator == 0
            || p.role == Spc2022LiabilityRoleV17::Issuer && p.party != c.issuer
            || p.role == Spc2022LiabilityRoleV17::Controller && p.party != c.controller
        {
            return Err(invalid("liability fraction or configured role mismatch"));
        }
        p.joint_liability_cap_fen.checked()?;
        p.recourse_paid_fen.checked()?;
    }
    for a in &c.advances {
        validate_advance(c, a, false)?;
    }
    for r in &c.representatives {
        validate_representative(r, true)?;
        if r.institution != c.investor_protection_institution {
            return Err(invalid("representative institution mismatch"));
        }
    }
    for cl in &c.claims {
        rank_compatible(cl)?;
    }
    validate_recourse_subordination(&c.claims, "claim source id is unknown")?;
    for p in &c.pools {
        validate_pool(p)?;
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
    Ok(state)
}

pub fn validate_spc2022_state_v17(
    c: &Spc2022ConfigV17,
    s: &Spc2022StateV17,
) -> Result<(), CbPricingError> {
    validate_spc2022_config_v17(c)?;
    validate_state(c, s)
}

fn validate_loss(l: &Spc2022LossV17) -> Result<(), CbPricingError> {
    nonempty(&l.economic_exposure_id, "loss exposure")?;
    let amount = ratio_sum([
        l.market_deduction_fen.clone(),
        l.index_deduction_fen.clone(),
        l.industry_deduction_fen.clone(),
        l.issuer_event_deduction_fen.clone(),
        l.other_cause_deduction_fen.clone(),
        l.conversion_credit_fen.clone(),
        l.recoverable_loss_fen.clone(),
    ])?;
    if !le(&l.commission_tax_fen, &l.gross_investment_difference_fen)?
        || !eq(&amount, &l.gross_investment_difference_fen)?
        || !eq(
            &l.advance_fen.plus(&l.residual_claim_fen)?,
            &l.recoverable_loss_fen,
        )?
    {
        return Err(invalid("loss conservation identity fails"));
    }
    Ok(())
}

fn validate_state(c: &Spc2022ConfigV17, s: &Spc2022StateV17) -> Result<(), CbPricingError> {
    if s.conversions != c.conversions || s.claims != c.claims || c.pools.len() != s.pools.len() {
        return Err(invalid("SPC conversion, claim or pool register changed"));
    }
    if s.cash_fen != c.opening_cash_fen
        || s.cash_residual.keys().ne(s.cash_fen.keys())
        || s.cash_residual
            .values()
            .any(|r| r.numerator != 0 || r.denominator != 1)
    {
        return Err(invalid("SPC cash account or residual changed"));
    }
    for (opening, current) in c.pools.iter().zip(&s.pools) {
        if s.processed_ids
            .contains(&format!("pool:{}", opening.pool_id))
        {
            let mut expected = opening.clone();
            allocate_pool(&mut expected)?;
            if *current != expected {
                return Err(invalid("pool distributions disagree with authorized ranks"));
            }
        } else if current != opening {
            return Err(invalid("pool changed without allocation"));
        }
    }
    unique(
        s.findings.iter().map(|f| f.economic_exposure_id.as_str()),
        "causation finding",
    )?;
    let trades = if s.findings.iter().any(|f| !f.linked_trade_ids.is_empty()) {
        trade_index(&c.trades)?
    } else {
        BTreeMap::new()
    };
    for f in &s.findings {
        let stmt = c
            .statements
            .iter()
            .find(|stmt| stmt.id == f.statement_id)
            .ok_or_else(|| invalid("unknown finding statement"))?;
        linked_trades(&c.calendar, stmt, f, &trades)?;
    }
    unique(
        s.advances.iter().map(|a| a.advance_id.as_str()),
        "state advance",
    )?;
    unique(
        s.losses.iter().map(|l| l.economic_exposure_id.as_str()),
        "loss exposure",
    )?;
    let mut paid = BTreeMap::new();
    for a in &s.advances {
        validate_advance(c, a, true)?;
        if a.accepted_at
            .as_ref()
            .zip(s.last_at.as_ref())
            .is_some_and(|(accepted, last)| accepted > last)
            || !s
                .processed_ids
                .contains(&format!("advance:{}", a.advance_id))
            || c.advances
                .iter()
                .any(|x| x.advance_id == a.advance_id && x != a)
        {
            return Err(invalid("missing processed advance identity"));
        }
        let credited = paid
            .entry(a.covered_loss_ids[0].as_str())
            .or_insert_with(zero);
        *credited = credited.plus(&a.paid_fen)?;
    }
    for l in &s.losses {
        validate_loss(l)?;
        if !eq(
            &paid
                .remove(l.economic_exposure_id.as_str())
                .unwrap_or_else(zero),
            &l.advance_fen,
        )? {
            return Err(invalid("loss advance disagrees with payments"));
        }
    }
    if !paid.is_empty() {
        return Err(invalid("advance references unknown loss"));
    }
    // Allocation records carry an amount, not an exposure ID. Match each
    // occurrence to a distinct loss, including equal-valued claims.
    let mut unallocated: Vec<_> = s.losses.iter().collect();
    for allocation in &s.liabilities {
        let i = unallocated
            .iter()
            .position(|l| l.recoverable_loss_fen == allocation.recoverable_loss_fen)
            .ok_or_else(|| invalid("liability allocation has no corresponding loss"))?;
        if allocate_spc2022_liability_v17(unallocated.swap_remove(i), &c.liability_parties)?
            != *allocation
        {
            return Err(invalid("liability allocation disagrees with parties"));
        }
    }
    unique(
        s.representatives
            .iter()
            .map(|r| r.representative_id.as_str()),
        "state representative",
    )?;
    unique(
        s.representatives.iter().map(|r| r.court_case_id.as_str()),
        "registered case",
    )?;
    for r in &s.representatives {
        validate_registration(c, s, r, false)?;
    }
    validate_events(c, s)
}

fn validate_events(c: &Spc2022ConfigV17, s: &Spc2022StateV17) -> Result<(), CbPricingError> {
    for event in &s.processed_ids {
        let (kind, id) = event
            .split_once(':')
            .ok_or_else(|| invalid("malformed processed SPC event"))?;
        let reached = |when: &crate::governance::InstitutionalInstant| {
            s.last_at.as_ref().is_some_and(|last| last >= when)
        };
        let valid = match kind {
            "advance" => s.advances.iter().any(|a| a.advance_id == id),
            "declined" => {
                !s.advances.iter().any(|a| a.advance_id == id)
                    && c.advances
                        .iter()
                        .any(|a| a.advance_id == id && reached(&a.offered_at))
            }
            "pool" => s.last_at.is_some() && c.pools.iter().any(|p| p.pool_id == id),
            "representative" => s.representatives.iter().any(|r| r.representative_id == id),
            "optout" => {
                s.last_at.is_some()
                    && s.representatives.iter().any(|r| {
                        r.opt_out
                            .iter()
                            .any(|actor| opt_out_marker(&r.representative_id, actor) == *event)
                    })
            }
            "disclosure" | "correction" => c.statements.iter().any(|stmt| {
                stmt.id == id
                    && (if kind == "disclosure" {
                        &stmt.disclosure_at
                    } else {
                        &stmt.correction_at
                    })
                    .as_ref()
                    .is_some_and(reached)
            }),
            "admit" | "contest" => {
                s.last_at.is_some()
                    && s.findings.iter().any(|f| {
                        f.economic_exposure_id == id && f.transaction_causation == (kind == "admit")
                    })
            }
            "evidence" => s.last_at.is_some() && has_evidence(c, s, id),
            _ => false,
        };
        if !valid {
            return Err(invalid(
                "unrecognized or unsubstantiated processed SPC event",
            ));
        }
    }
    Ok(())
}

fn has_evidence(c: &Spc2022ConfigV17, s: &Spc2022StateV17, id: &str) -> bool {
    c.statements
        .iter()
        .any(|stmt| stmt.id == id || stmt.materiality_evidence == id)
        || s.findings.iter().any(|f| f.loss_causation_evidence == id)
}

// Sum the integer quotients and the small remainders separately. Even a
// constant maximum quote has a representable mean when its raw sum does not.
fn mean_close(rows: &[Spc2022MarketRowV17]) -> Result<ExactRatio, CbPricingError> {
    let n = rows.len() as u128;
    let mut whole = 0u128;
    let mut rem = zero();
    for row in rows {
        let v = &row.close_fen;
        let integer = v.numerator / v.denominator;
        whole = whole
            .checked_add(integer / n)
            .ok_or_else(crate::governance::v11_numeric)?;
        rem = rem
            .plus(&ExactRatio::integer(integer % n))?
            .plus(&ExactRatio::new(
                v.numerator % v.denominator,
                v.denominator,
            )?)?;
    }
    ExactRatio::integer(whole).plus(&rem.times(&ExactRatio::new(1, n)?)?)
}

fn benchmark_price_v17(
    calendar: &ChinaExchangeCalendar,
    cutoff: Date,
    market: &[Spc2022MarketRowV17],
) -> Result<(Date, ExactRatio), CbPricingError> {
    validate_market(calendar, market)?;
    let rows = &market[market.partition_point(|r| r.date < cutoff)..];
    let first = rows
        .first()
        .ok_or_else(|| invalid("market has no post-cutoff sessions"))?;
    let mut cumulative = 0u128;
    let mut expected_date = cutoff;
    for (i, row) in rows.iter().take(30).enumerate() {
        if row.date != expected_date || row.free_float_units != first.free_float_units {
            return Err(invalid(
                "missing benchmark session or inconsistent free float",
            ));
        }
        cumulative += u128::from(row.traded_volume_units);
        if i == 29 || (i >= 9 && cumulative >= u128::from(first.free_float_units)) {
            let window = &rows[..=i];
            let mean = mean_close(window)?;
            for item in window {
                if let Some(expected) = &item.expected_benchmark_close_fen
                    && !eq(expected, &mean)?
                {
                    return Err(invalid("benchmark close does not match expected evidence"));
                }
            }
            return Ok((row.date, mean));
        }
        expected_date = calendar
            .advance_business_days(row.date, 1)
            .map_err(|e| invalid(e.to_string()))?;
    }
    Err(invalid("insufficient rows for statutory benchmark"))
}

fn trade_index(
    trades: &[Spc2022TradeV17],
) -> Result<BTreeMap<&str, &Spc2022TradeV17>, CbPricingError> {
    let mut by_id = BTreeMap::new();
    for t in trades {
        if t.id.is_empty() || by_id.insert(t.id.as_str(), t).is_some() {
            return Err(invalid("empty or duplicate trade id"));
        }
    }
    Ok(by_id)
}

fn linked_trades<'a>(
    calendar: &ChinaExchangeCalendar,
    statement: &Spc2022FalseStatementV17,
    finding: &Spc2022CausationFindingV17,
    trades: &BTreeMap<&str, &'a Spc2022TradeV17>,
) -> Result<Vec<&'a Spc2022TradeV17>, CbPricingError> {
    if finding.statement_id != statement.id
        || finding.investor.0.is_empty()
        || finding.economic_exposure_id.is_empty()
    {
        return Err(invalid(
            "causation finding is not bound to statement/exposure",
        ));
    }
    nonempty(&finding.loss_causation_evidence, "loss causation evidence")?;
    unique(
        finding.linked_trade_ids.iter().map(String::as_str),
        "linked trade",
    )?;
    let mut selected = Vec::with_capacity(finding.linked_trade_ids.len());
    for id in &finding.linked_trade_ids {
        let t = *trades
            .get(id.as_str())
            .ok_or_else(|| invalid("finding references unknown trade"))?;
        validate_trade(t)?;
        check_session(calendar, t.at.date)?;
        if t.investor != finding.investor || t.security_or_series != statement.security_or_series {
            return Err(invalid("trade investor/security mismatch"));
        }
        selected.push(t);
    }
    selected.sort_by(|a, b| a.at.cmp(&b.at).then_with(|| a.id.cmp(&b.id)));
    Ok(selected)
}

struct Exposure {
    direction: Option<Spc2022TradeSideV17>,
    units: u128,
    basis: ExactRatio,
    proceeds: ExactRatio,
    fees: ExactRatio,
}

impl Exposure {
    fn include(&mut self, trade: &Spc2022TradeV17, before: bool) -> Result<(), CbPricingError> {
        let units = u128::from(trade.units);
        let fees = trade.commission_fen.plus(&trade.stamp_tax_fen)?;
        if before {
            if trade.side == *self.direction.get_or_insert(trade.side) {
                self.units = self
                    .units
                    .checked_add(units)
                    .ok_or_else(crate::governance::v11_numeric)?;
                self.basis = self
                    .basis
                    .plus(&trade.unit_price_fen.times(&ExactRatio::integer(units))?)?;
                self.fees = self.fees.plus(&fees)?;
            } else {
                let left = self.units.checked_sub(units).ok_or_else(|| {
                    invalid("trade reverses the linked exposure before disclosure")
                })?;
                let retained = ExactRatio::new(left, self.units)?;
                self.basis = self.basis.times(&retained)?;
                self.fees = self.fees.times(&retained)?;
                self.units = left;
            }
        } else if self.units > 0 && self.direction != Some(trade.side) {
            let take = self.units.min(units);
            self.units -= take;
            self.proceeds = self
                .proceeds
                .plus(&trade.unit_price_fen.times(&ExactRatio::integer(take))?)?;
            self.fees = self
                .fees
                .plus(&fees.times(&ExactRatio::new(take, units)?)?)?;
        }
        Ok(())
    }
}

/// One causation finding covers one direction. The first linked execution
/// from implementation through the eve of disclosure determines that side.
/// Earlier closures remove their share of moving-average basis. Later
/// opposite executions through the benchmark day close the affected balance.
/// A supplied conversion represents the entire remaining long position and
/// uses its all-in CB mark once in place of the market benchmark. Mixed exit
/// methods need separately identified exposures.
pub fn compute_spc2022_loss_v17(
    calendar: &ChinaExchangeCalendar,
    statement: &Spc2022FalseStatementV17,
    finding: &Spc2022CausationFindingV17,
    trades: &[Spc2022TradeV17],
    market: &[Spc2022MarketRowV17],
    conversion: Option<&Spc2022ConversionV17>,
    deductions: &Spc2022ProvedDeductionsV17,
) -> Result<Spc2022LossV17, CbPricingError> {
    let cutoff = validate_statement(calendar, statement)?;
    let linked = linked_trades(calendar, statement, finding, &trade_index(trades)?)?;
    let (end, benchmark) = benchmark_price_v17(calendar, cutoff, market)?;
    let mut exposure = Exposure {
        direction: None,
        units: 0,
        basis: zero(),
        proceeds: zero(),
        fees: zero(),
    };
    if finding.transaction_causation && finding.exclusion_flags.is_empty() {
        for t in linked {
            if t.at.date >= statement.implementation_at.date && t.at.date <= end {
                exposure.include(t, t.at.date < cutoff)?;
            }
        }
    }
    let (gross, commission_tax, conversion_credit) = if let Some(x) = conversion {
        validate_conversion(x)?;
        check_session(calendar, x.conversion_at.date)?;
        if x.holder != finding.investor
            || x.economic_exposure_id != finding.economic_exposure_id
            || x.conversion_at.date < cutoff
            || x.conversion_at.date > end
        {
            return Err(invalid("conversion exposure, holder or date mismatch"));
        }
        if exposure.direction != Some(Spc2022TradeSideV17::Buy)
            || exposure.units == 0
            || positive(&exposure.proceeds)
            || !eq(&x.cb_acquisition_basis_fen, &exposure.basis)?
        {
            return Err(CbPricingError::UnsupportedClause(
                "conversion needs one complete long exposure and matching acquisition basis".into(),
            ));
        }
        if x.conversion_date_cb_mark_fen
            .checked_cmp(&exposure.basis)?
            .is_lt()
        {
            (
                exposure.basis.plus(&exposure.fees)?,
                exposure.fees,
                x.conversion_date_cb_mark_fen.clone(),
            )
        } else {
            (exposure.basis.clone(), zero(), exposure.basis)
        }
    } else {
        let final_value = exposure
            .proceeds
            .plus(&benchmark.times(&ExactRatio::integer(exposure.units))?)?;
        let (debit, credit) = if exposure.direction == Some(Spc2022TradeSideV17::Sell) {
            (&final_value, &exposure.basis)
        } else {
            (&exposure.basis, &final_value)
        };
        if debit.checked_cmp(credit)?.is_gt() {
            (
                debit.minus(credit)?.plus(&exposure.fees)?,
                exposure.fees,
                zero(),
            )
        } else {
            (zero(), zero(), zero())
        }
    };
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
    validate_loss(loss)?;
    unique(
        parties.iter().map(|p| p.party.0.as_str()),
        "liability party",
    )?;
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
        if !le(&p.recourse_paid_fen, &cap)? {
            return Err(invalid("party contributions exceed liability cap"));
        }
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
    if !le(
        &ratio_sum(parties.iter().map(|p| p.recourse_paid_fen.clone()))?,
        &loss.recoverable_loss_fen,
    )? {
        return Err(invalid("joint payments exceed recoverable loss"));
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
            if le(&p.recourse_paid_fen, &share)? {
                zero()
            } else {
                p.recourse_paid_fen.minus(&share)?
            },
        );
    }
    Ok(Spc2022LiabilityAllocationV17 {
        recoverable_loss_fen: loss.recoverable_loss_fen.clone(),
        external_joint_cap_fen: external,
        party_share_fen: shares,
        recourse_fen: recourse,
    })
}

fn validate_advance(
    c: &Spc2022ConfigV17,
    a: &Spc2022AdvanceV17,
    accepted: bool,
) -> Result<(), CbPricingError> {
    nonempty(&a.advance_id, "advance")?;
    nonempty(&a.mandate, "advance mandate")?;
    nonempty(&a.recourse_source, "advance recourse source")?;
    let [id] = a.covered_loss_ids.as_slice() else {
        return Err(CbPricingError::UnsupportedClause(
            "one exposure per compensating payment is required".into(),
        ));
    };
    nonempty(id, "advance exposure")?;
    if a.investor_protection_institution != c.investor_protection_institution
        || (a.escrow_account != a.payer
            && a.escrow_account != c.investor_protection_institution
            && a.escrow_account != c.trustee)
        || (accepted && a.accepted_at.is_none())
        || a.accepted_at.as_ref().is_some_and(|at| at < &a.offered_at)
        || !eq(&a.paid_fen, &a.subrogated_fen)?
        || (accepted || a.accepted_at.is_some()) && !positive(&a.paid_fen)
        || a.payer != c.investor_protection_institution
            && a.payer != c.issuer
            && a.payer != c.controller
            && !c.liability_parties.iter().any(|p| {
                p.party == a.payer
                    && matches!(
                        p.role,
                        Spc2022LiabilityRoleV17::Sponsor | Spc2022LiabilityRoleV17::Underwriter
                    )
            })
    {
        return Err(invalid(
            "invalid advance authority, escrow, dates or subrogation",
        ));
    }
    Ok(())
}

fn record_advance(
    c: &Spc2022ConfigV17,
    s: &mut Spc2022StateV17,
    loss: &Spc2022LossV17,
    a: &Spc2022AdvanceV17,
) -> Result<(), CbPricingError> {
    validate_loss(loss)?;
    validate_advance(c, a, true)?;
    let marker = format!("advance:{}", a.advance_id);
    if a.covered_loss_ids[0] != loss.economic_exposure_id
        || a.accepted_at
            .as_ref()
            .zip(s.last_at.as_ref())
            .is_some_and(|(accepted, last)| accepted > last)
        || s.processed_ids
            .contains(&format!("declined:{}", a.advance_id))
        || s.processed_ids.contains(&marker)
        || c.advances
            .iter()
            .any(|x| x.advance_id == a.advance_id && x != a)
    {
        return Err(action_error(
            "advance conflicts with the loss or a prior election",
        ));
    }
    let pos = s
        .losses
        .iter()
        .position(|l| l.economic_exposure_id == loss.economic_exposure_id);
    let mut next = loss.clone();
    if let Some(i) = pos {
        let current = &s.losses[i];
        next.advance_fen = current.advance_fen.clone();
        next.residual_claim_fen = current.residual_claim_fen.clone();
        if &next != current {
            return Err(invalid("changed advance loss basis"));
        }
    } else if positive(&loss.advance_fen) {
        return Err(invalid("missing prior advance records"));
    }
    if !le(&a.paid_fen, &next.residual_claim_fen)? || !le(&a.paid_fen, &loss.residual_claim_fen)? {
        return Err(action_error("advance exceeds residual claim"));
    }
    next.advance_fen = next.advance_fen.plus(&a.paid_fen)?;
    next.residual_claim_fen = next.residual_claim_fen.minus(&a.paid_fen)?;
    validate_loss(&next)?;
    if let Some(i) = pos {
        s.losses[i] = next;
    } else {
        s.losses.push(next);
    }
    s.advances.push(a.clone());
    s.processed_ids.insert(marker);
    Ok(())
}

/// Record a resolved external advance and corresponding subrogation.
/// The external escrow is outside the game cash accounts.
pub fn offer_spc2022_advance_compensation_v17(
    config: &Spc2022ConfigV17,
    state: &mut Spc2022StateV17,
    loss: &Spc2022LossV17,
    advance: &Spc2022AdvanceV17,
) -> Result<(), CbPricingError> {
    validate_spc2022_state_v17(config, state)?;
    record_advance(config, state, loss, advance)
}

fn opt_out_marker(id: &str, investor: &ActorIdV11) -> String {
    format!("optout:{}:{id}:{}", id.len(), investor.0)
}

fn validate_registration(
    c: &Spc2022ConfigV17,
    s: &Spc2022StateV17,
    r: &Spc2022SpecialRepresentativeV17,
    initial: bool,
) -> Result<(), CbPricingError> {
    validate_representative(r, initial)?;
    let marker = format!("representative:{}", r.representative_id);
    if r.institution != c.investor_protection_institution
        || s.processed_ids.contains(&marker) == initial
    {
        return Err(invalid(
            "special representative institution or identity invalid",
        ));
    }
    // SPC representative-litigation rules, Arts. 32 and 36. Only the initial
    // mandate needs fifty participants. Later withdrawals do not end standing.
    let mut original = r.clone();
    if !initial {
        original.opt_out.retain(|a| {
            !s.processed_ids
                .contains(&opt_out_marker(&r.representative_id, a))
        });
        validate_representative(&original, true)?;
    }
    if c.representatives
        .iter()
        .any(|x| x.representative_id == r.representative_id && x != &original)
    {
        return Err(invalid("representative terms differ from mandate"));
    }
    let mut class = None;
    for investor in &r.registered_investors {
        let candidates: BTreeSet<_> = s
            .findings
            .iter()
            .filter(|f| {
                &f.investor == investor && f.transaction_causation && f.exclusion_flags.is_empty()
            })
            .map(|f| &f.statement_id)
            .collect();
        let common = match class {
            None => candidates,
            Some(previous) => candidates.intersection(&previous).copied().collect(),
        };
        if common.is_empty() {
            return Err(invalid(
                "registered investor lacks a common eligible finding",
            ));
        }
        class = Some(common);
    }
    Ok(())
}

fn register(
    c: &Spc2022ConfigV17,
    s: &mut Spc2022StateV17,
    r: &Spc2022SpecialRepresentativeV17,
) -> Result<(), CbPricingError> {
    validate_registration(c, s, r, true)?;
    if s.representatives
        .iter()
        .any(|old| old.court_case_id == r.court_case_id)
    {
        return Err(action_error("duplicate registration for this case"));
    }
    s.representatives.push(r.clone());
    s.processed_ids
        .insert(format!("representative:{}", r.representative_id));
    Ok(())
}

pub fn register_spc2022_special_representative_v17(
    config: &Spc2022ConfigV17,
    state: &mut Spc2022StateV17,
    representative: &Spc2022SpecialRepresentativeV17,
) -> Result<(), CbPricingError> {
    validate_spc2022_state_v17(config, state)?;
    register(config, state, representative)
}

fn allocate_pool(pool: &mut Spc2022WaterfallPoolV17) -> Result<(), CbPricingError> {
    let mut available = pool.residual_cash_fen;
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
                demands.insert(c.claim_id.clone(), claim_due(c)?);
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
                .checked_sub(crate::governance::v11_sum(payments.values().copied())?)
                .ok_or_else(|| invalid("waterfall payment overflow"))?;
        }
    }
    pool.whole_fen_paid = paid_total;
    pool.residual_cash_fen = available;
    Ok(())
}

fn apply_action_v17(
    c: &Spc2022ConfigV17,
    s: &mut Spc2022StateV17,
    action: &Spc2022ActionV17,
    actor: &ActorIdV11,
) -> Result<(), CbPricingError> {
    use Spc2022ActionV17 as A;
    let at = s
        .last_at
        .as_ref()
        .ok_or_else(|| invalid("missing SPC event clock"))?;
    let marker = match action {
        A::Wait => return Ok(()),
        A::DiscloseCorrect { statement_id } => {
            let stmt = c
                .statements
                .iter()
                .find(|stmt| &stmt.id == statement_id)
                .ok_or_else(|| action_error("unknown statement"))?;
            if actor != &stmt.issuer && actor != &c.court {
                return Err(action_error("unauthorized correction"));
            }
            let kind = if stmt.disclosure_at.as_ref() == Some(at) {
                "disclosure"
            } else if stmt.correction_at.as_ref() == Some(at) {
                "correction"
            } else {
                return Err(action_error("disclosure or correction clock"));
            };
            format!("{kind}:{statement_id}")
        }
        A::SubmitEvidence { evidence_id } => {
            if !has_evidence(c, s, evidence_id) {
                return Err(action_error("unknown evidence"));
            }
            format!("evidence:{evidence_id}")
        }
        A::AdmitContestCausation { finding_id, admit } => {
            let mut matching = s
                .findings
                .iter_mut()
                .filter(|f| &f.economic_exposure_id == finding_id || &f.statement_id == finding_id);
            let f = matching
                .next()
                .ok_or_else(|| action_error("unknown causation finding"))?;
            if actor != &c.court
                || matching.next().is_some()
                || s.losses
                    .iter()
                    .any(|l| l.economic_exposure_id == f.economic_exposure_id)
            {
                return Err(action_error(
                    "unauthorized, ambiguous or settled causation finding",
                ));
            }
            let (kind, opposite) = if *admit {
                ("admit", "contest")
            } else {
                ("contest", "admit")
            };
            if s.processed_ids
                .contains(&format!("{opposite}:{}", f.economic_exposure_id))
            {
                return Err(action_error("causation already determined"));
            }
            f.transaction_causation = *admit;
            format!("{kind}:{}", f.economic_exposure_id)
        }
        A::ElectAcceptAdvance { advance_id, accept } => {
            let a = c
                .advances
                .iter()
                .find(|a| &a.advance_id == advance_id)
                .ok_or_else(|| action_error("unknown advance"))?;
            let id = &a.covered_loss_ids[0];
            if at < &a.offered_at
                || !s.findings.iter().any(|f| {
                    &f.economic_exposure_id == id
                        && &f.investor == actor
                        && f.transaction_causation
                        && f.exclusion_flags.is_empty()
                })
            {
                return Err(action_error("advance election authority or clock"));
            }
            if *accept {
                if a.accepted_at.as_ref().is_none_or(|accepted| accepted != at) {
                    return Err(action_error("advance acceptance clock"));
                }
                let loss = s
                    .losses
                    .iter()
                    .find(|l| &l.economic_exposure_id == id)
                    .cloned()
                    .ok_or_else(|| action_error("advance has no state loss"))?;
                return record_advance(c, s, &loss, a);
            }
            if a.accepted_at.as_ref().is_some_and(|accepted| accepted < at)
                || s.processed_ids.contains(&format!("advance:{advance_id}"))
            {
                return Err(action_error("advance election closed"));
            }
            format!("declined:{advance_id}")
        }
        A::OptOut { representative_id } => {
            let r = s
                .representatives
                .iter_mut()
                .find(|r| &r.representative_id == representative_id)
                .ok_or_else(|| action_error("unknown representative"))?;
            if !r.registered_investors.contains(actor) || !r.opt_out.insert(actor.clone()) {
                return Err(action_error("unregistered or duplicate opt-out"));
            }
            opt_out_marker(representative_id, actor)
        }
        A::AuthorizeRegisterSra { representative_id } => {
            let r = c
                .representatives
                .iter()
                .find(|r| &r.representative_id == representative_id)
                .ok_or_else(|| action_error("unknown representative"))?;
            if actor != &r.institution && actor != &c.court {
                return Err(action_error("representative authority"));
            }
            return register(c, s, r);
        }
        A::PostSponsorAuditorPayment { party, fen } => {
            if party != actor
                || !positive(&fen.checked()?)
                || !c.liability_parties.iter().any(|p| {
                    &p.party == party
                        && matches!(
                            p.role,
                            Spc2022LiabilityRoleV17::Sponsor | Spc2022LiabilityRoleV17::Auditor
                        )
                        && !p.no_fault_defense_proved
                })
            {
                return Err(action_error("invalid external liability receipt"));
            }
            return Err(CbPricingError::UnsupportedClause(
                "direct liability receipt lacks a recipient and linked exposure".into(),
            ));
        }
        A::AllocateWaterfall { pool_id } => {
            if actor != &c.administrator {
                return Err(action_error("only the administrator may allocate a pool"));
            }
            let pool = s
                .pools
                .iter_mut()
                .find(|p| &p.pool_id == pool_id)
                .ok_or_else(|| action_error("unknown waterfall pool"))?;
            allocate_pool(pool)?;
            format!("pool:{pool_id}")
        }
    };
    if !s.processed_ids.insert(marker) {
        return Err(action_error("duplicate SPC event"));
    }
    Ok(())
}

fn validate_node(c: &Spc2022ConfigV17, n: &Spc2022NodeV17) -> Result<(), CbPricingError> {
    if n.index == usize::MAX || n.terminal && !n.successors.is_empty() {
        return Err(invalid("invalid SPC node geometry"));
    }
    if n.stages.len() > 128 {
        return Err(CbPricingError::ResourceLimit("V11 stage budget".into()));
    }
    for st in &n.stages {
        nonempty(&st.actor.0, "stage actor")?;
        if st.actions.is_empty() {
            return Err(invalid("empty SPC menu"));
        }
        if st.actions.len() > c.max_actions_per_stage {
            return Err(CbPricingError::ResourceLimit(
                "SPC stage action bound".into(),
            ));
        }
        crate::governance::inst_unique(st.actions.iter().map(|(id, _)| id.as_str()))?;
    }
    for (actor, value) in &n.terminal_marks_fen {
        nonempty(&actor.0, "terminal actor")?;
        value.checked()?;
    }
    Ok(())
}

fn enter(s: &Spc2022StateV17, n: &Spc2022NodeV17) -> Result<Spc2022StateV17, CbPricingError> {
    if s.last_at.as_ref().is_some_and(|at| at >= &n.at) {
        return Err(invalid("node clock is not strictly increasing"));
    }
    let mut next = s.clone();
    next.last_at = Some(n.at.clone());
    Ok(next)
}

fn claims(s: &Spc2022StateV17) -> impl Iterator<Item = &Spc2022ClaimV17> {
    s.claims
        .iter()
        .chain(s.pools.iter().flat_map(|p| &p.claims))
}

fn finish(
    c: &Spc2022ConfigV17,
    s: &Spc2022StateV17,
    n: &Spc2022NodeV17,
) -> Result<(), CbPricingError> {
    validate_state(c, s)?;
    if n.terminal
        && (claims(s).any(|x| positive(&x.residual_fen))
            || s.pools.iter().any(|p| p.residual_cash_fen != 0)
            || s.losses.iter().any(|l| positive(&l.residual_claim_fen)))
    {
        return Err(action_error(
            "terminal transition has nonzero legal residual",
        ));
    }
    Ok(())
}

pub fn advance_spc2022_v17(
    c: &Spc2022ConfigV17,
    input: &Spc2022StateV17,
    n: &Spc2022NodeV17,
    choices: &[Spc2022ChoiceV17],
) -> Result<Spc2022TransitionV17, CbPricingError> {
    validate_spc2022_state_v17(c, input)?;
    validate_node(c, n)?;
    if choices.len() != n.stages.len() {
        return Err(invalid("every game stage requires exactly one choice"));
    }
    let mut state = enter(input, n)?;
    state.history.push(HistoryStepV11::Arrive { node: n.index });
    for (i, (choice, st)) in choices.iter().zip(&n.stages).enumerate() {
        if choice.stage != i {
            return Err(invalid("SPC choices must follow stage order"));
        }
        let (id, action) = st
            .actions
            .iter()
            .find(|(id, _)| id == &choice.action_id)
            .ok_or_else(|| invalid("action id is not in stage menu"))?;
        apply_action_v17(c, &mut state, action, &st.actor)?;
        state.history.push(HistoryStepV11::Choose {
            node: n.index,
            stage: i,
            actor: st.actor.clone(),
            action_id: id.clone(),
        });
    }
    finish(c, &state, n)?;
    let claim_residual = ratio_sum(claims(&state).map(|x| x.residual_fen.clone()))?;
    let cash_residual = ExactValueV11::from_fen(crate::governance::v11_sum(
        state.pools.iter().map(|p| p.residual_cash_fen),
    )?)?;
    let liability_residual = exact_value(&ratio_sum(
        state.losses.iter().map(|l| l.residual_claim_fen.clone()),
    )?)?;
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
        let q = claims(&state)
            .filter(|c| c.rank == rank)
            .map(|c| c.residual_fen.clone())
            .try_fold(zero(), |a, b| a.plus(&b))?;
        Ok((rank, exact_value(&q)?))
    })
    .collect::<Result<BTreeMap<_, _>, CbPricingError>>()?;
    Ok(Spc2022TransitionV17 {
        state,
        cash_residual_fen: cash_residual,
        claim_residual_fen: exact_value(&claim_residual)?,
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
    crate::governance::impl_v11_game_header!(Spc2022StateV17);
    fn initial_history(&self) -> HistoryV11 {
        self.initial.history.clone()
    }

    fn validate_node(&self, n: usize) -> Result<(), CbPricingError> {
        let node = &self.nodes[n];
        if node.index != n || node.terminal != node.successors.is_empty() {
            return Err(invalid("invalid terminal status or node index"));
        }
        validate_node(self.config, node)
    }
    fn enter(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        enter(state, &self.nodes[n])
    }
    fn action(
        &self,
        state: &Self::State,
        n: usize,
        k: usize,
        a: usize,
    ) -> Result<Self::State, CbPricingError> {
        let stage = &self.nodes[n].stages[k];
        let mut next = state.clone();
        apply_action_v17(self.config, &mut next, &stage.actions[a].1, &stage.actor)?;
        Ok(next)
    }
    fn finish(&self, state: &Self::State, n: usize) -> Result<Self::State, CbPricingError> {
        finish(self.config, state, &self.nodes[n])?;
        Ok(state.clone())
    }
    fn terminal(&self, state: &Self::State, n: usize) -> Result<V11Values, CbPricingError> {
        let node = &self.nodes[n];
        self.actors()
            .into_iter()
            .map(|actor| {
                let value = if let Some(v) = node.terminal_marks_fen.get(&actor) {
                    exact_value(v)?
                } else {
                    let wallet =
                        ExactValueV11::from_fen(state.cash_fen.get(&actor).copied().unwrap_or(0))?;
                    if let Some(residual) = state.cash_residual.get(&actor) {
                        wallet.checked_add(residual)?
                    } else {
                        wallet
                    }
                };
                Ok((actor, value))
            })
            .collect()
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
        actors.extend(self.config.opening_cash_fen.keys().cloned());
        for a in self.config.advances.iter().chain(&self.initial.advances) {
            actors.insert(a.payer.clone());
            actors.insert(a.escrow_account.clone());
        }
        for r in self
            .config
            .representatives
            .iter()
            .chain(&self.initial.representatives)
        {
            actors.extend(r.registered_investors.iter().cloned());
        }
        actors.extend(self.initial.findings.iter().map(|f| f.investor.clone()));
        actors.extend(claims(self.initial).map(|c| c.debtor.clone()));
        actors.extend(self.initial.conversions.iter().map(|c| c.holder.clone()));
        for n in self.nodes {
            actors.extend(n.terminal_marks_fen.keys().cloned());
            for s in &n.stages {
                actors.insert(s.actor.clone());
            }
        }
        actors.into_iter().collect()
    }
}

fn prepared_game<'a>(
    c: &'a Spc2022ConfigV17,
    initial: &'a Spc2022StateV17,
    nodes: &'a [Spc2022NodeV17],
) -> Result<Spc2022GameV17<'a>, CbPricingError> {
    validate_spc2022_state_v17(c, initial)?;
    if nodes.is_empty() {
        return Err(invalid("empty SPC game"));
    }
    Ok(Spc2022GameV17 {
        config: c,
        initial,
        nodes,
    })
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
    let game = prepared_game(c, initial, nodes)?;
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
    let game = prepared_game(c, initial, nodes)?;
    let cert =
        crate::governance::v11_verify(&game, &game_limits(c), c.max_actions_per_stage, profile)?;
    if !matches!(cert.coverage, ExactCoverageV11::Complete) {
        return Err(invalid("incomplete deviation certificate"));
    }
    if cert.epsilon_equilibrium != Some(true)
        || cert
            .actors
            .iter()
            .any(|a| positive(&a.max_subgame_gain_fen) || positive(&a.root_gain_fen))
    {
        return Err(invalid("nonzero unilateral deviation"));
    }
    Ok(Spc2022DeviationReportV17 {
        certificate: cert,
        max_unilateral_deviation_fen: Some(zero()),
    })
}

/// Computes the SPC 2022 judicial interpretation Article 26 post-disclosure
/// turnover-based benchmark price (`10`..=`30` trading days) in fen.
pub fn compute_spc2022_benchmark_price(
    calendar: &ChinaExchangeCalendar,
    statement: &Spc2022FalseStatementV17,
    market: &[Spc2022MarketRowV17],
) -> Result<ExactRatio, CbPricingError> {
    let cutoff = validate_statement(calendar, statement)?;
    Ok(benchmark_price_v17(calendar, cutoff, market)?.1)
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
