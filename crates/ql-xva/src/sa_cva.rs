//! Basel MAR50.27–77 SA-CVA and the supported CRE22/Annex 7 haircut subset.
//! NFRA Annex 17 governs CVA, Annex 9 CCR; no NFRA SA-CVA coefficients are inferred.

use crate::sa_ccr_capital::RegulatoryProfileV15;
use ql_ad::{Real, ScaledJetCoeff};
use ql_math::scaled_math::{frexp, scalbn};

pub const SA_CVA_HEDGE_DISALLOWANCE_R_V16: f64 = 0.01;
pub const DEFAULT_M_CVA_V16: f64 = 1.0;
pub const DS_CVA_V16: f64 = 0.65;
pub const SA_CVA_PARAMETER_VERSION_V16: &str = "Basel-MAR50-2023-01-01/2020-07-08";

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SaCvaRiskClassV16 {
    InterestRate,
    ForeignExchange,
    CounterpartyCredit,
    ReferenceCredit,
    Equity,
    Commodity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SaCvaRiskTypeV16 {
    Delta,
    Vega,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaCvaQualityV16 {
    InvestmentGrade,
    HighYieldOrUnrated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaCvaUnitV16 {
    CashPerAbsoluteMove,
    CashPerRelativeMove,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaCvaComponentV16 {
    Yield,
    Inflation,
    Spot,
    Spread,
    Volatility,
    InflationVolatility,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaCvaTenorV16 {
    None,
    Parallel,
    M6,
    Y1,
    Y2,
    Y3,
    Y5,
    Y10,
    Y30,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaCvaFactorV16 {
    pub factor_id: String,
    pub risk_class: SaCvaRiskClassV16,
    pub risk_type: SaCvaRiskTypeV16,
    pub unit: SaCvaUnitV16,
    pub component: SaCvaComponentV16,
    pub currency: Option<String>,
    pub bucket: u16,
    pub sector: Option<u8>,
    pub quality: Option<SaCvaQualityV16>,
    pub tenor: SaCvaTenorV16,
    /// Counterparty or index identity. Sector, credit quality and legal
    /// group are common to every tenor of a given name and series.
    pub name_id: Option<String>,
    pub legal_group_id: Option<String>,
    pub index_series: Option<String>,
    pub qualified_index: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaCvaHedgeKindV16 {
    SingleNameCds,
    SingleNameContingentCds,
    IndexCds,
    MarketRisk,
    TranchedCredit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaCvaHedgeRecognitionV16 {
    EligibleExternalWhole,
    EligibleInternalWholeMatched,
    Ineligible,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaCvaHedgeV16 {
    pub trade_id: String,
    pub kind: SaCvaHedgeKindV16,
    pub recognition: SaCvaHedgeRecognitionV16,
    pub credit_designation: Option<SaCvaRiskClassV16>,
}

impl SaCvaHedgeV16 {
    /// Whether this hedge can have a nonzero sensitivity in the specified class.
    pub fn allows_sensitivity(&self, class: SaCvaRiskClassV16) -> bool {
        use SaCvaRiskClassV16::{CounterpartyCredit, ReferenceCredit};
        match class {
            CounterpartyCredit if self.kind == SaCvaHedgeKindV16::MarketRisk => false,
            CounterpartyCredit | ReferenceCredit => {
                self.credit_designation.is_none_or(|d| d == class)
            }
            _ => true,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaSpecV16 {
    pub reporting_currency: String,
    pub m_cva: f64,
    pub factors: Vec<SaCvaFactorV16>,
    pub hedges: Vec<SaCvaHedgeV16>,
}

#[derive(Clone, Copy, Debug)]
pub struct SaCvaInputV16<'a, T: Real> {
    /// Aggregate CVA changes per unit shock in prepared factor order.
    pub cva: &'a [T],
    /// Signed hedge value changes per unit shock, trade-major then factor.
    /// MAR50.52 subtracts the combined eligible hedge from CVA.
    pub hedges: &'a [T],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SaCvaErrorV16 {
    InvalidParameter(String),
    DuplicateIdentifier(String),
    InvalidFactor(String),
    InvalidHedge(String),
    InvalidDimension,
    NonFinite(String),
    Numerical(String),
}

impl std::fmt::Display for SaCvaErrorV16 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for SaCvaErrorV16 {}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaCvaTotalsV16<T: Real> {
    pub delta_by_class: [T; 6],
    pub vega_by_class: [T; 6],
    pub delta: T,
    pub vega: T,
    pub total: T,
    pub rwa: T,
    pub non_differentiable: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaCvaBucketNumbersV16<T: Real> {
    pub net_sum: T,
    pub hedge_square_sum: T,
    pub capital: T,
    pub capped_sum: T,
    pub non_differentiable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SaCvaBucketKeyV16 {
    pub risk_class: SaCvaRiskClassV16,
    pub risk_type: SaCvaRiskTypeV16,
    pub currency: Option<String>,
    pub bucket: u16,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaBucketLayoutV16 {
    pub key: SaCvaBucketKeyV16,
    pub factor_indices: Vec<usize>,
    pub rho: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaClassLayoutV16 {
    pub risk_class: SaCvaRiskClassV16,
    pub risk_type: SaCvaRiskTypeV16,
    pub bucket_indices: Vec<usize>,
    pub gamma: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedSaCvaV16 {
    spec: SaCvaSpecV16,
    risk_weights: Vec<f64>,
    buckets: Vec<SaCvaBucketLayoutV16>,
    classes: Vec<SaCvaClassLayoutV16>,
}

#[derive(Clone, Debug)]
pub struct SaCvaWorkspaceV16<T: Real> {
    weighted_hedges: Vec<T>,
    net: Vec<T>,
    bucket_numbers: Vec<SaCvaBucketNumbersV16<T>>,
}

impl SaCvaSpecV16 {
    pub fn new(
        reporting_currency: impl Into<String>,
        factors: Vec<SaCvaFactorV16>,
        hedges: Vec<SaCvaHedgeV16>,
    ) -> Self {
        Self {
            reporting_currency: reporting_currency.into(),
            m_cva: DEFAULT_M_CVA_V16,
            factors,
            hedges,
        }
    }
}

impl PreparedSaCvaV16 {
    pub fn spec(&self) -> &SaCvaSpecV16 {
        &self.spec
    }

    pub fn risk_weights(&self) -> &[f64] {
        &self.risk_weights
    }

    pub fn buckets(&self) -> &[SaCvaBucketLayoutV16] {
        &self.buckets
    }

    pub fn classes(&self) -> &[SaCvaClassLayoutV16] {
        &self.classes
    }
}

impl<T: Real> SaCvaWorkspaceV16<T> {
    pub fn new(prepared: &PreparedSaCvaV16) -> Self {
        let zero = SaCvaBucketNumbersV16 {
            net_sum: T::zero(),
            hedge_square_sum: T::zero(),
            capital: T::zero(),
            capped_sum: T::zero(),
            non_differentiable: false,
        };
        Self {
            weighted_hedges: vec![T::zero(); prepared.spec.factors.len()],
            net: vec![T::zero(); prepared.spec.factors.len()],
            bucket_numbers: vec![zero; prepared.buckets.len()],
        }
    }

    pub fn bucket_numbers(&self) -> &[SaCvaBucketNumbersV16<T>] {
        &self.bucket_numbers
    }
}

pub fn prepare_sa_cva_v16(spec: &SaCvaSpecV16) -> Result<PreparedSaCvaV16, SaCvaErrorV16> {
    if !canonical_currency(&spec.reporting_currency) || !spec.m_cva.is_finite() || spec.m_cva < 1.0
    {
        return Err(SaCvaErrorV16::InvalidParameter(
            "reporting currency/m_cva".into(),
        ));
    }
    let mut ids = std::collections::BTreeSet::new();
    let mut risk_weights = Vec::with_capacity(spec.factors.len());
    let mut grouped = std::collections::BTreeMap::<SaCvaBucketKeyV16, Vec<usize>>::new();
    for (i, factor) in spec.factors.iter().enumerate() {
        if factor.factor_id.trim().is_empty() || !ids.insert(&factor.factor_id) {
            return Err(SaCvaErrorV16::DuplicateIdentifier(factor.factor_id.clone()));
        }
        risk_weights.push(factor_weight(factor, &spec.reporting_currency)?);
        if spec.factors[..i]
            .iter()
            .any(|other| conflicting_factors(other, factor))
        {
            return Err(SaCvaErrorV16::InvalidFactor(format!(
                "duplicate or inconsistent economic factor: {}",
                factor.factor_id
            )));
        }
        grouped
            .entry(SaCvaBucketKeyV16 {
                risk_class: factor.risk_class,
                risk_type: factor.risk_type,
                currency: factor.currency.clone(),
                bucket: factor.bucket,
            })
            .or_default()
            .push(i);
    }
    ids.clear();
    for hedge in &spec.hedges {
        if hedge.trade_id.trim().is_empty() || !ids.insert(&hedge.trade_id) {
            return Err(SaCvaErrorV16::DuplicateIdentifier(hedge.trade_id.clone()));
        }
        let credit = matches!(
            hedge.kind,
            SaCvaHedgeKindV16::SingleNameCds
                | SaCvaHedgeKindV16::SingleNameContingentCds
                | SaCvaHedgeKindV16::IndexCds
        );
        if (credit
            && !matches!(
                hedge.credit_designation,
                Some(SaCvaRiskClassV16::CounterpartyCredit | SaCvaRiskClassV16::ReferenceCredit)
            ))
            || (!credit && hedge.credit_designation.is_some())
            || (hedge.kind == SaCvaHedgeKindV16::TranchedCredit
                && hedge.recognition != SaCvaHedgeRecognitionV16::Ineligible)
        {
            return Err(SaCvaErrorV16::InvalidHedge(hedge.trade_id.clone()));
        }
    }
    let buckets: Vec<_> = grouped
        .into_iter()
        .map(|(key, factor_indices)| {
            let rho = factor_indices
                .iter()
                .flat_map(|&i| {
                    factor_indices.iter().map(move |&j| {
                        if i == j {
                            1.0
                        } else {
                            factor_rho(&spec.factors[i], &spec.factors[j])
                        }
                    })
                })
                .collect();
            SaCvaBucketLayoutV16 {
                key,
                factor_indices,
                rho,
            }
        })
        .collect();
    let mut classes = Vec::with_capacity(11);
    for risk_class in RISK_CLASSES {
        for risk_type in [SaCvaRiskTypeV16::Delta, SaCvaRiskTypeV16::Vega] {
            if risk_class == SaCvaRiskClassV16::CounterpartyCredit
                && risk_type == SaCvaRiskTypeV16::Vega
            {
                continue;
            }
            let bucket_indices: Vec<_> = buckets
                .iter()
                .enumerate()
                .filter_map(|(i, b)| {
                    (b.key.risk_class == risk_class && b.key.risk_type == risk_type).then_some(i)
                })
                .collect();
            let gamma = bucket_indices
                .iter()
                .flat_map(|&i| {
                    bucket_indices
                        .iter()
                        .map(|&j| {
                            if i == j {
                                1.0
                            } else {
                                bucket_gamma(
                                    risk_class,
                                    buckets[i].key.bucket,
                                    buckets[j].key.bucket,
                                )
                            }
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
            classes.push(SaCvaClassLayoutV16 {
                risk_class,
                risk_type,
                bucket_indices,
                gamma,
            });
        }
    }
    Ok(PreparedSaCvaV16 {
        spec: spec.clone(),
        risk_weights,
        buckets,
        classes,
    })
}

#[inline]
pub fn try_evaluate_sa_cva_v16<T: Real>(
    prepared: &PreparedSaCvaV16,
    input: SaCvaInputV16<'_, T>,
    workspace: &mut SaCvaWorkspaceV16<T>,
) -> Result<SaCvaTotalsV16<T>, SaCvaErrorV16> {
    ql_ad::TapeScope::rollback_on_err(|| {
        // Clear diagnostics even on failure; a reused workspace must not expose stale success.
        workspace.bucket_numbers.clear();
        let result = evaluate_inner(prepared, input, workspace);
        if result.is_err() {
            workspace.bucket_numbers.clear();
        }
        result
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaCvaSectorV16 {
    Sovereign,
    PublicSector,
    Financial,
    BasicMaterialsEnergyIndustrial,
    ConsumerTransport,
    TechnologyTelecom,
    HealthcareUtilitiesProfessional,
    Other,
}

pub fn ba_cva_risk_weight_v16(
    profile: RegulatoryProfileV15,
    sector: BaCvaSectorV16,
    quality: SaCvaQualityV16,
) -> f64 {
    // The published numeric rows coincide; classification remains profile-specific.
    match profile {
        RegulatoryProfileV15::BaselIII2023 | RegulatoryProfileV15::NfraOrder4_2023 => {}
    }
    let row = match quality {
        SaCvaQualityV16::InvestmentGrade => [0.005, 0.01, 0.05, 0.03, 0.03, 0.02, 0.015, 0.05],
        SaCvaQualityV16::HighYieldOrUnrated => [0.02, 0.04, 0.12, 0.07, 0.085, 0.055, 0.05, 0.12],
    };
    row[sector as usize]
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCvaIndexSpecV16 {
    pub risk_class: SaCvaRiskClassV16,
    pub risk_type: SaCvaRiskTypeV16,
    pub use_qualified_treatment: bool,
    pub delta_qualified: bool,
    pub constituent_sector_weights: Vec<(u8, f64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaCvaIndexMappingV16 {
    LookThrough,
    SingleSector { sector: u8 },
    QualifiedIndex,
}

pub fn resolve_sa_cva_index_mapping_v16(
    spec: &SaCvaIndexSpecV16,
) -> Result<SaCvaIndexMappingV16, SaCvaErrorV16> {
    let max_sector = match spec.risk_class {
        SaCvaRiskClassV16::CounterpartyCredit if spec.risk_type == SaCvaRiskTypeV16::Vega => {
            return Err(SaCvaErrorV16::InvalidFactor("counterparty Vega".into()));
        }
        SaCvaRiskClassV16::CounterpartyCredit | SaCvaRiskClassV16::ReferenceCredit => 8,
        SaCvaRiskClassV16::Equity => 4,
        _ => return Err(SaCvaErrorV16::InvalidFactor("index risk class".into())),
    };
    let mut sectors = [false; 8];
    for &(sector, weight) in &spec.constituent_sector_weights {
        if sector == 0 || sector > max_sector || !weight.is_finite() || weight < 0.0 {
            return Err(SaCvaErrorV16::InvalidParameter("index constituents".into()));
        }
        sectors[usize::from(sector - 1)] |= weight > 0.;
    }
    if !sectors.contains(&true) {
        return Err(SaCvaErrorV16::InvalidParameter("index total weight".into()));
    }
    if !spec.use_qualified_treatment
        || (spec.risk_type == SaCvaRiskTypeV16::Delta && !spec.delta_qualified)
    {
        return Ok(SaCvaIndexMappingV16::LookThrough);
    }
    // MAR50.50 is strict. Compare W_sector - 3 W_other in one reduction
    // so the total weight need never be representable as a single number.
    let mut terms = Vec::with_capacity(spec.constituent_sector_weights.len());
    for (i, present) in sectors.into_iter().enumerate() {
        if !present {
            continue;
        }
        let sector = (i + 1) as u8;
        terms.clear();
        terms.extend(spec.constituent_sector_weights.iter().map(|&(s, w)| {
            (
                ScaledJetCoeff::from_f64(if s == sector { 1. } else { -3. }),
                [w],
            )
        }));
        if f64::sum_products(&terms) > 0. {
            return Ok(SaCvaIndexMappingV16::SingleSector { sector });
        }
    }
    Ok(SaCvaIndexMappingV16::QualifiedIndex)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollateralKindV16 {
    Cash,
    SovereignCgb,
    PolicyBank,
    AaCorpBond,
    MainIndexEquity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollateralProfileV16 {
    BaselIII2023,
    NfraOrder4_2023,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CollateralTreatmentV16 {
    Cash,
    SovereignHighGradeOrZeroRw,
    SovereignAtoBbb,
    OtherIssuerAa,
    MainIndexEquity,
    Ineligible,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CollateralTermsV16 {
    pub kind: CollateralKindV16,
    pub treatment: CollateralTreatmentV16,
    pub collateral_currency: String,
    pub exposure_currency: String,
    pub residual_maturity_years: f64,
    pub remargin_interval_business_days: u32,
    pub minimum_holding_period_business_days: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CollateralHaircutsV16 {
    pub h_c: f64,
    pub h_fx: f64,
    pub eligible: bool,
    pub non_differentiable: bool,
}

pub fn supervisory_collateral_haircuts_v16(
    profile: CollateralProfileV16,
    terms: &CollateralTermsV16,
) -> Result<CollateralHaircutsV16, SaCvaErrorV16> {
    use CollateralTreatmentV16::*;
    if !canonical_currency(&terms.collateral_currency)
        || !canonical_currency(&terms.exposure_currency)
        || !terms.residual_maturity_years.is_finite()
        || terms.residual_maturity_years < 0.0
        || terms.remargin_interval_business_days == 0
        || terms.minimum_holding_period_business_days < 5
    {
        return Err(SaCvaErrorV16::InvalidParameter("collateral terms".into()));
    }
    let allowed = terms.treatment == Ineligible
        || match terms.kind {
            CollateralKindV16::Cash => terms.treatment == Cash,
            CollateralKindV16::MainIndexEquity => terms.treatment == MainIndexEquity,
            CollateralKindV16::AaCorpBond => terms.treatment == OtherIssuerAa,
            CollateralKindV16::SovereignCgb => matches!(
                terms.treatment,
                SovereignHighGradeOrZeroRw | SovereignAtoBbb
            ),
            CollateralKindV16::PolicyBank => matches!(
                terms.treatment,
                SovereignHighGradeOrZeroRw | SovereignAtoBbb | OtherIssuerAa
            ),
        };
    if !allowed {
        return Err(SaCvaErrorV16::InvalidParameter(
            "collateral kind/treatment".into(),
        ));
    }
    // Treatment is the caller's resolved eligibility/rating/RW fact, not inferred from the asset label.
    match profile {
        CollateralProfileV16::BaselIII2023 | CollateralProfileV16::NfraOrder4_2023 => {}
    }
    if terms.treatment == Ineligible {
        return Ok(CollateralHaircutsV16 {
            h_c: 0.0,
            h_fx: 0.0,
            eligible: false,
            non_differentiable: false,
        });
    }
    let row = match terms.treatment {
        Cash => [0.0; 5],
        MainIndexEquity => [0.20; 5],
        SovereignHighGradeOrZeroRw => [0.005, 0.02, 0.02, 0.04, 0.04],
        SovereignAtoBbb => [0.01, 0.03, 0.03, 0.06, 0.06],
        OtherIssuerAa => [0.01, 0.03, 0.04, 0.06, 0.12],
        Ineligible => unreachable!(),
    };
    let boundaries = [1.0, 3.0, 5.0, 10.0];
    let i = boundaries
        .iter()
        .take_while(|&&x| terms.residual_maturity_years > x)
        .count();
    let non_differentiable =
        i < 4 && terms.residual_maturity_years == boundaries[i] && row[i] != row[i + 1];
    let days = u64::from(terms.remargin_interval_business_days)
        + u64::from(terms.minimum_holding_period_business_days)
        - 1;
    let scale = (days as f64 / 10.0).sqrt();
    Ok(CollateralHaircutsV16 {
        h_c: row[i] * scale,
        h_fx: if terms.collateral_currency == terms.exposure_currency {
            0.0
        } else {
            0.08 * scale
        },
        eligible: true,
        non_differentiable,
    })
}

const RISK_CLASSES: [SaCvaRiskClassV16; 6] = [
    SaCvaRiskClassV16::InterestRate,
    SaCvaRiskClassV16::ForeignExchange,
    SaCvaRiskClassV16::CounterpartyCredit,
    SaCvaRiskClassV16::ReferenceCredit,
    SaCvaRiskClassV16::Equity,
    SaCvaRiskClassV16::Commodity,
];

fn canonical_currency(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_uppercase())
}

fn conflicting_factors(a: &SaCvaFactorV16, b: &SaCvaFactorV16) -> bool {
    if a.risk_class != b.risk_class || a.risk_type != b.risk_type {
        return false;
    }
    match a.risk_class {
        SaCvaRiskClassV16::InterestRate => {
            a.currency == b.currency && a.component == b.component && a.tenor == b.tenor
        }
        SaCvaRiskClassV16::ForeignExchange => a.currency == b.currency,
        SaCvaRiskClassV16::CounterpartyCredit => {
            a.name_id == b.name_id
                && a.index_series == b.index_series
                && (a.tenor == b.tenor
                    || a.sector != b.sector
                    || a.quality != b.quality
                    || a.legal_group_id != b.legal_group_id)
        }
        _ => a.bucket == b.bucket,
    }
}

fn factor_weight(f: &SaCvaFactorV16, reporting: &str) -> Result<f64, SaCvaErrorV16> {
    use SaCvaComponentV16::*;
    use SaCvaRiskClassV16::*;
    use SaCvaTenorV16 as Tenor;
    let bad = || SaCvaErrorV16::InvalidFactor(f.factor_id.clone());
    let vega = f.risk_type == SaCvaRiskTypeV16::Vega;
    let absolute = !vega
        && matches!(
            f.risk_class,
            InterestRate | CounterpartyCredit | ReferenceCredit
        );
    if f.unit
        != if absolute {
            SaCvaUnitV16::CashPerAbsoluteMove
        } else {
            SaCvaUnitV16::CashPerRelativeMove
        }
        || [&f.name_id, &f.legal_group_id, &f.index_series]
            .into_iter()
            .flatten()
            .any(|s| s.trim().is_empty())
    {
        return Err(bad());
    }
    if matches!(f.risk_class, InterestRate | ForeignExchange) {
        let currency = f.currency.as_deref().ok_or_else(bad)?;
        if !canonical_currency(currency)
            || f.bucket != 0
            || f.sector.is_some()
            || f.quality.is_some()
            || f.name_id.is_some()
            || f.legal_group_id.is_some()
            || f.index_series.is_some()
            || f.qualified_index
        {
            return Err(bad());
        }
        if f.risk_class == ForeignExchange {
            if currency == reporting
                || f.tenor != Tenor::None
                || f.component != if vega { Volatility } else { Spot }
            {
                return Err(bad());
            }
            return Ok(if vega { 1.0 } else { 0.11 });
        }
        if vega {
            if f.tenor != Tenor::Parallel
                || !matches!(f.component, Volatility | InflationVolatility)
            {
                return Err(bad());
            }
            return Ok(1.0);
        }
        let liquid = currency == reporting
            || ["USD", "EUR", "GBP", "AUD", "CAD", "SEK", "JPY"].contains(&currency);
        if f.component == Inflation && f.tenor == Tenor::Parallel {
            return Ok(if liquid { 0.0111 } else { 0.0158 });
        }
        if f.component != Yield {
            return Err(bad());
        }
        if !liquid {
            return if f.tenor == Tenor::Parallel {
                Ok(0.0158)
            } else {
                Err(bad())
            };
        }
        return match f.tenor {
            Tenor::Y1 => Ok(0.0111),
            Tenor::Y2 => Ok(0.0093),
            Tenor::Y5 | Tenor::Y10 | Tenor::Y30 => Ok(0.0074),
            _ => Err(bad()),
        };
    }
    if f.currency.is_some() {
        return Err(bad());
    }
    if f.risk_class == CounterpartyCredit {
        if vega
            || f.component != Spread
            || !matches!(
                f.tenor,
                Tenor::M6 | Tenor::Y1 | Tenor::Y3 | Tenor::Y5 | Tenor::Y10
            )
            || f.name_id.is_none()
            || f.quality.is_none()
        {
            return Err(bad());
        }
        let sector = if f.qualified_index {
            if f.bucket != 8
                || f.sector.is_some()
                || f.index_series.is_none()
                || f.legal_group_id.is_some()
            {
                return Err(bad());
            }
            8
        } else {
            let sector = f.sector.ok_or_else(bad)?;
            if !(1..=8).contains(&sector)
                || f.bucket != u16::from(if sector <= 2 { 1 } else { sector - 1 })
                || f.index_series.is_some()
            {
                return Err(bad());
            }
            usize::from(sector - 1)
        };
        return Ok(match f.quality {
            Some(SaCvaQualityV16::InvestmentGrade) => {
                [0.005, 0.01, 0.05, 0.03, 0.03, 0.02, 0.015, 0.05, 0.015][sector]
            }
            _ => [0.02, 0.04, 0.12, 0.07, 0.085, 0.055, 0.05, 0.12, 0.05][sector],
        });
    }
    if f.name_id.is_some() || f.legal_group_id.is_some() || f.index_series.is_some() {
        return Err(bad());
    }
    if f.risk_class == ReferenceCredit {
        if !(1..=17).contains(&f.bucket)
            || f.component != if vega { Volatility } else { Spread }
            || f.tenor != if vega { Tenor::None } else { Tenor::Parallel }
        {
            return Err(bad());
        }
        let (sector, quality, index) = match f.bucket {
            1..=7 => (
                Some(f.bucket as u8),
                Some(SaCvaQualityV16::InvestmentGrade),
                false,
            ),
            8..=14 => (
                Some((f.bucket - 7) as u8),
                Some(SaCvaQualityV16::HighYieldOrUnrated),
                false,
            ),
            15 => (Some(8), None, false),
            16 => (None, Some(SaCvaQualityV16::InvestmentGrade), true),
            _ => (None, Some(SaCvaQualityV16::HighYieldOrUnrated), true),
        };
        if f.sector != sector || f.quality != quality || f.qualified_index != index {
            return Err(bad());
        }
        return Ok(if vega {
            1.0
        } else {
            [
                0.005, 0.01, 0.05, 0.03, 0.03, 0.02, 0.015, 0.02, 0.04, 0.12, 0.07, 0.085, 0.055,
                0.05, 0.12, 0.015, 0.05,
            ][usize::from(f.bucket - 1)]
        });
    }
    if f.quality.is_some()
        || f.tenor != Tenor::None
        || f.component != if vega { Volatility } else { Spot }
    {
        return Err(bad());
    }
    if f.risk_class == Equity {
        if !(1..=13).contains(&f.bucket)
            || f.qualified_index != (f.bucket >= 12)
            || f.sector
                != if f.bucket <= 8 {
                    Some(((f.bucket - 1) % 4 + 1) as u8)
                } else {
                    None
                }
        {
            return Err(bad());
        }
        return Ok(if vega {
            if f.bucket <= 8 || f.bucket == 12 {
                0.78
            } else {
                1.0
            }
        } else {
            [
                0.55, 0.60, 0.45, 0.55, 0.30, 0.35, 0.40, 0.50, 0.70, 0.50, 0.70, 0.15, 0.25,
            ][usize::from(f.bucket - 1)]
        });
    }
    if !(1..=11).contains(&f.bucket) || f.sector.is_some() || f.qualified_index {
        return Err(bad());
    }
    Ok(if vega {
        1.0
    } else {
        [
            0.30, 0.35, 0.60, 0.80, 0.40, 0.45, 0.20, 0.35, 0.25, 0.35, 0.50,
        ][usize::from(f.bucket - 1)]
    })
}

fn factor_rho(a: &SaCvaFactorV16, b: &SaCvaFactorV16) -> f64 {
    use SaCvaRiskClassV16::*;
    match a.risk_class {
        InterestRate => {
            if a.component != b.component {
                return 0.4;
            }
            let tenors = [
                SaCvaTenorV16::Y1,
                SaCvaTenorV16::Y2,
                SaCvaTenorV16::Y5,
                SaCvaTenorV16::Y10,
                SaCvaTenorV16::Y30,
            ];
            let i = tenors.iter().position(|t| *t == a.tenor).unwrap_or(0);
            let j = tenors.iter().position(|t| *t == b.tenor).unwrap_or(0);
            [
                [1.0, 0.91, 0.72, 0.55, 0.31],
                [0.91, 1.0, 0.87, 0.72, 0.45],
                [0.72, 0.87, 1.0, 0.91, 0.68],
                [0.55, 0.72, 0.91, 1.0, 0.83],
                [0.31, 0.45, 0.68, 0.83, 1.0],
            ][i][j]
        }
        CounterpartyCredit => {
            let name = if a.qualified_index {
                if a.name_id == b.name_id {
                    if a.index_series == b.index_series {
                        1.0
                    } else {
                        0.9
                    }
                } else {
                    0.8
                }
            } else if a.name_id == b.name_id {
                1.0
            } else if a.legal_group_id.is_some() && a.legal_group_id == b.legal_group_id {
                0.9
            } else {
                0.5
            };
            (if a.tenor == b.tenor { 1.0 } else { 0.9 })
                * name
                * if a.quality == b.quality { 1.0 } else { 0.8 }
        }
        _ => 1.0,
    }
}

fn bucket_gamma(class: SaCvaRiskClassV16, a: u16, b: u16) -> f64 {
    use SaCvaRiskClassV16::*;
    match class {
        InterestRate => 0.5,
        ForeignExchange => 0.6,
        CounterpartyCredit => {
            let rows: [&[f64]; 7] = [
                &[0.10, 0.20, 0.25, 0.20, 0.15, 0.0, 0.45],
                &[0.05, 0.15, 0.20, 0.05, 0.0, 0.45],
                &[0.20, 0.25, 0.05, 0.0, 0.45],
                &[0.25, 0.05, 0.0, 0.45],
                &[0.05, 0.0, 0.45],
                &[0.0, 0.45],
                &[0.0],
            ];
            rows[usize::from(a.min(b) - 1)][usize::from(a.max(b) - a.min(b) - 1)]
        }
        ReferenceCredit => {
            if a == 15 || b == 15 {
                return 0.0;
            }
            if a >= 16 && b >= 16 {
                return 0.75;
            }
            if a >= 16 || b >= 16 {
                return 0.45;
            }
            let i = usize::from((a - 1) % 7);
            let j = usize::from((b - 1) % 7);
            let rows: [&[f64]; 6] = [
                &[0.75, 0.10, 0.20, 0.25, 0.20, 0.15],
                &[0.05, 0.15, 0.20, 0.15, 0.10],
                &[0.05, 0.15, 0.20, 0.05],
                &[0.20, 0.25, 0.05],
                &[0.25, 0.05],
                &[0.05],
            ];
            let rho = if i == j {
                1.0
            } else {
                rows[i.min(j)][i.max(j) - i.min(j) - 1]
            };
            rho * if (a <= 7) == (b <= 7) { 1.0 } else { 0.5 }
        }
        Equity => {
            if a == 11 || b == 11 {
                0.0
            } else if a >= 12 && b >= 12 {
                0.75
            } else if a >= 12 || b >= 12 {
                0.45
            } else {
                0.15
            }
        }
        Commodity => {
            if a == 11 || b == 11 {
                0.0
            } else {
                0.20
            }
        }
    }
}

fn finite<T: Real>(x: T, name: &str) -> Result<T, SaCvaErrorV16> {
    if x.all_lanes_finite() {
        Ok(x)
    } else {
        Err(SaCvaErrorV16::Numerical(name.into()))
    }
}

// A derivative can cancel independently of cash. Retain the original
// factor order and ordinary binary64 sum away from cash cancellation.
pub(crate) fn net_sensitivities<T: Real>(xs: impl Iterator<Item = T> + Clone) -> T {
    weighted_net(xs, 1.)
}

pub(super) fn weighted_net<T: Real>(xs: impl Iterator<Item = T> + Clone, weight: f64) -> T {
    let (mut sum, mut scale, mut active) = (0., 0_f64, 0usize);
    for x in xs.clone() {
        sum += x.val();
        scale = scale.max(x.val().abs());
        active += usize::from(x.has_nonzero_derivative_lanes());
    }
    let recover = !sum.is_finite() || (scale != 0. && sum.abs() <= f64::EPSILON.sqrt() * scale);
    if !recover && active < 2 {
        let net = xs.fold(T::zero(), |a, b| a + b);
        return if weight == 1. { net } else { net * weight };
    }
    let coefficient = ScaledJetCoeff::from_f64(weight);
    let terms: Vec<_> = xs
        .filter(|x| recover || x.has_nonzero_derivative_lanes())
        .map(|x| (coefficient, [if recover { x } else { x - x.val() }]))
        .collect();
    let result = T::sum_products(&terms);
    if recover {
        result
    } else {
        result + sum * weight
    }
}

// Sum each K² followed by its off-diagonal terms in original bucket order.
// The augmented quadratic retains the dependence between K and capped S.
pub(crate) fn capped_bucket_norm<T: Real>(
    k: &[T],
    s: &[T],
    between: &[Vec<f64>],
) -> Result<T, SaCvaErrorV16> {
    if k.len() == 1 {
        return Ok(k[0]);
    }
    quadratic_norm_v16(
        2 * k.len(),
        |i| if i % 2 == 0 { k[i / 2] } else { s[i / 2] },
        |i, j| {
            T::from_f64(if i % 2 == 0 && i == j {
                1.
            } else if i % 2 == 1 && j % 2 == 1 && i != j {
                between[i / 2][j / 2]
            } else {
                0.
            })
        },
    )
}

// Scale before squaring; the error bound is gamma_n * sum(abs(terms)) for
// the rounded quadratic reduction, not an epsilon smoothing of its norm.
fn validate_quadratic(q: f64, abs_sum: f64, operations: usize) -> Result<(), SaCvaErrorV16> {
    finite(q, "quadratic form")?;
    let ne = operations as f64 * f64::EPSILON;
    if ne >= 1.0 || q < -(ne / (1.0 - ne)) * abs_sum {
        return Err(SaCvaErrorV16::Numerical("negative quadratic form".into()));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum NormCoordinate {
    Value(usize),
    Tangent(usize),
    Correlation(usize, usize),
}

// A near hedge can lose even the sign of x'Mx in a binary64 reduction.
// Accumulate the original products before rounding and move the binary
// exponent down if the residual is much smaller than the largest position.
fn cancelled_quadratic_norm<T: Real>(
    x: &[T],
    matrix: &[T],
    mut exp: i32,
) -> Result<(T, f64), SaCvaErrorV16> {
    let original = exp;
    use NormCoordinate::{Correlation, Value};
    use ScaledJetCoeff as Wide;
    let n = x.len();
    let mut terms = Vec::new();
    for (k, c) in matrix.iter().enumerate() {
        if c.val() != 0. {
            let weight = Wide::from_f64(c.val()).scale_exp2(-2 * i64::from(exp));
            terms.push((weight, [x[k / n].val(), x[k % n].val()]));
        }
    }
    let square = loop {
        let q = ql_ad::sum_products(&terms);
        if q.is_normal() || exp <= -1074 {
            break q;
        }
        exp -= 512;
        for (c, _) in &mut terms {
            *c = c.scale_exp2(1024);
        }
    };
    // SbM uses the signed square to decide whether to cap and retry.
    let mut q = scalbn(square, 2 * (exp - original));
    if q == 0. && square != 0. {
        q = f64::from_bits(1).copysign(square);
    }
    if square <= 0. {
        return Ok((T::zero(), q));
    }
    let r = Wide::from_f64(square.sqrt()).scale_exp2(i64::from(exp));
    let capital = finite(r.to_f64(), "quadratic norm range")?;
    if capital == 0. {
        return Err(SaCvaErrorV16::Numerical("quadratic norm range".into()));
    }
    let entry = |i: usize, j: usize| {
        (Wide::from_f64(matrix[i * n + j].val()) + Wide::from_f64(matrix[j * n + i].val())) * 0.5
    };
    let mut inputs = Vec::new();
    let mut coords = Vec::new();
    let mut g = Vec::new();
    for (i, &v) in x.iter().enumerate() {
        if v.has_nonzero_derivative_lanes() {
            let row: Vec<_> = (0..n).map(|j| (entry(i, j), [x[j].val()])).collect();
            inputs.push(v);
            coords.push(Value(i));
            g.push(Wide::from_f64(ql_ad::sum_products(&row)) / r);
        }
    }
    for (k, &c) in matrix.iter().enumerate() {
        if c.has_nonzero_derivative_lanes() {
            let (i, j) = (k / n, k % n);
            inputs.push(c);
            coords.push(Correlation(i, j));
            g.push(Wide::from_f64(x[i].val()) * x[j].val() * 0.5 / r);
        }
    }
    if inputs.is_empty() {
        return Ok((T::from_f64(capital), q));
    }
    // For Q = x'Mx and g = grad sqrt(Q), H = (H_Q/2 - gg') / r.
    // Contract the two terms separately so large opposing derivatives
    // through the capped sums and bucket magnitudes cannot erase H_Q.
    let count = inputs.len();
    if T::needs_second_order() {
        inputs.extend_from_within(..);
    }
    let hessian = |a: usize, b: usize| {
        if a >= count || b >= count {
            return if a >= count && b >= count {
                -(g[a - count] * g[b - count]) / r
            } else {
                Wide::ZERO
            };
        }
        let half_h = match (coords[a], coords[b]) {
            (Value(i), Value(j)) => entry(i, j),
            (Value(k), Correlation(i, j)) | (Correlation(i, j), Value(k)) => {
                let a = if k == i { x[j].val() } else { 0. };
                let b = if k == j { x[i].val() } else { 0. };
                (Wide::from_f64(a) + Wide::from_f64(b)) * 0.5
            }
            _ => Wide::ZERO,
        };
        half_h / r
    };
    let grad = |i: usize| g.get(i).copied().unwrap_or(Wide::ZERO);
    finite(
        T::lift_jet2_fn(&inputs, capital, grad, hessian),
        "quadratic norm jet",
    )
    .map(|value| (value, q))
}

// Project changes onto directions transverse to the largest component.
// A parallel move has no norm curvature, even at very small cash scales.
pub(crate) fn norm_tangents<T: Real>(
    delta: &[T],
    u: &[f64],
    pivot: usize,
    mut push: impl FnMut(usize, T),
) {
    if T::needs_second_order() {
        for i in 0..u.len() {
            if i != pivot {
                let left = delta[i] * u[pivot];
                let right = if u[i] == 0. {
                    T::zero()
                } else {
                    delta[pivot] * u[i]
                };
                push(i, left - right);
            }
        }
    }
}

// The primal reduction never depends on derivative seeds or the Real backend.
// Hessians use pivot tangents: radial tangents vanish before any inverse
// scale is applied. The entire jet is contracted before binary64 extraction.
pub(crate) fn quadratic_norm_v16<T: Real>(
    n: usize,
    value: impl Fn(usize) -> T,
    corr: impl Fn(usize, usize) -> T,
) -> Result<T, SaCvaErrorV16> {
    let mut max_abs = 0.0_f64;
    let mut active = false;
    for i in 0..n {
        let x = value(i);
        if !x.all_lanes_finite() {
            return Err(SaCvaErrorV16::NonFinite("norm inputs".into()));
        }
        max_abs = max_abs.max(x.val().abs());
        active |= x.has_nonzero_derivative_lanes();
    }
    let exp = frexp(max_abs).1;
    let unit = |i| scalbn(value(i).val(), -exp);
    let mut q = 0.0;
    let mut abs_sum = 0.0;
    for i in 0..n {
        for j in 0..n {
            let c = corr(i, j);
            finite(c, "norm correlation")?;
            active |= c.has_nonzero_derivative_lanes();
            let term = c.val() * unit(i) * unit(j);
            q += term;
            abs_sum += term.abs();
        }
    }
    validate_quadratic(q, abs_sum, 8 * n * n)?;
    lift_quadratic_norm(n, value, corr, exp, q, abs_sum, active).map(|p| p.0)
}

// Lift an already reduced quadratic. SA-CVA rejects negative forms above,
// while MAR21 floors or retries them using the returned scaled square.
pub(crate) fn lift_quadratic_norm<T: Real>(
    n: usize,
    value: impl Fn(usize) -> T,
    corr: impl Fn(usize, usize) -> T,
    exp: i32,
    q: f64,
    abs_sum: f64,
    active: bool,
) -> Result<(T, f64), SaCvaErrorV16> {
    if abs_sum > 0. && q.abs() <= f64::EPSILON.sqrt() * abs_sum {
        let x: Vec<_> = (0..n).map(value).collect();
        let matrix: Vec<_> = (0..n)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| corr(i, j))
            .collect();
        return cancelled_quadratic_norm(&x, &matrix, exp);
    }
    if q <= 0.0 {
        return Ok((T::zero(), q));
    }
    let radius = q.sqrt();
    let capital = scalbn(radius, exp);
    if !capital.is_finite() || capital == 0.0 {
        return Err(SaCvaErrorV16::Numerical("quadratic norm range".into()));
    }
    // In particular, f64 takes this allocation-free O(n^2) path.
    if !active {
        return Ok((T::from_f64(capital), q));
    }
    let u: Vec<_> = (0..n).map(|i| scalbn(value(i).val(), -exp)).collect();
    let pivot = (1..n).fold(0, |p, i| if u[i].abs() > u[p].abs() { i } else { p });
    let u_p_sq = u[pivot] * u[pivot];
    let delta: Vec<_> = (0..n).map(|i| value(i) - value(i).val()).collect();
    let mut inputs = Vec::new();
    let mut coordinates = Vec::new();
    let mut push = |x: T, coordinate| {
        if x.has_nonzero_derivative_lanes() {
            inputs.push(x);
            coordinates.push(coordinate);
        }
    };
    for (i, &x) in delta.iter().enumerate() {
        push(x, NormCoordinate::Value(i));
    }
    norm_tangents(&delta, &u, pivot, |i, x| {
        push(x, NormCoordinate::Tangent(i))
    });
    let mut correlations = Vec::with_capacity(n * n);
    for i in 0..n {
        for j in 0..n {
            let c = corr(i, j);
            correlations.push(c.val());
            if c.has_nonzero_derivative_lanes() {
                push(c - c.val(), NormCoordinate::Correlation(i, j));
            }
        }
    }
    let matrix = |i: usize, j: usize| 0.5 * correlations[i * n + j] + 0.5 * correlations[j * n + i];
    let g: Vec<_> = (0..n)
        .map(|i| (0..n).map(|j| matrix(i, j) * u[j]).sum::<f64>() / radius)
        .collect();
    let gradient = |i| match coordinates.get(i) {
        Some(&NormCoordinate::Value(k)) => ScaledJetCoeff::from_f64(g[k]),
        Some(&NormCoordinate::Correlation(a, b)) => {
            ScaledJetCoeff::from_dd_exp2(u[a] * u[b] / (2.0 * radius), 0.0, i64::from(exp))
        }
        _ => ScaledJetCoeff::ZERO,
    };
    let hessian = |i, j| {
        use NormCoordinate::*;
        let r3 = radius * radius * radius;
        match (coordinates.get(i), coordinates.get(j)) {
            // (M - gg^T)u = 0 removes the radial component on both sides.
            (Some(&Tangent(i)), Some(&Tangent(j))) => ScaledJetCoeff::from_dd_exp2(
                (matrix(i, j) - g[i] * g[j]) / (radius * u_p_sq),
                0.0,
                -i64::from(exp),
            ),
            (Some(&Correlation(i, j)), Some(&Correlation(a, b))) => ScaledJetCoeff::from_dd_exp2(
                -u[i] * u[j] * u[a] * u[b] / (4.0 * r3),
                0.0,
                i64::from(exp),
            ),
            (Some(&Value(k)), Some(&Correlation(i, j)))
            | (Some(&Correlation(i, j)), Some(&Value(k))) => ScaledJetCoeff::from_f64(
                ((if k == i { u[j] } else { 0.0 }) + (if k == j { u[i] } else { 0.0 })
                    - g[k] * u[i] * u[j] / radius)
                    / (2.0 * radius),
            ),
            _ => ScaledJetCoeff::ZERO,
        }
    };
    let out = if inputs.is_empty() {
        T::from_f64(capital)
    } else {
        T::lift_jet2_fn(&inputs, capital, gradient, hessian)
    };
    finite(out, "quadratic norm jet").map(|v| (v, q))
}

#[inline]
fn evaluate_inner<T: Real>(
    p: &PreparedSaCvaV16,
    input: SaCvaInputV16<'_, T>,
    w: &mut SaCvaWorkspaceV16<T>,
) -> Result<SaCvaTotalsV16<T>, SaCvaErrorV16> {
    let n = p.spec.factors.len();
    if input.cva.len() != n || Some(input.hedges.len()) != p.spec.hedges.len().checked_mul(n) {
        return Err(SaCvaErrorV16::InvalidDimension);
    }
    if input
        .cva
        .iter()
        .chain(input.hedges)
        .any(|x| !x.all_lanes_finite())
    {
        return Err(SaCvaErrorV16::NonFinite("sensitivity lanes".into()));
    }
    w.weighted_hedges.resize(n, T::zero());
    w.net.resize(n, T::zero());
    for (h, hedge) in p.spec.hedges.iter().enumerate() {
        for (k, f) in p.spec.factors.iter().enumerate() {
            let x = input.hedges[h * n + k];
            if !hedge.allows_sensitivity(f.risk_class)
                && (x.val() != 0.0 || x.has_nonzero_derivative_lanes())
            {
                return Err(SaCvaErrorV16::InvalidHedge(hedge.trade_id.clone()));
            }
        }
    }
    for k in 0..n {
        let hedges = p
            .spec
            .hedges
            .iter()
            .enumerate()
            .filter(|(_, h)| h.recognition != SaCvaHedgeRecognitionV16::Ineligible)
            .map(|(i, _)| input.hedges[i * n + k]);
        let weight = p.risk_weights[k];
        w.weighted_hedges[k] = finite(weighted_net(hedges.clone(), weight), "weighted hedge")?;
        // The rounded hedge total suffices for disallowance. A smaller
        // residual against CVA can still matter to the signed bucket cap.
        let net = std::iter::once(input.cva[k]).chain(hedges.map(|x| -x));
        w.net[k] = finite(weighted_net(net, weight), "net sensitivity")?;
    }
    let mut nondiff = false;
    for b in &p.buckets {
        // Presence of a genuine weighted factor, even with no visible AD lane,
        // makes an origin/null norm active. Inspect this before any squaring.
        let active = !b.factor_indices.is_empty();
        let sum = net_sensitivities(b.factor_indices.iter().map(|&k| w.net[k]));
        let hedges = b.factor_indices.iter().map(|&k| w.weighted_hedges[k]);
        let hs = if hedges.len() > 1
            && hedges.clone().any(|h| {
                h.has_nonzero_derivative_lanes()
                    || (h.val() != 0. && h.val().abs() < f64::MIN_POSITIVE.sqrt())
            }) {
            let one = ScaledJetCoeff::from_f64(1.);
            let terms: Vec<_> = hedges.map(|x| (one, [x, x])).collect();
            T::sum_products(&terms)
        } else {
            hedges.fold(T::zero(), |s, x| s + x * x)
        };
        finite(sum, "bucket sum")?;
        finite(hs, "hedge square sum")?;
        let m = b.factor_indices.len();
        let capital = quadratic_norm_v16(
            2 * m,
            |i| {
                if i < m {
                    w.net[b.factor_indices[i]]
                } else {
                    w.weighted_hedges[b.factor_indices[i - m]]
                }
            },
            |i, j| {
                T::from_f64(if i < m && j < m {
                    b.rho[i * m + j]
                } else if i == j {
                    SA_CVA_HEDGE_DISALLOWANCE_R_V16
                } else {
                    0.0
                })
            },
        )?;
        let mut kink = capital.val() == 0.0 && active;
        let capped_sum = if sum.val() > capital.val() {
            capital
        } else if sum.val() < -capital.val() {
            -capital
        } else {
            // One-factor (or perfectly correlated) caps are structural identities.
            if sum.val().abs() == capital.val() && !b.rho.iter().all(|&x| x == 1.0) {
                kink = true;
            }
            sum
        };
        nondiff |= kink;
        w.bucket_numbers.push(SaCvaBucketNumbersV16 {
            net_sum: sum,
            hedge_square_sum: hs,
            capital,
            capped_sum,
            non_differentiable: kink,
        });
    }
    let mut delta_by_class = [T::zero(); 6];
    let mut vega_by_class = [T::zero(); 6];
    for c in &p.classes {
        let m = c.bucket_indices.len();
        let capital = quadratic_norm_v16(
            2 * m,
            |i| {
                let b = &w.bucket_numbers[c.bucket_indices[i % m]];
                if i < m { b.capital } else { b.capped_sum }
            },
            |i, j| {
                T::from_f64(if i < m && i == j {
                    1.0
                } else if i >= m && j >= m && i != j {
                    c.gamma[(i - m) * m + j - m]
                } else {
                    0.0
                })
            },
        )?;
        if capital.val() == 0.0 && !c.bucket_indices.is_empty() {
            nondiff = true;
        }
        let value = finite(capital * p.spec.m_cva, "class capital")?;
        let target = if c.risk_type == SaCvaRiskTypeV16::Delta {
            &mut delta_by_class
        } else {
            &mut vega_by_class
        };
        target[c.risk_class as usize] = value;
    }
    let delta = net_sensitivities(delta_by_class.iter().copied());
    let vega = net_sensitivities(vega_by_class.iter().copied());
    let total = finite(delta + vega, "SA-CVA total")?;
    let rwa = finite(total * 12.5, "SA-CVA RWA")?;
    Ok(SaCvaTotalsV16 {
        delta_by_class,
        vega_by_class,
        delta,
        vega,
        total,
        rwa,
        non_differentiable: nondiff,
    })
}

/// Analytic discounted annuity, including zero and negative rates.
#[inline]
pub fn try_discounted_annuity_v16<T: Real>(rate: T, maturity: T) -> Result<T, SaCvaErrorV16> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !rate.all_lanes_finite() || !maturity.all_lanes_finite() {
            return Err(SaCvaErrorV16::NonFinite("annuity inputs".into()));
        }
        if maturity.val() < 0.0 {
            return Err(SaCvaErrorV16::InvalidParameter("annuity maturity".into()));
        }
        finite(scaled_annuity(rate, T::zero(), maturity), "annuity")
    })
}

// A = ∫exp(−rs)ds. Keep terminal discount and derivatives scaled until
// contraction with the requested seeds, even if exp(−rT) alone overflows.
pub(crate) fn scaled_annuity<T: Real>(rate: T, decay: T, maturity: T) -> T {
    let [discount, spread, t] = [rate, decay, maturity].map(|x| ScaledJetCoeff::from_f64(x.val()));
    let r = discount + spread;
    let x = r * t;
    let end = ql_math::scaled_math::scaled_exp(-x);
    let (a, dr, drr) = if x.to_f64().abs() <= 0.5 {
        let moments = ql_math::ou_moments::exponential_moment_values(x.to_f64());
        (t * moments[0], -t * t * moments[1], t * t * t * moments[2])
    } else {
        let a = (ScaledJetCoeff::from_f64(1.) - end) / r;
        let dr = (t * end - a) / r;
        (a, dr, (-t * t * end - dr * 2.) / r)
    };
    let mixed = -t * end;
    T::lift_jet2(
        &[rate, decay, maturity],
        a.to_f64(),
        &ql_ad::Jet2Term {
            grad: [dr, dr, end],
            hess: [
                [drr, drr, mixed],
                [drr, drr, mixed],
                [mixed, mixed, -r * end],
            ],
        },
    )
}

// Degree 18 at |x|<=1/2: the value/first/second remainders are below 2e-20.
#[inline]
pub(crate) fn phi1_decay_v16<T: Real>(x: T) -> T {
    if x.val().abs() <= 0.5 {
        let mut term = T::one();
        let mut sum = term;
        for k in 1..=18 {
            term = term * (-x) / (k + 1) as f64;
            sum += term;
        }
        sum
    } else {
        -(-x).exp_m1() / x
    }
}

pub(crate) fn norm_v16<T: Real>(
    values: &[T],
    corr: impl Fn(usize, usize) -> T,
) -> Result<(T, bool), SaCvaErrorV16> {
    let norm = quadratic_norm_v16(values.len(), |i| values[i], corr)?;
    Ok((norm, norm.val() == 0.0 && !values.is_empty()))
}

pub type SaCvaRiskClass = SaCvaRiskClassV16;
pub type SaCvaRiskType = SaCvaRiskTypeV16;
pub type SaCvaQuality = SaCvaQualityV16;
pub type SaCvaUnit = SaCvaUnitV16;
pub type SaCvaComponent = SaCvaComponentV16;
pub type SaCvaTenor = SaCvaTenorV16;
pub type SaCvaFactor = SaCvaFactorV16;
pub type SaCvaHedgeKind = SaCvaHedgeKindV16;
pub type SaCvaHedgeRecognition = SaCvaHedgeRecognitionV16;
pub type SaCvaHedge = SaCvaHedgeV16;
pub type SaCvaSpec = SaCvaSpecV16;
pub type SaCvaInput<'a, T> = SaCvaInputV16<'a, T>;
pub type SaCvaError = SaCvaErrorV16;
pub type SaCvaTotals<T = f64> = SaCvaTotalsV16<T>;
pub type SaCvaReport<T = f64> = SaCvaTotalsV16<T>;
pub type SaCvaBucketNumbers<T = f64> = SaCvaBucketNumbersV16<T>;
pub type SaCvaBucketKey = SaCvaBucketKeyV16;
pub type SaCvaBucketLayout = SaCvaBucketLayoutV16;
pub type SaCvaClassLayout = SaCvaClassLayoutV16;
pub type PreparedSaCva = PreparedSaCvaV16;
pub type SaCvaWorkspace<T = f64> = SaCvaWorkspaceV16<T>;
pub type BaCvaSector = BaCvaSectorV16;
pub type SaCvaIndexSpec = SaCvaIndexSpecV16;
pub type SaCvaIndexMapping = SaCvaIndexMappingV16;
pub type CollateralKind = CollateralKindV16;
pub type CollateralProfile = CollateralProfileV16;
pub type CollateralTreatment = CollateralTreatmentV16;
pub type CollateralTerms = CollateralTermsV16;
pub type CollateralHaircuts = CollateralHaircutsV16;

pub use self::ba_cva_risk_weight_v16 as ba_cva_risk_weight;
pub use self::prepare_sa_cva_v16 as prepare_sa_cva;
pub use self::resolve_sa_cva_index_mapping_v16 as resolve_sa_cva_index_mapping;
pub use self::supervisory_collateral_haircuts_v16 as supervisory_collateral_haircuts;
pub use self::try_discounted_annuity_v16 as try_discounted_annuity;
pub use self::try_evaluate_sa_cva_v16 as try_evaluate_sa_cva;
