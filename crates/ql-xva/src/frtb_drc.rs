//! Basel III `MAR22` and NFRA Order No. 4 Annex 14 Standardized Default Risk Charge
//! (`FRTB-DRC`, non-securitizations), including convertible-bond option-stripped
//! Jump-to-Default (`MAR22.11`), seniority-ordered intra-obligor netting (`MAR22.21`),
//! and unified `FRTB-SA` (`SbM + RRAO + DRC + QCCP`) capital aggregation.

use crate::frtb_sbm_qccp::{
    FrtbSbmQccpErrorV17, FrtbSbmReportV17, FrtbSbmSpecV17, QccpReportV17, QccpSpecV17,
    try_compute_frtb_sbm_v17, try_compute_qccp_v17,
};
use ql_ad::{Real, ScaledJetCoeff};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Regulatory rulebook profile for non-securitization `FRTB-DRC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FrtbDrcRegulatoryProfile {
    /// Baseline BCBS `MAR22.9–MAR22.25` schedule without national-discretion zero-RW exemption.
    BaselMar22,
    /// China NFRA Order No. 4 (2023) Annex 14 schedule permitting `0%` RW on eligible
    /// domestic-currency central-government sovereign exposures (`MAR22.26`).
    NfraOrder4Annex14,
}

/// Non-securitization `FRTB-DRC` buckets (`MAR22.19`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FrtbDrcBucket {
    Sovereigns,
    LocalGovernmentsMunicipalities,
    Corporates,
}

/// Credit quality categories and statutory default risk weights (`MAR22.24`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FrtbDrcCreditQuality {
    Aaa,
    Aa,
    A,
    Bbb,
    Bb,
    B,
    CccOrBelow,
    Unrated,
    Defaulted,
}

impl FrtbDrcCreditQuality {
    /// Statutory `MAR22.24` default risk weight before any sovereign national-discretion override.
    #[inline]
    pub const fn base_risk_weight(self) -> f64 {
        match self {
            Self::Aaa => 0.005,
            Self::Aa => 0.02,
            Self::A => 0.03,
            Self::Bbb => 0.06,
            Self::Bb => 0.15,
            Self::B => 0.30,
            Self::CccOrBelow => 0.50,
            Self::Unrated => 0.15,
            Self::Defaulted => 1.00,
        }
    }
}

/// Instrument seniority hierarchy and supervisory LGDs (`MAR22.12`, `MAR22.21`).
///
/// Seniority rank satisfies `CoveredBond(3) > SeniorDebt(2) > NonSeniorDebt(1) > Equity(0)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrtbDrcSeniority {
    CoveredBond,
    SeniorDebt,
    NonSeniorDebt,
    Equity,
}

impl FrtbDrcSeniority {
    /// Supervisory Loss Given Default (`MAR22.12`).
    #[inline]
    pub const fn lgd(self) -> f64 {
        match self {
            Self::CoveredBond => 0.25,
            Self::SeniorDebt => 0.75,
            Self::NonSeniorDebt => 1.00,
            Self::Equity => 1.00,
        }
    }

    /// Numerical seniority rank (`0` = most junior `Equity`, `3` = most senior `CoveredBond`).
    #[inline]
    pub const fn rank(self) -> u8 {
        match self {
            Self::CoveredBond => 3,
            Self::SeniorDebt => 2,
            Self::NonSeniorDebt => 1,
            Self::Equity => 0,
        }
    }

    /// Inverse seniority rank lookup (`0` = `Equity` through `3` = `CoveredBond`).
    #[inline]
    pub const fn from_rank(rank: u8) -> Option<Self> {
        match rank {
            0 => Some(Self::Equity),
            1 => Some(Self::NonSeniorDebt),
            2 => Some(Self::SeniorDebt),
            3 => Some(Self::CoveredBond),
            _ => None,
        }
    }
}

impl PartialOrd for FrtbDrcSeniority {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FrtbDrcSeniority {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.rank().cmp(&other.rank())
    }
}

/// Non-securitization instrument exposure payload for `MAR22` Jump-to-Default (`JTD`).
#[derive(Clone, Debug, PartialEq)]
pub enum FrtbDrcInstrumentKind<T: Real = f64> {
    /// Vanilla bond, loan, or single-name credit derivative exposure (`MAR22.9–MAR22.10`).
    ///
    /// `mtm_pnl` denotes underlying mark-to-market P&L relative to `face_notional`
    /// (`market_value - face_notional`), so `raw_jtd = LGD * face_notional + mtm_pnl`,
    /// yielding `max(0, raw_jtd)` for long credit exposure and `min(0, -raw_jtd)` for short.
    CreditOrDebt {
        is_long: bool,
        seniority: FrtbDrcSeniority,
        face_notional: T,
        mtm_pnl: T,
    },
    /// Cash equity or equity total-return exposure (`MAR22.12`, `MAR22.17`).
    CashEquity {
        is_long: bool,
        market_value: T,
        quarter_year_horizon: bool,
    },
    /// Convertible bond decomposed per `MAR22.11` / `MAR22.15` by stripping the embedded
    /// equity conversion option value from bond mark-to-market P&L before computing debt JTD.
    ConvertibleBond {
        is_long: bool,
        debt_seniority: FrtbDrcSeniority,
        face_notional: T,
        dirty_market_value: T,
        embedded_conversion_option_value: T,
    },
}

/// Individual non-securitization `FRTB-DRC` position.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcPosition<T: Real = f64> {
    pub position_id: String,
    pub obligor_id: String,
    pub bucket: FrtbDrcBucket,
    pub credit_quality: FrtbDrcCreditQuality,
    pub sovereign_zero_rw_exempt: bool,
    pub maturity_years: f64,
    pub instrument: FrtbDrcInstrumentKind<T>,
}

/// Portfolio specification for non-securitization `FRTB-DRC`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcSpec<T: Real = f64> {
    pub profile: FrtbDrcRegulatoryProfile,
    pub positions: Vec<FrtbDrcPosition<T>>,
}

/// Exact non-smoothness boundaries tracked during `FRTB-DRC` evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrtbDrcKinkKind {
    JtdZeroFloorBoundary,
    MaturityClampBoundary,
    ObligorNettingZeroTie,
    BucketZeroFloorTie,
}

/// Diagnostic record for an active `FRTB-DRC` kink boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrtbDrcKink {
    pub bucket: Option<FrtbDrcBucket>,
    pub obligor_id: Option<String>,
    pub position_id: Option<String>,
    pub kind: FrtbDrcKinkKind,
}

/// Position-level Jump-to-Default decomposition report.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcPositionReport<T: Real = f64> {
    pub position_id: String,
    pub obligor_id: String,
    pub bucket: FrtbDrcBucket,
    pub seniority: FrtbDrcSeniority,
    pub is_long: bool,
    pub lgd: f64,
    pub maturity_weight: f64,
    pub raw_jtd: T,
    pub gross_jtd: T,
    pub maturity_scaled_jtd: T,
}

/// Obligor-level seniority-netted JTD summary within a DRC bucket.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcObligorReport<T: Real = f64> {
    pub bucket: FrtbDrcBucket,
    pub obligor_id: String,
    pub credit_quality: FrtbDrcCreditQuality,
    pub sovereign_zero_rw_exempt: bool,
    pub default_risk_weight: f64,
    pub gross_long_jtd: T,
    pub gross_abs_short_jtd: T,
    pub net_long_jtd: T,
    pub net_abs_short_jtd: T,
}

/// Bucket-level Hedge Benefit Ratio (`WtS`) and Default Risk Charge summary (`MAR22.22–MAR22.25`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcBucketReport<T: Real = f64> {
    pub bucket: FrtbDrcBucket,
    pub sum_long_jtd: T,
    pub sum_abs_short_jtd: T,
    pub hedge_benefit_ratio_wts: T,
    pub weighted_long_jtd: T,
    pub weighted_short_jtd: T,
    pub raw_drc: T,
    pub drc_charge: T,
}

/// Complete non-securitization `FRTB-DRC` output report.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbDrcReport<T: Real = f64> {
    pub profile: FrtbDrcRegulatoryProfile,
    pub positions: Vec<FrtbDrcPositionReport<T>>,
    pub obligors: Vec<FrtbDrcObligorReport<T>>,
    pub buckets: Vec<FrtbDrcBucketReport<T>>,
    pub total_drc: T,
    pub total_rwa: T,
    pub non_differentiable: bool,
    pub kinks: Vec<FrtbDrcKink>,
}

/// Fail-closed validation and numerical error type for `FRTB-DRC`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrtbDrcError {
    DuplicateOrEmptyIdentifier(String),
    NonFiniteInput(String),
    InvalidPosition(String),
    InvalidSovereignExemption(String),
    InconsistentObligorRating(String),
    Numerical(String),
}

impl fmt::Display for FrtbDrcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (kind, msg) = match self {
            Self::DuplicateOrEmptyIdentifier(s) => ("DuplicateOrEmptyIdentifier", s),
            Self::NonFiniteInput(s) => ("NonFiniteInput", s),
            Self::InvalidPosition(s) => ("InvalidPosition", s),
            Self::InvalidSovereignExemption(s) => ("InvalidSovereignExemption", s),
            Self::InconsistentObligorRating(s) => ("InconsistentObligorRating", s),
            Self::Numerical(s) => ("Numerical", s),
        };
        write!(f, "{kind}: {msg}")
    }
}

impl std::error::Error for FrtbDrcError {}

/// Unified `FRTB-SA` (`SbM + RRAO + DRC`) and optional `QCCP` capital report.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSaCompleteReport<T: Real = f64> {
    pub sbm_report: FrtbSbmReportV17<T>,
    pub drc_report: FrtbDrcReport<T>,
    pub qccp_report: Option<QccpReportV17<T>>,
    pub market_risk_capital: T,
    pub total_capital: T,
    pub non_differentiable: bool,
}

/// Error returned by [`try_compute_frtb_sa_complete`].
#[derive(Clone, Debug, PartialEq)]
pub enum FrtbSaCompleteError {
    SbmOrQccp(FrtbSbmQccpErrorV17),
    Drc(FrtbDrcError),
    Numerical(String),
}

impl fmt::Display for FrtbSaCompleteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SbmOrQccp(err) => write!(f, "FRTB-SbM/QCCP error: {err}"),
            Self::Drc(err) => write!(f, "FRTB-DRC error: {err}"),
            Self::Numerical(msg) => write!(f, "FRTB-SA complete numerical error: {msg}"),
        }
    }
}

impl std::error::Error for FrtbSaCompleteError {}

impl From<FrtbSbmQccpErrorV17> for FrtbSaCompleteError {
    fn from(err: FrtbSbmQccpErrorV17) -> Self {
        Self::SbmOrQccp(err)
    }
}

impl From<FrtbDrcError> for FrtbSaCompleteError {
    fn from(err: FrtbDrcError) -> Self {
        Self::Drc(err)
    }
}

#[inline]
fn exact_quotient<T: Real>(num: T, den: T) -> T {
    let a = num.val();
    let b = den.val();
    let val = a / b;
    let inv_b = 1.0 / b;
    let inv_b2 = inv_b * inv_b;
    let inv_b3 = inv_b2 * inv_b;
    let g_den = -a * inv_b2;
    let h_den = 2.0 * a * inv_b3;
    if val.is_finite()
        && inv_b.is_finite()
        && inv_b3.is_finite()
        && inv_b3 != 0.0
        && g_den.is_finite()
        && h_den.is_finite()
    {
        T::lift_jet2_fn(
            &[num, den],
            val,
            |idx| ScaledJetCoeff::from_f64(if idx == 0 { inv_b } else { g_den }),
            |i, j| {
                ScaledJetCoeff::from_f64(match (i, j) {
                    (0, 0) => 0.0,
                    (0, 1) | (1, 0) => -inv_b2,
                    _ => h_den,
                })
            },
        )
    } else {
        num / den
    }
}

/// Resolves the effective non-securitization `FRTB-DRC` default risk weight from
/// statutory `MAR22.24` base risk weights and `MAR22.26` / NFRA Order No. 4 Annex 14
/// `0%` sovereign risk-weight exemption validation.
#[inline]
pub fn effective_drc_risk_weight(
    profile: FrtbDrcRegulatoryProfile,
    bucket: FrtbDrcBucket,
    quality: FrtbDrcCreditQuality,
    sovereign_zero_rw_exempt: bool,
) -> Result<f64, FrtbDrcError> {
    if sovereign_zero_rw_exempt {
        if bucket != FrtbDrcBucket::Sovereigns {
            return Err(FrtbDrcError::InvalidSovereignExemption(
                "sovereign_zero_rw_exempt is rejected on non-Sovereigns buckets".into(),
            ));
        }
        if profile != FrtbDrcRegulatoryProfile::NfraOrder4Annex14 {
            return Err(FrtbDrcError::InvalidSovereignExemption(
                "sovereign_zero_rw_exempt requires NfraOrder4Annex14 profile".into(),
            ));
        }
        if quality == FrtbDrcCreditQuality::Defaulted {
            return Err(FrtbDrcError::InvalidSovereignExemption(
                "defaulted sovereign exposure cannot claim 0% RW exemption".into(),
            ));
        }
        Ok(0.0)
    } else {
        Ok(quality.base_risk_weight())
    }
}

struct ObligorAccumulator<T: Real> {
    credit_quality: FrtbDrcCreditQuality,
    sovereign_zero_rw_exempt: bool,
    default_risk_weight: f64,
    gross_long: T,
    gross_abs_short: T,
    long_by_rank: [T; 4],
    short_by_rank: [T; 4],
}

#[inline(never)]
fn raw_jtd_boxed<T: Real>(
    pos: &FrtbDrcPosition<T>,
    kinks: &mut Vec<FrtbDrcKink>,
    nondiff: &mut bool,
) -> Result<(bool, FrtbDrcSeniority, f64, Box<T>), FrtbDrcError> {
    match &pos.instrument {
        FrtbDrcInstrumentKind::CreditOrDebt {
            is_long,
            seniority,
            face_notional,
            mtm_pnl,
        } => {
            if !face_notional.all_lanes_finite() || !mtm_pnl.all_lanes_finite() {
                return Err(FrtbDrcError::NonFiniteInput(format!(
                    "position '{}' CreditOrDebt inputs",
                    pos.position_id
                )));
            }
            if *seniority == FrtbDrcSeniority::Equity {
                return Err(FrtbDrcError::InvalidPosition(format!(
                    "position '{}' CreditOrDebt cannot have Equity seniority",
                    pos.position_id
                )));
            }
            if face_notional.val() < 0.0 {
                return Err(FrtbDrcError::InvalidPosition(format!(
                    "position '{}' face_notional must be non-negative",
                    pos.position_id
                )));
            }
            if pos.maturity_years <= 0.0 {
                return Err(FrtbDrcError::InvalidPosition(format!(
                    "position '{}' maturity_years must be positive",
                    pos.position_id
                )));
            }
            if pos.maturity_years == 0.25 || pos.maturity_years == 1.0 {
                *nondiff = true;
                kinks.push(FrtbDrcKink {
                    bucket: Some(pos.bucket),
                    obligor_id: Some(pos.obligor_id.clone()),
                    position_id: Some(pos.position_id.clone()),
                    kind: FrtbDrcKinkKind::MaturityClampBoundary,
                });
            }
            let w_mat = pos.maturity_years.clamp(0.25, 1.0);
            let mut raw = Box::new(*face_notional * seniority.lgd());
            *raw += *mtm_pnl;
            Ok((*is_long, *seniority, w_mat, raw))
        }
        FrtbDrcInstrumentKind::CashEquity {
            is_long,
            market_value,
            quarter_year_horizon,
        } => {
            if !market_value.all_lanes_finite() {
                return Err(FrtbDrcError::NonFiniteInput(format!(
                    "position '{}' CashEquity market_value",
                    pos.position_id
                )));
            }
            if market_value.val() < 0.0 {
                return Err(FrtbDrcError::InvalidPosition(format!(
                    "position '{}' CashEquity market_value must be non-negative",
                    pos.position_id
                )));
            }
            if pos.maturity_years < 0.0 {
                return Err(FrtbDrcError::InvalidPosition(format!(
                    "position '{}' maturity_years cannot be negative",
                    pos.position_id
                )));
            }
            let w_mat = if *quarter_year_horizon { 0.25 } else { 1.0 };
            Ok((
                *is_long,
                FrtbDrcSeniority::Equity,
                w_mat,
                Box::new(*market_value),
            ))
        }
        FrtbDrcInstrumentKind::ConvertibleBond {
            is_long,
            debt_seniority,
            face_notional,
            dirty_market_value,
            embedded_conversion_option_value,
        } => {
            if !face_notional.all_lanes_finite()
                || !dirty_market_value.all_lanes_finite()
                || !embedded_conversion_option_value.all_lanes_finite()
            {
                return Err(FrtbDrcError::NonFiniteInput(format!(
                    "position '{}' ConvertibleBond inputs",
                    pos.position_id
                )));
            }
            if *debt_seniority == FrtbDrcSeniority::Equity {
                return Err(FrtbDrcError::InvalidPosition(format!(
                    "position '{}' ConvertibleBond debt_seniority cannot be Equity",
                    pos.position_id
                )));
            }
            if face_notional.val() < 0.0
                || dirty_market_value.val() < 0.0
                || embedded_conversion_option_value.val() < 0.0
            {
                return Err(FrtbDrcError::InvalidPosition(format!(
                    "position '{}' ConvertibleBond notional/market/option values must be non-negative",
                    pos.position_id
                )));
            }
            if pos.maturity_years <= 0.0 {
                return Err(FrtbDrcError::InvalidPosition(format!(
                    "position '{}' maturity_years must be positive",
                    pos.position_id
                )));
            }
            if pos.maturity_years == 0.25 || pos.maturity_years == 1.0 {
                *nondiff = true;
                kinks.push(FrtbDrcKink {
                    bucket: Some(pos.bucket),
                    obligor_id: Some(pos.obligor_id.clone()),
                    position_id: Some(pos.position_id.clone()),
                    kind: FrtbDrcKinkKind::MaturityClampBoundary,
                });
            }
            let w_mat = pos.maturity_years.clamp(0.25, 1.0);
            // MAR22.11: strip embedded equity conversion option value from dirty CB price
            // so equity option MTM cannot distort debt Jump-to-Default.
            let mut floor_pnl = Box::new(*dirty_market_value - *embedded_conversion_option_value);
            *floor_pnl -= *face_notional;
            let mut raw = Box::new(*face_notional * debt_seniority.lgd());
            *raw += *floor_pnl;
            Ok((*is_long, *debt_seniority, w_mat, raw))
        }
    }
}

#[inline(never)]
fn accumulate_drc_position<T: Real>(
    profile: FrtbDrcRegulatoryProfile,
    pos: &FrtbDrcPosition<T>,
    obligors_by_bucket: &mut BTreeMap<FrtbDrcBucket, BTreeMap<String, Box<ObligorAccumulator<T>>>>,
    position_reports: &mut Vec<FrtbDrcPositionReport<T>>,
    kinks: &mut Vec<FrtbDrcKink>,
    nondiff: &mut bool,
) -> Result<(), FrtbDrcError> {
    let rw = effective_drc_risk_weight(
        profile,
        pos.bucket,
        pos.credit_quality,
        pos.sovereign_zero_rw_exempt,
    )?;
    let (is_long, seniority, w_mat, raw_jtd) = raw_jtd_boxed(pos, kinks, nondiff)?;
    if !raw_jtd.all_lanes_finite() {
        return Err(FrtbDrcError::Numerical(format!(
            "non-finite raw JTD for position '{}'",
            pos.position_id
        )));
    }

    let clamped_mag = if raw_jtd.val() > 0.0 {
        Box::new(*raw_jtd)
    } else {
        if raw_jtd.val() == 0.0 {
            *nondiff = true;
            kinks.push(FrtbDrcKink {
                bucket: Some(pos.bucket),
                obligor_id: Some(pos.obligor_id.clone()),
                position_id: Some(pos.position_id.clone()),
                kind: FrtbDrcKinkKind::JtdZeroFloorBoundary,
            });
        }
        Box::new(T::zero())
    };

    let scaled_mag = Box::new(*clamped_mag * w_mat);
    let (gross_jtd, maturity_scaled_jtd, scaled_long, scaled_abs_short) = if is_long {
        (
            Box::new(*clamped_mag),
            Box::new(*scaled_mag),
            scaled_mag,
            Box::new(T::zero()),
        )
    } else {
        let neg_gross = if clamped_mag.val() > 0.0 {
            Box::new(-*clamped_mag)
        } else {
            Box::new(T::zero())
        };
        let neg_scaled = if scaled_mag.val() > 0.0 {
            Box::new(-*scaled_mag)
        } else {
            Box::new(T::zero())
        };
        (neg_gross, neg_scaled, Box::new(T::zero()), scaled_mag)
    };

    if !gross_jtd.all_lanes_finite() || !maturity_scaled_jtd.all_lanes_finite() {
        return Err(FrtbDrcError::Numerical(format!(
            "non-finite scaled JTD for position '{}'",
            pos.position_id
        )));
    }

    position_reports.push(FrtbDrcPositionReport {
        position_id: pos.position_id.clone(),
        obligor_id: pos.obligor_id.clone(),
        bucket: pos.bucket,
        seniority,
        is_long,
        lgd: seniority.lgd(),
        maturity_weight: w_mat,
        raw_jtd: *raw_jtd,
        gross_jtd: *gross_jtd,
        maturity_scaled_jtd: *maturity_scaled_jtd,
    });

    let bucket_map = obligors_by_bucket.entry(pos.bucket).or_default();
    let acc = bucket_map.entry(pos.obligor_id.clone()).or_insert_with(|| {
        Box::new(ObligorAccumulator {
            credit_quality: pos.credit_quality,
            sovereign_zero_rw_exempt: pos.sovereign_zero_rw_exempt,
            default_risk_weight: rw,
            gross_long: T::zero(),
            gross_abs_short: T::zero(),
            long_by_rank: std::array::from_fn(|_| T::zero()),
            short_by_rank: std::array::from_fn(|_| T::zero()),
        })
    });

    if acc.credit_quality != pos.credit_quality
        || acc.sovereign_zero_rw_exempt != pos.sovereign_zero_rw_exempt
    {
        return Err(FrtbDrcError::InconsistentObligorRating(format!(
            "obligor '{}' in {:?} has conflicting credit_quality or sovereign_zero_rw_exempt",
            pos.obligor_id, pos.bucket
        )));
    }

    let r = usize::from(seniority.rank());
    acc.gross_long += *scaled_long;
    acc.gross_abs_short += *scaled_abs_short;
    acc.long_by_rank[r] += *scaled_long;
    acc.short_by_rank[r] += *scaled_abs_short;
    Ok(())
}

#[inline(never)]
fn finalize_drc_bucket<T: Real>(
    bucket: FrtbDrcBucket,
    obligor_map: BTreeMap<String, Box<ObligorAccumulator<T>>>,
    obligor_reports: &mut Vec<FrtbDrcObligorReport<T>>,
    bucket_reports: &mut Vec<FrtbDrcBucketReport<T>>,
    total_drc: &mut T,
    kinks: &mut Vec<FrtbDrcKink>,
    nondiff: &mut bool,
) -> Result<(), FrtbDrcError> {
    let mut sum_long = Box::new(T::zero());
    let mut sum_abs_short = Box::new(T::zero());
    let mut weighted_long = Box::new(T::zero());
    let mut weighted_short = Box::new(T::zero());

    for (obligor_id, mut acc) in obligor_map {
        // MAR22.20–MAR22.21 seniority-ordered netting:
        // A short at rank `s` may offset a long at rank `l` iff `s <= l`.
        // Sweeping longs from CoveredBond(3) down to Equity(0) and matching same-seniority
        // (`s = l`) down to Equity(`s = 0`) achieves the unique Ferrers-graph maximum
        // regulatory offset without consuming junior shorts needed by junior longs.
        for l in (0..4).rev() {
            for s in (0..=l).rev() {
                let lv = acc.long_by_rank[l].val();
                let sv = acc.short_by_rank[s].val();
                if lv > 0.0 && sv > 0.0 {
                    if lv > sv {
                        let s_val = acc.short_by_rank[s];
                        acc.long_by_rank[l] -= s_val;
                        acc.short_by_rank[s] = T::zero();
                    } else if sv > lv {
                        let l_val = acc.long_by_rank[l];
                        acc.short_by_rank[s] -= l_val;
                        acc.long_by_rank[l] = T::zero();
                    } else {
                        acc.long_by_rank[l] = T::zero();
                        acc.short_by_rank[s] = T::zero();
                        *nondiff = true;
                        kinks.push(FrtbDrcKink {
                            bucket: Some(bucket),
                            obligor_id: Some(obligor_id.clone()),
                            position_id: None,
                            kind: FrtbDrcKinkKind::ObligorNettingZeroTie,
                        });
                    }
                }
            }
        }

        let mut net_long = Box::new(T::zero());
        let mut net_abs_short = Box::new(T::zero());
        for r in 0..4 {
            *net_long += acc.long_by_rank[r];
            *net_abs_short += acc.short_by_rank[r];
        }
        if !net_long.all_lanes_finite() || !net_abs_short.all_lanes_finite() {
            return Err(FrtbDrcError::Numerical(format!(
                "non-finite obligor netted JTD for '{obligor_id}'"
            )));
        }

        *sum_long += *net_long;
        *sum_abs_short += *net_abs_short;
        *weighted_long += *net_long * acc.default_risk_weight;
        *weighted_short += *net_abs_short * acc.default_risk_weight;

        obligor_reports.push(FrtbDrcObligorReport {
            bucket,
            obligor_id,
            credit_quality: acc.credit_quality,
            sovereign_zero_rw_exempt: acc.sovereign_zero_rw_exempt,
            default_risk_weight: acc.default_risk_weight,
            gross_long_jtd: acc.gross_long,
            gross_abs_short_jtd: acc.gross_abs_short,
            net_long_jtd: *net_long,
            net_abs_short_jtd: *net_abs_short,
        });
    }

    let mut denom = Box::new(*sum_long);
    *denom += *sum_abs_short;
    let wts = if denom.val() == 0.0 {
        Box::new(T::zero())
    } else {
        Box::new(exact_quotient(*sum_long, *denom))
    };
    let wts_short = Box::new(*wts * *weighted_short);
    let raw_bucket_drc = Box::new(*weighted_long - *wts_short);
    let bucket_drc = if raw_bucket_drc.val() > 0.0 {
        Box::new(*raw_bucket_drc)
    } else {
        if raw_bucket_drc.val() == 0.0 {
            *nondiff = true;
            kinks.push(FrtbDrcKink {
                bucket: Some(bucket),
                obligor_id: None,
                position_id: None,
                kind: FrtbDrcKinkKind::BucketZeroFloorTie,
            });
        }
        Box::new(T::zero())
    };

    if !sum_long.all_lanes_finite()
        || !sum_abs_short.all_lanes_finite()
        || !wts.all_lanes_finite()
        || !weighted_long.all_lanes_finite()
        || !weighted_short.all_lanes_finite()
        || !raw_bucket_drc.all_lanes_finite()
        || !bucket_drc.all_lanes_finite()
    {
        return Err(FrtbDrcError::Numerical(format!(
            "non-finite bucket DRC output in {bucket:?}"
        )));
    }

    *total_drc += *bucket_drc;
    bucket_reports.push(FrtbDrcBucketReport {
        bucket,
        sum_long_jtd: *sum_long,
        sum_abs_short_jtd: *sum_abs_short,
        hedge_benefit_ratio_wts: *wts,
        weighted_long_jtd: *weighted_long,
        weighted_short_jtd: *weighted_short,
        raw_drc: *raw_bucket_drc,
        drc_charge: *bucket_drc,
    });
    Ok(())
}

/// Evaluates the checked Basel III `MAR22` / NFRA Order No. 4 Annex 14 non-securitization
/// Default Risk Charge (`FRTB-DRC`).
#[inline(never)]
pub fn try_compute_frtb_drc<T: Real>(
    spec: &FrtbDrcSpec<T>,
) -> Result<FrtbDrcReport<T>, FrtbDrcError> {
    let mut seen_positions = BTreeSet::new();
    let mut kinks = Vec::new();
    let mut nondiff = false;
    let mut position_reports = Vec::with_capacity(spec.positions.len());
    let mut obligors_by_bucket: BTreeMap<
        FrtbDrcBucket,
        BTreeMap<String, Box<ObligorAccumulator<T>>>,
    > = BTreeMap::new();

    for pos in &spec.positions {
        if pos.position_id.trim().is_empty() || !seen_positions.insert(pos.position_id.as_str()) {
            return Err(FrtbDrcError::DuplicateOrEmptyIdentifier(format!(
                "position_id '{}'",
                pos.position_id
            )));
        }
        if pos.obligor_id.trim().is_empty() {
            return Err(FrtbDrcError::DuplicateOrEmptyIdentifier(
                "empty obligor_id".into(),
            ));
        }
        if !pos.maturity_years.is_finite() {
            return Err(FrtbDrcError::NonFiniteInput(format!(
                "position '{}' maturity_years",
                pos.position_id
            )));
        }
        accumulate_drc_position(
            spec.profile,
            pos,
            &mut obligors_by_bucket,
            &mut position_reports,
            &mut kinks,
            &mut nondiff,
        )?;
    }

    let mut obligor_reports = Vec::new();
    let mut bucket_reports = Vec::with_capacity(obligors_by_bucket.len());
    let mut total_drc = Box::new(T::zero());

    for (bucket, obligor_map) in obligors_by_bucket {
        finalize_drc_bucket(
            bucket,
            obligor_map,
            &mut obligor_reports,
            &mut bucket_reports,
            &mut total_drc,
            &mut kinks,
            &mut nondiff,
        )?;
    }

    let total_rwa = Box::new(*total_drc * 12.5);
    if !total_drc.all_lanes_finite() || !total_rwa.all_lanes_finite() {
        return Err(FrtbDrcError::Numerical(
            "non-finite total DRC output".into(),
        ));
    }

    Ok(FrtbDrcReport {
        profile: spec.profile,
        positions: position_reports,
        obligors: obligor_reports,
        buckets: bucket_reports,
        total_drc: *total_drc,
        total_rwa: *total_rwa,
        non_differentiable: nondiff,
        kinks,
    })
}

/// Evaluates the complete Standardized Approach market-risk capital (`SbM + RRAO + DRC`)
/// and optional `QCCP` clearing capital (`CRE54` / NFRA Annex 10).
pub fn try_compute_frtb_sa_complete<T: Real>(
    sbm: &FrtbSbmSpecV17<T>,
    drc: &FrtbDrcSpec<T>,
    qccp: Option<&QccpSpecV17<T>>,
) -> Result<FrtbSaCompleteReport<T>, FrtbSaCompleteError> {
    let sbm_report = try_compute_frtb_sbm_v17(sbm)?;
    let drc_report = try_compute_frtb_drc(drc)?;
    let qccp_report = qccp.map(try_compute_qccp_v17).transpose()?;

    let market_risk_capital = sbm_report.charge + sbm_report.rrao.total + drc_report.total_drc;
    let qccp_k_cm = qccp_report
        .as_ref()
        .map_or_else(T::zero, |report| report.total_k_cm);
    let total_capital = market_risk_capital + qccp_k_cm;

    if !market_risk_capital.all_lanes_finite() || !total_capital.all_lanes_finite() {
        return Err(FrtbSaCompleteError::Numerical(
            "non-finite unified FRTB-SA capital".into(),
        ));
    }

    let non_differentiable = sbm_report.non_differentiable
        || drc_report.non_differentiable
        || qccp_report.as_ref().is_some_and(|r| r.non_differentiable);

    Ok(FrtbSaCompleteReport {
        sbm_report,
        drc_report,
        qccp_report,
        market_risk_capital,
        total_capital,
        non_differentiable,
    })
}
