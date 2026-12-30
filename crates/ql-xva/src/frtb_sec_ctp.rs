//! Basel III `CRE40–CRE44` Banking-Book Securitization Tranche Risk Weights (`SEC-IRBA`,
//! `SEC-ERBA`, `SEC-SA`), `MAR21.58–71` Securitization Sensitivities-Based Method (`SbM`:
//! `CsrSecCtp` & `CsrSecNonCtp`), and `MAR22.27–45` Securitization Non-CTP & Correlation
//! Trading Portfolio (`CTP`) Default Risk Charge (`DRC`) with certified outward-rounded
//! IEEE-754 interval enclosures.

use crate::frtb::{
    NEGATIVE_CAPPED_SBM, SbmFlags, SbmInputs, SbmReduction, fixed_sbm_root, select_curvature,
};
use crate::frtb_drc::{JtdTotals, hedge_benefit_ratio};
use ql_ad::{Real, TapeScope};
use ql_math::sample_moments::OrderedSum;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Validation and numerical error type for securitization and `CTP` `FRTB` calculations.
#[derive(Clone, Debug, PartialEq)]
pub enum FrtbSecCtpError {
    /// Attachment/detachment violation (`0 <= A < D <= 1` required).
    InvalidTrancheBounds(String),
    /// Invalid supervisory or position parameter (`K_IRB`, `K_SA`, `p`, `W`, `LGD`, maturity, notional).
    InvalidSupervisoryParameter(String),
    /// NaN or infinite scalar or derivative lane in an input or intermediate value.
    NonFiniteInput(String),
    /// Bucket identifier outside the statutory range for the target risk class / DRC regime.
    InvalidBucketId(String),
    /// Mismatched sensitivity, risk-weight, shock, correlation, or hedge-lot slice dimensions.
    DimensionMismatch(String),
    /// Asymmetric, non-unit-diagonal, out-of-range, or non-PSD correlation matrix.
    InvalidCorrelationMatrix(String),
}

impl fmt::Display for FrtbSecCtpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTrancheBounds(msg) => write!(f, "invalid tranche bounds: {msg}"),
            Self::InvalidSupervisoryParameter(msg) => {
                write!(f, "invalid supervisory parameter: {msg}")
            }
            Self::NonFiniteInput(msg) => write!(f, "non-finite input: {msg}"),
            Self::InvalidBucketId(msg) => write!(f, "invalid bucket id: {msg}"),
            Self::DimensionMismatch(msg) => write!(f, "dimension mismatch: {msg}"),
            Self::InvalidCorrelationMatrix(msg) => {
                write!(f, "invalid correlation matrix: {msg}")
            }
        }
    }
}

impl std::error::Error for FrtbSecCtpError {}

// ============================================================================
// 1. Basel CRE40-CRE44 Banking-Book Securitization Tranche Formulas
// ============================================================================

/// Underlying pool asset segment for `SEC-IRBA` supervisory `p` (`CRE44.17`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SecIrbaPoolSegment {
    /// Wholesale underlying pool (`N >= 25` granular vs `N < 25` non-granular coefficients).
    Wholesale,
    /// Retail underlying pool (LGD and maturity enter independently of granularity).
    Retail,
}

/// External credit rating scale for `SEC-ERBA` (`CRE42.2–5` and `CRE42.12–13`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SecErbaRating {
    Aaa,
    AaPlus,
    Aa,
    AaMinus,
    APlus,
    A,
    AMinus,
    BbbPlus,
    Bbb,
    BbbMinus,
    BbPlus,
    Bb,
    BbMinus,
    BPlus,
    B,
    BMinus,
    CccPlus,
    Ccc,
    CccMinus,
    BelowCccMinus,
    ShortTermA1,
    ShortTermA2,
    ShortTermA3,
    ShortTermBelowA3,
}

impl SecErbaRating {
    /// Returns `Some(rw_1250)` if `self` is a short-term rating (`CRE42.2` / `CRE42.12`),
    /// where `0.15` denotes `15%` and `12.5` denotes `1250%`.
    #[inline]
    pub const fn short_term_rw(self, is_stc: bool) -> Option<f64> {
        match (self, is_stc) {
            (Self::ShortTermA1, false) => Some(0.15),
            (Self::ShortTermA2, false) => Some(0.50),
            (Self::ShortTermA3, false) => Some(1.00),
            (Self::ShortTermBelowA3, false) => Some(12.50),
            (Self::ShortTermA1, true) => Some(0.10),
            (Self::ShortTermA2, true) => Some(0.30),
            (Self::ShortTermA3, true) => Some(0.60),
            (Self::ShortTermBelowA3, true) => Some(12.50),
            _ => None,
        }
    }

    /// Returns `(senior_1y, senior_5y, thin_nonsenior_1y, thin_nonsenior_5y)` in `[0.10, 12.5]`
    /// for long-term ratings (`CRE42.4` non-STC Table 2 and `CRE42.13` STC Table 4).
    #[inline]
    pub const fn long_term_schedule(self, is_stc: bool) -> Option<(f64, f64, f64, f64)> {
        if !is_stc {
            match self {
                Self::Aaa => Some((0.15, 0.20, 0.15, 0.70)),
                Self::AaPlus => Some((0.15, 0.30, 0.15, 0.90)),
                Self::Aa => Some((0.25, 0.40, 0.30, 1.20)),
                Self::AaMinus => Some((0.30, 0.45, 0.40, 1.40)),
                Self::APlus => Some((0.40, 0.50, 0.60, 1.60)),
                Self::A => Some((0.50, 0.65, 0.80, 1.80)),
                Self::AMinus => Some((0.60, 0.70, 1.20, 2.10)),
                Self::BbbPlus => Some((0.75, 0.90, 1.70, 2.60)),
                Self::Bbb => Some((0.90, 1.05, 2.20, 3.10)),
                Self::BbbMinus => Some((1.20, 1.40, 3.30, 4.20)),
                Self::BbPlus => Some((1.40, 1.60, 4.70, 5.80)),
                Self::Bb => Some((1.60, 1.80, 6.20, 7.60)),
                Self::BbMinus => Some((2.00, 2.25, 7.50, 8.60)),
                Self::BPlus => Some((2.50, 2.80, 9.00, 9.50)),
                Self::B => Some((3.10, 3.40, 10.50, 10.50)),
                Self::BMinus => Some((3.80, 4.20, 11.30, 11.30)),
                Self::CccPlus | Self::Ccc | Self::CccMinus => Some((4.60, 5.05, 12.50, 12.50)),
                Self::BelowCccMinus => Some((12.50, 12.50, 12.50, 12.50)),
                Self::ShortTermA1
                | Self::ShortTermA2
                | Self::ShortTermA3
                | Self::ShortTermBelowA3 => None,
            }
        } else {
            match self {
                Self::Aaa => Some((0.10, 0.10, 0.15, 0.40)),
                Self::AaPlus => Some((0.10, 0.15, 0.15, 0.55)),
                Self::Aa => Some((0.15, 0.20, 0.15, 0.70)),
                Self::AaMinus => Some((0.15, 0.25, 0.25, 0.80)),
                Self::APlus => Some((0.20, 0.30, 0.35, 0.95)),
                Self::A => Some((0.30, 0.40, 0.60, 1.35)),
                Self::AMinus => Some((0.35, 0.40, 0.95, 1.70)),
                Self::BbbPlus => Some((0.45, 0.55, 1.50, 2.25)),
                Self::Bbb => Some((0.55, 0.65, 1.80, 2.55)),
                Self::BbbMinus => Some((0.70, 0.85, 2.70, 3.45)),
                Self::BbPlus => Some((1.20, 1.35, 4.05, 5.00)),
                Self::Bb => Some((1.35, 1.55, 5.35, 6.55)),
                Self::BbMinus => Some((1.70, 1.95, 6.45, 7.40)),
                Self::BPlus => Some((2.25, 2.50, 8.10, 8.55)),
                Self::B => Some((2.80, 3.05, 9.45, 9.45)),
                Self::BMinus => Some((3.40, 3.80, 10.15, 10.15)),
                Self::CccPlus | Self::Ccc | Self::CccMinus => Some((4.15, 4.55, 12.50, 12.50)),
                Self::BelowCccMinus => Some((12.50, 12.50, 12.50, 12.50)),
                Self::ShortTermA1
                | Self::ShortTermA2
                | Self::ShortTermA3
                | Self::ShortTermBelowA3 => None,
            }
        }
    }
}

/// Regulatory securitization tranche risk-weight hierarchy (`CRE40–CRE44`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SecTrancheCapitalApproach<T: Real = f64> {
    /// Internal Ratings-Based Approach (`SEC-IRBA`, `CRE44`).
    SecIrba {
        pool_segment: SecIrbaPoolSegment,
        k_irb: T,
        pool_lgd: T,
        effective_pool_n: T,
        is_senior: bool,
        is_stc: bool,
    },
    /// External Ratings-Based Approach (`SEC-ERBA`, `CRE42`).
    SecErba {
        rating: SecErbaRating,
        is_senior: bool,
        is_stc: bool,
    },
    /// Standardized Approach under CRE41. For a resecuritization, supply
    /// `delinquent_ratio_w = 0`. For a mixed pool, supply the nominal-weighted
    /// aggregate of the separate pool K_A values as `k_sa` (CRE41.16–17).
    SecSa {
        k_sa: T,
        delinquent_ratio_w: T,
        is_senior: bool,
        is_stc: bool,
        is_resecuritization: bool,
    },
}

/// Output of [`compute_sec_tranche_risk_weight`] exposing both the banking-book RWA
/// multiplier (`[0.10, 12.5]`, i.e., `10%..=1250%`) and the `MAR22.34` / `MAR22.42`
/// fractional DRC default risk weight `min(RW / 12.5, 1.0)` in `[0.008, 1.0]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SecTrancheRiskWeightReport<T: Real = f64> {
    /// Tranche thickness `T_th = D - A` in `(0, 1]`.
    pub thickness: T,
    /// Tranche maturity `M_T` clamped to `[1.0, 5.0]` years (`CRE40.22–23`).
    pub clamped_maturity_years: T,
    /// Effective supervisory parameter `p` (`Some` for `SecIrba` and `SecSa`, `None` for `SecErba`).
    pub supervisory_p: Option<T>,
    /// Unfloored `K_SSFA` tranche capital charge per unit thickness (`None` for `SecErba`).
    pub k_tranche: Option<T>,
    /// Banking-book RWA risk-weight multiplier in `[0.10, 12.5]` (`0.15` = `15%`, `12.5` = `1250%`).
    pub risk_weight_pct_1250: T,
    /// `MAR22.34` / `MAR22.42` fractional DRC weight `min(risk_weight_pct_1250 / 12.5, 1.0)`.
    pub drc_fractional_weight: T,
}

fn validate_tranche_bounds(a: f64, d: f64) -> Result<(), FrtbSecCtpError> {
    if !(0.0 <= a && a < d && d <= 1.0) {
        return Err(FrtbSecCtpError::InvalidTrancheBounds(format!(
            "expected 0 <= A < D <= 1, got A={a}, D={d}"
        )));
    }
    Ok(())
}

/// CRE41.11–13 and CRE44.23–24 tranche charge per unit thickness.
/// The portion below pool capital is charged dollar for dollar and
/// the portion above it integrates the exponential supervisory formula.
pub fn compute_sec_tranche_k_ssfa<T: Real>(
    k_pool: T,
    supervisory_p: T,
    attachment: T,
    detachment: T,
) -> Result<T, FrtbSecCtpError> {
    TapeScope::rollback_on_err(|| {
        if !k_pool.all_lanes_finite()
            || !supervisory_p.all_lanes_finite()
            || !attachment.all_lanes_finite()
            || !detachment.all_lanes_finite()
        {
            return Err(FrtbSecCtpError::NonFiniteInput(
                "K_SSFA inputs must be finite across all lanes".into(),
            ));
        }
        let a_val = attachment.val();
        let d_val = detachment.val();
        validate_tranche_bounds(a_val, d_val)?;
        if k_pool.val() <= 0.0 {
            return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                "pool capital K must be positive, got {}",
                k_pool.val()
            )));
        }
        if supervisory_p.val() <= 0.0 {
            return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                "supervisory p must be positive, got {}",
                supervisory_p.val()
            )));
        }

        if d_val <= k_pool.val() {
            return Ok(T::one());
        }

        let thickness = detachment - attachment;
        let above = a_val >= k_pool.val();
        let lower = if above { attachment } else { k_pool };
        let span = detachment - lower;
        let scale = supervisory_p * k_pool;
        if scale.val() == 0. || !scale.all_lanes_finite() {
            return Err(FrtbSecCtpError::NonFiniteInput(
                "non-representable K_SSFA exponential scale".into(),
            ));
        }
        let inv = (1e-90..=1e90)
            .contains(&scale.val())
            .then(|| T::one() / scale);
        let ratio = |amount: T| {
            if let Some(inv) = inv {
                inv * amount
            } else if scale.val().is_normal() {
                amount / scale
            } else {
                (amount / k_pool) / supervisory_p
            }
        };
        let below = if above {
            T::zero()
        } else {
            (k_pool - attachment) / thickness
        };
        // Beyond 8192 decay lengths even two binary64 derivatives vanish.
        let z = span.val() / scale.val();
        let upper = if z <= 0.5 {
            let avg = ql_math::ou_moments::decay_ratio(ratio(span));
            if above { avg } else { avg * (span / thickness) }
        } else {
            // Integrate before division. A wide tranche is linear in p·K
            // up to an exponential tail, including its second derivative.
            let weight = ql_math::scaled_math::mul_ratio(supervisory_p, k_pool, thickness);
            if z >= 8192. {
                weight
            } else {
                let t = ratio(span);
                let mass = T::one() - (-t).exp();
                let integrated = weight * mass;
                if inv.is_some() {
                    // Preserve historical scalar reduction at ordinary scales
                    // while differentiating the better-conditioned integral.
                    let original = (span.val() / thickness.val()) * (mass.val() / t.val());
                    integrated + (original - integrated.val())
                } else {
                    integrated
                }
            }
        };
        let out = if above {
            let first = attachment - k_pool;
            if first.val() > 0. && first.val() / scale.val() >= 8192. {
                T::zero()
            } else {
                (-ratio(first)).exp() * upper
            }
        } else {
            below + upper
        };

        if !out.all_lanes_finite() {
            return Err(FrtbSecCtpError::NonFiniteInput(
                "non-finite K_SSFA output".into(),
            ));
        }
        Ok(out)
    })
}

/// Computes the SEC-IRBA supervisory parameter under CRE44.17 and .28.
/// Supply the effective loan count N ≥ 1 and already clamped tranche maturity in 1–5 years.
pub fn compute_sec_tranche_supervisory_p_irba<T: Real>(
    pool_segment: SecIrbaPoolSegment,
    k_irb: T,
    pool_lgd: T,
    effective_pool_n: T,
    clamped_maturity_years: T,
    is_senior: bool,
    is_stc: bool,
) -> Result<T, FrtbSecCtpError> {
    if !k_irb.all_lanes_finite()
        || !pool_lgd.all_lanes_finite()
        || !effective_pool_n.all_lanes_finite()
        || !clamped_maturity_years.all_lanes_finite()
    {
        return Err(FrtbSecCtpError::NonFiniteInput(
            "SEC-IRBA supervisory p inputs must be finite".into(),
        ));
    }
    if k_irb.val() <= 0.0 || k_irb.val() > 1.0 {
        return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
            "K_IRB must lie in (0, 1], got {}",
            k_irb.val()
        )));
    }
    if !(0.0..=1.0).contains(&pool_lgd.val()) {
        return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
            "pool LGD must lie in [0, 1], got {}",
            pool_lgd.val()
        )));
    }
    if effective_pool_n.val() < 1.0 || !(1.0..=5.0).contains(&clamped_maturity_years.val()) {
        return Err(FrtbSecCtpError::InvalidSupervisoryParameter(
            "expected effective_pool_n >= 1 and clamped_maturity_years in [1,5]".into(),
        ));
    }

    let is_granular = effective_pool_n.val() >= 25.0;
    let (a_c, b_c, c_c, d_c, e_c) = match (pool_segment, is_senior, is_granular) {
        (SecIrbaPoolSegment::Wholesale, true, true) => (0.0, 3.56, -1.85, 0.55, 0.07),
        (SecIrbaPoolSegment::Wholesale, true, false) => (0.11, 2.61, -2.91, 0.68, 0.07),
        (SecIrbaPoolSegment::Wholesale, false, true) => (0.16, 2.87, -1.03, 0.21, 0.07),
        (SecIrbaPoolSegment::Wholesale, false, false) => (0.22, 2.35, -2.46, 0.48, 0.07),
        (SecIrbaPoolSegment::Retail, true, _) => (0.0, 0.0, -7.48, 0.71, 0.24),
        (SecIrbaPoolSegment::Retail, false, _) => (0.0, 0.0, -5.78, 0.55, 0.27),
    };

    TapeScope::rollback_on_err(|| {
        let inv_n = if b_c == 0.0 {
            T::zero()
        } else {
            T::from_f64(b_c) / effective_pool_n
        };
        let linear =
            T::from_f64(a_c) + inv_n + k_irb * c_c + pool_lgd * d_c + clamped_maturity_years * e_c;
        if !linear.all_lanes_finite() {
            return Err(FrtbSecCtpError::NonFiniteInput(
                "SEC-IRBA supervisory p".into(),
            ));
        }
        let stc_scale = if is_stc { 0.5 } else { 1.0 };
        Ok((linear * stc_scale).max_val(T::from_f64(0.3)))
    })
}

/// Evaluates the statutory Basel III `CRE40–CRE44` banking-book risk weight (`[0.10, 12.5]`)
/// and `MAR22.34` / `MAR22.42` DRC fractional risk weight (`[0.008, 1.0]`) for a tranche `[A, D]`.
pub fn compute_sec_tranche_risk_weight<T: Real>(
    attachment: T,
    detachment: T,
    maturity_years: T,
    approach: &SecTrancheCapitalApproach<T>,
) -> Result<SecTrancheRiskWeightReport<T>, FrtbSecCtpError> {
    TapeScope::rollback_on_err(|| {
        compute_sec_tranche_risk_weight_inner(attachment, detachment, maturity_years, approach)
    })
}

fn compute_sec_tranche_risk_weight_inner<T: Real>(
    attachment: T,
    detachment: T,
    maturity_years: T,
    approach: &SecTrancheCapitalApproach<T>,
) -> Result<SecTrancheRiskWeightReport<T>, FrtbSecCtpError> {
    if !attachment.all_lanes_finite()
        || !detachment.all_lanes_finite()
        || !maturity_years.all_lanes_finite()
    {
        return Err(FrtbSecCtpError::NonFiniteInput(
            "tranche bounds and maturity must be finite".into(),
        ));
    }
    validate_tranche_bounds(attachment.val(), detachment.val())?;
    if maturity_years.val() <= 0.0 {
        return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
            "maturity_years must be positive, got {}",
            maturity_years.val()
        )));
    }

    let thickness = detachment - attachment;
    let clamped_maturity_years = maturity_years.max_val(T::one()).min_val(T::from_f64(5.0));

    let (rw_1250, supervisory_p, k_tranche) = match approach {
        SecTrancheCapitalApproach::SecIrba {
            pool_segment,
            k_irb,
            pool_lgd,
            effective_pool_n,
            is_senior,
            is_stc,
        } => {
            let p = compute_sec_tranche_supervisory_p_irba(
                *pool_segment,
                *k_irb,
                *pool_lgd,
                *effective_pool_n,
                clamped_maturity_years,
                *is_senior,
                *is_stc,
            )?;
            let k_tranche = compute_sec_tranche_k_ssfa(*k_irb, p, attachment, detachment)?;
            let rw_floor = if *is_stc && *is_senior { 0.10 } else { 0.15 };
            let rw_1250 = (k_tranche * 12.5)
                .max_val(T::from_f64(rw_floor))
                .min_val(T::from_f64(12.5));
            (rw_1250, Some(p), Some(k_tranche))
        }
        SecTrancheCapitalApproach::SecErba {
            rating,
            is_senior,
            is_stc,
        } => {
            let rw_1250 = if let Some(st_rw) = rating.short_term_rw(*is_stc) {
                let rw_floor = if *is_stc && *is_senior { 0.10 } else { 0.15 };
                T::from_f64(st_rw.max(rw_floor).min(12.5))
            } else {
                let (sr_1y, sr_5y, thin_1y, thin_5y) = rating
                    .long_term_schedule(*is_stc)
                    .expect("all non-short-term ratings have a long-term schedule");
                let w5 = (clamped_maturity_years - T::one()) * 0.25;
                let w1 = T::one() - w5;
                let rw_sr = w1 * sr_1y + w5 * sr_5y;
                if *is_senior {
                    let rw_floor = if *is_stc { 0.10 } else { 0.15 };
                    rw_sr
                        .max_val(T::from_f64(rw_floor))
                        .min_val(T::from_f64(12.5))
                } else {
                    let rw_thin = w1 * thin_1y + w5 * thin_5y;
                    let thick_adj = T::one() - thickness.min_val(T::from_f64(0.5));
                    (rw_thin * thick_adj)
                        .max_val(rw_sr)
                        .max_val(T::from_f64(0.15))
                        .min_val(T::from_f64(12.5))
                }
            };
            (rw_1250, None, None)
        }
        SecTrancheCapitalApproach::SecSa {
            k_sa,
            delinquent_ratio_w,
            is_senior,
            is_stc,
            is_resecuritization,
        } => {
            if !k_sa.all_lanes_finite() || !delinquent_ratio_w.all_lanes_finite() {
                return Err(FrtbSecCtpError::NonFiniteInput(
                    "SEC-SA inputs must be finite".into(),
                ));
            }
            if k_sa.val() <= 0.0 || k_sa.val() > 1.0 {
                return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                    "K_SA must lie in (0, 1], got {}",
                    k_sa.val()
                )));
            }
            if !(0.0..=1.0).contains(&delinquent_ratio_w.val()) {
                return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                    "delinquent_ratio_w must lie in [0, 1], got {}",
                    delinquent_ratio_w.val()
                )));
            }
            if *is_resecuritization && *is_stc {
                return Err(FrtbSecCtpError::InvalidSupervisoryParameter(
                    "resecuritization positions are ineligible for STC treatment (CRE40.65)".into(),
                ));
            }
            let k_a = if *is_resecuritization {
                if delinquent_ratio_w.val() != 0. {
                    return Err(FrtbSecCtpError::InvalidSupervisoryParameter(
                        "CRE41.16–17 require W=0 for resecuritizations and pre-aggregated K_A for mixed pools".into(),
                    ));
                }
                *k_sa
            } else {
                (T::one() - *delinquent_ratio_w) * *k_sa + *delinquent_ratio_w * 0.5
            };
            let p_val = if *is_resecuritization {
                1.5
            } else if *is_stc {
                0.5
            } else {
                1.0
            };
            let p = T::from_f64(p_val);
            let k_tranche = compute_sec_tranche_k_ssfa(k_a, p, attachment, detachment)?;
            let rw_floor = if *is_resecuritization {
                1.00
            } else if *is_stc && *is_senior {
                0.10
            } else {
                0.15
            };
            let rw_1250 = (k_tranche * 12.5)
                .max_val(T::from_f64(rw_floor))
                .min_val(T::from_f64(12.5));
            (rw_1250, Some(p), Some(k_tranche))
        }
    };
    if !thickness.all_lanes_finite() || !rw_1250.all_lanes_finite() {
        return Err(FrtbSecCtpError::NonFiniteInput(
            "tranche risk weight or thickness".into(),
        ));
    }
    Ok(SecTrancheRiskWeightReport {
        thickness,
        clamped_maturity_years,
        supervisory_p,
        k_tranche,
        risk_weight_pct_1250: rw_1250,
        drc_fractional_weight: (rw_1250 / 12.5).min_val(T::one()),
    })
}

// ============================================================================
// Shared Capital-Structure Breakpoint DAG Offsetting Helpers (MAR22.30 and .39)
// ============================================================================

// Edges are the distinct [A,D] tranches. Keep the first occurrence of
// each edge for aggregation and order paths by increasing endpoint.
struct SliceGraph {
    out: Vec<Vec<(usize, usize)>>,
    edge_for_position: Vec<usize>,
    edge_count: usize,
    full_pool: bool,
}

struct SlicePath {
    edges: Vec<usize>,
    has_alternative: bool,
}

impl SliceGraph {
    fn new(pairs: impl IntoIterator<Item = (f64, f64)>) -> Self {
        let pairs: Vec<_> = pairs.into_iter().collect();
        let mut nodes: Vec<_> = pairs.iter().flat_map(|&(a, d)| [a, d]).collect();
        nodes.sort_by(f64::total_cmp);
        // Perfect replication requires exact contiguous endpoints. A
        // tolerance would also collapse valid thin tranches into loops.
        nodes.dedup_by(|a, b| *a == *b);
        let mut out = vec![Vec::new(); nodes.len()];
        let mut ids = BTreeMap::new();
        let mut edge_for_position = Vec::with_capacity(pairs.len());
        for (a, d) in pairs {
            let u = nodes.partition_point(|&x| x < a);
            let v = nodes.partition_point(|&x| x < d);
            let next = ids.len();
            let edge = *ids.entry((u, v)).or_insert_with(|| {
                out[u].push((v, next));
                next
            });
            edge_for_position.push(edge);
        }
        for edges in &mut out {
            edges.sort_unstable();
        }
        Self {
            out,
            edge_for_position,
            edge_count: ids.len(),
            full_pool: nodes.first() == Some(&0.) && nodes.last() == Some(&1.),
        }
    }

    // Reverse reachability finds the first positive path without generating
    // the (possibly exponential) collection of structural paths.
    fn first_path(
        &self,
        start: usize,
        end: usize,
        live: impl Fn(usize) -> bool,
    ) -> Option<SlicePath> {
        if !self.out[start].iter().any(|&(v, e)| v <= end && live(e)) {
            return None;
        }
        let mut next = vec![None; end - start + 1];
        let mut multiple = vec![false; next.len()];
        for u in (start..end).rev() {
            for &(v, edge) in &self.out[u] {
                if v > end {
                    break;
                }
                if (v == end || next[v - start].is_some()) && live(edge) {
                    if next[u - start].is_some() {
                        multiple[u - start] = true;
                        break;
                    }
                    next[u - start] = Some((v, edge));
                    multiple[u - start] = multiple[v - start];
                }
            }
        }
        let mut edges = Vec::new();
        let mut u = start;
        while u != end {
            let (v, edge) = next[u - start]?;
            edges.push(edge);
            u = v;
        }
        Some(SlicePath {
            edges,
            has_alternative: multiple[0],
        })
    }

    fn opposing_paths<C: Copy>(
        &self,
        u: usize,
        v: usize,
        long: &[C],
        short: &[C],
        live: impl Fn(C) -> bool,
    ) -> Option<(SlicePath, SlicePath)> {
        if !self.out[u].iter().any(|&(t, e)| t <= v && live(short[e])) {
            return None;
        }
        let l = self.first_path(u, v, |e| live(long[e]))?;
        let s = self.first_path(u, v, |e| live(short[e]))?;
        Some((l, s))
    }
}

impl SlicePath {
    fn capacity<T: Real>(&self, caps: &[T]) -> T {
        self.edges[1..]
            .iter()
            .fold(caps[self.edges[0]], |a, &e| a.min_val(caps[e]))
    }

    fn consume<T: Real>(&self, caps: &mut [T], flow: T) {
        for &e in &self.edges {
            caps[e] = (caps[e] - flow).max_val(T::zero());
        }
    }
}

// MAR22.30 and .39 net identical positions before synthesising slices.
// Keep the original gross sums for pro rata allocation. Near a full
// hedge, include both low parts before deciding which side remains.
fn net_faces<T: Real>(
    [long, short]: [OrderedSum<T>; 2],
) -> Result<([T; 2], [T; 2]), FrtbSecCtpError> {
    let (l, le) = long.split_value();
    let (s, se) = short.split_value();
    if ![l, s, le, se].iter().all(Real::all_lanes_finite) {
        return Err(FrtbSecCtpError::NonFiniteInput(
            "pool notional total".into(),
        ));
    }
    let mut net = l - s;
    if net.val().abs() <= f64::EPSILON.sqrt() * l.val().max(s.val()) {
        net += le - se;
    }
    let remaining = if net.val() > 0. {
        [net, T::zero()]
    } else if net.val() < 0. {
        [T::zero(), -net]
    } else {
        [T::zero(); 2]
    };
    Ok(([l, s], remaining))
}

struct SliceNotionals<T> {
    initial: Vec<[T; 2]>,
    long: Vec<T>,
    short: Vec<T>,
}

impl<T: Real> SliceNotionals<T> {
    fn new(
        graph: &SliceGraph,
        positions: &[usize],
        amount: impl Fn(usize) -> (bool, T),
    ) -> Result<Self, FrtbSecCtpError> {
        let mut totals = vec![[OrderedSum::default(); 2]; graph.edge_count];
        for (&idx, &edge) in positions.iter().zip(&graph.edge_for_position) {
            let (long, face) = amount(idx);
            totals[edge][usize::from(!long)].add(face);
        }
        let mut initial = Vec::with_capacity(graph.edge_count);
        let mut long = Vec::with_capacity(graph.edge_count);
        let mut short = Vec::with_capacity(graph.edge_count);
        for pair in totals {
            let (gross, [l, s]) = net_faces(pair)?;
            initial.push(gross);
            long.push(l);
            short.push(s);
        }
        offset_tranche_slices_real(graph, &mut long, &mut short);
        Ok(Self {
            initial,
            long,
            short,
        })
    }

    fn allocate(&self, edge: usize, long: bool, gross: T) -> T {
        let rem = if long {
            self.long[edge]
        } else {
            self.short[edge]
        };
        scale_proportional_jtd(gross, rem, self.initial[edge][usize::from(!long)])
    }
}

fn offset_tranche_slices_real<T: Real>(graph: &SliceGraph, long: &mut [T], short: &mut [T]) {
    if !long.iter().any(|x| x.val() > 0.) || !short.iter().any(|x| x.val() > 0.) {
        return;
    }

    // Each positive flow exhausts an edge. No consumed path can become
    // available again, so this retains the lexicographic greedy order.
    for span in 2..graph.out.len() {
        for u in 0..graph.out.len() - span {
            while let Some((l, s)) =
                graph.opposing_paths(u, u + span, long, short, |x| x.val() > 0.)
            {
                let flow = l.capacity(long).min_val(s.capacity(short));
                l.consume(long, flow);
                s.consume(short, flow);
            }
        }
    }
}

#[inline]
fn scale_proportional_jtd<T: Real>(gross: T, rem: T, init: T) -> T {
    if rem.val() <= 0.0 || init.val() <= 0.0 {
        T::zero()
    } else if rem.val() == init.val()
        && !rem.has_nonzero_derivative_lanes()
        && !init.has_nonzero_derivative_lanes()
    {
        gross
    } else {
        ql_math::scaled_math::mul_ratio(gross, rem, init)
    }
}

fn complete_constituents<K>(names: &BTreeMap<K, (f64, Vec<usize>)>) -> bool {
    // Permit summation roundoff without granting replication for missing weight.
    let total: f64 = names.values().map(|(weight, _)| weight).sum();
    (total - 1.).abs() <= names.len() as f64 * f64::EPSILON
}

fn min_sn_replication_real<T: Real>(
    has_complete_sn: bool,
    sn_by_name: &BTreeMap<&str, (f64, Vec<usize>)>,
    sn_rem: &BTreeMap<&str, T>,
) -> T {
    if !has_complete_sn {
        return T::zero();
    }
    let mut iter = sn_by_name.iter();
    let (first_cid, (first_w, _)) = iter.next().unwrap();
    let mut m = sn_rem[first_cid] / *first_w;
    for (cid, (w, _)) in iter {
        m = m.min_val(sn_rem[cid] / *w);
    }
    m
}

fn offset_sn_rep_vs_index_real<'a, T: Real>(
    sn_rep: &mut T,
    idx_rem: &mut T,
    sn_rem: &mut BTreeMap<&'a str, T>,
    sn_by_name: &BTreeMap<&'a str, (f64, Vec<usize>)>,
) {
    if sn_rep.val() > 0.0 && idx_rem.val() > 0.0 {
        let flow = sn_rep.min_val(*idx_rem);
        *idx_rem = (*idx_rem - flow).max_val(T::zero());
        *sn_rep = (*sn_rep - flow).max_val(T::zero());
        for (&cid, (w, _)) in sn_by_name {
            let cur = sn_rem[cid];
            sn_rem.insert(cid, (cur - flow * *w).max_val(T::zero()));
        }
    }
}

fn offset_full_partition_real<'a, T: Real>(
    graph: &SliceGraph,
    tr_rem: &mut [T],
    idx_rem: &mut T,
    sn_rep: &mut T,
    sn_rem: &mut BTreeMap<&'a str, T>,
    sn_by_name: &BTreeMap<&'a str, (f64, Vec<usize>)>,
    has_complete_sn: bool,
) {
    while idx_rem.val() > 0. || sn_rep.val() > 0. {
        let Some(path) = graph.first_path(0, graph.out.len() - 1, |e| tr_rem[e].val() > 0.) else {
            break;
        };
        let opp_cap = *idx_rem + *sn_rep;
        let flow = path.capacity(tr_rem).min_val(opp_cap);
        path.consume(tr_rem, flow);
        let use_idx = flow.min_val(*idx_rem);
        *idx_rem = (*idx_rem - use_idx).max_val(T::zero());
        let use_sn = (flow - use_idx).max_val(T::zero());
        if use_sn.val() > 0.0 && has_complete_sn {
            *sn_rep = (*sn_rep - use_sn).max_val(T::zero());
            for (&cid, (w, _)) in sn_by_name {
                let cur = sn_rem[cid];
                sn_rem.insert(cid, (cur - use_sn * *w).max_val(T::zero()));
            }
        }
        if flow.val() == opp_cap.val() {
            break;
        }
    }
}

// ============================================================================
// 2. MAR22.27-35 Securitization Non-CTP Default Risk Charge
// ============================================================================

/// MAR22.31 sectors for non-CTP securitisation DRC. IDs are local to
/// this library. Use one classification consistently across the book.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum SecNonCtpSector {
    Rmbs,
    Cmbs,
    AutoLoansLeases,
    CreditCards,
    StudentLoans,
    SmeLoans,
    OtherRetail,
    Clo,
    CdoSquared,
    Abcp,
    OtherWholesale,
}

impl SecNonCtpSector {
    /// Corporates excluding SMEs form one global bucket.
    pub const CORPORATES_GLOBAL_ID: u8 = 1;

    /// Regional buckets use the sector and the region of the underlying.
    pub const fn bucket_id(self, region: SecNonCtpRegion) -> u8 {
        2 + self as u8 * 4 + region as u8
    }
}

/// Legacy regional classifications. New MAR22.31 books use [`SecNonCtpSector`].
/// The legacy list omits CLO and CDO-squared and must not be mixed with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SecNonCtpAssetClass {
    Rmbs,
    Cmbs,
    AutoLoansLeases,
    CreditCards,
    StudentLoans,
    SmeLoans,
    ConsumerLoans,
    TradeReceivables,
    WholeBusinessOrInfrastructure,
    Abcp,
    OtherSecuritization,
}

/// MAR22.31 geographic regions for non-CTP securitisation DRC.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SecNonCtpRegion {
    Asia,
    Europe,
    NorthAmerica,
    OtherRegions,
}

/// Legacy 45-bucket descriptor. See [`SecNonCtpSector`] for the MAR22.31 mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SecNonCtpBucketKind {
    /// Bucket `1` groups corporate securitisations (excluding SMEs) across regions.
    CorporatesGlobal,
    /// Buckets `2..=45`: `11` asset classes crossed with `4` geographic regions.
    Regional {
        asset_class: SecNonCtpAssetClass,
        region: SecNonCtpRegion,
    },
}

/// Maps a legacy [`SecNonCtpBucketKind`] to its `1..=45` bucket ID.
#[inline]
pub const fn sec_non_ctp_bucket_id(kind: SecNonCtpBucketKind) -> u8 {
    match kind {
        SecNonCtpBucketKind::CorporatesGlobal => 1,
        SecNonCtpBucketKind::Regional {
            asset_class,
            region,
        } => 2 + asset_class as u8 * 4 + region as u8,
    }
}

/// Individual non-CTP securitization tranche position for `MAR22.27–35` `DRC`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSecNonCtpPosition<T: Real = f64> {
    pub position_id: String,
    pub pool_id: String,
    /// Bucket ID in `1..=45` (see [`SecNonCtpSector`]).
    pub bucket_id: u8,
    /// `true` for long credit exposure (protection seller / note holder), `false` for short.
    pub is_long: bool,
    /// Tranche attachment point `A` in `[0, 1)`.
    pub attachment: T,
    /// Tranche detachment point `D` in `(A, 1]`.
    pub detachment: T,
    /// Underlying reference pool notional (`>= 0`) covered by this tranche position.
    pub pool_notional: T,
    /// Market value (`>= 0`) defining gross `JTD` magnitude per `MAR22.27`.
    pub market_value: T,
    /// Remaining contractual maturity in years (`> 0`); `w_mat = clamp(M, 0.25, 1.0)`.
    pub maturity_years: f64,
    /// Banking-book `CRE40–CRE44` approach determining tranche DRC risk weight (`MAR22.34`).
    pub approach: SecTrancheCapitalApproach<T>,
}

/// Portfolio specification for `MAR22.27–35` Securitization Non-CTP `DRC`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSecNonCtpDrcSpec<T: Real = f64> {
    pub positions: Vec<FrtbSecNonCtpPosition<T>>,
}

/// Position-level post-offsetting report for Securitization Non-CTP `DRC`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSecNonCtpPositionReport<T: Real = f64> {
    pub position_id: String,
    pub pool_id: String,
    pub bucket_id: u8,
    pub is_long: bool,
    pub maturity_weight: f64,
    pub risk_weight_pct_1250: T,
    pub drc_fractional_weight: T,
    pub gross_maturity_scaled_jtd: T,
    pub net_maturity_scaled_jtd: T,
}

/// Bucket-level `MAR22.33` report for Securitization Non-CTP `DRC`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSecNonCtpBucketReport<T: Real = f64> {
    pub bucket_id: u8,
    pub sum_long_jtd: T,
    pub sum_abs_short_jtd: T,
    pub hedge_benefit_ratio: T,
    pub weighted_long_jtd: T,
    pub weighted_short_jtd: T,
    pub drc_charge: T,
}

/// Portfolio report for `MAR22.27–35` Securitization Non-CTP `DRC`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSecNonCtpDrcReport<T: Real = f64> {
    pub positions: Vec<FrtbSecNonCtpPositionReport<T>>,
    pub buckets: Vec<FrtbSecNonCtpBucketReport<T>>,
    pub total_drc: T,
    pub total_rwa: T,
}

/// Computes the checked Basel III `MAR22.27–35` Securitization Non-CTP Default Risk Charge,
/// including exact identical-tranche offsetting (`MAR22.30`) and contiguous capital-structure
/// tranche synthesis across the 45-bucket structure (`MAR22.31–32`).
pub fn try_compute_frtb_sec_non_ctp_drc<T: Real>(
    spec: &FrtbSecNonCtpDrcSpec<T>,
) -> Result<FrtbSecNonCtpDrcReport<T>, FrtbSecCtpError> {
    TapeScope::rollback_on_err(|| try_compute_frtb_sec_non_ctp_drc_inner(spec))
}

fn try_compute_frtb_sec_non_ctp_drc_inner<T: Real>(
    spec: &FrtbSecNonCtpDrcSpec<T>,
) -> Result<FrtbSecNonCtpDrcReport<T>, FrtbSecCtpError> {
    let mut seen_ids = BTreeSet::new();
    let mut pool_buckets: BTreeMap<&str, u8> = BTreeMap::new();
    let mut rw_reports = Vec::with_capacity(spec.positions.len());
    let mut w_mats = Vec::with_capacity(spec.positions.len());
    let mut eff_notionals = Vec::with_capacity(spec.positions.len());
    let mut gross_scaled_jtds = Vec::with_capacity(spec.positions.len());

    // Pool bucket consistency check: positions sharing a pool_id must belong to the same MAR22.32 bucket.
    for pos in &spec.positions {
        if pos.position_id.trim().is_empty() || !seen_ids.insert(pos.position_id.as_str()) {
            return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                "duplicate or empty position_id '{}'",
                pos.position_id
            )));
        }
        if pos.pool_id.trim().is_empty() {
            return Err(FrtbSecCtpError::InvalidSupervisoryParameter(
                "pool_id cannot be empty".into(),
            ));
        }
        if !(1..=45).contains(&pos.bucket_id) {
            return Err(FrtbSecCtpError::InvalidBucketId(format!(
                "SecNonCtp bucket_id must lie in 1..=45, got {}",
                pos.bucket_id
            )));
        }
        if let Some(prev_bucket) = pool_buckets.insert(pos.pool_id.as_str(), pos.bucket_id)
            && prev_bucket != pos.bucket_id
        {
            return Err(FrtbSecCtpError::InvalidBucketId(format!(
                "conflicting bucket_id {} vs {} for pool_id '{}'",
                prev_bucket, pos.bucket_id, pos.pool_id
            )));
        }
        if !pos.pool_notional.all_lanes_finite()
            || !pos.market_value.all_lanes_finite()
            || !pos.maturity_years.is_finite()
        {
            return Err(FrtbSecCtpError::NonFiniteInput(format!(
                "non-finite notional/MV/maturity on position '{}'",
                pos.position_id
            )));
        }
        if pos.pool_notional.val() < 0.0
            || pos.market_value.val() < 0.0
            || pos.maturity_years <= 0.0
        {
            return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                "invalid negative notional/MV or non-positive maturity on '{}'",
                pos.position_id
            )));
        }
        if pos.pool_notional.val() == 0.0 && pos.market_value.val() > 0.0 {
            return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                "zero pool_notional with positive market_value on '{}'",
                pos.position_id
            )));
        }

        // MAR22.34: DRC tranche RW uses M_T = 1.0Y to avoid double-counting spread migration.
        let rw = compute_sec_tranche_risk_weight(
            pos.attachment,
            pos.detachment,
            T::one(),
            &pos.approach,
        )?;
        let w_mat = pos.maturity_years.clamp(0.25, 1.0);
        rw_reports.push(rw);
        w_mats.push(w_mat);
        eff_notionals.push(pos.pool_notional * w_mat);
        gross_scaled_jtds.push(pos.market_value * w_mat);
    }

    // Group position indices by `pool_id` for MAR22.30 offsetting and contiguous synthesis.
    let mut by_pool: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (idx, pos) in spec.positions.iter().enumerate() {
        by_pool.entry(pos.pool_id.as_str()).or_default().push(idx);
    }

    let mut net_scaled_mag = gross_scaled_jtds.clone();

    for indices in by_pool.values() {
        let graph = SliceGraph::new(indices.iter().map(|&idx| {
            (
                spec.positions[idx].attachment.val(),
                spec.positions[idx].detachment.val(),
            )
        }));

        let slices = SliceNotionals::new(&graph, indices, |i| {
            (spec.positions[i].is_long, eff_notionals[i])
        })?;
        for (&i, &edge) in indices.iter().zip(&graph.edge_for_position) {
            net_scaled_mag[i] =
                slices.allocate(edge, spec.positions[i].is_long, gross_scaled_jtds[i]);
        }
    }

    let mut pos_reports = Vec::with_capacity(spec.positions.len());
    let mut bucket_map: BTreeMap<_, JtdTotals<T>> = BTreeMap::new();

    for (idx, pos) in spec.positions.iter().enumerate() {
        let gross_signed = if pos.is_long {
            gross_scaled_jtds[idx]
        } else if gross_scaled_jtds[idx].val() > 0.0 {
            -gross_scaled_jtds[idx]
        } else {
            T::zero()
        };
        let net_mag = net_scaled_mag[idx];
        let net_signed = if pos.is_long {
            net_mag
        } else if net_mag.val() > 0.0 {
            -net_mag
        } else {
            T::zero()
        };
        let rw_drc = rw_reports[idx].drc_fractional_weight;
        bucket_map
            .entry(pos.bucket_id)
            .or_default()
            .add(pos.is_long, net_mag, rw_drc);

        pos_reports.push(FrtbSecNonCtpPositionReport {
            position_id: pos.position_id.clone(),
            pool_id: pos.pool_id.clone(),
            bucket_id: pos.bucket_id,
            is_long: pos.is_long,
            maturity_weight: w_mats[idx],
            risk_weight_pct_1250: rw_reports[idx].risk_weight_pct_1250,
            drc_fractional_weight: rw_drc,
            gross_maturity_scaled_jtd: gross_signed,
            net_maturity_scaled_jtd: net_signed,
        });
    }

    let mut bucket_reports = Vec::with_capacity(bucket_map.len());
    let mut total_drc = T::zero();
    for (bucket_id, totals) in bucket_map {
        let [sum_l, sum_s] = totals.amounts();
        let [wl, ws] = totals.weighted;
        let hbr = hedge_benefit_ratio(sum_l, sum_s);
        let amount = totals.net(
            hbr,
            None,
            pos_reports
                .iter()
                .zip(&net_scaled_mag)
                .filter(|(p, _)| p.bucket_id == bucket_id)
                .map(|(p, &n)| (p.is_long, n, p.drc_fractional_weight)),
        );
        let drc_b = amount.max_val(T::zero());
        if ![sum_l, sum_s, wl, ws, hbr, amount]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(FrtbSecCtpError::NonFiniteInput(format!(
                "non-finite bucket DRC in bucket {bucket_id}"
            )));
        }
        total_drc += drc_b;
        bucket_reports.push(FrtbSecNonCtpBucketReport {
            bucket_id,
            sum_long_jtd: sum_l,
            sum_abs_short_jtd: sum_s,
            hedge_benefit_ratio: hbr,
            weighted_long_jtd: wl,
            weighted_short_jtd: ws,
            drc_charge: drc_b,
        });
    }

    let total_rwa = total_drc * 12.5;
    if !total_drc.all_lanes_finite() || !total_rwa.all_lanes_finite() {
        return Err(FrtbSecCtpError::NonFiniteInput(
            "non-finite SecNonCtp total DRC".into(),
        ));
    }

    Ok(FrtbSecNonCtpDrcReport {
        positions: pos_reports,
        buckets: bucket_reports,
        total_drc,
        total_rwa,
    })
}

// ============================================================================
// 3. MAR22.36-45 Correlation Trading Portfolio (CTP) Default Risk Charge
// ============================================================================

/// Instrument exposure payload inside a Correlation Trading Portfolio (`MAR22.36–43`).
#[derive(Clone, Debug, PartialEq)]
pub enum FrtbCtpInstrumentKind<T: Real = f64> {
    /// Bespoke or index tranche `[A, D]` (MAR22.36 gross JTD equals market value).
    Tranche {
        is_long: bool,
        attachment: T,
        detachment: T,
        pool_notional: T,
        market_value: T,
        approach: SecTrancheCapitalApproach<T>,
    },
    /// Legacy index input. The caller must ensure `max(lgd * index_notional + mtm_pnl, 0)`
    /// represents the absolute market value. Use [`Self::try_index_at_market_value`]
    /// to supply a resolved mark directly.
    UntranchedIndex {
        is_long: bool,
        index_notional: T,
        mtm_pnl: T,
        lgd: f64,
        default_risk_weight: f64,
    },
    /// Legacy constituent input with the same market-value decomposition
    /// as [`Self::UntranchedIndex`]. See [`Self::try_constituent_at_market_value`].
    SingleNameConstituent {
        is_long: bool,
        constituent_id: String,
        notional: T,
        mtm_pnl: T,
        lgd: f64,
        default_risk_weight: f64,
        index_decomposition_weight: f64,
    },
}

fn validate_credit_hedge<T: Real>(
    notional: T,
    mtm_pnl: T,
    lgd: f64,
    risk_weight: f64,
    constituent: Option<(&str, f64)>,
) -> Result<(), FrtbSecCtpError> {
    if !notional.all_lanes_finite()
        || !mtm_pnl.all_lanes_finite()
        || !lgd.is_finite()
        || !risk_weight.is_finite()
        || constituent.is_some_and(|(_, w)| !w.is_finite())
    {
        return Err(FrtbSecCtpError::NonFiniteInput("CTP credit hedge".into()));
    }
    if notional.val() < 0.
        || (notional.val() == 0. && mtm_pnl.val() > 0.)
        || !(0.0..=1.0).contains(&lgd)
        || !(0.0..=1.0).contains(&risk_weight)
        || constituent.is_some_and(|(id, w)| id.trim().is_empty() || w <= 0. || w > 1.)
    {
        return Err(FrtbSecCtpError::InvalidSupervisoryParameter(
            "invalid CTP hedge amount, risk weight or constituent".into(),
        ));
    }
    Ok(())
}

impl<T: Real> FrtbCtpInstrumentKind<T> {
    fn validate_mark(
        notional: T,
        market_value: T,
        default_risk_weight: f64,
        constituent: Option<(&str, f64)>,
    ) -> Result<(), FrtbSecCtpError> {
        validate_credit_hedge(notional, market_value, 0., default_risk_weight, constituent)?;
        if market_value.val() < 0. {
            return Err(FrtbSecCtpError::InvalidSupervisoryParameter(
                "CTP market value must be an absolute amount".into(),
            ));
        }
        Ok(())
    }

    /// MAR22.37 untranched index hedge with resolved absolute market
    /// value. Direction is separate. The face amount sizes replication.
    pub fn try_index_at_market_value(
        is_long: bool,
        index_notional: T,
        market_value: T,
        default_risk_weight: f64,
    ) -> Result<Self, FrtbSecCtpError> {
        Self::validate_mark(index_notional, market_value, default_risk_weight, None)?;
        Ok(Self::UntranchedIndex {
            is_long,
            index_notional,
            mtm_pnl: market_value,
            lgd: 0.,
            default_risk_weight,
        })
    }

    /// MAR22.37 single-name hedge with resolved absolute market value
    /// and the name's share in the replicating index.
    pub fn try_constituent_at_market_value(
        is_long: bool,
        constituent_id: impl Into<String>,
        notional: T,
        market_value: T,
        default_risk_weight: f64,
        index_decomposition_weight: f64,
    ) -> Result<Self, FrtbSecCtpError> {
        let constituent_id = constituent_id.into();
        Self::validate_mark(
            notional,
            market_value,
            default_risk_weight,
            Some((&constituent_id, index_decomposition_weight)),
        )?;
        Ok(Self::SingleNameConstituent {
            is_long,
            constituent_id,
            notional,
            mtm_pnl: market_value,
            lgd: 0.,
            default_risk_weight,
            index_decomposition_weight,
        })
    }
}

/// Individual Correlation Trading Portfolio (`CTP`) position (`MAR22.36–45`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpPosition<T: Real = f64> {
    pub position_id: String,
    /// Index bucket identifier (`>= 1`) under MAR22.40–41.
    pub bucket_id: u32,
    /// Identifier of the exact index family and series, or the bespoke
    /// pool. Exposures from different series cannot offset under MAR22.39.
    pub pool_id: String,
    /// Remaining contractual maturity in years (`> 0`); `w_mat = clamp(M, 0.25, 1.0)`.
    pub maturity_years: f64,
    pub instrument: FrtbCtpInstrumentKind<T>,
}

/// Portfolio specification for `MAR22.36–45` Correlation Trading Portfolio `DRC`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpDrcSpec<T: Real = f64> {
    pub positions: Vec<FrtbCtpPosition<T>>,
}

/// Position-level post-replication report for `CTP` `DRC`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpPositionReport<T: Real = f64> {
    pub position_id: String,
    pub bucket_id: u32,
    pub pool_id: String,
    pub is_long: bool,
    pub maturity_weight: f64,
    pub drc_fractional_weight: T,
    pub gross_maturity_scaled_jtd: T,
    pub net_maturity_scaled_jtd: T,
}

/// Bucket-level report for `CTP` `DRC` (`MAR22.44–45`, including signed `0.5` floored `drc_b`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpBucketReport<T: Real = f64> {
    pub bucket_id: u32,
    pub sum_long_jtd: T,
    pub sum_abs_short_jtd: T,
    pub weighted_long_jtd: T,
    pub weighted_short_jtd: T,
    /// Raw weighted net `N_b = WL_b - HBR_CTP * WS_b` (unfloored, signed).
    pub raw_weighted_net: T,
    /// Statutory `0.5` negative-bucket floored contribution `DRC_b = max(N_b, 0.5 * N_b)`.
    pub drc_b: T,
}

/// Portfolio report for `MAR22.36–45` Correlation Trading Portfolio `DRC`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpDrcReport<T: Real = f64> {
    pub positions: Vec<FrtbCtpPositionReport<T>>,
    pub buckets: Vec<FrtbCtpBucketReport<T>>,
    /// Single portfolio-wide hedge benefit ratio `HBR_CTP` (`MAR22.44`).
    pub portfolio_hbr: T,
    pub total_long_jtd: T,
    pub total_abs_short_jtd: T,
    pub total_drc: T,
    pub total_rwa: T,
}

/// Computes the checked Basel III `MAR22.36–45` Correlation Trading Portfolio (`CTP`) Default
/// Risk Charge, including identical/contiguous tranche synthesis, exhaustive `[0, 1]`
/// capital-structure index replication offsetting (`MAR22.39`), single portfolio-wide
/// `HBR_CTP`, and the statutory `0.5` negative-bucket floor (`MAR22.44–45`).
pub fn try_compute_frtb_ctp_drc<T: Real>(
    spec: &FrtbCtpDrcSpec<T>,
) -> Result<FrtbCtpDrcReport<T>, FrtbSecCtpError> {
    TapeScope::rollback_on_err(|| try_compute_frtb_ctp_drc_inner(spec))
}

fn try_compute_frtb_ctp_drc_inner<T: Real>(
    spec: &FrtbCtpDrcSpec<T>,
) -> Result<FrtbCtpDrcReport<T>, FrtbSecCtpError> {
    let mut seen_ids = BTreeSet::new();
    let n_pos = spec.positions.len();
    let mut is_long_vec = Vec::with_capacity(n_pos);
    let mut w_mats = Vec::with_capacity(n_pos);
    let mut drc_weights = Vec::with_capacity(n_pos);
    let mut eff_notionals = Vec::with_capacity(n_pos);
    let mut gross_scaled_jtds = Vec::with_capacity(n_pos);

    for pos in &spec.positions {
        if pos.position_id.trim().is_empty() || !seen_ids.insert(pos.position_id.as_str()) {
            return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                "duplicate or empty CTP position_id '{}'",
                pos.position_id
            )));
        }
        if pos.bucket_id == 0 {
            return Err(FrtbSecCtpError::InvalidBucketId(
                "CTP bucket_id must be >= 1".into(),
            ));
        }
        if pos.pool_id.trim().is_empty() {
            return Err(FrtbSecCtpError::InvalidSupervisoryParameter(
                "CTP pool_id cannot be empty".into(),
            ));
        }
        if !pos.maturity_years.is_finite() || pos.maturity_years <= 0.0 {
            return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                "invalid maturity_years on CTP position '{}'",
                pos.position_id
            )));
        }
        let w_mat = pos.maturity_years.clamp(0.25, 1.0);

        match &pos.instrument {
            FrtbCtpInstrumentKind::Tranche {
                is_long,
                attachment,
                detachment,
                pool_notional,
                market_value,
                approach,
            } => {
                if !pool_notional.all_lanes_finite() || !market_value.all_lanes_finite() {
                    return Err(FrtbSecCtpError::NonFiniteInput(format!(
                        "non-finite tranche notional/MV on '{}'",
                        pos.position_id
                    )));
                }
                if pool_notional.val() < 0.0 || market_value.val() < 0.0 {
                    return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                        "negative tranche notional/MV on '{}'",
                        pos.position_id
                    )));
                }
                if pool_notional.val() == 0.0 && market_value.val() > 0.0 {
                    return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                        "zero pool_notional with positive market_value on '{}'",
                        pos.position_id
                    )));
                }
                let rw =
                    compute_sec_tranche_risk_weight(*attachment, *detachment, T::one(), approach)?;
                is_long_vec.push(*is_long);
                w_mats.push(w_mat);
                drc_weights.push(rw.drc_fractional_weight);
                eff_notionals.push(*pool_notional * w_mat);
                gross_scaled_jtds.push(*market_value * w_mat);
            }
            FrtbCtpInstrumentKind::UntranchedIndex {
                is_long,
                index_notional: notional,
                mtm_pnl,
                lgd,
                default_risk_weight,
            }
            | FrtbCtpInstrumentKind::SingleNameConstituent {
                is_long,
                notional,
                mtm_pnl,
                lgd,
                default_risk_weight,
                ..
            } => {
                let constituent = match &pos.instrument {
                    FrtbCtpInstrumentKind::SingleNameConstituent {
                        constituent_id,
                        index_decomposition_weight,
                        ..
                    } => Some((constituent_id.as_str(), *index_decomposition_weight)),
                    _ => None,
                };
                validate_credit_hedge(
                    *notional,
                    *mtm_pnl,
                    *lgd,
                    *default_risk_weight,
                    constituent,
                )?;
                let raw_jtd = (*notional * *lgd + *mtm_pnl).max_val(T::zero());
                if !raw_jtd.all_lanes_finite() {
                    return Err(FrtbSecCtpError::NonFiniteInput(format!(
                        "non-finite gross JTD on '{}'",
                        pos.position_id
                    )));
                }
                is_long_vec.push(*is_long);
                w_mats.push(w_mat);
                drc_weights.push(T::from_f64(*default_risk_weight));
                eff_notionals.push(*notional * w_mat);
                gross_scaled_jtds.push(raw_jtd * w_mat);
            }
        }
    }

    // Group positions by `(bucket_id, pool_id)` for intra-pool tranche synthesis & [0, 1] index replication.
    let mut by_pool: BTreeMap<(u32, &str), Vec<usize>> = BTreeMap::new();
    for (idx, pos) in spec.positions.iter().enumerate() {
        by_pool
            .entry((pos.bucket_id, pos.pool_id.as_str()))
            .or_default()
            .push(idx);
    }

    let mut net_scaled_mag = gross_scaled_jtds.clone();

    for indices in by_pool.values() {
        let mut tranche_pos = Vec::new();
        let mut index_pos = Vec::new();
        let mut sn_by_name: BTreeMap<&str, (f64, Vec<usize>)> = BTreeMap::new();

        for &idx in indices {
            match &spec.positions[idx].instrument {
                FrtbCtpInstrumentKind::Tranche { .. } => tranche_pos.push(idx),
                FrtbCtpInstrumentKind::UntranchedIndex { .. } => index_pos.push(idx),
                FrtbCtpInstrumentKind::SingleNameConstituent {
                    constituent_id,
                    index_decomposition_weight,
                    ..
                } => {
                    let entry = sn_by_name
                        .entry(constituent_id.as_str())
                        .or_insert_with(|| (*index_decomposition_weight, Vec::new()));
                    if (entry.0 - *index_decomposition_weight).abs() > 1e-9 {
                        return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                            "conflicting index_decomposition_weight for constituent '{constituent_id}'"
                        )));
                    }
                    entry.1.push(idx);
                }
            }
        }

        // 1. Same-name single-name constituent offsetting.
        let mut sn_init_long: BTreeMap<&str, T> = BTreeMap::new();
        let mut sn_init_short: BTreeMap<&str, T> = BTreeMap::new();
        let mut sn_rem_long: BTreeMap<&str, T> = BTreeMap::new();
        let mut sn_rem_short: BTreeMap<&str, T> = BTreeMap::new();
        let direct = |positions: &[usize]| {
            let mut sides = [OrderedSum::default(); 2];
            for &i in positions {
                sides[usize::from(!is_long_vec[i])].add(eff_notionals[i]);
            }
            net_faces(sides)
        };
        for (&cid, (_, c_indices)) in &sn_by_name {
            let ([l, s], [rem_l, rem_s]) = direct(c_indices)?;
            sn_init_long.insert(cid, l);
            sn_init_short.insert(cid, s);
            sn_rem_long.insert(cid, rem_l);
            sn_rem_short.insert(cid, rem_s);
        }

        // 2. Untranched index direct offsetting (MAR22.39).
        let ([idx_init_long, idx_init_short], [mut idx_rem_long, mut idx_rem_short]) =
            direct(&index_pos)?;

        // Check if single-name constituents form a complete 100% decomposition (`sum w_c == 1`).
        let has_complete_sn = complete_constituents(&sn_by_name);

        let mut sn_rep_long = min_sn_replication_real(has_complete_sn, &sn_by_name, &sn_rem_long);
        let mut sn_rep_short = min_sn_replication_real(has_complete_sn, &sn_by_name, &sn_rem_short);

        // Offset complete single-name index replication against opposing untranched index (`MAR22.39`).
        offset_sn_rep_vs_index_real(
            &mut sn_rep_long,
            &mut idx_rem_short,
            &mut sn_rem_long,
            &sn_by_name,
        );
        offset_sn_rep_vs_index_real(
            &mut sn_rep_short,
            &mut idx_rem_long,
            &mut sn_rem_short,
            &sn_by_name,
        );

        // 3. Tranche identical & contiguous synthesis (`MAR22.39`) + `[0, 1]` index replication (`MAR22.39`).
        if !tranche_pos.is_empty() {
            let graph =
                SliceGraph::new(tranche_pos.iter().map(
                    |&idx| match &spec.positions[idx].instrument {
                        FrtbCtpInstrumentKind::Tranche {
                            attachment,
                            detachment,
                            ..
                        } => (attachment.val(), detachment.val()),
                        _ => unreachable!(),
                    },
                ));

            let mut slices =
                SliceNotionals::new(&graph, &tranche_pos, |i| (is_long_vec[i], eff_notionals[i]))?;

            // Exhaustive `[0, 1]` capital-structure index replication (`MAR22.39`).
            if graph.full_pool {
                // Long `[0, 1]` tranche partition vs opposing short untranched index + short complete SN.
                offset_full_partition_real(
                    &graph,
                    &mut slices.long,
                    &mut idx_rem_short,
                    &mut sn_rep_short,
                    &mut sn_rem_short,
                    &sn_by_name,
                    has_complete_sn,
                );
                // Short `[0, 1]` tranche partition vs opposing long untranched index + long complete SN.
                offset_full_partition_real(
                    &graph,
                    &mut slices.short,
                    &mut idx_rem_long,
                    &mut sn_rep_long,
                    &mut sn_rem_long,
                    &sn_by_name,
                    has_complete_sn,
                );
            }

            for (&i, &edge) in tranche_pos.iter().zip(&graph.edge_for_position) {
                net_scaled_mag[i] = slices.allocate(edge, is_long_vec[i], gross_scaled_jtds[i]);
            }
        }

        // Scale untranched index JTDs proportionally to remaining unhedged index notional.
        for &idx in &index_pos {
            let (rem, init) = if is_long_vec[idx] {
                (idx_rem_long, idx_init_long)
            } else {
                (idx_rem_short, idx_init_short)
            };
            net_scaled_mag[idx] = scale_proportional_jtd(gross_scaled_jtds[idx], rem, init);
        }

        // Scale single-name constituent JTDs proportionally to remaining unhedged notional.
        for (&cid, (_, c_indices)) in &sn_by_name {
            for &idx in c_indices {
                let (rem, init) = if is_long_vec[idx] {
                    (sn_rem_long[cid], sn_init_long[cid])
                } else {
                    (sn_rem_short[cid], sn_init_short[cid])
                };
                net_scaled_mag[idx] = scale_proportional_jtd(gross_scaled_jtds[idx], rem, init);
            }
        }
    }

    // Aggregate across buckets and portfolio-wide `HBR_CTP` (`MAR22.44-45`).
    let mut pos_reports = Vec::with_capacity(n_pos);
    let mut bucket_acc: BTreeMap<_, JtdTotals<T>> = BTreeMap::new();
    let mut portfolio = [OrderedSum::default(); 2];

    for (idx, pos) in spec.positions.iter().enumerate() {
        let is_long = is_long_vec[idx];
        let gross_signed = if is_long {
            gross_scaled_jtds[idx]
        } else if gross_scaled_jtds[idx].val() > 0.0 {
            -gross_scaled_jtds[idx]
        } else {
            T::zero()
        };
        let net_mag = net_scaled_mag[idx];
        let net_signed = if is_long {
            net_mag
        } else if net_mag.val() > 0.0 {
            -net_mag
        } else {
            T::zero()
        };
        let rw = drc_weights[idx];
        bucket_acc
            .entry(pos.bucket_id)
            .or_default()
            .add(is_long, net_mag, rw);
        portfolio[usize::from(!is_long)].add(net_mag);
        pos_reports.push(FrtbCtpPositionReport {
            position_id: pos.position_id.clone(),
            bucket_id: pos.bucket_id,
            pool_id: pos.pool_id.clone(),
            is_long,
            maturity_weight: w_mats[idx],
            drc_fractional_weight: rw,
            gross_maturity_scaled_jtd: gross_signed,
            net_maturity_scaled_jtd: net_signed,
        });
    }

    let [total_long_jtd, total_abs_short_jtd] = portfolio.map(|s| s.value());
    let portfolio_hbr = hedge_benefit_ratio(total_long_jtd, total_abs_short_jtd);
    if !total_long_jtd.all_lanes_finite()
        || !total_abs_short_jtd.all_lanes_finite()
        || !portfolio_hbr.all_lanes_finite()
    {
        return Err(FrtbSecCtpError::NonFiniteInput(
            "non-finite CTP portfolio JTD or HBR".into(),
        ));
    }

    let mut bucket_reports = Vec::with_capacity(bucket_acc.len());
    let mut sum_drc_b = T::zero();
    let portfolio_totals = (bucket_acc.len() > 1).then_some(&portfolio);
    for (bucket_id, totals) in bucket_acc {
        let [sum_l, sum_s] = totals.amounts();
        let [wl, ws] = totals.weighted;
        let n_b = totals.net(
            portfolio_hbr,
            portfolio_totals,
            pos_reports
                .iter()
                .zip(&net_scaled_mag)
                .filter(|(p, _)| p.bucket_id == bucket_id)
                .map(|(p, &n)| (p.is_long, n, p.drc_fractional_weight)),
        );
        if ![sum_l, sum_s, wl, ws, n_b]
            .iter()
            .all(Real::all_lanes_finite)
        {
            return Err(FrtbSecCtpError::NonFiniteInput(
                "securitisation bucket totals".into(),
            ));
        }
        let drc_b = if n_b.val() >= 0.0 { n_b } else { n_b * 0.5 };
        sum_drc_b += drc_b;
        bucket_reports.push(FrtbCtpBucketReport {
            bucket_id,
            sum_long_jtd: sum_l,
            sum_abs_short_jtd: sum_s,
            weighted_long_jtd: wl,
            weighted_short_jtd: ws,
            raw_weighted_net: n_b,
            drc_b,
        });
    }

    let total_drc = sum_drc_b.max_val(T::zero());
    let total_rwa = total_drc * 12.5;
    if !total_drc.all_lanes_finite() || !total_rwa.all_lanes_finite() {
        return Err(FrtbSecCtpError::NonFiniteInput(
            "non-finite CTP total DRC".into(),
        ));
    }

    Ok(FrtbCtpDrcReport {
        positions: pos_reports,
        buckets: bucket_reports,
        portfolio_hbr,
        total_long_jtd,
        total_abs_short_jtd,
        total_drc,
        total_rwa,
    })
}

// ============================================================================
// 4. MAR21.58-71 Securitization SbM (CsrSecCtp & CsrSecNonCtp)
// ============================================================================

/// Securitization credit spread risk classes under `MAR21.58–71`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FrtbSecSbmRiskClass {
    /// `MAR21.58–61`: Correlation Trading Portfolio (`Buckets 1..=15` sector IG/HY + `Bucket 16` Other).
    CsrSecCtp,
    /// `MAR21.62–71`: Securitizations Non-CTP (`Buckets 1..=24` with `gamma_bc = 0` + `Bucket 25` Other).
    CsrSecNonCtp,
}

impl FrtbSecSbmRiskClass {
    /// Maximum valid bucket ID (`16` for `CsrSecCtp`, `25` for `CsrSecNonCtp`).
    #[inline]
    pub const fn max_bucket_id(self) -> u8 {
        match self {
            Self::CsrSecCtp => 16,
            Self::CsrSecNonCtp => 25,
        }
    }

    /// The `Other` sector aggregates absolute weighted sensitivities within the bucket.
    /// CTP bucket 16 has zero cross-correlations. Non-CTP bucket 25 is added separately.
    #[inline]
    pub const fn other_bucket_id(self) -> u8 {
        self.max_bucket_id()
    }
}

/// Credit spread factors under MAR21.60 and .68. Tranche endpoints are
/// fractions of one common pool notional. Use `[0, 1]` for an untranched index.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSecSbmFactorMeta {
    pub tranche_attachment: f64,
    pub tranche_detachment: f64,
    /// CTP reference name or index, or the underlying pool identifier for non-CTP.
    pub name_id: String,
    pub tenor_years: f64,
    /// Curve basis, for example bond or CDS.
    pub curve_id: String,
}

/// MAR21.60 uses the name, tenor and basis of the CTP sensitivity.
/// The first argument is retained for compatibility. Tranche overlap applies only to non-CTP.
#[inline]
pub fn csr_sec_ctp_intra_correlation(
    _same_tranche: bool,
    same_name: bool,
    same_tenor: bool,
    same_curve: bool,
) -> f64 {
    let r_name = if same_name { 1.0 } else { 0.35 };
    let r_tenor = if same_tenor { 1.0 } else { 0.65 };
    let r_basis = if same_curve { 1.0 } else { 0.99 };
    r_name * r_tenor * r_basis
}

/// Statutory `MAR21.68` intra-bucket correlation for `CsrSecNonCtp`:
/// `rho_kl = rho_tranche * rho_tenor * rho_basis`.
#[inline]
pub fn csr_sec_non_ctp_intra_correlation(
    same_tranche: bool,
    same_tenor: bool,
    same_curve: bool,
) -> f64 {
    let r_tranche = if same_tranche { 1.0 } else { 0.40 };
    let r_tenor = if same_tenor { 1.0 } else { 0.80 };
    let r_basis = if same_curve { 1.0 } else { 0.999 };
    r_tranche * r_tenor * r_basis
}

fn tranche_overlap_exceeds_80_percent(a: &FrtbSecSbmFactorMeta, b: &FrtbSecSbmFactorMeta) -> bool {
    let lo = a.tranche_attachment.max(b.tranche_attachment);
    let hi = a.tranche_detachment.min(b.tranche_detachment);
    let width = (a.tranche_detachment - a.tranche_attachment)
        .max(b.tranche_detachment - b.tranche_attachment);
    let gap = 5. * (hi - lo) - 4. * width;
    // Endpoints lie in [0,1]. Near a possible rounding contact repeat
    // the strict comparison in decimal units, retaining off-grid quotes.
    if gap.abs() > 16. * f64::EPSILON {
        return gap > 0.;
    }
    use crate::capital_buffers::rate_units;
    let common = (rate_units(hi) - rate_units(lo)) * 5.;
    [a, b].into_iter().all(|f| {
        let width = rate_units(f.tranche_detachment) - rate_units(f.tranche_attachment);
        (common - width * 4.).hi > 0.
    })
}

fn sec_factor_correlation(
    risk_class: FrtbSecSbmRiskClass,
    a: &FrtbSecSbmFactorMeta,
    b: &FrtbSecSbmFactorMeta,
    curvature: bool,
) -> f64 {
    let same_name = a.name_id == b.name_id;
    // Parallel curvature shocks ignore tenor and bond-CDS basis (MAR21.100).
    let same_tenor = curvature || a.tenor_years == b.tenor_years;
    let same_curve = curvature || a.curve_id == b.curve_id;
    match risk_class {
        FrtbSecSbmRiskClass::CsrSecCtp => {
            csr_sec_ctp_intra_correlation(false, same_name, same_tenor, same_curve)
        }
        FrtbSecSbmRiskClass::CsrSecNonCtp => csr_sec_non_ctp_intra_correlation(
            same_name && tranche_overlap_exceeds_80_percent(a, b),
            same_tenor,
            same_curve,
        ),
    }
}

/// Build delta correlations for prevalidated factors. Two non-CTP tranches
/// match when their common notional exceeds 80% of each tranche in the same pool.
/// This relation need not be transitive, so the resulting matrix can be indefinite.
/// Use [`try_compute_frtb_sec_sbm_with_factors`] to price directly from metadata.
pub fn build_csr_sec_intra_corr_matrix(
    risk_class: FrtbSecSbmRiskClass,
    factors: &[FrtbSecSbmFactorMeta],
) -> Vec<Vec<f64>> {
    let n = factors.len();
    let mut mat = vec![vec![0.0; n]; n];
    for i in 0..n {
        mat[i][i] = 1.0;
        for j in (i + 1)..n {
            let rho = sec_factor_correlation(risk_class, &factors[i], &factors[j], false);
            mat[i][j] = rho;
            mat[j][i] = rho;
        }
    }
    mat
}

/// Statutory `MAR21.59` Delta risk weight for `CsrSecCtp` buckets `1..=16`.
pub const fn csr_sec_ctp_default_risk_weight(bucket_id: u8) -> Result<f64, &'static str> {
    match bucket_id {
        1 | 2 | 5 => Ok(0.04),
        3 => Ok(0.08),
        4 => Ok(0.05),
        6 => Ok(0.03),
        7 => Ok(0.02),
        8 => Ok(0.06),
        9 | 10 | 16 => Ok(0.13),
        11 => Ok(0.16),
        12 => Ok(0.10),
        13..=15 => Ok(0.12),
        _ => Err("CsrSecCtp bucket_id must lie in 1..=16"),
    }
}

/// Statutory `MAR21.64` Delta risk weight for `CsrSecNonCtp` buckets `1..=25`.
pub const fn csr_sec_non_ctp_default_risk_weight(bucket_id: u8) -> Result<f64, &'static str> {
    const SR_IG: [f64; 8] = [0.009, 0.015, 0.020, 0.020, 0.008, 0.012, 0.012, 0.014];
    match bucket_id {
        1..=8 => Ok(SR_IG[(bucket_id - 1) as usize]),
        9..=16 => Ok(SR_IG[(bucket_id - 9) as usize] * 1.25),
        17..=24 => Ok(SR_IG[(bucket_id - 17) as usize] * 1.75),
        25 => Ok(0.035),
        _ => Err("CsrSecNonCtp bucket_id must lie in 1..=25"),
    }
}

/// MAR21.61 and .57 baseline CTP correlation. Bucket 16 has zero
/// correlation with every other bucket.
pub const fn csr_sec_ctp_default_inter_bucket_corr(b: u8, c: u8) -> f64 {
    if b == c {
        return 1.0;
    }
    if b == 0 || c == 0 || b >= 16 || c >= 16 {
        return 0.0;
    }
    let is_ig_b = b <= 8;
    let is_ig_c = c <= 8;
    let rating_factor = if is_ig_b == is_ig_c { 1.0 } else { 0.5 };
    let sec_b = if b <= 8 {
        (b - 1) as usize
    } else {
        (b - 9) as usize
    };
    let sec_c = if c <= 8 {
        (c - 1) as usize
    } else {
        (c - 9) as usize
    };
    // MAR21.57 Table 5 sector correlations across sectors 1..=8 (`0..=7` zero-based).
    const SECTOR_CORR: [[f64; 8]; 8] = [
        [1.00, 0.75, 0.10, 0.20, 0.25, 0.20, 0.15, 0.10],
        [0.75, 1.00, 0.05, 0.15, 0.20, 0.15, 0.10, 0.10],
        [0.10, 0.05, 1.00, 0.05, 0.15, 0.20, 0.05, 0.20],
        [0.20, 0.15, 0.05, 1.00, 0.20, 0.25, 0.05, 0.05],
        [0.25, 0.20, 0.15, 0.20, 1.00, 0.25, 0.05, 0.15],
        [0.20, 0.15, 0.20, 0.25, 0.25, 1.00, 0.05, 0.20],
        [0.15, 0.10, 0.05, 0.05, 0.05, 0.05, 1.00, 0.05],
        [0.10, 0.10, 0.20, 0.05, 0.15, 0.20, 0.05, 1.00],
    ];
    rating_factor * SECTOR_CORR[sec_b][sec_c]
}

/// Sensitivity bucket input for `MAR21.58–71` Securitization `SbM`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSecSbmBucket<T: Real = f64> {
    pub bucket_id: u8,
    pub delta_sensitivities: Vec<T>,
    pub delta_risk_weights: Vec<f64>,
    pub vega_sensitivities: Vec<T>,
    pub vega_risk_weights: Vec<f64>,
    pub curvature_up_pnl: Vec<T>,
    pub curvature_down_pnl: Vec<T>,
    pub curvature_shock_weights: Vec<f64>,
    /// Baseline PSD delta matrix, also used for curvature unless the caller
    /// provides [`try_compute_frtb_sec_sbm_with_curvature_correlations`]
    /// with distinct unsquared baselines. May be empty for the `Other` bucket.
    /// Leave empty when using [`try_compute_frtb_sec_sbm_with_factors`].
    pub intra_bucket_corr: Vec<Vec<f64>>,
    /// Optional separate Vega intra-bucket correlation matrix (`m x m` PSD); if `None`,
    /// reuses `intra_bucket_corr` when `m == n` or `[[1.0]]` when `m == 1`.
    pub vega_intra_bucket_corr: Option<Vec<Vec<f64>>>,
}

/// Portfolio specification for `MAR21.58–71` Securitization `SbM` (`CsrSecCtp` or `CsrSecNonCtp`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSecSbmSpec<T: Real = f64> {
    pub risk_class: FrtbSecSbmRiskClass,
    pub buckets: Vec<FrtbSecSbmBucket<T>>,
    /// Optional custom inter-bucket correlations `(bucket_b, bucket_c, gamma_bc)` for `CsrSecCtp`
    /// buckets `1..=15`. When `None`, statutory [`csr_sec_ctp_default_inter_bucket_corr`] is used
    /// for `CsrSecCtp` and `0.0` is enforced for `CsrSecNonCtp` (`MAR21.70`).
    pub custom_inter_bucket_corr: Option<Vec<(u8, u8, f64)>>,
}

/// Scenario-level (`Low`, `Medium`, `High`) Delta, Vega, Curvature, and total `SbM` charges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrtbSecSbmScenarioBreakdown<T: Real = f64> {
    pub delta: T,
    pub vega: T,
    pub curvature: T,
    pub total: T,
}

/// Output report for `MAR21.58–71` Securitization `SbM`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrtbSecSbmReport<T: Real = f64> {
    pub risk_class: FrtbSecSbmRiskClass,
    pub low: FrtbSecSbmScenarioBreakdown<T>,
    pub medium: FrtbSecSbmScenarioBreakdown<T>,
    pub high: FrtbSecSbmScenarioBreakdown<T>,
    /// Governing `SbM` capital charge `max(low.total, medium.total, high.total)` (`MAR21.6`).
    pub charge: T,
    pub rwa: T,
}

fn validate_psd_corr(
    matrix: &[Vec<f64>],
    expected_n: usize,
    label: &str,
) -> Result<(), FrtbSecCtpError> {
    if matrix.len() != expected_n || matrix.iter().any(|r| r.len() != expected_n) {
        return Err(FrtbSecCtpError::DimensionMismatch(format!(
            "{label}: expected {expected_n}x{expected_n} correlation matrix, got {} rows",
            matrix.len()
        )));
    }
    crate::frtb::psd_symmetric(matrix, label).map_err(|e| match e {
        crate::frtb::FrtbSaError::InvalidDimension(msg) => FrtbSecCtpError::DimensionMismatch(msg),
        _ => FrtbSecCtpError::InvalidCorrelationMatrix(e.to_string()),
    })
}

#[derive(Clone, Copy)]
enum SecCorrelations<'a> {
    Matrices {
        curvature: Option<&'a [Vec<Vec<f64>>]>,
    },
    Factors(&'a [Vec<FrtbSecSbmFactorMeta>]),
}

fn validate_sec_sbm_spec<T: Real>(
    spec: &FrtbSecSbmSpec<T>,
    correlations: SecCorrelations<'_>,
) -> Result<Vec<Vec<f64>>, FrtbSecCtpError> {
    let max_b = spec.risk_class.max_bucket_id();
    let other_b = spec.risk_class.other_bucket_id();
    let mut seen_buckets = BTreeSet::new();

    let nb = spec.buckets.len();
    match correlations {
        SecCorrelations::Factors(factors) if factors.len() != nb => {
            return Err(FrtbSecCtpError::DimensionMismatch(
                "expected one factor list per bucket".into(),
            ));
        }
        SecCorrelations::Matrices {
            curvature: Some(matrices),
        } if matrices.len() != nb => {
            return Err(FrtbSecCtpError::DimensionMismatch(
                "expected one curvature matrix per bucket".into(),
            ));
        }
        _ => {}
    }
    for (index, b) in spec.buckets.iter().enumerate() {
        if b.bucket_id == 0 || b.bucket_id > max_b {
            return Err(FrtbSecCtpError::InvalidBucketId(format!(
                "{:?} bucket_id must lie in 1..={max_b}, got {}",
                spec.risk_class, b.bucket_id
            )));
        }
        if !seen_buckets.insert(b.bucket_id) {
            return Err(FrtbSecCtpError::InvalidBucketId(format!(
                "duplicate bucket_id {}",
                b.bucket_id
            )));
        }

        let n = b.delta_sensitivities.len();
        if b.delta_risk_weights.len() != n {
            return Err(FrtbSecCtpError::DimensionMismatch(format!(
                "bucket {} delta_sensitivities ({n}) != delta_risk_weights ({})",
                b.bucket_id,
                b.delta_risk_weights.len()
            )));
        }
        let m = b.vega_sensitivities.len();
        if b.vega_risk_weights.len() != m {
            return Err(FrtbSecCtpError::DimensionMismatch(format!(
                "bucket {} vega_sensitivities ({m}) != vega_risk_weights ({})",
                b.bucket_id,
                b.vega_risk_weights.len()
            )));
        }
        let has_curv = !b.curvature_up_pnl.is_empty()
            || !b.curvature_down_pnl.is_empty()
            || !b.curvature_shock_weights.is_empty();
        if has_curv
            && (b.curvature_up_pnl.len() != n
                || b.curvature_down_pnl.len() != n
                || b.curvature_shock_weights.len() != n)
        {
            return Err(FrtbSecCtpError::DimensionMismatch(format!(
                "bucket {} curvature vectors must either all be empty or match delta length {n}",
                b.bucket_id
            )));
        }

        if b.delta_sensitivities.iter().any(|x| !x.all_lanes_finite())
            || b.vega_sensitivities.iter().any(|x| !x.all_lanes_finite())
            || b.curvature_up_pnl.iter().any(|x| !x.all_lanes_finite())
            || b.curvature_down_pnl.iter().any(|x| !x.all_lanes_finite())
        {
            return Err(FrtbSecCtpError::NonFiniteInput(format!(
                "non-finite sensitivities or PnLs in bucket {}",
                b.bucket_id
            )));
        }
        for (w_label, weights) in [
            ("delta_risk_weights", &b.delta_risk_weights),
            ("vega_risk_weights", &b.vega_risk_weights),
            ("curvature_shock_weights", &b.curvature_shock_weights),
        ] {
            if weights.iter().any(|&w| !w.is_finite() || w < 0.0) {
                return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                    "bucket {} {w_label} must be finite and non-negative",
                    b.bucket_id
                )));
            }
        }

        let other = b.bucket_id == other_b;
        match correlations {
            SecCorrelations::Matrices { curvature } => {
                if !other || !b.intra_bucket_corr.is_empty() {
                    validate_psd_corr(
                        &b.intra_bucket_corr,
                        n,
                        &format!("bucket {} intra_bucket_corr", b.bucket_id),
                    )?;
                }
                if let Some(matrices) = curvature
                    && ((!other && has_curv) || !matrices[index].is_empty())
                {
                    validate_psd_corr(
                        &matrices[index],
                        n,
                        &format!("bucket {} curvature correlation", b.bucket_id),
                    )?;
                }
            }
            SecCorrelations::Factors(factors) => {
                if !b.intra_bucket_corr.is_empty() {
                    return Err(FrtbSecCtpError::InvalidCorrelationMatrix(
                        "cannot supply both delta correlations and factor metadata".into(),
                    ));
                }
                if factors[index].len() != if other { 0 } else { n } {
                    return Err(FrtbSecCtpError::DimensionMismatch(format!(
                        "unexpected number of delta factors in bucket {}",
                        b.bucket_id
                    )));
                }
                for f in &factors[index] {
                    if !f.tranche_attachment.is_finite()
                        || !f.tranche_detachment.is_finite()
                        || !f.tenor_years.is_finite()
                    {
                        return Err(FrtbSecCtpError::NonFiniteInput("non-finite factor".into()));
                    }
                    validate_tranche_bounds(f.tranche_attachment, f.tranche_detachment)?;
                    if f.name_id.trim().is_empty()
                        || f.curve_id.trim().is_empty()
                        || !matches!(f.tenor_years, 0.5 | 1.0 | 3.0 | 5.0 | 10.0)
                    {
                        return Err(FrtbSecCtpError::InvalidSupervisoryParameter(
                            "expected non-empty factor identifiers and a MAR21.9–10 tenor".into(),
                        ));
                    }
                }
            }
        }
        if let Some(vc) = &b.vega_intra_bucket_corr {
            if !other || !vc.is_empty() {
                validate_psd_corr(
                    vc,
                    m,
                    &format!("bucket {} vega_intra_bucket_corr", b.bucket_id),
                )?;
            }
        } else if !other && m > 1 && m != b.intra_bucket_corr.len() {
            return Err(FrtbSecCtpError::DimensionMismatch(format!(
                "bucket {} requires a {m}x{m} vega_intra_bucket_corr",
                b.bucket_id
            )));
        }
    }

    // Keep input order. CTP bucket 16 participates with zero cross-correlations.
    let mut inter_mat = vec![vec![0.0; nb]; nb];
    for (u, row) in inter_mat.iter_mut().enumerate() {
        row[u] = 1.0;
    }

    match (&spec.risk_class, &spec.custom_inter_bucket_corr) {
        (FrtbSecSbmRiskClass::CsrSecNonCtp, Some(entries)) => {
            for &(l, r, g) in entries {
                if !g.is_finite() || g.abs() > 1e-12 {
                    return Err(FrtbSecCtpError::InvalidCorrelationMatrix(
                        "MAR21.70 requires gamma_bc = 0 across all CsrSecNonCtp buckets".into(),
                    ));
                }
                if l == 0 || l > max_b || r == 0 || r > max_b {
                    return Err(FrtbSecCtpError::InvalidBucketId(
                        "inter-bucket correlation references out-of-range bucket".into(),
                    ));
                }
            }
        }
        (FrtbSecSbmRiskClass::CsrSecNonCtp, None) => {}
        (FrtbSecSbmRiskClass::CsrSecCtp, None) => {
            for u in 0..nb {
                for v in (u + 1)..nb {
                    let g = csr_sec_ctp_default_inter_bucket_corr(
                        spec.buckets[u].bucket_id,
                        spec.buckets[v].bucket_id,
                    );
                    inter_mat[u][v] = g;
                    inter_mat[v][u] = g;
                }
            }
        }
        (FrtbSecSbmRiskClass::CsrSecCtp, Some(entries)) => {
            let mut pair_map: BTreeMap<(u8, u8), f64> = BTreeMap::new();
            for &(l, r, g) in entries {
                if l == 0 || l >= other_b || r == 0 || r >= other_b {
                    return Err(FrtbSecCtpError::InvalidBucketId(format!(
                        "CsrSecCtp inter-bucket correlation buckets must lie in 1..=15, got ({l},{r})"
                    )));
                }
                if !g.is_finite() || !(-1.0..=1.0).contains(&g) {
                    return Err(FrtbSecCtpError::InvalidCorrelationMatrix(
                        "inter-bucket gamma out of [-1, 1]".into(),
                    ));
                }
                if l == r {
                    if (g - 1.0).abs() > 1e-10 {
                        return Err(FrtbSecCtpError::InvalidCorrelationMatrix(
                            "inter-bucket diagonal must equal 1.0".into(),
                        ));
                    }
                    continue;
                }
                let key = (l.min(r), l.max(r));
                if let Some(&prev) = pair_map.get(&key) {
                    if (prev - g).abs() > 1e-10 {
                        return Err(FrtbSecCtpError::InvalidCorrelationMatrix(
                            "conflicting asymmetric inter-bucket correlation".into(),
                        ));
                    }
                } else {
                    pair_map.insert(key, g);
                }
            }
            for u in 0..nb {
                for v in (u + 1)..nb {
                    let bu = spec.buckets[u].bucket_id;
                    let bv = spec.buckets[v].bucket_id;
                    let key = (bu.min(bv), bu.max(bv));
                    let g = pair_map.get(&key).copied().unwrap_or(0.0);
                    inter_mat[u][v] = g;
                    inter_mat[v][u] = g;
                }
            }
            if nb > 0 {
                validate_psd_corr(&inter_mat, nb, "CsrSecCtp inter_bucket_corr")?;
            }
        }
    }

    Ok(inter_mat)
}

fn eval_within_bucket_linear<T: Real>(
    sens: &[T],
    weights: &[f64],
    corr: impl Fn(usize, usize) -> f64,
    scale: f64,
    other: bool,
) -> (T, T) {
    if sens.is_empty() {
        return (T::zero(), T::zero());
    }
    let weighted = sens.iter().zip(weights).map(|(&s, &rw)| s * rw);
    if other {
        return (weighted.fold(T::zero(), |a, x| a + x.abs()), T::zero());
    }
    let ws: Vec<T> = weighted.collect();
    let s_b = crate::sa_cva::net_sensitivities(ws.iter().copied());
    let k = fixed_sbm_root(
        SbmInputs::Weighted(&ws),
        SbmReduction::Upper,
        scale,
        corr,
        &mut SbmFlags::default(),
    );
    (k, s_b)
}

fn eval_within_bucket_curvature<T: Real>(
    b: &FrtbSecSbmBucket<T>,
    corr: impl Fn(usize, usize) -> f64,
    scale: f64,
    other: bool,
) -> (T, T) {
    if b.curvature_up_pnl.is_empty() {
        return (T::zero(), T::zero());
    }
    let n = b.delta_sensitivities.len();
    let mut up = Vec::with_capacity(n);
    let mut down = Vec::with_capacity(n);
    for i in 0..n {
        let change = b.delta_sensitivities[i] * b.curvature_shock_weights[i];
        up.push(-b.curvature_up_pnl[i] + change);
        down.push(-b.curvature_down_pnl[i] - change);
    }
    let charge = |cvr: &[T]| {
        if other {
            cvr.iter().fold(T::zero(), |a, &x| a + x.max_val(T::zero()))
        } else {
            fixed_sbm_root(
                SbmInputs::Curvature(cvr),
                SbmReduction::Upper,
                scale,
                &corr,
                &mut SbmFlags::default(),
            )
        }
    };
    let (k, sum) = select_curvature((charge(&up), &up), (charge(&down), &down));
    (k, if other { T::zero() } else { sum })
}

fn eval_sec_sbm_scenario<T: Real>(
    spec: &FrtbSecSbmSpec<T>,
    inter_mat: &[Vec<f64>],
    correlations: SecCorrelations<'_>,
    scale: f64,
) -> Result<FrtbSecSbmScenarioBreakdown<T>, FrtbSecCtpError> {
    let mut delta_rows = Vec::new();
    let mut vega_rows = Vec::new();
    let mut curv_rows = Vec::new();
    let mut residual = (T::zero(), T::zero(), T::zero());

    for (index, b) in spec.buckets.iter().enumerate() {
        let other = b.bucket_id == spec.risk_class.other_bucket_id();
        let baseline = |i: usize, j: usize, is_curvature| match correlations {
            SecCorrelations::Factors(factors) => {
                let fs = &factors[index];
                sec_factor_correlation(spec.risk_class, &fs[i], &fs[j], is_curvature)
            }
            SecCorrelations::Matrices {
                curvature: Some(matrices),
            } if is_curvature => matrices[index][i][j],
            SecCorrelations::Matrices { .. } => b.intra_bucket_corr[i][j],
        };
        let delta = eval_within_bucket_linear(
            &b.delta_sensitivities,
            &b.delta_risk_weights,
            |i, j| baseline(i, j, false),
            scale,
            other,
        );
        let vega_corr = b
            .vega_intra_bucket_corr
            .as_deref()
            .unwrap_or(&b.intra_bucket_corr);
        let vega = eval_within_bucket_linear(
            &b.vega_sensitivities,
            &b.vega_risk_weights,
            |i, j| vega_corr[i][j],
            scale,
            other,
        );
        let curvature = eval_within_bucket_curvature(b, |i, j| baseline(i, j, true), scale, other);
        if other && spec.risk_class == FrtbSecSbmRiskClass::CsrSecNonCtp {
            residual = (delta.0, vega.0, curvature.0);
        } else {
            // MAR21.57 and .61 include K16² before the sign test in MAR21.4(5).
            delta_rows.push(delta);
            vega_rows.push(vega);
            curv_rows.push(curvature);
        }
    }

    let order = match spec.risk_class {
        FrtbSecSbmRiskClass::CsrSecCtp => SbmReduction::Upper,
        FrtbSecSbmRiskClass::CsrSecNonCtp => SbmReduction::Diagonal,
    };
    let mut flags = SbmFlags::default();
    let mut aggregate = |rows: &[(T, T)], curvature| {
        fixed_sbm_root(
            SbmInputs::Buckets(rows, curvature),
            order,
            scale,
            |i, j| inter_mat[i][j],
            &mut flags,
        )
    };
    let delta = aggregate(&delta_rows, false) + residual.0;
    let vega = aggregate(&vega_rows, false) + residual.1;
    let curvature = aggregate(&curv_rows, true) + residual.2;
    if flags.negative_after_cap {
        return Err(FrtbSecCtpError::InvalidCorrelationMatrix(
            NEGATIVE_CAPPED_SBM.into(),
        ));
    }
    let total = delta + vega + curvature;

    Ok(FrtbSecSbmScenarioBreakdown {
        delta,
        vega,
        curvature,
        total,
    })
}

/// Evaluates the checked Basel III `MAR21.58–71` Securitization `SbM` charge (`CsrSecCtp`
/// or `CsrSecNonCtp`) across `Low`, `Medium`, and `High` correlation scenarios.
pub fn try_compute_frtb_sec_sbm<T: Real>(
    spec: &FrtbSecSbmSpec<T>,
) -> Result<FrtbSecSbmReport<T>, FrtbSecCtpError> {
    TapeScope::rollback_on_err(|| {
        try_compute_frtb_sec_sbm_inner(spec, SecCorrelations::Matrices { curvature: None })
    })
}

/// Derive MAR21 delta and curvature correlations from factors in bucket
/// and delta order. Provide an empty list for the Other bucket and leave
/// all `intra_bucket_corr` matrices empty. Use mapped 0.5, 1, 3, 5 or 10
/// year tenors. Supply risk weights, parallel curvature P&L and any
/// multi-factor vega matrix separately.
///
/// The MAR21.68 overlap rule can give indefinite matrices. MAR21.4(4)
/// floors the quadratic form at zero. User-supplied matrices in
/// [`try_compute_frtb_sec_sbm`] still require positive semidefiniteness.
pub fn try_compute_frtb_sec_sbm_with_factors<T: Real>(
    spec: &FrtbSecSbmSpec<T>,
    factors: &[Vec<FrtbSecSbmFactorMeta>],
) -> Result<FrtbSecSbmReport<T>, FrtbSecCtpError> {
    TapeScope::rollback_on_err(|| {
        try_compute_frtb_sec_sbm_inner(spec, SecCorrelations::Factors(factors))
    })
}

/// Compute delta, vega and curvature together using separate curvature
/// baselines. Supply one unsquared matrix per bucket in the same order as
/// `spec.buckets`. A bucket without curvature or an `Other` bucket may use
/// an empty matrix. For CTP parallel shocks MAR21.100 uses name correlations
/// without the tenor and basis adjustments used by delta. The engine
/// squares these entries before applying the three correlation scenarios.
pub fn try_compute_frtb_sec_sbm_with_curvature_correlations<T: Real>(
    spec: &FrtbSecSbmSpec<T>,
    curvature_correlations: &[Vec<Vec<f64>>],
) -> Result<FrtbSecSbmReport<T>, FrtbSecCtpError> {
    TapeScope::rollback_on_err(|| {
        try_compute_frtb_sec_sbm_inner(
            spec,
            SecCorrelations::Matrices {
                curvature: Some(curvature_correlations),
            },
        )
    })
}

fn try_compute_frtb_sec_sbm_inner<T: Real>(
    spec: &FrtbSecSbmSpec<T>,
    correlations: SecCorrelations<'_>,
) -> Result<FrtbSecSbmReport<T>, FrtbSecCtpError> {
    let inter_mat = validate_sec_sbm_spec(spec, correlations)?;
    let low = eval_sec_sbm_scenario(spec, &inter_mat, correlations, 0.75)?;
    let medium = eval_sec_sbm_scenario(spec, &inter_mat, correlations, 1.0)?;
    let high = eval_sec_sbm_scenario(spec, &inter_mat, correlations, 1.25)?;

    for sc in [&low, &medium, &high] {
        if !sc.delta.all_lanes_finite()
            || !sc.vega.all_lanes_finite()
            || !sc.curvature.all_lanes_finite()
            || !sc.total.all_lanes_finite()
        {
            return Err(FrtbSecCtpError::NonFiniteInput(
                "non-finite SbM scenario output".into(),
            ));
        }
    }

    let charge = if low.total.val() >= medium.total.val() && low.total.val() >= high.total.val() {
        low.total
    } else if medium.total.val() >= high.total.val() {
        medium.total
    } else {
        high.total
    };
    let rwa = charge * 12.5;
    if !rwa.all_lanes_finite() {
        return Err(FrtbSecCtpError::NonFiniteInput("non-finite SbM RWA".into()));
    }

    Ok(FrtbSecSbmReport {
        risk_class: spec.risk_class,
        low,
        medium,
        high,
        charge,
        rwa,
    })
}

// ============================================================================
// 5. Outward-Rounded IEEE-754 Interval Enclosure for CTP DRC & CsrSecCtp SbM
// ============================================================================

/// Per-lot `CsrSecCtp` sensitivity increments in a single bucket for discrete/box `CTP` hedging.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpBucketSensitivityDelta {
    pub bucket_id: u8,
    pub delta_per_lot: Vec<f64>,
    pub vega_per_lot: Vec<f64>,
    pub curvature_up_pnl_per_lot: Vec<f64>,
    pub curvature_down_pnl_per_lot: Vec<f64>,
}

/// Candidate `CTP` index or tranche hedge overlay parameterized by lot count `x_h`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpHedgeLotSpec {
    pub hedge_id: String,
    /// Unit-lot `CTP DRC` positions contributed per `+1.0` lot of this hedge (`x_h >= 0`;
    /// negative lots flip `is_long` with magnitude `|x_h|`).
    pub unit_drc_positions: Vec<FrtbCtpPosition<f64>>,
    /// Unit-lot `CsrSecCtp SbM` sensitivity increments per `+1.0` lot of this hedge.
    pub unit_sbm_deltas: Vec<FrtbCtpBucketSensitivityDelta>,
}

fn lift_approach<T: Real>(app: &SecTrancheCapitalApproach<f64>) -> SecTrancheCapitalApproach<T> {
    match *app {
        SecTrancheCapitalApproach::SecIrba {
            pool_segment,
            k_irb,
            pool_lgd,
            effective_pool_n,
            is_senior,
            is_stc,
        } => SecTrancheCapitalApproach::SecIrba {
            pool_segment,
            k_irb: T::from_f64(k_irb),
            pool_lgd: T::from_f64(pool_lgd),
            effective_pool_n: T::from_f64(effective_pool_n),
            is_senior,
            is_stc,
        },
        SecTrancheCapitalApproach::SecErba {
            rating,
            is_senior,
            is_stc,
        } => SecTrancheCapitalApproach::SecErba {
            rating,
            is_senior,
            is_stc,
        },
        SecTrancheCapitalApproach::SecSa {
            k_sa,
            delinquent_ratio_w,
            is_senior,
            is_stc,
            is_resecuritization,
        } => SecTrancheCapitalApproach::SecSa {
            k_sa: T::from_f64(k_sa),
            delinquent_ratio_w: T::from_f64(delinquent_ratio_w),
            is_senior,
            is_stc,
            is_resecuritization,
        },
    }
}

/// Evaluates exact `CTP DRC` and `CsrSecCtp SbM` reports at a concrete hedge-lot vector `lots`
/// (generic over `T: Real` so `f64` leaf evaluation and `Dual` / `Dual2` winner sensitivities
/// share the identical mathematical model).
pub fn evaluate_ctp_drc_and_sbm_at_lots<T: Real>(
    base_drc: &FrtbCtpDrcSpec<T>,
    base_sbm: &FrtbSecSbmSpec<T>,
    hedge_specs: &[FrtbCtpHedgeLotSpec],
    lots: &[T],
) -> Result<(FrtbCtpDrcReport<T>, FrtbSecSbmReport<T>), FrtbSecCtpError> {
    TapeScope::rollback_on_err(|| {
        evaluate_ctp_drc_and_sbm_at_lots_inner(base_drc, base_sbm, hedge_specs, lots)
    })
}

fn evaluate_ctp_drc_and_sbm_at_lots_inner<T: Real>(
    base_drc: &FrtbCtpDrcSpec<T>,
    base_sbm: &FrtbSecSbmSpec<T>,
    hedge_specs: &[FrtbCtpHedgeLotSpec],
    lots: &[T],
) -> Result<(FrtbCtpDrcReport<T>, FrtbSecSbmReport<T>), FrtbSecCtpError> {
    if base_sbm.risk_class != FrtbSecSbmRiskClass::CsrSecCtp {
        return Err(FrtbSecCtpError::InvalidSupervisoryParameter(
            "evaluate_ctp_drc_and_sbm_at_lots requires CsrSecCtp risk_class".into(),
        ));
    }
    if hedge_specs.len() != lots.len() {
        return Err(FrtbSecCtpError::DimensionMismatch(format!(
            "hedge_specs len ({}) != lots len ({})",
            hedge_specs.len(),
            lots.len()
        )));
    }
    if lots.iter().any(|x| !x.all_lanes_finite()) {
        return Err(FrtbSecCtpError::NonFiniteInput(
            "non-finite hedge lot input".into(),
        ));
    }

    let mut positions = base_drc.positions.clone();
    for (h_idx, (h, &lot)) in hedge_specs.iter().zip(lots).enumerate() {
        let sign_neg = lot.val() < 0.0;
        let mag = if sign_neg { -lot } else { lot };
        for (p_idx, u_pos) in h.unit_drc_positions.iter().enumerate() {
            let pid = format!("{}__hedge_{h_idx}_{p_idx}", u_pos.position_id);
            let inst = match &u_pos.instrument {
                FrtbCtpInstrumentKind::Tranche {
                    is_long,
                    attachment,
                    detachment,
                    pool_notional,
                    market_value,
                    approach,
                } => FrtbCtpInstrumentKind::Tranche {
                    is_long: if sign_neg { !*is_long } else { *is_long },
                    attachment: T::from_f64(*attachment),
                    detachment: T::from_f64(*detachment),
                    pool_notional: mag * *pool_notional,
                    market_value: mag * *market_value,
                    approach: lift_approach(approach),
                },
                FrtbCtpInstrumentKind::UntranchedIndex {
                    is_long,
                    index_notional,
                    mtm_pnl,
                    lgd,
                    default_risk_weight,
                } => FrtbCtpInstrumentKind::UntranchedIndex {
                    is_long: if sign_neg { !*is_long } else { *is_long },
                    index_notional: mag * *index_notional,
                    mtm_pnl: mag * *mtm_pnl,
                    lgd: *lgd,
                    default_risk_weight: *default_risk_weight,
                },
                FrtbCtpInstrumentKind::SingleNameConstituent {
                    is_long,
                    constituent_id,
                    notional,
                    mtm_pnl,
                    lgd,
                    default_risk_weight,
                    index_decomposition_weight,
                } => FrtbCtpInstrumentKind::SingleNameConstituent {
                    is_long: if sign_neg { !*is_long } else { *is_long },
                    constituent_id: constituent_id.clone(),
                    notional: mag * *notional,
                    mtm_pnl: mag * *mtm_pnl,
                    lgd: *lgd,
                    default_risk_weight: *default_risk_weight,
                    index_decomposition_weight: *index_decomposition_weight,
                },
            };
            positions.push(FrtbCtpPosition {
                position_id: pid,
                bucket_id: u_pos.bucket_id,
                pool_id: u_pos.pool_id.clone(),
                maturity_years: u_pos.maturity_years,
                instrument: inst,
            });
        }
    }

    let mut buckets = base_sbm.buckets.clone();
    for (h, &lot) in hedge_specs.iter().zip(lots) {
        for delta_spec in &h.unit_sbm_deltas {
            let Some(b) = buckets
                .iter_mut()
                .find(|b| b.bucket_id == delta_spec.bucket_id)
            else {
                return Err(FrtbSecCtpError::InvalidBucketId(format!(
                    "hedge '{}' references absent SbM bucket {}",
                    h.hedge_id, delta_spec.bucket_id
                )));
            };
            if !delta_spec.delta_per_lot.is_empty() {
                if delta_spec.delta_per_lot.len() != b.delta_sensitivities.len() {
                    return Err(FrtbSecCtpError::DimensionMismatch(format!(
                        "hedge '{}' delta_per_lot len mismatch in bucket {}",
                        h.hedge_id, b.bucket_id
                    )));
                }
                for (dst, &inc) in b
                    .delta_sensitivities
                    .iter_mut()
                    .zip(&delta_spec.delta_per_lot)
                {
                    *dst += lot * inc;
                }
            }
            if !delta_spec.vega_per_lot.is_empty() {
                if delta_spec.vega_per_lot.len() != b.vega_sensitivities.len() {
                    return Err(FrtbSecCtpError::DimensionMismatch(format!(
                        "hedge '{}' vega_per_lot len mismatch in bucket {}",
                        h.hedge_id, b.bucket_id
                    )));
                }
                for (dst, &inc) in b
                    .vega_sensitivities
                    .iter_mut()
                    .zip(&delta_spec.vega_per_lot)
                {
                    *dst += lot * inc;
                }
            }
            if !delta_spec.curvature_up_pnl_per_lot.is_empty()
                || !delta_spec.curvature_down_pnl_per_lot.is_empty()
            {
                if delta_spec.curvature_up_pnl_per_lot.len() != b.curvature_up_pnl.len()
                    || delta_spec.curvature_down_pnl_per_lot.len() != b.curvature_down_pnl.len()
                {
                    return Err(FrtbSecCtpError::DimensionMismatch(format!(
                        "hedge '{}' curvature_per_lot len mismatch in bucket {}",
                        h.hedge_id, b.bucket_id
                    )));
                }
                for (dst, &inc) in b
                    .curvature_up_pnl
                    .iter_mut()
                    .zip(&delta_spec.curvature_up_pnl_per_lot)
                {
                    *dst += lot * inc;
                }
                for (dst, &inc) in b
                    .curvature_down_pnl
                    .iter_mut()
                    .zip(&delta_spec.curvature_down_pnl_per_lot)
                {
                    *dst += lot * inc;
                }
            }
        }
    }

    let drc_rep = try_compute_frtb_ctp_drc(&FrtbCtpDrcSpec { positions })?;
    let sbm_rep = try_compute_frtb_sec_sbm(&FrtbSecSbmSpec {
        risk_class: base_sbm.risk_class,
        buckets,
        custom_inter_bucket_corr: base_sbm.custom_inter_bucket_corr.clone(),
    })?;
    Ok((drc_rep, sbm_rep))
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Iv {
    lo: f64,
    hi: f64,
}

#[inline]
fn add_dn(a: f64, b: f64) -> Result<f64, FrtbSecCtpError> {
    let s = a + b;
    let d = s.next_down();
    if s.is_finite() && d.is_finite() {
        Ok(if s == 0.0 && a == 0.0 && b == 0.0 {
            0.0
        } else {
            d
        })
    } else {
        Err(FrtbSecCtpError::NonFiniteInput(
            "interval add_dn overflow".into(),
        ))
    }
}

#[inline]
fn add_up(a: f64, b: f64) -> Result<f64, FrtbSecCtpError> {
    let s = a + b;
    let u = s.next_up();
    if s.is_finite() && u.is_finite() {
        Ok(if s == 0.0 && a == 0.0 && b == 0.0 {
            0.0
        } else {
            u
        })
    } else {
        Err(FrtbSecCtpError::NonFiniteInput(
            "interval add_up overflow".into(),
        ))
    }
}

#[inline]
fn sub_dn(a: f64, b: f64) -> Result<f64, FrtbSecCtpError> {
    add_dn(a, -b)
}

#[inline]
fn sub_up(a: f64, b: f64) -> Result<f64, FrtbSecCtpError> {
    add_up(a, -b)
}

#[inline]
fn mul_dn(a: f64, b: f64) -> Result<f64, FrtbSecCtpError> {
    if a == 0.0 || b == 0.0 {
        return Ok(0.0);
    }
    let p = a * b;
    let d = p.next_down();
    if p.is_finite() && d.is_finite() {
        Ok(d)
    } else {
        Err(FrtbSecCtpError::NonFiniteInput(
            "interval mul_dn overflow".into(),
        ))
    }
}

#[inline]
fn mul_up(a: f64, b: f64) -> Result<f64, FrtbSecCtpError> {
    if a == 0.0 || b == 0.0 {
        return Ok(0.0);
    }
    let p = a * b;
    let u = p.next_up();
    if p.is_finite() && u.is_finite() {
        Ok(u)
    } else {
        Err(FrtbSecCtpError::NonFiniteInput(
            "interval mul_up overflow".into(),
        ))
    }
}

#[inline]
fn div_dn(a: f64, b: f64) -> Result<f64, FrtbSecCtpError> {
    if a == 0.0 {
        return Ok(0.0);
    }
    let q = a / b;
    let d = q.next_down();
    if q.is_finite() && d.is_finite() {
        Ok(d)
    } else {
        Err(FrtbSecCtpError::NonFiniteInput(
            "interval div_dn overflow".into(),
        ))
    }
}

#[inline]
fn div_up(a: f64, b: f64) -> Result<f64, FrtbSecCtpError> {
    if a == 0.0 {
        return Ok(0.0);
    }
    let q = a / b;
    let u = q.next_up();
    if q.is_finite() && u.is_finite() {
        Ok(u)
    } else {
        Err(FrtbSecCtpError::NonFiniteInput(
            "interval div_up overflow".into(),
        ))
    }
}

impl Iv {
    #[inline]
    fn new(lo: f64, hi: f64) -> Result<Self, FrtbSecCtpError> {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(FrtbSecCtpError::NonFiniteInput(format!(
                "invalid interval [{lo}, {hi}]"
            )));
        }
        Ok(Self {
            lo: if lo == 0.0 { 0.0 } else { lo },
            hi: if hi == 0.0 { 0.0 } else { hi },
        })
    }

    #[inline]
    fn point(x: f64) -> Result<Self, FrtbSecCtpError> {
        Self::new(x, x)
    }

    #[inline]
    fn zero() -> Self {
        Self { lo: 0.0, hi: 0.0 }
    }

    #[inline]
    fn hull(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    #[inline]
    fn add(self, other: Self) -> Result<Self, FrtbSecCtpError> {
        if self.lo == 0.0 && self.hi == 0.0 {
            return Ok(other);
        }
        if other.lo == 0.0 && other.hi == 0.0 {
            return Ok(self);
        }
        Self::new(add_dn(self.lo, other.lo)?, add_up(self.hi, other.hi)?)
    }

    #[inline]
    fn sub(self, other: Self) -> Result<Self, FrtbSecCtpError> {
        if other.lo == 0.0 && other.hi == 0.0 {
            return Ok(self);
        }
        Self::new(sub_dn(self.lo, other.hi)?, sub_up(self.hi, other.lo)?)
    }

    #[inline]
    fn mul(self, other: Self) -> Result<Self, FrtbSecCtpError> {
        if (self.lo == 0.0 && self.hi == 0.0) || (other.lo == 0.0 && other.hi == 0.0) {
            return Ok(Self::zero());
        }
        if self.lo >= 0.0 && other.lo >= 0.0 {
            return Self::new(
                mul_dn(self.lo, other.lo)?.max(0.0),
                mul_up(self.hi, other.hi)?,
            );
        }
        let d0 = mul_dn(self.lo, other.lo)?;
        let d1 = mul_dn(self.lo, other.hi)?;
        let d2 = mul_dn(self.hi, other.lo)?;
        let d3 = mul_dn(self.hi, other.hi)?;
        let u0 = mul_up(self.lo, other.lo)?;
        let u1 = mul_up(self.lo, other.hi)?;
        let u2 = mul_up(self.hi, other.lo)?;
        let u3 = mul_up(self.hi, other.hi)?;
        Self::new(d0.min(d1).min(d2).min(d3), u0.max(u1).max(u2).max(u3))
    }

    #[inline]
    fn scale_scalar(self, c: f64) -> Result<Self, FrtbSecCtpError> {
        if c == 0.0 {
            Ok(Self::zero())
        } else if c > 0.0 {
            Self::new(mul_dn(self.lo, c)?, mul_up(self.hi, c)?)
        } else {
            Self::new(mul_dn(self.hi, c)?, mul_up(self.lo, c)?)
        }
    }

    #[inline]
    fn square(self) -> Result<Self, FrtbSecCtpError> {
        if self.lo >= 0.0 {
            Self::new(
                mul_dn(self.lo, self.lo)?.max(0.0),
                mul_up(self.hi, self.hi)?,
            )
        } else if self.hi <= 0.0 {
            Self::new(
                mul_dn(self.hi, self.hi)?.max(0.0),
                mul_up(self.lo, self.lo)?,
            )
        } else {
            let u1 = mul_up(self.lo, self.lo)?;
            let u2 = mul_up(self.hi, self.hi)?;
            Self::new(0.0, u1.max(u2))
        }
    }

    #[inline]
    fn abs(self) -> Self {
        if self.lo >= 0.0 {
            self
        } else if self.hi <= 0.0 {
            Self {
                lo: -self.hi,
                hi: -self.lo,
            }
        } else {
            Self {
                lo: 0.0,
                hi: (-self.lo).max(self.hi),
            }
        }
    }

    #[inline]
    fn max_zero(self) -> Self {
        Self {
            lo: self.lo.max(0.0),
            hi: self.hi.max(0.0),
        }
    }

    #[inline]
    fn min_iv(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.min(other.hi),
        }
    }

    #[inline]
    fn max_iv(self, other: Self) -> Self {
        Self {
            lo: self.lo.max(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    #[inline]
    fn sub_nonneg(self, delta: Self) -> Result<Self, FrtbSecCtpError> {
        if self.hi <= delta.lo {
            return Ok(Self::zero());
        }
        Ok(self.sub(delta)?.max_zero())
    }

    #[inline]
    fn sqrt_nonneg(self) -> Result<Self, FrtbSecCtpError> {
        if self.hi <= 0.0 {
            return Ok(Self::zero());
        }
        let lo = if self.lo <= 0.0 {
            0.0
        } else {
            self.lo.sqrt().next_down().max(0.0)
        };
        let hi = self.hi.sqrt().next_up();
        Self::new(lo, hi)
    }
}

// Each unordered pair contributes twice. Enclose both the baseline
// square and the scenario stress before multiplying by the signed product.
fn iv_curvature_pair(rho: f64, scale: f64) -> Result<Iv, FrtbSecCtpError> {
    let base = Iv::point(rho)?.square()?;
    let two = Iv::point(2.0)?;
    let stressed = if scale < 1.0 {
        base.mul(two)?
            .sub(Iv::point(1.0)?)?
            .max_iv(base.mul(Iv::point(0.75)?)?)
    } else if scale > 1.0 {
        base.mul(Iv::point(1.25)?)?.min_iv(Iv::point(1.0)?)
    } else {
        base
    };
    stressed.mul(two)
}

/// Exact outward-rounded enclosure of `psi(a, b) * a * b` where `psi(a, b) = 0` iff `a < 0 && b < 0`.
fn iv_psi_product(a: Iv, b: Iv) -> Result<Iv, FrtbSecCtpError> {
    let mut acc: Option<Iv> = None;
    let mut push = |iv: Iv| {
        acc = Some(match acc {
            None => iv,
            Some(prev) => prev.hull(iv),
        });
    };
    if a.lo < 0.0 && b.lo < 0.0 {
        push(Iv::zero());
    }
    if a.hi >= 0.0 {
        let a_nonneg = Iv::new(a.lo.max(0.0), a.hi)?;
        push(a_nonneg.mul(b)?);
    }
    if b.hi >= 0.0 {
        let b_nonneg = Iv::new(b.lo.max(0.0), b.hi)?;
        push(a.mul(b_nonneg)?);
    }
    Ok(acc.unwrap_or_else(Iv::zero))
}

fn modified_cholesky(r: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = r.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = r[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                l[i][j] = sum.max(0.0).sqrt();
            } else if l[j][j] > 1e-13 {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    l
}

/// Evaluates `w(x)^T R w(x)` over `x in lot_ivs` via pulled-back Cholesky affine forms
/// `y_j(x) = sum_i L_{ij} w_i(x)` plus certified outward-rounded residual `(R - L L^T)`.
fn enclose_affine_quadratic_form(
    base_w: &[Iv],
    delta_w: &[Vec<Iv>],
    lot_ivs: &[Iv],
    r_mat: &[Vec<f64>],
) -> Result<Iv, FrtbSecCtpError> {
    let n = base_w.len();
    if n == 0 {
        return Ok(Iv::zero());
    }
    let h_len = lot_ivs.len();
    let mut w_box = Vec::with_capacity(n);
    for i in 0..n {
        let mut wi = base_w[i];
        for h in 0..h_len {
            wi = wi.add(delta_w[h][i].mul(lot_ivs[h])?)?;
        }
        w_box.push(wi);
    }

    let l_chol = modified_cholesky(r_mat);
    let mut q_iv = Iv::zero();

    // 1. Sum of squares `sum_j (L^T w(x))_j^2` preserving intra-bucket hedge cancellation.
    for j in 0..n {
        let mut c_j = Iv::zero();
        for i in j..n {
            c_j = c_j.add(base_w[i].scale_scalar(l_chol[i][j])?)?;
        }
        let mut y_j = c_j;
        for h in 0..h_len {
            let mut alpha = Iv::zero();
            for i in j..n {
                alpha = alpha.add(delta_w[h][i].scale_scalar(l_chol[i][j])?)?;
            }
            y_j = y_j.add(alpha.mul(lot_ivs[h])?)?;
        }
        q_iv = q_iv.add(y_j.square()?)?;
    }

    // 2. Certified residual `sum_{i,j} (R_{ij} - (L L^T)_{ij}) w_i w_j` + IEEE-754 f64 evaluation pad.
    let mut trace_upper = 0.0_f64;
    for wi in &w_box {
        let m = wi.abs().hi;
        trace_upper = add_up(trace_upper, mul_up(m, m)?)?;
    }
    for i in 0..n {
        for j in 0..n {
            let k_max = i.min(j);
            let mut llt = Iv::zero();
            for k in 0..=k_max {
                let prod = Iv::new(
                    mul_dn(l_chol[i][k], l_chol[j][k])?,
                    mul_up(l_chol[i][k], l_chol[j][k])?,
                )?;
                llt = llt.add(prod)?;
            }
            let err = Iv::point(r_mat[i][j])?.sub(llt)?;
            if err.lo != 0.0 || err.hi != 0.0 {
                q_iv = q_iv.add(err.mul(w_box[i])?.mul(w_box[j])?)?;
            }
        }
    }

    let pad = mul_up(((n * n + 4) as f64) * f64::EPSILON, trace_upper)?;
    q_iv = Iv::new(sub_dn(q_iv.lo, pad)?, add_up(q_iv.hi, pad)?)?;
    Ok(q_iv)
}

impl SliceGraph {
    // A real flow exhausts at least one edge. Account for rounding in the
    // remaining subtractions on the omitted edge and each affected balance.
    fn reserve(&self, balance: &mut Iv, limit: f64) {
        let n = 2. * self.edge_count as f64 + 2.;
        let error = ((limit.max(balance.hi) * f64::EPSILON) * (2. * n)).next_up();
        balance.lo = ((balance.lo - limit).next_down() - error)
            .next_down()
            .max(0.);
    }

    fn reserve_span(&self, u: usize, v: usize, caps: &mut [Iv], limit: f64) -> bool {
        let mut active = false;
        for start in u..v {
            for &(end, edge) in &self.out[start] {
                if end > v {
                    break;
                }
                self.reserve(&mut caps[edge], limit);
                active |= caps[edge].lo > 0.;
            }
        }
        active
    }
}

impl SlicePath {
    fn capacity_iv(&self, caps: &[Iv]) -> Iv {
        self.edges[1..]
            .iter()
            .fold(caps[self.edges[0]], |a, &e| a.min_iv(caps[e]))
    }

    fn consume_iv(&self, caps: &mut [Iv], flow: Iv) -> Result<(usize, f64), FrtbSecCtpError> {
        let mut least = (self.edges[0], f64::INFINITY);
        for &e in &self.edges {
            caps[e] = caps[e].sub_nonneg(flow)?;
            if caps[e].hi < least.1 {
                least = (e, caps[e].hi);
            }
        }
        Ok(least)
    }
}

fn offset_tranche_slices_iv(
    graph: &SliceGraph,
    long: &mut [Iv],
    short: &mut [Iv],
) -> Result<(), FrtbSecCtpError> {
    for (l, s) in long.iter_mut().zip(short.iter_mut()) {
        (*l, *s) = (l.sub_nonneg(*s)?, s.sub_nonneg(*l)?);
    }
    if !long.iter().any(|x| x.hi > 0.) || !short.iter().any(|x| x.hi > 0.) {
        return Ok(());
    }
    let mut omitted = Vec::new();
    for span in 2..graph.out.len() {
        for u in 0..graph.out.len() - span {
            let v = u + span;
            while let Some((l, s)) = graph.opposing_paths(u, v, long, short, |x| x.hi > 0.) {
                let flow = l.capacity_iv(long).min_iv(s.capacity_iv(short));
                let l_min = l.consume_iv(long, flow)?;
                let s_min = s.consume_iv(short, flow)?;
                if !l.has_alternative && !s.has_alternative {
                    break;
                }
                if l_min.1 > 0. && s_min.1 > 0. {
                    // The exhausted edge depends on the lot. Exclude one
                    // edge on this span and reserve its entire remaining
                    // capacity for all later paths through it.
                    let is_long = l_min.1 <= s_min.1;
                    let (edge, limit) = if is_long { l_min } else { s_min };
                    omitted.push((is_long, edge, limit));
                    if is_long {
                        long[edge] = Iv::zero();
                    } else {
                        short[edge] = Iv::zero();
                    }
                    let active_l = graph.reserve_span(u, v, long, limit);
                    let active_s = graph.reserve_span(u, v, short, limit);
                    if !active_l && !active_s {
                        break;
                    }
                }
            }
            for (is_long, edge, hi) in omitted.drain(..) {
                let caps = if is_long { &mut *long } else { &mut *short };
                caps[edge] = Iv { lo: 0., hi };
            }
        }
    }
    Ok(())
}

fn min_sn_replication_iv(
    has_complete_sn: bool,
    sn_by_name: &BTreeMap<String, (f64, Vec<usize>)>,
    sn_rem: &BTreeMap<String, Iv>,
) -> Result<Iv, FrtbSecCtpError> {
    if !has_complete_sn {
        return Ok(Iv::zero());
    }
    let div_w = |iv: Iv, w: f64| -> Result<Iv, FrtbSecCtpError> {
        Iv::new(div_dn(iv.lo, w)?.max(0.0), div_up(iv.hi, w)?)
    };
    let mut it = sn_by_name.iter();
    let (fc, (fw, _)) = it.next().unwrap();
    let mut m = div_w(sn_rem[fc], *fw)?;
    for (c, (w, _)) in it {
        m = m.min_iv(div_w(sn_rem[c], *w)?);
    }
    Ok(m)
}

fn offset_sn_rep_vs_index_iv(
    sn_rep: &mut Iv,
    idx_rem: &mut Iv,
    sn_rem: &mut BTreeMap<String, Iv>,
    sn_by_name: &BTreeMap<String, (f64, Vec<usize>)>,
) -> Result<(), FrtbSecCtpError> {
    if sn_rep.hi > 0.0 && idx_rem.hi > 0.0 {
        let flow = sn_rep.min_iv(*idx_rem);
        *idx_rem = idx_rem.sub_nonneg(flow)?;
        *sn_rep = sn_rep.sub_nonneg(flow)?;
        for (c, (w, _)) in sn_by_name {
            let next = sn_rem[c].sub_nonneg(flow.scale_scalar(*w)?)?;
            sn_rem.insert(c.clone(), next);
        }
    }
    Ok(())
}

fn offset_full_partition_iv(
    graph: &SliceGraph,
    tr_rem: &mut [Iv],
    idx_rem: &mut Iv,
    sn_rep: &mut Iv,
    sn_rem: &mut BTreeMap<String, Iv>,
    sn_by_name: &BTreeMap<String, (f64, Vec<usize>)>,
    has_complete_sn: bool,
) -> Result<(), FrtbSecCtpError> {
    let end = graph.out.len() - 1;
    let mut omitted = Vec::new();
    while idx_rem.hi > 0. || sn_rep.hi > 0. {
        let Some(path) = graph.first_path(0, end, |e| tr_rem[e].hi > 0.) else {
            break;
        };
        let flow = path.capacity_iv(tr_rem).min_iv(idx_rem.add(*sn_rep)?);
        let (edge, remaining) = path.consume_iv(tr_rem, flow)?;
        let use_idx = flow.min_iv(*idx_rem);
        *idx_rem = idx_rem.sub_nonneg(use_idx)?;
        let use_sn = flow.sub_nonneg(use_idx)?;
        if use_sn.hi > 0.0 && has_complete_sn {
            *sn_rep = sn_rep.sub_nonneg(use_sn)?;
            for (c, (w, _)) in sn_by_name {
                let next = sn_rem[c].sub_nonneg(use_sn.scale_scalar(*w)?)?;
                sn_rem.insert(c.clone(), next);
            }
        }
        if !path.has_alternative {
            break;
        }
        if remaining > 0. {
            let limit = remaining.min(idx_rem.add(*sn_rep)?.hi);
            graph.reserve(idx_rem, limit);
            graph.reserve(sn_rep, limit);
            if has_complete_sn {
                for x in sn_rem.values_mut() {
                    graph.reserve(x, limit);
                }
            }
            graph.reserve_span(0, end, tr_rem, limit);
            if remaining > limit {
                break;
            }
            omitted.push((edge, remaining));
            tr_rem[edge] = Iv::zero();
        }
    }
    for (edge, hi) in omitted {
        tr_rem[edge] = Iv { lo: 0., hi };
    }
    Ok(())
}

fn scale_share_iv(gross: Iv, rem_tot: Iv, init_tot: Iv) -> Result<Iv, FrtbSecCtpError> {
    if rem_tot.hi <= 0. || gross.hi <= 0. {
        return Ok(Iv::zero());
    }
    let frac_lo = if rem_tot.lo <= 0.0 || init_tot.hi <= 0.0 {
        0.0
    } else {
        div_dn(rem_tot.lo, init_tot.hi)?.clamp(0.0, 1.0)
    };
    let frac_hi = if init_tot.lo <= 0.0 {
        1.0
    } else {
        div_up(rem_tot.hi, init_tot.lo)?.clamp(0.0, 1.0)
    };
    gross.mul(Iv::new(frac_lo, frac_hi)?)
}

/// Outward-rounded `((drc_lo, drc_hi), (sbm_lo, sbm_hi))` interval pair returned by
/// [`enclose_ctp_drc_and_sbm_interval`].
pub type FrtbCtpDrcAndSbmEnclosure = ((f64, f64), (f64, f64));

/// Computes certified outward-rounded IEEE-754 binary64 interval enclosures
/// `((drc_lo, drc_hi), (sbm_lo, sbm_hi))` for `CTP DRC` (`MAR22.36–45`) and `CsrSecCtp SbM`
/// (`MAR21.58–61`) over the hyper-rectangle `lot_bounds` (`[x_h_lo, x_h_hi]` for each hedge `h`).
pub fn enclose_ctp_drc_and_sbm_interval(
    base_drc: &FrtbCtpDrcSpec<f64>,
    base_sbm: &FrtbSecSbmSpec<f64>,
    hedge_specs: &[FrtbCtpHedgeLotSpec],
    lot_bounds: &[(f64, f64)],
) -> Result<FrtbCtpDrcAndSbmEnclosure, FrtbSecCtpError> {
    if base_sbm.risk_class != FrtbSecSbmRiskClass::CsrSecCtp {
        return Err(FrtbSecCtpError::InvalidSupervisoryParameter(
            "enclose_ctp_drc_and_sbm_interval requires CsrSecCtp risk_class".into(),
        ));
    }
    if hedge_specs.len() != lot_bounds.len() {
        return Err(FrtbSecCtpError::DimensionMismatch(format!(
            "hedge_specs len ({}) != lot_bounds len ({})",
            hedge_specs.len(),
            lot_bounds.len()
        )));
    }
    let mut lot_ivs = Vec::with_capacity(lot_bounds.len());
    let mut mid_lots = Vec::with_capacity(lot_bounds.len());
    for &(lo, hi) in lot_bounds {
        if !lo.is_finite() || !hi.is_finite() || lo > hi {
            return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                "invalid hedge lot interval [{lo}, {hi}]"
            )));
        }
        lot_ivs.push(Iv::new(lo, hi)?);
        mid_lots.push(lo.midpoint(hi));
    }

    // Validate full structural consistency by running one primal check at the box midpoint.
    let _ = evaluate_ctp_drc_and_sbm_at_lots(base_drc, base_sbm, hedge_specs, &mid_lots)?;
    let inter_mat = validate_sec_sbm_spec(base_sbm, SecCorrelations::Matrices { curvature: None })?;

    // ------------------------------------------------------------------------
    // Part A: Outward-Rounded CTP DRC Interval Enclosure
    // ------------------------------------------------------------------------
    #[derive(Clone)]
    enum IvCtpKind {
        Tranche { a: f64, d: f64 },
        UntranchedIndex,
        Constituent { id: String, weight: f64 },
    }
    struct IvCtpEntry {
        bucket_id: u32,
        pool_id: String,
        is_long: bool,
        rw: Iv,
        eff_notional: Iv,
        gross_jtd: Iv,
        kind: IvCtpKind,
    }

    let mut entries: Vec<IvCtpEntry> = Vec::new();
    let mut push_ctp_pos = |pos: &FrtbCtpPosition<f64>,
                            scale_iv: Iv,
                            flip_sign: bool|
     -> Result<(), FrtbSecCtpError> {
        // Zero lots retain the same pool breakpoints as the primal.
        let w_mat = pos.maturity_years.clamp(0.25, 1.0);
        let w_iv = Iv::point(w_mat)?;
        match &pos.instrument {
            FrtbCtpInstrumentKind::Tranche {
                is_long,
                attachment,
                detachment,
                pool_notional,
                market_value,
                approach,
            } => {
                let rw_rep =
                    compute_sec_tranche_risk_weight(*attachment, *detachment, 1.0, approach)?;
                let rw_iv = Iv::new(
                    rw_rep.drc_fractional_weight.next_down().max(0.0),
                    rw_rep.drc_fractional_weight.next_up().min(1.0),
                )?;
                let eff_n = scale_iv.mul(Iv::point(*pool_notional)?)?.mul(w_iv)?;
                entries.push(IvCtpEntry {
                    bucket_id: pos.bucket_id,
                    pool_id: pos.pool_id.clone(),
                    is_long: if flip_sign { !*is_long } else { *is_long },
                    rw: rw_iv,
                    eff_notional: eff_n,
                    gross_jtd: scale_iv.mul(Iv::point(*market_value)?)?.mul(w_iv)?,
                    kind: IvCtpKind::Tranche {
                        a: *attachment,
                        d: *detachment,
                    },
                });
            }
            FrtbCtpInstrumentKind::UntranchedIndex {
                is_long,
                index_notional: notional,
                mtm_pnl,
                lgd,
                default_risk_weight,
            }
            | FrtbCtpInstrumentKind::SingleNameConstituent {
                is_long,
                notional,
                mtm_pnl,
                lgd,
                default_risk_weight,
                ..
            } => {
                // Match lot pricing. Rounding scale·N and scale·PnL separately
                // can change the sign when LGD·N nearly cancels PnL.
                let face = scale_iv.mul(Iv::point(*notional)?)?;
                let pnl = scale_iv.mul(Iv::point(*mtm_pnl)?)?;
                let gross_jtd = face.scale_scalar(*lgd)?.add(pnl)?.max_zero().mul(w_iv)?;
                let kind = if let FrtbCtpInstrumentKind::SingleNameConstituent {
                    constituent_id,
                    index_decomposition_weight,
                    ..
                } = &pos.instrument
                {
                    IvCtpKind::Constituent {
                        id: constituent_id.clone(),
                        weight: *index_decomposition_weight,
                    }
                } else {
                    IvCtpKind::UntranchedIndex
                };
                entries.push(IvCtpEntry {
                    bucket_id: pos.bucket_id,
                    pool_id: pos.pool_id.clone(),
                    is_long: if flip_sign { !*is_long } else { *is_long },
                    rw: Iv::point(*default_risk_weight)?,
                    eff_notional: face.mul(w_iv)?,
                    gross_jtd,
                    kind,
                });
            }
        }
        Ok(())
    };

    for pos in &base_drc.positions {
        push_ctp_pos(pos, Iv::point(1.0)?, false)?;
    }
    for (h, &lot_iv) in hedge_specs.iter().zip(&lot_ivs) {
        if lot_iv.lo >= 0.0 {
            for u_pos in &h.unit_drc_positions {
                push_ctp_pos(u_pos, lot_iv, false)?;
            }
        } else if lot_iv.hi <= 0.0 {
            let mag_iv = Iv::new(-lot_iv.hi, -lot_iv.lo)?;
            for u_pos in &h.unit_drc_positions {
                push_ctp_pos(u_pos, mag_iv, true)?;
            }
        } else {
            let pos_part = Iv::new(0.0, lot_iv.hi)?;
            let neg_part = Iv::new(0.0, -lot_iv.lo)?;
            for u_pos in &h.unit_drc_positions {
                push_ctp_pos(u_pos, pos_part, false)?;
                push_ctp_pos(u_pos, neg_part, true)?;
            }
        }
    }

    let mut by_pool: BTreeMap<(u32, String), Vec<usize>> = BTreeMap::new();
    for (idx, e) in entries.iter().enumerate() {
        by_pool
            .entry((e.bucket_id, e.pool_id.clone()))
            .or_default()
            .push(idx);
    }

    let mut rem_jtd_ivs = vec![Iv::zero(); entries.len()];
    for indices in by_pool.values() {
        let mut tr_indices = Vec::new();
        let mut idx_indices = Vec::new();
        let mut sn_by_name: BTreeMap<String, (f64, Vec<usize>)> = BTreeMap::new();
        for &idx in indices {
            match &entries[idx].kind {
                IvCtpKind::Tranche { .. } => tr_indices.push(idx),
                IvCtpKind::UntranchedIndex => idx_indices.push(idx),
                IvCtpKind::Constituent { id, weight } => {
                    sn_by_name
                        .entry(id.clone())
                        .or_insert_with(|| (*weight, Vec::new()))
                        .1
                        .push(idx);
                }
            }
        }

        // Constituent offsetting.
        let mut sn_init_l: BTreeMap<String, Iv> = BTreeMap::new();
        let mut sn_init_s: BTreeMap<String, Iv> = BTreeMap::new();
        let mut sn_rem_l: BTreeMap<String, Iv> = BTreeMap::new();
        let mut sn_rem_s: BTreeMap<String, Iv> = BTreeMap::new();
        for (cid, (_, c_idxs)) in &sn_by_name {
            let mut l = Iv::zero();
            let mut s = Iv::zero();
            for &idx in c_idxs {
                if entries[idx].is_long {
                    l = l.add(entries[idx].eff_notional)?;
                } else {
                    s = s.add(entries[idx].eff_notional)?;
                }
            }
            sn_init_l.insert(cid.clone(), l);
            sn_init_s.insert(cid.clone(), s);
            sn_rem_l.insert(cid.clone(), l.sub(s)?.max_zero());
            sn_rem_s.insert(cid.clone(), s.sub(l)?.max_zero());
        }

        // Untranched index offsetting.
        let mut idx_init_l = Iv::zero();
        let mut idx_init_s = Iv::zero();
        for &idx in &idx_indices {
            if entries[idx].is_long {
                idx_init_l = idx_init_l.add(entries[idx].eff_notional)?;
            } else {
                idx_init_s = idx_init_s.add(entries[idx].eff_notional)?;
            }
        }
        let mut idx_rem_l = idx_init_l.sub(idx_init_s)?.max_zero();
        let mut idx_rem_s = idx_init_s.sub(idx_init_l)?.max_zero();

        let has_complete_sn = complete_constituents(&sn_by_name);
        let mut sn_rep_l = min_sn_replication_iv(has_complete_sn, &sn_by_name, &sn_rem_l)?;
        let mut sn_rep_s = min_sn_replication_iv(has_complete_sn, &sn_by_name, &sn_rem_s)?;

        offset_sn_rep_vs_index_iv(&mut sn_rep_l, &mut idx_rem_s, &mut sn_rem_l, &sn_by_name)?;
        offset_sn_rep_vs_index_iv(&mut sn_rep_s, &mut idx_rem_l, &mut sn_rem_s, &sn_by_name)?;

        if !tr_indices.is_empty() {
            let graph = SliceGraph::new(tr_indices.iter().map(|&idx| match entries[idx].kind {
                IvCtpKind::Tranche { a, d } => (a, d),
                _ => unreachable!(),
            }));

            let num_slices = graph.edge_count;
            let mut tr_init_l = vec![Iv::zero(); num_slices];
            let mut tr_init_s = vec![Iv::zero(); num_slices];
            for (loc, &idx) in tr_indices.iter().enumerate() {
                let e = graph.edge_for_position[loc];
                if entries[idx].is_long {
                    tr_init_l[e] = tr_init_l[e].add(entries[idx].eff_notional)?;
                } else {
                    tr_init_s[e] = tr_init_s[e].add(entries[idx].eff_notional)?;
                }
            }

            let mut tr_rem_l = tr_init_l.clone();
            let mut tr_rem_s = tr_init_s.clone();
            offset_tranche_slices_iv(&graph, &mut tr_rem_l, &mut tr_rem_s)?;

            if graph.full_pool {
                offset_full_partition_iv(
                    &graph,
                    &mut tr_rem_l,
                    &mut idx_rem_s,
                    &mut sn_rep_s,
                    &mut sn_rem_s,
                    &sn_by_name,
                    has_complete_sn,
                )?;
                offset_full_partition_iv(
                    &graph,
                    &mut tr_rem_s,
                    &mut idx_rem_l,
                    &mut sn_rep_l,
                    &mut sn_rem_l,
                    &sn_by_name,
                    has_complete_sn,
                )?;
            }

            // Enclose remaining JTD on each tranche entry.
            for (loc, &idx) in tr_indices.iter().enumerate() {
                let e = graph.edge_for_position[loc];
                let (rem, init) = if entries[idx].is_long {
                    (tr_rem_l[e], tr_init_l[e])
                } else {
                    (tr_rem_s[e], tr_init_s[e])
                };
                rem_jtd_ivs[idx] = scale_share_iv(entries[idx].gross_jtd, rem, init)?;
            }
        }

        for &idx in &idx_indices {
            let (rem, init) = if entries[idx].is_long {
                (idx_rem_l, idx_init_l)
            } else {
                (idx_rem_s, idx_init_s)
            };
            rem_jtd_ivs[idx] = scale_share_iv(entries[idx].gross_jtd, rem, init)?;
        }

        for (cid, (_, c_idxs)) in &sn_by_name {
            for &idx in c_idxs {
                let (rem, init) = if entries[idx].is_long {
                    (sn_rem_l[cid], sn_init_l[cid])
                } else {
                    (sn_rem_s[cid], sn_init_s[cid])
                };
                rem_jtd_ivs[idx] = scale_share_iv(entries[idx].gross_jtd, rem, init)?;
            }
        }
    }

    let mut bucket_iv_acc: BTreeMap<u32, (Iv, Iv, Iv, Iv)> = BTreeMap::new();
    let mut tot_l = Iv::zero();
    let mut tot_s = Iv::zero();
    for (idx, ent) in entries.iter().enumerate() {
        let j_iv = rem_jtd_ivs[idx];
        let w_j = ent.rw.mul(j_iv)?;
        let slot = bucket_iv_acc
            .entry(ent.bucket_id)
            .or_insert_with(|| (Iv::zero(), Iv::zero(), Iv::zero(), Iv::zero()));
        if ent.is_long {
            tot_l = tot_l.add(j_iv)?;
            slot.0 = slot.0.add(j_iv)?;
            slot.2 = slot.2.add(w_j)?;
        } else {
            tot_s = tot_s.add(j_iv)?;
            slot.1 = slot.1.add(j_iv)?;
            slot.3 = slot.3.add(w_j)?;
        }
    }

    // Exact monotone enclosure of `HBR_CTP = L / (L + S)` (`0` when `L + S == 0`).
    let hbr_iv = if tot_l.hi == 0.0 {
        Iv::zero()
    } else if tot_l.lo == 0.0 && tot_s.lo == 0.0 {
        Iv::new(0.0, 1.0)?
    } else {
        let lo = if tot_l.lo == 0.0 {
            0.0
        } else {
            div_dn(tot_l.lo, add_up(tot_l.lo, tot_s.hi)?)?.clamp(0.0, 1.0)
        };
        let hi = if tot_s.lo == 0.0 {
            1.0
        } else {
            let denom = add_dn(tot_l.hi, tot_s.lo)?;
            if denom <= 0.0 {
                1.0
            } else {
                div_up(tot_l.hi, denom)?.clamp(0.0, 1.0)
            }
        };
        Iv::new(lo, hi)?
    };

    let mut sum_drc_iv = Iv::zero();
    for (_, (_, _, wl, ws)) in bucket_iv_acc {
        let n_b = wl.sub(hbr_iv.mul(ws)?)?;
        // Strict monotonicity of `g(x) = max(x, 0.5 * x)`.
        let drc_lo = if n_b.lo >= 0.0 {
            n_b.lo
        } else {
            mul_dn(0.5, n_b.lo)?
        };
        let drc_hi = if n_b.hi >= 0.0 {
            n_b.hi
        } else {
            mul_up(0.5, n_b.hi)?
        };
        sum_drc_iv = sum_drc_iv.add(Iv::new(drc_lo, drc_hi)?)?;
    }
    let drc_total_iv = sum_drc_iv.max_zero();

    // ------------------------------------------------------------------------
    // Part B: Outward-Rounded CsrSecCtp SbM Interval Enclosure
    // ------------------------------------------------------------------------
    let h_len = hedge_specs.len();
    let other_b = base_sbm.risk_class.other_bucket_id();

    // These amounts are common to all three correlation scenarios.
    // Keep delta/vega affine in the lots. Curvature first revalues P&L
    // and delta separately, in pricing order, before applying the shock.
    struct SbmBox {
        d_base_ws: Vec<Iv>,
        d_inc_ws: Vec<Vec<Iv>>,
        v_base_ws: Vec<Iv>,
        v_inc_ws: Vec<Vec<Iv>>,
        u_box: Vec<Iv>,
        d_box: Vec<Iv>,
    }
    let mut boxes = Vec::with_capacity(base_sbm.buckets.len());
    let mut peak = 0_f64;
    let weighted = |xs: &[f64], w: &[f64]| {
        xs.iter()
            .zip(w)
            .map(|(&x, &rw)| Iv::point(x)?.scale_scalar(rw))
            .collect::<Result<Vec<_>, _>>()
    };
    for b in &base_sbm.buckets {
        let d_base_ws = weighted(&b.delta_sensitivities, &b.delta_risk_weights)?;
        let v_base_ws = weighted(&b.vega_sensitivities, &b.vega_risk_weights)?;
        let mut d_inc_ws = vec![vec![Iv::zero(); d_base_ws.len()]; h_len];
        let mut v_inc_ws = vec![vec![Iv::zero(); v_base_ws.len()]; h_len];
        let points = |xs: &[f64]| {
            xs.iter()
                .copied()
                .map(Iv::point)
                .collect::<Result<Vec<_>, _>>()
        };
        let mut u_box = points(&b.curvature_up_pnl)?;
        let mut d_box = points(&b.curvature_down_pnl)?;
        let mut delta = points(&b.delta_sensitivities[..u_box.len()])?;
        for (h, hedge) in hedge_specs.iter().enumerate() {
            for ds in hedge
                .unit_sbm_deltas
                .iter()
                .filter(|ds| ds.bucket_id == b.bucket_id)
            {
                for (i, &inc) in ds.delta_per_lot.iter().enumerate() {
                    let dx = Iv::point(inc)?.scale_scalar(b.delta_risk_weights[i])?;
                    d_inc_ws[h][i] = d_inc_ws[h][i].add(dx)?;
                }
                for (i, &inc) in ds.vega_per_lot.iter().enumerate() {
                    let dx = Iv::point(inc)?.scale_scalar(b.vega_risk_weights[i])?;
                    v_inc_ws[h][i] = v_inc_ws[h][i].add(dx)?;
                }
                for (range, increments) in [
                    (&mut delta, &ds.delta_per_lot),
                    (&mut u_box, &ds.curvature_up_pnl_per_lot),
                    (&mut d_box, &ds.curvature_down_pnl_per_lot),
                ] {
                    for (v, &dx) in range.iter_mut().zip(increments) {
                        *v = v.add(lot_ivs[h].scale_scalar(dx)?)?;
                    }
                }
            }
            for x in d_inc_ws[h].iter().chain(&v_inc_ws[h]) {
                peak = peak.max(x.abs().hi * lot_ivs[h].abs().hi);
            }
        }
        for i in 0..u_box.len() {
            let shock = delta[i].scale_scalar(b.curvature_shock_weights[i])?;
            u_box[i] = shock.sub(u_box[i])?;
            d_box[i] = Iv::zero().sub(d_box[i])?.sub(shock)?;
        }
        for x in d_base_ws
            .iter()
            .chain(&v_base_ws)
            .chain(&u_box)
            .chain(&d_box)
        {
            peak = peak.max(x.abs().hi);
        }
        boxes.push(SbmBox {
            d_base_ws,
            d_inc_ws,
            v_base_ws,
            v_inc_ws,
            u_box,
            d_box,
        });
    }

    // Squares may be outside binary64 while the capital itself still fits.
    let mut unit = 1.;
    if peak > 0. && !(1e-90..=1e90).contains(&peak) {
        unit = crate::frtb_sbm_qccp::power_two_scale(peak.min(f64::MAX)).max(f64::MIN_POSITIVE);
        for b in &mut boxes {
            for x in b
                .d_base_ws
                .iter_mut()
                .chain(&mut b.v_base_ws)
                .chain(&mut b.u_box)
                .chain(&mut b.d_box)
                .chain(b.d_inc_ws.iter_mut().flatten())
                .chain(b.v_inc_ws.iter_mut().flatten())
            {
                *x = x.scale_scalar(1. / unit)?;
            }
        }
    }

    let enclose_sbm_scenario = |scale: f64| -> Result<Iv, FrtbSecCtpError> {
        let mut delta_k_ivs: Vec<Iv> = Vec::new();
        let mut delta_s_base: Vec<Iv> = Vec::new();
        let mut delta_s_inc: Vec<Vec<Iv>> = vec![Vec::new(); h_len];

        let mut vega_k_ivs: Vec<Iv> = Vec::new();
        let mut vega_s_base: Vec<Iv> = Vec::new();
        let mut vega_s_inc: Vec<Vec<Iv>> = vec![Vec::new(); h_len];

        let mut curv_rows_iv: Vec<(Iv, Iv)> = Vec::new();

        let enclose_within_linear = |base_ws: &[Iv],
                                     inc_ws: &[Vec<Iv>],
                                     corr: &[Vec<f64>],
                                     k_ivs: &mut Vec<Iv>,
                                     s_base: &mut Vec<Iv>,
                                     s_inc: &mut [Vec<Iv>]|
         -> Result<(), FrtbSecCtpError> {
            let len = base_ws.len();
            if len == 0 {
                k_ivs.push(Iv::zero());
                s_base.push(Iv::zero());
                for row in s_inc.iter_mut().take(h_len) {
                    row.push(Iv::zero());
                }
                return Ok(());
            }
            let mut r_scen = vec![vec![1.0; len]; len];
            for i in 0..len {
                for j in (i + 1)..len {
                    let c = crate::frtb::corr_scen(corr[i][j], scale);
                    r_scen[i][j] = c;
                    r_scen[j][i] = c;
                }
            }
            let q = enclose_affine_quadratic_form(base_ws, inc_ws, &lot_ivs, &r_scen)?;
            k_ivs.push(q.sqrt_nonneg()?);
            let mut sb = Iv::zero();
            for x in base_ws {
                sb = sb.add(*x)?;
            }
            s_base.push(sb);
            for h in 0..h_len {
                let mut sh = Iv::zero();
                for x in &inc_ws[h] {
                    sh = sh.add(*x)?;
                }
                s_inc[h].push(sh);
            }
            Ok(())
        };

        for (b, values) in base_sbm.buckets.iter().zip(&boxes) {
            let SbmBox {
                d_base_ws,
                d_inc_ws,
                v_base_ws,
                v_inc_ws,
                u_box,
                d_box,
            } = values;
            let n = d_base_ws.len();
            let m = v_base_ws.len();
            let has_curv = !u_box.is_empty();

            if b.bucket_id == other_b {
                let mut delta_other_iv = Iv::zero();
                let mut vega_other_iv = Iv::zero();
                let mut curv_other_iv = Iv::zero();
                for i in 0..n {
                    let mut wi = d_base_ws[i];
                    for h in 0..h_len {
                        wi = wi.add(d_inc_ws[h][i].mul(lot_ivs[h])?)?;
                    }
                    delta_other_iv = delta_other_iv.add(wi.abs())?;
                }
                for i in 0..m {
                    let mut wi = v_base_ws[i];
                    for h in 0..h_len {
                        wi = wi.add(v_inc_ws[h][i].mul(lot_ivs[h])?)?;
                    }
                    vega_other_iv = vega_other_iv.add(wi.abs())?;
                }
                if has_curv {
                    let mut up_sum = Iv::zero();
                    let mut dn_sum = Iv::zero();
                    for (up, down) in u_box.iter().zip(d_box) {
                        up_sum = up_sum.add(up.max_zero())?;
                        dn_sum = dn_sum.add(down.max_zero())?;
                    }
                    curv_other_iv = up_sum.max_iv(dn_sum);
                }
                // Include K16² in each inter-bucket quadratic with no cross terms.
                delta_k_ivs.push(delta_other_iv);
                vega_k_ivs.push(vega_other_iv);
                curv_rows_iv.push((curv_other_iv, Iv::zero()));
                delta_s_base.push(Iv::zero());
                vega_s_base.push(Iv::zero());
                for row in delta_s_inc.iter_mut().chain(&mut vega_s_inc) {
                    row.push(Iv::zero());
                }
                continue;
            }

            // Non-Other Delta and Vega within-bucket.
            enclose_within_linear(
                d_base_ws,
                d_inc_ws,
                &b.intra_bucket_corr,
                &mut delta_k_ivs,
                &mut delta_s_base,
                &mut delta_s_inc,
            )?;
            let vega_corr = b
                .vega_intra_bucket_corr
                .as_deref()
                .unwrap_or(&b.intra_bucket_corr);
            enclose_within_linear(
                v_base_ws,
                v_inc_ws,
                vega_corr,
                &mut vega_k_ivs,
                &mut vega_s_base,
                &mut vega_s_inc,
            )?;

            // Non-Other Curvature within-bucket.
            if !has_curv {
                curv_rows_iv.push((Iv::zero(), Iv::zero()));
            } else {
                let eval_curv_dir = |xs: &[Iv]| -> Result<(Iv, Iv), FrtbSecCtpError> {
                    let mut s_iv = Iv::zero();
                    let mut q_iv = Iv::zero();
                    for i in 0..n {
                        s_iv = s_iv.add(xs[i])?;
                        q_iv = q_iv.add(xs[i].max_zero().square()?)?;
                        for j in (i + 1)..n {
                            let c_iv = iv_curvature_pair(b.intra_bucket_corr[i][j], scale)?;
                            q_iv = q_iv.add(c_iv.mul(iv_psi_product(xs[i], xs[j])?)?)?;
                        }
                    }
                    Ok((q_iv.sqrt_nonneg()?, s_iv))
                };
                let (ku, su) = eval_curv_dir(u_box)?;
                let (kd, sd) = eval_curv_dir(d_box)?;
                let k_b = ku.max_iv(kd);
                let s_b = if ku.lo > kd.hi {
                    su
                } else if kd.lo > ku.hi {
                    sd
                } else {
                    su.hull(sd)
                };
                curv_rows_iv.push((k_b, s_b));
            }
        }

        let enclose_inter_linear =
            |k_ivs: &[Iv], s_base: &[Iv], s_inc: &[Vec<Iv>]| -> Result<Iv, FrtbSecCtpError> {
                let nb = k_ivs.len();
                if nb == 0 {
                    return Ok(Iv::zero());
                }
                let mut s_box = Vec::with_capacity(nb);
                for u in 0..nb {
                    let mut su = s_base[u];
                    for h in 0..h_len {
                        su = su.add(s_inc[h][u].mul(lot_ivs[h])?)?;
                    }
                    s_box.push(su);
                }
                let eval_with = |s_vec: &[Iv]| -> Result<Iv, FrtbSecCtpError> {
                    let mut q = Iv::zero();
                    for u in 0..nb {
                        q = q.add(k_ivs[u].square()?)?;
                        for v in (u + 1)..nb {
                            let g = crate::frtb::corr_scen(inter_mat[u][v], scale);
                            let two_g = Iv::new(mul_dn(2.0, g)?, mul_up(2.0, g)?)?;
                            q = q.add(two_g.mul(s_vec[u])?.mul(s_vec[v])?)?;
                        }
                    }
                    Ok(q)
                };
                let q_uncapped = eval_with(&s_box)?;
                if q_uncapped.lo >= 0.0 {
                    return q_uncapped.sqrt_nonneg();
                }
                let mut s_capped = Vec::with_capacity(nb);
                for u in 0..nb {
                    let lo = if s_box[u].lo >= 0.0 {
                        s_box[u].lo.min(k_ivs[u].lo)
                    } else {
                        s_box[u].lo.max(-k_ivs[u].hi)
                    };
                    let hi = if s_box[u].hi >= 0.0 {
                        s_box[u].hi.min(k_ivs[u].hi)
                    } else {
                        s_box[u].hi.max(-k_ivs[u].lo)
                    };
                    s_capped.push(Iv::new(lo, hi)?);
                }
                let q_capped = eval_with(&s_capped)?;
                if q_uncapped.hi < 0.0 {
                    q_capped.sqrt_nonneg()
                } else {
                    Ok(q_uncapped.sqrt_nonneg()?.hull(q_capped.sqrt_nonneg()?))
                }
            };

        let delta_inter = enclose_inter_linear(&delta_k_ivs, &delta_s_base, &delta_s_inc)?;
        let vega_inter = enclose_inter_linear(&vega_k_ivs, &vega_s_base, &vega_s_inc)?;

        let nb_c = curv_rows_iv.len();
        let mut q_curv = Iv::zero();
        for u in 0..nb_c {
            q_curv = q_curv.add(curv_rows_iv[u].0.square()?)?;
            for v in (u + 1)..nb_c {
                let coeff = iv_curvature_pair(inter_mat[u][v], scale)?;
                q_curv = q_curv
                    .add(coeff.mul(iv_psi_product(curv_rows_iv[u].1, curv_rows_iv[v].1)?)?)?;
            }
        }
        let curv_inter = q_curv.sqrt_nonneg()?;

        delta_inter.add(vega_inter)?.add(curv_inter)
    };

    let low_iv = enclose_sbm_scenario(0.75)?;
    let med_iv = enclose_sbm_scenario(1.0)?;
    let high_iv = enclose_sbm_scenario(1.25)?;
    let mut sbm_total_iv = low_iv.max_iv(med_iv).max_iv(high_iv).max_zero();
    if unit != 1. {
        sbm_total_iv = sbm_total_iv.scale_scalar(unit)?.max_zero();
    }

    Ok((
        (drc_total_iv.lo, drc_total_iv.hi),
        (sbm_total_iv.lo, sbm_total_iv.hi),
    ))
}
