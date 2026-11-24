//! Basel III `CRE40–CRE44` Banking-Book Securitization Tranche Risk Weights (`SEC-IRBA`,
//! `SEC-ERBA`, `SEC-SA`), `MAR21.58–70` Securitization Sensitivities-Based Method (`SbM`:
//! `CsrSecCtp` & `CsrSecNonCtp`), and `MAR22.27–45` Securitization Non-CTP & Correlation
//! Trading Portfolio (`CTP`) Default Risk Charge (`DRC`) with certified outward-rounded
//! IEEE-754 interval enclosures.

use ql_ad::{Real, ScaledJetCoeff};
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

/// Evaluates `phi_1(z) = (exp(z) - 1) / z` smoothly across `z = 0`, preserving exact
/// `Dual` and `Dual2` first and second derivatives without `0 / 0` cancellation.
#[inline]
fn phi1_exp<T: Real>(z: T) -> T {
    let zv = z.val().abs();
    if zv < 1e-5 {
        let z2 = z * z;
        let z3 = z2 * z;
        let z4 = z2 * z2;
        T::one() + z * 0.5 + z2 * (1.0 / 6.0) + z3 * (1.0 / 24.0) + z4 * (1.0 / 120.0)
    } else if zv < 0.15 {
        const INV_FACT: [f64; 15] = [
            1.0 / 2.0,
            1.0 / 6.0,
            1.0 / 24.0,
            1.0 / 120.0,
            1.0 / 720.0,
            1.0 / 5_040.0,
            1.0 / 40_320.0,
            1.0 / 362_880.0,
            1.0 / 3_628_800.0,
            1.0 / 39_916_800.0,
            1.0 / 479_001_600.0,
            1.0 / 6_227_020_800.0,
            1.0 / 87_178_291_200.0,
            1.0 / 1_307_674_368_000.0,
            1.0 / 20_922_789_888_000.0,
        ];
        let mut acc = T::from_f64(INV_FACT[14]);
        for &c in INV_FACT[..14].iter().rev() {
            acc = acc * z + c;
        }
        acc * z + T::one()
    } else {
        (z.exp() - T::one()) / z
    }
}

// ============================================================================
// 1. Basel CRE40-CRE44 Banking-Book Securitization Tranche Formulas
// ============================================================================

/// Underlying pool asset segment for `SEC-IRBA` supervisory `p` (`CRE44.17`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SecIrbaPoolSegment {
    /// Wholesale underlying pool (`N >= 25` granular vs `N < 25` non-granular coefficients).
    Wholesale,
    /// Retail underlying pool (`B = 0`, `D = 0` granular schedule).
    Retail,
}

/// External credit rating scale for `SEC-ERBA` (`CRE42.4–5` and `CRE42.12–13`).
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
    /// Returns `Some(rw_1250)` if `self` is a short-term rating (`CRE42.4` / `CRE42.12`),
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
    /// for long-term ratings (`CRE42.5` non-STC Table 2 and `CRE42.13` STC Table 4).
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
    /// Standardized Approach (`SEC-SA`, `CRE41`, including resecuritizations per `CRE40.48`).
    SecSa {
        k_sa: T,
        delinquent_ratio_w: T,
        is_senior: bool,
        is_stc: bool,
        is_resecuritization: bool,
    },
}

/// Output of [`compute_sec_tranche_risk_weight`] exposing both the banking-book RWA
/// multiplier (`[0.10, 12.5]`, i.e., `10%..=1250%`) and the `MAR22.33` / `MAR22.43`
/// fractional DRC default risk weight `min(RW / 12.5, 1.0)` in `[0.008, 1.0]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SecTrancheRiskWeightReport<T: Real = f64> {
    /// Tranche thickness `T_th = D - A` in `(0, 1]`.
    pub thickness: T,
    /// Tranche maturity `M_T` clamped to `[1.0, 5.0]` years (`CRE40.15`).
    pub clamped_maturity_years: T,
    /// Effective supervisory parameter `p` (`Some` for `SecIrba` and `SecSa`, `None` for `SecErba`).
    pub supervisory_p: Option<T>,
    /// Unfloored `K_SSFA` tranche capital charge per unit thickness (`None` for `SecErba`).
    pub k_tranche: Option<T>,
    /// Banking-book RWA risk-weight multiplier in `[0.10, 12.5]` (`0.15` = `15%`, `12.5` = `1250%`).
    pub risk_weight_pct_1250: T,
    /// `MAR22.33` / `MAR22.43` fractional DRC weight `min(risk_weight_pct_1250 / 12.5, 1.0)`.
    pub drc_fractional_weight: T,
}

/// Computes the exact Basel `K_SSFA(K_pool, p, A, D)` tranche capital charge per unit
/// tranche thickness (`CRE41.7` / `CRE44.14`), blending the dollar-for-dollar `[A, K_pool]`
/// slice when `A < K_pool < D` and guarding the `|z| < 1e-5` removable singularity via
/// the exact Taylor series so `Dual` and `Dual2` derivatives remain smooth.
pub fn compute_sec_tranche_k_ssfa<T: Real>(
    k_pool: T,
    supervisory_p: T,
    attachment: T,
    detachment: T,
) -> Result<T, FrtbSecCtpError> {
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
    if a_val < 0.0 || d_val > 1.0 || a_val >= d_val {
        return Err(FrtbSecCtpError::InvalidTrancheBounds(format!(
            "expected 0 <= A < D <= 1, got A={a_val}, D={d_val}"
        )));
    }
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

    let a_exp = -T::one() / (supervisory_p * k_pool);
    let out = if a_val >= k_pool.val() {
        let l = attachment - k_pool;
        let span = detachment - attachment;
        let z = a_exp * span;
        (a_exp * l).exp() * phi1_exp(z)
    } else {
        let u = detachment - k_pool;
        let z = a_exp * u;
        let k_upper = phi1_exp(z);
        let thickness = detachment - attachment;
        let below = exact_quotient(k_pool - attachment, thickness);
        let above = exact_quotient(u, thickness);
        below + above * k_upper
    };

    if !out.all_lanes_finite() {
        return Err(FrtbSecCtpError::NonFiniteInput(
            "non-finite K_SSFA output".into(),
        ));
    }
    Ok(out)
}

/// Computes the statutory `SEC-IRBA` supervisory parameter `p` (`CRE44.16–17`, `CRE44.28`).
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
    if effective_pool_n.val() <= 0.0 {
        return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
            "effective_pool_n must be positive, got {}",
            effective_pool_n.val()
        )));
    }

    let is_granular = effective_pool_n.val() >= 25.0;
    let (a_c, b_c, c_c, d_c, e_c) = match (pool_segment, is_senior, is_granular) {
        (SecIrbaPoolSegment::Wholesale, true, true) => (0.0, 3.56, -1.85, 0.55, 0.07),
        (SecIrbaPoolSegment::Wholesale, true, false) => (0.11, 2.61, -2.91, 0.68, 0.07),
        (SecIrbaPoolSegment::Wholesale, false, true) => (0.16, 2.87, -1.03, 0.21, 0.07),
        (SecIrbaPoolSegment::Wholesale, false, false) => (0.22, 2.35, -2.46, 0.48, 0.07),
        (SecIrbaPoolSegment::Retail, true, _) => (0.0, 0.0, -7.48, 0.0, 0.24),
        (SecIrbaPoolSegment::Retail, false, _) => (0.0, 0.0, -5.78, 0.0, 0.28),
    };

    let inv_n = if b_c == 0.0 {
        T::zero()
    } else {
        exact_quotient(T::from_f64(b_c), effective_pool_n)
    };
    let linear =
        T::from_f64(a_c) + inv_n + k_irb * c_c + pool_lgd * d_c + clamped_maturity_years * e_c;
    let stc_scale = if is_stc { 0.5 } else { 1.0 };
    Ok((linear * stc_scale).max_val(T::from_f64(0.3)))
}

/// Evaluates the statutory Basel III `CRE40–CRE44` banking-book risk weight (`[0.10, 12.5]`)
/// and `MAR22.33` / `MAR22.43` DRC fractional risk weight (`[0.008, 1.0]`) for a tranche `[A, D]`.
pub fn compute_sec_tranche_risk_weight<T: Real>(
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
    if attachment.val() < 0.0 || detachment.val() > 1.0 || attachment.val() >= detachment.val() {
        return Err(FrtbSecCtpError::InvalidTrancheBounds(format!(
            "expected 0 <= A < D <= 1, got A={}, D={}",
            attachment.val(),
            detachment.val()
        )));
    }
    if maturity_years.val() <= 0.0 {
        return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
            "maturity_years must be positive, got {}",
            maturity_years.val()
        )));
    }

    let thickness = detachment - attachment;
    let clamped_maturity_years = maturity_years.max_val(T::one()).min_val(T::from_f64(5.0));

    match approach {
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
            let drc_w = (rw_1250 / 12.5).min_val(T::one());
            Ok(SecTrancheRiskWeightReport {
                thickness,
                clamped_maturity_years,
                supervisory_p: Some(p),
                k_tranche: Some(k_tranche),
                risk_weight_pct_1250: rw_1250,
                drc_fractional_weight: drc_w,
            })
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
            let drc_w = (rw_1250 / 12.5).min_val(T::one());
            Ok(SecTrancheRiskWeightReport {
                thickness,
                clamped_maturity_years,
                supervisory_p: None,
                k_tranche: None,
                risk_weight_pct_1250: rw_1250,
                drc_fractional_weight: drc_w,
            })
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
            let k_a = (T::one() - *delinquent_ratio_w) * *k_sa + *delinquent_ratio_w * 0.5;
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
            let drc_w = (rw_1250 / 12.5).min_val(T::one());
            Ok(SecTrancheRiskWeightReport {
                thickness,
                clamped_maturity_years,
                supervisory_p: Some(p),
                k_tranche: Some(k_tranche),
                risk_weight_pct_1250: rw_1250,
                drc_fractional_weight: drc_w,
            })
        }
    }
}

// ============================================================================
// Shared Capital-Structure Breakpoint DAG Offsetting Helpers (MAR22.30-31, 40-41)
// ============================================================================

const SLICE_ENDPOINT_TOL: f64 = 1e-12;

fn build_pool_nodes(endpoints: &[f64]) -> Vec<f64> {
    let mut sorted = endpoints.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut nodes: Vec<f64> = Vec::with_capacity(sorted.len());
    for x in sorted {
        if nodes
            .last()
            .is_none_or(|&prev| (x - prev).abs() > SLICE_ENDPOINT_TOL)
        {
            nodes.push(x);
        }
    }
    nodes
}

fn find_node_idx(nodes: &[f64], x: f64) -> usize {
    nodes
        .iter()
        .position(|&v| (v - x).abs() <= SLICE_ENDPOINT_TOL)
        .expect("endpoint registered in nodes")
}

/// Enumerates all directed simple paths from `start` to `target` in lexicographic node order
/// over the structural slice graph (`u < v`).
fn enumerate_simple_paths(
    num_nodes: usize,
    edges: &[(usize, usize)],
    start: usize,
    target: usize,
) -> Vec<Vec<usize>> {
    let mut adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_nodes];
    for (edge_idx, &(u, v)) in edges.iter().enumerate() {
        adj[u].push((v, edge_idx));
    }
    for list in &mut adj {
        list.sort_by_key(|&(v, e)| (v, e));
    }
    let mut out = Vec::new();
    let mut cur = Vec::new();
    fn dfs(
        u: usize,
        target: usize,
        adj: &[Vec<(usize, usize)>],
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if u == target {
            if !cur.is_empty() {
                out.push(cur.clone());
            }
            return;
        }
        for &(v, edge_idx) in &adj[u] {
            if v <= target {
                cur.push(edge_idx);
                dfs(v, target, adj, cur, out);
                cur.pop();
            }
        }
    }
    dfs(start, target, &adj, &mut cur, &mut out);
    out
}

/// Performs `MAR22.30–31` identical-tranche offsetting and contiguous capital-structure
/// synthesis on `T: Real` capacities `(long_cap, short_cap)` indexed by unique slices `(u, v)`.
fn offset_tranche_slices_real<T: Real>(
    num_nodes: usize,
    slice_edges: &[(usize, usize)],
    long_cap: &mut [T],
    short_cap: &mut [T],
) {
    // 1. Identical tranche offsetting (`MAR22.30`): `|P| = 1, |Q| = 1`.
    for e in 0..slice_edges.len() {
        let lv = long_cap[e].val();
        let sv = short_cap[e].val();
        if lv > 0.0 && sv > 0.0 {
            if lv > sv {
                let s = short_cap[e];
                long_cap[e] -= s;
                short_cap[e] = T::zero();
            } else if sv > lv {
                let l = long_cap[e];
                short_cap[e] -= l;
                long_cap[e] = T::zero();
            } else {
                long_cap[e] = T::zero();
                short_cap[e] = T::zero();
            }
        }
    }

    // 2. Contiguous tranche synthesis (`MAR22.31`): spans `(u, v)` in increasing hop span.
    for span in 1..num_nodes {
        for u in 0..(num_nodes - span) {
            let v = u + span;
            let paths = enumerate_simple_paths(num_nodes, slice_edges, u, v);
            if paths.len() < 2 {
                continue;
            }
            for p_long in &paths {
                for p_short in &paths {
                    if p_long.len() == 1 && p_short.len() == 1 {
                        continue;
                    }
                    let Some(&first_l) = p_long.first() else {
                        continue;
                    };
                    let Some(&first_s) = p_short.first() else {
                        continue;
                    };
                    let mut cap_l = long_cap[first_l];
                    for &ei in &p_long[1..] {
                        cap_l = cap_l.min_val(long_cap[ei]);
                    }
                    let mut cap_s = short_cap[first_s];
                    for &ej in &p_short[1..] {
                        cap_s = cap_s.min_val(short_cap[ej]);
                    }
                    let flow = cap_l.min_val(cap_s);
                    if flow.val() > 0.0 {
                        for &ei in p_long {
                            long_cap[ei] = (long_cap[ei] - flow).max_val(T::zero());
                        }
                        for &ej in p_short {
                            short_cap[ej] = (short_cap[ej] - flow).max_val(T::zero());
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. MAR22.27-35 Securitization Non-CTP Default Risk Charge
// ============================================================================

/// Statutory `MAR22.32` asset classes for regional Securitization Non-CTP DRC buckets `2..=45`.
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

impl SecNonCtpAssetClass {
    #[inline]
    const fn index(self) -> u8 {
        match self {
            Self::Rmbs => 0,
            Self::Cmbs => 1,
            Self::AutoLoansLeases => 2,
            Self::CreditCards => 3,
            Self::StudentLoans => 4,
            Self::SmeLoans => 5,
            Self::ConsumerLoans => 6,
            Self::TradeReceivables => 7,
            Self::WholeBusinessOrInfrastructure => 8,
            Self::Abcp => 9,
            Self::OtherSecuritization => 10,
        }
    }
}

/// Statutory `MAR22.32` geographic regions for Securitization Non-CTP DRC buckets `2..=45`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SecNonCtpRegion {
    Asia,
    Europe,
    NorthAmerica,
    OtherRegions,
}

impl SecNonCtpRegion {
    #[inline]
    const fn index(self) -> u8 {
        match self {
            Self::Asia => 0,
            Self::Europe => 1,
            Self::NorthAmerica => 2,
            Self::OtherRegions => 3,
        }
    }
}

/// Typed `MAR22.32` 45-bucket descriptor (`Bucket 1` global corporates + `11 x 4` regional ABS/MBS).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SecNonCtpBucketKind {
    /// Bucket `1`: Corporate CLO/securitizations (excluding SME) across all regions.
    CorporatesGlobal,
    /// Buckets `2..=45`: `11` asset classes crossed with `4` geographic regions.
    Regional {
        asset_class: SecNonCtpAssetClass,
        region: SecNonCtpRegion,
    },
}

/// Maps a [`SecNonCtpBucketKind`] to its statutory `1..=45` bucket ID (`MAR22.32`).
#[inline]
pub const fn sec_non_ctp_bucket_id(kind: SecNonCtpBucketKind) -> u8 {
    match kind {
        SecNonCtpBucketKind::CorporatesGlobal => 1,
        SecNonCtpBucketKind::Regional {
            asset_class,
            region,
        } => 2 + asset_class.index() * 4 + region.index(),
    }
}

/// Individual non-CTP securitization tranche position for `MAR22.27–35` `DRC`.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSecNonCtpPosition<T: Real = f64> {
    pub position_id: String,
    pub pool_id: String,
    /// Statutory `MAR22.32` bucket ID in `1..=45` (see [`sec_non_ctp_bucket_id`]).
    pub bucket_id: u8,
    /// `true` for long credit exposure (protection seller / note holder), `false` for short.
    pub is_long: bool,
    /// Tranche attachment point `A` in `[0, 1)`.
    pub attachment: T,
    /// Tranche detachment point `D` in `(A, 1]`.
    pub detachment: T,
    /// Underlying reference pool notional (`>= 0`) covered by this tranche position.
    pub pool_notional: T,
    /// Market value (`>= 0`) defining gross `JTD` magnitude per `MAR22.29`.
    pub market_value: T,
    /// Remaining contractual maturity in years (`> 0`); `w_mat = clamp(M, 0.25, 1.0)`.
    pub maturity_years: f64,
    /// Banking-book `CRE40–CRE44` approach determining tranche DRC risk weight (`MAR22.33`).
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

/// Bucket-level `MAR22.34` report for Securitization Non-CTP `DRC`.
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
/// tranche synthesis (`MAR22.31`) across the 45-bucket structure (`MAR22.32`).
pub fn try_compute_frtb_sec_non_ctp_drc<T: Real>(
    spec: &FrtbSecNonCtpDrcSpec<T>,
) -> Result<FrtbSecNonCtpDrcReport<T>, FrtbSecCtpError> {
    let mut seen_ids = BTreeSet::new();
    let mut rw_reports = Vec::with_capacity(spec.positions.len());
    let mut w_mats = Vec::with_capacity(spec.positions.len());
    let mut eff_notionals = Vec::with_capacity(spec.positions.len());
    let mut gross_scaled_jtds = Vec::with_capacity(spec.positions.len());

    // Pool bucket consistency check: positions on the same pool must share a bucket or pool ID.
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

        // MAR22.29: DRC tranche RW uses M_T = 1.0Y to avoid double-counting spread migration.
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

    // Group position indices by `pool_id` for MAR22.30-31 offsetting and contiguous synthesis.
    let mut by_pool: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (idx, pos) in spec.positions.iter().enumerate() {
        by_pool.entry(pos.pool_id.as_str()).or_default().push(idx);
    }

    let mut net_scaled_mag = gross_scaled_jtds.clone();

    for indices in by_pool.values() {
        let mut endpoints = Vec::with_capacity(indices.len() * 2);
        for &idx in indices {
            endpoints.push(spec.positions[idx].attachment.val());
            endpoints.push(spec.positions[idx].detachment.val());
        }
        let nodes = build_pool_nodes(&endpoints);

        let mut slice_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut slice_edges: Vec<(usize, usize)> = Vec::new();
        let mut pos_slice_idx = Vec::with_capacity(indices.len());
        for &idx in indices {
            let u = find_node_idx(&nodes, spec.positions[idx].attachment.val());
            let v = find_node_idx(&nodes, spec.positions[idx].detachment.val());
            let e = *slice_map.entry((u, v)).or_insert_with(|| {
                let id = slice_edges.len();
                slice_edges.push((u, v));
                id
            });
            pos_slice_idx.push(e);
        }

        let num_slices = slice_edges.len();
        let mut init_long = vec![T::zero(); num_slices];
        let mut init_short = vec![T::zero(); num_slices];
        for (local_i, &idx) in indices.iter().enumerate() {
            let e = pos_slice_idx[local_i];
            if spec.positions[idx].is_long {
                init_long[e] += eff_notionals[idx];
            } else {
                init_short[e] += eff_notionals[idx];
            }
        }

        let mut rem_long = init_long.clone();
        let mut rem_short = init_short.clone();
        offset_tranche_slices_real(nodes.len(), &slice_edges, &mut rem_long, &mut rem_short);

        for (local_i, &idx) in indices.iter().enumerate() {
            let e = pos_slice_idx[local_i];
            let (rem, init) = if spec.positions[idx].is_long {
                (rem_long[e], init_long[e])
            } else {
                (rem_short[e], init_short[e])
            };
            net_scaled_mag[idx] = if rem.val() <= 0.0 || init.val() <= 0.0 {
                T::zero()
            } else if rem.val() == init.val() {
                gross_scaled_jtds[idx]
            } else {
                gross_scaled_jtds[idx] * exact_quotient(rem, init)
            };
        }
    }

    let mut pos_reports = Vec::with_capacity(spec.positions.len());
    let mut bucket_map: BTreeMap<u8, (T, T, T, T)> = BTreeMap::new();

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
        let entry = bucket_map
            .entry(pos.bucket_id)
            .or_insert_with(|| (T::zero(), T::zero(), T::zero(), T::zero()));
        if pos.is_long {
            entry.0 += net_mag;
            entry.2 += rw_drc * net_mag;
        } else {
            entry.1 += net_mag;
            entry.3 += rw_drc * net_mag;
        }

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
    for (bucket_id, (sum_l, sum_s, wl, ws)) in bucket_map {
        let denom = sum_l + sum_s;
        let hbr = if denom.val() <= 0.0 {
            T::zero()
        } else {
            exact_quotient(sum_l, denom)
        };
        let drc_b = (wl - hbr * ws).max_val(T::zero());
        if !drc_b.all_lanes_finite() {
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
    /// Bespoke or index tranche `[A, D]` (`MAR22.38`: gross `JTD` equals market value).
    Tranche {
        is_long: bool,
        attachment: T,
        detachment: T,
        pool_notional: T,
        market_value: T,
        approach: SecTrancheCapitalApproach<T>,
    },
    /// Untranched credit index exposure (`MAR22.38`: `raw_jtd = max(LGD * N + mtm_pnl, 0)`).
    UntranchedIndex {
        is_long: bool,
        index_notional: T,
        mtm_pnl: T,
        lgd: f64,
        default_risk_weight: f64,
    },
    /// Single-name CDS or bond constituent of an index/pool (`MAR22.41` decomposition weight).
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

/// Individual Correlation Trading Portfolio (`CTP`) position (`MAR22.36–45`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbCtpPosition<T: Real = f64> {
    pub position_id: String,
    /// CTP index bucket identifier (`>= 1`; bespoke pools with `<= 80%` overlap take standalone IDs).
    pub bucket_id: u32,
    /// Underlying index family or bespoke pool identifier for `[0, 1]` replication matching.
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
/// capital-structure index replication offsetting (`MAR22.40–41`), single portfolio-wide
/// `HBR_CTP`, and the statutory `0.5` negative-bucket floor (`MAR22.44–45`).
pub fn try_compute_frtb_ctp_drc<T: Real>(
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
                index_notional,
                mtm_pnl,
                lgd,
                default_risk_weight,
            } => {
                if !index_notional.all_lanes_finite()
                    || !mtm_pnl.all_lanes_finite()
                    || !lgd.is_finite()
                    || !default_risk_weight.is_finite()
                {
                    return Err(FrtbSecCtpError::NonFiniteInput(format!(
                        "non-finite untranched index input on '{}'",
                        pos.position_id
                    )));
                }
                if index_notional.val() < 0.0
                    || !(0.0..=1.0).contains(lgd)
                    || !(0.0..=1.0).contains(default_risk_weight)
                {
                    return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                        "invalid untranched index parameters on '{}'",
                        pos.position_id
                    )));
                }
                if index_notional.val() == 0.0 && mtm_pnl.val() > 0.0 {
                    return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                        "zero index_notional with positive mtm_pnl on '{}'",
                        pos.position_id
                    )));
                }
                let raw_jtd = (*index_notional * *lgd + *mtm_pnl).max_val(T::zero());
                is_long_vec.push(*is_long);
                w_mats.push(w_mat);
                drc_weights.push(T::from_f64(*default_risk_weight));
                eff_notionals.push(*index_notional * w_mat);
                gross_scaled_jtds.push(raw_jtd * w_mat);
            }
            FrtbCtpInstrumentKind::SingleNameConstituent {
                is_long,
                constituent_id,
                notional,
                mtm_pnl,
                lgd,
                default_risk_weight,
                index_decomposition_weight,
            } => {
                if constituent_id.trim().is_empty() {
                    return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                        "empty constituent_id on '{}'",
                        pos.position_id
                    )));
                }
                if !notional.all_lanes_finite()
                    || !mtm_pnl.all_lanes_finite()
                    || !lgd.is_finite()
                    || !default_risk_weight.is_finite()
                    || !index_decomposition_weight.is_finite()
                {
                    return Err(FrtbSecCtpError::NonFiniteInput(format!(
                        "non-finite constituent input on '{}'",
                        pos.position_id
                    )));
                }
                if notional.val() < 0.0
                    || !(0.0..=1.0).contains(lgd)
                    || !(0.0..=1.0).contains(default_risk_weight)
                    || *index_decomposition_weight <= 0.0
                    || *index_decomposition_weight > 1.0
                {
                    return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                        "invalid constituent parameters on '{}'",
                        pos.position_id
                    )));
                }
                if notional.val() == 0.0 && mtm_pnl.val() > 0.0 {
                    return Err(FrtbSecCtpError::InvalidSupervisoryParameter(format!(
                        "zero constituent notional with positive mtm_pnl on '{}'",
                        pos.position_id
                    )));
                }
                let raw_jtd = (*notional * *lgd + *mtm_pnl).max_val(T::zero());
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
        for (&cid, (_, c_indices)) in &sn_by_name {
            let mut l = T::zero();
            let mut s = T::zero();
            for &idx in c_indices {
                if is_long_vec[idx] {
                    l += eff_notionals[idx];
                } else {
                    s += eff_notionals[idx];
                }
            }
            sn_init_long.insert(cid, l);
            sn_init_short.insert(cid, s);
            let off = l.min_val(s);
            sn_rem_long.insert(cid, (l - off).max_val(T::zero()));
            sn_rem_short.insert(cid, (s - off).max_val(T::zero()));
        }

        // 2. Untranched index direct offsetting (`MAR22.40`).
        let mut idx_init_long = T::zero();
        let mut idx_init_short = T::zero();
        for &idx in &index_pos {
            if is_long_vec[idx] {
                idx_init_long += eff_notionals[idx];
            } else {
                idx_init_short += eff_notionals[idx];
            }
        }
        let idx_off = idx_init_long.min_val(idx_init_short);
        let mut idx_rem_long = (idx_init_long - idx_off).max_val(T::zero());
        let mut idx_rem_short = (idx_init_short - idx_off).max_val(T::zero());

        // Check if single-name constituents form a complete 100% decomposition (`sum w_c == 1`).
        let sn_weight_sum: f64 = sn_by_name.values().map(|(w, _)| *w).sum();
        let has_complete_sn = !sn_by_name.is_empty() && (sn_weight_sum - 1.0).abs() <= 1e-7;

        let mut sn_rep_long = if has_complete_sn {
            let mut iter = sn_by_name.iter();
            let (first_cid, (first_w, _)) = iter.next().unwrap();
            let mut m = sn_rem_long[first_cid] / *first_w;
            for (cid, (w, _)) in iter {
                m = m.min_val(sn_rem_long[cid] / *w);
            }
            m
        } else {
            T::zero()
        };
        let mut sn_rep_short = if has_complete_sn {
            let mut iter = sn_by_name.iter();
            let (first_cid, (first_w, _)) = iter.next().unwrap();
            let mut m = sn_rem_short[first_cid] / *first_w;
            for (cid, (w, _)) in iter {
                m = m.min_val(sn_rem_short[cid] / *w);
            }
            m
        } else {
            T::zero()
        };

        // Offset complete single-name index replication against opposing untranched index (`MAR22.41`).
        if sn_rep_long.val() > 0.0 && idx_rem_short.val() > 0.0 {
            let flow = sn_rep_long.min_val(idx_rem_short);
            idx_rem_short = (idx_rem_short - flow).max_val(T::zero());
            sn_rep_long = (sn_rep_long - flow).max_val(T::zero());
            for (cid, (w, _)) in &sn_by_name {
                let cur = sn_rem_long[cid];
                sn_rem_long.insert(cid, (cur - flow * *w).max_val(T::zero()));
            }
        }
        if sn_rep_short.val() > 0.0 && idx_rem_long.val() > 0.0 {
            let flow = sn_rep_short.min_val(idx_rem_long);
            idx_rem_long = (idx_rem_long - flow).max_val(T::zero());
            sn_rep_short = (sn_rep_short - flow).max_val(T::zero());
            for (cid, (w, _)) in &sn_by_name {
                let cur = sn_rem_short[cid];
                sn_rem_short.insert(cid, (cur - flow * *w).max_val(T::zero()));
            }
        }

        // 3. Tranche identical & contiguous synthesis (`MAR22.40`) + `[0, 1]` index replication (`MAR22.41`).
        if !tranche_pos.is_empty() {
            let mut endpoints = Vec::with_capacity(tranche_pos.len() * 2);
            for &idx in &tranche_pos {
                if let FrtbCtpInstrumentKind::Tranche {
                    attachment,
                    detachment,
                    ..
                } = &spec.positions[idx].instrument
                {
                    endpoints.push(attachment.val());
                    endpoints.push(detachment.val());
                }
            }
            let nodes = build_pool_nodes(&endpoints);
            let mut slice_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
            let mut slice_edges: Vec<(usize, usize)> = Vec::new();
            let mut pos_slice_idx = Vec::with_capacity(tranche_pos.len());
            for &idx in &tranche_pos {
                let (a_v, d_v) = match &spec.positions[idx].instrument {
                    FrtbCtpInstrumentKind::Tranche {
                        attachment,
                        detachment,
                        ..
                    } => (attachment.val(), detachment.val()),
                    _ => unreachable!(),
                };
                let u = find_node_idx(&nodes, a_v);
                let v = find_node_idx(&nodes, d_v);
                let e = *slice_map.entry((u, v)).or_insert_with(|| {
                    let id = slice_edges.len();
                    slice_edges.push((u, v));
                    id
                });
                pos_slice_idx.push(e);
            }

            let num_slices = slice_edges.len();
            let mut tr_init_long = vec![T::zero(); num_slices];
            let mut tr_init_short = vec![T::zero(); num_slices];
            for (local_i, &idx) in tranche_pos.iter().enumerate() {
                let e = pos_slice_idx[local_i];
                if is_long_vec[idx] {
                    tr_init_long[e] += eff_notionals[idx];
                } else {
                    tr_init_short[e] += eff_notionals[idx];
                }
            }

            let mut tr_rem_long = tr_init_long.clone();
            let mut tr_rem_short = tr_init_short.clone();
            offset_tranche_slices_real(
                nodes.len(),
                &slice_edges,
                &mut tr_rem_long,
                &mut tr_rem_short,
            );

            // Exhaustive `[0, 1]` capital-structure index replication (`MAR22.41`).
            let covers_zero_to_one = nodes.len() >= 2
                && nodes[0].abs() <= SLICE_ENDPOINT_TOL
                && (nodes[nodes.len() - 1] - 1.0).abs() <= SLICE_ENDPOINT_TOL;
            if covers_zero_to_one {
                let full_paths =
                    enumerate_simple_paths(nodes.len(), &slice_edges, 0, nodes.len() - 1);

                // Long `[0, 1]` tranche partition vs opposing short untranched index + short complete SN.
                for p in &full_paths {
                    let opp_cap = idx_rem_short + sn_rep_short;
                    if opp_cap.val() <= 0.0 {
                        break;
                    }
                    let mut path_cap = tr_rem_long[p[0]];
                    for &ei in &p[1..] {
                        path_cap = path_cap.min_val(tr_rem_long[ei]);
                    }
                    let flow = path_cap.min_val(opp_cap);
                    if flow.val() > 0.0 {
                        for &ei in p {
                            tr_rem_long[ei] = (tr_rem_long[ei] - flow).max_val(T::zero());
                        }
                        let use_idx = flow.min_val(idx_rem_short);
                        idx_rem_short = (idx_rem_short - use_idx).max_val(T::zero());
                        let use_sn = (flow - use_idx).max_val(T::zero());
                        if use_sn.val() > 0.0 && has_complete_sn {
                            sn_rep_short = (sn_rep_short - use_sn).max_val(T::zero());
                            for (cid, (w, _)) in &sn_by_name {
                                let cur = sn_rem_short[cid];
                                sn_rem_short.insert(cid, (cur - use_sn * *w).max_val(T::zero()));
                            }
                        }
                    }
                }

                // Short `[0, 1]` tranche partition vs opposing long untranched index + long complete SN.
                for p in &full_paths {
                    let opp_cap = idx_rem_long + sn_rep_long;
                    if opp_cap.val() <= 0.0 {
                        break;
                    }
                    let mut path_cap = tr_rem_short[p[0]];
                    for &ei in &p[1..] {
                        path_cap = path_cap.min_val(tr_rem_short[ei]);
                    }
                    let flow = path_cap.min_val(opp_cap);
                    if flow.val() > 0.0 {
                        for &ei in p {
                            tr_rem_short[ei] = (tr_rem_short[ei] - flow).max_val(T::zero());
                        }
                        let use_idx = flow.min_val(idx_rem_long);
                        idx_rem_long = (idx_rem_long - use_idx).max_val(T::zero());
                        let use_sn = (flow - use_idx).max_val(T::zero());
                        if use_sn.val() > 0.0 && has_complete_sn {
                            sn_rep_long = (sn_rep_long - use_sn).max_val(T::zero());
                            for (cid, (w, _)) in &sn_by_name {
                                let cur = sn_rem_long[cid];
                                sn_rem_long.insert(cid, (cur - use_sn * *w).max_val(T::zero()));
                            }
                        }
                    }
                }
            }

            // Scale tranche JTDs proportionally to remaining unhedged slice notional.
            for (local_i, &idx) in tranche_pos.iter().enumerate() {
                let e = pos_slice_idx[local_i];
                let (rem, init) = if is_long_vec[idx] {
                    (tr_rem_long[e], tr_init_long[e])
                } else {
                    (tr_rem_short[e], tr_init_short[e])
                };
                net_scaled_mag[idx] = if rem.val() <= 0.0 || init.val() <= 0.0 {
                    T::zero()
                } else if rem.val() == init.val() {
                    gross_scaled_jtds[idx]
                } else {
                    gross_scaled_jtds[idx] * exact_quotient(rem, init)
                };
            }
        }

        // Scale untranched index JTDs proportionally to remaining unhedged index notional.
        for &idx in &index_pos {
            let (rem, init) = if is_long_vec[idx] {
                (idx_rem_long, idx_init_long)
            } else {
                (idx_rem_short, idx_init_short)
            };
            net_scaled_mag[idx] = if rem.val() <= 0.0 || init.val() <= 0.0 {
                T::zero()
            } else if rem.val() == init.val() {
                gross_scaled_jtds[idx]
            } else {
                gross_scaled_jtds[idx] * exact_quotient(rem, init)
            };
        }

        // Scale single-name constituent JTDs proportionally to remaining unhedged notional.
        for (&cid, (_, c_indices)) in &sn_by_name {
            for &idx in c_indices {
                let (rem, init) = if is_long_vec[idx] {
                    (sn_rem_long[cid], sn_init_long[cid])
                } else {
                    (sn_rem_short[cid], sn_init_short[cid])
                };
                net_scaled_mag[idx] = if rem.val() <= 0.0 || init.val() <= 0.0 {
                    T::zero()
                } else if rem.val() == init.val() {
                    gross_scaled_jtds[idx]
                } else {
                    gross_scaled_jtds[idx] * exact_quotient(rem, init)
                };
            }
        }
    }

    // Aggregate across buckets and portfolio-wide `HBR_CTP` (`MAR22.44-45`).
    let mut pos_reports = Vec::with_capacity(n_pos);
    let mut bucket_acc: BTreeMap<u32, (T, T, T, T)> = BTreeMap::new();
    let mut total_long_jtd = T::zero();
    let mut total_abs_short_jtd = T::zero();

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
        let entry = bucket_acc
            .entry(pos.bucket_id)
            .or_insert_with(|| (T::zero(), T::zero(), T::zero(), T::zero()));
        if is_long {
            total_long_jtd += net_mag;
            entry.0 += net_mag;
            entry.2 += rw * net_mag;
        } else {
            total_abs_short_jtd += net_mag;
            entry.1 += net_mag;
            entry.3 += rw * net_mag;
        }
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

    let denom_ctp = total_long_jtd + total_abs_short_jtd;
    let portfolio_hbr = if denom_ctp.val() <= 0.0 {
        T::zero()
    } else {
        exact_quotient(total_long_jtd, denom_ctp)
    };

    let mut bucket_reports = Vec::with_capacity(bucket_acc.len());
    let mut sum_drc_b = T::zero();
    for (bucket_id, (sum_l, sum_s, wl, ws)) in bucket_acc {
        let n_b = wl - portfolio_hbr * ws;
        let drc_b = if n_b.val() >= 0.0 { n_b } else { n_b * 0.5 };
        if !n_b.all_lanes_finite() || !drc_b.all_lanes_finite() {
            return Err(FrtbSecCtpError::NonFiniteInput(format!(
                "non-finite CTP bucket DRC in bucket {bucket_id}"
            )));
        }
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
// 4. MAR21.58-70 Securitization SbM (CsrSecCtp & CsrSecNonCtp)
// ============================================================================

/// Securitization credit spread risk classes under `MAR21.58–70`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FrtbSecSbmRiskClass {
    /// `MAR21.58–61`: Correlation Trading Portfolio (`Buckets 1..=15` sector IG/HY + `Bucket 16` Other).
    CsrSecCtp,
    /// `MAR21.62–70`: Securitizations Non-CTP (`Buckets 1..=24` with `gamma_bc = 0` + `Bucket 25` Other).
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

    /// Bucket ID representing the `Other` sector (`16` for `CsrSecCtp`, `25` for `CsrSecNonCtp`),
    /// which aggregates via simple absolute sum without inter-bucket diversification.
    #[inline]
    pub const fn other_bucket_id(self) -> u8 {
        self.max_bucket_id()
    }
}

/// Factor-level metadata for building statutory `MAR21.58` / `MAR21.66` intra-bucket correlations.
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSecSbmFactorMeta {
    pub tranche_attachment: f64,
    pub tranche_detachment: f64,
    pub name_id: String,
    pub tenor_years: f64,
    pub curve_id: String,
}

/// Statutory `MAR21.58` intra-bucket correlation for `CsrSecCtp`:
/// `rho_kl = rho_tranche * rho_name * rho_tenor * rho_basis`.
#[inline]
pub fn csr_sec_ctp_intra_correlation(
    same_tranche: bool,
    same_name: bool,
    same_tenor: bool,
    same_curve: bool,
) -> f64 {
    let r_tranche = if same_tranche { 1.0 } else { 0.40 };
    let r_name = if same_name { 1.0 } else { 0.35 };
    let r_tenor = if same_tenor { 1.0 } else { 0.65 };
    let r_basis = if same_curve { 1.0 } else { 0.99 };
    r_tranche * r_name * r_tenor * r_basis
}

/// Statutory `MAR21.66` intra-bucket correlation for `CsrSecNonCtp`:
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

/// Constructs a symmetric positive-semidefinite intra-bucket correlation matrix from
/// [`FrtbSecSbmFactorMeta`] slices per `MAR21.58` (`CsrSecCtp`) or `MAR21.66` (`CsrSecNonCtp`).
pub fn build_csr_sec_intra_corr_matrix(
    risk_class: FrtbSecSbmRiskClass,
    factors: &[FrtbSecSbmFactorMeta],
) -> Vec<Vec<f64>> {
    let n = factors.len();
    let mut mat = vec![vec![0.0; n]; n];
    for i in 0..n {
        mat[i][i] = 1.0;
        for j in (i + 1)..n {
            let same_tranche = (factors[i].tranche_attachment - factors[j].tranche_attachment)
                .abs()
                <= 1e-4
                && (factors[i].tranche_detachment - factors[j].tranche_detachment).abs() <= 1e-4;
            let same_tenor = (factors[i].tenor_years - factors[j].tenor_years).abs() <= 1e-6;
            let same_curve = factors[i].curve_id == factors[j].curve_id;
            let rho = match risk_class {
                FrtbSecSbmRiskClass::CsrSecCtp => {
                    let same_name = factors[i].name_id == factors[j].name_id;
                    csr_sec_ctp_intra_correlation(same_tranche, same_name, same_tenor, same_curve)
                }
                FrtbSecSbmRiskClass::CsrSecNonCtp => {
                    csr_sec_non_ctp_intra_correlation(same_tranche, same_tenor, same_curve)
                }
            };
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
        9 | 10 => Ok(0.13),
        11 | 16 => Ok(0.16),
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

/// Statutory `MAR21.60` / `MAR21.57` baseline inter-bucket correlation `gamma_bc` for
/// `CsrSecCtp` buckets `1..=15` (`0.0` whenever `b == 16 || c == 16`).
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
    // MAR21.57 Table 3 sector correlations across sectors 1..=8 (`0..=7` zero-based).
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

/// Sensitivity bucket input for `MAR21.58–70` Securitization `SbM`.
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
    /// Intra-bucket baseline correlation matrix (`n x n` PSD for non-`Other` buckets;
    /// may be empty for the `Other` bucket or zero-factor buckets).
    pub intra_bucket_corr: Vec<Vec<f64>>,
    /// Optional separate Vega intra-bucket correlation matrix (`m x m` PSD); if `None`,
    /// reuses `intra_bucket_corr` when `m == n` or `[[1.0]]` when `m == 1`.
    pub vega_intra_bucket_corr: Option<Vec<Vec<f64>>>,
}

/// Portfolio specification for `MAR21.58–70` Securitization `SbM` (`CsrSecCtp` or `CsrSecNonCtp`).
#[derive(Clone, Debug, PartialEq)]
pub struct FrtbSecSbmSpec<T: Real = f64> {
    pub risk_class: FrtbSecSbmRiskClass,
    pub buckets: Vec<FrtbSecSbmBucket<T>>,
    /// Optional custom inter-bucket correlations `(bucket_b, bucket_c, gamma_bc)` for `CsrSecCtp`
    /// buckets `1..=15`. When `None`, statutory [`csr_sec_ctp_default_inter_bucket_corr`] is used
    /// for `CsrSecCtp` and `0.0` is enforced for `CsrSecNonCtp` (`MAR21.69`).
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

/// Output report for `MAR21.58–70` Securitization `SbM`.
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
    for i in 0..expected_n {
        for j in 0..expected_n {
            let x = matrix[i][j];
            if !x.is_finite() || !(-1.0..=1.0).contains(&x) {
                return Err(FrtbSecCtpError::InvalidCorrelationMatrix(format!(
                    "{label}: entry ({i},{j})={x} outside [-1, 1]"
                )));
            }
            if i == j && (x - 1.0).abs() > 1e-10 {
                return Err(FrtbSecCtpError::InvalidCorrelationMatrix(format!(
                    "{label}: diagonal ({i},{i})={x} must equal 1.0"
                )));
            }
            if (x - matrix[j][i]).abs() > 1e-10 {
                return Err(FrtbSecCtpError::InvalidCorrelationMatrix(format!(
                    "{label}: matrix is not symmetric at ({i},{j})"
                )));
            }
        }
    }
    let mut l = vec![vec![0.0; expected_n]; expected_n];
    for i in 0..expected_n {
        for j in 0..=i {
            let mut pivot = matrix[i][j];
            for k in 0..j {
                pivot -= l[i][k] * l[j][k];
            }
            if i == j {
                if pivot < -1e-10 || !pivot.is_finite() {
                    return Err(FrtbSecCtpError::InvalidCorrelationMatrix(format!(
                        "{label}: matrix is not positive semidefinite (pivot={pivot})"
                    )));
                }
                l[i][j] = pivot.max(0.0).sqrt();
            } else if l[j][j] > 1e-14 {
                l[i][j] = pivot / l[j][j];
            } else if pivot.abs() > 1e-10 {
                return Err(FrtbSecCtpError::InvalidCorrelationMatrix(format!(
                    "{label}: matrix is not positive semidefinite off-diagonal"
                )));
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CorrScenario {
    Low,
    Medium,
    High,
}

#[inline]
fn scale_corr(rho: f64, scen: CorrScenario) -> f64 {
    match scen {
        CorrScenario::Low => (2.0 * rho - 1.0).max(0.75 * rho).clamp(-1.0, 1.0),
        CorrScenario::Medium => rho.clamp(-1.0, 1.0),
        CorrScenario::High => (1.25 * rho).clamp(-1.0, 1.0),
    }
}

fn validate_sec_sbm_spec<T: Real>(
    spec: &FrtbSecSbmSpec<T>,
) -> Result<Vec<Vec<f64>>, FrtbSecCtpError> {
    let max_b = spec.risk_class.max_bucket_id();
    let other_b = spec.risk_class.other_bucket_id();
    let mut seen_buckets = BTreeSet::new();

    for b in &spec.buckets {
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

        if b.bucket_id == other_b {
            if !b.intra_bucket_corr.is_empty() {
                validate_psd_corr(
                    &b.intra_bucket_corr,
                    n,
                    &format!("bucket {} intra_bucket_corr", b.bucket_id),
                )?;
            }
            if let Some(ref vc) = b.vega_intra_bucket_corr
                && !vc.is_empty()
            {
                validate_psd_corr(
                    vc,
                    m,
                    &format!("bucket {} vega_intra_bucket_corr", b.bucket_id),
                )?;
            }
        } else {
            if n > 0 {
                validate_psd_corr(
                    &b.intra_bucket_corr,
                    n,
                    &format!("bucket {} intra_bucket_corr", b.bucket_id),
                )?;
            }
            if let Some(ref vc) = b.vega_intra_bucket_corr {
                validate_psd_corr(
                    vc,
                    m,
                    &format!("bucket {} vega_intra_bucket_corr", b.bucket_id),
                )?;
            } else if m > 1 && m != n {
                return Err(FrtbSecCtpError::DimensionMismatch(format!(
                    "bucket {} vega_intra_bucket_corr required when vega len ({m}) != delta len ({n})",
                    b.bucket_id
                )));
            }
        }
    }

    // Build & validate inter-bucket correlation table over active non-Other buckets.
    let active_non_other: Vec<u8> = spec
        .buckets
        .iter()
        .filter_map(|b| (b.bucket_id != other_b).then_some(b.bucket_id))
        .collect();
    let nb = active_non_other.len();
    let mut inter_mat = vec![vec![0.0; nb]; nb];
    for (u, row) in inter_mat.iter_mut().enumerate() {
        row[u] = 1.0;
    }

    match (&spec.risk_class, &spec.custom_inter_bucket_corr) {
        (FrtbSecSbmRiskClass::CsrSecNonCtp, Some(entries)) => {
            for &(l, r, g) in entries {
                if !g.is_finite() || g.abs() > 1e-12 {
                    return Err(FrtbSecCtpError::InvalidCorrelationMatrix(
                        "MAR21.69 requires gamma_bc = 0 across all CsrSecNonCtp buckets".into(),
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
                        active_non_other[u],
                        active_non_other[v],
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
                    let bu = active_non_other[u];
                    let bv = active_non_other[v];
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

#[inline]
fn safe_sqrt_nonneg<T: Real>(q: T) -> T {
    if q.val() <= 0.0 { T::zero() } else { q.sqrt() }
}

fn eval_sec_sbm_scenario<T: Real>(
    spec: &FrtbSecSbmSpec<T>,
    inter_mat: &[Vec<f64>],
    scen: CorrScenario,
) -> FrtbSecSbmScenarioBreakdown<T> {
    let other_b = spec.risk_class.other_bucket_id();

    let mut delta_rows: Vec<(T, T)> = Vec::new();
    let mut vega_rows: Vec<(T, T)> = Vec::new();
    let mut curv_rows: Vec<(T, T)> = Vec::new();

    let mut delta_other = T::zero();
    let mut vega_other = T::zero();
    let mut curv_other = T::zero();

    for b in &spec.buckets {
        if b.bucket_id == other_b {
            for (s, &rw) in b.delta_sensitivities.iter().zip(&b.delta_risk_weights) {
                delta_other += (*s * rw).abs();
            }
            for (s, &rw) in b.vega_sensitivities.iter().zip(&b.vega_risk_weights) {
                vega_other += (*s * rw).abs();
            }
            if !b.curvature_up_pnl.is_empty() {
                let mut sum_up = T::zero();
                let mut sum_dn = T::zero();
                for i in 0..b.delta_sensitivities.len() {
                    let rw = b.curvature_shock_weights[i];
                    let u = -b.curvature_up_pnl[i] + b.delta_sensitivities[i] * rw;
                    let d = -b.curvature_down_pnl[i] - b.delta_sensitivities[i] * rw;
                    sum_up += u.max_val(T::zero());
                    sum_dn += d.max_val(T::zero());
                }
                curv_other += sum_up.max_val(sum_dn);
            }
            continue;
        }

        // Delta within-bucket aggregation.
        let n = b.delta_sensitivities.len();
        if n == 0 {
            delta_rows.push((T::zero(), T::zero()));
        } else {
            let ws: Vec<T> = b
                .delta_sensitivities
                .iter()
                .zip(&b.delta_risk_weights)
                .map(|(&s, &rw)| s * rw)
                .collect();
            let s_b = ws.iter().copied().fold(T::zero(), |a, x| a + x);
            let mut q = T::zero();
            for i in 0..n {
                q += ws[i] * ws[i];
                for j in (i + 1)..n {
                    let rho = scale_corr(b.intra_bucket_corr[i][j], scen);
                    q += ws[i] * ws[j] * (2.0 * rho);
                }
            }
            delta_rows.push((safe_sqrt_nonneg(q), s_b));
        }

        // Vega within-bucket aggregation.
        let m = b.vega_sensitivities.len();
        if m == 0 {
            vega_rows.push((T::zero(), T::zero()));
        } else {
            let ws: Vec<T> = b
                .vega_sensitivities
                .iter()
                .zip(&b.vega_risk_weights)
                .map(|(&s, &rw)| s * rw)
                .collect();
            let s_b = ws.iter().copied().fold(T::zero(), |a, x| a + x);
            let mut q = T::zero();
            for i in 0..m {
                q += ws[i] * ws[i];
                for j in (i + 1)..m {
                    let base_rho = if let Some(ref vc) = b.vega_intra_bucket_corr {
                        vc[i][j]
                    } else {
                        b.intra_bucket_corr[i][j]
                    };
                    let rho = scale_corr(base_rho, scen);
                    q += ws[i] * ws[j] * (2.0 * rho);
                }
            }
            vega_rows.push((safe_sqrt_nonneg(q), s_b));
        }

        // Curvature within-bucket aggregation (`MAR21.98-99`).
        if b.curvature_up_pnl.is_empty() || n == 0 {
            curv_rows.push((T::zero(), T::zero()));
        } else {
            let mut cvr_up = Vec::with_capacity(n);
            let mut cvr_dn = Vec::with_capacity(n);
            for i in 0..n {
                let rw = b.curvature_shock_weights[i];
                cvr_up.push(-b.curvature_up_pnl[i] + b.delta_sensitivities[i] * rw);
                cvr_dn.push(-b.curvature_down_pnl[i] - b.delta_sensitivities[i] * rw);
            }
            let eval_dir = |xs: &[T]| -> (T, T) {
                let s_sum = xs.iter().copied().fold(T::zero(), |a, x| a + x);
                let mut q = T::zero();
                for i in 0..n {
                    let pos = xs[i].max_val(T::zero());
                    q += pos * pos;
                    for j in (i + 1)..n {
                        if !(xs[i].val() < 0.0 && xs[j].val() < 0.0) {
                            let rho = scale_corr(b.intra_bucket_corr[i][j], scen);
                            q += xs[i] * xs[j] * (2.0 * rho * rho);
                        }
                    }
                }
                (safe_sqrt_nonneg(q), s_sum)
            };
            let (k_up, s_up) = eval_dir(&cvr_up);
            let (k_dn, s_dn) = eval_dir(&cvr_dn);
            let chosen = if k_up.val() > k_dn.val()
                || (k_up.val() == k_dn.val() && s_up.val() >= s_dn.val())
            {
                (k_up, s_up)
            } else {
                (k_dn, s_dn)
            };
            curv_rows.push(chosen);
        }
    }

    let agg_linear = |rows: &[(T, T)]| -> T {
        if rows.is_empty() {
            return T::zero();
        }
        let nb = rows.len();
        if spec.risk_class == FrtbSecSbmRiskClass::CsrSecNonCtp {
            let mut q = T::zero();
            for &(k_b, _) in rows {
                q += k_b * k_b;
            }
            return safe_sqrt_nonneg(q);
        }
        let eval_inter = |cap_s: bool| -> T {
            let mut q = T::zero();
            for u in 0..nb {
                let (k_u, s_u0) = rows[u];
                q += k_u * k_u;
                let s_u = if cap_s {
                    s_u0.max_val(-k_u).min_val(k_u)
                } else {
                    s_u0
                };
                for v in (u + 1)..nb {
                    let (k_v, s_v0) = rows[v];
                    let s_v = if cap_s {
                        s_v0.max_val(-k_v).min_val(k_v)
                    } else {
                        s_v0
                    };
                    let gamma = scale_corr(inter_mat[u][v], scen);
                    q += s_u * s_v * (2.0 * gamma);
                }
            }
            q
        };
        let mut q = eval_inter(false);
        if q.val() < 0.0 {
            q = eval_inter(true);
        }
        safe_sqrt_nonneg(q)
    };

    let agg_curv = |rows: &[(T, T)]| -> T {
        if rows.is_empty() {
            return T::zero();
        }
        let nb = rows.len();
        let mut q = T::zero();
        for u in 0..nb {
            let (k_u, s_u) = rows[u];
            q += k_u * k_u;
            if spec.risk_class == FrtbSecSbmRiskClass::CsrSecCtp {
                for v in (u + 1)..nb {
                    let (_, s_v) = rows[v];
                    if !(s_u.val() < 0.0 && s_v.val() < 0.0) {
                        let gamma = scale_corr(inter_mat[u][v], scen);
                        q += s_u * s_v * (2.0 * gamma * gamma);
                    }
                }
            }
        }
        safe_sqrt_nonneg(q)
    };

    let delta = agg_linear(&delta_rows) + delta_other;
    let vega = agg_linear(&vega_rows) + vega_other;
    let curvature = agg_curv(&curv_rows) + curv_other;
    let total = delta + vega + curvature;

    FrtbSecSbmScenarioBreakdown {
        delta,
        vega,
        curvature,
        total,
    }
}

/// Evaluates the checked Basel III `MAR21.58–70` Securitization `SbM` charge (`CsrSecCtp`
/// or `CsrSecNonCtp`) across `Low`, `Medium`, and `High` correlation scenarios.
pub fn try_compute_frtb_sec_sbm<T: Real>(
    spec: &FrtbSecSbmSpec<T>,
) -> Result<FrtbSecSbmReport<T>, FrtbSecCtpError> {
    let inter_mat = validate_sec_sbm_spec(spec)?;
    let low = eval_sec_sbm_scenario(spec, &inter_mat, CorrScenario::Low);
    let medium = eval_sec_sbm_scenario(spec, &inter_mat, CorrScenario::Medium);
    let high = eval_sec_sbm_scenario(spec, &inter_mat, CorrScenario::High);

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

fn offset_tranche_slices_iv(
    num_nodes: usize,
    slice_edges: &[(usize, usize)],
    long_cap: &mut [Iv],
    short_cap: &mut [Iv],
) -> Result<(), FrtbSecCtpError> {
    // 1. Exact monotone interval subtraction for identical tranches (`max(L - S, 0)`).
    for e in 0..slice_edges.len() {
        let l = long_cap[e];
        let s = short_cap[e];
        long_cap[e] = l.sub(s)?.max_zero();
        short_cap[e] = s.sub(l)?.max_zero();
    }

    // 2. Contiguous synthesis along fixed deterministic simple-path order.
    for span in 1..num_nodes {
        for u in 0..(num_nodes - span) {
            let v = u + span;
            let paths = enumerate_simple_paths(num_nodes, slice_edges, u, v);
            if paths.len() < 2 {
                continue;
            }
            for p_long in &paths {
                for p_short in &paths {
                    if p_long.len() == 1 && p_short.len() == 1 {
                        continue;
                    }
                    let mut cap_l = long_cap[p_long[0]];
                    for &ei in &p_long[1..] {
                        cap_l = cap_l.min_iv(long_cap[ei]);
                    }
                    let mut cap_s = short_cap[p_short[0]];
                    for &ej in &p_short[1..] {
                        cap_s = cap_s.min_iv(short_cap[ej]);
                    }
                    let flow = cap_l.min_iv(cap_s);
                    if flow.hi > 0.0 {
                        for &ei in p_long {
                            long_cap[ei] = long_cap[ei].sub_nonneg(flow)?;
                        }
                        for &ej in p_short {
                            short_cap[ej] = short_cap[ej].sub_nonneg(flow)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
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
        mid_lots.push(0.5 * (lo + hi));
    }

    // Validate full structural consistency by running one primal check at the box midpoint.
    let _ = evaluate_ctp_drc_and_sbm_at_lots(base_drc, base_sbm, hedge_specs, &mid_lots)?;
    let inter_mat = validate_sec_sbm_spec(base_sbm)?;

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
        unit_jtd_per_notional: Iv,
        direct_jtd_if_zero_notional: Iv,
        kind: IvCtpKind,
    }

    let mut entries: Vec<IvCtpEntry> = Vec::new();
    let mut push_ctp_pos = |pos: &FrtbCtpPosition<f64>,
                            scale_iv: Iv,
                            flip_sign: bool|
     -> Result<(), FrtbSecCtpError> {
        if scale_iv.lo == 0.0 && scale_iv.hi == 0.0 {
            return Ok(());
        }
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
                let unit_j = if *pool_notional > 0.0 {
                    Iv::new(
                        div_dn(*market_value, *pool_notional)?.max(0.0),
                        div_up(*market_value, *pool_notional)?,
                    )?
                } else {
                    Iv::zero()
                };
                entries.push(IvCtpEntry {
                    bucket_id: pos.bucket_id,
                    pool_id: pos.pool_id.clone(),
                    is_long: if flip_sign { !*is_long } else { *is_long },
                    rw: rw_iv,
                    eff_notional: eff_n,
                    unit_jtd_per_notional: unit_j,
                    direct_jtd_if_zero_notional: Iv::zero(),
                    kind: IvCtpKind::Tranche {
                        a: *attachment,
                        d: *detachment,
                    },
                });
            }
            FrtbCtpInstrumentKind::UntranchedIndex {
                is_long,
                index_notional,
                mtm_pnl,
                lgd,
                default_risk_weight,
            } => {
                let raw_unit = Iv::point(*index_notional)?
                    .scale_scalar(*lgd)?
                    .add(Iv::point(*mtm_pnl)?)?
                    .max_zero();
                let eff_n = scale_iv.mul(Iv::point(*index_notional)?)?.mul(w_iv)?;
                let unit_j = if *index_notional > 0.0 {
                    Iv::new(
                        div_dn(raw_unit.lo, *index_notional)?.max(0.0),
                        div_up(raw_unit.hi, *index_notional)?,
                    )?
                } else {
                    Iv::zero()
                };
                entries.push(IvCtpEntry {
                    bucket_id: pos.bucket_id,
                    pool_id: pos.pool_id.clone(),
                    is_long: if flip_sign { !*is_long } else { *is_long },
                    rw: Iv::point(*default_risk_weight)?,
                    eff_notional: eff_n,
                    unit_jtd_per_notional: unit_j,
                    direct_jtd_if_zero_notional: Iv::zero(),
                    kind: IvCtpKind::UntranchedIndex,
                });
            }
            FrtbCtpInstrumentKind::SingleNameConstituent {
                is_long,
                constituent_id,
                notional,
                mtm_pnl,
                lgd,
                default_risk_weight,
                index_decomposition_weight,
            } => {
                let raw_unit = Iv::point(*notional)?
                    .scale_scalar(*lgd)?
                    .add(Iv::point(*mtm_pnl)?)?
                    .max_zero();
                let eff_n = scale_iv.mul(Iv::point(*notional)?)?.mul(w_iv)?;
                let unit_j = if *notional > 0.0 {
                    Iv::new(
                        div_dn(raw_unit.lo, *notional)?.max(0.0),
                        div_up(raw_unit.hi, *notional)?,
                    )?
                } else {
                    Iv::zero()
                };
                entries.push(IvCtpEntry {
                    bucket_id: pos.bucket_id,
                    pool_id: pos.pool_id.clone(),
                    is_long: if flip_sign { !*is_long } else { *is_long },
                    rw: Iv::point(*default_risk_weight)?,
                    eff_notional: eff_n,
                    unit_jtd_per_notional: unit_j,
                    direct_jtd_if_zero_notional: Iv::zero(),
                    kind: IvCtpKind::Constituent {
                        id: constituent_id.clone(),
                        weight: *index_decomposition_weight,
                    },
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

        let sn_w_sum: f64 = sn_by_name.values().map(|(w, _)| *w).sum();
        let has_complete_sn = !sn_by_name.is_empty() && (sn_w_sum - 1.0).abs() <= 1e-7;
        let div_w = |iv: Iv, w: f64| -> Result<Iv, FrtbSecCtpError> {
            Iv::new(div_dn(iv.lo, w)?.max(0.0), div_up(iv.hi, w)?)
        };
        let mut sn_rep_l = if has_complete_sn {
            let mut it = sn_by_name.iter();
            let (fc, (fw, _)) = it.next().unwrap();
            let mut m = div_w(sn_rem_l[fc], *fw)?;
            for (c, (w, _)) in it {
                m = m.min_iv(div_w(sn_rem_l[c], *w)?);
            }
            m
        } else {
            Iv::zero()
        };
        let mut sn_rep_s = if has_complete_sn {
            let mut it = sn_by_name.iter();
            let (fc, (fw, _)) = it.next().unwrap();
            let mut m = div_w(sn_rem_s[fc], *fw)?;
            for (c, (w, _)) in it {
                m = m.min_iv(div_w(sn_rem_s[c], *w)?);
            }
            m
        } else {
            Iv::zero()
        };

        if sn_rep_l.hi > 0.0 && idx_rem_s.hi > 0.0 {
            let flow = sn_rep_l.min_iv(idx_rem_s);
            idx_rem_s = idx_rem_s.sub_nonneg(flow)?;
            sn_rep_l = sn_rep_l.sub_nonneg(flow)?;
            for (c, (w, _)) in &sn_by_name {
                let next = sn_rem_l[c].sub_nonneg(flow.scale_scalar(*w)?)?;
                sn_rem_l.insert(c.clone(), next);
            }
        }
        if sn_rep_s.hi > 0.0 && idx_rem_l.hi > 0.0 {
            let flow = sn_rep_s.min_iv(idx_rem_l);
            idx_rem_l = idx_rem_l.sub_nonneg(flow)?;
            sn_rep_s = sn_rep_s.sub_nonneg(flow)?;
            for (c, (w, _)) in &sn_by_name {
                let next = sn_rem_s[c].sub_nonneg(flow.scale_scalar(*w)?)?;
                sn_rem_s.insert(c.clone(), next);
            }
        }

        if !tr_indices.is_empty() {
            let mut endpoints = Vec::with_capacity(tr_indices.len() * 2);
            for &idx in &tr_indices {
                if let IvCtpKind::Tranche { a, d } = entries[idx].kind {
                    endpoints.push(a);
                    endpoints.push(d);
                }
            }
            let nodes = build_pool_nodes(&endpoints);
            let mut slice_map: BTreeMap<(usize, usize), usize> = BTreeMap::new();
            let mut slice_edges: Vec<(usize, usize)> = Vec::new();
            let mut pos_slice = Vec::with_capacity(tr_indices.len());
            for &idx in &tr_indices {
                let (a, d) = match entries[idx].kind {
                    IvCtpKind::Tranche { a, d } => (a, d),
                    _ => unreachable!(),
                };
                let u = find_node_idx(&nodes, a);
                let v = find_node_idx(&nodes, d);
                let e = *slice_map.entry((u, v)).or_insert_with(|| {
                    let id = slice_edges.len();
                    slice_edges.push((u, v));
                    id
                });
                pos_slice.push(e);
            }

            let num_slices = slice_edges.len();
            let mut tr_init_l = vec![Iv::zero(); num_slices];
            let mut tr_init_s = vec![Iv::zero(); num_slices];
            for (loc, &idx) in tr_indices.iter().enumerate() {
                let e = pos_slice[loc];
                if entries[idx].is_long {
                    tr_init_l[e] = tr_init_l[e].add(entries[idx].eff_notional)?;
                } else {
                    tr_init_s[e] = tr_init_s[e].add(entries[idx].eff_notional)?;
                }
            }

            let mut tr_rem_l = tr_init_l.clone();
            let mut tr_rem_s = tr_init_s.clone();
            offset_tranche_slices_iv(nodes.len(), &slice_edges, &mut tr_rem_l, &mut tr_rem_s)?;

            let covers_01 = nodes.len() >= 2
                && nodes[0].abs() <= SLICE_ENDPOINT_TOL
                && (nodes[nodes.len() - 1] - 1.0).abs() <= SLICE_ENDPOINT_TOL;
            if covers_01 {
                let full_paths =
                    enumerate_simple_paths(nodes.len(), &slice_edges, 0, nodes.len() - 1);
                for p in &full_paths {
                    let opp = idx_rem_s.add(sn_rep_s)?;
                    if opp.hi <= 0.0 {
                        break;
                    }
                    let mut pcap = tr_rem_l[p[0]];
                    for &ei in &p[1..] {
                        pcap = pcap.min_iv(tr_rem_l[ei]);
                    }
                    let flow = pcap.min_iv(opp);
                    if flow.hi > 0.0 {
                        for &ei in p {
                            tr_rem_l[ei] = tr_rem_l[ei].sub_nonneg(flow)?;
                        }
                        let use_idx = flow.min_iv(idx_rem_s);
                        idx_rem_s = idx_rem_s.sub_nonneg(use_idx)?;
                        let use_sn = flow.sub_nonneg(use_idx)?;
                        if use_sn.hi > 0.0 && has_complete_sn {
                            sn_rep_s = sn_rep_s.sub_nonneg(use_sn)?;
                            for (c, (w, _)) in &sn_by_name {
                                let next = sn_rem_s[c].sub_nonneg(use_sn.scale_scalar(*w)?)?;
                                sn_rem_s.insert(c.clone(), next);
                            }
                        }
                    }
                }
                for p in &full_paths {
                    let opp = idx_rem_l.add(sn_rep_l)?;
                    if opp.hi <= 0.0 {
                        break;
                    }
                    let mut pcap = tr_rem_s[p[0]];
                    for &ei in &p[1..] {
                        pcap = pcap.min_iv(tr_rem_s[ei]);
                    }
                    let flow = pcap.min_iv(opp);
                    if flow.hi > 0.0 {
                        for &ei in p {
                            tr_rem_s[ei] = tr_rem_s[ei].sub_nonneg(flow)?;
                        }
                        let use_idx = flow.min_iv(idx_rem_l);
                        idx_rem_l = idx_rem_l.sub_nonneg(use_idx)?;
                        let use_sn = flow.sub_nonneg(use_idx)?;
                        if use_sn.hi > 0.0 && has_complete_sn {
                            sn_rep_l = sn_rep_l.sub_nonneg(use_sn)?;
                            for (c, (w, _)) in &sn_by_name {
                                let next = sn_rem_l[c].sub_nonneg(use_sn.scale_scalar(*w)?)?;
                                sn_rem_l.insert(c.clone(), next);
                            }
                        }
                    }
                }
            }

            // Enclose remaining JTD on each tranche entry.
            let scale_share = |entry_n: Iv,
                               unit_j: Iv,
                               rem_tot: Iv,
                               init_tot: Iv|
             -> Result<Iv, FrtbSecCtpError> {
                if rem_tot.hi <= 0.0 || entry_n.hi <= 0.0 || unit_j.hi <= 0.0 {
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
                let rem_n = entry_n.mul(Iv::new(frac_lo, frac_hi)?)?;
                rem_n.mul(unit_j)
            };

            for (loc, &idx) in tr_indices.iter().enumerate() {
                let e = pos_slice[loc];
                let (rem, init) = if entries[idx].is_long {
                    (tr_rem_l[e], tr_init_l[e])
                } else {
                    (tr_rem_s[e], tr_init_s[e])
                };
                rem_jtd_ivs[idx] = scale_share(
                    entries[idx].eff_notional,
                    entries[idx].unit_jtd_per_notional,
                    rem,
                    init,
                )?;
            }
        }

        let scale_share =
            |entry_n: Iv, unit_j: Iv, rem_tot: Iv, init_tot: Iv| -> Result<Iv, FrtbSecCtpError> {
                if rem_tot.hi <= 0.0 || entry_n.hi <= 0.0 || unit_j.hi <= 0.0 {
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
                entry_n.mul(Iv::new(frac_lo, frac_hi)?)?.mul(unit_j)
            };

        for &idx in &idx_indices {
            let (rem, init) = if entries[idx].is_long {
                (idx_rem_l, idx_init_l)
            } else {
                (idx_rem_s, idx_init_s)
            };
            rem_jtd_ivs[idx] = scale_share(
                entries[idx].eff_notional,
                entries[idx].unit_jtd_per_notional,
                rem,
                init,
            )?;
        }

        for (cid, (_, c_idxs)) in &sn_by_name {
            for &idx in c_idxs {
                let (rem, init) = if entries[idx].is_long {
                    (sn_rem_l[cid], sn_init_l[cid])
                } else {
                    (sn_rem_s[cid], sn_init_s[cid])
                };
                rem_jtd_ivs[idx] = scale_share(
                    entries[idx].eff_notional,
                    entries[idx].unit_jtd_per_notional,
                    rem,
                    init,
                )?
                .add(entries[idx].direct_jtd_if_zero_notional)?;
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
            div_up(tot_l.hi, add_dn(tot_l.hi, tot_s.lo)?.max(f64::MIN_POSITIVE))?.clamp(0.0, 1.0)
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

    let enclose_sbm_scenario = |scen: CorrScenario| -> Result<Iv, FrtbSecCtpError> {
        let mut delta_k_ivs: Vec<Iv> = Vec::new();
        let mut delta_s_base: Vec<Iv> = Vec::new();
        let mut delta_s_inc: Vec<Vec<Iv>> = vec![Vec::new(); h_len];

        let mut vega_k_ivs: Vec<Iv> = Vec::new();
        let mut vega_s_base: Vec<Iv> = Vec::new();
        let mut vega_s_inc: Vec<Vec<Iv>> = vec![Vec::new(); h_len];

        let mut curv_rows_iv: Vec<(Iv, Iv)> = Vec::new();

        let mut delta_other_iv = Iv::zero();
        let mut vega_other_iv = Iv::zero();
        let mut curv_other_iv = Iv::zero();

        for b in &base_sbm.buckets {
            // Collect per-lot increments targeting bucket `b.bucket_id`.
            let n = b.delta_sensitivities.len();
            let m = b.vega_sensitivities.len();
            let has_curv = !b.curvature_up_pnl.is_empty() && n > 0;

            let mut d_base_ws = Vec::with_capacity(n);
            for i in 0..n {
                d_base_ws.push(
                    Iv::point(b.delta_sensitivities[i])?.scale_scalar(b.delta_risk_weights[i])?,
                );
            }
            let mut d_inc_ws = vec![vec![Iv::zero(); n]; h_len];

            let mut v_base_ws = Vec::with_capacity(m);
            for i in 0..m {
                v_base_ws.push(
                    Iv::point(b.vega_sensitivities[i])?.scale_scalar(b.vega_risk_weights[i])?,
                );
            }
            let mut v_inc_ws = vec![vec![Iv::zero(); m]; h_len];

            let mut cu_base = Vec::with_capacity(if has_curv { n } else { 0 });
            let mut cd_base = Vec::with_capacity(if has_curv { n } else { 0 });
            if has_curv {
                for i in 0..n {
                    let rw = b.curvature_shock_weights[i];
                    let u = Iv::point(-b.curvature_up_pnl[i])?
                        .add(Iv::point(b.delta_sensitivities[i])?.scale_scalar(rw)?)?;
                    let d = Iv::point(-b.curvature_down_pnl[i])?
                        .sub(Iv::point(b.delta_sensitivities[i])?.scale_scalar(rw)?)?;
                    cu_base.push(u);
                    cd_base.push(d);
                }
            }
            let mut cu_inc = vec![vec![Iv::zero(); if has_curv { n } else { 0 }]; h_len];
            let mut cd_inc = vec![vec![Iv::zero(); if has_curv { n } else { 0 }]; h_len];

            for (h_idx, h) in hedge_specs.iter().enumerate() {
                for ds in h
                    .unit_sbm_deltas
                    .iter()
                    .filter(|ds| ds.bucket_id == b.bucket_id)
                {
                    for (i, &inc) in ds.delta_per_lot.iter().enumerate() {
                        let w_inc = Iv::point(inc)?.scale_scalar(b.delta_risk_weights[i])?;
                        d_inc_ws[h_idx][i] = d_inc_ws[h_idx][i].add(w_inc)?;
                        if has_curv {
                            let rw = b.curvature_shock_weights[i];
                            let s_shk = Iv::point(inc)?.scale_scalar(rw)?;
                            cu_inc[h_idx][i] = cu_inc[h_idx][i].add(s_shk)?;
                            cd_inc[h_idx][i] = cd_inc[h_idx][i].sub(s_shk)?;
                        }
                    }
                    for (i, &inc) in ds.vega_per_lot.iter().enumerate() {
                        let w_inc = Iv::point(inc)?.scale_scalar(b.vega_risk_weights[i])?;
                        v_inc_ws[h_idx][i] = v_inc_ws[h_idx][i].add(w_inc)?;
                    }
                    if has_curv {
                        for (i, &inc) in ds.curvature_up_pnl_per_lot.iter().enumerate() {
                            cu_inc[h_idx][i] = cu_inc[h_idx][i].sub(Iv::point(inc)?)?;
                        }
                        for (i, &inc) in ds.curvature_down_pnl_per_lot.iter().enumerate() {
                            cd_inc[h_idx][i] = cd_inc[h_idx][i].sub(Iv::point(inc)?)?;
                        }
                    }
                }
            }

            if b.bucket_id == other_b {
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
                    for i in 0..n {
                        let mut ui = cu_base[i];
                        let mut di = cd_base[i];
                        for h in 0..h_len {
                            ui = ui.add(cu_inc[h][i].mul(lot_ivs[h])?)?;
                            di = di.add(cd_inc[h][i].mul(lot_ivs[h])?)?;
                        }
                        up_sum = up_sum.add(ui.max_zero())?;
                        dn_sum = dn_sum.add(di.max_zero())?;
                    }
                    curv_other_iv = curv_other_iv.add(up_sum.max_iv(dn_sum))?;
                }
                continue;
            }

            // Non-Other Delta within-bucket.
            if n == 0 {
                delta_k_ivs.push(Iv::zero());
                delta_s_base.push(Iv::zero());
                for row in delta_s_inc.iter_mut().take(h_len) {
                    row.push(Iv::zero());
                }
            } else {
                let mut r_scen = vec![vec![1.0; n]; n];
                for i in 0..n {
                    for j in (i + 1)..n {
                        let c = scale_corr(b.intra_bucket_corr[i][j], scen);
                        r_scen[i][j] = c;
                        r_scen[j][i] = c;
                    }
                }
                let q_d = enclose_affine_quadratic_form(&d_base_ws, &d_inc_ws, &lot_ivs, &r_scen)?;
                delta_k_ivs.push(q_d.sqrt_nonneg()?);
                let mut sb = Iv::zero();
                for x in &d_base_ws {
                    sb = sb.add(*x)?;
                }
                delta_s_base.push(sb);
                for h in 0..h_len {
                    let mut sh = Iv::zero();
                    for x in &d_inc_ws[h] {
                        sh = sh.add(*x)?;
                    }
                    delta_s_inc[h].push(sh);
                }
            }

            // Non-Other Vega within-bucket.
            if m == 0 {
                vega_k_ivs.push(Iv::zero());
                vega_s_base.push(Iv::zero());
                for row in vega_s_inc.iter_mut().take(h_len) {
                    row.push(Iv::zero());
                }
            } else {
                let mut r_scen = vec![vec![1.0; m]; m];
                for i in 0..m {
                    for j in (i + 1)..m {
                        let base_c = if let Some(ref vc) = b.vega_intra_bucket_corr {
                            vc[i][j]
                        } else {
                            b.intra_bucket_corr[i][j]
                        };
                        let c = scale_corr(base_c, scen);
                        r_scen[i][j] = c;
                        r_scen[j][i] = c;
                    }
                }
                let q_v = enclose_affine_quadratic_form(&v_base_ws, &v_inc_ws, &lot_ivs, &r_scen)?;
                vega_k_ivs.push(q_v.sqrt_nonneg()?);
                let mut sb = Iv::zero();
                for x in &v_base_ws {
                    sb = sb.add(*x)?;
                }
                vega_s_base.push(sb);
                for h in 0..h_len {
                    let mut sh = Iv::zero();
                    for x in &v_inc_ws[h] {
                        sh = sh.add(*x)?;
                    }
                    vega_s_inc[h].push(sh);
                }
            }

            // Non-Other Curvature within-bucket.
            if !has_curv {
                curv_rows_iv.push((Iv::zero(), Iv::zero()));
            } else {
                let mut u_box = Vec::with_capacity(n);
                let mut d_box = Vec::with_capacity(n);
                for i in 0..n {
                    let mut ui = cu_base[i];
                    let mut di = cd_base[i];
                    for h in 0..h_len {
                        ui = ui.add(cu_inc[h][i].mul(lot_ivs[h])?)?;
                        di = di.add(cd_inc[h][i].mul(lot_ivs[h])?)?;
                    }
                    u_box.push(ui);
                    d_box.push(di);
                }
                let eval_curv_dir = |xs: &[Iv]| -> Result<(Iv, Iv), FrtbSecCtpError> {
                    let mut s_iv = Iv::zero();
                    let mut q_iv = Iv::zero();
                    for i in 0..n {
                        s_iv = s_iv.add(xs[i])?;
                        q_iv = q_iv.add(xs[i].max_zero().square()?)?;
                        for j in (i + 1)..n {
                            let rho = scale_corr(b.intra_bucket_corr[i][j], scen);
                            let two_rho2 = mul_up(2.0, mul_up(rho, rho)?)?;
                            let two_rho2_lo = mul_dn(2.0, mul_dn(rho, rho)?.max(0.0))?.max(0.0);
                            let c_iv = Iv::new(two_rho2_lo, two_rho2)?;
                            q_iv = q_iv.add(c_iv.mul(iv_psi_product(xs[i], xs[j])?)?)?;
                        }
                    }
                    Ok((q_iv.sqrt_nonneg()?, s_iv))
                };
                let (ku, su) = eval_curv_dir(&u_box)?;
                let (kd, sd) = eval_curv_dir(&d_box)?;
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
                            let g = scale_corr(inter_mat[u][v], scen);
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
                let g = scale_corr(inter_mat[u][v], scen);
                let two_g2 = Iv::new(
                    mul_dn(2.0, mul_dn(g, g)?.max(0.0))?.max(0.0),
                    mul_up(2.0, mul_up(g, g)?)?,
                )?;
                q_curv = q_curv
                    .add(two_g2.mul(iv_psi_product(curv_rows_iv[u].1, curv_rows_iv[v].1)?)?)?;
            }
        }
        let curv_inter = q_curv.sqrt_nonneg()?;

        delta_inter
            .add(delta_other_iv)?
            .add(vega_inter)?
            .add(vega_other_iv)?
            .add(curv_inter)?
            .add(curv_other_iv)
    };

    let low_iv = enclose_sbm_scenario(CorrScenario::Low)?;
    let med_iv = enclose_sbm_scenario(CorrScenario::Medium)?;
    let high_iv = enclose_sbm_scenario(CorrScenario::High)?;
    let sbm_total_iv = low_iv.max_iv(med_iv).max_iv(high_iv).max_zero();

    Ok((
        (drc_total_iv.lo, drc_total_iv.hi),
        (sbm_total_iv.lo, sbm_total_iv.hi),
    ))
}
