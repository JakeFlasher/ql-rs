//! Checked Basel III liquidity ratios.
//!
//! The engines in this module intentionally keep jurisdictional choices
//! explicit.  The default haircuts and caps are the Basel LCR conventions
//! (LCR20/LCR30), while NSFR factors are supplied by the caller because they
//! depend on the asset and liability classification.  This is a calculation
//! service, not a determination of legal or supervisory applicability.

use ql_ad::Real;
use thiserror::Error;

/// Validation failures at the liquidity-ratio service boundary.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum LiquidityRatioError {
    #[error("non-finite liquidity input: {0}")]
    NonFinite(&'static str),
    #[error("negative liquidity input: {0}")]
    Negative(&'static str),
    #[error("invalid factor (must lie in [0,1]): {0}")]
    InvalidFactor(&'static str),
    #[error("invalid cap (must lie in [0,1)): {0}")]
    InvalidCap(&'static str),
    #[error("liquidity ratio floor must be finite and non-negative")]
    InvalidFloor,
    #[error("zero denominator: {0}")]
    ZeroDenominator(&'static str),
}

/// Basel LCR HQLA inputs.  Haircuts are configurable so national
/// discretions and asset-specific classifications are not hidden in code.
/// Basel defaults are 0% for level 1, 15% for level 2A and 50% for the
/// commonly used level 2B corporate/equity bucket.
#[derive(Clone, Debug, PartialEq)]
pub struct LcrHqlaSpec<T: Real = f64> {
    pub level1: T,
    pub level2a: T,
    pub level2b: T,
    pub level1_haircut: T,
    pub level2a_haircut: T,
    pub level2b_haircut: T,
}

impl<T: Real> LcrHqlaSpec<T> {
    pub fn basel(level1: T, level2a: T, level2b: T) -> Self {
        Self {
            level1,
            level2a,
            level2b,
            level1_haircut: T::zero(),
            level2a_haircut: T::from_f64(0.15),
            level2b_haircut: T::from_f64(0.50),
        }
    }
}

/// Basel LCR calculation specification.
#[derive(Clone, Debug, PartialEq)]
pub struct LcrSpec<T: Real = f64> {
    pub hqla: LcrHqlaSpec<T>,
    pub gross_outflows: T,
    pub contractual_inflows: T,
    /// Total level-2 cap, normally 40% under Basel LCR20.
    pub level2_cap: T,
    /// Level-2B sub-cap, normally 15% under Basel LCR20.
    pub level2b_cap: T,
    pub floor: T,
}

impl<T: Real> LcrSpec<T> {
    pub fn basel(hqla: LcrHqlaSpec<T>, gross_outflows: T, contractual_inflows: T) -> Self {
        Self {
            hqla,
            gross_outflows,
            contractual_inflows,
            level2_cap: T::from_f64(0.40),
            level2b_cap: T::from_f64(0.15),
            floor: T::one(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LcrReport<T: Real = f64> {
    pub adjusted_level1: T,
    pub adjusted_level2a: T,
    pub adjusted_level2b: T,
    pub capped_level2a: T,
    pub capped_level2b: T,
    pub hqla: T,
    pub eligible_inflows: T,
    pub net_cash_outflows: T,
    pub ratio: T,
    pub floor: T,
    pub floor_breached: bool,
}

fn validate_nonnegative<T: Real>(x: T, name: &'static str) -> Result<(), LiquidityRatioError> {
    if !x.all_lanes_finite() {
        Err(LiquidityRatioError::NonFinite(name))
    } else if x.val() < 0.0 {
        Err(LiquidityRatioError::Negative(name))
    } else {
        Ok(())
    }
}

fn validate_factor<T: Real>(x: T, name: &'static str) -> Result<(), LiquidityRatioError> {
    if !x.all_lanes_finite() {
        Err(LiquidityRatioError::NonFinite(name))
    } else if !(0.0..=1.0).contains(&x.val()) {
        Err(LiquidityRatioError::InvalidFactor(name))
    } else {
        Ok(())
    }
}

fn validate_cap<T: Real>(x: T, name: &'static str) -> Result<(), LiquidityRatioError> {
    if !x.all_lanes_finite() {
        Err(LiquidityRatioError::NonFinite(name))
    } else if !(0.0..1.0).contains(&x.val()) {
        Err(LiquidityRatioError::InvalidCap(name))
    } else {
        Ok(())
    }
}

/// Evaluate the checked Basel LCR.
pub fn try_evaluate_lcr<T: Real>(s: &LcrSpec<T>) -> Result<LcrReport<T>, LiquidityRatioError> {
    ql_ad::TapeScope::rollback_on_err(|| try_evaluate_lcr_inner(s))
}

fn try_evaluate_lcr_inner<T: Real>(s: &LcrSpec<T>) -> Result<LcrReport<T>, LiquidityRatioError> {
    for (value, name) in [
        (s.hqla.level1, "level1"),
        (s.hqla.level2a, "level2a"),
        (s.hqla.level2b, "level2b"),
        (s.gross_outflows, "gross_outflows"),
        (s.contractual_inflows, "contractual_inflows"),
    ] {
        validate_nonnegative(value, name)?;
    }
    for (value, name) in [
        (s.hqla.level1_haircut, "level1_haircut"),
        (s.hqla.level2a_haircut, "level2a_haircut"),
        (s.hqla.level2b_haircut, "level2b_haircut"),
    ] {
        validate_factor(value, name)?;
    }
    validate_cap(s.level2_cap, "level2_cap")?;
    validate_cap(s.level2b_cap, "level2b_cap")?;
    if !s.floor.all_lanes_finite() || s.floor.val() < 0.0 {
        return Err(LiquidityRatioError::InvalidFloor);
    }
    if s.gross_outflows.val() <= 0.0 {
        return Err(LiquidityRatioError::ZeroDenominator("gross_outflows"));
    }

    let one = T::one();
    let l1 = s.hqla.level1 * (one - s.hqla.level1_haircut);
    let l2a = s.hqla.level2a * (one - s.hqla.level2a_haircut);
    let l2b = s.hqla.level2b * (one - s.hqla.level2b_haircut);

    // First apply the level-2B sub-cap, then the aggregate level-2 cap.  The
    // latter is expressed against level 1 (c/(1-c)); preserving 2A before
    // 2B follows the Basel quality ordering when the cap binds.
    let b_cap = (s.level2b_cap / (one - s.level2b_cap)) * (l1 + l2a);
    let b_after_subcap = l2b.min_val(b_cap.max_val(T::zero()));
    let l2_cap = (s.level2_cap / (one - s.level2_cap)) * l1;
    let l2_used = (l2a + b_after_subcap).min_val(l2_cap.max_val(T::zero()));
    let used_a = l2a.min_val(l2_used);
    let used_b = b_after_subcap.min_val((l2_used - used_a).max_val(T::zero()));
    let hqla = l1 + used_a + used_b;

    let inflow_cap = s.gross_outflows * T::from_f64(0.75);
    let eligible_inflows = s.contractual_inflows.min_val(inflow_cap);
    let net_cash_outflows = (s.gross_outflows - eligible_inflows).max_val(T::zero());
    if net_cash_outflows.val() <= 0.0 {
        return Err(LiquidityRatioError::ZeroDenominator("net_cash_outflows"));
    }
    let ratio = hqla / net_cash_outflows;
    let report = LcrReport {
        adjusted_level1: l1,
        adjusted_level2a: l2a,
        adjusted_level2b: l2b,
        capped_level2a: used_a,
        capped_level2b: used_b,
        hqla,
        eligible_inflows,
        net_cash_outflows,
        ratio,
        floor: s.floor,
        floor_breached: ratio.val() < s.floor.val(),
    };
    if [
        report.adjusted_level1,
        report.adjusted_level2a,
        report.adjusted_level2b,
        report.capped_level2a,
        report.capped_level2b,
        report.hqla,
        report.eligible_inflows,
        report.net_cash_outflows,
        report.ratio,
        report.floor,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
    {
        return Err(LiquidityRatioError::NonFinite("LCR result"));
    }
    Ok(report)
}

/// Amount/factor pair used by the NSFR available- and required-funding sums.
#[derive(Clone, Debug, PartialEq)]
pub struct NsfrBucket<T: Real = f64> {
    pub amount: T,
    pub factor: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NsfrSpec<T: Real = f64> {
    pub available_stable_funding: Vec<NsfrBucket<T>>,
    pub required_stable_funding: Vec<NsfrBucket<T>>,
    pub floor: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NsfrReport<T: Real = f64> {
    pub available_stable_funding: T,
    pub required_stable_funding: T,
    pub ratio: T,
    pub floor: T,
    pub floor_breached: bool,
}

/// Evaluate NSFR as ASF/RSF using caller-supplied Basel asset/liability
/// classification factors.  This keeps national implementation choices out of
/// the engine while preserving the regulatory 100% floor by default in tests.
pub fn try_evaluate_nsfr<T: Real>(s: &NsfrSpec<T>) -> Result<NsfrReport<T>, LiquidityRatioError> {
    ql_ad::TapeScope::rollback_on_err(|| try_evaluate_nsfr_inner(s))
}

fn try_evaluate_nsfr_inner<T: Real>(s: &NsfrSpec<T>) -> Result<NsfrReport<T>, LiquidityRatioError> {
    if !s.floor.all_lanes_finite() || s.floor.val() < 0.0 {
        return Err(LiquidityRatioError::InvalidFloor);
    }
    let sum = |buckets: &[NsfrBucket<T>], side: &'static str| {
        buckets.iter().try_fold(T::zero(), |sum, b| {
            validate_nonnegative(b.amount, side)?;
            validate_factor(b.factor, side)?;
            Ok(sum + b.amount * b.factor)
        })
    };
    let asf = sum(&s.available_stable_funding, "ASF bucket")?;
    let rsf = sum(&s.required_stable_funding, "RSF bucket")?;
    if rsf.val() <= 0.0 {
        return Err(LiquidityRatioError::ZeroDenominator(
            "required_stable_funding",
        ));
    }
    let ratio = asf / rsf;
    let report = NsfrReport {
        available_stable_funding: asf,
        required_stable_funding: rsf,
        ratio,
        floor: s.floor,
        floor_breached: ratio.val() < s.floor.val(),
    };
    if [
        report.available_stable_funding,
        report.required_stable_funding,
        report.ratio,
        report.floor,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
    {
        return Err(LiquidityRatioError::NonFinite("NSFR result"));
    }
    Ok(report)
}
