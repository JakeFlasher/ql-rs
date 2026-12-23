//! Basel SCO60 cryptoasset exposure treatment.
//!
//! The engine keeps the prudential classification supplied by the caller and
//! applies the portfolio-level Group 2 exposure limits, the Group 2a SA-CCR
//! crypto add-on proxy, and the Group 2b 1250% risk weight.  Group 1 assets
//! are reported separately because their credit/market treatment follows the
//! equivalent traditional asset under SCO60.

use ql_ad::Real;
use thiserror::Error;

const GROUP2_SOFT_LIMIT: f64 = 0.01;
const GROUP2_HARD_LIMIT: f64 = 0.02;
const GROUP2B_RISK_WEIGHT: f64 = 12.5;
const GROUP2A_SUPERVISORY_FACTOR: f64 = 0.32;
const GROUP2A_OPTION_VOLATILITY: f64 = 1.20;
const SA_CCR_ALPHA: f64 = 1.4;
const TOTAL_CAPITAL_RATIO: f64 = 0.08;

/// SCO60.6 prudential cryptoasset classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CryptoassetGroup {
    /// Tokenised traditional asset satisfying the Group 1 conditions.
    Group1a,
    /// Cryptoasset with an effective stabilisation mechanism.
    Group1b,
    /// Group 2 asset passing the hedging-recognition criteria.
    Group2a,
    /// Group 2 asset receiving the conservative treatment.
    Group2b,
}

/// One already-classified cryptoasset position or netting-set line.
#[derive(Clone, Debug, PartialEq)]
pub struct CryptoassetExposure<T: Real = f64> {
    pub group: CryptoassetGroup,
    /// Aggregate long position in reporting currency.
    pub long_exposure: T,
    /// Aggregate short position in reporting currency.
    pub short_exposure: T,
    /// Adjusted notional used by the Group 2a SA-CCR add-on proxy; ignored otherwise.
    pub adjusted_notional: T,
    /// Replacement cost used by the Group 2a SA-CCR add-on proxy; ignored otherwise.
    pub replacement_cost: T,
    /// SA-CCR maturity factor for Group 2a, normally in (0, 1]; ignored otherwise.
    pub maturity_factor: T,
    /// Only Group 1a assets explicitly marked eligible can enter HQLA.
    pub hqla_eligible: bool,
}

/// Portfolio inputs for the SCO60 treatment.
#[derive(Clone, Debug, PartialEq)]
pub struct CryptoassetSpec<T: Real = f64> {
    pub tier1_capital: T,
    pub exposures: Vec<CryptoassetExposure<T>>,
    /// SCO60.98 crypto supervisory factor (32%).
    pub group2a_supervisory_factor: T,
    /// SCO60.98 supervisory option volatility (120%).
    pub group2a_option_volatility: T,
    /// SA-CCR alpha multiplier.
    pub sa_ccr_alpha: T,
    /// Caller-supplied risk weight for the Group 2a EAD proxy.
    pub group2a_risk_weight: T,
    /// Minimum total-capital ratio applied to the resulting RWA.
    pub total_capital_ratio: T,
    /// SCO60.117 1% Group 2 soft threshold.
    pub group2_soft_limit: T,
    /// SCO60.117 2% Group 2 hard limit.
    pub group2_hard_limit: T,
}

impl<T: Real> Default for CryptoassetSpec<T> {
    fn default() -> Self {
        Self {
            tier1_capital: T::zero(),
            exposures: Vec::new(),
            group2a_supervisory_factor: T::from_f64(GROUP2A_SUPERVISORY_FACTOR),
            group2a_option_volatility: T::from_f64(GROUP2A_OPTION_VOLATILITY),
            sa_ccr_alpha: T::from_f64(SA_CCR_ALPHA),
            group2a_risk_weight: T::one(),
            total_capital_ratio: T::from_f64(TOTAL_CAPITAL_RATIO),
            group2_soft_limit: T::from_f64(GROUP2_SOFT_LIMIT),
            group2_hard_limit: T::from_f64(GROUP2_HARD_LIMIT),
        }
    }
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum CryptoassetError {
    #[error("cryptoasset amount must be finite and non-negative: {0}")]
    InvalidAmount(&'static str),
    #[error("cryptoasset parameter is outside its SCO60 domain: {0}")]
    InvalidParameter(&'static str),
    #[error("Tier 1 capital must be positive")]
    ZeroTier1Capital,
    #[error("Group 2 limits must satisfy 0 <= soft < hard <= 1")]
    InvalidLimits,
    #[error("cryptoasset result is non-finite")]
    NonFiniteResult,
}

/// Portfolio-level report for SCO60 exposure and capital treatment.
#[derive(Clone, Debug, PartialEq)]
pub struct CryptoassetReport<T: Real = f64> {
    pub group1a_exposure: T,
    pub group1b_exposure: T,
    pub group2a_exposure: T,
    pub group2b_exposure: T,
    pub group2_exposure: T,
    pub group2_soft_limit: T,
    pub group2_hard_limit: T,
    pub group2_soft_limit_breached: bool,
    pub group2_hard_limit_breached: bool,
    pub group2a_pfe_add_on: T,
    pub group2a_ead: T,
    pub group2a_rwa: T,
    pub group2a_soft_limit_excess: T,
    pub group2a_soft_limit_excess_rwa: T,
    pub group2b_rwa: T,
    pub total_rwa: T,
    pub minimum_total_capital: T,
    pub group1a_hqla_value: T,
    pub group1_non_hqla_value: T,
}

#[inline]
fn finite<T: Real>(x: T) -> bool {
    x.all_lanes_finite()
}

#[inline]
fn nonnegative<T: Real>(x: T, name: &'static str) -> Result<(), CryptoassetError> {
    if !finite(x) || x.val() < 0.0 {
        Err(CryptoassetError::InvalidAmount(name))
    } else {
        Ok(())
    }
}

/// Evaluate SCO60 Group 1/2 treatment and portfolio exposure limits.
///
/// Group 2a uses the SCO60.98 32% supervisory factor and 120% supervisory
/// option volatility in a transparent SA-CCR-style PFE proxy.  This is not a
/// replacement for a full netting-set SA-CCR implementation.
pub fn try_evaluate_cryptoasset_exposures<T: Real>(
    spec: &CryptoassetSpec<T>,
) -> Result<CryptoassetReport<T>, CryptoassetError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        nonnegative(spec.tier1_capital, "tier1_capital")?;
        if spec.tier1_capital.val() <= 0.0 {
            return Err(CryptoassetError::ZeroTier1Capital);
        }
        for (value, name) in [
            (
                spec.group2a_supervisory_factor,
                "group2a_supervisory_factor",
            ),
            (spec.group2a_option_volatility, "group2a_option_volatility"),
            (spec.sa_ccr_alpha, "sa_ccr_alpha"),
            (spec.group2a_risk_weight, "group2a_risk_weight"),
            (spec.total_capital_ratio, "total_capital_ratio"),
            (spec.group2_soft_limit, "group2_soft_limit"),
            (spec.group2_hard_limit, "group2_hard_limit"),
        ] {
            nonnegative(value, name)?;
        }
        if spec.group2a_supervisory_factor.val() <= 0.0
            || spec.group2a_option_volatility.val() <= 0.0
            || spec.sa_ccr_alpha.val() <= 0.0
            || spec.group2a_risk_weight.val() <= 0.0
            || spec.total_capital_ratio.val() <= 0.0
        {
            return Err(CryptoassetError::InvalidParameter("positive parameter"));
        }
        if spec.group2_soft_limit.val() >= spec.group2_hard_limit.val()
            || spec.group2_hard_limit.val() > 1.0
        {
            return Err(CryptoassetError::InvalidLimits);
        }

        let mut group1a_exposure = T::zero();
        let mut group1b_exposure = T::zero();
        let mut group2a_exposure = T::zero();
        let mut group2b_exposure = T::zero();
        let mut group2a_pfe_add_on = T::zero();
        let mut group2a_ead = T::zero();
        let mut group2a_rwa = T::zero();
        let mut group2b_rwa = T::zero();
        let mut group1a_hqla_value = T::zero();
        let mut group1_non_hqla_value = T::zero();

        for exposure in &spec.exposures {
            nonnegative(exposure.long_exposure, "long_exposure")?;
            nonnegative(exposure.short_exposure, "short_exposure")?;
            let gross = exposure.long_exposure.max_val(exposure.short_exposure);
            match exposure.group {
                CryptoassetGroup::Group1a => {
                    group1a_exposure += gross;
                    if exposure.hqla_eligible {
                        group1a_hqla_value += exposure.long_exposure;
                    } else {
                        group1_non_hqla_value += gross;
                    }
                }
                CryptoassetGroup::Group1b => {
                    group1b_exposure += gross;
                    group1_non_hqla_value += gross;
                }
                CryptoassetGroup::Group2a => {
                    nonnegative(exposure.adjusted_notional, "adjusted_notional")?;
                    nonnegative(exposure.replacement_cost, "replacement_cost")?;
                    nonnegative(exposure.maturity_factor, "maturity_factor")?;
                    if exposure.maturity_factor.val() <= 0.0 || exposure.maturity_factor.val() > 1.0
                    {
                        return Err(CryptoassetError::InvalidParameter("maturity_factor"));
                    }
                    group2a_exposure += gross;
                    let pfe = spec.group2a_supervisory_factor
                        * spec.group2a_option_volatility
                        * exposure.adjusted_notional
                        * exposure.maturity_factor;
                    let ead = spec.sa_ccr_alpha * (exposure.replacement_cost + pfe);
                    group2a_pfe_add_on += pfe;
                    group2a_ead += ead;
                    group2a_rwa += ead * spec.group2a_risk_weight;
                }
                CryptoassetGroup::Group2b => {
                    group2b_exposure += gross;
                    group2b_rwa += gross * GROUP2B_RISK_WEIGHT;
                }
            }
        }
        let group2_exposure = group2a_exposure + group2b_exposure;
        let soft_limit = spec.tier1_capital * spec.group2_soft_limit;
        let hard_limit = spec.tier1_capital * spec.group2_hard_limit;
        // SCO60.118 applies Group 2b treatment to exposure above the 1%
        // threshold until the breach is restored. Allocate the threshold first
        // to Group 2b exposure, then apply the incremental 1250% uplift to the
        // remaining Group 2a excess. This is an aggregate proxy; callers should
        // aggregate each cryptoasset before supplying exposure lines.
        let group2a_allowance = (soft_limit - group2b_exposure).max_val(T::zero());
        let group2a_soft_limit_excess = (group2a_exposure - group2a_allowance).max_val(T::zero());
        let group2a_soft_limit_excess_rwa =
            (T::from_f64(GROUP2B_RISK_WEIGHT) - spec.group2a_risk_weight).max_val(T::zero())
                * group2a_soft_limit_excess;
        let total_rwa = group2a_rwa + group2b_rwa + group2a_soft_limit_excess_rwa;
        let report = CryptoassetReport {
            group1a_exposure,
            group1b_exposure,
            group2a_exposure,
            group2b_exposure,
            group2_exposure,
            group2_soft_limit: soft_limit,
            group2_hard_limit: hard_limit,
            group2_soft_limit_breached: group2_exposure > soft_limit,
            group2_hard_limit_breached: group2_exposure > hard_limit,
            group2a_pfe_add_on,
            group2a_ead,
            group2a_rwa,
            group2a_soft_limit_excess,
            group2a_soft_limit_excess_rwa,
            group2b_rwa,
            total_rwa,
            minimum_total_capital: total_rwa * spec.total_capital_ratio,
            group1a_hqla_value,
            group1_non_hqla_value,
        };
        let outputs = [
            report.group1a_exposure,
            report.group1b_exposure,
            report.group2a_exposure,
            report.group2b_exposure,
            report.group2_exposure,
            report.group2_soft_limit,
            report.group2_hard_limit,
            report.group2a_pfe_add_on,
            report.group2a_ead,
            report.group2a_rwa,
            report.group2a_soft_limit_excess,
            report.group2a_soft_limit_excess_rwa,
            report.group2b_rwa,
            report.total_rwa,
            report.minimum_total_capital,
            report.group1a_hqla_value,
            report.group1_non_hqla_value,
        ];
        if outputs.iter().copied().all(finite) {
            Ok(report)
        } else {
            Err(CryptoassetError::NonFiniteResult)
        }
    })
}

/// Infallible wrapper for callers that already satisfy the typed contract.
pub fn evaluate_cryptoasset_exposures<T: Real>(spec: &CryptoassetSpec<T>) -> CryptoassetReport<T> {
    try_evaluate_cryptoasset_exposures(spec)
        .expect("cryptoasset exposure inputs must satisfy the typed contract")
}
