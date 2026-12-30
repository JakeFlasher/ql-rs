//! Basel SCO60 cryptoasset exposure treatment.
//!
//! The engine keeps the prudential classification supplied by the caller and
//! applies the portfolio-level Group 2 exposure limits, the Group 2a SA-CCR
//! crypto add-on proxy, and the Group 2b 1250% risk weight.  Group 1 assets
//! are reported separately because their credit/market treatment follows the
//! equivalent traditional asset under SCO60.

use crate::large_exposures::cash_sum;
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

/// One already-classified cryptoasset. Aggregate long and short amounts by
/// cryptoasset first. Supply delta equivalents for derivative limit exposures.
#[derive(Clone, Debug, PartialEq)]
pub struct CryptoassetExposure<T: Real = f64> {
    pub group: CryptoassetGroup,
    /// Aggregate long position in reporting currency.
    pub long_exposure: T,
    /// Aggregate short position in reporting currency.
    pub short_exposure: T,
    /// Group 2a aggregate adjusted notional before the maturity factor.
    /// For options supply the magnitude after supervisory delta adjustment.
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
    /// SCO60.98 supervisory volatility (120%) for calculating option delta
    /// upstream. This metadata is validated but never applied a second time.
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
    /// Group 2a RWA before the portfolio limit adjustment.
    pub group2a_rwa: T,
    /// Gross Group 2a excess after allocating the soft limit to Group 2b first.
    /// This diagnostic is independent of the SCO60.118 interpolation.
    pub group2a_soft_limit_excess: T,
    /// Signed change in RWA from applying the SCO60.118 interpolation.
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

// Round the statutory 1% and 2% thresholds once in cash. Keep the
// derivative of the supplied ratio and leave nonstandard quotes unchanged.
fn cash_limit<T: Real>(capital: T, ratio: T, standard: f64) -> T {
    let amount = capital * ratio;
    if ratio.val() == standard {
        amount + (capital.val() / standard.recip() - amount.val())
    } else {
        amount
    }
}

/// Evaluate SCO60 Group 1/2 treatment and portfolio exposure limits.
///
/// The Group 2a proxy applies the 32% supervisory factor to caller-supplied
/// delta-adjusted notionals. It treats each line as an independent add-on.
/// SCO60.118 interpolates between the pre-limit RWA and the Group 2b treatment
/// of the reported gross exposures, including the upper endpoint. The compact
/// input does not distinguish leveraged underlying amounts or supervisory add-ons.
/// Breach tests compare the unrounded sum of all Group 2 lines to the cash limits.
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
        let mut group2_exposure = group2a_exposure + group2b_exposure;
        let soft_limit = cash_limit(
            spec.tier1_capital,
            spec.group2_soft_limit,
            GROUP2_SOFT_LIMIT,
        );
        let hard_limit = cash_limit(
            spec.tier1_capital,
            spec.group2_hard_limit,
            GROUP2_HARD_LIMIT,
        );
        // A sum of n nonnegative amounts has relative error of order nε.
        // Recompute close comparisons before cancellation costs half the
        // precision. Only the exact sign of the excess decides a breach.
        let relative = spec.exposures.len() as f64 * f64::EPSILON.sqrt();
        let near = |x: T, limit: T| (x.val() - limit.val()).abs() <= relative * limit.val();
        let (soft_gap, hard_breach, group2a_soft_limit_excess) =
            if near(group2_exposure, soft_limit)
                || near(group2_exposure, hard_limit)
                || near(group2b_exposure, soft_limit)
            {
                let lines = |group| {
                    spec.exposures
                        .iter()
                        .filter(move |e| e.group == group)
                        .map(|e| e.long_exposure.max_val(e.short_exposure))
                };
                let a = lines(CryptoassetGroup::Group2a);
                let b = lines(CryptoassetGroup::Group2b);
                let gross = a.clone().chain(b.clone());
                group2a_exposure = cash_sum(a);
                group2b_exposure = cash_sum(b.clone());
                group2_exposure = cash_sum(gross.clone());
                let gap = cash_sum(gross.clone().chain([-soft_limit]));
                let hard = cash_sum(gross.map(|x| x.val()).chain([-hard_limit.val()])) > 0.;
                let excess = if cash_sum(b.map(|x| x.val()).chain([-soft_limit.val()])) > 0. {
                    group2a_exposure
                } else {
                    gap.max_val(T::zero())
                };
                (gap, hard, excess)
            } else {
                let allowance = (soft_limit - group2b_exposure).max_val(T::zero());
                (
                    group2_exposure - soft_limit,
                    group2_exposure.val() > hard_limit.val(),
                    (group2a_exposure - allowance).max_val(T::zero()),
                )
            };
        let soft_breach = soft_gap.val() > 0.;
        let share = if hard_breach {
            T::one()
        } else if soft_breach {
            soft_gap / (hard_limit - soft_limit)
        } else {
            T::zero()
        };
        // SCO60.118 footnote 19. Group 2b RWA is common to both endpoints.
        // Weight the endpoints directly to avoid subtracting the full pre-limit charge.
        let converted = group2a_exposure * share * GROUP2B_RISK_WEIGHT;
        let group2a_soft_limit_excess_rwa = converted - group2a_rwa * share;
        let total_rwa = group2b_rwa + (group2a_rwa * (T::one() - share) + converted);
        let report = CryptoassetReport {
            group1a_exposure,
            group1b_exposure,
            group2a_exposure,
            group2b_exposure,
            group2_exposure,
            group2_soft_limit: soft_limit,
            group2_hard_limit: hard_limit,
            group2_soft_limit_breached: soft_breach,
            group2_hard_limit_breached: hard_breach,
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
