//! Checked SA-CCR and capital/profile compatibility conventions.
//!
//! The V15 cap uses a legacy leverage proxy. For Basel derivative exposure
//! with eligible cash VM use [`SaCcrCapitalV15Spec::try_lev30_derivative_exposure`].
//! Use [`crate::sa_cva`] for sensitivities-based Basel SA-CVA.

use ql_ad::Real;
use ql_math::sample_moments::OrderedRiskSum;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegulatoryProfileV15 {
    /// Basel III CRE52 / MAR50 / MAR21-23 consolidated framework (effective 2023-01-01).
    BaselIII2023,
    /// China NFRA Commercial Bank Capital Management Measures (Order No. 4, 2023; effective 2024-01-01).
    NfraOrder4_2023,
}

impl RegulatoryProfileV15 {
    pub fn alpha(self) -> f64 {
        1.4
    }

    pub fn pfe_floor(self) -> f64 {
        0.05
    }

    pub fn pfe_gamma(self) -> f64 {
        0.95
    }

    /// Basel BA comparison scalar, also retained by the legacy NFRA profile.
    pub fn cva_discount_scalar(self) -> f64 {
        0.65
    }

    pub fn supervisory_factor(self, class: SaCcrAssetClassV15, rating_bucket: u8) -> f64 {
        match class {
            SaCcrAssetClassV15::InterestRate => 0.005,
            SaCcrAssetClassV15::ForeignExchange => 0.04,
            SaCcrAssetClassV15::CreditSingleName => match self {
                Self::BaselIII2023 => match rating_bucket {
                    0 => 0.0038,
                    1 => 0.0042,
                    2 => 0.0054,
                    3 => 0.0106,
                    4 => 0.016,
                    _ => 0.06,
                },
                Self::NfraOrder4_2023 => match rating_bucket {
                    0 => 0.0038,
                    1 => 0.0042,
                    2 => 0.0054,
                    3 => 0.0106,
                    4 => 0.016,
                    255 => 0.010,
                    _ => 0.06,
                },
            },
            SaCcrAssetClassV15::CreditIndex => {
                if rating_bucket <= 2 {
                    0.0038
                } else {
                    0.0106
                }
            }
            SaCcrAssetClassV15::EquitySingleName => match self {
                Self::BaselIII2023 | Self::NfraOrder4_2023 => 0.32,
            },
            SaCcrAssetClassV15::EquityIndex => 0.20,
            SaCcrAssetClassV15::Commodity => {
                if rating_bucket == 1 {
                    0.40
                } else {
                    0.18
                }
            }
        }
    }

    pub fn correlation(self, class: SaCcrAssetClassV15) -> f64 {
        match class {
            SaCcrAssetClassV15::InterestRate => 0.50,
            SaCcrAssetClassV15::ForeignExchange => 0.50,
            SaCcrAssetClassV15::CreditSingleName => 0.50,
            SaCcrAssetClassV15::CreditIndex => 0.80,
            SaCcrAssetClassV15::EquitySingleName => 0.50,
            SaCcrAssetClassV15::EquityIndex => 0.80,
            SaCcrAssetClassV15::Commodity => 0.40,
        }
    }

    pub fn default_ig_corporate_ccr_rw(self) -> f64 {
        match self {
            Self::BaselIII2023 => 0.65,
            Self::NfraOrder4_2023 => 0.75,
        }
    }

    pub fn default_grade_a_bank_ccr_rw(self) -> f64 {
        match self {
            Self::BaselIII2023 => 0.30,
            Self::NfraOrder4_2023 => 0.40,
        }
    }

    pub fn default_ig_financial_cva_rw(self) -> f64 {
        match self {
            Self::BaselIII2023 | Self::NfraOrder4_2023 => 0.05,
        }
    }

    /// Proxy weight; use [`crate::sa_cva`] sector tables for published MAR50 weights.
    pub fn default_hy_corporate_cva_rw(self) -> f64 {
        match self {
            Self::BaselIII2023 => 0.030,
            Self::NfraOrder4_2023 => 0.035,
        }
    }

    /// Historical raw-weight compatibility mapping, not a legal classification.
    pub fn effective_counterparty_rw_ccr(self, raw_rw: f64) -> f64 {
        if raw_rw == 0.0 {
            return 0.0;
        }
        match self {
            Self::BaselIII2023 => raw_rw,
            Self::NfraOrder4_2023 => {
                if (raw_rw - 0.65).abs() <= 1e-12 {
                    0.75
                } else if (raw_rw - 0.30).abs() <= 1e-12 {
                    0.40
                } else {
                    raw_rw
                }
            }
        }
    }

    /// Raw-weight compatibility mapping; [`crate::sa_cva`] uses typed sector tables.
    pub fn effective_cva_bucket_risk_weight(self, raw_cva_rw: f64) -> f64 {
        if raw_cva_rw == 0.0 {
            return 0.0;
        }
        match self {
            Self::BaselIII2023 => raw_cva_rw,
            Self::NfraOrder4_2023 => {
                if (raw_cva_rw - 0.005).abs() <= 1e-12 {
                    0.007
                } else if (raw_cva_rw - 0.020).abs() <= 1e-12 {
                    0.025
                } else if (raw_cva_rw - 0.030).abs() <= 1e-12 {
                    0.035
                } else {
                    raw_cva_rw
                }
            }
        }
    }

    pub fn cva_maturity_discount_factor(effective_maturity_years: f64) -> f64 {
        crate::sa_cva::phi1_decay_v16(0.05 * effective_maturity_years)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SaCcrAssetClassV15 {
    InterestRate,
    ForeignExchange,
    CreditSingleName,
    CreditIndex,
    EquitySingleName,
    EquityIndex,
    Commodity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SaCcrOptionKindV15 {
    Linear,
    BoughtCall,
    SoldCall,
    BoughtPut,
    SoldPut,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCcrTradeV15<T: Real = f64> {
    pub trade_id: String,
    pub netting_set_id: String,
    pub asset_class: SaCcrAssetClassV15,
    pub hedging_set: String,
    pub risk_factor_id: String,
    /// Credit single-name buckets 0..5 denote AAA/AA, A, BBB, BB, B,
    /// and CCC. Index buckets 0..2 are IG. Commodity bucket 1 is power.
    pub credit_or_equity_rating_bucket: u8,
    pub adjusted_notional_reporting: T,
    pub supervisory_delta_sign: f64,
    pub option_kind: SaCcrOptionKindV15,
    pub option_underlying_price: T,
    pub option_strike: f64,
    /// Scenario override. Use `None` for the CRE52.72 table.
    pub option_volatility_override: Option<f64>,
    /// For options V15 takes `end_years - start_years` as both remaining
    /// maturity and time to last exercise. Use [`crate::SaCcrOptionSpec`]
    /// and [`crate::SaCcrTrade`] where separate clocks are required.
    pub start_years: f64,
    pub end_years: f64,
    pub mtm_reporting: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCcrMarginAgreementV15<T: Real = f64> {
    pub margined: bool,
    pub collateral_held_reporting: T, // C: positive = net collateral held by bank against V
    pub threshold_reporting: T,       // TH >= 0
    pub mta_reporting: T,             // MTA >= 0
    pub nica_reporting: T,            // NICA (signed)
    pub mpor_business_days: usize,    // >= 10 bilateral, >= 20 large/illiquid or disputed
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCcrNettingSetSpecV15<T: Real = f64> {
    pub netting_set_id: String,
    pub counterparty_id: String,
    pub cva_bucket_risk_weight: f64,
    pub counterparty_rw_ccr: f64, // Standardized CCR risk weight (e.g. 0.20..1.50; NFRA vs Basel)
    pub effective_maturity_years: f64,
    pub margin: Option<SaCcrMarginAgreementV15<T>>,
    pub trades: Vec<SaCcrTradeV15<T>>,
}

#[derive(Clone, Debug, PartialEq)]
/// Legacy JTD/leverage proxy: `market_value` is retained, not reinterpreted as P&L.
pub struct FrtbJumpToDefaultPositionV15<T: Real = f64> {
    pub position_id: String,
    pub obligor_id: String,
    pub bucket_risk_weight: f64,
    pub lgd: f64,
    pub notional_or_face: T,
    pub market_value: T,
    pub is_long_credit_exposure: bool,
    pub rrao_notional: T,
    pub rrao_exotic_weight: f64, // 0.01 exotic, 0.001 other residual, 0.0 none
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCcrCapitalCapsV15 {
    pub max_total_ead: Option<f64>,
    pub max_total_rwa: Option<f64>,
    /// Cap on the V15 search proxy, EAD + DRC + RRAO. Not a LEV30 limit.
    pub max_leverage_exposure: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCcrCapitalV15Spec<T: Real = f64> {
    pub profile: RegulatoryProfileV15,
    pub capital_ratio_requirement: f64, // e.g. 0.08 + buffers
    pub kva_hurdle_rate: f64,
    pub kva_horizon_years: f64,
    pub kva_discount_factor: T,
    pub netting_sets: Vec<SaCcrNettingSetSpecV15<T>>,
    pub frtb_positions: Vec<FrtbJumpToDefaultPositionV15<T>>,
    pub caps: SaCcrCapitalCapsV15,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaCcrCapStatusV15 {
    pub ead_ok: bool,
    pub rwa_ok: bool,
    /// Whether the V15 leverage proxy passed its configured cap.
    pub leverage_ok: bool,
}

impl SaCcrCapStatusV15 {
    pub fn is_feasible(self) -> bool {
        self.ead_ok && self.rwa_ok && self.leverage_ok
    }
}

/// Basel margined sets report the binding CRE52.2 calculation, retaining the
/// margined components at equality and flagging the boundary. The hypothetical
/// unmargined calculation retains signed cash NICA and excludes variation margin.
#[derive(Clone, Debug, PartialEq)]
pub struct SaCcrNettingSetReportV15<T: Real = f64> {
    pub netting_set_id: String,
    pub net_mtm_v: T,
    pub net_collateral_c: T,
    pub replacement_cost: T,
    pub addon_aggregate: T,
    pub multiplier: T,
    pub pfe: T,
    pub ead: T,
    pub ccr_rwa: T,
    pub non_differentiable: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SaCcrCapitalV15Report<T: Real = f64> {
    pub profile: RegulatoryProfileV15,
    pub netting_sets: Vec<SaCcrNettingSetReportV15<T>>,
    pub total_rc: T,
    pub total_pfe: T,
    pub total_ead: T,
    pub ccr_rwa: T,
    pub ba_cva_capital: T,
    pub cva_rwa: T,
    pub frtb_drc_capital: T,
    pub frtb_rrao_capital: T,
    pub market_rwa: T,
    pub total_rwa: T,
    /// V15 search proxy, EAD + DRC + RRAO. For LEV30 use
    /// [`SaCcrCapitalV15Spec::try_lev30_derivative_exposure`].
    pub leverage_exposure: T,
    pub required_capital: T,
    pub kva_charge: T,
    pub cap_status: SaCcrCapStatusV15,
    pub non_differentiable: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SaCcrCapitalV15Error {
    EmptyPortfolio,
    DuplicateIdentifier(String),
    InvalidParameter(String),
    NonFiniteInput(String),
}

impl std::fmt::Display for SaCcrCapitalV15Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptyPortfolio => f.write_str("SA-CCR portfolio is empty"),
            Self::DuplicateIdentifier(id) => write!(f, "duplicate or invalid identifier: {id}"),
            Self::InvalidParameter(name) => write!(f, "invalid SA-CCR parameter: {name}"),
            Self::NonFiniteInput(name) => write!(f, "non-finite SA-CCR input: {name}"),
        }
    }
}

impl std::error::Error for SaCcrCapitalV15Error {}

fn invalid<T: Real>(name: &str, x: T) -> Result<(), SaCcrCapitalV15Error> {
    if !x.all_lanes_finite() {
        Err(SaCcrCapitalV15Error::NonFiniteInput(name.to_owned()))
    } else {
        Ok(())
    }
}

fn finite_f64(name: &str, x: f64) -> Result<(), SaCcrCapitalV15Error> {
    if x.is_finite() {
        Ok(())
    } else {
        Err(SaCcrCapitalV15Error::NonFiniteInput(name.to_owned()))
    }
}

fn checked_max<T: Real>(a: T, b: T, nondiff: &mut bool) -> T {
    if a.val() > b.val() {
        a
    } else if b.val() > a.val() {
        b
    } else {
        *nondiff = true;
        a
    }
}

fn checked_sqrt_nonnegative<T: Real>(x: T, nondiff: &mut bool) -> T {
    if x.val() < 0.0 {
        *nondiff = true;
        T::zero()
    } else if x.val() == 0.0 {
        if x.has_nonzero_derivative_lanes() {
            *nondiff = true;
        }
        T::zero()
    } else {
        x.sqrt()
    }
}

fn checked_abs<T: Real>(x: T, nondiff: &mut bool) -> T {
    if x.val() == 0.0 && x.has_nonzero_derivative_lanes() {
        *nondiff = true;
    }
    x.abs()
}

fn mark_zero_active<T: Real>(x: T, nondiff: &mut bool) {
    if x.val() == 0.0 && x.has_nonzero_derivative_lanes() {
        *nondiff = true;
    }
}

/// CRE52.31 uses remaining maturity for end-paid linear contracts. Options
/// and the NFRA compatibility profile retain their tenor-based timing.
#[doc(hidden)]
pub fn maturity_factor_v15(
    profile: RegulatoryProfileV15,
    kind: SaCcrOptionKindV15,
    start_years: f64,
    end_years: f64,
    mpor_business_days: Option<usize>,
) -> f64 {
    if let Some(days) = mpor_business_days {
        return 1.5 * (days as f64 / 250.).sqrt();
    }
    let maturity =
        if profile == RegulatoryProfileV15::BaselIII2023 && kind == SaCcrOptionKindV15::Linear {
            end_years
        } else {
            end_years - start_years
        };
    maturity.clamp(10. / 250., 1.).sqrt()
}

/// CRE52.18, retaining a small transfer amount when the threshold offsets NICA.
#[doc(hidden)]
pub fn margin_floor_v15<T: Real>(threshold: T, mta: T, nica: T) -> T {
    crate::large_exposures::cash_sum([threshold, mta, -nica].into_iter())
}

/// RC, multiplier, PFE, EAD and boundary flag for one validated calculation.
/// The compiled portfolio evaluator uses the same arithmetic and tie policy.
#[doc(hidden)]
pub fn exposure_components_v15<T: Real>(
    profile: RegulatoryProfileV15,
    net_vm: T,
    threshold_branch: Option<T>,
    addon: T,
) -> (T, T, T, T, bool) {
    let mut kink = false;
    let base = threshold_branch.map_or(net_vm, |fl| checked_max(net_vm, fl, &mut kink));
    let rc = checked_max(base, T::zero(), &mut kink);
    let floor = T::from_f64(profile.pfe_floor());
    let gamma = T::from_f64(profile.pfe_gamma());
    let multiplier = if addon.val() == 0. {
        kink |= addon.has_nonzero_derivative_lanes() || net_vm.val() == 0.;
        if net_vm.val() < 0. { floor } else { T::one() }
    } else if net_vm.val() >= 0. {
        kink |= net_vm.val() == 0.;
        T::one()
    } else {
        let raw = floor + gamma * crate::saccr::collateral_decay(net_vm, addon);
        kink |= raw.val() == 1.;
        if raw.val() >= 1. { T::one() } else { raw }
    };
    let pfe = multiplier * addon;
    let ead = T::from_f64(profile.alpha()) * (rc + pfe);
    (rc, multiplier, pfe, ead, kink)
}

#[doc(hidden)]
pub fn weighted_proxy_drc_v15<T: Real>(long: T, short: T) -> Option<T> {
    if !long.all_lanes_finite()
        || !short.all_lanes_finite()
        || long.val() < 0.0
        || short.val() < 0.0
    {
        return None;
    }
    let total = long + short;
    let charge = if total.val() == 0.0 {
        T::zero()
    } else if total.all_lanes_finite() {
        long * (long / total)
    } else {
        let scale = long.val().max(short.val());
        let scaled_long = long / scale;
        let scaled_short = short / scale;
        long * (scaled_long / (scaled_long + scaled_short))
    };
    charge.all_lanes_finite().then_some(charge)
}

#[doc(hidden)]
pub fn positive_log_ratio_v15<T: Real>(forward: T, strike: f64) -> T {
    crate::saccr::shifted_log_ratio(forward, T::from_f64(strike), 0.)
}

#[doc(hidden)]
pub fn resolved_supervisory_vol_v15(
    class: SaCcrAssetClassV15,
    rating_bucket: u8,
    override_vol: Option<f64>,
) -> Option<f64> {
    let vol = override_vol.unwrap_or(match class {
        SaCcrAssetClassV15::InterestRate => 0.50,
        SaCcrAssetClassV15::ForeignExchange => 0.15,
        SaCcrAssetClassV15::CreditSingleName => 1.00,
        SaCcrAssetClassV15::CreditIndex => 0.80,
        SaCcrAssetClassV15::EquitySingleName => 1.20,
        SaCcrAssetClassV15::EquityIndex => 0.75,
        SaCcrAssetClassV15::Commodity => {
            if rating_bucket == 1 {
                1.50
            } else {
                0.70
            }
        }
    });
    (vol.is_finite() && vol >= 0.0).then_some(vol)
}

#[doc(hidden)]
pub fn zero_vol_option_delta_v15<T: Real>(
    forward: T,
    strike: f64,
    call: bool,
    bought: bool,
) -> (T, bool) {
    let at_money = forward.val() == strike;
    let probability = if at_money {
        0.5
    } else if (forward.val() > strike) == call {
        1.0
    } else {
        0.0
    };
    let phi = if call { 1.0 } else { -1.0 };
    let delta = T::from_f64(probability) * phi;
    (if bought { delta } else { -delta }, at_money)
}

#[doc(hidden)]
pub fn sa_ccr_family_v15(class: SaCcrAssetClassV15) -> SaCcrAssetClassV15 {
    match class {
        SaCcrAssetClassV15::CreditIndex => SaCcrAssetClassV15::CreditSingleName,
        SaCcrAssetClassV15::EquityIndex => SaCcrAssetClassV15::EquitySingleName,
        other => other,
    }
}

/// Resolved delta and zero-width kink. The exercise time in CRE52.40
/// has no ten-business-day floor. The maturity factor is separate.
#[doc(hidden)]
pub fn resolved_option_delta_v15<T: Real>(
    kind: SaCcrOptionKindV15,
    sign: f64,
    vol: f64,
    tenor: f64,
    forward: T,
    strike: f64,
) -> (T, bool) {
    use SaCcrOptionKindV15::*;
    if kind == Linear {
        return (T::from_f64(sign), false);
    }
    let width = vol * tenor.sqrt();
    let (delta, _) = crate::saccr::supervisory_option_delta(
        forward,
        T::from_f64(strike),
        0.,
        T::from_f64(width),
        matches!(kind, BoughtCall | SoldCall),
        matches!(kind, BoughtCall | BoughtPut),
    );
    (delta, width == 0. && forward.val() == strike)
}

/// Basel supervisory delta. The profile method also covers NFRA timing.
#[doc(hidden)]
pub fn trade_delta_v15<T: Real>(trade: &SaCcrTradeV15<T>) -> Option<(T, bool)> {
    RegulatoryProfileV15::BaselIII2023.trade_delta(trade)
}

impl RegulatoryProfileV15 {
    /// Shared by direct pricing and compiled capital grids.
    #[doc(hidden)]
    pub fn trade_delta<T: Real>(self, trade: &SaCcrTradeV15<T>) -> Option<(T, bool)> {
        let vol = resolved_supervisory_vol_v15(
            trade.asset_class,
            trade.credit_or_equity_rating_bucket,
            trade.option_volatility_override,
        )?;
        let tenor = trade.end_years - trade.start_years;
        let expiry = match self {
            Self::BaselIII2023 => tenor,
            Self::NfraOrder4_2023 => tenor.max(10. / 250.),
        };
        Some(resolved_option_delta_v15(
            trade.option_kind,
            trade.supervisory_delta_sign,
            vol,
            expiry,
            trade.option_underlying_price,
            trade.option_strike,
        ))
    }
}

/// Range of maximum absolute weights using direct squaring in scalar and
/// compiled calculations. All-zero buckets retain their own kink treatment.
#[doc(hidden)]
pub const DIRECT_SQUARE_RANGE_V15: std::ops::RangeInclusive<f64> = 1e-100..=1e100;

/// CRE52.57 effective notional before the supervisory factor.
#[doc(hidden)]
pub fn ir_bucket_norm_v15<T: Real>(values: &[T; 3], nondiff: &mut bool) -> T {
    if crate::saccr::wide_weights(values.iter().map(|x| x.val())) {
        crate::saccr::scaled_ir_norm(values, 0.)
    } else {
        checked_sqrt_nonnegative(crate::saccr::ir_bucket_quadratic(values), nondiff)
    }
}

/// Reduced BA-CVA norm of counterparty totals before the profile discount.
#[doc(hidden)]
pub fn ba_cva_norm_v15<T: Real>(terms: impl Iterator<Item = T> + Clone, nondiff: &mut bool) -> T {
    crate::saccr::reduced_ba_norm(terms, |q| checked_sqrt_nonnegative(q, nondiff))
}

/// One-factor effective add-on for validated credit, equity or commodity entities.
/// A homogeneous group shares a single correlation and reduction order.
#[doc(hidden)]
pub fn one_factor_norm_v15<T: Real>(
    terms: impl Iterator<Item = (T, f64)> + Clone,
    homogeneous: bool,
    nondiff: &mut bool,
) -> T {
    for (x, _) in terms.clone() {
        mark_zero_active(x, nondiff);
    }
    if crate::saccr::wide_weights(terms.clone().map(|(x, _)| x.val())) {
        return crate::saccr::scaled_one_factor(terms, 0.).0;
    }
    let q = if homogeneous {
        let Some((_, rho)) = terms.clone().next() else {
            return T::zero();
        };
        let (sum, sum_sq) = crate::saccr::factor_sums(terms.map(|(x, _)| (x, x * x)));
        (sum * rho) * (sum * rho) + sum_sq * (1. - rho * rho)
    } else {
        crate::saccr::one_factor_quadratic(terms)
    };
    checked_sqrt_nonnegative(q, nondiff)
}

fn aggregate_addon<T: Real>(
    profile: RegulatoryProfileV15,
    ns: &SaCcrNettingSetSpecV15<T>,
    mpor: Option<usize>,
) -> Result<(T, bool), SaCcrCapitalV15Error> {
    type Entities<'a, T> = BTreeMap<&'a str, (OrderedRiskSum<T>, SaCcrAssetClassV15, f64)>;
    let mut groups: BTreeMap<(SaCcrAssetClassV15, &str), Entities<'_, T>> = BTreeMap::new();
    let mut nondiff = false;
    let mut ir_buckets: BTreeMap<&str, [OrderedRiskSum<T>; 3]> = BTreeMap::new();
    let mut fx: BTreeMap<&str, OrderedRiskSum<T>> = BTreeMap::new();
    for trade in &ns.trades {
        let (delta, kink) = profile
            .trade_delta(trade)
            .ok_or_else(|| SaCcrCapitalV15Error::InvalidParameter("option volatility".into()))?;
        nondiff |= kink;
        let mf = maturity_factor_v15(
            profile,
            trade.option_kind,
            trade.start_years,
            trade.end_years,
            mpor,
        );
        let amount = trade.adjusted_notional_reporting * delta * T::from_f64(mf);
        if trade.asset_class == SaCcrAssetClassV15::InterestRate {
            let bucket = if trade.end_years < 1.0 {
                0
            } else if trade.end_years <= 5.0 {
                1
            } else {
                2
            };
            ir_buckets.entry(trade.hedging_set.as_str()).or_default()[bucket].add(amount);
        } else if trade.asset_class == SaCcrAssetClassV15::ForeignExchange {
            fx.entry(trade.hedging_set.as_str())
                .or_default()
                .add(amount);
        } else {
            let factor =
                profile.supervisory_factor(trade.asset_class, trade.credit_or_equity_rating_bucket);
            let entry = groups
                .entry((
                    sa_ccr_family_v15(trade.asset_class),
                    trade.hedging_set.as_str(),
                ))
                .or_default()
                .entry(trade.risk_factor_id.as_str())
                .or_insert((OrderedRiskSum::default(), trade.asset_class, factor));
            if entry.1 != trade.asset_class || entry.2 != factor {
                return Err(SaCcrCapitalV15Error::InvalidParameter(
                    "conflicting entity class or supervisory factor".into(),
                ));
            }
            entry.0.add(amount);
        }
    }
    let mut addon = OrderedRiskSum::default();
    for values in ir_buckets.values() {
        addon.add(
            ir_bucket_norm_v15(&std::array::from_fn(|i| values[i].value()), &mut nondiff)
                * profile.supervisory_factor(SaCcrAssetClassV15::InterestRate, 0),
        );
    }
    for amount in fx.values() {
        addon.add(
            checked_abs(amount.value(), &mut nondiff)
                * profile.supervisory_factor(SaCcrAssetClassV15::ForeignExchange, 0),
        );
    }
    let mut groups: Vec<_> = groups
        .into_iter()
        .map(|((_, set), entities)| {
            let class = entities
                .values()
                .map(|(_, class, _)| *class)
                .min()
                .expect("nonempty group");
            ((class, set), entities)
        })
        .collect();
    groups.sort_by(|a, b| a.0.cmp(&b.0));
    for ((class, _), entities) in groups {
        let homogeneous = entities.values().all(|(_, c, _)| *c == class);
        // CRE52.61, .65 and .70 apply a single factor to each net exposure.
        addon.add(one_factor_norm_v15(
            entities
                .values()
                .map(|(x, c, sf)| (x.weighted_value(*sf), profile.correlation(*c))),
            homogeneous,
            &mut nondiff,
        ));
    }
    Ok((addon.uncompensated_value(), nondiff))
}

fn validate_trade<T: Real>(
    trade: &SaCcrTradeV15<T>,
    set_id: &str,
    seen_trades: &mut BTreeSet<String>,
) -> Result<(), SaCcrCapitalV15Error> {
    if trade.trade_id.trim().is_empty() || !seen_trades.insert(trade.trade_id.clone()) {
        return Err(SaCcrCapitalV15Error::DuplicateIdentifier(
            trade.trade_id.clone(),
        ));
    }
    if trade.netting_set_id != set_id
        || trade.hedging_set.trim().is_empty()
        || trade.risk_factor_id.trim().is_empty()
    {
        return Err(SaCcrCapitalV15Error::InvalidParameter(
            "trade identifier/hedging-set binding".to_owned(),
        ));
    }
    invalid(
        "adjusted_notional_reporting",
        trade.adjusted_notional_reporting,
    )?;
    invalid("option_underlying_price", trade.option_underlying_price)?;
    invalid("mtm_reporting", trade.mtm_reporting)?;
    if trade.adjusted_notional_reporting.val() < 0.0
        || !trade.supervisory_delta_sign.is_finite()
        || (trade.option_kind == SaCcrOptionKindV15::Linear
            && trade.supervisory_delta_sign.abs() != 1.0)
        || !trade.start_years.is_finite()
        || !trade.end_years.is_finite()
        || trade.start_years < 0.0
        || trade.end_years < trade.start_years
    {
        return Err(SaCcrCapitalV15Error::InvalidParameter(
            "trade maturity, notional, option or supervisory delta".to_owned(),
        ));
    }
    if !matches!(trade.option_kind, SaCcrOptionKindV15::Linear)
        && (trade.option_underlying_price.val() <= 0.0
            || !trade.option_strike.is_finite()
            || trade.option_strike <= 0.0)
    {
        return Err(SaCcrCapitalV15Error::InvalidParameter(
            "option underlying/strike".to_owned(),
        ));
    }
    if let Some(vol) = trade.option_volatility_override
        && (!vol.is_finite() || vol < 0.0)
    {
        return Err(SaCcrCapitalV15Error::InvalidParameter(
            "option volatility".to_owned(),
        ));
    }
    Ok(())
}

fn cap_check<T: Real>(value: T, cap: Option<f64>, nondiff: &mut bool) -> bool {
    let Some(limit) = cap else { return true };
    if (value.val() - limit).abs() <= f64::EPSILON * limit.abs().max(1.0) {
        *nondiff = true;
    }
    value.val() <= limit
}

fn frtb_capital<T: Real>(
    positions: &[FrtbJumpToDefaultPositionV15<T>],
    nondiff: &mut bool,
) -> Result<(T, T), SaCcrCapitalV15Error> {
    let mut buckets: BTreeMap<String, (T, T)> = BTreeMap::new();
    let mut seen_positions = BTreeSet::new();
    let mut drc = T::zero();
    let mut rrao = T::zero();
    for p in positions {
        if p.position_id.trim().is_empty()
            || !seen_positions.insert(p.position_id.clone())
            || p.obligor_id.trim().is_empty()
        {
            return Err(SaCcrCapitalV15Error::InvalidParameter(
                "FRTB position identifiers".to_owned(),
            ));
        }
        if !p.bucket_risk_weight.is_finite()
            || p.bucket_risk_weight < 0.0
            || !p.lgd.is_finite()
            || !(0.0..=1.0).contains(&p.lgd)
            || !p.rrao_exotic_weight.is_finite()
            || p.rrao_exotic_weight < 0.0
            || p.rrao_exotic_weight > 0.01
        {
            return Err(SaCcrCapitalV15Error::InvalidParameter(
                "FRTB risk weights/LGD".to_owned(),
            ));
        }
        invalid("FRTB notional", p.notional_or_face)?;
        invalid("FRTB market value", p.market_value)?;
        invalid("FRTB RRAO notional", p.rrao_notional)?;
        if p.notional_or_face.val() < 0.0 {
            return Err(SaCcrCapitalV15Error::InvalidParameter(
                "FRTB notional must be non-negative".to_owned(),
            ));
        }
        let jtd_raw = p.notional_or_face * p.lgd + p.market_value;
        let jtd = checked_max(jtd_raw, T::zero(), nondiff);
        let signed = if p.is_long_credit_exposure { jtd } else { -jtd };
        if signed.val() == 0.0 && signed.has_nonzero_derivative_lanes() {
            *nondiff = true;
        }
        let entry = buckets
            .entry(p.obligor_id.clone())
            .or_insert((T::zero(), T::zero()));
        if signed.val() >= 0.0 {
            entry.0 += signed * p.bucket_risk_weight;
        } else {
            entry.1 += -signed * p.bucket_risk_weight;
        }
        if p.rrao_notional.val() == 0.0 && p.rrao_notional.has_nonzero_derivative_lanes() {
            *nondiff = true;
        }
        rrao += p.rrao_notional.abs() * p.rrao_exotic_weight;
    }
    for (long, short) in buckets.values() {
        let total = *long + *short;
        if total.val() == 0.0 {
            if total.has_nonzero_derivative_lanes() {
                *nondiff = true;
            }
            continue;
        }
        let charge = weighted_proxy_drc_v15(*long, *short)
            .ok_or_else(|| SaCcrCapitalV15Error::NonFiniteInput("DRC proxy".into()))?;
        drc += charge;
    }
    Ok((drc, rrao))
}

fn validate_netting_set<T: Real>(
    ns: &SaCcrNettingSetSpecV15<T>,
    seen_sets: &mut BTreeSet<String>,
    seen_trades: &mut BTreeSet<String>,
) -> Result<T, SaCcrCapitalV15Error> {
    if ns.netting_set_id.trim().is_empty()
        || !seen_sets.insert(ns.netting_set_id.clone())
        || ns.counterparty_id.trim().is_empty()
    {
        return Err(SaCcrCapitalV15Error::DuplicateIdentifier(
            ns.netting_set_id.clone(),
        ));
    }
    if !ns.cva_bucket_risk_weight.is_finite()
        || ns.cva_bucket_risk_weight < 0.0
        || !ns.counterparty_rw_ccr.is_finite()
        || ns.counterparty_rw_ccr < 0.0
        || !ns.effective_maturity_years.is_finite()
        || ns.effective_maturity_years < 0.0
    {
        return Err(SaCcrCapitalV15Error::InvalidParameter(
            "counterparty risk weights/maturity".to_owned(),
        ));
    }
    for trade in &ns.trades {
        validate_trade(trade, &ns.netting_set_id, seen_trades)?;
    }
    if let Some(margin) = &ns.margin {
        invalid("collateral", margin.collateral_held_reporting)?;
        invalid("threshold", margin.threshold_reporting)?;
        invalid("MTA", margin.mta_reporting)?;
        invalid("NICA", margin.nica_reporting)?;
        if margin.threshold_reporting.val() < 0.0
            || margin.mta_reporting.val() < 0.0
            || margin.mpor_business_days < 10
        {
            return Err(SaCcrCapitalV15Error::InvalidParameter(
                "invalid margin threshold/MTA/MPOR".to_owned(),
            ));
        }
    }
    let v = crate::saccr::signed_sum(ns.trades.iter().map(|t| t.mtm_reporting));
    invalid("net MTM", v)?;
    Ok(v)
}

impl<T: Real> SaCcrCapitalV15Spec<T> {
    /// Basel LEV30.14–25 derivative exposure, before any separate written
    /// credit derivative adjustment. Supply one (set ID, eligible cash VM)
    /// pair for each legally nettable set. Received VM is positive. Supply
    /// zero where the LEV30.24 conditions are not met. The inputs must
    /// reflect eligibility, accounting adjustments and any exclusions.
    ///
    /// The multiplier is one. The add-on uses the actual margin agreement
    /// even if the CRE52.2 cap binds. Use the prescribed option volatilities.
    /// This covers only the V15 derivative trades. SFTs, market risk
    /// charges and non-derivative balances are outside this calculation.
    pub fn try_lev30_derivative_exposure(
        &self,
        eligible_cash_vm: &[(&str, T)],
    ) -> Result<T, SaCcrCapitalV15Error> {
        use SaCcrCapitalV15Error::{DuplicateIdentifier, EmptyPortfolio, InvalidParameter};
        ql_ad::TapeScope::rollback_on_err(|| {
            if self.profile != RegulatoryProfileV15::BaselIII2023 {
                return Err(InvalidParameter("LEV30 requires the Basel profile".into()));
            }
            if self.netting_sets.is_empty() {
                return Err(EmptyPortfolio);
            }
            if eligible_cash_vm.len() != self.netting_sets.len() {
                return Err(InvalidParameter("one cash VM per netting set".into()));
            }
            let mut by_set = BTreeMap::new();
            for &(id, vm) in eligible_cash_vm {
                invalid("eligible cash VM", vm)?;
                if by_set.insert(id, vm).is_some() {
                    return Err(DuplicateIdentifier(id.into()));
                }
            }
            let mut seen_sets = BTreeSet::new();
            let mut seen_trades = BTreeSet::new();
            let mut total = OrderedRiskSum::default();
            for ns in &self.netting_sets {
                let v = validate_netting_set(ns, &mut seen_sets, &mut seen_trades)?;
                let vm = *by_set
                    .get(ns.netting_set_id.as_str())
                    .ok_or_else(|| InvalidParameter("missing eligible cash VM".into()))?;
                for t in &ns.trades {
                    if t.option_kind != SaCcrOptionKindV15::Linear
                        && let Some(vol) = t.option_volatility_override
                        && Some(vol)
                            != resolved_supervisory_vol_v15(
                                t.asset_class,
                                t.credit_or_equity_rating_bucket,
                                None,
                            )
                    {
                        return Err(InvalidParameter(
                            "LEV30 supervisory option volatility".into(),
                        ));
                    }
                }
                let mpor = ns
                    .margin
                    .as_ref()
                    .filter(|m| m.margined)
                    .map(|m| m.mpor_business_days);
                let (addon, _) = aggregate_addon(self.profile, ns, mpor)?;
                let net = crate::saccr::net_of_collateral(
                    v,
                    vm,
                    ns.trades.iter().map(|t| t.mtm_reporting),
                );
                invalid("LEV30 net mark", net)?;
                total.add((net.max_val(T::zero()) + addon) * self.profile.alpha());
            }
            let result = total.value();
            invalid("LEV30 derivative exposure", result)?;
            Ok(result)
        })
    }
}

pub fn try_evaluate_sa_ccr_capital_v15<T: Real>(
    spec: &SaCcrCapitalV15Spec<T>,
) -> Result<SaCcrCapitalV15Report<T>, SaCcrCapitalV15Error> {
    ql_ad::TapeScope::rollback_on_err(|| try_evaluate_sa_ccr_capital_v15_inner(spec))
}

fn try_evaluate_sa_ccr_capital_v15_inner<T: Real>(
    spec: &SaCcrCapitalV15Spec<T>,
) -> Result<SaCcrCapitalV15Report<T>, SaCcrCapitalV15Error> {
    if spec.netting_sets.is_empty() && spec.frtb_positions.is_empty() {
        return Err(SaCcrCapitalV15Error::EmptyPortfolio);
    }
    finite_f64("capital ratio requirement", spec.capital_ratio_requirement)?;
    finite_f64("KVA hurdle rate", spec.kva_hurdle_rate)?;
    finite_f64("KVA horizon", spec.kva_horizon_years)?;
    if spec.capital_ratio_requirement < 0.0
        || spec.kva_hurdle_rate < 0.0
        || spec.kva_horizon_years < 0.0
    {
        return Err(SaCcrCapitalV15Error::InvalidParameter(
            "capital/KVA rates and horizon must be non-negative".to_owned(),
        ));
    }
    invalid("KVA discount factor", spec.kva_discount_factor)?;
    if spec.kva_discount_factor.val() < 0.0 {
        return Err(SaCcrCapitalV15Error::InvalidParameter(
            "KVA discount factor must be non-negative".to_owned(),
        ));
    }
    for (name, cap) in [
        ("max_total_ead", spec.caps.max_total_ead),
        ("max_total_rwa", spec.caps.max_total_rwa),
        ("max_leverage_exposure", spec.caps.max_leverage_exposure),
    ] {
        if let Some(x) = cap {
            finite_f64(name, x)?;
            if x < 0.0 {
                return Err(SaCcrCapitalV15Error::InvalidParameter(format!(
                    "{name} must be non-negative"
                )));
            }
        }
    }

    let mut seen_sets = BTreeSet::new();
    let mut seen_trades = BTreeSet::new();
    let mut reports = Vec::with_capacity(spec.netting_sets.len());
    let mut cva_by_cp: BTreeMap<&str, OrderedRiskSum<T>> = BTreeMap::new();
    let mut nondiff = false;

    for ns in &spec.netting_sets {
        let v = validate_netting_set(ns, &mut seen_sets, &mut seen_trades)?;
        let effective_counterparty_rw_ccr = spec
            .profile
            .effective_counterparty_rw_ccr(ns.counterparty_rw_ccr);
        let margin = ns.margin.as_ref().filter(|m| m.margined);
        let evaluate = |cap: bool| {
            let m = margin.filter(|_| !cap);
            let c = ns.margin.as_ref().map_or_else(T::zero, |m| {
                if cap {
                    m.nica_reporting
                } else {
                    m.collateral_held_reporting
                }
            });
            let threshold = m.map(|m| {
                margin_floor_v15(m.threshold_reporting, m.mta_reporting, m.nica_reporting)
            });
            let (addon, addon_kink) =
                aggregate_addon(spec.profile, ns, m.map(|m| m.mpor_business_days))?;
            if !addon.all_lanes_finite() {
                return Err(SaCcrCapitalV15Error::NonFiniteInput(
                    "aggregate addon".into(),
                ));
            }
            if addon.val() < 0. {
                return Err(SaCcrCapitalV15Error::InvalidParameter(
                    "aggregate addon must be non-negative".into(),
                ));
            }
            let net =
                crate::saccr::net_of_collateral(v, c, ns.trades.iter().map(|t| t.mtm_reporting));
            let (rc, mul, pfe, ead, kink) =
                exposure_components_v15(spec.profile, net, threshold, addon);
            Ok(SaCcrNettingSetReportV15 {
                netting_set_id: ns.netting_set_id.clone(),
                net_mtm_v: v,
                net_collateral_c: c,
                replacement_cost: rc,
                addon_aggregate: addon,
                multiplier: mul,
                pfe,
                ead,
                ccr_rwa: ead * effective_counterparty_rw_ccr,
                non_differentiable: kink || addon_kink,
            })
        };
        let (mut row, tie) =
            if margin.is_some() && spec.profile == RegulatoryProfileV15::BaselIII2023 {
                crate::saccr::capped_exposure(evaluate, |row| row.ead.val(), None)?
            } else {
                (evaluate(false)?, false)
            };
        row.non_differentiable |= tie;
        let ead = row.ead;
        let df_cva =
            RegulatoryProfileV15::cva_maturity_discount_factor(ns.effective_maturity_years);
        let effective_cva_bucket_risk_weight = spec
            .profile
            .effective_cva_bucket_risk_weight(ns.cva_bucket_risk_weight);
        let ns_cva_term = (ead / spec.profile.alpha())
            * (effective_cva_bucket_risk_weight * ns.effective_maturity_years * df_cva);
        if !ead.all_lanes_finite()
            || !row.ccr_rwa.all_lanes_finite()
            || !ns_cva_term.all_lanes_finite()
        {
            return Err(SaCcrCapitalV15Error::NonFiniteInput(
                "SA-CCR output".to_owned(),
            ));
        }
        cva_by_cp
            .entry(&ns.counterparty_id)
            .or_default()
            .add(ns_cva_term);
        nondiff |= row.non_differentiable;
        reports.push(row);
    }

    let total_rc = crate::sa_cva::net_sensitivities(reports.iter().map(|r| r.replacement_cost));
    let total_pfe = crate::sa_cva::net_sensitivities(reports.iter().map(|r| r.pfe));
    let total_ead = crate::sa_cva::net_sensitivities(reports.iter().map(|r| r.ead));
    let ccr_rwa = crate::sa_cva::net_sensitivities(reports.iter().map(|r| r.ccr_rwa));
    let scva: Vec<_> = cva_by_cp
        .into_values()
        .map(|sum| sum.uncompensated_value())
        .collect();
    let ba_cva = T::from_f64(spec.profile.cva_discount_scalar())
        * ba_cva_norm_v15(scva.iter().copied(), &mut nondiff);
    let (drc, rrao) = frtb_capital(&spec.frtb_positions, &mut nondiff)?;
    let market_rwa = (drc + rrao) * 12.5;
    let cva_rwa = ba_cva * 12.5;
    let total_rwa = ccr_rwa + cva_rwa + market_rwa;
    let leverage_exposure = total_ead + drc + rrao;
    let required_capital = total_rwa * spec.capital_ratio_requirement;
    let kva_charge = spec.kva_discount_factor
        * (spec.kva_hurdle_rate * spec.kva_horizon_years)
        * required_capital;
    let cap_status = SaCcrCapStatusV15 {
        ead_ok: cap_check(total_ead, spec.caps.max_total_ead, &mut nondiff),
        rwa_ok: cap_check(total_rwa, spec.caps.max_total_rwa, &mut nondiff),
        leverage_ok: cap_check(
            leverage_exposure,
            spec.caps.max_leverage_exposure,
            &mut nondiff,
        ),
    };
    if ![
        total_rc,
        total_pfe,
        total_ead,
        ccr_rwa,
        ba_cva,
        cva_rwa,
        drc,
        rrao,
        market_rwa,
        total_rwa,
        leverage_exposure,
        required_capital,
        kva_charge,
    ]
    .iter()
    .all(|x| x.all_lanes_finite())
    {
        return Err(SaCcrCapitalV15Error::NonFiniteInput(
            "capital output".to_owned(),
        ));
    }
    Ok(SaCcrCapitalV15Report {
        profile: spec.profile,
        netting_sets: reports,
        total_rc,
        total_pfe,
        total_ead,
        ccr_rwa,
        ba_cva_capital: ba_cva,
        cva_rwa,
        frtb_drc_capital: drc,
        frtb_rrao_capital: rrao,
        market_rwa,
        total_rwa,
        leverage_exposure,
        required_capital,
        kva_charge,
        cap_status,
        non_differentiable: nondiff,
    })
}

pub type RegulatoryProfile = RegulatoryProfileV15;
pub type SaCcrCapitalAssetClass = SaCcrAssetClassV15;
pub type SaCcrOptionKind = SaCcrOptionKindV15;
pub type SaCcrCapitalTrade<T = f64> = SaCcrTradeV15<T>;
pub type SaCcrMarginAgreement<T = f64> = SaCcrMarginAgreementV15<T>;
pub type SaCcrNettingSetSpec<T = f64> = SaCcrNettingSetSpecV15<T>;
pub type SaCcrCapitalCaps = SaCcrCapitalCapsV15;
pub type SaCcrCapitalSpec<T = f64> = SaCcrCapitalV15Spec<T>;
pub type SaCcrCapStatus = SaCcrCapStatusV15;
pub type SaCcrNettingSetReport<T = f64> = SaCcrNettingSetReportV15<T>;
pub type SaCcrCapitalReport<T = f64> = SaCcrCapitalV15Report<T>;
pub type SaCcrCapitalError = SaCcrCapitalV15Error;

pub use self::try_evaluate_sa_ccr_capital_v15 as try_evaluate_sa_ccr_capital;
