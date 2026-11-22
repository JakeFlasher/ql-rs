//! Checked SA-CCR and capital/profile compatibility conventions.
//!
//! Tenor-based option timing, raw-weight mappings and market-value JTD/leverage
//! proxies are retained. Use [`crate::sa_cva`] for sensitivities-based Basel SA-CVA;
//! NFRA Annex 17 CVA is distinct from Annex 9 CCR.

use ql_ad::Real;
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
        let m = effective_maturity_years;
        let x = 0.05 * m;
        if m <= 1e-4 {
            1.0 - 0.025 * m + x * x / 6.0 - x.powi(3) / 24.0
        } else {
            (1.0 - (-x).exp()) / x
        }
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
    pub credit_or_equity_rating_bucket: u8,
    pub adjusted_notional_reporting: T,
    pub supervisory_delta_sign: f64,
    pub option_kind: SaCcrOptionKindV15,
    pub option_underlying_price: T,
    pub option_strike: f64,
    pub option_volatility_override: Option<f64>,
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
    pub leverage_ok: bool,
}

impl SaCcrCapStatusV15 {
    pub fn is_feasible(self) -> bool {
        self.ead_ok && self.rwa_ok && self.leverage_ok
    }
}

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

fn maturity_factor<T: Real>(
    trade: &SaCcrTradeV15<T>,
    margin: Option<&SaCcrMarginAgreementV15<T>>,
) -> T {
    if let Some(m) = margin.filter(|m| m.margined) {
        T::from_f64(1.5 * (m.mpor_business_days as f64 / 250.0).sqrt())
    } else {
        T::from_f64(
            (trade.end_years - trade.start_years)
                .clamp(10.0 / 250.0, 1.0)
                .sqrt(),
        )
    }
}

fn weighted_proxy_drc_v15<T: Real>(long: T, short: T) -> Option<T> {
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

fn positive_log_ratio_v15<T: Real>(forward: T, strike: f64) -> T {
    let ratio = forward.val() / strike;
    if (0.5..=2.0).contains(&ratio) {
        ((forward - T::from_f64(strike)) / strike).ln_1p()
    } else {
        forward.ln() - T::from_f64(strike.ln())
    }
}

fn resolved_supervisory_vol_v15(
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

fn zero_vol_option_delta_v15<T: Real>(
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

fn sa_ccr_family_v15(class: SaCcrAssetClassV15) -> SaCcrAssetClassV15 {
    match class {
        SaCcrAssetClassV15::CreditIndex => SaCcrAssetClassV15::CreditSingleName,
        SaCcrAssetClassV15::EquityIndex => SaCcrAssetClassV15::EquitySingleName,
        other => other,
    }
}

fn option_delta<T: Real>(trade: &SaCcrTradeV15<T>, nondiff: &mut bool) -> T {
    let sign = trade.supervisory_delta_sign;
    match trade.option_kind {
        SaCcrOptionKindV15::Linear => T::from_f64(sign),
        kind => {
            let bought = matches!(
                kind,
                SaCcrOptionKindV15::BoughtCall | SaCcrOptionKindV15::BoughtPut
            );
            let call = matches!(
                kind,
                SaCcrOptionKindV15::BoughtCall | SaCcrOptionKindV15::SoldCall
            );
            let vol = resolved_supervisory_vol_v15(
                trade.asset_class,
                trade.credit_or_equity_rating_bucket,
                trade.option_volatility_override,
            )
            .expect("validated supervisory volatility");
            // Tenor-based time convention; explicit expiry lives in SaCcrOptionSpec.
            let tau = (trade.end_years - trade.start_years).max(10.0 / 250.0);
            let st = vol * tau.sqrt();
            let phi = if call { 1.0 } else { -1.0 };
            let forward = trade.option_underlying_price;
            let strike = trade.option_strike;
            if st == 0.0 {
                let (delta, at_money) = zero_vol_option_delta_v15(forward, strike, call, bought);
                *nondiff |= at_money;
                return delta;
            }
            let d1 = (positive_log_ratio_v15(forward, strike) + T::from_f64(0.5) * st * st) / st;
            let delta = (d1 * phi).norm_cdf() * phi;
            if bought { delta } else { -delta }
        }
    }
}

fn aggregate_addon<T: Real>(
    profile: RegulatoryProfileV15,
    ns: &SaCcrNettingSetSpecV15<T>,
) -> Result<(T, bool), SaCcrCapitalV15Error> {
    type Entities<T> = BTreeMap<String, (T, SaCcrAssetClassV15)>;
    let mut groups: BTreeMap<(SaCcrAssetClassV15, String), Entities<T>> = BTreeMap::new();
    let mut nondiff = false;
    let mut ir_buckets: BTreeMap<String, [T; 3]> = BTreeMap::new();
    let mut fx: BTreeMap<String, T> = BTreeMap::new();
    for trade in &ns.trades {
        let delta = option_delta(trade, &mut nondiff);
        let amount =
            trade.adjusted_notional_reporting * delta * maturity_factor(trade, ns.margin.as_ref());
        if trade.asset_class == SaCcrAssetClassV15::InterestRate {
            let bucket = if trade.end_years < 1.0 {
                0
            } else if trade.end_years <= 5.0 {
                1
            } else {
                2
            };
            ir_buckets
                .entry(trade.hedging_set.clone())
                .or_insert([T::zero(); 3])[bucket] += amount;
        } else if trade.asset_class == SaCcrAssetClassV15::ForeignExchange {
            *fx.entry(trade.hedging_set.clone()).or_insert_with(T::zero) += amount;
        } else {
            let entry = groups
                .entry((
                    sa_ccr_family_v15(trade.asset_class),
                    trade.hedging_set.clone(),
                ))
                .or_default()
                .entry(trade.risk_factor_id.clone())
                .or_insert((T::zero(), trade.asset_class));
            if entry.1 != trade.asset_class {
                return Err(SaCcrCapitalV15Error::InvalidParameter(
                    "conflicting entity class/correlation".into(),
                ));
            }
            entry.0 += amount
                * profile
                    .supervisory_factor(trade.asset_class, trade.credit_or_equity_rating_bucket);
        }
    }
    let mut addon = T::zero();
    for values in ir_buckets.values() {
        let q = values[0] * values[0]
            + values[1] * values[1]
            + values[2] * values[2]
            + T::from_f64(1.4) * values[0] * values[1]
            + T::from_f64(1.4) * values[1] * values[2]
            + T::from_f64(0.6) * values[0] * values[2];
        addon += checked_sqrt_nonnegative(q, &mut nondiff)
            * profile.supervisory_factor(SaCcrAssetClassV15::InterestRate, 0);
    }
    for amount in fx.values() {
        addon += checked_abs(*amount, &mut nondiff)
            * profile.supervisory_factor(SaCcrAssetClassV15::ForeignExchange, 0);
    }
    let mut groups: Vec<_> = groups
        .into_iter()
        .map(|((_, set), entities)| {
            let class = entities
                .values()
                .map(|(_, class)| *class)
                .min()
                .expect("nonempty group");
            ((class, set), entities)
        })
        .collect();
    groups.sort_by(|a, b| a.0.cmp(&b.0));
    for ((class, _), entities) in groups {
        let rho = profile.correlation(class);
        let homogeneous = entities.values().all(|(_, c)| *c == class);
        let q = if homogeneous {
            for (amount, _) in entities.values() {
                mark_zero_active(*amount, &mut nondiff);
            }
            let sum_e = entities
                .values()
                .fold(T::zero(), |sum, (value, _)| sum + *value);
            let sum_e_sq = entities
                .values()
                .fold(T::zero(), |sum, (value, _)| sum + *value * *value);
            (sum_e * rho) * (sum_e * rho) + sum_e_sq * (1.0 - rho * rho)
        } else {
            let mut common = T::zero();
            let mut idiosyncratic = T::zero();
            for (amount, class) in entities.values() {
                let amount = *amount;
                let rho = profile.correlation(*class);
                mark_zero_active(amount, &mut nondiff);
                common += amount * rho;
                idiosyncratic += (amount * amount) * (1.0 - rho * rho);
            }
            common * common + idiosyncratic
        };
        addon += checked_sqrt_nonnegative(q, &mut nondiff);
    }
    Ok((addon, nondiff))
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

pub fn try_evaluate_sa_ccr_capital_v15<T: Real>(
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
    let mut total_rc = T::zero();
    let mut total_pfe = T::zero();
    let mut total_ead = T::zero();
    let mut ccr_rwa = T::zero();
    let mut cva_by_cp: BTreeMap<String, T> = BTreeMap::new();
    let mut nondiff = false;

    for ns in &spec.netting_sets {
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
            validate_trade(trade, &ns.netting_set_id, &mut seen_trades)?;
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
        let v = ns
            .trades
            .iter()
            .fold(T::zero(), |acc, trade| acc + trade.mtm_reporting);
        let c = ns
            .margin
            .as_ref()
            .map_or_else(T::zero, |m| m.collateral_held_reporting);
        let net_vm = v - c;
        let mut ns_nondiff = false;
        let rc = if let Some(margin) = ns.margin.as_ref().filter(|m| m.margined) {
            let threshold_branch =
                margin.threshold_reporting + margin.mta_reporting - margin.nica_reporting;
            checked_max(
                checked_max(net_vm, threshold_branch, &mut ns_nondiff),
                T::zero(),
                &mut ns_nondiff,
            )
        } else {
            checked_max(net_vm, T::zero(), &mut ns_nondiff)
        };
        let (addon, addon_kink) = aggregate_addon(spec.profile, ns)?;
        ns_nondiff |= addon_kink;
        if !addon.all_lanes_finite() {
            return Err(SaCcrCapitalV15Error::NonFiniteInput(
                "aggregate addon".to_owned(),
            ));
        }
        let floor = T::from_f64(spec.profile.pfe_floor());
        let gamma = T::from_f64(spec.profile.pfe_gamma());
        let multiplier = if addon.val() == 0.0 {
            if addon.has_nonzero_derivative_lanes() {
                ns_nondiff = true;
            }
            if net_vm.val() < 0.0 {
                floor
            } else {
                if net_vm.val() == 0.0 {
                    ns_nondiff = true;
                }
                T::one()
            }
        } else if addon.val() < 0.0 {
            return Err(SaCcrCapitalV15Error::InvalidParameter(
                "aggregate addon must be non-negative".to_owned(),
            ));
        } else {
            let argument = net_vm / (T::from_f64(2.0) * gamma * addon);
            if argument.val() > 700.0 {
                T::one()
            } else {
                let raw = floor + gamma * argument.exp();
                if raw.val() >= 1.0 {
                    if raw.val() == 1.0 {
                        ns_nondiff = true;
                    }
                    T::one()
                } else {
                    raw
                }
            }
        };
        let pfe = multiplier * addon;
        let ead = T::from_f64(spec.profile.alpha()) * (rc + pfe);
        let effective_counterparty_rw_ccr = spec
            .profile
            .effective_counterparty_rw_ccr(ns.counterparty_rw_ccr);
        let rwa = ead * effective_counterparty_rw_ccr;
        let df_cva =
            RegulatoryProfileV15::cva_maturity_discount_factor(ns.effective_maturity_years);
        let effective_cva_bucket_risk_weight = spec
            .profile
            .effective_cva_bucket_risk_weight(ns.cva_bucket_risk_weight);
        let ns_cva_term = (ead / spec.profile.alpha())
            * (effective_cva_bucket_risk_weight * ns.effective_maturity_years * df_cva);
        if !ead.all_lanes_finite() || !rwa.all_lanes_finite() || !ns_cva_term.all_lanes_finite() {
            return Err(SaCcrCapitalV15Error::NonFiniteInput(
                "SA-CCR output".to_owned(),
            ));
        }
        total_rc += rc;
        total_pfe += pfe;
        total_ead += ead;
        ccr_rwa += rwa;
        *cva_by_cp
            .entry(ns.counterparty_id.clone())
            .or_insert_with(T::zero) += ns_cva_term;
        nondiff |= ns_nondiff;
        reports.push(SaCcrNettingSetReportV15 {
            netting_set_id: ns.netting_set_id.clone(),
            net_mtm_v: v,
            net_collateral_c: c,
            replacement_cost: rc,
            addon_aggregate: addon,
            multiplier,
            pfe,
            ead,
            ccr_rwa: rwa,
            non_differentiable: ns_nondiff,
        });
    }

    let mut sum_sc = T::zero();
    let mut sum_sc_sq = T::zero();
    for sc in cva_by_cp.values() {
        sum_sc += *sc;
        sum_sc_sq += *sc * *sc;
    }
    let ba_cva = if cva_by_cp.is_empty() {
        T::zero()
    } else {
        T::from_f64(spec.profile.cva_discount_scalar())
            * checked_sqrt_nonnegative(sum_sc * sum_sc * 0.25 + sum_sc_sq * 0.75, &mut nondiff)
    };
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

#[cfg(test)]
mod tests {
    use super::{RegulatoryProfileV15, SaCcrAssetClassV15};

    #[test]
    fn supervisory_schedules_and_cva_discount_are_exact() {
        let basel = RegulatoryProfileV15::BaselIII2023;
        let nfra = RegulatoryProfileV15::NfraOrder4_2023;
        assert_eq!(
            basel.supervisory_factor(SaCcrAssetClassV15::InterestRate, 0),
            0.005
        );
        assert_eq!(
            basel.supervisory_factor(SaCcrAssetClassV15::CreditSingleName, 0),
            0.0038
        );
        assert_eq!(
            basel.supervisory_factor(SaCcrAssetClassV15::CreditSingleName, 255),
            0.06
        );
        assert_eq!(
            nfra.supervisory_factor(SaCcrAssetClassV15::CreditSingleName, 255),
            0.01
        );
        assert_eq!(nfra.default_ig_corporate_ccr_rw(), 0.75);
        assert_eq!(basel.default_ig_corporate_ccr_rw(), 0.65);
        assert_eq!(basel.default_grade_a_bank_ccr_rw(), 0.30);
        assert_eq!(nfra.default_grade_a_bank_ccr_rw(), 0.40);
        assert_eq!(basel.default_ig_financial_cva_rw(), 0.05);
        assert_eq!(nfra.default_ig_financial_cva_rw(), 0.05);
        assert_eq!(basel.default_hy_corporate_cva_rw(), 0.030);
        assert_eq!(nfra.default_hy_corporate_cva_rw(), 0.035);
        assert_eq!(basel.effective_counterparty_rw_ccr(0.65), 0.65);
        assert_eq!(nfra.effective_counterparty_rw_ccr(0.65), 0.75);
        assert_eq!(nfra.effective_counterparty_rw_ccr(0.30), 0.40);
        assert_eq!(nfra.effective_counterparty_rw_ccr(0.75), 0.75);
        assert_eq!(nfra.effective_counterparty_rw_ccr(0.40), 0.40);
        assert_eq!(basel.effective_cva_bucket_risk_weight(0.005), 0.005);
        assert_eq!(nfra.effective_cva_bucket_risk_weight(0.005), 0.007);
        assert_eq!(nfra.effective_cva_bucket_risk_weight(0.020), 0.025);
        assert_eq!(nfra.effective_cva_bucket_risk_weight(0.030), 0.035);
        assert_eq!(nfra.effective_cva_bucket_risk_weight(0.0), 0.0);
        let m: f64 = 1e-5;
        let x: f64 = 0.05 * m;
        let expected = 1.0 - 0.025 * m + x * x / 6.0 - x.powi(3) / 24.0;
        assert_eq!(
            RegulatoryProfileV15::cva_maturity_discount_factor(m),
            expected
        );
        assert!(
            (RegulatoryProfileV15::cva_maturity_discount_factor(1.0)
                - (1.0 - (-0.05_f64).exp()) / 0.05)
                .abs()
                < 1e-15
        );
    }
}
