//! Conversion parity, clean/dirty accrual, investor tax regimes, bond yield and duration, three-line safety zones, double-low ranking, three-line portfolio allocation, and the unified contract analytics bridge.

use crate::analytics::common::{
    active_coupon_accrual, all_finite, analytics_spot, analytics_volatility,
};
use crate::cashflows::AccruedInterest;
use crate::contract::InstrumentId;
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::ResolvedConvertibleBond;
use ql_math::brent_solve;
use serde::{Deserialize, Serialize};

/// Investor tax treatment for coupon income and taxable principal gains.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CbInvestorTaxRegime {
    #[default]
    IndividualOrPublicFund20Pct,
    Qfii10Pct,
    InstitutionalExempt,
}

impl CbInvestorTaxRegime {
    #[must_use]
    pub const fn coupon_tax_rate(self) -> f64 {
        match self {
            Self::IndividualOrPublicFund20Pct => 0.20,
            Self::Qfii10Pct => 0.10,
            Self::InstitutionalExempt => 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParityReport {
    pub parity: f64,
    pub premium: f64,
    pub floor_estimate: f64,
    pub accrued_interest: f64,
    pub maturity_carry: f64,
    pub vanilla_equity_option_estimate: f64,
}

pub fn parity_report(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    clean_price: f64,
) -> ParityReport {
    let effective_spot = analytics_spot(market);
    let base_volatility = market
        .equity_surface
        .as_ref()
        .map_or(0.0, |surface| surface.flat_volatility);
    let effective_volatility = analytics_volatility(market, base_volatility);
    let parity =
        contract.state.conversion_ratio * effective_spot / contract.spec.spec.face_per_unit * 100.0;
    let premium = clean_price - parity;
    let terminal_time = contract
        .event_grid
        .times
        .last()
        .copied()
        .or_else(|| contract.payment_times.last().copied())
        .unwrap_or(0.0);
    let maturity_carry = market.discount_factor(terminal_time);
    let floor_estimate = contract.state.outstanding_principal * maturity_carry;
    let accrued_interest = active_coupon_accrual(contract)
        .map(|accrued| accrued.amount)
        .unwrap_or(0.0);
    let option_time = terminal_time;
    let rate = if option_time > 0.0 {
        (-maturity_carry.ln() / option_time).max(0.0)
    } else {
        0.0
    };
    let vanilla_equity_option_estimate = ql_vol::black_scholes_price(
        effective_spot,
        contract.state.conversion_price,
        effective_volatility,
        option_time,
        rate,
        0.0,
        true,
    );
    ParityReport {
        parity,
        premium,
        floor_estimate,
        accrued_interest,
        maturity_carry,
        vanilla_equity_option_estimate,
    }
}

/// A small AD smoke boundary used by risk consumers before the full lattice
/// bump report is replaced by a differentiable exercise variant.
pub fn parity_delta_with_ad(conversion_ratio: f64, face_per_unit: f64, spot: f64) -> (f64, f64) {
    let variable = ql_ad::Dual::<1>::variable(spot, 0);
    let value = variable * conversion_ratio / face_per_unit * 100.0;
    (value.val, value.d[0])
}

pub fn clean_dirty_report(contract: &ResolvedConvertibleBond, clean_price: f64) -> AccruedInterest {
    active_coupon_accrual(contract)
        .map(|mut result| {
            result.clean_price = clean_price;
            result.dirty_price =
                clean_price + result.amount / contract.spec.spec.face_per_unit * 100.0;
            result
        })
        .unwrap_or(AccruedInterest {
            amount: 0.0,
            fraction: 0.0,
            clean_price,
            dirty_price: clean_price,
        })
}

/// Accrued coupon amount quoted per 100 par at the contract valuation date.
pub fn accrued_interest_per_100(contract: &ResolvedConvertibleBond) -> f64 {
    active_coupon_accrual(contract)
        .map(|accrued| accrued.amount / contract.spec.spec.face_per_unit * 100.0)
        .unwrap_or(0.0)
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BondYieldAnalytics {
    pub dirty_price: f64,
    pub clean_price: f64,
    pub accrued_interest_100: f64,
    pub parity: f64,
    pub conversion_premium_rate: f64,
    pub double_low: f64,
    pub pure_bond_value_continuous: f64,
    pub pure_bond_value_annual: f64,
    pub pure_bond_premium_rate: f64,
    pub ytm_pre_tax: Option<f64>,
    pub ytm_post_tax: Option<f64>,
    pub put_ytm_pre_tax: Option<f64>,
    pub macaulay_duration: Option<f64>,
    pub modified_duration: Option<f64>,
    pub convexity: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThreeLineZone {
    SafeArbitrageZone,
    BalancedOffenseDefenseZone,
    AggressiveEquityZone,
    HighPremiumDefensiveZone,
}

impl ThreeLineZone {
    #[allow(non_upper_case_globals)]
    pub const SubstantialSafetyZone: Self = Self::BalancedOffenseDefenseZone;
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThreeLineSafetyReport {
    pub debt_bottom_line: f64,
    pub debt_bottom_protection_pct: f64,
    pub discounted_put_floor: f64,
    pub pure_bond_value_annual: f64,
    pub put_trigger_spot: Option<f64>,
    pub call_trigger_spot: Option<f64>,
    pub call_trigger_parity: f64,
    pub put_ytm_pre_tax: Option<f64>,
    pub put_ytm_post_tax: Option<f64>,
    pub ytm_pre_tax: Option<f64>,
    pub ytm_post_tax: Option<f64>,
    pub zone: ThreeLineZone,
}

pub fn bond_yield_analytics(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_market_price: f64,
    credit_yield_annual: Option<f64>,
) -> Result<BondYieldAnalytics, crate::errors::CbPricingError> {
    bond_yield_analytics_with_tax(
        contract,
        market,
        dirty_market_price,
        credit_yield_annual,
        CbInvestorTaxRegime::IndividualOrPublicFund20Pct,
    )
}

pub fn bond_yield_analytics_with_tax(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_market_price: f64,
    credit_yield_annual: Option<f64>,
    tax_regime: CbInvestorTaxRegime,
) -> Result<BondYieldAnalytics, crate::errors::CbPricingError> {
    if !dirty_market_price.is_finite() || dirty_market_price <= 0.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "dirty market price must be finite and positive".into(),
        ));
    }
    let accrued = accrued_interest_per_100(contract);
    let clean = dirty_market_price - accrued;
    let parity = contract.state.conversion_ratio * analytics_spot(market)
        / contract.spec.spec.face_per_unit
        * 100.0;
    let conversion_premium_rate = if parity > 0.0 {
        dirty_market_price / parity - 1.0
    } else {
        0.0
    };
    let cashflows = future_bond_cashflows(contract);
    let pure_bond_value_continuous = cashflows
        .iter()
        .map(|(time, cash, _)| {
            *cash * market.discount_factor(*time) * market.survival_probability(*time)
        })
        .sum::<f64>();
    let annual_yield = credit_yield_annual.unwrap_or_else(|| {
        let time = contract.event_grid.times.last().copied().unwrap_or(0.0);
        if time > 0.0 {
            market.discount_factor(time).powf(-1.0 / time) - 1.0
        } else {
            0.0
        }
    });
    if !annual_yield.is_finite() || annual_yield <= -1.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "credit yield must be finite and greater than -100%".into(),
        ));
    }
    let pure_bond_value_annual = cashflows
        .iter()
        .map(|(time, cash, _)| *cash * (1.0 + annual_yield).powf(-*time))
        .sum::<f64>();
    let pure_bond_premium_rate = if pure_bond_value_annual > 0.0 {
        dirty_market_price / pure_bond_value_annual - 1.0
    } else {
        0.0
    };
    let pre_tax_cashflows = cashflows
        .iter()
        .map(|(time, cash, _)| (*time, *cash))
        .collect::<Vec<_>>();
    let ytm_pre_tax = solve_yield(dirty_market_price, &pre_tax_cashflows);
    let initial_outstanding_100 =
        contract.state.outstanding_principal / contract.spec.spec.face_per_unit * 100.0;
    let post_tax_cashflows = taxed_cashflows(
        &cashflows,
        initial_outstanding_100,
        tax_regime.coupon_tax_rate(),
    );
    let ytm_post_tax = solve_yield(dirty_market_price, &post_tax_cashflows);
    let put_ytm_pre_tax = future_put_yield(contract, dirty_market_price, &cashflows);
    let (macaulay_duration, modified_duration, convexity) = ytm_pre_tax
        .map(|yield_rate| duration_measures(yield_rate, &pre_tax_cashflows, dirty_market_price))
        .unwrap_or((None, None, None));
    Ok(BondYieldAnalytics {
        dirty_price: dirty_market_price,
        clean_price: clean,
        accrued_interest_100: accrued,
        parity,
        conversion_premium_rate,
        double_low: dirty_market_price + 100.0 * conversion_premium_rate,
        pure_bond_value_continuous,
        pure_bond_value_annual,
        pure_bond_premium_rate,
        ytm_pre_tax,
        ytm_post_tax,
        put_ytm_pre_tax,
        macaulay_duration,
        modified_duration,
        convexity,
    })
}

pub fn three_line_safety_report(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_market_price: f64,
    credit_yield_annual: Option<f64>,
    tax_regime: CbInvestorTaxRegime,
) -> Result<ThreeLineSafetyReport, crate::errors::CbPricingError> {
    let analytics = bond_yield_analytics_with_tax(
        contract,
        market,
        dirty_market_price,
        credit_yield_annual,
        tax_regime,
    )?;
    let cashflows = future_bond_cashflows(contract);
    let annual_yield = credit_yield_annual.unwrap_or_else(|| {
        let time = contract.event_grid.times.last().copied().unwrap_or(0.0);
        if time > 0.0 {
            market.discount_factor(time).powf(-1.0 / time) - 1.0
        } else {
            0.0
        }
    });
    let discounted_put_floor = discounted_put_floor(contract, &cashflows, annual_yield);
    let debt_bottom_line = analytics.pure_bond_value_annual.max(discounted_put_floor);
    let debt_bottom_protection_pct = (debt_bottom_line - dirty_market_price) / dirty_market_price;
    let put_trigger_spot = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .filter_map(|put| {
            put.trigger
                .map(|trigger| trigger.threshold * contract.state.conversion_price)
        })
        .next();
    let call_trigger_spot = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .filter_map(|call| {
            call.trigger
                .map(|trigger| trigger.threshold * contract.state.conversion_price)
        })
        .next();
    let call_trigger_parity = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .filter_map(|call| call.trigger.map(|trigger| trigger.threshold * 100.0))
        .next()
        .unwrap_or(130.0);
    let post_tax_cashflows = taxed_cashflows(
        &cashflows,
        contract.state.outstanding_principal / contract.spec.spec.face_per_unit * 100.0,
        tax_regime.coupon_tax_rate(),
    );
    let put_ytm_post_tax =
        future_put_yield_from_cashflows(contract, dirty_market_price, &post_tax_cashflows);
    let zone = classify_three_line_zone(
        analytics.conversion_premium_rate,
        debt_bottom_protection_pct,
        analytics.parity,
        dirty_market_price,
    );
    Ok(ThreeLineSafetyReport {
        debt_bottom_line,
        debt_bottom_protection_pct,
        discounted_put_floor,
        pure_bond_value_annual: analytics.pure_bond_value_annual,
        put_trigger_spot,
        call_trigger_spot,
        call_trigger_parity,
        put_ytm_pre_tax: analytics.put_ytm_pre_tax,
        put_ytm_post_tax,
        ytm_pre_tax: analytics.ytm_pre_tax,
        ytm_post_tax: analytics.ytm_post_tax,
        zone,
    })
}

fn discounted_put_floor(
    contract: &ResolvedConvertibleBond,
    cashflows: &[(f64, f64, f64)],
    annual_yield: f64,
) -> f64 {
    let (put_date, put_price) = contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date > contract.valuation_date)
        .find_map(|event| match event.kind {
            crate::events::EventKind::HolderPut { price, .. } => Some((event.date, price)),
            _ => None,
        })
        .unwrap_or((contract.valuation_date, 0.0));
    if put_date == contract.valuation_date {
        return 0.0;
    }
    let put_time = (put_date - contract.valuation_date) as f64 / 365.0;
    if !annual_yield.is_finite() || annual_yield <= -1.0 {
        return 0.0;
    }
    let value = cashflows
        .iter()
        .filter(|(time, _, _)| *time < put_time - 1e-12)
        .map(|(time, cash, _)| *cash * (1.0 + annual_yield).powf(-*time))
        .sum::<f64>();
    value
        + put_price * 100.0 / contract.spec.spec.face_per_unit
            * (1.0 + annual_yield).powf(-put_time)
}

fn future_put_yield_from_cashflows(
    contract: &ResolvedConvertibleBond,
    price: f64,
    cashflows: &[(f64, f64)],
) -> Option<f64> {
    let (put_date, put_price) = contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date > contract.valuation_date)
        .find_map(|event| match event.kind {
            crate::events::EventKind::HolderPut { price, .. } => Some((event.date, price)),
            _ => None,
        })?;
    let put_time = (put_date - contract.valuation_date) as f64 / 365.0;
    let mut put_cashflows = cashflows
        .iter()
        .filter(|(time, _)| *time < put_time - 1e-12)
        .copied()
        .collect::<Vec<_>>();
    put_cashflows.push((
        put_time,
        put_price * 100.0 / contract.spec.spec.face_per_unit,
    ));
    solve_yield(price, &put_cashflows)
}

fn classify_three_line_zone(
    conversion_premium_rate: f64,
    debt_bottom_protection_pct: f64,
    parity: f64,
    dirty_price: f64,
) -> ThreeLineZone {
    if debt_bottom_protection_pct >= 0.05 && conversion_premium_rate <= 0.10 {
        ThreeLineZone::SafeArbitrageZone
    } else if parity >= dirty_price * 0.95 && conversion_premium_rate <= 0.25 {
        ThreeLineZone::AggressiveEquityZone
    } else if debt_bottom_protection_pct >= -0.05 && conversion_premium_rate <= 0.35 {
        ThreeLineZone::BalancedOffenseDefenseZone
    } else {
        ThreeLineZone::HighPremiumDefensiveZone
    }
}

fn future_bond_cashflows(contract: &ResolvedConvertibleBond) -> Vec<(f64, f64, f64)> {
    let face_scale = 100.0 / contract.spec.spec.face_per_unit;
    let terminal_date = contract.event_grid.dates.last().copied();
    let terminal_time = terminal_date
        .map(|date| (date - contract.valuation_date) as f64 / 365.0)
        .unwrap_or(0.0);
    let mut buckets: Vec<(f64, f64, f64)> = Vec::new();
    for event in contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date > contract.valuation_date)
    {
        let (is_bond, untaxed_principal) = match event.kind {
            crate::events::EventKind::Coupon => (true, 0.0),
            crate::events::EventKind::Redemption => {
                let time = (event.date - contract.valuation_date) as f64 / 365.0;
                (
                    true,
                    if time < terminal_time - 1e-12 {
                        event.cash_amount
                    } else {
                        0.0
                    },
                )
            }
            _ => (false, 0.0),
        };
        if !is_bond {
            continue;
        }
        let time = (event.date - contract.valuation_date) as f64 / 365.0;
        let cash = event.cash_amount * face_scale;
        // Coupon and redemption are deliberately separate in the event book,
        // but a final-coupon-included redemption produces two cashflows at the
        // exact same maturity timestamp.  Aggregate that timestamp here so
        // yield/tax consumers cannot tax one leg as if it were the whole
        // maturity amount.
        if let Some((_, amount, principal)) = buckets
            .iter_mut()
            .find(|(known_time, _, _)| (*known_time - time).abs() <= 1e-12)
        {
            *amount += cash;
            *principal += untaxed_principal * face_scale;
        } else {
            buckets.push((time.max(0.0), cash, untaxed_principal * face_scale));
        }
    }
    buckets
}

fn solve_yield(price: f64, cashflows: &[(f64, f64)]) -> Option<f64> {
    if cashflows.is_empty() || !price.is_finite() || price <= 0.0 {
        return None;
    }
    let horizon = cashflows
        .iter()
        .map(|(time, _)| *time)
        .filter(|time| time.is_finite() && *time > 0.0)
        .max_by(f64::total_cmp)?;
    let mut objective = |u: f64| {
        cashflows
            .iter()
            .map(|(time, cash)| *cash * (-u * *time).exp())
            .sum::<f64>()
            - price
    };
    let mut low_u = 0.05_f64.ln();
    let mut high_u = 6.0_f64.ln();
    let mut low = objective(low_u);
    let mut high = objective(high_u);
    let mut width = high_u - low_u;
    let mut iterations = 0;
    while low.is_finite() && high.is_finite() && low * high > 0.0 && iterations < 64 {
        if low > 0.0 && high > 0.0 {
            let next = (high_u + width).min(40.0);
            if next == high_u {
                break;
            }
            high_u = next;
            high = objective(high_u);
        } else if low < 0.0 && high < 0.0 {
            let next = (low_u - width).max(-20.0);
            if next == low_u {
                break;
            }
            low_u = next;
            low = objective(low_u);
        } else {
            break;
        }
        width *= 2.0;
        iterations += 1;
    }
    if !low.is_finite() || !high.is_finite() || low * high > 0.0 {
        return None;
    }
    let root = brent_solve(&mut objective, low_u, high_u, 1e-13, 300).ok()?;
    if !root.is_finite() {
        return None;
    }
    let yield_rate = root.exp() - 1.0;
    // Financial plausibility bound and a post-solve residual check.  The
    // latter catches roots returned near a pole when cashflows are almost
    // coincident with the valuation date.
    // Keep the legacy short-horizon analytical quote available for callers
    // that explicitly request it; the ETL engine marks these observations as
    // NearMaturityOrUnboundedYtm and excludes them from calibration/metrics.
    // Explosive short-horizon values therefore never reach Gold.
    if horizon < 5.0 / 365.0 {
        return yield_rate.is_finite().then_some(yield_rate);
    }
    if !yield_rate.is_finite() || yield_rate.abs() > 5.0 {
        return None;
    }
    let residual = objective(root).abs();
    let scale = price.max(1.0);
    (residual.is_finite() && residual <= 1e-8 * scale).then_some(yield_rate)
}

fn taxed_cashflows(
    cashflows: &[(f64, f64, f64)],
    initial_outstanding_100: f64,
    tax_rate: f64,
) -> Vec<(f64, f64)> {
    let after_tax_coupon = (1.0 - tax_rate).clamp(0.0, 1.0);
    let final_time = cashflows
        .iter()
        .map(|(time, _, _)| *time)
        .max_by(f64::total_cmp);
    let prior_partial_principal_100: f64 = cashflows
        .iter()
        .filter(|(time, _, _)| final_time.is_some_and(|maturity| *time < maturity - 1e-12))
        .map(|(_, _, principal)| *principal)
        .sum();
    cashflows
        .iter()
        .map(|(time, cash, principal)| {
            let net = if final_time.is_some_and(|maturity| (maturity - *time).abs() <= 1e-12) {
                let rem_par_100 = (initial_outstanding_100 - prior_partial_principal_100).max(0.0);
                if *cash > rem_par_100 {
                    rem_par_100 + after_tax_coupon * (*cash - rem_par_100)
                } else {
                    *cash
                }
            } else {
                (*cash - *principal).max(0.0) * after_tax_coupon + *principal
            };
            (*time, net)
        })
        .collect()
}

fn future_put_yield(
    contract: &ResolvedConvertibleBond,
    price: f64,
    cashflows: &[(f64, f64, f64)],
) -> Option<f64> {
    let (put_date, put_price) = contract
        .event_book
        .events
        .iter()
        .filter(|event| event.date > contract.valuation_date)
        .find_map(|event| match event.kind {
            crate::events::EventKind::HolderPut { price, .. } => Some((event.date, price)),
            _ => None,
        })?;
    let put_time = (put_date - contract.valuation_date) as f64 / 365.0;
    let mut put_cashflows = cashflows
        .iter()
        .filter(|(time, _, _)| *time < put_time - 1e-12)
        .map(|(time, cash, _)| (*time, *cash))
        .collect::<Vec<_>>();
    put_cashflows.push((
        put_time,
        put_price * 100.0 / contract.spec.spec.face_per_unit,
    ));
    solve_yield(price, &put_cashflows)
}

fn duration_measures(
    yield_rate: f64,
    cashflows: &[(f64, f64)],
    price: f64,
) -> (Option<f64>, Option<f64>, Option<f64>) {
    if !price.is_finite() || price <= 0.0 || yield_rate <= -1.0 {
        return (None, None, None);
    }
    let mut macaulay = 0.0;
    let mut convexity = 0.0;
    let one_plus_y_sq = (1.0 + yield_rate).powi(2);
    for (time, cash) in cashflows {
        let discount = (1.0 + yield_rate).powf(-*time);
        let weighted_pv = *time * *cash * discount;
        macaulay += weighted_pv;
        convexity += (*time + 1.0) * weighted_pv / one_plus_y_sq;
    }
    let macaulay = macaulay / price;
    let modified = macaulay / (1.0 + yield_rate);
    let convexity = convexity / price;
    (Some(macaulay), Some(modified), Some(convexity))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CbValuationQuadrant {
    DoubleLowGoldenPit,
    AggressiveEquity,
    DefensiveBondFloor,
    HighPriceHighPremiumRisk,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CbUniverseEntry<'a> {
    pub contract: &'a ResolvedConvertibleBond,
    pub market: &'a ConvertibleMarketSnapshot,
    pub dirty_market_price: f64,
    pub credit_yield_annual: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbRankedCandidate {
    pub id: InstrumentId,
    pub dirty_price: f64,
    pub parity: f64,
    pub conversion_premium_rate: f64,
    pub double_low: f64,
    pub debt_bottom_line: f64,
    pub debt_bottom_protection_pct: f64,
    pub ytm_post_tax: Option<f64>,
    pub quadrant: CbValuationQuadrant,
    pub zone: ThreeLineZone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThreeLineWeightingScheme {
    EqualWeight,
    InverseDoubleLow,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThreeLinePortfolioConfig {
    pub tax_regime: CbInvestorTaxRegime,
    pub weighting: ThreeLineWeightingScheme,
    pub max_clean_price: f64,
    pub max_conversion_premium_rate: f64,
    pub min_post_tax_ytm: f64,
    pub call_risk_exit_clean_price: f64,
    pub max_single_weight: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThreeLinePositionAllocation {
    pub id: String,
    pub weight: f64,
    pub zone: ThreeLineZone,
    pub quadrant: CbValuationQuadrant,
    pub clean_price: f64,
    pub conversion_premium_rate: f64,
    pub double_low: f64,
    pub ytm_post_tax: Option<f64>,
    pub debt_bottom_protection_pct: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ThreeLinePortfolioReport {
    pub positions: Vec<ThreeLinePositionAllocation>,
    pub exit_rotation_ids: Vec<String>,
    pub invested_weight: f64,
    pub cash_reserve_weight: f64,
    pub weighted_clean_price: f64,
    pub weighted_conversion_premium_rate: f64,
    pub weighted_double_low: f64,
    pub weighted_post_tax_ytm: f64,
    pub weighted_debt_bottom_protection_pct: f64,
}

/// Rank a universe by the common double-low score while retaining the debt
/// bottom line and three-line safety classification used by book screens.
pub fn rank_double_low_universe(
    entries: &[CbUniverseEntry<'_>],
    tax_regime: CbInvestorTaxRegime,
    price_median_threshold: f64,
    premium_rate_threshold: f64,
) -> Result<Vec<CbRankedCandidate>, crate::errors::CbPricingError> {
    if !price_median_threshold.is_finite() || !premium_rate_threshold.is_finite() {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "screen thresholds must be finite".into(),
        ));
    }
    let mut ranked = Vec::with_capacity(entries.len());
    for entry in entries {
        let analytics = bond_yield_analytics_with_tax(
            entry.contract,
            entry.market,
            entry.dirty_market_price,
            entry.credit_yield_annual,
            tax_regime,
        )?;
        let safety = three_line_safety_report(
            entry.contract,
            entry.market,
            entry.dirty_market_price,
            entry.credit_yield_annual,
            tax_regime,
        )?;
        if [
            analytics.dirty_price,
            analytics.parity,
            analytics.conversion_premium_rate,
            analytics.double_low,
            safety.debt_bottom_line,
            safety.debt_bottom_protection_pct,
        ]
        .iter()
        .any(|value| !value.is_finite())
            || analytics
                .ytm_post_tax
                .is_some_and(|value| !value.is_finite())
        {
            return Err(crate::errors::CbPricingError::NonFiniteResult);
        }
        let quadrant = if analytics.dirty_price <= price_median_threshold
            && analytics.conversion_premium_rate <= premium_rate_threshold
        {
            CbValuationQuadrant::DoubleLowGoldenPit
        } else if analytics.dirty_price > price_median_threshold
            && analytics.conversion_premium_rate <= premium_rate_threshold
        {
            CbValuationQuadrant::AggressiveEquity
        } else if analytics.dirty_price <= price_median_threshold
            && analytics.conversion_premium_rate > premium_rate_threshold
        {
            CbValuationQuadrant::DefensiveBondFloor
        } else {
            CbValuationQuadrant::HighPriceHighPremiumRisk
        };
        ranked.push(CbRankedCandidate {
            id: entry.contract.spec.spec.id.clone(),
            dirty_price: analytics.dirty_price,
            parity: analytics.parity,
            conversion_premium_rate: analytics.conversion_premium_rate,
            double_low: analytics.double_low,
            debt_bottom_line: safety.debt_bottom_line,
            debt_bottom_protection_pct: safety.debt_bottom_protection_pct,
            ytm_post_tax: analytics.ytm_post_tax,
            quadrant,
            zone: safety.zone,
        });
    }
    ranked.sort_by(|left, right| {
        left.double_low
            .total_cmp(&right.double_low)
            .then_with(|| left.id.cmp(&right.id))
    });
    Ok(ranked)
}

pub fn allocate_three_line_portfolio(
    entries: &[CbUniverseEntry<'_>],
    config: &ThreeLinePortfolioConfig,
) -> Result<ThreeLinePortfolioReport, crate::errors::CbPricingError> {
    if entries.is_empty() {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "three-line portfolio entries must be non-empty".into(),
        ));
    }
    if !config.max_clean_price.is_finite() || config.max_clean_price <= 0.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "max_clean_price must be finite and positive".into(),
        ));
    }
    if !config.max_conversion_premium_rate.is_finite() || config.max_conversion_premium_rate < 0.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "max_conversion_premium_rate must be finite and non-negative".into(),
        ));
    }
    if !config.min_post_tax_ytm.is_finite() {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "min_post_tax_ytm must be finite".into(),
        ));
    }
    if !config.call_risk_exit_clean_price.is_finite() || config.call_risk_exit_clean_price <= 0.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "call_risk_exit_clean_price must be finite and positive".into(),
        ));
    }
    if !config.max_single_weight.is_finite()
        || config.max_single_weight <= 0.0
        || config.max_single_weight > 1.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "max_single_weight must be finite and in (0, 1]".into(),
        ));
    }

    struct Candidate {
        id: String,
        clean_price: f64,
        conversion_premium_rate: f64,
        double_low: f64,
        ytm_post_tax: Option<f64>,
        safety: ThreeLineSafetyReport,
        quadrant: CbValuationQuadrant,
    }
    let mut candidates = Vec::with_capacity(entries.len());
    for entry in entries {
        let analytics = bond_yield_analytics_with_tax(
            entry.contract,
            entry.market,
            entry.dirty_market_price,
            entry.credit_yield_annual,
            config.tax_regime,
        )?;
        let safety = three_line_safety_report(
            entry.contract,
            entry.market,
            entry.dirty_market_price,
            entry.credit_yield_annual,
            config.tax_regime,
        )?;
        let quadrant = if analytics.dirty_price <= config.max_clean_price
            && analytics.conversion_premium_rate <= config.max_conversion_premium_rate
        {
            CbValuationQuadrant::DoubleLowGoldenPit
        } else if analytics.dirty_price > config.max_clean_price
            && analytics.conversion_premium_rate <= config.max_conversion_premium_rate
        {
            CbValuationQuadrant::AggressiveEquity
        } else if analytics.dirty_price <= config.max_clean_price
            && analytics.conversion_premium_rate > config.max_conversion_premium_rate
        {
            CbValuationQuadrant::DefensiveBondFloor
        } else {
            CbValuationQuadrant::HighPriceHighPremiumRisk
        };
        candidates.push(Candidate {
            id: entry.contract.spec.spec.id.as_str().to_owned(),
            clean_price: analytics.clean_price,
            conversion_premium_rate: analytics.conversion_premium_rate,
            double_low: analytics.double_low,
            ytm_post_tax: analytics.ytm_post_tax,
            safety,
            quadrant,
        });
    }
    candidates.sort_by(|left, right| {
        left.double_low
            .total_cmp(&right.double_low)
            .then_with(|| left.id.cmp(&right.id))
    });
    let mut exit_rotation_ids = candidates
        .iter()
        .filter(|candidate| candidate.clean_price >= config.call_risk_exit_clean_price)
        .map(|candidate| candidate.id.clone())
        .collect::<Vec<_>>();
    exit_rotation_ids.sort();

    let eligible = candidates
        .iter()
        .enumerate()
        .filter(|(_, candidate)| {
            candidate.clean_price <= config.max_clean_price
                && candidate.clean_price < config.call_risk_exit_clean_price
                && candidate.conversion_premium_rate <= config.max_conversion_premium_rate
                && candidate
                    .ytm_post_tax
                    .is_some_and(|ytm| ytm >= config.min_post_tax_ytm)
                && matches!(
                    candidate.safety.zone,
                    ThreeLineZone::SubstantialSafetyZone | ThreeLineZone::SafeArbitrageZone
                )
        })
        .map(|(index, _)| index)
        .collect::<Vec<_>>();
    let target_invested = (eligible.len() as f64 * config.max_single_weight).min(1.0);
    let raw_weights = eligible
        .iter()
        .map(|index| match config.weighting {
            ThreeLineWeightingScheme::EqualWeight => 1.0,
            ThreeLineWeightingScheme::InverseDoubleLow => {
                1.0 / candidates[*index].double_low.max(1.0)
            }
        })
        .collect::<Vec<_>>();
    let mut weights = vec![0.0; eligible.len()];
    if target_invested > 0.0 {
        let mut active = vec![true; eligible.len()];
        let mut remaining_target = target_invested;
        let mut remaining_raw = raw_weights.iter().sum::<f64>();
        loop {
            if remaining_target <= 1e-14 || remaining_raw <= 0.0 {
                break;
            }
            let mut capped = false;
            for index in 0..eligible.len() {
                if active[index]
                    && remaining_target * raw_weights[index] / remaining_raw
                        > config.max_single_weight
                {
                    weights[index] = config.max_single_weight;
                    active[index] = false;
                    remaining_target -= config.max_single_weight;
                    remaining_raw -= raw_weights[index];
                    capped = true;
                }
            }
            if !capped {
                for index in 0..eligible.len() {
                    if active[index] {
                        weights[index] = remaining_target * raw_weights[index] / remaining_raw;
                    }
                }
                break;
            }
        }
    }

    let positions = eligible
        .iter()
        .enumerate()
        .map(|(weight_index, candidate_index)| {
            let candidate = &candidates[*candidate_index];
            ThreeLinePositionAllocation {
                id: candidate.id.clone(),
                weight: weights[weight_index],
                zone: candidate.safety.zone,
                quadrant: candidate.quadrant,
                clean_price: candidate.clean_price,
                conversion_premium_rate: candidate.conversion_premium_rate,
                double_low: candidate.double_low,
                ytm_post_tax: candidate.ytm_post_tax,
                debt_bottom_protection_pct: candidate.safety.debt_bottom_protection_pct,
            }
        })
        .collect::<Vec<_>>();
    let invested_weight = positions
        .iter()
        .map(|position| position.weight)
        .sum::<f64>();
    let cash_reserve_weight = (1.0 - invested_weight).max(0.0);
    let normalization = invested_weight.max(1e-12);
    let weighted_clean_price = if invested_weight > 0.0 {
        positions
            .iter()
            .map(|position| position.weight * position.clean_price)
            .sum::<f64>()
            / normalization
    } else {
        0.0
    };
    let weighted_conversion_premium_rate = if invested_weight > 0.0 {
        positions
            .iter()
            .map(|position| position.weight * position.conversion_premium_rate)
            .sum::<f64>()
            / normalization
    } else {
        0.0
    };
    let weighted_double_low = if invested_weight > 0.0 {
        positions
            .iter()
            .map(|position| position.weight * position.double_low)
            .sum::<f64>()
            / normalization
    } else {
        0.0
    };
    let weighted_post_tax_ytm = if invested_weight > 0.0 {
        positions
            .iter()
            .map(|position| position.weight * position.ytm_post_tax.unwrap_or(0.0))
            .sum::<f64>()
            / normalization
    } else {
        0.0
    };
    let weighted_debt_bottom_protection_pct = if invested_weight > 0.0 {
        positions
            .iter()
            .map(|position| position.weight * position.debt_bottom_protection_pct)
            .sum::<f64>()
            / normalization
    } else {
        0.0
    };
    let report = ThreeLinePortfolioReport {
        positions,
        exit_rotation_ids,
        invested_weight,
        cash_reserve_weight,
        weighted_clean_price,
        weighted_conversion_premium_rate,
        weighted_double_low,
        weighted_post_tax_ytm,
        weighted_debt_bottom_protection_pct,
    };
    if [
        report.invested_weight,
        report.cash_reserve_weight,
        report.weighted_clean_price,
        report.weighted_conversion_premium_rate,
        report.weighted_double_low,
        report.weighted_post_tax_ytm,
        report.weighted_debt_bottom_protection_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.positions.iter().any(|position| {
            [
                position.weight,
                position.clean_price,
                position.conversion_premium_rate,
                position.double_low,
                position.debt_bottom_protection_pct,
            ]
            .iter()
            .any(|value| !value.is_finite())
                || position
                    .ytm_post_tax
                    .is_some_and(|value| !value.is_finite())
        })
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

/// Borrowed inputs that connect the resolved core contract and market to the
/// higher-level convertible-bond analytics layer.
#[derive(Debug, Clone, Copy)]
pub struct CbAnalyticsContext<'a> {
    pub contract: &'a crate::resolve::ResolvedConvertibleBond,
    pub market: &'a crate::market::ConvertibleMarketSnapshot,
    pub valuation_report: Option<&'a crate::risk::ConvertibleBondReport>,
    pub market_dirty_price_per_100: Option<f64>,
}

impl CbAnalyticsContext<'_> {
    /// Validate the immutable core-to-analytics bridge inputs before a
    /// higher-level analyzer derives prices or maturities from them.
    pub fn validate(&self) -> Result<(), crate::errors::CcbError> {
        if !self.market.spot.is_finite() || self.market.spot <= 0.0 {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "market spot must be finite and positive".into(),
            ));
        }
        if self
            .market_dirty_price_per_100
            .is_some_and(|price| !price.is_finite() || price <= 0.0)
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "market dirty price must be finite and positive".into(),
            ));
        }
        if self.market_dirty_price_per_100.is_none()
            && self
                .valuation_report
                .is_some_and(|report| !report.model_price.is_finite() || report.model_price <= 0.0)
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "valuation report model price must be finite and positive".into(),
            ));
        }
        let maturity = self.contract.spec.spec.maturity_date;
        let valuation = self.contract.valuation_date;
        if maturity < valuation {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "contract maturity precedes valuation date".into(),
            ));
        }
        Ok(())
    }
}

/// Unified parity, floor, premium, and lifecycle metrics for one resolved
/// convertible-bond valuation context.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbUnifiedContractBridgeReport {
    pub face_scale_to_100: f64,
    pub accrued_interest_per_100: f64,
    pub parity_per_100: f64,
    pub effective_dirty_price_per_100: f64,
    pub effective_clean_price_per_100: f64,
    pub engine_bond_floor_per_100: f64,
    pub engine_equity_option_value_per_100: f64,
    pub conversion_premium_rate: f64,
    pub pure_bond_premium_rate: f64,
    pub double_low_score: f64,
    pub remaining_maturity_years: f64,
    pub active_trigger_counter_count: usize,
}

/// Evaluate the unified core-to-analytics contract bridge without mutating
/// the resolved contract, market snapshot, or valuation report.
pub fn evaluate_cb_unified_contract_analytics_bridge(
    ctx: &CbAnalyticsContext<'_>,
) -> Result<CbUnifiedContractBridgeReport, crate::errors::CcbError> {
    let face_per_unit = ctx.contract.spec.spec.face_per_unit;
    if !face_per_unit.is_finite() || face_per_unit <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid face_per_unit".into(),
        ));
    }
    let face_scale_to_100 = 100.0 / face_per_unit;
    let accrued_interest_per_100 = accrued_interest_per_100(ctx.contract);
    // `parity_report` also computes diagnostics that depend on the quoted
    // clean price, but parity itself is independent of that argument.  Keep
    // the existing public three-argument API intact while using a neutral
    // clean-price input for this bridge.
    let parity = parity_report(ctx.contract, ctx.market, 0.0);
    let parity_per_100 = parity.parity;
    let model_dirty_per_100 = ctx
        .valuation_report
        .map(|report| report.model_price * face_scale_to_100);
    let effective_dirty_price_per_100 = ctx
        .market_dirty_price_per_100
        .or(model_dirty_per_100)
        .unwrap_or(parity_per_100.max(100.0));
    let effective_clean_price_per_100 = effective_dirty_price_per_100 - accrued_interest_per_100;
    let engine_bond_floor_per_100 = ctx
        .valuation_report
        .map(|report| report.bond_floor * face_scale_to_100)
        .unwrap_or(parity.floor_estimate.max(1.0));
    let engine_equity_option_value_per_100 =
        (effective_dirty_price_per_100 - engine_bond_floor_per_100).max(0.0);
    if !parity_per_100.is_finite()
        || parity_per_100 <= 0.0
        || !engine_bond_floor_per_100.is_finite()
        || engine_bond_floor_per_100 <= 0.0
        || !effective_dirty_price_per_100.is_finite()
        || effective_dirty_price_per_100 <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-positive bridge inputs".into(),
        ));
    }
    let conversion_premium_rate = (effective_dirty_price_per_100 - parity_per_100) / parity_per_100;
    let pure_bond_premium_rate =
        (effective_dirty_price_per_100 - engine_bond_floor_per_100) / engine_bond_floor_per_100;
    let double_low_score = effective_dirty_price_per_100 + 100.0 * conversion_premium_rate;
    let remaining_maturity_years = ctx
        .contract
        .event_grid
        .times
        .last()
        .copied()
        .unwrap_or(0.0)
        .max(0.0);
    let active_trigger_counter_count = ctx
        .contract
        .state
        .trigger_counters
        .iter()
        .filter(|counter| counter.qualifying_days > 0)
        .count();
    let report = CbUnifiedContractBridgeReport {
        face_scale_to_100,
        accrued_interest_per_100,
        parity_per_100,
        effective_dirty_price_per_100,
        effective_clean_price_per_100,
        engine_bond_floor_per_100,
        engine_equity_option_value_per_100,
        conversion_premium_rate,
        pure_bond_premium_rate,
        double_low_score,
        remaining_maturity_years,
        active_trigger_counter_count,
    };
    let numeric_fields = [
        report.face_scale_to_100,
        report.accrued_interest_per_100,
        report.parity_per_100,
        report.effective_dirty_price_per_100,
        report.effective_clean_price_per_100,
        report.engine_bond_floor_per_100,
        report.engine_equity_option_value_per_100,
        report.conversion_premium_rate,
        report.pure_bond_premium_rate,
        report.double_low_score,
        report.remaining_maturity_years,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "unified bridge result is non-finite".into(),
        ));
    }
    Ok(report)
}
