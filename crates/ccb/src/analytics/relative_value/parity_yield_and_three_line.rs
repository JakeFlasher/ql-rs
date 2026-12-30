//! Conversion parity, clean/dirty accrual, investor tax regimes, bond yield and duration, three-line safety zones, double-low ranking, three-line portfolio allocation, and the unified contract analytics bridge.

use crate::analytics::common::{
    all_finite, analytics_spot, analytics_volatility, solve_yield, upcoming_events,
};
use crate::cashflows::AccruedInterest;
use crate::contract::InstrumentId;
use crate::events::{EventKind, ResolvedEvent};
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::{ResolvedConvertibleBond, is_common_due_cash};
use crate::risk::cash_to_per_100;
use ql_ad::{Jet2Term, Real, ScaledJetCoeff};
use serde::{Deserialize, Serialize};

/// Scenario rates on coupon income and positive redemption premiums.
/// Put settlements retain the quoted cash amount. Separate coupons remain taxable.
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

pub(crate) fn parity_per_100<T: Real>(ratio: f64, face: f64, spot: T) -> T {
    let gross = spot * ratio;
    let per_face = gross / face;
    if (gross.val().is_normal() && per_face.val().is_normal() && per_face.all_lanes_finite())
        || !face.is_finite()
        || face <= 0.
    {
        return per_face * 100.;
    }
    let slope = ScaledJetCoeff::from_f64(ratio) * 100. / face;
    T::lift_jet2(
        &[spot],
        (slope * spot.val()).to_f64(),
        &Jet2Term {
            grad: [slope],
            ..Jet2Term::zero()
        },
    )
}

pub fn parity_report(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    clean_price: f64,
) -> ParityReport {
    let effective_spot = analytics_spot(market);
    let parity = parity_per_100(
        contract.state.conversion_ratio,
        contract.spec.spec.face_per_unit,
        effective_spot,
    );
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
    let accrued_interest = contract.accrued_cash();
    let vanilla_equity_option_estimate = if contract.closed_lifecycle() {
        0.
    } else {
        let base_volatility = market
            .equity_surface
            .as_ref()
            .map_or(0.0, |surface| surface.flat_volatility);
        let effective_volatility = analytics_volatility(market, base_volatility);
        let rate = if terminal_time > 0.0 {
            (-maturity_carry.ln() / terminal_time).max(0.0)
        } else {
            0.0
        };
        ql_vol::black_scholes_price(
            effective_spot,
            contract.state.conversion_price,
            effective_volatility,
            terminal_time,
            rate,
            0.0,
            true,
        )
    };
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
    let value = parity_per_100(conversion_ratio, face_per_unit, variable);
    (value.val, value.d[0])
}

pub fn clean_dirty_report(contract: &ResolvedConvertibleBond, clean_price: f64) -> AccruedInterest {
    let face = contract.spec.spec.face_per_unit;
    let (amount, fraction) =
        crate::cashflows::coupon_accrual(&contract.coupons, contract.valuation_date, face);
    AccruedInterest {
        amount,
        fraction,
        clean_price,
        dirty_price: clean_price + amount / face * 100.0,
    }
}

/// Accrued coupon amount quoted per 100 par at the contract valuation date.
pub fn accrued_interest_per_100(contract: &ResolvedConvertibleBond) -> f64 {
    contract.accrued_cash() / contract.spec.spec.face_per_unit * 100.0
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
    yield_and_put_floor(
        contract,
        market,
        dirty_market_price,
        credit_yield_annual,
        tax_regime,
    )
    .map(|(analytics, _)| analytics)
}

fn yield_and_put_floor(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_market_price: f64,
    credit_yield_annual: Option<f64>,
    tax_regime: CbInvestorTaxRegime,
) -> Result<(BondYieldAnalytics, f64), crate::errors::CbPricingError> {
    if !dirty_market_price.is_finite() || dirty_market_price <= 0.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "dirty market price must be finite and positive".into(),
        ));
    }
    contract.validate_market_identity(market)?;
    market.validate_for_pricing()?;
    let accrued = accrued_interest_per_100(contract);
    let clean = dirty_market_price - accrued;
    let parity = parity_per_100(
        contract.state.conversion_ratio,
        contract.spec.spec.face_per_unit,
        analytics_spot(market),
    );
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
    let post_tax_cashflows = taxed_cashflows(&cashflows, tax_regime.coupon_tax_rate());
    let ytm_post_tax = solve_yield(dirty_market_price, &post_tax_cashflows);
    let put_flows = put_cashflows(contract, 0.0);
    let put_ytm_pre_tax = solve_yield(dirty_market_price, &put_flows);
    let discounted_put_floor = put_flows
        .into_iter()
        .map(|(time, cash)| cash * (1.0 + annual_yield).powf(-time))
        .sum::<f64>();
    let (macaulay_duration, modified_duration, convexity) = ytm_pre_tax
        .map(|yield_rate| duration_measures(yield_rate, &pre_tax_cashflows, dirty_market_price))
        .unwrap_or((None, None, None));
    let double_low = dirty_market_price + 100.0 * conversion_premium_rate;
    if !all_finite(&[
        accrued,
        clean,
        parity,
        conversion_premium_rate,
        double_low,
        pure_bond_value_continuous,
        pure_bond_value_annual,
        pure_bond_premium_rate,
        discounted_put_floor,
    ]) || [macaulay_duration, modified_duration, convexity]
        .into_iter()
        .flatten()
        .any(|x| !x.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok((
        BondYieldAnalytics {
            dirty_price: dirty_market_price,
            clean_price: clean,
            accrued_interest_100: accrued,
            parity,
            conversion_premium_rate,
            double_low,
            pure_bond_value_continuous,
            pure_bond_value_annual,
            pure_bond_premium_rate,
            ytm_pre_tax,
            ytm_post_tax,
            put_ytm_pre_tax,
            macaulay_duration,
            modified_duration,
            convexity,
        },
        discounted_put_floor,
    ))
}

pub fn three_line_safety_report(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_market_price: f64,
    credit_yield_annual: Option<f64>,
    tax_regime: CbInvestorTaxRegime,
) -> Result<ThreeLineSafetyReport, crate::errors::CbPricingError> {
    yield_and_safety(
        contract,
        market,
        dirty_market_price,
        credit_yield_annual,
        tax_regime,
    )
    .map(|(_, safety)| safety)
}

pub(crate) fn yield_and_safety(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_market_price: f64,
    credit_yield_annual: Option<f64>,
    tax_regime: CbInvestorTaxRegime,
) -> Result<(BondYieldAnalytics, ThreeLineSafetyReport), crate::errors::CbPricingError> {
    let (analytics, discounted_put_floor) = yield_and_put_floor(
        contract,
        market,
        dirty_market_price,
        credit_yield_annual,
        tax_regime,
    )?;
    let debt_bottom_line = analytics.pure_bond_value_annual.max(discounted_put_floor);
    let debt_bottom_protection_pct = (debt_bottom_line - dirty_market_price) / dirty_market_price;
    let put_trigger_spot = contract
        .spec
        .spec
        .holder_puts
        .iter()
        .find_map(|put| put.trigger)
        .map(|trigger| trigger.threshold * contract.state.conversion_price);
    let call_trigger = contract
        .spec
        .spec
        .issuer_calls
        .iter()
        .find_map(|call| call.trigger);
    let call_trigger_spot =
        call_trigger.map(|trigger| trigger.threshold * contract.state.conversion_price);
    let call_trigger_parity = call_trigger.map_or(130., |trigger| trigger.threshold * 100.);
    if !debt_bottom_protection_pct.is_finite()
        || !call_trigger_parity.is_finite()
        || put_trigger_spot.is_some_and(|s| !s.is_finite())
        || call_trigger_spot.is_some_and(|s| !s.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    let put_ytm_post_tax = solve_yield(
        dirty_market_price,
        &put_cashflows(contract, tax_regime.coupon_tax_rate()),
    );
    let zone = classify_three_line_zone(
        analytics.conversion_premium_rate,
        debt_bottom_protection_pct,
        analytics.parity,
        dirty_market_price,
    );
    Ok((
        analytics,
        ThreeLineSafetyReport {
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
        },
    ))
}

fn put_cashflows(contract: &ResolvedConvertibleBond, coupon_tax: f64) -> Vec<(f64, f64)> {
    let Some(put) = upcoming_events(contract).find(|event| {
        matches!(event.kind, EventKind::HolderPut { .. })
            && contract.exercise_settlement_date(event) > contract.valuation_date
    }) else {
        return Vec::new();
    };
    let settlement = contract.exercise_settlement_date(put);
    // Exercise follows coupons and amortization, replacing only the final redemption.
    let mut flows = buyer_cashflows(contract)
        .take_while(|event| event.date <= settlement)
        .filter(|event| is_common_due_cash(contract, event))
        .map(|event| {
            let time = (event.date - contract.valuation_date) as f64 / 365.0;
            let cash = cash_to_per_100(contract, event.cash_amount);
            let net = if matches!(event.kind, EventKind::Coupon) {
                cash * (1.0 - coupon_tax)
            } else {
                cash
            };
            (time, net)
        })
        .collect::<Vec<_>>();
    flows.push((
        (settlement - contract.valuation_date) as f64 / 365.0,
        cash_to_per_100(contract, put.cash_amount),
    ));
    flows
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

// These quote APIs have no separate trade settlement date. A buyer on
// the valuation date does not receive a coupon that has already detached.
// The historical holder's ledger still records it until payment.
fn buyer_cashflows(contract: &ResolvedConvertibleBond) -> impl Iterator<Item = &ResolvedEvent> {
    contract
        .event_book
        .events
        .iter()
        .filter(|e| e.date > contract.valuation_date)
        .filter(|event| match event.kind {
            EventKind::Redemption => true,
            EventKind::Coupon => {
                // Use the resolver's index. Unrelated coupons may pay together.
                let coupon = event
                    .source_id
                    .strip_prefix("coupon-")
                    .and_then(|i| i.parse::<usize>().ok())
                    .and_then(|i| contract.coupons.get(i));
                coupon.is_none_or(|c| {
                    c.payment_date != event.date
                        || c.ex_coupon_date
                            .is_none_or(|ex| contract.valuation_date < ex)
                })
            }
            _ => false,
        })
}

// Quoted bond cash and its untaxed principal, both per 100 issued face.
pub(crate) fn future_bond_cashflows(contract: &ResolvedConvertibleBond) -> Vec<(f64, f64, f64)> {
    let mut buckets: Vec<(f64, f64, f64)> = Vec::new();
    for event in buyer_cashflows(contract) {
        let time = (event.date - contract.valuation_date) as f64 / 365.0;
        let untaxed_principal = if matches!(event.kind, EventKind::Redemption) {
            let principal = contract.redemption_principal(event, time);
            // A same-date coupon included in the redemption quote shares
            // the quote's tax basis. Other coupons are separate income.
            let spec = &contract.spec.spec;
            let included =
                if spec.final_coupon_included_in_redemption && event.cash_amount < principal {
                    contract
                        .coupons
                        .iter()
                        .find(|c| {
                            c.accrual_end == spec.maturity_date
                                && c.payment_date == event.date
                                && c.ex_coupon_date
                                    .is_none_or(|ex| contract.valuation_date < ex)
                        })
                        .and_then(|c| c.amount)
                        .unwrap_or(0.)
                } else {
                    0.
                };
            principal.min(event.cash_amount + included)
        } else {
            0.
        };
        let cash = cash_to_per_100(contract, event.cash_amount);
        let untaxed_principal = cash_to_per_100(contract, untaxed_principal);
        if let Some((_, amount, principal)) = buckets
            .last_mut()
            .filter(|(known_time, _, _)| *known_time == time)
        {
            *amount += cash;
            *principal += untaxed_principal;
        } else {
            buckets.push((time, cash, untaxed_principal));
        }
    }
    buckets
}

fn taxed_cashflows(cashflows: &[(f64, f64, f64)], tax_rate: f64) -> Vec<(f64, f64)> {
    cashflows
        .iter()
        .map(|&(time, cash, principal)| (time, cash - tax_rate * (cash - principal).max(0.0)))
        .collect()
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

fn quadrant(low_price: bool, low_premium: bool) -> CbValuationQuadrant {
    match (low_price, low_premium) {
        (true, true) => CbValuationQuadrant::DoubleLowGoldenPit,
        (false, true) => CbValuationQuadrant::AggressiveEquity,
        (true, false) => CbValuationQuadrant::DefensiveBondFloor,
        (false, false) => CbValuationQuadrant::HighPriceHighPremiumRisk,
    }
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
        let (analytics, safety) = yield_and_safety(
            entry.contract,
            entry.market,
            entry.dirty_market_price,
            entry.credit_yield_annual,
            tax_regime,
        )?;
        let quadrant = quadrant(
            analytics.dirty_price <= price_median_threshold,
            analytics.conversion_premium_rate <= premium_rate_threshold,
        );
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
        let (analytics, safety) = yield_and_safety(
            entry.contract,
            entry.market,
            entry.dirty_market_price,
            entry.credit_yield_annual,
            config.tax_regime,
        )?;
        let quadrant = quadrant(
            analytics.clean_price <= config.max_clean_price,
            analytics.conversion_premium_rate <= config.max_conversion_premium_rate,
        );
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
            if remaining_target <= 0.0 || remaining_raw <= 0.0 {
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
    let weighted_mean = |field: fn(&ThreeLinePositionAllocation) -> f64| {
        if invested_weight > 0.0 {
            positions.iter().map(|p| p.weight * field(p)).sum::<f64>() / invested_weight
        } else {
            0.0
        }
    };
    let weighted_clean_price = weighted_mean(|p| p.clean_price);
    let weighted_conversion_premium_rate = weighted_mean(|p| p.conversion_premium_rate);
    let weighted_double_low = weighted_mean(|p| p.double_low);
    let weighted_post_tax_ytm = weighted_mean(|p| p.ytm_post_tax.unwrap_or(0.0));
    let weighted_debt_bottom_protection_pct = weighted_mean(|p| p.debt_bottom_protection_pct);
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
        let invalid = |message: &str| crate::errors::CcbError::InvalidMarketData(message.into());
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !positive(self.market.spot) || !positive(analytics_spot(self.market)) {
            return Err(invalid("market spot must be finite and positive"));
        }
        if !positive(self.contract.spec.spec.face_per_unit) {
            return Err(invalid("invalid face_per_unit"));
        }
        if self
            .market_dirty_price_per_100
            .is_some_and(|price| !positive(price))
        {
            return Err(invalid("market dirty price must be finite and positive"));
        }
        if let Some(report) = self.valuation_report {
            if !positive(report.bond_floor) {
                return Err(invalid(
                    "valuation report floor must be finite and positive",
                ));
            }
            if self.market_dirty_price_per_100.is_none() && !positive(report.model_price) {
                return Err(invalid(
                    "valuation report model price must be finite and positive",
                ));
            }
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
    /// Positive residual of the effective dirty price over the engine floor.
    /// A supplied market quote takes precedence over the model price.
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
    ctx.validate()?;
    let contract = ctx.contract;
    let face_per_unit = contract.spec.spec.face_per_unit;
    let face_scale_to_100 = 100.0 / face_per_unit;
    let accrued_interest_per_100 = accrued_interest_per_100(contract);
    let parity_per_100 = parity_per_100(
        contract.state.conversion_ratio,
        face_per_unit,
        analytics_spot(ctx.market),
    );
    let remaining_maturity_years = contract.event_grid.times.last().copied().unwrap_or(0.0);
    if !remaining_maturity_years.is_finite() || remaining_maturity_years < 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid remaining maturity".into(),
        ));
    }
    let effective_dirty_price_per_100 = ctx
        .market_dirty_price_per_100
        .or_else(|| {
            ctx.valuation_report
                .map(|report| report.model_price * face_scale_to_100)
        })
        .unwrap_or(parity_per_100.max(100.0));
    let effective_clean_price_per_100 = effective_dirty_price_per_100 - accrued_interest_per_100;
    let engine_bond_floor_per_100 = if let Some(report) = ctx.valuation_report {
        report.bond_floor * face_scale_to_100
    } else {
        let df = ctx
            .market
            .discount_view(crate::market::CurveExtrapolation::FlatForward)
            .discount_factor(remaining_maturity_years)
            .map_err(|e| crate::errors::CcbError::InvalidMarketData(e.to_string()))?;
        let floor = contract.state.outstanding_principal * df * face_scale_to_100;
        if !floor.is_finite() {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "non-finite fallback bond floor".into(),
            ));
        }
        floor.max(1.)
    };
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
