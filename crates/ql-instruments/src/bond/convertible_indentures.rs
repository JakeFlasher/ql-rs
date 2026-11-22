//! Convertible and contingent-convertible indenture clauses: barriers, calls, puts, resets, ratchets, mandatory collars, dividends, and conversion gates.

use super::{InstrumentError, brc_log_price_ratio, cont_annuity, de_spiegeleer_bsm_call};
use ql_math::{norm_cdf, norm_pdf};
use serde::{Deserialize, Serialize};

/// Risky coupon bond less a continuously monitored down-and-in European put.
/// The barrier is initially untouched and no rebate or early exercise applies.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerBarrierReverseConvertibleSpec {
    pub nominal: f64,
    pub annual_coupon_rate: f64,
    pub coupon_frequency_per_year: usize,
    pub maturity_years: f64,
    pub spot_price: f64,
    pub conversion_strike_k: f64,
    pub knock_in_barrier_h: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
}

/// Classic and barrier reverse-convertible values and annualized par coupons.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerBarrierReverseConvertibleReport {
    pub conversion_ratio: f64,
    pub straight_risky_bond_floor: f64,
    pub vanilla_embedded_put_value: f64,
    pub down_and_in_put_value: f64,
    pub down_and_out_put_protection_value: f64,
    pub classic_reverse_convertible_value: f64,
    pub barrier_reverse_convertible_value: f64,
    pub fair_par_coupon_rate_classic_rc: f64,
    pub fair_par_coupon_rate_brc: f64,
    pub coupon_enhancement_over_straight_bps: f64,
}

fn brc_log_normal_cdf(z: f64) -> f64 {
    if z >= -10.0 {
        return norm_cdf(z).ln();
    }
    // Laplace's continued fraction for the Mills ratio retains the log tail
    // even when the ordinary CDF underflows to zero.
    let mut tail = 0.0;
    for order in (1..=32).rev() {
        tail = order as f64 / (-z + tail);
    }
    -0.5 * z * z - 0.5 * std::f64::consts::TAU.ln() - (-z + tail).ln()
}

fn brc_reflected_cdf_difference(log_weight: f64, lower: f64, upper: f64) -> f64 {
    if lower == upper {
        return 0.0;
    }
    // Reflect right-centered intervals to retain the more accurate left tail.
    let (lower, upper) = if lower + upper > 0.0 {
        (-upper, -lower)
    } else {
        (lower, upper)
    };
    let width = upper - lower;
    let log_interval = if width * (1.0 + lower.abs().max(upper.abs())) < 1e-4 {
        // A narrow Gaussian integral avoids cancellation of nearly equal log
        // CDFs. The omitted midpoint term is fourth order in interval width.
        let midpoint = 0.5 * (lower + upper);
        width.ln() - 0.5 * midpoint * midpoint - 0.5 * std::f64::consts::TAU.ln()
            + ((midpoint * midpoint - 1.0) * width * width / 24.0).ln_1p()
    } else if lower < 0.0 && upper > 4.0 {
        // A wide interval crossing zero is one minus its two exterior tails.
        (-(brc_log_normal_cdf(-upper).exp() + brc_log_normal_cdf(lower).exp())).ln_1p()
    } else {
        let log_upper = brc_log_normal_cdf(upper);
        let log_lower = brc_log_normal_cdf(lower);
        log_upper + (-(log_lower - log_upper).exp_m1()).ln()
    };
    // The requested difference is Phi(lower) - Phi(upper), hence negative.
    -(log_weight + log_interval).exp()
}

/// Decompose a De Spiegeleer--Schoutens barrier reverse convertible using the
/// Rubinstein--Reiner down-and-in put and solve both reverse-convertible par
/// coupons. Credit spread discounts the bond only, not the equity option.
pub fn evaluate_barrier_reverse_convertible_decomposition(
    spec: &DeSpiegeleerBarrierReverseConvertibleSpec,
) -> Result<DeSpiegeleerBarrierReverseConvertibleReport, InstrumentError> {
    let finite_fields = [
        spec.nominal,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.spot_price,
        spec.conversion_strike_k,
        spec.knock_in_barrier_h,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.nominal > 0.0
        && (0.0..=0.50).contains(&spec.annual_coupon_rate)
        && matches!(spec.coupon_frequency_per_year, 1 | 2 | 4 | 12)
        && (0.10..=15.0).contains(&spec.maturity_years)
        && spec.spot_price > 0.0
        && spec.conversion_strike_k > 0.0
        && spec.knock_in_barrier_h > 0.0
        && spec.knock_in_barrier_h <= spec.conversion_strike_k
        && spec.knock_in_barrier_h < spec.spot_price
        && (-0.05..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.30).contains(&spec.credit_spread)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.02..=2.0).contains(&spec.equity_volatility);
    if !valid {
        return Err(InstrumentError::InvalidInput(
            "invalid barrier reverse-convertible input".into(),
        ));
    }
    let conversion_ratio = spec.nominal / spec.conversion_strike_k;
    let frequency = spec.coupon_frequency_per_year as f64;
    let m = (spec.maturity_years * frequency).round().max(1.0) as usize;
    let dt = spec.maturity_years / m as f64;
    let r_risky = spec.risk_free_rate + spec.credit_spread;
    let mut a_risky = 0.0;
    for j in 1..=m {
        a_risky += (1.0 / frequency) * (-r_risky * j as f64 * dt).exp();
    }
    let p_prin = spec.nominal * (-r_risky * spec.maturity_years).exp();
    let straight_risky_bond_floor = p_prin + spec.nominal * spec.annual_coupon_rate * a_risky;

    let sigma_squared = spec.equity_volatility * spec.equity_volatility;
    let sigma_sqrt_t = spec.equity_volatility * spec.maturity_years.sqrt();
    let lambda = (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma_squared) / sigma_squared;
    let log_spot_strike = brc_log_price_ratio(spec.spot_price, spec.conversion_strike_k);
    let log_barrier_spot = brc_log_price_ratio(spec.knock_in_barrier_h, spec.spot_price);
    let log_barrier_strike = brc_log_price_ratio(spec.knock_in_barrier_h, spec.conversion_strike_k);
    let d1 = log_spot_strike / sigma_sqrt_t + lambda * sigma_sqrt_t;
    let d2 = d1 - sigma_sqrt_t;
    let discounted_spot = spec.spot_price * (-spec.dividend_yield * spec.maturity_years).exp();
    let discounted_strike =
        spec.conversion_strike_k * (-spec.risk_free_rate * spec.maturity_years).exp();
    let p_bs = discounted_strike * norm_cdf(-d2) - discounted_spot * norm_cdf(-d1);
    if !p_bs.is_finite() {
        return Err(InstrumentError::InvalidInput(
            "barrier reverse-convertible vanilla put is non-finite".into(),
        ));
    }
    let p_bs = p_bs.max(0.0);
    let vanilla_embedded_put_value = conversion_ratio * p_bs;
    let x1 = -log_barrier_spot / sigma_sqrt_t + lambda * sigma_sqrt_t;
    let y = (log_barrier_spot + log_barrier_strike) / sigma_sqrt_t + lambda * sigma_sqrt_t;
    let y1 = log_barrier_spot / sigma_sqrt_t + lambda * sigma_sqrt_t;
    let reflected_spot = brc_reflected_cdf_difference(2.0 * lambda * log_barrier_spot, y, y1);
    let reflected_strike = brc_reflected_cdf_difference(
        (2.0 * lambda - 2.0) * log_barrier_spot,
        y - sigma_sqrt_t,
        y1 - sigma_sqrt_t,
    );
    let p_di_raw = -discounted_spot * norm_cdf(-x1)
        + discounted_strike * norm_cdf(-x1 + sigma_sqrt_t)
        + discounted_spot * reflected_spot
        - discounted_strike * reflected_strike;
    if !reflected_spot.is_finite() || !reflected_strike.is_finite() || !p_di_raw.is_finite() {
        return Err(InstrumentError::InvalidInput(
            "barrier reverse-convertible reflected put is non-finite".into(),
        ));
    }
    let p_di = p_di_raw.clamp(0.0, p_bs);
    let down_and_in_put_value = conversion_ratio * p_di;
    let down_and_out_put_protection_value =
        (vanilla_embedded_put_value - down_and_in_put_value).max(0.0);
    let classic_reverse_convertible_value =
        (straight_risky_bond_floor - vanilla_embedded_put_value).max(0.0);
    let barrier_reverse_convertible_value =
        (straight_risky_bond_floor - down_and_in_put_value).max(0.0);
    let fair_par_coupon_rate_classic_rc =
        ((spec.nominal - p_prin + vanilla_embedded_put_value) / (spec.nominal * a_risky)).max(0.0);
    let fair_par_coupon_rate_brc =
        ((spec.nominal - p_prin + down_and_in_put_value) / (spec.nominal * a_risky)).max(0.0);
    let coupon_enhancement_over_straight_bps =
        10_000.0 * (down_and_in_put_value / (spec.nominal * a_risky));
    let report = DeSpiegeleerBarrierReverseConvertibleReport {
        conversion_ratio,
        straight_risky_bond_floor,
        vanilla_embedded_put_value,
        down_and_in_put_value,
        down_and_out_put_protection_value,
        classic_reverse_convertible_value,
        barrier_reverse_convertible_value,
        fair_par_coupon_rate_classic_rc,
        fair_par_coupon_rate_brc,
        coupon_enhancement_over_straight_bps,
    };
    if [
        report.conversion_ratio,
        report.straight_risky_bond_floor,
        report.vanilla_embedded_put_value,
        report.down_and_in_put_value,
        report.down_and_out_put_protection_value,
        report.classic_reverse_convertible_value,
        report.barrier_reverse_convertible_value,
        report.fair_par_coupon_rate_classic_rc,
        report.fair_par_coupon_rate_brc,
        report.coupon_enhancement_over_straight_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.conversion_ratio <= 0.0
        || a_risky <= 0.0
        || report.straight_risky_bond_floor <= 0.0
    {
        return Err(InstrumentError::InvalidInput(
            "barrier reverse-convertible result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Foundational contingent-convertible bond specification following the
/// barrier/equity decomposition of De Spiegeleer and Schoutens.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerSchoutensCocoSpec {
    pub face_value: f64,
    pub annual_coupon_rate: f64,
    pub coupon_frequency_per_year: usize,
    pub maturity_years: f64,
    pub spot_price: f64,
    pub trigger_barrier_price: f64,
    pub conversion_price: f64,
    pub writedown_or_conversion_recovery_fraction: f64,
    pub risk_free_rate: f64,
    pub credit_spread_straight_debt: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
}

/// Barrier decomposition report for a contingent-convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerSchoutensCocoReport {
    pub straight_corporate_bond_floor: f64,
    pub knock_in_coupon_cancellation_loss: f64,
    pub down_and_in_principal_conversion_loss: f64,
    pub coco_fair_value: f64,
    pub risk_neutral_trigger_probability: f64,
    pub effective_conversion_ratio: f64,
    pub implied_coco_continuous_yield: f64,
    pub implied_coco_spread_over_straight_bps: f64,
    pub finite_difference_equity_delta: f64,
}

fn validate_de_spiegeleer_schoutens_coco_spec(
    spec: &DeSpiegeleerSchoutensCocoSpec,
) -> Result<(), InstrumentError> {
    let finite = [
        spec.face_value,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.spot_price,
        spec.trigger_barrier_price,
        spec.conversion_price,
        spec.writedown_or_conversion_recovery_fraction,
        spec.risk_free_rate,
        spec.credit_spread_straight_debt,
        spec.dividend_yield,
        spec.equity_volatility,
    ];
    let valid = finite.iter().all(|value| value.is_finite())
        && spec.face_value > 0.0
        && (0.0..=0.50).contains(&spec.annual_coupon_rate)
        && matches!(spec.coupon_frequency_per_year, 1 | 2 | 4)
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 30.0
        && spec.spot_price > 0.0
        && spec.trigger_barrier_price > 0.0
        && spec.trigger_barrier_price < spec.spot_price
        && spec.conversion_price > 0.0
        && (0.0..=1.0).contains(&spec.writedown_or_conversion_recovery_fraction)
        && (-0.05..=0.50).contains(&spec.risk_free_rate)
        && (0.0..=0.50).contains(&spec.credit_spread_straight_debt)
        && (0.0..=0.50).contains(&spec.dividend_yield)
        && spec.equity_volatility > 0.0
        && spec.equity_volatility <= 3.0;
    if !valid {
        return Err(InstrumentError::InvalidInput(
            "invalid De Spiegeleer-Schoutens CoCo specification".into(),
        ));
    }
    Ok(())
}

fn coco_reflected_cdf_product(scale: f64, barrier_ratio: f64, power: f64, z: f64) -> f64 {
    let probability = ql_math::norm_cdf(z);
    if probability == 0.0 {
        if z < 0.0 && scale > 0.0 && barrier_ratio > 0.0 && power * barrier_ratio.ln() > 0.0 {
            let inv_z2 = 1.0 / (z * z);
            let log_prob = -0.5 * z * z
                - 0.5 * (2.0 * std::f64::consts::PI).ln()
                - (-z).ln()
                - (1.0 + inv_z2).ln();
            let res = (scale.ln() + power * barrier_ratio.ln() + log_prob).exp();
            return if res.is_finite() { res } else { 0.0 };
        }
        return 0.0;
    }
    // Preserve the ordinary product's evaluation order, including its scale.
    // Only use log space when the direct reflection product is non-finite.
    let product = scale * barrier_ratio.powf(power) * probability;
    if product.is_finite() {
        product
    } else {
        (scale.ln() + power * barrier_ratio.ln() + probability.ln()).exp()
    }
}

fn coco_first_passage_probability(
    spot: f64,
    barrier: f64,
    mu: f64,
    volatility: f64,
    horizon: f64,
) -> f64 {
    let sigma_sqrt_t = volatility * horizon.sqrt();
    let log_barrier_ratio = brc_log_price_ratio(barrier, spot);
    let first_argument = (log_barrier_ratio - mu * horizon) / sigma_sqrt_t;
    let second_argument = (log_barrier_ratio + mu * horizon) / sigma_sqrt_t;
    let first = ql_math::norm_cdf(first_argument);
    let reflected = coco_reflected_cdf_product(
        1.0,
        barrier / spot,
        2.0 * mu / (volatility * volatility),
        second_argument,
    );
    let raw = first + reflected;
    if raw.is_finite() {
        raw.clamp(0.0, 1.0)
    } else if first.is_finite() {
        first.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[derive(Debug, Clone, Copy)]
struct CocoValuationComponents {
    straight_corporate_bond_floor: f64,
    knock_in_coupon_cancellation_loss: f64,
    down_and_in_principal_conversion_loss: f64,
    coco_fair_value: f64,
    risk_neutral_trigger_probability: f64,
}

fn coco_value_at_spot(
    spec: &DeSpiegeleerSchoutensCocoSpec,
    spot: f64,
) -> Result<CocoValuationComponents, InstrumentError> {
    let m = spec.coupon_frequency_per_year as f64;
    let n = (spec.maturity_years * m).round().max(1.0) as usize;
    let delta_t = spec.maturity_years / n as f64;
    let corporate_rate = spec.risk_free_rate + spec.credit_spread_straight_debt;
    let mu = spec.risk_free_rate
        - spec.dividend_yield
        - 0.5 * spec.equity_volatility * spec.equity_volatility;
    let lambda = (spec.risk_free_rate - spec.dividend_yield
        + 0.5 * spec.equity_volatility * spec.equity_volatility)
        / (spec.equity_volatility * spec.equity_volatility);
    let coupon = spec.face_value * spec.annual_coupon_rate * delta_t;
    let principal_discount = (-corporate_rate * spec.maturity_years).exp();
    let mut straight_floor = spec.face_value * principal_discount;
    let mut coupon_loss = 0.0;
    for i in 1..=n {
        let payment_time = i as f64 * delta_t;
        let discount = (-corporate_rate * payment_time).exp();
        straight_floor += coupon * discount;
        let hit_probability = coco_first_passage_probability(
            spot,
            spec.trigger_barrier_price,
            mu,
            spec.equity_volatility,
            payment_time,
        );
        coupon_loss += coupon * discount * hit_probability;
    }
    let trigger_probability = coco_first_passage_probability(
        spot,
        spec.trigger_barrier_price,
        mu,
        spec.equity_volatility,
        spec.maturity_years,
    );
    let effective_conversion_ratio =
        spec.writedown_or_conversion_recovery_fraction * spec.face_value / spec.conversion_price;
    let sigma_sqrt_t = spec.equity_volatility * spec.maturity_years.sqrt();
    let x1 = brc_log_price_ratio(spot, spec.trigger_barrier_price) / sigma_sqrt_t
        + lambda * sigma_sqrt_t;
    let y1 = brc_log_price_ratio(spec.trigger_barrier_price, spot) / sigma_sqrt_t
        + lambda * sigma_sqrt_t;
    let reflected_stock_hit = coco_reflected_cdf_product(
        spec.trigger_barrier_price * (-spec.dividend_yield * spec.maturity_years).exp(),
        spec.trigger_barrier_price / spot,
        2.0 * lambda - 1.0,
        y1,
    );
    let discounted_stock_hit = effective_conversion_ratio
        * (spot * (-spec.dividend_yield * spec.maturity_years).exp() * ql_math::norm_cdf(-x1)
            + reflected_stock_hit);
    let lost_principal = spec.face_value * principal_discount * trigger_probability
        - (-spec.credit_spread_straight_debt * spec.maturity_years).exp() * discounted_stock_hit;
    let fair_value = (straight_floor - coupon_loss - lost_principal).max(0.0);
    let values = [
        straight_floor,
        coupon_loss,
        lost_principal,
        fair_value,
        trigger_probability,
        effective_conversion_ratio,
        discounted_stock_hit,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "CoCo barrier decomposition result is non-finite".into(),
        ));
    }
    Ok(CocoValuationComponents {
        straight_corporate_bond_floor: straight_floor,
        knock_in_coupon_cancellation_loss: coupon_loss,
        down_and_in_principal_conversion_loss: lost_principal,
        coco_fair_value: fair_value,
        risk_neutral_trigger_probability: trigger_probability,
    })
}

/// Evaluate the exact first-passage barrier decomposition of a contingent
/// convertible bond into a straight corporate floor and equity-derivative
/// trigger losses.
pub fn evaluate_de_spiegeleer_schoutens_coco_decomposition(
    spec: &DeSpiegeleerSchoutensCocoSpec,
) -> Result<DeSpiegeleerSchoutensCocoReport, InstrumentError> {
    validate_de_spiegeleer_schoutens_coco_spec(spec)?;
    let components = coco_value_at_spot(spec, spec.spot_price)?;
    if ![
        components.straight_corporate_bond_floor,
        components.coco_fair_value,
        spec.spot_price * 0.01,
    ]
    .iter()
    .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::Valuation(
            "De Spiegeleer-Schoutens CoCo decomposition result is non-finite".to_string(),
        ));
    }
    let total_cashflow_proxy =
        spec.face_value + spec.face_value * spec.annual_coupon_rate * spec.maturity_years;
    let implied_straight_yield = (total_cashflow_proxy / components.straight_corporate_bond_floor)
        .ln()
        / spec.maturity_years;
    let implied_coco_yield =
        (total_cashflow_proxy / components.coco_fair_value.max(1e-8)).ln() / spec.maturity_years;
    let bump = 0.01 * spec.spot_price;
    let lower_spot = (spec.spot_price - bump).max(spec.trigger_barrier_price * 1.0001);
    let upper_spot = spec.spot_price + bump;
    let lower_value = coco_value_at_spot(spec, lower_spot)?.coco_fair_value;
    let upper_value = coco_value_at_spot(spec, upper_spot)?.coco_fair_value;
    let finite_difference_equity_delta =
        (upper_value - lower_value) / (upper_spot - lower_spot).max(1e-12);
    let report = DeSpiegeleerSchoutensCocoReport {
        straight_corporate_bond_floor: components.straight_corporate_bond_floor,
        knock_in_coupon_cancellation_loss: components.knock_in_coupon_cancellation_loss,
        down_and_in_principal_conversion_loss: components.down_and_in_principal_conversion_loss,
        coco_fair_value: components.coco_fair_value,
        risk_neutral_trigger_probability: components.risk_neutral_trigger_probability,
        effective_conversion_ratio: spec.writedown_or_conversion_recovery_fraction
            * spec.face_value
            / spec.conversion_price,
        implied_coco_continuous_yield: implied_coco_yield,
        implied_coco_spread_over_straight_bps: (implied_coco_yield - implied_straight_yield)
            * 10_000.0,
        finite_difference_equity_delta,
    };
    let values = [
        report.straight_corporate_bond_floor,
        report.knock_in_coupon_cancellation_loss,
        report.down_and_in_principal_conversion_loss,
        report.coco_fair_value,
        report.risk_neutral_trigger_probability,
        report.effective_conversion_ratio,
        report.implied_coco_continuous_yield,
        report.implied_coco_spread_over_straight_bps,
        report.finite_difference_equity_delta,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "CoCo report contains a non-finite value".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerIndentureProtectionConvertibleSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub base_conversion_ratio: f64,
    pub coupon_rate: f64,
    pub call_price: f64,
    pub dividend_protection_threshold_yield: f64,
    pub forecast_dividend_yield: f64,
    pub call_notice_period_days: usize,
    pub takeover_hazard_rate: f64,
    pub takeover_offer_premium: f64,
    pub make_whole_max_bonus_shares_ratio: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerIndentureProtectionConvertibleReport {
    pub base_conversion_price: f64,
    pub dividend_ratchet_conversion_ratio: f64,
    pub dividend_ratchet_conversion_price: f64,
    pub unprotected_dividend_drag_convertible_value: f64,
    pub dividend_protected_convertible_value: f64,
    pub dividend_protection_clause_value: f64,
    pub call_notice_period_put_cushion_per_100: f64,
    pub expected_takeover_make_whole_bonus_value_per_100: f64,
    pub total_indenture_protected_convertible_value: f64,
}

pub fn evaluate_de_spiegeleer_indenture_protection_convertible(
    spec: &DeSpiegeleerIndentureProtectionConvertibleSpec,
) -> Result<DeSpiegeleerIndentureProtectionConvertibleReport, InstrumentError> {
    let finite_fields = [
        spec.spot_price,
        spec.par_value,
        spec.base_conversion_ratio,
        spec.coupon_rate,
        spec.call_price,
        spec.dividend_protection_threshold_yield,
        spec.forecast_dividend_yield,
        spec.takeover_hazard_rate,
        spec.takeover_offer_premium,
        spec.make_whole_max_bonus_shares_ratio,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.equity_volatility,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (5.0..=10_000.0).contains(&spec.spot_price)
        && (10.0..=100_000.0).contains(&spec.par_value)
        && (0.01..=1_000.0).contains(&spec.base_conversion_ratio)
        && (0.0..=0.25).contains(&spec.coupon_rate)
        && spec.call_price >= spec.par_value
        && spec.call_price <= 2.0 * spec.par_value
        && (0.0..=0.15).contains(&spec.dividend_protection_threshold_yield)
        && spec.forecast_dividend_yield >= spec.dividend_protection_threshold_yield
        && spec.forecast_dividend_yield <= 0.25
        && (5..=90).contains(&spec.call_notice_period_days)
        && (0.0..=0.50).contains(&spec.takeover_hazard_rate)
        && (0.05..=1.50).contains(&spec.takeover_offer_premium)
        && (0.0..=1.0).contains(&spec.make_whole_max_bonus_shares_ratio)
        && (0.25..=30.0).contains(&spec.maturity_years)
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && (0.0005..=0.30).contains(&spec.credit_spread)
        && (0.05..=1.50).contains(&spec.equity_volatility);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid De Spiegeleer indenture protection convertible specification".to_string(),
        ));
    }

    let base_conversion_price = spec.par_value / spec.base_conversion_ratio;
    let dividend_yield_increment =
        (spec.forecast_dividend_yield - spec.dividend_protection_threshold_yield).max(0.0);
    let dividend_ratchet_conversion_ratio =
        spec.base_conversion_ratio * (dividend_yield_increment * spec.maturity_years).exp();
    let dividend_ratchet_conversion_price = spec.par_value / dividend_ratchet_conversion_ratio;
    let risky_yield = spec.risk_free_rate + spec.credit_spread;
    let yield_time = risky_yield * spec.maturity_years;
    let discount_to_maturity = (-risky_yield * spec.maturity_years).exp();
    let risky_annuity = if yield_time.abs() < 1e-3 {
        spec.maturity_years
            * (1.0 - 0.5 * yield_time + yield_time * yield_time / 6.0 - yield_time.powi(3) / 24.0
                + yield_time.powi(4) / 120.0)
    } else {
        -(-yield_time).exp_m1() / risky_yield
    };
    let bond_floor =
        spec.par_value * spec.coupon_rate * risky_annuity + spec.par_value * discount_to_maturity;
    // The call discounts its strike once, back to the present-value bond floor.
    let effective_call_strike =
        bond_floor * (spec.risk_free_rate * spec.maturity_years).exp() / spec.base_conversion_ratio;
    let notice_strike = spec.call_price / spec.base_conversion_ratio;
    if ![
        base_conversion_price,
        dividend_ratchet_conversion_price,
        effective_call_strike,
        notice_strike,
    ]
    .iter()
    .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::Valuation(
            "De Spiegeleer indenture protection convertible result is non-finite".to_string(),
        ));
    }
    let unprotected_call = de_spiegeleer_bsm_call(
        spec.spot_price,
        effective_call_strike,
        spec.forecast_dividend_yield,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.equity_volatility,
    );
    let protected_call = de_spiegeleer_bsm_call(
        spec.spot_price,
        effective_call_strike,
        spec.dividend_protection_threshold_yield,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.equity_volatility,
    );
    let unprotected_dividend_drag_convertible_value =
        bond_floor + spec.base_conversion_ratio * unprotected_call;
    let dividend_protected_convertible_value =
        bond_floor + spec.base_conversion_ratio * protected_call;
    let dividend_protection_clause_value =
        dividend_protected_convertible_value - unprotected_dividend_drag_convertible_value;

    let notice_maturity = spec.call_notice_period_days as f64 / 365.0;
    let notice_sigma_sqrt_t = spec.equity_volatility * notice_maturity.sqrt();
    let notice_d1 = (brc_log_price_ratio(spec.spot_price, notice_strike)
        + (spec.risk_free_rate - spec.dividend_protection_threshold_yield
            + 0.5 * spec.equity_volatility * spec.equity_volatility)
            * notice_maturity)
        / notice_sigma_sqrt_t;
    let notice_d2 = notice_d1 - notice_sigma_sqrt_t;
    let notice_put =
        (notice_strike * (-spec.risk_free_rate * notice_maturity).exp() * norm_cdf(-notice_d2)
            - spec.spot_price
                * (-spec.dividend_protection_threshold_yield * notice_maturity).exp()
                * norm_cdf(-notice_d1))
        .max(0.0);
    let call_notice_period_put_cushion_per_100 =
        100.0 / spec.par_value * spec.base_conversion_ratio * notice_put;

    let total_hazard_discount = spec.risk_free_rate + spec.takeover_hazard_rate;
    let discounted_takeover_factor = if (total_hazard_discount * spec.maturity_years).abs() < 1e-4 {
        let x = total_hazard_discount * spec.maturity_years;
        spec.takeover_hazard_rate
            * spec.maturity_years
            * (1.0 - 0.5 * x + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
    } else {
        spec.takeover_hazard_rate * (-(-total_hazard_discount * spec.maturity_years).exp_m1())
            / total_hazard_discount
    };
    let takeover_offer_price = spec.spot_price * (1.0 + spec.takeover_offer_premium);
    let expected_takeover_make_whole_bonus_value_per_100 = 100.0 / spec.par_value
        * discounted_takeover_factor
        * (0.5
            * spec.make_whole_max_bonus_shares_ratio
            * spec.base_conversion_ratio
            * takeover_offer_price);
    let total_indenture_protected_convertible_value = dividend_protected_convertible_value
        + spec.par_value / 100.0
            * (call_notice_period_put_cushion_per_100
                + expected_takeover_make_whole_bonus_value_per_100);
    let report = DeSpiegeleerIndentureProtectionConvertibleReport {
        base_conversion_price,
        dividend_ratchet_conversion_ratio,
        dividend_ratchet_conversion_price,
        unprotected_dividend_drag_convertible_value,
        dividend_protected_convertible_value,
        dividend_protection_clause_value,
        call_notice_period_put_cushion_per_100,
        expected_takeover_make_whole_bonus_value_per_100,
        total_indenture_protected_convertible_value,
    };
    let numeric_fields = [
        report.base_conversion_price,
        report.dividend_ratchet_conversion_ratio,
        report.dividend_ratchet_conversion_price,
        report.unprotected_dividend_drag_convertible_value,
        report.dividend_protected_convertible_value,
        report.dividend_protection_clause_value,
        report.call_notice_period_put_cushion_per_100,
        report.expected_takeover_make_whole_bonus_value_per_100,
        report.total_indenture_protected_convertible_value,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || !bond_floor.is_finite()
        || bond_floor < f64::MIN_POSITIVE
        || report.total_indenture_protected_convertible_value < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "De Spiegeleer indenture protection convertible result is non-finite".to_string(),
        ));
    }
    Ok(report)
}

/// Inputs for a De Spiegeleer--Schoutens--Van Hulle soft-call excursion proxy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerSoftCallExcursionConvertibleSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub coupon_rate: f64,
    pub call_price: f64,
    pub soft_call_trigger_multiple: f64,
    pub required_excursion_days_m: usize,
    pub trading_days_per_year: usize,
    pub hard_call_protection_years: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
}

/// Shifted-barrier call probabilities and the associated holder protection value.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerSoftCallExcursionConvertibleReport {
    pub conversion_price: f64,
    pub soft_call_trigger_spot: f64,
    pub parisian_excursion_window_years: f64,
    pub broadie_glasserman_kou_effective_trigger_spot: f64,
    pub instant_touch_call_probability: f64,
    pub parisian_excursion_call_probability: f64,
    pub straight_bond_floor: f64,
    pub uncapped_convertible_value: f64,
    pub hard_call_instant_touch_convertible_value: f64,
    pub parisian_soft_call_convertible_value: f64,
    pub soft_call_excursion_holder_protection_value: f64,
}

/// Evaluate the specified BGK-shifted-barrier Parisian approximation, not an
/// exact rolling-window path-state engine. The contractual call price is
/// validated but does not enter this trigger-strike truncation formula.
pub fn evaluate_de_spiegeleer_soft_call_excursion_convertible(
    spec: &DeSpiegeleerSoftCallExcursionConvertibleSpec,
) -> Result<DeSpiegeleerSoftCallExcursionConvertibleReport, InstrumentError> {
    let finite_fields = [
        spec.spot_price,
        spec.par_value,
        spec.conversion_ratio,
        spec.coupon_rate,
        spec.call_price,
        spec.soft_call_trigger_multiple,
        spec.hard_call_protection_years,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.credit_spread,
        spec.equity_volatility,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (5.0..=10_000.0).contains(&spec.spot_price)
        && (10.0..=100_000.0).contains(&spec.par_value)
        && (0.01..=1_000.0).contains(&spec.conversion_ratio)
        && (0.0..=0.25).contains(&spec.coupon_rate)
        && spec.call_price >= spec.par_value
        && spec.call_price <= 2.0 * spec.par_value
        && (1.10..=2.50).contains(&spec.soft_call_trigger_multiple)
        && (1..=120).contains(&spec.required_excursion_days_m)
        && (200..=365).contains(&spec.trading_days_per_year)
        && spec.hard_call_protection_years >= 0.0
        && spec.hard_call_protection_years < spec.maturity_years - 0.10
        && (0.50..=30.0).contains(&spec.maturity_years)
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.20).contains(&spec.dividend_yield)
        && (0.0005..=0.30).contains(&spec.credit_spread)
        && (0.05..=1.50).contains(&spec.equity_volatility)
        && spec.spot_price
            < (spec.par_value / spec.conversion_ratio) * spec.soft_call_trigger_multiple;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid De Spiegeleer soft call excursion convertible specification".to_string(),
        ));
    }

    let conversion_price = spec.par_value / spec.conversion_ratio;
    let soft_call_trigger_spot = conversion_price * spec.soft_call_trigger_multiple;
    let parisian_excursion_window_years =
        spec.required_excursion_days_m as f64 / spec.trading_days_per_year as f64;
    let active_years = spec.maturity_years - spec.hard_call_protection_years;
    let beta_bgk = 0.5825971579390107;
    let broadie_glasserman_kou_effective_trigger_spot = soft_call_trigger_spot
        * (beta_bgk * spec.equity_volatility * (1.0 / spec.trading_days_per_year as f64).sqrt()
            + spec.equity_volatility
                * (std::f64::consts::PI * parisian_excursion_window_years / 8.0).sqrt())
        .exp();
    let sigma_squared = spec.equity_volatility * spec.equity_volatility;
    let mu = spec.risk_free_rate - spec.dividend_yield - 0.5 * sigma_squared;
    let sigma_sqrt_active = spec.equity_volatility * active_years.sqrt();
    let up_hitting_probability = |barrier: f64| {
        let h = brc_log_price_ratio(barrier, spec.spot_price);
        let exponent = 2.0 * mu * h / sigma_squared;
        if exponent <= 50.0 {
            // Preserve the original arithmetic on the ordinary-input path.
            (norm_cdf((-h + mu * active_years) / sigma_sqrt_active)
                + (2.0 * mu * h / sigma_squared).min(50.0).exp()
                    * norm_cdf((-h - mu * active_years) / sigma_sqrt_active))
            .clamp(0.0, 1.0)
        } else {
            let z2 = (-h - mu * active_years) / sigma_sqrt_active;
            (norm_cdf((-h + mu * active_years) / sigma_sqrt_active)
                + (exponent + norm_cdf(z2).max(1e-300).ln()).exp())
            .clamp(0.0, 1.0)
        }
    };
    let instant_touch_call_probability = up_hitting_probability(soft_call_trigger_spot);
    let parisian_excursion_call_probability =
        up_hitting_probability(broadie_glasserman_kou_effective_trigger_spot)
            * (-parisian_excursion_window_years / (2.0 * active_years)).exp();
    let risky_yield = (spec.risk_free_rate + spec.credit_spread).max(1e-6);
    let discount_to_maturity = (-risky_yield * spec.maturity_years).exp();
    let straight_bond_floor =
        spec.par_value * spec.coupon_rate * -(-risky_yield * spec.maturity_years).exp_m1()
            / risky_yield
            + spec.par_value * discount_to_maturity;
    let call = |strike| {
        de_spiegeleer_bsm_call(
            spec.spot_price,
            strike,
            spec.dividend_yield,
            spec.maturity_years,
            spec.risk_free_rate,
            spec.equity_volatility,
        )
    };
    let uncapped_convertible_value = straight_bond_floor
        + spec.conversion_ratio * call(straight_bond_floor / spec.conversion_ratio);
    let instant_call_cost =
        instant_touch_call_probability * spec.conversion_ratio * call(soft_call_trigger_spot);
    let parisian_call_cost = parisian_excursion_call_probability
        * spec.conversion_ratio
        * call(broadie_glasserman_kou_effective_trigger_spot);
    let hard_call_instant_touch_convertible_value = uncapped_convertible_value - instant_call_cost;
    let parisian_soft_call_convertible_value = uncapped_convertible_value - parisian_call_cost;
    let soft_call_excursion_holder_protection_value =
        parisian_soft_call_convertible_value - hard_call_instant_touch_convertible_value;
    let report = DeSpiegeleerSoftCallExcursionConvertibleReport {
        conversion_price,
        soft_call_trigger_spot,
        parisian_excursion_window_years,
        broadie_glasserman_kou_effective_trigger_spot,
        instant_touch_call_probability,
        parisian_excursion_call_probability,
        straight_bond_floor,
        uncapped_convertible_value,
        hard_call_instant_touch_convertible_value,
        parisian_soft_call_convertible_value,
        soft_call_excursion_holder_protection_value,
    };
    if [
        report.conversion_price,
        report.soft_call_trigger_spot,
        report.parisian_excursion_window_years,
        report.broadie_glasserman_kou_effective_trigger_spot,
        report.instant_touch_call_probability,
        report.parisian_excursion_call_probability,
        report.straight_bond_floor,
        report.uncapped_convertible_value,
        report.hard_call_instant_touch_convertible_value,
        report.parisian_soft_call_convertible_value,
        report.soft_call_excursion_holder_protection_value,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.conversion_price < f64::MIN_POSITIVE
        || report.soft_call_trigger_spot < f64::MIN_POSITIVE
        || report.broadie_glasserman_kou_effective_trigger_spot < f64::MIN_POSITIVE
        || report.straight_bond_floor < f64::MIN_POSITIVE
        || report.uncapped_convertible_value < f64::MIN_POSITIVE
        || report.hard_call_instant_touch_convertible_value < f64::MIN_POSITIVE
        || report.parisian_soft_call_convertible_value < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "De Spiegeleer soft call excursion convertible result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Floating-FX composite and fixed-FX quanto convertible inputs. FX is quoted
/// as bond-currency units per unit of equity currency.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerCrossCurrencyConvertibleSpec {
    pub bond_nominal_in_bond_ccy: f64,
    pub coupon_rate: f64,
    pub maturity_years: f64,
    pub conversion_ratio_shares: f64,
    pub spot_equity_in_equity_ccy: f64,
    pub spot_fx_bond_per_equity_ccy: f64,
    pub fixed_indenture_fx_rate: f64,
    pub bond_ccy_risk_free_rate: f64,
    pub equity_ccy_risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub fx_volatility: f64,
    pub equity_fx_correlation_rho: f64,
}

/// Bond-currency values and the distinct volatility/drift correlation channels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerCrossCurrencyConvertibleReport {
    pub straight_bond_floor_bond_ccy: f64,
    pub composite_parity_bond_ccy: f64,
    pub quanto_parity_bond_ccy: f64,
    pub composite_effective_volatility: f64,
    pub quanto_covariance_drift_adjustment: f64,
    pub composite_forward_parity_bond_ccy: f64,
    pub quanto_forward_parity_bond_ccy: f64,
    pub composite_embedded_call_bond_ccy: f64,
    pub quanto_embedded_call_bond_ccy: f64,
    pub composite_convertible_fair_value: f64,
    pub quanto_convertible_fair_value: f64,
    pub correlation_valuation_spread_bond_ccy: f64,
}

/// Compare composite and quanto conversion with a continuous-coupon risky
/// floor and Black-76 calls struck at its risk-free forward value. This is a
/// floor-plus-option approximation, not a full early-exercise convertible solver.
pub fn evaluate_cross_currency_convertible_quanto_and_composite(
    spec: &DeSpiegeleerCrossCurrencyConvertibleSpec,
) -> Result<DeSpiegeleerCrossCurrencyConvertibleReport, InstrumentError> {
    let finite_fields = [
        spec.bond_nominal_in_bond_ccy,
        spec.coupon_rate,
        spec.maturity_years,
        spec.conversion_ratio_shares,
        spec.spot_equity_in_equity_ccy,
        spec.spot_fx_bond_per_equity_ccy,
        spec.fixed_indenture_fx_rate,
        spec.bond_ccy_risk_free_rate,
        spec.equity_ccy_risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.fx_volatility,
        spec.equity_fx_correlation_rho,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.bond_nominal_in_bond_ccy > 0.0
        && (0.0..=0.30).contains(&spec.coupon_rate)
        && (0.05..=30.0).contains(&spec.maturity_years)
        && spec.conversion_ratio_shares > 0.0
        && spec.spot_equity_in_equity_ccy > 0.0
        && spec.spot_fx_bond_per_equity_ccy > 0.0
        && spec.fixed_indenture_fx_rate > 0.0
        && (-0.05..=0.30).contains(&spec.bond_ccy_risk_free_rate)
        && (-0.05..=0.30).contains(&spec.equity_ccy_risk_free_rate)
        && (0.0..=0.30).contains(&spec.credit_spread)
        && (0.0..=0.30).contains(&spec.dividend_yield)
        && (0.01..=2.0).contains(&spec.equity_volatility)
        && (0.01..=1.5).contains(&spec.fx_volatility)
        && (-0.99..=0.99).contains(&spec.equity_fx_correlation_rho);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid De Spiegeleer cross-currency convertible spec".to_string(),
        ));
    }

    let y_risky = spec.bond_ccy_risk_free_rate + spec.credit_spread;
    let t = spec.maturity_years;
    let annuity = cont_annuity(y_risky, t);
    let straight_bond_floor_bond_ccy = spec.bond_nominal_in_bond_ccy * (-y_risky * t).exp()
        + spec.coupon_rate * spec.bond_nominal_in_bond_ccy * annuity;
    let composite_parity_bond_ccy = spec.conversion_ratio_shares
        * spec.spot_equity_in_equity_ccy
        * spec.spot_fx_bond_per_equity_ccy;
    let quanto_parity_bond_ccy = spec.conversion_ratio_shares
        * spec.spot_equity_in_equity_ccy
        * spec.fixed_indenture_fx_rate;
    let composite_effective_volatility = (spec.equity_volatility * spec.equity_volatility
        + spec.fx_volatility * spec.fx_volatility
        + 2.0 * spec.equity_fx_correlation_rho * spec.equity_volatility * spec.fx_volatility)
        .max(1e-8)
        .sqrt();
    let quanto_covariance_drift_adjustment =
        -spec.equity_fx_correlation_rho * spec.equity_volatility * spec.fx_volatility;
    let composite_forward_parity_bond_ccy = composite_parity_bond_ccy
        * ((spec.bond_ccy_risk_free_rate - spec.dividend_yield) * t).exp();
    let quanto_forward_parity_bond_ccy = quanto_parity_bond_ccy
        * ((spec.equity_ccy_risk_free_rate - spec.dividend_yield
            + quanto_covariance_drift_adjustment)
            * t)
            .exp();
    let strike = straight_bond_floor_bond_ccy * (spec.bond_ccy_risk_free_rate * t).exp();
    let discount = (-spec.bond_ccy_risk_free_rate * t).exp();
    let composite_embedded_call_bond_ccy = ql_vol::black76_price(
        composite_forward_parity_bond_ccy,
        strike,
        composite_effective_volatility,
        t,
        discount,
        true,
    );
    let quanto_embedded_call_bond_ccy = ql_vol::black76_price(
        quanto_forward_parity_bond_ccy,
        strike,
        spec.equity_volatility,
        t,
        discount,
        true,
    );
    let composite_convertible_fair_value = (straight_bond_floor_bond_ccy
        + composite_embedded_call_bond_ccy)
        .max(composite_parity_bond_ccy);
    let quanto_convertible_fair_value =
        (straight_bond_floor_bond_ccy + quanto_embedded_call_bond_ccy).max(quanto_parity_bond_ccy);
    let correlation_valuation_spread_bond_ccy =
        composite_convertible_fair_value - quanto_convertible_fair_value;
    let report = DeSpiegeleerCrossCurrencyConvertibleReport {
        straight_bond_floor_bond_ccy,
        composite_parity_bond_ccy,
        quanto_parity_bond_ccy,
        composite_effective_volatility,
        quanto_covariance_drift_adjustment,
        composite_forward_parity_bond_ccy,
        quanto_forward_parity_bond_ccy,
        composite_embedded_call_bond_ccy,
        quanto_embedded_call_bond_ccy,
        composite_convertible_fair_value,
        quanto_convertible_fair_value,
        correlation_valuation_spread_bond_ccy,
    };
    if [
        report.straight_bond_floor_bond_ccy,
        report.composite_parity_bond_ccy,
        report.quanto_parity_bond_ccy,
        report.composite_effective_volatility,
        report.quanto_covariance_drift_adjustment,
        report.composite_forward_parity_bond_ccy,
        report.quanto_forward_parity_bond_ccy,
        report.composite_embedded_call_bond_ccy,
        report.quanto_embedded_call_bond_ccy,
        report.composite_convertible_fair_value,
        report.quanto_convertible_fair_value,
        report.correlation_valuation_spread_bond_ccy,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(report.straight_bond_floor_bond_ccy >= f64::MIN_POSITIVE
            && report.composite_parity_bond_ccy >= f64::MIN_POSITIVE
            && report.quanto_parity_bond_ccy >= f64::MIN_POSITIVE
            && report.composite_forward_parity_bond_ccy >= f64::MIN_POSITIVE
            && report.quanto_forward_parity_bond_ccy >= f64::MIN_POSITIVE
            && strike >= f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::InvalidRequest(
            "De Spiegeleer cross-currency convertible result is non-finite or underflowed"
                .to_string(),
        ));
    }
    Ok(report)
}

/// Inputs for the specified mandatory-convertible two-strike collar.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerMandatoryDecsConvertibleSpec {
    pub nominal: f64,
    pub annual_coupon_rate: f64,
    pub coupon_frequency_per_year: usize,
    pub maturity_years: f64,
    pub spot_price: f64,
    pub lower_conversion_strike_k1: f64,
    pub upper_conversion_strike_k2: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub is_percs_capped_structure: bool,
}

/// Risky coupon annuity, equity collar legs, and analytical equity sensitivities.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerMandatoryDecsConvertibleReport {
    pub max_conversion_ratio_r_max: f64,
    pub min_conversion_ratio_r_min: f64,
    pub retention_ratio_dead_zone_multiplier: f64,
    pub risky_coupon_annuity_pv: f64,
    #[allow(non_snake_case)]
    pub prepaid_forward_Max_shares_value: f64,
    pub short_lower_strike_call_value: f64,
    pub long_upper_strike_call_value: f64,
    pub mandatory_convertible_fair_value: f64,
    pub analytical_equity_delta: f64,
    pub analytical_equity_gamma: f64,
    /// Zero denotes no finite inflection for the capped PERCS structure.
    pub gamma_inflection_spot_price: f64,
}

/// Evaluate the supplied retention-weighted collar, including its exact gamma
/// root. The lower call weight is r_max - r_min, not the r_max weight of a
/// conventional mandatory with a flat terminal payoff between its strikes.
pub fn evaluate_mandatory_decs_convertible_collar_decomposition(
    spec: &DeSpiegeleerMandatoryDecsConvertibleSpec,
) -> Result<DeSpiegeleerMandatoryDecsConvertibleReport, InstrumentError> {
    let finite_fields = [
        spec.nominal,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.spot_price,
        spec.lower_conversion_strike_k1,
        spec.upper_conversion_strike_k2,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.nominal > 0.0
        && (0.0..=0.50).contains(&spec.annual_coupon_rate)
        && matches!(spec.coupon_frequency_per_year, 1 | 2 | 4 | 12)
        && (0.10..=15.0).contains(&spec.maturity_years)
        && spec.spot_price > 0.0
        && spec.lower_conversion_strike_k1 > 0.0
        && spec.upper_conversion_strike_k2 >= spec.lower_conversion_strike_k1
        && (-0.05..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.30).contains(&spec.credit_spread)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.02..=2.0).contains(&spec.equity_volatility);
    if !valid {
        return Err(InstrumentError::InvalidInput(
            "invalid mandatory convertible collar inputs".into(),
        ));
    }
    if !spec.is_percs_capped_structure
        && spec.upper_conversion_strike_k2 <= spec.lower_conversion_strike_k1
    {
        return Err(InstrumentError::InvalidInput(
            "DECS/PRIDES requires upper_conversion_strike_k2 > lower_conversion_strike_k1".into(),
        ));
    }

    let max_conversion_ratio_r_max = spec.nominal / spec.lower_conversion_strike_k1;
    let min_conversion_ratio_r_min = if spec.is_percs_capped_structure {
        0.0
    } else {
        spec.nominal / spec.upper_conversion_strike_k2
    };
    let retention_ratio_dead_zone_multiplier =
        max_conversion_ratio_r_max - min_conversion_ratio_r_min;
    let m = (spec.maturity_years * spec.coupon_frequency_per_year as f64)
        .round()
        .max(1.0) as usize;
    let dt = spec.maturity_years / m as f64;
    let coupon_cf = spec.nominal * spec.annual_coupon_rate / spec.coupon_frequency_per_year as f64;
    let mut risky_coupon_annuity_pv = 0.0;
    for j in 1..=m {
        risky_coupon_annuity_pv +=
            coupon_cf * (-(spec.risk_free_rate + spec.credit_spread) * j as f64 * dt).exp();
    }
    let dividend_discount = (-spec.dividend_yield * spec.maturity_years).exp();
    let prepaid_forward_max_shares_value =
        max_conversion_ratio_r_max * spec.spot_price * dividend_discount;
    let sigma_sqrt_t = spec.equity_volatility * spec.maturity_years.sqrt();
    let call_components = |strike: f64| {
        let d1 = (brc_log_price_ratio(spec.spot_price, strike)
            + (spec.risk_free_rate - spec.dividend_yield
                + 0.5 * spec.equity_volatility * spec.equity_volatility)
                * spec.maturity_years)
            / sigma_sqrt_t;
        let price = de_spiegeleer_bsm_call(
            spec.spot_price,
            strike,
            spec.dividend_yield,
            spec.maturity_years,
            spec.risk_free_rate,
            spec.equity_volatility,
        );
        let delta = dividend_discount * norm_cdf(d1);
        let gamma = (dividend_discount / spec.spot_price) * (norm_pdf(d1) / sigma_sqrt_t);
        (price, delta, gamma)
    };
    let (lower_call, lower_delta, lower_gamma) = call_components(spec.lower_conversion_strike_k1);
    let (upper_call, upper_delta, upper_gamma) = if spec.is_percs_capped_structure {
        (0.0, 0.0, 0.0)
    } else {
        call_components(spec.upper_conversion_strike_k2)
    };
    let short_lower_strike_call_value = retention_ratio_dead_zone_multiplier * lower_call;
    let long_upper_strike_call_value = min_conversion_ratio_r_min * upper_call;
    let mandatory_convertible_fair_value =
        risky_coupon_annuity_pv + prepaid_forward_max_shares_value - short_lower_strike_call_value
            + long_upper_strike_call_value;
    let analytical_equity_delta = max_conversion_ratio_r_max * dividend_discount
        - retention_ratio_dead_zone_multiplier * lower_delta
        + min_conversion_ratio_r_min * upper_delta;
    let analytical_equity_gamma = -retention_ratio_dead_zone_multiplier * lower_gamma
        + min_conversion_ratio_r_min * upper_gamma;
    let gamma_inflection_spot_price = if spec.is_percs_capped_structure {
        0.0
    } else {
        let k1 = spec.lower_conversion_strike_k1;
        let k2 = spec.upper_conversion_strike_k2;
        let variance = spec.equity_volatility * spec.equity_volatility;
        let (log_k_ratio, log_diff_over_k1) =
            if (k2 / k1).is_finite() && (k2 - k1).is_finite() && ((k2 - k1) / k1).is_finite() {
                ((k2 / k1).ln(), ((k2 - k1) / k1).ln())
            } else {
                let log_k_ratio = k2.ln() - k1.ln();
                let log_diff_over_k1 = log_k_ratio + (-(k1 / k2)).ln_1p();
                (log_k_ratio, log_diff_over_k1)
            };
        // Sum logarithms rather than multiplying strikes before taking a log.
        let log_spot = 0.5 * (k1.ln() + k2.ln())
            - (spec.risk_free_rate - spec.dividend_yield + 0.5 * variance) * spec.maturity_years
            + variance * spec.maturity_years / log_k_ratio * log_diff_over_k1;
        log_spot.exp()
    };
    let report = DeSpiegeleerMandatoryDecsConvertibleReport {
        max_conversion_ratio_r_max,
        min_conversion_ratio_r_min,
        retention_ratio_dead_zone_multiplier,
        risky_coupon_annuity_pv,
        prepaid_forward_Max_shares_value: prepaid_forward_max_shares_value,
        short_lower_strike_call_value,
        long_upper_strike_call_value,
        mandatory_convertible_fair_value,
        analytical_equity_delta,
        analytical_equity_gamma,
        gamma_inflection_spot_price,
    };
    if [
        report.max_conversion_ratio_r_max,
        report.min_conversion_ratio_r_min,
        report.retention_ratio_dead_zone_multiplier,
        report.risky_coupon_annuity_pv,
        report.prepaid_forward_Max_shares_value,
        report.short_lower_strike_call_value,
        report.long_upper_strike_call_value,
        report.mandatory_convertible_fair_value,
        report.analytical_equity_delta,
        report.analytical_equity_gamma,
        report.gamma_inflection_spot_price,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(report.max_conversion_ratio_r_max >= f64::MIN_POSITIVE
            && report.prepaid_forward_Max_shares_value >= f64::MIN_POSITIVE
            && (spec.is_percs_capped_structure
                || (report.min_conversion_ratio_r_min >= f64::MIN_POSITIVE
                    && report.retention_ratio_dead_zone_multiplier >= f64::MIN_POSITIVE
                    && report.gamma_inflection_spot_price >= f64::MIN_POSITIVE)))
    {
        return Err(InstrumentError::InvalidInput(
            "mandatory convertible collar result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Single-reset convertible with a hard conversion-price floor and a
/// stock-linked reset multiplier. Rates use continuous discounting.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerResetConvertibleDecompositionSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub initial_conversion_price: f64,
    pub reset_floor_ratio_alpha: f64,
    pub reset_multiplier_kappa: f64,
    pub reset_date_years: f64,
    pub maturity_years: f64,
    pub annual_coupon_rate: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub quadrature_nodes: usize,
}

/// Bond-plus-call baseline, reset uplift, exact lognormal reset probabilities,
/// and central-difference deltas. Compression is signed, not floored at zero.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerResetConvertibleDecompositionReport {
    pub initial_conversion_ratio: f64,
    pub maximum_reset_conversion_ratio: f64,
    pub upper_reset_trigger_stock_price: f64,
    pub lower_reset_floor_stock_price: f64,
    pub risky_straight_bond_floor: f64,
    pub non_reset_baseline_convertible_value: f64,
    pub reset_cliquet_corridor_uplift_value: f64,
    pub total_reset_convertible_value: f64,
    pub risk_neutral_corridor_reset_probability: f64,
    pub risk_neutral_floor_capped_reset_probability: f64,
    pub expected_post_reset_conversion_ratio: f64,
    pub non_reset_equity_delta: f64,
    pub reset_convertible_equity_delta: f64,
    pub reset_delta_compression_amount: f64,
}

fn reset_convertible_cliquet_inputs_valid(
    spec: &DeSpiegeleerResetConvertibleDecompositionSpec,
) -> bool {
    let finite_fields = [
        spec.spot_price,
        spec.par_value,
        spec.initial_conversion_price,
        spec.reset_floor_ratio_alpha,
        spec.reset_multiplier_kappa,
        spec.reset_date_years,
        spec.maturity_years,
        spec.annual_coupon_rate,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
    ];
    finite_fields.iter().all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.par_value > 0.0
        && spec.initial_conversion_price > 0.0
        && (0.20..=0.98).contains(&spec.reset_floor_ratio_alpha)
        && (0.80..=1.25).contains(&spec.reset_multiplier_kappa)
        && spec.reset_date_years >= 0.05
        && spec.maturity_years > spec.reset_date_years + 0.05
        && spec.maturity_years <= 30.0
        && (0.0..=0.30).contains(&spec.annual_coupon_rate)
        && (-0.05..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.35).contains(&spec.credit_spread)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.05..=1.50).contains(&spec.equity_volatility)
        && (16..=512).contains(&spec.quadrature_nodes)
}

fn reset_convertible_straight_bond_floor(
    maturity: f64,
    spec: &DeSpiegeleerResetConvertibleDecompositionSpec,
) -> f64 {
    let periods = (maturity.ceil() as usize).max(1);
    let dt = maturity / periods as f64;
    let coupon = spec.par_value * spec.annual_coupon_rate * dt;
    let yield_rate = spec.risk_free_rate + spec.credit_spread;
    let mut value = 0.0;
    for period in 1..=periods {
        value += coupon * (-yield_rate * period as f64 * dt).exp();
    }
    value + spec.par_value * (-yield_rate * maturity).exp()
}

struct ResetConvertiblePrice {
    bond_floor: f64,
    baseline: f64,
    uplift: f64,
    expected_ratio: f64,
}

fn price_reset_convertible_at_spot(
    spot_0: f64,
    spec: &DeSpiegeleerResetConvertibleDecompositionSpec,
) -> Result<ResetConvertiblePrice, InstrumentError> {
    let c0 = spec.par_value / spec.initial_conversion_price;
    let tau_2 = spec.maturity_years - spec.reset_date_years;
    let bond_floor = reset_convertible_straight_bond_floor(spec.maturity_years, spec);
    let remaining_floor = reset_convertible_straight_bond_floor(tau_2, spec);
    let effective_strike = (bond_floor / c0) * (spec.risk_free_rate * spec.maturity_years).exp();
    let baseline = bond_floor
        + c0 * de_spiegeleer_bsm_call(
            spot_0,
            effective_strike,
            spec.dividend_yield,
            spec.maturity_years,
            spec.risk_free_rate,
            spec.equity_volatility,
        );
    if [spot_0, c0, bond_floor, remaining_floor, effective_strike]
        .iter()
        .any(|value| *value < f64::MIN_POSITIVE || !value.is_finite())
        || !baseline.is_finite()
    {
        return Err(InstrumentError::InvalidParameter(
            "reset convertible cliquet decomposition result is non-finite".into(),
        ));
    }
    let remaining_option = |stock: f64, ratio: f64| {
        let strike = (remaining_floor / ratio) * (spec.risk_free_rate * tau_2).exp();
        if strike < f64::MIN_POSITIVE || !strike.is_finite() {
            return Err(InstrumentError::InvalidParameter(
                "reset convertible cliquet decomposition result is non-finite".into(),
            ));
        }
        Ok(ratio
            * de_spiegeleer_bsm_call(
                stock,
                strike,
                spec.dividend_yield,
                tau_2,
                spec.risk_free_rate,
                spec.equity_volatility,
            ))
    };
    let dz = 13.0 / spec.quadrature_nodes as f64;
    let drift = (spec.risk_free_rate
        - spec.dividend_yield
        - 0.5 * spec.equity_volatility * spec.equity_volatility)
        * spec.reset_date_years;
    let sigma_sqrt_reset = spec.equity_volatility * spec.reset_date_years.sqrt();
    let mut uplift = 0.0;
    let mut expected_ratio = 0.0;
    for node in 0..spec.quadrature_nodes {
        let z = -6.5 + (node as f64 + 0.5) * dz;
        let stock = spot_0 * (drift + sigma_sqrt_reset * z).exp();
        let conversion_price = spec.initial_conversion_price.min(
            (spec.reset_floor_ratio_alpha * spec.initial_conversion_price)
                .max(spec.reset_multiplier_kappa * stock),
        );
        let ratio = spec.par_value / conversion_price;
        if [stock, ratio]
            .iter()
            .any(|value| *value < f64::MIN_POSITIVE || !value.is_finite())
        {
            return Err(InstrumentError::InvalidParameter(
                "reset convertible cliquet decomposition result is non-finite".into(),
            ));
        }
        let option_difference = remaining_option(stock, ratio)? - remaining_option(stock, c0)?;
        // Reject overflow before a nonnegative payoff floor could hide it.
        if !stock.is_finite() || !option_difference.is_finite() {
            return Err(InstrumentError::InvalidParameter(
                "reset convertible cliquet decomposition result is non-finite".into(),
            ));
        }
        let weight = norm_pdf(z) * dz;
        uplift += option_difference.max(0.0) * weight;
        expected_ratio += ratio * weight;
    }
    uplift *= (-spec.risk_free_rate * spec.reset_date_years).exp();
    Ok(ResetConvertiblePrice {
        bond_floor,
        baseline,
        uplift,
        expected_ratio,
    })
}

/// Decompose the specified single-reset European bond-plus-call approximation.
/// Midpoint quadrature spans [-6.5, 6.5] without renormalizing the truncated
/// normal mass. The uplift includes both corridor and floor-capped outcomes;
/// this is not an early-exercise or rolling-reset lattice.
pub fn evaluate_reset_convertible_cliquet_decomposition(
    spec: &DeSpiegeleerResetConvertibleDecompositionSpec,
) -> Result<DeSpiegeleerResetConvertibleDecompositionReport, InstrumentError> {
    if !reset_convertible_cliquet_inputs_valid(spec) {
        return Err(InstrumentError::InvalidParameter(
            "reset convertible cliquet decomposition input is invalid".into(),
        ));
    }
    let initial_conversion_ratio = spec.par_value / spec.initial_conversion_price;
    let maximum_reset_conversion_ratio = initial_conversion_ratio / spec.reset_floor_ratio_alpha;
    let upper_reset_trigger_stock_price =
        spec.initial_conversion_price / spec.reset_multiplier_kappa;
    let lower_reset_floor_stock_price = (spec.reset_floor_ratio_alpha
        * spec.initial_conversion_price)
        / spec.reset_multiplier_kappa;
    let price = price_reset_convertible_at_spot(spec.spot_price, spec)?;
    let mu_reset = spec.spot_price.ln()
        + (spec.risk_free_rate
            - spec.dividend_yield
            - 0.5 * spec.equity_volatility * spec.equity_volatility)
            * spec.reset_date_years;
    let sigma_reset = spec.equity_volatility * spec.reset_date_years.sqrt();
    let d_upper = (upper_reset_trigger_stock_price.ln() - mu_reset) / sigma_reset;
    let d_lower = (lower_reset_floor_stock_price.ln() - mu_reset) / sigma_reset;
    let risk_neutral_floor_capped_reset_probability = norm_cdf(d_lower);
    let risk_neutral_corridor_reset_probability = if d_lower > 0.0 {
        (norm_cdf(-d_lower) - norm_cdf(-d_upper)).max(0.0)
    } else {
        (norm_cdf(d_upper) - risk_neutral_floor_capped_reset_probability).max(0.0)
    };
    let h = 1e-4 * spec.spot_price;
    if h < f64::MIN_POSITIVE
        || (spec.spot_price - h) < f64::MIN_POSITIVE
        || !(spec.spot_price + h).is_finite()
    {
        return Err(InstrumentError::InvalidParameter(
            "reset convertible cliquet decomposition result is non-finite".into(),
        ));
    }
    let up = price_reset_convertible_at_spot(spec.spot_price + h, spec)?;
    let down = price_reset_convertible_at_spot(spec.spot_price - h, spec)?;
    let non_reset_equity_delta = (up.baseline - down.baseline) / (2.0 * h);
    let reset_convertible_equity_delta =
        ((up.baseline + up.uplift) - (down.baseline + down.uplift)) / (2.0 * h);
    let reset_delta_compression_amount = non_reset_equity_delta - reset_convertible_equity_delta;
    let report = DeSpiegeleerResetConvertibleDecompositionReport {
        initial_conversion_ratio,
        maximum_reset_conversion_ratio,
        upper_reset_trigger_stock_price,
        lower_reset_floor_stock_price,
        risky_straight_bond_floor: price.bond_floor,
        non_reset_baseline_convertible_value: price.baseline,
        reset_cliquet_corridor_uplift_value: price.uplift,
        total_reset_convertible_value: price.baseline + price.uplift,
        risk_neutral_corridor_reset_probability,
        risk_neutral_floor_capped_reset_probability,
        expected_post_reset_conversion_ratio: price.expected_ratio,
        non_reset_equity_delta,
        reset_convertible_equity_delta,
        reset_delta_compression_amount,
    };
    if [
        report.initial_conversion_ratio,
        report.maximum_reset_conversion_ratio,
        report.upper_reset_trigger_stock_price,
        report.lower_reset_floor_stock_price,
        report.risky_straight_bond_floor,
        report.non_reset_baseline_convertible_value,
        report.reset_cliquet_corridor_uplift_value,
        report.total_reset_convertible_value,
        report.risk_neutral_corridor_reset_probability,
        report.risk_neutral_floor_capped_reset_probability,
        report.expected_post_reset_conversion_ratio,
        report.non_reset_equity_delta,
        report.reset_convertible_equity_delta,
        report.reset_delta_compression_amount,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidParameter(
            "reset convertible cliquet decomposition result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Accreting zero-coupon put floor plus a continuously monitored upside
/// conversion gate. This decomposition is not the full callable LYON model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct McConnellSchwartzLyonContingentConvertibleSpec {
    pub issue_price_p0: f64,
    pub accretion_yield_ya: f64,
    pub maturity_years_t: f64,
    pub interim_put_years_tp: f64,
    pub conversion_ratio_shares: f64,
    pub spot_price: f64,
    pub contingent_conversion_trigger_multiple: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
}

/// Deterministic investment floors and a Rubinstein-Reiner up-and-in call.
/// Expected shares use risk-neutral first passage, not statutory diluted EPS.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct McConnellSchwartzLyonContingentConvertibleReport {
    pub terminal_accreted_face_value: f64,
    pub interim_put_accreted_strike: f64,
    pub unputtable_maturity_bond_floor: f64,
    pub interim_put_bond_floor: f64,
    pub effective_lyon_investment_floor: f64,
    pub accretion_put_floor_uplift: f64,
    pub effective_conversion_strike_per_share: f64,
    pub upside_contingent_conversion_barrier_spot: f64,
    pub upside_trigger_first_passage_probability: f64,
    pub vanilla_unrestricted_conversion_call_value: f64,
    pub contingent_up_and_in_conversion_call_value: f64,
    pub contingent_conversion_option_haircut: f64,
    pub lyon_contingent_convertible_fair_value: f64,
    pub expected_contingent_diluted_shares: f64,
    pub eps_dilution_shield_shares: f64,
}

/// Evaluate the supplied LYON floor and upside-contingent option closed forms.
/// The barrier is fixed at inception, with no issuer call or rolling-window test.
pub fn evaluate_mcconnell_schwartz_lyon_contingent_convertible(
    spec: &McConnellSchwartzLyonContingentConvertibleSpec,
) -> Result<McConnellSchwartzLyonContingentConvertibleReport, InstrumentError> {
    let valid = [
        spec.issue_price_p0,
        spec.accretion_yield_ya,
        spec.maturity_years_t,
        spec.interim_put_years_tp,
        spec.conversion_ratio_shares,
        spec.spot_price,
        spec.contingent_conversion_trigger_multiple,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.issue_price_p0 > 0.0
        && (0.0..=0.25).contains(&spec.accretion_yield_ya)
        && (0.25..=30.0).contains(&spec.maturity_years_t)
        && spec.interim_put_years_tp > 0.0
        && spec.interim_put_years_tp < spec.maturity_years_t
        && spec.conversion_ratio_shares > 0.0
        && spec.spot_price > 0.0
        && (1.0..=2.50).contains(&spec.contingent_conversion_trigger_multiple)
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.30).contains(&spec.credit_spread)
        && (0.0..=0.20).contains(&spec.dividend_yield)
        && (0.05..=1.50).contains(&spec.equity_volatility);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid McConnell-Schwartz LYON contingent convertible inputs".into(),
        ));
    }
    let t = spec.maturity_years_t;
    let tp = spec.interim_put_years_tp;
    let y_risky = spec.risk_free_rate + spec.credit_spread;
    let terminal_accreted_face_value = spec.issue_price_p0 * (spec.accretion_yield_ya * t).exp();
    let interim_put_accreted_strike = spec.issue_price_p0 * (spec.accretion_yield_ya * tp).exp();
    let unputtable_maturity_bond_floor = terminal_accreted_face_value * (-y_risky * t).exp();
    let interim_put_bond_floor = interim_put_accreted_strike * (-y_risky * tp).exp();
    let effective_lyon_investment_floor =
        unputtable_maturity_bond_floor.max(interim_put_bond_floor);
    let accretion_put_floor_uplift =
        effective_lyon_investment_floor - unputtable_maturity_bond_floor;
    let effective_conversion_strike_per_share =
        effective_lyon_investment_floor / spec.conversion_ratio_shares;
    let upside_contingent_conversion_barrier_spot =
        spec.contingent_conversion_trigger_multiple * effective_conversion_strike_per_share;
    if !(effective_conversion_strike_per_share.is_finite()
        && effective_conversion_strike_per_share > 0.0
        && upside_contingent_conversion_barrier_spot.is_finite()
        && spec.spot_price < upside_contingent_conversion_barrier_spot)
    {
        return Err(InstrumentError::InvalidRequest(
            "invalid McConnell-Schwartz LYON contingent conversion barrier".into(),
        ));
    }
    let sigma_sqrt_t = spec.equity_volatility * t.sqrt();
    let sigma_sq = spec.equity_volatility * spec.equity_volatility;
    let mu = spec.risk_free_rate - spec.dividend_yield - 0.5 * sigma_sq;
    let lambda = mu / sigma_sq + 1.0;
    let h = brc_log_price_ratio(upside_contingent_conversion_barrier_spot, spec.spot_price);
    let upside_trigger_first_passage_probability =
        (ql_math::norm_cdf((-h + mu * t) / sigma_sqrt_t)
            + ((2.0 * mu * h / sigma_sq).min(500.0)).exp()
                * ql_math::norm_cdf((-h - mu * t) / sigma_sqrt_t))
        .clamp(0.0, 1.0);
    let d1 = brc_log_price_ratio(spec.spot_price, effective_conversion_strike_per_share)
        / sigma_sqrt_t
        + lambda * sigma_sqrt_t;
    let d2 = d1 - sigma_sqrt_t;
    let df_q = (-spec.dividend_yield * t).exp();
    let df_r = (-spec.risk_free_rate * t).exp();
    let vanilla_unrestricted_conversion_call_value = (spec.conversion_ratio_shares
        * (spec.spot_price * df_q * ql_math::norm_cdf(d1)
            - effective_conversion_strike_per_share * df_r * ql_math::norm_cdf(d2)))
    .max(0.0);
    let x1 = -h / sigma_sqrt_t + lambda * sigma_sqrt_t;
    let y1 = h / sigma_sqrt_t + lambda * sigma_sqrt_t;
    let y = (2.0 * upside_contingent_conversion_barrier_spot.ln()
        - spec.spot_price.ln()
        - effective_conversion_strike_per_share.ln())
        / sigma_sqrt_t
        + lambda * sigma_sqrt_t;
    let direct_ui = spec.spot_price * df_q * ql_math::norm_cdf(x1)
        - effective_conversion_strike_per_share * df_r * ql_math::norm_cdf(x1 - sigma_sqrt_t);
    let asset_diff = ql_math::norm_cdf(-y1) - ql_math::norm_cdf(-y);
    let strike_diff = ql_math::norm_cdf(-y1 + sigma_sqrt_t) - ql_math::norm_cdf(-y + sigma_sqrt_t);
    let reflected_asset = if asset_diff == 0.0 {
        0.0
    } else {
        let product = spec.spot_price * df_q * ((2.0 * lambda * h).min(500.0)).exp() * asset_diff;
        if product.is_finite() {
            product
        } else {
            (2.0 * lambda * h + spec.spot_price.ln() - spec.dividend_yield * t
                + asset_diff.abs().ln())
            .exp()
            .copysign(asset_diff)
        }
    };
    let reflected_strike = if strike_diff == 0.0 {
        0.0
    } else {
        let product = effective_conversion_strike_per_share
            * df_r
            * (((2.0 * lambda - 2.0) * h).min(500.0)).exp()
            * strike_diff;
        if product.is_finite() {
            product
        } else {
            ((2.0 * lambda - 2.0) * h + effective_conversion_strike_per_share.ln()
                - spec.risk_free_rate * t
                + strike_diff.abs().ln())
            .exp()
            .copysign(strike_diff)
        }
    };
    let contingent_up_and_in_conversion_call_value =
        if spec.contingent_conversion_trigger_multiple == 1.0 {
            // At H = K every positive terminal call payoff entails a barrier
            // hit; enforce that identity without subtracting rounded log terms.
            vanilla_unrestricted_conversion_call_value
        } else {
            (spec.conversion_ratio_shares * (direct_ui + reflected_asset - reflected_strike))
                .clamp(0.0, vanilla_unrestricted_conversion_call_value)
        };
    let contingent_conversion_option_haircut =
        vanilla_unrestricted_conversion_call_value - contingent_up_and_in_conversion_call_value;
    let lyon_contingent_convertible_fair_value =
        effective_lyon_investment_floor + contingent_up_and_in_conversion_call_value;
    let expected_contingent_diluted_shares =
        spec.conversion_ratio_shares * upside_trigger_first_passage_probability;
    let eps_dilution_shield_shares =
        spec.conversion_ratio_shares * (1.0 - upside_trigger_first_passage_probability);
    let report = McConnellSchwartzLyonContingentConvertibleReport {
        terminal_accreted_face_value,
        interim_put_accreted_strike,
        unputtable_maturity_bond_floor,
        interim_put_bond_floor,
        effective_lyon_investment_floor,
        accretion_put_floor_uplift,
        effective_conversion_strike_per_share,
        upside_contingent_conversion_barrier_spot,
        upside_trigger_first_passage_probability,
        vanilla_unrestricted_conversion_call_value,
        contingent_up_and_in_conversion_call_value,
        contingent_conversion_option_haircut,
        lyon_contingent_convertible_fair_value,
        expected_contingent_diluted_shares,
        eps_dilution_shield_shares,
    };
    if [
        report.terminal_accreted_face_value,
        report.interim_put_accreted_strike,
        report.unputtable_maturity_bond_floor,
        report.interim_put_bond_floor,
        report.effective_lyon_investment_floor,
        report.accretion_put_floor_uplift,
        report.effective_conversion_strike_per_share,
        report.upside_contingent_conversion_barrier_spot,
        report.upside_trigger_first_passage_probability,
        report.vanilla_unrestricted_conversion_call_value,
        report.contingent_up_and_in_conversion_call_value,
        report.contingent_conversion_option_haircut,
        report.lyon_contingent_convertible_fair_value,
        report.expected_contingent_diluted_shares,
        report.eps_dilution_shield_shares,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(report.terminal_accreted_face_value >= f64::MIN_POSITIVE
            && report.interim_put_accreted_strike >= f64::MIN_POSITIVE
            && report.unputtable_maturity_bond_floor >= f64::MIN_POSITIVE
            && report.interim_put_bond_floor >= f64::MIN_POSITIVE
            && report.effective_lyon_investment_floor >= f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::InvalidRequest(
            "McConnell-Schwartz LYON contingent convertible result is non-finite or underflowed"
                .into(),
        ));
    }
    Ok(report)
}

/// Discrete-coupon convertible with accrued interest forfeited on conversion.
/// This floor-plus-European-call approximation does not solve optimal exercise.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerScrewClauseAccruedConversionSpec {
    pub nominal: f64,
    pub annual_coupon_rate: f64,
    pub coupon_frequency_per_year: usize,
    pub intra_period_accrual_fraction: f64,
    pub remaining_full_coupon_periods: usize,
    pub conversion_ratio_shares: f64,
    pub spot_price: f64,
    pub clean_call_price: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
}

/// Dirty/clean floors and conversion obstacles, option haircut, and discounted
/// coupon-versus-dividend waiting advantage under the supplied screw clause.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerScrewClauseAccruedConversionReport {
    pub coupon_period_years: f64,
    pub time_to_next_coupon_years: f64,
    pub remaining_maturity_years: f64,
    pub accrued_interest_forfeited_on_conversion: f64,
    pub dirty_risky_bond_floor: f64,
    pub clean_risky_bond_floor: f64,
    pub clean_effective_strike_per_share: f64,
    pub screw_clause_effective_strike_per_share: f64,
    pub clean_call_forced_conversion_spot: f64,
    pub screw_clause_call_forced_conversion_spot: f64,
    pub no_screw_embedded_conversion_call_value: f64,
    pub screw_clause_embedded_conversion_call_value: f64,
    pub screw_clause_option_haircut: f64,
    pub screw_clause_convertible_dirty_fair_value: f64,
    pub next_coupon_over_dividend_wait_advantage_pv: f64,
}

/// Evaluate deterministic discounted coupons and the De Spiegeleer-style
/// clean/dirty strike adjustment, keeping credit spread in the bond floor only.
pub fn evaluate_de_spiegeleer_screw_clause_accrued_conversion(
    spec: &DeSpiegeleerScrewClauseAccruedConversionSpec,
) -> Result<DeSpiegeleerScrewClauseAccruedConversionReport, InstrumentError> {
    let valid = [
        spec.nominal,
        spec.annual_coupon_rate,
        spec.intra_period_accrual_fraction,
        spec.conversion_ratio_shares,
        spec.spot_price,
        spec.clean_call_price,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.nominal > 0.0
        && (0.0..=0.30).contains(&spec.annual_coupon_rate)
        && matches!(spec.coupon_frequency_per_year, 1 | 2 | 4 | 12)
        && (0.0..1.0).contains(&spec.intra_period_accrual_fraction)
        && (1..=120).contains(&spec.remaining_full_coupon_periods)
        && spec.conversion_ratio_shares > 0.0
        && spec.spot_price > 0.0
        && spec.clean_call_price >= spec.nominal
        && spec.clean_call_price <= 2.0 * spec.nominal
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.30).contains(&spec.credit_spread)
        && (0.0..=0.20).contains(&spec.dividend_yield)
        && (0.05..=1.50).contains(&spec.equity_volatility);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid screw-clause accrued conversion input".into(),
        ));
    }
    let coupon_period_years = 1.0 / spec.coupon_frequency_per_year as f64;
    let time_to_next_coupon_years =
        (1.0 - spec.intra_period_accrual_fraction) * coupon_period_years;
    let remaining_maturity_years = (spec.remaining_full_coupon_periods as f64
        - spec.intra_period_accrual_fraction)
        * coupon_period_years;
    let period_coupon_cash = spec.nominal * spec.annual_coupon_rate * coupon_period_years;
    let accrued_interest_forfeited_on_conversion =
        spec.intra_period_accrual_fraction * period_coupon_cash;
    let y_risky = spec.risk_free_rate + spec.credit_spread;
    let mut coupon_pv = 0.0;
    for j in 1..=spec.remaining_full_coupon_periods {
        let t_j = time_to_next_coupon_years + (j - 1) as f64 * coupon_period_years;
        coupon_pv += period_coupon_cash * (-y_risky * t_j).exp();
    }
    let dirty_risky_bond_floor =
        coupon_pv + spec.nominal * (-y_risky * remaining_maturity_years).exp();
    let clean_risky_bond_floor =
        (dirty_risky_bond_floor - accrued_interest_forfeited_on_conversion).max(1e-8);
    let clean_effective_strike_per_share = clean_risky_bond_floor / spec.conversion_ratio_shares;
    let screw_clause_effective_strike_per_share =
        dirty_risky_bond_floor / spec.conversion_ratio_shares;
    let clean_call_forced_conversion_spot = spec.clean_call_price / spec.conversion_ratio_shares;
    let screw_clause_call_forced_conversion_spot = (spec.clean_call_price
        + accrued_interest_forfeited_on_conversion)
        / spec.conversion_ratio_shares;
    let no_screw_embedded_conversion_call_value = spec.conversion_ratio_shares
        * de_spiegeleer_bsm_call(
            spec.spot_price,
            clean_effective_strike_per_share,
            spec.dividend_yield,
            remaining_maturity_years,
            spec.risk_free_rate,
            spec.equity_volatility,
        );
    let screw_clause_embedded_conversion_call_value = spec.conversion_ratio_shares
        * de_spiegeleer_bsm_call(
            spec.spot_price,
            screw_clause_effective_strike_per_share,
            spec.dividend_yield,
            remaining_maturity_years,
            spec.risk_free_rate,
            spec.equity_volatility,
        );
    let screw_clause_option_haircut = (no_screw_embedded_conversion_call_value
        - screw_clause_embedded_conversion_call_value)
        .max(0.0);
    let screw_clause_convertible_dirty_fair_value = (dirty_risky_bond_floor
        + screw_clause_embedded_conversion_call_value)
        .max(spec.conversion_ratio_shares * spec.spot_price);
    let next_coupon_over_dividend_wait_advantage_pv = period_coupon_cash
        * (-spec.risk_free_rate * time_to_next_coupon_years).exp()
        - spec.conversion_ratio_shares
            * spec.spot_price
            * -(-spec.dividend_yield * time_to_next_coupon_years).exp_m1();
    let report = DeSpiegeleerScrewClauseAccruedConversionReport {
        coupon_period_years,
        time_to_next_coupon_years,
        remaining_maturity_years,
        accrued_interest_forfeited_on_conversion,
        dirty_risky_bond_floor,
        clean_risky_bond_floor,
        clean_effective_strike_per_share,
        screw_clause_effective_strike_per_share,
        clean_call_forced_conversion_spot,
        screw_clause_call_forced_conversion_spot,
        no_screw_embedded_conversion_call_value,
        screw_clause_embedded_conversion_call_value,
        screw_clause_option_haircut,
        screw_clause_convertible_dirty_fair_value,
        next_coupon_over_dividend_wait_advantage_pv,
    };
    if [
        report.coupon_period_years,
        report.time_to_next_coupon_years,
        report.remaining_maturity_years,
        report.accrued_interest_forfeited_on_conversion,
        report.dirty_risky_bond_floor,
        report.clean_risky_bond_floor,
        report.clean_effective_strike_per_share,
        report.screw_clause_effective_strike_per_share,
        report.clean_call_forced_conversion_spot,
        report.screw_clause_call_forced_conversion_spot,
        report.no_screw_embedded_conversion_call_value,
        report.screw_clause_embedded_conversion_call_value,
        report.screw_clause_option_haircut,
        report.screw_clause_convertible_dirty_fair_value,
        report.next_coupon_over_dividend_wait_advantage_pv,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.dirty_risky_bond_floor < f64::MIN_POSITIVE
        || report.clean_risky_bond_floor < f64::MIN_POSITIVE
        || report.clean_effective_strike_per_share < f64::MIN_POSITIVE
        || report.screw_clause_effective_strike_per_share < f64::MIN_POSITIVE
        || report.clean_call_forced_conversion_spot < f64::MIN_POSITIVE
        || report.dirty_risky_bond_floor < report.clean_risky_bond_floor
        || report.screw_clause_convertible_dirty_fair_value < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::InvalidRequest(
            "screw-clause accrued conversion result is non-finite or non-positive".into(),
        ));
    }
    Ok(report)
}

/// Stylized additional-shares surface for a supplied takeover event scenario.
/// The smooth time/stock decay is not interpolation of an actual indenture grid.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerMakeWholeTakeoverGridConvertibleSpec {
    pub spot_price: f64,
    pub issue_reference_spot_price: f64,
    pub par_value: f64,
    pub base_conversion_ratio: f64,
    pub make_whole_cap_stock_price: f64,
    pub coupon_rate: f64,
    pub maturity_years: f64,
    pub takeover_event_time_years: f64,
    pub takeover_offer_premium: f64,
    pub takeover_hazard_rate: f64,
    pub time_decay_exponent: f64,
    pub stock_decay_exponent: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
}

/// Ratchet payoff, lost continuation value, and two-scenario probability mixture.
/// Currency outputs use the same units as par; additional shares are per bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerMakeWholeTakeoverGridConvertibleReport {
    pub base_conversion_price: f64,
    pub max_make_whole_additional_shares: f64,
    pub takeover_offer_stock_price: f64,
    pub make_whole_additional_shares_at_takeover: f64,
    pub ratcheted_conversion_ratio: f64,
    pub ratcheted_conversion_price: f64,
    pub takeover_payoff_without_make_whole: f64,
    pub takeover_payoff_with_make_whole: f64,
    pub make_whole_takeover_dollar_uplift: f64,
    pub takeover_destroyed_option_time_value: f64,
    pub make_whole_net_windfall_over_time_value: f64,
    pub cumulative_takeover_probability: f64,
    pub expected_make_whole_clause_pv: f64,
    pub takeover_adjusted_convertible_value_without_mw: f64,
    pub takeover_adjusted_convertible_value_with_mw: f64,
}

/// Evaluate a De Spiegeleer-inspired make-whole/change-of-control scenario.
/// Lifetime event probability is assigned to the supplied event date, rather
/// than integrated over a hazard-time distribution. Coupons are continuous.
pub fn evaluate_make_whole_takeover_grid_convertible(
    spec: &DeSpiegeleerMakeWholeTakeoverGridConvertibleSpec,
) -> Result<DeSpiegeleerMakeWholeTakeoverGridConvertibleReport, InstrumentError> {
    let base_conversion_price = spec.par_value / spec.base_conversion_ratio;
    let takeover_offer_stock_price = spec.spot_price * (1.0 + spec.takeover_offer_premium);
    let valid = [
        spec.spot_price,
        spec.issue_reference_spot_price,
        spec.par_value,
        spec.base_conversion_ratio,
        spec.make_whole_cap_stock_price,
        spec.coupon_rate,
        spec.maturity_years,
        spec.takeover_event_time_years,
        spec.takeover_offer_premium,
        spec.takeover_hazard_rate,
        spec.time_decay_exponent,
        spec.stock_decay_exponent,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.credit_spread,
        spec.equity_volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.issue_reference_spot_price > 0.0
        && spec.par_value > 0.0
        && spec.base_conversion_ratio > 0.0
        && base_conversion_price.is_finite()
        && base_conversion_price > spec.issue_reference_spot_price
        && spec.make_whole_cap_stock_price > base_conversion_price
        && (0.0..=0.25).contains(&spec.coupon_rate)
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 30.0
        && spec.takeover_event_time_years > 0.0
        && spec.takeover_event_time_years <= spec.maturity_years
        && (0.0..=2.0).contains(&spec.takeover_offer_premium)
        && (0.0..=1.0).contains(&spec.takeover_hazard_rate)
        && (0.25..=4.0).contains(&spec.time_decay_exponent)
        && (0.25..=4.0).contains(&spec.stock_decay_exponent)
        && (-0.05..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.0..=0.50).contains(&spec.credit_spread)
        && spec.equity_volatility > 0.0
        && spec.equity_volatility <= 2.0;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid De Spiegeleer make-whole takeover grid convertible spec".to_string(),
        ));
    }
    if base_conversion_price < f64::MIN_POSITIVE
        || !takeover_offer_stock_price.is_finite()
        || takeover_offer_stock_price < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "non-finite De Spiegeleer make-whole takeover grid convertible output".to_string(),
        ));
    }
    let max_make_whole_additional_shares =
        spec.par_value / spec.issue_reference_spot_price - spec.base_conversion_ratio;
    let remaining_maturity = (spec.maturity_years - spec.takeover_event_time_years).max(0.0);
    let time_weight = if remaining_maturity > 0.0 {
        (remaining_maturity / spec.maturity_years).powf(spec.time_decay_exponent)
    } else {
        0.0
    };
    let stock_weight = if takeover_offer_stock_price >= spec.issue_reference_spot_price
        && takeover_offer_stock_price <= spec.make_whole_cap_stock_price
    {
        ((spec.make_whole_cap_stock_price - takeover_offer_stock_price)
            / (spec.make_whole_cap_stock_price - spec.issue_reference_spot_price))
            .powf(spec.stock_decay_exponent)
    } else {
        0.0
    };
    let make_whole_additional_shares_at_takeover =
        max_make_whole_additional_shares * time_weight * stock_weight;
    let ratcheted_conversion_ratio =
        spec.base_conversion_ratio + make_whole_additional_shares_at_takeover;
    let ratcheted_conversion_price = spec.par_value / ratcheted_conversion_ratio;
    let takeover_payoff_without_make_whole = spec
        .par_value
        .max(spec.base_conversion_ratio * takeover_offer_stock_price);
    let takeover_payoff_with_make_whole = spec
        .par_value
        .max(ratcheted_conversion_ratio * takeover_offer_stock_price);
    let make_whole_takeover_dollar_uplift =
        takeover_payoff_with_make_whole - takeover_payoff_without_make_whole;
    let standalone_convertible_value = |horizon: f64, stock: f64| -> (f64, f64, f64) {
        if horizon <= 0.0 {
            (
                spec.par_value,
                base_conversion_price,
                spec.par_value.max(spec.base_conversion_ratio * stock),
            )
        } else {
            let risky_yield = spec.risk_free_rate + spec.credit_spread;
            let x = risky_yield * horizon;
            let risky_annuity = if x.abs() < 1e-3 {
                horizon * (1.0 - 0.5 * x + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
            } else {
                -(-x).exp_m1() / risky_yield
            };
            let bond_floor =
                spec.coupon_rate * spec.par_value * risky_annuity + spec.par_value * (-x).exp();
            let effective_strike =
                bond_floor * (spec.risk_free_rate * horizon).exp() / spec.base_conversion_ratio;
            let call_val = de_spiegeleer_bsm_call(
                stock,
                effective_strike,
                spec.dividend_yield,
                horizon,
                spec.risk_free_rate,
                spec.equity_volatility,
            );
            (
                bond_floor,
                effective_strike,
                bond_floor + spec.base_conversion_ratio * call_val,
            )
        }
    };
    let (_rem_floor, _rem_strike, takeover_continuation_value) =
        standalone_convertible_value(remaining_maturity, takeover_offer_stock_price);
    if remaining_maturity > 0.0
        && (!_rem_floor.is_finite()
            || !_rem_strike.is_finite()
            || _rem_floor < f64::MIN_POSITIVE
            || _rem_strike < f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::Valuation(
            "non-finite De Spiegeleer make-whole takeover grid convertible output".to_string(),
        ));
    }
    let takeover_destroyed_option_time_value =
        (takeover_continuation_value - takeover_payoff_without_make_whole).max(0.0);
    let make_whole_net_windfall_over_time_value =
        make_whole_takeover_dollar_uplift - takeover_destroyed_option_time_value;
    let survival_no_takeover = (-spec.takeover_hazard_rate * spec.maturity_years).exp();
    let cumulative_takeover_probability =
        -(-spec.takeover_hazard_rate * spec.maturity_years).exp_m1();
    let (full_bond_floor, full_effective_strike, standalone_initial_value) =
        standalone_convertible_value(spec.maturity_years, spec.spot_price);
    let takeover_df = (-spec.risk_free_rate * spec.takeover_event_time_years).exp();
    let expected_make_whole_clause_pv =
        cumulative_takeover_probability * takeover_df * make_whole_takeover_dollar_uplift;
    let takeover_adjusted_convertible_value_without_mw = survival_no_takeover
        * standalone_initial_value
        + cumulative_takeover_probability * takeover_df * takeover_payoff_without_make_whole;
    let takeover_adjusted_convertible_value_with_mw = survival_no_takeover
        * standalone_initial_value
        + cumulative_takeover_probability * takeover_df * takeover_payoff_with_make_whole;
    let report = DeSpiegeleerMakeWholeTakeoverGridConvertibleReport {
        base_conversion_price,
        max_make_whole_additional_shares,
        takeover_offer_stock_price,
        make_whole_additional_shares_at_takeover,
        ratcheted_conversion_ratio,
        ratcheted_conversion_price,
        takeover_payoff_without_make_whole,
        takeover_payoff_with_make_whole,
        make_whole_takeover_dollar_uplift,
        takeover_destroyed_option_time_value,
        make_whole_net_windfall_over_time_value,
        cumulative_takeover_probability,
        expected_make_whole_clause_pv,
        takeover_adjusted_convertible_value_without_mw,
        takeover_adjusted_convertible_value_with_mw,
    };
    if [
        report.base_conversion_price,
        report.max_make_whole_additional_shares,
        report.takeover_offer_stock_price,
        report.make_whole_additional_shares_at_takeover,
        report.ratcheted_conversion_ratio,
        report.ratcheted_conversion_price,
        report.takeover_payoff_without_make_whole,
        report.takeover_payoff_with_make_whole,
        report.make_whole_takeover_dollar_uplift,
        report.takeover_destroyed_option_time_value,
        report.make_whole_net_windfall_over_time_value,
        report.cumulative_takeover_probability,
        report.expected_make_whole_clause_pv,
        report.takeover_adjusted_convertible_value_without_mw,
        report.takeover_adjusted_convertible_value_with_mw,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || full_bond_floor < f64::MIN_POSITIVE
        || full_effective_strike < f64::MIN_POSITIVE
        || max_make_whole_additional_shares <= 0.0
    {
        return Err(InstrumentError::Valuation(
            "non-finite De Spiegeleer make-whole takeover grid convertible output".to_string(),
        ));
    }
    Ok(report)
}

/// Put-shortened credit floor and hard-cash versus soft-share settlement
/// scenario, motivated by De Spiegeleer-Schoutens, Nelken and Calamos.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerPuttableConvertibleFloorSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub put_date_years: f64,
    pub put_strike_price: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub soft_put_vwap_window_years: f64,
    pub soft_put_liquidation_slippage: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerPuttableConvertibleFloorReport {
    pub maturity_straight_bond_floor: f64,
    pub put_date_bond_floor: f64,
    pub effective_put_protected_bond_floor: f64,
    pub credit_shortening_floor_uplift: f64,
    pub embedded_put_option_value: f64,
    pub non_puttable_convertible_value: f64,
    pub hard_put_convertible_value: f64,
    pub soft_put_settlement_haircut: f64,
    pub soft_put_convertible_value: f64,
    pub continuous_yield_to_put: f64,
    pub hard_put_effective_delta: f64,
}

/// Evaluate the supplied continuous-coupon floor/European-option proxy. The
/// larger floor uplift or embedded put protects the value; they are not added.
/// Yield-to-put is a total-cash log-return proxy, not a coupon IRR solver, and
/// the bounded delta follows the option decomposition rather than the max branch.
pub fn evaluate_puttable_convertible_hard_vs_soft_put_floor(
    spec: &DeSpiegeleerPuttableConvertibleFloorSpec,
) -> Result<DeSpiegeleerPuttableConvertibleFloorReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidParameter(
            "invalid De Spiegeleer puttable convertible floor specification".into(),
        )
    };
    let valid = [
        spec.spot_price,
        spec.par_value,
        spec.conversion_ratio,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.put_date_years,
        spec.put_strike_price,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.soft_put_vwap_window_years,
        spec.soft_put_liquidation_slippage,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.par_value > 0.0
        && spec.conversion_ratio > 0.0
        && spec.put_strike_price > 0.0
        && (0.0..=0.30).contains(&spec.annual_coupon_rate)
        && (0.50..=30.0).contains(&spec.maturity_years)
        && spec.put_date_years >= 0.10
        && spec.put_date_years < spec.maturity_years
        && (-0.05..=0.25).contains(&spec.risk_free_rate)
        && (0.0005..=0.35).contains(&spec.credit_spread)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.05..=1.50).contains(&spec.equity_volatility)
        && (0.0..=0.25).contains(&spec.soft_put_vwap_window_years)
        && (0.0..=0.25).contains(&spec.soft_put_liquidation_slippage);
    if !valid {
        return Err(invalid());
    }
    let y = spec.risk_free_rate + spec.credit_spread;
    let annuity = |rate: f64, tau: f64| {
        let x = rate * tau;
        if x.abs() < 1e-3 {
            tau * (1.0 - x / 2.0 + x * x / 6.0 - x * x * x / 24.0 + x * x * x * x / 120.0)
        } else {
            -(-x).exp_m1() / rate
        }
    };
    let maturity_straight_bond_floor =
        spec.par_value * spec.annual_coupon_rate * annuity(y, spec.maturity_years)
            + spec.par_value * (-y * spec.maturity_years).exp();
    let put_date_bond_floor =
        spec.par_value * spec.annual_coupon_rate * annuity(y, spec.put_date_years)
            + spec.put_strike_price * (-y * spec.put_date_years).exp();
    let effective_put_protected_bond_floor = maturity_straight_bond_floor.max(put_date_bond_floor);
    let credit_shortening_floor_uplift =
        (put_date_bond_floor - maturity_straight_bond_floor).max(0.0);
    let fwd_parity_t = spec.conversion_ratio
        * spec.spot_price
        * (-spec.dividend_yield * spec.maturity_years).exp();
    let fwd_parity_tp = spec.conversion_ratio
        * spec.spot_price
        * (-spec.dividend_yield * spec.put_date_years).exp();
    let k_put_pv = spec.put_strike_price * (-y * spec.put_date_years).exp();
    if ![
        maturity_straight_bond_floor,
        put_date_bond_floor,
        fwd_parity_t,
        fwd_parity_tp,
        k_put_pv,
    ]
    .iter()
    .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let v_t = spec.equity_volatility * spec.maturity_years.sqrt();
    let log_ratio_t = brc_log_price_ratio(fwd_parity_t, maturity_straight_bond_floor);
    let d1_t = (log_ratio_t + 0.5 * v_t * v_t) / v_t;
    let d2_t = d1_t - v_t;
    let call_t =
        (fwd_parity_t * norm_cdf(d1_t) - maturity_straight_bond_floor * norm_cdf(d2_t)).max(0.0);
    let non_puttable_convertible_value = maturity_straight_bond_floor + call_t;
    let v_p = spec.equity_volatility * spec.put_date_years.sqrt();
    let log_ratio_p = brc_log_price_ratio(fwd_parity_tp, k_put_pv);
    let d1_p = (log_ratio_p + 0.5 * v_p * v_p) / v_p;
    let d2_p = d1_p - v_p;
    let embedded_put_option_value =
        (k_put_pv * norm_cdf(-d2_p) - fwd_parity_tp * norm_cdf(-d1_p)).max(0.0);
    let total_put_protection = credit_shortening_floor_uplift.max(embedded_put_option_value);
    let hard_put_convertible_value = non_puttable_convertible_value + total_put_protection;
    let vwap_haircut_factor = (spec.soft_put_liquidation_slippage
        - (1.0 - spec.soft_put_liquidation_slippage)
            * (-0.5 * spec.equity_volatility * (spec.soft_put_vwap_window_years / 3.0).sqrt())
                .exp_m1())
    .clamp(0.0, 1.0);
    let soft_put_settlement_haircut = total_put_protection * vwap_haircut_factor;
    let soft_put_convertible_value = (hard_put_convertible_value - soft_put_settlement_haircut)
        .max(non_puttable_convertible_value);
    let put_total_cash =
        spec.put_strike_price + spec.annual_coupon_rate * spec.par_value * spec.put_date_years;
    if ![put_total_cash, hard_put_convertible_value]
        .iter()
        .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let continuous_yield_to_put =
        brc_log_price_ratio(put_total_cash, hard_put_convertible_value) / spec.put_date_years;
    let max_delta = spec.conversion_ratio * (-spec.dividend_yield * spec.maturity_years).exp();
    let raw_delta = max_delta * norm_cdf(d1_t)
        - spec.conversion_ratio
            * (-spec.dividend_yield * spec.put_date_years).exp()
            * norm_cdf(-d1_p);
    let hard_put_effective_delta = raw_delta.clamp(0.0, max_delta);
    let report = DeSpiegeleerPuttableConvertibleFloorReport {
        maturity_straight_bond_floor,
        put_date_bond_floor,
        effective_put_protected_bond_floor,
        credit_shortening_floor_uplift,
        embedded_put_option_value,
        non_puttable_convertible_value,
        hard_put_convertible_value,
        soft_put_settlement_haircut,
        soft_put_convertible_value,
        continuous_yield_to_put,
        hard_put_effective_delta,
    };
    if [
        report.maturity_straight_bond_floor,
        report.put_date_bond_floor,
        report.effective_put_protected_bond_floor,
        report.credit_shortening_floor_uplift,
        report.embedded_put_option_value,
        report.non_puttable_convertible_value,
        report.hard_put_convertible_value,
        report.soft_put_settlement_haircut,
        report.soft_put_convertible_value,
        report.continuous_yield_to_put,
        report.hard_put_effective_delta,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.maturity_straight_bond_floor < f64::MIN_POSITIVE
        || report.put_date_bond_floor < f64::MIN_POSITIVE
        || report.effective_put_protected_bond_floor < f64::MIN_POSITIVE
        || report.non_puttable_convertible_value < f64::MIN_POSITIVE
        || report.hard_put_convertible_value < f64::MIN_POSITIVE
        || report.soft_put_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Continuous-dividend floor-plus-option comparison of cash pass-through and
/// threshold conversion-ratio protection, with a voluntary-conversion proxy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerDividendPassThroughConvertibleSpec {
    pub par_value: f64,
    pub base_conversion_ratio: f64,
    pub spot_price: f64,
    pub maturity_years: f64,
    pub coupon_rate: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub dividend_threshold_yield: f64,
    pub equity_volatility: f64,
}

/// European protection values and sensitivities, plus an unprotected American
/// uplift. Dividend sensitivities hold the threshold fixed (right-sided at equality).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerDividendPassThroughConvertibleReport {
    pub risky_straight_bond_floor: f64,
    pub unprotected_european_convertible_value: f64,
    pub voluntary_early_conversion_critical_spot: f64,
    pub unprotected_american_early_conversion_uplift: f64,
    pub unprotected_american_convertible_value: f64,
    pub ratcheted_conversion_ratio: f64,
    pub ratio_ratchet_convertible_value: f64,
    pub dividend_pass_through_coupon_pv: f64,
    pub dividend_pass_through_convertible_value: f64,
    pub ratchet_over_pass_through_value_spread: f64,
    pub unprotected_dividend_rho_per_1pct: f64,
    pub ratio_ratchet_dividend_rho_per_1pct: f64,
    pub pass_through_dividend_rho_per_1pct: f64,
    pub unprotected_equity_delta: f64,
    pub ratio_ratchet_equity_delta: f64,
    pub pass_through_equity_delta: f64,
}

/// Evaluate the supplied De Spiegeleer/Schoutens and Connolly-inspired proxy.
/// The BAW boundary is an approximation, not a discrete ex-dividend exercise
/// solver; the European strike is the risky floor divided by the base ratio.
pub fn evaluate_dividend_pass_through_vs_ratchet_convertible(
    spec: &DeSpiegeleerDividendPassThroughConvertibleSpec,
) -> Result<DeSpiegeleerDividendPassThroughConvertibleReport, InstrumentError> {
    fn annuity_and_deriv(rate: f64, t: f64) -> (f64, f64) {
        let x = rate * t;
        if x.abs() < 1e-3 {
            (
                t * (1.0 - x / 2.0 + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0),
                -t * t * (0.5 - x / 3.0 + x * x / 8.0 - x.powi(3) / 30.0),
            )
        } else {
            let a = -(-x).exp_m1() / rate;
            (a, (t * (-x).exp() - a) / rate)
        }
    }
    let invalid = || {
        InstrumentError::InvalidParameter(
            "invalid De Spiegeleer dividend pass-through convertible specification".into(),
        )
    };
    let valid = [
        spec.par_value,
        spec.base_conversion_ratio,
        spec.spot_price,
        spec.maturity_years,
        spec.coupon_rate,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.dividend_threshold_yield,
        spec.equity_volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.par_value > 0.0
        && spec.base_conversion_ratio > 0.0
        && spec.spot_price > 0.0
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 50.0
        && (0.0..=0.50).contains(&spec.coupon_rate)
        && spec.risk_free_rate > -0.10
        && spec.risk_free_rate <= 0.50
        && (0.0..=1.0).contains(&spec.credit_spread)
        && spec.risk_free_rate + spec.credit_spread > -0.05
        && spec.dividend_yield > 0.0
        && spec.dividend_yield <= 0.50
        && spec.dividend_threshold_yield >= 0.0
        && spec.dividend_threshold_yield <= spec.dividend_yield
        && spec.equity_volatility > 0.0
        && spec.equity_volatility <= 5.0;
    if !valid {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let y = spec.risk_free_rate + spec.credit_spread;
    let (a_y, _) = annuity_and_deriv(y, t);
    let risky_straight_bond_floor =
        spec.coupon_rate * spec.par_value * a_y + spec.par_value * (-y * t).exp();
    let k_eff = risky_straight_bond_floor / spec.base_conversion_ratio;
    if !risky_straight_bond_floor.is_finite()
        || !k_eff.is_finite()
        || risky_straight_bond_floor < f64::MIN_POSITIVE
        || k_eff < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    let v = spec.equity_volatility * t.sqrt();
    let df_r = (-spec.risk_free_rate * t).exp();
    let df_q = (-spec.dividend_yield * t).exp();
    let d1_q = (brc_log_price_ratio(spec.spot_price, k_eff)
        + (spec.risk_free_rate - spec.dividend_yield
            + 0.5 * spec.equity_volatility * spec.equity_volatility)
            * t)
        / v;
    let d2_q = d1_q - v;
    let w_q = (spec.base_conversion_ratio
        * (spec.spot_price * df_q * norm_cdf(d1_q) - k_eff * df_r * norm_cdf(d2_q)))
    .max(0.0);
    let unprotected_european_convertible_value = risky_straight_bond_floor + w_q;
    let unprotected_equity_delta = spec.base_conversion_ratio * df_q * norm_cdf(d1_q);
    let unprotected_dividend_rho_per_1pct = -0.01 * t * spec.spot_price * unprotected_equity_delta;

    let r_eff = spec.risk_free_rate.max(1e-4);
    let sigma_sq = spec.equity_volatility * spec.equity_volatility;
    let m_baw = 2.0 * r_eff / sigma_sq;
    let n_baw = 2.0 * (r_eff - spec.dividend_yield) / sigma_sq;
    let k_baw = -(-r_eff * t).exp_m1();
    let gamma_2 = 0.5
        * (-(n_baw - 1.0) + ((n_baw - 1.0).powi(2) + 4.0 * m_baw / k_baw.max(1e-12)).sqrt())
            .max(1.0 + 1e-6);
    let s_inf = k_eff / (1.0 - 1.0 / gamma_2);
    let h_2 = -((r_eff - spec.dividend_yield) * t + 2.0 * v)
        * (k_eff / (s_inf - k_eff).max(f64::MIN_POSITIVE));
    let s_baw = k_eff + (s_inf - k_eff) * -h_2.min(0.0).exp_m1();
    let s_income =
        (spec.coupon_rate * spec.par_value) / (spec.dividend_yield * spec.base_conversion_ratio);
    let voluntary_early_conversion_critical_spot = s_baw.max(s_income).max(k_eff * 1.0001);
    let d1_crit = (brc_log_price_ratio(voluntary_early_conversion_critical_spot, k_eff)
        + (spec.risk_free_rate - spec.dividend_yield
            + 0.5 * spec.equity_volatility * spec.equity_volatility)
            * t)
        / v;
    let a_2 = (spec.base_conversion_ratio * voluntary_early_conversion_critical_spot / gamma_2)
        * (1.0 - df_q * norm_cdf(d1_crit)).max(0.0);
    let unprotected_american_early_conversion_uplift =
        if spec.spot_price < voluntary_early_conversion_critical_spot {
            a_2 * (gamma_2
                * brc_log_price_ratio(spec.spot_price, voluntary_early_conversion_critical_spot))
            .exp()
        } else {
            (spec.base_conversion_ratio * spec.spot_price - unprotected_european_convertible_value)
                .max(0.0)
        };
    let unprotected_american_convertible_value =
        unprotected_european_convertible_value + unprotected_american_early_conversion_uplift;

    let q_ex = (spec.dividend_yield - spec.dividend_threshold_yield).max(0.0);
    let ratcheted_conversion_ratio = spec.base_conversion_ratio * (q_ex * t).exp();
    let df_q_thresh = (-spec.dividend_threshold_yield * t).exp();
    let d1_rat = (brc_log_price_ratio(spec.spot_price, k_eff)
        + (spec.risk_free_rate - spec.dividend_threshold_yield
            + 0.5 * spec.equity_volatility * spec.equity_volatility)
            * t)
        / v;
    let d2_rat = d1_rat - v;
    let w_rat = (spec.base_conversion_ratio
        * (spec.spot_price * df_q_thresh * norm_cdf(d1_rat) - k_eff * df_r * norm_cdf(d2_rat)))
    .max(0.0);
    let ratio_ratchet_convertible_value = risky_straight_bond_floor + w_rat;
    let ratio_ratchet_equity_delta = spec.base_conversion_ratio * df_q_thresh * norm_cdf(d1_rat);
    let ratio_ratchet_dividend_rho_per_1pct = 0.0;

    let (a_qs, da_qs_dq) = annuity_and_deriv(spec.dividend_yield + spec.credit_spread, t);
    let dividend_pass_through_coupon_pv =
        q_ex * spec.base_conversion_ratio * spec.spot_price * a_qs;
    let dividend_pass_through_convertible_value =
        unprotected_european_convertible_value + dividend_pass_through_coupon_pv;
    let ratchet_over_pass_through_value_spread =
        ratio_ratchet_convertible_value - dividend_pass_through_convertible_value;
    let pass_through_equity_delta =
        unprotected_equity_delta + q_ex * spec.base_conversion_ratio * a_qs;
    let pass_through_dividend_rho_per_1pct = unprotected_dividend_rho_per_1pct
        + 0.01 * spec.base_conversion_ratio * spec.spot_price * (a_qs + q_ex * da_qs_dq);
    let report = DeSpiegeleerDividendPassThroughConvertibleReport {
        risky_straight_bond_floor,
        unprotected_european_convertible_value,
        voluntary_early_conversion_critical_spot,
        unprotected_american_early_conversion_uplift,
        unprotected_american_convertible_value,
        ratcheted_conversion_ratio,
        ratio_ratchet_convertible_value,
        dividend_pass_through_coupon_pv,
        dividend_pass_through_convertible_value,
        ratchet_over_pass_through_value_spread,
        unprotected_dividend_rho_per_1pct,
        ratio_ratchet_dividend_rho_per_1pct,
        pass_through_dividend_rho_per_1pct,
        unprotected_equity_delta,
        ratio_ratchet_equity_delta,
        pass_through_equity_delta,
    };
    if [
        report.risky_straight_bond_floor,
        report.unprotected_european_convertible_value,
        report.voluntary_early_conversion_critical_spot,
        report.unprotected_american_early_conversion_uplift,
        report.unprotected_american_convertible_value,
        report.ratcheted_conversion_ratio,
        report.ratio_ratchet_convertible_value,
        report.dividend_pass_through_coupon_pv,
        report.dividend_pass_through_convertible_value,
        report.ratchet_over_pass_through_value_spread,
        report.unprotected_dividend_rho_per_1pct,
        report.ratio_ratchet_dividend_rho_per_1pct,
        report.pass_through_dividend_rho_per_1pct,
        report.unprotected_equity_delta,
        report.ratio_ratchet_equity_delta,
        report.pass_through_equity_delta,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || unprotected_european_convertible_value < f64::MIN_POSITIVE
        || ratio_ratchet_convertible_value < f64::MIN_POSITIVE
        || dividend_pass_through_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Continuous-coupon and conditional-equity proxy for a KPI-linked convertible.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerSustainabilityKpiConvertibleSpec {
    pub face_value: f64,
    pub base_coupon_rate: f64,
    pub kpi_miss_step_up_coupon_rate: f64,
    pub maturity_years: f64,
    pub kpi_observation_years: f64,
    pub spot_price: f64,
    pub base_conversion_ratio: f64,
    pub kpi_miss_bonus_conversion_ratio: f64,
    pub current_kpi_index: f64,
    pub target_kpi_threshold: f64,
    pub kpi_drift_rate: f64,
    pub kpi_volatility: f64,
    pub equity_kpi_correlation: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
    pub dividend_yield: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerSustainabilityKpiConvertibleReport {
    pub base_conversion_parity: f64,
    pub base_risky_straight_bond_floor: f64,
    pub base_convertible_option_value: f64,
    pub base_convertible_fair_value: f64,
    pub kpi_distance_to_target_z: f64,
    pub kpi_miss_probability: f64,
    pub step_up_coupon_present_value: f64,
    pub uncorrelated_kpi_ratchet_option_value: f64,
    pub correlated_kpi_ratchet_option_value: f64,
    pub correlation_valuation_adjustment: f64,
    pub total_kpi_penalty_protection_value: f64,
    pub slcb_theoretical_fair_value: f64,
    pub implied_issuer_greenium_spread_bps: f64,
    pub slcb_equity_delta: f64,
    pub slcb_kpi_sensitivity_delta: f64,
}

/// Evaluate the supplied KPI miss coupon and correlated conversion-ratchet proxy.
pub fn evaluate_sustainability_kpi_step_up_convertible(
    spec: &DeSpiegeleerSustainabilityKpiConvertibleSpec,
) -> Result<DeSpiegeleerSustainabilityKpiConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidParameter(
            "invalid De Spiegeleer sustainability KPI convertible specification".into(),
        )
    };
    let valid = [
        spec.face_value,
        spec.base_coupon_rate,
        spec.kpi_miss_step_up_coupon_rate,
        spec.maturity_years,
        spec.kpi_observation_years,
        spec.spot_price,
        spec.base_conversion_ratio,
        spec.kpi_miss_bonus_conversion_ratio,
        spec.current_kpi_index,
        spec.target_kpi_threshold,
        spec.kpi_drift_rate,
        spec.kpi_volatility,
        spec.equity_kpi_correlation,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.equity_volatility,
        spec.dividend_yield,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.face_value > 0.0
        && (0.0..=0.50).contains(&spec.base_coupon_rate)
        && (0.0..=0.25).contains(&spec.kpi_miss_step_up_coupon_rate)
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 50.0
        && spec.kpi_observation_years > 0.0
        && spec.kpi_observation_years <= spec.maturity_years
        && spec.spot_price > 0.0
        && spec.base_conversion_ratio > 0.0
        && spec.kpi_miss_bonus_conversion_ratio >= 0.0
        && (spec.kpi_miss_step_up_coupon_rate > 0.0 || spec.kpi_miss_bonus_conversion_ratio > 0.0)
        && spec.current_kpi_index > 0.0
        && spec.target_kpi_threshold > 0.0
        && spec.kpi_drift_rate > -0.50
        && spec.kpi_drift_rate <= 0.50
        && spec.kpi_volatility > 0.0
        && spec.kpi_volatility <= 5.0
        && (-0.999..=0.999).contains(&spec.equity_kpi_correlation)
        && spec.risk_free_rate > -0.10
        && spec.risk_free_rate <= 0.50
        && (0.0..=1.0).contains(&spec.credit_spread)
        && spec.risk_free_rate + spec.credit_spread > -0.05
        && spec.equity_volatility > 0.0
        && spec.equity_volatility <= 5.0
        && (0.0..=0.50).contains(&spec.dividend_yield);
    if !valid {
        return Err(invalid());
    }
    let base_conversion_parity = spec.base_conversion_ratio * spec.spot_price;
    let y_risky = spec.risk_free_rate + spec.credit_spread;
    let a_full = cont_annuity(y_risky, spec.maturity_years);
    let base_risky_straight_bond_floor = spec.base_coupon_rate * spec.face_value * a_full
        + spec.face_value * (-y_risky * spec.maturity_years).exp();
    let k_eff = base_risky_straight_bond_floor / spec.base_conversion_ratio;
    if ![
        base_conversion_parity,
        base_risky_straight_bond_floor,
        a_full,
        k_eff,
    ]
    .iter()
    .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let v_s = spec.equity_volatility * spec.maturity_years.sqrt();
    let d1 = (brc_log_price_ratio(spec.spot_price, k_eff)
        + (spec.risk_free_rate - spec.dividend_yield
            + 0.5 * spec.equity_volatility * spec.equity_volatility)
            * spec.maturity_years)
        / v_s;
    let d2 = d1 - v_s;
    let df_q = (-spec.dividend_yield * spec.maturity_years).exp();
    let df_r = (-spec.risk_free_rate * spec.maturity_years).exp();
    let unit_call_uncorr =
        (spec.spot_price * df_q * norm_cdf(d1) - k_eff * df_r * norm_cdf(d2)).max(0.0);
    let base_convertible_option_value = spec.base_conversion_ratio * unit_call_uncorr;
    let base_convertible_fair_value =
        base_risky_straight_bond_floor + base_convertible_option_value;
    let v_kpi = spec.kpi_volatility * spec.kpi_observation_years.sqrt();
    let kpi_distance_to_target_z =
        (brc_log_price_ratio(spec.current_kpi_index, spec.target_kpi_threshold)
            + (spec.kpi_drift_rate - 0.5 * spec.kpi_volatility * spec.kpi_volatility)
                * spec.kpi_observation_years)
            / v_kpi;
    let kpi_miss_probability = norm_cdf(-kpi_distance_to_target_z);
    let a_post = (-y_risky * spec.kpi_observation_years).exp()
        * cont_annuity(y_risky, spec.maturity_years - spec.kpi_observation_years);
    let step_up_coupon_present_value =
        kpi_miss_probability * spec.kpi_miss_step_up_coupon_rate * spec.face_value * a_post;
    let uncorrelated_kpi_ratchet_option_value =
        kpi_miss_probability * spec.kpi_miss_bonus_conversion_ratio * unit_call_uncorr;
    let rho_eff =
        spec.equity_kpi_correlation * (spec.kpi_observation_years / spec.maturity_years).sqrt();
    let z_neg = -kpi_distance_to_target_z;
    let lambda_miss = if z_neg < -8.0 {
        z_neg - 1.0 / z_neg
    } else {
        -norm_pdf(z_neg) / kpi_miss_probability.max(1e-15)
    };
    let log_shift =
        (rho_eff * v_s * lambda_miss - 0.5 * rho_eff * rho_eff * v_s * v_s).clamp(-50.0, 50.0);
    let s_cond_factor = log_shift.exp();
    let s_cond = spec.spot_price * s_cond_factor;
    let d1_cond = d1 + rho_eff * lambda_miss;
    let d2_cond = d2 + rho_eff * lambda_miss;
    let unit_call_cond =
        (s_cond * df_q * norm_cdf(d1_cond) - k_eff * df_r * norm_cdf(d2_cond)).max(0.0);
    let correlated_kpi_ratchet_option_value =
        kpi_miss_probability * spec.kpi_miss_bonus_conversion_ratio * unit_call_cond;
    let correlation_valuation_adjustment =
        correlated_kpi_ratchet_option_value - uncorrelated_kpi_ratchet_option_value;
    let total_kpi_penalty_protection_value =
        step_up_coupon_present_value + correlated_kpi_ratchet_option_value;
    let slcb_theoretical_fair_value =
        base_convertible_fair_value + total_kpi_penalty_protection_value;
    let implied_issuer_greenium_spread_bps =
        1e4 * total_kpi_penalty_protection_value / (a_full * spec.face_value);
    let slcb_equity_delta = spec.base_conversion_ratio * df_q * norm_cdf(d1)
        + kpi_miss_probability
            * spec.kpi_miss_bonus_conversion_ratio
            * s_cond_factor
            * df_q
            * norm_cdf(d1_cond);
    let slcb_kpi_sensitivity_delta = -(norm_pdf(z_neg) / (spec.current_kpi_index * v_kpi))
        * (spec.kpi_miss_step_up_coupon_rate * spec.face_value * a_post
            + spec.kpi_miss_bonus_conversion_ratio * unit_call_cond);
    let report = DeSpiegeleerSustainabilityKpiConvertibleReport {
        base_conversion_parity,
        base_risky_straight_bond_floor,
        base_convertible_option_value,
        base_convertible_fair_value,
        kpi_distance_to_target_z,
        kpi_miss_probability,
        step_up_coupon_present_value,
        uncorrelated_kpi_ratchet_option_value,
        correlated_kpi_ratchet_option_value,
        correlation_valuation_adjustment,
        total_kpi_penalty_protection_value,
        slcb_theoretical_fair_value,
        implied_issuer_greenium_spread_bps,
        slcb_equity_delta,
        slcb_kpi_sensitivity_delta,
    };
    if ![
        report.base_conversion_parity,
        report.base_risky_straight_bond_floor,
        report.base_convertible_option_value,
        report.base_convertible_fair_value,
        report.kpi_distance_to_target_z,
        report.kpi_miss_probability,
        report.step_up_coupon_present_value,
        report.uncorrelated_kpi_ratchet_option_value,
        report.correlated_kpi_ratchet_option_value,
        report.correlation_valuation_adjustment,
        report.total_kpi_penalty_protection_value,
        report.slcb_theoretical_fair_value,
        report.implied_issuer_greenium_spread_bps,
        report.slcb_equity_delta,
        report.slcb_kpi_sensitivity_delta,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Dual-currency convertible with a supplied inverse-FX reset corridor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NelkenDualCurrencyFxResetConvertibleSpec {
    pub bond_par_principal_ccy_a: f64,
    pub annual_coupon_rate_ccy_a: f64,
    pub maturity_years: f64,
    pub initial_conversion_ratio: f64,
    pub equity_spot_ccy_b: f64,
    pub fx_spot_ccy_a_per_ccy_b: f64,
    pub fx_reset_floor_multiplier: f64,
    pub fx_reset_cap_multiplier: f64,
    pub domestic_rate_ccy_a: f64,
    pub foreign_rate_ccy_b: f64,
    pub dividend_yield_ccy_b: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
    pub fx_volatility: f64,
    pub equity_fx_correlation: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NelkenDualCurrencyFxResetConvertibleReport {
    pub straight_bond_floor_ccy_a: f64,
    pub unreset_composite_parity_ccy_a: f64,
    pub fx_reset_effective_conversion_ratio: f64,
    pub fx_corridor_width_ratio: f64,
    pub composite_total_volatility: f64,
    pub quanto_drift_adjustment: f64,
    pub unreset_composite_cb_value_ccy_a: f64,
    pub full_fx_reset_quanto_cb_value_ccy_a: f64,
    pub corridor_fx_reset_cb_value_ccy_a: f64,
    pub fx_reset_protection_premium_ccy_a: f64,
    pub equity_delta_ccy_a_per_ccy_b: f64,
    pub fx_delta_ccy_a_per_unit_fx: f64,
}

/// Evaluate the supplied composite/quanto corridor blend and delta proxies.
/// This is not an exact joint-diffusion price or a finite-difference Greek model.
pub fn evaluate_dual_currency_fx_reset_convertible(
    spec: &NelkenDualCurrencyFxResetConvertibleSpec,
) -> Result<NelkenDualCurrencyFxResetConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid Nelken dual-currency FX-reset convertible specification".to_string(),
        )
    };
    let valid = [
        spec.bond_par_principal_ccy_a,
        spec.annual_coupon_rate_ccy_a,
        spec.maturity_years,
        spec.initial_conversion_ratio,
        spec.equity_spot_ccy_b,
        spec.fx_spot_ccy_a_per_ccy_b,
        spec.fx_reset_floor_multiplier,
        spec.fx_reset_cap_multiplier,
        spec.domestic_rate_ccy_a,
        spec.foreign_rate_ccy_b,
        spec.dividend_yield_ccy_b,
        spec.credit_spread,
        spec.equity_volatility,
        spec.fx_volatility,
        spec.equity_fx_correlation,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.bond_par_principal_ccy_a > 0.0
        && (0.0..=1.0).contains(&spec.annual_coupon_rate_ccy_a)
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 100.0
        && spec.initial_conversion_ratio > 0.0
        && spec.equity_spot_ccy_b > 0.0
        && spec.fx_spot_ccy_a_per_ccy_b > 0.0
        && spec.fx_reset_floor_multiplier > 0.0
        && spec.fx_reset_floor_multiplier <= 1.0
        && (1.0..=5.0).contains(&spec.fx_reset_cap_multiplier)
        && spec.fx_reset_floor_multiplier <= spec.fx_reset_cap_multiplier
        && spec.domestic_rate_ccy_a.abs() <= 1.0
        && spec.foreign_rate_ccy_b.abs() <= 1.0
        && (0.0..=1.0).contains(&spec.dividend_yield_ccy_b)
        && (0.0..=1.0).contains(&spec.credit_spread)
        && spec.equity_volatility > 0.0
        && spec.equity_volatility <= 5.0
        && spec.fx_volatility > 0.0
        && spec.fx_volatility <= 5.0
        && spec.equity_fx_correlation > -1.0
        && spec.equity_fx_correlation < 1.0;
    if !valid {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let y_a = spec.domestic_rate_ccy_a + spec.credit_spread;
    let x = y_a * t;
    let annuity_a = cont_annuity(y_a, t);
    let straight_bond_floor_ccy_a = spec.bond_par_principal_ccy_a * (-x).exp()
        + spec.annual_coupon_rate_ccy_a * spec.bond_par_principal_ccy_a * annuity_a;
    let unreset_composite_parity_ccy_a =
        spec.initial_conversion_ratio * spec.equity_spot_ccy_b * spec.fx_spot_ccy_a_per_ccy_b;
    let composite_variance = (spec.equity_volatility * spec.equity_volatility
        + spec.fx_volatility * spec.fx_volatility
        + 2.0 * spec.equity_fx_correlation * spec.equity_volatility * spec.fx_volatility)
        .max(1e-16);
    let composite_total_volatility = composite_variance.sqrt();
    let quanto_drift_adjustment =
        -spec.equity_fx_correlation * spec.equity_volatility * spec.fx_volatility;
    let df_r_a = (-spec.domestic_rate_ccy_a * t).exp();
    let f_comp = unreset_composite_parity_ccy_a
        * ((spec.domestic_rate_ccy_a - spec.dividend_yield_ccy_b) * t).exp();
    let sigma_comp_sqrt_t = (composite_total_volatility * t.sqrt()).max(1e-12);
    let d1_comp = (brc_log_price_ratio(f_comp, straight_bond_floor_ccy_a)
        + 0.5 * composite_variance * t)
        / sigma_comp_sqrt_t;
    let d2_comp = d1_comp - sigma_comp_sqrt_t;
    let w_comp = (df_r_a
        * (f_comp * ql_math::norm_cdf(d1_comp)
            - straight_bond_floor_ccy_a * ql_math::norm_cdf(d2_comp)))
    .max(0.0);
    let unreset_composite_cb_value_ccy_a = straight_bond_floor_ccy_a + w_comp;
    let f_quanto = unreset_composite_parity_ccy_a
        * ((spec.foreign_rate_ccy_b - spec.dividend_yield_ccy_b + quanto_drift_adjustment) * t)
            .exp();
    let sigma_s_sqrt_t = (spec.equity_volatility * t.sqrt()).max(1e-12);
    let d1_q = (brc_log_price_ratio(f_quanto, straight_bond_floor_ccy_a)
        + 0.5 * spec.equity_volatility * spec.equity_volatility * t)
        / sigma_s_sqrt_t;
    let d2_q = d1_q - sigma_s_sqrt_t;
    let w_quanto = (df_r_a
        * (f_quanto * ql_math::norm_cdf(d1_q)
            - straight_bond_floor_ccy_a * ql_math::norm_cdf(d2_q)))
    .max(0.0);
    let full_fx_reset_quanto_cb_value_ccy_a = straight_bond_floor_ccy_a + w_quanto;
    let fx_corridor_width_ratio = spec.fx_reset_cap_multiplier / spec.fx_reset_floor_multiplier;
    let sigma_x_sqrt_t = (spec.fx_volatility * t.sqrt()).max(1e-12);
    let mu_fx_inv = (spec.foreign_rate_ccy_b
        - spec.domestic_rate_ccy_a
        - 0.5 * spec.fx_volatility * spec.fx_volatility)
        * t;
    let z_cap = (spec.fx_reset_cap_multiplier.ln() - mu_fx_inv) / sigma_x_sqrt_t;
    let z_floor = (spec.fx_reset_floor_multiplier.ln() - mu_fx_inv) / sigma_x_sqrt_t;
    let w_active = (ql_math::norm_cdf(z_cap) - ql_math::norm_cdf(z_floor)).clamp(0.0, 1.0);
    let fwd_fx_inv = ((spec.foreign_rate_ccy_b - spec.domestic_rate_ccy_a) * t).exp();
    let m_eff = (spec.fx_reset_floor_multiplier * ql_math::norm_cdf(z_floor)
        + fwd_fx_inv
            * (ql_math::norm_cdf(z_cap - sigma_x_sqrt_t)
                - ql_math::norm_cdf(z_floor - sigma_x_sqrt_t))
            .max(0.0)
        + spec.fx_reset_cap_multiplier * (1.0 - ql_math::norm_cdf(z_cap)))
    .clamp(spec.fx_reset_floor_multiplier, spec.fx_reset_cap_multiplier);
    let fx_reset_effective_conversion_ratio = spec.initial_conversion_ratio * m_eff;
    let w_corridor = (w_active * w_quanto
        + (1.0 - w_active) * w_comp
        + df_r_a
            * unreset_composite_parity_ccy_a
            * (m_eff - 1.0)
            * ql_math::norm_cdf(d1_comp).max(ql_math::norm_cdf(d1_q)))
    .max(0.0);
    let corridor_fx_reset_cb_value_ccy_a = straight_bond_floor_ccy_a + w_corridor;
    let fx_reset_protection_premium_ccy_a =
        corridor_fx_reset_cb_value_ccy_a - unreset_composite_cb_value_ccy_a;
    let df_q_b = (-spec.dividend_yield_ccy_b * t).exp();
    let quanto_carry =
        ((spec.foreign_rate_ccy_b - spec.domestic_rate_ccy_a + quanto_drift_adjustment) * t).exp();
    let equity_delta_ccy_a_per_ccy_b = fx_reset_effective_conversion_ratio
        * spec.fx_spot_ccy_a_per_ccy_b
        * df_q_b
        * (w_active * quanto_carry * ql_math::norm_cdf(d1_q)
            + (1.0 - w_active) * ql_math::norm_cdf(d1_comp));
    let fx_delta_ccy_a_per_unit_fx = (1.0 - w_active)
        * spec.initial_conversion_ratio
        * spec.equity_spot_ccy_b
        * df_q_b
        * ql_math::norm_cdf(d1_comp);
    let report = NelkenDualCurrencyFxResetConvertibleReport {
        straight_bond_floor_ccy_a,
        unreset_composite_parity_ccy_a,
        fx_reset_effective_conversion_ratio,
        fx_corridor_width_ratio,
        composite_total_volatility,
        quanto_drift_adjustment,
        unreset_composite_cb_value_ccy_a,
        full_fx_reset_quanto_cb_value_ccy_a,
        corridor_fx_reset_cb_value_ccy_a,
        fx_reset_protection_premium_ccy_a,
        equity_delta_ccy_a_per_ccy_b,
        fx_delta_ccy_a_per_unit_fx,
    };
    if ![
        report.straight_bond_floor_ccy_a,
        report.unreset_composite_parity_ccy_a,
        report.fx_reset_effective_conversion_ratio,
        report.fx_corridor_width_ratio,
        report.composite_total_volatility,
        report.quanto_drift_adjustment,
        report.unreset_composite_cb_value_ccy_a,
        report.full_fx_reset_quanto_cb_value_ccy_a,
        report.corridor_fx_reset_cb_value_ccy_a,
        report.fx_reset_protection_premium_ccy_a,
        report.equity_delta_ccy_a_per_ccy_b,
        report.fx_delta_ccy_a_per_unit_fx,
    ]
    .iter()
    .all(|value| value.is_finite())
        || ![
            report.straight_bond_floor_ccy_a,
            report.unreset_composite_parity_ccy_a,
            report.fx_reset_effective_conversion_ratio,
            report.composite_total_volatility,
            report.unreset_composite_cb_value_ccy_a,
            report.full_fx_reset_quanto_cb_value_ccy_a,
            report.corridor_fx_reset_cb_value_ccy_a,
        ]
        .iter()
        .all(|value| *value >= f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Upside contingent-conversion terms (CoCoConv), not a bank-loss absorption trigger.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NelkenContingentConversionThresholdSpec {
    pub par_principal: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub contingent_conversion_trigger_ratio: f64,
    pub path_knock_in_retention_weight: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NelkenContingentConversionThresholdReport {
    pub base_conversion_price: f64,
    pub contingent_trigger_stock_price: f64,
    pub straight_bond_floor: f64,
    pub unrestricted_conversion_option_value: f64,
    pub terminal_gap_conversion_option_value: f64,
    pub first_passage_trigger_probability: f64,
    pub contingent_conversion_option_value: f64,
    pub unrestricted_convertible_value: f64,
    pub contingent_convertible_value: f64,
    pub contingent_conversion_restriction_giveaway: f64,
    pub digital_cliff_shadow_delta: f64,
    pub total_contingent_equity_delta: f64,
    pub pre_trigger_eps_exclusion_probability: f64,
}

/// Nelken / De Spiegeleer upside-threshold floor-plus-gap-option approximation.
/// Path retention blends terminal and unrestricted exercise; the reported delta
/// holds that blend weight fixed, rather than differentiating the hitting probability.
/// EPS exclusion is a trigger-probability proxy, not an accounting determination.
pub fn evaluate_contingent_conversion_upside_threshold_convertible(
    spec: &NelkenContingentConversionThresholdSpec,
) -> Result<NelkenContingentConversionThresholdReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid Nelken contingent-conversion threshold convertible specification".to_string(),
        )
    };
    let finite_inputs = [
        spec.par_principal,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.conversion_ratio,
        spec.spot_price,
        spec.contingent_conversion_trigger_ratio,
        spec.path_knock_in_retention_weight,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.credit_spread,
        spec.equity_volatility,
    ];
    if finite_inputs.iter().any(|value| !value.is_finite())
        || spec.par_principal <= 0.0
        || !(0.0..=1.0).contains(&spec.annual_coupon_rate)
        || spec.maturity_years <= 0.0
        || spec.maturity_years > 100.0
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || !(1.0..=3.0).contains(&spec.contingent_conversion_trigger_ratio)
        || !(0.0..=1.0).contains(&spec.path_knock_in_retention_weight)
        || spec.risk_free_rate.abs() > 1.0
        || !(0.0..=1.0).contains(&spec.dividend_yield)
        || !(0.0..=1.0).contains(&spec.credit_spread)
        || spec.equity_volatility <= 0.0
        || spec.equity_volatility > 5.0
    {
        return Err(invalid());
    }
    let base_conversion_price = spec.par_principal / spec.conversion_ratio;
    let contingent_trigger_stock_price =
        spec.contingent_conversion_trigger_ratio * base_conversion_price;
    let t = spec.maturity_years;
    let y = spec.risk_free_rate + spec.credit_spread;
    let annuity = cont_annuity(y, t);
    let straight_bond_floor = spec.par_principal * (-y * t).exp()
        + spec.annual_coupon_rate * spec.par_principal * annuity;
    let k_floor = straight_bond_floor * (spec.risk_free_rate * t).exp() / spec.conversion_ratio;
    let h_eff = contingent_trigger_stock_price.max(k_floor);
    let sigma_sq = spec.equity_volatility * spec.equity_volatility;
    let sigma_t = spec.equity_volatility * t.sqrt();
    // Do not let max/min operations conceal an unrepresentable strike or width.
    if !k_floor.is_finite() || k_floor <= 0.0 || !h_eff.is_finite() || sigma_t <= 0.0 {
        return Err(invalid());
    }
    let df_r = (-spec.risk_free_rate * t).exp();
    let df_q = (-spec.dividend_yield * t).exp();
    let d1_floor = (brc_log_price_ratio(spec.spot_price, k_floor)
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma_sq) * t)
        / sigma_t;
    let d2_floor = d1_floor - sigma_t;
    let unrestricted_conversion_option_value = spec.conversion_ratio
        * (spec.spot_price * df_q * norm_cdf(d1_floor) - k_floor * df_r * norm_cdf(d2_floor))
            .max(0.0);
    let d1_h = (brc_log_price_ratio(spec.spot_price, h_eff)
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma_sq) * t)
        / sigma_t;
    let d2_h = d1_h - sigma_t;
    let c_h = (spec.spot_price * df_q * norm_cdf(d1_h) - h_eff * df_r * norm_cdf(d2_h)).max(0.0);
    let terminal_gap_conversion_option_value = (spec.conversion_ratio
        * (c_h + (h_eff - k_floor) * df_r * norm_cdf(d2_h)))
    .min(unrestricted_conversion_option_value);
    let mu = spec.risk_free_rate - spec.dividend_yield - 0.5 * sigma_sq;
    let first_passage_trigger_probability = if spec.spot_price >= h_eff {
        1.0
    } else {
        let log_s_over_h = brc_log_price_ratio(spec.spot_price, h_eff);
        let z1 = (log_s_over_h + mu * t) / sigma_t;
        let z2 = (log_s_over_h - mu * t) / sigma_t;
        let refl_exp = 2.0 * mu * brc_log_price_ratio(h_eff, spec.spot_price) / sigma_sq;
        let cdf_z2 = norm_cdf(z2);
        let reflected_term = if cdf_z2 == 0.0 {
            0.0
        } else {
            (refl_exp + cdf_z2.ln()).exp()
        };
        (norm_cdf(z1) + reflected_term).clamp(0.0, 1.0)
    };
    let w_unlock =
        (spec.path_knock_in_retention_weight * first_passage_trigger_probability).clamp(0.0, 1.0);
    let contingent_conversion_option_value = w_unlock * unrestricted_conversion_option_value
        + (1.0 - w_unlock) * terminal_gap_conversion_option_value;
    let unrestricted_convertible_value = straight_bond_floor + unrestricted_conversion_option_value;
    let contingent_convertible_value = straight_bond_floor + contingent_conversion_option_value;
    let contingent_conversion_restriction_giveaway =
        (unrestricted_convertible_value - contingent_convertible_value).max(0.0);
    let digital_cliff_shadow_delta =
        (1.0 - w_unlock) * spec.conversion_ratio * (h_eff - k_floor) * df_r * norm_pdf(d2_h)
            / (spec.spot_price * spec.equity_volatility * t.sqrt());
    let total_contingent_equity_delta =
        w_unlock * spec.conversion_ratio * df_q * norm_cdf(d1_floor)
            + (1.0 - w_unlock) * spec.conversion_ratio * df_q * norm_cdf(d1_h)
            + digital_cliff_shadow_delta;
    let pre_trigger_eps_exclusion_probability = 1.0 - first_passage_trigger_probability;
    let report = NelkenContingentConversionThresholdReport {
        base_conversion_price,
        contingent_trigger_stock_price,
        straight_bond_floor,
        unrestricted_conversion_option_value,
        terminal_gap_conversion_option_value,
        first_passage_trigger_probability,
        contingent_conversion_option_value,
        unrestricted_convertible_value,
        contingent_convertible_value,
        contingent_conversion_restriction_giveaway,
        digital_cliff_shadow_delta,
        total_contingent_equity_delta,
        pre_trigger_eps_exclusion_probability,
    };
    if [
        report.base_conversion_price,
        report.contingent_trigger_stock_price,
        report.straight_bond_floor,
        report.unrestricted_conversion_option_value,
        report.terminal_gap_conversion_option_value,
        report.first_passage_trigger_probability,
        report.contingent_conversion_option_value,
        report.unrestricted_convertible_value,
        report.contingent_convertible_value,
        report.contingent_conversion_restriction_giveaway,
        report.digital_cliff_shadow_delta,
        report.total_contingent_equity_delta,
        report.pre_trigger_eps_exclusion_probability,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || base_conversion_price < f64::MIN_POSITIVE
        || contingent_trigger_stock_price < f64::MIN_POSITIVE
        || straight_bond_floor < f64::MIN_POSITIVE
        || unrestricted_convertible_value < f64::MIN_POSITIVE
        || contingent_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Terminal floating-conversion-price approximation with a supplied hard floor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NelkenFloatingVwapFloorConvertibleSpec {
    pub par_principal: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub initial_conversion_price: f64,
    pub hard_conversion_price_floor: f64,
    pub vwap_conversion_discount_ratio: f64,
    pub spot_price: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
    pub existing_common_shares: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NelkenFloatingVwapFloorConvertibleReport {
    pub straight_bond_floor: f64,
    pub initial_conversion_ratio: f64,
    pub max_floor_locked_conversion_ratio: f64,
    pub effective_vwap_upper_spot_threshold: f64,
    pub effective_vwap_lower_spot_threshold: f64,
    pub fixed_strike_upside_call_value: f64,
    pub vwap_discount_floating_band_value: f64,
    pub floor_lock_downside_truncation_cost: f64,
    pub total_floating_floor_convertible_value: f64,
    pub uncapped_death_spiral_convertible_value: f64,
    pub floor_protection_issuer_savings: f64,
    pub max_floor_locked_ownership_dilution_ratio: f64,
    pub effective_equity_delta: f64,
}

/// Evaluate the supplied Nelken / Calamos floor-locked terminal-spot decomposition.
/// VWAP is proxied by terminal spot, not by a simulated averaging path. The reported
/// equity delta is the specified call-plus-put-spread exposure, not the derivative
/// of the clipped digital-minus-put-spread value in every regime.
pub fn evaluate_floating_vwap_floor_convertible(
    spec: &NelkenFloatingVwapFloorConvertibleSpec,
) -> Result<NelkenFloatingVwapFloorConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid Nelken floating-VWAP floor convertible specification".to_string(),
        )
    };
    if [
        spec.par_principal,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.initial_conversion_price,
        spec.hard_conversion_price_floor,
        spec.vwap_conversion_discount_ratio,
        spec.spot_price,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.credit_spread,
        spec.equity_volatility,
        spec.existing_common_shares,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.par_principal <= 0.0
        || !(0.0..=1.0).contains(&spec.annual_coupon_rate)
        || spec.maturity_years <= 0.0
        || spec.maturity_years > 100.0
        || spec.initial_conversion_price <= 0.0
        || spec.hard_conversion_price_floor <= 0.0
        || spec.hard_conversion_price_floor >= spec.initial_conversion_price
        || spec.vwap_conversion_discount_ratio <= 0.0
        || spec.vwap_conversion_discount_ratio >= 0.80
        || spec.spot_price <= 0.0
        || spec.risk_free_rate.abs() > 1.0
        || !(0.0..=1.0).contains(&spec.dividend_yield)
        || !(0.0..=1.0).contains(&spec.credit_spread)
        || spec.equity_volatility <= 0.0
        || spec.equity_volatility > 5.0
        || spec.existing_common_shares <= 0.0
    {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let y = spec.risk_free_rate + spec.credit_spread;
    let x = y * t;
    let annuity = if x.abs() < 1e-4 {
        t * (1.0 - x / 2.0 + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
    } else {
        -(-x).exp_m1() / y
    };
    let straight_bond_floor = spec.par_principal * (-y * t).exp()
        + spec.annual_coupon_rate * spec.par_principal * annuity;
    let initial_conversion_ratio = spec.par_principal / spec.initial_conversion_price;
    let max_floor_locked_conversion_ratio = spec.par_principal / spec.hard_conversion_price_floor;
    let effective_vwap_upper_spot_threshold =
        spec.initial_conversion_price / (1.0 - spec.vwap_conversion_discount_ratio);
    let effective_vwap_lower_spot_threshold =
        spec.hard_conversion_price_floor / (1.0 - spec.vwap_conversion_discount_ratio);
    let width = spec.equity_volatility * t.sqrt();
    if width <= 0.0 || !width.is_finite() {
        return Err(invalid());
    }
    let d1 = |strike| {
        (brc_log_price_ratio(spec.spot_price, strike)
            + (spec.risk_free_rate - spec.dividend_yield
                + 0.5 * spec.equity_volatility * spec.equity_volatility)
                * t)
            / width
    };
    let upper_d1 = d1(effective_vwap_upper_spot_threshold);
    let lower_d1 = d1(effective_vwap_lower_spot_threshold);
    let floor_d1 = d1(spec.hard_conversion_price_floor);
    let risk_free_discount = (-spec.risk_free_rate * t).exp();
    let dividend_discount = (-spec.dividend_yield * t).exp();
    let upside_call = spec.spot_price * dividend_discount * norm_cdf(upper_d1)
        - effective_vwap_upper_spot_threshold * risk_free_discount * norm_cdf(upper_d1 - width);
    let put = |strike: f64, d1: f64| {
        strike * risk_free_discount * norm_cdf(width - d1)
            - spec.spot_price * dividend_discount * norm_cdf(-d1)
    };
    let lower_put = put(effective_vwap_lower_spot_threshold, lower_d1);
    let floor_put = put(spec.hard_conversion_price_floor, floor_d1);
    let digital_call = risk_free_discount * norm_cdf(floor_d1 - width);
    // Reject non-finite primitives before max can conceal NaN in clipped spreads.
    if [upside_call, lower_put, floor_put, digital_call]
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    let fixed_strike_upside_call_value = initial_conversion_ratio * upside_call;
    let floating_discount_notional_gain = spec.par_principal
        * (spec.vwap_conversion_discount_ratio / (1.0 - spec.vwap_conversion_discount_ratio));
    let vwap_discount_floating_band_value = floating_discount_notional_gain * digital_call;
    let floor_lock_downside_truncation_cost =
        max_floor_locked_conversion_ratio * (lower_put - floor_put).max(0.0);
    let total_floating_floor_convertible_value = straight_bond_floor
        + fixed_strike_upside_call_value
        + (vwap_discount_floating_band_value - floor_lock_downside_truncation_cost).max(0.0);
    let uncapped_death_spiral_convertible_value = straight_bond_floor
        + floating_discount_notional_gain * risk_free_discount
        + fixed_strike_upside_call_value;
    let floor_protection_issuer_savings =
        (uncapped_death_spiral_convertible_value - total_floating_floor_convertible_value).max(0.0);
    let max_floor_locked_ownership_dilution_ratio = max_floor_locked_conversion_ratio
        / (spec.existing_common_shares + max_floor_locked_conversion_ratio);
    let effective_equity_delta = initial_conversion_ratio * dividend_discount * norm_cdf(upper_d1)
        + max_floor_locked_conversion_ratio
            * dividend_discount
            * (norm_cdf(floor_d1) - norm_cdf(lower_d1)).max(0.0);
    let report = NelkenFloatingVwapFloorConvertibleReport {
        straight_bond_floor,
        initial_conversion_ratio,
        max_floor_locked_conversion_ratio,
        effective_vwap_upper_spot_threshold,
        effective_vwap_lower_spot_threshold,
        fixed_strike_upside_call_value,
        vwap_discount_floating_band_value,
        floor_lock_downside_truncation_cost,
        total_floating_floor_convertible_value,
        uncapped_death_spiral_convertible_value,
        floor_protection_issuer_savings,
        max_floor_locked_ownership_dilution_ratio,
        effective_equity_delta,
    };
    if [
        report.straight_bond_floor,
        report.initial_conversion_ratio,
        report.max_floor_locked_conversion_ratio,
        report.effective_vwap_upper_spot_threshold,
        report.effective_vwap_lower_spot_threshold,
        report.fixed_strike_upside_call_value,
        report.vwap_discount_floating_band_value,
        report.floor_lock_downside_truncation_cost,
        report.total_floating_floor_convertible_value,
        report.uncapped_death_spiral_convertible_value,
        report.floor_protection_issuer_savings,
        report.max_floor_locked_ownership_dilution_ratio,
        report.effective_equity_delta,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || straight_bond_floor < f64::MIN_POSITIVE
        || total_floating_floor_convertible_value < f64::MIN_POSITIVE
        || uncapped_death_spiral_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Continuous-coupon convertible with an effective dividend-drag pass-through proxy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalamosDividendBreakEvenConvertibleSpec {
    pub par_principal: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub hard_call_protection_years: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub risk_free_rate: f64,
    pub contractual_threshold_dividend_yield: f64,
    pub actual_stock_dividend_yield: f64,
    pub dividend_pass_through_compensation_ratio: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalamosDividendBreakEvenConvertibleReport {
    pub straight_bond_floor: f64,
    pub conversion_parity: f64,
    pub unprotected_convertible_value: f64,
    pub dividend_protected_convertible_value: f64,
    pub dividend_protection_option_uplift: f64,
    pub conversion_premium_dollar: f64,
    pub conversion_premium_ratio: f64,
    pub annual_dollar_yield_advantage: f64,
    pub simple_dollar_break_even_years: f64,
    pub discounted_carry_break_even_years: f64,
    pub break_even_recovery_within_call_protection: bool,
    pub protected_equity_delta: f64,
}

/// Evaluate the supplied Calamos / Connolly yield-advantage and dividend protection model.
/// Call protection is a recovery-horizon comparison, not an early-exercise model.
/// The discounted horizon uses the specified twice-maturity sentinel at u >= 0.99.
pub fn evaluate_convertible_yield_advantage_and_dividend_pass_through(
    spec: &CalamosDividendBreakEvenConvertibleSpec,
) -> Result<CalamosDividendBreakEvenConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid Calamos dividend break-even convertible specification".to_string(),
        )
    };
    if [
        spec.par_principal,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.hard_call_protection_years,
        spec.conversion_ratio,
        spec.spot_price,
        spec.risk_free_rate,
        spec.contractual_threshold_dividend_yield,
        spec.actual_stock_dividend_yield,
        spec.dividend_pass_through_compensation_ratio,
        spec.credit_spread,
        spec.equity_volatility,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.par_principal <= 0.0
        || spec.annual_coupon_rate <= 0.0
        || spec.annual_coupon_rate > 1.0
        || spec.maturity_years <= 0.0
        || spec.maturity_years > 100.0
        || spec.hard_call_protection_years <= 0.0
        || spec.hard_call_protection_years > spec.maturity_years
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || spec.risk_free_rate.abs() > 1.0
        || !(0.0..=0.50).contains(&spec.contractual_threshold_dividend_yield)
        || spec.actual_stock_dividend_yield < spec.contractual_threshold_dividend_yield
        || spec.actual_stock_dividend_yield > 0.50
        || !(0.0..=1.0).contains(&spec.dividend_pass_through_compensation_ratio)
        || !(0.0..=1.0).contains(&spec.credit_spread)
        || spec.equity_volatility <= 0.0
        || spec.equity_volatility > 5.0
    {
        return Err(invalid());
    }
    let q_eff = spec.actual_stock_dividend_yield
        - spec.dividend_pass_through_compensation_ratio
            * (spec.actual_stock_dividend_yield - spec.contractual_threshold_dividend_yield);
    let conversion_parity = spec.conversion_ratio * spec.spot_price;
    let annual_cb_coupon_dollar = spec.par_principal * spec.annual_coupon_rate;
    let annual_uncompensated_stock_dividend_dollar = conversion_parity * q_eff;
    if annual_cb_coupon_dollar <= annual_uncompensated_stock_dividend_dollar + 1e-9 {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let y = spec.risk_free_rate + spec.credit_spread;
    let x = y * t;
    let annuity = if x.abs() < 1e-4 {
        t * (1.0 - x / 2.0 + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
    } else {
        -(-x).exp_m1() / y
    };
    let straight_bond_floor = spec.par_principal * (-y * t).exp()
        + spec.annual_coupon_rate * spec.par_principal * annuity;
    let effective_strike =
        straight_bond_floor * (spec.risk_free_rate * t).exp() / spec.conversion_ratio;
    let width = spec.equity_volatility * t.sqrt();
    if !effective_strike.is_finite()
        || effective_strike <= 0.0
        || !width.is_finite()
        || width <= 0.0
    {
        return Err(invalid());
    }
    let d1 = |q| {
        (brc_log_price_ratio(spec.spot_price, effective_strike)
            + (spec.risk_free_rate - q + 0.5 * spec.equity_volatility * spec.equity_volatility) * t)
            / width
    };
    let call = |q: f64| {
        let d = d1(q);
        spec.spot_price * (-q * t).exp() * norm_cdf(d)
            - effective_strike * (-spec.risk_free_rate * t).exp() * norm_cdf(d - width)
    };
    let unprotected_convertible_value =
        straight_bond_floor + spec.conversion_ratio * call(spec.actual_stock_dividend_yield);
    let dividend_protected_convertible_value =
        straight_bond_floor + spec.conversion_ratio * call(q_eff);
    let dividend_protection_option_uplift =
        (dividend_protected_convertible_value - unprotected_convertible_value).max(0.0);
    let conversion_premium_dollar =
        (dividend_protected_convertible_value - conversion_parity).max(0.0);
    let conversion_premium_ratio = conversion_premium_dollar / conversion_parity;
    let annual_dollar_yield_advantage =
        annual_cb_coupon_dollar - annual_uncompensated_stock_dividend_dollar;
    let simple_dollar_break_even_years = conversion_premium_dollar / annual_dollar_yield_advantage;
    let discounted_carry_break_even_years = if spec.risk_free_rate.abs() < 1e-6 {
        simple_dollar_break_even_years
    } else {
        let u = spec.risk_free_rate * conversion_premium_dollar / annual_dollar_yield_advantage;
        if u < 0.99 {
            -(-u).ln_1p() / spec.risk_free_rate
        } else {
            spec.maturity_years * 2.0
        }
    };
    let break_even_recovery_within_call_protection =
        discounted_carry_break_even_years <= spec.hard_call_protection_years;
    let protected_equity_delta = spec.conversion_ratio * (-q_eff * t).exp() * norm_cdf(d1(q_eff));
    let report = CalamosDividendBreakEvenConvertibleReport {
        straight_bond_floor,
        conversion_parity,
        unprotected_convertible_value,
        dividend_protected_convertible_value,
        dividend_protection_option_uplift,
        conversion_premium_dollar,
        conversion_premium_ratio,
        annual_dollar_yield_advantage,
        simple_dollar_break_even_years,
        discounted_carry_break_even_years,
        break_even_recovery_within_call_protection,
        protected_equity_delta,
    };
    if [
        report.straight_bond_floor,
        report.conversion_parity,
        report.unprotected_convertible_value,
        report.dividend_protected_convertible_value,
        report.dividend_protection_option_uplift,
        report.conversion_premium_dollar,
        report.conversion_premium_ratio,
        report.annual_dollar_yield_advantage,
        report.simple_dollar_break_even_years,
        report.discounted_carry_break_even_years,
        report.protected_equity_delta,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || straight_bond_floor < f64::MIN_POSITIVE
        || conversion_parity < f64::MIN_POSITIVE
        || unprotected_convertible_value < f64::MIN_POSITIVE
        || dividend_protected_convertible_value < f64::MIN_POSITIVE
        || report.dividend_protected_convertible_value < report.unprotected_convertible_value
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Two-state credit-migration approximation with coupon and conversion protection.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerRatingStepUpRatchetConvertibleSpec {
    pub par_principal: f64,
    pub base_annual_coupon_rate: f64,
    pub downgrade_coupon_step_up_bps: f64,
    pub maturity_years: f64,
    pub base_conversion_ratio: f64,
    pub downgrade_conversion_ratio_ratchet_multiplier: f64,
    pub spot_price: f64,
    pub downgraded_spot_haircut_ratio: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub initial_credit_spread: f64,
    pub downgraded_credit_spread: f64,
    pub downgrade_hazard_intensity: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerRatingStepUpRatchetConvertibleReport {
    pub survival_no_downgrade_probability: f64,
    pub cumulative_downgrade_probability: f64,
    pub no_downgrade_bond_floor: f64,
    pub downgraded_uncompensated_bond_floor: f64,
    pub downgraded_step_up_bond_floor: f64,
    pub coupon_step_up_floor_protection_uplift: f64,
    pub no_downgrade_convertible_value: f64,
    pub downgraded_unprotected_convertible_value: f64,
    pub downgraded_protected_convertible_value: f64,
    pub probability_weighted_unprotected_convertible_value: f64,
    pub probability_weighted_protected_convertible_value: f64,
    pub total_step_up_and_ratchet_clause_value: f64,
    pub probability_weighted_equity_delta: f64,
}

/// Mix full-horizon conditional bond-floor/European-call values with exponential
/// downgrade probabilities. This is not a migration-time cashflow simulation.
pub fn evaluate_rating_downgrade_step_up_ratchet_convertible(
    spec: &DeSpiegeleerRatingStepUpRatchetConvertibleSpec,
) -> Result<DeSpiegeleerRatingStepUpRatchetConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid De Spiegeleer rating step-up ratchet convertible specification".to_string(),
        )
    };
    if [
        spec.par_principal,
        spec.base_annual_coupon_rate,
        spec.downgrade_coupon_step_up_bps,
        spec.maturity_years,
        spec.base_conversion_ratio,
        spec.downgrade_conversion_ratio_ratchet_multiplier,
        spec.spot_price,
        spec.downgraded_spot_haircut_ratio,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.initial_credit_spread,
        spec.downgraded_credit_spread,
        spec.downgrade_hazard_intensity,
        spec.equity_volatility,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.par_principal <= 0.0
        || !(0.0..=1.0).contains(&spec.base_annual_coupon_rate)
        || !(0.0..=2_000.0).contains(&spec.downgrade_coupon_step_up_bps)
        || spec.maturity_years <= 0.0
        || spec.maturity_years > 100.0
        || spec.base_conversion_ratio <= 0.0
        || !(1.0..=3.0).contains(&spec.downgrade_conversion_ratio_ratchet_multiplier)
        || spec.spot_price <= 0.0
        || !(0.0..0.90).contains(&spec.downgraded_spot_haircut_ratio)
        || spec.risk_free_rate.abs() > 1.0
        || !(0.0..=1.0).contains(&spec.dividend_yield)
        || !(0.0..=1.0).contains(&spec.initial_credit_spread)
        || spec.downgraded_credit_spread <= spec.initial_credit_spread
        || spec.downgraded_credit_spread > 1.0
        || spec.downgrade_hazard_intensity <= 0.0
        || spec.downgrade_hazard_intensity > 5.0
        || spec.equity_volatility <= 0.0
        || spec.equity_volatility > 5.0
    {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let survival_no_downgrade_probability = (-spec.downgrade_hazard_intensity * t).exp();
    let cumulative_downgrade_probability = -(-spec.downgrade_hazard_intensity * t).exp_m1();
    let annuity = |y: f64| {
        let x = y * t;
        if x.abs() < 1e-4 {
            t * (1.0 - x / 2.0 + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
        } else {
            -(-x).exp_m1() / y
        }
    };
    let y_0 = spec.risk_free_rate + spec.initial_credit_spread;
    let y_1 = spec.risk_free_rate + spec.downgraded_credit_spread;
    let c_1 = spec.base_annual_coupon_rate + spec.downgrade_coupon_step_up_bps * 1e-4;
    let no_downgrade_bond_floor = spec.par_principal * (-y_0 * t).exp()
        + spec.base_annual_coupon_rate * spec.par_principal * annuity(y_0);
    let downgraded_uncompensated_bond_floor = spec.par_principal * (-y_1 * t).exp()
        + spec.base_annual_coupon_rate * spec.par_principal * annuity(y_1);
    let downgraded_step_up_bond_floor =
        spec.par_principal * (-y_1 * t).exp() + c_1 * spec.par_principal * annuity(y_1);
    if [
        no_downgrade_bond_floor,
        downgraded_uncompensated_bond_floor,
        downgraded_step_up_bond_floor,
    ]
    .iter()
    .any(|value| !value.is_finite() || *value < f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let coupon_step_up_floor_protection_uplift =
        (downgraded_step_up_bond_floor - downgraded_uncompensated_bond_floor).max(0.0);
    let s_1 = spec.spot_price * (1.0 - spec.downgraded_spot_haircut_ratio);
    let ratio_1 = spec.base_conversion_ratio * spec.downgrade_conversion_ratio_ratchet_multiplier;
    let width = spec.equity_volatility * t.sqrt();
    if !s_1.is_finite() || s_1 <= 0.0 || !ratio_1.is_finite() || !width.is_finite() || width <= 0.0
    {
        return Err(invalid());
    }
    let state = |spot: f64, ratio: f64, floor: f64| -> Result<(f64, f64), InstrumentError> {
        let strike = floor * (spec.risk_free_rate * t).exp() / ratio;
        if !strike.is_finite() || strike <= 0.0 {
            return Err(invalid());
        }
        let d1 = (brc_log_price_ratio(spot, strike)
            + (spec.risk_free_rate - spec.dividend_yield
                + 0.5 * spec.equity_volatility * spec.equity_volatility)
                * t)
            / width;
        let delta_bs = (-spec.dividend_yield * t).exp() * norm_cdf(d1);
        let call =
            spot * delta_bs - strike * (-spec.risk_free_rate * t).exp() * norm_cdf(d1 - width);
        Ok((floor + ratio * call, delta_bs))
    };
    let (no_downgrade_convertible_value, delta_0_bs) = state(
        spec.spot_price,
        spec.base_conversion_ratio,
        no_downgrade_bond_floor,
    )?;
    let delta_0 = spec.base_conversion_ratio * delta_0_bs;
    let (downgraded_unprotected_convertible_value, _) = state(
        s_1,
        spec.base_conversion_ratio,
        downgraded_uncompensated_bond_floor,
    )?;
    let (downgraded_protected_convertible_value, delta_1_bs) =
        state(s_1, ratio_1, downgraded_step_up_bond_floor)?;
    let delta_1_prot = ratio_1 * (1.0 - spec.downgraded_spot_haircut_ratio) * delta_1_bs;
    let probability_weighted_unprotected_convertible_value = survival_no_downgrade_probability
        * no_downgrade_convertible_value
        + cumulative_downgrade_probability * downgraded_unprotected_convertible_value;
    let probability_weighted_protected_convertible_value = survival_no_downgrade_probability
        * no_downgrade_convertible_value
        + cumulative_downgrade_probability * downgraded_protected_convertible_value;
    let total_step_up_and_ratchet_clause_value = (probability_weighted_protected_convertible_value
        - probability_weighted_unprotected_convertible_value)
        .max(0.0);
    let probability_weighted_equity_delta = survival_no_downgrade_probability * delta_0
        + cumulative_downgrade_probability * delta_1_prot;
    let report = DeSpiegeleerRatingStepUpRatchetConvertibleReport {
        survival_no_downgrade_probability,
        cumulative_downgrade_probability,
        no_downgrade_bond_floor,
        downgraded_uncompensated_bond_floor,
        downgraded_step_up_bond_floor,
        coupon_step_up_floor_protection_uplift,
        no_downgrade_convertible_value,
        downgraded_unprotected_convertible_value,
        downgraded_protected_convertible_value,
        probability_weighted_unprotected_convertible_value,
        probability_weighted_protected_convertible_value,
        total_step_up_and_ratchet_clause_value,
        probability_weighted_equity_delta,
    };
    if [
        report.survival_no_downgrade_probability,
        report.cumulative_downgrade_probability,
        report.no_downgrade_bond_floor,
        report.downgraded_uncompensated_bond_floor,
        report.downgraded_step_up_bond_floor,
        report.coupon_step_up_floor_protection_uplift,
        report.no_downgrade_convertible_value,
        report.downgraded_unprotected_convertible_value,
        report.downgraded_protected_convertible_value,
        report.probability_weighted_unprotected_convertible_value,
        report.probability_weighted_protected_convertible_value,
        report.total_step_up_and_ratchet_clause_value,
        report.probability_weighted_equity_delta,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.no_downgrade_bond_floor < f64::MIN_POSITIVE
        || report.downgraded_uncompensated_bond_floor < f64::MIN_POSITIVE
        || report.downgraded_step_up_bond_floor < f64::MIN_POSITIVE
        || report.probability_weighted_unprotected_convertible_value < f64::MIN_POSITIVE
        || report.probability_weighted_protected_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Discrete-window downward reset assumptions with a fractional conversion floor.
/// The expected-minimum proxy and monitoring correction are not an exact path price.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KimuraShinoharaDiscreteLookbackResetConvertibleSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub initial_conversion_price: f64,
    pub reset_floor_fraction_alpha: f64,
    pub lookback_monitoring_windows_m: usize,
    pub reset_window_end_years: f64,
    pub maturity_years: f64,
    pub annual_coupon_rate: f64,
    pub existing_common_shares: f64,
    pub bonds_outstanding: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KimuraShinoharaDiscreteLookbackResetConvertibleReport {
    pub initial_conversion_ratio: f64,
    pub floor_conversion_price: f64,
    pub maximum_floor_conversion_ratio: f64,
    pub risky_straight_bond_floor: f64,
    pub expected_continuous_minimum_spot_in_window: f64,
    pub discrete_monitoring_adjusted_expected_min_spot: f64,
    pub expected_reset_conversion_price: f64,
    pub expected_reset_conversion_ratio: f64,
    pub floor_hit_probability_in_reset_window: f64,
    pub vanilla_no_reset_convertible_value: f64,
    pub lookback_reset_option_uplift: f64,
    pub lookback_reset_convertible_fair_value: f64,
    pub initial_dilution_ownership_fraction: f64,
    pub maximum_floor_dilution_ownership_fraction: f64,
    pub expected_shareholder_dilution_transfer_cost: f64,
}

/// Evaluate the supplied lookback-reset proxy, continuous floor-hit probability,
/// BGK discrete monitoring adjustment and aggregate reset-option wealth transfer.
pub fn evaluate_discrete_window_lookback_reset_convertible(
    spec: &KimuraShinoharaDiscreteLookbackResetConvertibleSpec,
) -> Result<KimuraShinoharaDiscreteLookbackResetConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid discrete lookback reset convertible input or output".into(),
        )
    };
    let finite_fields = [
        spec.spot_price,
        spec.par_value,
        spec.initial_conversion_price,
        spec.reset_floor_fraction_alpha,
        spec.reset_window_end_years,
        spec.maturity_years,
        spec.annual_coupon_rate,
        spec.existing_common_shares,
        spec.bonds_outstanding,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
    ];
    if finite_fields.iter().any(|v| !v.is_finite())
        || spec.spot_price <= 0.0
        || spec.par_value <= 0.0
        || spec.initial_conversion_price <= 0.0
        || !(0.10..1.0).contains(&spec.reset_floor_fraction_alpha)
        || !(1..=10_000).contains(&spec.lookback_monitoring_windows_m)
        || spec.reset_window_end_years <= 0.0
        || spec.maturity_years < spec.reset_window_end_years
        || spec.maturity_years > 50.0
        || !(0.0..=0.50).contains(&spec.annual_coupon_rate)
        || spec.existing_common_shares <= 0.0
        || spec.bonds_outstanding <= 0.0
        || spec.risk_free_rate.abs() > 0.50
        || !(0.0..=1.0).contains(&spec.credit_spread)
        || !(0.0..=0.50).contains(&spec.dividend_yield)
        || spec.equity_volatility <= 0.0
        || spec.equity_volatility > 5.0
        || spec.reset_floor_fraction_alpha * spec.initial_conversion_price >= spec.spot_price
    {
        return Err(invalid());
    }
    let initial_conversion_ratio = spec.par_value / spec.initial_conversion_price;
    let floor_conversion_price = spec.reset_floor_fraction_alpha * spec.initial_conversion_price;
    let maximum_floor_conversion_ratio = spec.par_value / floor_conversion_price;
    let y = spec.risk_free_rate + spec.credit_spread;
    let yt = y * spec.maturity_years;
    let annuity = if yt.abs() < 1e-4 {
        spec.maturity_years
            * (1.0 - yt / 2.0 + yt.powi(2) / 6.0 - yt.powi(3) / 24.0 + yt.powi(4) / 120.0)
    } else {
        -(-yt).exp_m1() / y
    };
    let risky_straight_bond_floor =
        spec.par_value * (-yt).exp() + spec.annual_coupon_rate * spec.par_value * annuity;
    let sigma_sq = spec.equity_volatility * spec.equity_volatility;
    let sigma_res = spec.equity_volatility * spec.reset_window_end_years.sqrt();
    let sigma_t = spec.equity_volatility * spec.maturity_years.sqrt();
    if [
        initial_conversion_ratio,
        floor_conversion_price,
        maximum_floor_conversion_ratio,
        risky_straight_bond_floor,
    ]
    .iter()
    .any(|v| !v.is_finite() || *v < f64::MIN_POSITIVE)
        || sigma_sq <= 0.0
        || sigma_res <= 0.0
        || sigma_t <= 0.0
    {
        return Err(invalid());
    }
    let mu = spec.risk_free_rate - spec.dividend_yield - 0.5 * sigma_sq;
    let h = brc_log_price_ratio(floor_conversion_price, spec.spot_price);
    let floor_hit_probability_in_reset_window =
        (norm_cdf((h - mu * spec.reset_window_end_years) / sigma_res)
            + ((2.0 * mu * h / sigma_sq).clamp(-500.0, 500.0)).exp()
                * norm_cdf((h + mu * spec.reset_window_end_years) / sigma_res))
        .clamp(0.0, 1.0);
    let expected_continuous_minimum_spot_in_window = spec.spot_price
        * ((mu * spec.reset_window_end_years).min(0.0)
            - spec.equity_volatility
                * (2.0 * spec.reset_window_end_years / std::f64::consts::PI).sqrt())
        .exp();
    let discrete_monitoring_adjusted_expected_min_spot = spec.spot_price.min(
        expected_continuous_minimum_spot_in_window
            * (0.582_597_157_939_010_7
                * spec.equity_volatility
                * (spec.reset_window_end_years / spec.lookback_monitoring_windows_m as f64).sqrt())
            .exp(),
    );
    let expected_reset_conversion_price = discrete_monitoring_adjusted_expected_min_spot
        .clamp(floor_conversion_price, spec.initial_conversion_price);
    let expected_reset_conversion_ratio = spec.par_value / expected_reset_conversion_price;
    let k_eff_0 = risky_straight_bond_floor / initial_conversion_ratio;
    let k_eff_res = risky_straight_bond_floor / expected_reset_conversion_ratio;
    if [k_eff_0, k_eff_res, expected_reset_conversion_ratio]
        .iter()
        .any(|v| !v.is_finite() || *v < f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let call_0 = initial_conversion_ratio
        * de_spiegeleer_bsm_call(
            spec.spot_price,
            k_eff_0,
            spec.dividend_yield,
            spec.maturity_years,
            spec.risk_free_rate,
            spec.equity_volatility,
        );
    let call_res = expected_reset_conversion_ratio
        * de_spiegeleer_bsm_call(
            spec.spot_price,
            k_eff_res,
            spec.dividend_yield,
            spec.maturity_years,
            spec.risk_free_rate,
            spec.equity_volatility,
        );
    let initial_parity = initial_conversion_ratio * spec.spot_price;
    if [call_0, call_res, initial_parity]
        .iter()
        .any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    let vanilla_no_reset_convertible_value = initial_parity.max(risky_straight_bond_floor + call_0);
    let lookback_reset_option_uplift = (call_res - call_0).max(0.0);
    let lookback_reset_convertible_fair_value =
        vanilla_no_reset_convertible_value + lookback_reset_option_uplift;
    let dilution_fraction = |ratio: f64| {
        let new_shares = spec.bonds_outstanding * ratio;
        let old_to_new = spec.existing_common_shares / new_shares;
        if new_shares.is_finite() && new_shares >= f64::MIN_POSITIVE && old_to_new.is_finite() {
            1.0 / (1.0 + old_to_new)
        } else {
            // A log-domain logistic avoids overflowing either share count ratio.
            let log_new_to_old =
                brc_log_price_ratio(spec.bonds_outstanding, spec.existing_common_shares)
                    + ratio.ln();
            if log_new_to_old >= 0.0 {
                1.0 / (1.0 + (-log_new_to_old).exp())
            } else {
                let relative_shares = log_new_to_old.exp();
                relative_shares / (1.0 + relative_shares)
            }
        }
    };
    let initial_dilution_ownership_fraction = dilution_fraction(initial_conversion_ratio);
    let maximum_floor_dilution_ownership_fraction =
        dilution_fraction(maximum_floor_conversion_ratio);
    let expected_shareholder_dilution_transfer_cost =
        spec.bonds_outstanding * lookback_reset_option_uplift;
    let report = KimuraShinoharaDiscreteLookbackResetConvertibleReport {
        initial_conversion_ratio,
        floor_conversion_price,
        maximum_floor_conversion_ratio,
        risky_straight_bond_floor,
        expected_continuous_minimum_spot_in_window,
        discrete_monitoring_adjusted_expected_min_spot,
        expected_reset_conversion_price,
        expected_reset_conversion_ratio,
        floor_hit_probability_in_reset_window,
        vanilla_no_reset_convertible_value,
        lookback_reset_option_uplift,
        lookback_reset_convertible_fair_value,
        initial_dilution_ownership_fraction,
        maximum_floor_dilution_ownership_fraction,
        expected_shareholder_dilution_transfer_cost,
    };
    let positive_outputs = [
        report.initial_conversion_ratio,
        report.floor_conversion_price,
        report.maximum_floor_conversion_ratio,
        report.risky_straight_bond_floor,
        report.expected_continuous_minimum_spot_in_window,
        report.discrete_monitoring_adjusted_expected_min_spot,
        report.expected_reset_conversion_price,
        report.expected_reset_conversion_ratio,
        report.vanilla_no_reset_convertible_value,
        report.lookback_reset_convertible_fair_value,
        report.initial_dilution_ownership_fraction,
        report.maximum_floor_dilution_ownership_fraction,
    ];
    if positive_outputs
        .iter()
        .any(|v| !v.is_finite() || *v < f64::MIN_POSITIVE)
        || [
            report.floor_hit_probability_in_reset_window,
            report.lookback_reset_option_uplift,
            report.expected_shareholder_dilution_transfer_cost,
        ]
        .iter()
        .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Cross-currency convertible scenario in the De Spiegeleer--Schoutens and
/// Das--Sundaram model families. FX is bond currency per unit of equity currency.
/// This continuous-coupon floor-plus-European-option proxy omits early exercise.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerCrossCurrencyQuantoConvertibleSpec {
    pub bond_currency_par_value: f64,
    pub conversion_ratio_shares: f64,
    pub stock_spot_in_equity_ccy: f64,
    pub spot_fx_bond_ccy_per_equity_ccy: f64,
    pub contractual_fixed_fx_rate: f64,
    pub annual_coupon_rate_bond_ccy: f64,
    pub maturity_years: f64,
    pub bond_ccy_risk_free_rate: f64,
    pub equity_ccy_risk_free_rate: f64,
    pub issuer_credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility_local: f64,
    pub fx_volatility: f64,
    pub equity_fx_correlation_rho: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerCrossCurrencyQuantoConvertibleReport {
    pub bond_ccy_risky_straight_floor: f64,
    pub floating_fx_translated_parity_bond_ccy: f64,
    pub fixed_fx_quanto_parity_bond_ccy: f64,
    pub composite_translated_equity_volatility: f64,
    pub quanto_covariance_drift_adjustment: f64,
    pub floating_fx_cross_currency_convertible_value: f64,
    pub fixed_fx_quanto_convertible_value: f64,
    pub quanto_vs_floating_fx_valuation_wedge: f64,
    pub floating_fx_convertible_equity_delta: f64,
    pub floating_fx_convertible_fx_delta: f64,
    pub quanto_correlation_vega_cega: f64,
}

/// Compare floating-FX composite conversion with fixed-FX quanto conversion.
/// Cega is the quanto price derivative per unit correlation, not per percent.
pub fn evaluate_cross_currency_quanto_convertible_bond(
    spec: &DeSpiegeleerCrossCurrencyQuantoConvertibleSpec,
) -> Result<DeSpiegeleerCrossCurrencyQuantoConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid cross-currency quanto convertible bond specification or result".into(),
        )
    };
    if [
        spec.bond_currency_par_value,
        spec.conversion_ratio_shares,
        spec.stock_spot_in_equity_ccy,
        spec.spot_fx_bond_ccy_per_equity_ccy,
        spec.contractual_fixed_fx_rate,
        spec.annual_coupon_rate_bond_ccy,
        spec.maturity_years,
        spec.bond_ccy_risk_free_rate,
        spec.equity_ccy_risk_free_rate,
        spec.issuer_credit_spread,
        spec.dividend_yield,
        spec.equity_volatility_local,
        spec.fx_volatility,
        spec.equity_fx_correlation_rho,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.bond_currency_par_value <= 0.0
        || spec.conversion_ratio_shares <= 0.0
        || spec.stock_spot_in_equity_ccy <= 0.0
        || spec.spot_fx_bond_ccy_per_equity_ccy <= 0.0
        || spec.contractual_fixed_fx_rate <= 0.0
        || !(0.0..=0.30).contains(&spec.annual_coupon_rate_bond_ccy)
        || !(0.10..=30.0).contains(&spec.maturity_years)
        || !(-0.05..=0.25).contains(&spec.bond_ccy_risk_free_rate)
        || !(-0.05..=0.25).contains(&spec.equity_ccy_risk_free_rate)
        || !(0.0..=0.35).contains(&spec.issuer_credit_spread)
        || !(0.0..=0.25).contains(&spec.dividend_yield)
        || !(0.02..=1.50).contains(&spec.equity_volatility_local)
        || !(0.0..=1.0).contains(&spec.fx_volatility)
        || !(-0.99..=0.99).contains(&spec.equity_fx_correlation_rho)
    {
        return Err(invalid());
    }

    let t = spec.maturity_years;
    let y_d = spec.bond_ccy_risk_free_rate + spec.issuer_credit_spread;
    let bond_ccy_risky_straight_floor = spec.bond_currency_par_value * (-y_d * t).exp()
        + spec.annual_coupon_rate_bond_ccy * spec.bond_currency_par_value * cont_annuity(y_d, t);
    let floating_fx_translated_parity_bond_ccy = spec.conversion_ratio_shares
        * spec.stock_spot_in_equity_ccy
        * spec.spot_fx_bond_ccy_per_equity_ccy;
    let fixed_fx_quanto_parity_bond_ccy = spec.conversion_ratio_shares
        * spec.stock_spot_in_equity_ccy
        * spec.contractual_fixed_fx_rate;
    let composite_translated_equity_volatility = (spec.equity_volatility_local
        * spec.equity_volatility_local
        + 2.0 * spec.equity_fx_correlation_rho * spec.equity_volatility_local * spec.fx_volatility
        + spec.fx_volatility * spec.fx_volatility)
        .max(1e-8)
        .sqrt();
    let quanto_covariance_drift_adjustment =
        -spec.equity_fx_correlation_rho * spec.equity_volatility_local * spec.fx_volatility;
    let q_quanto = spec.dividend_yield
        + (spec.bond_ccy_risk_free_rate - spec.equity_ccy_risk_free_rate)
        - quanto_covariance_drift_adjustment;
    let translated_stock = spec.stock_spot_in_equity_ccy * spec.spot_fx_bond_ccy_per_equity_ccy;
    let quanto_conversion_scale = spec.conversion_ratio_shares * spec.contractual_fixed_fx_rate;
    let k_comp = bond_ccy_risky_straight_floor * (spec.bond_ccy_risk_free_rate * t).exp()
        / spec.conversion_ratio_shares;
    let k_quanto = bond_ccy_risky_straight_floor * (spec.bond_ccy_risk_free_rate * t).exp()
        / quanto_conversion_scale;
    if [
        bond_ccy_risky_straight_floor,
        floating_fx_translated_parity_bond_ccy,
        fixed_fx_quanto_parity_bond_ccy,
        composite_translated_equity_volatility,
    ]
    .iter()
    .any(|v| !v.is_finite() || *v < f64::MIN_POSITIVE)
        || [translated_stock, quanto_conversion_scale, k_comp, k_quanto]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(invalid());
    }
    let sigma_comp_t = composite_translated_equity_volatility * t.sqrt();
    let d1_comp = (brc_log_price_ratio(translated_stock, k_comp)
        + (spec.bond_ccy_risk_free_rate - spec.dividend_yield
            + 0.5 * composite_translated_equity_volatility.powi(2))
            * t)
        / sigma_comp_t;
    let d2_comp = d1_comp - sigma_comp_t;
    let df_r = (-spec.bond_ccy_risk_free_rate * t).exp();
    let df_q = (-spec.dividend_yield * t).exp();
    let floating_option_value = spec.conversion_ratio_shares
        * (translated_stock * df_q * norm_cdf(d1_comp) - k_comp * df_r * norm_cdf(d2_comp));
    let sigma_s_t = spec.equity_volatility_local * t.sqrt();
    let d1_quanto = (brc_log_price_ratio(spec.stock_spot_in_equity_ccy, k_quanto)
        + (spec.bond_ccy_risk_free_rate - q_quanto + 0.5 * spec.equity_volatility_local.powi(2))
            * t)
        / sigma_s_t;
    let d2_quanto = d1_quanto - sigma_s_t;
    let df_quanto = (-q_quanto * t).exp();
    let quanto_option_value = quanto_conversion_scale
        * (spec.stock_spot_in_equity_ccy * df_quanto * norm_cdf(d1_quanto)
            - k_quanto * df_r * norm_cdf(d2_quanto));
    // Check raw option arithmetic before applying nonnegative exercise floors.
    if [
        d1_comp,
        d2_comp,
        d1_quanto,
        d2_quanto,
        floating_option_value,
        quanto_option_value,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    let floating_fx_cross_currency_convertible_value =
        bond_ccy_risky_straight_floor + floating_option_value.max(0.0);
    let fixed_fx_quanto_convertible_value =
        bond_ccy_risky_straight_floor + quanto_option_value.max(0.0);
    let quanto_vs_floating_fx_valuation_wedge =
        fixed_fx_quanto_convertible_value - floating_fx_cross_currency_convertible_value;
    let floating_fx_convertible_equity_delta = spec.conversion_ratio_shares
        * spec.spot_fx_bond_ccy_per_equity_ccy
        * df_q
        * norm_cdf(d1_comp);
    let floating_fx_convertible_fx_delta =
        spec.conversion_ratio_shares * spec.stock_spot_in_equity_ccy * df_q * norm_cdf(d1_comp);
    let quanto_correlation_vega_cega = -t
        * spec.equity_volatility_local
        * spec.fx_volatility
        * fixed_fx_quanto_parity_bond_ccy
        * df_quanto
        * norm_cdf(d1_quanto);
    let report = DeSpiegeleerCrossCurrencyQuantoConvertibleReport {
        bond_ccy_risky_straight_floor,
        floating_fx_translated_parity_bond_ccy,
        fixed_fx_quanto_parity_bond_ccy,
        composite_translated_equity_volatility,
        quanto_covariance_drift_adjustment,
        floating_fx_cross_currency_convertible_value,
        fixed_fx_quanto_convertible_value,
        quanto_vs_floating_fx_valuation_wedge,
        floating_fx_convertible_equity_delta,
        floating_fx_convertible_fx_delta,
        quanto_correlation_vega_cega,
    };
    if [
        report.bond_ccy_risky_straight_floor,
        report.floating_fx_translated_parity_bond_ccy,
        report.fixed_fx_quanto_parity_bond_ccy,
        report.composite_translated_equity_volatility,
        report.quanto_covariance_drift_adjustment,
        report.floating_fx_cross_currency_convertible_value,
        report.fixed_fx_quanto_convertible_value,
        report.quanto_vs_floating_fx_valuation_wedge,
        report.floating_fx_convertible_equity_delta,
        report.floating_fx_convertible_fx_delta,
        report.quanto_correlation_vega_cega,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || report.bond_ccy_risky_straight_floor < f64::MIN_POSITIVE
        || report.floating_fx_translated_parity_bond_ccy < f64::MIN_POSITIVE
        || report.fixed_fx_quanto_parity_bond_ccy < f64::MIN_POSITIVE
        || report.composite_translated_equity_volatility < f64::MIN_POSITIVE
        || report.floating_fx_cross_currency_convertible_value < f64::MIN_POSITIVE
        || report.fixed_fx_quanto_convertible_value < f64::MIN_POSITIVE
        || report.floating_fx_convertible_equity_delta < f64::MIN_POSITIVE
        || report.floating_fx_convertible_fx_delta < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// De Spiegeleer--Schoutens/Lando-style coupon-protection scenario. Continuous
/// coupons and a probability-blended spread approximate rating migration; the
/// dividend escalator and European option omit path-dependent early exercise.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerStepUpDividendPassThroughConvertibleSpec {
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub base_coupon_rate: f64,
    pub downgrade_coupon_step_up_rate: f64,
    pub downgrade_hazard_rate: f64,
    pub initial_credit_spread: f64,
    pub downgrade_spread_widening: f64,
    pub dividend_yield: f64,
    pub dividend_pass_through_threshold_yield: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerStepUpDividendPassThroughConvertibleReport {
    pub expected_downgrade_probability: f64,
    pub expected_blended_credit_spread: f64,
    pub unprotected_base_straight_bond_floor: f64,
    pub rating_step_up_coupon_present_value: f64,
    pub dividend_pass_through_supplemental_coupon_pv: f64,
    pub protected_straight_and_pass_through_floor: f64,
    pub unprotected_embedded_conversion_option_value: f64,
    pub protected_embedded_conversion_option_value: f64,
    pub unprotected_convertible_value: f64,
    pub step_up_and_pass_through_convertible_value: f64,
    pub total_covenant_protection_value_uplift: f64,
    pub downgrade_spread_widening_hedge_ratio: f64,
}

/// Value coupon protection and the dividend-yield cap using the same unprotected
/// floor-based strike for both options. The hedge ratio uses a fixed 1e-8 loss
/// denominator floor; it is a diagnostic, not a self-financing trading hedge.
pub fn evaluate_step_up_coupon_and_dividend_pass_through_convertible(
    spec: &DeSpiegeleerStepUpDividendPassThroughConvertibleSpec,
) -> Result<DeSpiegeleerStepUpDividendPassThroughConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid or nonrepresentable step-up and dividend-pass-through convertible inputs"
                .into(),
        )
    };
    if [
        spec.par_value,
        spec.conversion_ratio,
        spec.spot_price,
        spec.base_coupon_rate,
        spec.downgrade_coupon_step_up_rate,
        spec.downgrade_hazard_rate,
        spec.initial_credit_spread,
        spec.downgrade_spread_widening,
        spec.dividend_yield,
        spec.dividend_pass_through_threshold_yield,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.equity_volatility,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.par_value <= 0.0
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || !(0.0..=0.25).contains(&spec.base_coupon_rate)
        || !(0.0..=0.15).contains(&spec.downgrade_coupon_step_up_rate)
        || !(0.0..=1.0).contains(&spec.downgrade_hazard_rate)
        || !(0.0005..=0.30).contains(&spec.initial_credit_spread)
        || !(0.0..=0.30).contains(&spec.downgrade_spread_widening)
        || !(0.0..=0.25).contains(&spec.dividend_yield)
        || !(0.0..=0.25).contains(&spec.dividend_pass_through_threshold_yield)
        || !(0.25..=30.0).contains(&spec.maturity_years)
        || !(-0.05..=0.25).contains(&spec.risk_free_rate)
        || !(0.02..=1.50).contains(&spec.equity_volatility)
    {
        return Err(invalid());
    }

    let t = spec.maturity_years;
    let expected_downgrade_probability = -(-spec.downgrade_hazard_rate * t).exp_m1();
    let expected_blended_credit_spread = spec.initial_credit_spread
        + expected_downgrade_probability * spec.downgrade_spread_widening;
    let y_0 = spec.risk_free_rate + spec.initial_credit_spread;
    let y_bar = spec.risk_free_rate + expected_blended_credit_spread;
    let no_downgrade_floor = spec.par_value * (-y_0 * t).exp()
        + spec.base_coupon_rate * spec.par_value * cont_annuity(y_0, t);
    let annuity = cont_annuity(y_bar, t);
    let unprotected_base_straight_bond_floor =
        spec.par_value * (-y_bar * t).exp() + spec.base_coupon_rate * spec.par_value * annuity;
    let rating_step_up_coupon_present_value = expected_downgrade_probability
        * spec.downgrade_coupon_step_up_rate
        * spec.par_value
        * annuity;
    let dividend_pass_through_supplemental_coupon_pv =
        (spec.dividend_yield - spec.dividend_pass_through_threshold_yield).max(0.0)
            * spec.conversion_ratio
            * spec.spot_price
            * annuity;
    let protected_straight_and_pass_through_floor = unprotected_base_straight_bond_floor
        + rating_step_up_coupon_present_value
        + dividend_pass_through_supplemental_coupon_pv;
    let k_base = unprotected_base_straight_bond_floor * (spec.risk_free_rate * t).exp()
        / spec.conversion_ratio;
    if !no_downgrade_floor.is_finite()
        || !unprotected_base_straight_bond_floor.is_finite()
        || unprotected_base_straight_bond_floor < f64::MIN_POSITIVE
        || !k_base.is_finite()
        || k_base <= 0.0
    {
        return Err(invalid());
    }
    let sigma_t = spec.equity_volatility * t.sqrt();
    let bs_call = |dividend_yield: f64| {
        let d1 = (brc_log_price_ratio(spec.spot_price, k_base)
            + (spec.risk_free_rate - dividend_yield + 0.5 * spec.equity_volatility.powi(2)) * t)
            / sigma_t;
        let d2 = d1 - sigma_t;
        let call = spec.spot_price * (-dividend_yield * t).exp() * norm_cdf(d1)
            - k_base * (-spec.risk_free_rate * t).exp() * norm_cdf(d2);
        // Check arithmetic before the nonnegative exercise floor can mask it.
        if [d1, d2, call].iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        Ok(call.max(0.0))
    };
    let q_eff = spec
        .dividend_yield
        .min(spec.dividend_pass_through_threshold_yield);
    let unprotected_embedded_conversion_option_value =
        spec.conversion_ratio * bs_call(spec.dividend_yield)?;
    let protected_embedded_conversion_option_value = spec.conversion_ratio * bs_call(q_eff)?;
    let unprotected_convertible_value =
        unprotected_base_straight_bond_floor + unprotected_embedded_conversion_option_value;
    let step_up_and_pass_through_convertible_value =
        protected_straight_and_pass_through_floor + protected_embedded_conversion_option_value;
    let total_covenant_protection_value_uplift =
        step_up_and_pass_through_convertible_value - unprotected_convertible_value;
    let downgrade_spread_widening_hedge_ratio = rating_step_up_coupon_present_value
        / (no_downgrade_floor - unprotected_base_straight_bond_floor).max(1e-8);
    let report = DeSpiegeleerStepUpDividendPassThroughConvertibleReport {
        expected_downgrade_probability,
        expected_blended_credit_spread,
        unprotected_base_straight_bond_floor,
        rating_step_up_coupon_present_value,
        dividend_pass_through_supplemental_coupon_pv,
        protected_straight_and_pass_through_floor,
        unprotected_embedded_conversion_option_value,
        protected_embedded_conversion_option_value,
        unprotected_convertible_value,
        step_up_and_pass_through_convertible_value,
        total_covenant_protection_value_uplift,
        downgrade_spread_widening_hedge_ratio,
    };
    if [
        report.expected_downgrade_probability,
        report.expected_blended_credit_spread,
        report.unprotected_base_straight_bond_floor,
        report.rating_step_up_coupon_present_value,
        report.dividend_pass_through_supplemental_coupon_pv,
        report.protected_straight_and_pass_through_floor,
        report.unprotected_embedded_conversion_option_value,
        report.protected_embedded_conversion_option_value,
        report.unprotected_convertible_value,
        report.step_up_and_pass_through_convertible_value,
        report.total_covenant_protection_value_uplift,
        report.downgrade_spread_widening_hedge_ratio,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || report.expected_blended_credit_spread < f64::MIN_POSITIVE
        || report.unprotected_base_straight_bond_floor < f64::MIN_POSITIVE
        || report.protected_straight_and_pass_through_floor < f64::MIN_POSITIVE
        || report.unprotected_convertible_value < f64::MIN_POSITIVE
        || report.step_up_and_pass_through_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Stock-price-gated convertible with continuous coupons, a European conversion
/// payoff and continuous up-and-in monitoring. This is not a bank loss-triggered
/// capital instrument or a full historical contingent-EPS accounting engine.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KorkeamakiContingentConversionGateConvertibleSpec {
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub contingent_conversion_trigger_multiplier: f64,
    pub coupon_rate: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub base_shares_outstanding: f64,
    pub annual_net_income: f64,
    pub corporate_tax_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KorkeamakiContingentConversionGateConvertibleReport {
    pub base_conversion_price_k: f64,
    pub contingent_conversion_trigger_barrier_h: f64,
    pub conversion_parity: f64,
    pub risky_straight_bond_floor: f64,
    pub unconditional_conversion_option_value: f64,
    pub contingent_up_and_in_conversion_option_value: f64,
    pub contingent_gate_option_haircut_value: f64,
    pub unconditional_convertible_value: f64,
    pub contingent_convertible_value: f64,
    pub risk_neutral_gate_activation_probability: f64,
    pub is_contingent_conversion_gate_currently_active: bool,
    pub reported_diluted_shares_under_contingent_gate: f64,
    pub reported_diluted_eps_under_contingent_gate: f64,
    pub diluted_eps_shield_vs_unconditional_if_converted: f64,
}

/// Price the effective-strike up-and-in conversion option and the current-spot
/// EPS shield. The pricing barrier is max(contractual trigger, effective strike);
/// the EPS gate uses the contractual trigger, without past-hit persistence.
/// The prescribed reflection terms subtract the crossed-but-finished-below-barrier
/// payoff contribution; a standard up-and-in payoff adds it. This implementation
/// preserves that specified convention rather than claiming payoff equivalence.
pub fn evaluate_korkeamaki_contingent_conversion_gate_convertible(
    spec: &KorkeamakiContingentConversionGateConvertibleSpec,
) -> Result<KorkeamakiContingentConversionGateConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid or nonrepresentable contingent conversion gate convertible inputs".into(),
        )
    };
    if [
        spec.par_value,
        spec.conversion_ratio,
        spec.spot_price,
        spec.contingent_conversion_trigger_multiplier,
        spec.coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.base_shares_outstanding,
        spec.annual_net_income,
        spec.corporate_tax_rate,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.par_value <= 0.0
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || !(1.05..=2.00).contains(&spec.contingent_conversion_trigger_multiplier)
        || !(0.0..=0.30).contains(&spec.coupon_rate)
        || !(0.25..=30.0).contains(&spec.maturity_years)
        || !(-0.05..=0.25).contains(&spec.risk_free_rate)
        || !(0.0..=0.35).contains(&spec.credit_spread)
        || !(0.0..=0.25).contains(&spec.dividend_yield)
        || !(0.02..=1.50).contains(&spec.equity_volatility)
        || spec.base_shares_outstanding <= 0.0
        || spec.annual_net_income <= 0.0
        || !(0.0..=0.60).contains(&spec.corporate_tax_rate)
    {
        return Err(invalid());
    }

    let base_conversion_price_k = spec.par_value / spec.conversion_ratio;
    let contingent_conversion_trigger_barrier_h =
        spec.contingent_conversion_trigger_multiplier * base_conversion_price_k;
    let conversion_parity = spec.conversion_ratio * spec.spot_price;
    let t = spec.maturity_years;
    let y = spec.risk_free_rate + spec.credit_spread;
    let risky_straight_bond_floor =
        spec.par_value * (-y * t).exp() + spec.coupon_rate * spec.par_value * cont_annuity(y, t);
    let k_eff = risky_straight_bond_floor * (spec.risk_free_rate * t).exp() / spec.conversion_ratio;
    if [
        base_conversion_price_k,
        contingent_conversion_trigger_barrier_h,
        conversion_parity,
        risky_straight_bond_floor,
        k_eff,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || base_conversion_price_k < f64::MIN_POSITIVE
        || contingent_conversion_trigger_barrier_h < f64::MIN_POSITIVE
        || risky_straight_bond_floor < f64::MIN_POSITIVE
        || k_eff <= 0.0
    {
        return Err(invalid());
    }
    let variance = spec.equity_volatility * spec.equity_volatility;
    let v = spec.equity_volatility * t.sqrt();
    let discounted_spot = spec.spot_price * (-spec.dividend_yield * t).exp();
    let discounted_strike = k_eff * (-spec.risk_free_rate * t).exp();
    let d1 = (brc_log_price_ratio(spec.spot_price, k_eff)
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * variance) * t)
        / v;
    let call = discounted_spot * norm_cdf(d1) - discounted_strike * norm_cdf(d1 - v);
    if [discounted_spot, discounted_strike, d1, call]
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    let unconditional_conversion_option_value = spec.conversion_ratio * call.max(0.0);
    // Validate the clamp ceiling before evaluating the gated option.
    if !unconditional_conversion_option_value.is_finite() {
        return Err(invalid());
    }
    let h_eff = contingent_conversion_trigger_barrier_h.max(k_eff);
    let is_contingent_conversion_gate_currently_active =
        spec.spot_price >= contingent_conversion_trigger_barrier_h;
    let (risk_neutral_gate_activation_probability, contingent_up_and_in_conversion_option_value) =
        if spec.spot_price >= h_eff {
            (1.0, unconditional_conversion_option_value)
        } else {
            let mu = spec.risk_free_rate - spec.dividend_yield - 0.5 * variance;
            let lambda = mu / variance + 1.0;
            let h = brc_log_price_ratio(h_eff, spec.spot_price);
            let h_k = brc_log_price_ratio(h_eff, k_eff);
            let x_1 = -h / v + lambda * v;
            let y_1 = h / v + lambda * v;
            let y_bar = y_1 + h_k / v;
            let probability = norm_cdf(x_1 - v)
                + (2.0 * mu * h / variance).clamp(-60.0, 60.0).exp() * norm_cdf(-y_1 + v);
            let c_ui = discounted_spot * norm_cdf(x_1) - discounted_strike * norm_cdf(x_1 - v)
                + discounted_spot
                    * (2.0 * lambda * h).clamp(-60.0, 60.0).exp()
                    * (norm_cdf(-y_bar) - norm_cdf(-y_1))
                - discounted_strike
                    * ((2.0 * lambda - 2.0) * h).clamp(-60.0, 60.0).exp()
                    * (norm_cdf(-y_bar + v) - norm_cdf(-y_1 + v));
            let gated_value = spec.conversion_ratio * c_ui;
            if [h, h_k, x_1, y_1, y_bar, probability, c_ui, gated_value]
                .iter()
                .any(|value| !value.is_finite())
            {
                return Err(invalid());
            }
            (
                probability.clamp(0.0, 1.0),
                gated_value.clamp(0.0, unconditional_conversion_option_value),
            )
        };
    let contingent_gate_option_haircut_value = (unconditional_conversion_option_value
        - contingent_up_and_in_conversion_option_value)
        .max(0.0);
    let unconditional_convertible_value =
        risky_straight_bond_floor + unconditional_conversion_option_value;
    let contingent_convertible_value =
        risky_straight_bond_floor + contingent_up_and_in_conversion_option_value;
    let basic_eps = spec.annual_net_income / spec.base_shares_outstanding;
    let converted_shares = spec.base_shares_outstanding + spec.conversion_ratio;
    let converted_income = spec.annual_net_income
        + spec.coupon_rate * spec.par_value * (1.0 - spec.corporate_tax_rate);
    let converted_eps = converted_income / converted_shares;
    if [basic_eps, converted_shares, converted_income, converted_eps]
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    let uncond_eps = converted_eps.min(basic_eps);
    let reported_diluted_shares_under_contingent_gate =
        if is_contingent_conversion_gate_currently_active {
            converted_shares
        } else {
            spec.base_shares_outstanding
        };
    let reported_diluted_eps_under_contingent_gate =
        if is_contingent_conversion_gate_currently_active {
            uncond_eps
        } else {
            basic_eps
        };
    let diluted_eps_shield_vs_unconditional_if_converted =
        (reported_diluted_eps_under_contingent_gate - uncond_eps).max(0.0);
    let report = KorkeamakiContingentConversionGateConvertibleReport {
        base_conversion_price_k,
        contingent_conversion_trigger_barrier_h,
        conversion_parity,
        risky_straight_bond_floor,
        unconditional_conversion_option_value,
        contingent_up_and_in_conversion_option_value,
        contingent_gate_option_haircut_value,
        unconditional_convertible_value,
        contingent_convertible_value,
        risk_neutral_gate_activation_probability,
        is_contingent_conversion_gate_currently_active,
        reported_diluted_shares_under_contingent_gate,
        reported_diluted_eps_under_contingent_gate,
        diluted_eps_shield_vs_unconditional_if_converted,
    };
    if [
        report.base_conversion_price_k,
        report.contingent_conversion_trigger_barrier_h,
        report.conversion_parity,
        report.risky_straight_bond_floor,
        report.unconditional_conversion_option_value,
        report.contingent_up_and_in_conversion_option_value,
        report.contingent_gate_option_haircut_value,
        report.unconditional_convertible_value,
        report.contingent_convertible_value,
        report.risk_neutral_gate_activation_probability,
        report.reported_diluted_shares_under_contingent_gate,
        report.reported_diluted_eps_under_contingent_gate,
        report.diluted_eps_shield_vs_unconditional_if_converted,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.base_conversion_price_k < f64::MIN_POSITIVE
        || report.contingent_conversion_trigger_barrier_h < f64::MIN_POSITIVE
        || report.risky_straight_bond_floor < f64::MIN_POSITIVE
        || report.contingent_convertible_value < f64::MIN_POSITIVE
        || report.reported_diluted_eps_under_contingent_gate < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Two discrete cash dividends and a continuous-coupon risky floor for the
/// Bos--Vandermark near/far split and a pre-second-dividend exercise comparison.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BosVandermarkPreDividendAmericanConvertibleSpec {
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub coupon_rate: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
    pub first_ex_dividend_time_years: f64,
    pub first_cash_dividend_per_share: f64,
    pub second_ex_dividend_time_years: f64,
    pub second_cash_dividend_per_share: f64,
    pub accrued_coupon_forfeited_at_second_dividend: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BosVandermarkPreDividendAmericanConvertibleReport {
    pub risky_straight_bond_floor: f64,
    pub total_discounted_dividend_pv_per_share: f64,
    pub escrowed_prepaid_forward_spot: f64,
    pub equivalent_continuous_dividend_yield: f64,
    pub continuous_yield_convertible_value: f64,
    pub bos_vandermark_near_dividend_pv: f64,
    pub bos_vandermark_far_dividend_pv: f64,
    pub bos_vandermark_european_convertible_value: f64,
    pub discrete_vs_continuous_dividend_pricing_wedge: f64,
    pub remaining_bond_floor_at_second_dividend: f64,
    pub pre_second_dividend_early_conversion_convertible_value: f64,
    pub american_pre_dividend_early_conversion_premium: f64,
    pub critical_spot_for_early_conversion_at_second_dividend: f64,
    pub is_early_conversion_before_second_dividend_optimal: bool,
}

/// Evaluate the prescribed near/far European approximation and single-date
/// early-conversion comparison, not a full American optimal-stopping solution.
/// The 64-step boundary search is confined to the specified strike-based
/// interval; when no indifference point lies inside it, it saturates at an
/// endpoint rather than claiming an unbounded exercise boundary was found.
pub fn evaluate_bos_vandermark_pre_dividend_american_convertible(
    spec: &BosVandermarkPreDividendAmericanConvertibleSpec,
) -> Result<BosVandermarkPreDividendAmericanConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "Bos--Vandermark pre-dividend convertible input is invalid or nonrepresentable".into(),
        )
    };
    if [
        spec.par_value,
        spec.conversion_ratio,
        spec.spot_price,
        spec.coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.equity_volatility,
        spec.first_ex_dividend_time_years,
        spec.first_cash_dividend_per_share,
        spec.second_ex_dividend_time_years,
        spec.second_cash_dividend_per_share,
        spec.accrued_coupon_forfeited_at_second_dividend,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.par_value <= 0.0
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || !(0.0..=0.30).contains(&spec.coupon_rate)
        || !(0.50..=30.0).contains(&spec.maturity_years)
        || !(-0.05..=0.25).contains(&spec.risk_free_rate)
        || !(0.0..=0.35).contains(&spec.credit_spread)
        || !(0.02..=1.50).contains(&spec.equity_volatility)
        || spec.first_ex_dividend_time_years < 0.05
        || spec.first_ex_dividend_time_years >= spec.second_ex_dividend_time_years
        || spec.second_ex_dividend_time_years >= spec.maturity_years - 0.05
        || spec.first_cash_dividend_per_share < 0.0
        || spec.second_cash_dividend_per_share <= 0.0
        || spec.accrued_coupon_forfeited_at_second_dividend < 0.0
        || spec.accrued_coupon_forfeited_at_second_dividend
            > spec.coupon_rate * spec.par_value + 1e-12
    {
        return Err(invalid());
    }
    let annuity = |rate: f64, time: f64| {
        let x = rate * time;
        if x.abs() < 1e-8 {
            time * (1.0 - 0.5 * x + x * x / 6.0)
        } else {
            -(-x).exp_m1() / rate
        }
    };
    let bs_call = |spot: f64, strike: f64, r: f64, q: f64, sigma: f64, tau: f64| {
        if !spot.is_finite() || spot <= 0.0 || !strike.is_finite() || strike <= 0.0 {
            return Err(invalid());
        }
        let v = sigma * tau.sqrt();
        let d1 = (brc_log_price_ratio(spot, strike) + (r - q + 0.5 * sigma * sigma) * tau) / v;
        let call =
            spot * (-q * tau).exp() * norm_cdf(d1) - strike * (-r * tau).exp() * norm_cdf(d1 - v);
        if !d1.is_finite() || !call.is_finite() {
            return Err(invalid());
        }
        Ok(call.max(0.0))
    };
    let f = spec.par_value;
    let cr = spec.conversion_ratio;
    let t = spec.maturity_years;
    let r = spec.risk_free_rate;
    let y = r + spec.credit_spread;
    let sigma = spec.equity_volatility;
    let t1 = spec.first_ex_dividend_time_years;
    let t2 = spec.second_ex_dividend_time_years;
    let coupon = spec.coupon_rate * f;
    let risky_straight_bond_floor = f * (-y * t).exp() + coupon * annuity(y, t);
    let pv1 = spec.first_cash_dividend_per_share * (-r * t1).exp();
    let pv2 = spec.second_cash_dividend_per_share * (-r * t2).exp();
    let total_discounted_dividend_pv_per_share = pv1 + pv2;
    if !total_discounted_dividend_pv_per_share.is_finite()
        || total_discounted_dividend_pv_per_share >= 0.90 * spec.spot_price
    {
        return Err(invalid());
    }
    let escrowed_prepaid_forward_spot = spec.spot_price - total_discounted_dividend_pv_per_share;
    let equivalent_continuous_dividend_yield =
        brc_log_price_ratio(spec.spot_price, escrowed_prepaid_forward_spot) / t;
    let effective_strike = risky_straight_bond_floor * (r * t).exp() / cr;
    let continuous_yield_convertible_value = risky_straight_bond_floor
        + cr * bs_call(
            spec.spot_price,
            effective_strike,
            r,
            equivalent_continuous_dividend_yield,
            sigma,
            t,
        )?;
    let bos_vandermark_near_dividend_pv = (t - t1) / t * pv1 + (t - t2) / t * pv2;
    let bos_vandermark_far_dividend_pv = t1 / t * pv1 + t2 / t * pv2;
    let bv_spot = spec.spot_price - bos_vandermark_near_dividend_pv;
    let bv_strike = effective_strike + bos_vandermark_far_dividend_pv * (r * t).exp();
    let bos_vandermark_european_convertible_value =
        risky_straight_bond_floor + cr * bs_call(bv_spot, bv_strike, r, 0.0, sigma, t)?;
    let discrete_vs_continuous_dividend_pricing_wedge =
        bos_vandermark_european_convertible_value - continuous_yield_convertible_value;
    let remaining_time = t - t2;
    let remaining_bond_floor_at_second_dividend =
        f * (-y * remaining_time).exp() + coupon * annuity(y, remaining_time);
    let pre_second_spot = spec.spot_price - pv1;
    let floor_plus_forfeiture =
        remaining_bond_floor_at_second_dividend + spec.accrued_coupon_forfeited_at_second_dividend;
    let second_strike = floor_plus_forfeiture / cr;
    let pre_second_dividend_early_conversion_convertible_value = coupon * annuity(y, t2)
        + floor_plus_forfeiture * (-y * t2).exp()
        + cr * bs_call(
            pre_second_spot,
            second_strike * ((r - y) * t2).exp(),
            r,
            0.0,
            sigma,
            t2,
        )?;
    let american_pre_dividend_early_conversion_premium =
        (pre_second_dividend_early_conversion_convertible_value
            - bos_vandermark_european_convertible_value)
            .max(0.0);
    let is_early_conversion_before_second_dividend_optimal =
        pre_second_dividend_early_conversion_convertible_value
            > bos_vandermark_european_convertible_value + 1e-9;
    let remaining_strike =
        remaining_bond_floor_at_second_dividend * (r * remaining_time).exp() / cr;
    let mut low = second_strike;
    let mut high = second_strike + 25.0 * f / cr;
    if !low.is_finite() || low <= 0.0 || !high.is_finite() {
        return Err(invalid());
    }
    for _ in 0..64 {
        let mid = low + 0.5 * (high - low);
        let g = cr * mid
            - (floor_plus_forfeiture
                + cr * bs_call(
                    (mid - spec.second_cash_dividend_per_share).max(1e-6),
                    remaining_strike,
                    r,
                    0.0,
                    sigma,
                    remaining_time,
                )?);
        if !g.is_finite() {
            return Err(invalid());
        }
        if g > 0.0 {
            high = mid;
        } else {
            low = mid;
        }
    }
    let critical_spot_for_early_conversion_at_second_dividend = low + 0.5 * (high - low);
    let report = BosVandermarkPreDividendAmericanConvertibleReport {
        risky_straight_bond_floor,
        total_discounted_dividend_pv_per_share,
        escrowed_prepaid_forward_spot,
        equivalent_continuous_dividend_yield,
        continuous_yield_convertible_value,
        bos_vandermark_near_dividend_pv,
        bos_vandermark_far_dividend_pv,
        bos_vandermark_european_convertible_value,
        discrete_vs_continuous_dividend_pricing_wedge,
        remaining_bond_floor_at_second_dividend,
        pre_second_dividend_early_conversion_convertible_value,
        american_pre_dividend_early_conversion_premium,
        critical_spot_for_early_conversion_at_second_dividend,
        is_early_conversion_before_second_dividend_optimal,
    };
    if [
        report.risky_straight_bond_floor,
        report.total_discounted_dividend_pv_per_share,
        report.escrowed_prepaid_forward_spot,
        report.equivalent_continuous_dividend_yield,
        report.continuous_yield_convertible_value,
        report.bos_vandermark_near_dividend_pv,
        report.bos_vandermark_far_dividend_pv,
        report.bos_vandermark_european_convertible_value,
        report.discrete_vs_continuous_dividend_pricing_wedge,
        report.remaining_bond_floor_at_second_dividend,
        report.pre_second_dividend_early_conversion_convertible_value,
        report.american_pre_dividend_early_conversion_premium,
        report.critical_spot_for_early_conversion_at_second_dividend,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || [
            report.risky_straight_bond_floor,
            report.total_discounted_dividend_pv_per_share,
            report.escrowed_prepaid_forward_spot,
            report.continuous_yield_convertible_value,
            report.bos_vandermark_near_dividend_pv,
            report.bos_vandermark_far_dividend_pv,
            report.bos_vandermark_european_convertible_value,
            report.remaining_bond_floor_at_second_dividend,
            report.pre_second_dividend_early_conversion_convertible_value,
            report.critical_spot_for_early_conversion_at_second_dividend,
        ]
        .iter()
        .any(|v| *v < f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    Ok(report)
}

/// De Spiegeleer--Schoutens / Lewis--Verwijmeren contingent-payment scenario.
/// Continuous coupons use mid-maturity marginal corridor probabilities, not
/// pathwise occupation times. Distress deferral retains the supplied PIK
/// recovery fraction; conversion is a European effective-strike approximation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerContingentPaymentCopaConvertibleSpec {
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub base_coupon_rate: f64,
    pub upside_contingent_bonus_coupon_rate: f64,
    pub upside_parity_trigger_fraction_of_par: f64,
    pub downside_distress_trigger_fraction_of_par: f64,
    pub downside_pik_recovery_fraction: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerContingentPaymentCopaConvertibleReport {
    pub conversion_parity: f64,
    pub upside_stock_trigger_price: f64,
    pub downside_stock_distress_price: f64,
    pub unconditional_straight_bond_floor: f64,
    pub risk_neutral_upside_coupon_probability: f64,
    pub risk_neutral_downside_deferral_probability: f64,
    pub expected_upside_bonus_coupon_pv: f64,
    pub expected_downside_coupon_deferral_relief_pv: f64,
    pub copa_adjusted_bond_floor: f64,
    pub embedded_conversion_option_value: f64,
    pub copa_convertible_total_value: f64,
    pub net_contingent_coupon_valuation_shift: f64,
}

/// Value the dual coupon corridor with separate contingent and unconditional
/// floor-based strikes. Deferral relief is an issuer saving subtracted from
/// investor value; zero bonus/deferral PVs and signed net shifts are permitted.
pub fn evaluate_contingent_payment_copa_convertible(
    spec: &DeSpiegeleerContingentPaymentCopaConvertibleSpec,
) -> Result<DeSpiegeleerContingentPaymentCopaConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid or nonrepresentable contingent-payment CoPa convertible inputs".into(),
        )
    };
    if [
        spec.par_value,
        spec.conversion_ratio,
        spec.spot_price,
        spec.base_coupon_rate,
        spec.upside_contingent_bonus_coupon_rate,
        spec.upside_parity_trigger_fraction_of_par,
        spec.downside_distress_trigger_fraction_of_par,
        spec.downside_pik_recovery_fraction,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.par_value <= 0.0
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || !(0.005..=0.25).contains(&spec.base_coupon_rate)
        || !(0.0..=0.15).contains(&spec.upside_contingent_bonus_coupon_rate)
        || !(1.05..=2.50).contains(&spec.upside_parity_trigger_fraction_of_par)
        || !(0.20..=0.95).contains(&spec.downside_distress_trigger_fraction_of_par)
        || !(0.0..=1.0).contains(&spec.downside_pik_recovery_fraction)
        || !(0.50..=30.0).contains(&spec.maturity_years)
        || !(-0.05..=0.25).contains(&spec.risk_free_rate)
        || !(0.0..=0.35).contains(&spec.credit_spread)
        || !(0.0..=0.20).contains(&spec.dividend_yield)
        || !(0.02..=1.50).contains(&spec.equity_volatility)
    {
        return Err(invalid());
    }

    let t = spec.maturity_years;
    let y = spec.risk_free_rate + spec.credit_spread;
    let annuity = cont_annuity(y, t);
    let conversion_parity = spec.conversion_ratio * spec.spot_price;
    let upside_stock_trigger_price =
        spec.upside_parity_trigger_fraction_of_par * spec.par_value / spec.conversion_ratio;
    let downside_stock_distress_price =
        spec.downside_distress_trigger_fraction_of_par * spec.par_value / spec.conversion_ratio;
    let unconditional_straight_bond_floor =
        spec.par_value * (-y * t).exp() + spec.base_coupon_rate * spec.par_value * annuity;
    if [
        conversion_parity,
        upside_stock_trigger_price,
        downside_stock_distress_price,
        unconditional_straight_bond_floor,
    ]
    .iter()
    .any(|value| !value.is_finite() || *value < f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let t_mid = 0.5 * t;
    let mu = spec.risk_free_rate - spec.dividend_yield - 0.5 * spec.equity_volatility.powi(2);
    let v_mid = spec.equity_volatility * t_mid.sqrt();
    let d2_up =
        (brc_log_price_ratio(spec.spot_price, upside_stock_trigger_price) + mu * t_mid) / v_mid;
    let d2_down =
        (brc_log_price_ratio(spec.spot_price, downside_stock_distress_price) + mu * t_mid) / v_mid;
    let risk_neutral_upside_coupon_probability = norm_cdf(d2_up);
    let risk_neutral_downside_deferral_probability = norm_cdf(-d2_down);
    let expected_upside_bonus_coupon_pv = spec.upside_contingent_bonus_coupon_rate
        * spec.par_value
        * annuity
        * risk_neutral_upside_coupon_probability;
    let expected_downside_coupon_deferral_relief_pv = (1.0 - spec.downside_pik_recovery_fraction)
        * spec.base_coupon_rate
        * spec.par_value
        * annuity
        * risk_neutral_downside_deferral_probability;
    let copa_adjusted_bond_floor = unconditional_straight_bond_floor
        + expected_upside_bonus_coupon_pv
        - expected_downside_coupon_deferral_relief_pv;
    let growth = (spec.risk_free_rate * t).exp();
    let k_copa = copa_adjusted_bond_floor * growth / spec.conversion_ratio;
    let k_unconditional = unconditional_straight_bond_floor * growth / spec.conversion_ratio;
    if [k_copa, k_unconditional]
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(invalid());
    }
    let v = spec.equity_volatility * t.sqrt();
    let bs_call = |strike: f64| {
        let d1 = (brc_log_price_ratio(spec.spot_price, strike)
            + (spec.risk_free_rate - spec.dividend_yield + 0.5 * spec.equity_volatility.powi(2))
                * t)
            / v;
        let d2 = d1 - v;
        let call = spec.spot_price * (-spec.dividend_yield * t).exp() * norm_cdf(d1)
            - strike * (-spec.risk_free_rate * t).exp() * norm_cdf(d2);
        if [d1, d2, call].iter().any(|value| !value.is_finite()) {
            return Err(invalid());
        }
        Ok(call.max(0.0))
    };
    let embedded_conversion_option_value = spec.conversion_ratio * bs_call(k_copa)?;
    let copa_convertible_total_value = copa_adjusted_bond_floor + embedded_conversion_option_value;
    let unconditional_value =
        unconditional_straight_bond_floor + spec.conversion_ratio * bs_call(k_unconditional)?;
    let net_contingent_coupon_valuation_shift = copa_convertible_total_value - unconditional_value;
    let report = DeSpiegeleerContingentPaymentCopaConvertibleReport {
        conversion_parity,
        upside_stock_trigger_price,
        downside_stock_distress_price,
        unconditional_straight_bond_floor,
        risk_neutral_upside_coupon_probability,
        risk_neutral_downside_deferral_probability,
        expected_upside_bonus_coupon_pv,
        expected_downside_coupon_deferral_relief_pv,
        copa_adjusted_bond_floor,
        embedded_conversion_option_value,
        copa_convertible_total_value,
        net_contingent_coupon_valuation_shift,
    };
    if [
        report.conversion_parity,
        report.upside_stock_trigger_price,
        report.downside_stock_distress_price,
        report.unconditional_straight_bond_floor,
        report.risk_neutral_upside_coupon_probability,
        report.risk_neutral_downside_deferral_probability,
        report.expected_upside_bonus_coupon_pv,
        report.expected_downside_coupon_deferral_relief_pv,
        report.copa_adjusted_bond_floor,
        report.embedded_conversion_option_value,
        report.copa_convertible_total_value,
        report.net_contingent_coupon_valuation_shift,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || [
            report.conversion_parity,
            report.upside_stock_trigger_price,
            report.downside_stock_distress_price,
            report.unconditional_straight_bond_floor,
            report.copa_adjusted_bond_floor,
            report.embedded_conversion_option_value,
            report.copa_convertible_total_value,
        ]
        .iter()
        .any(|value| *value < f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    Ok(report)
}
