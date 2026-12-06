//! Mandatory convertibles (PERCS/DECS), accreting LYON trees, Brennan-Schwartz firm-value convertibles, detachable-warrant stripping and comparison, and deep-OTM four-component option decomposition.

use super::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use crate::analytics::common::all_finite;
use ql_ad::{Dual, Dual2, Real};
use serde::{Deserialize, Serialize};

/// Payoff convention for a mandatory convertible.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MandatoryConvertiblePayoffKind {
    /// Variable-ratio PERCS payoff with a capped conversion value.
    Percs {
        conversion_ratio: f64,
        cap_price: f64,
    },
    /// Variable-ratio DECS/PRIDES payoff bounded by lower and upper
    /// conversion prices.
    Decs {
        par_amount: f64,
        lower_conversion_price: f64,
        upper_conversion_price: f64,
    },
}

/// Market and contractual inputs for a mandatory convertible valuation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MandatoryConvertibleSpec {
    pub maturity_years: f64,
    pub spot: f64,
    pub volatility: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub credit_spread: f64,
    pub coupon_schedule: Vec<(f64, f64)>,
    pub payoff: MandatoryConvertiblePayoffKind,
}

/// Present-value decomposition and sensitivities for a mandatory convertible.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MandatoryConvertibleValuationReport {
    pub fixed_income_coupon_pv: f64,
    pub forward_equity_leg_pv: f64,
    pub embedded_option_leg_pv: f64,
    pub total_price: f64,
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub upper_conversion_ratio: f64,
    pub lower_conversion_ratio: f64,
}

fn mandatory_conversion_ratios(payoff: &MandatoryConvertiblePayoffKind) -> (f64, f64) {
    match *payoff {
        MandatoryConvertiblePayoffKind::Percs {
            conversion_ratio, ..
        } => (conversion_ratio, conversion_ratio),
        MandatoryConvertiblePayoffKind::Decs {
            par_amount,
            lower_conversion_price,
            upper_conversion_price,
        } => (
            par_amount / lower_conversion_price,
            par_amount / upper_conversion_price,
        ),
    }
}

fn mandatory_option_leg<T: Real>(
    spot: T,
    volatility: T,
    maturity_years: f64,
    risk_free_rate: f64,
    dividend_yield: f64,
    payoff: &MandatoryConvertiblePayoffKind,
) -> T {
    let strike_time = T::from_f64(maturity_years);
    let rate = T::from_f64(risk_free_rate);
    let dividend = T::from_f64(dividend_yield);
    match *payoff {
        MandatoryConvertiblePayoffKind::Percs {
            conversion_ratio,
            cap_price,
        } => {
            -T::from_f64(conversion_ratio)
                * ql_vol::black_scholes_price(
                    spot,
                    T::from_f64(cap_price),
                    volatility,
                    strike_time,
                    rate,
                    dividend,
                    true,
                )
        }
        MandatoryConvertiblePayoffKind::Decs {
            par_amount,
            lower_conversion_price,
            upper_conversion_price,
        } => {
            let r_high = par_amount / lower_conversion_price;
            let r_low = par_amount / upper_conversion_price;
            -T::from_f64(r_high)
                * ql_vol::black_scholes_price(
                    spot,
                    T::from_f64(lower_conversion_price),
                    volatility,
                    strike_time,
                    rate,
                    dividend,
                    true,
                )
                + T::from_f64(r_low)
                    * ql_vol::black_scholes_price(
                        spot,
                        T::from_f64(upper_conversion_price),
                        volatility,
                        strike_time,
                        rate,
                        dividend,
                        true,
                    )
        }
    }
}

fn mandatory_total_value<T: Real>(spec: &MandatoryConvertibleSpec, spot: T, volatility: T) -> T {
    let discount_rate = spec.risk_free_rate + spec.credit_spread;
    let coupon_pv = spec
        .coupon_schedule
        .iter()
        .copied()
        .fold(T::zero(), |sum, (time, amount)| {
            sum + T::from_f64(amount) * (-(T::from_f64(discount_rate) * time)).exp()
        });
    let (upper_ratio, _) = mandatory_conversion_ratios(&spec.payoff);
    let equity_leg = T::from_f64(upper_ratio)
        * spot
        * (-(T::from_f64(spec.dividend_yield) * spec.maturity_years)).exp();
    coupon_pv
        + equity_leg
        + mandatory_option_leg(
            spot,
            volatility,
            spec.maturity_years,
            spec.risk_free_rate,
            spec.dividend_yield,
            &spec.payoff,
        )
}

/// Price a variable-ratio mandatory convertible (PERCS or DECS/PRIDES).
pub fn price_mandatory_convertible_decs_percs(
    spec: &MandatoryConvertibleSpec,
) -> Result<MandatoryConvertibleValuationReport, crate::errors::CbPricingError> {
    if !spec.maturity_years.is_finite()
        || spec.maturity_years <= 0.0
        || !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.volatility.is_finite()
        || spec.volatility < 0.0
        || !spec.risk_free_rate.is_finite()
        || !spec.dividend_yield.is_finite()
        || !spec.credit_spread.is_finite()
        || spec.credit_spread < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "mandatory-convertible market inputs are outside their finite domain".into(),
        ));
    }
    if spec.coupon_schedule.iter().any(|(time, amount)| {
        !time.is_finite()
            || *time <= 0.0
            || *time > spec.maturity_years + 1e-12
            || !amount.is_finite()
            || *amount < 0.0
    }) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "mandatory-convertible coupon schedule is invalid".into(),
        ));
    }
    match spec.payoff {
        MandatoryConvertiblePayoffKind::Percs {
            conversion_ratio,
            cap_price,
        } if !conversion_ratio.is_finite()
            || conversion_ratio <= 0.0
            || !cap_price.is_finite()
            || cap_price <= 0.0 =>
        {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "PERCS conversion ratio and cap price must be finite and positive".into(),
            ));
        }
        MandatoryConvertiblePayoffKind::Decs {
            par_amount,
            lower_conversion_price,
            upper_conversion_price,
        } if !par_amount.is_finite()
            || par_amount <= 0.0
            || !lower_conversion_price.is_finite()
            || lower_conversion_price <= 0.0
            || !upper_conversion_price.is_finite()
            || upper_conversion_price <= lower_conversion_price =>
        {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "DECS par and conversion prices are invalid".into(),
            ));
        }
        _ => {}
    }

    let (upper_conversion_ratio, lower_conversion_ratio) =
        mandatory_conversion_ratios(&spec.payoff);
    let discount_rate = spec.risk_free_rate + spec.credit_spread;
    let fixed_income_coupon_pv = spec
        .coupon_schedule
        .iter()
        .copied()
        .map(|(time, amount)| amount * (-discount_rate * time).exp())
        .sum::<f64>();
    let forward_equity_leg_pv =
        upper_conversion_ratio * spec.spot * (-spec.dividend_yield * spec.maturity_years).exp();
    let embedded_option_leg_pv = mandatory_option_leg::<f64>(
        spec.spot,
        spec.volatility,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        &spec.payoff,
    );
    let total_price = fixed_income_coupon_pv + forward_equity_leg_pv + embedded_option_leg_pv;

    let spot_ad = Dual2::<1>::variable(spec.spot, 0);
    let value_spot = mandatory_total_value(spec, spot_ad, Dual2::<1>::from_f64(spec.volatility));
    let vol_ad = Dual::<1>::variable(spec.volatility, 0);
    let value_vol = mandatory_total_value(spec, Dual::<1>::from_f64(spec.spot), vol_ad);
    if !total_price.is_finite()
        || !fixed_income_coupon_pv.is_finite()
        || !forward_equity_leg_pv.is_finite()
        || !embedded_option_leg_pv.is_finite()
        || !upper_conversion_ratio.is_finite()
        || !lower_conversion_ratio.is_finite()
        || !value_spot.d1[0].is_finite()
        || !value_spot.d2[0][0].is_finite()
        || !value_vol.d[0].is_finite()
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(MandatoryConvertibleValuationReport {
        fixed_income_coupon_pv,
        forward_equity_leg_pv,
        embedded_option_leg_pv,
        total_price,
        delta: value_spot.d1[0],
        gamma: value_spot.d2[0][0],
        vega: value_vol.d[0],
        upper_conversion_ratio,
        lower_conversion_ratio,
    })
}

/// Inputs for an accreting, putable and callable zero-coupon convertible (LYON).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AccretingLyonSpec {
    pub spot: f64,
    pub conversion_ratio: f64,
    pub issue_price: f64,
    pub accreting_yield: f64,
    pub maturity_years: f64,
    pub call_protection_years: f64,
    pub call_premium_over_accreted_pct: f64,
    pub put_dates_years: [f64; 3],
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub steps: usize,
}

/// Valuation decomposition and sensitivities for an accreting LYON.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AccretingLyonReport {
    pub maturity_accreted_par: f64,
    pub straight_accreting_bond_floor: f64,
    pub putable_bond_floor: f64,
    pub total_lyon_price: f64,
    pub embedded_put_value: f64,
    pub conversion_and_call_option_value: f64,
    pub initial_parity: f64,
    pub yield_to_maturity_if_unconverted: f64,
    pub delta: f64,
    pub accreting_yield_dv01: f64,
}

fn lyon_max<T: Real>(left: T, right: T) -> T {
    if left.val() >= right.val() {
        left
    } else {
        right
    }
}

/// Evaluate the generic CRR/TF tree used by the accreting LYON report.
/// `include_equity` toggles conversion and issuer-call features while
/// `include_puts` toggles holder puts on their nearest tree dates.
pub fn eval_lyon_tree<T: Real>(
    spot: T,
    accreting_yield: T,
    spec: &AccretingLyonSpec,
    include_equity: bool,
    include_puts: bool,
) -> T {
    let steps = spec.steps.max(8);
    let dt = spec.maturity_years / steps as f64;
    let up = (spec.volatility * dt.sqrt()).exp();
    let down = 1.0 / up.max(1e-15);
    let growth = ((spec.risk_free_rate - spec.dividend_yield) * dt).exp();
    let probability = if (up - down).abs() <= 1e-15 {
        0.5
    } else {
        ((growth - down) / (up - down)).clamp(0.0, 1.0)
    };
    let df_rf = (-spec.risk_free_rate * dt).exp();
    let df_credit = (-(spec.risk_free_rate + spec.credit_spread) * dt).exp();
    let mut put_steps = vec![false; steps + 1];
    if include_puts {
        for put_date in spec.put_dates_years.iter().copied() {
            if put_date > 0.0 && put_date < spec.maturity_years {
                let index = ((put_date / dt).round() as usize).min(steps);
                if index > 0 && index < steps {
                    put_steps[index] = true;
                }
            }
        }
    }

    let mut values = vec![T::zero(); steps + 1];
    let mut bonds = vec![T::zero(); steps + 1];
    let terminal_accreted =
        T::from_f64(spec.issue_price) * (accreting_yield * spec.maturity_years).exp();
    for j in 0..=steps {
        let stock_multiplier = up.powi(j as i32) * down.powi((steps - j) as i32);
        let stock = spot * T::from_f64(stock_multiplier);
        let conversion = T::from_f64(spec.conversion_ratio) * stock;
        if include_equity && conversion.val() >= terminal_accreted.val() {
            values[j] = conversion;
            bonds[j] = T::zero();
        } else {
            values[j] = terminal_accreted;
            bonds[j] = terminal_accreted;
        }
    }

    for index in (0..steps).rev() {
        let time = index as f64 * dt;
        let accreted = T::from_f64(spec.issue_price) * (accreting_yield * time).exp();
        let mut next_values = vec![T::zero(); index + 1];
        let mut next_bonds = vec![T::zero(); index + 1];
        for node in 0..=index {
            let expected_value = T::from_f64(probability) * values[node + 1]
                + T::from_f64(1.0 - probability) * values[node];
            let expected_bond = T::from_f64(probability) * bonds[node + 1]
                + T::from_f64(1.0 - probability) * bonds[node];
            let discounted_bond = T::from_f64(df_credit) * expected_bond;
            let mut value = T::from_f64(df_rf) * (expected_value - expected_bond) + discounted_bond;
            let mut bond = discounted_bond;

            if include_puts && put_steps[index] && value.val() < accreted.val() {
                value = accreted;
                bond = accreted;
            }

            if include_equity {
                let stock_multiplier = up.powi(node as i32) * down.powi((index - node) as i32);
                let stock = spot * T::from_f64(stock_multiplier);
                let conversion = T::from_f64(spec.conversion_ratio) * stock;
                if index as f64 * dt + 1e-12 >= spec.call_protection_years {
                    let call_price =
                        accreted * T::from_f64(1.0 + spec.call_premium_over_accreted_pct);
                    let cap = lyon_max(call_price, conversion);
                    if value.val() > cap.val() {
                        if conversion.val() >= call_price.val() {
                            value = conversion;
                            bond = T::zero();
                        } else {
                            value = call_price;
                            bond = bond.min_val(call_price).max_val(T::zero());
                        }
                    }
                }
                if conversion.val() >= value.val() {
                    value = conversion;
                    bond = T::zero();
                }
            }
            next_values[node] = value;
            next_bonds[node] = bond;
        }
        values = next_values;
        bonds = next_bonds;
    }
    values[0]
}

/// Price an accreting putable/callable LYON and report its decomposition.
pub fn price_accreting_lyon_convertible(
    spec: &AccretingLyonSpec,
) -> Result<AccretingLyonReport, crate::errors::CcbError> {
    let finite = [
        spec.spot,
        spec.conversion_ratio,
        spec.issue_price,
        spec.accreting_yield,
        spec.maturity_years,
        spec.call_protection_years,
        spec.call_premium_over_accreted_pct,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && all_finite(&spec.put_dates_years);
    if !finite
        || spec.spot <= 0.0
        || spec.conversion_ratio <= 0.0
        || spec.issue_price <= 0.0
        || spec.accreting_yield < 0.0
        || spec.maturity_years <= 0.0
        || spec.call_protection_years < 0.0
        || spec.call_protection_years > spec.maturity_years
        || spec.call_premium_over_accreted_pct < 0.0
        || spec.credit_spread < 0.0
        || spec.volatility <= 0.0
        || !(8..=2_000).contains(&spec.steps)
        || spec.put_dates_years.iter().any(|value| *value < 0.0)
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "accreting LYON inputs are outside their finite domain".into(),
        ));
    }

    let maturity_accreted_par =
        spec.issue_price * (spec.accreting_yield * spec.maturity_years).exp();
    let straight_accreting_bond_floor = eval_lyon_tree(
        Dual::<1>::from_f64(spec.spot),
        Dual::<1>::from_f64(spec.accreting_yield),
        spec,
        false,
        false,
    )
    .val();
    let putable_bond_floor = eval_lyon_tree(
        Dual::<1>::from_f64(spec.spot),
        Dual::<1>::from_f64(spec.accreting_yield),
        spec,
        false,
        true,
    )
    .val();
    let spot_ad = Dual::<1>::variable(spec.spot, 0);
    let value_ad = eval_lyon_tree(
        spot_ad,
        Dual::<1>::from_f64(spec.accreting_yield),
        spec,
        true,
        true,
    );
    let yield_ad = eval_lyon_tree(
        Dual::<1>::from_f64(spec.spot),
        Dual::<1>::variable(spec.accreting_yield, 0),
        spec,
        true,
        true,
    );
    let total_lyon_price = value_ad.val();
    let delta = value_ad.d[0];
    let accreting_yield_dv01 = 1e-4 * yield_ad.d[0];
    let embedded_put_value = putable_bond_floor - straight_accreting_bond_floor;
    let conversion_and_call_option_value = total_lyon_price - putable_bond_floor;
    let initial_parity = spec.conversion_ratio * spec.spot;
    let yield_to_maturity_if_unconverted =
        (maturity_accreted_par / total_lyon_price).ln() / spec.maturity_years;
    let outputs = [
        maturity_accreted_par,
        straight_accreting_bond_floor,
        putable_bond_floor,
        total_lyon_price,
        embedded_put_value,
        conversion_and_call_option_value,
        initial_parity,
        yield_to_maturity_if_unconverted,
        delta,
        accreting_yield_dv01,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(AccretingLyonReport {
        maturity_accreted_par,
        straight_accreting_bond_floor,
        putable_bond_floor,
        total_lyon_price,
        embedded_put_value,
        conversion_and_call_option_value,
        initial_parity,
        yield_to_maturity_if_unconverted,
        delta,
        accreting_yield_dv01,
    })
}

/// Structural firm-value convertible-bond inputs following the
/// Brennan--Schwartz capital-structure formulation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrennanSchwartzFirmCbSpec {
    pub firm_value: f64,
    pub asset_volatility: f64,
    pub asset_payout_yield: f64,
    pub risk_free_rate: f64,
    pub maturity_years: f64,
    pub initial_shares_outstanding: f64,
    pub cb_bonds_outstanding: f64,
    pub cb_par_per_bond: f64,
    pub cb_annual_coupon_per_bond: f64,
    pub conversion_ratio_per_bond: f64,
    pub call_price_per_bond: Option<f64>,
    pub senior_debt_total_face: f64,
    pub bankruptcy_cost_fraction: f64,
    pub steps: usize,
}

/// Structural firm-value convertible-bond valuation and sensitivities.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrennanSchwartzFirmCbReport {
    pub per_bond_cb_price: f64,
    pub total_cb_issue_value: f64,
    pub senior_debt_value: f64,
    pub total_equity_value: f64,
    pub implied_stock_price_per_share: f64,
    pub endogenous_dilution_factor: f64,
    pub straight_risky_cb_floor_per_bond: f64,
    pub conversion_option_value_per_bond: f64,
    pub risk_neutral_bankruptcy_probability: f64,
    pub firm_asset_delta_per_bond: f64,
    pub implied_stock_delta_per_bond: f64,
}

/// Evaluate the AD-generic CRR firm-value tree.  The returned values are the
/// total convertible issue value, senior-debt value, and terminal
/// risk-neutral bankruptcy probability.
pub fn eval_bs_firm_tree<T: Real>(
    firm_value: T,
    spec: &BrennanSchwartzFirmCbSpec,
    allow_conversion_and_call: bool,
) -> (T, T, f64) {
    let steps = spec.steps;
    let dt = spec.maturity_years / steps as f64;
    let up = (spec.asset_volatility * dt.sqrt()).exp();
    let down = 1.0 / up.max(1e-15);
    let growth = ((spec.risk_free_rate - spec.asset_payout_yield) * dt).exp();
    let probability = ((growth - down) / (up - down).max(1e-15)).clamp(0.0, 1.0);
    let one_minus_probability = 1.0 - probability;
    let discount = (-spec.risk_free_rate * dt).exp();
    let cb_issue_face = spec.cb_bonds_outstanding * spec.cb_par_per_bond;
    let senior_face = spec.senior_debt_total_face;
    let coupon_step = spec.cb_bonds_outstanding * spec.cb_annual_coupon_per_bond * dt;
    let dilution = spec.cb_bonds_outstanding * spec.conversion_ratio_per_bond
        / (spec.initial_shares_outstanding
            + spec.cb_bonds_outstanding * spec.conversion_ratio_per_bond);

    let mut values = vec![T::zero(); steps + 1];
    let mut senior = vec![T::zero(); steps + 1];
    let mut bankruptcy_probability = 0.0;
    let mut terminal_probabilities = vec![0.0_f64; steps + 1];
    if one_minus_probability <= 1e-14 {
        terminal_probabilities[steps] = 1.0;
    } else {
        terminal_probabilities[0] = one_minus_probability.powi(steps as i32);
        for j in 1..=steps {
            terminal_probabilities[j] =
                terminal_probabilities[j - 1] * (steps - j + 1) as f64 / j as f64 * probability
                    / one_minus_probability;
        }
    }
    for j in 0..=steps {
        let asset = firm_value * T::from_f64(up.powi(j as i32) * down.powi((steps - j) as i32));
        let liquidation = asset * (1.0 - spec.bankruptcy_cost_fraction);
        let is_default = asset.val() < senior_face + cb_issue_face;
        if is_default {
            bankruptcy_probability += terminal_probabilities[j];
            let debt = liquidation.min_val(T::from_f64(senior_face));
            let cb = (liquidation - T::from_f64(senior_face)).max_val(T::zero());
            senior[j] = debt;
            values[j] = cb;
        } else {
            senior[j] = T::from_f64(senior_face);
            let residual = asset - T::from_f64(senior_face);
            let contractual = T::from_f64(cb_issue_face + coupon_step);
            values[j] = if allow_conversion_and_call {
                contractual.max_val(T::from_f64(dilution) * residual)
            } else {
                residual.min_val(contractual).max_val(T::zero())
            };
        }
    }
    bankruptcy_probability = bankruptcy_probability.clamp(0.0, 1.0);

    for n in (0..steps).rev() {
        let mut next_values = vec![T::zero(); n + 1];
        let mut next_senior = vec![T::zero(); n + 1];
        for j in 0..=n {
            let expected_value = T::from_f64(probability) * values[j + 1]
                + T::from_f64(one_minus_probability) * values[j];
            let expected_senior = T::from_f64(probability) * senior[j + 1]
                + T::from_f64(one_minus_probability) * senior[j];
            let mut cb_value = T::from_f64(discount) * expected_value;
            let debt_value = T::from_f64(discount) * expected_senior;
            if n > 0 {
                cb_value += T::from_f64(coupon_step);
            }
            let asset = firm_value * T::from_f64(up.powi(j as i32) * down.powi((n - j) as i32));
            let residual = (asset - debt_value).max_val(T::zero());
            if allow_conversion_and_call {
                let conversion = T::from_f64(dilution) * residual;
                if let Some(call_per_bond) = spec.call_price_per_bond {
                    let call_total = spec.cb_bonds_outstanding * call_per_bond;
                    cb_value = cb_value.min_val(T::from_f64(call_total).max_val(conversion));
                }
                cb_value = cb_value.max_val(conversion);
            } else {
                cb_value = cb_value.min_val(residual);
            }
            next_values[j] = cb_value.max_val(T::zero());
            next_senior[j] = debt_value.max_val(T::zero());
        }
        values = next_values;
        senior = next_senior;
    }
    (values[0], senior[0], bankruptcy_probability)
}

/// Price a Brennan--Schwartz structural firm-value convertible bond and
/// expose endogenous dilution, decomposition, and AD deltas.
pub fn price_brennan_schwartz_firm_value_cb(
    spec: &BrennanSchwartzFirmCbSpec,
) -> Result<BrennanSchwartzFirmCbReport, crate::errors::CcbError> {
    let finite = [
        spec.firm_value,
        spec.asset_volatility,
        spec.asset_payout_yield,
        spec.risk_free_rate,
        spec.maturity_years,
        spec.initial_shares_outstanding,
        spec.cb_bonds_outstanding,
        spec.cb_par_per_bond,
        spec.cb_annual_coupon_per_bond,
        spec.conversion_ratio_per_bond,
        spec.senior_debt_total_face,
        spec.bankruptcy_cost_fraction,
    ]
    .iter()
    .all(|value| value.is_finite());
    if !finite
        || spec.firm_value <= 0.0
        || spec.asset_volatility <= 0.0
        || spec.asset_payout_yield < 0.0
        || spec.maturity_years <= 0.0
        || spec.initial_shares_outstanding <= 0.0
        || spec.cb_bonds_outstanding <= 0.0
        || spec.cb_par_per_bond <= 0.0
        || spec.cb_annual_coupon_per_bond < 0.0
        || spec.conversion_ratio_per_bond <= 0.0
        || spec.senior_debt_total_face < 0.0
        || !(0.0..=0.95).contains(&spec.bankruptcy_cost_fraction)
        || !(8..=2_000).contains(&spec.steps)
        || spec
            .call_price_per_bond
            .is_some_and(|call| !call.is_finite() || call <= 0.0)
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "Brennan-Schwartz firm-value inputs are outside their finite domain".into(),
        ));
    }

    let dilution = spec.cb_bonds_outstanding * spec.conversion_ratio_per_bond
        / (spec.initial_shares_outstanding
            + spec.cb_bonds_outstanding * spec.conversion_ratio_per_bond);
    let value_ad = eval_bs_firm_tree(Dual::<1>::variable(spec.firm_value, 0), spec, true);
    let straight = eval_bs_firm_tree(Dual::<1>::from_f64(spec.firm_value), spec, false);
    let total_cb_issue_value = value_ad.0.val();
    let senior_debt_value = value_ad.1.val();
    let total_equity_value =
        (spec.firm_value - senior_debt_value - total_cb_issue_value).max(1e-12);
    let implied_stock_price_per_share = total_equity_value / spec.initial_shares_outstanding;
    let firm_asset_delta_per_bond = value_ad.0.d[0] / spec.cb_bonds_outstanding;
    let equity_delta = (1.0 - value_ad.1.d[0] - value_ad.0.d[0]) / spec.initial_shares_outstanding;
    let implied_stock_delta_per_bond = firm_asset_delta_per_bond / equity_delta.max(1e-12);
    let straight_risky_cb_floor_per_bond = straight.0.val() / spec.cb_bonds_outstanding;
    let per_bond_cb_price = total_cb_issue_value / spec.cb_bonds_outstanding;
    let conversion_option_value_per_bond =
        (per_bond_cb_price - straight_risky_cb_floor_per_bond).max(0.0);
    let outputs = [
        per_bond_cb_price,
        total_cb_issue_value,
        senior_debt_value,
        total_equity_value,
        implied_stock_price_per_share,
        dilution,
        straight_risky_cb_floor_per_bond,
        conversion_option_value_per_bond,
        value_ad.2,
        firm_asset_delta_per_bond,
        implied_stock_delta_per_bond,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(BrennanSchwartzFirmCbReport {
        per_bond_cb_price,
        total_cb_issue_value,
        senior_debt_value,
        total_equity_value,
        implied_stock_price_per_share,
        endogenous_dilution_factor: dilution,
        straight_risky_cb_floor_per_bond,
        conversion_option_value_per_bond,
        risk_neutral_bankruptcy_probability: value_ad.2,
        firm_asset_delta_per_bond,
        implied_stock_delta_per_bond,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetachableWarrantCbSpec {
    pub spot_price: f64,
    pub warrant_exercise_price: f64,
    pub warrants_per_100_par_bond: f64,
    pub shares_per_warrant: f64,
    pub existing_shares_outstanding_million: f64,
    pub total_bond_issue_par_million_cny: f64,
    pub bond_maturity_years: f64,
    pub warrant_expiry_years: f64,
    pub bond_annual_coupon_rate: f64,
    pub straight_bond_ytm: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub secondary_bond_market_price_100: f64,
    pub secondary_single_warrant_market_price: f64,
}

impl DetachableWarrantCbSpec {
    /// Seed a hypothetical detachable package, not an inferred warrant contract.
    /// Use the conversion price as exercise price, one share per warrant and
    /// 100/exercise-price warrants per bond. Assume 1,000 million existing shares
    /// and issue par, a 1% coupon, 4% straight yield, 2.5% risk-free rate and no
    /// dividends. The engine floor and option component proxy stripped quotes;
    /// the single-warrant quote has a 0.01 floor. Expiry is at most three years,
    /// and missing equity volatility defaults to 30%.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let warrant_exercise_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let warrants_per_100_par_bond = 100.0 / warrant_exercise_price;
        let spec = Self {
            spot_price: ctx.market.spot,
            warrant_exercise_price,
            warrants_per_100_par_bond,
            shares_per_warrant: 1.0,
            existing_shares_outstanding_million: 1_000.0,
            total_bond_issue_par_million_cny: 1_000.0,
            bond_maturity_years: bridge.remaining_maturity_years,
            warrant_expiry_years: bridge.remaining_maturity_years.min(3.0),
            bond_annual_coupon_rate: 0.01,
            straight_bond_ytm: 0.04,
            risk_free_rate: 0.025,
            dividend_yield: 0.0,
            equity_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility),
            secondary_bond_market_price_100: bridge.engine_bond_floor_per_100,
            secondary_single_warrant_market_price: (bridge.engine_equity_option_value_per_100
                / warrants_per_100_par_bond)
                .max(0.01),
        };
        evaluate_detachable_warrant_cb_and_stripping_arbitrage(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DetachableWarrantCbReport {
    pub stripped_straight_bond_theoretical_value_100: f64,
    pub total_new_shares_if_exercised_million: f64,
    pub galai_schneller_dilution_factor: f64,
    pub undiluted_single_warrant_bs_value: f64,
    pub dilution_adjusted_single_warrant_value: f64,
    pub detached_warrant_package_theoretical_value_100: f64,
    pub combined_theoretical_package_value_100: f64,
    pub combined_secondary_market_package_price_100: f64,
    pub primary_subscription_stripping_profit_100: f64,
    pub implied_bond_credit_spread_bps: f64,
    pub gross_secondary_financing_cash_inflow_million_cny: f64,
}

pub fn evaluate_detachable_warrant_cb_and_stripping_arbitrage(
    spec: &DetachableWarrantCbSpec,
) -> Result<DetachableWarrantCbReport, crate::errors::CcbError> {
    let numeric_inputs = [
        spec.spot_price,
        spec.warrant_exercise_price,
        spec.warrants_per_100_par_bond,
        spec.shares_per_warrant,
        spec.existing_shares_outstanding_million,
        spec.total_bond_issue_par_million_cny,
        spec.bond_maturity_years,
        spec.warrant_expiry_years,
        spec.bond_annual_coupon_rate,
        spec.straight_bond_ytm,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.secondary_bond_market_price_100,
        spec.secondary_single_warrant_market_price,
    ];
    if !all_finite(&numeric_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "detachable warrant convertible-bond inputs must be finite".into(),
        ));
    }
    if spec.spot_price <= 0.0
        || spec.warrant_exercise_price <= 0.0
        || spec.warrants_per_100_par_bond <= 0.0
        || spec.shares_per_warrant <= 0.0
        || spec.existing_shares_outstanding_million <= 0.0
        || spec.total_bond_issue_par_million_cny <= 0.0
        || !(0.0 < spec.bond_maturity_years && spec.bond_maturity_years <= 15.0)
        || !(0.0 < spec.warrant_expiry_years
            && spec.warrant_expiry_years <= spec.bond_maturity_years)
        || !(0.0..=0.20).contains(&spec.bond_annual_coupon_rate)
        || !(0.0 < spec.straight_bond_ytm && spec.straight_bond_ytm <= 0.25)
        || !(-0.02..=0.15).contains(&spec.risk_free_rate)
        || !(0.0..=0.15).contains(&spec.dividend_yield)
        || !(0.0 < spec.equity_volatility && spec.equity_volatility <= 2.5)
        || spec.secondary_bond_market_price_100 <= 0.0
        || spec.secondary_single_warrant_market_price <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "detachable warrant convertible-bond inputs are outside their domains".into(),
        ));
    }

    let n_years = spec.bond_maturity_years.ceil() as usize;
    let mut stripped_straight_bond_theoretical_value_100 = 0.0;
    for k in 1..=n_years {
        let t_k = spec.bond_maturity_years - (n_years - k) as f64;
        if t_k > 0.0 {
            stripped_straight_bond_theoretical_value_100 +=
                100.0 * spec.bond_annual_coupon_rate * (-spec.straight_bond_ytm * t_k).exp();
        }
    }
    stripped_straight_bond_theoretical_value_100 +=
        100.0 * (-spec.straight_bond_ytm * spec.bond_maturity_years).exp();

    let total_certificates_million = spec.total_bond_issue_par_million_cny / 100.0;
    let total_new_shares_if_exercised_million =
        total_certificates_million * spec.warrants_per_100_par_bond * spec.shares_per_warrant;
    let galai_schneller_dilution_factor = spec.existing_shares_outstanding_million
        / (spec.existing_shares_outstanding_million + total_new_shares_if_exercised_million);
    let call_per_share = ql_vol::black_scholes_price(
        spec.spot_price,
        spec.warrant_exercise_price,
        spec.equity_volatility,
        spec.warrant_expiry_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        true,
    );
    let undiluted_single_warrant_bs_value = spec.shares_per_warrant * call_per_share;
    let dilution_adjusted_single_warrant_value =
        galai_schneller_dilution_factor * undiluted_single_warrant_bs_value;
    let detached_warrant_package_theoretical_value_100 =
        spec.warrants_per_100_par_bond * dilution_adjusted_single_warrant_value;
    let combined_theoretical_package_value_100 = stripped_straight_bond_theoretical_value_100
        + detached_warrant_package_theoretical_value_100;
    let combined_secondary_market_package_price_100 = spec.secondary_bond_market_price_100
        + spec.warrants_per_100_par_bond * spec.secondary_single_warrant_market_price;
    let primary_subscription_stripping_profit_100 =
        combined_secondary_market_package_price_100 - 100.0;
    let implied_bond_credit_spread_bps = 10_000.0 * (spec.straight_bond_ytm - spec.risk_free_rate);
    let gross_secondary_financing_cash_inflow_million_cny =
        total_new_shares_if_exercised_million * spec.warrant_exercise_price;
    let report = DetachableWarrantCbReport {
        stripped_straight_bond_theoretical_value_100,
        total_new_shares_if_exercised_million,
        galai_schneller_dilution_factor,
        undiluted_single_warrant_bs_value,
        dilution_adjusted_single_warrant_value,
        detached_warrant_package_theoretical_value_100,
        combined_theoretical_package_value_100,
        combined_secondary_market_package_price_100,
        primary_subscription_stripping_profit_100,
        implied_bond_credit_spread_bps,
        gross_secondary_financing_cash_inflow_million_cny,
    };
    if [
        report.stripped_straight_bond_theoretical_value_100,
        report.total_new_shares_if_exercised_million,
        report.galai_schneller_dilution_factor,
        report.undiluted_single_warrant_bs_value,
        report.dilution_adjusted_single_warrant_value,
        report.detached_warrant_package_theoretical_value_100,
        report.combined_theoretical_package_value_100,
        report.combined_secondary_market_package_price_100,
        report.primary_subscription_stripping_profit_100,
        report.implied_bond_credit_spread_bps,
        report.gross_secondary_financing_cash_inflow_million_cny,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "detachable warrant convertible-bond result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDeepOtmFourComponentDecompositionSpec {
    pub cb_market_price_100: f64,
    pub pure_bond_floor_100: f64,
    pub current_conversion_parity_100: f64,
    pub post_reset_target_parity_100: f64,
    pub remaining_maturity_years: f64,
    pub time_to_put_window_years: f64,
    pub put_execution_price_100: f64,
    pub risk_free_rate: f64,
    pub stock_volatility: f64,
    pub board_downward_reset_execution_probability: f64,
    pub put_trigger_touch_probability: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDeepOtmFourComponentDecompositionReport {
    pub unadjusted_deep_otm_call_value_100: f64,
    pub post_reset_atm_call_value_100: f64,
    pub full_reset_option_uplift_100: f64,
    pub expected_downward_reset_option_value_100: f64,
    pub discounted_put_floor_100: f64,
    pub conditional_put_protection_value_100: f64,
    pub four_component_theoretical_cb_value_100: f64,
    pub market_implied_total_embedded_optionality_100: f64,
    pub reset_and_put_share_of_total_optionality_ratio: f64,
    pub theoretical_minus_market_mispricing_100: f64,
}

pub fn evaluate_cb_deep_otm_four_component_option_decomposition(
    spec: &CbDeepOtmFourComponentDecompositionSpec,
) -> Result<CbDeepOtmFourComponentDecompositionReport, crate::errors::CcbError> {
    if !spec.cb_market_price_100.is_finite()
        || !(70.0..=160.0).contains(&spec.cb_market_price_100)
        || !spec.pure_bond_floor_100.is_finite()
        || !(60.0..=spec.cb_market_price_100).contains(&spec.pure_bond_floor_100)
        || !spec.current_conversion_parity_100.is_finite()
        || !(20.0..=95.0).contains(&spec.current_conversion_parity_100)
        || !spec.post_reset_target_parity_100.is_finite()
        || spec.post_reset_target_parity_100 <= spec.current_conversion_parity_100
        || spec.post_reset_target_parity_100 > 110.0
        || !spec.remaining_maturity_years.is_finite()
        || !(0.25..=6.0).contains(&spec.remaining_maturity_years)
        || spec.remaining_maturity_years <= 0.25
        || !spec.time_to_put_window_years.is_finite()
        || !(0.0..=spec.remaining_maturity_years).contains(&spec.time_to_put_window_years)
        || spec.time_to_put_window_years <= 0.0
        || !spec.put_execution_price_100.is_finite()
        || !(95.0..=110.0).contains(&spec.put_execution_price_100)
        || !spec.risk_free_rate.is_finite()
        || !(0.0..=0.15).contains(&spec.risk_free_rate)
        || !spec.stock_volatility.is_finite()
        || !(0.05..=1.50).contains(&spec.stock_volatility)
        || spec.stock_volatility <= 0.05
        || !spec.board_downward_reset_execution_probability.is_finite()
        || !(0.0..=1.0).contains(&spec.board_downward_reset_execution_probability)
        || !spec.put_trigger_touch_probability.is_finite()
        || !(0.0..=1.0).contains(&spec.put_trigger_touch_probability)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB deep-OTM decomposition inputs violate their finite domains".into(),
        ));
    }

    let bs_call = |s: f64, k: f64, t: f64, r: f64, sigma: f64| {
        let vol_sqrt_t = sigma * t.sqrt();
        let d1 = ((s / k).ln() + (r + 0.5 * sigma * sigma) * t) / vol_sqrt_t;
        let d2 = d1 - vol_sqrt_t;
        s * ql_math::distributions::norm_cdf(d1)
            - k * (-r * t).exp() * ql_math::distributions::norm_cdf(d2)
    };
    let unadjusted_deep_otm_call_value_100 = bs_call(
        spec.current_conversion_parity_100,
        spec.pure_bond_floor_100,
        spec.remaining_maturity_years,
        spec.risk_free_rate,
        spec.stock_volatility,
    );
    let post_reset_atm_call_value_100 = bs_call(
        spec.post_reset_target_parity_100,
        spec.pure_bond_floor_100,
        spec.remaining_maturity_years,
        spec.risk_free_rate,
        spec.stock_volatility,
    );
    let full_reset_option_uplift_100 =
        (post_reset_atm_call_value_100 - unadjusted_deep_otm_call_value_100).max(0.0);
    let expected_downward_reset_option_value_100 =
        spec.board_downward_reset_execution_probability * full_reset_option_uplift_100;
    let discounted_put_floor_100 =
        spec.put_execution_price_100 * (-spec.risk_free_rate * spec.time_to_put_window_years).exp();
    let conditional_put_protection_value_100 = (1.0
        - spec.board_downward_reset_execution_probability)
        * spec.put_trigger_touch_probability
        * (discounted_put_floor_100 - spec.pure_bond_floor_100).max(0.0);
    let four_component_theoretical_cb_value_100 = spec.pure_bond_floor_100
        + unadjusted_deep_otm_call_value_100
        + expected_downward_reset_option_value_100
        + conditional_put_protection_value_100;
    let market_implied_total_embedded_optionality_100 =
        spec.cb_market_price_100 - spec.pure_bond_floor_100;
    let total_modeled_optionality = unadjusted_deep_otm_call_value_100
        + expected_downward_reset_option_value_100
        + conditional_put_protection_value_100;
    let reset_and_put_share_of_total_optionality_ratio = (expected_downward_reset_option_value_100
        + conditional_put_protection_value_100)
        / total_modeled_optionality.max(1e-12);
    let theoretical_minus_market_mispricing_100 =
        four_component_theoretical_cb_value_100 - spec.cb_market_price_100;

    let report = CbDeepOtmFourComponentDecompositionReport {
        unadjusted_deep_otm_call_value_100,
        post_reset_atm_call_value_100,
        full_reset_option_uplift_100,
        expected_downward_reset_option_value_100,
        discounted_put_floor_100,
        conditional_put_protection_value_100,
        four_component_theoretical_cb_value_100,
        market_implied_total_embedded_optionality_100,
        reset_and_put_share_of_total_optionality_ratio,
        theoretical_minus_market_mispricing_100,
    };
    if [
        report.unadjusted_deep_otm_call_value_100,
        report.post_reset_atm_call_value_100,
        report.full_reset_option_uplift_100,
        report.expected_downward_reset_option_value_100,
        report.discounted_put_floor_100,
        report.conditional_put_protection_value_100,
        report.four_component_theoretical_cb_value_100,
        report.market_implied_total_embedded_optionality_100,
        report.reset_and_put_share_of_total_optionality_ratio,
        report.theoretical_minus_market_mispricing_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB deep-OTM decomposition result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Sum-of-parts valuation and cash funding assumptions for detachable warrants
/// versus an integrated convertible whose debt is extinguished on conversion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbWarrantBondVsIntegratedCbComparisonSpec {
    pub issue_par_million_yuan: f64,
    pub integrated_cb_bond_floor_per_100: f64,
    pub integrated_cb_embedded_option_per_100: f64,
    pub detachable_pure_bond_fair_value_per_100: f64,
    pub detached_warrant_fair_value_per_100_bond: f64,
    pub warrant_exercise_cash_cap_ratio_of_par: f64,
    pub warrant_in_the_money_exercise_probability: f64,
    pub integrated_cb_conversion_probability: f64,
    pub separate_listing_liquidity_unlock_bps: f64,
}

impl CbWarrantBondVsIntegratedCbComparisonSpec {
    /// Bridge the integrated bond floor and embedded option from engine analytics.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        issue_par_million_yuan: f64,
        detachable_pure_bond_fair_value_per_100: f64,
        detached_warrant_fair_value_per_100_bond: f64,
        warrant_exercise_cash_cap_ratio_of_par: f64,
        warrant_in_the_money_exercise_probability: f64,
        integrated_cb_conversion_probability: f64,
        separate_listing_liquidity_unlock_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            issue_par_million_yuan,
            integrated_cb_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(50.0, 130.0),
            integrated_cb_embedded_option_per_100: bridge
                .engine_equity_option_value_per_100
                .clamp(0.0, 200.0),
            detachable_pure_bond_fair_value_per_100,
            detached_warrant_fair_value_per_100_bond,
            warrant_exercise_cash_cap_ratio_of_par,
            warrant_in_the_money_exercise_probability,
            integrated_cb_conversion_probability,
            separate_listing_liquidity_unlock_bps,
        };
        let _ = evaluate_cb_warrant_bond_vs_integrated_cb_comparison(&candidate)?;
        Ok(candidate)
    }
}

/// Separate-listing valuation uplift, cumulative funding, and surviving debt.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbWarrantBondVsIntegratedCbComparisonReport {
    pub integrated_cb_theoretical_dirty_price_per_100: f64,
    pub detachable_package_sum_of_parts_per_100: f64,
    pub decoupling_valuation_uplift_per_100: f64,
    pub expected_integrated_cb_retained_capital_million_yuan: f64,
    pub expected_warrant_secondary_cash_inflow_million_yuan: f64,
    pub expected_detachable_total_cumulative_funding_million_yuan: f64,
    pub expected_unconverted_debt_repayment_gap_million_yuan: f64,
    pub favors_detachable_structure_for_valuation: bool,
}

/// Compare valuation and gross cumulative funding without treating warrant
/// exercise proceeds as repayment or cancellation of the separate pure bond.
pub fn evaluate_cb_warrant_bond_vs_integrated_cb_comparison(
    spec: &CbWarrantBondVsIntegratedCbComparisonSpec,
) -> Result<CbWarrantBondVsIntegratedCbComparisonReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.issue_par_million_yuan,
        spec.integrated_cb_bond_floor_per_100,
        spec.integrated_cb_embedded_option_per_100,
        spec.detachable_pure_bond_fair_value_per_100,
        spec.detached_warrant_fair_value_per_100_bond,
        spec.warrant_exercise_cash_cap_ratio_of_par,
        spec.warrant_in_the_money_exercise_probability,
        spec.integrated_cb_conversion_probability,
        spec.separate_listing_liquidity_unlock_bps,
    ];
    let valid = all_finite(&finite_fields)
        && spec.issue_par_million_yuan > 0.0
        && (50.0..=130.0).contains(&spec.integrated_cb_bond_floor_per_100)
        && (0.0..=200.0).contains(&spec.integrated_cb_embedded_option_per_100)
        && (50.0..=130.0).contains(&spec.detachable_pure_bond_fair_value_per_100)
        && (0.0..=200.0).contains(&spec.detached_warrant_fair_value_per_100_bond)
        && spec.warrant_exercise_cash_cap_ratio_of_par > 0.0
        && spec.warrant_exercise_cash_cap_ratio_of_par <= 1.0
        && (0.0..=1.0).contains(&spec.warrant_in_the_money_exercise_probability)
        && (0.0..=1.0).contains(&spec.integrated_cb_conversion_probability)
        && (0.0..=1_000.0).contains(&spec.separate_listing_liquidity_unlock_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB detachable warrant versus integrated comparison input".into(),
        ));
    }
    let integrated_cb_theoretical_dirty_price_per_100 =
        spec.integrated_cb_bond_floor_per_100 + spec.integrated_cb_embedded_option_per_100;
    let detachable_package_sum_of_parts_per_100 = (spec.detachable_pure_bond_fair_value_per_100
        + spec.detached_warrant_fair_value_per_100_bond)
        * (1.0 + spec.separate_listing_liquidity_unlock_bps * 1.0e-4);
    let decoupling_valuation_uplift_per_100 =
        detachable_package_sum_of_parts_per_100 - integrated_cb_theoretical_dirty_price_per_100;
    let expected_integrated_cb_retained_capital_million_yuan =
        spec.issue_par_million_yuan * spec.integrated_cb_conversion_probability;
    let expected_warrant_secondary_cash_inflow_million_yuan = spec.issue_par_million_yuan
        * spec.warrant_exercise_cash_cap_ratio_of_par
        * spec.warrant_in_the_money_exercise_probability;
    let expected_detachable_total_cumulative_funding_million_yuan =
        spec.issue_par_million_yuan + expected_warrant_secondary_cash_inflow_million_yuan;
    let expected_unconverted_debt_repayment_gap_million_yuan =
        spec.issue_par_million_yuan * spec.integrated_cb_conversion_probability;
    let report = CbWarrantBondVsIntegratedCbComparisonReport {
        integrated_cb_theoretical_dirty_price_per_100,
        detachable_package_sum_of_parts_per_100,
        decoupling_valuation_uplift_per_100,
        expected_integrated_cb_retained_capital_million_yuan,
        expected_warrant_secondary_cash_inflow_million_yuan,
        expected_detachable_total_cumulative_funding_million_yuan,
        expected_unconverted_debt_repayment_gap_million_yuan,
        favors_detachable_structure_for_valuation: decoupling_valuation_uplift_per_100 > 0.0,
    };
    if [
        report.integrated_cb_theoretical_dirty_price_per_100,
        report.detachable_package_sum_of_parts_per_100,
        report.decoupling_valuation_uplift_per_100,
        report.expected_integrated_cb_retained_capital_million_yuan,
        report.expected_warrant_secondary_cash_inflow_million_yuan,
        report.expected_detachable_total_cumulative_funding_million_yuan,
        report.expected_unconverted_debt_repayment_gap_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB detachable warrant versus integrated comparison result is non-finite".into(),
        ));
    }
    Ok(report)
}
