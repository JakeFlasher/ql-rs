//! Horizon rolldown, asset-swap and Z-spread, FRN discount margin, inflation-linked, repo, futures CTD, rating migration, make-whole, recovery waterfall, and ASCOT basis analytics.

use super::{InstrumentError, ResolvedFixedRateBond, brc_log_price_ratio, cont_annuity};
use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_math::{brent_solve, norm_cdf, norm_pdf};
use serde::{Deserialize, Serialize};

/// Horizon assumptions for curve roll-down and parallel/twisted yield shocks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondHorizonScenarioSpec {
    pub horizon_years: f64,
    pub reinvestment_rate: f64,
    pub parallel_yield_shift: f64,
    pub short_end_twist_shift: f64,
    pub long_end_twist_shift: f64,
}

/// Decomposition of a bond's horizon total return.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondHorizonReturnBreakdown {
    pub initial_dirty_price: f64,
    pub initial_yield_to_maturity: f64,
    pub initial_modified_duration: f64,
    pub initial_convexity: f64,
    pub coupon_and_reinvestment_return: f64,
    pub pull_to_par_unchanged_yield_return: f64,
    pub curve_rolldown_return: f64,
    pub scenario_shift_return: f64,
    pub total_horizon_return: f64,
}

/// Duration-matched barbell versus bullet comparison and horizon outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondStructureComparisonReport {
    pub short_wing_weight: f64,
    pub long_wing_weight: f64,
    pub bullet_breakdown: BondHorizonReturnBreakdown,
    pub barbell_breakdown: BondHorizonReturnBreakdown,
    pub barbell_convexity_advantage: f64,
    pub bullet_yield_advantage: f64,
    pub breakeven_yield_volatility_annual: f64,
    pub barbell_outperformance_return: f64,
}

fn horizon_dirty_at_yield(bond: &ResolvedFixedRateBond, horizon: f64, yield_rate: f64) -> f64 {
    let base = 1.0 + yield_rate / bond.freq();
    if !base.is_finite() || base <= 0.0 {
        return f64::NAN;
    }
    bond.payment_times
        .iter()
        .enumerate()
        .filter(|(_, time)| **time > horizon)
        .map(|(index, time)| bond.cashflow_at(index) / base.powf((*time - horizon) * bond.freq()))
        .sum()
}

fn bond_horizon_breakdown(
    discount_curve: &impl YieldTermStructure<f64>,
    bond: &ResolvedFixedRateBond,
    short_maturity: f64,
    long_maturity: f64,
    scenario: &BondHorizonScenarioSpec,
) -> Result<BondHorizonReturnBreakdown, String> {
    let horizon = scenario.horizon_years;
    let initial_dirty_price = bond.dirty_price_from_curve(discount_curve);
    let initial_dirty_price = initial_dirty_price.val();
    if !initial_dirty_price.is_finite() || initial_dirty_price <= 0.0 {
        return Err("bond initial dirty price must be finite and positive".into());
    }
    let initial_yield_to_maturity = bond.yield_to_maturity(initial_dirty_price).val();
    let initial_modified_duration = bond.modified_duration(initial_yield_to_maturity);
    let initial_convexity = bond.convexity(initial_yield_to_maturity);
    if !initial_yield_to_maturity.is_finite()
        || !initial_modified_duration.is_finite()
        || !initial_convexity.is_finite()
    {
        return Err("bond curve risk measures are non-finite".into());
    }

    let coupon_amount_at_horizon = bond
        .payment_times
        .iter()
        .filter(|time| **time > 0.0 && **time <= horizon)
        .map(|time| {
            let coupon = bond.notional * bond.coupon_rate / bond.freq();
            coupon * (scenario.reinvestment_rate * (horizon - *time)).exp()
        })
        .sum::<f64>();
    let coupon_and_reinvestment_return = coupon_amount_at_horizon / initial_dirty_price;

    let unchanged_horizon_price = horizon_dirty_at_yield(bond, horizon, initial_yield_to_maturity);
    if !unchanged_horizon_price.is_finite() {
        return Err("unchanged-yield horizon price is non-finite".into());
    }
    let pull_to_par_unchanged_yield_return =
        (unchanged_horizon_price - initial_dirty_price) / initial_dirty_price;

    let rolled_price = bond
        .payment_times
        .iter()
        .enumerate()
        .filter(|(_, time)| **time > horizon)
        .map(|(index, time)| {
            bond.cashflow_at(index) * discount_curve.discount_factor(*time - horizon)
        })
        .sum::<f64>();
    if !rolled_price.is_finite() || rolled_price <= 0.0 {
        return Err("rolled-down price is non-finite or non-positive".into());
    }
    let curve_rolldown_return = (rolled_price - unchanged_horizon_price) / initial_dirty_price;

    let remaining_cashflows = bond
        .payment_times
        .iter()
        .enumerate()
        .filter(|(_, time)| **time > horizon)
        .count();
    if remaining_cashflows == 0 {
        return Err("bond has no cashflows after the horizon".into());
    }
    let frequency = bond.freq();
    let root_function =
        |yield_rate: f64| horizon_dirty_at_yield(bond, horizon, yield_rate) - rolled_price;
    let lower = -frequency + 1e-10;
    let upper = 5.0;
    let rolled_yield = brent_solve(root_function, lower, upper, 1e-13, 200)
        .map_err(|_| "rolled-down yield is not bracketed".to_string())?;
    let maturity = bond.payment_times.last().copied().unwrap_or(0.0);
    let denominator = (long_maturity - short_maturity).max(1e-6);
    let alpha = ((maturity - short_maturity) / denominator).clamp(0.0, 1.0);
    let scenario_yield_shift = scenario.parallel_yield_shift
        + (1.0 - alpha) * scenario.short_end_twist_shift
        + alpha * scenario.long_end_twist_shift;
    let scenario_price = horizon_dirty_at_yield(bond, horizon, rolled_yield + scenario_yield_shift);
    if !scenario_price.is_finite() {
        return Err("scenario horizon price is non-finite".into());
    }
    let scenario_shift_return = (scenario_price - rolled_price) / initial_dirty_price;
    let total_horizon_return = coupon_and_reinvestment_return
        + pull_to_par_unchanged_yield_return
        + curve_rolldown_return
        + scenario_shift_return;
    let direct_return =
        (coupon_amount_at_horizon + scenario_price - initial_dirty_price) / initial_dirty_price;
    if !total_horizon_return.is_finite() || !direct_return.is_finite() {
        return Err("bond horizon return is non-finite".into());
    }
    Ok(BondHorizonReturnBreakdown {
        initial_dirty_price,
        initial_yield_to_maturity,
        initial_modified_duration,
        initial_convexity,
        coupon_and_reinvestment_return,
        pull_to_par_unchanged_yield_return,
        curve_rolldown_return,
        scenario_shift_return,
        total_horizon_return,
    })
}

/// Evaluate horizon total returns and a duration-neutral barbell against a
/// bullet bond on a common initial discount curve.
pub fn evaluate_bond_rolldown_and_barbell_vs_bullet(
    discount_curve: &impl YieldTermStructure<f64>,
    short_wing: &ResolvedFixedRateBond,
    bullet: &ResolvedFixedRateBond,
    long_wing: &ResolvedFixedRateBond,
    scenario: &BondHorizonScenarioSpec,
) -> Result<BondStructureComparisonReport, String> {
    let scenario_values = [
        scenario.horizon_years,
        scenario.reinvestment_rate,
        scenario.parallel_yield_shift,
        scenario.short_end_twist_shift,
        scenario.long_end_twist_shift,
    ];
    if scenario_values.iter().any(|value| !value.is_finite()) || scenario.horizon_years <= 0.0 {
        return Err("horizon scenario fields must be finite and have positive horizon".into());
    }
    let maturity_of =
        |bond: &ResolvedFixedRateBond| bond.payment_times.last().copied().unwrap_or(0.0);
    let short_maturity = maturity_of(short_wing);
    let bullet_maturity = maturity_of(bullet);
    let long_maturity = maturity_of(long_wing);
    if [short_maturity, bullet_maturity, long_maturity]
        .iter()
        .any(|maturity| !maturity.is_finite() || *maturity <= scenario.horizon_years + 1e-6)
    {
        return Err("each bond must have maturity beyond the horizon".into());
    }

    let initial_metrics = |bond: &ResolvedFixedRateBond| -> Result<(f64, f64, f64), String> {
        let price = bond.dirty_price_from_curve(discount_curve).val();
        if !price.is_finite() || price <= 0.0 {
            return Err("bond dirty price must be finite and positive".into());
        }
        let ytm = bond.yield_to_maturity(price).val();
        let duration = bond.modified_duration(ytm);
        if !ytm.is_finite() || !duration.is_finite() {
            return Err("bond yield or duration is non-finite".into());
        }
        Ok((price, ytm, duration))
    };
    let (_, _, short_duration) = initial_metrics(short_wing)?;
    let (_, _, bullet_duration) = initial_metrics(bullet)?;
    let (_, _, long_duration) = initial_metrics(long_wing)?;
    if !(short_duration < bullet_duration && bullet_duration < long_duration) {
        return Err("bond durations must be strictly ordered short < bullet < long".into());
    }
    let denominator = long_duration - short_duration;
    if !denominator.is_finite() || denominator <= 1e-12 {
        return Err("barbell duration denominator is degenerate".into());
    }
    let short_wing_weight = (long_duration - bullet_duration) / denominator;
    let long_wing_weight = 1.0 - short_wing_weight;
    if !short_wing_weight.is_finite()
        || !long_wing_weight.is_finite()
        || short_wing_weight < 0.0
        || long_wing_weight < 0.0
    {
        return Err("barbell weights are invalid".into());
    }

    let bullet_breakdown = bond_horizon_breakdown(
        discount_curve,
        bullet,
        short_maturity,
        long_maturity,
        scenario,
    )?;
    let short_breakdown = bond_horizon_breakdown(
        discount_curve,
        short_wing,
        short_maturity,
        long_maturity,
        scenario,
    )?;
    let long_breakdown = bond_horizon_breakdown(
        discount_curve,
        long_wing,
        short_maturity,
        long_maturity,
        scenario,
    )?;
    let blend = |short_value: f64, long_value: f64| {
        short_wing_weight * short_value + long_wing_weight * long_value
    };
    let barbell_breakdown = BondHorizonReturnBreakdown {
        initial_dirty_price: blend(
            short_breakdown.initial_dirty_price,
            long_breakdown.initial_dirty_price,
        ),
        initial_yield_to_maturity: blend(
            short_breakdown.initial_yield_to_maturity,
            long_breakdown.initial_yield_to_maturity,
        ),
        initial_modified_duration: blend(
            short_breakdown.initial_modified_duration,
            long_breakdown.initial_modified_duration,
        ),
        initial_convexity: blend(
            short_breakdown.initial_convexity,
            long_breakdown.initial_convexity,
        ),
        coupon_and_reinvestment_return: blend(
            short_breakdown.coupon_and_reinvestment_return,
            long_breakdown.coupon_and_reinvestment_return,
        ),
        pull_to_par_unchanged_yield_return: blend(
            short_breakdown.pull_to_par_unchanged_yield_return,
            long_breakdown.pull_to_par_unchanged_yield_return,
        ),
        curve_rolldown_return: blend(
            short_breakdown.curve_rolldown_return,
            long_breakdown.curve_rolldown_return,
        ),
        scenario_shift_return: blend(
            short_breakdown.scenario_shift_return,
            long_breakdown.scenario_shift_return,
        ),
        total_horizon_return: blend(
            short_breakdown.total_horizon_return,
            long_breakdown.total_horizon_return,
        ),
    };
    let barbell_convexity_advantage =
        barbell_breakdown.initial_convexity - bullet_breakdown.initial_convexity;
    let bullet_yield_advantage =
        bullet_breakdown.initial_yield_to_maturity - barbell_breakdown.initial_yield_to_maturity;
    let breakeven_yield_volatility_annual =
        (2.0 * bullet_yield_advantage.max(0.0) / barbell_convexity_advantage.max(1e-12)).sqrt();
    let barbell_outperformance_return =
        barbell_breakdown.total_horizon_return - bullet_breakdown.total_horizon_return;
    let outputs = [
        short_wing_weight,
        long_wing_weight,
        barbell_convexity_advantage,
        bullet_yield_advantage,
        breakeven_yield_volatility_annual,
        barbell_outperformance_return,
    ];
    if outputs.iter().any(|value| !value.is_finite()) {
        return Err("barbell comparison result is non-finite".into());
    }
    Ok(BondStructureComparisonReport {
        short_wing_weight,
        long_wing_weight,
        bullet_breakdown,
        barbell_breakdown,
        barbell_convexity_advantage,
        bullet_yield_advantage,
        breakeven_yield_volatility_annual,
        barbell_outperformance_return,
    })
}

/// Inputs for the Calamos convertible-arbitrage breakeven and Greek
/// attribution decomposition.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalamosConvertibleArbitrageBreakevenSpec {
    pub spot_price: f64,
    pub conversion_ratio: f64,
    pub par_value: f64,
    pub coupon_rate: f64,
    pub stock_dividend_yield: f64,
    pub short_stock_rebate_rate: f64,
    pub stock_borrow_fee_rate: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub recovery_rate: f64,
    pub equity_volatility: f64,
    pub maturity_years: f64,
}

/// Conversion, investment-floor, Chinese-hedge carry, breakeven, and
/// credit/recovery Greek outputs for a convertible-arbitrage position.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalamosConvertibleArbitrageBreakevenReport {
    pub conversion_parity: f64,
    pub straight_bond_investment_floor: f64,
    pub theoretical_convertible_price: f64,
    pub conversion_premium_points: f64,
    pub conversion_premium_pct: f64,
    pub investment_premium_pct: f64,
    pub parity_delta: f64,
    pub share_hedge_ratio_per_bond: f64,
    pub dollar_gamma_1pct_move: f64,
    pub credit_omicron_per_1bp_spread: f64,
    pub recovery_upsilon_per_1pct_recovery: f64,
    pub annual_unhedged_yield_advantage_cash: f64,
    pub annual_chinese_hedge_net_carry_cash: f64,
    pub traditional_breakeven_years: f64,
    pub chinese_hedge_breakeven_years: f64,
}

/// Evaluate the closed-form Calamos (2003) and De Spiegeleer--Schoutens
/// (2014) convertible-arbitrage decomposition.
pub fn evaluate_calamos_convertible_arbitrage_breakeven(
    spec: &CalamosConvertibleArbitrageBreakevenSpec,
) -> Result<CalamosConvertibleArbitrageBreakevenReport, InstrumentError> {
    let finite_fields = [
        spec.spot_price,
        spec.conversion_ratio,
        spec.par_value,
        spec.coupon_rate,
        spec.stock_dividend_yield,
        spec.short_stock_rebate_rate,
        spec.stock_borrow_fee_rate,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.recovery_rate,
        spec.equity_volatility,
        spec.maturity_years,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (1.0..=10_000.0).contains(&spec.spot_price)
        && (0.01..=1_000.0).contains(&spec.conversion_ratio)
        && (10.0..=100_000.0).contains(&spec.par_value)
        && (0.01..=0.25).contains(&spec.coupon_rate)
        && (0.0..=0.15).contains(&spec.stock_dividend_yield)
        && (0.0..=0.15).contains(&spec.short_stock_rebate_rate)
        && (0.0..=0.15).contains(&spec.stock_borrow_fee_rate)
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && (0.0005..=0.30).contains(&spec.credit_spread)
        && (0.0..=0.90).contains(&spec.recovery_rate)
        && (0.05..=1.50).contains(&spec.equity_volatility)
        && (0.25..=30.0).contains(&spec.maturity_years);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid Calamos convertible-arbitrage input".into(),
        ));
    }

    let lambda = spec.credit_spread / (1.0 - spec.recovery_rate);
    let y_eff = spec.risk_free_rate + spec.credit_spread;
    let x = y_eff * spec.maturity_years;
    let discount = (-x).exp();
    // Join degree-10 Horner series near `x = 0` to the exact exponential
    // quotients via a quintic smoothstep on `[1e-3, 2e-3]` so value, delta,
    // and gamma remain C2 across zero, negative, and subnormal rates.
    let (annuity_factor, annuity_dv01_factor) = {
        let t = spec.maturity_years;
        let horner = |coeff: &[f64], z: f64| coeff.iter().rev().fold(0.0, |acc, &c| acc * z + c);
        let phi_series = |z: f64| {
            // (1 - exp(-z))/z = sum (-z)^n/(n+1)!
            horner(
                &[
                    1.0,
                    -0.5,
                    1.0 / 6.0,
                    -1.0 / 24.0,
                    1.0 / 120.0,
                    -1.0 / 720.0,
                    1.0 / 5040.0,
                    -1.0 / 40320.0,
                    1.0 / 362880.0,
                    -1.0 / 3628800.0,
                    1.0 / 39916800.0,
                ],
                z,
            )
        };
        let psi_series = |z: f64| {
            // (1 - (1+z)exp(-z))/z^2 = sum (-1)^n(n+1)z^n/(n+2)!
            horner(
                &[
                    0.5,
                    -1.0 / 3.0,
                    1.0 / 8.0,
                    -1.0 / 30.0,
                    1.0 / 144.0,
                    -1.0 / 840.0,
                    1.0 / 5760.0,
                    -1.0 / 45360.0,
                    1.0 / 403200.0,
                    -1.0 / 3991680.0,
                    1.0 / 43908480.0,
                ],
                z,
            )
        };
        let exact_phi = if y_eff == 0.0 {
            phi_series(x)
        } else {
            -(-x).exp_m1() / x
        };
        let ax = x.abs();
        let exact_psi = if y_eff == 0.0 {
            psi_series(x)
        } else if ax >= 1e-2 {
            (1.0 - (1.0 + x) * discount) / (x * x)
        } else {
            // Use expm1 to avoid losing the O(x^2) numerator around the blend interval.
            (-x - (1.0 + x) * (-x).exp_m1()) / (x * x)
        };
        let (phi, psi) = if ax <= 1e-3 {
            (phi_series(x), psi_series(x))
        } else if ax >= 2e-3 {
            (exact_phi, exact_psi)
        } else {
            let u = (ax - 1e-3) / 1e-3;
            let w = u * u * u * (u * (u * 6.0 - 15.0) + 10.0);
            (
                phi_series(x) * (1.0 - w) + exact_phi * w,
                psi_series(x) * (1.0 - w) + exact_psi * w,
            )
        };
        (t * phi, t * t * psi)
    };
    let conversion_parity = spec.conversion_ratio * spec.spot_price;
    let straight_bond_investment_floor =
        spec.par_value * spec.coupon_rate * annuity_factor + spec.par_value * discount;
    let dv01_floor = spec.par_value * spec.coupon_rate * annuity_dv01_factor
        + spec.maturity_years * spec.par_value * discount;
    // The investment floor is a present value; surrender its terminal value.
    let k_eff = straight_bond_investment_floor * (spec.risk_free_rate * spec.maturity_years).exp()
        / spec.conversion_ratio;
    if ![straight_bond_investment_floor, k_eff]
        .iter()
        .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::Valuation(
            "Calamos convertible-arbitrage scale is non-finite or underflowed".into(),
        ));
    }
    let sigma_sqrt_t = spec.equity_volatility * spec.maturity_years.sqrt();
    let d1 = (brc_log_price_ratio(spec.spot_price, k_eff)
        + (spec.risk_free_rate - spec.stock_dividend_yield
            + 0.5 * spec.equity_volatility * spec.equity_volatility)
            * spec.maturity_years)
        / sigma_sqrt_t;
    let d2 = d1 - sigma_sqrt_t;
    let nd1 = norm_cdf(d1);
    let nd2 = norm_cdf(d2);
    let w_conv = spec.conversion_ratio
        * (spec.spot_price * (-spec.stock_dividend_yield * spec.maturity_years).exp() * nd1
            - k_eff * (-spec.risk_free_rate * spec.maturity_years).exp() * nd2);
    let theoretical_convertible_price = straight_bond_investment_floor + w_conv;
    let parity_delta = (-spec.stock_dividend_yield * spec.maturity_years).exp() * nd1;
    let share_hedge_ratio_per_bond = spec.conversion_ratio * parity_delta;
    let dollar_gamma_1pct_move = 0.00005
        * conversion_parity
        * (-spec.stock_dividend_yield * spec.maturity_years).exp()
        * norm_pdf(d1)
        / sigma_sqrt_t;
    let debt_survival_weight = if d2 > 3.0 { norm_cdf(-d2) } else { 1.0 - nd2 };
    let credit_omicron_per_1bp_spread = -1e-4 * debt_survival_weight * dv01_floor;
    let recovery_upsilon_per_1pct_recovery = 0.01 * lambda * debt_survival_weight * dv01_floor;
    let conversion_premium_points = theoretical_convertible_price - conversion_parity;
    let conversion_premium_pct = conversion_premium_points / conversion_parity;
    let investment_premium_pct = (theoretical_convertible_price - straight_bond_investment_floor)
        / straight_bond_investment_floor;
    let annual_unhedged_yield_advantage_cash = (spec.par_value * spec.coupon_rate
        - conversion_parity * spec.stock_dividend_yield)
        .max(1e-4);
    let traditional_breakeven_years =
        conversion_premium_points / annual_unhedged_yield_advantage_cash;
    let annual_chinese_hedge_net_carry_cash = (spec.par_value * spec.coupon_rate
        + parity_delta
            * conversion_parity
            * (spec.short_stock_rebate_rate
                - spec.stock_dividend_yield
                - spec.stock_borrow_fee_rate))
        .max(1e-4);
    let chinese_hedge_breakeven_years =
        conversion_premium_points / annual_chinese_hedge_net_carry_cash;
    let report = CalamosConvertibleArbitrageBreakevenReport {
        conversion_parity,
        straight_bond_investment_floor,
        theoretical_convertible_price,
        conversion_premium_points,
        conversion_premium_pct,
        investment_premium_pct,
        parity_delta,
        share_hedge_ratio_per_bond,
        dollar_gamma_1pct_move,
        credit_omicron_per_1bp_spread,
        recovery_upsilon_per_1pct_recovery,
        annual_unhedged_yield_advantage_cash,
        annual_chinese_hedge_net_carry_cash,
        traditional_breakeven_years,
        chinese_hedge_breakeven_years,
    };
    let outputs = [
        report.conversion_parity,
        report.straight_bond_investment_floor,
        report.theoretical_convertible_price,
        report.conversion_premium_points,
        report.conversion_premium_pct,
        report.investment_premium_pct,
        report.parity_delta,
        report.share_hedge_ratio_per_bond,
        report.dollar_gamma_1pct_move,
        report.credit_omicron_per_1bp_spread,
        report.recovery_upsilon_per_1pct_recovery,
        report.annual_unhedged_yield_advantage_cash,
        report.annual_chinese_hedge_net_carry_cash,
        report.traditional_breakeven_years,
        report.chinese_hedge_breakeven_years,
    ];
    if outputs.iter().any(|value| !value.is_finite())
        || [
            report.conversion_parity,
            report.straight_bond_investment_floor,
            report.theoretical_convertible_price,
        ]
        .iter()
        .any(|value| *value < f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::Valuation(
            "Calamos convertible-arbitrage result is non-finite or underflowed".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondAssetSwapSpreadSpec {
    pub clean_market_price_100: f64,
    pub accrued_interest_100: f64,
    pub coupon_payment_times_years: Vec<f64>,
    pub coupon_amounts_per_100: Vec<f64>,
    pub redemption_principal_100: f64,
    pub swap_float_payment_times_years: Vec<f64>,
    pub swap_float_accrual_fractions: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondAssetSwapSpreadReport {
    pub dirty_market_price_100: f64,
    pub risk_free_bond_pv_100: f64,
    pub swap_annuity_pv01_per_100: f64,
    pub par_asset_swap_spread_bps: f64,
    pub market_value_asset_swap_spread_bps: f64,
    pub zero_volatility_z_spread_bps: f64,
    pub z_spread_minus_par_asw_basis_bps: f64,
}

pub fn evaluate_bond_par_and_market_value_asset_swap_spread(
    curve: &impl YieldTermStructure<f64>,
    spec: &BondAssetSwapSpreadSpec,
) -> Result<BondAssetSwapSpreadReport, InstrumentError> {
    if !spec.clean_market_price_100.is_finite()
        || spec.clean_market_price_100 <= 0.0
        || !spec.accrued_interest_100.is_finite()
        || !(0.0..25.0).contains(&spec.accrued_interest_100)
        || spec.coupon_payment_times_years.is_empty()
        || spec.coupon_payment_times_years.len() != spec.coupon_amounts_per_100.len()
        || spec
            .coupon_payment_times_years
            .iter()
            .any(|time| !time.is_finite() || *time <= 0.0 || *time > 50.0)
        || spec
            .coupon_amounts_per_100
            .iter()
            .any(|coupon| !coupon.is_finite() || !(0.0..=25.0).contains(coupon))
        || !spec.redemption_principal_100.is_finite()
        || !(spec.redemption_principal_100 > 0.0 && spec.redemption_principal_100 <= 150.0)
        || spec.swap_float_payment_times_years.is_empty()
        || spec.swap_float_payment_times_years.len() != spec.swap_float_accrual_fractions.len()
        || spec
            .swap_float_payment_times_years
            .iter()
            .any(|time| !time.is_finite() || *time <= 0.0 || *time > 50.0)
        || spec
            .swap_float_accrual_fractions
            .iter()
            .any(|accrual| !accrual.is_finite() || *accrual <= 0.0 || *accrual > 1.5)
    {
        return Err(InstrumentError::InvalidRequest(
            "asset-swap bond inputs are outside their domains".into(),
        ));
    }
    if spec
        .coupon_payment_times_years
        .windows(2)
        .any(|window| window[1] <= window[0])
        || spec
            .swap_float_payment_times_years
            .windows(2)
            .any(|window| window[1] <= window[0])
    {
        return Err(InstrumentError::InvalidRequest(
            "asset-swap payment times must be strictly increasing".into(),
        ));
    }
    let maturity_time = *spec
        .coupon_payment_times_years
        .last()
        .expect("coupon payment times validated non-empty");
    let swap_maturity_time = *spec
        .swap_float_payment_times_years
        .last()
        .expect("swap payment times validated non-empty");
    if (swap_maturity_time - maturity_time).abs() > 1e-12 {
        return Err(InstrumentError::InvalidRequest(
            "asset-swap legs must share a maturity time".into(),
        ));
    }

    let dirty_market_price_100 = spec.clean_market_price_100 + spec.accrued_interest_100;
    let mut risk_free_bond_pv_100 = 0.0;
    for (time, coupon) in spec
        .coupon_payment_times_years
        .iter()
        .zip(spec.coupon_amounts_per_100.iter())
    {
        risk_free_bond_pv_100 += coupon * curve.discount_factor(*time);
    }
    risk_free_bond_pv_100 += spec.redemption_principal_100 * curve.discount_factor(maturity_time);
    let mut swap_annuity_discounted_accrual_sum = 0.0;
    for (time, accrual) in spec
        .swap_float_payment_times_years
        .iter()
        .zip(spec.swap_float_accrual_fractions.iter())
    {
        swap_annuity_discounted_accrual_sum += accrual * curve.discount_factor(*time);
    }
    let swap_annuity_pv01_per_100 = 100.0 * swap_annuity_discounted_accrual_sum;
    if !swap_annuity_pv01_per_100.is_finite() || swap_annuity_pv01_per_100 <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "asset-swap annuity must be finite and positive".into(),
        ));
    }
    let par_asset_swap_spread_bps =
        10_000.0 * (risk_free_bond_pv_100 - dirty_market_price_100) / swap_annuity_pv01_per_100;
    let df_maturity = curve.discount_factor(maturity_time);
    let market_value_asset_swap_spread_bps = 10_000.0
        * (risk_free_bond_pv_100
            - dirty_market_price_100
            - (spec.redemption_principal_100 - dirty_market_price_100) * df_maturity)
        / ((dirty_market_price_100 / 100.0) * swap_annuity_pv01_per_100);
    let pv_with_z = |z: f64| {
        let mut pv = 0.0;
        for (time, coupon) in spec
            .coupon_payment_times_years
            .iter()
            .zip(spec.coupon_amounts_per_100.iter())
        {
            pv += coupon * curve.discount_factor(*time) * (-z * *time).exp();
        }
        pv + spec.redemption_principal_100
            * curve.discount_factor(maturity_time)
            * (-z * maturity_time).exp()
    };
    let lower_z = -0.15;
    let upper_z = 0.50;
    let lower_pv = pv_with_z(lower_z);
    let upper_pv = pv_with_z(upper_z);
    if !lower_pv.is_finite()
        || !upper_pv.is_finite()
        || dirty_market_price_100 > lower_pv
        || dirty_market_price_100 < upper_pv
    {
        return Err(InstrumentError::CalibrationBracket);
    }
    let pv_at_zero = pv_with_z(0.0);
    let z_spread = if dirty_market_price_100 == pv_at_zero {
        0.0
    } else {
        let mut low = lower_z;
        let mut high = upper_z;
        for _ in 0..80 {
            let mid = 0.5 * (low + high);
            let pv_mid = pv_with_z(mid);
            if !pv_mid.is_finite() {
                return Err(InstrumentError::InvalidRequest(
                    "asset-swap z-spread valuation is non-finite".into(),
                ));
            }
            if pv_mid > dirty_market_price_100 {
                low = mid;
            } else {
                high = mid;
            }
        }
        0.5 * (low + high)
    };
    let zero_volatility_z_spread_bps = 10_000.0 * z_spread;
    let z_spread_minus_par_asw_basis_bps = zero_volatility_z_spread_bps - par_asset_swap_spread_bps;
    let report = BondAssetSwapSpreadReport {
        dirty_market_price_100,
        risk_free_bond_pv_100,
        swap_annuity_pv01_per_100,
        par_asset_swap_spread_bps,
        market_value_asset_swap_spread_bps,
        zero_volatility_z_spread_bps,
        z_spread_minus_par_asw_basis_bps,
    };
    if [
        report.dirty_market_price_100,
        report.risk_free_bond_pv_100,
        report.swap_annuity_pv01_per_100,
        report.par_asset_swap_spread_bps,
        report.market_value_asset_swap_spread_bps,
        report.zero_volatility_z_spread_bps,
        report.z_spread_minus_par_asw_basis_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "asset-swap spread result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HorizonBondCarryRollSpec {
    pub bond_id: String,
    pub maturity_years: f64,
    pub coupon_rate: f64,
    pub payment_frequency_per_year: usize,
    pub expected_yield_change_bps: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HorizonBondReturnBreakdown {
    pub bond_id: String,
    pub initial_dirty_price: f64,
    pub initial_ytm: f64,
    pub modified_duration: f64,
    pub convexity: f64,
    pub coupon_carry_return: f64,
    pub pull_to_par_accretion_return: f64,
    pub rolldown_capital_gain_return: f64,
    pub yield_shift_duration_convexity_return: f64,
    pub total_expected_horizon_return: f64,
    pub breakeven_yield_widening_bps: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ButterflyBarbellerSpec {
    pub horizon_years: f64,
    pub short_wing: HorizonBondCarryRollSpec,
    pub belly_bullet: HorizonBondCarryRollSpec,
    pub long_wing: HorizonBondCarryRollSpec,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ButterflyTradeHorizonReport {
    pub short_wing_report: HorizonBondReturnBreakdown,
    pub belly_bullet_report: HorizonBondReturnBreakdown,
    pub long_wing_report: HorizonBondReturnBreakdown,
    pub short_wing_market_value_weight: f64,
    pub belly_bullet_market_value_weight: f64,
    pub long_wing_market_value_weight: f64,
    pub net_parallel_duration_exposure: f64,
    pub butterfly_net_convexity_advantage: f64,
    pub butterfly_expected_horizon_return: f64,
}

fn validate_horizon_bond_spec(
    bond: &HorizonBondCarryRollSpec,
    horizon_years: f64,
) -> Result<(), InstrumentError> {
    if bond.bond_id.is_empty() {
        return Err(InstrumentError::InvalidRequest(
            "bond_id must be non-empty".into(),
        ));
    }
    if !bond.maturity_years.is_finite() || bond.maturity_years <= horizon_years + 0.1 {
        return Err(InstrumentError::InvalidRequest(
            "maturity must exceed horizon by more than 0.1 years".into(),
        ));
    }
    if !bond.coupon_rate.is_finite() || bond.coupon_rate < 0.0 || bond.coupon_rate >= 0.50 {
        return Err(InstrumentError::InvalidRequest(
            "coupon rate must be finite and in [0, 0.50)".into(),
        ));
    }
    if !matches!(bond.payment_frequency_per_year, 1 | 2 | 4 | 12) {
        return Err(InstrumentError::InvalidRequest(
            "payment frequency must be one of 1, 2, 4, or 12".into(),
        ));
    }
    if !bond.expected_yield_change_bps.is_finite() || bond.expected_yield_change_bps.abs() > 2_000.0
    {
        return Err(InstrumentError::InvalidRequest(
            "expected yield change must be finite and within 2,000 bps".into(),
        ));
    }
    Ok(())
}

fn evaluate_single_horizon_bond(
    curve: &impl YieldTermStructure<f64>,
    horizon_years: f64,
    bond: &HorizonBondCarryRollSpec,
) -> Result<HorizonBondReturnBreakdown, InstrumentError> {
    let frequency = bond.payment_frequency_per_year as f64;
    let dt = 1.0 / frequency;
    let n_float = (bond.maturity_years * frequency).round();
    if !n_float.is_finite() || n_float < 1.0 || n_float > usize::MAX as f64 {
        return Err(InstrumentError::InvalidRequest(
            "coupon schedule has an unsupported number of periods".into(),
        ));
    }
    let n = (n_float as usize).max(1);
    let mut cashflows = Vec::with_capacity(n);
    for j in 1..=n {
        let t = bond.maturity_years - (n - j) as f64 * dt;
        if !t.is_finite() {
            return Err(InstrumentError::Valuation(
                "coupon time is non-finite".into(),
            ));
        }
        if t > 1e-9 {
            let cf = if j < n {
                100.0 * bond.coupon_rate * dt
            } else {
                100.0 * (1.0 + bond.coupon_rate * dt)
            };
            cashflows.push((t, cf));
        }
    }
    if cashflows.is_empty() {
        return Err(InstrumentError::Valuation(
            "coupon schedule contains no positive payment times".into(),
        ));
    }

    let mut initial_dirty_price = 0.0;
    for (time, cashflow) in &cashflows {
        let discount = curve.discount_factor(*time);
        if !discount.is_finite() || discount <= 0.0 {
            return Err(InstrumentError::Valuation(
                "curve discount factor is invalid".into(),
            ));
        }
        initial_dirty_price += *cashflow * discount;
    }
    if !initial_dirty_price.is_finite() || initial_dirty_price <= 0.0 {
        return Err(InstrumentError::Valuation(
            "initial dirty price is non-positive or non-finite".into(),
        ));
    }

    let price_at_yield = |yield_rate: f64| -> f64 {
        cashflows
            .iter()
            .map(|(time, cashflow)| *cashflow * (-yield_rate * *time).exp())
            .sum::<f64>()
    };
    let mut low = -0.10;
    let mut high = 0.80;
    let mut low_error = price_at_yield(low) - initial_dirty_price;
    let high_error = price_at_yield(high) - initial_dirty_price;
    if !low_error.is_finite() || !high_error.is_finite() {
        return Err(InstrumentError::Valuation(
            "yield bracket valuation is non-finite".into(),
        ));
    }
    if low_error * high_error > 0.0 {
        return Err(InstrumentError::Valuation(
            "initial yield is outside the bisection bracket".into(),
        ));
    }
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        let mid_error = price_at_yield(mid) - initial_dirty_price;
        if !mid_error.is_finite() {
            return Err(InstrumentError::Valuation(
                "yield bisection valuation is non-finite".into(),
            ));
        }
        if low_error.signum() == mid_error.signum() {
            low = mid;
            low_error = mid_error;
        } else {
            high = mid;
        }
    }
    let initial_ytm = 0.5 * (low + high);
    if !initial_ytm.is_finite() {
        return Err(InstrumentError::Valuation(
            "initial yield is non-finite".into(),
        ));
    }

    let mut duration_numerator = 0.0;
    let mut convexity_numerator = 0.0;
    for (time, cashflow) in &cashflows {
        let discounted_cashflow = *cashflow * (-initial_ytm * *time).exp();
        duration_numerator += *time * discounted_cashflow;
        convexity_numerator += *time * *time * discounted_cashflow;
    }
    let modified_duration = duration_numerator / initial_dirty_price;
    let convexity = convexity_numerator / initial_dirty_price;
    if !modified_duration.is_finite() || !convexity.is_finite() {
        return Err(InstrumentError::Valuation(
            "duration or convexity is non-finite".into(),
        ));
    }

    let discount_at_horizon = curve.discount_factor(horizon_years);
    if !discount_at_horizon.is_finite() || discount_at_horizon <= 0.0 {
        return Err(InstrumentError::Valuation(
            "horizon discount factor is invalid".into(),
        ));
    }
    let mut realized_cashflows_at_h = 0.0;
    let mut paid_coupon_dt = 0.0;
    let mut price_at_h_constant_ytm = 0.0;
    let mut price_at_h_static_curve = 0.0;
    for (time, cashflow) in &cashflows {
        if *time <= horizon_years + 1e-9 {
            let discount_at_payment = curve.discount_factor(*time);
            if !discount_at_payment.is_finite() || discount_at_payment <= 0.0 {
                return Err(InstrumentError::Valuation(
                    "payment discount factor is invalid".into(),
                ));
            }
            realized_cashflows_at_h += *cashflow * discount_at_payment / discount_at_horizon;
            paid_coupon_dt += dt;
        } else {
            let remaining_time = *time - horizon_years;
            let constant_discount = (-initial_ytm * remaining_time).exp();
            let static_discount = curve.discount_factor(remaining_time);
            if !constant_discount.is_finite()
                || !static_discount.is_finite()
                || static_discount <= 0.0
            {
                return Err(InstrumentError::Valuation(
                    "horizon price discount factor is invalid".into(),
                ));
            }
            price_at_h_constant_ytm += *cashflow * constant_discount;
            price_at_h_static_curve += *cashflow * static_discount;
        }
    }
    let coupon_carry_return = (realized_cashflows_at_h
        + 100.0 * bond.coupon_rate * (horizon_years - paid_coupon_dt).max(0.0))
        / initial_dirty_price;
    let total_constant_ytm_return = (realized_cashflows_at_h + price_at_h_constant_ytm
        - initial_dirty_price)
        / initial_dirty_price;
    let pull_to_par_accretion_return = total_constant_ytm_return - coupon_carry_return;
    let rolldown_capital_gain_return =
        (price_at_h_static_curve - price_at_h_constant_ytm) / initial_dirty_price;
    let dy = bond.expected_yield_change_bps * 1e-4;
    let yield_shift_duration_convexity_return = -modified_duration * dy + 0.5 * convexity * dy * dy;
    let total_expected_horizon_return = coupon_carry_return
        + pull_to_par_accretion_return
        + rolldown_capital_gain_return
        + yield_shift_duration_convexity_return;
    let static_carry_and_roll_return =
        coupon_carry_return + pull_to_par_accretion_return + rolldown_capital_gain_return;
    let breakeven_yield_widening_bps =
        10_000.0 * static_carry_and_roll_return / modified_duration.max(1e-8);
    let values = [
        initial_dirty_price,
        initial_ytm,
        modified_duration,
        convexity,
        coupon_carry_return,
        pull_to_par_accretion_return,
        rolldown_capital_gain_return,
        yield_shift_duration_convexity_return,
        total_expected_horizon_return,
        breakeven_yield_widening_bps,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "horizon return attribution is non-finite".into(),
        ));
    }
    Ok(HorizonBondReturnBreakdown {
        bond_id: bond.bond_id.clone(),
        initial_dirty_price,
        initial_ytm,
        modified_duration,
        convexity,
        coupon_carry_return,
        pull_to_par_accretion_return,
        rolldown_capital_gain_return,
        yield_shift_duration_convexity_return,
        total_expected_horizon_return,
        breakeven_yield_widening_bps,
    })
}

pub fn evaluate_bond_horizon_rolldown_and_butterfly(
    curve: &impl YieldTermStructure<f64>,
    spec: &ButterflyBarbellerSpec,
) -> Result<ButterflyTradeHorizonReport, InstrumentError> {
    if !spec.horizon_years.is_finite() || spec.horizon_years <= 0.0 || spec.horizon_years > 5.0 {
        return Err(InstrumentError::InvalidRequest(
            "horizon must be finite and in (0, 5] years".into(),
        ));
    }
    validate_horizon_bond_spec(&spec.short_wing, spec.horizon_years)?;
    validate_horizon_bond_spec(&spec.belly_bullet, spec.horizon_years)?;
    validate_horizon_bond_spec(&spec.long_wing, spec.horizon_years)?;
    if !(spec.short_wing.maturity_years < spec.belly_bullet.maturity_years
        && spec.belly_bullet.maturity_years < spec.long_wing.maturity_years)
    {
        return Err(InstrumentError::InvalidRequest(
            "bond maturities must be strictly ordered".into(),
        ));
    }

    let short_wing_report =
        evaluate_single_horizon_bond(curve, spec.horizon_years, &spec.short_wing)?;
    let belly_bullet_report =
        evaluate_single_horizon_bond(curve, spec.horizon_years, &spec.belly_bullet)?;
    let long_wing_report =
        evaluate_single_horizon_bond(curve, spec.horizon_years, &spec.long_wing)?;
    if long_wing_report.modified_duration <= short_wing_report.modified_duration + 1e-6 {
        return Err(InstrumentError::InvalidRequest(
            "long-wing duration must exceed short-wing duration".into(),
        ));
    }

    let belly_bullet_market_value_weight = -1.0;
    let long_wing_market_value_weight = (belly_bullet_report.modified_duration
        - short_wing_report.modified_duration)
        / (long_wing_report.modified_duration - short_wing_report.modified_duration);
    let short_wing_market_value_weight = 1.0 - long_wing_market_value_weight;
    let net_parallel_duration_exposure = short_wing_market_value_weight
        * short_wing_report.modified_duration
        + belly_bullet_market_value_weight * belly_bullet_report.modified_duration
        + long_wing_market_value_weight * long_wing_report.modified_duration;
    let butterfly_net_convexity_advantage = short_wing_market_value_weight
        * short_wing_report.convexity
        + belly_bullet_market_value_weight * belly_bullet_report.convexity
        + long_wing_market_value_weight * long_wing_report.convexity;
    let butterfly_expected_horizon_return = short_wing_market_value_weight
        * short_wing_report.total_expected_horizon_return
        + belly_bullet_market_value_weight * belly_bullet_report.total_expected_horizon_return
        + long_wing_market_value_weight * long_wing_report.total_expected_horizon_return;
    let values = [
        short_wing_market_value_weight,
        belly_bullet_market_value_weight,
        long_wing_market_value_weight,
        net_parallel_duration_exposure,
        butterfly_net_convexity_advantage,
        butterfly_expected_horizon_return,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "butterfly report is non-finite".into(),
        ));
    }
    Ok(ButterflyTradeHorizonReport {
        short_wing_report,
        belly_bullet_report,
        long_wing_report,
        short_wing_market_value_weight,
        belly_bullet_market_value_weight,
        long_wing_market_value_weight,
        net_parallel_duration_exposure,
        butterfly_net_convexity_advantage,
        butterfly_expected_horizon_return,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FloatingRateNotePeriodSpec {
    pub start_time: f64,
    pub end_time: f64,
    pub quoted_margin_bps: f64,
    pub reference_rate_leverage: f64,
    pub fixed_offset_rate: f64,
    pub cap_rate: Option<f64>,
    pub floor_rate: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FloatingRateNoteValuationSpec {
    pub face_value: f64,
    pub periods: Vec<FloatingRateNotePeriodSpec>,
    pub forward_rate_normal_volatility: f64,
    pub market_dirty_price: f64,
    pub rate_bump_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FloatingRateNoteRiskReport {
    pub naked_frn_dirty_price: f64,
    pub embedded_cap_value: f64,
    pub embedded_floor_value: f64,
    pub capped_floored_frn_dirty_price: f64,
    pub zero_discount_margin_bps: f64,
    pub discount_margin_duration: f64,
    pub effective_rate_duration: f64,
}

fn validate_floating_rate_note_spec(
    spec: &FloatingRateNoteValuationSpec,
) -> Result<(), InstrumentError> {
    if !spec.face_value.is_finite() || spec.face_value <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "face_value must be finite and positive".into(),
        ));
    }
    if spec.periods.is_empty() {
        return Err(InstrumentError::InvalidRequest(
            "periods must be non-empty".into(),
        ));
    }
    if !spec.forward_rate_normal_volatility.is_finite()
        || !(0.0..=0.10).contains(&spec.forward_rate_normal_volatility)
    {
        return Err(InstrumentError::InvalidRequest(
            "forward_rate_normal_volatility must be finite and in [0, 0.10]".into(),
        ));
    }
    if !spec.market_dirty_price.is_finite() || spec.market_dirty_price <= 0.0 {
        return Err(InstrumentError::InvalidRequest(
            "market_dirty_price must be finite and positive".into(),
        ));
    }
    if !spec.rate_bump_bps.is_finite() || spec.rate_bump_bps <= 0.0 || spec.rate_bump_bps > 100.0 {
        return Err(InstrumentError::InvalidRequest(
            "rate_bump_bps must be finite and in (0, 100]".into(),
        ));
    }
    let mut previous_end = 0.0;
    for (index, period) in spec.periods.iter().enumerate() {
        if !period.start_time.is_finite()
            || !period.end_time.is_finite()
            || period.start_time < 0.0
            || period.end_time <= period.start_time
        {
            return Err(InstrumentError::InvalidRequest(
                "FRN period times must be finite, non-negative, and increasing".into(),
            ));
        }
        if (index == 0 && period.start_time != 0.0)
            || (index > 0 && (period.start_time - previous_end).abs() >= 1e-12)
        {
            return Err(InstrumentError::InvalidRequest(
                "FRN periods must be contiguous and start at zero".into(),
            ));
        }
        if !period.quoted_margin_bps.is_finite()
            || period.quoted_margin_bps.abs() > 5_000.0
            || !period.reference_rate_leverage.is_finite()
            || !(-5.0..=5.0).contains(&period.reference_rate_leverage)
            || !period.fixed_offset_rate.is_finite()
            || !(-0.20..=0.50).contains(&period.fixed_offset_rate)
        {
            return Err(InstrumentError::InvalidRequest(
                "FRN coupon parameters are outside their domains".into(),
            ));
        }
        if period.cap_rate.is_some_and(|rate| !rate.is_finite())
            || period.floor_rate.is_some_and(|rate| !rate.is_finite())
            || matches!((period.floor_rate, period.cap_rate), (Some(floor), Some(cap)) if floor > cap)
        {
            return Err(InstrumentError::InvalidRequest(
                "FRN cap/floor rates must be finite and ordered".into(),
            ));
        }
        previous_end = period.end_time;
    }
    Ok(())
}

pub fn evaluate_floating_rate_note_discount_margin_and_cap_floor_risk(
    curve: &impl YieldTermStructure<f64>,
    spec: &FloatingRateNoteValuationSpec,
) -> Result<FloatingRateNoteRiskReport, InstrumentError> {
    validate_floating_rate_note_spec(spec)?;

    let price_frn_under_shifts = |curve_rate_shift: f64,
                                  dm_spread: f64|
     -> Result<(f64, f64, f64, f64), InstrumentError> {
        if !curve_rate_shift.is_finite() || !dm_spread.is_finite() {
            return Err(InstrumentError::InvalidRequest(
                "FRN shifts must be finite".into(),
            ));
        }
        let mut naked_coupon_pv = 0.0;
        let mut cap_pv = 0.0;
        let mut floor_pv = 0.0;
        let mut final_risky_discount = None;
        for period in &spec.periods {
            let tau = period.end_time - period.start_time;
            if !tau.is_finite() || tau <= 0.0 {
                return Err(InstrumentError::Valuation(
                    "FRN accrual period is non-finite or non-positive".into(),
                ));
            }
            let shift_start = (-curve_rate_shift * period.start_time).exp();
            let shift_end = (-curve_rate_shift * period.end_time).exp();
            let base_discount_start = curve.discount_factor(period.start_time);
            let base_discount_end = curve.discount_factor(period.end_time);
            if !shift_start.is_finite()
                || !shift_end.is_finite()
                || !base_discount_start.is_finite()
                || !base_discount_end.is_finite()
                || base_discount_start <= 0.0
                || base_discount_end <= 0.0
            {
                return Err(InstrumentError::Valuation(
                    "FRN curve discount is non-finite or non-positive".into(),
                ));
            }
            let shifted_start = base_discount_start * shift_start;
            let shifted_end = base_discount_end * shift_end;
            let dm_discount = (-dm_spread * period.end_time).exp();
            let risky_discount = shifted_end * dm_discount;
            if !shifted_start.is_finite()
                || !shifted_end.is_finite()
                || !dm_discount.is_finite()
                || !risky_discount.is_finite()
                || risky_discount <= 0.0
            {
                return Err(InstrumentError::Valuation(
                    "FRN shifted discount is non-finite or non-positive".into(),
                ));
            }
            let forward_reference_rate =
                (brc_log_price_ratio(base_discount_start, base_discount_end)
                    + curve_rate_shift * tau)
                    .exp_m1()
                    / tau;
            let c_raw = period.fixed_offset_rate
                + period.reference_rate_leverage * forward_reference_rate
                + period.quoted_margin_bps * 1e-4;
            let sigma_c = period.reference_rate_leverage.abs()
                * spec.forward_rate_normal_volatility
                * period.start_time.sqrt();
            if !forward_reference_rate.is_finite() || !c_raw.is_finite() || !sigma_c.is_finite() {
                return Err(InstrumentError::Valuation(
                    "FRN coupon rate is non-finite".into(),
                ));
            }
            let caplet_rate = if let Some(cap_rate) = period.cap_rate {
                if sigma_c <= 1e-12 {
                    (c_raw - cap_rate).max(0.0)
                } else {
                    let d = (c_raw - cap_rate) / sigma_c;
                    (c_raw - cap_rate) * ql_math::norm_cdf(d)
                        + sigma_c * (-(0.5 * d * d)).exp() / (2.0 * std::f64::consts::PI).sqrt()
                }
            } else {
                0.0
            };
            let floorlet_rate = if let Some(floor_rate) = period.floor_rate {
                if sigma_c <= 1e-12 {
                    (floor_rate - c_raw).max(0.0)
                } else {
                    let d = (floor_rate - c_raw) / sigma_c;
                    (floor_rate - c_raw) * ql_math::norm_cdf(d)
                        + sigma_c * (-(0.5 * d * d)).exp() / (2.0 * std::f64::consts::PI).sqrt()
                }
            } else {
                0.0
            };
            if !caplet_rate.is_finite() || !floorlet_rate.is_finite() {
                return Err(InstrumentError::Valuation(
                    "FRN caplet/floorlet value is non-finite".into(),
                ));
            }
            naked_coupon_pv += spec.face_value * tau * c_raw * risky_discount;
            cap_pv += spec.face_value * tau * caplet_rate * risky_discount;
            floor_pv += spec.face_value * tau * floorlet_rate * risky_discount;
            final_risky_discount = Some(risky_discount);
        }
        let final_discount = final_risky_discount.ok_or_else(|| {
            InstrumentError::Valuation("FRN maturity discount is unavailable".into())
        })?;
        let naked_frn_dirty_price = naked_coupon_pv + spec.face_value * final_discount;
        let capped_floored_frn_dirty_price = naked_frn_dirty_price + floor_pv - cap_pv;
        if !naked_frn_dirty_price.is_finite()
            || naked_frn_dirty_price < f64::MIN_POSITIVE
            || !cap_pv.is_finite()
            || cap_pv < 0.0
            || !floor_pv.is_finite()
            || floor_pv < 0.0
            || !capped_floored_frn_dirty_price.is_finite()
            || capped_floored_frn_dirty_price < f64::MIN_POSITIVE
        {
            return Err(InstrumentError::Valuation(
                "FRN valuation is non-finite or non-positive".into(),
            ));
        }
        Ok((
            naked_frn_dirty_price,
            cap_pv,
            floor_pv,
            capped_floored_frn_dirty_price,
        ))
    };

    let (naked_frn_dirty_price, embedded_cap_value, embedded_floor_value, base_price) =
        price_frn_under_shifts(0.0, 0.0)?;
    let lower_dm = -0.20;
    let upper_dm = 0.50;
    let lower_price = price_frn_under_shifts(0.0, lower_dm)?.3;
    let upper_price = price_frn_under_shifts(0.0, upper_dm)?.3;
    let lower_bound = lower_price.min(upper_price);
    let upper_bound = lower_price.max(upper_price);
    if spec.market_dirty_price < lower_bound || spec.market_dirty_price > upper_bound {
        return Err(InstrumentError::CalibrationBracket);
    }
    let decreasing = lower_price >= upper_price;
    let mut low = lower_dm;
    let mut high = upper_dm;
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        let mid_price = price_frn_under_shifts(0.0, mid)?.3;
        if decreasing {
            if mid_price > spec.market_dirty_price {
                low = mid;
            } else {
                high = mid;
            }
        } else if mid_price < spec.market_dirty_price {
            low = mid;
        } else {
            high = mid;
        }
    }
    let dm_spread = 0.5 * (low + high);
    let zero_discount_margin_bps = dm_spread * 10_000.0;
    let bump = spec.rate_bump_bps * 1e-4;
    let dm_minus = price_frn_under_shifts(0.0, -bump)?.3;
    let dm_plus = price_frn_under_shifts(0.0, bump)?.3;
    let discount_margin_duration = (dm_minus - dm_plus) / (2.0 * base_price * bump);
    let rate_minus = price_frn_under_shifts(-bump, 0.0)?.3;
    let rate_plus = price_frn_under_shifts(bump, 0.0)?.3;
    let effective_rate_duration = (rate_minus - rate_plus) / (2.0 * base_price * bump);
    let values = [
        naked_frn_dirty_price,
        embedded_cap_value,
        embedded_floor_value,
        base_price,
        zero_discount_margin_bps,
        discount_margin_duration,
        effective_rate_duration,
    ];
    if values.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "FRN risk report is non-finite".into(),
        ));
    }
    Ok(FloatingRateNoteRiskReport {
        naked_frn_dirty_price,
        embedded_cap_value,
        embedded_floor_value,
        capped_floored_frn_dirty_price: base_price,
        zero_discount_margin_bps,
        discount_margin_duration,
        effective_rate_duration,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InflationLinkedBondPeriodSpec {
    pub payment_time: f64,
    pub accrual_fraction: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InflationLinkedBondValuationSpec {
    pub face_value: f64,
    pub real_coupon_rate: f64,
    pub base_cpi_at_issue: f64,
    pub reference_cpi_at_settlement: f64,
    pub accrued_real_interest_unadjusted: f64,
    pub market_real_clean_price: f64,
    pub comparable_nominal_ytm: f64,
    pub cpi_index_volatility: f64,
    pub nominal_discount_rate: f64,
    pub periods: Vec<InflationLinkedBondPeriodSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InflationLinkedBondReport {
    pub index_ratio: f64,
    pub real_dirty_price: f64,
    pub inflation_adjusted_dirty_settlement_proceeds: f64,
    pub real_yield_to_maturity: f64,
    pub real_modified_duration: f64,
    pub linear_breakeven_inflation_rate: f64,
    pub fisher_breakeven_inflation_rate: f64,
    pub forward_maturity_index_ratio: f64,
    pub embedded_deflation_floor_value: f64,
    pub deflation_floor_adjusted_nominal_proceeds: f64,
}

pub fn evaluate_inflation_linked_bond_and_deflation_floor(
    spec: &InflationLinkedBondValuationSpec,
) -> Result<InflationLinkedBondReport, InstrumentError> {
    let scalar_inputs = [
        spec.face_value,
        spec.real_coupon_rate,
        spec.base_cpi_at_issue,
        spec.reference_cpi_at_settlement,
        spec.accrued_real_interest_unadjusted,
        spec.market_real_clean_price,
        spec.comparable_nominal_ytm,
        spec.cpi_index_volatility,
        spec.nominal_discount_rate,
    ];
    if scalar_inputs.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::InvalidRequest(
            "inflation-linked bond inputs must be finite".into(),
        ));
    }
    if spec.face_value <= 0.0
        || !(0.0..=0.25).contains(&spec.real_coupon_rate)
        || spec.base_cpi_at_issue <= 0.0
        || spec.reference_cpi_at_settlement <= 0.0
        || spec.accrued_real_interest_unadjusted < 0.0
        || spec.accrued_real_interest_unadjusted >= spec.face_value * 0.25
        || spec.market_real_clean_price <= 0.0
        || !(-0.05..=0.30).contains(&spec.comparable_nominal_ytm)
        || !(0.0..=0.25).contains(&spec.cpi_index_volatility)
        || !(-0.05..=0.30).contains(&spec.nominal_discount_rate)
        || spec.periods.is_empty()
    {
        return Err(InstrumentError::InvalidRequest(
            "inflation-linked bond inputs are outside their domains".into(),
        ));
    }
    let mut previous_payment_time = 0.0;
    for period in &spec.periods {
        if !period.payment_time.is_finite()
            || !period.accrual_fraction.is_finite()
            || period.payment_time <= 0.0
            || period.payment_time <= previous_payment_time
            || !(0.0 < period.accrual_fraction && period.accrual_fraction <= 1.5)
        {
            return Err(InstrumentError::InvalidRequest(
                "inflation-linked bond periods must be finite, positive, and increasing".into(),
            ));
        }
        previous_payment_time = period.payment_time;
    }

    let index_ratio = spec.reference_cpi_at_settlement / spec.base_cpi_at_issue;
    let real_dirty_price = spec.market_real_clean_price + spec.accrued_real_interest_unadjusted;
    let inflation_adjusted_dirty_settlement_proceeds = real_dirty_price * index_ratio;
    let maturity_time = spec
        .periods
        .last()
        .expect("period count validated above")
        .payment_time;
    let real_pv = |yield_rate: f64| {
        spec.periods
            .iter()
            .map(|period| {
                spec.face_value
                    * spec.real_coupon_rate
                    * period.accrual_fraction
                    * (-yield_rate * period.payment_time).exp()
            })
            .sum::<f64>()
            + spec.face_value * (-yield_rate * maturity_time).exp()
    };
    let pv_low = real_pv(-0.15);
    let pv_high = real_pv(0.35);
    if !pv_low.is_finite() || !pv_high.is_finite() {
        return Err(InstrumentError::InvalidRequest(
            "inflation-linked bond calibration bracket is non-finite".into(),
        ));
    }
    if real_dirty_price > pv_low || real_dirty_price < pv_high {
        return Err(InstrumentError::CalibrationBracket);
    }
    let mut low = -0.15;
    let mut high = 0.35;
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        let mid_pv = real_pv(mid);
        if !mid_pv.is_finite() {
            return Err(InstrumentError::InvalidRequest(
                "inflation-linked bond calibration produced a non-finite PV".into(),
            ));
        }
        if mid_pv > real_dirty_price {
            low = mid;
        } else {
            high = mid;
        }
    }
    let real_yield_to_maturity = 0.5 * (low + high);
    let real_modified_duration = (1.0 / real_dirty_price)
        * (spec
            .periods
            .iter()
            .map(|period| {
                period.payment_time
                    * spec.face_value
                    * spec.real_coupon_rate
                    * period.accrual_fraction
                    * (-real_yield_to_maturity * period.payment_time).exp()
            })
            .sum::<f64>()
            + maturity_time * spec.face_value * (-real_yield_to_maturity * maturity_time).exp());
    let linear_breakeven_inflation_rate = spec.comparable_nominal_ytm - real_yield_to_maturity;
    let fisher_breakeven_inflation_rate =
        (1.0 + spec.comparable_nominal_ytm) / (1.0 + real_yield_to_maturity) - 1.0;
    let forward_maturity_index_ratio =
        index_ratio * (linear_breakeven_inflation_rate * maturity_time).exp();
    let df_nom = (-spec.nominal_discount_rate * maturity_time).exp();
    let embedded_deflation_floor_value = if spec.cpi_index_volatility <= 1e-12 {
        spec.face_value * df_nom * (1.0 - forward_maturity_index_ratio).max(0.0)
    } else {
        let vol_sqrt_t = spec.cpi_index_volatility * maturity_time.sqrt();
        let log_forward_ratio =
            if forward_maturity_index_ratio > 0.0 && forward_maturity_index_ratio.is_finite() {
                brc_log_price_ratio(forward_maturity_index_ratio, 1.0)
            } else {
                brc_log_price_ratio(spec.reference_cpi_at_settlement, spec.base_cpi_at_issue)
                    + linear_breakeven_inflation_rate * maturity_time
            };
        let d1 = (log_forward_ratio + 0.5 * vol_sqrt_t * vol_sqrt_t) / vol_sqrt_t;
        let d2 = d1 - vol_sqrt_t;
        spec.face_value
            * df_nom
            * (ql_math::norm_cdf(-d2) - forward_maturity_index_ratio * ql_math::norm_cdf(-d1))
                .max(0.0)
    };
    let deflation_floor_adjusted_nominal_proceeds =
        inflation_adjusted_dirty_settlement_proceeds + embedded_deflation_floor_value;
    let report = InflationLinkedBondReport {
        index_ratio,
        real_dirty_price,
        inflation_adjusted_dirty_settlement_proceeds,
        real_yield_to_maturity,
        real_modified_duration,
        linear_breakeven_inflation_rate,
        fisher_breakeven_inflation_rate,
        forward_maturity_index_ratio,
        embedded_deflation_floor_value,
        deflation_floor_adjusted_nominal_proceeds,
    };
    if [
        report.index_ratio,
        report.real_dirty_price,
        report.inflation_adjusted_dirty_settlement_proceeds,
        report.real_yield_to_maturity,
        report.real_modified_duration,
        report.linear_breakeven_inflation_rate,
        report.fisher_breakeven_inflation_rate,
        report.forward_maturity_index_ratio,
        report.embedded_deflation_floor_value,
        report.deflation_floor_adjusted_nominal_proceeds,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.real_dirty_price < f64::MIN_POSITIVE
        || report.inflation_adjusted_dirty_settlement_proceeds < f64::MIN_POSITIVE
        || report.deflation_floor_adjusted_nominal_proceeds < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::InvalidRequest(
            "inflation-linked bond result is non-finite or has a non-normal-positive price".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondRepoCarrySpec {
    pub face_value: f64,
    pub initial_clean_price: f64,
    pub initial_accrued_interest: f64,
    pub terminal_accrued_interest: f64,
    pub interim_coupon_paid: f64,
    pub repo_term_days: usize,
    pub repo_haircut_fraction: f64,
    pub specific_repo_rate_act360: f64,
    pub general_collateral_repo_rate_act360: f64,
    pub expected_terminal_clean_price: f64,
    pub modified_duration: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondRepoCarryReport {
    pub initial_dirty_price: f64,
    pub repo_loan_principal: f64,
    pub haircut_equity_capital: f64,
    pub repo_interest_cost: f64,
    pub gc_benchmark_interest_cost: f64,
    pub repo_specialness_spread_bps: f64,
    pub specialness_financing_saving: f64,
    pub accrued_and_coupon_income: f64,
    pub net_financing_carry: f64,
    pub breakeven_terminal_clean_price: f64,
    pub breakeven_yield_widening_bps: f64,
    pub expected_leveraged_holding_period_return: f64,
    pub expected_leveraged_annualized_roe: f64,
}

pub fn evaluate_bond_repo_carry_and_specialness(
    spec: &BondRepoCarrySpec,
) -> Result<BondRepoCarryReport, InstrumentError> {
    let numeric_inputs = [
        spec.face_value,
        spec.initial_clean_price,
        spec.initial_accrued_interest,
        spec.terminal_accrued_interest,
        spec.interim_coupon_paid,
        spec.repo_haircut_fraction,
        spec.specific_repo_rate_act360,
        spec.general_collateral_repo_rate_act360,
        spec.expected_terminal_clean_price,
        spec.modified_duration,
    ];
    if numeric_inputs.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::InvalidRequest(
            "bond repo carry inputs must be finite".into(),
        ));
    }
    if spec.face_value <= 0.0
        || spec.initial_clean_price <= 0.0
        || spec.expected_terminal_clean_price <= 0.0
        || !(0.0..(spec.face_value * 0.25)).contains(&spec.initial_accrued_interest)
        || !(0.0..(spec.face_value * 0.25)).contains(&spec.terminal_accrued_interest)
        || !(0.0..(spec.face_value * 0.25)).contains(&spec.interim_coupon_paid)
        || !(1..=365).contains(&spec.repo_term_days)
        || !(0.0 < spec.repo_haircut_fraction && spec.repo_haircut_fraction <= 0.50)
        || !(-0.05..=0.25).contains(&spec.specific_repo_rate_act360)
        || !(-0.05..=0.25).contains(&spec.general_collateral_repo_rate_act360)
        || spec.general_collateral_repo_rate_act360 < spec.specific_repo_rate_act360
        || !(0.0 < spec.modified_duration && spec.modified_duration <= 30.0)
    {
        return Err(InstrumentError::InvalidRequest(
            "bond repo carry inputs are outside their domains".into(),
        ));
    }

    let initial_dirty_price = spec.initial_clean_price + spec.initial_accrued_interest;
    if initial_dirty_price * spec.modified_duration < f64::MIN_POSITIVE {
        return Err(InstrumentError::InvalidRequest(
            "bond repo carry price-duration product is below the normal range".into(),
        ));
    }
    let repo_loan_principal = initial_dirty_price * (1.0 - spec.repo_haircut_fraction);
    let haircut_equity_capital = initial_dirty_price * spec.repo_haircut_fraction;
    let repo_year_fraction_act360 = spec.repo_term_days as f64 / 360.0;
    let repo_interest_cost =
        repo_loan_principal * spec.specific_repo_rate_act360 * repo_year_fraction_act360;
    let gc_benchmark_interest_cost =
        repo_loan_principal * spec.general_collateral_repo_rate_act360 * repo_year_fraction_act360;
    let repo_specialness_spread_bps =
        10_000.0 * (spec.general_collateral_repo_rate_act360 - spec.specific_repo_rate_act360);
    let specialness_financing_saving = gc_benchmark_interest_cost - repo_interest_cost;
    let accrued_and_coupon_income =
        spec.terminal_accrued_interest + spec.interim_coupon_paid - spec.initial_accrued_interest;
    let net_financing_carry = accrued_and_coupon_income - repo_interest_cost;
    let breakeven_terminal_clean_price = spec.initial_clean_price - net_financing_carry;
    let breakeven_yield_widening_bps =
        10_000.0 * net_financing_carry / (initial_dirty_price * spec.modified_duration);
    let total_expected_pnl =
        (spec.expected_terminal_clean_price - spec.initial_clean_price) + net_financing_carry;
    let expected_leveraged_holding_period_return = total_expected_pnl / haircut_equity_capital;
    let expected_leveraged_annualized_roe =
        expected_leveraged_holding_period_return * (365.0 / spec.repo_term_days as f64);
    let report = BondRepoCarryReport {
        initial_dirty_price,
        repo_loan_principal,
        haircut_equity_capital,
        repo_interest_cost,
        gc_benchmark_interest_cost,
        repo_specialness_spread_bps,
        specialness_financing_saving,
        accrued_and_coupon_income,
        net_financing_carry,
        breakeven_terminal_clean_price,
        breakeven_yield_widening_bps,
        expected_leveraged_holding_period_return,
        expected_leveraged_annualized_roe,
    };
    if [
        report.initial_dirty_price,
        report.repo_loan_principal,
        report.haircut_equity_capital,
        report.repo_interest_cost,
        report.gc_benchmark_interest_cost,
        report.repo_specialness_spread_bps,
        report.specialness_financing_saving,
        report.accrued_and_coupon_income,
        report.net_financing_carry,
        report.breakeven_terminal_clean_price,
        report.breakeven_yield_widening_bps,
        report.expected_leveraged_holding_period_return,
        report.expected_leveraged_annualized_roe,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "bond repo carry result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeliverableBondBasketCandidateSpec {
    pub bond_id: u32,
    pub clean_spot_price_100: f64,
    pub accrued_interest_spot_100: f64,
    pub accrued_interest_at_delivery_100: f64,
    pub interim_coupon_before_delivery_100: f64,
    pub interim_coupon_time_years: f64,
    pub remaining_maturity_at_delivery_years: f64,
    pub annual_coupon_rate: f64,
    pub coupon_frequency_per_year: usize,
    pub spot_modified_duration: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondFuturesCtdBasketSpec {
    pub futures_quoted_price_100: f64,
    pub futures_notional_coupon_rate: f64,
    pub delivery_horizon_years: f64,
    pub financing_repo_rate: f64,
    pub candidates: Vec<DeliverableBondBasketCandidateSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeliverableBondCtdDiagnostic {
    pub bond_id: u32,
    pub conversion_factor: f64,
    pub futures_invoice_price_100: f64,
    pub gross_basis_100: f64,
    pub carry_100: f64,
    pub net_basis_100: f64,
    pub implied_repo_rate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondFuturesCtdBasketReport {
    pub candidate_diagnostics: Vec<DeliverableBondCtdDiagnostic>,
    pub ctd_bond_id: u32,
    pub ctd_conversion_factor: f64,
    pub ctd_implied_repo_rate: f64,
    pub ctd_net_basis_100: f64,
    pub futures_ctd_implied_modified_duration: f64,
    pub futures_dv01_per_100: f64,
}

pub fn evaluate_bond_futures_ctd_and_basis(
    spec: &BondFuturesCtdBasketSpec,
) -> Result<BondFuturesCtdBasketReport, InstrumentError> {
    let top_level_inputs = [
        spec.futures_quoted_price_100,
        spec.futures_notional_coupon_rate,
        spec.delivery_horizon_years,
        spec.financing_repo_rate,
    ];
    if top_level_inputs.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::InvalidRequest(
            "bond futures inputs must be finite".into(),
        ));
    }
    if spec.futures_quoted_price_100 <= 0.0
        || !(0.0 < spec.futures_notional_coupon_rate && spec.futures_notional_coupon_rate <= 0.15)
        || !(0.0 < spec.delivery_horizon_years && spec.delivery_horizon_years <= 1.0)
        || !(-0.05..=0.20).contains(&spec.financing_repo_rate)
        || spec.candidates.is_empty()
    {
        return Err(InstrumentError::InvalidRequest(
            "bond futures inputs are outside their domains".into(),
        ));
    }
    for candidate in &spec.candidates {
        let candidate_inputs = [
            candidate.clean_spot_price_100,
            candidate.accrued_interest_spot_100,
            candidate.accrued_interest_at_delivery_100,
            candidate.interim_coupon_before_delivery_100,
            candidate.interim_coupon_time_years,
            candidate.remaining_maturity_at_delivery_years,
            candidate.annual_coupon_rate,
            candidate.spot_modified_duration,
        ];
        if candidate_inputs.iter().any(|value| !value.is_finite())
            || candidate.clean_spot_price_100 <= 0.0
            || !(0.0..25.0).contains(&candidate.accrued_interest_spot_100)
            || !(0.0..25.0).contains(&candidate.accrued_interest_at_delivery_100)
            || !(0.0..25.0).contains(&candidate.interim_coupon_before_delivery_100)
            || !(0.0..=spec.delivery_horizon_years).contains(&candidate.interim_coupon_time_years)
            || !(0.0 < candidate.remaining_maturity_at_delivery_years
                && candidate.remaining_maturity_at_delivery_years <= 50.0)
            || !(0.0..=0.20).contains(&candidate.annual_coupon_rate)
            || !matches!(candidate.coupon_frequency_per_year, 1 | 2 | 4)
            || !(0.0 < candidate.spot_modified_duration && candidate.spot_modified_duration <= 40.0)
        {
            return Err(InstrumentError::InvalidRequest(
                "bond futures candidate is outside its domain".into(),
            ));
        }
    }

    let mut candidate_diagnostics = Vec::with_capacity(spec.candidates.len());
    for candidate in &spec.candidates {
        let frequency = candidate.coupon_frequency_per_year as f64;
        let n_periods =
            (candidate.remaining_maturity_at_delivery_years * frequency).ceil() as usize;
        if n_periods < 1 {
            return Err(InstrumentError::InvalidRequest(
                "bond futures candidate maturity must contain a coupon period".into(),
            ));
        }
        let discount_base = 1.0 + spec.futures_notional_coupon_rate / frequency;
        let mut dirty_pv_at_delivery_100 = 0.0;
        for k in 1..=n_periods {
            let t_k =
                candidate.remaining_maturity_at_delivery_years - (n_periods - k) as f64 / frequency;
            if t_k > 0.0 {
                dirty_pv_at_delivery_100 += (100.0 * candidate.annual_coupon_rate / frequency)
                    * discount_base.powf(-frequency * t_k);
            }
        }
        dirty_pv_at_delivery_100 +=
            100.0 * discount_base.powf(-frequency * candidate.remaining_maturity_at_delivery_years);
        let conversion_factor =
            (dirty_pv_at_delivery_100 - candidate.accrued_interest_at_delivery_100) / 100.0;
        if !conversion_factor.is_finite() || conversion_factor <= 0.0 {
            return Err(InstrumentError::InvalidRequest(
                "bond futures conversion factor must be finite and positive".into(),
            ));
        }
        let futures_invoice_price_100 = spec.futures_quoted_price_100 * conversion_factor
            + candidate.accrued_interest_at_delivery_100;
        let dirty_spot_price_100 =
            candidate.clean_spot_price_100 + candidate.accrued_interest_spot_100;
        let interim_coupon_fv_100 = candidate.interim_coupon_before_delivery_100
            * (1.0
                + spec.financing_repo_rate
                    * (spec.delivery_horizon_years - candidate.interim_coupon_time_years).max(0.0));
        let gross_basis_100 =
            candidate.clean_spot_price_100 - spec.futures_quoted_price_100 * conversion_factor;
        let coupon_income_100 = candidate.accrued_interest_at_delivery_100 + interim_coupon_fv_100
            - candidate.accrued_interest_spot_100;
        let financing_cost_100 =
            dirty_spot_price_100 * spec.financing_repo_rate * spec.delivery_horizon_years;
        let carry_100 = coupon_income_100 - financing_cost_100;
        let net_basis_100 = gross_basis_100 - carry_100;
        let implied_repo_rate = (futures_invoice_price_100 + interim_coupon_fv_100
            - dirty_spot_price_100)
            / (dirty_spot_price_100 * spec.delivery_horizon_years);
        let diagnostic = DeliverableBondCtdDiagnostic {
            bond_id: candidate.bond_id,
            conversion_factor,
            futures_invoice_price_100,
            gross_basis_100,
            carry_100,
            net_basis_100,
            implied_repo_rate,
        };
        if [
            diagnostic.conversion_factor,
            diagnostic.futures_invoice_price_100,
            diagnostic.gross_basis_100,
            diagnostic.carry_100,
            diagnostic.net_basis_100,
            diagnostic.implied_repo_rate,
        ]
        .iter()
        .any(|value| !value.is_finite())
        {
            return Err(InstrumentError::InvalidRequest(
                "bond futures candidate result is non-finite".into(),
            ));
        }
        candidate_diagnostics.push(diagnostic);
    }

    let mut ctd_index = 0usize;
    for index in 1..candidate_diagnostics.len() {
        let current = candidate_diagnostics[index];
        let best = candidate_diagnostics[ctd_index];
        if current.implied_repo_rate > best.implied_repo_rate
            || (current.implied_repo_rate == best.implied_repo_rate
                && current.net_basis_100 < best.net_basis_100)
        {
            ctd_index = index;
        }
    }
    let ctd_spec = spec.candidates[ctd_index];
    let ctd_diag = candidate_diagnostics[ctd_index];
    let futures_ctd_implied_modified_duration =
        ctd_spec.spot_modified_duration / ctd_diag.conversion_factor;
    let futures_dv01_per_100 =
        spec.futures_quoted_price_100 * 1e-4 * futures_ctd_implied_modified_duration;
    let report = BondFuturesCtdBasketReport {
        candidate_diagnostics,
        ctd_bond_id: ctd_diag.bond_id,
        ctd_conversion_factor: ctd_diag.conversion_factor,
        ctd_implied_repo_rate: ctd_diag.implied_repo_rate,
        ctd_net_basis_100: ctd_diag.net_basis_100,
        futures_ctd_implied_modified_duration,
        futures_dv01_per_100,
    };
    if [
        report.ctd_conversion_factor,
        report.ctd_implied_repo_rate,
        report.ctd_net_basis_100,
        report.futures_ctd_implied_modified_duration,
        report.futures_dv01_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.candidate_diagnostics.iter().any(|diagnostic| {
            [
                diagnostic.conversion_factor,
                diagnostic.futures_invoice_price_100,
                diagnostic.gross_basis_100,
                diagnostic.carry_100,
                diagnostic.net_basis_100,
                diagnostic.implied_repo_rate,
            ]
            .iter()
            .any(|value| !value.is_finite())
        })
    {
        return Err(InstrumentError::InvalidRequest(
            "bond futures result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondRatingStateTransitionRow {
    pub transition_probability: f64,
    pub horizon_credit_spread_bps: f64,
    pub is_fallen_angel_sub_ig: bool,
    pub is_default_state: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondRatingMigrationHorizonSpec {
    pub current_dirty_price_100: f64,
    pub horizon_years: f64,
    pub annual_coupon_per_100: f64,
    pub horizon_risk_free_clean_benchmark_price_100: f64,
    pub horizon_modified_spread_duration: f64,
    pub horizon_spread_convexity: f64,
    pub current_credit_spread_bps: f64,
    pub fallen_angel_forced_selling_extra_spread_bps: f64,
    pub default_recovery_price_100: f64,
    pub transition_rows: Vec<BondRatingStateTransitionRow>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondRatingMigrationHorizonReport {
    pub state_horizon_total_values_100: Vec<f64>,
    pub expected_horizon_total_value_100: f64,
    pub expected_horizon_return_ratio: f64,
    pub fallen_angel_downgrade_probability: f64,
    pub default_probability: f64,
    pub fallen_angel_forced_selling_expected_drag_100: f64,
    pub worst_non_default_horizon_value_100: f64,
    pub horizon_credit_var_95_loss_100: f64,
}

pub fn evaluate_bond_rating_migration_and_fallen_angel_horizon_return(
    spec: &BondRatingMigrationHorizonSpec,
) -> Result<BondRatingMigrationHorizonReport, InstrumentError> {
    if !spec.current_dirty_price_100.is_finite()
        || spec.current_dirty_price_100 <= 0.0
        || !spec.horizon_years.is_finite()
        || !(spec.horizon_years > 0.0 && spec.horizon_years <= 10.0)
        || !spec.annual_coupon_per_100.is_finite()
        || !(0.0..=25.0).contains(&spec.annual_coupon_per_100)
        || !spec.horizon_risk_free_clean_benchmark_price_100.is_finite()
        || spec.horizon_risk_free_clean_benchmark_price_100 <= 0.0
        || !spec.horizon_modified_spread_duration.is_finite()
        || !(spec.horizon_modified_spread_duration > 0.0
            && spec.horizon_modified_spread_duration <= 50.0)
        || !spec.horizon_spread_convexity.is_finite()
        || !(0.0..=2500.0).contains(&spec.horizon_spread_convexity)
        || !spec.current_credit_spread_bps.is_finite()
        || !(0.0..=5000.0).contains(&spec.current_credit_spread_bps)
        || !spec
            .fallen_angel_forced_selling_extra_spread_bps
            .is_finite()
        || !(0.0..=2000.0).contains(&spec.fallen_angel_forced_selling_extra_spread_bps)
        || !spec.default_recovery_price_100.is_finite()
        || !(0.0..=100.0).contains(&spec.default_recovery_price_100)
        || spec.transition_rows.is_empty()
        || spec.transition_rows.iter().any(|row| {
            !row.transition_probability.is_finite()
                || !(0.0..=1.0).contains(&row.transition_probability)
                || !row.horizon_credit_spread_bps.is_finite()
                || !(0.0..=10_000.0).contains(&row.horizon_credit_spread_bps)
        })
    {
        return Err(InstrumentError::InvalidRequest(
            "bond rating migration inputs are outside their domains".into(),
        ));
    }
    let probability_sum = spec
        .transition_rows
        .iter()
        .map(|row| row.transition_probability)
        .sum::<f64>();
    if !probability_sum.is_finite() || (probability_sum - 1.0).abs() > 1e-9 {
        return Err(InstrumentError::InvalidRequest(
            "bond rating transition probabilities must sum to one".into(),
        ));
    }

    let coupon_carry_100 = spec.annual_coupon_per_100 * spec.horizon_years;
    let mut state_horizon_total_values_100 = Vec::with_capacity(spec.transition_rows.len());
    let mut state_horizon_total_values_no_cliff_100 =
        Vec::with_capacity(spec.transition_rows.len());
    let mut expected_horizon_total_value_100 = 0.0;
    let mut fallen_angel_downgrade_probability = 0.0;
    let mut default_probability = 0.0;
    let mut worst_non_default_horizon_value_100 = f64::INFINITY;

    for row in &spec.transition_rows {
        let (state_val, state_val_no_cliff) = if row.is_default_state {
            default_probability += row.transition_probability;
            (
                spec.default_recovery_price_100,
                spec.default_recovery_price_100,
            )
        } else {
            if row.is_fallen_angel_sub_ig {
                fallen_angel_downgrade_probability += row.transition_probability;
            }
            let effective_spread_bps = row.horizon_credit_spread_bps
                + if row.is_fallen_angel_sub_ig {
                    spec.fallen_angel_forced_selling_extra_spread_bps
                } else {
                    0.0
                };
            let delta_s = (effective_spread_bps - spec.current_credit_spread_bps) * 1e-4;
            let delta_s_no_cliff =
                (row.horizon_credit_spread_bps - spec.current_credit_spread_bps) * 1e-4;
            let price_with_cliff = (spec.horizon_risk_free_clean_benchmark_price_100
                * (1.0 - spec.horizon_modified_spread_duration * delta_s
                    + 0.5 * spec.horizon_spread_convexity * delta_s * delta_s))
                .max(0.0);
            let price_no_cliff = (spec.horizon_risk_free_clean_benchmark_price_100
                * (1.0 - spec.horizon_modified_spread_duration * delta_s_no_cliff
                    + 0.5 * spec.horizon_spread_convexity * delta_s_no_cliff * delta_s_no_cliff))
                .max(0.0);
            let value_with_cliff = price_with_cliff + coupon_carry_100;
            let value_no_cliff = price_no_cliff + coupon_carry_100;
            worst_non_default_horizon_value_100 =
                worst_non_default_horizon_value_100.min(value_with_cliff);
            (value_with_cliff, value_no_cliff)
        };
        state_horizon_total_values_100.push(state_val);
        state_horizon_total_values_no_cliff_100.push(state_val_no_cliff);
        expected_horizon_total_value_100 += row.transition_probability * state_val;
    }
    if !worst_non_default_horizon_value_100.is_finite() {
        worst_non_default_horizon_value_100 = spec.default_recovery_price_100;
    }
    let expected_horizon_return_ratio =
        expected_horizon_total_value_100 / spec.current_dirty_price_100 - 1.0;
    let fallen_angel_forced_selling_expected_drag_100 = spec
        .transition_rows
        .iter()
        .zip(state_horizon_total_values_no_cliff_100.iter())
        .zip(state_horizon_total_values_100.iter())
        .map(|((row, no_cliff), with_cliff)| row.transition_probability * (no_cliff - with_cliff))
        .sum::<f64>();

    let mut sorted_state_values = spec
        .transition_rows
        .iter()
        .zip(state_horizon_total_values_100.iter())
        .map(|(row, value)| (*value, row.transition_probability))
        .collect::<Vec<_>>();
    sorted_state_values.sort_by(|left, right| left.0.total_cmp(&right.0));
    let mut cumulative_probability = 0.0;
    let mut q05_value = sorted_state_values
        .last()
        .map(|(value, _)| *value)
        .unwrap_or(spec.default_recovery_price_100);
    for (value, probability) in &sorted_state_values {
        cumulative_probability += *probability;
        if cumulative_probability >= 0.05 - 1e-12 {
            q05_value = *value;
            break;
        }
    }
    let horizon_credit_var_95_loss_100 = (expected_horizon_total_value_100 - q05_value).max(0.0);
    let report = BondRatingMigrationHorizonReport {
        state_horizon_total_values_100,
        expected_horizon_total_value_100,
        expected_horizon_return_ratio,
        fallen_angel_downgrade_probability,
        default_probability,
        fallen_angel_forced_selling_expected_drag_100,
        worst_non_default_horizon_value_100,
        horizon_credit_var_95_loss_100,
    };
    if report
        .state_horizon_total_values_100
        .iter()
        .chain(
            [
                report.expected_horizon_total_value_100,
                report.expected_horizon_return_ratio,
                report.fallen_angel_downgrade_probability,
                report.default_probability,
                report.fallen_angel_forced_selling_expected_drag_100,
                report.worst_non_default_horizon_value_100,
                report.horizon_credit_var_95_loss_100,
            ]
            .iter(),
        )
        .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "bond rating migration result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondMakeWholeCallScheduleRow {
    pub payment_time_years: f64,
    pub coupon_per_100: f64,
    pub principal_redemption_per_100: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BondMakeWholeCallSpec {
    pub schedule: Vec<BondMakeWholeCallScheduleRow>,
    pub make_whole_spread_over_benchmark_bps: f64,
    pub make_whole_par_floor_clean_price_100: f64,
    pub optional_fixed_call_clean_price_100: Option<f64>,
    pub issuer_current_credit_spread_bps: f64,
    pub refinancing_issuance_fee_per_100: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondMakeWholeCallReport {
    pub make_whole_discounted_cashflow_pv_100: f64,
    pub make_whole_redemption_clean_price_100: f64,
    pub is_make_whole_par_floor_binding: bool,
    pub issuer_fair_non_callable_clean_price_100: f64,
    pub effective_call_execution_price_100: f64,
    pub make_whole_refinancing_net_present_value_100: f64,
    pub effective_call_refinancing_net_present_value_100: f64,
    pub is_make_whole_economically_in_the_money_for_issuer: bool,
    pub breakeven_issuer_credit_spread_for_make_whole_bps: f64,
}

pub fn evaluate_bond_make_whole_call_and_refinancing_breakeven(
    curve: &impl YieldTermStructure<f64>,
    spec: &BondMakeWholeCallSpec,
) -> Result<BondMakeWholeCallReport, InstrumentError> {
    if spec.schedule.is_empty()
        || spec.schedule.iter().any(|row| {
            !row.payment_time_years.is_finite()
                || row.payment_time_years <= 0.0
                || row.payment_time_years > 50.0
                || !row.coupon_per_100.is_finite()
                || !(0.0..=25.0).contains(&row.coupon_per_100)
                || !row.principal_redemption_per_100.is_finite()
                || !(0.0..=150.0).contains(&row.principal_redemption_per_100)
        })
        || spec
            .schedule
            .windows(2)
            .any(|window| window[1].payment_time_years <= window[0].payment_time_years)
    {
        return Err(InstrumentError::InvalidRequest(
            "make-whole call schedule is invalid".into(),
        ));
    }
    let total_principal_redemption_per_100 = spec
        .schedule
        .iter()
        .map(|row| row.principal_redemption_per_100)
        .sum::<f64>();
    if !total_principal_redemption_per_100.is_finite()
        || total_principal_redemption_per_100 <= 0.0
        || !spec.make_whole_spread_over_benchmark_bps.is_finite()
        || !(0.0..=500.0).contains(&spec.make_whole_spread_over_benchmark_bps)
        || !spec.make_whole_par_floor_clean_price_100.is_finite()
        || !(90.0..=120.0).contains(&spec.make_whole_par_floor_clean_price_100)
        || spec
            .optional_fixed_call_clean_price_100
            .is_some_and(|fixed_call| {
                !fixed_call.is_finite() || !(95.0..=130.0).contains(&fixed_call)
            })
        || !spec.issuer_current_credit_spread_bps.is_finite()
        || !(0.0..=3000.0).contains(&spec.issuer_current_credit_spread_bps)
        || !spec.refinancing_issuance_fee_per_100.is_finite()
        || !(0.0..=10.0).contains(&spec.refinancing_issuance_fee_per_100)
    {
        return Err(InstrumentError::InvalidRequest(
            "make-whole call parameters are outside their domains".into(),
        ));
    }

    let pv_at_spread = |spread_decimal: f64| -> Result<f64, InstrumentError> {
        if !spread_decimal.is_finite() {
            return Err(InstrumentError::InvalidRequest(
                "make-whole spread must be finite".into(),
            ));
        }
        let mut pv = 0.0;
        for row in &spec.schedule {
            let df = curve.discount_factor(row.payment_time_years);
            if !df.is_finite() || df <= 0.0 {
                return Err(InstrumentError::InvalidRequest(
                    "curve discount factor must be finite and positive".into(),
                ));
            }
            pv += (row.coupon_per_100 + row.principal_redemption_per_100)
                * df
                * (-spread_decimal * row.payment_time_years).exp();
        }
        if !pv.is_finite() {
            return Err(InstrumentError::InvalidRequest(
                "make-whole discounted cashflow PV is non-finite".into(),
            ));
        }
        Ok(pv)
    };

    let make_whole_discounted_cashflow_pv_100 =
        pv_at_spread(spec.make_whole_spread_over_benchmark_bps * 1e-4)?;
    let make_whole_redemption_clean_price_100 =
        make_whole_discounted_cashflow_pv_100.max(spec.make_whole_par_floor_clean_price_100);
    let is_make_whole_par_floor_binding =
        make_whole_discounted_cashflow_pv_100 <= spec.make_whole_par_floor_clean_price_100;
    let issuer_fair_non_callable_clean_price_100 =
        pv_at_spread(spec.issuer_current_credit_spread_bps * 1e-4)?;
    let effective_call_execution_price_100 = match spec.optional_fixed_call_clean_price_100 {
        Some(fixed_call) => make_whole_redemption_clean_price_100.min(fixed_call),
        None => make_whole_redemption_clean_price_100,
    };
    let make_whole_refinancing_net_present_value_100 = issuer_fair_non_callable_clean_price_100
        - make_whole_redemption_clean_price_100
        - spec.refinancing_issuance_fee_per_100;
    let effective_call_refinancing_net_present_value_100 = issuer_fair_non_callable_clean_price_100
        - effective_call_execution_price_100
        - spec.refinancing_issuance_fee_per_100;
    let is_make_whole_economically_in_the_money_for_issuer =
        make_whole_refinancing_net_present_value_100 > 0.0;

    let target_pv = make_whole_redemption_clean_price_100 + spec.refinancing_issuance_fee_per_100;
    let mut low = -0.10;
    let mut high = 0.50;
    let pv_low = pv_at_spread(low)?;
    let pv_high = pv_at_spread(high)?;
    if target_pv > pv_low || target_pv < pv_high {
        return Err(InstrumentError::CalibrationBracket);
    }
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        let pv_mid = pv_at_spread(mid)?;
        if pv_mid > target_pv {
            low = mid;
        } else {
            high = mid;
        }
    }
    let breakeven_issuer_credit_spread_for_make_whole_bps = 10_000.0 * 0.5 * (low + high);
    let report = BondMakeWholeCallReport {
        make_whole_discounted_cashflow_pv_100,
        make_whole_redemption_clean_price_100,
        is_make_whole_par_floor_binding,
        issuer_fair_non_callable_clean_price_100,
        effective_call_execution_price_100,
        make_whole_refinancing_net_present_value_100,
        effective_call_refinancing_net_present_value_100,
        is_make_whole_economically_in_the_money_for_issuer,
        breakeven_issuer_credit_spread_for_make_whole_bps,
    };
    if [
        report.make_whole_discounted_cashflow_pv_100,
        report.make_whole_redemption_clean_price_100,
        report.issuer_fair_non_callable_clean_price_100,
        report.effective_call_execution_price_100,
        report.make_whole_refinancing_net_present_value_100,
        report.effective_call_refinancing_net_present_value_100,
        report.breakeven_issuer_credit_spread_for_make_whole_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidRequest(
            "make-whole call result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DebtTrancheClaimRow {
    pub priority_rank: usize,
    pub principal_claim_million: f64,
    pub accrued_interest_claim_million: f64,
    pub collateral_earmarked_value_million: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapitalStructureWaterfallSpec {
    pub enterprise_liquidation_value_million: f64,
    pub bankruptcy_administrative_and_legal_cost_ratio: f64,
    pub apr_deviation_equity_carveout_ratio: f64,
    pub tranches: Vec<DebtTrancheClaimRow>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TrancheRecoveryDiagnostic {
    pub priority_rank: usize,
    pub total_allowed_claim_million: f64,
    pub secured_collateral_recovery_million: f64,
    pub unsecured_deficiency_claim_million: f64,
    pub unencumbered_waterfall_recovery_million: f64,
    pub total_recovery_million: f64,
    pub recovery_rate_per_100_claim: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CapitalStructureWaterfallReport {
    pub net_distributable_enterprise_value_million: f64,
    pub total_earmarked_collateral_distributed_million: f64,
    pub unencumbered_distributable_pool_million: f64,
    pub tranche_diagnostics: Vec<TrancheRecoveryDiagnostic>,
    pub residual_equity_recovery_million: f64,
    pub aggregate_debt_recovery_rate: f64,
}

pub fn evaluate_capital_structure_priority_recovery_waterfall(
    spec: &CapitalStructureWaterfallSpec,
) -> Result<CapitalStructureWaterfallReport, InstrumentError> {
    if !spec.enterprise_liquidation_value_million.is_finite()
        || spec.enterprise_liquidation_value_million < 0.0
    {
        return Err(InstrumentError::InvalidRequest(
            "enterprise liquidation value must be finite and non-negative".into(),
        ));
    }
    if !spec
        .bankruptcy_administrative_and_legal_cost_ratio
        .is_finite()
        || !(0.0..=0.50).contains(&spec.bankruptcy_administrative_and_legal_cost_ratio)
    {
        return Err(InstrumentError::InvalidRequest(
            "bankruptcy cost ratio must be finite and in [0, 0.50]".into(),
        ));
    }
    if !spec.apr_deviation_equity_carveout_ratio.is_finite()
        || !(0.0..=0.20).contains(&spec.apr_deviation_equity_carveout_ratio)
    {
        return Err(InstrumentError::InvalidRequest(
            "APR deviation equity carveout ratio must be finite and in [0, 0.20]".into(),
        ));
    }
    if spec.tranches.is_empty() {
        return Err(InstrumentError::InvalidRequest(
            "capital structure tranches must not be empty".into(),
        ));
    }
    if spec.tranches.iter().any(|tranche| {
        tranche.priority_rank < 1
            || !tranche.principal_claim_million.is_finite()
            || tranche.principal_claim_million <= 0.0
            || !tranche.accrued_interest_claim_million.is_finite()
            || tranche.accrued_interest_claim_million < 0.0
            || !tranche.collateral_earmarked_value_million.is_finite()
            || tranche.collateral_earmarked_value_million < 0.0
    }) {
        return Err(InstrumentError::InvalidRequest(
            "tranche claims and collateral are outside their domains".into(),
        ));
    }
    if !spec
        .tranches
        .windows(2)
        .all(|window| window[1].priority_rank > window[0].priority_rank)
    {
        return Err(InstrumentError::InvalidRequest(
            "tranche priority ranks must be strictly increasing".into(),
        ));
    }

    let net_distributable_enterprise_value_million = spec.enterprise_liquidation_value_million
        * (1.0 - spec.bankruptcy_administrative_and_legal_cost_ratio);
    let raw_collateral_sum = spec
        .tranches
        .iter()
        .map(|tranche| tranche.collateral_earmarked_value_million)
        .sum::<f64>();
    let collateral_scale = if raw_collateral_sum > net_distributable_enterprise_value_million
        && raw_collateral_sum > 0.0
    {
        net_distributable_enterprise_value_million / raw_collateral_sum
    } else {
        1.0
    };

    let mut first_pass = Vec::with_capacity(spec.tranches.len());
    let mut total_earmarked_collateral_distributed_million = 0.0;
    let mut total_allowed_claim_sum = 0.0;
    for tranche in &spec.tranches {
        let total_allowed_claim_million =
            tranche.principal_claim_million + tranche.accrued_interest_claim_million;
        let effective_collateral = tranche.collateral_earmarked_value_million * collateral_scale;
        let secured_collateral_recovery_million =
            total_allowed_claim_million.min(effective_collateral);
        let unsecured_deficiency_claim_million =
            (total_allowed_claim_million - secured_collateral_recovery_million).max(0.0);
        total_earmarked_collateral_distributed_million += secured_collateral_recovery_million;
        total_allowed_claim_sum += total_allowed_claim_million;
        first_pass.push((
            tranche.priority_rank,
            total_allowed_claim_million,
            secured_collateral_recovery_million,
            unsecured_deficiency_claim_million,
        ));
    }

    let raw_unencumbered_pool = (net_distributable_enterprise_value_million
        - total_earmarked_collateral_distributed_million)
        .max(0.0);
    let equity_carveout = raw_unencumbered_pool * spec.apr_deviation_equity_carveout_ratio;
    let unencumbered_distributable_pool_million = raw_unencumbered_pool - equity_carveout;
    let mut remaining_pool = unencumbered_distributable_pool_million;
    let mut tranche_diagnostics = Vec::with_capacity(first_pass.len());
    let mut total_debt_recovery_million = 0.0;
    for (
        priority_rank,
        total_allowed_claim_million,
        secured_collateral_recovery_million,
        unsecured_deficiency_claim_million,
    ) in first_pass
    {
        let unencumbered_waterfall_recovery_million =
            unsecured_deficiency_claim_million.min(remaining_pool);
        remaining_pool = (remaining_pool - unencumbered_waterfall_recovery_million).max(0.0);
        let total_recovery_million =
            secured_collateral_recovery_million + unencumbered_waterfall_recovery_million;
        let recovery_rate_per_100_claim =
            100.0 * total_recovery_million / total_allowed_claim_million;
        total_debt_recovery_million += total_recovery_million;
        tranche_diagnostics.push(TrancheRecoveryDiagnostic {
            priority_rank,
            total_allowed_claim_million,
            secured_collateral_recovery_million,
            unsecured_deficiency_claim_million,
            unencumbered_waterfall_recovery_million,
            total_recovery_million,
            recovery_rate_per_100_claim,
        });
    }
    let residual_equity_recovery_million = equity_carveout + remaining_pool;
    let aggregate_debt_recovery_rate = total_debt_recovery_million / total_allowed_claim_sum;

    let report = CapitalStructureWaterfallReport {
        net_distributable_enterprise_value_million,
        total_earmarked_collateral_distributed_million,
        unencumbered_distributable_pool_million,
        tranche_diagnostics,
        residual_equity_recovery_million,
        aggregate_debt_recovery_rate,
    };
    let diagnostics_finite = report.tranche_diagnostics.iter().all(|diagnostic| {
        [
            diagnostic.total_allowed_claim_million,
            diagnostic.secured_collateral_recovery_million,
            diagnostic.unsecured_deficiency_claim_million,
            diagnostic.unencumbered_waterfall_recovery_million,
            diagnostic.total_recovery_million,
            diagnostic.recovery_rate_per_100_claim,
        ]
        .iter()
        .all(|value| value.is_finite())
    });
    if [
        report.net_distributable_enterprise_value_million,
        report.total_earmarked_collateral_distributed_million,
        report.unencumbered_distributable_pool_million,
        report.residual_equity_recovery_million,
        report.aggregate_debt_recovery_rate,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !diagnostics_finite
    {
        return Err(InstrumentError::InvalidRequest(
            "capital-structure recovery result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ButterflyWingBondSpec {
    pub dirty_price_100: f64,
    pub yield_to_maturity: f64,
    pub modified_duration: f64,
    pub convexity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondButterflyTradeSpec {
    pub short_wing: ButterflyWingBondSpec,
    pub belly_bullet: ButterflyWingBondSpec,
    pub long_wing: ButterflyWingBondSpec,
    pub parallel_yield_shift_bps: f64,
    pub slope_steepening_long_minus_short_bps: f64,
    pub curvature_belly_underperformance_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BondButterflyTradeReport {
    pub short_wing_market_value_weight: f64,
    pub long_wing_market_value_weight: f64,
    pub short_wing_par_notional_per_100_belly_par: f64,
    pub long_wing_par_notional_per_100_belly_par: f64,
    pub barbell_weighted_yield: f64,
    pub butterfly_yield_giveup_bps: f64,
    pub barbell_weighted_convexity: f64,
    pub butterfly_net_convexity_pickup: f64,
    pub parallel_shift_pnl_per_100_mv: f64,
    pub combined_curve_scenario_pnl_per_100_mv: f64,
    pub parallel_shift_breakeven_volatility_bps: f64,
}

pub fn evaluate_duration_neutral_bond_butterfly_and_curve_scenario(
    spec: &BondButterflyTradeSpec,
) -> Result<BondButterflyTradeReport, InstrumentError> {
    let legs = [spec.short_wing, spec.belly_bullet, spec.long_wing];
    if legs.iter().any(|leg| {
        !leg.dirty_price_100.is_finite()
            || leg.dirty_price_100 <= 0.0
            || !leg.yield_to_maturity.is_finite()
            || !(-0.05..=0.30).contains(&leg.yield_to_maturity)
            || !leg.modified_duration.is_finite()
            || leg.modified_duration <= 0.0
            || leg.modified_duration > 50.0
            || !leg.convexity.is_finite()
            || leg.convexity <= 0.0
            || leg.convexity > 3000.0
    }) {
        return Err(InstrumentError::InvalidRequest(
            "butterfly leg inputs are outside their finite domains".into(),
        ));
    }
    if !(spec.short_wing.modified_duration < spec.belly_bullet.modified_duration
        && spec.belly_bullet.modified_duration < spec.long_wing.modified_duration)
    {
        return Err(InstrumentError::InvalidRequest(
            "butterfly durations must be strictly ordered".into(),
        ));
    }
    if !spec.parallel_yield_shift_bps.is_finite()
        || !(-500.0..=500.0).contains(&spec.parallel_yield_shift_bps)
    {
        return Err(InstrumentError::InvalidRequest(
            "parallel yield shift must be finite and in [-500, 500] bps".into(),
        ));
    }
    if !spec.slope_steepening_long_minus_short_bps.is_finite()
        || !(-500.0..=500.0).contains(&spec.slope_steepening_long_minus_short_bps)
    {
        return Err(InstrumentError::InvalidRequest(
            "slope twist must be finite and in [-500, 500] bps".into(),
        ));
    }
    if !spec.curvature_belly_underperformance_bps.is_finite()
        || !(-500.0..=500.0).contains(&spec.curvature_belly_underperformance_bps)
    {
        return Err(InstrumentError::InvalidRequest(
            "belly curvature shock must be finite and in [-500, 500] bps".into(),
        ));
    }

    let duration_span = spec.long_wing.modified_duration - spec.short_wing.modified_duration;
    let short_wing_market_value_weight =
        (spec.long_wing.modified_duration - spec.belly_bullet.modified_duration) / duration_span;
    let long_wing_market_value_weight =
        (spec.belly_bullet.modified_duration - spec.short_wing.modified_duration) / duration_span;
    if duration_span < f64::MIN_POSITIVE
        || short_wing_market_value_weight < f64::MIN_POSITIVE
        || long_wing_market_value_weight < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::InvalidRequest(
            "butterfly duration span and wing weights must be normal-positive".into(),
        ));
    }
    let short_wing_par_notional_per_100_belly_par = 100.0
        * short_wing_market_value_weight
        * (spec.belly_bullet.dirty_price_100 / spec.short_wing.dirty_price_100);
    let long_wing_par_notional_per_100_belly_par = 100.0
        * long_wing_market_value_weight
        * (spec.belly_bullet.dirty_price_100 / spec.long_wing.dirty_price_100);
    let barbell_weighted_yield = short_wing_market_value_weight * spec.short_wing.yield_to_maturity
        + long_wing_market_value_weight * spec.long_wing.yield_to_maturity;
    let butterfly_yield_giveup_bps =
        10_000.0 * (barbell_weighted_yield - spec.belly_bullet.yield_to_maturity);
    let barbell_weighted_convexity = short_wing_market_value_weight * spec.short_wing.convexity
        + long_wing_market_value_weight * spec.long_wing.convexity;
    let butterfly_net_convexity_pickup = barbell_weighted_convexity - spec.belly_bullet.convexity;
    let dy_parallel = spec.parallel_yield_shift_bps * 1e-4;
    let parallel_shift_pnl_per_100_mv =
        100.0 * 0.5 * butterfly_net_convexity_pickup * dy_parallel * dy_parallel;
    let dy_s =
        (spec.parallel_yield_shift_bps - 0.5 * spec.slope_steepening_long_minus_short_bps) * 1e-4;
    let dy_b = (spec.parallel_yield_shift_bps + spec.curvature_belly_underperformance_bps) * 1e-4;
    let dy_l =
        (spec.parallel_yield_shift_bps + 0.5 * spec.slope_steepening_long_minus_short_bps) * 1e-4;
    let r_s =
        -spec.short_wing.modified_duration * dy_s + 0.5 * spec.short_wing.convexity * dy_s * dy_s;
    let r_b = -spec.belly_bullet.modified_duration * dy_b
        + 0.5 * spec.belly_bullet.convexity * dy_b * dy_b;
    let r_l =
        -spec.long_wing.modified_duration * dy_l + 0.5 * spec.long_wing.convexity * dy_l * dy_l;
    let combined_curve_scenario_pnl_per_100_mv =
        100.0 * (short_wing_market_value_weight * r_s + long_wing_market_value_weight * r_l - r_b);
    let parallel_shift_breakeven_volatility_bps = if butterfly_net_convexity_pickup > 0.0
        && butterfly_yield_giveup_bps < 0.0
    {
        10_000.0
            * (2.0 * (-butterfly_yield_giveup_bps * 1e-4) / butterfly_net_convexity_pickup).sqrt()
    } else {
        0.0
    };

    let report = BondButterflyTradeReport {
        short_wing_market_value_weight,
        long_wing_market_value_weight,
        short_wing_par_notional_per_100_belly_par,
        long_wing_par_notional_per_100_belly_par,
        barbell_weighted_yield,
        butterfly_yield_giveup_bps,
        barbell_weighted_convexity,
        butterfly_net_convexity_pickup,
        parallel_shift_pnl_per_100_mv,
        combined_curve_scenario_pnl_per_100_mv,
        parallel_shift_breakeven_volatility_bps,
    };
    if [
        report.short_wing_market_value_weight,
        report.long_wing_market_value_weight,
        report.short_wing_par_notional_per_100_belly_par,
        report.long_wing_par_notional_per_100_belly_par,
        report.barbell_weighted_yield,
        report.butterfly_yield_giveup_bps,
        report.barbell_weighted_convexity,
        report.butterfly_net_convexity_pickup,
        report.parallel_shift_pnl_per_100_mv,
        report.combined_curve_scenario_pnl_per_100_mv,
        report.parallel_shift_breakeven_volatility_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.short_wing_par_notional_per_100_belly_par < f64::MIN_POSITIVE
        || report.long_wing_par_notional_per_100_belly_par < f64::MIN_POSITIVE
        || report.barbell_weighted_convexity < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::InvalidRequest(
            "bond butterfly result is non-finite or has non-normal-positive notionals or convexity"
                .into(),
        ));
    }
    Ok(report)
}

/// Convertible asset-swap and ASCOT inputs in consistent nominal currency units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerAscotConvertibleAssetSwapSpec {
    pub nominal: f64,
    pub convertible_dirty_price: f64,
    /// Validated reference parity; not used in the specified CB-return option model.
    pub parity_value: f64,
    pub coupon_rate: f64,
    pub coupon_frequency_per_year: usize,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub recall_spread_fee_bps: f64,
    pub convertible_return_volatility: f64,
    pub ascot_option_expiry_years: f64,
}

/// Credit floor, swap recall economics, and intrinsic-floored ASCOT option value.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerAscotConvertibleAssetSwapReport {
    pub risk_free_annuity_factor: f64,
    pub risky_annuity_factor: f64,
    pub risky_bond_floor_pv: f64,
    pub embedded_equity_option_value: f64,
    pub interest_rate_swap_mtm: f64,
    pub par_asset_swap_spread_bps: f64,
    pub ascot_recall_strike_price: f64,
    pub ascot_intrinsic_value: f64,
    pub ascot_theoretical_option_value: f64,
    pub ascot_time_value: f64,
    pub ascot_effective_leverage_multiple: f64,
    pub credit_spread_dv01: f64,
}

/// De Spiegeleer--Schoutens convertible asset-swap decomposition with positive
/// IRS MTM charged on recall. The Black-76 approximation uses CB return volatility
/// and coupon yield, with an immediate-exercise intrinsic floor.
pub fn evaluate_ascot_convertible_asset_swap_decomposition(
    spec: &DeSpiegeleerAscotConvertibleAssetSwapSpec,
) -> Result<DeSpiegeleerAscotConvertibleAssetSwapReport, InstrumentError> {
    let finite_fields = [
        spec.nominal,
        spec.convertible_dirty_price,
        spec.parity_value,
        spec.coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.recall_spread_fee_bps,
        spec.convertible_return_volatility,
        spec.ascot_option_expiry_years,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.nominal > 0.0
        && spec.convertible_dirty_price > 0.0
        && spec.parity_value > 0.0
        && (0.0..=0.25).contains(&spec.coupon_rate)
        && (1..=12).contains(&spec.coupon_frequency_per_year)
        && (0.10..=30.0).contains(&spec.maturity_years)
        && (0.02..=spec.maturity_years).contains(&spec.ascot_option_expiry_years)
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && (0.0001..=0.30).contains(&spec.credit_spread)
        && (0.0..=500.0).contains(&spec.recall_spread_fee_bps)
        && (0.01..=1.50).contains(&spec.convertible_return_volatility);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid De Spiegeleer ASCOT convertible asset swap spec".to_string(),
        ));
    }

    let m = ((spec.maturity_years * spec.coupon_frequency_per_year as f64).round() as usize).max(1);
    let dt = spec.maturity_years / m as f64;
    let mut risk_free_annuity_factor = 0.0;
    let mut risky_annuity_factor = 0.0;
    let mut coupon_weighted_time = 0.0;
    for j in 1..=m {
        let t_j = j as f64 * dt;
        risk_free_annuity_factor += dt * (-spec.risk_free_rate * t_j).exp();
        risky_annuity_factor += dt * (-(spec.risk_free_rate + spec.credit_spread) * t_j).exp();
        coupon_weighted_time +=
            t_j * dt * (-(spec.risk_free_rate + spec.credit_spread) * t_j).exp();
    }
    let risky_bond_floor_pv = spec.coupon_rate * spec.nominal * risky_annuity_factor
        + spec.nominal * (-(spec.risk_free_rate + spec.credit_spread) * spec.maturity_years).exp();
    let embedded_equity_option_value =
        (spec.convertible_dirty_price - risky_bond_floor_pv).max(0.0);
    let interest_rate_swap_mtm = spec.coupon_rate * spec.nominal * risk_free_annuity_factor
        + spec.nominal * (-spec.risk_free_rate * spec.maturity_years).exp()
        - spec.nominal;
    let par_asset_swap_spread_bps = 10_000.0
        * (spec.nominal - risky_bond_floor_pv + interest_rate_swap_mtm)
        / (spec.nominal * risk_free_annuity_factor);
    let ascot_recall_strike_price = spec.nominal
        + interest_rate_swap_mtm.max(0.0)
        + spec.nominal * (spec.recall_spread_fee_bps / 10_000.0) * spec.ascot_option_expiry_years;

    let tau = spec.ascot_option_expiry_years;
    let c_yield = (spec.coupon_rate * spec.nominal) / spec.convertible_dirty_price;
    let f_cb = spec.convertible_dirty_price * ((spec.risk_free_rate - c_yield) * tau).exp();
    if ![
        risk_free_annuity_factor,
        risky_annuity_factor,
        risky_bond_floor_pv,
        ascot_recall_strike_price,
        f_cb,
    ]
    .iter()
    .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::Valuation(
            "non-finite ASCOT convertible asset swap decomposition output".to_string(),
        ));
    }
    let sigma = spec.convertible_return_volatility * tau.sqrt();
    let d_1 = (brc_log_price_ratio(f_cb, ascot_recall_strike_price) + 0.5 * sigma * sigma) / sigma;
    let d_2 = d_1 - sigma;
    let ascot_intrinsic_value = (spec.convertible_dirty_price - ascot_recall_strike_price).max(0.0);
    let black76_call = (-spec.risk_free_rate * tau).exp()
        * (f_cb * ql_math::norm_cdf(d_1) - ascot_recall_strike_price * ql_math::norm_cdf(d_2));
    let ascot_theoretical_option_value = black76_call.max(ascot_intrinsic_value);
    let ascot_time_value = ascot_theoretical_option_value - ascot_intrinsic_value;
    let ascot_effective_leverage_multiple =
        spec.convertible_dirty_price / ascot_theoretical_option_value.max(1e-6);
    let credit_spread_dv01 = 1e-4
        * (spec.coupon_rate * spec.nominal * coupon_weighted_time
            + spec.maturity_years
                * spec.nominal
                * (-(spec.risk_free_rate + spec.credit_spread) * spec.maturity_years).exp());
    if [
        risk_free_annuity_factor,
        risky_annuity_factor,
        risky_bond_floor_pv,
        embedded_equity_option_value,
        interest_rate_swap_mtm,
        par_asset_swap_spread_bps,
        ascot_recall_strike_price,
        ascot_intrinsic_value,
        ascot_theoretical_option_value,
        ascot_time_value,
        ascot_effective_leverage_multiple,
        credit_spread_dv01,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::Valuation(
            "non-finite ASCOT convertible asset swap decomposition output".to_string(),
        ));
    }
    Ok(DeSpiegeleerAscotConvertibleAssetSwapReport {
        risk_free_annuity_factor,
        risky_annuity_factor,
        risky_bond_floor_pv,
        embedded_equity_option_value,
        interest_rate_swap_mtm,
        par_asset_swap_spread_bps,
        ascot_recall_strike_price,
        ascot_intrinsic_value,
        ascot_theoretical_option_value,
        ascot_time_value,
        ascot_effective_leverage_multiple,
        credit_spread_dv01,
    })
}

/// Continuous-coupon risky-floor/European-warrant underpricing proxy.
/// CDS spread and equity volatility are separate, caller-supplied benchmarks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AmmannKindWildeConvertibleUnderpricingSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub cds_credit_spread: f64,
    pub dividend_yield: f64,
    pub benchmark_equity_volatility: f64,
    pub market_dirty_price: f64,
}

/// Two conditional inversions, not a joint identification of volatility and credit.
/// Relative underpricing and volatility discount use fractions, not percent scaling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AmmannKindWildeConvertibleUnderpricingReport {
    pub conversion_parity: f64,
    pub risky_straight_bond_floor: f64,
    pub embedded_warrant_theoretical_value: f64,
    pub theoretical_convertible_model_value: f64,
    pub akw_underpricing_dollars: f64,
    pub akw_relative_underpricing_pct: f64,
    pub cb_implied_volatility: f64,
    pub implied_volatility_discount_vol_pts: f64,
    pub cb_implied_credit_spread: f64,
    pub implied_liquidity_spread_over_cds_bps: f64,
    pub analytical_vega_per_1pct_vol: f64,
    pub analytical_omicron_per_1bp_spread: f64,
    pub vol_to_spread_equivalence_bps_per_vol_pt: f64,
}

fn akw_risky_bond_floor_and_spread_derivative(
    spec: &AmmannKindWildeConvertibleUnderpricingSpec,
    spread: f64,
) -> (f64, f64) {
    let t = spec.maturity_years;
    let y = spec.risk_free_rate + spread;
    let x = y * t;
    let exp_neg_x = (-x).exp();
    let (a, a_s) = if x.abs() < 1e-3 {
        (
            t * (1.0 - x / 2.0 + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0),
            -t * t * (0.5 - x / 3.0 + x * x / 8.0 - x.powi(3) / 30.0 + x.powi(4) / 144.0),
        )
    } else {
        let a = -(-x).exp_m1() / y;
        (a, (t * exp_neg_x - a) / y)
    };
    (
        spec.par_value * spec.annual_coupon_rate * a + spec.par_value * exp_neg_x,
        spec.par_value * spec.annual_coupon_rate * a_s - spec.par_value * t * exp_neg_x,
    )
}

/// Diagnose model underpricing and invert volatility/CDS-plus-residual spread separately.
/// This proxy does not model call/put/reset clauses or identify a pure liquidity premium.
pub fn evaluate_convertible_implied_volatility_and_underpricing_spread(
    spec: &AmmannKindWildeConvertibleUnderpricingSpec,
) -> Result<AmmannKindWildeConvertibleUnderpricingReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidParameter(
            "invalid Ammann-Kind-Wilde convertible underpricing specification".into(),
        )
    };
    let finite_fields = [
        spec.spot_price,
        spec.par_value,
        spec.conversion_ratio,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.cds_credit_spread,
        spec.dividend_yield,
        spec.benchmark_equity_volatility,
        spec.market_dirty_price,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.par_value > 0.0
        && spec.conversion_ratio > 0.0
        && spec.market_dirty_price > 0.0
        && (0.0..=0.30).contains(&spec.annual_coupon_rate)
        && (0.10..=30.0).contains(&spec.maturity_years)
        && (-0.05..=0.25).contains(&spec.risk_free_rate)
        && (0.0005..=0.35).contains(&spec.cds_credit_spread)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.05..=1.50).contains(&spec.benchmark_equity_volatility);
    if !valid {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let conversion_parity = spec.conversion_ratio * spec.spot_price;
    let forward_parity_pv = conversion_parity * (-spec.dividend_yield * t).exp();
    let (risky_straight_bond_floor, b_s_0) =
        akw_risky_bond_floor_and_spread_derivative(spec, spec.cds_credit_spread);
    if [
        conversion_parity,
        forward_parity_pv,
        risky_straight_bond_floor,
    ]
    .iter()
    .any(|value| !value.is_finite() || *value < f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let price = |sigma: f64, spread: f64| -> Result<(f64, f64, f64, f64), InstrumentError> {
        let (b, b_s) = akw_risky_bond_floor_and_spread_derivative(spec, spread);
        if !b.is_finite() || b <= 0.0 || !b_s.is_finite() {
            return Err(invalid());
        }
        let v = sigma * t.sqrt();
        let log_ratio = brc_log_price_ratio(forward_parity_pv, b);
        let d1 = (log_ratio + 0.5 * v * v) / v;
        let d2 = d1 - v;
        let raw_warrant = forward_parity_pv * norm_cdf(d1) - b * norm_cdf(d2);
        // Reject before max: a NaN must not become a zero warrant.
        if !raw_warrant.is_finite() || !d1.is_finite() || !d2.is_finite() {
            return Err(invalid());
        }
        let value = b + raw_warrant.max(0.0);
        if !value.is_finite() {
            return Err(invalid());
        }
        Ok((value, d1, d2, b_s))
    };
    let (theoretical_convertible_model_value, d1_0, d2_0, _) =
        price(spec.benchmark_equity_volatility, spec.cds_credit_spread)?;
    let embedded_warrant_theoretical_value =
        theoretical_convertible_model_value - risky_straight_bond_floor;
    let akw_underpricing_dollars = theoretical_convertible_model_value - spec.market_dirty_price;
    let akw_relative_underpricing_pct =
        akw_underpricing_dollars / theoretical_convertible_model_value;
    let analytical_vega_per_1pct_vol = 0.01 * forward_parity_pv * norm_pdf(d1_0) * t.sqrt();
    let analytical_omicron_per_1bp_spread = 1e-4 * b_s_0 * norm_cdf(-d2_0);
    if !analytical_vega_per_1pct_vol.is_finite()
        || analytical_vega_per_1pct_vol <= 0.0
        || !analytical_omicron_per_1bp_spread.is_finite()
        || -analytical_omicron_per_1bp_spread <= 0.0
    {
        return Err(invalid());
    }
    let vol_to_spread_equivalence_bps_per_vol_pt =
        analytical_vega_per_1pct_vol / (-analytical_omicron_per_1bp_spread);
    let v_min_sigma = risky_straight_bond_floor.max(forward_parity_pv);
    let v_max_sigma = price(2.50, spec.cds_credit_spread)?.0;
    let v_min_s = price(spec.benchmark_equity_volatility, 1.0)?.0;
    let v_max_s = price(spec.benchmark_equity_volatility, 0.0)?.0;
    if !(spec.market_dirty_price > v_min_sigma + 1e-6
        && spec.market_dirty_price < v_max_sigma - 1e-6
        && spec.market_dirty_price > v_min_s + 1e-6
        && spec.market_dirty_price < v_max_s - 1e-6)
    {
        return Err(InstrumentError::InvalidParameter(
            "convertible market dirty price is outside the implied volatility/spread calibration bracket"
                .into(),
        ));
    }

    let mut low = 1e-4;
    let mut high = 2.50;
    let mut cb_implied_volatility = spec.benchmark_equity_volatility;
    for _ in 0..64 {
        let (value, d1, _, _) = price(cb_implied_volatility, spec.cds_credit_spread)?;
        let residual = value - spec.market_dirty_price;
        if residual == 0.0 {
            continue;
        }
        if residual > 0.0 {
            high = cb_implied_volatility;
        } else {
            low = cb_implied_volatility;
        }
        let derivative = forward_parity_pv * norm_pdf(d1) * t.sqrt();
        let candidate = cb_implied_volatility - residual / derivative;
        cb_implied_volatility = if candidate.is_finite() && candidate > low && candidate < high {
            candidate
        } else {
            0.5 * (low + high)
        };
    }
    let implied_volatility_discount_vol_pts =
        spec.benchmark_equity_volatility - cb_implied_volatility;

    low = 0.0;
    high = 1.0;
    let mut cb_implied_credit_spread = spec.cds_credit_spread;
    for _ in 0..64 {
        let (value, _, d2, b_s) =
            price(spec.benchmark_equity_volatility, cb_implied_credit_spread)?;
        let residual = value - spec.market_dirty_price;
        if residual == 0.0 {
            continue;
        }
        // Credit spread has the opposite monotonicity to volatility.
        if residual > 0.0 {
            low = cb_implied_credit_spread;
        } else {
            high = cb_implied_credit_spread;
        }
        let derivative = b_s * norm_cdf(-d2);
        let candidate = cb_implied_credit_spread - residual / derivative;
        cb_implied_credit_spread = if candidate.is_finite() && candidate > low && candidate < high {
            candidate
        } else {
            0.5 * (low + high)
        };
    }
    let implied_liquidity_spread_over_cds_bps =
        10_000.0 * (cb_implied_credit_spread - spec.cds_credit_spread);
    let report = AmmannKindWildeConvertibleUnderpricingReport {
        conversion_parity,
        risky_straight_bond_floor,
        embedded_warrant_theoretical_value,
        theoretical_convertible_model_value,
        akw_underpricing_dollars,
        akw_relative_underpricing_pct,
        cb_implied_volatility,
        implied_volatility_discount_vol_pts,
        cb_implied_credit_spread,
        implied_liquidity_spread_over_cds_bps,
        analytical_vega_per_1pct_vol,
        analytical_omicron_per_1bp_spread,
        vol_to_spread_equivalence_bps_per_vol_pt,
    };
    if [
        report.conversion_parity,
        report.risky_straight_bond_floor,
        report.embedded_warrant_theoretical_value,
        report.theoretical_convertible_model_value,
        report.akw_underpricing_dollars,
        report.akw_relative_underpricing_pct,
        report.cb_implied_volatility,
        report.implied_volatility_discount_vol_pts,
        report.cb_implied_credit_spread,
        report.implied_liquidity_spread_over_cds_bps,
        report.analytical_vega_per_1pct_vol,
        report.analytical_omicron_per_1bp_spread,
        report.vol_to_spread_equivalence_bps_per_vol_pt,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// European floor-plus-call convertible proxy with recall-weighted stock-borrow
/// carry, capped forced buy-in slippage, and an optional OTM call reverse hedge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerStockBorrowRecallConvertibleSpec {
    pub par_notional: f64,
    pub conversion_ratio_shares: f64,
    pub spot_price_s0: f64,
    pub coupon_rate_annual: f64,
    pub coupon_frequency_per_year: usize,
    pub maturity_years_t: f64,
    pub risk_free_rate_r: f64,
    pub credit_spread_s: f64,
    pub dividend_yield_q: f64,
    pub equity_volatility_sigma: f64,
    pub base_stock_borrow_fee_b0: f64,
    pub recall_hazard_rate_lambda: f64,
    pub squeeze_borrow_fee_spike_delta_b: f64,
    pub forced_buyin_slippage_fraction: f64,
    pub reverse_hedge_call_strike_moneyness: f64,
}

/// Nested carry valuations and hedge frictions. Delta is per conversion share;
/// the separately quoted reverse-hedge cost is not deducted from the CB values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerStockBorrowRecallConvertibleReport {
    pub conversion_price_k: f64,
    pub conversion_parity: f64,
    pub risky_straight_bond_floor: f64,
    pub cumulative_recall_probability: f64,
    pub expected_effective_borrow_fee_rate: f64,
    pub frictionless_zero_borrow_cb_value: f64,
    pub baseline_borrow_cb_value: f64,
    pub recall_squeeze_carry_cb_value: f64,
    pub base_borrow_cost_drag: f64,
    pub incremental_squeeze_fee_drag: f64,
    pub recall_adjusted_equity_delta: f64,
    pub expected_forced_buyin_slippage_pv: f64,
    pub recall_and_buyin_adjusted_cb_value: f64,
    pub reverse_hedge_otm_call_protection_cost: f64,
    pub implied_all_in_borrow_spread: f64,
}

/// Evaluate the supplied De Spiegeleer/Schoutens and Calamos borrow scenario
/// with a Stefanini-style reverse hedge. Recall is a constant hazard, not a
/// simulated stopping time; neither contractual early exercise nor availability
/// of a stock loan is inferred by this European approximation.
pub fn evaluate_stock_borrow_recall_convertible_arbitrage(
    spec: &DeSpiegeleerStockBorrowRecallConvertibleSpec,
) -> Result<DeSpiegeleerStockBorrowRecallConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid De Spiegeleer stock-borrow recall convertible specification".to_string(),
        )
    };
    if [
        spec.par_notional,
        spec.conversion_ratio_shares,
        spec.spot_price_s0,
        spec.coupon_rate_annual,
        spec.maturity_years_t,
        spec.risk_free_rate_r,
        spec.credit_spread_s,
        spec.dividend_yield_q,
        spec.equity_volatility_sigma,
        spec.base_stock_borrow_fee_b0,
        spec.recall_hazard_rate_lambda,
        spec.squeeze_borrow_fee_spike_delta_b,
        spec.forced_buyin_slippage_fraction,
        spec.reverse_hedge_call_strike_moneyness,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.par_notional <= 0.0
        || spec.conversion_ratio_shares <= 0.0
        || spec.spot_price_s0 <= 0.0
        || spec.coupon_rate_annual < 0.0
        || !matches!(spec.coupon_frequency_per_year, 1 | 2 | 4 | 12)
        || spec.maturity_years_t <= 0.0
        || spec.credit_spread_s < 0.0
        || spec.dividend_yield_q < 0.0
        || spec.equity_volatility_sigma <= 0.0
        || spec.base_stock_borrow_fee_b0 < 0.0
        || spec.recall_hazard_rate_lambda < 0.0
        || spec.squeeze_borrow_fee_spike_delta_b < 0.0
        || !(0.0..1.0).contains(&spec.forced_buyin_slippage_fraction)
        || spec.reverse_hedge_call_strike_moneyness <= 1.0
        || spec.risk_free_rate_r + spec.credit_spread_s <= -1.0
    {
        return Err(invalid());
    }
    let t = spec.maturity_years_t;
    let conversion_price_k = spec.par_notional / spec.conversion_ratio_shares;
    let conversion_parity = spec.conversion_ratio_shares * spec.spot_price_s0;
    let risky_rate = spec.risk_free_rate_r + spec.credit_spread_s;
    let m = spec.coupon_frequency_per_year as f64;
    let dt = 1.0 / m;
    let coupon_per_period = spec.par_notional * spec.coupon_rate_annual / m;
    let coupon_steps = (t / dt).ceil();
    let vol_sqrt_t = spec.equity_volatility_sigma * t.sqrt();
    if [
        conversion_price_k,
        conversion_parity,
        risky_rate,
        coupon_per_period,
        vol_sqrt_t,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || conversion_price_k <= 0.0
        || conversion_parity <= 0.0
        || vol_sqrt_t <= 0.0
        || !coupon_steps.is_finite()
        || coupon_steps >= usize::MAX as f64
        || t - dt == t
    {
        return Err(invalid());
    }
    let cumulative_recall_probability =
        (-(-spec.recall_hazard_rate_lambda * t).exp_m1()).clamp(0.0, 1.0);
    let expected_effective_borrow_fee_rate = spec.base_stock_borrow_fee_b0
        + cumulative_recall_probability * spec.squeeze_borrow_fee_spike_delta_b;
    let sigma_sq = spec.equity_volatility_sigma * spec.equity_volatility_sigma;
    let log_s_over_k = brc_log_price_ratio(spec.spot_price_s0, conversion_price_k);
    let df_r = (-spec.risk_free_rate_r * t).exp();
    let bsm_call_with_borrow = |borrow_fee: f64| -> Result<(f64, f64), InstrumentError> {
        let effective_yield = spec.dividend_yield_q + borrow_fee;
        let df_q = (-effective_yield * t).exp();
        let discounted_spot = spec.spot_price_s0 * df_q;
        let discounted_strike = conversion_price_k * df_r;
        if !discounted_spot.is_finite()
            || !discounted_strike.is_finite()
            || discounted_spot <= 0.0
            || discounted_strike <= 0.0
        {
            return Err(invalid());
        }
        let d1 = (log_s_over_k + (spec.risk_free_rate_r - effective_yield + 0.5 * sigma_sq) * t)
            / vol_sqrt_t;
        let d2 = d1 - vol_sqrt_t;
        let raw_call = discounted_spot * norm_cdf(d1) - discounted_strike * norm_cdf(d2);
        let raw_delta = df_q * norm_cdf(d1);
        // Check before max/clamp so a NaN cannot masquerade as a zero call.
        if !raw_call.is_finite() || !raw_delta.is_finite() {
            return Err(invalid());
        }
        Ok((raw_call.max(0.0), raw_delta.clamp(0.0, 1.0)))
    };
    let (call_zero, _) = bsm_call_with_borrow(0.0)?;
    let (call_base, _) = bsm_call_with_borrow(spec.base_stock_borrow_fee_b0)?;
    let (call_squeeze, recall_adjusted_equity_delta) =
        bsm_call_with_borrow(expected_effective_borrow_fee_rate)?;
    let c_zero = spec.conversion_ratio_shares * call_zero;
    let raw_c_base = spec.conversion_ratio_shares * call_base;
    let raw_c_squeeze = spec.conversion_ratio_shares * call_squeeze;
    if [c_zero, raw_c_base, raw_c_squeeze]
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    let c_base = raw_c_base.min(c_zero);
    let c_squeeze = raw_c_squeeze.min(c_base);
    // Reverse the backward-grid indices to sum coupons chronologically without
    // allocating or sorting a schedule. The stub uses the same T - k * dt grid.
    let mut risky_straight_bond_floor = 0.0;
    for k in (0..=coupon_steps as usize).rev() {
        let time = t - k as f64 * dt;
        if time > 1e-12 {
            risky_straight_bond_floor += coupon_per_period * (-risky_rate * time).exp();
        }
    }
    risky_straight_bond_floor += spec.par_notional * (-risky_rate * t).exp();
    let frictionless_zero_borrow_cb_value = risky_straight_bond_floor + c_zero;
    let baseline_borrow_cb_value = risky_straight_bond_floor + c_base;
    let recall_squeeze_carry_cb_value = risky_straight_bond_floor + c_squeeze;
    let base_borrow_cost_drag =
        (frictionless_zero_borrow_cb_value - baseline_borrow_cb_value).max(0.0);
    let incremental_squeeze_fee_drag =
        (baseline_borrow_cb_value - recall_squeeze_carry_cb_value).max(0.0);
    let raw_buyin_pv = spec.conversion_ratio_shares
        * spec.spot_price_s0
        * recall_adjusted_equity_delta
        * spec.forced_buyin_slippage_fraction
        * cumulative_recall_probability
        * (-0.5 * spec.risk_free_rate_r * t).exp();
    if !raw_buyin_pv.is_finite() {
        return Err(invalid());
    }
    let expected_forced_buyin_slippage_pv = raw_buyin_pv.clamp(0.0, c_squeeze);
    let recall_and_buyin_adjusted_cb_value =
        risky_straight_bond_floor + (c_squeeze - expected_forced_buyin_slippage_pv);
    let reverse_strike = spec.spot_price_s0 * spec.reverse_hedge_call_strike_moneyness;
    let d1_reverse = (-spec.reverse_hedge_call_strike_moneyness.ln()
        + (spec.risk_free_rate_r - spec.dividend_yield_q - spec.base_stock_borrow_fee_b0
            + 0.5 * sigma_sq)
            * t)
        / vol_sqrt_t;
    let d2_reverse = d1_reverse - vol_sqrt_t;
    let reverse_discounted_strike = reverse_strike * df_r;
    let raw_reverse_call = spec.spot_price_s0
        * (-(spec.dividend_yield_q + spec.base_stock_borrow_fee_b0) * t).exp()
        * norm_cdf(d1_reverse)
        - reverse_discounted_strike * norm_cdf(d2_reverse);
    if !reverse_strike.is_finite()
        || !reverse_discounted_strike.is_finite()
        || reverse_discounted_strike <= 0.0
        || !raw_reverse_call.is_finite()
    {
        return Err(invalid());
    }
    let reverse_hedge_otm_call_protection_cost =
        spec.conversion_ratio_shares * recall_adjusted_equity_delta * raw_reverse_call.max(0.0);
    let total_borrow_drag =
        (frictionless_zero_borrow_cb_value - recall_and_buyin_adjusted_cb_value).max(0.0);
    let short_notional =
        spec.conversion_ratio_shares * spec.spot_price_s0 * recall_adjusted_equity_delta;
    if !total_borrow_drag.is_finite() || !short_notional.is_finite() {
        return Err(invalid());
    }
    let implied_all_in_borrow_spread = if short_notional.is_finite() && short_notional * t > 1e-12 {
        expected_effective_borrow_fee_rate
            + (expected_forced_buyin_slippage_pv / t) / short_notional
    } else {
        expected_effective_borrow_fee_rate
    };
    let report = DeSpiegeleerStockBorrowRecallConvertibleReport {
        conversion_price_k,
        conversion_parity,
        risky_straight_bond_floor,
        cumulative_recall_probability,
        expected_effective_borrow_fee_rate,
        frictionless_zero_borrow_cb_value,
        baseline_borrow_cb_value,
        recall_squeeze_carry_cb_value,
        base_borrow_cost_drag,
        incremental_squeeze_fee_drag,
        recall_adjusted_equity_delta,
        expected_forced_buyin_slippage_pv,
        recall_and_buyin_adjusted_cb_value,
        reverse_hedge_otm_call_protection_cost,
        implied_all_in_borrow_spread,
    };
    if [
        report.conversion_price_k,
        report.conversion_parity,
        report.risky_straight_bond_floor,
        report.cumulative_recall_probability,
        report.expected_effective_borrow_fee_rate,
        report.frictionless_zero_borrow_cb_value,
        report.baseline_borrow_cb_value,
        report.recall_squeeze_carry_cb_value,
        report.base_borrow_cost_drag,
        report.incremental_squeeze_fee_drag,
        report.recall_adjusted_equity_delta,
        report.expected_forced_buyin_slippage_pv,
        report.recall_and_buyin_adjusted_cb_value,
        report.reverse_hedge_otm_call_protection_cost,
        report.implied_all_in_borrow_spread,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.conversion_price_k < f64::MIN_POSITIVE
        || report.conversion_parity < f64::MIN_POSITIVE
        || report.risky_straight_bond_floor < f64::MIN_POSITIVE
        || report.frictionless_zero_borrow_cb_value < f64::MIN_POSITIVE
        || report.baseline_borrow_cb_value < f64::MIN_POSITIVE
        || report.recall_squeeze_carry_cb_value < f64::MIN_POSITIVE
        || report.recall_and_buyin_adjusted_cb_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// European convertible decomposition with discrete hedge costs and an
/// asymptotic no-trade band. Inputs use the supplied Leland cost convention.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerGammaScalpingBandwidthConvertibleSpec {
    pub par_notional: f64,
    pub conversion_ratio_shares: f64,
    pub spot_price_s0: f64,
    pub coupon_rate_annual: f64,
    pub coupon_frequency_per_year: usize,
    pub maturity_years_t: f64,
    pub risk_free_rate_r: f64,
    pub credit_spread_s: f64,
    pub dividend_yield_q: f64,
    pub implied_volatility_sigma_imp: f64,
    pub realized_volatility_sigma_real: f64,
    pub rehedging_interval_years_dt: f64,
    pub proportional_stock_tc_rate_k: f64,
    pub absolute_risk_aversion_gamma: f64,
    pub default_hazard_rate_lambda: f64,
    pub default_equity_jump_loss_fraction: f64,
    pub recovery_rate_on_par: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerGammaScalpingBandwidthConvertibleReport {
    pub conversion_price_k: f64,
    pub conversion_parity: f64,
    pub risky_straight_bond_floor: f64,
    pub frictionless_cb_fair_value: f64,
    pub cb_equity_share_delta: f64,
    pub cb_dollar_gamma_1pct: f64,
    pub leland_transaction_cost_number: f64,
    pub leland_long_gamma_effective_volatility: f64,
    pub leland_friction_adjusted_cb_value: f64,
    pub rehedging_transaction_cost_drag: f64,
    pub breakeven_realized_volatility: f64,
    pub expected_annual_gamma_theta_pnl: f64,
    pub whalley_wilmott_delta_half_bandwidth_shares: f64,
    pub jump_to_default_hedged_loss_pv: f64,
    pub net_arbitrage_edge_over_frictionless: f64,
}

/// Compare implied/realized-volatility values, long-gamma transaction-cost drag,
/// Whalley-Wilmott bandwidth, and default loss net of the short-stock windfall.
/// This local European approximation does not simulate an optimal hedge policy.
pub fn evaluate_convertible_gamma_scalping_and_rehedging_bandwidth(
    spec: &DeSpiegeleerGammaScalpingBandwidthConvertibleSpec,
) -> Result<DeSpiegeleerGammaScalpingBandwidthConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid De Spiegeleer convertible gamma-scalping bandwidth specification".to_string(),
        )
    };
    if [
        spec.par_notional,
        spec.conversion_ratio_shares,
        spec.spot_price_s0,
        spec.coupon_rate_annual,
        spec.maturity_years_t,
        spec.risk_free_rate_r,
        spec.credit_spread_s,
        spec.dividend_yield_q,
        spec.implied_volatility_sigma_imp,
        spec.realized_volatility_sigma_real,
        spec.rehedging_interval_years_dt,
        spec.proportional_stock_tc_rate_k,
        spec.absolute_risk_aversion_gamma,
        spec.default_hazard_rate_lambda,
        spec.default_equity_jump_loss_fraction,
        spec.recovery_rate_on_par,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.par_notional <= 0.0
        || spec.conversion_ratio_shares <= 0.0
        || spec.spot_price_s0 <= 0.0
        || spec.coupon_rate_annual < 0.0
        || !matches!(spec.coupon_frequency_per_year, 1 | 2 | 4 | 12)
        || spec.maturity_years_t <= 0.0
        || spec.credit_spread_s < 0.0
        || spec.dividend_yield_q < 0.0
        || spec.implied_volatility_sigma_imp <= 0.0
        || spec.realized_volatility_sigma_real <= 0.0
        || spec.rehedging_interval_years_dt <= 0.0
        || spec.rehedging_interval_years_dt > spec.maturity_years_t
        || !(0.0..0.25).contains(&spec.proportional_stock_tc_rate_k)
        || spec.absolute_risk_aversion_gamma <= 0.0
        || spec.default_hazard_rate_lambda < 0.0
        || !(0.0..=1.0).contains(&spec.default_equity_jump_loss_fraction)
        || !(0.0..=1.0).contains(&spec.recovery_rate_on_par)
        || spec.risk_free_rate_r + spec.credit_spread_s <= -1.0
    {
        return Err(invalid());
    }
    let t = spec.maturity_years_t;
    let conversion_price_k = spec.par_notional / spec.conversion_ratio_shares;
    let conversion_parity = spec.conversion_ratio_shares * spec.spot_price_s0;
    let risky_rate = spec.risk_free_rate_r + spec.credit_spread_s;
    let m = spec.coupon_frequency_per_year as f64;
    let dt = 1.0 / m;
    let coupon_per_period = spec.par_notional * spec.coupon_rate_annual / m;
    let coupon_steps = (t / dt).ceil();
    let leland_transaction_cost_number = (2.0 / std::f64::consts::PI).sqrt()
        * spec.proportional_stock_tc_rate_k
        / (spec.implied_volatility_sigma_imp * spec.rehedging_interval_years_dt.sqrt());
    let leland_long_gamma_effective_volatility =
        spec.implied_volatility_sigma_imp * (1.0 - leland_transaction_cost_number).sqrt();
    let breakeven_realized_volatility =
        spec.implied_volatility_sigma_imp * (1.0 + leland_transaction_cost_number).sqrt();
    if [
        conversion_price_k,
        conversion_parity,
        risky_rate,
        coupon_per_period,
        leland_transaction_cost_number,
        leland_long_gamma_effective_volatility,
        breakeven_realized_volatility,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || conversion_price_k <= 0.0
        || conversion_parity <= 0.0
        || leland_transaction_cost_number >= 1.0
        || leland_long_gamma_effective_volatility <= 0.0
        || !coupon_steps.is_finite()
        || coupon_steps >= usize::MAX as f64
        || t - dt == t
    {
        return Err(invalid());
    }
    let log_s_over_k = brc_log_price_ratio(spec.spot_price_s0, conversion_price_k);
    let df_r = (-spec.risk_free_rate_r * t).exp();
    let df_q = (-spec.dividend_yield_q * t).exp();
    let bsm_call_at_vol = |vol: f64| -> Result<(f64, f64, f64), InstrumentError> {
        let vol_sqrt_t = vol * t.sqrt();
        if !vol_sqrt_t.is_finite() || vol_sqrt_t <= 0.0 {
            return Err(invalid());
        }
        let d1 = (log_s_over_k
            + (spec.risk_free_rate_r - spec.dividend_yield_q + 0.5 * vol * vol) * t)
            / vol_sqrt_t;
        let d2 = d1 - vol_sqrt_t;
        let raw_call =
            spec.spot_price_s0 * df_q * norm_cdf(d1) - conversion_price_k * df_r * norm_cdf(d2);
        let raw_delta = df_q * norm_cdf(d1);
        let gamma = df_q * norm_pdf(d1) / (spec.spot_price_s0 * vol_sqrt_t);
        // Validate before max/clamp so NaN cannot become a zero-valued option.
        if [raw_call, raw_delta, gamma]
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(invalid());
        }
        Ok((raw_call.max(0.0), raw_delta.clamp(0.0, 1.0), gamma))
    };
    let (call_imp, delta_imp, gamma_imp) = bsm_call_at_vol(spec.implied_volatility_sigma_imp)?;
    let (call_leland, _, _) = bsm_call_at_vol(leland_long_gamma_effective_volatility)?;
    let (call_real, _, _) = bsm_call_at_vol(spec.realized_volatility_sigma_real)?;
    let c_imp = spec.conversion_ratio_shares * call_imp;
    let raw_c_leland = spec.conversion_ratio_shares * call_leland;
    let c_real = spec.conversion_ratio_shares * call_real;
    if [c_imp, raw_c_leland, c_real]
        .iter()
        .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    let c_leland = raw_c_leland.min(c_imp);
    // Reversed backward-grid indices give ascending coupon times and preserve
    // chronological summation, including a front stub, without an allocation.
    let mut risky_straight_bond_floor = 0.0;
    for k in (0..=coupon_steps as usize).rev() {
        let time = t - k as f64 * dt;
        if time > 1e-12 {
            risky_straight_bond_floor += coupon_per_period * (-risky_rate * time).exp();
        }
    }
    risky_straight_bond_floor += spec.par_notional * (-risky_rate * t).exp();
    let frictionless_cb_fair_value = risky_straight_bond_floor + c_imp;
    let leland_friction_adjusted_cb_value = risky_straight_bond_floor + c_leland;
    let rehedging_transaction_cost_drag =
        (frictionless_cb_fair_value - leland_friction_adjusted_cb_value).max(0.0);
    let cb_equity_share_delta = spec.conversion_ratio_shares * delta_imp;
    let gamma_cb = spec.conversion_ratio_shares * gamma_imp;
    let spot_times_gamma_cb = if spec.spot_price_s0 <= 1e150 {
        spec.spot_price_s0 * gamma_cb
    } else {
        let d1_imp = (log_s_over_k
            + (spec.risk_free_rate_r - spec.dividend_yield_q
                + 0.5 * spec.implied_volatility_sigma_imp * spec.implied_volatility_sigma_imp)
                * t)
            / (spec.implied_volatility_sigma_imp * t.sqrt());
        spec.conversion_ratio_shares * df_q * norm_pdf(d1_imp)
            / (spec.implied_volatility_sigma_imp * t.sqrt())
    };
    // Retain the original evaluation order at ordinary scales. At extreme
    // scales avoid squaring spot or gamma before their reciprocal scaling cancels.
    let (cb_dollar_gamma_1pct, expected_annual_gamma_theta_pnl) =
        if (1e-150..=1e150).contains(&spec.spot_price_s0) {
            (
                0.0001 * 0.5 * spec.spot_price_s0.powi(2) * gamma_cb,
                0.5 * spec.spot_price_s0.powi(2)
                    * gamma_cb
                    * (spec.realized_volatility_sigma_real.powi(2)
                        - breakeven_realized_volatility.powi(2)),
            )
        } else {
            (
                0.0001 * 0.5 * spec.spot_price_s0 * spot_times_gamma_cb,
                0.5 * spec.spot_price_s0
                    * spot_times_gamma_cb
                    * (spec.realized_volatility_sigma_real.powi(2)
                        - breakeven_realized_volatility.powi(2)),
            )
        };
    let whalley_wilmott_delta_half_bandwidth_shares = if (1e-150..=1e150)
        .contains(&spec.spot_price_s0)
        && (gamma_cb == 0.0 || (1e-150..=1e150).contains(&gamma_cb))
    {
        (1.5 * df_r * spec.proportional_stock_tc_rate_k * spec.spot_price_s0 * gamma_cb.powi(2)
            / spec.absolute_risk_aversion_gamma)
            .powf(1.0 / 3.0)
    } else {
        (1.5 * df_r * spec.proportional_stock_tc_rate_k * spot_times_gamma_cb
            / spec.absolute_risk_aversion_gamma)
            .cbrt()
            * gamma_cb.cbrt()
    };
    let default_probability = (-(-spec.default_hazard_rate_lambda * t).exp_m1()).clamp(0.0, 1.0);
    let unhedged_cb_default_loss =
        (frictionless_cb_fair_value - spec.recovery_rate_on_par * spec.par_notional).max(0.0);
    let short_stock_jump_gain =
        cb_equity_share_delta * spec.spot_price_s0 * spec.default_equity_jump_loss_fraction;
    let jump_to_default_hedged_loss_pv = default_probability
        * (-0.5 * spec.risk_free_rate_r * t).exp()
        * (unhedged_cb_default_loss - short_stock_jump_gain).max(0.0);
    let net_arbitrage_edge_over_frictionless = (risky_straight_bond_floor + c_real)
        - frictionless_cb_fair_value
        - rehedging_transaction_cost_drag
        - jump_to_default_hedged_loss_pv;
    let report = DeSpiegeleerGammaScalpingBandwidthConvertibleReport {
        conversion_price_k,
        conversion_parity,
        risky_straight_bond_floor,
        frictionless_cb_fair_value,
        cb_equity_share_delta,
        cb_dollar_gamma_1pct,
        leland_transaction_cost_number,
        leland_long_gamma_effective_volatility,
        leland_friction_adjusted_cb_value,
        rehedging_transaction_cost_drag,
        breakeven_realized_volatility,
        expected_annual_gamma_theta_pnl,
        whalley_wilmott_delta_half_bandwidth_shares,
        jump_to_default_hedged_loss_pv,
        net_arbitrage_edge_over_frictionless,
    };
    if [
        report.conversion_price_k,
        report.conversion_parity,
        report.risky_straight_bond_floor,
        report.frictionless_cb_fair_value,
        report.cb_equity_share_delta,
        report.cb_dollar_gamma_1pct,
        report.leland_transaction_cost_number,
        report.leland_long_gamma_effective_volatility,
        report.leland_friction_adjusted_cb_value,
        report.rehedging_transaction_cost_drag,
        report.breakeven_realized_volatility,
        report.expected_annual_gamma_theta_pnl,
        report.whalley_wilmott_delta_half_bandwidth_shares,
        report.jump_to_default_hedged_loss_pv,
        report.net_arbitrage_edge_over_frictionless,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.conversion_price_k < f64::MIN_POSITIVE
        || report.conversion_parity < f64::MIN_POSITIVE
        || report.risky_straight_bond_floor < f64::MIN_POSITIVE
        || report.frictionless_cb_fair_value < f64::MIN_POSITIVE
        || report.leland_friction_adjusted_cb_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Exponential credit-curve scenario with a risky bond floor and a vanilla
/// equity-option proxy; spread and jump-to-default hedges need not coincide.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalamosConvertibleCreditBasisTermStructureSpec {
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub maturity_years: f64,
    pub coupon_rate: f64,
    pub risk_free_rate: f64,
    pub short_end_credit_spread: f64,
    pub long_end_credit_spread: f64,
    pub term_structure_decay_speed: f64,
    pub recovery_rate: f64,
    pub equity_drop_fraction_on_default: f64,
    pub market_cds_par_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CalamosConvertibleCreditBasisTermStructureReport {
    pub maturity_average_credit_spread: f64,
    pub survival_probability_to_maturity: f64,
    pub flat_short_spread_bond_floor: f64,
    pub term_structure_bond_floor: f64,
    pub flat_short_spread_convertible_value: f64,
    pub term_structure_convertible_value: f64,
    pub credit_curve_slope_valuation_adjustment: f64,
    pub convertible_parallel_omicron_per_1bp: f64,
    pub cds_risky_pv01: f64,
    pub convertible_cds_spread_basis_bps: f64,
    pub omicron_neutral_cds_notional: f64,
    pub equity_delta_hedge_shares: f64,
    pub delta_hedged_jump_to_default_loss: f64,
    pub jtd_neutral_cds_notional: f64,
    pub jtd_vs_omicron_cds_notional_gap: f64,
}

pub fn evaluate_calamos_convertible_credit_basis_term_structure(
    spec: &CalamosConvertibleCreditBasisTermStructureSpec,
) -> Result<CalamosConvertibleCreditBasisTermStructureReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidParameter(
            "invalid Calamos convertible credit basis term structure specification".into(),
        )
    };
    let valid = [
        spec.par_value,
        spec.conversion_ratio,
        spec.spot_price,
        spec.maturity_years,
        spec.coupon_rate,
        spec.risk_free_rate,
        spec.short_end_credit_spread,
        spec.long_end_credit_spread,
        spec.term_structure_decay_speed,
        spec.recovery_rate,
        spec.equity_drop_fraction_on_default,
        spec.market_cds_par_spread,
        spec.dividend_yield,
        spec.equity_volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.par_value > 0.0
        && spec.conversion_ratio > 0.0
        && spec.spot_price > 0.0
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 50.0
        && (0.0..=0.50).contains(&spec.coupon_rate)
        && spec.risk_free_rate > -0.10
        && spec.risk_free_rate <= 0.50
        && spec.short_end_credit_spread > 0.0
        && spec.short_end_credit_spread <= 1.0
        && spec.long_end_credit_spread > 0.0
        && spec.long_end_credit_spread <= 1.0
        && spec.term_structure_decay_speed > 0.0
        && spec.term_structure_decay_speed <= 10.0
        && spec.recovery_rate >= 0.0
        && spec.recovery_rate < 0.95
        && spec.equity_drop_fraction_on_default > 0.0
        && spec.equity_drop_fraction_on_default <= 1.0
        && spec.market_cds_par_spread > 0.0
        && spec.market_cds_par_spread <= 1.0
        && (0.0..=0.50).contains(&spec.dividend_yield)
        && spec.equity_volatility > 0.0
        && spec.equity_volatility <= 5.0;
    if !valid {
        return Err(invalid());
    }
    let avg_spread = |tau: f64| {
        let x = spec.term_structure_decay_speed * tau;
        let phi = if x.abs() < 1e-3 {
            1.0 - 0.5 * x + x.powi(2) / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0
        } else {
            -(-x).exp_m1() / x
        };
        spec.long_end_credit_spread
            + (spec.short_end_credit_spread - spec.long_end_credit_spread) * phi
    };
    let t = spec.maturity_years;
    let maturity_average_credit_spread = avg_spread(t);
    let lgd = 1.0 - spec.recovery_rate;
    let survival_probability_to_maturity = (-(maturity_average_credit_spread * t) / lgd).exp();
    // Positive half of the standard sixteen-node Gauss-Legendre rule.
    const NODES_AND_WEIGHTS: [(f64, f64); 8] = [
        (0.095_012_509_837_637_44, 0.189_450_610_455_068_5),
        (0.281_603_550_779_258_9, 0.182_603_415_044_923_6),
        (0.458_016_777_657_227_37, 0.169_156_519_395_002_54),
        (0.617_876_244_402_643_8, 0.149_595_988_816_576_73),
        (0.755_404_408_355_003, 0.124_628_971_255_533_88),
        (0.865_631_202_387_831_8, 0.095_158_511_682_492_79),
        (0.944_575_023_073_232_6, 0.062_253_523_938_647_89),
        (0.989_400_934_991_649_9, 0.027_152_459_411_754_096),
    ];
    let mut a_curve = 0.0;
    let mut d1_curve = 0.0;
    let mut cds_risky_pv01 = 0.0;
    for (node, weight) in NODES_AND_WEIGHTS {
        for xi in [-node, node] {
            let tau = 0.5 * t * (1.0 + xi);
            let w = 0.5 * t * weight;
            let spread = avg_spread(tau);
            let discount = (-(spec.risk_free_rate + spread) * tau).exp();
            a_curve += w * discount;
            d1_curve += w * tau * discount;
            cds_risky_pv01 += w * (-spec.risk_free_rate * tau - spread * tau / lgd).exp();
        }
    }
    let y_flat = spec.risk_free_rate + spec.short_end_credit_spread;
    let x_f = y_flat * t;
    let a_flat = if x_f.abs() < 1e-3 {
        t * (1.0 - 0.5 * x_f + x_f.powi(2) / 6.0 - x_f.powi(3) / 24.0 + x_f.powi(4) / 120.0)
    } else {
        -(-x_f).exp_m1() / y_flat
    };
    let flat_short_spread_bond_floor =
        spec.coupon_rate * spec.par_value * a_flat + spec.par_value * (-x_f).exp();
    // The analytic flat-curve specialization guarantees identical prices, not
    // a spurious slope adjustment from quadrature rounding.
    let term_structure_bond_floor = if spec.short_end_credit_spread == spec.long_end_credit_spread {
        flat_short_spread_bond_floor
    } else {
        spec.coupon_rate * spec.par_value * a_curve
            + spec.par_value * (-(spec.risk_free_rate + maturity_average_credit_spread) * t).exp()
    };
    let d_b_curve_ds = -(spec.coupon_rate * spec.par_value * d1_curve
        + t * spec.par_value * (-(spec.risk_free_rate + maturity_average_credit_spread) * t).exp());
    let k_curve = term_structure_bond_floor / spec.conversion_ratio;
    let k_flat = flat_short_spread_bond_floor / spec.conversion_ratio;
    if ![
        term_structure_bond_floor,
        flat_short_spread_bond_floor,
        k_curve,
        k_flat,
        cds_risky_pv01,
    ]
    .iter()
    .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let v = spec.equity_volatility * t.sqrt();
    let df_r = (-spec.risk_free_rate * t).exp();
    let df_q = (-spec.dividend_yield * t).exp();
    let d1_c = (brc_log_price_ratio(spec.spot_price, k_curve)
        + (spec.risk_free_rate - spec.dividend_yield
            + 0.5 * spec.equity_volatility * spec.equity_volatility)
            * t)
        / v;
    let d2_c = d1_c - v;
    let d1_f = (brc_log_price_ratio(spec.spot_price, k_flat)
        + (spec.risk_free_rate - spec.dividend_yield
            + 0.5 * spec.equity_volatility * spec.equity_volatility)
            * t)
        / v;
    let d2_f = d1_f - v;
    let call_c =
        (spec.spot_price * df_q * norm_cdf(d1_c) - k_curve * df_r * norm_cdf(d2_c)).max(0.0);
    let call_f =
        (spec.spot_price * df_q * norm_cdf(d1_f) - k_flat * df_r * norm_cdf(d2_f)).max(0.0);
    let term_structure_convertible_value =
        term_structure_bond_floor + spec.conversion_ratio * call_c;
    let flat_short_spread_convertible_value =
        flat_short_spread_bond_floor + spec.conversion_ratio * call_f;
    let credit_curve_slope_valuation_adjustment =
        term_structure_convertible_value - flat_short_spread_convertible_value;
    let dv_ds_parallel = (1.0 - df_r * norm_cdf(d2_c)).max(0.0) * d_b_curve_ds;
    let convertible_parallel_omicron_per_1bp = 1e-4 * dv_ds_parallel;
    let convertible_cds_spread_basis_bps =
        1e4 * (maturity_average_credit_spread - spec.market_cds_par_spread);
    let omicron_neutral_cds_notional = (-dv_ds_parallel) / cds_risky_pv01;
    let equity_delta_hedge_shares = spec.conversion_ratio * df_q * norm_cdf(d1_c);
    let delta_hedged_jump_to_default_loss = (term_structure_convertible_value
        - spec.recovery_rate * spec.par_value)
        - spec.equity_drop_fraction_on_default * equity_delta_hedge_shares * spec.spot_price;
    let jtd_neutral_cds_notional = delta_hedged_jump_to_default_loss / lgd;
    let jtd_vs_omicron_cds_notional_gap = jtd_neutral_cds_notional - omicron_neutral_cds_notional;
    let report = CalamosConvertibleCreditBasisTermStructureReport {
        maturity_average_credit_spread,
        survival_probability_to_maturity,
        flat_short_spread_bond_floor,
        term_structure_bond_floor,
        flat_short_spread_convertible_value,
        term_structure_convertible_value,
        credit_curve_slope_valuation_adjustment,
        convertible_parallel_omicron_per_1bp,
        cds_risky_pv01,
        convertible_cds_spread_basis_bps,
        omicron_neutral_cds_notional,
        equity_delta_hedge_shares,
        delta_hedged_jump_to_default_loss,
        jtd_neutral_cds_notional,
        jtd_vs_omicron_cds_notional_gap,
    };
    if ![
        report.maturity_average_credit_spread,
        report.survival_probability_to_maturity,
        report.flat_short_spread_bond_floor,
        report.term_structure_bond_floor,
        report.flat_short_spread_convertible_value,
        report.term_structure_convertible_value,
        report.credit_curve_slope_valuation_adjustment,
        report.convertible_parallel_omicron_per_1bp,
        report.cds_risky_pv01,
        report.convertible_cds_spread_basis_bps,
        report.omicron_neutral_cds_notional,
        report.equity_delta_hedge_shares,
        report.delta_hedged_jump_to_default_loss,
        report.jtd_neutral_cds_notional,
        report.jtd_vs_omicron_cds_notional_gap,
    ]
    .iter()
    .all(|value| value.is_finite())
        || report.maturity_average_credit_spread < f64::MIN_POSITIVE
        || report.survival_probability_to_maturity < f64::MIN_POSITIVE
        || report.flat_short_spread_convertible_value < f64::MIN_POSITIVE
        || report.term_structure_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Continuous-coupon callable asset-swap, ASCOT and repo-carry scenario.
/// Recall intensity and strike penalties are supplied approximations, not
/// contractual exercise rules or an endogenous issuer call policy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerCallableAssetSwapAscotRepoSpec {
    pub face_value: f64,
    pub coupon_rate: f64,
    pub maturity_years: f64,
    pub spot_price: f64,
    pub conversion_ratio: f64,
    pub convertible_dirty_price: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
    pub dividend_yield: f64,
    pub issuer_call_recall_hazard_rate: f64,
    pub ascot_strike_penalty_bps: f64,
    pub repo_financing_rate: f64,
    pub repo_haircut_fraction: f64,
    pub holding_horizon_years: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerCallableAssetSwapAscotRepoReport {
    pub conversion_parity: f64,
    pub risky_straight_bond_floor: f64,
    pub risk_free_swap_bond_pv: f64,
    pub irs_mark_to_market_exposure: f64,
    pub risk_free_annuity_pv01: f64,
    pub recall_adjusted_annuity_pv01: f64,
    pub unadjusted_par_asset_swap_spread: f64,
    pub callable_recall_spread_penalty: f64,
    pub callable_adjusted_asset_swap_spread: f64,
    pub ascot_effective_recall_strike: f64,
    pub ascot_intrinsic_value: f64,
    pub ascot_theoretical_option_value: f64,
    pub ascot_leverage_multiple: f64,
    pub ascot_equity_delta: f64,
    pub ascot_levered_delta_per_dollar: f64,
    pub repo_equity_capital_required: f64,
    pub holding_period_net_repo_carry: f64,
    pub holding_period_annualized_roe_carry: f64,
}

/// Evaluate the prescribed recall penalty, effective-life BSM proxy and
/// financing carry. Annuities are continuous time integrals, without a bp factor.
pub fn evaluate_callable_asset_swap_ascot_repo_carry(
    spec: &DeSpiegeleerCallableAssetSwapAscotRepoSpec,
) -> Result<DeSpiegeleerCallableAssetSwapAscotRepoReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidParameter(
            "invalid De Spiegeleer callable asset-swap ASCOT repo specification".into(),
        )
    };
    let valid = [
        spec.face_value,
        spec.coupon_rate,
        spec.maturity_years,
        spec.spot_price,
        spec.conversion_ratio,
        spec.convertible_dirty_price,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.equity_volatility,
        spec.dividend_yield,
        spec.issuer_call_recall_hazard_rate,
        spec.ascot_strike_penalty_bps,
        spec.repo_financing_rate,
        spec.repo_haircut_fraction,
        spec.holding_horizon_years,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.face_value > 0.0
        && (0.0..=0.50).contains(&spec.coupon_rate)
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 50.0
        && spec.spot_price > 0.0
        && spec.conversion_ratio > 0.0
        && spec.convertible_dirty_price > 0.0
        && spec.risk_free_rate > -0.10
        && spec.risk_free_rate <= 0.50
        && (0.0..=1.0).contains(&spec.credit_spread)
        && spec.risk_free_rate + spec.credit_spread > -0.05
        && spec.equity_volatility > 0.0
        && spec.equity_volatility <= 5.0
        && (0.0..=0.50).contains(&spec.dividend_yield)
        && (0.0..=5.0).contains(&spec.issuer_call_recall_hazard_rate)
        && (0.0..=2_000.0).contains(&spec.ascot_strike_penalty_bps)
        && spec.repo_financing_rate > -0.10
        && spec.repo_financing_rate <= 0.50
        && (0.0..1.0).contains(&spec.repo_haircut_fraction)
        && spec.holding_horizon_years > 0.0
        && spec.holding_horizon_years <= spec.maturity_years;
    if !valid {
        return Err(invalid());
    }
    let conversion_parity = spec.conversion_ratio * spec.spot_price;
    let risk_free_annuity_pv01 = cont_annuity(spec.risk_free_rate, spec.maturity_years);
    let risk_free_swap_bond_pv = spec.coupon_rate * spec.face_value * risk_free_annuity_pv01
        + spec.face_value * (-spec.risk_free_rate * spec.maturity_years).exp();
    let y_risky = spec.risk_free_rate + spec.credit_spread;
    let risky_annuity = cont_annuity(y_risky, spec.maturity_years);
    let risky_straight_bond_floor = spec.coupon_rate * spec.face_value * risky_annuity
        + spec.face_value * (-y_risky * spec.maturity_years).exp();
    let irs_mark_to_market_exposure = (risk_free_swap_bond_pv - spec.face_value).max(0.0);
    let recall_adjusted_annuity_pv01 = cont_annuity(
        spec.risk_free_rate + spec.issuer_call_recall_hazard_rate,
        spec.maturity_years,
    );
    let unadjusted_par_asset_swap_spread = (risk_free_swap_bond_pv - risky_straight_bond_floor)
        / (risk_free_annuity_pv01 * spec.face_value);
    let p_recall = -(-spec.issuer_call_recall_hazard_rate * spec.maturity_years).exp_m1();
    let callable_recall_spread_penalty =
        (p_recall * irs_mark_to_market_exposure) / (recall_adjusted_annuity_pv01 * spec.face_value);
    let callable_adjusted_asset_swap_spread =
        (unadjusted_par_asset_swap_spread - callable_recall_spread_penalty).max(0.0);
    let ascot_effective_recall_strike = spec.face_value
        * (1.0 + 1e-4 * spec.ascot_strike_penalty_bps)
        + irs_mark_to_market_exposure;
    let k_share = ascot_effective_recall_strike / spec.conversion_ratio;
    let ascot_intrinsic_value = (spec.convertible_dirty_price - ascot_effective_recall_strike)
        .max((conversion_parity - ascot_effective_recall_strike).max(0.0));
    let t_eff = cont_annuity(spec.issuer_call_recall_hazard_rate, spec.maturity_years);
    if ![
        conversion_parity,
        risky_straight_bond_floor,
        risk_free_swap_bond_pv,
        risk_free_annuity_pv01,
        recall_adjusted_annuity_pv01,
        ascot_effective_recall_strike,
        k_share,
        t_eff,
    ]
    .iter()
    .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let sigma_sqrt_t = spec.equity_volatility * t_eff.sqrt();
    let d1 = (brc_log_price_ratio(spec.spot_price, k_share)
        + (spec.risk_free_rate - spec.dividend_yield
            + 0.5 * spec.equity_volatility * spec.equity_volatility)
            * t_eff)
        / sigma_sqrt_t;
    let d2 = d1 - sigma_sqrt_t;
    let df_q = (-spec.dividend_yield * t_eff).exp();
    let df_r = (-spec.risk_free_rate * t_eff).exp();
    let v_bs_ascot = (spec.conversion_ratio
        * (spec.spot_price * df_q * norm_cdf(d1) - k_share * df_r * norm_cdf(d2)))
    .max(0.0);
    let ascot_theoretical_option_value = v_bs_ascot.max(ascot_intrinsic_value);
    if ascot_theoretical_option_value < f64::MIN_POSITIVE {
        return Err(invalid());
    }
    let ascot_leverage_multiple = spec.convertible_dirty_price / ascot_theoretical_option_value;
    let ascot_equity_delta = spec.conversion_ratio * df_q * norm_cdf(d1);
    let ascot_levered_delta_per_dollar =
        (ascot_equity_delta * spec.spot_price) / ascot_theoretical_option_value;
    let repo_equity_capital_required = (spec.repo_haircut_fraction * spec.convertible_dirty_price)
        .max(ascot_theoretical_option_value);
    let loan_repo = spec.convertible_dirty_price - repo_equity_capital_required;
    let holding_period_net_repo_carry = spec.holding_horizon_years
        * (spec.coupon_rate * spec.face_value - spec.repo_financing_rate * loan_repo
            + (spec.risk_free_rate - spec.dividend_yield) * ascot_equity_delta * spec.spot_price);
    let holding_period_annualized_roe_carry =
        holding_period_net_repo_carry / (spec.holding_horizon_years * repo_equity_capital_required);
    let report = DeSpiegeleerCallableAssetSwapAscotRepoReport {
        conversion_parity,
        risky_straight_bond_floor,
        risk_free_swap_bond_pv,
        irs_mark_to_market_exposure,
        risk_free_annuity_pv01,
        recall_adjusted_annuity_pv01,
        unadjusted_par_asset_swap_spread,
        callable_recall_spread_penalty,
        callable_adjusted_asset_swap_spread,
        ascot_effective_recall_strike,
        ascot_intrinsic_value,
        ascot_theoretical_option_value,
        ascot_leverage_multiple,
        ascot_equity_delta,
        ascot_levered_delta_per_dollar,
        repo_equity_capital_required,
        holding_period_net_repo_carry,
        holding_period_annualized_roe_carry,
    };
    if ![
        report.conversion_parity,
        report.risky_straight_bond_floor,
        report.risk_free_swap_bond_pv,
        report.irs_mark_to_market_exposure,
        report.risk_free_annuity_pv01,
        report.recall_adjusted_annuity_pv01,
        report.unadjusted_par_asset_swap_spread,
        report.callable_recall_spread_penalty,
        report.callable_adjusted_asset_swap_spread,
        report.ascot_effective_recall_strike,
        report.ascot_intrinsic_value,
        report.ascot_theoretical_option_value,
        report.ascot_leverage_multiple,
        report.ascot_equity_delta,
        report.ascot_levered_delta_per_dollar,
        report.repo_equity_capital_required,
        report.holding_period_net_repo_carry,
        report.holding_period_annualized_roe_carry,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied cross-currency ASCOT decomposition with continuous coupon legs.
/// The floating-FX composite and fixed-FX quanto options are distinct proxies;
/// neither models an executable swap schedule or path-dependent recall policy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerCrossCurrencyAscotSpec {
    pub bond_par_bond_ccy: f64,
    pub bond_annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub conversion_ratio_shares: f64,
    pub equity_spot_eq_ccy: f64,
    pub fx_spot_bond_per_eq_ccy: f64,
    pub bond_ccy_risk_free_rate: f64,
    pub eq_ccy_risk_free_rate: f64,
    pub equity_dividend_yield: f64,
    pub credit_spread_bond_ccy: f64,
    pub cross_currency_basis_spread: f64,
    pub equity_volatility: f64,
    pub fx_volatility: f64,
    pub equity_fx_correlation: f64,
    pub ascot_recall_spread_penalty_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerCrossCurrencyAscotReport {
    pub composite_volatility: f64,
    pub quanto_drift_adjustment: f64,
    pub credit_bond_floor_bond_ccy: f64,
    pub xccy_asset_swap_fixed_leg_pv_bond_ccy: f64,
    pub par_xccy_asset_swap_spread_bps: f64,
    pub recall_strike_bond_ccy: f64,
    pub composite_parity_bond_ccy: f64,
    pub unadjusted_composite_ascot_option_bond_ccy: f64,
    pub quanto_adjusted_ascot_option_bond_ccy: f64,
    pub quanto_covariance_value_wedge_bond_ccy: f64,
    pub full_cross_currency_convertible_value_bond_ccy: f64,
    pub ascot_equity_delta_in_bond_ccy: f64,
}

/// Evaluate the specified composite carry, quanto drift and recall-strike proxy.
/// The full value uses the composite option; the signed wedge compares the two
/// option conventions, including their different carry and volatility inputs.
pub fn evaluate_cross_currency_convertible_asset_swap(
    spec: &DeSpiegeleerCrossCurrencyAscotSpec,
) -> Result<DeSpiegeleerCrossCurrencyAscotReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid De Spiegeleer cross-currency ASCOT specification".to_string(),
        )
    };
    if [
        spec.bond_par_bond_ccy,
        spec.bond_annual_coupon_rate,
        spec.maturity_years,
        spec.conversion_ratio_shares,
        spec.equity_spot_eq_ccy,
        spec.fx_spot_bond_per_eq_ccy,
        spec.bond_ccy_risk_free_rate,
        spec.eq_ccy_risk_free_rate,
        spec.equity_dividend_yield,
        spec.credit_spread_bond_ccy,
        spec.cross_currency_basis_spread,
        spec.equity_volatility,
        spec.fx_volatility,
        spec.equity_fx_correlation,
        spec.ascot_recall_spread_penalty_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.bond_par_bond_ccy <= 0.0
        || !(0.0..=1.0).contains(&spec.bond_annual_coupon_rate)
        || spec.maturity_years <= 0.0
        || spec.maturity_years > 100.0
        || spec.conversion_ratio_shares <= 0.0
        || spec.equity_spot_eq_ccy <= 0.0
        || spec.fx_spot_bond_per_eq_ccy <= 0.0
        || spec.bond_ccy_risk_free_rate.abs() > 1.0
        || spec.eq_ccy_risk_free_rate.abs() > 1.0
        || !(0.0..=1.0).contains(&spec.equity_dividend_yield)
        || !(0.0..=1.0).contains(&spec.credit_spread_bond_ccy)
        || spec.cross_currency_basis_spread.abs() > 0.20
        || spec.equity_volatility <= 0.0
        || spec.equity_volatility > 5.0
        || !(0.0..=5.0).contains(&spec.fx_volatility)
        || !(-0.999..=0.999).contains(&spec.equity_fx_correlation)
        || !(0.0..=2_000.0).contains(&spec.ascot_recall_spread_penalty_bps)
    {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let sigma_s = spec.equity_volatility;
    let sigma_x = spec.fx_volatility;
    let rho = spec.equity_fx_correlation;
    let composite_var =
        (sigma_s * sigma_s + 2.0 * rho * sigma_s * sigma_x + sigma_x * sigma_x).max(1e-12);
    let composite_volatility = composite_var.sqrt();
    let quanto_drift_adjustment = -rho * sigma_s * sigma_x;
    let annuity = |y: f64| {
        let x = y * t;
        if x.abs() < 1e-4 {
            t * (1.0 - x / 2.0 + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
        } else {
            -(-x).exp_m1() / y
        }
    };
    let y_credit = spec.bond_ccy_risk_free_rate + spec.credit_spread_bond_ccy;
    let y_swap = spec.bond_ccy_risk_free_rate + spec.cross_currency_basis_spread;
    let credit_bond_floor_bond_ccy = spec.bond_par_bond_ccy * (-y_credit * t).exp()
        + spec.bond_annual_coupon_rate * spec.bond_par_bond_ccy * annuity(y_credit);
    let xccy_asset_swap_fixed_leg_pv_bond_ccy = spec.bond_par_bond_ccy * (-y_swap * t).exp()
        + spec.bond_annual_coupon_rate * spec.bond_par_bond_ccy * annuity(y_swap);
    let swap_annuity = annuity(y_swap);
    let par_xccy_asset_swap_spread_bps = 10_000.0
        * (spec.bond_par_bond_ccy - credit_bond_floor_bond_ccy)
        / (spec.bond_par_bond_ccy * swap_annuity);
    let recall_penalty_pv =
        spec.bond_par_bond_ccy * (spec.ascot_recall_spread_penalty_bps * 1e-4) * swap_annuity;
    let recall_strike_bond_ccy = credit_bond_floor_bond_ccy + recall_penalty_pv;
    let composite_parity_bond_ccy =
        spec.conversion_ratio_shares * spec.equity_spot_eq_ccy * spec.fx_spot_bond_per_eq_ccy;
    if [
        credit_bond_floor_bond_ccy,
        xccy_asset_swap_fixed_leg_pv_bond_ccy,
        recall_strike_bond_ccy,
        composite_parity_bond_ccy,
    ]
    .iter()
    .any(|value| !value.is_finite() || *value < f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let log_parity_strike = brc_log_price_ratio(composite_parity_bond_ccy, recall_strike_bond_ccy);
    let q_comp =
        spec.equity_dividend_yield + spec.eq_ccy_risk_free_rate - spec.bond_ccy_risk_free_rate;
    let q_quanto = spec.bond_ccy_risk_free_rate - spec.eq_ccy_risk_free_rate
        + spec.equity_dividend_yield
        + rho * sigma_s * sigma_x;
    let comp_width = composite_volatility * t.sqrt();
    let quanto_width = sigma_s * t.sqrt();
    if comp_width <= 0.0 || quanto_width <= 0.0 {
        return Err(invalid());
    }
    let d1_comp = (log_parity_strike
        + (spec.bond_ccy_risk_free_rate - q_comp + 0.5 * composite_var) * t)
        / comp_width;
    let d2_comp = d1_comp - comp_width;
    let d1_quanto = (log_parity_strike
        + (spec.bond_ccy_risk_free_rate - q_quanto + 0.5 * sigma_s * sigma_s) * t)
        / quanto_width;
    let d2_quanto = d1_quanto - quanto_width;
    let composite_call = composite_parity_bond_ccy * (-q_comp * t).exp() * norm_cdf(d1_comp)
        - recall_strike_bond_ccy * (-spec.bond_ccy_risk_free_rate * t).exp() * norm_cdf(d2_comp);
    let quanto_call = composite_parity_bond_ccy * (-q_quanto * t).exp() * norm_cdf(d1_quanto)
        - recall_strike_bond_ccy * (-spec.bond_ccy_risk_free_rate * t).exp() * norm_cdf(d2_quanto);
    // Do not allow max(0) to conceal a non-finite option leg.
    if !composite_call.is_finite() || !quanto_call.is_finite() {
        return Err(invalid());
    }
    let unadjusted_composite_ascot_option_bond_ccy = composite_call.max(0.0);
    let quanto_adjusted_ascot_option_bond_ccy = quanto_call.max(0.0);
    let quanto_covariance_value_wedge_bond_ccy =
        quanto_adjusted_ascot_option_bond_ccy - unadjusted_composite_ascot_option_bond_ccy;
    let full_cross_currency_convertible_value_bond_ccy =
        credit_bond_floor_bond_ccy + unadjusted_composite_ascot_option_bond_ccy;
    let ascot_equity_delta_in_bond_ccy = spec.conversion_ratio_shares
        * spec.fx_spot_bond_per_eq_ccy
        * (-q_comp * t).exp()
        * norm_cdf(d1_comp);
    let report = DeSpiegeleerCrossCurrencyAscotReport {
        composite_volatility,
        quanto_drift_adjustment,
        credit_bond_floor_bond_ccy,
        xccy_asset_swap_fixed_leg_pv_bond_ccy,
        par_xccy_asset_swap_spread_bps,
        recall_strike_bond_ccy,
        composite_parity_bond_ccy,
        unadjusted_composite_ascot_option_bond_ccy,
        quanto_adjusted_ascot_option_bond_ccy,
        quanto_covariance_value_wedge_bond_ccy,
        full_cross_currency_convertible_value_bond_ccy,
        ascot_equity_delta_in_bond_ccy,
    };
    if [
        report.composite_volatility,
        report.quanto_drift_adjustment,
        report.credit_bond_floor_bond_ccy,
        report.xccy_asset_swap_fixed_leg_pv_bond_ccy,
        report.par_xccy_asset_swap_spread_bps,
        report.recall_strike_bond_ccy,
        report.composite_parity_bond_ccy,
        report.unadjusted_composite_ascot_option_bond_ccy,
        report.quanto_adjusted_ascot_option_bond_ccy,
        report.quanto_covariance_value_wedge_bond_ccy,
        report.full_cross_currency_convertible_value_bond_ccy,
        report.ascot_equity_delta_in_bond_ccy,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.credit_bond_floor_bond_ccy < f64::MIN_POSITIVE
        || report.xccy_asset_swap_fixed_leg_pv_bond_ccy < f64::MIN_POSITIVE
        || report.recall_strike_bond_ccy < f64::MIN_POSITIVE
        || report.composite_parity_bond_ccy < f64::MIN_POSITIVE
        || report.full_cross_currency_convertible_value_bond_ccy < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// CDS, ASCOT, funding and equity inputs for a convertible credit-basis scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BhattacharyaConvertibleCdsAssetSwapBasisSpec {
    pub nominal_par: f64,
    pub convertible_market_dirty_price: f64,
    pub spot_price: f64,
    pub conversion_ratio: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub par_cds_spread_bps: f64,
    pub cds_recovery_rate: f64,
    pub ascot_credit_buyer_spread_bps: f64,
    pub repo_funding_spread_bps: f64,
    pub dividend_yield: f64,
    pub stock_borrow_fee_bps: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BhattacharyaConvertibleCdsAssetSwapBasisReport {
    pub cds_implied_hazard_rate: f64,
    pub cds_risky_pv01_annuity: f64,
    pub cds_implied_straight_bond_floor: f64,
    pub ascot_spread_implied_bond_floor: f64,
    pub raw_cds_minus_ascot_basis_bps: f64,
    pub funding_adjusted_net_credit_basis_bps: f64,
    pub credit_basis_present_value_wedge: f64,
    pub theoretical_cds_calibrated_convertible_value: f64,
    pub implied_ascot_equity_option_price: f64,
    pub theoretical_black_scholes_equity_option_value: f64,
    pub stripped_option_cheapness_value: f64,
    pub capital_structure_arb_net_annual_carry_bps: f64,
    pub credit_hedged_equity_share_delta: f64,
}

/// Continuous-spread bond floors and a Black--Scholes stripped-option proxy.
/// Recovery calibrates hazard and risky PV01; the floors use quoted spreads.
/// The raw CDS-minus-ASCOT sign is opposite to the unfunded long-credit carry.
pub fn evaluate_convertible_cds_ascot_credit_arbitrage_basis(
    spec: &BhattacharyaConvertibleCdsAssetSwapBasisSpec,
) -> Result<BhattacharyaConvertibleCdsAssetSwapBasisReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "convertible CDS-ASCOT credit basis inputs or outputs are outside the finite domain"
                .into(),
        )
    };
    let finite_fields = [
        spec.nominal_par,
        spec.convertible_market_dirty_price,
        spec.spot_price,
        spec.conversion_ratio,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.par_cds_spread_bps,
        spec.cds_recovery_rate,
        spec.ascot_credit_buyer_spread_bps,
        spec.repo_funding_spread_bps,
        spec.dividend_yield,
        spec.stock_borrow_fee_bps,
        spec.equity_volatility,
    ];
    if finite_fields.iter().any(|v| !v.is_finite())
        || spec.nominal_par <= 0.0
        || spec.convertible_market_dirty_price <= 0.0
        || spec.spot_price <= 0.0
        || spec.conversion_ratio <= 0.0
        || !(0.0..=0.50).contains(&spec.annual_coupon_rate)
        || spec.maturity_years <= 0.0
        || spec.maturity_years > 50.0
        || spec.risk_free_rate.abs() > 0.50
        || spec.par_cds_spread_bps <= 0.0
        || spec.par_cds_spread_bps > 10_000.0
        || !(0.0..0.95).contains(&spec.cds_recovery_rate)
        || spec.ascot_credit_buyer_spread_bps <= 0.0
        || spec.ascot_credit_buyer_spread_bps > 10_000.0
        || !(-500.0..=5_000.0).contains(&spec.repo_funding_spread_bps)
        || !(0.0..=0.50).contains(&spec.dividend_yield)
        || !(0.0..=5_000.0).contains(&spec.stock_borrow_fee_bps)
        || spec.equity_volatility <= 0.0
        || spec.equity_volatility > 5.0
    {
        return Err(invalid());
    }

    let s_cds = spec.par_cds_spread_bps * 1e-4;
    let s_ascot = spec.ascot_credit_buyer_spread_bps * 1e-4;
    let b_borrow = spec.stock_borrow_fee_bps * 1e-4;
    let cds_implied_hazard_rate = s_cds / (1.0 - spec.cds_recovery_rate);
    let annuity = |y: f64| {
        let x = y * spec.maturity_years;
        if x.abs() < 1e-4 {
            spec.maturity_years
                * (1.0 - 0.5 * x + x * x / 6.0 - x * x * x / 24.0 + x * x * x * x / 120.0)
        } else {
            -(-x).exp_m1() / y
        }
    };
    let cds_risky_pv01_annuity = annuity(spec.risk_free_rate + cds_implied_hazard_rate);
    let cds_implied_straight_bond_floor = spec.nominal_par
        * (-(spec.risk_free_rate + s_cds) * spec.maturity_years).exp()
        + spec.annual_coupon_rate * spec.nominal_par * annuity(spec.risk_free_rate + s_cds);
    let ascot_spread_implied_bond_floor = spec.nominal_par
        * (-(spec.risk_free_rate + s_ascot) * spec.maturity_years).exp()
        + spec.annual_coupon_rate * spec.nominal_par * annuity(spec.risk_free_rate + s_ascot);
    let raw_cds_minus_ascot_basis_bps =
        spec.par_cds_spread_bps - spec.ascot_credit_buyer_spread_bps;
    let funding_adjusted_net_credit_basis_bps =
        spec.ascot_credit_buyer_spread_bps - spec.par_cds_spread_bps - spec.repo_funding_spread_bps;
    let credit_basis_present_value_wedge =
        cds_implied_straight_bond_floor - ascot_spread_implied_bond_floor;
    let implied_ascot_equity_option_price =
        (spec.convertible_market_dirty_price - ascot_spread_implied_bond_floor).max(0.0);
    let k_eff = cds_implied_straight_bond_floor / spec.conversion_ratio;
    let q_eff = spec.dividend_yield + b_borrow;
    let sigma_t = spec.equity_volatility * spec.maturity_years.sqrt();
    if [k_eff, sigma_t]
        .iter()
        .any(|v| !v.is_finite() || *v < f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let d1 = (brc_log_price_ratio(spec.spot_price, k_eff)
        + (spec.risk_free_rate - q_eff + 0.5 * spec.equity_volatility * spec.equity_volatility)
            * spec.maturity_years)
        / sigma_t;
    let d2 = d1 - sigma_t;
    let raw_option_value = spec.conversion_ratio
        * (spec.spot_price * (-q_eff * spec.maturity_years).exp() * norm_cdf(d1)
            - k_eff * (-spec.risk_free_rate * spec.maturity_years).exp() * norm_cdf(d2));
    if !raw_option_value.is_finite() {
        return Err(invalid());
    }
    let theoretical_black_scholes_equity_option_value = raw_option_value.max(0.0);
    let theoretical_cds_calibrated_convertible_value = (spec.conversion_ratio * spec.spot_price)
        .max(cds_implied_straight_bond_floor + theoretical_black_scholes_equity_option_value);
    let stripped_option_cheapness_value =
        theoretical_black_scholes_equity_option_value - implied_ascot_equity_option_price;
    let credit_hedged_equity_share_delta =
        spec.conversion_ratio * (-q_eff * spec.maturity_years).exp() * norm_cdf(d1);
    let capital_structure_arb_net_annual_carry_bps = funding_adjusted_net_credit_basis_bps
        - (credit_hedged_equity_share_delta * spec.spot_price / spec.nominal_par)
            * spec.stock_borrow_fee_bps;
    let report = BhattacharyaConvertibleCdsAssetSwapBasisReport {
        cds_implied_hazard_rate,
        cds_risky_pv01_annuity,
        cds_implied_straight_bond_floor,
        ascot_spread_implied_bond_floor,
        raw_cds_minus_ascot_basis_bps,
        funding_adjusted_net_credit_basis_bps,
        credit_basis_present_value_wedge,
        theoretical_cds_calibrated_convertible_value,
        implied_ascot_equity_option_price,
        theoretical_black_scholes_equity_option_value,
        stripped_option_cheapness_value,
        capital_structure_arb_net_annual_carry_bps,
        credit_hedged_equity_share_delta,
    };
    let positive_outputs = [
        report.cds_implied_hazard_rate,
        report.cds_risky_pv01_annuity,
        report.cds_implied_straight_bond_floor,
        report.ascot_spread_implied_bond_floor,
        report.theoretical_cds_calibrated_convertible_value,
        report.credit_hedged_equity_share_delta,
    ];
    let other_outputs = [
        report.raw_cds_minus_ascot_basis_bps,
        report.funding_adjusted_net_credit_basis_bps,
        report.credit_basis_present_value_wedge,
        report.implied_ascot_equity_option_price,
        report.theoretical_black_scholes_equity_option_value,
        report.stripped_option_cheapness_value,
        report.capital_structure_arb_net_annual_carry_bps,
    ];
    if positive_outputs
        .iter()
        .any(|v| !v.is_finite() || *v < f64::MIN_POSITIVE)
        || other_outputs.iter().any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Convertible asset-swap credit stripping and frozen-Greeks gamma-carry proxy.
/// Continuous coupons and a European call approximate the callable strip; no
/// recall exercise policy, transaction costs or dynamic rehedging path is priced.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoncarskiConvertibleArbitrageAssetSwapSpec {
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub convertible_market_dirty_price: f64,
    pub coupon_rate: f64,
    pub maturity_years: f64,
    pub holding_horizon_years: f64,
    pub risk_free_rate: f64,
    pub asset_swap_recall_spread: f64,
    pub dividend_yield: f64,
    pub market_implied_volatility: f64,
    pub realized_equity_volatility: f64,
    pub short_stock_rebate_rate: f64,
    pub stock_borrow_fee_rate: f64,
    pub option_strip_funding_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LoncarskiConvertibleArbitrageAssetSwapReport {
    pub cbas_credit_floor_strip_price: f64,
    pub synthetic_callable_option_strip_cost: f64,
    pub theoretical_option_value_at_implied_vol: f64,
    pub theoretical_option_value_at_realized_vol: f64,
    pub option_strip_acquisition_cheapness: f64,
    pub delta_hedge_shares_short: f64,
    pub dollar_gamma_exposure: f64,
    pub horizon_gamma_theta_scalping_pnl: f64,
    pub horizon_net_financing_and_borrow_carry: f64,
    pub horizon_total_arbitrage_expected_pnl: f64,
    pub breakeven_realized_volatility: f64,
}

/// Evaluate the Loncarski/De Spiegeleer--Schoutens-style CBAS scenario. Acquisition
/// cheapness is reported separately, not added to horizon gamma/financing PnL.
pub fn evaluate_convertible_arbitrage_asset_swap_and_gamma_carry(
    spec: &LoncarskiConvertibleArbitrageAssetSwapSpec,
) -> Result<LoncarskiConvertibleArbitrageAssetSwapReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid or nonrepresentable convertible asset-swap gamma-carry inputs".into(),
        )
    };
    if [
        spec.par_value,
        spec.conversion_ratio,
        spec.spot_price,
        spec.convertible_market_dirty_price,
        spec.coupon_rate,
        spec.maturity_years,
        spec.holding_horizon_years,
        spec.risk_free_rate,
        spec.asset_swap_recall_spread,
        spec.dividend_yield,
        spec.market_implied_volatility,
        spec.realized_equity_volatility,
        spec.short_stock_rebate_rate,
        spec.stock_borrow_fee_rate,
        spec.option_strip_funding_rate,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.par_value <= 0.0
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || spec.convertible_market_dirty_price <= 0.0
        || !(0.0..=0.30).contains(&spec.coupon_rate)
        || !(0.25..=30.0).contains(&spec.maturity_years)
        || spec.holding_horizon_years <= 0.0
        || spec.holding_horizon_years > spec.maturity_years
        || !(-0.05..=0.25).contains(&spec.risk_free_rate)
        || !(0.0..=0.35).contains(&spec.asset_swap_recall_spread)
        || !(0.0..=0.25).contains(&spec.dividend_yield)
        || !(0.02..=1.50).contains(&spec.market_implied_volatility)
        || !(0.02..=1.50).contains(&spec.realized_equity_volatility)
        || !(-0.05..=0.25).contains(&spec.short_stock_rebate_rate)
        || !(0.0..=0.30).contains(&spec.stock_borrow_fee_rate)
        || !(-0.05..=0.30).contains(&spec.option_strip_funding_rate)
    {
        return Err(invalid());
    }

    let t = spec.maturity_years;
    let y = spec.risk_free_rate + spec.asset_swap_recall_spread;
    let cbas_credit_floor_strip_price =
        spec.par_value * (-y * t).exp() + spec.coupon_rate * spec.par_value * cont_annuity(y, t);
    if !cbas_credit_floor_strip_price.is_finite()
        || cbas_credit_floor_strip_price < f64::MIN_POSITIVE
        || spec.convertible_market_dirty_price <= cbas_credit_floor_strip_price
    {
        return Err(invalid());
    }
    let synthetic_callable_option_strip_cost =
        spec.convertible_market_dirty_price - cbas_credit_floor_strip_price;
    let k_eff =
        cbas_credit_floor_strip_price * (spec.risk_free_rate * t).exp() / spec.conversion_ratio;
    if !k_eff.is_finite() || k_eff <= 0.0 {
        return Err(invalid());
    }
    let df_q = (-spec.dividend_yield * t).exp();
    let df_r = (-spec.risk_free_rate * t).exp();
    let bs_call = |sigma: f64| {
        let sigma_t = sigma * t.sqrt();
        let d1 = (brc_log_price_ratio(spec.spot_price, k_eff)
            + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma.powi(2)) * t)
            / sigma_t;
        let d2 = d1 - sigma_t;
        let call = spec.spot_price * df_q * norm_cdf(d1) - k_eff * df_r * norm_cdf(d2);
        if [d1, d2, call].iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        Ok((call, d1))
    };
    let (implied_call, d1_imp) = bs_call(spec.market_implied_volatility)?;
    let (realized_call, _) = bs_call(spec.realized_equity_volatility)?;
    let theoretical_option_value_at_implied_vol = spec.conversion_ratio * implied_call;
    let theoretical_option_value_at_realized_vol = spec.conversion_ratio * realized_call;
    let option_strip_acquisition_cheapness =
        theoretical_option_value_at_implied_vol - synthetic_callable_option_strip_cost;
    let delta_hedge_shares_short = spec.conversion_ratio * df_q * norm_cdf(d1_imp);
    let dollar_gamma_exposure =
        0.5 * spec.conversion_ratio * spec.spot_price * df_q * norm_pdf(d1_imp)
            / (spec.market_implied_volatility * t.sqrt());
    let horizon_gamma_theta_scalping_pnl = dollar_gamma_exposure
        * (spec.realized_equity_volatility.powi(2) - spec.market_implied_volatility.powi(2))
        * spec.holding_horizon_years;
    let horizon_net_financing_and_borrow_carry = (delta_hedge_shares_short
        * spec.spot_price
        * (spec.short_stock_rebate_rate - spec.dividend_yield - spec.stock_borrow_fee_rate)
        - synthetic_callable_option_strip_cost * spec.option_strip_funding_rate)
        * spec.holding_horizon_years;
    let horizon_total_arbitrage_expected_pnl =
        horizon_gamma_theta_scalping_pnl + horizon_net_financing_and_borrow_carry;
    let gamma_horizon = dollar_gamma_exposure * spec.holding_horizon_years;
    let breakeven_variance = spec.market_implied_volatility.powi(2)
        - horizon_net_financing_and_borrow_carry / gamma_horizon;
    // Reject overflow/underflow before the zero-volatility floor can mask it.
    if !gamma_horizon.is_finite() || gamma_horizon <= 0.0 || !breakeven_variance.is_finite() {
        return Err(invalid());
    }
    let breakeven_realized_volatility = breakeven_variance.max(0.0).sqrt();
    let report = LoncarskiConvertibleArbitrageAssetSwapReport {
        cbas_credit_floor_strip_price,
        synthetic_callable_option_strip_cost,
        theoretical_option_value_at_implied_vol,
        theoretical_option_value_at_realized_vol,
        option_strip_acquisition_cheapness,
        delta_hedge_shares_short,
        dollar_gamma_exposure,
        horizon_gamma_theta_scalping_pnl,
        horizon_net_financing_and_borrow_carry,
        horizon_total_arbitrage_expected_pnl,
        breakeven_realized_volatility,
    };
    if [
        report.cbas_credit_floor_strip_price,
        report.synthetic_callable_option_strip_cost,
        report.theoretical_option_value_at_implied_vol,
        report.theoretical_option_value_at_realized_vol,
        report.option_strip_acquisition_cheapness,
        report.delta_hedge_shares_short,
        report.dollar_gamma_exposure,
        report.horizon_gamma_theta_scalping_pnl,
        report.horizon_net_financing_and_borrow_carry,
        report.horizon_total_arbitrage_expected_pnl,
        report.breakeven_realized_volatility,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || report.cbas_credit_floor_strip_price < f64::MIN_POSITIVE
        || report.synthetic_callable_option_strip_cost < f64::MIN_POSITIVE
        || report.theoretical_option_value_at_implied_vol < f64::MIN_POSITIVE
        || report.theoretical_option_value_at_realized_vol < f64::MIN_POSITIVE
        || report.delta_hedge_shares_short < f64::MIN_POSITIVE
        || report.dollar_gamma_exposure < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Mitchell–Pedersen–Pulvino / Agarwal–Fung–Loon–Naik inspired liquidity shock
/// scenario with a continuous-coupon floor and European conversion warrant.
/// Leverage, float ownership and price impact are supplied, not calibrated.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MitchellPulvinoConvertibleFireSaleSpec {
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub coupon_rate: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub fundamental_credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub arb_desk_initial_leverage_multiple: f64,
    pub investor_redemption_shock_fraction: f64,
    pub prime_broker_haircut_increase_fraction: f64,
    pub market_illiquidity_lambda_bps_per_pct_float_sold: f64,
    pub arb_desk_share_of_convertible_float: f64,
    pub capital_reentry_half_life_years: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MitchellPulvinoConvertibleFireSaleReport {
    pub fundamental_risky_bond_floor: f64,
    pub fundamental_theoretical_convertible_value: f64,
    pub forced_deleveraging_liquidation_fraction_of_nav: f64,
    pub percentage_of_convertible_float_liquidated: f64,
    pub fire_sale_cheapness_discount_bps: f64,
    pub dislocated_fire_sale_convertible_price: f64,
    pub parity_and_floor_intrinsic_support: f64,
    pub implied_liquidity_adjusted_credit_spread: f64,
    pub one_year_convergence_fraction: f64,
    pub expected_one_year_liquidity_provision_return: f64,
    pub is_broken_convertible_below_fundamental_floor: bool,
}

/// Apply the prescribed balance-sheet contraction and linear float-sale impact,
/// capped at 6000 bp. Half of current parity is the price floor; full parity and
/// the fundamental bond floor are diagnostics, not enforced exercise bounds.
/// Spread widening is an annuity proxy, not a repricing calibration. One-year
/// convergence plus coupon excludes funding, hedge costs and default losses.
pub fn evaluate_convertible_arbitrage_fire_sale_dislocation(
    spec: &MitchellPulvinoConvertibleFireSaleSpec,
) -> Result<MitchellPulvinoConvertibleFireSaleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid or nonrepresentable convertible fire-sale inputs".into(),
        )
    };
    if [
        spec.par_value,
        spec.conversion_ratio,
        spec.spot_price,
        spec.coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.fundamental_credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.arb_desk_initial_leverage_multiple,
        spec.investor_redemption_shock_fraction,
        spec.prime_broker_haircut_increase_fraction,
        spec.market_illiquidity_lambda_bps_per_pct_float_sold,
        spec.arb_desk_share_of_convertible_float,
        spec.capital_reentry_half_life_years,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.par_value <= 0.0
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || !(0.0..=0.30).contains(&spec.coupon_rate)
        || !(0.25..=30.0).contains(&spec.maturity_years)
        || !(-0.05..=0.25).contains(&spec.risk_free_rate)
        || !(0.001..=0.35).contains(&spec.fundamental_credit_spread)
        || !(0.0..=0.25).contains(&spec.dividend_yield)
        || !(0.02..=1.50).contains(&spec.equity_volatility)
        || !(1.0..=10.0).contains(&spec.arb_desk_initial_leverage_multiple)
        || !(0.0..=0.80).contains(&spec.investor_redemption_shock_fraction)
        || !(0.0..=0.50).contains(&spec.prime_broker_haircut_increase_fraction)
        || !(0.5..=200.0).contains(&spec.market_illiquidity_lambda_bps_per_pct_float_sold)
        || !(0.01..=0.95).contains(&spec.arb_desk_share_of_convertible_float)
        || !(0.05..=5.0).contains(&spec.capital_reentry_half_life_years)
    {
        return Err(invalid());
    }

    let t = spec.maturity_years;
    let y_0 = spec.risk_free_rate + spec.fundamental_credit_spread;
    let annuity = cont_annuity(y_0, t);
    let fundamental_risky_bond_floor =
        spec.par_value * (-y_0 * t).exp() + spec.coupon_rate * spec.par_value * annuity;
    let strike =
        fundamental_risky_bond_floor * (spec.risk_free_rate * t).exp() / spec.conversion_ratio;
    let parity = spec.conversion_ratio * spec.spot_price;
    if !fundamental_risky_bond_floor.is_finite()
        || fundamental_risky_bond_floor < f64::MIN_POSITIVE
        || !strike.is_finite()
        || strike <= 0.0
        || !parity.is_finite()
    {
        return Err(invalid());
    }
    let v = spec.equity_volatility * t.sqrt();
    let d1 = (brc_log_price_ratio(spec.spot_price, strike)
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * spec.equity_volatility.powi(2)) * t)
        / v;
    let call = spec.spot_price * (-spec.dividend_yield * t).exp() * norm_cdf(d1)
        - strike * (-spec.risk_free_rate * t).exp() * norm_cdf(d1 - v);
    if !d1.is_finite() || !call.is_finite() {
        return Err(invalid());
    }
    let fundamental_theoretical_convertible_value =
        fundamental_risky_bond_floor + spec.conversion_ratio * call.max(0.0);
    let h_0 = 1.0 / spec.arb_desk_initial_leverage_multiple;
    let h_1 = (h_0 + spec.prime_broker_haircut_increase_fraction).min(1.0);
    let l_1 = 1.0 / h_1;
    let forced_deleveraging_liquidation_fraction_of_nav = (1.0
        - (1.0 - spec.investor_redemption_shock_fraction)
            * (l_1 / spec.arb_desk_initial_leverage_multiple))
        .clamp(0.0, 1.0);
    let percentage_of_convertible_float_liquidated = 100.0
        * forced_deleveraging_liquidation_fraction_of_nav
        * spec.arb_desk_share_of_convertible_float;
    let fire_sale_cheapness_discount_bps = (spec.market_illiquidity_lambda_bps_per_pct_float_sold
        * percentage_of_convertible_float_liquidated)
        .min(6_000.0);
    let dislocated_fire_sale_convertible_price = (fundamental_theoretical_convertible_value
        * (1.0 - 1e-4 * fire_sale_cheapness_discount_bps))
        .max(0.50 * spec.conversion_ratio * spec.spot_price);
    let parity_and_floor_intrinsic_support = fundamental_risky_bond_floor.max(parity);
    let implied_liquidity_adjusted_credit_spread = spec.fundamental_credit_spread
        + (1e-4 * fire_sale_cheapness_discount_bps) / annuity.max(0.10);
    let one_year_convergence_fraction =
        -(-std::f64::consts::LN_2 / spec.capital_reentry_half_life_years).exp_m1();
    let expected_one_year_liquidity_provision_return = (one_year_convergence_fraction
        * (fundamental_theoretical_convertible_value - dislocated_fire_sale_convertible_price)
        + spec.coupon_rate * spec.par_value)
        / dislocated_fire_sale_convertible_price;
    let is_broken_convertible_below_fundamental_floor =
        dislocated_fire_sale_convertible_price < fundamental_risky_bond_floor;
    let report = MitchellPulvinoConvertibleFireSaleReport {
        fundamental_risky_bond_floor,
        fundamental_theoretical_convertible_value,
        forced_deleveraging_liquidation_fraction_of_nav,
        percentage_of_convertible_float_liquidated,
        fire_sale_cheapness_discount_bps,
        dislocated_fire_sale_convertible_price,
        parity_and_floor_intrinsic_support,
        implied_liquidity_adjusted_credit_spread,
        one_year_convergence_fraction,
        expected_one_year_liquidity_provision_return,
        is_broken_convertible_below_fundamental_floor,
    };
    if [
        report.fundamental_risky_bond_floor,
        report.fundamental_theoretical_convertible_value,
        report.forced_deleveraging_liquidation_fraction_of_nav,
        report.percentage_of_convertible_float_liquidated,
        report.fire_sale_cheapness_discount_bps,
        report.dislocated_fire_sale_convertible_price,
        report.parity_and_floor_intrinsic_support,
        report.implied_liquidity_adjusted_credit_spread,
        report.one_year_convergence_fraction,
        report.expected_one_year_liquidity_provision_return,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || report.fundamental_risky_bond_floor < f64::MIN_POSITIVE
        || report.fundamental_theoretical_convertible_value < f64::MIN_POSITIVE
        || report.dislocated_fire_sale_convertible_price < f64::MIN_POSITIVE
        || report.parity_and_floor_intrinsic_support < f64::MIN_POSITIVE
        || report.implied_liquidity_adjusted_credit_spread < f64::MIN_POSITIVE
        || report.one_year_convergence_fraction < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// One-shock funding-liquidity scenario with external real-money absorption.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MitchellPulvinoConvertibleDeleveragingSpiralSpec {
    pub fund_nav_equity_million: f64,
    pub initial_prime_broker_haircut: f64,
    pub stressed_prime_broker_haircut: f64,
    pub investor_redemption_fraction: f64,
    pub pre_stress_cb_theoretical_fair_value: f64,
    pub pre_stress_cb_market_price: f64,
    pub liquidation_price_impact_bps_per_million: f64,
    pub unlevered_real_money_absorption_capacity_million: f64,
    pub cb_effective_duration_years: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MitchellPulvinoConvertibleDeleveragingSpiralReport {
    pub initial_gross_cb_portfolio_million: f64,
    pub initial_leverage_multiple: f64,
    pub post_shock_surviving_nav_million: f64,
    pub post_shock_maximum_supported_portfolio_million: f64,
    pub forced_cb_liquidation_notional_million: f64,
    pub net_unabsorbed_fire_sale_imbalance_million: f64,
    pub fire_sale_price_concession_pct: f64,
    pub stressed_cb_cleared_market_price: f64,
    pub stressed_cheapest_to_fundamental_discount_pct: f64,
    pub implied_funding_liquidity_shadow_spread_bps: f64,
    pub triggers_self_reinforcing_margin_spiral: bool,
}

pub fn evaluate_convertible_deleveraging_funding_liquidity_spiral(
    spec: &MitchellPulvinoConvertibleDeleveragingSpiralSpec,
) -> Result<MitchellPulvinoConvertibleDeleveragingSpiralReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid convertible deleveraging funding-liquidity scenario".into(),
        )
    };
    if [
        spec.fund_nav_equity_million,
        spec.initial_prime_broker_haircut,
        spec.stressed_prime_broker_haircut,
        spec.investor_redemption_fraction,
        spec.pre_stress_cb_theoretical_fair_value,
        spec.pre_stress_cb_market_price,
        spec.liquidation_price_impact_bps_per_million,
        spec.unlevered_real_money_absorption_capacity_million,
        spec.cb_effective_duration_years,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.fund_nav_equity_million <= 0.0
        || !(0.05..=0.50).contains(&spec.initial_prime_broker_haircut)
        || spec.stressed_prime_broker_haircut < spec.initial_prime_broker_haircut
        || spec.stressed_prime_broker_haircut > 0.90
        || !(0.0..=0.80).contains(&spec.investor_redemption_fraction)
        || spec.pre_stress_cb_theoretical_fair_value <= 0.0
        || spec.pre_stress_cb_market_price <= 0.0
        || spec.pre_stress_cb_market_price > 1.20 * spec.pre_stress_cb_theoretical_fair_value
        || !(0.0..=200.0).contains(&spec.liquidation_price_impact_bps_per_million)
        || spec.unlevered_real_money_absorption_capacity_million < 0.0
        || !(0.25..=20.0).contains(&spec.cb_effective_duration_years)
    {
        return Err(invalid());
    }
    let initial_leverage_multiple = 1.0 / spec.initial_prime_broker_haircut;
    let initial_gross_cb_portfolio_million =
        spec.fund_nav_equity_million * initial_leverage_multiple;
    let post_shock_surviving_nav_million =
        spec.fund_nav_equity_million * (1.0 - spec.investor_redemption_fraction);
    let post_shock_maximum_supported_portfolio_million =
        post_shock_surviving_nav_million / spec.stressed_prime_broker_haircut;
    let forced_cb_liquidation_notional_million = (initial_gross_cb_portfolio_million
        - post_shock_maximum_supported_portfolio_million)
        .max(0.0);
    let net_unabsorbed_fire_sale_imbalance_million = (forced_cb_liquidation_notional_million
        - spec.unlevered_real_money_absorption_capacity_million)
        .max(0.0);
    let fire_sale_price_concession_pct = -(-1e-4
        * spec.liquidation_price_impact_bps_per_million
        * net_unabsorbed_fire_sale_imbalance_million)
        .exp_m1();
    let stressed_cb_cleared_market_price =
        spec.pre_stress_cb_market_price * (1.0 - fire_sale_price_concession_pct);
    let stressed_cheapest_to_fundamental_discount_pct = (spec.pre_stress_cb_theoretical_fair_value
        - stressed_cb_cleared_market_price)
        / spec.pre_stress_cb_theoretical_fair_value;
    let implied_funding_liquidity_shadow_spread_bps = -10_000.0
        * brc_log_price_ratio(
            stressed_cb_cleared_market_price,
            spec.pre_stress_cb_theoretical_fair_value,
        )
        / spec.cb_effective_duration_years;
    let triggers_self_reinforcing_margin_spiral = net_unabsorbed_fire_sale_imbalance_million > 0.0
        && initial_gross_cb_portfolio_million * fire_sale_price_concession_pct
            >= 0.25 * post_shock_surviving_nav_million;
    let report = MitchellPulvinoConvertibleDeleveragingSpiralReport {
        initial_gross_cb_portfolio_million,
        initial_leverage_multiple,
        post_shock_surviving_nav_million,
        post_shock_maximum_supported_portfolio_million,
        forced_cb_liquidation_notional_million,
        net_unabsorbed_fire_sale_imbalance_million,
        fire_sale_price_concession_pct,
        stressed_cb_cleared_market_price,
        stressed_cheapest_to_fundamental_discount_pct,
        implied_funding_liquidity_shadow_spread_bps,
        triggers_self_reinforcing_margin_spiral,
    };
    if [
        report.initial_gross_cb_portfolio_million,
        report.initial_leverage_multiple,
        report.post_shock_surviving_nav_million,
        report.post_shock_maximum_supported_portfolio_million,
        report.forced_cb_liquidation_notional_million,
        report.net_unabsorbed_fire_sale_imbalance_million,
        report.fire_sale_price_concession_pct,
        report.stressed_cb_cleared_market_price,
        report.stressed_cheapest_to_fundamental_discount_pct,
        report.implied_funding_liquidity_shadow_spread_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.initial_gross_cb_portfolio_million < f64::MIN_POSITIVE
        || report.initial_leverage_multiple < f64::MIN_POSITIVE
        || report.post_shock_surviving_nav_million < f64::MIN_POSITIVE
        || report.post_shock_maximum_supported_portfolio_million < f64::MIN_POSITIVE
        || report.stressed_cb_cleared_market_price < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}
