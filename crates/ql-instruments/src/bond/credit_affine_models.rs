//! CDS survival and options, affine and short-rate bond option models, structural first-passage credit, and credit-equity coupled convertible lattices.

use super::{InstrumentError, brc_log_price_ratio, cont_annuity, de_spiegeleer_bsm_call};
use ql_curves::YieldTermStructure;
use ql_math::{norm_cdf, norm_pdf};
use serde::{Deserialize, Serialize};

/// A par CDS quote used as a pillar in a piecewise-constant hazard curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CdsPillarQuote {
    pub maturity_time: f64,
    pub par_cds_spread_bps: f64,
    pub standard_running_coupon_bps: f64,
}

/// A bootstrapped hazard, survival, and premium/protection valuation node.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BootstrappedCdsPillarNode {
    pub maturity_time: f64,
    pub piecewise_hazard_rate: f64,
    pub survival_probability: f64,
    pub risky_pv01: f64,
    pub protection_leg_pv: f64,
    pub upfront_charge_fraction: f64,
}

/// Inputs for CDS survival-curve bootstrapping and CDS-versus-bond basis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CdsBondBasisSpec {
    pub recovery_rate: f64,
    pub coupon_frequency_per_year: usize,
    pub pillars: Vec<CdsPillarQuote>,
    pub target_bond_maturity: f64,
    pub bond_z_spread_bps: f64,
    pub repo_financing_spread_bps: f64,
}

/// Bootstrapped CDS nodes and the cash-bond/CDS basis decomposition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CdsBondBasisReport {
    pub pillars: Vec<BootstrappedCdsPillarNode>,
    pub interpolated_cds_par_spread_bps: f64,
    pub bond_survival_probability: f64,
    pub raw_cds_bond_basis_bps: f64,
    pub funding_adjusted_net_basis_bps: f64,
    pub implied_negative_basis_arbitrage_carry_bps: f64,
}

fn cds_survival_probability(time: f64, pillar_maturities: &[f64], hazard_rates: &[f64]) -> f64 {
    if time <= 0.0 {
        return 1.0;
    }
    if pillar_maturities.is_empty() || hazard_rates.is_empty() {
        return 1.0;
    }
    let mut cumulative_hazard = 0.0;
    let mut interval_start = 0.0;
    let mut index = 0;
    while index < pillar_maturities.len() && index < hazard_rates.len() {
        let interval_end = pillar_maturities[index];
        let upper = time.min(interval_end);
        if upper > interval_start {
            cumulative_hazard += hazard_rates[index] * (upper - interval_start);
        }
        if time <= interval_end {
            break;
        }
        interval_start = interval_end;
        index += 1;
    }
    if time > interval_start && index >= pillar_maturities.len() {
        let last_hazard = *hazard_rates.last().unwrap_or(&0.0);
        cumulative_hazard += last_hazard * (time - interval_start);
    }
    (-cumulative_hazard).exp()
}

fn cds_valuation_on_grid(
    curve: &impl YieldTermStructure<f64>,
    recovery_rate: f64,
    coupon_frequency_per_year: usize,
    maturity: f64,
    pillar_maturities: &[f64],
    hazard_rates: &[f64],
) -> Result<(f64, f64, f64), InstrumentError> {
    let dt_base = 1.0 / coupon_frequency_per_year as f64;
    let n_steps = ((maturity / dt_base).ceil() as usize).max(1);
    let dt = maturity / n_steps as f64;
    let mut risky_pv01 = 0.0;
    let mut protection_leg_pv = 0.0;
    let mut previous_survival = 1.0;
    for step in 1..=n_steps {
        let time = step as f64 * dt;
        let discount = curve.discount_factor(time);
        if !discount.is_finite() || discount <= 0.0 {
            return Err(InstrumentError::Valuation(
                "discount factor must be finite and positive".into(),
            ));
        }
        let survival = cds_survival_probability(time, pillar_maturities, hazard_rates);
        if !survival.is_finite() || !(0.0..=1.0).contains(&survival) {
            return Err(InstrumentError::Valuation(
                "survival probability is non-finite or outside [0, 1]".into(),
            ));
        }
        risky_pv01 += dt * discount * 0.5 * (previous_survival + survival);
        protection_leg_pv += (1.0 - recovery_rate) * discount * (previous_survival - survival);
        previous_survival = survival;
    }
    let terminal_survival = cds_survival_probability(maturity, pillar_maturities, hazard_rates);
    if !risky_pv01.is_finite()
        || !protection_leg_pv.is_finite()
        || !terminal_survival.is_finite()
        || risky_pv01 < f64::MIN_POSITIVE
        || terminal_survival < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "CDS valuation is non-finite or premium/survival is not normal-positive".into(),
        ));
    }
    Ok((risky_pv01, protection_leg_pv, terminal_survival))
}

/// Bootstrap a piecewise-constant CDS hazard curve and evaluate its basis to a
/// risky corporate or convertible bond spread.
pub fn bootstrap_cds_survival_curve_and_evaluate_basis(
    curve: &impl YieldTermStructure<f64>,
    spec: &CdsBondBasisSpec,
) -> Result<CdsBondBasisReport, InstrumentError> {
    if !spec.recovery_rate.is_finite() || spec.recovery_rate < 0.0 || spec.recovery_rate >= 1.0 {
        return Err(InstrumentError::InvalidRequest(
            "recovery_rate must be finite and in [0, 1)".into(),
        ));
    }
    if !matches!(spec.coupon_frequency_per_year, 1 | 2 | 4 | 12) {
        return Err(InstrumentError::InvalidRequest(
            "coupon_frequency_per_year must be one of 1, 2, 4, or 12".into(),
        ));
    }
    if spec.pillars.is_empty() {
        return Err(InstrumentError::InvalidRequest(
            "pillars must be non-empty".into(),
        ));
    }
    let mut previous_maturity = 0.0;
    for pillar in &spec.pillars {
        if !pillar.maturity_time.is_finite()
            || pillar.maturity_time <= 0.0
            || !pillar.par_cds_spread_bps.is_finite()
            || pillar.par_cds_spread_bps <= 0.0
            || pillar.par_cds_spread_bps >= 10_000.0
            || !pillar.standard_running_coupon_bps.is_finite()
            || pillar.standard_running_coupon_bps < 0.0
            || pillar.standard_running_coupon_bps >= 10_000.0
            || pillar.maturity_time <= previous_maturity
        {
            return Err(InstrumentError::InvalidRequest(
                "CDS pillars must be finite, positive, and strictly increasing".into(),
            ));
        }
        previous_maturity = pillar.maturity_time;
    }
    let final_pillar_maturity = spec.pillars.last().unwrap().maturity_time;
    if !spec.target_bond_maturity.is_finite()
        || spec.target_bond_maturity <= 0.0
        || spec.target_bond_maturity > final_pillar_maturity
    {
        return Err(InstrumentError::InvalidRequest(
            "target_bond_maturity must lie within the pillar range".into(),
        ));
    }
    if !spec.bond_z_spread_bps.is_finite() || !spec.repo_financing_spread_bps.is_finite() {
        return Err(InstrumentError::InvalidRequest(
            "bond and repo spreads must be finite".into(),
        ));
    }

    let pillar_maturities: Vec<f64> = spec
        .pillars
        .iter()
        .map(|pillar| pillar.maturity_time)
        .collect();
    let mut hazard_rates = vec![0.0; spec.pillars.len()];
    let mut nodes = Vec::with_capacity(spec.pillars.len());

    for (index, pillar) in spec.pillars.iter().enumerate() {
        let par_rate = pillar.par_cds_spread_bps * 1e-4;
        let residual = |candidate: f64, rates: &mut [f64]| {
            rates[index] = candidate;
            cds_valuation_on_grid(
                curve,
                spec.recovery_rate,
                spec.coupon_frequency_per_year,
                pillar.maturity_time,
                &pillar_maturities,
                rates,
            )
            .map(|(risky_pv01, protection_leg_pv, _)| protection_leg_pv - par_rate * risky_pv01)
        };

        let lower = residual(0.0, &mut hazard_rates)?;
        let upper = residual(5.0, &mut hazard_rates)?;
        if !lower.is_finite() || !upper.is_finite() || lower > 0.0 || upper < 0.0 {
            return Err(InstrumentError::Valuation(
                "CDS hazard root is not bracketed on [0, 5]".into(),
            ));
        }
        let mut left = 0.0;
        let mut right = 5.0;
        let mut root = 0.5 * (left + right);
        for _ in 0..80 {
            root = 0.5 * (left + right);
            let value = residual(root, &mut hazard_rates)?;
            if !value.is_finite() {
                return Err(InstrumentError::Valuation(
                    "CDS hazard residual is non-finite".into(),
                ));
            }
            if value.abs() < 1e-13 || (right - left).abs() < 1e-13 {
                break;
            }
            if value > 0.0 {
                right = root;
            } else {
                left = root;
            }
        }
        hazard_rates[index] = root;
        let (risky_pv01, protection_leg_pv, survival_probability) = cds_valuation_on_grid(
            curve,
            spec.recovery_rate,
            spec.coupon_frequency_per_year,
            pillar.maturity_time,
            &pillar_maturities,
            &hazard_rates,
        )?;
        let upfront_charge_fraction =
            protection_leg_pv - pillar.standard_running_coupon_bps * 1e-4 * risky_pv01;
        nodes.push(BootstrappedCdsPillarNode {
            maturity_time: pillar.maturity_time,
            piecewise_hazard_rate: root,
            survival_probability,
            risky_pv01,
            protection_leg_pv,
            upfront_charge_fraction,
        });
    }

    let (target_risky_pv01, target_protection_leg_pv, bond_survival_probability) =
        cds_valuation_on_grid(
            curve,
            spec.recovery_rate,
            spec.coupon_frequency_per_year,
            spec.target_bond_maturity,
            &pillar_maturities,
            &hazard_rates,
        )?;
    let interpolated_cds_par_spread_bps = 1e4 * target_protection_leg_pv / target_risky_pv01;
    let raw_cds_bond_basis_bps = interpolated_cds_par_spread_bps - spec.bond_z_spread_bps;
    let funding_adjusted_net_basis_bps =
        interpolated_cds_par_spread_bps - (spec.bond_z_spread_bps - spec.repo_financing_spread_bps);
    let implied_negative_basis_arbitrage_carry_bps = (-funding_adjusted_net_basis_bps).max(0.0);

    let report = CdsBondBasisReport {
        pillars: nodes,
        interpolated_cds_par_spread_bps,
        bond_survival_probability,
        raw_cds_bond_basis_bps,
        funding_adjusted_net_basis_bps,
        implied_negative_basis_arbitrage_carry_bps,
    };
    if report
        .pillars
        .iter()
        .flat_map(|node| {
            [
                node.maturity_time,
                node.piecewise_hazard_rate,
                node.survival_probability,
                node.risky_pv01,
                node.protection_leg_pv,
                node.upfront_charge_fraction,
            ]
        })
        .chain([
            report.interpolated_cds_par_spread_bps,
            report.bond_survival_probability,
            report.raw_cds_bond_basis_bps,
            report.funding_adjusted_net_basis_bps,
            report.implied_negative_basis_arbitrage_carry_bps,
        ])
        .any(|value| !value.is_finite())
        || report.bond_survival_probability < f64::MIN_POSITIVE
        || report.interpolated_cds_par_spread_bps < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "CDS basis report is non-finite or survival/spread is not normal-positive".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SingleNameCdsStandardValuationSpec {
    pub notional: f64,
    pub tenor_years: f64,
    pub payment_frequency_per_year: usize,
    pub running_standard_coupon_bps: f64,
    pub par_cds_spread_bps: f64,
    pub risk_free_rate: f64,
    pub recovery_rate: f64,
    pub accrued_fraction_of_current_period: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SingleNameCdsStandardValuationReport {
    pub calibrated_hazard_rate: f64,
    pub credit_triangle_hazard_rate: f64,
    pub survival_probability_to_maturity: f64,
    pub cumulative_default_probability: f64,
    pub risky_pv01_per_unit_notional: f64,
    pub protection_leg_pv_per_unit_notional: f64,
    pub clean_upfront_fraction: f64,
    pub clean_upfront_points_pct: f64,
    pub accrued_coupon_fraction: f64,
    pub dirty_upfront_cash_settlement: f64,
    pub cs01_per_1bp_par_spread_shift: f64,
}

pub fn evaluate_single_name_cds_upfront_rpv01_and_credit_triangle(
    spec: &SingleNameCdsStandardValuationSpec,
) -> Result<SingleNameCdsStandardValuationReport, InstrumentError> {
    if !spec.notional.is_finite()
        || spec.notional <= 0.0
        || !spec.tenor_years.is_finite()
        || !(0.0..=30.0).contains(&spec.tenor_years)
        || spec.tenor_years <= 0.0
        || !matches!(spec.payment_frequency_per_year, 1 | 2 | 4 | 12)
        || !spec.running_standard_coupon_bps.is_finite()
        || !(0.0..=2000.0).contains(&spec.running_standard_coupon_bps)
        || !spec.par_cds_spread_bps.is_finite()
        || !(0.0..=5000.0).contains(&spec.par_cds_spread_bps)
        || spec.par_cds_spread_bps <= 0.0
        || !spec.risk_free_rate.is_finite()
        || !(-0.02..=0.30).contains(&spec.risk_free_rate)
        || !spec.recovery_rate.is_finite()
        || spec.recovery_rate < 0.0
        || spec.recovery_rate >= 0.95
        || !spec.accrued_fraction_of_current_period.is_finite()
        || spec.accrued_fraction_of_current_period < 0.0
        || spec.accrued_fraction_of_current_period >= 1.0
    {
        return Err(InstrumentError::InvalidRequest(
            "single-name CDS inputs violate their domains".into(),
        ));
    }

    let n = ((spec.tenor_years * spec.payment_frequency_per_year as f64).round() as usize).max(1);
    let delta_t = spec.tenor_years / n as f64;
    let protection_leg = |lambda: f64| {
        (1.0 - spec.recovery_rate)
            * (1..=n)
                .map(|k| {
                    let kf = k as f64;
                    let midpoint_discount = (-spec.risk_free_rate * (kf - 0.5) * delta_t).exp();
                    let previous_survival = (-lambda * (kf - 1.0) * delta_t).exp();
                    let default_probability = -previous_survival * (-lambda * delta_t).exp_m1();
                    midpoint_discount * default_probability
                })
                .sum::<f64>()
    };
    let risky_pv01 = |lambda: f64| {
        (1..=n)
            .map(|k| {
                let kf = k as f64;
                let payment_discount = (-spec.risk_free_rate * kf * delta_t).exp();
                let current_survival = (-lambda * kf * delta_t).exp();
                let previous_survival = (-lambda * (kf - 1.0) * delta_t).exp();
                let default_probability = -previous_survival * (-lambda * delta_t).exp_m1();
                delta_t * payment_discount * (current_survival + 0.5 * default_probability)
            })
            .sum::<f64>()
    };
    let implied_par_spread = |lambda: f64| {
        let rpv01 = risky_pv01(lambda);
        let protection = protection_leg(lambda);
        if !rpv01.is_finite() || rpv01 <= 0.0 || !protection.is_finite() {
            f64::NAN
        } else {
            protection / rpv01
        }
    };
    let calibrate_hazard = |target_spread: f64| -> Result<f64, InstrumentError> {
        let mut low = 0.0;
        let mut high = 20.0;
        let high_spread = implied_par_spread(high);
        if !high_spread.is_finite() || high_spread < target_spread {
            return Err(InstrumentError::InvalidRequest(
                "par CDS spread is outside the hazard calibration bracket".into(),
            ));
        }
        for _ in 0..96 {
            let mid = 0.5 * (low + high);
            let mid_spread = implied_par_spread(mid);
            if !mid_spread.is_finite() {
                return Err(InstrumentError::InvalidRequest(
                    "CDS hazard calibration produced a non-finite spread".into(),
                ));
            }
            if mid_spread < target_spread {
                low = mid;
            } else {
                high = mid;
            }
        }
        Ok(0.5 * (low + high))
    };

    let s_par = spec.par_cds_spread_bps * 1e-4;
    let calibrated_hazard_rate = calibrate_hazard(s_par)?;
    let credit_triangle_hazard_rate = s_par / (1.0 - spec.recovery_rate);
    let survival_probability_to_maturity = (-calibrated_hazard_rate * spec.tenor_years).exp();
    let cumulative_default_probability = -(-calibrated_hazard_rate * spec.tenor_years).exp_m1();
    let risky_pv01_per_unit_notional = risky_pv01(calibrated_hazard_rate);
    let protection_leg_pv_per_unit_notional = protection_leg(calibrated_hazard_rate);
    let c_std = spec.running_standard_coupon_bps * 1e-4;
    let clean_upfront_fraction = (s_par - c_std) * risky_pv01_per_unit_notional;
    let clean_upfront_points_pct = 100.0 * clean_upfront_fraction;
    let accrued_coupon_fraction = c_std
        * (1.0 / spec.payment_frequency_per_year as f64)
        * spec.accrued_fraction_of_current_period;
    let dirty_upfront_cash_settlement =
        spec.notional * (clean_upfront_fraction - accrued_coupon_fraction);

    let spread_plus = s_par + 0.5e-4;
    let spread_minus = (s_par - 0.5e-4).max(1e-7);
    let hazard_plus = calibrate_hazard(spread_plus)?;
    let hazard_minus = calibrate_hazard(spread_minus)?;
    let cs01_per_1bp_par_spread_shift = spec.notional
        * ((spread_plus - c_std) * risky_pv01(hazard_plus)
            - (spread_minus - c_std) * risky_pv01(hazard_minus))
        * (1e-4 / (spread_plus - spread_minus));

    let report = SingleNameCdsStandardValuationReport {
        calibrated_hazard_rate,
        credit_triangle_hazard_rate,
        survival_probability_to_maturity,
        cumulative_default_probability,
        risky_pv01_per_unit_notional,
        protection_leg_pv_per_unit_notional,
        clean_upfront_fraction,
        clean_upfront_points_pct,
        accrued_coupon_fraction,
        dirty_upfront_cash_settlement,
        cs01_per_1bp_par_spread_shift,
    };
    if [
        report.calibrated_hazard_rate,
        report.credit_triangle_hazard_rate,
        report.survival_probability_to_maturity,
        report.cumulative_default_probability,
        report.risky_pv01_per_unit_notional,
        report.protection_leg_pv_per_unit_notional,
        report.clean_upfront_fraction,
        report.clean_upfront_points_pct,
        report.accrued_coupon_fraction,
        report.dirty_upfront_cash_settlement,
        report.cs01_per_1bp_par_spread_shift,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.risky_pv01_per_unit_notional < f64::MIN_POSITIVE
        || report.survival_probability_to_maturity < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::InvalidRequest(
            "single-name CDS result is non-finite or below the normal-positive domain".into(),
        ));
    }
    Ok(report)
}

/// Specification for Jamshidian's one-factor Vasicek coupon-bond option decomposition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JamshidianCouponBondOptionSpec {
    pub face_value: f64,
    pub strike_clean_or_dirty_price: f64,
    pub option_expiry: f64,
    pub cashflow_times: Vec<f64>,
    pub cashflow_amounts: Vec<f64>,
    pub initial_short_rate: f64,
    pub mean_reversion: f64,
    pub long_run_mean: f64,
    pub sigma: f64,
}

/// Prices for a coupon-bond option and its Jamshidian zero-coupon decomposition.
#[allow(non_snake_case)]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JamshidianCouponBondOptionReport {
    pub forward_Dirty_bond_price_pv: f64,
    pub expiry_zcb_price: f64,
    pub critical_short_rate_r_star: f64,
    pub decomposed_zcb_strikes: Vec<f64>,
    pub call_option_price: f64,
    pub put_option_price: f64,
    pub put_call_parity_residual: f64,
}

/// Evaluate a European option on a coupon-bearing bond with Jamshidian's exact
/// one-factor Vasicek decomposition into zero-coupon bond options.
pub fn evaluate_jamshidian_one_factor_coupon_bond_option(
    spec: &JamshidianCouponBondOptionSpec,
) -> Result<JamshidianCouponBondOptionReport, InstrumentError> {
    let scalar_fields = [
        spec.face_value,
        spec.strike_clean_or_dirty_price,
        spec.option_expiry,
        spec.initial_short_rate,
        spec.mean_reversion,
        spec.long_run_mean,
        spec.sigma,
    ];
    if scalar_fields.iter().any(|value| !value.is_finite())
        || spec.face_value <= 0.0
        || spec.strike_clean_or_dirty_price <= 0.0
        || spec.option_expiry <= 0.0
        || spec.cashflow_times.is_empty()
        || spec.cashflow_times.len() != spec.cashflow_amounts.len()
        || spec.mean_reversion <= 0.0
        || spec.sigma <= 0.0
        || spec.initial_short_rate <= -0.10
        || spec.initial_short_rate >= 1.0
        || spec.long_run_mean <= -0.10
        || spec.long_run_mean >= 1.0
        || spec
            .cashflow_times
            .iter()
            .chain(spec.cashflow_amounts.iter())
            .any(|value| !value.is_finite())
        || spec.cashflow_times.iter().enumerate().any(|(index, time)| {
            *time <= spec.option_expiry || (index > 0 && *time <= spec.cashflow_times[index - 1])
        })
        || spec.cashflow_amounts.iter().any(|amount| *amount <= 0.0)
    {
        return Err(InstrumentError::InvalidParameter(
            "Jamshidian coupon-bond option input is invalid".into(),
        ));
    }

    let a = spec.mean_reversion;
    let sigma = spec.sigma;
    let theta = spec.long_run_mean;
    let t_exp = spec.option_expiry;
    let strike = spec.strike_clean_or_dirty_price;

    let b_fn = |tau: f64| {
        let a_tau = a * tau;
        if a_tau.abs() < 1e-3 {
            let a_tau_2 = a_tau * a_tau;
            let a_tau_3 = a_tau_2 * a_tau;
            let a_tau_4 = a_tau_3 * a_tau;
            let a_tau_5 = a_tau_4 * a_tau;
            tau * (1.0 - 0.5 * a_tau + a_tau_2 / 6.0 - a_tau_3 / 24.0 + a_tau_4 / 120.0
                - a_tau_5 / 720.0)
        } else {
            -(-a_tau).exp_m1() / a
        }
    };
    let a_fn = |tau: f64| {
        let b = b_fn(tau);
        let a_tau = a * tau;
        let b_minus_tau = if a_tau.abs() < 1e-3 {
            let a_tau_2 = a_tau * a_tau;
            let a_tau_3 = a_tau_2 * a_tau;
            let a_tau_4 = a_tau_3 * a_tau;
            let a_tau_5 = a_tau_4 * a_tau;
            tau * (-0.5 * a_tau + a_tau_2 / 6.0 - a_tau_3 / 24.0 + a_tau_4 / 120.0
                - a_tau_5 / 720.0)
        } else {
            b - tau
        };
        let exponent = if a_tau.abs() < 1e-3 {
            let q_over_x_squared = 2.0 / 3.0 - a_tau / 2.0 + 7.0 * a_tau * a_tau / 30.0
                - a_tau * a_tau * a_tau / 12.0
                + 31.0 * a_tau.powi(4) / 1260.0
                - a_tau.powi(5) / 160.0;
            theta * b_minus_tau + sigma * sigma * tau.powi(3) / 4.0 * q_over_x_squared
        } else {
            (theta - sigma * sigma / (2.0 * a * a)) * b_minus_tau
                - sigma * sigma / (4.0 * a) * b * b
        };
        exponent.exp()
    };
    let p_fn = |t: f64, maturity: f64, rate: f64| {
        let tau = maturity - t;
        let b = b_fn(tau);
        a_fn(tau) * (-b * rate).exp()
    };

    let expiry_zcb_price = p_fn(0.0, t_exp, spec.initial_short_rate);
    let mut initial_zcb_prices = Vec::with_capacity(spec.cashflow_times.len());
    for &time in &spec.cashflow_times {
        initial_zcb_prices.push(p_fn(0.0, time, spec.initial_short_rate));
    }
    let forward_dirty_bond_price_pv: f64 = initial_zcb_prices
        .iter()
        .zip(spec.cashflow_amounts.iter())
        .map(|(discount, amount)| discount * amount)
        .sum();
    if !expiry_zcb_price.is_finite()
        || !initial_zcb_prices.iter().all(|value| value.is_finite())
        || !forward_dirty_bond_price_pv.is_finite()
    {
        return Err(InstrumentError::Valuation(
            "Jamshidian zero-coupon bond valuation is non-finite".into(),
        ));
    }

    let bond_value_at_expiry_rate = |rate: f64| -> f64 {
        spec.cashflow_times
            .iter()
            .zip(spec.cashflow_amounts.iter())
            .map(|(&maturity, &amount)| amount * p_fn(t_exp, maturity, rate))
            .sum::<f64>()
            - strike
    };

    let first_tau = spec.cashflow_times[0] - t_exp;
    let last_tau = spec.cashflow_times[spec.cashflow_times.len() - 1] - t_exp;
    let s_0 = spec
        .cashflow_times
        .iter()
        .zip(spec.cashflow_amounts.iter())
        .map(|(&maturity, &amount)| amount * a_fn(maturity - t_exp))
        .sum::<f64>();
    let b_min = b_fn(first_tau);
    let b_max = b_fn(last_tau);
    if !s_0.is_finite()
        || s_0 <= 0.0
        || !b_min.is_finite()
        || !b_max.is_finite()
        || b_min <= 0.0
        || b_max <= 0.0
    {
        return Err(InstrumentError::Valuation(
            "Jamshidian analytical root bounds are non-finite".into(),
        ));
    }
    let log_s0_over_strike = (s_0 / strike).ln();
    let r_1 = log_s0_over_strike / b_max;
    let r_2 = log_s0_over_strike / b_min;
    if !r_1.is_finite() || !r_2.is_finite() {
        return Err(InstrumentError::Valuation(
            "Jamshidian analytical root bounds are non-finite".into(),
        ));
    }
    let mut low = r_1.min(r_2) - 1e-4;
    let mut high = r_1.max(r_2) + 1e-4;
    let mut g_low = bond_value_at_expiry_rate(low);
    let mut g_high = bond_value_at_expiry_rate(high);
    if !g_low.is_finite() || !g_high.is_finite() {
        return Err(InstrumentError::Valuation(
            "Jamshidian root function is non-finite".into(),
        ));
    }
    let mut bracketed = g_low > 0.0 && g_high < 0.0;
    for _ in 0..100 {
        if bracketed {
            break;
        }
        if g_low <= 0.0 {
            low = if low.abs() < 1.0 {
                low - 1.0
            } else {
                low * 2.0
            };
            g_low = bond_value_at_expiry_rate(low);
        }
        if g_high >= 0.0 {
            high = if high.abs() < 1.0 {
                high + 1.0
            } else {
                high * 2.0
            };
            g_high = bond_value_at_expiry_rate(high);
        }
        if !g_low.is_finite() || !g_high.is_finite() {
            return Err(InstrumentError::Valuation(
                "Jamshidian root bracket is non-finite".into(),
            ));
        }
        bracketed = g_low > 0.0 && g_high < 0.0;
    }
    if !bracketed {
        return Err(InstrumentError::Valuation(
            "failed to bracket Jamshidian critical short rate".into(),
        ));
    }

    let mut root = 0.5 * (low + high);
    let mut root_residual = bond_value_at_expiry_rate(root);
    if !root_residual.is_finite() {
        return Err(InstrumentError::Valuation(
            "Jamshidian root iteration is non-finite".into(),
        ));
    }
    let tol = 1e-12 * spec.strike_clean_or_dirty_price.max(1.0);
    let residual_tol = tol.min(1e-12);
    let mut converged = false;
    for _ in 0..100 {
        if (root_residual.is_finite() && root_residual.abs() <= residual_tol)
            || (high - low).abs() <= 1e-14 * (1.0 + root.abs())
        {
            converged = true;
            break;
        }
        if root_residual > 0.0 {
            low = root;
        } else {
            high = root;
        }
        root = 0.5 * (low + high);
        root_residual = bond_value_at_expiry_rate(root);
        if !root_residual.is_finite() {
            return Err(InstrumentError::Valuation(
                "Jamshidian root iteration is non-finite".into(),
            ));
        }
    }
    if !converged {
        return Err(InstrumentError::Valuation(
            "Jamshidian critical short-rate solve did not converge".into(),
        ));
    }

    let mut decomposed_zcb_strikes = Vec::with_capacity(spec.cashflow_times.len());
    let mut call_option_price = 0.0;
    let mut put_option_price = 0.0;
    let a_t_exp = a * t_exp;
    let variance_factor = if a_t_exp.abs() < 1e-3 {
        let a_t_exp_2 = a_t_exp * a_t_exp;
        let a_t_exp_3 = a_t_exp_2 * a_t_exp;
        let a_t_exp_4 = a_t_exp_3 * a_t_exp;
        let a_t_exp_5 = a_t_exp_4 * a_t_exp;
        (t_exp
            * (1.0 - a_t_exp + (2.0 / 3.0) * a_t_exp_2 - a_t_exp_3 / 3.0
                + (2.0 / 15.0) * a_t_exp_4
                - (2.0 / 45.0) * a_t_exp_5))
            .max(0.0)
            .sqrt()
    } else {
        (-(-2.0 * a_t_exp).exp_m1() / (2.0 * a)).sqrt()
    };
    for (index, &maturity) in spec.cashflow_times.iter().enumerate() {
        let zcb_strike = p_fn(t_exp, maturity, root);
        let b = b_fn(maturity - t_exp);
        let sigma_p = sigma * variance_factor * b;
        if !zcb_strike.is_finite() || !sigma_p.is_finite() {
            return Err(InstrumentError::Valuation(
                "Jamshidian decomposed option parameters are non-finite".into(),
            ));
        }
        decomposed_zcb_strikes.push(zcb_strike);
        let forward_difference = initial_zcb_prices[index] - zcb_strike * expiry_zcb_price;
        let (c_i, p_i) = if sigma_p <= 1e-14 {
            (forward_difference.max(0.0), (-forward_difference).max(0.0))
        } else {
            let log_ratio =
                brc_log_price_ratio(initial_zcb_prices[index], expiry_zcb_price * zcb_strike);
            let h = log_ratio / sigma_p + 0.5 * sigma_p;
            let c_i = initial_zcb_prices[index] * ql_math::norm_cdf(h)
                - zcb_strike * expiry_zcb_price * ql_math::norm_cdf(h - sigma_p);
            let p_i = zcb_strike * expiry_zcb_price * ql_math::norm_cdf(-h + sigma_p)
                - initial_zcb_prices[index] * ql_math::norm_cdf(-h);
            (c_i, p_i)
        };
        let amount = spec.cashflow_amounts[index];
        call_option_price += amount * c_i;
        put_option_price += amount * p_i;
    }
    let parity_residual = (call_option_price - put_option_price)
        - (forward_dirty_bond_price_pv - strike * expiry_zcb_price);
    let report = JamshidianCouponBondOptionReport {
        forward_Dirty_bond_price_pv: forward_dirty_bond_price_pv,
        expiry_zcb_price,
        critical_short_rate_r_star: root,
        decomposed_zcb_strikes,
        call_option_price,
        put_option_price,
        put_call_parity_residual: parity_residual,
    };
    let numeric_ok = report.forward_Dirty_bond_price_pv.is_finite()
        && report.expiry_zcb_price.is_finite()
        && report.critical_short_rate_r_star.is_finite()
        && report
            .decomposed_zcb_strikes
            .iter()
            .all(|value| value.is_finite())
        && report.call_option_price.is_finite()
        && report.put_option_price.is_finite()
        && report.put_call_parity_residual.is_finite();
    if !numeric_ok {
        return Err(InstrumentError::Valuation(
            "Jamshidian coupon-bond option result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Compatibility entry point retaining the earlier decomposition function name.
pub fn evaluate_jamshidian_coupon_bond_option_decomposition(
    spec: &JamshidianCouponBondOptionSpec,
) -> Result<JamshidianCouponBondOptionReport, InstrumentError> {
    evaluate_jamshidian_one_factor_coupon_bond_option(spec)
}

/// Inputs for a Duffie--Lando imperfect-accounting-information structural
/// credit model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DuffieLandoImperfectInformationCreditSpec {
    pub initial_asset_value: f64,
    pub default_barrier_value: f64,
    pub noisy_reported_log_distance_y: f64,
    pub asset_volatility: f64,
    pub accounting_noise_std_a: f64,
    pub risk_free_rate: f64,
    pub asset_payout_rate: f64,
    pub observation_elapsed_years_t0: f64,
    pub bond_maturity_years: f64,
    pub recovery_rate: f64,
}

/// Hazard, posterior-distance, and risky zero-coupon outputs for the
/// Duffie--Lando imperfect-information credit engine.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DuffieLandoImperfectInformationCreditReport {
    pub prior_log_distance_to_default_x0: f64,
    pub posterior_precision_std_beta: f64,
    pub posterior_mean_log_distance_plus: f64,
    pub conditional_expected_distance_to_default: f64,
    pub duffie_lando_hazard_rate_bps: f64,
    pub perfect_info_short_spread_bps: f64,
    pub survival_probability_to_maturity: f64,
    pub risky_zero_coupon_bond_price: f64,
    pub implied_credit_spread_bps: f64,
}

/// Evaluate the endogenous default intensity induced by noisy periodic
/// accounting reports in the Duffie--Lando structural model.
pub fn evaluate_duffie_lando_imperfect_information_credit(
    spec: &DuffieLandoImperfectInformationCreditSpec,
) -> Result<DuffieLandoImperfectInformationCreditReport, InstrumentError> {
    let finite = [
        spec.initial_asset_value,
        spec.default_barrier_value,
        spec.noisy_reported_log_distance_y,
        spec.asset_volatility,
        spec.accounting_noise_std_a,
        spec.risk_free_rate,
        spec.asset_payout_rate,
        spec.observation_elapsed_years_t0,
        spec.bond_maturity_years,
        spec.recovery_rate,
    ];
    let valid = finite.iter().all(|value| value.is_finite())
        && (10.0..=1_000_000.0).contains(&spec.initial_asset_value)
        && spec.default_barrier_value >= 1.0
        && spec.default_barrier_value <= 0.90 * spec.initial_asset_value
        && (-1.50..=3.00).contains(&spec.noisy_reported_log_distance_y)
        && (0.05..=1.00).contains(&spec.asset_volatility)
        && (0.02..=1.00).contains(&spec.accounting_noise_std_a)
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.20).contains(&spec.asset_payout_rate)
        && (0.10..=10.0).contains(&spec.observation_elapsed_years_t0)
        && (0.10..=30.0).contains(&spec.bond_maturity_years)
        && (0.0..=0.95).contains(&spec.recovery_rate);
    if !valid {
        return Err(InstrumentError::InvalidInput(
            "Duffie-Lando imperfect-information credit input is invalid".into(),
        ));
    }

    let x0 = brc_log_price_ratio(spec.initial_asset_value, spec.default_barrier_value);
    let sigma_v = spec.asset_volatility;
    let accounting_noise = spec.accounting_noise_std_a;
    let t0 = spec.observation_elapsed_years_t0;
    let sigma_0 = sigma_v * t0.sqrt();
    let mu_x = spec.risk_free_rate - spec.asset_payout_rate - 0.5 * sigma_v * sigma_v;
    let a_squared = accounting_noise * accounting_noise;
    let sigma_0_squared = sigma_0 * sigma_0;
    let beta = accounting_noise * sigma_0 / (a_squared + sigma_0_squared).sqrt();
    let y = spec.noisy_reported_log_distance_y;
    let beta_squared = beta * beta;
    let posterior_mean_plus = beta_squared * (y / a_squared + (x0 + mu_x * t0) / sigma_0_squared);
    let posterior_mean_minus = beta_squared * (y / a_squared + (-x0 + mu_x * t0) / sigma_0_squared);
    let delta_e = -2.0 * x0 * y / a_squared
        - 2.0 * x0 * x0 / sigma_0_squared * a_squared / (a_squared + sigma_0_squared);
    let z_plus = posterior_mean_plus / beta;
    let z_minus = posterior_mean_minus / beta;
    // Preserve the established moderate-input arithmetic. Its reflection
    // exponent differs from the Gaussian density-ratio identity, so replacing
    // it globally would change existing valid-input valuations.
    let direct_moments = if delta_e <= f64::MAX.ln() {
        let w_plus = ql_math::norm_cdf(posterior_mean_plus / beta);
        let exp_delta_e = delta_e.exp();
        let w_minus = exp_delta_e * ql_math::norm_cdf(z_minus);
        let denominator = (w_plus - w_minus).max(1e-300);
        let hazard_numerator = sigma_v * sigma_v * x0
            / ((2.0 * std::f64::consts::PI).sqrt() * sigma_0_squared * beta)
            * (-0.5 * z_plus * z_plus).exp();
        let hazard_raw = hazard_numerator / denominator;
        let m_plus = posterior_mean_plus * w_plus + beta * ql_math::norm_pdf(z_plus);
        let m_minus = exp_delta_e
            * (posterior_mean_minus * ql_math::norm_cdf(z_minus)
                + beta * ql_math::norm_pdf(z_minus));
        let conditional_numerator = (m_plus - m_minus).max(0.0);
        if w_plus > w_minus
            && m_plus > m_minus
            && hazard_raw.is_finite()
            && m_plus.is_finite()
            && m_minus.is_finite()
        {
            Some((
                hazard_raw.clamp(f64::MIN_POSITIVE, 1.0e300),
                (conditional_numerator / denominator).min(1.0e300),
            ))
        } else {
            None
        }
    } else {
        None
    };
    let (duffie_lando_hazard, conditional_expected_distance_to_default) = direct_moments
        .unwrap_or_else(|| {
            // In unstable tails use the normalized Gaussian posterior: the
            // reflected density cancels without an exponential weight.
            let mills_ratio = |z: f64| {
                if z >= -6.0 {
                    ql_math::norm_cdf(z) / ql_math::norm_pdf(z).max(f64::MIN_POSITIVE)
                } else {
                    let t = -z;
                    1.0 / (t + 1.0 / (t + 2.0 / (t + 3.0 / (t + 4.0 / (t + 5.0 / t)))))
                }
            };
            let m_ratio_plus = mills_ratio(z_plus);
            let m_ratio_minus = mills_ratio(z_minus);
            let mills_diff = (m_ratio_plus - m_ratio_minus).max(1e-300);
            let hazard = (sigma_v * sigma_v * x0 / (sigma_0_squared * beta * mills_diff))
                .clamp(f64::MIN_POSITIVE, 1.0e300);
            let distance = ((posterior_mean_plus * m_ratio_plus
                - posterior_mean_minus * m_ratio_minus)
                / mills_diff)
                .clamp(0.0, 1.0e300);
            (hazard, distance)
        });
    let maturity = spec.bond_maturity_years;
    let survival_probability_to_maturity = (-duffie_lando_hazard * maturity).exp();
    let recovery_adjusted_survival_factor = (survival_probability_to_maturity
        + (1.0 - survival_probability_to_maturity) * spec.recovery_rate)
        .max(1e-300);
    let risky_zero_coupon_bond_price =
        (-spec.risk_free_rate * maturity).exp() * recovery_adjusted_survival_factor;
    let lgd_default_prob =
        (1.0 - spec.recovery_rate) * (-(-duffie_lando_hazard * maturity).exp_m1());
    let implied_credit_spread_bps = -10_000.0 / maturity * (-lgd_default_prob).ln_1p();
    let report = DuffieLandoImperfectInformationCreditReport {
        prior_log_distance_to_default_x0: x0,
        posterior_precision_std_beta: beta,
        posterior_mean_log_distance_plus: posterior_mean_plus,
        conditional_expected_distance_to_default,
        duffie_lando_hazard_rate_bps: 10_000.0 * duffie_lando_hazard,
        perfect_info_short_spread_bps: 0.0,
        survival_probability_to_maturity,
        risky_zero_coupon_bond_price,
        implied_credit_spread_bps,
    };
    let values = [
        report.prior_log_distance_to_default_x0,
        report.posterior_precision_std_beta,
        report.posterior_mean_log_distance_plus,
        report.conditional_expected_distance_to_default,
        report.duffie_lando_hazard_rate_bps,
        report.perfect_info_short_spread_bps,
        report.survival_probability_to_maturity,
        report.risky_zero_coupon_bond_price,
        report.implied_credit_spread_bps,
    ];
    if values.iter().any(|value| !value.is_finite())
        || report.prior_log_distance_to_default_x0 < f64::MIN_POSITIVE
        || report.posterior_precision_std_beta < f64::MIN_POSITIVE
        || report.duffie_lando_hazard_rate_bps < f64::MIN_POSITIVE
        || report.risky_zero_coupon_bond_price < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::InvalidInput(
            "Duffie-Lando imperfect-information credit result is nonrepresentable".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a single-name CDS payer or receiver option with front-end
/// protection, using a deterministic forward-hazard approximation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SingleNameCdsOptionSpec {
    pub notional: f64,
    pub option_expiry_years: f64,
    pub underlying_cds_maturity_years: f64,
    pub payment_frequency_per_year: usize,
    pub forward_par_cds_spread_bps: f64,
    pub strike_cds_spread_bps: f64,
    pub spread_volatility: f64,
    pub spot_hazard_rate_to_expiry: f64,
    pub risk_free_rate: f64,
    pub recovery_rate: f64,
}

/// CDS option values, front-end protection, and knockout put-call parity
/// diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SingleNameCdsOptionReport {
    pub survival_probability_to_option_expiry: f64,
    pub forward_implied_hazard_rate: f64,
    pub forward_risky_pv01_per_unit_notional: f64,
    pub knockout_payer_cds_option_pv: f64,
    pub knockout_receiver_cds_option_pv: f64,
    pub front_end_protection_pv: f64,
    pub payer_cds_option_with_fep_pv: f64,
    pub knockout_cds_option_put_call_parity_rhs: f64,
    pub knockout_cds_option_put_call_parity_residual: f64,
}

/// Price a payer/receiver single-name CDS option with front-end protection
/// under a Hull--White/Schonbucher-style forward-spread approximation.
pub fn evaluate_single_name_cds_payer_receiver_option_with_front_end_protection(
    spec: &SingleNameCdsOptionSpec,
) -> Result<SingleNameCdsOptionReport, InstrumentError> {
    let valid = spec.notional.is_finite()
        && spec.notional > 0.0
        && spec.option_expiry_years.is_finite()
        && spec.option_expiry_years > 0.0
        && spec.option_expiry_years <= 10.0
        && spec.underlying_cds_maturity_years.is_finite()
        && spec.underlying_cds_maturity_years > spec.option_expiry_years
        && spec.underlying_cds_maturity_years <= 30.0
        && matches!(spec.payment_frequency_per_year, 1 | 2 | 4 | 12)
        && spec.forward_par_cds_spread_bps.is_finite()
        && spec.forward_par_cds_spread_bps > 0.0
        && spec.forward_par_cds_spread_bps <= 5_000.0
        && spec.strike_cds_spread_bps.is_finite()
        && spec.strike_cds_spread_bps > 0.0
        && spec.strike_cds_spread_bps <= 5_000.0
        && spec.spread_volatility.is_finite()
        && spec.spread_volatility > 0.0
        && spec.spread_volatility <= 3.0
        && spec.spot_hazard_rate_to_expiry.is_finite()
        && spec.spot_hazard_rate_to_expiry > 0.0
        && spec.spot_hazard_rate_to_expiry <= 2.0
        && spec.risk_free_rate.is_finite()
        && (-0.02..=0.30).contains(&spec.risk_free_rate)
        && spec.recovery_rate.is_finite()
        && (0.0..0.95).contains(&spec.recovery_rate);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "single-name CDS option fields are outside their finite domains".into(),
        ));
    }

    let t_e = spec.option_expiry_years;
    let t_m = spec.underlying_cds_maturity_years;
    let tau_cds = t_m - t_e;
    let survival_probability_to_option_expiry = (-spec.spot_hazard_rate_to_expiry * t_e).exp();
    let s_f = spec.forward_par_cds_spread_bps * 1e-4;
    let k_s = spec.strike_cds_spread_bps * 1e-4;
    let forward_implied_hazard_rate = s_f / (1.0 - spec.recovery_rate);
    let number_of_periods =
        ((tau_cds * spec.payment_frequency_per_year as f64).round() as usize).max(1);
    let delta_t = tau_cds / number_of_periods as f64;
    let mut forward_risky_pv01_per_unit_notional = 0.0;
    for j in 1..=number_of_periods {
        let j_as_f64 = j as f64;
        let survival_at_payment = (-forward_implied_hazard_rate * j_as_f64 * delta_t).exp();
        let survival_at_previous_payment =
            (-forward_implied_hazard_rate * (j_as_f64 - 1.0) * delta_t).exp();
        let default_probability_in_period =
            survival_at_previous_payment * -(-forward_implied_hazard_rate * delta_t).exp_m1();
        forward_risky_pv01_per_unit_notional += delta_t
            * (-spec.risk_free_rate * (t_e + j_as_f64 * delta_t)).exp()
            * (survival_at_payment + 0.5 * default_probability_in_period);
    }
    // Q(0, T_e) is the survival probability to option expiry; the sum uses
    // conditional forward survival over the remaining CDS tenor.
    forward_risky_pv01_per_unit_notional *= survival_probability_to_option_expiry;
    if !forward_risky_pv01_per_unit_notional.is_finite()
        || forward_risky_pv01_per_unit_notional < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "single-name CDS option forward risky PV01 must be finite and normal-positive".into(),
        ));
    }

    let v = spec.spread_volatility * t_e.sqrt();
    let d1 = (brc_log_price_ratio(s_f, k_s) + 0.5 * v.powi(2)) / v;
    let d2 = d1 - v;
    let knockout_payer_cds_option_pv = spec.notional
        * forward_risky_pv01_per_unit_notional
        * (s_f * ql_math::norm_cdf(d1) - k_s * ql_math::norm_cdf(d2)).max(0.0);
    let knockout_receiver_cds_option_pv = spec.notional
        * forward_risky_pv01_per_unit_notional
        * (k_s * ql_math::norm_cdf(-d2) - s_f * ql_math::norm_cdf(-d1)).max(0.0);
    let front_end_protection_pv = spec.notional
        * (1.0 - spec.recovery_rate)
        * (-spec.risk_free_rate * t_e).exp()
        * -(-spec.spot_hazard_rate_to_expiry * t_e).exp_m1();
    let payer_cds_option_with_fep_pv = knockout_payer_cds_option_pv + front_end_protection_pv;
    let knockout_cds_option_put_call_parity_rhs =
        spec.notional * forward_risky_pv01_per_unit_notional * (s_f - k_s);
    let knockout_cds_option_put_call_parity_residual = ((knockout_payer_cds_option_pv
        - knockout_receiver_cds_option_pv)
        - knockout_cds_option_put_call_parity_rhs)
        .abs();
    let report = SingleNameCdsOptionReport {
        survival_probability_to_option_expiry,
        forward_implied_hazard_rate,
        forward_risky_pv01_per_unit_notional,
        knockout_payer_cds_option_pv,
        knockout_receiver_cds_option_pv,
        front_end_protection_pv,
        payer_cds_option_with_fep_pv,
        knockout_cds_option_put_call_parity_rhs,
        knockout_cds_option_put_call_parity_residual,
    };
    if [
        report.survival_probability_to_option_expiry,
        report.forward_implied_hazard_rate,
        report.forward_risky_pv01_per_unit_notional,
        report.knockout_payer_cds_option_pv,
        report.knockout_receiver_cds_option_pv,
        report.front_end_protection_pv,
        report.payer_cds_option_with_fep_pv,
        report.knockout_cds_option_put_call_parity_rhs,
        report.knockout_cds_option_put_call_parity_residual,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::Valuation(
            "single-name CDS option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JarrowLandoTurnbullRatingTransitionSpec {
    pub initial_rating_state_index: usize,
    pub horizon_years: usize,
    pub risk_free_rate: f64,
    pub recovery_rate: f64,
    pub risk_neutral_hazard_multiplier: f64,
    pub one_year_empirical_transition_matrix: [[f64; 4]; 4],
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct JarrowLandoTurnbullRatingTransitionReport {
    pub horizon_state_distribution: [f64; 4],
    pub cumulative_default_probability: f64,
    pub survival_probability_to_horizon: f64,
    pub cumulative_downgrade_or_default_probability: f64,
    pub risky_zero_coupon_bond_price_per_unit: f64,
    pub jlt_zero_coupon_credit_spread_bps: f64,
}

pub fn evaluate_jarrow_lando_turnbull_markov_credit_spread_term_structure(
    spec: &JarrowLandoTurnbullRatingTransitionSpec,
) -> Result<JarrowLandoTurnbullRatingTransitionReport, InstrumentError> {
    let matrix_entries_valid = spec.one_year_empirical_transition_matrix.iter().all(|row| {
        row.iter()
            .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
    });
    let matrix_rows_valid = spec
        .one_year_empirical_transition_matrix
        .iter()
        .all(|row| (row.iter().sum::<f64>() - 1.0).abs() <= 1e-6);
    let default_row_absorbing =
        (spec.one_year_empirical_transition_matrix[3][3] - 1.0).abs() <= 1e-9;
    let non_default_hazard_rows_valid = (0..3).all(|row_index| {
        let off_diagonal_sum =
            1.0 - spec.one_year_empirical_transition_matrix[row_index][row_index];
        off_diagonal_sum * spec.risk_neutral_hazard_multiplier < 1.0
    });
    let valid = spec.initial_rating_state_index < 3
        && (1..=30).contains(&spec.horizon_years)
        && spec.risk_free_rate.is_finite()
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && spec.recovery_rate.is_finite()
        && (0.0..0.95).contains(&spec.recovery_rate)
        && spec.risk_neutral_hazard_multiplier.is_finite()
        && (0.5..=5.0).contains(&spec.risk_neutral_hazard_multiplier)
        && matrix_entries_valid
        && matrix_rows_valid
        && default_row_absorbing
        && non_default_hazard_rows_valid;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Jarrow--Lando--Turnbull rating transition input is invalid".into(),
        ));
    }

    let mut q_mat = [[0.0_f64; 4]; 4];
    let mut row = 0;
    while row < 3 {
        let mut off_diagonal_sum = 0.0;
        let mut column = 0;
        while column < 4 {
            if column != row {
                q_mat[row][column] = spec.one_year_empirical_transition_matrix[row][column]
                    * spec.risk_neutral_hazard_multiplier;
                off_diagonal_sum += q_mat[row][column];
            }
            column += 1;
        }
        q_mat[row][row] = 1.0 - off_diagonal_sum;
        row += 1;
    }
    q_mat[3] = [0.0, 0.0, 0.0, 1.0];

    let mut q_t = [[0.0_f64; 4]; 4];
    let mut diagonal = 0;
    while diagonal < 4 {
        q_t[diagonal][diagonal] = 1.0;
        diagonal += 1;
    }
    let mut step = 0;
    while step < spec.horizon_years {
        let mut next = [[0.0_f64; 4]; 4];
        let mut i = 0;
        while i < 4 {
            let mut j = 0;
            while j < 4 {
                let mut k = 0;
                while k < 4 {
                    next[i][j] += q_t[i][k] * q_mat[k][j];
                    k += 1;
                }
                j += 1;
            }
            i += 1;
        }
        q_t = next;
        step += 1;
    }

    let horizon_state_distribution = q_t[spec.initial_rating_state_index];
    let cumulative_default_probability = horizon_state_distribution[3].clamp(0.0, 1.0);
    let survival_probability_to_horizon = (1.0 - cumulative_default_probability).clamp(0.0, 1.0);
    let cumulative_downgrade_or_default_probability = ((spec.initial_rating_state_index + 1)..4)
        .map(|column| horizon_state_distribution[column])
        .sum::<f64>()
        .clamp(0.0, 1.0);
    let t_f64 = spec.horizon_years as f64;
    let expected_payoff_factor = (survival_probability_to_horizon
        + spec.recovery_rate * cumulative_default_probability)
        .max(1e-12);
    let risky_zero_coupon_bond_price_per_unit =
        (-spec.risk_free_rate * t_f64).exp() * expected_payoff_factor;
    let jlt_zero_coupon_credit_spread_bps =
        (-(-cumulative_default_probability * (1.0 - spec.recovery_rate)).ln_1p() / t_f64)
            * 10_000.0;

    let report = JarrowLandoTurnbullRatingTransitionReport {
        horizon_state_distribution,
        cumulative_default_probability,
        survival_probability_to_horizon,
        cumulative_downgrade_or_default_probability,
        risky_zero_coupon_bond_price_per_unit,
        jlt_zero_coupon_credit_spread_bps,
    };
    let numeric_fields = [
        report.horizon_state_distribution[0],
        report.horizon_state_distribution[1],
        report.horizon_state_distribution[2],
        report.horizon_state_distribution[3],
        report.cumulative_default_probability,
        report.survival_probability_to_horizon,
        report.cumulative_downgrade_or_default_probability,
        report.risky_zero_coupon_bond_price_per_unit,
        report.jlt_zero_coupon_credit_spread_bps,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.risky_zero_coupon_bond_price_per_unit < f64::MIN_POSITIVE
        || report.survival_probability_to_horizon < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Jarrow--Lando--Turnbull rating transition result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HjmTwoFactorNoArbitrageDriftSpec {
    pub maturity_tenor_years: f64,
    pub initial_instantaneous_forward_rate: f64,
    pub parallel_factor_volatility_sigma1: f64,
    pub exponential_factor_volatility_sigma2: f64,
    pub mean_reversion_speed_kappa: f64,
    pub factor_correlation_rho: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HjmTwoFactorNoArbitrageDriftReport {
    pub factor1_integrated_bond_volatility: f64,
    pub factor2_integrated_bond_volatility: f64,
    pub instantaneous_zero_coupon_bond_volatility: f64,
    pub hjm_no_arbitrage_forward_rate_drift: f64,
    pub integrated_forward_to_short_rate_convexity_bias: f64,
    pub risk_neutral_expected_future_short_rate: f64,
}

pub fn evaluate_heath_jarrow_morton_two_factor_no_arbitrage_drift_and_bond_volatility(
    spec: &HjmTwoFactorNoArbitrageDriftSpec,
) -> Result<HjmTwoFactorNoArbitrageDriftReport, InstrumentError> {
    let valid = spec.maturity_tenor_years.is_finite()
        && spec.initial_instantaneous_forward_rate.is_finite()
        && spec.parallel_factor_volatility_sigma1.is_finite()
        && spec.exponential_factor_volatility_sigma2.is_finite()
        && spec.mean_reversion_speed_kappa.is_finite()
        && spec.factor_correlation_rho.is_finite()
        && spec.maturity_tenor_years > 0.0
        && spec.maturity_tenor_years <= 50.0
        && (-0.02..=0.25).contains(&spec.initial_instantaneous_forward_rate)
        && spec.parallel_factor_volatility_sigma1 > 0.0
        && spec.parallel_factor_volatility_sigma1 <= 0.10
        && spec.exponential_factor_volatility_sigma2 >= 0.0
        && spec.exponential_factor_volatility_sigma2 <= 0.10
        && spec.mean_reversion_speed_kappa > 0.01
        && spec.mean_reversion_speed_kappa <= 5.0
        && (-0.99..=0.99).contains(&spec.factor_correlation_rho);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Heath--Jarrow--Morton two-factor input is invalid".into(),
        ));
    }

    let tau = spec.maturity_tenor_years;
    let s1 = spec.parallel_factor_volatility_sigma1;
    let s2 = spec.exponential_factor_volatility_sigma2;
    let k = spec.mean_reversion_speed_kappa;
    let rho = spec.factor_correlation_rho;
    let exp_kt = (-k * tau).exp();
    let factor1_integrated_bond_volatility = s1 * tau;
    let factor2_integrated_bond_volatility = -s2 * (-k * tau).exp_m1() / k;
    let bond_var = factor1_integrated_bond_volatility.powi(2)
        + factor2_integrated_bond_volatility.powi(2)
        + 2.0 * rho * factor1_integrated_bond_volatility * factor2_integrated_bond_volatility;
    let instantaneous_zero_coupon_bond_volatility = bond_var.max(0.0).sqrt();
    let hjm_no_arbitrage_forward_rate_drift = s1 * factor1_integrated_bond_volatility
        + (s2 * exp_kt) * factor2_integrated_bond_volatility
        + rho
            * (s1 * factor2_integrated_bond_volatility
                + (s2 * exp_kt) * factor1_integrated_bond_volatility);

    let quadrature_steps = 64_usize;
    let quadrature_step = tau / quadrature_steps as f64;
    let mut integrated_forward_to_short_rate_convexity_bias = 0.0;
    let mut step = 0;
    while step < quadrature_steps {
        let u = (step as f64 + 0.5) * quadrature_step;
        let factor1_u = s1 * u;
        let factor2_u = -s2 * (-k * u).exp_m1() / k;
        let bond_var_u = factor1_u.powi(2) + factor2_u.powi(2) + 2.0 * rho * factor1_u * factor2_u;
        integrated_forward_to_short_rate_convexity_bias += 0.5 * bond_var_u * quadrature_step;
        step += 1;
    }
    let risk_neutral_expected_future_short_rate =
        spec.initial_instantaneous_forward_rate - integrated_forward_to_short_rate_convexity_bias;

    let report = HjmTwoFactorNoArbitrageDriftReport {
        factor1_integrated_bond_volatility,
        factor2_integrated_bond_volatility,
        instantaneous_zero_coupon_bond_volatility,
        hjm_no_arbitrage_forward_rate_drift,
        integrated_forward_to_short_rate_convexity_bias,
        risk_neutral_expected_future_short_rate,
    };
    let numeric_fields = [
        report.factor1_integrated_bond_volatility,
        report.factor2_integrated_bond_volatility,
        report.instantaneous_zero_coupon_bond_volatility,
        report.hjm_no_arbitrage_forward_rate_drift,
        report.integrated_forward_to_short_rate_convexity_bias,
        report.risk_neutral_expected_future_short_rate,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.factor1_integrated_bond_volatility < f64::MIN_POSITIVE
        || report.instantaneous_zero_coupon_bond_volatility < f64::MIN_POSITIVE
        || report.integrated_forward_to_short_rate_convexity_bias < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Heath--Jarrow--Morton two-factor result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DuffieSingletonRecoveryComparisonSpec {
    pub par_value: f64,
    pub annual_coupon_rate: f64,
    pub payment_frequency_per_year: usize,
    pub maturity_years: f64,
    pub flat_risk_free_rate_cc: f64,
    pub flat_hazard_rate_cc: f64,
    pub recovery_fraction: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DuffieSingletonRecoveryComparisonReport {
    pub default_free_treasury_price: f64,
    pub duffie_singleton_rmv_spread_cc: f64,
    pub rmv_bond_price: f64,
    pub rt_bond_price: f64,
    pub rfv_bond_price: f64,
    pub rmv_minus_rfv_price_basis: f64,
    pub rt_minus_rfv_price_basis: f64,
    pub rfv_implied_credit_spread_cc: f64,
    pub cumulative_survival_probability_to_maturity: f64,
}

pub fn evaluate_duffie_singleton_rmv_vs_rt_and_rfv_risky_bond(
    spec: &DuffieSingletonRecoveryComparisonSpec,
) -> Result<DuffieSingletonRecoveryComparisonReport, InstrumentError> {
    let total_periods_f = spec.maturity_years * spec.payment_frequency_per_year as f64;
    let valid = spec.par_value.is_finite()
        && spec.annual_coupon_rate.is_finite()
        && spec.maturity_years.is_finite()
        && spec.flat_risk_free_rate_cc.is_finite()
        && spec.flat_hazard_rate_cc.is_finite()
        && spec.recovery_fraction.is_finite()
        && spec.par_value > 0.0
        && spec.par_value <= 1_000_000.0
        && (0.0..=0.25).contains(&spec.annual_coupon_rate)
        && matches!(spec.payment_frequency_per_year, 1 | 2 | 4)
        && (0.25..=30.0).contains(&spec.maturity_years)
        && (-0.02..=0.20).contains(&spec.flat_risk_free_rate_cc)
        && (0.0005..=0.50).contains(&spec.flat_hazard_rate_cc)
        && (0.0..=0.95).contains(&spec.recovery_fraction)
        && total_periods_f.is_finite()
        && (total_periods_f - total_periods_f.round()).abs() < 1e-9
        && total_periods_f.round() >= 1.0;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Duffie-Singleton recovery comparison input is invalid".into(),
        ));
    }

    let n_periods = total_periods_f.round() as usize;
    let dt = 1.0 / spec.payment_frequency_per_year as f64;
    let coupon_cf = spec.par_value * spec.annual_coupon_rate * dt;
    let lgd = 1.0 - spec.recovery_fraction;
    let duffie_singleton_rmv_spread_cc = spec.flat_hazard_rate_cc * lgd;
    let mut default_free_treasury_price = 0.0;
    let mut rmv_bond_price = 0.0;
    let mut rt_bond_price = 0.0;
    let mut rfv_bond_price = 0.0;
    for k in 1..=n_periods {
        let t_k = k as f64 * dt;
        let t_prev = (k - 1) as f64 * dt;
        let promised_cf = if k == n_periods {
            coupon_cf + spec.par_value
        } else {
            coupon_cf
        };
        let df_rf = (-spec.flat_risk_free_rate_cc * t_k).exp();
        let surv_k = (-spec.flat_hazard_rate_cc * t_k).exp();
        let surv_prev = (-spec.flat_hazard_rate_cc * t_prev).exp();
        let default_prob_k = -surv_prev * (-spec.flat_hazard_rate_cc * dt).exp_m1();
        default_free_treasury_price += promised_cf * df_rf;
        rmv_bond_price += promised_cf
            * (-(spec.flat_risk_free_rate_cc + duffie_singleton_rmv_spread_cc) * t_k).exp();
        rt_bond_price += promised_cf
            * df_rf
            * (surv_k + spec.recovery_fraction * -(-spec.flat_hazard_rate_cc * t_k).exp_m1());
        rfv_bond_price += promised_cf * df_rf * surv_k
            + (spec.recovery_fraction * spec.par_value) * df_rf * default_prob_k;
    }
    if [
        default_free_treasury_price,
        rmv_bond_price,
        rt_bond_price,
        rfv_bond_price,
    ]
    .iter()
    .any(|price| !price.is_finite() || *price < f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::Valuation(
            "Duffie-Singleton recovery comparison prices are not finite normal-positive".into(),
        ));
    }
    let rmv_minus_rfv_price_basis = rmv_bond_price - rfv_bond_price;
    let rt_minus_rfv_price_basis = rt_bond_price - rfv_bond_price;
    let cumulative_survival_probability_to_maturity =
        (-spec.flat_hazard_rate_cc * spec.maturity_years).exp();

    let target_price = rfv_bond_price;
    let mut low = 0.0;
    let mut high = 1.0;
    for _ in 0..60 {
        let mid = 0.5 * (low + high);
        let mut price_mid = 0.0;
        for k in 1..=n_periods {
            let t_k = k as f64 * dt;
            let promised_cf = if k == n_periods {
                coupon_cf + spec.par_value
            } else {
                coupon_cf
            };
            price_mid += promised_cf * (-(spec.flat_risk_free_rate_cc + mid) * t_k).exp();
        }
        if price_mid > target_price {
            low = mid;
        } else {
            high = mid;
        }
    }
    let rfv_implied_credit_spread_cc = 0.5 * (low + high);

    let report = DuffieSingletonRecoveryComparisonReport {
        default_free_treasury_price,
        duffie_singleton_rmv_spread_cc,
        rmv_bond_price,
        rt_bond_price,
        rfv_bond_price,
        rmv_minus_rfv_price_basis,
        rt_minus_rfv_price_basis,
        rfv_implied_credit_spread_cc,
        cumulative_survival_probability_to_maturity,
    };
    let numeric_fields = [
        report.default_free_treasury_price,
        report.duffie_singleton_rmv_spread_cc,
        report.rmv_bond_price,
        report.rt_bond_price,
        report.rfv_bond_price,
        report.rmv_minus_rfv_price_basis,
        report.rt_minus_rfv_price_basis,
        report.rfv_implied_credit_spread_cc,
        report.cumulative_survival_probability_to_maturity,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.default_free_treasury_price < f64::MIN_POSITIVE
        || report.rmv_bond_price < f64::MIN_POSITIVE
        || report.rt_bond_price < f64::MIN_POSITIVE
        || report.rfv_bond_price < f64::MIN_POSITIVE
        || report.cumulative_survival_probability_to_maturity < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Duffie-Singleton recovery comparison result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CoxIngersollRossBondAndOptionSpec {
    pub initial_short_rate_r0: f64,
    pub mean_reversion_speed_kappa: f64,
    pub long_run_mean_rate_theta: f64,
    pub sqrt_volatility_sigma: f64,
    pub option_expiry_years_t0: f64,
    pub bond_maturity_years_t1: f64,
    pub strike_price_k: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CoxIngersollRossBondAndOptionReport {
    pub feller_ratio_2kappa_theta_over_sigma2: f64,
    pub is_feller_strictly_positive_satisfied: bool,
    pub zcb_price_to_option_expiry_p0_t0: f64,
    pub zcb_price_to_bond_maturity_p0_t1: f64,
    pub spot_yield_to_maturity_t1: f64,
    pub forward_bond_price_at_t0: f64,
    pub critical_short_rate_r_star: f64,
    pub cir_zcb_call_price: f64,
    pub cir_zcb_put_price: f64,
}

fn ncx2_sankaran_cdf(x: f64, df: f64, nonc: f64) -> f64 {
    if nonc <= 1000.0 {
        return noncentral_chi_square_cdf(x, df, nonc);
    }
    let k_sum = df + nonc;
    let h = 1.0 - (2.0 / 3.0) * k_sum * (df + 3.0 * nonc) / (df + 2.0 * nonc).powi(2);
    let p = (df + 2.0 * nonc) / k_sum.powi(2);
    let m = (h - 1.0) * (1.0 - 3.0 * h);
    let z = ((x / k_sum).powf(h) - (1.0 + h * p * (h - 1.0 - 0.5 * (2.0 - h) * m * p)))
        / (h * (2.0 * p).sqrt() * (1.0 + 0.5 * m * p));
    ql_math::norm_cdf(z)
}

pub fn evaluate_cox_ingersoll_ross_affine_bond_and_option(
    spec: &CoxIngersollRossBondAndOptionSpec,
) -> Result<CoxIngersollRossBondAndOptionReport, InstrumentError> {
    let valid = spec.initial_short_rate_r0.is_finite()
        && spec.mean_reversion_speed_kappa.is_finite()
        && spec.long_run_mean_rate_theta.is_finite()
        && spec.sqrt_volatility_sigma.is_finite()
        && spec.option_expiry_years_t0.is_finite()
        && spec.bond_maturity_years_t1.is_finite()
        && spec.strike_price_k.is_finite()
        && (0.0005..=0.25).contains(&spec.initial_short_rate_r0)
        && (0.01..=5.0).contains(&spec.mean_reversion_speed_kappa)
        && (0.001..=0.25).contains(&spec.long_run_mean_rate_theta)
        && (0.005..=0.50).contains(&spec.sqrt_volatility_sigma)
        && (0.10..=10.0).contains(&spec.option_expiry_years_t0)
        && spec.bond_maturity_years_t1 > spec.option_expiry_years_t0 + 0.05
        && spec.bond_maturity_years_t1 <= 30.0
        && (0.05..=0.999).contains(&spec.strike_price_k);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Cox-Ingersoll-Ross affine bond and option input is invalid".into(),
        ));
    }

    let kappa = spec.mean_reversion_speed_kappa;
    let theta = spec.long_run_mean_rate_theta;
    let sigma = spec.sqrt_volatility_sigma;
    let sigma2 = sigma * sigma;
    let gamma = (kappa * kappa + 2.0 * sigma2).sqrt();
    let cir_ln_a_and_b = |tau: f64| -> (f64, f64) {
        let exp_g_minus_one = (gamma * tau).exp_m1();
        let denom = (gamma + kappa) * exp_g_minus_one + 2.0 * gamma;
        let b_tau = 2.0 * exp_g_minus_one / denom;
        let ln_a_tau = (2.0 * kappa * theta / sigma2)
            * ((2.0 * gamma / denom).ln() + 0.5 * (kappa + gamma) * tau);
        (ln_a_tau, b_tau)
    };
    let (ln_a_t0, b_t0) = cir_ln_a_and_b(spec.option_expiry_years_t0);
    let (ln_a_t1, b_t1) = cir_ln_a_and_b(spec.bond_maturity_years_t1);
    let tau_rem = spec.bond_maturity_years_t1 - spec.option_expiry_years_t0;
    let (ln_a_rem, b_rem) = cir_ln_a_and_b(tau_rem);
    if spec.strike_price_k.ln() >= ln_a_rem {
        return Err(InstrumentError::InvalidRequest(
            "CIR strike price exceeds maximum attainable bond price A(T1-T0)".into(),
        ));
    }

    let zcb_price_to_option_expiry_p0_t0 = (ln_a_t0 - b_t0 * spec.initial_short_rate_r0).exp();
    let zcb_price_to_bond_maturity_p0_t1 = (ln_a_t1 - b_t1 * spec.initial_short_rate_r0).exp();
    let spot_yield_to_maturity_t1 =
        -zcb_price_to_bond_maturity_p0_t1.ln() / spec.bond_maturity_years_t1;
    let forward_bond_price_at_t0 =
        zcb_price_to_bond_maturity_p0_t1 / zcb_price_to_option_expiry_p0_t0;
    let critical_short_rate_r_star = (ln_a_rem - spec.strike_price_k.ln()) / b_rem;
    let feller_ratio_2kappa_theta_over_sigma2 = 2.0 * kappa * theta / sigma2;
    let is_feller_strictly_positive_satisfied = feller_ratio_2kappa_theta_over_sigma2 >= 1.0;

    let exp_gt0 = (gamma * spec.option_expiry_years_t0).exp();
    let rho = 2.0 * gamma / (sigma2 * (gamma * spec.option_expiry_years_t0).exp_m1());
    let psi = (kappa + gamma) / sigma2;
    let df_nu = 4.0 * kappa * theta / sigma2;
    let x1 = 2.0 * critical_short_rate_r_star * (rho + psi + b_rem);
    let nonc1 = 2.0 * rho * rho * spec.initial_short_rate_r0 * exp_gt0 / (rho + psi + b_rem);
    let x2 = 2.0 * critical_short_rate_r_star * (rho + psi);
    let nonc2 = 2.0 * rho * rho * spec.initial_short_rate_r0 * exp_gt0 / (rho + psi);
    let chi1 = ncx2_sankaran_cdf(x1, df_nu, nonc1);
    let chi2 = ncx2_sankaran_cdf(x2, df_nu, nonc2);
    let forward_intrinsic =
        zcb_price_to_bond_maturity_p0_t1 - spec.strike_price_k * zcb_price_to_option_expiry_p0_t0;
    let cir_zcb_call_price = (zcb_price_to_bond_maturity_p0_t1 * chi1
        - spec.strike_price_k * zcb_price_to_option_expiry_p0_t0 * chi2)
        .max(forward_intrinsic.max(0.0));
    let cir_zcb_put_price = (cir_zcb_call_price - forward_intrinsic).max(0.0);
    let report = CoxIngersollRossBondAndOptionReport {
        feller_ratio_2kappa_theta_over_sigma2,
        is_feller_strictly_positive_satisfied,
        zcb_price_to_option_expiry_p0_t0,
        zcb_price_to_bond_maturity_p0_t1,
        spot_yield_to_maturity_t1,
        forward_bond_price_at_t0,
        critical_short_rate_r_star,
        cir_zcb_call_price,
        cir_zcb_put_price,
    };
    let numeric_fields = [
        report.feller_ratio_2kappa_theta_over_sigma2,
        report.zcb_price_to_option_expiry_p0_t0,
        report.zcb_price_to_bond_maturity_p0_t1,
        report.spot_yield_to_maturity_t1,
        report.forward_bond_price_at_t0,
        report.critical_short_rate_r_star,
        report.cir_zcb_call_price,
        report.cir_zcb_put_price,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.feller_ratio_2kappa_theta_over_sigma2 < f64::MIN_POSITIVE
        || report.zcb_price_to_option_expiry_p0_t0 < f64::MIN_POSITIVE
        || report.zcb_price_to_bond_maturity_p0_t1 < f64::MIN_POSITIVE
        || report.spot_yield_to_maturity_t1 < f64::MIN_POSITIVE
        || report.forward_bond_price_at_t0 < f64::MIN_POSITIVE
        || report.critical_short_rate_r_star < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Cox-Ingersoll-Ross affine bond and option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LongstaffSchwartzTwoFactorCurveSpec {
    pub initial_short_rate_r0: f64,
    pub initial_short_rate_variance_v0: f64,
    pub factor1_kappa: f64,
    pub factor1_theta: f64,
    pub factor1_sigma: f64,
    pub factor2_kappa: f64,
    pub factor2_theta: f64,
    pub factor2_sigma: f64,
    pub maturity_years: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LongstaffSchwartzTwoFactorCurveReport {
    pub implied_state_x0: f64,
    pub implied_state_y0: f64,
    pub factor1_loading_b1: f64,
    pub factor2_loading_b2: f64,
    pub zero_coupon_bond_price: f64,
    pub continuously_compounded_spot_yield: f64,
    pub instantaneous_bond_return_volatility: f64,
    pub yield_sensitivity_to_short_rate_dr: f64,
    pub yield_sensitivity_to_variance_dv: f64,
}

fn cir_factor_a_b(kappa: f64, theta: f64, sigma2: f64, tau: f64) -> (f64, f64) {
    let gamma = (kappa * kappa + 2.0 * sigma2).sqrt();
    let exp_g_minus_one = (gamma * tau).exp_m1();
    let denom = (gamma + kappa) * exp_g_minus_one + 2.0 * gamma;
    let b_tau = 2.0 * exp_g_minus_one / denom;
    let a_tau = (2.0 * gamma * ((kappa + gamma) * 0.5 * tau).exp() / denom)
        .powf(2.0 * kappa * theta / sigma2);
    (a_tau, b_tau)
}

pub fn evaluate_longstaff_schwartz_two_factor_stochastic_vol_yield_curve(
    spec: &LongstaffSchwartzTwoFactorCurveSpec,
) -> Result<LongstaffSchwartzTwoFactorCurveReport, InstrumentError> {
    let valid = spec.initial_short_rate_r0.is_finite()
        && spec.initial_short_rate_variance_v0.is_finite()
        && spec.factor1_kappa.is_finite()
        && spec.factor1_theta.is_finite()
        && spec.factor1_sigma.is_finite()
        && spec.factor2_kappa.is_finite()
        && spec.factor2_theta.is_finite()
        && spec.factor2_sigma.is_finite()
        && spec.maturity_years.is_finite()
        && (0.002..=0.20).contains(&spec.initial_short_rate_r0)
        && spec.initial_short_rate_variance_v0 > 0.0
        && (0.01..=5.0).contains(&spec.factor1_kappa)
        && (0.0005..=0.15).contains(&spec.factor1_theta)
        && (0.01..=0.40).contains(&spec.factor1_sigma)
        && (0.01..=5.0).contains(&spec.factor2_kappa)
        && (0.0005..=0.15).contains(&spec.factor2_theta)
        && (0.01..=0.60).contains(&spec.factor2_sigma)
        && (spec.factor2_sigma - spec.factor1_sigma).abs() >= 0.01
        && (0.25..=30.0).contains(&spec.maturity_years);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Longstaff-Schwartz two-factor curve input is invalid".into(),
        ));
    }

    let s1_sq = spec.factor1_sigma.powi(2);
    let s2_sq = spec.factor2_sigma.powi(2);
    let denominator = s2_sq - s1_sq;
    let implied_state_x0 =
        (s2_sq * spec.initial_short_rate_r0 - spec.initial_short_rate_variance_v0) / denominator;
    let implied_state_y0 =
        (spec.initial_short_rate_variance_v0 - s1_sq * spec.initial_short_rate_r0) / denominator;
    if !(implied_state_x0 > 1e-8 && implied_state_y0 > 1e-8) {
        return Err(InstrumentError::InvalidRequest(
            "Longstaff-Schwartz two-factor curve input is invalid".into(),
        ));
    }

    let (a1, factor1_loading_b1) = cir_factor_a_b(
        spec.factor1_kappa,
        spec.factor1_theta,
        s1_sq,
        spec.maturity_years,
    );
    let (a2, factor2_loading_b2) = cir_factor_a_b(
        spec.factor2_kappa,
        spec.factor2_theta,
        s2_sq,
        spec.maturity_years,
    );
    let zero_coupon_bond_price = a1
        * a2
        * (-factor1_loading_b1 * implied_state_x0 - factor2_loading_b2 * implied_state_y0).exp();
    if !zero_coupon_bond_price.is_finite() || zero_coupon_bond_price < f64::MIN_POSITIVE {
        return Err(InstrumentError::Valuation(
            "Longstaff-Schwartz two-factor curve result is non-finite".into(),
        ));
    }
    let continuously_compounded_spot_yield = -zero_coupon_bond_price.ln() / spec.maturity_years;
    let instantaneous_bond_return_volatility =
        (factor1_loading_b1.powi(2) * s1_sq * implied_state_x0
            + factor2_loading_b2.powi(2) * s2_sq * implied_state_y0)
            .sqrt();
    let yield_sensitivity_to_short_rate_dr = (factor1_loading_b1 * s2_sq
        - factor2_loading_b2 * s1_sq)
        / (denominator * spec.maturity_years);
    let yield_sensitivity_to_variance_dv =
        (factor2_loading_b2 - factor1_loading_b1) / (denominator * spec.maturity_years);

    let report = LongstaffSchwartzTwoFactorCurveReport {
        implied_state_x0,
        implied_state_y0,
        factor1_loading_b1,
        factor2_loading_b2,
        zero_coupon_bond_price,
        continuously_compounded_spot_yield,
        instantaneous_bond_return_volatility,
        yield_sensitivity_to_short_rate_dr,
        yield_sensitivity_to_variance_dv,
    };
    let numeric_fields = [
        report.implied_state_x0,
        report.implied_state_y0,
        report.factor1_loading_b1,
        report.factor2_loading_b2,
        report.zero_coupon_bond_price,
        report.continuously_compounded_spot_yield,
        report.instantaneous_bond_return_volatility,
        report.yield_sensitivity_to_short_rate_dr,
        report.yield_sensitivity_to_variance_dv,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.implied_state_x0 < f64::MIN_POSITIVE
        || report.implied_state_y0 < f64::MIN_POSITIVE
        || report.factor1_loading_b1 < f64::MIN_POSITIVE
        || report.factor2_loading_b2 < f64::MIN_POSITIVE
        || report.zero_coupon_bond_price < f64::MIN_POSITIVE
        || report.continuously_compounded_spot_yield < f64::MIN_POSITIVE
        || report.instantaneous_bond_return_volatility < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Longstaff-Schwartz two-factor curve result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LelandEndogenousCapitalStructureSpec {
    pub unlevered_asset_value_v: f64,
    pub annual_debt_coupon_c: f64,
    pub risk_free_rate_r: f64,
    pub asset_volatility_sigma: f64,
    pub corporate_tax_rate_tau: f64,
    pub bankruptcy_cost_fraction_alpha: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LelandEndogenousCapitalStructureReport {
    pub characteristic_exponent_x: f64,
    pub endogenous_default_boundary_vb: f64,
    pub arrow_debreu_default_claim_pv: f64,
    pub risky_debt_value: f64,
    pub tax_shield_present_value: f64,
    pub bankruptcy_cost_present_value: f64,
    pub total_levered_firm_value: f64,
    pub equity_market_value: f64,
    pub implied_credit_spread_cc: f64,
    pub optimal_firm_value_maximizing_coupon_c_star: f64,
}

pub fn evaluate_leland_endogenous_default_and_optimal_capital_structure(
    spec: &LelandEndogenousCapitalStructureSpec,
) -> Result<LelandEndogenousCapitalStructureReport, InstrumentError> {
    let valid = [
        spec.unlevered_asset_value_v,
        spec.annual_debt_coupon_c,
        spec.risk_free_rate_r,
        spec.asset_volatility_sigma,
        spec.corporate_tax_rate_tau,
        spec.bankruptcy_cost_fraction_alpha,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (10.0..=1_000_000.0).contains(&spec.unlevered_asset_value_v)
        && (0.1..=100_000.0).contains(&spec.annual_debt_coupon_c)
        && (0.005..=0.25).contains(&spec.risk_free_rate_r)
        && (0.05..=1.20).contains(&spec.asset_volatility_sigma)
        && (0.05..=0.60).contains(&spec.corporate_tax_rate_tau)
        && (0.01..=0.95).contains(&spec.bankruptcy_cost_fraction_alpha);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Leland endogenous capital structure input is invalid".into(),
        ));
    }

    let characteristic_exponent_x =
        2.0 * spec.risk_free_rate_r / spec.asset_volatility_sigma.powi(2);
    let endogenous_default_boundary_vb =
        ((1.0 - spec.corporate_tax_rate_tau) * spec.annual_debt_coupon_c / spec.risk_free_rate_r)
            * (characteristic_exponent_x / (characteristic_exponent_x + 1.0));
    if spec.unlevered_asset_value_v <= endogenous_default_boundary_vb * 1.02 {
        return Err(InstrumentError::InvalidRequest(
            "Leland endogenous capital structure input is invalid".into(),
        ));
    }

    let arrow_debreu_default_claim_pv = (-characteristic_exponent_x
        * brc_log_price_ratio(spec.unlevered_asset_value_v, endogenous_default_boundary_vb))
    .exp();
    let default_free_perpetuity = spec.annual_debt_coupon_c / spec.risk_free_rate_r;
    let risky_debt_value = default_free_perpetuity * (1.0 - arrow_debreu_default_claim_pv)
        + (1.0 - spec.bankruptcy_cost_fraction_alpha)
            * endogenous_default_boundary_vb
            * arrow_debreu_default_claim_pv;
    let tax_shield_present_value = spec.corporate_tax_rate_tau
        * default_free_perpetuity
        * (1.0 - arrow_debreu_default_claim_pv);
    let bankruptcy_cost_present_value = spec.bankruptcy_cost_fraction_alpha
        * endogenous_default_boundary_vb
        * arrow_debreu_default_claim_pv;
    let total_levered_firm_value =
        spec.unlevered_asset_value_v + tax_shield_present_value - bankruptcy_cost_present_value;
    let equity_market_value = total_levered_firm_value - risky_debt_value;
    let implied_debt_yield = spec.annual_debt_coupon_c / risky_debt_value;
    let implied_credit_spread_cc = (implied_debt_yield - spec.risk_free_rate_r).max(0.0);
    let h_factor = 1.0
        + characteristic_exponent_x
        + characteristic_exponent_x
            * (1.0 - spec.corporate_tax_rate_tau
                + spec.bankruptcy_cost_fraction_alpha * spec.corporate_tax_rate_tau)
            / spec.corporate_tax_rate_tau;
    let optimal_firm_value_maximizing_coupon_c_star = spec.unlevered_asset_value_v
        * (spec.risk_free_rate_r / (1.0 - spec.corporate_tax_rate_tau))
        * ((characteristic_exponent_x + 1.0) / characteristic_exponent_x)
        * h_factor.powf(-1.0 / characteristic_exponent_x);
    let report = LelandEndogenousCapitalStructureReport {
        characteristic_exponent_x,
        endogenous_default_boundary_vb,
        arrow_debreu_default_claim_pv,
        risky_debt_value,
        tax_shield_present_value,
        bankruptcy_cost_present_value,
        total_levered_firm_value,
        equity_market_value,
        implied_credit_spread_cc,
        optimal_firm_value_maximizing_coupon_c_star,
    };
    let numeric_fields = [
        report.characteristic_exponent_x,
        report.endogenous_default_boundary_vb,
        report.arrow_debreu_default_claim_pv,
        report.risky_debt_value,
        report.tax_shield_present_value,
        report.bankruptcy_cost_present_value,
        report.total_levered_firm_value,
        report.equity_market_value,
        report.implied_credit_spread_cc,
        report.optimal_firm_value_maximizing_coupon_c_star,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.endogenous_default_boundary_vb < f64::MIN_POSITIVE
        || report.risky_debt_value < f64::MIN_POSITIVE
        || report.total_levered_firm_value < f64::MIN_POSITIVE
        || report.equity_market_value < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Leland endogenous capital structure result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VasicekGaussianBondAndOptionSpec {
    pub initial_short_rate: f64,
    pub mean_reversion_speed_kappa: f64,
    pub long_run_mean_rate_theta: f64,
    pub short_rate_volatility_sigma: f64,
    pub option_expiry_years: f64,
    pub bond_maturity_years: f64,
    pub strike_bond_price: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VasicekGaussianBondAndOptionReport {
    pub affine_b_bond_maturity: f64,
    pub affine_a_bond_maturity: f64,
    pub zcb_price_to_option_expiry: f64,
    pub zcb_price_to_bond_maturity: f64,
    pub continuously_compounded_spot_yield: f64,
    pub asymptotic_infinite_maturity_yield: f64,
    pub forward_bond_price_volatility_sigma_p: f64,
    pub jamshidian_zcb_call_option_price: f64,
    pub jamshidian_zcb_put_option_price: f64,
}

pub fn evaluate_vasicek_gaussian_affine_bond_and_option(
    spec: &VasicekGaussianBondAndOptionSpec,
) -> Result<VasicekGaussianBondAndOptionReport, InstrumentError> {
    let valid = [
        spec.initial_short_rate,
        spec.mean_reversion_speed_kappa,
        spec.long_run_mean_rate_theta,
        spec.short_rate_volatility_sigma,
        spec.option_expiry_years,
        spec.bond_maturity_years,
        spec.strike_bond_price,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (-0.02..=0.25).contains(&spec.initial_short_rate)
        && (0.02..=5.0).contains(&spec.mean_reversion_speed_kappa)
        && (0.001..=0.25).contains(&spec.long_run_mean_rate_theta)
        && (0.001..=0.15).contains(&spec.short_rate_volatility_sigma)
        && (0.05..spec.bond_maturity_years).contains(&spec.option_expiry_years)
        && spec.bond_maturity_years <= 30.0
        && (0.10..=1.05).contains(&spec.strike_bond_price);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Vasicek Gaussian affine bond and option input is invalid".into(),
        ));
    }

    let b_fn = |tau: f64| {
        -(-spec.mean_reversion_speed_kappa * tau).exp_m1() / spec.mean_reversion_speed_kappa
    };
    let y_inf = spec.long_run_mean_rate_theta
        - spec.short_rate_volatility_sigma.powi(2)
            / (2.0 * spec.mean_reversion_speed_kappa.powi(2));
    let a_fn = |tau: f64| {
        (y_inf * (b_fn(tau) - tau)
            - (spec.short_rate_volatility_sigma.powi(2) / (4.0 * spec.mean_reversion_speed_kappa))
                * b_fn(tau).powi(2))
        .exp()
    };
    let p_fn = |tau: f64| a_fn(tau) * (-b_fn(tau) * spec.initial_short_rate).exp();

    let affine_b_bond_maturity = b_fn(spec.bond_maturity_years);
    let affine_a_bond_maturity = a_fn(spec.bond_maturity_years);
    let zcb_price_to_option_expiry = p_fn(spec.option_expiry_years);
    let zcb_price_to_bond_maturity = p_fn(spec.bond_maturity_years);
    let continuously_compounded_spot_yield =
        -zcb_price_to_bond_maturity.ln() / spec.bond_maturity_years;
    let asymptotic_infinite_maturity_yield = y_inf;
    let forward_bond_price_volatility_sigma_p = spec.short_rate_volatility_sigma
        * (-(-2.0 * spec.mean_reversion_speed_kappa * spec.option_expiry_years).exp_m1()
            / (2.0 * spec.mean_reversion_speed_kappa))
            .sqrt()
        * b_fn(spec.bond_maturity_years - spec.option_expiry_years);
    // Preserve rejection when no representable time separates expiry and maturity.
    if spec.bond_maturity_years <= spec.option_expiry_years.next_up()
        || !forward_bond_price_volatility_sigma_p.is_finite()
        || forward_bond_price_volatility_sigma_p < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Vasicek Gaussian affine bond and option result is non-finite".into(),
        ));
    }
    let h = brc_log_price_ratio(
        zcb_price_to_bond_maturity,
        zcb_price_to_option_expiry * spec.strike_bond_price,
    ) / forward_bond_price_volatility_sigma_p
        + 0.5 * forward_bond_price_volatility_sigma_p;
    let jamshidian_zcb_call_option_price = (zcb_price_to_bond_maturity * ql_math::norm_cdf(h)
        - spec.strike_bond_price
            * zcb_price_to_option_expiry
            * ql_math::norm_cdf(h - forward_bond_price_volatility_sigma_p))
    .max(0.0);
    let jamshidian_zcb_put_option_price = (spec.strike_bond_price
        * zcb_price_to_option_expiry
        * ql_math::norm_cdf(-h + forward_bond_price_volatility_sigma_p)
        - zcb_price_to_bond_maturity * ql_math::norm_cdf(-h))
    .max(0.0);
    let report = VasicekGaussianBondAndOptionReport {
        affine_b_bond_maturity,
        affine_a_bond_maturity,
        zcb_price_to_option_expiry,
        zcb_price_to_bond_maturity,
        continuously_compounded_spot_yield,
        asymptotic_infinite_maturity_yield,
        forward_bond_price_volatility_sigma_p,
        jamshidian_zcb_call_option_price,
        jamshidian_zcb_put_option_price,
    };
    let numeric_fields = [
        report.affine_b_bond_maturity,
        report.affine_a_bond_maturity,
        report.zcb_price_to_option_expiry,
        report.zcb_price_to_bond_maturity,
        report.continuously_compounded_spot_yield,
        report.asymptotic_infinite_maturity_yield,
        report.forward_bond_price_volatility_sigma_p,
        report.jamshidian_zcb_call_option_price,
        report.jamshidian_zcb_put_option_price,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.zcb_price_to_option_expiry < f64::MIN_POSITIVE
        || report.zcb_price_to_bond_maturity < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Vasicek Gaussian affine bond and option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlackCoxFirstPassageStructuralCreditSpec {
    pub firm_asset_value: f64,
    pub debt_face_value_at_maturity: f64,
    pub terminal_covenant_barrier_at_maturity: f64,
    pub barrier_exponential_growth_rate_gamma: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub firm_payout_yield: f64,
    pub asset_volatility: f64,
    pub recovery_fraction_of_barrier: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlackCoxFirstPassageStructuralCreditReport {
    pub initial_covenant_barrier_level: f64,
    pub log_distance_to_initial_barrier: f64,
    pub first_passage_survival_probability: f64,
    pub first_passage_cumulative_default_probability: f64,
    pub merton_terminal_only_default_probability: f64,
    pub early_covenant_default_probability_increment: f64,
    pub risky_zero_coupon_debt_value: f64,
    pub black_cox_credit_spread_bps: f64,
}

fn evaluate_black_cox_first_passage_legacy(
    spec: &BlackCoxFirstPassageStructuralCreditSpec,
) -> Result<BlackCoxFirstPassageStructuralCreditReport, InstrumentError> {
    let finite_fields = [
        spec.firm_asset_value,
        spec.debt_face_value_at_maturity,
        spec.terminal_covenant_barrier_at_maturity,
        spec.barrier_exponential_growth_rate_gamma,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.firm_payout_yield,
        spec.asset_volatility,
        spec.recovery_fraction_of_barrier,
    ];
    let initial_covenant_barrier_level = spec.terminal_covenant_barrier_at_maturity
        * (-spec.barrier_exponential_growth_rate_gamma * spec.maturity_years).exp();
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (10.0..=100_000.0).contains(&spec.firm_asset_value)
        && (5.0..=80_000.0).contains(&spec.debt_face_value_at_maturity)
        && spec.terminal_covenant_barrier_at_maturity >= 2.0
        && spec.terminal_covenant_barrier_at_maturity <= spec.debt_face_value_at_maturity
        && (0.0..=0.15).contains(&spec.barrier_exponential_growth_rate_gamma)
        && (0.25..=20.0).contains(&spec.maturity_years)
        && (0.001..=0.20).contains(&spec.risk_free_rate)
        && (0.0..=0.15).contains(&spec.firm_payout_yield)
        && (0.05..=0.80).contains(&spec.asset_volatility)
        && (0.10..=0.90).contains(&spec.recovery_fraction_of_barrier)
        && initial_covenant_barrier_level.is_finite()
        && spec.firm_asset_value > 1.05 * initial_covenant_barrier_level;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "Black-Cox first-passage structural credit input is invalid".into(),
        ));
    }

    let log_distance_to_initial_barrier =
        (spec.firm_asset_value / initial_covenant_barrier_level).ln();
    let vt = spec.asset_volatility * spec.maturity_years.sqrt();
    let sigma2 = spec.asset_volatility.powi(2);
    let mu_hat = spec.risk_free_rate
        - spec.firm_payout_yield
        - spec.barrier_exponential_growth_rate_gamma
        - 0.5 * sigma2;
    let z1 = (log_distance_to_initial_barrier + mu_hat * spec.maturity_years) / vt;
    let z2 = (-log_distance_to_initial_barrier + mu_hat * spec.maturity_years) / vt;
    let exponent = (-2.0 * mu_hat * log_distance_to_initial_barrier / sigma2).clamp(-50.0, 50.0);
    let first_passage_survival_probability =
        (ql_math::norm_cdf(z1) - exponent.exp() * ql_math::norm_cdf(z2)).clamp(1e-8, 1.0);
    let first_passage_cumulative_default_probability =
        (1.0 - first_passage_survival_probability).clamp(0.0, 1.0);
    let d2_merton = ((spec.firm_asset_value / spec.debt_face_value_at_maturity).ln()
        + (spec.risk_free_rate - spec.firm_payout_yield - 0.5 * sigma2) * spec.maturity_years)
        / vt;
    let merton_terminal_only_default_probability = ql_math::norm_cdf(-d2_merton);
    let early_covenant_default_probability_increment =
        (first_passage_cumulative_default_probability - merton_terminal_only_default_probability)
            .max(0.0);
    let df = (-spec.risk_free_rate * spec.maturity_years).exp();
    let expected_recovery_at_maturity =
        spec.recovery_fraction_of_barrier * spec.terminal_covenant_barrier_at_maturity;
    let risky_zero_coupon_debt_value = df
        * (spec.debt_face_value_at_maturity * first_passage_survival_probability
            + expected_recovery_at_maturity * first_passage_cumulative_default_probability);
    let risky_yield = -(risky_zero_coupon_debt_value / spec.debt_face_value_at_maturity).ln()
        / spec.maturity_years;
    let black_cox_credit_spread_bps = 10_000.0 * (risky_yield - spec.risk_free_rate).max(0.0);
    let report = BlackCoxFirstPassageStructuralCreditReport {
        initial_covenant_barrier_level,
        log_distance_to_initial_barrier,
        first_passage_survival_probability,
        first_passage_cumulative_default_probability,
        merton_terminal_only_default_probability,
        early_covenant_default_probability_increment,
        risky_zero_coupon_debt_value,
        black_cox_credit_spread_bps,
    };
    let numeric_fields = [
        report.initial_covenant_barrier_level,
        report.log_distance_to_initial_barrier,
        report.first_passage_survival_probability,
        report.first_passage_cumulative_default_probability,
        report.merton_terminal_only_default_probability,
        report.early_covenant_default_probability_increment,
        report.risky_zero_coupon_debt_value,
        report.black_cox_credit_spread_bps,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Black-Cox first-passage structural credit result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CirSquareRootBondAndOptionSpec {
    pub is_call: bool,
    pub mean_reversion_speed_kappa: f64,
    pub long_run_mean_theta: f64,
    pub short_rate_volatility_sigma: f64,
    pub initial_short_rate_r0: f64,
    pub option_expiry_t1: f64,
    pub bond_maturity_t2: f64,
    pub strike_price: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CirSquareRootBondAndOptionReport {
    pub zcb_price_t1: f64,
    pub zcb_price_t2: f64,
    pub forward_bond_price: f64,
    pub feller_ratio: f64,
    pub is_feller_condition_satisfied: bool,
    pub critical_short_rate_r_star: f64,
    pub bond_option_price: f64,
    pub opposite_parity_option_price: f64,
}

fn cir_affine_coefficients(kappa: f64, theta: f64, sigma: f64, gamma: f64, t: f64) -> (f64, f64) {
    let exp_gamma_t_minus_one = (gamma * t).exp_m1();
    let denominator = (gamma + kappa) * exp_gamma_t_minus_one + 2.0 * gamma;
    let b = 2.0 * exp_gamma_t_minus_one / denominator;
    let a_base = 2.0 * gamma * (((kappa + gamma) * t / 2.0).exp()) / denominator;
    let a = a_base.powf(2.0 * kappa * theta / (sigma * sigma));
    (a, b)
}

fn lanczos_ln_gamma(value: f64) -> f64 {
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if value < 0.5 {
        std::f64::consts::PI.ln()
            - (std::f64::consts::PI * value).sin().ln()
            - lanczos_ln_gamma(1.0 - value)
    } else {
        let shifted = value - 1.0;
        let mut series = COEFFICIENTS[0];
        for (index, coefficient) in COEFFICIENTS.iter().enumerate().skip(1) {
            series += coefficient / (shifted + index as f64);
        }
        let g = 7.0;
        let t = shifted + g + 0.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (shifted + 0.5) * t.ln() - t + series.ln()
    }
}

fn regularized_lower_gamma_p(a: f64, z: f64) -> f64 {
    if z <= 0.0 {
        return 0.0;
    }
    if !a.is_finite() || a <= 0.0 || !z.is_finite() {
        return f64::NAN;
    }
    let log_prefactor = -z + a * z.ln() - lanczos_ln_gamma(a);
    let result = if z < a + 1.0 {
        let mut series = 1.0 / a;
        let mut term = series;
        for index in 1..=512 {
            term *= z / (a + index as f64);
            series += term;
            if term.abs() <= series.abs() * 1e-15 {
                break;
            }
        }
        (log_prefactor + series.ln()).exp()
    } else {
        const FPMIN: f64 = 1e-300;
        let mut b = z + 1.0 - a;
        let mut c = 1.0 / FPMIN;
        let mut d = 1.0 / b;
        let mut h = d;
        for index in 1..=512 {
            let index_f64 = index as f64;
            let an = -index_f64 * (index_f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < FPMIN {
                d = FPMIN;
            }
            c = b + an / c;
            if c.abs() < FPMIN {
                c = FPMIN;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 3.0e-14 {
                break;
            }
        }
        1.0 - (log_prefactor + h.max(1e-300).ln()).exp()
    };
    if result.is_finite() {
        result.clamp(0.0, 1.0)
    } else {
        result
    }
}

fn noncentral_chi_square_cdf(x: f64, degrees_of_freedom: f64, noncentrality_lambda: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let half_lambda = 0.5 * noncentrality_lambda;
    let half_x = 0.5 * x;
    let mode_j = half_lambda.floor() as usize;
    let mode_weight = if mode_j == 0 {
        (-half_lambda).exp()
    } else {
        (-half_lambda + (mode_j as f64) * half_lambda.ln() - lanczos_ln_gamma(mode_j as f64 + 1.0))
            .exp()
    };
    let mut cdf =
        mode_weight * regularized_lower_gamma_p(0.5 * degrees_of_freedom + mode_j as f64, half_x);
    if half_lambda > 0.0 {
        let mut poisson_weight = mode_weight;
        for j in (mode_j + 1)..=(mode_j + 512) {
            poisson_weight *= half_lambda / (j as f64);
            let contribution = poisson_weight
                * regularized_lower_gamma_p(0.5 * degrees_of_freedom + j as f64, half_x);
            cdf += contribution;
            if contribution.abs() < 1e-15 {
                break;
            }
        }
        poisson_weight = mode_weight;
        for j in (0..mode_j).rev() {
            poisson_weight *= ((j + 1) as f64) / half_lambda;
            let contribution = poisson_weight
                * regularized_lower_gamma_p(0.5 * degrees_of_freedom + j as f64, half_x);
            cdf += contribution;
            if poisson_weight < 1e-15 {
                break;
            }
        }
    }
    if cdf.is_finite() {
        cdf.clamp(0.0, 1.0)
    } else {
        cdf
    }
}

pub fn evaluate_cir_square_root_affine_bond_and_option(
    spec: &CirSquareRootBondAndOptionSpec,
) -> Result<CirSquareRootBondAndOptionReport, InstrumentError> {
    let finite_fields = [
        spec.mean_reversion_speed_kappa,
        spec.long_run_mean_theta,
        spec.short_rate_volatility_sigma,
        spec.initial_short_rate_r0,
        spec.option_expiry_t1,
        spec.bond_maturity_t2,
        spec.strike_price,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && (0.02..=5.0).contains(&spec.mean_reversion_speed_kappa)
        && (0.002..=0.20).contains(&spec.long_run_mean_theta)
        && (0.005..=0.30).contains(&spec.short_rate_volatility_sigma)
        && (0.001..=0.25).contains(&spec.initial_short_rate_r0)
        && (0.05..=10.0).contains(&spec.option_expiry_t1)
        && (0.10..=30.0).contains(&spec.bond_maturity_t2)
        && spec.bond_maturity_t2 > spec.option_expiry_t1 + 0.05
        && (0.05..=0.999).contains(&spec.strike_price);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "CIR square-root bond and option input is invalid".into(),
        ));
    }

    let kappa = spec.mean_reversion_speed_kappa;
    let theta = spec.long_run_mean_theta;
    let sigma = spec.short_rate_volatility_sigma;
    let r0 = spec.initial_short_rate_r0;
    let t1 = spec.option_expiry_t1;
    let t2 = spec.bond_maturity_t2;
    let tau = t2 - t1;
    let gamma = (kappa * kappa + 2.0 * sigma * sigma).sqrt();
    let (a_t1, b_t1) = cir_affine_coefficients(kappa, theta, sigma, gamma, t1);
    let zcb_price_t1 = a_t1 * (-b_t1 * r0).exp();
    let (a_t2, b_t2) = cir_affine_coefficients(kappa, theta, sigma, gamma, t2);
    let zcb_price_t2 = a_t2 * (-b_t2 * r0).exp();
    let (a_tau, b_tau) = cir_affine_coefficients(kappa, theta, sigma, gamma, tau);
    let forward_bond_price = zcb_price_t2 / zcb_price_t1;
    let feller_ratio = (2.0 * kappa * theta) / (sigma * sigma);
    let is_feller_condition_satisfied = feller_ratio >= 1.0;
    let critical_short_rate_r_star = brc_log_price_ratio(a_tau, spec.strike_price) / b_tau;

    let call_price = if critical_short_rate_r_star <= 0.0 {
        0.0
    } else {
        let degrees_of_freedom = (4.0 * kappa * theta) / (sigma * sigma);
        let phi = 2.0 * gamma / (sigma * sigma * (gamma * t1).exp_m1());
        let psi = (kappa + gamma) / (sigma * sigma);
        let x1 = 2.0 * critical_short_rate_r_star * (phi + psi + b_tau);
        let lambda1 = 2.0 * phi * phi * r0 * (gamma * t1).exp() / (phi + psi + b_tau);
        let x2 = 2.0 * critical_short_rate_r_star * (phi + psi);
        let lambda2 = 2.0 * phi * phi * r0 * (gamma * t1).exp() / (phi + psi);
        (zcb_price_t2 * noncentral_chi_square_cdf(x1, degrees_of_freedom, lambda1)
            - spec.strike_price
                * zcb_price_t1
                * noncentral_chi_square_cdf(x2, degrees_of_freedom, lambda2))
        .max(0.0)
    }
    .max((zcb_price_t2 - spec.strike_price * zcb_price_t1).max(0.0));
    let put_price = (call_price - zcb_price_t2 + spec.strike_price * zcb_price_t1).max(0.0);
    let (bond_option_price, opposite_parity_option_price) = if spec.is_call {
        (call_price, put_price)
    } else {
        (put_price, call_price)
    };
    let report = CirSquareRootBondAndOptionReport {
        zcb_price_t1,
        zcb_price_t2,
        forward_bond_price,
        feller_ratio,
        is_feller_condition_satisfied,
        critical_short_rate_r_star,
        bond_option_price,
        opposite_parity_option_price,
    };
    let numeric_fields = [
        report.zcb_price_t1,
        report.zcb_price_t2,
        report.forward_bond_price,
        report.feller_ratio,
        report.critical_short_rate_r_star,
        report.bond_option_price,
        report.opposite_parity_option_price,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.zcb_price_t1 < f64::MIN_POSITIVE
        || report.zcb_price_t2 < f64::MIN_POSITIVE
        || report.forward_bond_price < f64::MIN_POSITIVE
        || report.feller_ratio < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "CIR square-root bond and option result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AndersenSideniusBasuTrancheLossSpec {
    pub obligor_default_probabilities: [f64; 5],
    pub uniform_loss_given_default: f64,
    pub pairwise_asset_correlation_rho: f64,
    pub tranche_attachment_point: f64,
    pub tranche_detachment_point: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AndersenSideniusBasuTrancheLossReport {
    pub expected_portfolio_loss_fraction: f64,
    pub zero_loss_probability: f64,
    pub full_default_probability: f64,
    pub expected_tranche_loss_fraction: f64,
    pub equity_tranche_expected_loss_fraction: f64,
    pub senior_tranche_expected_loss_fraction: f64,
}

/// Evaluate recursive conditional-default loss distributions and tranche losses
/// under a one-factor Gaussian copula with midpoint quadrature integration.
pub fn evaluate_andersen_sidenius_basu_recursive_tranche_loss(
    spec: &AndersenSideniusBasuTrancheLossSpec,
) -> Result<AndersenSideniusBasuTrancheLossReport, InstrumentError> {
    let finite_and_in_range = spec
        .obligor_default_probabilities
        .iter()
        .all(|p| p.is_finite() && (0.001..=0.50).contains(p));
    let scalar_valid = spec.uniform_loss_given_default.is_finite()
        && (0.10..=1.0).contains(&spec.uniform_loss_given_default)
        && spec.pairwise_asset_correlation_rho.is_finite()
        && (0.0..=0.90).contains(&spec.pairwise_asset_correlation_rho)
        && spec.tranche_attachment_point.is_finite()
        && (0.0..=0.80).contains(&spec.tranche_attachment_point)
        && spec.tranche_detachment_point.is_finite()
        && (0.05..=1.0).contains(&spec.tranche_detachment_point)
        && spec.tranche_detachment_point > spec.tranche_attachment_point + 0.01;
    if !finite_and_in_range || !scalar_valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid Andersen-Sidenius-Basu tranche loss specification".into(),
        ));
    }

    let rho = spec.pairwise_asset_correlation_rho;
    let sqrt_rho = rho.sqrt();
    let sqrt_one_minus_rho = (1.0 - rho).max(1e-8).sqrt();
    let mut thresholds = [0.0_f64; 5];
    for (index, probability) in spec.obligor_default_probabilities.iter().enumerate() {
        thresholds[index] = ql_math::inv_norm_cdf(*probability);
    }

    let quadrature_nodes = 64_usize;
    let delta_m = 12.0 / quadrature_nodes as f64;
    let mut node_weights = [0.0_f64; 64];
    let mut weight_sum = 0.0_f64;
    for (q, weight) in node_weights.iter_mut().enumerate() {
        let m = -6.0 + (q as f64 + 0.5) * delta_m;
        *weight = (-0.5 * m * m).exp();
        weight_sum += *weight;
    }
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        return Err(InstrumentError::Valuation(
            "Andersen-Sidenius-Basu quadrature weights are non-finite".into(),
        ));
    }
    for weight in &mut node_weights {
        *weight /= weight_sum;
    }

    let mut unconditional_dist = [0.0_f64; 6];
    for (q, weight) in node_weights.iter().enumerate() {
        let m = -6.0 + (q as f64 + 0.5) * delta_m;
        let mut dist = [0.0_f64; 6];
        dist[0] = 1.0;
        for (index, threshold) in thresholds.iter().enumerate() {
            let conditional_default_probability =
                ql_math::norm_cdf((*threshold - sqrt_rho * m) / sqrt_one_minus_rho);
            for k in (1..=index + 1).rev() {
                dist[k] = dist[k] * (1.0 - conditional_default_probability)
                    + dist[k - 1] * conditional_default_probability;
            }
            dist[0] *= 1.0 - conditional_default_probability;
        }
        for (k, value) in dist.iter().enumerate() {
            unconditional_dist[k] += *weight * *value;
        }
    }

    let tranche_frac = |loss: f64, attachment: f64, detachment: f64| {
        (loss - attachment).max(0.0).min(detachment - attachment) / (detachment - attachment)
    };
    let mut expected_portfolio_loss_fraction = 0.0;
    let mut expected_tranche_loss_fraction = 0.0;
    let mut equity_tranche_expected_loss_fraction = 0.0;
    let mut senior_tranche_expected_loss_fraction = 0.0;
    let equity_detachment = spec.tranche_detachment_point.clamp(0.05, 0.20);
    let senior_attachment = spec.tranche_attachment_point.clamp(0.20, 0.80);
    for (k, probability) in unconditional_dist.iter().enumerate() {
        let loss = k as f64 / 5.0 * spec.uniform_loss_given_default;
        expected_portfolio_loss_fraction += *probability * loss;
        expected_tranche_loss_fraction += *probability
            * tranche_frac(
                loss,
                spec.tranche_attachment_point,
                spec.tranche_detachment_point,
            );
        equity_tranche_expected_loss_fraction +=
            *probability * tranche_frac(loss, 0.0, equity_detachment);
        senior_tranche_expected_loss_fraction +=
            *probability * tranche_frac(loss, senior_attachment, 1.0);
    }

    let report = AndersenSideniusBasuTrancheLossReport {
        expected_portfolio_loss_fraction,
        zero_loss_probability: unconditional_dist[0],
        full_default_probability: unconditional_dist[5],
        expected_tranche_loss_fraction,
        equity_tranche_expected_loss_fraction,
        senior_tranche_expected_loss_fraction,
    };
    let numeric_fields = [
        report.expected_portfolio_loss_fraction,
        report.zero_loss_probability,
        report.full_default_probability,
        report.expected_tranche_loss_fraction,
        report.equity_tranche_expected_loss_fraction,
        report.senior_tranche_expected_loss_fraction,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite()) {
        return Err(InstrumentError::Valuation(
            "Andersen-Sidenius-Basu tranche loss result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for the Black--Cox first-passage structural credit engine.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlackCoxFirstPassageCreditSpec {
    pub firm_asset_value_v0: f64,
    pub debt_face_value_f: f64,
    pub terminal_barrier_k: f64,
    pub barrier_growth_rate_gamma: f64,
    pub maturity_years_t: f64,
    pub risk_free_rate_r: f64,
    pub asset_payout_rate_q: f64,
    pub asset_volatility_sigma: f64,
    pub recovery_rate_on_face: f64,
}

/// Black--Cox and Merton default probabilities, debt values, and credit
/// spreads for the first-passage specification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BlackCoxFirstPassageCreditReport {
    pub initial_barrier_level_b0: f64,
    pub merton_terminal_default_probability: f64,
    pub black_cox_first_passage_default_probability: f64,
    pub early_covenant_breach_probability_increment: f64,
    pub risk_free_zcb_price: f64,
    pub risky_debt_present_value: f64,
    pub black_cox_credit_spread_bps: f64,
    pub merton_credit_spread_bps: f64,
}

/// Public input adapter used by the structural-credit evaluator.  Keeping the
/// adapter trait public permits both the original specification and the
/// first-passage specification to share one stable entry point.
pub trait BlackCoxFirstPassageCreditInput {
    type Report;

    fn evaluate_black_cox_first_passage_credit(&self) -> Result<Self::Report, InstrumentError>;
}

impl BlackCoxFirstPassageCreditInput for BlackCoxFirstPassageStructuralCreditSpec {
    type Report = BlackCoxFirstPassageStructuralCreditReport;

    fn evaluate_black_cox_first_passage_credit(&self) -> Result<Self::Report, InstrumentError> {
        evaluate_black_cox_first_passage_legacy(self)
    }
}

impl BlackCoxFirstPassageCreditInput for BlackCoxFirstPassageCreditSpec {
    type Report = BlackCoxFirstPassageCreditReport;

    fn evaluate_black_cox_first_passage_credit(&self) -> Result<Self::Report, InstrumentError> {
        let finite_fields = [
            self.firm_asset_value_v0,
            self.debt_face_value_f,
            self.terminal_barrier_k,
            self.barrier_growth_rate_gamma,
            self.maturity_years_t,
            self.risk_free_rate_r,
            self.asset_payout_rate_q,
            self.asset_volatility_sigma,
            self.recovery_rate_on_face,
        ];
        let initial_barrier_level_b0 = self.terminal_barrier_k
            * (-self.barrier_growth_rate_gamma * self.maturity_years_t).exp();
        let valid = finite_fields.iter().all(|value| value.is_finite())
            && self.firm_asset_value_v0 > 0.0
            && self.debt_face_value_f > 0.0
            && self.debt_face_value_f < self.firm_asset_value_v0 * 2.0
            && self.terminal_barrier_k > 0.0
            && self.terminal_barrier_k <= self.debt_face_value_f
            && initial_barrier_level_b0.is_finite()
            && initial_barrier_level_b0 < self.firm_asset_value_v0 * 0.999
            && self.barrier_growth_rate_gamma >= -0.10
            && self.barrier_growth_rate_gamma <= 0.30
            && self.maturity_years_t > 0.05
            && self.maturity_years_t <= 30.0
            && self.risk_free_rate_r >= 0.0
            && self.risk_free_rate_r <= 0.30
            && self.asset_payout_rate_q >= 0.0
            && self.asset_payout_rate_q <= 0.25
            && self.asset_volatility_sigma > 0.02
            && self.asset_volatility_sigma <= 1.50
            && self.recovery_rate_on_face >= 0.0
            && self.recovery_rate_on_face <= 1.0;
        if !valid {
            return Err(InstrumentError::InvalidRequest(
                "invalid Black-Cox first-passage credit specification".into(),
            ));
        }

        let maturity_sqrt = self.maturity_years_t.sqrt();
        let sigma_sqrt_t = self.asset_volatility_sigma * maturity_sqrt;
        let mu = self.risk_free_rate_r
            - self.asset_payout_rate_q
            - 0.5 * self.asset_volatility_sigma * self.asset_volatility_sigma;
        let d2_merton = (brc_log_price_ratio(self.firm_asset_value_v0, self.debt_face_value_f)
            + mu * self.maturity_years_t)
            / sigma_sqrt_t;
        let merton_terminal_default_probability = ql_math::norm_cdf(-d2_merton);

        let relative_drift = self.risk_free_rate_r
            - self.asset_payout_rate_q
            - self.barrier_growth_rate_gamma
            - 0.5 * self.asset_volatility_sigma * self.asset_volatility_sigma;
        let x0 = brc_log_price_ratio(self.firm_asset_value_v0, initial_barrier_level_b0);
        let x_f = brc_log_price_ratio(self.debt_face_value_f, self.terminal_barrier_k);
        let h1 = (x_f - x0 - relative_drift * self.maturity_years_t) / sigma_sqrt_t;
        let h2 = (x_f + x0 - relative_drift * self.maturity_years_t) / sigma_sqrt_t;
        let lambda =
            2.0 * relative_drift / (self.asset_volatility_sigma * self.asset_volatility_sigma);
        let reflection_term = if -h2 > -30.0 && (-lambda * x0) < 500.0 {
            ((-lambda * x0) + ql_math::norm_cdf(-h2).max(1e-300).ln()).exp()
        } else if h2 > 0.0 {
            let combined_exponent = -0.5 * h1 * h1 - 2.0 * x0 * x_f / (sigma_sqrt_t * sigma_sqrt_t);
            let inv_sqrt_2pi = 0.3989422804014327;
            let mills_ratio = inv_sqrt_2pi / (h2 + 1.0 / (h2 + 2.0 / (h2 + 3.0 / h2)));
            combined_exponent.exp() * mills_ratio
        } else {
            0.0
        };
        let early_covenant_breach_probability_increment =
            reflection_term.clamp(0.0, 1.0 - merton_terminal_default_probability);
        let black_cox_first_passage_default_probability = (merton_terminal_default_probability
            + early_covenant_breach_probability_increment)
            .clamp(merton_terminal_default_probability, 1.0);
        let risk_free_zcb_price =
            self.debt_face_value_f * (-self.risk_free_rate_r * self.maturity_years_t).exp();
        let loss_given_default = 1.0 - self.recovery_rate_on_face;
        let risky_debt_present_value = risk_free_zcb_price
            * (1.0 - loss_given_default * black_cox_first_passage_default_probability).max(1e-6);
        let merton_loss =
            (loss_given_default * merton_terminal_default_probability).min(1.0 - 1e-6);
        let black_cox_loss =
            (loss_given_default * black_cox_first_passage_default_probability).min(1.0 - 1e-6);
        let merton_credit_spread_bps = -(-merton_loss).ln_1p() / self.maturity_years_t * 10_000.0;
        let black_cox_credit_spread_bps =
            -(-black_cox_loss).ln_1p() / self.maturity_years_t * 10_000.0;

        let report = BlackCoxFirstPassageCreditReport {
            black_cox_credit_spread_bps,
            initial_barrier_level_b0,
            merton_terminal_default_probability,
            black_cox_first_passage_default_probability,
            early_covenant_breach_probability_increment,
            risk_free_zcb_price,
            risky_debt_present_value,
            merton_credit_spread_bps,
        };
        let numeric_fields = [
            report.initial_barrier_level_b0,
            report.merton_terminal_default_probability,
            report.black_cox_first_passage_default_probability,
            report.early_covenant_breach_probability_increment,
            report.risk_free_zcb_price,
            report.risky_debt_present_value,
            report.black_cox_credit_spread_bps,
            report.merton_credit_spread_bps,
        ];
        if numeric_fields.iter().any(|value| !value.is_finite())
            || report.initial_barrier_level_b0 < f64::MIN_POSITIVE
            || report.risk_free_zcb_price < f64::MIN_POSITIVE
            || report.risky_debt_present_value < f64::MIN_POSITIVE
        {
            return Err(InstrumentError::Valuation(
                "Black-Cox first-passage credit result is non-finite".into(),
            ));
        }
        Ok(report)
    }
}

/// Evaluate either the established structural-credit specification or the
/// Black--Cox first-passage specification.
pub fn evaluate_black_cox_first_passage_structural_credit<S>(
    spec: &S,
) -> Result<S::Report, InstrumentError>
where
    S: BlackCoxFirstPassageCreditInput,
{
    spec.evaluate_black_cox_first_passage_credit()
}

/// Inputs for the equity-linked default-intensity convertible lattice of
/// Ayache, Forsyth, and Vetzal (2003).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AyacheForsythVetzalConvertibleLatticeSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub coupon_rate: f64,
    pub call_price: f64,
    pub put_price: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub base_hazard_rate_lambda0: f64,
    pub hazard_power_elasticity_p: f64,
    pub stock_drop_on_default_eta: f64,
    pub bond_recovery_fraction_r: f64,
    pub lattice_steps: usize,
}

/// Diagnostics from the equity-linked hazard convertible lattice.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AyacheForsythVetzalConvertibleLatticeReport {
    pub initial_default_compensated_stock_drift: f64,
    pub lowest_node_terminal_hazard_rate: f64,
    pub highest_node_terminal_hazard_rate: f64,
    pub risk_neutral_survival_probability: f64,
    pub risky_straight_bond_floor: f64,
    pub afv_convertible_bond_value: f64,
    pub constant_hazard_convertible_benchmark: f64,
    pub equity_linked_hazard_skew_adjustment: f64,
    pub embedded_option_value_over_bond_floor: f64,
    pub implied_cds_par_spread_bps: f64,
}

fn ayache_forsyth_vetzal_inputs_valid(spec: &AyacheForsythVetzalConvertibleLatticeSpec) -> bool {
    let finite_fields = [
        spec.spot_price,
        spec.par_value,
        spec.conversion_ratio,
        spec.coupon_rate,
        spec.call_price,
        spec.put_price,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.base_hazard_rate_lambda0,
        spec.hazard_power_elasticity_p,
        spec.stock_drop_on_default_eta,
        spec.bond_recovery_fraction_r,
    ];
    finite_fields.iter().all(|value| value.is_finite())
        && (5.0..=10_000.0).contains(&spec.spot_price)
        && (10.0..=100_000.0).contains(&spec.par_value)
        && (0.01..=1_000.0).contains(&spec.conversion_ratio)
        && (0.0..=0.25).contains(&spec.coupon_rate)
        && spec.call_price.is_finite()
        && spec.call_price >= spec.par_value
        && spec.call_price <= 2.0 * spec.par_value
        && (0.0..=spec.par_value).contains(&spec.put_price)
        && (0.25..=20.0).contains(&spec.maturity_years)
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.20).contains(&spec.dividend_yield)
        && (0.05..=1.20).contains(&spec.equity_volatility)
        && (0.0005..=0.25).contains(&spec.base_hazard_rate_lambda0)
        && (0.0..=2.50).contains(&spec.hazard_power_elasticity_p)
        && (0.0..=1.0).contains(&spec.stock_drop_on_default_eta)
        && (0.0..=0.90).contains(&spec.bond_recovery_fraction_r)
        && (8..=256).contains(&spec.lattice_steps)
}

fn ayache_forsyth_vetzal_hazard(
    spec: &AyacheForsythVetzalConvertibleLatticeSpec,
    spot: f64,
    hazard_power: f64,
) -> f64 {
    let ratio = (spec.spot_price / spot.max(f64::MIN_POSITIVE)).max(f64::MIN_POSITIVE);
    (spec.base_hazard_rate_lambda0 * ratio.powf(hazard_power)).min(5.0)
}

fn ayache_forsyth_vetzal_apply_optionalities(
    holding_value: f64,
    stock: f64,
    spec: &AyacheForsythVetzalConvertibleLatticeSpec,
) -> f64 {
    let conversion_value = spec.conversion_ratio * stock;
    let call_limited_holding = holding_value.min(spec.call_price.max(conversion_value));
    call_limited_holding
        .max(conversion_value)
        .max(spec.put_price)
}

fn ayache_forsyth_vetzal_lattice_value(
    spec: &AyacheForsythVetzalConvertibleLatticeSpec,
    hazard_power: f64,
) -> f64 {
    let steps = spec.lattice_steps;
    let dt = spec.maturity_years / steps as f64;
    let up = (spec.equity_volatility * dt.sqrt()).exp();
    let down = 1.0 / up;
    let discount = (-spec.risk_free_rate * dt).exp();
    let coupon = spec.par_value * spec.coupon_rate * dt;
    let mut stocks = Vec::with_capacity(steps + 1);
    for level in 0..=steps {
        let mut nodes = Vec::with_capacity(level + 1);
        for up_moves in 0..=level {
            let exponent = (2 * up_moves) as f64 - level as f64;
            nodes.push(spec.spot_price * up.powf(exponent));
        }
        stocks.push(nodes);
    }
    let mut values = stocks[steps]
        .iter()
        .copied()
        .map(|stock| {
            // Every period's coupon is paid once in the rollback, including maturity.
            spec.par_value
                .max(spec.conversion_ratio * stock)
                .max(spec.put_price)
        })
        .collect::<Vec<_>>();
    let mut level = steps;
    while level > 0 {
        let prior_level = level - 1;
        let mut prior_values = vec![0.0; prior_level + 1];
        for node in 0..=prior_level {
            let stock = stocks[prior_level][node];
            let lambda = ayache_forsyth_vetzal_hazard(spec, stock, hazard_power);
            let survival = (-lambda * dt).exp();
            let drift =
                spec.risk_free_rate - spec.dividend_yield + spec.stock_drop_on_default_eta * lambda;
            let growth = (drift * dt).exp();
            let probability_up = ((growth - down) / (up - down)).clamp(0.0, 1.0);
            let continuation =
                probability_up * values[node + 1] + (1.0 - probability_up) * values[node];
            let recovery = (spec.bond_recovery_fraction_r * spec.par_value)
                .max((1.0 - spec.stock_drop_on_default_eta) * spec.conversion_ratio * stock);
            let risky_holding =
                discount * (survival * (continuation + coupon) + (1.0 - survival) * recovery);
            prior_values[node] =
                ayache_forsyth_vetzal_apply_optionalities(risky_holding, stock, spec);
        }
        values = prior_values;
        level = prior_level;
    }
    values[0]
}

fn ayache_forsyth_vetzal_survival_probability(
    spec: &AyacheForsythVetzalConvertibleLatticeSpec,
    hazard_power: f64,
) -> f64 {
    let steps = spec.lattice_steps;
    let dt = spec.maturity_years / steps as f64;
    let up = (spec.equity_volatility * dt.sqrt()).exp();
    let down = 1.0 / up;
    let mut masses = vec![1.0];
    for level in 0..steps {
        let mut next_masses = vec![0.0; level + 2];
        for node in 0..=level {
            let stock = spec.spot_price * up.powf((2 * node) as f64 - level as f64);
            let lambda = ayache_forsyth_vetzal_hazard(spec, stock, hazard_power);
            let survival = (-lambda * dt).exp();
            let drift =
                spec.risk_free_rate - spec.dividend_yield + spec.stock_drop_on_default_eta * lambda;
            let probability_up = (((drift * dt).exp() - down) / (up - down)).clamp(0.0, 1.0);
            let alive_mass = masses[node] * survival;
            next_masses[node] += alive_mass * (1.0 - probability_up);
            next_masses[node + 1] += alive_mass * probability_up;
        }
        masses = next_masses;
    }
    masses.iter().sum()
}

/// Evaluate an equity-linked hazard-rate, jump-to-default-compensated,
/// recombining convertible-bond lattice and its constant-intensity benchmark.
pub fn evaluate_ayache_forsyth_vetzal_convertible_lattice(
    spec: &AyacheForsythVetzalConvertibleLatticeSpec,
) -> Result<AyacheForsythVetzalConvertibleLatticeReport, InstrumentError> {
    if !ayache_forsyth_vetzal_inputs_valid(spec) {
        return Err(InstrumentError::InvalidRequest(
            "Ayache-Forsyth-Vetzal convertible lattice input is invalid".into(),
        ));
    }
    let initial_default_compensated_stock_drift = spec.risk_free_rate - spec.dividend_yield
        + spec.stock_drop_on_default_eta * spec.base_hazard_rate_lambda0;
    let steps = spec.lattice_steps;
    let dt = spec.maturity_years / steps as f64;
    let up = (spec.equity_volatility * dt.sqrt()).exp();
    let lowest_terminal_stock = spec.spot_price * up.powf(-(steps as f64));
    let highest_terminal_stock = spec.spot_price * up.powf(steps as f64);
    let lowest_node_terminal_hazard_rate =
        ayache_forsyth_vetzal_hazard(spec, lowest_terminal_stock, spec.hazard_power_elasticity_p);
    let highest_node_terminal_hazard_rate =
        ayache_forsyth_vetzal_hazard(spec, highest_terminal_stock, spec.hazard_power_elasticity_p);
    let risk_neutral_survival_probability =
        ayache_forsyth_vetzal_survival_probability(spec, spec.hazard_power_elasticity_p);
    let risky_straight_bond_floor = {
        let mut value = 0.0;
        let lambda = spec.base_hazard_rate_lambda0;
        let coupon = spec.par_value * spec.coupon_rate * dt;
        for period in 1..=steps {
            let time = period as f64 * dt;
            let survival = (-lambda * time).exp();
            let discount = (-spec.risk_free_rate * time).exp();
            let prior_t = (period - 1) as f64 * dt;
            let prior_survival = (-lambda * prior_t).exp();
            let period_default_prob = (-prior_survival * (-lambda * dt).exp_m1()).max(0.0);
            value += discount
                * (survival * coupon
                    + period_default_prob * spec.bond_recovery_fraction_r * spec.par_value);
        }
        let survival = (-lambda * spec.maturity_years).exp();
        value += spec.par_value * (-spec.risk_free_rate * spec.maturity_years).exp() * survival;
        value
    };
    let afv_convertible_bond_value =
        ayache_forsyth_vetzal_lattice_value(spec, spec.hazard_power_elasticity_p);
    let constant_hazard_convertible_benchmark = ayache_forsyth_vetzal_lattice_value(spec, 0.0);
    let equity_linked_hazard_skew_adjustment =
        afv_convertible_bond_value - constant_hazard_convertible_benchmark;
    let embedded_option_value_over_bond_floor =
        (afv_convertible_bond_value - risky_straight_bond_floor).max(0.0);
    let implied_cds_par_spread_bps =
        spec.base_hazard_rate_lambda0 * (1.0 - spec.bond_recovery_fraction_r) * 10_000.0;
    let report = AyacheForsythVetzalConvertibleLatticeReport {
        initial_default_compensated_stock_drift,
        lowest_node_terminal_hazard_rate,
        highest_node_terminal_hazard_rate,
        risk_neutral_survival_probability,
        risky_straight_bond_floor,
        afv_convertible_bond_value,
        constant_hazard_convertible_benchmark,
        equity_linked_hazard_skew_adjustment,
        embedded_option_value_over_bond_floor,
        implied_cds_par_spread_bps,
    };
    let numeric_fields = [
        report.initial_default_compensated_stock_drift,
        report.lowest_node_terminal_hazard_rate,
        report.highest_node_terminal_hazard_rate,
        report.risk_neutral_survival_probability,
        report.risky_straight_bond_floor,
        report.afv_convertible_bond_value,
        report.constant_hazard_convertible_benchmark,
        report.equity_linked_hazard_skew_adjustment,
        report.embedded_option_value_over_bond_floor,
        report.implied_cds_par_spread_bps,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || report.risk_neutral_survival_probability < f64::MIN_POSITIVE
        || report.risky_straight_bond_floor < f64::MIN_POSITIVE
        || report.afv_convertible_bond_value < f64::MIN_POSITIVE
        || report.constant_hazard_convertible_benchmark < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Ayache-Forsyth-Vetzal convertible lattice result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// AFV power-law equity-linked hazard and fractional-default stock-drop inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AfvEquityLinkedHazardConvertibleSpec {
    pub spot: f64,
    pub reference_spot: f64,
    pub base_hazard_rate: f64,
    pub hazard_elasticity_p: f64,
    pub hazard_cap: f64,
    pub stock_drop_fraction_eta: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub volatility: f64,
    pub dt: f64,
    pub nominal: f64,
    pub conversion_ratio: f64,
    pub bond_recovery_rate: f64,
    pub call_price: Option<f64>,
    pub put_price: Option<f64>,
    pub continuation_up: f64,
    pub continuation_down: f64,
}

/// Conditional CRR branching, default recovery, and convertible node obstacles.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AfvEquityLinkedHazardConvertibleReport {
    pub local_hazard_rate: f64,
    pub survival_probability: f64,
    pub default_probability: f64,
    pub martingale_compensated_drift: f64,
    pub post_default_spot: f64,
    pub post_default_conversion_value: f64,
    pub bond_recovery_value: f64,
    pub default_branch_payoff: f64,
    pub up_spot: f64,
    pub down_spot: f64,
    pub risk_neutral_up_prob: f64,
    pub survival_continuation_value: f64,
    pub pre_exercise_value: f64,
    pub parity_value: f64,
    pub node_convertible_value: f64,
}

/// Evaluate one Ayache--Forsyth--Vetzal / De Spiegeleer--Schoutens node.
/// The reported drift is the continuous-time compensation; the CRR probability
/// instead uses exact discrete conditional survival growth to preserve the
/// stock martingale including the fractional-drop default branch.
pub fn evaluate_afv_equity_linked_default_convertible_step(
    spec: &AfvEquityLinkedHazardConvertibleSpec,
) -> Result<AfvEquityLinkedHazardConvertibleReport, InstrumentError> {
    let finite_fields = [
        spec.spot,
        spec.reference_spot,
        spec.base_hazard_rate,
        spec.hazard_elasticity_p,
        spec.hazard_cap,
        spec.stock_drop_fraction_eta,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.volatility,
        spec.dt,
        spec.nominal,
        spec.conversion_ratio,
        spec.bond_recovery_rate,
        spec.continuation_up,
        spec.continuation_down,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.spot > 0.0
        && spec.reference_spot > 0.0
        && spec.base_hazard_rate >= 0.0
        && spec.hazard_elasticity_p >= 0.0
        && spec.hazard_cap > 0.0
        && spec.hazard_cap >= spec.base_hazard_rate
        && (0.0..=1.0).contains(&spec.stock_drop_fraction_eta)
        && spec.risk_free_rate > -0.05
        && spec.dividend_yield >= 0.0
        && spec.volatility > 0.0
        && spec.dt > 0.0
        && spec.nominal > 0.0
        && spec.conversion_ratio >= 0.0
        && (0.0..=1.0).contains(&spec.bond_recovery_rate)
        && spec.continuation_up >= 0.0
        && spec.continuation_down >= 0.0
        && spec.call_price.is_none_or(|c| c.is_finite() && c > 0.0)
        && spec.put_price.is_none_or(|p| p.is_finite() && p > 0.0)
        && spec
            .put_price
            .zip(spec.call_price)
            .is_none_or(|(p, c)| p <= c);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid AFV equity-linked hazard convertible spec".to_string(),
        ));
    }

    let local_hazard_rate = if spec.base_hazard_rate == 0.0 {
        0.0
    } else {
        let ratio = spec.reference_spot / spec.spot;
        let hazard_multiplier = if !ratio.is_finite() || ratio <= 0.0 {
            (spec.hazard_elasticity_p * brc_log_price_ratio(spec.reference_spot, spec.spot)).exp()
        } else {
            ratio.powf(spec.hazard_elasticity_p)
        };
        (spec.base_hazard_rate * hazard_multiplier).min(spec.hazard_cap)
    };
    let survival_probability = (-local_hazard_rate * spec.dt).exp();
    let default_probability = -(-local_hazard_rate * spec.dt).exp_m1();
    let martingale_compensated_drift = spec.risk_free_rate - spec.dividend_yield
        + local_hazard_rate * spec.stock_drop_fraction_eta;
    let post_default_spot = (1.0 - spec.stock_drop_fraction_eta) * spec.spot;
    let post_default_conversion_value = spec.conversion_ratio * post_default_spot;
    let bond_recovery_value = spec.bond_recovery_rate * spec.nominal;
    let default_branch_payoff = bond_recovery_value.max(post_default_conversion_value);

    let g_surv = ((spec.risk_free_rate - spec.dividend_yield) * spec.dt).exp()
        / survival_probability
        - (default_probability / survival_probability) * (1.0 - spec.stock_drop_fraction_eta);
    let u = (spec.volatility * spec.dt.sqrt()).exp();
    let d = 1.0 / u;
    let up_spot = spec.spot * u;
    let down_spot = spec.spot * d;
    let risk_neutral_up_prob = (g_surv - d) / (u - d);
    if !(risk_neutral_up_prob > 0.0 && risk_neutral_up_prob < 1.0) {
        return Err(InstrumentError::InvalidRequest(
            "AFV conditional survival probability must lie strictly between zero and one"
                .to_string(),
        ));
    }

    let df = (-spec.risk_free_rate * spec.dt).exp();
    let survival_continuation_value = df
        * (risk_neutral_up_prob * spec.continuation_up
            + (1.0 - risk_neutral_up_prob) * spec.continuation_down);
    let pre_exercise_value = survival_probability * survival_continuation_value
        + df * default_probability * default_branch_payoff;
    let parity_value = spec.conversion_ratio * spec.spot;
    let capped_by_call = match spec.call_price {
        Some(c) => pre_exercise_value.min(c.max(parity_value)),
        None => pre_exercise_value,
    };
    let floored_by_put = match spec.put_price {
        Some(p) => capped_by_call.max(p),
        None => capped_by_call,
    };
    let node_convertible_value = floored_by_put.max(parity_value);
    let report = AfvEquityLinkedHazardConvertibleReport {
        local_hazard_rate,
        survival_probability,
        default_probability,
        martingale_compensated_drift,
        post_default_spot,
        post_default_conversion_value,
        bond_recovery_value,
        default_branch_payoff,
        up_spot,
        down_spot,
        risk_neutral_up_prob,
        survival_continuation_value,
        pre_exercise_value,
        parity_value,
        node_convertible_value,
    };
    let numeric_fields = [
        report.local_hazard_rate,
        report.survival_probability,
        report.default_probability,
        report.martingale_compensated_drift,
        report.post_default_spot,
        report.post_default_conversion_value,
        report.bond_recovery_value,
        report.default_branch_payoff,
        report.up_spot,
        report.down_spot,
        report.risk_neutral_up_prob,
        report.survival_continuation_value,
        report.pre_exercise_value,
        report.parity_value,
        report.node_convertible_value,
    ];
    if numeric_fields.iter().any(|value| !value.is_finite())
        || up_spot < f64::MIN_POSITIVE
        || down_spot < f64::MIN_POSITIVE
        || (spec.conversion_ratio != 0.0 && parity_value < f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::InvalidRequest(
            "AFV equity-linked hazard convertible result is non-finite".to_string(),
        ));
    }
    Ok(report)
}

/// One CRR step of the Tsiveriotis-Fernandes cash-only convertible bond
/// decomposition, with child total/debt values supplied by the caller.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TsiveriotisFernandesCoupledCocbStepSpec {
    pub spot_node_s: f64,
    pub conversion_ratio: f64,
    pub call_trigger_price_per_100: Option<f64>,
    pub put_floor_price_per_100: Option<f64>,
    pub step_coupon_cash_per_100: f64,
    pub step_years_dt: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub up_child_total_cb_value: f64,
    pub down_child_total_cb_value: f64,
    pub up_child_cocb_debt_value: f64,
    pub down_child_cocb_debt_value: f64,
}

/// Coupled continuation and exercise values. Omicron is the local spread
/// derivative per basis point, holding child values and the node regime fixed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TsiveriotisFernandesCoupledCocbStepReport {
    pub crr_up_factor_u: f64,
    pub crr_down_factor_d: f64,
    pub risk_neutral_up_prob_p: f64,
    pub conversion_parity_value: f64,
    pub continuation_total_cb_value: f64,
    pub continuation_cocb_debt_value: f64,
    pub continuation_equity_component_value: f64,
    pub node_total_cb_value: f64,
    pub node_cocb_debt_value: f64,
    pub node_equity_component_value: f64,
    pub cocb_debt_weight_fraction: f64,
    pub effective_blended_discount_rate: f64,
    pub is_converted_at_node: bool,
    pub is_called_at_node: bool,
    pub is_put_at_node: bool,
    pub credit_spread_discount_haircut_vs_risk_free: f64,
    pub analytical_node_omicron_per_1bp: f64,
}

/// Discount cash-only debt plus the step-end coupon at the risky rate, and
/// equity at the risk-free rate. Apply call, put, then conversion boundaries.
/// The blended rate is diagnostic; it does not replace coupled discounting.
pub fn evaluate_tsiveriotis_fernandes_coupled_cocb_step(
    spec: &TsiveriotisFernandesCoupledCocbStepSpec,
) -> Result<TsiveriotisFernandesCoupledCocbStepReport, InstrumentError> {
    let finite_fields = [
        spec.spot_node_s,
        spec.conversion_ratio,
        spec.step_coupon_cash_per_100,
        spec.step_years_dt,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.up_child_total_cb_value,
        spec.down_child_total_cb_value,
        spec.up_child_cocb_debt_value,
        spec.down_child_cocb_debt_value,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.spot_node_s > 0.0
        && spec.conversion_ratio > 0.0
        && (0.0..=50.0).contains(&spec.step_coupon_cash_per_100)
        && (1e-5..=2.0).contains(&spec.step_years_dt)
        && (-0.05..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.50).contains(&spec.credit_spread)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.02..=2.0).contains(&spec.equity_volatility)
        && spec.up_child_total_cb_value >= 0.0
        && spec.down_child_total_cb_value >= 0.0
        && spec.up_child_cocb_debt_value >= 0.0
        && spec.up_child_cocb_debt_value <= spec.up_child_total_cb_value + 1e-9
        && spec.down_child_cocb_debt_value >= 0.0
        && spec.down_child_cocb_debt_value <= spec.down_child_total_cb_value + 1e-9
        && spec
            .call_trigger_price_per_100
            .is_none_or(|call| call.is_finite() && call > 0.0)
        && spec
            .put_floor_price_per_100
            .is_none_or(|put| put.is_finite() && put > 0.0)
        && spec
            .call_trigger_price_per_100
            .zip(spec.put_floor_price_per_100)
            .is_none_or(|(call, put)| put <= call);
    if !valid {
        return Err(InstrumentError::InvalidInput(
            "Tsiveriotis-Fernandes coupled COCB step input is invalid".into(),
        ));
    }
    let dt = spec.step_years_dt;
    let sqrt_dt = dt.sqrt();
    let crr_up_factor_u = (spec.equity_volatility * sqrt_dt).exp();
    let crr_down_factor_d = 1.0 / crr_up_factor_u;
    let a = ((spec.risk_free_rate - spec.dividend_yield) * dt).exp();
    let crr_factor_gap = if spec.equity_volatility * sqrt_dt < 1e-4 {
        2.0 * (spec.equity_volatility * sqrt_dt).sinh()
    } else {
        crr_up_factor_u - crr_down_factor_d
    };
    let risk_neutral_up_prob_p = (a - crr_down_factor_d) / crr_factor_gap;
    if !(0.0..=1.0).contains(&risk_neutral_up_prob_p) {
        return Err(InstrumentError::InvalidInput(
            "Tsiveriotis-Fernandes CRR probability is outside [0, 1]".into(),
        ));
    }
    let q_down = 1.0 - risk_neutral_up_prob_p;
    let df_rf = (-spec.risk_free_rate * dt).exp();
    let df_risky = (-(spec.risk_free_rate + spec.credit_spread) * dt).exp();
    let e_v = risk_neutral_up_prob_p * spec.up_child_total_cb_value
        + q_down * spec.down_child_total_cb_value;
    let up_debt = spec
        .up_child_cocb_debt_value
        .min(spec.up_child_total_cb_value);
    let down_debt = spec
        .down_child_cocb_debt_value
        .min(spec.down_child_total_cb_value);
    let e_u = (risk_neutral_up_prob_p * up_debt + q_down * down_debt).min(e_v);
    if !e_v.is_finite() || !e_u.is_finite() || !(e_v + spec.step_coupon_cash_per_100).is_finite() {
        return Err(InstrumentError::InvalidInput(
            "Tsiveriotis-Fernandes coupled COCB step result is non-finite".into(),
        ));
    }
    let e_eq = (e_v - e_u).max(0.0);
    let continuation_cocb_debt_value = df_risky * (e_u + spec.step_coupon_cash_per_100);
    let continuation_equity_component_value = df_rf * e_eq;
    let continuation_total_cb_value =
        continuation_cocb_debt_value + continuation_equity_component_value;
    let risk_free_continuation_value = df_rf * (e_v + spec.step_coupon_cash_per_100);
    let credit_spread_discount_haircut_vs_risk_free = if spec.credit_spread * dt < 1e-4 {
        -df_rf * (-spec.credit_spread * dt).exp_m1() * (e_u + spec.step_coupon_cash_per_100)
    } else {
        (risk_free_continuation_value - continuation_total_cb_value).max(0.0)
    };
    let conversion_parity_value = spec.conversion_ratio * spec.spot_node_s;
    if spec.conversion_ratio > 0.0 && conversion_parity_value < f64::MIN_POSITIVE {
        return Err(InstrumentError::InvalidInput(
            "Tsiveriotis-Fernandes conversion parity is underflowed".into(),
        ));
    }

    let mut node_total_cb_value = continuation_total_cb_value;
    let mut node_cocb_debt_value = continuation_cocb_debt_value;
    let mut is_called_at_node = false;
    let mut is_put_at_node = false;
    let mut is_converted_at_node = false;
    if let Some(call_price) = spec.call_trigger_price_per_100
        && node_total_cb_value > call_price + 1e-12
    {
        node_total_cb_value = call_price;
        node_cocb_debt_value = call_price;
        is_called_at_node = true;
    }
    if let Some(put_price) = spec.put_floor_price_per_100
        && put_price > node_total_cb_value + 1e-12
    {
        node_total_cb_value = put_price;
        node_cocb_debt_value = put_price;
        is_put_at_node = true;
        is_called_at_node = false;
    }
    if conversion_parity_value >= node_total_cb_value - 1e-12 {
        node_total_cb_value = conversion_parity_value;
        node_cocb_debt_value = 0.0;
        is_converted_at_node = true;
        is_called_at_node = false;
        is_put_at_node = false;
    }
    let node_equity_component_value = (node_total_cb_value - node_cocb_debt_value).max(0.0);
    let cocb_debt_weight_fraction = if node_total_cb_value > 0.0 {
        (node_cocb_debt_value / node_total_cb_value).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let cont_debt_weight = if continuation_total_cb_value > 0.0 {
        (continuation_cocb_debt_value / continuation_total_cb_value).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let effective_blended_discount_rate =
        spec.risk_free_rate + spec.credit_spread * cont_debt_weight;
    let analytical_node_omicron_per_1bp =
        if !is_converted_at_node && !is_called_at_node && !is_put_at_node {
            -1e-4 * dt * continuation_cocb_debt_value
        } else {
            0.0
        };
    let report = TsiveriotisFernandesCoupledCocbStepReport {
        crr_up_factor_u,
        crr_down_factor_d,
        risk_neutral_up_prob_p,
        conversion_parity_value,
        continuation_total_cb_value,
        continuation_cocb_debt_value,
        continuation_equity_component_value,
        node_total_cb_value,
        node_cocb_debt_value,
        node_equity_component_value,
        cocb_debt_weight_fraction,
        effective_blended_discount_rate,
        is_converted_at_node,
        is_called_at_node,
        is_put_at_node,
        credit_spread_discount_haircut_vs_risk_free,
        analytical_node_omicron_per_1bp,
    };
    if [
        report.crr_up_factor_u,
        report.crr_down_factor_d,
        report.risk_neutral_up_prob_p,
        report.conversion_parity_value,
        report.continuation_total_cb_value,
        report.continuation_cocb_debt_value,
        report.continuation_equity_component_value,
        report.node_total_cb_value,
        report.node_cocb_debt_value,
        report.node_equity_component_value,
        report.cocb_debt_weight_fraction,
        report.effective_blended_discount_rate,
        report.credit_spread_discount_haircut_vs_risk_free,
        report.analytical_node_omicron_per_1bp,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidInput(
            "Tsiveriotis-Fernandes coupled COCB step result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Correlated equity/Vasicek inputs for a European exchange-option approximation.
/// Credit is a deterministic spread; calls, puts, early conversion, and default recovery
/// are outside this diagnostic rather than a full convertible optimal-stopping model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrennanSchwartzTwoFactorConvertibleSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub initial_short_rate_r0: f64,
    pub rate_mean_reversion_kappa: f64,
    pub rate_long_run_mean_theta: f64,
    pub rate_volatility_sigma_r: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility_sigma_s: f64,
    pub equity_rate_correlation_rho: f64,
}

/// Variance decomposition and sensitivity to the initial short rate.
/// The one-factor comparator retains the same Vasicek floor but omits rate variance.
/// Compression is the ratio of dollar rhos, not of price-normalized durations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BrennanSchwartzTwoFactorConvertibleReport {
    pub vasicek_zcb_price: f64,
    pub vasicek_duration_loading_b_t: f64,
    pub risky_straight_bond_floor: f64,
    pub conversion_parity: f64,
    pub pure_equity_total_variance: f64,
    pub equity_rate_covariance_variance_contribution: f64,
    pub stochastic_rate_floor_variance_contribution: f64,
    pub two_factor_effective_volatility: f64,
    pub one_factor_constant_rate_convertible_value: f64,
    pub two_factor_brennan_schwartz_convertible_value: f64,
    pub stochastic_rate_valuation_adjustment: f64,
    pub straight_bond_rate_rho_per_1bp: f64,
    pub convertible_rate_rho_per_1bp: f64,
    pub effective_duration_compression_ratio: f64,
}

fn vasicek_zcb_and_b(tau: f64, r0: f64, kappa: f64, theta: f64, sigma_r: f64) -> (f64, f64) {
    let x = kappa * tau;
    let b_tau = if x.abs() < 1e-4 {
        tau * (1.0 - 0.5 * x + x * x / 6.0 - x * x * x / 24.0 + x.powi(4) / 120.0)
    } else {
        -(-x).exp_m1() / kappa
    };
    let r_inf = theta - 0.5 * sigma_r * sigma_r / (kappa * kappa);
    let log_a = r_inf * (b_tau - tau) - (sigma_r * sigma_r / (4.0 * kappa)) * b_tau * b_tau;
    let p_tau = (log_a - b_tau * r0).exp();
    (p_tau, b_tau)
}

/// Evaluate the prescribed two-factor integrated-variance approximation using
/// equally spaced coupons and an analytical initial-short-rate floor derivative.
pub fn evaluate_brennan_schwartz_two_factor_convertible(
    spec: &BrennanSchwartzTwoFactorConvertibleSpec,
) -> Result<BrennanSchwartzTwoFactorConvertibleReport, InstrumentError> {
    let finite_fields = [
        spec.spot_price,
        spec.par_value,
        spec.conversion_ratio,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.initial_short_rate_r0,
        spec.rate_mean_reversion_kappa,
        spec.rate_long_run_mean_theta,
        spec.rate_volatility_sigma_r,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility_sigma_s,
        spec.equity_rate_correlation_rho,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.par_value > 0.0
        && spec.conversion_ratio > 0.0
        && (0.0..=0.30).contains(&spec.annual_coupon_rate)
        && (0.10..=30.0).contains(&spec.maturity_years)
        && (-0.03..=0.25).contains(&spec.initial_short_rate_r0)
        && (0.01..=5.0).contains(&spec.rate_mean_reversion_kappa)
        && (-0.02..=0.25).contains(&spec.rate_long_run_mean_theta)
        && (0.001..=0.15).contains(&spec.rate_volatility_sigma_r)
        && (0.0..=0.30).contains(&spec.credit_spread)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.02..=1.50).contains(&spec.equity_volatility_sigma_s)
        && (-0.98..=0.98).contains(&spec.equity_rate_correlation_rho);
    if !valid {
        return Err(InstrumentError::InvalidParameter(
            "Brennan-Schwartz two-factor convertible input is invalid".into(),
        ));
    }
    let (vasicek_zcb_price, vasicek_duration_loading_b_t) = vasicek_zcb_and_b(
        spec.maturity_years,
        spec.initial_short_rate_r0,
        spec.rate_mean_reversion_kappa,
        spec.rate_long_run_mean_theta,
        spec.rate_volatility_sigma_r,
    );
    let n_periods = (spec.maturity_years.ceil() as usize).max(1);
    let dt = spec.maturity_years / (n_periods as f64);
    let coupon = spec.par_value * spec.annual_coupon_rate * dt;
    let mut risky_straight_bond_floor = 0.0;
    let mut d_floor_dr0 = 0.0;
    for j in 1..=n_periods {
        let t_j = j as f64 * dt;
        let (p_j, b_j) = vasicek_zcb_and_b(
            t_j,
            spec.initial_short_rate_r0,
            spec.rate_mean_reversion_kappa,
            spec.rate_long_run_mean_theta,
            spec.rate_volatility_sigma_r,
        );
        let risky_df_j = p_j * (-spec.credit_spread * t_j).exp();
        risky_straight_bond_floor += coupon * risky_df_j;
        d_floor_dr0 -= coupon * b_j * risky_df_j;
        if j == n_periods {
            risky_straight_bond_floor += spec.par_value * risky_df_j;
            d_floor_dr0 -= spec.par_value * b_j * risky_df_j;
        }
    }
    let pure_equity_total_variance =
        spec.equity_volatility_sigma_s * spec.equity_volatility_sigma_s * spec.maturity_years;
    let x = spec.rate_mean_reversion_kappa * spec.maturity_years;
    let equity_rate_covariance_variance_contribution = if x.abs() < 1e-3 {
        spec.equity_rate_correlation_rho
            * spec.equity_volatility_sigma_s
            * spec.rate_volatility_sigma_r
            * spec.maturity_years
            * spec.maturity_years
            * (1.0 - x / 3.0 + x * x / 12.0)
    } else {
        (2.0 * spec.equity_rate_correlation_rho
            * spec.equity_volatility_sigma_s
            * spec.rate_volatility_sigma_r
            / spec.rate_mean_reversion_kappa)
            * (spec.maturity_years - vasicek_duration_loading_b_t)
    };
    let stochastic_rate_floor_variance_contribution = if x.abs() < 1e-3 {
        spec.rate_volatility_sigma_r
            * spec.rate_volatility_sigma_r
            * spec.maturity_years.powi(3)
            * (1.0 / 3.0 - 0.25 * x + 7.0 * x * x / 60.0)
    } else {
        (spec.rate_volatility_sigma_r * spec.rate_volatility_sigma_r
            / (2.0 * spec.rate_mean_reversion_kappa.powi(3)))
            * (2.0 * x - 3.0 + 4.0 * (-x).exp() - (-2.0 * x).exp())
    };
    let raw_total_var_2f = pure_equity_total_variance
        + equity_rate_covariance_variance_contribution
        + stochastic_rate_floor_variance_contribution;
    if !raw_total_var_2f.is_finite() || raw_total_var_2f <= 0.0 {
        return Err(InstrumentError::InvalidParameter(
            "Brennan-Schwartz two-factor convertible result is non-finite".into(),
        ));
    }
    let total_var_2f = raw_total_var_2f.max(1e-12);
    let two_factor_effective_volatility = (total_var_2f / spec.maturity_years).sqrt();
    let conversion_parity = spec.conversion_ratio * spec.spot_price;
    let forward_parity_pv = conversion_parity * (-spec.dividend_yield * spec.maturity_years).exp();
    if [
        vasicek_zcb_price,
        risky_straight_bond_floor,
        -d_floor_dr0,
        conversion_parity,
        forward_parity_pv,
    ]
    .iter()
    .any(|value| !value.is_finite() || *value < f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::InvalidParameter(
            "Brennan-Schwartz two-factor convertible result is non-finite".into(),
        ));
    }
    let log_ratio = brc_log_price_ratio(forward_parity_pv, risky_straight_bond_floor);
    if !log_ratio.is_finite() {
        return Err(InstrumentError::InvalidParameter(
            "Brennan-Schwartz two-factor convertible result is non-finite".into(),
        ));
    }
    let d1_1f = (log_ratio + 0.5 * pure_equity_total_variance) / pure_equity_total_variance.sqrt();
    let d2_1f = d1_1f - pure_equity_total_variance.sqrt();
    let raw_call_1f =
        forward_parity_pv * norm_cdf(d1_1f) - risky_straight_bond_floor * norm_cdf(d2_1f);
    if !raw_call_1f.is_finite() {
        return Err(InstrumentError::InvalidParameter(
            "Brennan-Schwartz two-factor convertible result is non-finite".into(),
        ));
    }
    let one_factor_constant_rate_convertible_value =
        risky_straight_bond_floor + raw_call_1f.max(0.0);
    let sigma_2f_sqrt_t = total_var_2f.sqrt();
    let d1_2f = (log_ratio + 0.5 * total_var_2f) / sigma_2f_sqrt_t;
    let d2_2f = d1_2f - sigma_2f_sqrt_t;
    let raw_call_2f =
        forward_parity_pv * norm_cdf(d1_2f) - risky_straight_bond_floor * norm_cdf(d2_2f);
    if !raw_call_2f.is_finite() {
        return Err(InstrumentError::InvalidParameter(
            "Brennan-Schwartz two-factor convertible result is non-finite".into(),
        ));
    }
    let two_factor_brennan_schwartz_convertible_value =
        risky_straight_bond_floor + raw_call_2f.max(0.0);
    let stochastic_rate_valuation_adjustment =
        two_factor_brennan_schwartz_convertible_value - one_factor_constant_rate_convertible_value;
    let effective_duration_compression_ratio = (1.0 - norm_cdf(d2_2f)).clamp(1e-6, 1.0);
    let straight_bond_rate_rho_per_1bp = d_floor_dr0 * 1e-4;
    let convertible_rate_rho_per_1bp =
        straight_bond_rate_rho_per_1bp * effective_duration_compression_ratio;
    let report = BrennanSchwartzTwoFactorConvertibleReport {
        vasicek_zcb_price,
        vasicek_duration_loading_b_t,
        risky_straight_bond_floor,
        conversion_parity,
        pure_equity_total_variance,
        equity_rate_covariance_variance_contribution,
        stochastic_rate_floor_variance_contribution,
        two_factor_effective_volatility,
        one_factor_constant_rate_convertible_value,
        two_factor_brennan_schwartz_convertible_value,
        stochastic_rate_valuation_adjustment,
        straight_bond_rate_rho_per_1bp,
        convertible_rate_rho_per_1bp,
        effective_duration_compression_ratio,
    };
    if [
        report.vasicek_zcb_price,
        report.vasicek_duration_loading_b_t,
        report.risky_straight_bond_floor,
        report.conversion_parity,
        report.pure_equity_total_variance,
        report.equity_rate_covariance_variance_contribution,
        report.stochastic_rate_floor_variance_contribution,
        report.two_factor_effective_volatility,
        report.one_factor_constant_rate_convertible_value,
        report.two_factor_brennan_schwartz_convertible_value,
        report.stochastic_rate_valuation_adjustment,
        report.straight_bond_rate_rho_per_1bp,
        report.convertible_rate_rho_per_1bp,
        report.effective_duration_compression_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::InvalidParameter(
            "Brennan-Schwartz two-factor convertible result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Flat-CDS and equity-skew inputs for an Andersen--Buffum-inspired proxy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AndersenBuffumCreditEquitySkewCalibrationSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub coupon_rate: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub market_cds_par_spread: f64,
    pub bond_recovery_rate: f64,
    pub stock_drop_on_default_eta: f64,
    pub market_atm_implied_vol: f64,
    pub market_log_moneyness_skew_slope: f64,
    pub credit_skew_attribution_fraction: f64,
}

/// Jump-variance stripping, bounded hazard elasticity, and European value proxies.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AndersenBuffumCreditEquitySkewCalibrationReport {
    pub implied_base_hazard_rate_lambda0: f64,
    pub default_jump_variance_contribution: f64,
    pub stripped_clean_diffusion_volatility: f64,
    pub constant_hazard_baseline_skew_slope: f64,
    pub calibrated_hazard_elasticity_p: f64,
    pub downside_90pct_strike_hazard_rate: f64,
    pub upside_110pct_strike_hazard_rate: f64,
    pub downside_90pct_effective_implied_vol: f64,
    pub upside_110pct_effective_implied_vol: f64,
    pub uncalibrated_double_counted_convertible_value: f64,
    pub calibrated_andersen_buffum_convertible_value: f64,
    pub variance_stripping_valuation_adjustment: f64,
}

/// Apply the specified scalar calibration and risky-floor-plus-call valuation.
/// This is not a joint CDS-curve/option-surface solver or a callable CB PDE;
/// elasticity clipping can prevent an exact skew match. The strike-hazard
/// valuation convention is retained independently of the wing diagnostics.
pub fn evaluate_andersen_buffum_credit_equity_skew_calibration(
    spec: &AndersenBuffumCreditEquitySkewCalibrationSpec,
) -> Result<AndersenBuffumCreditEquitySkewCalibrationReport, InstrumentError> {
    let finite_fields = [
        spec.spot_price,
        spec.par_value,
        spec.conversion_ratio,
        spec.coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.market_cds_par_spread,
        spec.bond_recovery_rate,
        spec.stock_drop_on_default_eta,
        spec.market_atm_implied_vol,
        spec.market_log_moneyness_skew_slope,
        spec.credit_skew_attribution_fraction,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.spot_price <= 10_000.0
        && spec.par_value >= 10.0
        && spec.par_value <= 100_000.0
        && spec.conversion_ratio >= 0.01
        && spec.conversion_ratio <= 1_000.0
        && (0.0..=0.25).contains(&spec.coupon_rate)
        && (0.25..=30.0).contains(&spec.maturity_years)
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.20).contains(&spec.dividend_yield)
        && (0.0005..=0.25).contains(&spec.market_cds_par_spread)
        && (0.0..=0.90).contains(&spec.bond_recovery_rate)
        && (0.05..=1.0).contains(&spec.stock_drop_on_default_eta)
        && (0.05..=1.50).contains(&spec.market_atm_implied_vol)
        && (-1.50..=-0.01).contains(&spec.market_log_moneyness_skew_slope)
        && (0.10..=1.0).contains(&spec.credit_skew_attribution_fraction)
        && (spec.market_cds_par_spread / (1.0 - spec.bond_recovery_rate))
            * spec.stock_drop_on_default_eta
            * spec.stock_drop_on_default_eta
            < 0.95 * spec.market_atm_implied_vol * spec.market_atm_implied_vol;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid Andersen-Buffum credit-equity skew calibration specification".to_string(),
        ));
    }
    let implied_base_hazard_rate_lambda0 =
        spec.market_cds_par_spread / (1.0 - spec.bond_recovery_rate);
    let default_jump_variance_contribution = implied_base_hazard_rate_lambda0
        * spec.stock_drop_on_default_eta
        * spec.stock_drop_on_default_eta;
    let atm_var = spec.market_atm_implied_vol * spec.market_atm_implied_vol;
    let stripped_clean_diffusion_volatility = (atm_var - default_jump_variance_contribution)
        .max(1e-6)
        .sqrt();
    let constant_hazard_baseline_skew_slope = -default_jump_variance_contribution
        / (spec.market_atm_implied_vol * (1.0 + 0.5 * atm_var * spec.maturity_years));
    let target_credit_skew_mag =
        (spec.credit_skew_attribution_fraction * spec.market_log_moneyness_skew_slope).abs();
    let base_skew_mag = constant_hazard_baseline_skew_slope.abs();
    let calibrated_hazard_elasticity_p =
        ((2.0 * spec.market_atm_implied_vol * (target_credit_skew_mag - base_skew_mag).max(0.0))
            / (implied_base_hazard_rate_lambda0
                * spec.stock_drop_on_default_eta
                * stripped_clean_diffusion_volatility
                * spec.maturity_years.sqrt()))
        .clamp(0.0, 4.0);
    let downside_90pct_strike_hazard_rate =
        implied_base_hazard_rate_lambda0 * (1.0 / 0.90_f64).powf(calibrated_hazard_elasticity_p);
    let upside_110pct_strike_hazard_rate =
        implied_base_hazard_rate_lambda0 * (1.0 / 1.10_f64).powf(calibrated_hazard_elasticity_p);
    let downside_90pct_effective_implied_vol = (stripped_clean_diffusion_volatility.powi(2)
        + downside_90pct_strike_hazard_rate * spec.stock_drop_on_default_eta.powi(2))
    .sqrt();
    let upside_110pct_effective_implied_vol = (stripped_clean_diffusion_volatility.powi(2)
        + upside_110pct_strike_hazard_rate * spec.stock_drop_on_default_eta.powi(2))
    .sqrt();
    let risky_yield = spec.risk_free_rate + spec.market_cds_par_spread;
    let annuity_factor = cont_annuity(risky_yield, spec.maturity_years);
    let bond_floor = spec.par_value * spec.coupon_rate * annuity_factor
        + spec.par_value * (-risky_yield * spec.maturity_years).exp();
    let effective_strike =
        (bond_floor * (spec.risk_free_rate * spec.maturity_years).exp()) / spec.conversion_ratio;
    if !bond_floor.is_finite()
        || !effective_strike.is_finite()
        || bond_floor < f64::MIN_POSITIVE
        || effective_strike < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Andersen-Buffum credit-equity skew calibration floor or strike is invalid".into(),
        ));
    }
    let spot_to_strike = spec.spot_price / effective_strike;
    let strike_hazard = if calibrated_hazard_elasticity_p == 0.0 {
        implied_base_hazard_rate_lambda0.min(5.0)
    } else if spot_to_strike > 0.0 && spot_to_strike.is_finite() {
        (implied_base_hazard_rate_lambda0 * spot_to_strike.powf(calibrated_hazard_elasticity_p))
            .min(5.0)
    } else {
        (implied_base_hazard_rate_lambda0.ln()
            + calibrated_hazard_elasticity_p
                * brc_log_price_ratio(spec.spot_price, effective_strike))
        .exp()
        .min(5.0)
    };
    let calibrated_strike_vol = (stripped_clean_diffusion_volatility.powi(2)
        + strike_hazard * spec.stock_drop_on_default_eta.powi(2))
    .sqrt();
    let uncalibrated_double_vol = (atm_var + default_jump_variance_contribution).sqrt();
    let uncalibrated_double_counted_convertible_value = bond_floor
        + spec.conversion_ratio
            * de_spiegeleer_bsm_call(
                spec.spot_price,
                effective_strike,
                spec.dividend_yield,
                spec.maturity_years,
                spec.risk_free_rate,
                uncalibrated_double_vol,
            );
    let calibrated_andersen_buffum_convertible_value = bond_floor
        + spec.conversion_ratio
            * de_spiegeleer_bsm_call(
                spec.spot_price,
                effective_strike,
                spec.dividend_yield,
                spec.maturity_years,
                spec.risk_free_rate,
                calibrated_strike_vol,
            );
    let variance_stripping_valuation_adjustment = calibrated_andersen_buffum_convertible_value
        - uncalibrated_double_counted_convertible_value;
    let report = AndersenBuffumCreditEquitySkewCalibrationReport {
        implied_base_hazard_rate_lambda0,
        default_jump_variance_contribution,
        stripped_clean_diffusion_volatility,
        constant_hazard_baseline_skew_slope,
        calibrated_hazard_elasticity_p,
        downside_90pct_strike_hazard_rate,
        upside_110pct_strike_hazard_rate,
        downside_90pct_effective_implied_vol,
        upside_110pct_effective_implied_vol,
        uncalibrated_double_counted_convertible_value,
        calibrated_andersen_buffum_convertible_value,
        variance_stripping_valuation_adjustment,
    };
    if [
        report.implied_base_hazard_rate_lambda0,
        report.default_jump_variance_contribution,
        report.stripped_clean_diffusion_volatility,
        report.constant_hazard_baseline_skew_slope,
        report.calibrated_hazard_elasticity_p,
        report.downside_90pct_strike_hazard_rate,
        report.upside_110pct_strike_hazard_rate,
        report.downside_90pct_effective_implied_vol,
        report.upside_110pct_effective_implied_vol,
        report.uncalibrated_double_counted_convertible_value,
        report.calibrated_andersen_buffum_convertible_value,
        report.variance_stripping_valuation_adjustment,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(InstrumentError::Valuation(
            "Andersen-Buffum credit-equity skew calibration result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Perpetual firm-value scenario in consistent currency units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LelandEndogenousDefaultConvertibleSpec {
    pub firm_asset_value: f64,
    pub nominal: f64,
    pub continuous_coupon_amount: f64,
    pub conversion_ownership_fraction: f64,
    pub call_price: f64,
    pub risk_free_rate: f64,
    pub asset_payout_rate: f64,
    pub asset_volatility: f64,
    pub corporate_tax_rate: f64,
    pub bankruptcy_cost_fraction: f64,
}

/// Default, tax, debt, and two-boundary conversion diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LelandEndogenousDefaultConvertibleReport {
    pub negative_characteristic_root: f64,
    pub positive_characteristic_root: f64,
    pub endogenous_default_barrier: f64,
    pub distance_to_default_ratio: f64,
    pub hitting_default_arrow_debreu_price: f64,
    pub straight_perpetual_debt_floor: f64,
    pub perpetual_tax_shield_value: f64,
    pub perpetual_bankruptcy_cost_value: f64,
    pub total_levered_firm_value: f64,
    pub endogenous_conversion_barrier: f64,
    pub hitting_conversion_before_default_price: f64,
    pub conversion_option_value: f64,
    pub convertible_bond_value: f64,
    pub residual_equity_value: f64,
    pub par_equivalent_credit_spread: f64,
}

fn validate_leland_endogenous_default_convertible_spec(
    spec: &LelandEndogenousDefaultConvertibleSpec,
) -> Result<(), InstrumentError> {
    let valid = [
        spec.firm_asset_value,
        spec.nominal,
        spec.continuous_coupon_amount,
        spec.conversion_ownership_fraction,
        spec.call_price,
        spec.risk_free_rate,
        spec.asset_payout_rate,
        spec.asset_volatility,
        spec.corporate_tax_rate,
        spec.bankruptcy_cost_fraction,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.firm_asset_value > 0.0
        && spec.nominal > 0.0
        && spec.continuous_coupon_amount > 0.0
        && spec.conversion_ownership_fraction > 0.0
        && spec.conversion_ownership_fraction < 1.0
        && spec.call_price >= spec.nominal
        && spec.risk_free_rate > 0.0
        && spec.risk_free_rate <= 0.50
        && (0.0..=0.50).contains(&spec.asset_payout_rate)
        && spec.asset_volatility > 0.0
        && spec.asset_volatility <= 3.0
        && (0.0..1.0).contains(&spec.corporate_tax_rate)
        && (0.0..=1.0).contains(&spec.bankruptcy_cost_fraction);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid Leland endogenous default convertible spec".to_string(),
        ));
    }
    Ok(())
}

/// Leland-inspired perpetual debt with a prescribed upper conversion boundary.
/// Retains the supplied `mu +/- sqrt(mu^2 + 2r/sigma^2)` exponent convention;
/// these are not the roots of the standard GBM ODE with drift `r - delta`.
/// The upper boundary is a scenario rule, not a solved optimal-stopping game.
pub fn evaluate_leland_endogenous_default_convertible(
    spec: &LelandEndogenousDefaultConvertibleSpec,
) -> Result<LelandEndogenousDefaultConvertibleReport, InstrumentError> {
    validate_leland_endogenous_default_convertible_spec(spec)?;
    let variance = spec.asset_volatility * spec.asset_volatility;
    let mu = (spec.risk_free_rate - spec.asset_payout_rate - 0.5 * variance) / variance;
    let discriminant = (mu * mu + 2.0 * spec.risk_free_rate / variance).sqrt();
    let raw_neg_root = mu - discriminant;
    let negative_characteristic_root = if raw_neg_root < 0.0 && raw_neg_root.is_finite() {
        raw_neg_root
    } else if mu > 0.0 && discriminant.is_finite() {
        -2.0 * (spec.risk_free_rate / variance) / (mu + discriminant)
    } else {
        raw_neg_root
    };
    let positive_characteristic_root = mu + discriminant;
    let x = -negative_characteristic_root;
    let endogenous_default_barrier =
        ((1.0 - spec.corporate_tax_rate) * spec.continuous_coupon_amount / spec.risk_free_rate)
            * (x / (x + 1.0));
    if !negative_characteristic_root.is_finite()
        || !positive_characteristic_root.is_finite()
        || negative_characteristic_root >= 0.0
        || positive_characteristic_root <= 0.0
        || !endogenous_default_barrier.is_finite()
        || endogenous_default_barrier <= 0.0
    {
        return Err(InstrumentError::Valuation(
            "non-finite or degenerate Leland endogenous default convertible boundaries".to_string(),
        ));
    }
    if spec.firm_asset_value <= endogenous_default_barrier {
        return Err(InstrumentError::InvalidRequest(
            "firm_asset_value must exceed endogenous_default_barrier".to_string(),
        ));
    }
    let distance_to_default_ratio = spec.firm_asset_value / endogenous_default_barrier;
    let hitting_default_arrow_debreu_price =
        distance_to_default_ratio.powf(negative_characteristic_root);
    let perpetuity = spec.continuous_coupon_amount / spec.risk_free_rate;
    let straight_perpetual_debt_floor = perpetuity * (1.0 - hitting_default_arrow_debreu_price)
        + (1.0 - spec.bankruptcy_cost_fraction)
            * endogenous_default_barrier
            * hitting_default_arrow_debreu_price;
    let perpetual_tax_shield_value = spec.corporate_tax_rate * spec.continuous_coupon_amount
        / spec.risk_free_rate
        * (1.0 - hitting_default_arrow_debreu_price);
    let perpetual_bankruptcy_cost_value = spec.bankruptcy_cost_fraction
        * endogenous_default_barrier
        * hitting_default_arrow_debreu_price;
    let total_levered_firm_value =
        spec.firm_asset_value + perpetual_tax_shield_value - perpetual_bankruptcy_cost_value;
    let endogenous_conversion_barrier = (spec.call_price / spec.conversion_ownership_fraction)
        .max(perpetuity / spec.conversion_ownership_fraction)
        .max(1.05 * endogenous_default_barrier);
    let (hitting_conversion_before_default_price, conversion_option_value) =
        if spec.firm_asset_value >= endogenous_conversion_barrier {
            let conversion_value = spec.conversion_ownership_fraction * spec.firm_asset_value;
            (
                1.0,
                (conversion_value - straight_perpetual_debt_floor).max(0.0),
            )
        } else {
            let log_v_vb = distance_to_default_ratio.ln();
            let log_vc_vb = (endogenous_conversion_barrier / endogenous_default_barrier).ln();
            let span = positive_characteristic_root - negative_characteristic_root;
            // All exponential arguments are nonpositive; exp_m1 also preserves
            // the vanishing lower-boundary numerator without cancellation.
            let hitting_price = (spec.firm_asset_value / endogenous_conversion_barrier)
                .powf(positive_characteristic_root)
                * (-(-span * log_v_vb).exp_m1())
                / (-(-span * log_vc_vb).exp_m1());
            let p_default_at_conversion = (endogenous_conversion_barrier
                / endogenous_default_barrier)
                .powf(negative_characteristic_root);
            let debt_at_conversion = perpetuity * (1.0 - p_default_at_conversion)
                + (1.0 - spec.bankruptcy_cost_fraction)
                    * endogenous_default_barrier
                    * p_default_at_conversion;
            let conversion_surplus_at_barrier = (spec.conversion_ownership_fraction
                * endogenous_conversion_barrier
                - debt_at_conversion)
                .max(0.0);
            (hitting_price, conversion_surplus_at_barrier * hitting_price)
        };
    let convertible_bond_value = straight_perpetual_debt_floor + conversion_option_value;
    let residual_equity_value = (total_levered_firm_value - convertible_bond_value).max(0.0);
    let par_equivalent_credit_spread =
        (spec.continuous_coupon_amount / straight_perpetual_debt_floor - spec.risk_free_rate)
            .max(0.0);
    let report = LelandEndogenousDefaultConvertibleReport {
        negative_characteristic_root,
        positive_characteristic_root,
        endogenous_default_barrier,
        distance_to_default_ratio,
        hitting_default_arrow_debreu_price,
        straight_perpetual_debt_floor,
        perpetual_tax_shield_value,
        perpetual_bankruptcy_cost_value,
        total_levered_firm_value,
        endogenous_conversion_barrier,
        hitting_conversion_before_default_price,
        conversion_option_value,
        convertible_bond_value,
        residual_equity_value,
        par_equivalent_credit_spread,
    };
    if [
        report.negative_characteristic_root,
        report.positive_characteristic_root,
        report.endogenous_default_barrier,
        report.distance_to_default_ratio,
        report.hitting_default_arrow_debreu_price,
        report.straight_perpetual_debt_floor,
        report.perpetual_tax_shield_value,
        report.perpetual_bankruptcy_cost_value,
        report.total_levered_firm_value,
        report.endogenous_conversion_barrier,
        report.hitting_conversion_before_default_price,
        report.conversion_option_value,
        report.convertible_bond_value,
        report.residual_equity_value,
        report.par_equivalent_credit_spread,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.straight_perpetual_debt_floor <= 0.0
        || !(0.0..=1.0).contains(&report.hitting_conversion_before_default_price)
    {
        return Err(InstrumentError::Valuation(
            "non-finite Leland endogenous default convertible output".to_string(),
        ));
    }
    Ok(report)
}

/// Third-party equity and issuer-credit inputs for a Gaussian survival/exchange
/// scenario. Collateral recovers the default-state option component, not principal.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerExchangeableBondCorrelationSpec {
    pub nominal: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub exchange_ratio_shares: f64,
    pub underlying_spot_s0: f64,
    pub underlying_dividend_yield_q: f64,
    pub underlying_volatility_sigma_s: f64,
    pub risk_free_rate_r: f64,
    pub issuer_hazard_rate_lambda_i: f64,
    pub issuer_recovery_rate_r_i: f64,
    pub issuer_stock_correlation_rho: f64,
    pub collateral_pledge_fraction_theta: f64,
}

/// Survival-call decomposition and correlation kernel sensitivity. Cega is for
/// the unfloored, uncollateralized exchange component, not the parity-floored
/// total bond value or the derivative of the finite quadrature approximation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerExchangeableBondCorrelationReport {
    pub exchange_strike_price: f64,
    pub exchange_parity_value: f64,
    pub issuer_survival_probability: f64,
    pub issuer_default_probability: f64,
    pub gaussian_survival_threshold_c_i: f64,
    pub risky_straight_bond_floor: f64,
    pub standalone_black_scholes_exchange_call: f64,
    pub uncorrelated_survival_exchange_call: f64,
    pub correlated_survival_exchange_call: f64,
    pub correlation_wrong_or_right_way_adjustment: f64,
    pub default_collateral_exchange_recovery_value: f64,
    pub exchangeable_bond_fair_value: f64,
    pub analytical_correlation_cega: f64,
}

/// Evaluate a European exchangeable scenario inspired by De Spiegeleer/Schoutens
/// and credit-equity models of Davis/Lischka. Integrate the Plackett/Black-Scholes
/// kernel with 32 midpoint nodes; positive correlation raises the survival call
/// under this sign convention. This is not a full early-exercise/default lattice.
pub fn evaluate_exchangeable_bond_bivariate_credit_correlation(
    spec: &DeSpiegeleerExchangeableBondCorrelationSpec,
) -> Result<DeSpiegeleerExchangeableBondCorrelationReport, InstrumentError> {
    let finite_fields = [
        spec.nominal,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.exchange_ratio_shares,
        spec.underlying_spot_s0,
        spec.underlying_dividend_yield_q,
        spec.underlying_volatility_sigma_s,
        spec.risk_free_rate_r,
        spec.issuer_hazard_rate_lambda_i,
        spec.issuer_recovery_rate_r_i,
        spec.issuer_stock_correlation_rho,
        spec.collateral_pledge_fraction_theta,
    ];
    if !finite_fields.iter().all(|value| value.is_finite())
        || !(spec.nominal > 0.0
            && spec.exchange_ratio_shares > 0.0
            && spec.underlying_spot_s0 > 0.0
            && (0.0..=0.30).contains(&spec.annual_coupon_rate)
            && (0.10..=30.0).contains(&spec.maturity_years)
            && (0.0..=0.25).contains(&spec.underlying_dividend_yield_q)
            && (0.02..=2.0).contains(&spec.underlying_volatility_sigma_s)
            && (-0.05..=0.25).contains(&spec.risk_free_rate_r)
            && (1e-4..=0.50).contains(&spec.issuer_hazard_rate_lambda_i)
            && (0.0..=0.95).contains(&spec.issuer_recovery_rate_r_i)
            && (-0.99..=0.99).contains(&spec.issuer_stock_correlation_rho)
            && (0.0..=1.0).contains(&spec.collateral_pledge_fraction_theta))
    {
        return Err(InstrumentError::InvalidInput(
            "invalid exchangeable bond bivariate credit correlation specification".into(),
        ));
    }
    let exchange_strike_price = spec.nominal / spec.exchange_ratio_shares;
    let exchange_parity_value = spec.exchange_ratio_shares * spec.underlying_spot_s0;
    let issuer_survival_probability =
        (-spec.issuer_hazard_rate_lambda_i * spec.maturity_years).exp();
    let issuer_default_probability =
        -(-spec.issuer_hazard_rate_lambda_i * spec.maturity_years).exp_m1();
    let gaussian_survival_threshold_c_i = ql_math::inv_norm_cdf(issuer_survival_probability);
    let r_risky = spec.risk_free_rate_r
        + spec.issuer_hazard_rate_lambda_i * (1.0 - spec.issuer_recovery_rate_r_i);
    let x = r_risky * spec.maturity_years;
    let annuity = if x.abs() < 1e-3 {
        spec.maturity_years * (1.0 - 0.5 * x + x * x / 6.0 - x.powi(3) / 24.0)
    } else {
        -(-x).exp_m1() / r_risky
    };
    let risky_straight_bond_floor =
        spec.nominal * (-x).exp() + spec.nominal * spec.annual_coupon_rate * annuity;
    let v = spec.underlying_volatility_sigma_s * spec.maturity_years.sqrt();
    let df_q = (-spec.underlying_dividend_yield_q * spec.maturity_years).exp();
    let df_r = (-spec.risk_free_rate_r * spec.maturity_years).exp();
    let log_ratio = brc_log_price_ratio(spec.underlying_spot_s0, exchange_strike_price);
    let d1 = (log_ratio
        + (spec.risk_free_rate_r - spec.underlying_dividend_yield_q
            + 0.5 * spec.underlying_volatility_sigma_s.powi(2))
            * spec.maturity_years)
        / v;
    let d2 = d1 - v;
    let standalone_black_scholes_exchange_call = (spec.exchange_ratio_shares
        * (spec.underlying_spot_s0 * df_q * norm_cdf(d1)
            - exchange_strike_price * df_r * norm_cdf(d2)))
    .max(0.0);
    let uncorrelated_survival_exchange_call =
        issuer_survival_probability * standalone_black_scholes_exchange_call;
    let cega_kernel = |u: f64| -> f64 {
        let shifted_c = gaussian_survival_threshold_c_i + u * v;
        let arg = (d1 - u * shifted_c) / (1.0 - u * u).sqrt();
        let leading_product = spec.exchange_ratio_shares * spec.underlying_spot_s0 * df_q * v;
        if leading_product.is_finite() {
            leading_product * norm_pdf(shifted_c) * norm_cdf(arg)
        } else {
            // Preserve this survival model's PDF/CDF factors; only regroup
            // on overflow, leaving the ordinary product order unchanged.
            (spec.exchange_ratio_shares * norm_pdf(shifted_c))
                * (spec.underlying_spot_s0 * df_q * norm_cdf(arg))
                * v
        }
    };
    let analytical_correlation_cega = cega_kernel(spec.issuer_stock_correlation_rho);
    let correlation_wrong_or_right_way_adjustment = if spec.issuer_stock_correlation_rho == 0.0 {
        0.0
    } else {
        let mut sum = 0.0;
        for j in 0..32 {
            let u = spec.issuer_stock_correlation_rho * ((j as f64 + 0.5) / 32.0);
            sum += cega_kernel(u);
        }
        (spec.issuer_stock_correlation_rho / 32.0) * sum
    };
    let correlated_survival_exchange_call = (uncorrelated_survival_exchange_call
        + correlation_wrong_or_right_way_adjustment)
        .clamp(0.0, standalone_black_scholes_exchange_call);
    let default_collateral_exchange_recovery_value = spec.collateral_pledge_fraction_theta
        * (standalone_black_scholes_exchange_call - correlated_survival_exchange_call);
    let exchangeable_bond_fair_value = (risky_straight_bond_floor
        + correlated_survival_exchange_call
        + default_collateral_exchange_recovery_value)
        .max(exchange_parity_value);
    let report = DeSpiegeleerExchangeableBondCorrelationReport {
        exchange_strike_price,
        exchange_parity_value,
        issuer_survival_probability,
        issuer_default_probability,
        gaussian_survival_threshold_c_i,
        risky_straight_bond_floor,
        standalone_black_scholes_exchange_call,
        uncorrelated_survival_exchange_call,
        correlated_survival_exchange_call,
        correlation_wrong_or_right_way_adjustment,
        default_collateral_exchange_recovery_value,
        exchangeable_bond_fair_value,
        analytical_correlation_cega,
    };
    if [
        report.exchange_strike_price,
        report.exchange_parity_value,
        report.issuer_survival_probability,
        report.issuer_default_probability,
        report.gaussian_survival_threshold_c_i,
        report.risky_straight_bond_floor,
        report.standalone_black_scholes_exchange_call,
        report.uncorrelated_survival_exchange_call,
        report.correlated_survival_exchange_call,
        report.correlation_wrong_or_right_way_adjustment,
        report.default_collateral_exchange_recovery_value,
        report.exchangeable_bond_fair_value,
        report.analytical_correlation_cega,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || exchange_strike_price < f64::MIN_POSITIVE
        || exchange_parity_value < f64::MIN_POSITIVE
        || risky_straight_bond_floor < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::InvalidInput(
            "invalid exchangeable bond bivariate credit correlation specification".into(),
        ));
    }
    Ok(report)
}

/// Continuous-coupon bond-plus-European-call proxy on a power-law credit/equity path.
/// The elasticity is a scenario input, not a calibrated default-intensity model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerCreditEquityCrossGammaHedgeSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub initial_credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub credit_equity_elasticity_beta: f64,
}

/// Partial Hessian and total path derivatives; omicron is per one basis point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerCreditEquityCrossGammaHedgeReport {
    pub risky_straight_bond_floor: f64,
    pub straight_bond_spread_duration: f64,
    pub conversion_parity: f64,
    pub convertible_fair_value: f64,
    pub partial_constant_spread_share_delta: f64,
    pub credit_omicron_per_1bp: f64,
    pub shadow_credit_delta_increment: f64,
    pub total_shadow_adjusted_share_delta: f64,
    pub pure_equity_gamma: f64,
    pub credit_equity_cross_gamma: f64,
    pub pure_credit_spread_convexity: f64,
    pub cross_gamma_equity_drag: f64,
    pub spread_path_gamma_contribution: f64,
    pub total_credit_linked_effective_gamma: f64,
}

/// Evaluate the analytical credit/equity Hessian and the full power-law chain rule.
/// This European proxy does not solve contractual early exercise or default recovery.
pub fn evaluate_convertible_credit_equity_cross_gamma_and_shadow_delta(
    spec: &DeSpiegeleerCreditEquityCrossGammaHedgeSpec,
) -> Result<DeSpiegeleerCreditEquityCrossGammaHedgeReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidParameter(
            "invalid convertible credit-equity cross-gamma specification".into(),
        )
    };
    let finite_fields = [
        spec.spot_price,
        spec.par_value,
        spec.conversion_ratio,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.initial_credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.credit_equity_elasticity_beta,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.par_value > 0.0
        && spec.conversion_ratio > 0.0
        && (0.0..=0.30).contains(&spec.annual_coupon_rate)
        && (0.10..=30.0).contains(&spec.maturity_years)
        && (-0.05..=0.25).contains(&spec.risk_free_rate)
        && (0.0005..=0.35).contains(&spec.initial_credit_spread)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.05..=1.50).contains(&spec.equity_volatility)
        && (0.0..=4.0).contains(&spec.credit_equity_elasticity_beta);
    if !valid {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let y = spec.risk_free_rate + spec.initial_credit_spread;
    let x = y * t;
    let exp_neg_x = (-x).exp();
    let (a_0, a_s, a_ss) = if x.abs() < 1e-3 {
        let a0 = t * (1.0 - 0.5 * x + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0);
        let a1 = -t * t * (0.5 - x / 3.0 + x * x / 8.0 - x.powi(3) / 30.0 + x.powi(4) / 144.0);
        let a2 = t.powi(3)
            * (1.0 / 3.0 - 0.25 * x + 0.10 * x * x - x.powi(3) / 36.0 + x.powi(4) / 168.0);
        (a0, a1, a2)
    } else {
        let a0 = -(-x).exp_m1() / y;
        let a1 = (t * exp_neg_x - a0) / y;
        let a2 = (-t * t * exp_neg_x - 2.0 * a1) / y;
        (a0, a1, a2)
    };
    let risky_straight_bond_floor =
        spec.par_value * spec.annual_coupon_rate * a_0 + spec.par_value * exp_neg_x;
    let b_s = spec.par_value * spec.annual_coupon_rate * a_s - spec.par_value * t * exp_neg_x;
    let b_ss = spec.par_value * spec.annual_coupon_rate * a_ss + spec.par_value * t * t * exp_neg_x;
    let straight_bond_spread_duration = -b_s / risky_straight_bond_floor;
    let conversion_parity = spec.conversion_ratio * spec.spot_price;
    let df_q = (-spec.dividend_yield * t).exp();
    let forward_parity_pv = conversion_parity * df_q;
    if [
        risky_straight_bond_floor,
        -b_s,
        b_ss,
        conversion_parity,
        forward_parity_pv,
    ]
    .iter()
    .any(|value| !value.is_finite() || *value < f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let v = spec.equity_volatility * t.sqrt();
    let ratio = forward_parity_pv / risky_straight_bond_floor;
    let log_ratio = if ratio.is_finite() && ratio > 0.0 {
        ratio.ln()
    } else {
        forward_parity_pv.ln() - risky_straight_bond_floor.ln()
    };
    if !log_ratio.is_finite() {
        return Err(invalid());
    }
    let d1 = (log_ratio + 0.5 * v * v) / v;
    let d2 = d1 - v;
    let raw_call = forward_parity_pv * norm_cdf(d1) - risky_straight_bond_floor * norm_cdf(d2);
    if !raw_call.is_finite() {
        return Err(invalid());
    }
    let convertible_fair_value = risky_straight_bond_floor + raw_call.max(0.0);
    let partial_constant_spread_share_delta = spec.conversion_ratio * df_q * norm_cdf(d1);
    let v_s = b_s * norm_cdf(-d2);
    let credit_omicron_per_1bp = 1e-4 * v_s;
    let ds_dspot =
        -spec.credit_equity_elasticity_beta * spec.initial_credit_spread / spec.spot_price;
    let spot_sq = spec.spot_price * spec.spot_price;
    let d2s_dspot2 = if spot_sq.is_finite() && spot_sq >= f64::MIN_POSITIVE {
        spec.credit_equity_elasticity_beta
            * (spec.credit_equity_elasticity_beta + 1.0)
            * spec.initial_credit_spread
            / spot_sq
    } else {
        (-ds_dspot / spec.spot_price) * (spec.credit_equity_elasticity_beta + 1.0)
    };
    let shadow_credit_delta_increment = v_s * ds_dspot;
    let total_shadow_adjusted_share_delta =
        partial_constant_spread_share_delta + shadow_credit_delta_increment;
    let spot_v = spec.spot_price * v;
    let pure_equity_gamma = if spot_v.is_finite() && spot_v >= f64::MIN_POSITIVE {
        spec.conversion_ratio * df_q * norm_pdf(d1) / spot_v
    } else {
        (spec.conversion_ratio / spec.spot_price) * (df_q * norm_pdf(d1) / v)
    };
    let credit_equity_cross_gamma =
        spec.conversion_ratio * df_q * norm_pdf(d1) * straight_bond_spread_duration / v;
    let pure_credit_spread_convexity = b_ss * norm_cdf(-d2)
        + risky_straight_bond_floor
            * straight_bond_spread_duration
            * straight_bond_spread_duration
            * norm_pdf(d2)
            / v;
    let cross_gamma_equity_drag = 2.0 * credit_equity_cross_gamma * ds_dspot;
    let spread_path_gamma_contribution =
        pure_credit_spread_convexity * ds_dspot * ds_dspot + v_s * d2s_dspot2;
    let total_credit_linked_effective_gamma =
        pure_equity_gamma + cross_gamma_equity_drag + spread_path_gamma_contribution;
    let report = DeSpiegeleerCreditEquityCrossGammaHedgeReport {
        risky_straight_bond_floor,
        straight_bond_spread_duration,
        conversion_parity,
        convertible_fair_value,
        partial_constant_spread_share_delta,
        credit_omicron_per_1bp,
        shadow_credit_delta_increment,
        total_shadow_adjusted_share_delta,
        pure_equity_gamma,
        credit_equity_cross_gamma,
        pure_credit_spread_convexity,
        cross_gamma_equity_drag,
        spread_path_gamma_contribution,
        total_credit_linked_effective_gamma,
    };
    if [
        report.risky_straight_bond_floor,
        report.straight_bond_spread_duration,
        report.conversion_parity,
        report.convertible_fair_value,
        report.partial_constant_spread_share_delta,
        report.credit_omicron_per_1bp,
        report.shadow_credit_delta_increment,
        report.total_shadow_adjusted_share_delta,
        report.pure_equity_gamma,
        report.credit_equity_cross_gamma,
        report.pure_credit_spread_convexity,
        report.cross_gamma_equity_drag,
        report.spread_path_gamma_contribution,
        report.total_credit_linked_effective_gamma,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// European fractional-default equity-drop scenario with a spot-local hazard.
/// Hazard is frozen over the valuation horizon; no early exercise is inferred.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DavisLischkaJumpToDefaultEtaConvertibleSpec {
    pub par_principal: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub reference_spot_price: f64,
    pub base_hazard_rate: f64,
    pub hazard_equity_elasticity: f64,
    pub jump_to_default_equity_loss_eta: f64,
    pub bond_recovery_rate_of_par: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub diffusive_equity_volatility: f64,
}

/// The shadow delta uses the supplied elasticity convention even at a hazard cap.
/// Partial-versus-total collapse spreads are signed, not constrained to be positive.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DavisLischkaJumpToDefaultEtaConvertibleReport {
    pub local_hazard_rate: f64,
    pub survival_probability: f64,
    pub survival_compensated_equity_drift: f64,
    pub conditional_survival_forward_spot: f64,
    pub total_equity_variance_rate: f64,
    pub risky_straight_bond_floor: f64,
    pub post_default_residual_parity: f64,
    pub expected_default_settlement_pv: f64,
    pub survival_conversion_option_pv: f64,
    pub convertible_fair_value: f64,
    pub total_collapse_eta_one_cb_value: f64,
    pub partial_vs_total_collapse_spread: f64,
    pub diffusive_equity_delta: f64,
    pub credit_hazard_shadow_delta: f64,
    pub total_equity_delta: f64,
}

pub fn evaluate_jump_to_default_eta_collapse_convertible(
    spec: &DavisLischkaJumpToDefaultEtaConvertibleSpec,
) -> Result<DavisLischkaJumpToDefaultEtaConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid Davis-Lischka jump-to-default eta convertible specification".to_string(),
        )
    };
    if [
        spec.par_principal,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.conversion_ratio,
        spec.spot_price,
        spec.reference_spot_price,
        spec.base_hazard_rate,
        spec.hazard_equity_elasticity,
        spec.jump_to_default_equity_loss_eta,
        spec.bond_recovery_rate_of_par,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.diffusive_equity_volatility,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.par_principal <= 0.0
        || !(0.0..=1.0).contains(&spec.annual_coupon_rate)
        || spec.maturity_years <= 0.0
        || spec.maturity_years > 100.0
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || spec.reference_spot_price <= 0.0
        || spec.base_hazard_rate <= 0.0
        || spec.base_hazard_rate > 2.0
        || !(0.0..=5.0).contains(&spec.hazard_equity_elasticity)
        || !(0.0..=1.0).contains(&spec.jump_to_default_equity_loss_eta)
        || !(0.0..1.0).contains(&spec.bond_recovery_rate_of_par)
        || spec.risk_free_rate.abs() > 1.0
        || !(0.0..=1.0).contains(&spec.dividend_yield)
        || spec.diffusive_equity_volatility <= 0.0
        || spec.diffusive_equity_volatility > 5.0
    {
        return Err(invalid());
    }
    let ell_ref = brc_log_price_ratio(spec.reference_spot_price, spec.spot_price);
    let local_hazard_rate =
        (spec.base_hazard_rate * (spec.hazard_equity_elasticity * ell_ref).exp()).clamp(1e-8, 5.0);
    let t = spec.maturity_years;
    let survival_probability = (-local_hazard_rate * t).exp();
    struct HazardEtaPrice {
        risky_straight_bond_floor: f64,
        post_default_residual_parity: f64,
        expected_default_settlement_pv: f64,
        mu_surv: f64,
        f_surv: f64,
        w_surv: f64,
        cb_value: f64,
        diff_delta: f64,
    }
    let price_given_hazard_and_eta = |lambda_loc: f64, eta: f64| {
        let y_risky = spec.risk_free_rate + lambda_loc;
        let x = y_risky * t;
        let annuity = if x.abs() < 1e-4 {
            t * (1.0 - 0.5 * x + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
        } else {
            (1.0 - (-x).exp()) / y_risky
        };
        let df_risky = (-x).exp();
        let bond_recovery_claim = spec.bond_recovery_rate_of_par * spec.par_principal;
        let risky_straight_bond_floor = spec.par_principal * df_risky
            + (spec.annual_coupon_rate * spec.par_principal + lambda_loc * bond_recovery_claim)
                * annuity;
        let post_default_residual_parity = (1.0 - eta) * spec.conversion_ratio * spec.spot_price;
        let g_def = bond_recovery_claim.max(post_default_residual_parity);
        let expected_default_settlement_pv = lambda_loc * g_def * annuity;
        let delta_pv_def =
            lambda_loc * (post_default_residual_parity - bond_recovery_claim).max(0.0) * annuity;
        let mu_surv = spec.risk_free_rate - spec.dividend_yield + lambda_loc * eta;
        let f_surv = spec.spot_price * (mu_surv * t).exp();
        let sigma_sqrt_t = (spec.diffusive_equity_volatility * t.sqrt()).max(1e-12);
        let d1 = (brc_log_price_ratio(spec.conversion_ratio * f_surv, spec.par_principal)
            + 0.5 * spec.diffusive_equity_volatility * spec.diffusive_equity_volatility * t)
            / sigma_sqrt_t;
        let d2 = d1 - sigma_sqrt_t;
        let w_surv = (df_risky
            * (spec.conversion_ratio * f_surv * ql_math::norm_cdf(d1)
                - spec.par_principal * ql_math::norm_cdf(d2)))
        .max(0.0);
        let cb_value = risky_straight_bond_floor + delta_pv_def + w_surv;
        let diff_delta = spec.conversion_ratio
            * (-(spec.dividend_yield + lambda_loc * (1.0 - eta)) * t).exp()
            * ql_math::norm_cdf(d1)
            + if post_default_residual_parity > bond_recovery_claim {
                (1.0 - eta) * spec.conversion_ratio * lambda_loc * annuity
            } else {
                0.0
            };
        HazardEtaPrice {
            risky_straight_bond_floor,
            post_default_residual_parity,
            expected_default_settlement_pv,
            mu_surv,
            f_surv,
            w_surv,
            cb_value,
            diff_delta,
        }
    };
    let eta = spec.jump_to_default_equity_loss_eta;
    let price = price_given_hazard_and_eta(local_hazard_rate, eta);
    let total_collapse_eta_one_cb_value =
        price_given_hazard_and_eta(local_hazard_rate, 1.0).cb_value;
    let partial_vs_total_collapse_spread = price.cb_value - total_collapse_eta_one_cb_value;
    let d_lambda = (1e-5 * local_hazard_rate).max(1e-12);
    let v_up = price_given_hazard_and_eta(local_hazard_rate + d_lambda, eta).cb_value;
    let v_dn = price_given_hazard_and_eta((local_hazard_rate - d_lambda).max(1e-12), eta).cb_value;
    let dv_dlambda = (v_up - v_dn)
        / ((local_hazard_rate + d_lambda) - (local_hazard_rate - d_lambda).max(1e-12));
    let credit_hazard_shadow_delta =
        dv_dlambda * (-spec.hazard_equity_elasticity * local_hazard_rate / spec.spot_price);
    let total_equity_delta = price.diff_delta + credit_hazard_shadow_delta;
    let report = DavisLischkaJumpToDefaultEtaConvertibleReport {
        local_hazard_rate,
        survival_probability,
        survival_compensated_equity_drift: price.mu_surv,
        conditional_survival_forward_spot: price.f_surv,
        total_equity_variance_rate: spec.diffusive_equity_volatility
            * spec.diffusive_equity_volatility
            + local_hazard_rate * eta * eta,
        risky_straight_bond_floor: price.risky_straight_bond_floor,
        post_default_residual_parity: price.post_default_residual_parity,
        expected_default_settlement_pv: price.expected_default_settlement_pv,
        survival_conversion_option_pv: price.w_surv,
        convertible_fair_value: price.cb_value,
        total_collapse_eta_one_cb_value,
        partial_vs_total_collapse_spread,
        diffusive_equity_delta: price.diff_delta,
        credit_hazard_shadow_delta,
        total_equity_delta,
    };
    if [
        report.local_hazard_rate,
        report.survival_probability,
        report.survival_compensated_equity_drift,
        report.conditional_survival_forward_spot,
        report.total_equity_variance_rate,
        report.risky_straight_bond_floor,
        report.post_default_residual_parity,
        report.expected_default_settlement_pv,
        report.survival_conversion_option_pv,
        report.convertible_fair_value,
        report.total_collapse_eta_one_cb_value,
        report.partial_vs_total_collapse_spread,
        report.diffusive_equity_delta,
        report.credit_hazard_shadow_delta,
        report.total_equity_delta,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.risky_straight_bond_floor < f64::MIN_POSITIVE
        || report.convertible_fair_value < f64::MIN_POSITIVE
        || report.total_collapse_eta_one_cb_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Continuous-coupon convertible approximation with a Merton lognormal jump mixture.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConnollyMertonJumpDiffusionConvertibleSpec {
    pub par_principal: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub credit_spread: f64,
    pub diffusive_volatility: f64,
    pub jump_intensity_lambda: f64,
    pub log_jump_mean_mu_j: f64,
    pub log_jump_volatility_delta_j: f64,
    pub max_poisson_terms: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ConnollyMertonJumpDiffusionConvertibleReport {
    pub straight_bond_floor: f64,
    pub effective_conversion_strike: f64,
    pub expected_proportional_jump_size_k: f64,
    pub martingale_jump_compensator_drift: f64,
    pub risk_neutral_jump_intensity_prime: f64,
    pub total_annualized_return_volatility: f64,
    pub pure_diffusion_convertible_value: f64,
    pub matched_total_vol_bs_convertible_value: f64,
    pub jump_diffusion_convertible_value: f64,
    pub jump_tail_convexity_uplift_vs_diffusion: f64,
    pub jump_smile_kurtosis_spread_vs_matched_vol: f64,
    pub jump_diffusion_equity_delta: f64,
    pub jump_diffusion_equity_gamma: f64,
    pub truncation_captured_probability_mass: f64,
}

/// Evaluate the supplied Connolly / De Spiegeleer convertible smile approximation.
/// The ascending Poisson series includes indices zero through max_poisson_terms;
/// its captured mass is reported without renormalizing or completing the tail.
pub fn evaluate_merton_jump_diffusion_convertible_smile(
    spec: &ConnollyMertonJumpDiffusionConvertibleSpec,
) -> Result<ConnollyMertonJumpDiffusionConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid Connolly-Merton jump-diffusion convertible specification".to_string(),
        )
    };
    if [
        spec.par_principal,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.conversion_ratio,
        spec.spot_price,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.credit_spread,
        spec.diffusive_volatility,
        spec.jump_intensity_lambda,
        spec.log_jump_mean_mu_j,
        spec.log_jump_volatility_delta_j,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.par_principal <= 0.0
        || !(0.0..=1.0).contains(&spec.annual_coupon_rate)
        || spec.maturity_years <= 0.0
        || spec.maturity_years > 100.0
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || spec.risk_free_rate.abs() > 1.0
        || !(0.0..=1.0).contains(&spec.dividend_yield)
        || !(0.0..=1.0).contains(&spec.credit_spread)
        || spec.diffusive_volatility <= 0.0
        || spec.diffusive_volatility > 5.0
        || spec.jump_intensity_lambda <= 0.0
        || spec.jump_intensity_lambda > 10.0
        || spec.log_jump_mean_mu_j.abs() > 2.0
        || spec.log_jump_volatility_delta_j <= 0.0
        || spec.log_jump_volatility_delta_j > 2.0
        || !(8..=128).contains(&spec.max_poisson_terms)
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
    let effective_conversion_strike =
        straight_bond_floor * (spec.risk_free_rate * t).exp() / spec.conversion_ratio;
    if !straight_bond_floor.is_finite()
        || straight_bond_floor < f64::MIN_POSITIVE
        || !effective_conversion_strike.is_finite()
        || effective_conversion_strike < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    let expected_proportional_jump_size_k = (spec.log_jump_mean_mu_j
        + 0.5 * spec.log_jump_volatility_delta_j * spec.log_jump_volatility_delta_j)
        .exp_m1();
    let martingale_jump_compensator_drift =
        -spec.jump_intensity_lambda * expected_proportional_jump_size_k;
    let risk_neutral_jump_intensity_prime =
        spec.jump_intensity_lambda * (1.0 + expected_proportional_jump_size_k);
    let total_annualized_return_volatility = (spec.diffusive_volatility
        * spec.diffusive_volatility
        + spec.jump_intensity_lambda
            * (spec.log_jump_mean_mu_j * spec.log_jump_mean_mu_j
                + spec.log_jump_volatility_delta_j * spec.log_jump_volatility_delta_j))
        .sqrt();
    let log_s_over_k = brc_log_price_ratio(spec.spot_price, effective_conversion_strike);
    let dividend_discount = (-spec.dividend_yield * t).exp();
    let call_components = |rate: f64, volatility: f64| {
        let width = volatility * t.sqrt();
        if !rate.is_finite() || !width.is_finite() || width <= 0.0 {
            return Err(invalid());
        }
        let d1 = (log_s_over_k + (rate - spec.dividend_yield + 0.5 * volatility * volatility) * t)
            / width;
        let d2 = d1 - width;
        let raw_call = spec.spot_price * dividend_discount * norm_cdf(d1)
            - effective_conversion_strike * (-rate * t).exp() * norm_cdf(d2);
        let delta = dividend_discount * norm_cdf(d1);
        let gamma = dividend_discount * norm_pdf(d1) / (spec.spot_price * volatility * t.sqrt());
        // Check before max can hide NaN from an unrepresentable discounted strike.
        if [raw_call, delta, gamma]
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(invalid());
        }
        Ok((raw_call.max(0.0), delta, gamma))
    };
    let poisson_mean = risk_neutral_jump_intensity_prime * t;
    let mut probability = (-poisson_mean).exp();
    let mut weighted_call = 0.0;
    let mut weighted_delta = 0.0;
    let mut weighted_gamma = 0.0;
    let mut truncation_captured_probability_mass = 0.0;
    for n in 0..=spec.max_poisson_terms {
        if n > 0 {
            probability = probability * poisson_mean / n as f64;
        }
        let sigma_n = (spec.diffusive_volatility * spec.diffusive_volatility
            + n as f64 * spec.log_jump_volatility_delta_j * spec.log_jump_volatility_delta_j / t)
            .sqrt();
        let r_n = spec.risk_free_rate
            - spec.jump_intensity_lambda * expected_proportional_jump_size_k
            + n as f64
                * (spec.log_jump_mean_mu_j
                    + 0.5 * spec.log_jump_volatility_delta_j * spec.log_jump_volatility_delta_j)
                / t;
        let (call, delta, gamma) = call_components(r_n, sigma_n)?;
        weighted_call += probability * call;
        weighted_delta += probability * delta;
        weighted_gamma += probability * gamma;
        truncation_captured_probability_mass += probability;
    }
    // Benchmark Greeks are not report outputs and must not constrain finite prices.
    let benchmark_call = |volatility: f64| {
        let call = de_spiegeleer_bsm_call(
            spec.spot_price,
            effective_conversion_strike,
            spec.dividend_yield,
            t,
            spec.risk_free_rate,
            volatility,
        );
        if !call.is_finite() {
            return Err(invalid());
        }
        Ok(call.max(0.0))
    };
    let pure_diffusion_convertible_value =
        straight_bond_floor + spec.conversion_ratio * benchmark_call(spec.diffusive_volatility)?;
    let matched_total_vol_bs_convertible_value = straight_bond_floor
        + spec.conversion_ratio * benchmark_call(total_annualized_return_volatility)?;
    let jump_diffusion_convertible_value =
        straight_bond_floor + spec.conversion_ratio * weighted_call;
    let jump_tail_convexity_uplift_vs_diffusion =
        jump_diffusion_convertible_value - pure_diffusion_convertible_value;
    let jump_smile_kurtosis_spread_vs_matched_vol =
        jump_diffusion_convertible_value - matched_total_vol_bs_convertible_value;
    let jump_diffusion_equity_delta = spec.conversion_ratio * weighted_delta;
    let jump_diffusion_equity_gamma = spec.conversion_ratio * weighted_gamma;
    let report = ConnollyMertonJumpDiffusionConvertibleReport {
        straight_bond_floor,
        effective_conversion_strike,
        expected_proportional_jump_size_k,
        martingale_jump_compensator_drift,
        risk_neutral_jump_intensity_prime,
        total_annualized_return_volatility,
        pure_diffusion_convertible_value,
        matched_total_vol_bs_convertible_value,
        jump_diffusion_convertible_value,
        jump_tail_convexity_uplift_vs_diffusion,
        jump_smile_kurtosis_spread_vs_matched_vol,
        jump_diffusion_equity_delta,
        jump_diffusion_equity_gamma,
        truncation_captured_probability_mass,
    };
    if [
        report.straight_bond_floor,
        report.effective_conversion_strike,
        report.expected_proportional_jump_size_k,
        report.martingale_jump_compensator_drift,
        report.risk_neutral_jump_intensity_prime,
        report.total_annualized_return_volatility,
        report.pure_diffusion_convertible_value,
        report.matched_total_vol_bs_convertible_value,
        report.jump_diffusion_convertible_value,
        report.jump_tail_convexity_uplift_vs_diffusion,
        report.jump_smile_kurtosis_spread_vs_matched_vol,
        report.jump_diffusion_equity_delta,
        report.jump_diffusion_equity_gamma,
        report.truncation_captured_probability_mass,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || straight_bond_floor < f64::MIN_POSITIVE
        || effective_conversion_strike < f64::MIN_POSITIVE
        || pure_diffusion_convertible_value < f64::MIN_POSITIVE
        || matched_total_vol_bs_convertible_value < f64::MIN_POSITIVE
        || jump_diffusion_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TsiveriotisAfvRecoveryConventionConvertibleSpec {
    pub par_principal: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub hazard_intensity: f64,
    pub bond_recovery_rate: f64,
    pub default_jump_equity_survival_fraction: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TsiveriotisAfvRecoveryConventionConvertibleReport {
    pub survival_probability_to_maturity: f64,
    pub cumulative_default_probability: f64,
    pub duffie_singleton_rmv_bond_floor: f64,
    pub recovery_of_par_rfv_bond_floor: f64,
    pub afv_max_recovery_or_conversion_default_claim: f64,
    pub tf_cash_only_convertible_value: f64,
    pub duffie_singleton_rmv_convertible_value: f64,
    pub afv_total_extinction_convertible_value: f64,
    pub afv_partial_equity_survival_convertible_value: f64,
    pub tf_minus_afv_total_extinction_model_wedge: f64,
    pub afv_pre_default_conversion_floor_uplift: f64,
    pub afv_total_extinction_effective_delta: f64,
}

/// Compare the supplied continuous-coupon recovery floors and European option
/// conventions, not the full TF/AFV optimal-exercise equations. In particular,
/// the extinction leg uses q - h while the partial-survival leg uses q + f h;
/// those prescribed conventions are distinct even at zero survival fraction.
pub fn evaluate_convertible_recovery_convention_wedge(
    spec: &TsiveriotisAfvRecoveryConventionConvertibleSpec,
) -> Result<TsiveriotisAfvRecoveryConventionConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid Tsiveriotis-AFV recovery convention convertible specification".to_string(),
        )
    };
    if [
        spec.par_principal,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.conversion_ratio,
        spec.spot_price,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.hazard_intensity,
        spec.bond_recovery_rate,
        spec.default_jump_equity_survival_fraction,
        spec.equity_volatility,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.par_principal <= 0.0
        || !(0.0..=1.0).contains(&spec.annual_coupon_rate)
        || spec.maturity_years <= 0.0
        || spec.maturity_years > 100.0
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || spec.risk_free_rate.abs() > 1.0
        || !(0.0..=1.0).contains(&spec.dividend_yield)
        || spec.hazard_intensity <= 0.0
        || spec.hazard_intensity > 5.0
        || !(0.0..1.0).contains(&spec.bond_recovery_rate)
        || !(0.0..=1.0).contains(&spec.default_jump_equity_survival_fraction)
        || spec.equity_volatility <= 0.0
        || spec.equity_volatility > 5.0
    {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let r = spec.risk_free_rate;
    let q = spec.dividend_yield;
    let h = spec.hazard_intensity;
    let recovery = spec.bond_recovery_rate;
    let eta = 1.0 - spec.default_jump_equity_survival_fraction;
    let annuity = |y: f64, tau: f64| {
        let x = y * tau;
        if x.abs() < 1e-4 {
            tau * (1.0 - x / 2.0 + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
        } else {
            -(-x).exp_m1() / y
        }
    };
    let survival_probability_to_maturity = (-h * t).exp();
    let cumulative_default_probability = -(-h * t).exp_m1();
    let y_rmv = r + h * (1.0 - recovery);
    let y_full = r + h;
    let duffie_singleton_rmv_bond_floor =
        spec.par_principal * ((-y_rmv * t).exp() + spec.annual_coupon_rate * annuity(y_rmv, t));
    let recovery_of_par_rfv_bond_floor = spec.par_principal
        * ((-y_full * t).exp() + (spec.annual_coupon_rate + h * recovery) * annuity(y_full, t));
    if [
        duffie_singleton_rmv_bond_floor,
        recovery_of_par_rfv_bond_floor,
    ]
    .iter()
    .any(|value| !value.is_finite() || *value < f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let k_tf = duffie_singleton_rmv_bond_floor * (r * t).exp() / spec.conversion_ratio;
    let k_afv = recovery_of_par_rfv_bond_floor * (y_full * t).exp() / spec.conversion_ratio;
    let width = spec.equity_volatility * t.sqrt();
    if [k_tf, k_afv, width]
        .iter()
        .any(|value| !value.is_finite() || *value <= 0.0)
    {
        return Err(invalid());
    }
    let call = |strike: f64,
                discount_rate: f64,
                effective_yield: f64|
     -> Result<(f64, f64), InstrumentError> {
        let d1 = (brc_log_price_ratio(spec.spot_price, strike)
            + (discount_rate - effective_yield
                + 0.5 * spec.equity_volatility * spec.equity_volatility)
                * t)
            / width;
        let d2 = d1 - width;
        let value = spec.spot_price * (-effective_yield * t).exp() * norm_cdf(d1)
            - strike * (-discount_rate * t).exp() * norm_cdf(d2);
        // Validate before clamping so an invalid leg cannot be masked by max.
        if !value.is_finite() || d1.is_nan() {
            return Err(invalid());
        }
        Ok((value.max(0.0), d1))
    };
    let (tf_call, _) = call(k_tf, r, q)?;
    let tf_cash_only_convertible_value =
        duffie_singleton_rmv_bond_floor + spec.conversion_ratio * tf_call;
    let duffie_singleton_rmv_convertible_value = duffie_singleton_rmv_bond_floor
        + spec.conversion_ratio * (-h * (1.0 - recovery) * t).exp() * tf_call;
    let post_default_parity = (1.0 - eta) * spec.conversion_ratio * spec.spot_price;
    let afv_max_recovery_or_conversion_default_claim =
        (recovery * spec.par_principal).max(post_default_parity);
    let afv_default_floor_uplift_pv =
        (afv_max_recovery_or_conversion_default_claim - recovery * spec.par_principal).max(0.0)
            * h
            * annuity(y_full, t);
    let (extinction_call, extinction_d1) = call(k_afv, y_full, q - h)?;
    let afv_total_extinction_option = spec.conversion_ratio * extinction_call;
    let afv_total_extinction_convertible_value =
        recovery_of_par_rfv_bond_floor + afv_total_extinction_option;
    let (partial_call, _) = call(k_afv, y_full, q + (1.0 - eta) * h)?;
    let afv_partial_option = spec.conversion_ratio * partial_call;
    let afv_partial_equity_survival_convertible_value =
        recovery_of_par_rfv_bond_floor + afv_default_floor_uplift_pv + afv_partial_option;
    let tf_minus_afv_total_extinction_model_wedge =
        tf_cash_only_convertible_value - afv_total_extinction_convertible_value;
    let afv_pre_default_conversion_floor_uplift = afv_default_floor_uplift_pv;
    let afv_total_extinction_effective_delta =
        spec.conversion_ratio * (-(q - h) * t).exp() * norm_cdf(extinction_d1);
    let report = TsiveriotisAfvRecoveryConventionConvertibleReport {
        survival_probability_to_maturity,
        cumulative_default_probability,
        duffie_singleton_rmv_bond_floor,
        recovery_of_par_rfv_bond_floor,
        afv_max_recovery_or_conversion_default_claim,
        tf_cash_only_convertible_value,
        duffie_singleton_rmv_convertible_value,
        afv_total_extinction_convertible_value,
        afv_partial_equity_survival_convertible_value,
        tf_minus_afv_total_extinction_model_wedge,
        afv_pre_default_conversion_floor_uplift,
        afv_total_extinction_effective_delta,
    };
    if [
        report.survival_probability_to_maturity,
        report.cumulative_default_probability,
        report.duffie_singleton_rmv_bond_floor,
        report.recovery_of_par_rfv_bond_floor,
        report.afv_max_recovery_or_conversion_default_claim,
        report.tf_cash_only_convertible_value,
        report.duffie_singleton_rmv_convertible_value,
        report.afv_total_extinction_convertible_value,
        report.afv_partial_equity_survival_convertible_value,
        report.tf_minus_afv_total_extinction_model_wedge,
        report.afv_pre_default_conversion_floor_uplift,
        report.afv_total_extinction_effective_delta,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.duffie_singleton_rmv_bond_floor < f64::MIN_POSITIVE
        || report.recovery_of_par_rfv_bond_floor < f64::MIN_POSITIVE
        || report.tf_cash_only_convertible_value < f64::MIN_POSITIVE
        || report.duffie_singleton_rmv_convertible_value < f64::MIN_POSITIVE
        || report.afv_total_extinction_convertible_value < f64::MIN_POSITIVE
        || report.afv_partial_equity_survival_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Synthetic risky-bond/conversion-call decomposition at a listed-option
/// volatility anchor. Continuous coupons and an effective floor strike are
/// modeling conventions, not a complete callable/defaultable CB replication.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerPutCallCreditParityBridgeSpec {
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub coupon_rate: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub cds_benchmark_credit_spread: f64,
    pub dividend_yield: f64,
    pub listed_option_implied_volatility: f64,
    pub market_convertible_dirty_price: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerPutCallCreditParityBridgeReport {
    pub conversion_parity: f64,
    pub prepaid_parity_forward_pv: f64,
    pub dividend_foregone_pv_drag: f64,
    pub benchmark_risky_bond_floor: f64,
    pub benchmark_conversion_call_value: f64,
    pub benchmark_downside_floor_put_value: f64,
    pub bond_plus_call_theoretical_value: f64,
    pub parity_plus_put_theoretical_value: f64,
    pub put_call_credit_parity_identity_residual: f64,
    pub convertible_implied_credit_spread: f64,
    pub implied_vs_cds_credit_spread_wedge_bps: f64,
    pub implied_credit_spread_bond_floor: f64,
}

/// Connolly/Nyborg/De Spiegeleer--Schoutens put-call-credit parity bridge.
/// Calibrate only inside the open price bracket for spreads in [0, 0.80],
/// holding listed volatility fixed and using 64 bisection steps.
pub fn evaluate_convertible_put_call_credit_parity_and_implied_spread_bridge(
    spec: &DeSpiegeleerPutCallCreditParityBridgeSpec,
) -> Result<DeSpiegeleerPutCallCreditParityBridgeReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "convertible put-call-credit parity and implied spread bridge input is invalid".into(),
        )
    };
    if [
        spec.par_value,
        spec.conversion_ratio,
        spec.spot_price,
        spec.coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.cds_benchmark_credit_spread,
        spec.dividend_yield,
        spec.listed_option_implied_volatility,
        spec.market_convertible_dirty_price,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.par_value <= 0.0
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || !(0.0..=0.30).contains(&spec.coupon_rate)
        || !(0.25..=30.0).contains(&spec.maturity_years)
        || !(-0.05..=0.25).contains(&spec.risk_free_rate)
        || !(0.0005..=0.40).contains(&spec.cds_benchmark_credit_spread)
        || !(0.0..=0.25).contains(&spec.dividend_yield)
        || !(0.02..=1.50).contains(&spec.listed_option_implied_volatility)
    {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let conversion_parity = spec.conversion_ratio * spec.spot_price;
    let prepaid_parity_forward_pv = conversion_parity * (-spec.dividend_yield * t).exp();
    let dividend_foregone_pv_drag = -conversion_parity * (-spec.dividend_yield * t).exp_m1();
    let discount = (-spec.risk_free_rate * t).exp();
    let equity_forward = spec.spot_price * ((spec.risk_free_rate - spec.dividend_yield) * t).exp();
    let v = spec.listed_option_implied_volatility * t.sqrt();
    let risky_bond = |spread: f64| {
        let y = spec.risk_free_rate + spread;
        let x = y * t;
        let annuity = if x.abs() < 1e-8 {
            t * (1.0 - 0.5 * x + x * x / 6.0 - x * x * x / 24.0)
        } else {
            -(-x).exp_m1() / y
        };
        spec.par_value * (-x).exp() + spec.coupon_rate * spec.par_value * annuity
    };
    let components = |spread: f64| -> Result<(f64, f64, f64), InstrumentError> {
        let bond = risky_bond(spread);
        let strike = bond * (spec.risk_free_rate * t).exp() / spec.conversion_ratio;
        if !bond.is_finite() || bond <= 0.0 || !strike.is_finite() || strike <= 0.0 {
            return Err(invalid());
        }
        let d1 = (brc_log_price_ratio(equity_forward, strike) + 0.5 * v * v) / v;
        let d2 = d1 - v;
        let call = spec.conversion_ratio
            * discount
            * (equity_forward * norm_cdf(d1) - strike * norm_cdf(d2));
        let put = spec.conversion_ratio
            * discount
            * (strike * norm_cdf(-d2) - equity_forward * norm_cdf(-d1));
        if [bond + call, call, put].iter().any(|x| !x.is_finite()) {
            return Err(invalid());
        }
        Ok((bond, call, put))
    };
    if [conversion_parity, prepaid_parity_forward_pv, equity_forward]
        .iter()
        .any(|x| !x.is_finite() || *x <= 0.0)
        || !dividend_foregone_pv_drag.is_finite()
    {
        return Err(invalid());
    }
    let (
        benchmark_risky_bond_floor,
        benchmark_conversion_call_value,
        benchmark_downside_floor_put_value,
    ) = components(spec.cds_benchmark_credit_spread)?;
    let bond_plus_call_theoretical_value =
        benchmark_risky_bond_floor + benchmark_conversion_call_value;
    let parity_plus_put_theoretical_value =
        prepaid_parity_forward_pv + benchmark_downside_floor_put_value;
    let put_call_credit_parity_identity_residual =
        (bond_plus_call_theoretical_value - parity_plus_put_theoretical_value).abs();
    let (bond_max, call_max, _) = components(0.0)?;
    let (bond_min, call_min, _) = components(0.80)?;
    let v_max = bond_max + call_max;
    let v_min = bond_min + call_min;
    if spec.market_convertible_dirty_price <= v_min || spec.market_convertible_dirty_price >= v_max
    {
        return Err(invalid());
    }
    let mut low = 0.0;
    let mut high = 0.80;
    for _ in 0..64 {
        let mid = 0.5 * (low + high);
        let (bond, call, _) = components(mid)?;
        if bond + call > spec.market_convertible_dirty_price {
            low = mid;
        } else {
            high = mid;
        }
    }
    let convertible_implied_credit_spread = 0.5 * (low + high);
    let implied_vs_cds_credit_spread_wedge_bps =
        10_000.0 * (convertible_implied_credit_spread - spec.cds_benchmark_credit_spread);
    let implied_credit_spread_bond_floor = risky_bond(convertible_implied_credit_spread);
    let report = DeSpiegeleerPutCallCreditParityBridgeReport {
        conversion_parity,
        prepaid_parity_forward_pv,
        dividend_foregone_pv_drag,
        benchmark_risky_bond_floor,
        benchmark_conversion_call_value,
        benchmark_downside_floor_put_value,
        bond_plus_call_theoretical_value,
        parity_plus_put_theoretical_value,
        put_call_credit_parity_identity_residual,
        convertible_implied_credit_spread,
        implied_vs_cds_credit_spread_wedge_bps,
        implied_credit_spread_bond_floor,
    };
    if [
        report.conversion_parity,
        report.prepaid_parity_forward_pv,
        report.dividend_foregone_pv_drag,
        report.benchmark_risky_bond_floor,
        report.benchmark_conversion_call_value,
        report.benchmark_downside_floor_put_value,
        report.bond_plus_call_theoretical_value,
        report.parity_plus_put_theoretical_value,
        report.put_call_credit_parity_identity_residual,
        report.convertible_implied_credit_spread,
        report.implied_vs_cds_credit_spread_wedge_bps,
        report.implied_credit_spread_bond_floor,
    ]
    .iter()
    .any(|x| !x.is_finite())
        || [
            report.conversion_parity,
            report.prepaid_parity_forward_pv,
            report.benchmark_risky_bond_floor,
            report.benchmark_conversion_call_value,
            report.benchmark_downside_floor_put_value,
            report.bond_plus_call_theoretical_value,
            report.parity_plus_put_theoretical_value,
            report.convertible_implied_credit_spread,
            report.implied_credit_spread_bond_floor,
        ]
        .iter()
        .any(|x| *x < f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    Ok(report)
}
