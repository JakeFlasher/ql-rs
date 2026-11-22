//! Structural corporate-finance, dilution, agency, signaling, sequential-financing, and issuance-impact bond analytics.

use super::{InstrumentError, brc_log_price_ratio, cont_annuity, de_spiegeleer_bsm_call};
use ql_math::{norm_cdf, norm_pdf};
use serde::{Deserialize, Serialize};

/// Inputs for the contingent-claims structural convertible model of
/// Ingersoll (1977).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IngersollStructuralConvertibleSpec {
    pub firm_value_v0: f64,
    pub aggregate_debt_face_b: f64,
    pub dilution_factor_gamma: f64,
    pub aggregate_call_price_k: f64,
    pub maturity_years_t: f64,
    pub call_notice_period_years: f64,
    pub risk_free_rate_r: f64,
    pub firm_payout_rate_q: f64,
    pub firm_volatility_sigma: f64,
}

/// Decomposition of Merton debt, conversion warrant, call-barrier loss, and
/// the call-notice protective put in the structural convertible model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IngersollStructuralConvertibleReport {
    pub merton_risky_straight_debt_value: f64,
    pub conversion_firm_threshold_at_maturity: f64,
    pub optimal_forced_conversion_firm_barrier: f64,
    pub non_callable_conversion_warrant_value: f64,
    pub non_callable_convertible_value: f64,
    pub first_passage_forced_call_probability: f64,
    pub callable_up_and_out_warrant_value: f64,
    pub call_notice_period_protective_put_value: f64,
    pub callable_convertible_value_with_notice: f64,
    pub issuer_call_right_value: f64,
}

fn ingersoll_structural_inputs_valid(spec: &IngersollStructuralConvertibleSpec) -> bool {
    let finite_fields = [
        spec.firm_value_v0,
        spec.aggregate_debt_face_b,
        spec.dilution_factor_gamma,
        spec.aggregate_call_price_k,
        spec.maturity_years_t,
        spec.call_notice_period_years,
        spec.risk_free_rate_r,
        spec.firm_payout_rate_q,
        spec.firm_volatility_sigma,
    ];
    finite_fields.iter().all(|value| value.is_finite())
        && spec.firm_value_v0 > 0.0
        && spec.aggregate_debt_face_b > 0.0
        && spec.aggregate_debt_face_b < spec.firm_value_v0 * 2.0
        && spec.dilution_factor_gamma > 0.0
        && spec.dilution_factor_gamma < 1.0
        && spec.aggregate_call_price_k >= spec.aggregate_debt_face_b
        && spec.maturity_years_t > 0.0
        && spec.maturity_years_t <= 30.0
        && spec.call_notice_period_years >= 0.0
        && spec.call_notice_period_years < spec.maturity_years_t
        && (0.0..=0.25).contains(&spec.risk_free_rate_r)
        && (0.0..=0.20).contains(&spec.firm_payout_rate_q)
        && spec.firm_volatility_sigma > 0.02
        && spec.firm_volatility_sigma <= 1.50
}

/// Evaluate the foundational Ingersoll structural convertible decomposition.
pub fn evaluate_ingersoll_structural_convertible(
    spec: &IngersollStructuralConvertibleSpec,
) -> Result<IngersollStructuralConvertibleReport, InstrumentError> {
    if !ingersoll_structural_inputs_valid(spec) {
        return Err(InstrumentError::InvalidRequest(
            "invalid Ingersoll structural convertible input".into(),
        ));
    }
    let v0 = spec.firm_value_v0;
    let b = spec.aggregate_debt_face_b;
    let gamma = spec.dilution_factor_gamma;
    let k = spec.aggregate_call_price_k;
    let t = spec.maturity_years_t;
    let tau_notice = spec.call_notice_period_years;
    let r = spec.risk_free_rate_r;
    let q = spec.firm_payout_rate_q;
    let sigma = spec.firm_volatility_sigma;
    let conversion_firm_threshold_at_maturity = b / gamma;
    let optimal_forced_conversion_firm_barrier = k / gamma;
    if !conversion_firm_threshold_at_maturity.is_finite()
        || !optimal_forced_conversion_firm_barrier.is_finite()
        || v0 >= optimal_forced_conversion_firm_barrier
    {
        return Err(InstrumentError::InvalidRequest(
            "structural convertible call barrier is invalid".into(),
        ));
    }

    let call_on_debt = de_spiegeleer_bsm_call(v0, b, q, t, r, sigma);
    let discounted_firm_value = v0 * (-q * t).exp();
    let merton_risky_straight_debt_value = discounted_firm_value - call_on_debt;
    let non_callable_conversion_warrant_value =
        gamma * de_spiegeleer_bsm_call(v0, conversion_firm_threshold_at_maturity, q, t, r, sigma);
    let non_callable_convertible_value =
        merton_risky_straight_debt_value + non_callable_conversion_warrant_value;

    let sigma_sqrt_t = sigma * t.sqrt();
    let mu = r - q - 0.5 * sigma * sigma;
    let h = brc_log_price_ratio(optimal_forced_conversion_firm_barrier, v0);
    let z1 = (-h + mu * t) / sigma_sqrt_t;
    let z2 = (-h - mu * t) / sigma_sqrt_t;
    let reflected_hit = if z2 > -6.0 {
        (2.0 * mu * h / (sigma * sigma)).exp() * norm_cdf(z2)
    } else {
        let mills_ratio = if norm_pdf(z2) > 1e-300 {
            norm_cdf(z2) / norm_pdf(z2)
        } else {
            let mut tail = 0.0;
            for order in (1..=32).rev() {
                tail = order as f64 / (-z2 + tail);
            }
            1.0 / (-z2 + tail)
        };
        (-0.5 * z1 * z1).exp() / (2.0 * std::f64::consts::PI).sqrt() * mills_ratio
    };
    let first_passage_forced_call_probability = (norm_cdf(z1) + reflected_hit).clamp(0.0, 1.0);
    let issuer_call_right_at_zero = (gamma
        * de_spiegeleer_bsm_call(v0, optimal_forced_conversion_firm_barrier, q, t, r, sigma)
        * (1.0 + first_passage_forced_call_probability)
        * 0.5)
        .min(non_callable_conversion_warrant_value);
    let callable_up_and_out_warrant_value =
        (non_callable_conversion_warrant_value - issuer_call_right_at_zero).max(0.0);

    let call_notice_period_protective_put_value = if tau_notice > 0.0 {
        let sigma_sqrt_notice = sigma * tau_notice.sqrt();
        let d1_notice = (r - q + 0.5 * sigma * sigma) * tau_notice / sigma_sqrt_notice;
        let d2_notice = d1_notice - sigma_sqrt_notice;
        first_passage_forced_call_probability
            * (k * (-r * tau_notice).exp() * norm_cdf(-d2_notice)
                - k * (-q * tau_notice).exp() * norm_cdf(-d1_notice))
            .max(0.0)
    } else {
        0.0
    }
    .min(issuer_call_right_at_zero);
    let callable_convertible_value_with_notice = merton_risky_straight_debt_value
        + callable_up_and_out_warrant_value
        + call_notice_period_protective_put_value;
    let issuer_call_right_value =
        (non_callable_convertible_value - callable_convertible_value_with_notice).max(0.0);
    let report = IngersollStructuralConvertibleReport {
        merton_risky_straight_debt_value,
        conversion_firm_threshold_at_maturity,
        optimal_forced_conversion_firm_barrier,
        non_callable_conversion_warrant_value,
        non_callable_convertible_value,
        first_passage_forced_call_probability,
        callable_up_and_out_warrant_value,
        call_notice_period_protective_put_value,
        callable_convertible_value_with_notice,
        issuer_call_right_value,
    };
    let outputs = [
        report.merton_risky_straight_debt_value,
        report.conversion_firm_threshold_at_maturity,
        report.optimal_forced_conversion_firm_barrier,
        report.non_callable_conversion_warrant_value,
        report.non_callable_convertible_value,
        report.first_passage_forced_call_probability,
        report.callable_up_and_out_warrant_value,
        report.call_notice_period_protective_put_value,
        report.callable_convertible_value_with_notice,
        report.issuer_call_right_value,
    ];
    if outputs.iter().any(|value| !value.is_finite())
        || report.merton_risky_straight_debt_value < f64::MIN_POSITIVE
        || report.conversion_firm_threshold_at_maturity < f64::MIN_POSITIVE
        || report.optimal_forced_conversion_firm_barrier < f64::MIN_POSITIVE
        || report.non_callable_convertible_value < f64::MIN_POSITIVE
        || report.callable_convertible_value_with_notice < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::InvalidRequest(
            "Ingersoll structural convertible result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KoziolStrategicConvertibleDilutionSpec {
    pub initial_firm_asset_value_v0: f64,
    pub total_convertible_par_b: f64,
    pub existing_common_shares_n0: f64,
    pub total_conversion_shares_m: f64,
    pub maturity_years_t: f64,
    pub risk_free_rate: f64,
    pub firm_asset_volatility: f64,
    pub gauss_hermite_quadrature_nodes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KoziolStrategicConvertibleDilutionReport {
    pub full_dilution_ownership_share_lambda: f64,
    pub competitive_conversion_firm_threshold: f64,
    pub strategic_full_conversion_firm_threshold: f64,
    pub spot_optimal_strategic_conversion_fraction: f64,
    pub naive_undiluted_convertible_value: f64,
    pub competitive_diluted_convertible_value: f64,
    pub strategic_blockholder_convertible_value: f64,
    pub strategic_monopolist_value_uplift: f64,
    pub dilution_value_haircut_vs_naive: f64,
}

fn validate_koziol_strategic_convertible_dilution_spec(
    spec: &KoziolStrategicConvertibleDilutionSpec,
) -> Result<(), InstrumentError> {
    let finite = [
        spec.initial_firm_asset_value_v0,
        spec.total_convertible_par_b,
        spec.existing_common_shares_n0,
        spec.total_conversion_shares_m,
        spec.maturity_years_t,
        spec.risk_free_rate,
        spec.firm_asset_volatility,
    ];
    if finite.iter().any(|value| !value.is_finite())
        || spec.initial_firm_asset_value_v0 <= 0.0
        || spec.total_convertible_par_b <= 0.0
        || spec.total_convertible_par_b >= spec.initial_firm_asset_value_v0 * 5.0
        || spec.existing_common_shares_n0 <= 0.0
        || spec.total_conversion_shares_m <= 0.0
        || spec.maturity_years_t <= 0.0
        || spec.maturity_years_t > 30.0
        || !(-0.02..=0.25).contains(&spec.risk_free_rate)
        || spec.firm_asset_volatility <= 0.0
        || spec.firm_asset_volatility > 2.0
        || !(16..=128).contains(&spec.gauss_hermite_quadrature_nodes)
    {
        return Err(InstrumentError::InvalidInput(
            "invalid Koziol strategic convertible dilution inputs".into(),
        ));
    }
    Ok(())
}

fn koziol_optimal_conversion_fraction(
    firm_value: f64,
    total_par: f64,
    existing_shares: f64,
    conversion_shares: f64,
) -> f64 {
    let onset_threshold = total_par * (1.0 + existing_shares / conversion_shares);
    if firm_value <= onset_threshold {
        return 0.0;
    }
    let radicand = existing_shares * conversion_shares * (firm_value - total_par) / total_par;
    if !radicand.is_finite() {
        let share_ratio = existing_shares / conversion_shares;
        let root = (share_ratio * ((firm_value - total_par) / total_par)).sqrt();
        return ((root - share_ratio) / (1.0 - share_ratio)).clamp(0.0, 1.0);
    }
    if radicand <= 0.0 {
        return 0.0;
    }
    ((-existing_shares + radicand.sqrt()) / conversion_shares).clamp(0.0, 1.0)
}

fn koziol_terminal_payoffs(
    firm_value: f64,
    total_par: f64,
    existing_shares: f64,
    conversion_shares: f64,
    dilution_share: f64,
) -> (f64, f64, f64) {
    if firm_value <= total_par {
        return (firm_value, firm_value, firm_value);
    }
    let competitive = total_par.max(dilution_share * firm_value);
    let gamma = koziol_optimal_conversion_fraction(
        firm_value,
        total_par,
        existing_shares,
        conversion_shares,
    );
    let redeem_cash = (1.0 - gamma) * total_par;
    let diluted_shares = existing_shares + gamma * conversion_shares;
    let converted_ownership = if diluted_shares.is_finite() {
        gamma * conversion_shares / diluted_shares
    } else {
        gamma / ((existing_shares / conversion_shares) + gamma)
    };
    // Keep the established competitive payoff and add only the optimal
    // partial-exercise surplus relative to the residual-equity endpoints.
    let residual_equity_payoff = redeem_cash + converted_ownership * (firm_value - total_par);
    let competitive_residual = total_par.max(dilution_share * (firm_value - total_par));
    let strategic = competitive + (residual_equity_payoff - competitive_residual).max(0.0);
    let naive = ((conversion_shares / existing_shares) * (firm_value - total_par))
        .max(total_par)
        .min(firm_value);
    (naive, competitive, strategic)
}

pub fn evaluate_koziol_strategic_convertible_dilution(
    spec: &KoziolStrategicConvertibleDilutionSpec,
) -> Result<KoziolStrategicConvertibleDilutionReport, InstrumentError> {
    validate_koziol_strategic_convertible_dilution_spec(spec)?;
    let total_diluted_shares = spec.existing_common_shares_n0 + spec.total_conversion_shares_m;
    let dilution_share = if total_diluted_shares.is_finite() {
        spec.total_conversion_shares_m / total_diluted_shares
    } else {
        1.0 / (1.0 + (spec.existing_common_shares_n0 / spec.total_conversion_shares_m))
    };
    let competitive_conversion_firm_threshold = spec.total_convertible_par_b / dilution_share;
    let strategic_full_conversion_firm_threshold = spec.total_convertible_par_b
        * (1.0
            + (spec.existing_common_shares_n0 + spec.total_conversion_shares_m).powi(2)
                / (spec.existing_common_shares_n0 * spec.total_conversion_shares_m));
    // Only rescue the overflowing share-square/product path; retain the
    // established arithmetic for every finite threshold.
    let strategic_full_conversion_firm_threshold =
        if strategic_full_conversion_firm_threshold.is_finite() {
            strategic_full_conversion_firm_threshold
        } else {
            let share_ratio = spec.existing_common_shares_n0 / spec.total_conversion_shares_m;
            spec.total_convertible_par_b * (1.0 + (1.0 + share_ratio).powi(2) / share_ratio)
        };
    let spot_optimal_strategic_conversion_fraction = koziol_optimal_conversion_fraction(
        spec.initial_firm_asset_value_v0,
        spec.total_convertible_par_b,
        spec.existing_common_shares_n0,
        spec.total_conversion_shares_m,
    );
    let node_count = spec.gauss_hermite_quadrature_nodes;
    let mut naive_expectation = 0.0;
    let mut competitive_expectation = 0.0;
    let mut strategic_expectation = 0.0;
    let drift =
        (spec.risk_free_rate - 0.5 * spec.firm_asset_volatility.powi(2)) * spec.maturity_years_t;
    let diffusion = spec.firm_asset_volatility * spec.maturity_years_t.sqrt();
    let z_min = -8.0;
    let z_max = 8.0 + diffusion.max(0.0);
    let step = (z_max - z_min) / node_count as f64;
    let normalizer = (2.0 * std::f64::consts::PI).sqrt();
    for index in 0..node_count {
        let z = z_min + (index as f64 + 0.5) * step;
        let firm_value = spec.initial_firm_asset_value_v0 * (drift + diffusion * z).exp();
        let (naive, competitive, strategic) = koziol_terminal_payoffs(
            firm_value,
            spec.total_convertible_par_b,
            spec.existing_common_shares_n0,
            spec.total_conversion_shares_m,
            dilution_share,
        );
        let weight = (-0.5 * z * z).exp() / normalizer * step;
        naive_expectation += weight * naive;
        competitive_expectation += weight * competitive;
        strategic_expectation += weight * strategic;
    }
    let discount_factor = (-spec.risk_free_rate * spec.maturity_years_t).exp();
    let naive_undiluted_convertible_value = naive_expectation * discount_factor;
    let competitive_diluted_convertible_value = competitive_expectation * discount_factor;
    let strategic_blockholder_convertible_value = strategic_expectation * discount_factor;
    let strategic_monopolist_value_uplift =
        (strategic_blockholder_convertible_value - competitive_diluted_convertible_value).max(0.0);
    let dilution_value_haircut_vs_naive =
        (naive_undiluted_convertible_value - competitive_diluted_convertible_value).max(0.0);
    let report = KoziolStrategicConvertibleDilutionReport {
        full_dilution_ownership_share_lambda: dilution_share,
        competitive_conversion_firm_threshold,
        strategic_full_conversion_firm_threshold,
        spot_optimal_strategic_conversion_fraction,
        naive_undiluted_convertible_value,
        competitive_diluted_convertible_value,
        strategic_blockholder_convertible_value,
        strategic_monopolist_value_uplift,
        dilution_value_haircut_vs_naive,
    };
    let values = [
        report.full_dilution_ownership_share_lambda,
        report.competitive_conversion_firm_threshold,
        report.strategic_full_conversion_firm_threshold,
        report.spot_optimal_strategic_conversion_fraction,
        report.naive_undiluted_convertible_value,
        report.competitive_diluted_convertible_value,
        report.strategic_blockholder_convertible_value,
        report.strategic_monopolist_value_uplift,
        report.dilution_value_haircut_vs_naive,
    ];
    if values.iter().any(|value| !value.is_finite())
        || !(report.full_dilution_ownership_share_lambda > 0.0
            && report.full_dilution_ownership_share_lambda < 1.0
            && report.competitive_conversion_firm_threshold > 0.0
            && report.strategic_full_conversion_firm_threshold > 0.0
            && report.naive_undiluted_convertible_value > 0.0
            && report.competitive_diluted_convertible_value > 0.0
            && report.strategic_blockholder_convertible_value > 0.0)
    {
        return Err(InstrumentError::InvalidInput(
            "Koziol strategic convertible dilution result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Cash-flow carry, corporate-tax, and notice-period call-delay scenario inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AsquithNyborgOptimalCallDelayConvertibleSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub coupon_rate: f64,
    pub call_price: f64,
    pub corporate_tax_rate: f64,
    pub dividend_yield: f64,
    pub call_notice_period_days: usize,
    pub max_failed_conversion_probability: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
}

/// Notice safety and tax-shield call triggers with European call-spread values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AsquithNyborgOptimalCallDelayConvertibleReport {
    pub current_conversion_parity: f64,
    pub annual_after_tax_coupon_cash: f64,
    pub annual_converted_dividend_cash: f64,
    pub issuer_after_tax_call_cashflow_advantage: f64,
    pub issuer_after_tax_breakeven_parity: f64,
    pub investor_voluntary_conversion_parity: f64,
    pub notice_safety_margin_call_trigger_parity: f64,
    pub optimal_delayed_call_trigger_parity: f64,
    pub optimal_delayed_call_trigger_stock_price: f64,
    pub call_delay_premium_over_call_price_pct: f64,
    pub spot_failed_conversion_probability_if_called_now: f64,
    pub frictionless_immediate_call_convertible_value: f64,
    pub delayed_call_convertible_value: f64,
    pub bondholder_call_delay_value_uplift: f64,
}

/// Evaluate the supplied Asquith--Nyborg-inspired closed-form call-delay proxy.
/// This is not a full optimal-stopping solver: carry breakevens are diagnostics,
/// and the delayed strike uses the prescribed safety cushion plus tax surcharge.
pub fn evaluate_asquith_nyborg_optimal_call_delay_convertible(
    spec: &AsquithNyborgOptimalCallDelayConvertibleSpec,
) -> Result<AsquithNyborgOptimalCallDelayConvertibleReport, InstrumentError> {
    let finite_fields = [
        spec.spot_price,
        spec.par_value,
        spec.conversion_ratio,
        spec.coupon_rate,
        spec.call_price,
        spec.corporate_tax_rate,
        spec.dividend_yield,
        spec.max_failed_conversion_probability,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.equity_volatility,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.spot_price <= 10_000.0
        && (10.0..=100_000.0).contains(&spec.par_value)
        && (0.01..=1_000.0).contains(&spec.conversion_ratio)
        && (0.005..=0.25).contains(&spec.coupon_rate)
        && spec.call_price >= spec.par_value
        && spec.call_price <= 2.0 * spec.par_value
        && (0.0..=0.60).contains(&spec.corporate_tax_rate)
        && (0.001..=0.25).contains(&spec.dividend_yield)
        && (1..=90).contains(&spec.call_notice_period_days)
        && (0.005..=0.45).contains(&spec.max_failed_conversion_probability)
        && (0.25..=30.0).contains(&spec.maturity_years)
        && (-0.02..=0.25).contains(&spec.risk_free_rate)
        && (0.0005..=0.30).contains(&spec.credit_spread)
        && (0.05..=1.50).contains(&spec.equity_volatility);
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid Asquith-Nyborg optimal call delay convertible specification".to_string(),
        ));
    }
    let current_conversion_parity = spec.conversion_ratio * spec.spot_price;
    let annual_pre_tax_coupon = spec.par_value * spec.coupon_rate;
    let annual_after_tax_coupon_cash = (1.0 - spec.corporate_tax_rate) * annual_pre_tax_coupon;
    let annual_converted_dividend_cash = spec.dividend_yield * current_conversion_parity;
    let issuer_after_tax_call_cashflow_advantage =
        annual_after_tax_coupon_cash - annual_converted_dividend_cash;
    let issuer_after_tax_breakeven_parity = annual_after_tax_coupon_cash / spec.dividend_yield;
    let investor_voluntary_conversion_parity = annual_pre_tax_coupon / spec.dividend_yield;
    let tau_notice = spec.call_notice_period_days as f64 / 365.0;
    let mu = spec.risk_free_rate
        - spec.dividend_yield
        - 0.5 * spec.equity_volatility * spec.equity_volatility;
    let sigma_sqrt_notice = spec.equity_volatility * tau_notice.sqrt();
    // The shared inverse-normal implementation is named inv_norm_cdf.
    let z_quantile = ql_math::inv_norm_cdf(1.0 - spec.max_failed_conversion_probability);
    let notice_safety_margin_call_trigger_parity =
        spec.call_price * (-mu * tau_notice + sigma_sqrt_notice * z_quantile).exp();
    let risky_yield = spec.risk_free_rate + spec.credit_spread;
    let annuity_factor = cont_annuity(risky_yield, spec.maturity_years);
    let bond_floor = annual_pre_tax_coupon * annuity_factor
        + spec.par_value * (-risky_yield * spec.maturity_years).exp();
    let tax_shield_surcharge = spec.corporate_tax_rate
        * annual_pre_tax_coupon
        * annuity_factor
        * (spec.dividend_yield / (spec.risk_free_rate.max(0.0) + spec.dividend_yield));
    let optimal_delayed_call_trigger_parity =
        notice_safety_margin_call_trigger_parity.max(spec.call_price) + tax_shield_surcharge;
    let optimal_delayed_call_trigger_stock_price =
        optimal_delayed_call_trigger_parity / spec.conversion_ratio;
    let call_delay_premium_over_call_price_pct =
        (optimal_delayed_call_trigger_parity - spec.call_price) / spec.call_price;
    let log_call_to_parity = brc_log_price_ratio(spec.call_price, current_conversion_parity);
    let spot_failed_conversion_probability_if_called_now =
        norm_cdf((log_call_to_parity - mu * tau_notice) / sigma_sqrt_notice).clamp(0.0, 1.0);
    let effective_floor_strike =
        (bond_floor * (spec.risk_free_rate * spec.maturity_years).exp()) / spec.conversion_ratio;
    if !bond_floor.is_finite()
        || !effective_floor_strike.is_finite()
        || bond_floor < f64::MIN_POSITIVE
        || effective_floor_strike < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Asquith-Nyborg optimal call delay convertible floor is invalid".into(),
        ));
    }
    let uncapped_cv = bond_floor
        + spec.conversion_ratio
            * de_spiegeleer_bsm_call(
                spec.spot_price,
                effective_floor_strike,
                spec.dividend_yield,
                spec.maturity_years,
                spec.risk_free_rate,
                spec.equity_volatility,
            );
    let imm_cap_strike =
        (spec.call_price / spec.conversion_ratio).max(effective_floor_strike * 1.001);
    let del_cap_strike = optimal_delayed_call_trigger_stock_price.max(imm_cap_strike * 1.001);
    let frictionless_immediate_call_convertible_value = uncapped_cv
        - spec.conversion_ratio
            * de_spiegeleer_bsm_call(
                spec.spot_price,
                imm_cap_strike,
                spec.dividend_yield,
                spec.maturity_years,
                spec.risk_free_rate,
                spec.equity_volatility,
            );
    let delayed_call_convertible_value = uncapped_cv
        - spec.conversion_ratio
            * de_spiegeleer_bsm_call(
                spec.spot_price,
                del_cap_strike,
                spec.dividend_yield,
                spec.maturity_years,
                spec.risk_free_rate,
                spec.equity_volatility,
            );
    let raw_call_delay_value_uplift =
        delayed_call_convertible_value - frictionless_immediate_call_convertible_value;
    if !raw_call_delay_value_uplift.is_finite() {
        return Err(InstrumentError::Valuation(
            "Asquith-Nyborg optimal call delay convertible result is non-finite".into(),
        ));
    }
    let bondholder_call_delay_value_uplift = raw_call_delay_value_uplift.max(0.0);
    let report = AsquithNyborgOptimalCallDelayConvertibleReport {
        current_conversion_parity,
        annual_after_tax_coupon_cash,
        annual_converted_dividend_cash,
        issuer_after_tax_call_cashflow_advantage,
        issuer_after_tax_breakeven_parity,
        investor_voluntary_conversion_parity,
        notice_safety_margin_call_trigger_parity,
        optimal_delayed_call_trigger_parity,
        optimal_delayed_call_trigger_stock_price,
        call_delay_premium_over_call_price_pct,
        spot_failed_conversion_probability_if_called_now,
        frictionless_immediate_call_convertible_value,
        delayed_call_convertible_value,
        bondholder_call_delay_value_uplift,
    };
    if [
        report.current_conversion_parity,
        report.annual_after_tax_coupon_cash,
        report.annual_converted_dividend_cash,
        report.issuer_after_tax_call_cashflow_advantage,
        report.issuer_after_tax_breakeven_parity,
        report.investor_voluntary_conversion_parity,
        report.notice_safety_margin_call_trigger_parity,
        report.optimal_delayed_call_trigger_parity,
        report.optimal_delayed_call_trigger_stock_price,
        report.call_delay_premium_over_call_price_pct,
        report.spot_failed_conversion_probability_if_called_now,
        report.frictionless_immediate_call_convertible_value,
        report.delayed_call_convertible_value,
        report.bondholder_call_delay_value_uplift,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.current_conversion_parity < f64::MIN_POSITIVE
        || report.issuer_after_tax_breakeven_parity < f64::MIN_POSITIVE
        || report.investor_voluntary_conversion_parity < f64::MIN_POSITIVE
        || report.notice_safety_margin_call_trigger_parity < f64::MIN_POSITIVE
        || report.optimal_delayed_call_trigger_parity < f64::MIN_POSITIVE
        || report.optimal_delayed_call_trigger_stock_price < f64::MIN_POSITIVE
        || report.frictionless_immediate_call_convertible_value < f64::MIN_POSITIVE
        || report.delayed_call_convertible_value < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::Valuation(
            "Asquith-Nyborg optimal call delay convertible result is non-finite or underflowed"
                .into(),
        ));
    }
    Ok(report)
}

/// Two-type, two-state financing scenario inspired by Stein (1992) and Mayers (1998).
/// Monetary inputs share one currency and scale. Second-stage NPV is already net
/// of investment cost; that cost is validated but is not subtracted again.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SteinMayersSequentialConvertibleFinancingSpec {
    pub initial_capital_raised: f64,
    pub convertible_face_value: f64,
    pub convertible_call_price: f64,
    pub conversion_ownership_fraction: f64,
    pub high_state_first_stage_value: f64,
    pub low_state_first_stage_value: f64,
    pub good_type_high_state_probability: f64,
    pub medium_type_high_state_probability: f64,
    pub financial_distress_cost: f64,
    pub second_stage_investment_cost: f64,
    pub second_stage_high_state_npv: f64,
    pub free_cash_flow_overinvestment_loss: f64,
    pub issue_cost_saved_by_conversion: f64,
    pub risk_free_rate: f64,
    pub conversion_call_horizon_years: f64,
}

/// Adverse-selection/distress alternatives and sequential-financing synergies.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SteinMayersSequentialConvertibleFinancingReport {
    pub good_type_expected_first_stage_value: f64,
    pub medium_type_expected_first_stage_value: f64,
    pub pooling_equity_adverse_selection_loss_good: f64,
    pub straight_debt_expected_distress_cost_good: f64,
    pub straight_debt_expected_distress_cost_medium: f64,
    pub high_state_total_firm_value: f64,
    pub high_state_conversion_value: f64,
    pub low_state_conversion_value: f64,
    pub high_state_call_forced_conversion_margin: f64,
    pub mayers_upfront_overinvestment_expected_cost: f64,
    pub mayers_rollover_refinancing_expected_cost: f64,
    pub mayers_sequential_financing_total_synergy: f64,
    pub stein_backdoor_equity_net_advantage_good: f64,
}

fn validate_stein_mayers_sequential_convertible_financing_spec(
    spec: &SteinMayersSequentialConvertibleFinancingSpec,
) -> Result<(), InstrumentError> {
    let valid = [
        spec.initial_capital_raised,
        spec.convertible_face_value,
        spec.convertible_call_price,
        spec.conversion_ownership_fraction,
        spec.high_state_first_stage_value,
        spec.low_state_first_stage_value,
        spec.good_type_high_state_probability,
        spec.medium_type_high_state_probability,
        spec.financial_distress_cost,
        spec.second_stage_investment_cost,
        spec.second_stage_high_state_npv,
        spec.free_cash_flow_overinvestment_loss,
        spec.issue_cost_saved_by_conversion,
        spec.risk_free_rate,
        spec.conversion_call_horizon_years,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.initial_capital_raised > 0.0
        && spec.convertible_face_value >= spec.initial_capital_raised
        && spec.convertible_call_price >= spec.convertible_face_value
        && spec.conversion_ownership_fraction > 0.0
        && spec.conversion_ownership_fraction < 1.0
        && spec.low_state_first_stage_value > 0.0
        && spec.high_state_first_stage_value > spec.convertible_face_value
        && spec.low_state_first_stage_value < spec.high_state_first_stage_value
        && spec.medium_type_high_state_probability > 0.0
        && spec.good_type_high_state_probability > spec.medium_type_high_state_probability
        && spec.good_type_high_state_probability <= 1.0
        && spec.financial_distress_cost > 0.0
        && spec.second_stage_investment_cost > 0.0
        && spec.second_stage_high_state_npv >= 0.0
        && spec.free_cash_flow_overinvestment_loss >= 0.0
        && spec.issue_cost_saved_by_conversion >= 0.0
        && (-0.05..=0.50).contains(&spec.risk_free_rate)
        && spec.conversion_call_horizon_years > 0.0
        && spec.conversion_call_horizon_years <= 30.0;
    let high_state_conversion_value = spec.conversion_ownership_fraction
        * (spec.high_state_first_stage_value + spec.second_stage_high_state_npv);
    let low_state_conversion_value =
        spec.conversion_ownership_fraction * spec.low_state_first_stage_value;
    if !valid
        || !(low_state_conversion_value > 0.0
            && low_state_conversion_value < spec.convertible_face_value)
        || high_state_conversion_value < spec.convertible_call_price
    {
        return Err(InstrumentError::InvalidRequest(
            "invalid Stein-Mayers sequential convertible financing spec".to_string(),
        ));
    }
    Ok(())
}

/// Evaluate the prescribed equal-pooling closed forms with high-state forced
/// conversion. This stylized financing comparison is not an equilibrium solver
/// or a complete replication of either paper's information/signaling game.
pub fn evaluate_stein_mayers_sequential_convertible_financing(
    spec: &SteinMayersSequentialConvertibleFinancingSpec,
) -> Result<SteinMayersSequentialConvertibleFinancingReport, InstrumentError> {
    validate_stein_mayers_sequential_convertible_financing_spec(spec)?;
    let d = (-spec.risk_free_rate * spec.conversion_call_horizon_years).exp();
    let good_type_expected_first_stage_value = d
        * (spec.good_type_high_state_probability * spec.high_state_first_stage_value
            + (1.0 - spec.good_type_high_state_probability) * spec.low_state_first_stage_value);
    let medium_type_expected_first_stage_value = d
        * (spec.medium_type_high_state_probability * spec.high_state_first_stage_value
            + (1.0 - spec.medium_type_high_state_probability) * spec.low_state_first_stage_value);
    let raw_sum = good_type_expected_first_stage_value + medium_type_expected_first_stage_value;
    let pooling_expected_value = if raw_sum.is_finite() {
        0.5 * raw_sum
    } else {
        0.5 * good_type_expected_first_stage_value + 0.5 * medium_type_expected_first_stage_value
    };
    let pooling_equity_adverse_selection_loss_good = spec.initial_capital_raised
        * (good_type_expected_first_stage_value / pooling_expected_value - 1.0);
    let straight_debt_expected_distress_cost_good =
        d * (1.0 - spec.good_type_high_state_probability) * spec.financial_distress_cost;
    let straight_debt_expected_distress_cost_medium =
        d * (1.0 - spec.medium_type_high_state_probability) * spec.financial_distress_cost;
    let high_state_total_firm_value =
        spec.high_state_first_stage_value + spec.second_stage_high_state_npv;
    let high_state_conversion_value =
        spec.conversion_ownership_fraction * high_state_total_firm_value;
    let low_state_conversion_value =
        spec.conversion_ownership_fraction * spec.low_state_first_stage_value;
    let high_state_call_forced_conversion_margin =
        high_state_conversion_value - spec.convertible_call_price;
    let mayers_upfront_overinvestment_expected_cost =
        d * (1.0 - spec.good_type_high_state_probability) * spec.free_cash_flow_overinvestment_loss;
    let mayers_rollover_refinancing_expected_cost =
        d * spec.good_type_high_state_probability * spec.issue_cost_saved_by_conversion;
    let mayers_sequential_financing_total_synergy =
        mayers_upfront_overinvestment_expected_cost + mayers_rollover_refinancing_expected_cost;
    let stein_backdoor_equity_net_advantage_good = pooling_equity_adverse_selection_loss_good
        .min(straight_debt_expected_distress_cost_good)
        + mayers_sequential_financing_total_synergy;
    let report = SteinMayersSequentialConvertibleFinancingReport {
        good_type_expected_first_stage_value,
        medium_type_expected_first_stage_value,
        pooling_equity_adverse_selection_loss_good,
        straight_debt_expected_distress_cost_good,
        straight_debt_expected_distress_cost_medium,
        high_state_total_firm_value,
        high_state_conversion_value,
        low_state_conversion_value,
        high_state_call_forced_conversion_margin,
        mayers_upfront_overinvestment_expected_cost,
        mayers_rollover_refinancing_expected_cost,
        mayers_sequential_financing_total_synergy,
        stein_backdoor_equity_net_advantage_good,
    };
    if [
        report.good_type_expected_first_stage_value,
        report.medium_type_expected_first_stage_value,
        report.pooling_equity_adverse_selection_loss_good,
        report.straight_debt_expected_distress_cost_good,
        report.straight_debt_expected_distress_cost_medium,
        report.high_state_total_firm_value,
        report.high_state_conversion_value,
        report.low_state_conversion_value,
        report.high_state_call_forced_conversion_margin,
        report.mayers_upfront_overinvestment_expected_cost,
        report.mayers_rollover_refinancing_expected_cost,
        report.mayers_sequential_financing_total_synergy,
        report.stein_backdoor_equity_net_advantage_good,
        pooling_expected_value,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || pooling_expected_value <= 0.0
        || !(report.good_type_expected_first_stage_value > 0.0
            && report.medium_type_expected_first_stage_value > 0.0
            && report.low_state_conversion_value > 0.0
            && report.high_state_conversion_value > 0.0)
    {
        return Err(InstrumentError::InvalidRequest(
            "Stein-Mayers sequential convertible financing result is non-finite or underflowed"
                .to_string(),
        ));
    }
    Ok(report)
}

/// Two project choices under straight versus convertible/warrant-bond debt.
/// Green (1984) motivates the upper-tail dilution mechanism; the inputs specify
/// a stylized European terminal-payoff model, not an endogenous project policy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GreenAssetSubstitutionConvertibleWarrantSpec {
    pub debt_face_value_f: f64,
    pub maturity_years_t: f64,
    pub risk_free_rate_r: f64,
    pub asset_payout_rate_q: f64,
    pub safe_project_asset_value_v_s: f64,
    pub safe_project_volatility_sigma_s: f64,
    pub risky_project_asset_value_v_r: f64,
    pub risky_project_volatility_sigma_r: f64,
    pub conversion_dilution_fraction_alpha: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GreenAssetSubstitutionConvertibleWarrantReport {
    pub first_best_npv_loss_from_risk_shifting: f64,
    pub conversion_firm_value_threshold_k_c: f64,
    pub straight_debt_equity_safe: f64,
    pub straight_debt_equity_risky: f64,
    pub straight_debt_value_safe: f64,
    pub straight_debt_value_risky: f64,
    pub straight_debt_shareholder_risk_shifting_gain: f64,
    pub straight_debt_bondholder_wealth_expropriation: f64,
    pub convertible_equity_safe: f64,
    pub convertible_equity_risky: f64,
    pub convertible_bond_value_safe: f64,
    pub convertible_bond_value_risky: f64,
    pub convertible_shareholder_risk_shifting_gain: f64,
    pub safe_project_straight_equity_asset_vega: f64,
    pub safe_project_convertible_equity_asset_vega: f64,
    pub is_risk_shifting_induced_under_straight_debt: bool,
    pub is_risk_shifting_eliminated_by_convertible: bool,
    pub realized_agency_cost_saved_by_convertible: f64,
}

/// Compare straight-equity calls with a dilution-weighted upper-strike call
/// subtraction. Vegas are per unit asset volatility. Conversion can compress
/// risk-shifting without eliminating it; savings require an actual sign change.
/// Equity plus debt conserves the payout-discounted asset value, not spot value.
pub fn evaluate_green_asset_substitution_convertible_agency(
    spec: &GreenAssetSubstitutionConvertibleWarrantSpec,
) -> Result<GreenAssetSubstitutionConvertibleWarrantReport, InstrumentError> {
    let finite_fields = [
        spec.debt_face_value_f,
        spec.maturity_years_t,
        spec.risk_free_rate_r,
        spec.asset_payout_rate_q,
        spec.safe_project_asset_value_v_s,
        spec.safe_project_volatility_sigma_s,
        spec.risky_project_asset_value_v_r,
        spec.risky_project_volatility_sigma_r,
        spec.conversion_dilution_fraction_alpha,
    ];
    let valid = finite_fields.iter().all(|value| value.is_finite())
        && spec.debt_face_value_f > 0.0
        && (0.10..=30.0).contains(&spec.maturity_years_t)
        && (-0.05..=0.25).contains(&spec.risk_free_rate_r)
        && (0.0..=0.20).contains(&spec.asset_payout_rate_q)
        && spec.safe_project_asset_value_v_s > 0.0
        && spec.risky_project_asset_value_v_r > 0.0
        && spec.risky_project_asset_value_v_r <= spec.safe_project_asset_value_v_s
        && (0.02..=1.50).contains(&spec.safe_project_volatility_sigma_s)
        && (0.02..=2.50).contains(&spec.risky_project_volatility_sigma_r)
        && spec.risky_project_volatility_sigma_r > spec.safe_project_volatility_sigma_s
        && spec.conversion_dilution_fraction_alpha > 0.0
        && spec.conversion_dilution_fraction_alpha < 1.0;
    if !valid {
        return Err(InstrumentError::InvalidRequest(
            "invalid Green asset-substitution convertible warrant specification".to_string(),
        ));
    }
    let first_best_npv_loss_from_risk_shifting =
        spec.safe_project_asset_value_v_s - spec.risky_project_asset_value_v_r;
    let conversion_firm_value_threshold_k_c =
        spec.debt_face_value_f / spec.conversion_dilution_fraction_alpha;
    let straight_debt_equity_safe = de_spiegeleer_bsm_call(
        spec.safe_project_asset_value_v_s,
        spec.debt_face_value_f,
        spec.asset_payout_rate_q,
        spec.maturity_years_t,
        spec.risk_free_rate_r,
        spec.safe_project_volatility_sigma_s,
    );
    let straight_debt_equity_risky = de_spiegeleer_bsm_call(
        spec.risky_project_asset_value_v_r,
        spec.debt_face_value_f,
        spec.asset_payout_rate_q,
        spec.maturity_years_t,
        spec.risk_free_rate_r,
        spec.risky_project_volatility_sigma_r,
    );
    let df_q = (-spec.asset_payout_rate_q * spec.maturity_years_t).exp();
    let straight_debt_value_safe =
        (spec.safe_project_asset_value_v_s * df_q - straight_debt_equity_safe).max(0.0);
    let straight_debt_value_risky =
        (spec.risky_project_asset_value_v_r * df_q - straight_debt_equity_risky).max(0.0);
    let straight_debt_shareholder_risk_shifting_gain =
        straight_debt_equity_risky - straight_debt_equity_safe;
    let straight_debt_bondholder_wealth_expropriation =
        (straight_debt_value_safe - straight_debt_value_risky).max(0.0);
    let upper_call_safe = de_spiegeleer_bsm_call(
        spec.safe_project_asset_value_v_s,
        conversion_firm_value_threshold_k_c,
        spec.asset_payout_rate_q,
        spec.maturity_years_t,
        spec.risk_free_rate_r,
        spec.safe_project_volatility_sigma_s,
    );
    let upper_call_risky = de_spiegeleer_bsm_call(
        spec.risky_project_asset_value_v_r,
        conversion_firm_value_threshold_k_c,
        spec.asset_payout_rate_q,
        spec.maturity_years_t,
        spec.risk_free_rate_r,
        spec.risky_project_volatility_sigma_r,
    );
    let convertible_equity_safe = (straight_debt_equity_safe
        - spec.conversion_dilution_fraction_alpha * upper_call_safe)
        .max(0.0);
    let convertible_equity_risky = (straight_debt_equity_risky
        - spec.conversion_dilution_fraction_alpha * upper_call_risky)
        .max(0.0);
    let convertible_bond_value_safe =
        (spec.safe_project_asset_value_v_s * df_q - convertible_equity_safe).max(0.0);
    let convertible_bond_value_risky =
        (spec.risky_project_asset_value_v_r * df_q - convertible_equity_risky).max(0.0);
    let convertible_shareholder_risk_shifting_gain =
        convertible_equity_risky - convertible_equity_safe;
    let sqrt_t = spec.maturity_years_t.sqrt();
    let sigma_sqrt_t = spec.safe_project_volatility_sigma_s * sqrt_t;
    let drift = (spec.risk_free_rate_r - spec.asset_payout_rate_q
        + 0.5 * spec.safe_project_volatility_sigma_s * spec.safe_project_volatility_sigma_s)
        * spec.maturity_years_t;
    let d1_f = (brc_log_price_ratio(spec.safe_project_asset_value_v_s, spec.debt_face_value_f)
        + drift)
        / sigma_sqrt_t;
    let d1_kc = (brc_log_price_ratio(
        spec.safe_project_asset_value_v_s,
        conversion_firm_value_threshold_k_c,
    ) + drift)
        / sigma_sqrt_t;
    let safe_project_straight_equity_asset_vega =
        spec.safe_project_asset_value_v_s * df_q * sqrt_t * norm_pdf(d1_f);
    let safe_project_convertible_equity_asset_vega = safe_project_straight_equity_asset_vega
        - spec.conversion_dilution_fraction_alpha
            * spec.safe_project_asset_value_v_s
            * df_q
            * sqrt_t
            * norm_pdf(d1_kc);
    let is_risk_shifting_induced_under_straight_debt =
        straight_debt_shareholder_risk_shifting_gain > 0.0;
    let is_risk_shifting_eliminated_by_convertible = is_risk_shifting_induced_under_straight_debt
        && convertible_shareholder_risk_shifting_gain <= 0.0;
    let realized_agency_cost_saved_by_convertible = if is_risk_shifting_eliminated_by_convertible {
        first_best_npv_loss_from_risk_shifting
    } else {
        0.0
    };
    let report = GreenAssetSubstitutionConvertibleWarrantReport {
        first_best_npv_loss_from_risk_shifting,
        conversion_firm_value_threshold_k_c,
        straight_debt_equity_safe,
        straight_debt_equity_risky,
        straight_debt_value_safe,
        straight_debt_value_risky,
        straight_debt_shareholder_risk_shifting_gain,
        straight_debt_bondholder_wealth_expropriation,
        convertible_equity_safe,
        convertible_equity_risky,
        convertible_bond_value_safe,
        convertible_bond_value_risky,
        convertible_shareholder_risk_shifting_gain,
        safe_project_straight_equity_asset_vega,
        safe_project_convertible_equity_asset_vega,
        is_risk_shifting_induced_under_straight_debt,
        is_risk_shifting_eliminated_by_convertible,
        realized_agency_cost_saved_by_convertible,
    };
    if [
        report.first_best_npv_loss_from_risk_shifting,
        report.conversion_firm_value_threshold_k_c,
        report.straight_debt_equity_safe,
        report.straight_debt_equity_risky,
        report.straight_debt_value_safe,
        report.straight_debt_value_risky,
        report.straight_debt_shareholder_risk_shifting_gain,
        report.straight_debt_bondholder_wealth_expropriation,
        report.convertible_equity_safe,
        report.convertible_equity_risky,
        report.convertible_bond_value_safe,
        report.convertible_bond_value_risky,
        report.convertible_shareholder_risk_shifting_gain,
        report.safe_project_straight_equity_asset_vega,
        report.safe_project_convertible_equity_asset_vega,
        report.realized_agency_cost_saved_by_convertible,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || conversion_firm_value_threshold_k_c <= spec.debt_face_value_f
        || spec.safe_project_asset_value_v_s * df_q < f64::MIN_POSITIVE
        || spec.risky_project_asset_value_v_r * df_q < f64::MIN_POSITIVE
        || conversion_firm_value_threshold_k_c < f64::MIN_POSITIVE
    {
        return Err(InstrumentError::InvalidRequest(
            "invalid Green asset-substitution convertible warrant specification".to_string(),
        ));
    }
    Ok(report)
}

/// Continuous-coupon risky floor plus a European conversion option scenario.
/// Rates are continuously compounded; amounts share consistent currency units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HenrikssonMertonConvertibleAsymmetrySpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub benchmark_hurdle_rate: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
}

/// Payoff-based regime slopes and unconditional PV contributions by regime.
/// Betas are the specified secant proxies, not fitted return-regression betas.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HenrikssonMertonConvertibleAsymmetryReport {
    pub risky_straight_bond_floor: f64,
    pub effective_terminal_conversion_strike: f64,
    pub benchmark_terminal_stock_hurdle: f64,
    pub prepaid_forward_parity_value: f64,
    pub embedded_conversion_call_value: f64,
    pub synthetic_protective_put_value: f64,
    pub convertible_fair_value: f64,
    pub henriksson_merton_down_market_beta: f64,
    pub henriksson_merton_up_market_beta: f64,
    pub henriksson_merton_asymmetry_gamma: f64,
    pub henriksson_merton_timing_option_value: f64,
    pub up_market_convertible_pv: f64,
    pub down_market_convertible_pv: f64,
    pub down_market_bond_floor_protection_cushion_pv: f64,
}

/// Evaluate bond/call and forward/put duality and a lognormal regime partition.
/// The timing option is a separate diagnostic, not an extra fair-value addend.
/// This is not a statistical market-timing test or a contractual CB pricer.
pub fn evaluate_henriksson_merton_convertible_asymmetry_and_capture(
    spec: &HenrikssonMertonConvertibleAsymmetrySpec,
) -> Result<HenrikssonMertonConvertibleAsymmetryReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidParameter(
            "invalid Henriksson-Merton convertible asymmetry specification".into(),
        )
    };
    let valid = [
        spec.spot_price,
        spec.par_value,
        spec.conversion_ratio,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.benchmark_hurdle_rate,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.par_value > 0.0
        && spec.conversion_ratio > 0.0
        && (0.0..=0.30).contains(&spec.annual_coupon_rate)
        && (0.10..=30.0).contains(&spec.maturity_years)
        && (-0.10..=0.25).contains(&spec.benchmark_hurdle_rate)
        && (-0.05..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.35).contains(&spec.credit_spread)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.05..=1.50).contains(&spec.equity_volatility);
    if !valid {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let y = spec.risk_free_rate + spec.credit_spread;
    let x = y * t;
    let annuity_factor = if x.abs() < 1e-3 {
        t * (1.0 - x / 2.0 + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
    } else {
        -(-x).exp_m1() / y
    };
    let risky_straight_bond_floor =
        spec.par_value * spec.annual_coupon_rate * annuity_factor + spec.par_value * (-x).exp();
    let effective_terminal_conversion_strike =
        (risky_straight_bond_floor * (spec.risk_free_rate * t).exp()) / spec.conversion_ratio;
    let benchmark_terminal_stock_hurdle = spec.spot_price * (spec.benchmark_hurdle_rate * t).exp();
    let prepaid_forward_parity_value =
        spec.conversion_ratio * spec.spot_price * (-spec.dividend_yield * t).exp();
    if [
        risky_straight_bond_floor,
        effective_terminal_conversion_strike,
        benchmark_terminal_stock_hurdle,
        prepaid_forward_parity_value,
    ]
    .iter()
    .any(|value| !value.is_finite() || *value < f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let v = spec.equity_volatility * t.sqrt();
    let d = |strike: f64| {
        let d1 = (brc_log_price_ratio(spec.spot_price, strike)
            + (spec.risk_free_rate - spec.dividend_yield
                + 0.5 * spec.equity_volatility * spec.equity_volatility)
                * t)
            / v;
        (d1, d1 - v)
    };
    let (d1_k_eff, d2_k_eff) = d(effective_terminal_conversion_strike);
    let embedded_conversion_call_value = (prepaid_forward_parity_value * norm_cdf(d1_k_eff)
        - risky_straight_bond_floor * norm_cdf(d2_k_eff))
    .max(0.0);
    let synthetic_protective_put_value = (risky_straight_bond_floor * norm_cdf(-d2_k_eff)
        - prepaid_forward_parity_value * norm_cdf(-d1_k_eff))
    .max(0.0);
    let convertible_fair_value = risky_straight_bond_floor + embedded_conversion_call_value;

    let s_up = benchmark_terminal_stock_hurdle * v.exp();
    if !s_up.is_finite() || s_up <= benchmark_terminal_stock_hurdle {
        return Err(invalid());
    }
    let henriksson_merton_down_market_beta =
        (1.0 - effective_terminal_conversion_strike / benchmark_terminal_stock_hurdle).max(0.0);
    let henriksson_merton_up_market_beta = ((effective_terminal_conversion_strike.max(s_up)
        - effective_terminal_conversion_strike.max(benchmark_terminal_stock_hurdle))
        / (s_up - benchmark_terminal_stock_hurdle))
        .clamp(0.0, 1.0);
    let henriksson_merton_asymmetry_gamma =
        (henriksson_merton_up_market_beta - henriksson_merton_down_market_beta).max(0.0);
    let (d1_sb, d2_sb) = d(benchmark_terminal_stock_hurdle);
    let c_bsm_sb = (spec.spot_price * (-spec.dividend_yield * t).exp() * norm_cdf(d1_sb)
        - benchmark_terminal_stock_hurdle * (-spec.risk_free_rate * t).exp() * norm_cdf(d2_sb))
    .max(0.0);
    let henriksson_merton_timing_option_value =
        henriksson_merton_asymmetry_gamma * spec.conversion_ratio * c_bsm_sb;

    let (d1_k_max, d2_k_max) =
        d(effective_terminal_conversion_strike.max(benchmark_terminal_stock_hurdle));
    let (d1_k_min, d2_k_min) =
        d(effective_terminal_conversion_strike.min(benchmark_terminal_stock_hurdle));
    let up_market_convertible_pv = risky_straight_bond_floor
        * (norm_cdf(d2_sb) - norm_cdf(d2_k_max)).max(0.0)
        + prepaid_forward_parity_value * norm_cdf(d1_k_max);
    let down_market_convertible_pv = risky_straight_bond_floor * norm_cdf(-d2_k_min)
        + prepaid_forward_parity_value * (norm_cdf(d1_k_min) - norm_cdf(d1_sb)).max(0.0);
    let down_market_equity_parity_pv = prepaid_forward_parity_value * norm_cdf(-d1_sb);
    let down_market_bond_floor_protection_cushion_pv =
        down_market_convertible_pv - down_market_equity_parity_pv;
    let report = HenrikssonMertonConvertibleAsymmetryReport {
        risky_straight_bond_floor,
        effective_terminal_conversion_strike,
        benchmark_terminal_stock_hurdle,
        prepaid_forward_parity_value,
        embedded_conversion_call_value,
        synthetic_protective_put_value,
        convertible_fair_value,
        henriksson_merton_down_market_beta,
        henriksson_merton_up_market_beta,
        henriksson_merton_asymmetry_gamma,
        henriksson_merton_timing_option_value,
        up_market_convertible_pv,
        down_market_convertible_pv,
        down_market_bond_floor_protection_cushion_pv,
    };
    if [
        report.risky_straight_bond_floor,
        report.effective_terminal_conversion_strike,
        report.benchmark_terminal_stock_hurdle,
        report.prepaid_forward_parity_value,
        report.embedded_conversion_call_value,
        report.synthetic_protective_put_value,
        report.convertible_fair_value,
        report.henriksson_merton_down_market_beta,
        report.henriksson_merton_up_market_beta,
        report.henriksson_merton_asymmetry_gamma,
        report.henriksson_merton_timing_option_value,
        report.up_market_convertible_pv,
        report.down_market_convertible_pv,
        report.down_market_bond_floor_protection_cushion_pv,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Contingent-interest convertible with a midpoint trigger-probability proxy.
/// Comparable-yield deductions are a supplied CPDI scenario, not a tax ruling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerContingentCouponTaxConvertibleSpec {
    pub face_value: f64,
    pub issue_price: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub base_coupon_rate: f64,
    pub contingent_coupon_rate: f64,
    pub contingent_trigger_parity_multiple: f64,
    pub contingent_coupon_start_year: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub corporate_tax_rate: f64,
}

/// Investor value, spot delta, and stylized issuer deduction present values.
/// Financing cost is a value difference, not an annualized yield or IRR.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerContingentCouponTaxConvertibleReport {
    pub conversion_price: f64,
    pub parity: f64,
    pub contingent_trigger_stock_price: f64,
    pub comparable_straight_yield: f64,
    pub straight_bond_floor: f64,
    pub conversion_option_value: f64,
    pub contingent_coupon_trigger_probability: f64,
    pub contingent_coupon_present_value: f64,
    pub contingent_coupon_equity_delta: f64,
    pub investor_convertible_value: f64,
    pub total_equity_delta: f64,
    pub standard_coupon_tax_shield_pv: f64,
    pub cpdi_comparable_yield_tax_shield_pv: f64,
    pub incremental_cpdi_tax_shield_pv: f64,
    pub net_issuer_cpdi_structuring_benefit: f64,
    pub effective_after_tax_issuer_financing_cost: f64,
}

/// Evaluate the prescribed continuous-annuity and BSM decomposition. Coupon
/// eligibility uses stock parity at one midpoint, not observed bond-price windows.
pub fn evaluate_contingent_coupon_tax_shield_convertible(
    spec: &DeSpiegeleerContingentCouponTaxConvertibleSpec,
) -> Result<DeSpiegeleerContingentCouponTaxConvertibleReport, InstrumentError> {
    let valid = [
        spec.face_value,
        spec.issue_price,
        spec.conversion_ratio,
        spec.spot_price,
        spec.base_coupon_rate,
        spec.contingent_coupon_rate,
        spec.contingent_trigger_parity_multiple,
        spec.contingent_coupon_start_year,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.corporate_tax_rate,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.face_value > 0.0
        && spec.issue_price > 0.0
        && spec.conversion_ratio > 0.0
        && spec.spot_price > 0.0
        && (0.0..=0.50).contains(&spec.base_coupon_rate)
        && spec.contingent_coupon_rate > 0.0
        && spec.contingent_coupon_rate <= 0.50
        && (1.0..=5.0).contains(&spec.contingent_trigger_parity_multiple)
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 50.0
        && spec.contingent_coupon_start_year >= 0.0
        && spec.contingent_coupon_start_year < spec.maturity_years
        && (-0.05..=0.50).contains(&spec.risk_free_rate)
        && (0.0..=1.00).contains(&spec.credit_spread)
        && spec.risk_free_rate + spec.credit_spread > 0.0
        && (0.0..=0.50).contains(&spec.dividend_yield)
        && spec.equity_volatility > 0.0
        && spec.equity_volatility <= 5.0
        && (0.0..=0.60).contains(&spec.corporate_tax_rate);
    if !valid {
        return Err(InstrumentError::InvalidInput(
            "invalid De Spiegeleer contingent-coupon tax convertible inputs".into(),
        ));
    }
    let conversion_price = spec.face_value / spec.conversion_ratio;
    let parity = spec.conversion_ratio * spec.spot_price;
    let contingent_trigger_stock_price = spec.contingent_trigger_parity_multiple * conversion_price;
    let comparable_straight_yield = spec.risk_free_rate + spec.credit_spread;
    // Retain the existing rejection of a subnormal comparable-yield scale.
    if comparable_straight_yield < f64::MIN_POSITIVE {
        return Err(InstrumentError::InvalidInput(
            "contingent-coupon tax convertible result is non-finite or underflowed".into(),
        ));
    }
    let df_comp_maturity = (-comparable_straight_yield * spec.maturity_years).exp();
    let df_comp_start = (-comparable_straight_yield * spec.contingent_coupon_start_year).exp();
    let (annuity_full, annuity_contingent_window) =
        if (comparable_straight_yield * spec.maturity_years).abs() < 1e-4 {
            let annuity_series = |t: f64| {
                let x = comparable_straight_yield * t;
                t * (1.0 - 0.5 * x + x.powi(2) / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0
                    - x.powi(5) / 720.0)
            };
            (
                annuity_series(spec.maturity_years),
                df_comp_start
                    * annuity_series(spec.maturity_years - spec.contingent_coupon_start_year),
            )
        } else {
            (
                -(-comparable_straight_yield * spec.maturity_years).exp_m1()
                    / comparable_straight_yield,
                -df_comp_start
                    * (-comparable_straight_yield
                        * (spec.maturity_years - spec.contingent_coupon_start_year))
                        .exp_m1()
                    / comparable_straight_yield,
            )
        };
    let straight_bond_floor =
        spec.base_coupon_rate * spec.face_value * annuity_full + spec.face_value * df_comp_maturity;
    if ![
        conversion_price,
        parity,
        contingent_trigger_stock_price,
        straight_bond_floor,
    ]
    .iter()
    .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
    {
        return Err(InstrumentError::InvalidInput(
            "contingent-coupon tax convertible result is non-finite or underflowed".into(),
        ));
    }
    let t_mid = 0.5 * (spec.contingent_coupon_start_year + spec.maturity_years);
    let sqrt_t_mid = t_mid.sqrt();
    let sigma_sqrt_t_mid = spec.equity_volatility * sqrt_t_mid;
    let d2_trig = (brc_log_price_ratio(spec.spot_price, contingent_trigger_stock_price)
        + (spec.risk_free_rate
            - spec.dividend_yield
            - 0.5 * spec.equity_volatility * spec.equity_volatility)
            * t_mid)
        / sigma_sqrt_t_mid;
    let contingent_coupon_trigger_probability = ql_math::norm_cdf(d2_trig);
    let contingent_coupon_present_value = spec.contingent_coupon_rate
        * spec.face_value
        * contingent_coupon_trigger_probability
        * annuity_contingent_window;
    let contingent_coupon_equity_delta = spec.contingent_coupon_rate
        * spec.face_value
        * annuity_contingent_window
        * ql_math::norm_pdf(d2_trig)
        / (spec.spot_price * sigma_sqrt_t_mid);
    let sqrt_t = spec.maturity_years.sqrt();
    let sigma_sqrt_t = spec.equity_volatility * sqrt_t;
    let d1 = (brc_log_price_ratio(spec.spot_price, conversion_price)
        + (spec.risk_free_rate - spec.dividend_yield
            + 0.5 * spec.equity_volatility * spec.equity_volatility)
            * spec.maturity_years)
        / sigma_sqrt_t;
    let d2 = d1 - sigma_sqrt_t;
    let df_div = (-spec.dividend_yield * spec.maturity_years).exp();
    let df_rf = (-spec.risk_free_rate * spec.maturity_years).exp();
    let conversion_option_value = spec.conversion_ratio
        * (spec.spot_price * df_div * ql_math::norm_cdf(d1)
            - conversion_price * df_rf * ql_math::norm_cdf(d2));
    let investor_convertible_value =
        straight_bond_floor + conversion_option_value + contingent_coupon_present_value;
    let total_equity_delta =
        spec.conversion_ratio * df_div * ql_math::norm_cdf(d1) + contingent_coupon_equity_delta;
    let standard_coupon_tax_shield_pv =
        spec.corporate_tax_rate * spec.base_coupon_rate * spec.face_value * annuity_full;
    let cpdi_comparable_yield_tax_shield_pv =
        spec.corporate_tax_rate * comparable_straight_yield * spec.issue_price * annuity_full;
    let incremental_cpdi_tax_shield_pv =
        cpdi_comparable_yield_tax_shield_pv - standard_coupon_tax_shield_pv;
    let net_issuer_cpdi_structuring_benefit =
        incremental_cpdi_tax_shield_pv - contingent_coupon_present_value;
    let effective_after_tax_issuer_financing_cost =
        investor_convertible_value - cpdi_comparable_yield_tax_shield_pv;
    let report = DeSpiegeleerContingentCouponTaxConvertibleReport {
        conversion_price,
        parity,
        contingent_trigger_stock_price,
        comparable_straight_yield,
        straight_bond_floor,
        conversion_option_value,
        contingent_coupon_trigger_probability,
        contingent_coupon_present_value,
        contingent_coupon_equity_delta,
        investor_convertible_value,
        total_equity_delta,
        standard_coupon_tax_shield_pv,
        cpdi_comparable_yield_tax_shield_pv,
        incremental_cpdi_tax_shield_pv,
        net_issuer_cpdi_structuring_benefit,
        effective_after_tax_issuer_financing_cost,
    };
    if [
        report.conversion_price,
        report.parity,
        report.contingent_trigger_stock_price,
        report.comparable_straight_yield,
        report.straight_bond_floor,
        report.conversion_option_value,
        report.contingent_coupon_trigger_probability,
        report.contingent_coupon_present_value,
        report.contingent_coupon_equity_delta,
        report.investor_convertible_value,
        report.total_equity_delta,
        report.standard_coupon_tax_shield_pv,
        report.cpdi_comparable_yield_tax_shield_pv,
        report.incremental_cpdi_tax_shield_pv,
        report.net_issuer_cpdi_structuring_benefit,
        report.effective_after_tax_issuer_financing_cost,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(conversion_price > 0.0
            && parity > 0.0
            && contingent_trigger_stock_price > 0.0
            && straight_bond_floor > 0.0
            && conversion_option_value > 0.0
            && contingent_coupon_present_value > 0.0
            && investor_convertible_value > 0.0)
    {
        return Err(InstrumentError::InvalidInput(
            "contingent-coupon tax convertible result is non-finite or underflowed".into(),
        ));
    }
    Ok(report)
}

/// European combination-settlement convertible and a supplied EPS scenario.
/// Cash fraction one is net-share settlement; zero is physical settlement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerNetShareSettledConvertibleSpec {
    pub par_principal: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
    pub annual_coupon_rate: f64,
    pub coupon_frequency_per_year: usize,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub cash_par_settlement_fraction: f64,
    pub basic_shares_outstanding_per_bond: f64,
    pub annual_net_income_per_bond: f64,
    pub after_tax_interest_addback_per_bond: f64,
}

/// Floor-plus-call valuation, cash-principal credit haircut, delivered shares,
/// and stylized if-converted versus net-share EPS with anti-dilution caps.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerNetShareSettledConvertibleReport {
    pub conversion_price: f64,
    pub conversion_parity: f64,
    pub risky_straight_bond_floor: f64,
    pub physical_settlement_call_option_value: f64,
    pub physical_settlement_convertible_value: f64,
    pub net_share_cash_par_credit_haircut: f64,
    pub net_share_settled_convertible_value: f64,
    pub spot_intrinsic_net_shares_delivered: f64,
    pub expected_risk_neutral_net_shares_delivered: f64,
    pub physical_settlement_equity_delta: f64,
    pub net_share_settled_equity_delta: f64,
    pub basic_eps: f64,
    pub if_converted_diluted_eps: f64,
    pub treasury_stock_net_share_diluted_eps: f64,
    pub net_share_eps_accretion_shield: f64,
}

/// Evaluate the supplied Instrument X / combination-settlement approximation.
/// Credit spread applies to the bond floor and cash principal on conversion.
/// EPS is a scenario calculation, not a determination of accounting eligibility.
pub fn evaluate_net_share_settled_convertible_and_eps_dilution(
    spec: &DeSpiegeleerNetShareSettledConvertibleSpec,
) -> Result<DeSpiegeleerNetShareSettledConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid De Spiegeleer net-share-settled convertible specification".to_string(),
        )
    };
    if [
        spec.par_principal,
        spec.conversion_ratio,
        spec.spot_price,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.cash_par_settlement_fraction,
        spec.basic_shares_outstanding_per_bond,
        spec.annual_net_income_per_bond,
        spec.after_tax_interest_addback_per_bond,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.par_principal <= 0.0
        || spec.conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || spec.annual_coupon_rate < 0.0
        || !matches!(spec.coupon_frequency_per_year, 1 | 2 | 4 | 12)
        || spec.maturity_years <= 0.0
        || spec.credit_spread < 0.0
        || spec.dividend_yield < 0.0
        || spec.equity_volatility <= 0.0
        || !(0.0..=1.0).contains(&spec.cash_par_settlement_fraction)
        || spec.basic_shares_outstanding_per_bond <= 0.0
        || spec.annual_net_income_per_bond <= 0.0
        || spec.after_tax_interest_addback_per_bond < 0.0
        || spec.risk_free_rate + spec.credit_spread <= -1.0
    {
        return Err(invalid());
    }
    let conversion_price = spec.par_principal / spec.conversion_ratio;
    let conversion_parity = spec.conversion_ratio * spec.spot_price;
    let t = spec.maturity_years;
    let risky_rate = spec.risk_free_rate + spec.credit_spread;
    let frequency = spec.coupon_frequency_per_year as f64;
    let dt = 1.0 / frequency;
    let coupon_per_period = spec.par_principal * spec.annual_coupon_rate / frequency;
    let sigma_sqrt_t = spec.equity_volatility * t.sqrt();
    let coupon_steps = (t / dt).ceil();
    if !conversion_price.is_finite()
        || conversion_price <= 0.0
        || !conversion_parity.is_finite()
        || conversion_parity <= 0.0
        || !sigma_sqrt_t.is_finite()
        || sigma_sqrt_t <= 0.0
        || !coupon_steps.is_finite()
        || coupon_steps >= usize::MAX as f64
        || t - dt == t
    {
        return Err(invalid());
    }
    // Reversing the backward schedule visits exactly its positive coupon times
    // in ascending order, without allocating a separate sorted time vector.
    let mut risky_straight_bond_floor = 0.0;
    for k in (0..=coupon_steps as usize).rev() {
        let time = t - k as f64 * dt;
        if time > 1e-12 {
            risky_straight_bond_floor += coupon_per_period * (-risky_rate * time).exp();
        }
    }
    let df_r = (-spec.risk_free_rate * t).exp();
    let df_risky = (-risky_rate * t).exp();
    let df_q = (-spec.dividend_yield * t).exp();
    risky_straight_bond_floor += spec.par_principal * df_risky;
    let sigma_sq = spec.equity_volatility * spec.equity_volatility;
    let d1 = (brc_log_price_ratio(spec.spot_price, conversion_price)
        + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma_sq) * t)
        / sigma_sqrt_t;
    let d2 = d1 - sigma_sqrt_t;
    let d3 = d2 - sigma_sqrt_t;
    let cdf_d1 = norm_cdf(d1);
    let cdf_d2 = norm_cdf(d2);
    let cdf_d3 = norm_cdf(d3);
    let call_per_share = spec.spot_price * df_q * cdf_d1 - conversion_price * df_r * cdf_d2;
    let physical_settlement_call_option_value = spec.conversion_ratio * call_per_share.max(0.0);
    let physical_settlement_convertible_value =
        risky_straight_bond_floor + physical_settlement_call_option_value;
    let cash_fraction = spec.cash_par_settlement_fraction;
    let physical_settlement_equity_delta = spec.conversion_ratio * df_q * cdf_d1;
    // Check the clamp bounds before clamping, including NaNs masked by max.
    if !call_per_share.is_finite()
        || !physical_settlement_call_option_value.is_finite()
        || !physical_settlement_equity_delta.is_finite()
    {
        return Err(invalid());
    }
    let raw_haircut = cash_fraction * spec.par_principal * (df_r - df_risky) * cdf_d2;
    let net_share_cash_par_credit_haircut =
        raw_haircut.clamp(0.0, physical_settlement_call_option_value);
    let net_share_settled_convertible_value = risky_straight_bond_floor
        + (physical_settlement_call_option_value - net_share_cash_par_credit_haircut);
    let spot_intrinsic_net_shares_delivered = if spec.spot_price <= conversion_price {
        0.0
    } else {
        (1.0 - cash_fraction) * spec.conversion_ratio
            + cash_fraction * spec.conversion_ratio * (1.0 - conversion_price / spec.spot_price)
    };
    let inverse_spot_expectation = if cdf_d3 == 0.0 {
        0.0
    } else {
        let ratio = conversion_price / spec.spot_price;
        let exponent = -(spec.risk_free_rate - spec.dividend_yield - sigma_sq) * t;
        let direct = ratio * exponent.exp() * cdf_d3;
        if direct.is_finite() {
            direct
        } else {
            let log_ratio = if ratio.is_finite() && ratio > 0.0 {
                ratio.ln()
            } else {
                conversion_price.ln() - spec.spot_price.ln()
            };
            (log_ratio + exponent + cdf_d3.ln()).exp()
        }
    };
    if !inverse_spot_expectation.is_finite() {
        return Err(invalid());
    }
    let expected_risk_neutral_net_shares_delivered =
        spec.conversion_ratio * (cdf_d2 - cash_fraction * inverse_spot_expectation).clamp(0.0, 1.0);
    let net_share_settled_equity_delta = (physical_settlement_equity_delta
        - cash_fraction
            * spec.par_principal
            * (df_r - df_risky)
            * (norm_pdf(d2) / (spec.spot_price * sigma_sqrt_t)))
        .clamp(0.0, physical_settlement_equity_delta);
    let basic_eps = spec.annual_net_income_per_bond / spec.basic_shares_outstanding_per_bond;
    let diluted_income = spec.annual_net_income_per_bond
        + (1.0 - cash_fraction) * spec.after_tax_interest_addback_per_bond;
    let diluted_eps = |additional_shares: f64| {
        let diluted_shares = spec.basic_shares_outstanding_per_bond + additional_shares;
        if diluted_income.is_finite() && diluted_shares.is_finite() {
            diluted_income / diluted_shares
        } else {
            // Only rescale overflowing sums, preserving ordinary-input arithmetic.
            let interest_addback = (1.0 - cash_fraction) * spec.after_tax_interest_addback_per_bond;
            let scale = spec
                .annual_net_income_per_bond
                .max(interest_addback)
                .max(spec.basic_shares_outstanding_per_bond)
                .max(additional_shares);
            (spec.annual_net_income_per_bond / scale + interest_addback / scale)
                / (spec.basic_shares_outstanding_per_bond / scale + additional_shares / scale)
        }
    };
    let if_converted_diluted_eps = basic_eps.min(diluted_eps(spec.conversion_ratio));
    let treasury_stock_net_share_diluted_eps =
        basic_eps.min(diluted_eps(spot_intrinsic_net_shares_delivered));
    let net_share_eps_accretion_shield =
        (treasury_stock_net_share_diluted_eps - if_converted_diluted_eps).max(0.0);
    let report = DeSpiegeleerNetShareSettledConvertibleReport {
        conversion_price,
        conversion_parity,
        risky_straight_bond_floor,
        physical_settlement_call_option_value,
        physical_settlement_convertible_value,
        net_share_cash_par_credit_haircut,
        net_share_settled_convertible_value,
        spot_intrinsic_net_shares_delivered,
        expected_risk_neutral_net_shares_delivered,
        physical_settlement_equity_delta,
        net_share_settled_equity_delta,
        basic_eps,
        if_converted_diluted_eps,
        treasury_stock_net_share_diluted_eps,
        net_share_eps_accretion_shield,
    };
    if [
        report.conversion_price,
        report.conversion_parity,
        report.risky_straight_bond_floor,
        report.physical_settlement_call_option_value,
        report.physical_settlement_convertible_value,
        report.net_share_cash_par_credit_haircut,
        report.net_share_settled_convertible_value,
        report.spot_intrinsic_net_shares_delivered,
        report.expected_risk_neutral_net_shares_delivered,
        report.physical_settlement_equity_delta,
        report.net_share_settled_equity_delta,
        report.basic_eps,
        report.if_converted_diluted_eps,
        report.treasury_stock_net_share_diluted_eps,
        report.net_share_eps_accretion_shield,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.conversion_price < f64::MIN_POSITIVE
        || report.conversion_parity < f64::MIN_POSITIVE
        || report.risky_straight_bond_floor < f64::MIN_POSITIVE
        || report.physical_settlement_convertible_value < f64::MIN_POSITIVE
        || report.net_share_settled_convertible_value < f64::MIN_POSITIVE
        || report.basic_eps < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// European warrant/convertible comparison with a stochastic bond strike and
/// caller-supplied equity/bond volatility and correlation, not a calibrated
/// default model. Coupon dates step backward from maturity, including a stub.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerWarrantBondVsConvertibleDecompositionSpec {
    pub par_notional: f64,
    pub conversion_ratio_shares: f64,
    pub spot_price_s0: f64,
    pub coupon_rate_annual: f64,
    pub coupon_frequency_per_year: usize,
    pub maturity_years_t: f64,
    pub risk_free_rate_r: f64,
    pub credit_spread_s: f64,
    pub dividend_yield_q: f64,
    pub equity_volatility_sigma_s: f64,
    pub bond_floor_volatility_sigma_b: f64,
    pub equity_bond_correlation_rho: f64,
    pub existing_shares_per_bond_n0: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerWarrantBondVsConvertibleDecompositionReport {
    pub stated_conversion_price_k: f64,
    pub conversion_parity: f64,
    pub risky_straight_bond_floor: f64,
    pub risk_free_cash_strike_pv: f64,
    pub margrabe_exchange_volatility: f64,
    pub dilution_ownership_factor: f64,
    pub detachable_cash_warrant_value: f64,
    pub embedded_margrabe_conversion_option_value: f64,
    pub usable_bond_warrant_value: f64,
    pub synthetic_warrant_plus_bond_package_value: f64,
    pub embedded_convertible_bond_value: f64,
    pub usable_bond_warrant_package_value: f64,
    pub strike_floor_shift_advantage_for_convertible: f64,
    pub margrabe_volatility_correlation_wedge: f64,
    pub net_convertible_minus_warrant_package_spread: f64,
}

/// Separate the bond-strike shift from the Margrabe volatility/correlation wedge.
/// The usable-bond warrant is a cheapest-strike/max-volatility dominance envelope,
/// not an exact option on the minimum of two stochastic delivery assets.
pub fn evaluate_warrant_bond_vs_embedded_convertible_decomposition(
    spec: &DeSpiegeleerWarrantBondVsConvertibleDecompositionSpec,
) -> Result<DeSpiegeleerWarrantBondVsConvertibleDecompositionReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid De Spiegeleer warrant-bond vs convertible decomposition specification"
                .to_string(),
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
        spec.equity_volatility_sigma_s,
        spec.bond_floor_volatility_sigma_b,
        spec.equity_bond_correlation_rho,
        spec.existing_shares_per_bond_n0,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.par_notional <= 0.0
        || spec.conversion_ratio_shares <= 0.0
        || spec.spot_price_s0 < f64::MIN_POSITIVE
        || spec.coupon_rate_annual < 0.0
        || !matches!(spec.coupon_frequency_per_year, 1 | 2 | 4 | 12)
        || spec.maturity_years_t <= 0.0
        || spec.credit_spread_s < 0.0
        || spec.dividend_yield_q < 0.0
        || spec.equity_volatility_sigma_s <= 0.0
        || spec.bond_floor_volatility_sigma_b < 0.0
        || !(-0.999..=0.999).contains(&spec.equity_bond_correlation_rho)
        || spec.existing_shares_per_bond_n0 <= 0.0
        || spec.risk_free_rate_r + spec.credit_spread_s <= -1.0
    {
        return Err(invalid());
    }
    let t = spec.maturity_years_t;
    let stated_conversion_price_k = spec.par_notional / spec.conversion_ratio_shares;
    let conversion_parity = spec.conversion_ratio_shares * spec.spot_price_s0;
    let risky_rate = spec.risk_free_rate_r + spec.credit_spread_s;
    let m = spec.coupon_frequency_per_year as f64;
    let dt = 1.0 / m;
    let coupon_per_period = spec.par_notional * spec.coupon_rate_annual / m;
    let coupon_steps = (t / dt).ceil();
    let risk_free_cash_strike_pv = spec.par_notional * (-spec.risk_free_rate_r * t).exp();
    let total_shares = spec.existing_shares_per_bond_n0 + spec.conversion_ratio_shares;
    let dilution_ownership_factor = if total_shares.is_finite() {
        spec.existing_shares_per_bond_n0 / total_shares
    } else {
        1.0 / (1.0 + spec.conversion_ratio_shares / spec.existing_shares_per_bond_n0)
    };
    let exchange_variance = spec.equity_volatility_sigma_s.powi(2)
        - 2.0
            * spec.equity_bond_correlation_rho
            * spec.equity_volatility_sigma_s
            * spec.bond_floor_volatility_sigma_b
        + spec.bond_floor_volatility_sigma_b.powi(2);
    if [
        stated_conversion_price_k,
        conversion_parity,
        risky_rate,
        coupon_per_period,
        risk_free_cash_strike_pv,
        dilution_ownership_factor,
        exchange_variance,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || stated_conversion_price_k < f64::MIN_POSITIVE
        || conversion_parity <= 0.0
        || risk_free_cash_strike_pv <= 0.0
        || dilution_ownership_factor <= 0.0
        || dilution_ownership_factor >= 1.0
        || !coupon_steps.is_finite()
        || coupon_steps >= usize::MAX as f64
        || t - dt == t
    {
        return Err(invalid());
    }
    let margrabe_exchange_volatility = exchange_variance.max(1e-16).sqrt();
    // Reverse the backward-grid indices to sum coupon PVs chronologically.
    let mut risky_straight_bond_floor = 0.0;
    if coupon_per_period != 0.0 {
        for k in (0..=coupon_steps as usize).rev() {
            let time = t - k as f64 * dt;
            if time > 1e-12 {
                risky_straight_bond_floor += coupon_per_period * (-risky_rate * time).exp();
            }
        }
    }
    risky_straight_bond_floor += spec.par_notional * (-risky_rate * t).exp();
    let asset_pv =
        dilution_ownership_factor * conversion_parity * (-spec.dividend_yield_q * t).exp();
    if !risky_straight_bond_floor.is_finite()
        || risky_straight_bond_floor < f64::MIN_POSITIVE
        || !asset_pv.is_finite()
    {
        return Err(invalid());
    }
    let exchange_call = |asset_pv: f64, strike_pv: f64, vol: f64| -> f64 {
        let v = vol * t.sqrt();
        if !v.is_finite() || v <= 0.0 {
            return f64::NAN;
        }
        let log_ratio = brc_log_price_ratio(asset_pv, strike_pv);
        let d1 = (log_ratio + 0.5 * v * v) / v;
        let d2 = d1 - v;
        let raw_call = asset_pv * norm_cdf(d1) - strike_pv * norm_cdf(d2);
        // Do not let max turn a non-finite primitive into a valid zero payoff.
        if raw_call.is_finite() {
            raw_call.max(0.0)
        } else {
            raw_call
        }
    };
    let detachable_cash_warrant_value = exchange_call(
        asset_pv,
        risk_free_cash_strike_pv,
        spec.equity_volatility_sigma_s,
    );
    let fixed_vol_conversion_option = exchange_call(
        asset_pv,
        risky_straight_bond_floor,
        spec.equity_volatility_sigma_s,
    );
    let embedded_margrabe_conversion_option_value = exchange_call(
        asset_pv,
        risky_straight_bond_floor,
        margrabe_exchange_volatility,
    );
    let usable_raw = exchange_call(
        asset_pv,
        risky_straight_bond_floor.min(risk_free_cash_strike_pv),
        spec.equity_volatility_sigma_s
            .max(margrabe_exchange_volatility),
    );
    if [
        detachable_cash_warrant_value,
        fixed_vol_conversion_option,
        embedded_margrabe_conversion_option_value,
        usable_raw,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    let usable_bond_warrant_value = usable_raw
        .max(detachable_cash_warrant_value.max(embedded_margrabe_conversion_option_value));
    let synthetic_warrant_plus_bond_package_value =
        risky_straight_bond_floor + detachable_cash_warrant_value;
    let embedded_convertible_bond_value =
        risky_straight_bond_floor + embedded_margrabe_conversion_option_value;
    let usable_bond_warrant_package_value = risky_straight_bond_floor + usable_bond_warrant_value;
    let strike_floor_shift_advantage_for_convertible =
        fixed_vol_conversion_option - detachable_cash_warrant_value;
    let margrabe_volatility_correlation_wedge =
        embedded_margrabe_conversion_option_value - fixed_vol_conversion_option;
    let net_convertible_minus_warrant_package_spread =
        embedded_convertible_bond_value - synthetic_warrant_plus_bond_package_value;
    let report = DeSpiegeleerWarrantBondVsConvertibleDecompositionReport {
        stated_conversion_price_k,
        conversion_parity,
        risky_straight_bond_floor,
        risk_free_cash_strike_pv,
        margrabe_exchange_volatility,
        dilution_ownership_factor,
        detachable_cash_warrant_value,
        embedded_margrabe_conversion_option_value,
        usable_bond_warrant_value,
        synthetic_warrant_plus_bond_package_value,
        embedded_convertible_bond_value,
        usable_bond_warrant_package_value,
        strike_floor_shift_advantage_for_convertible,
        margrabe_volatility_correlation_wedge,
        net_convertible_minus_warrant_package_spread,
    };
    if [
        report.stated_conversion_price_k,
        report.conversion_parity,
        report.risky_straight_bond_floor,
        report.risk_free_cash_strike_pv,
        report.margrabe_exchange_volatility,
        report.dilution_ownership_factor,
        report.detachable_cash_warrant_value,
        report.embedded_margrabe_conversion_option_value,
        report.usable_bond_warrant_value,
        report.synthetic_warrant_plus_bond_package_value,
        report.embedded_convertible_bond_value,
        report.usable_bond_warrant_package_value,
        report.strike_floor_shift_advantage_for_convertible,
        report.margrabe_volatility_correlation_wedge,
        report.net_convertible_minus_warrant_package_spread,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.stated_conversion_price_k < f64::MIN_POSITIVE
        || report.conversion_parity <= 0.0
        || report.risky_straight_bond_floor < f64::MIN_POSITIVE
        || report.risk_free_cash_strike_pv <= 0.0
        || report.dilution_ownership_factor <= 0.0
        || report.dilution_ownership_factor >= 1.0
        || report.synthetic_warrant_plus_bond_package_value < f64::MIN_POSITIVE
        || report.embedded_convertible_bond_value < f64::MIN_POSITIVE
        || report.usable_bond_warrant_package_value <= 0.0
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Milestone-financing down-round scenario with four anti-dilution regimes.
/// The option pool is included in the broad base and excluded from the narrow
/// base; financing size and the down-round price are exogenous inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CornelliYoshaConvertibleMilestoneAntiDilutionSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub initial_conversion_price: f64,
    pub existing_common_shares: f64,
    pub option_pool_shares: f64,
    pub down_round_new_capital: f64,
    pub down_round_issue_price: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
}

/// Continuous-coupon risky floor plus European-call proxy at each adjusted ratio.
/// Extra dilution is the increase in CB ownership, not founder-only ownership loss.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CornelliYoshaConvertibleMilestoneAntiDilutionReport {
    pub risky_straight_bond_floor: f64,
    pub initial_conversion_ratio: f64,
    pub down_round_new_shares_issued: f64,
    pub broad_based_wa_conversion_price: f64,
    pub broad_based_wa_conversion_ratio: f64,
    pub narrow_based_wa_conversion_price: f64,
    pub narrow_based_wa_conversion_ratio: f64,
    pub full_ratchet_conversion_price: f64,
    pub full_ratchet_conversion_ratio: f64,
    pub unprotected_convertible_value: f64,
    pub broad_based_wa_convertible_value: f64,
    pub narrow_based_wa_convertible_value: f64,
    pub full_ratchet_convertible_value: f64,
    pub full_ratchet_protection_uplift: f64,
    pub broad_based_wa_protection_uplift: f64,
    pub founder_extra_dilution_from_full_ratchet: f64,
}

/// Compare unprotected, broad/narrow weighted-average and full-ratchet terms.
/// This supplied closed-form proxy does not solve endogenous financing decisions,
/// contractual early exercise, or the full staged-financing agency problem.
pub fn evaluate_convertible_milestone_anti_dilution_ratchet(
    spec: &CornelliYoshaConvertibleMilestoneAntiDilutionSpec,
) -> Result<CornelliYoshaConvertibleMilestoneAntiDilutionReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidParameter(
            "invalid Cornelli-Yosha convertible milestone anti-dilution specification".into(),
        )
    };
    let valid = [
        spec.spot_price,
        spec.par_value,
        spec.initial_conversion_price,
        spec.existing_common_shares,
        spec.option_pool_shares,
        spec.down_round_new_capital,
        spec.down_round_issue_price,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.par_value > 0.0
        && spec.initial_conversion_price > 0.0
        && spec.existing_common_shares > 0.0
        && spec.option_pool_shares >= 0.0
        && spec.down_round_new_capital > 0.0
        && spec.down_round_issue_price > 0.0
        && spec.down_round_issue_price <= spec.initial_conversion_price
        && (0.0..=0.30).contains(&spec.annual_coupon_rate)
        && (0.10..=30.0).contains(&spec.maturity_years)
        && (-0.05..=0.25).contains(&spec.risk_free_rate)
        && (0.0..=0.35).contains(&spec.credit_spread)
        && (0.0..=0.25).contains(&spec.dividend_yield)
        && (0.05..=1.50).contains(&spec.equity_volatility);
    if !valid {
        return Err(invalid());
    }
    let y = spec.risk_free_rate + spec.credit_spread;
    let t = spec.maturity_years;
    let x = y * t;
    let annuity = if x.abs() < 1e-3 {
        t * (1.0 - x / 2.0 + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
    } else {
        -(-x).exp_m1() / y
    };
    let risky_straight_bond_floor =
        spec.par_value * spec.annual_coupon_rate * annuity + spec.par_value * (-x).exp();
    let initial_conversion_ratio = spec.par_value / spec.initial_conversion_price;
    let down_round_new_shares_issued = spec.down_round_new_capital / spec.down_round_issue_price;
    let shares_at_old_price = spec.down_round_new_capital / spec.initial_conversion_price;
    let n_nb = spec.existing_common_shares + initial_conversion_ratio;
    let n_bb = n_nb + spec.option_pool_shares;
    let weighted_price_factor = |base: f64, pool: f64| {
        let numerator = base + shares_at_old_price;
        let denominator = base + down_round_new_shares_issued;
        if numerator.is_finite() && denominator.is_finite() {
            numerator / denominator
        } else {
            // Normalize only overflowing sums; ordinary inputs retain their
            // original addition/division order and weighted-average terms.
            let scale = spec
                .existing_common_shares
                .max(initial_conversion_ratio)
                .max(pool)
                .max(down_round_new_shares_issued)
                .max(shares_at_old_price);
            let scaled_base = spec.existing_common_shares / scale
                + initial_conversion_ratio / scale
                + pool / scale;
            (scaled_base + shares_at_old_price / scale)
                / (scaled_base + down_round_new_shares_issued / scale)
        }
    };
    let broad_based_wa_conversion_price =
        spec.initial_conversion_price * weighted_price_factor(n_bb, spec.option_pool_shares);
    let broad_based_wa_conversion_ratio = spec.par_value / broad_based_wa_conversion_price;
    let narrow_based_wa_conversion_price =
        spec.initial_conversion_price * weighted_price_factor(n_nb, 0.0);
    let narrow_based_wa_conversion_ratio = spec.par_value / narrow_based_wa_conversion_price;
    let full_ratchet_conversion_price = spec.down_round_issue_price;
    let full_ratchet_conversion_ratio = spec.par_value / full_ratchet_conversion_price;
    let cb_value_at_ratio = |cr: f64| -> Option<f64> {
        let fwd_parity = cr * spec.spot_price * (-spec.dividend_yield * spec.maturity_years).exp();
        if !(fwd_parity >= f64::MIN_POSITIVE
            && fwd_parity.is_finite()
            && risky_straight_bond_floor >= f64::MIN_POSITIVE
            && risky_straight_bond_floor.is_finite())
        {
            return None;
        }
        let ratio = fwd_parity / risky_straight_bond_floor;
        let log_ratio = if ratio.is_finite() && ratio > 0.0 {
            ratio.ln()
        } else {
            fwd_parity.ln() - risky_straight_bond_floor.ln()
        };
        let v = spec.equity_volatility * spec.maturity_years.sqrt();
        let d1 = (log_ratio + 0.5 * v * v) / v;
        let d2 = d1 - v;
        let call = (fwd_parity * norm_cdf(d1) - risky_straight_bond_floor * norm_cdf(d2)).max(0.0);
        Some(risky_straight_bond_floor + call)
    };
    let unprotected_convertible_value =
        cb_value_at_ratio(initial_conversion_ratio).ok_or_else(invalid)?;
    let broad_based_wa_convertible_value = cb_value_at_ratio(broad_based_wa_conversion_ratio)
        .ok_or_else(invalid)?
        .max(unprotected_convertible_value);
    let narrow_based_wa_convertible_value = cb_value_at_ratio(narrow_based_wa_conversion_ratio)
        .ok_or_else(invalid)?
        .max(broad_based_wa_convertible_value);
    let full_ratchet_convertible_value = cb_value_at_ratio(full_ratchet_conversion_ratio)
        .ok_or_else(invalid)?
        .max(narrow_based_wa_convertible_value);
    let full_ratchet_protection_uplift =
        (full_ratchet_convertible_value - unprotected_convertible_value).max(0.0);
    let broad_based_wa_protection_uplift =
        (broad_based_wa_convertible_value - unprotected_convertible_value).max(0.0);
    let n_non_cb =
        spec.existing_common_shares + spec.option_pool_shares + down_round_new_shares_issued;
    let ownership_share = |cr: f64| {
        let total = n_non_cb + cr;
        if total.is_finite() {
            cr / total
        } else {
            let scale = spec
                .existing_common_shares
                .max(spec.option_pool_shares)
                .max(down_round_new_shares_issued)
                .max(cr);
            (cr / scale)
                / (spec.existing_common_shares / scale
                    + spec.option_pool_shares / scale
                    + down_round_new_shares_issued / scale
                    + cr / scale)
        }
    };
    let share_0 = ownership_share(initial_conversion_ratio);
    let share_fr = ownership_share(full_ratchet_conversion_ratio);
    let founder_extra_dilution_from_full_ratchet = (share_fr - share_0).max(0.0);
    let report = CornelliYoshaConvertibleMilestoneAntiDilutionReport {
        risky_straight_bond_floor,
        initial_conversion_ratio,
        down_round_new_shares_issued,
        broad_based_wa_conversion_price,
        broad_based_wa_conversion_ratio,
        narrow_based_wa_conversion_price,
        narrow_based_wa_conversion_ratio,
        full_ratchet_conversion_price,
        full_ratchet_conversion_ratio,
        unprotected_convertible_value,
        broad_based_wa_convertible_value,
        narrow_based_wa_convertible_value,
        full_ratchet_convertible_value,
        full_ratchet_protection_uplift,
        broad_based_wa_protection_uplift,
        founder_extra_dilution_from_full_ratchet,
    };
    if [
        report.risky_straight_bond_floor,
        report.initial_conversion_ratio,
        report.down_round_new_shares_issued,
        report.broad_based_wa_conversion_price,
        report.broad_based_wa_conversion_ratio,
        report.narrow_based_wa_conversion_price,
        report.narrow_based_wa_conversion_ratio,
        report.full_ratchet_conversion_price,
        report.full_ratchet_conversion_ratio,
        report.unprotected_convertible_value,
        report.broad_based_wa_convertible_value,
        report.narrow_based_wa_convertible_value,
        report.full_ratchet_convertible_value,
        report.full_ratchet_protection_uplift,
        report.broad_based_wa_protection_uplift,
        report.founder_extra_dilution_from_full_ratchet,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || initial_conversion_ratio < f64::MIN_POSITIVE
        || down_round_new_shares_issued < f64::MIN_POSITIVE
        || report.unprotected_convertible_value < f64::MIN_POSITIVE
        || report.broad_based_wa_convertible_value < f64::MIN_POSITIVE
        || report.narrow_based_wa_convertible_value < f64::MIN_POSITIVE
        || report.full_ratchet_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Debt-overhang and tax-shield scenario inspired by Myers, Korkeamaki--Moore,
/// Mayers and De Spiegeleer--Schoutens. A terminal aggregate coupon claim and
/// induced-conversion transfer cap are modeling assumptions, not a full
/// callable-bond valuation or a determination of tax deductibility.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MyersKorkeamakiConvertibleOverhangTaxSpec {
    pub firm_asset_value: f64,
    pub debt_face_value: f64,
    pub conversion_ownership_fraction: f64,
    pub growth_option_investment_cost: f64,
    pub growth_option_asset_value_add: f64,
    pub annual_coupon_rate: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub comparable_credit_spread: f64,
    pub asset_volatility: f64,
    pub corporate_tax_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MyersKorkeamakiConvertibleOverhangTaxReport {
    pub first_best_growth_option_npv: f64,
    pub baseline_straight_debt_value: f64,
    pub post_investment_straight_debt_value: f64,
    pub straight_debt_overhang_wealth_transfer: f64,
    pub shareholder_net_npv_under_straight_debt: f64,
    pub baseline_convertible_value: f64,
    pub shareholder_net_npv_under_convertible: f64,
    pub convertible_overhang_mitigation_gain: f64,
    pub ifrs_bifurcated_tax_shield_pv: f64,
    pub cpdi_comparable_yield_tax_shield_pv: f64,
    pub cpdi_over_ifrs_tax_shield_uplift: f64,
}

/// Compare Merton debt transfers with the capped conversion transfer and the
/// supplied host-debt/full-issue tax-shield proxies at a common comparable yield.
pub fn evaluate_convertible_debt_overhang_and_contingent_interest_tax_shield(
    spec: &MyersKorkeamakiConvertibleOverhangTaxSpec,
) -> Result<MyersKorkeamakiConvertibleOverhangTaxReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidParameter(
            "invalid Myers-Korkeamaki convertible overhang and tax specification".into(),
        )
    };
    let valid = [
        spec.firm_asset_value,
        spec.debt_face_value,
        spec.conversion_ownership_fraction,
        spec.growth_option_investment_cost,
        spec.growth_option_asset_value_add,
        spec.annual_coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.comparable_credit_spread,
        spec.asset_volatility,
        spec.corporate_tax_rate,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.firm_asset_value > 0.0
        && spec.debt_face_value > 0.0
        && spec.conversion_ownership_fraction > 0.0
        && spec.conversion_ownership_fraction < 0.95
        && spec.growth_option_investment_cost > 0.0
        && spec.growth_option_asset_value_add > spec.growth_option_investment_cost
        && (0.0..=0.30).contains(&spec.annual_coupon_rate)
        && (0.25..=30.0).contains(&spec.maturity_years)
        && (-0.05..=0.25).contains(&spec.risk_free_rate)
        && (0.0005..=0.35).contains(&spec.comparable_credit_spread)
        && (0.05..=1.50).contains(&spec.asset_volatility)
        && (0.0..=0.60).contains(&spec.corporate_tax_rate)
        && spec.risk_free_rate + spec.comparable_credit_spread > 0.0;
    if !valid {
        return Err(invalid());
    }
    let first_best_growth_option_npv =
        spec.growth_option_asset_value_add - spec.growth_option_investment_cost;
    let f_tot = spec.debt_face_value * (1.0 + spec.annual_coupon_rate * spec.maturity_years);
    let k_conv = f_tot / spec.conversion_ownership_fraction;
    let v = spec.asset_volatility * spec.maturity_years.sqrt();
    let df_r = (-spec.risk_free_rate * spec.maturity_years).exp();
    let merton_call = |asset_v: f64, strike_k: f64| -> Option<f64> {
        if !(asset_v >= f64::MIN_POSITIVE
            && asset_v.is_finite()
            && strike_k >= f64::MIN_POSITIVE
            && strike_k.is_finite()
            && (strike_k * df_r) >= f64::MIN_POSITIVE)
        {
            return None;
        }
        let ratio = asset_v / strike_k;
        let log_vk = if ratio.is_finite() && ratio > 0.0 {
            ratio.ln()
        } else {
            asset_v.ln() - strike_k.ln()
        };
        let d1 = (log_vk
            + (spec.risk_free_rate + 0.5 * spec.asset_volatility * spec.asset_volatility)
                * spec.maturity_years)
            / v;
        let d2 = d1 - v;
        Some((asset_v * norm_cdf(d1) - strike_k * df_r * norm_cdf(d2)).clamp(0.0, asset_v))
    };
    let v0 = spec.firm_asset_value;
    let v1 = v0 + spec.growth_option_asset_value_add;
    if !v1.is_finite() || v1 <= v0 {
        return Err(invalid());
    }
    let e0 = merton_call(v0, f_tot).ok_or_else(invalid)?;
    let baseline_straight_debt_value = (v0 - e0).max(0.0);
    let e1 = merton_call(v1, f_tot).ok_or_else(invalid)?;
    let post_investment_straight_debt_value = (v1 - e1).max(baseline_straight_debt_value);
    let straight_debt_overhang_wealth_transfer =
        (post_investment_straight_debt_value - baseline_straight_debt_value).max(0.0);
    let shareholder_net_npv_under_straight_debt =
        first_best_growth_option_npv - straight_debt_overhang_wealth_transfer;
    let conv_opt_0 =
        spec.conversion_ownership_fraction * merton_call(v0, k_conv).ok_or_else(invalid)?;
    let conv_opt_1 =
        spec.conversion_ownership_fraction * merton_call(v1, k_conv).ok_or_else(invalid)?;
    let baseline_convertible_value = baseline_straight_debt_value + conv_opt_0;
    let post_investment_convertible_value =
        (post_investment_straight_debt_value + conv_opt_1).max(baseline_convertible_value);
    let raw_cb_gain = (post_investment_convertible_value - baseline_convertible_value)
        .min(spec.conversion_ownership_fraction * spec.growth_option_asset_value_add);
    let effective_cb_transfer = straight_debt_overhang_wealth_transfer.min(raw_cb_gain);
    let shareholder_net_npv_under_convertible =
        first_best_growth_option_npv - effective_cb_transfer;
    let convertible_overhang_mitigation_gain = (shareholder_net_npv_under_convertible.max(0.0)
        - shareholder_net_npv_under_straight_debt.max(0.0))
    .max(0.0);
    let y_comp = spec.risk_free_rate + spec.comparable_credit_spread;
    let disc_factor_shield = -(-y_comp * spec.maturity_years).exp_m1();
    let ifrs_bifurcated_tax_shield_pv =
        spec.corporate_tax_rate * baseline_straight_debt_value * disc_factor_shield;
    let cpdi_comparable_yield_tax_shield_pv =
        spec.corporate_tax_rate * baseline_convertible_value * disc_factor_shield;
    let cpdi_over_ifrs_tax_shield_uplift =
        (cpdi_comparable_yield_tax_shield_pv - ifrs_bifurcated_tax_shield_pv).max(0.0);
    let report = MyersKorkeamakiConvertibleOverhangTaxReport {
        first_best_growth_option_npv,
        baseline_straight_debt_value,
        post_investment_straight_debt_value,
        straight_debt_overhang_wealth_transfer,
        shareholder_net_npv_under_straight_debt,
        baseline_convertible_value,
        shareholder_net_npv_under_convertible,
        convertible_overhang_mitigation_gain,
        ifrs_bifurcated_tax_shield_pv,
        cpdi_comparable_yield_tax_shield_pv,
        cpdi_over_ifrs_tax_shield_uplift,
    };
    if [
        report.first_best_growth_option_npv,
        report.baseline_straight_debt_value,
        report.post_investment_straight_debt_value,
        report.straight_debt_overhang_wealth_transfer,
        report.shareholder_net_npv_under_straight_debt,
        report.baseline_convertible_value,
        report.shareholder_net_npv_under_convertible,
        report.convertible_overhang_mitigation_gain,
        report.ifrs_bifurcated_tax_shield_pv,
        report.cpdi_comparable_yield_tax_shield_pv,
        report.cpdi_over_ifrs_tax_shield_uplift,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || baseline_straight_debt_value < f64::MIN_POSITIVE
        || baseline_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Floating-price conversion with a cap, a benchmark protective floor and
/// existing shares allocated per bond. This is a stipulated analytic proxy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HillionVermaelenDeathSpiralConvertibleSpec {
    pub par_value: f64,
    pub cap_conversion_price: f64,
    pub floating_conversion_discount: f64,
    pub benchmark_conversion_floor_price: f64,
    pub spot_price: f64,
    pub existing_shares_per_bond: f64,
    pub maturity_years: f64,
    pub coupon_rate: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub stress_spot_price: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HillionVermaelenDeathSpiralConvertibleReport {
    pub risky_straight_bond_floor: f64,
    pub min_conversion_ratio_at_cap: f64,
    pub floating_reset_trigger_spot: f64,
    pub floating_zone_guaranteed_stock_value: f64,
    pub floating_zone_discount_gain: f64,
    pub standard_fixed_convertible_value: f64,
    pub floored_reset_convertible_value: f64,
    pub floorless_death_spiral_uncapped_value: f64,
    pub critical_dilution_exhaustion_spot: f64,
    pub dilution_adjusted_death_spiral_value: f64,
    pub protective_floor_shareholder_savings: f64,
    pub stress_conversion_shares_issued: f64,
    pub stress_existing_shareholder_ownership_fraction: f64,
    pub stress_endogenous_dilution_price_drop: f64,
}

/// Compare fixed, floored and floorless reset values and a one-step dilution
/// stress. The option adjustment is not a dynamic financing/price-impact model.
pub fn evaluate_hillion_vermaelen_death_spiral_convertible(
    spec: &HillionVermaelenDeathSpiralConvertibleSpec,
) -> Result<HillionVermaelenDeathSpiralConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidParameter(
            "invalid Hillion-Vermaelen death-spiral convertible specification".into(),
        )
    };
    let valid = [
        spec.par_value,
        spec.cap_conversion_price,
        spec.floating_conversion_discount,
        spec.benchmark_conversion_floor_price,
        spec.spot_price,
        spec.existing_shares_per_bond,
        spec.maturity_years,
        spec.coupon_rate,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.stress_spot_price,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.par_value > 0.0
        && spec.cap_conversion_price > 0.0
        && spec.floating_conversion_discount > 0.0
        && spec.floating_conversion_discount <= 0.50
        && spec.benchmark_conversion_floor_price > 0.0
        && spec.benchmark_conversion_floor_price <= spec.cap_conversion_price
        && spec.spot_price > 0.0
        && spec.existing_shares_per_bond > 0.0
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 30.0
        && (0.0..=0.50).contains(&spec.coupon_rate)
        && spec.risk_free_rate > -0.10
        && spec.risk_free_rate <= 0.50
        && (0.0..=1.0).contains(&spec.credit_spread)
        && spec.risk_free_rate + spec.credit_spread > -0.05
        && (0.0..=0.50).contains(&spec.dividend_yield)
        && spec.equity_volatility > 0.0
        && spec.equity_volatility <= 5.0
        && spec.stress_spot_price > 0.0
        && spec.stress_spot_price <= spec.cap_conversion_price;
    if !valid {
        return Err(invalid());
    }
    let t = spec.maturity_years;
    let y = spec.risk_free_rate + spec.credit_spread;
    let x = y * t;
    let annuity = if x.abs() < 1e-3 {
        t * (1.0 - 0.5 * x + x * x / 6.0 - x.powi(3) / 24.0 + x.powi(4) / 120.0)
    } else {
        -(-x).exp_m1() / y
    };
    let df_risky = (-x).exp();
    let risky_straight_bond_floor =
        spec.coupon_rate * spec.par_value * annuity + spec.par_value * df_risky;
    let min_conversion_ratio_at_cap = spec.par_value / spec.cap_conversion_price;
    let max_conversion_ratio_at_floor = spec.par_value / spec.benchmark_conversion_floor_price;
    let one_minus_disc = 1.0 - spec.floating_conversion_discount;
    let floating_reset_trigger_spot = spec.cap_conversion_price / one_minus_disc;
    let floored_reset_stop_spot = spec.benchmark_conversion_floor_price / one_minus_disc;
    let floating_zone_guaranteed_stock_value = spec.par_value / one_minus_disc;
    let floating_zone_discount_gain = floating_zone_guaranteed_stock_value - spec.par_value;
    let critical_dilution_exhaustion_spot =
        floating_zone_discount_gain / spec.existing_shares_per_bond;
    if ![
        risky_straight_bond_floor,
        min_conversion_ratio_at_cap,
        max_conversion_ratio_at_floor,
        floating_reset_trigger_spot,
        floored_reset_stop_spot,
        critical_dilution_exhaustion_spot,
    ]
    .iter()
    .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
    {
        return Err(invalid());
    }
    let v = spec.equity_volatility * t.sqrt();
    let df_r = (-spec.risk_free_rate * t).exp();
    let df_q = (-spec.dividend_yield * t).exp();
    let bsm_call_and_put = |strike: f64| -> (f64, f64) {
        let d1 = (brc_log_price_ratio(spec.spot_price, strike)
            + (spec.risk_free_rate - spec.dividend_yield
                + 0.5 * spec.equity_volatility * spec.equity_volatility)
                * t)
            / v;
        let d2 = d1 - v;
        let call = (spec.spot_price * df_q * norm_cdf(d1) - strike * df_r * norm_cdf(d2)).max(0.0);
        let put = (strike * df_r * norm_cdf(-d2) - spec.spot_price * df_q * norm_cdf(-d1)).max(0.0);
        (call, put)
    };
    let (call_k_cap, _) = bsm_call_and_put(spec.cap_conversion_price);
    let (call_s_cap, _) = bsm_call_and_put(floating_reset_trigger_spot);
    let (call_k_floor, _) = bsm_call_and_put(spec.benchmark_conversion_floor_price);
    let (call_s_floor, _) = bsm_call_and_put(floored_reset_stop_spot);
    let (_, put_s_exhaust) = bsm_call_and_put(critical_dilution_exhaustion_spot);
    let standard_fixed_convertible_value =
        risky_straight_bond_floor + min_conversion_ratio_at_cap * call_k_cap;
    let bull_spread_floor = (call_k_floor - call_s_floor).max(0.0);
    let raw_floored = risky_straight_bond_floor
        + max_conversion_ratio_at_floor * bull_spread_floor
        + min_conversion_ratio_at_cap * call_s_cap;
    let floorless_death_spiral_uncapped_value = (risky_straight_bond_floor
        + floating_zone_discount_gain * df_risky
        + min_conversion_ratio_at_cap * call_s_cap)
        .max(standard_fixed_convertible_value);
    let floored_reset_convertible_value = raw_floored.clamp(
        standard_fixed_convertible_value,
        floorless_death_spiral_uncapped_value,
    );
    let dilution_adjusted_death_spiral_value = (floorless_death_spiral_uncapped_value
        - spec.existing_shares_per_bond * put_s_exhaust)
        .max(risky_straight_bond_floor);
    let protective_floor_shareholder_savings =
        (floorless_death_spiral_uncapped_value - floored_reset_convertible_value).max(0.0);
    let stress_conv_price = spec
        .cap_conversion_price
        .min(one_minus_disc * spec.stress_spot_price);
    let stress_conversion_shares_issued = spec.par_value / stress_conv_price;
    let total_post_shares = spec.existing_shares_per_bond + stress_conversion_shares_issued;
    let stress_existing_shareholder_ownership_fraction =
        spec.existing_shares_per_bond / total_post_shares;
    let post_diluted_spot = (spec.existing_shares_per_bond * spec.stress_spot_price
        + spec.par_value)
        / total_post_shares;
    let stress_endogenous_dilution_price_drop =
        (spec.stress_spot_price - post_diluted_spot).max(0.0);
    let report = HillionVermaelenDeathSpiralConvertibleReport {
        risky_straight_bond_floor,
        min_conversion_ratio_at_cap,
        floating_reset_trigger_spot,
        floating_zone_guaranteed_stock_value,
        floating_zone_discount_gain,
        standard_fixed_convertible_value,
        floored_reset_convertible_value,
        floorless_death_spiral_uncapped_value,
        critical_dilution_exhaustion_spot,
        dilution_adjusted_death_spiral_value,
        protective_floor_shareholder_savings,
        stress_conversion_shares_issued,
        stress_existing_shareholder_ownership_fraction,
        stress_endogenous_dilution_price_drop,
    };
    if ![
        report.risky_straight_bond_floor,
        report.min_conversion_ratio_at_cap,
        report.floating_reset_trigger_spot,
        report.floating_zone_guaranteed_stock_value,
        report.floating_zone_discount_gain,
        report.standard_fixed_convertible_value,
        report.floored_reset_convertible_value,
        report.floorless_death_spiral_uncapped_value,
        report.critical_dilution_exhaustion_spot,
        report.dilution_adjusted_death_spiral_value,
        report.protective_floor_shareholder_savings,
        report.stress_conversion_shares_issued,
        report.stress_existing_shareholder_ownership_fraction,
        report.stress_endogenous_dilution_price_drop,
    ]
    .iter()
    .all(|value| value.is_finite())
        || report.standard_fixed_convertible_value < f64::MIN_POSITIVE
        || report.floored_reset_convertible_value < f64::MIN_POSITIVE
        || report.floorless_death_spiral_uncapped_value < f64::MIN_POSITIVE
        || report.dilution_adjusted_death_spiral_value < f64::MIN_POSITIVE
        || report.stress_conversion_shares_issued < f64::MIN_POSITIVE
        || report.stress_existing_shareholder_ownership_fraction < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied distressed-exchange terms for a Merton asset-call decomposition.
/// Holdout values are alternative creditor scenarios, not additional claims
/// in the pre- or post-exchange capital-structure conservation identities.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GertnerScharfsteinDistressedConvertibleExchangeSpec {
    pub firm_asset_value: f64,
    pub senior_secured_debt_face: f64,
    pub convertible_debt_face: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub asset_volatility: f64,
    pub asset_payout_yield: f64,
    pub initial_conversion_ownership_share: f64,
    pub exchange_principal_haircut_fraction: f64,
    pub repriced_conversion_ownership_share: f64,
    pub holdout_covenant_strip_recovery_penalty: f64,
    pub bankruptcy_deadweight_cost_fraction: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GertnerScharfsteinDistressedConvertibleExchangeReport {
    pub pre_exchange_senior_debt_value: f64,
    pub pre_exchange_convertible_straight_floor: f64,
    pub pre_exchange_convertible_warrant_value: f64,
    pub pre_exchange_convertible_total_value: f64,
    pub pre_exchange_equity_value: f64,
    pub exchanged_new_senior_face: f64,
    pub tendering_uptiered_debt_floor: f64,
    pub tendering_repriced_warrant_value: f64,
    pub tendering_creditor_total_value: f64,
    pub holdout_subordinated_value_with_exit_consent: f64,
    pub holdout_free_rider_value_without_strip: f64,
    pub coercive_tender_inducement_wedge: f64,
    pub unstripped_free_rider_holdout_gain: f64,
    pub post_exchange_equity_value: f64,
    pub shareholder_debt_overhang_relief_gain: f64,
    pub bankruptcy_avoidance_social_surplus: f64,
}

/// Compare tender, subordinated exit-consent and unstripped free-rider values.
/// This is the prescribed scenario model, not an endogenous tender equilibrium.
pub fn evaluate_distressed_convertible_exchange_and_uptiering(
    spec: &GertnerScharfsteinDistressedConvertibleExchangeSpec,
) -> Result<GertnerScharfsteinDistressedConvertibleExchangeReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidParameter(
            "invalid Gertner-Scharfstein distressed convertible exchange specification".into(),
        )
    };
    let valid = [
        spec.firm_asset_value,
        spec.senior_secured_debt_face,
        spec.convertible_debt_face,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.asset_volatility,
        spec.asset_payout_yield,
        spec.initial_conversion_ownership_share,
        spec.exchange_principal_haircut_fraction,
        spec.repriced_conversion_ownership_share,
        spec.holdout_covenant_strip_recovery_penalty,
        spec.bankruptcy_deadweight_cost_fraction,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.firm_asset_value > 0.0
        && spec.senior_secured_debt_face >= 0.0
        && spec.convertible_debt_face > 0.0
        && spec.maturity_years > 0.0
        && spec.maturity_years <= 50.0
        && spec.risk_free_rate > -0.10
        && spec.risk_free_rate <= 0.50
        && spec.asset_volatility > 0.0
        && spec.asset_volatility <= 5.0
        && (0.0..=0.50).contains(&spec.asset_payout_yield)
        && spec.initial_conversion_ownership_share > 0.0
        && spec.initial_conversion_ownership_share < 1.0
        && spec.exchange_principal_haircut_fraction > 0.0
        && spec.exchange_principal_haircut_fraction < 1.0
        && spec.repriced_conversion_ownership_share >= spec.initial_conversion_ownership_share
        && spec.repriced_conversion_ownership_share < 1.0
        && spec.holdout_covenant_strip_recovery_penalty >= 0.0
        && spec.holdout_covenant_strip_recovery_penalty < 1.0
        && spec.bankruptcy_deadweight_cost_fraction >= 0.0
        && spec.bankruptcy_deadweight_cost_fraction < 1.0;
    if !valid {
        return Err(invalid());
    }
    let v = spec.asset_volatility * spec.maturity_years.sqrt();
    let df_r = (-spec.risk_free_rate * spec.maturity_years).exp();
    let df_q = (-spec.asset_payout_yield * spec.maturity_years).exp();
    let v_pv = spec.firm_asset_value * df_q;
    let asset_call_and_d1 = |strike: f64| -> (f64, f64) {
        if strike <= 0.0 {
            return (v_pv, f64::INFINITY);
        }
        let d1 = (brc_log_price_ratio(spec.firm_asset_value, strike)
            + (spec.risk_free_rate - spec.asset_payout_yield
                + 0.5 * spec.asset_volatility * spec.asset_volatility)
                * spec.maturity_years)
            / v;
        let d2 = d1 - v;
        let call = (v_pv * norm_cdf(d1) - strike * df_r * norm_cdf(d2)).max(0.0);
        (call, d1)
    };
    let (c_ds, _) = asset_call_and_d1(spec.senior_secured_debt_face);
    let pre_exchange_senior_debt_value = (v_pv - c_ds).max(0.0);
    let d_tot_old = spec.senior_secured_debt_face + spec.convertible_debt_face;
    let (c_dtot_old, d1_old) = asset_call_and_d1(d_tot_old);
    let pre_exchange_convertible_straight_floor = (c_ds - c_dtot_old).max(0.0);
    let k_conv_old = spec.senior_secured_debt_face
        + spec.convertible_debt_face / spec.initial_conversion_ownership_share;
    let (c_kconv_old, _) = asset_call_and_d1(k_conv_old);
    let pre_exchange_convertible_warrant_value =
        spec.initial_conversion_ownership_share * c_kconv_old;
    let pre_exchange_convertible_total_value =
        pre_exchange_convertible_straight_floor + pre_exchange_convertible_warrant_value;
    let pre_exchange_equity_value = (c_dtot_old - pre_exchange_convertible_warrant_value).max(0.0);
    let exchanged_new_senior_face =
        (1.0 - spec.exchange_principal_haircut_fraction) * spec.convertible_debt_face;
    let d_tot_new = spec.senior_secured_debt_face + exchanged_new_senior_face;
    let (c_dtot_new, d1_new) = asset_call_and_d1(d_tot_new);
    let tendering_uptiered_debt_floor = (c_ds - c_dtot_new).max(0.0);
    let k_conv_new = spec.senior_secured_debt_face
        + exchanged_new_senior_face / spec.repriced_conversion_ownership_share;
    let (c_kconv_new, _) = asset_call_and_d1(k_conv_new);
    let tendering_repriced_warrant_value = spec.repriced_conversion_ownership_share * c_kconv_new;
    let tendering_creditor_total_value =
        tendering_uptiered_debt_floor + tendering_repriced_warrant_value;
    let (c_sub_end, _) = asset_call_and_d1(d_tot_new + spec.convertible_debt_face);
    let (c_sub_conv, _) = asset_call_and_d1(
        d_tot_new + spec.convertible_debt_face / spec.initial_conversion_ownership_share,
    );
    let holdout_subordinated_value_with_exit_consent = (1.0
        - spec.holdout_covenant_strip_recovery_penalty)
        * ((c_dtot_new - c_sub_end).max(0.0)
            + spec.initial_conversion_ownership_share * c_sub_conv);
    let (c_free_conv, _) = asset_call_and_d1(
        spec.senior_secured_debt_face
            + exchanged_new_senior_face / spec.initial_conversion_ownership_share,
    );
    let holdout_free_rider_value_without_strip = tendering_uptiered_debt_floor
        / (1.0 - spec.exchange_principal_haircut_fraction)
        + spec.initial_conversion_ownership_share * c_free_conv;
    let coercive_tender_inducement_wedge =
        tendering_creditor_total_value - holdout_subordinated_value_with_exit_consent;
    let unstripped_free_rider_holdout_gain =
        holdout_free_rider_value_without_strip - pre_exchange_convertible_total_value;
    let post_exchange_equity_value = (c_dtot_new - tendering_repriced_warrant_value).max(0.0);
    let shareholder_debt_overhang_relief_gain =
        post_exchange_equity_value - pre_exchange_equity_value;
    let bankruptcy_avoidance_social_surplus = spec.bankruptcy_deadweight_cost_fraction
        * v_pv
        * (norm_cdf(-d1_old) - norm_cdf(-d1_new)).max(0.0);
    let report = GertnerScharfsteinDistressedConvertibleExchangeReport {
        pre_exchange_senior_debt_value,
        pre_exchange_convertible_straight_floor,
        pre_exchange_convertible_warrant_value,
        pre_exchange_convertible_total_value,
        pre_exchange_equity_value,
        exchanged_new_senior_face,
        tendering_uptiered_debt_floor,
        tendering_repriced_warrant_value,
        tendering_creditor_total_value,
        holdout_subordinated_value_with_exit_consent,
        holdout_free_rider_value_without_strip,
        coercive_tender_inducement_wedge,
        unstripped_free_rider_holdout_gain,
        post_exchange_equity_value,
        shareholder_debt_overhang_relief_gain,
        bankruptcy_avoidance_social_surplus,
    };
    if ![
        v_pv,
        pre_exchange_convertible_total_value,
        exchanged_new_senior_face,
        tendering_creditor_total_value,
    ]
    .iter()
    .all(|value| value.is_finite() && *value >= f64::MIN_POSITIVE)
        || ![
            report.pre_exchange_senior_debt_value,
            report.pre_exchange_convertible_straight_floor,
            report.pre_exchange_convertible_warrant_value,
            report.pre_exchange_convertible_total_value,
            report.pre_exchange_equity_value,
            report.exchanged_new_senior_face,
            report.tendering_uptiered_debt_floor,
            report.tendering_repriced_warrant_value,
            report.tendering_creditor_total_value,
            report.holdout_subordinated_value_with_exit_consent,
            report.holdout_free_rider_value_without_strip,
            report.coercive_tender_inducement_wedge,
            report.unstripped_free_rider_holdout_gain,
            report.post_exchange_equity_value,
            report.shareholder_debt_overhang_relief_gain,
            report.bankruptcy_avoidance_social_surplus,
        ]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Forced-conversion notice risk and underwriting fees per called bond.
/// Par is a validated denomination; the prescribed fees use call redemption cash.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NyborgCallForcingUnderwritingConvertibleSpec {
    pub spot_price: f64,
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub call_redemption_price: f64,
    pub call_notice_period_days: usize,
    pub trading_days_per_year: usize,
    pub standby_fixed_commitment_fee_rate: f64,
    pub standby_takeup_variable_fee_rate: f64,
    pub financial_distress_cash_outflow_cost_rate: f64,
    pub target_max_failed_call_prob: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NyborgCallForcingUnderwritingConvertibleReport {
    pub current_conversion_parity: f64,
    pub effective_call_conversion_strike_spot: f64,
    pub call_notice_period_years: f64,
    pub notice_period_failed_conversion_probability: f64,
    pub notice_period_protective_put_value: f64,
    pub unhedged_expected_distress_cash_redemption_cost: f64,
    pub standby_fixed_commitment_fee_cash: f64,
    pub standby_expected_variable_takeup_fee_cash: f64,
    pub total_underwriting_standby_cost: f64,
    pub net_underwriting_vs_unhedged_call_saving: f64,
    pub optimal_ununderwritten_call_trigger_parity: f64,
    pub optimal_ununderwritten_call_premium_pct: f64,
    pub is_standby_underwriting_economically_optimal: bool,
}

/// Compare standby fees with risk-neutral expected distress cash costs.
/// The put is reported separately, not added to either cost. The trigger solves
/// a terminal notice-period probability constraint, not an optimal-stopping game.
pub fn evaluate_convertible_call_forcing_underwriting_standby(
    spec: &NyborgCallForcingUnderwritingConvertibleSpec,
) -> Result<NyborgCallForcingUnderwritingConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid call-forcing underwriting standby specification or result".into(),
        )
    };
    let valid = [
        spec.spot_price,
        spec.par_value,
        spec.conversion_ratio,
        spec.call_redemption_price,
        spec.standby_fixed_commitment_fee_rate,
        spec.standby_takeup_variable_fee_rate,
        spec.financial_distress_cash_outflow_cost_rate,
        spec.target_max_failed_call_prob,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.equity_volatility,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.spot_price > 0.0
        && spec.par_value > 0.0
        && spec.conversion_ratio > 0.0
        && spec.call_redemption_price > 0.0
        && spec.call_notice_period_days >= 1
        && spec.trading_days_per_year >= 1
        && spec.call_notice_period_days <= spec.trading_days_per_year
        && (0.0..=0.25).contains(&spec.standby_fixed_commitment_fee_rate)
        && (0.0..=0.50).contains(&spec.standby_takeup_variable_fee_rate)
        && (0.0..=2.0).contains(&spec.financial_distress_cash_outflow_cost_rate)
        && spec.target_max_failed_call_prob > 0.0
        && spec.target_max_failed_call_prob < 0.50
        && spec.risk_free_rate.abs() <= 0.50
        && (0.0..=0.50).contains(&spec.dividend_yield)
        && spec.equity_volatility > 0.0
        && spec.equity_volatility <= 5.0
        && spec.conversion_ratio * spec.spot_price > spec.call_redemption_price;
    if !valid {
        return Err(invalid());
    }

    let current_conversion_parity = spec.conversion_ratio * spec.spot_price;
    let effective_call_conversion_strike_spot = spec.call_redemption_price / spec.conversion_ratio;
    let call_notice_period_years =
        spec.call_notice_period_days as f64 / spec.trading_days_per_year as f64;
    let sigma_tau = spec.equity_volatility * call_notice_period_years.sqrt();
    if !current_conversion_parity.is_finite()
        || !effective_call_conversion_strike_spot.is_finite()
        || effective_call_conversion_strike_spot < f64::MIN_POSITIVE
        || sigma_tau <= 0.0
    {
        return Err(invalid());
    }
    let d1 = (brc_log_price_ratio(spec.spot_price, effective_call_conversion_strike_spot)
        + (spec.risk_free_rate - spec.dividend_yield
            + 0.5 * spec.equity_volatility * spec.equity_volatility)
            * call_notice_period_years)
        / sigma_tau;
    let d2 = d1 - sigma_tau;
    let notice_period_failed_conversion_probability = norm_cdf(-d2).clamp(0.0, 1.0);
    let df_r = (-spec.risk_free_rate * call_notice_period_years).exp();
    let df_q = (-spec.dividend_yield * call_notice_period_years).exp();
    let protective_put = spec.conversion_ratio
        * (effective_call_conversion_strike_spot * df_r * norm_cdf(-d2)
            - spec.spot_price * df_q * norm_cdf(-d1));
    // Do not let a nonnegative clamp mask a nonrepresentable option leg.
    if d1.is_nan() || !protective_put.is_finite() {
        return Err(invalid());
    }
    let notice_period_protective_put_value = protective_put.max(0.0);
    let unhedged_expected_distress_cash_redemption_cost =
        notice_period_failed_conversion_probability
            * spec.financial_distress_cash_outflow_cost_rate
            * spec.call_redemption_price
            * df_r;
    let standby_fixed_commitment_fee_cash =
        spec.standby_fixed_commitment_fee_rate * spec.call_redemption_price;
    let standby_expected_variable_takeup_fee_cash = notice_period_failed_conversion_probability
        * spec.standby_takeup_variable_fee_rate
        * spec.call_redemption_price
        * df_r;
    let total_underwriting_standby_cost =
        standby_fixed_commitment_fee_cash + standby_expected_variable_takeup_fee_cash;
    let net_underwriting_vs_unhedged_call_saving =
        unhedged_expected_distress_cash_redemption_cost - total_underwriting_standby_cost;
    let is_standby_underwriting_economically_optimal =
        net_underwriting_vs_unhedged_call_saving > 0.0;
    let target_cdf = 1.0 - spec.target_max_failed_call_prob;
    if target_cdf <= 0.0 || target_cdf >= 1.0 {
        return Err(invalid());
    }
    let z_target = ql_math::inv_norm_cdf(target_cdf);
    let mu = spec.risk_free_rate
        - spec.dividend_yield
        - 0.5 * spec.equity_volatility * spec.equity_volatility;
    let optimal_ununderwritten_call_trigger_parity =
        spec.call_redemption_price * (-mu * call_notice_period_years + sigma_tau * z_target).exp();
    let optimal_ununderwritten_call_premium_pct = (optimal_ununderwritten_call_trigger_parity
        - spec.call_redemption_price)
        / spec.call_redemption_price;
    let report = NyborgCallForcingUnderwritingConvertibleReport {
        current_conversion_parity,
        effective_call_conversion_strike_spot,
        call_notice_period_years,
        notice_period_failed_conversion_probability,
        notice_period_protective_put_value,
        unhedged_expected_distress_cash_redemption_cost,
        standby_fixed_commitment_fee_cash,
        standby_expected_variable_takeup_fee_cash,
        total_underwriting_standby_cost,
        net_underwriting_vs_unhedged_call_saving,
        optimal_ununderwritten_call_trigger_parity,
        optimal_ununderwritten_call_premium_pct,
        is_standby_underwriting_economically_optimal,
    };
    if [
        report.current_conversion_parity,
        report.effective_call_conversion_strike_spot,
        report.call_notice_period_years,
        report.notice_period_failed_conversion_probability,
        report.notice_period_protective_put_value,
        report.unhedged_expected_distress_cash_redemption_cost,
        report.standby_fixed_commitment_fee_cash,
        report.standby_expected_variable_takeup_fee_cash,
        report.total_underwriting_standby_cost,
        report.net_underwriting_vs_unhedged_call_saving,
        report.optimal_ununderwritten_call_trigger_parity,
        report.optimal_ununderwritten_call_premium_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || current_conversion_parity < f64::MIN_POSITIVE
        || effective_call_conversion_strike_spot < f64::MIN_POSITIVE
        || call_notice_period_years < f64::MIN_POSITIVE
        || optimal_ununderwritten_call_trigger_parity < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Milestone growth-option and financing assumptions for a sequential convertible.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MayersSequentialFinancingConvertibleSpec {
    pub initial_assets_in_place_value: f64,
    pub initial_debt_par_value: f64,
    pub conversion_dilution_fraction_alpha: f64,
    pub growth_option_capex_outlay_i: f64,
    pub growth_option_milestone_years_t1: f64,
    pub final_maturity_years_t2: f64,
    pub growth_project_value_multiplier_m: f64,
    pub overinvestment_private_benefit_fraction: f64,
    pub issue_flotation_cost_rate: f64,
    pub cash_redemption_distress_cost_rate: f64,
    pub risk_free_rate: f64,
    pub asset_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MayersSequentialFinancingConvertibleReport {
    pub first_best_growth_exercise_threshold_v1_star: f64,
    pub conversion_threshold_at_milestone_v1_conv: f64,
    pub first_best_growth_exercise_probability: f64,
    pub milestone_voluntary_conversion_probability: f64,
    pub first_best_growth_option_npv: f64,
    pub short_term_rollover_expected_flotation_cost_pv: f64,
    pub long_term_straight_debt_overinvestment_agency_loss_pv: f64,
    pub convertible_residual_issuance_and_distress_cost_pv: f64,
    pub convertible_net_financing_advantage_over_rollover: f64,
    pub convertible_net_financing_advantage_over_long_debt: f64,
    pub sequential_convertible_bond_fair_value: f64,
    pub total_firm_value_under_convertible_financing: f64,
}

/// Mayers-style sequential-financing proxy with risk-neutral milestone exercise.
/// All cash flows are valued at T1; T2 validates the terminal horizon only.
/// The long-debt loss includes flotation cost as well as overinvestment loss.
pub fn evaluate_mayers_sequential_financing_convertible_option(
    spec: &MayersSequentialFinancingConvertibleSpec,
) -> Result<MayersSequentialFinancingConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "sequential financing convertible inputs or outputs are outside the finite domain"
                .into(),
        )
    };
    let finite_fields = [
        spec.initial_assets_in_place_value,
        spec.initial_debt_par_value,
        spec.conversion_dilution_fraction_alpha,
        spec.growth_option_capex_outlay_i,
        spec.growth_option_milestone_years_t1,
        spec.final_maturity_years_t2,
        spec.growth_project_value_multiplier_m,
        spec.overinvestment_private_benefit_fraction,
        spec.issue_flotation_cost_rate,
        spec.cash_redemption_distress_cost_rate,
        spec.risk_free_rate,
        spec.asset_volatility,
    ];
    if finite_fields.iter().any(|v| !v.is_finite())
        || spec.initial_assets_in_place_value <= 0.0
        || spec.initial_debt_par_value <= 0.0
        || spec.conversion_dilution_fraction_alpha <= 0.0
        || spec.conversion_dilution_fraction_alpha >= 1.0
        || spec.growth_option_capex_outlay_i <= 0.0
        || spec.growth_option_milestone_years_t1 <= 0.0
        || spec.final_maturity_years_t2 <= spec.growth_option_milestone_years_t1
        || spec.final_maturity_years_t2 > 30.0
        || spec.growth_project_value_multiplier_m <= 0.0
        || spec.growth_project_value_multiplier_m > 5.0
        || !(0.0..=0.50).contains(&spec.overinvestment_private_benefit_fraction)
        || !(0.0..=0.25).contains(&spec.issue_flotation_cost_rate)
        || !(0.0..=0.50).contains(&spec.cash_redemption_distress_cost_rate)
        || !(-0.05..=0.25).contains(&spec.risk_free_rate)
        || !(0.05..=1.50).contains(&spec.asset_volatility)
    {
        return Err(invalid());
    }

    let first_best_growth_exercise_threshold_v1_star =
        spec.growth_option_capex_outlay_i / spec.growth_project_value_multiplier_m;
    let conversion_threshold_at_milestone_v1_conv = ((spec.initial_debt_par_value
        / spec.conversion_dilution_fraction_alpha
        + spec.growth_option_capex_outlay_i)
        / (1.0 + spec.growth_project_value_multiplier_m))
        .max(first_best_growth_exercise_threshold_v1_star);
    let v1_over = spec.growth_option_capex_outlay_i
        / (spec.growth_project_value_multiplier_m
            * (1.0 + spec.overinvestment_private_benefit_fraction));
    let sigma_1 = spec.asset_volatility * spec.growth_option_milestone_years_t1.sqrt();
    if [
        first_best_growth_exercise_threshold_v1_star,
        conversion_threshold_at_milestone_v1_conv,
    ]
    .iter()
    .any(|v| !v.is_finite() || *v < f64::MIN_POSITIVE)
        || [v1_over, sigma_1]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
    {
        return Err(invalid());
    }
    let d1 = |strike: f64| {
        (brc_log_price_ratio(spec.initial_assets_in_place_value, strike)
            + (spec.risk_free_rate + 0.5 * spec.asset_volatility * spec.asset_volatility)
                * spec.growth_option_milestone_years_t1)
            / sigma_1
    };
    let d2 = |strike: f64| d1(strike) - sigma_1;
    let df_1 = (-spec.risk_free_rate * spec.growth_option_milestone_years_t1).exp();
    let first_best_growth_exercise_probability =
        norm_cdf(d2(first_best_growth_exercise_threshold_v1_star));
    let milestone_voluntary_conversion_probability =
        norm_cdf(d2(conversion_threshold_at_milestone_v1_conv));
    let raw_growth_option_npv = spec.growth_project_value_multiplier_m
        * spec.initial_assets_in_place_value
        * norm_cdf(d1(first_best_growth_exercise_threshold_v1_star))
        - spec.growth_option_capex_outlay_i * df_1 * first_best_growth_exercise_probability;
    let raw_overinvestment_loss = spec.growth_option_capex_outlay_i
        * df_1
        * (norm_cdf(d2(v1_over)) - first_best_growth_exercise_probability)
        - spec.growth_project_value_multiplier_m
            * spec.initial_assets_in_place_value
            * (norm_cdf(d1(v1_over)) - norm_cdf(d1(first_best_growth_exercise_threshold_v1_star)));
    let raw_put_bs =
        spec.initial_debt_par_value * df_1 * norm_cdf(-d2(spec.initial_debt_par_value))
            - spec.initial_assets_in_place_value * norm_cdf(-d1(spec.initial_debt_par_value));
    let raw_call_bs = spec.initial_assets_in_place_value
        * norm_cdf(d1(conversion_threshold_at_milestone_v1_conv))
        - conversion_threshold_at_milestone_v1_conv
            * df_1
            * milestone_voluntary_conversion_probability;
    // Reject unrepresentable arithmetic before an economic zero floor can mask it.
    if [
        raw_growth_option_npv,
        raw_overinvestment_loss,
        raw_put_bs,
        raw_call_bs,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    let first_best_growth_option_npv = raw_growth_option_npv.max(0.0);
    let short_term_rollover_expected_flotation_cost_pv = spec.issue_flotation_cost_rate
        * df_1
        * (spec.initial_debt_par_value
            + spec.growth_option_capex_outlay_i * first_best_growth_exercise_probability);
    let long_term_straight_debt_overinvestment_agency_loss_pv = raw_overinvestment_loss.max(0.0)
        + spec.issue_flotation_cost_rate * spec.growth_option_capex_outlay_i * df_1;
    let convertible_residual_issuance_and_distress_cost_pv = spec.issue_flotation_cost_rate
        * spec.growth_option_capex_outlay_i
        * df_1
        * (first_best_growth_exercise_probability - milestone_voluntary_conversion_probability)
            .max(0.0)
        + spec.cash_redemption_distress_cost_rate
            * spec.initial_debt_par_value
            * df_1
            * (1.0 - milestone_voluntary_conversion_probability)
            * norm_cdf(-d2(spec.initial_debt_par_value));
    let convertible_net_financing_advantage_over_rollover =
        short_term_rollover_expected_flotation_cost_pv
            - convertible_residual_issuance_and_distress_cost_pv;
    let convertible_net_financing_advantage_over_long_debt =
        long_term_straight_debt_overinvestment_agency_loss_pv
            - convertible_residual_issuance_and_distress_cost_pv;
    let put_bs = raw_put_bs.max(0.0);
    let call_bs = raw_call_bs.max(0.0);
    let sequential_convertible_bond_fair_value = (spec.initial_debt_par_value * df_1 - put_bs)
        .max(0.0)
        + spec.conversion_dilution_fraction_alpha
            * (1.0 + spec.growth_project_value_multiplier_m)
            * call_bs;
    let total_firm_value_under_convertible_financing = spec.initial_assets_in_place_value
        + first_best_growth_option_npv
        - convertible_residual_issuance_and_distress_cost_pv;
    let report = MayersSequentialFinancingConvertibleReport {
        first_best_growth_exercise_threshold_v1_star,
        conversion_threshold_at_milestone_v1_conv,
        first_best_growth_exercise_probability,
        milestone_voluntary_conversion_probability,
        first_best_growth_option_npv,
        short_term_rollover_expected_flotation_cost_pv,
        long_term_straight_debt_overinvestment_agency_loss_pv,
        convertible_residual_issuance_and_distress_cost_pv,
        convertible_net_financing_advantage_over_rollover,
        convertible_net_financing_advantage_over_long_debt,
        sequential_convertible_bond_fair_value,
        total_firm_value_under_convertible_financing,
    };
    if [
        report.first_best_growth_exercise_threshold_v1_star,
        report.conversion_threshold_at_milestone_v1_conv,
        report.first_best_growth_exercise_probability,
        report.milestone_voluntary_conversion_probability,
        report.first_best_growth_option_npv,
        report.short_term_rollover_expected_flotation_cost_pv,
        report.long_term_straight_debt_overinvestment_agency_loss_pv,
        report.convertible_residual_issuance_and_distress_cost_pv,
        report.convertible_net_financing_advantage_over_rollover,
        report.convertible_net_financing_advantage_over_long_debt,
        report.sequential_convertible_bond_fair_value,
        report.total_firm_value_under_convertible_financing,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || report.first_best_growth_exercise_threshold_v1_star < f64::MIN_POSITIVE
        || report.conversion_threshold_at_milestone_v1_conv < f64::MIN_POSITIVE
        || report.first_best_growth_exercise_probability < f64::MIN_POSITIVE
        || report.milestone_voluntary_conversion_probability < f64::MIN_POSITIVE
        || report.first_best_growth_option_npv < f64::MIN_POSITIVE
        || report.sequential_convertible_bond_fair_value < f64::MIN_POSITIVE
        || report.total_firm_value_under_convertible_financing < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Two-type asymmetric-information convertible signaling proxy with continuous
/// coupons. Shares outstanding are validated context, not a dilution adjustment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChemmanurSimonyanSignalingConvertibleSpec {
    pub high_type_true_spot_price: f64,
    pub low_type_true_spot_price: f64,
    pub prior_high_type_probability: f64,
    pub shares_outstanding: f64,
    pub capital_raised_par_value: f64,
    pub conversion_ratio: f64,
    pub coupon_rate: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub high_type_credit_spread: f64,
    pub low_type_credit_spread: f64,
    pub dividend_yield: f64,
    pub high_type_volatility: f64,
    pub low_type_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChemmanurSimonyanSignalingConvertibleReport {
    pub pooling_market_spot_price: f64,
    pub high_type_equity_issuance_lemon_discount_cost: f64,
    pub high_type_true_straight_bond_floor: f64,
    pub low_type_true_straight_bond_floor: f64,
    pub high_type_true_convertible_value: f64,
    pub low_type_true_convertible_value: f64,
    pub pooling_market_convertible_value: f64,
    pub high_type_convertible_adverse_selection_cost: f64,
    pub convertible_lemon_cost_reduction_vs_equity: f64,
    pub low_type_mimicking_gain_under_convertible: f64,
    pub separating_put_guarantee_face_fraction: f64,
    pub is_convertible_less_underpriced_than_common_equity: bool,
}

/// Alternate spelling of the signaling report.
pub type ChemmanurSimonyanSignibleConvertibleReport = ChemmanurSimonyanSignalingConvertibleReport;

/// Compare equity lemon costs with a pooled European floor-plus-option value.
/// The clipped put-guarantee fraction is the prescribed separating-cost proxy,
/// not a solved incentive-compatible financing equilibrium.
pub fn evaluate_asymmetric_information_signaling_convertible(
    spec: &ChemmanurSimonyanSignalingConvertibleSpec,
) -> Result<ChemmanurSimonyanSignalingConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid or nonrepresentable asymmetric-information signaling convertible inputs"
                .into(),
        )
    };
    let finite_fields = [
        spec.high_type_true_spot_price,
        spec.low_type_true_spot_price,
        spec.prior_high_type_probability,
        spec.shares_outstanding,
        spec.capital_raised_par_value,
        spec.conversion_ratio,
        spec.coupon_rate,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.high_type_credit_spread,
        spec.low_type_credit_spread,
        spec.dividend_yield,
        spec.high_type_volatility,
        spec.low_type_volatility,
    ];
    if finite_fields.iter().any(|v| !v.is_finite())
        || spec.low_type_true_spot_price <= 0.0
        || spec.high_type_true_spot_price <= spec.low_type_true_spot_price
        || spec.prior_high_type_probability <= 0.0
        || spec.prior_high_type_probability >= 1.0
        || spec.shares_outstanding <= 0.0
        || spec.capital_raised_par_value <= 0.0
        || spec.conversion_ratio <= 0.0
        || !(0.0..=0.30).contains(&spec.coupon_rate)
        || !(0.25..=30.0).contains(&spec.maturity_years)
        || !(-0.05..=0.25).contains(&spec.risk_free_rate)
        || spec.high_type_credit_spread <= 0.0
        || spec.low_type_credit_spread <= spec.high_type_credit_spread
        || spec.low_type_credit_spread > 0.50
        || !(0.0..=0.25).contains(&spec.dividend_yield)
        || spec.high_type_volatility < 0.02
        || spec.low_type_volatility < spec.high_type_volatility
        || spec.low_type_volatility > 1.50
    {
        return Err(invalid());
    }

    let p = spec.prior_high_type_probability;
    let pooling_market_spot_price =
        p * spec.high_type_true_spot_price + (1.0 - p) * spec.low_type_true_spot_price;
    if !pooling_market_spot_price.is_finite() || pooling_market_spot_price < f64::MIN_POSITIVE {
        return Err(invalid());
    }
    let high_type_equity_issuance_lemon_discount_cost = spec.capital_raised_par_value
        * (spec.high_type_true_spot_price / pooling_market_spot_price - 1.0);
    let t = spec.maturity_years;
    let value_type = |spot: f64, spread: f64, volatility: f64| {
        let y = spec.risk_free_rate + spread;
        let floor = spec.capital_raised_par_value * (-y * t).exp()
            + spec.coupon_rate * spec.capital_raised_par_value * cont_annuity(y, t);
        let strike = floor * (spec.risk_free_rate * t).exp() / spec.conversion_ratio;
        if !floor.is_finite() || floor < f64::MIN_POSITIVE || !strike.is_finite() || strike <= 0.0 {
            return Err(invalid());
        }
        let sigma_t = volatility * t.sqrt();
        let d1 = (brc_log_price_ratio(spot, strike)
            + (spec.risk_free_rate - spec.dividend_yield + 0.5 * volatility * volatility) * t)
            / sigma_t;
        let d2 = d1 - sigma_t;
        let option = spec.conversion_ratio
            * (spot * (-spec.dividend_yield * t).exp() * norm_cdf(d1)
                - strike * (-spec.risk_free_rate * t).exp() * norm_cdf(d2));
        // Reject invalid arithmetic before the exercise floor can conceal it.
        if [d1, d2, option].iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        Ok((floor, floor + option.max(0.0)))
    };
    let (high_type_true_straight_bond_floor, high_type_true_convertible_value) = value_type(
        spec.high_type_true_spot_price,
        spec.high_type_credit_spread,
        spec.high_type_volatility,
    )?;
    let (low_type_true_straight_bond_floor, low_type_true_convertible_value) = value_type(
        spec.low_type_true_spot_price,
        spec.low_type_credit_spread,
        spec.low_type_volatility,
    )?;
    let pooling_market_convertible_value =
        p * high_type_true_convertible_value + (1.0 - p) * low_type_true_convertible_value;
    if !pooling_market_convertible_value.is_finite()
        || pooling_market_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    let high_type_convertible_adverse_selection_cost = spec.capital_raised_par_value
        * (high_type_true_convertible_value / pooling_market_convertible_value - 1.0).max(0.0);
    let convertible_lemon_cost_reduction_vs_equity = high_type_equity_issuance_lemon_discount_cost
        - high_type_convertible_adverse_selection_cost;
    let low_type_mimicking_gain_under_convertible =
        (pooling_market_convertible_value - low_type_true_convertible_value).max(0.0);
    let separating_put_guarantee_face_fraction = (low_type_mimicking_gain_under_convertible
        / (high_type_true_straight_bond_floor - low_type_true_straight_bond_floor).max(1e-8))
    .clamp(0.0, 1.0);
    let is_convertible_less_underpriced_than_common_equity =
        high_type_convertible_adverse_selection_cost
            < high_type_equity_issuance_lemon_discount_cost;
    let report = ChemmanurSimonyanSignalingConvertibleReport {
        pooling_market_spot_price,
        high_type_equity_issuance_lemon_discount_cost,
        high_type_true_straight_bond_floor,
        low_type_true_straight_bond_floor,
        high_type_true_convertible_value,
        low_type_true_convertible_value,
        pooling_market_convertible_value,
        high_type_convertible_adverse_selection_cost,
        convertible_lemon_cost_reduction_vs_equity,
        low_type_mimicking_gain_under_convertible,
        separating_put_guarantee_face_fraction,
        is_convertible_less_underpriced_than_common_equity,
    };
    if [
        report.pooling_market_spot_price,
        report.high_type_equity_issuance_lemon_discount_cost,
        report.high_type_true_straight_bond_floor,
        report.low_type_true_straight_bond_floor,
        report.high_type_true_convertible_value,
        report.low_type_true_convertible_value,
        report.pooling_market_convertible_value,
        report.high_type_convertible_adverse_selection_cost,
        report.convertible_lemon_cost_reduction_vs_equity,
        report.low_type_mimicking_gain_under_convertible,
        report.separating_put_guarantee_face_fraction,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || report.pooling_market_spot_price < f64::MIN_POSITIVE
        || report.high_type_equity_issuance_lemon_discount_cost < 0.0
        || report.high_type_true_straight_bond_floor < f64::MIN_POSITIVE
        || report.low_type_true_straight_bond_floor < f64::MIN_POSITIVE
        || report.high_type_true_convertible_value < f64::MIN_POSITIVE
        || report.low_type_true_convertible_value < f64::MIN_POSITIVE
        || report.pooling_market_convertible_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Net-share settlement with cash par and an equity upside warrant. Continuous
/// coupons and European exercise isolate the prescribed Instrument X proxy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LewisVerwijmerenNetShareConvertibleSpec {
    pub par_value: f64,
    pub conversion_ratio: f64,
    pub spot_price: f64,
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
pub struct LewisVerwijmerenNetShareConvertibleReport {
    pub conversion_price_k_conv: f64,
    pub risky_straight_debt_floor: f64,
    pub physical_share_settled_convertible_value: f64,
    pub net_share_upside_warrant_value: f64,
    pub net_share_instrument_x_convertible_value: f64,
    pub bifurcated_debt_discount_amortization_pv: f64,
    pub if_converted_incremental_diluted_shares: f64,
    pub treasury_stock_method_incremental_diluted_shares: f64,
    pub expected_maturity_net_shares_delivered: f64,
    pub diluted_eps_under_if_converted_method: f64,
    pub diluted_eps_under_net_share_treasury_method: f64,
    pub diluted_eps_accretion_over_physical_convertible: f64,
}

/// Compare physical and net-share values and the supplied diluted-EPS methods.
/// The debt discount is the positive par-to-floor difference, not an amortization
/// schedule; these EPS proxies do not determine accounting-policy eligibility.
pub fn evaluate_net_share_settled_instrument_x_convertible(
    spec: &LewisVerwijmerenNetShareConvertibleSpec,
) -> Result<LewisVerwijmerenNetShareConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid or nonrepresentable net-share settled convertible inputs".into(),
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
        || !(0.0..=0.30).contains(&spec.coupon_rate)
        || !(0.10..=30.0).contains(&spec.maturity_years)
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

    let t = spec.maturity_years;
    let y = spec.risk_free_rate + spec.credit_spread;
    let conversion_price_k_conv = spec.par_value / spec.conversion_ratio;
    let risky_straight_debt_floor =
        spec.par_value * (-y * t).exp() + spec.coupon_rate * spec.par_value * cont_annuity(y, t);
    let k_phys =
        risky_straight_debt_floor * (spec.risk_free_rate * t).exp() / spec.conversion_ratio;
    if !conversion_price_k_conv.is_finite()
        || conversion_price_k_conv < f64::MIN_POSITIVE
        || !risky_straight_debt_floor.is_finite()
        || risky_straight_debt_floor < f64::MIN_POSITIVE
        || !k_phys.is_finite()
        || k_phys <= 0.0
    {
        return Err(invalid());
    }
    let sigma_t = spec.equity_volatility * t.sqrt();
    let bs_call = |strike: f64| {
        let d1 = (brc_log_price_ratio(spec.spot_price, strike)
            + (spec.risk_free_rate - spec.dividend_yield
                + 0.5 * spec.equity_volatility * spec.equity_volatility)
                * t)
            / sigma_t;
        let d2 = d1 - sigma_t;
        let call = spec.spot_price * (-spec.dividend_yield * t).exp() * norm_cdf(d1)
            - strike * (-spec.risk_free_rate * t).exp() * norm_cdf(d2);
        // Check arithmetic before a nonnegative exercise floor can mask it.
        if [d1, d2, call].iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        Ok((call.max(0.0), d1, d2))
    };
    let (physical_call, _, _) = bs_call(k_phys)?;
    let (net_share_call, d1_k_conv, d2_k_conv) = bs_call(conversion_price_k_conv)?;
    let physical_share_settled_convertible_value =
        risky_straight_debt_floor + spec.conversion_ratio * physical_call;
    let net_share_upside_warrant_value = spec.conversion_ratio * net_share_call;
    let net_share_instrument_x_convertible_value =
        risky_straight_debt_floor + net_share_upside_warrant_value;
    let bifurcated_debt_discount_amortization_pv =
        (spec.par_value - risky_straight_debt_floor).max(0.0);
    let if_converted_incremental_diluted_shares = spec.conversion_ratio;
    let strike_to_spot = conversion_price_k_conv / spec.spot_price;
    let treasury_stock_method_incremental_diluted_shares =
        spec.conversion_ratio * (1.0 - strike_to_spot).max(0.0);
    let expected_shares = spec.conversion_ratio
        * (norm_cdf(d1_k_conv)
            - strike_to_spot
                * (-(spec.risk_free_rate - spec.dividend_yield) * t).exp()
                * norm_cdf(d2_k_conv));
    if !strike_to_spot.is_finite() || !expected_shares.is_finite() {
        return Err(invalid());
    }
    let expected_maturity_net_shares_delivered = expected_shares.max(0.0);
    let diluted_eps_under_if_converted_method = (spec.annual_net_income
        + spec.coupon_rate * spec.par_value * (1.0 - spec.corporate_tax_rate))
        / (spec.base_shares_outstanding + if_converted_incremental_diluted_shares);
    let diluted_eps_under_net_share_treasury_method = spec.annual_net_income
        / (spec.base_shares_outstanding + treasury_stock_method_incremental_diluted_shares);
    let diluted_eps_accretion_over_physical_convertible =
        diluted_eps_under_net_share_treasury_method - diluted_eps_under_if_converted_method;
    let report = LewisVerwijmerenNetShareConvertibleReport {
        conversion_price_k_conv,
        risky_straight_debt_floor,
        physical_share_settled_convertible_value,
        net_share_upside_warrant_value,
        net_share_instrument_x_convertible_value,
        bifurcated_debt_discount_amortization_pv,
        if_converted_incremental_diluted_shares,
        treasury_stock_method_incremental_diluted_shares,
        expected_maturity_net_shares_delivered,
        diluted_eps_under_if_converted_method,
        diluted_eps_under_net_share_treasury_method,
        diluted_eps_accretion_over_physical_convertible,
    };
    if [
        report.conversion_price_k_conv,
        report.risky_straight_debt_floor,
        report.physical_share_settled_convertible_value,
        report.net_share_upside_warrant_value,
        report.net_share_instrument_x_convertible_value,
        report.bifurcated_debt_discount_amortization_pv,
        report.if_converted_incremental_diluted_shares,
        report.treasury_stock_method_incremental_diluted_shares,
        report.expected_maturity_net_shares_delivered,
        report.diluted_eps_under_if_converted_method,
        report.diluted_eps_under_net_share_treasury_method,
        report.diluted_eps_accretion_over_physical_convertible,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || report.conversion_price_k_conv < f64::MIN_POSITIVE
        || report.risky_straight_debt_floor < f64::MIN_POSITIVE
        || report.physical_share_settled_convertible_value < f64::MIN_POSITIVE
        || report.net_share_instrument_x_convertible_value < f64::MIN_POSITIVE
        || report.if_converted_incremental_diluted_shares < f64::MIN_POSITIVE
        || report.if_converted_incremental_diluted_shares
            < report.treasury_stock_method_incremental_diluted_shares
        || report.diluted_eps_under_if_converted_method < f64::MIN_POSITIVE
        || report.diluted_eps_under_net_share_treasury_method < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Continuous-coupon design menu with floor-based European conversion warrants.
/// Risk shifting uses a fixed-credit-spread asset proxy, not an endogenous
/// default model or an estimate of actual issuer financing incentives.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LewisRogalskiSewardConvertibleMenuSpec {
    pub par_value: f64,
    pub spot_price: f64,
    pub debt_like_conversion_ratio: f64,
    pub equity_like_conversion_ratio: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub dividend_yield: f64,
    pub baseline_asset_volatility: f64,
    pub risk_shifted_asset_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LewisRogalskiSewardConvertibleMenuReport {
    pub zero_coupon_risky_principal_pv: f64,
    pub risky_coupon_annuity_factor: f64,
    pub debt_like_par_equilibrium_coupon_rate: f64,
    pub equity_like_par_equilibrium_coupon_rate: f64,
    pub coupon_tradeoff_slope_per_unit_conversion_ratio: f64,
    pub debt_like_straight_bond_floor: f64,
    pub equity_like_straight_bond_floor: f64,
    pub debt_like_convertible_vega: f64,
    pub equity_like_convertible_vega: f64,
    pub straight_debt_risk_shifting_wealth_transfer: f64,
    pub debt_like_convertible_risk_shifting_net_incentive: f64,
    pub equity_like_convertible_risk_shifting_net_incentive: f64,
    pub risk_shifting_attenuation_efficiency_ratio: f64,
}

/// Solve the Lewis–Rogalski–Seward coupon/conversion tradeoff and Green-style
/// agency attenuation proxy. A zero-coupon value already at or above par is
/// clamped to zero coupon, including nonpositive risky yields; such a design
/// need not attain par with a nonnegative coupon. Vega holds that coupon fixed.
pub fn evaluate_lewis_rogalski_seward_convertible_design_menu(
    spec: &LewisRogalskiSewardConvertibleMenuSpec,
) -> Result<LewisRogalskiSewardConvertibleMenuReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid or nonrepresentable convertible design menu inputs".into(),
        )
    };
    if [
        spec.par_value,
        spec.spot_price,
        spec.debt_like_conversion_ratio,
        spec.equity_like_conversion_ratio,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.dividend_yield,
        spec.baseline_asset_volatility,
        spec.risk_shifted_asset_volatility,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.par_value <= 0.0
        || spec.spot_price <= 0.0
        || spec.debt_like_conversion_ratio <= 0.0
        || spec.equity_like_conversion_ratio <= spec.debt_like_conversion_ratio
        || spec.equity_like_conversion_ratio * spec.spot_price >= spec.par_value
        || !(0.25..=30.0).contains(&spec.maturity_years)
        || !(-0.05..=0.25).contains(&spec.risk_free_rate)
        || !(0.001..=0.35).contains(&spec.credit_spread)
        || !(0.0..=0.25).contains(&spec.dividend_yield)
        || spec.baseline_asset_volatility < 0.05
        || spec.risk_shifted_asset_volatility <= spec.baseline_asset_volatility
        || spec.risk_shifted_asset_volatility > 1.50
    {
        return Err(invalid());
    }

    let t = spec.maturity_years;
    let sqrt_t = t.sqrt();
    let y = spec.risk_free_rate + spec.credit_spread;
    let zero_coupon_risky_principal_pv = spec.par_value * (-y * t).exp();
    let risky_coupon_annuity_factor = cont_annuity(y, t);
    let growth = (spec.risk_free_rate * t).exp();
    let discount = (-spec.risk_free_rate * t).exp();
    let dividend_discount = (-spec.dividend_yield * t).exp();
    if !zero_coupon_risky_principal_pv.is_finite()
        || zero_coupon_risky_principal_pv < f64::MIN_POSITIVE
        || !risky_coupon_annuity_factor.is_finite()
        || risky_coupon_annuity_factor < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }

    let conversion_values = |ratio: f64, coupon: f64, sigma: f64| {
        let floor =
            zero_coupon_risky_principal_pv + coupon * spec.par_value * risky_coupon_annuity_factor;
        let strike = floor * growth / ratio;
        if !floor.is_finite() || floor < f64::MIN_POSITIVE || !strike.is_finite() || strike <= 0.0 {
            return Err(invalid());
        }
        let v = sigma * sqrt_t;
        let d1 = (brc_log_price_ratio(spec.spot_price, strike)
            + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma * sigma) * t)
            / v;
        let call = spec.spot_price * dividend_discount * norm_cdf(d1)
            - strike * discount * norm_cdf(d1 - v);
        let warrant = ratio * call.max(0.0);
        let vega = ratio * spec.spot_price * dividend_discount * sqrt_t * norm_pdf(d1);
        if [d1, call, warrant, vega, floor + warrant]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(invalid());
        }
        Ok((floor, warrant, vega))
    };
    let solve_coupon = |ratio: f64| -> Result<f64, InstrumentError> {
        let (floor, warrant, _) = conversion_values(ratio, 0.0, spec.baseline_asset_volatility)?;
        if floor + warrant >= spec.par_value {
            return Ok(0.0);
        }
        let mut lo = 0.0;
        let mut hi = y;
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            let (floor, warrant, _) =
                conversion_values(ratio, mid, spec.baseline_asset_volatility)?;
            if floor + warrant < spec.par_value {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(0.5 * (lo + hi))
    };
    let debt_like_par_equilibrium_coupon_rate = solve_coupon(spec.debt_like_conversion_ratio)?;
    let equity_like_par_equilibrium_coupon_rate = solve_coupon(spec.equity_like_conversion_ratio)?;
    let coupon_tradeoff_slope_per_unit_conversion_ratio = (equity_like_par_equilibrium_coupon_rate
        - debt_like_par_equilibrium_coupon_rate)
        / (spec.equity_like_conversion_ratio - spec.debt_like_conversion_ratio);
    let (debt_like_straight_bond_floor, debt_warrant, debt_like_convertible_vega) =
        conversion_values(
            spec.debt_like_conversion_ratio,
            debt_like_par_equilibrium_coupon_rate,
            spec.baseline_asset_volatility,
        )?;
    let (equity_like_straight_bond_floor, equity_warrant, equity_like_convertible_vega) =
        conversion_values(
            spec.equity_like_conversion_ratio,
            equity_like_par_equilibrium_coupon_rate,
            spec.baseline_asset_volatility,
        )?;
    let (_, shifted_debt_warrant, _) = conversion_values(
        spec.debt_like_conversion_ratio,
        debt_like_par_equilibrium_coupon_rate,
        spec.risk_shifted_asset_volatility,
    )?;
    let (_, shifted_equity_warrant, _) = conversion_values(
        spec.equity_like_conversion_ratio,
        equity_like_par_equilibrium_coupon_rate,
        spec.risk_shifted_asset_volatility,
    )?;
    let delta_w_debt = (shifted_debt_warrant - debt_warrant).max(0.0);
    let delta_w_eq = (shifted_equity_warrant - equity_warrant).max(0.0);

    let asset_proxy = spec.par_value + spec.equity_like_conversion_ratio * spec.spot_price;
    if !asset_proxy.is_finite() {
        return Err(invalid());
    }
    let asset_put = |sigma: f64| {
        let v = sigma * sqrt_t;
        let d1 = (brc_log_price_ratio(asset_proxy, spec.par_value)
            + (spec.risk_free_rate - spec.dividend_yield + 0.5 * sigma * sigma) * t)
            / v;
        let put = spec.par_value * discount * norm_cdf(-d1 + v)
            - asset_proxy * dividend_discount * norm_cdf(-d1);
        if !d1.is_finite() || !put.is_finite() {
            return Err(invalid());
        }
        Ok(put)
    };
    let transfer =
        asset_put(spec.risk_shifted_asset_volatility)? - asset_put(spec.baseline_asset_volatility)?;
    if !transfer.is_finite() {
        return Err(invalid());
    }
    let straight_debt_risk_shifting_wealth_transfer = transfer.max(1e-8);
    let debt_like_convertible_risk_shifting_net_incentive =
        (straight_debt_risk_shifting_wealth_transfer - delta_w_debt).max(0.0);
    let equity_like_convertible_risk_shifting_net_incentive =
        (straight_debt_risk_shifting_wealth_transfer - delta_w_eq).max(0.0);
    let risk_shifting_attenuation_efficiency_ratio =
        (delta_w_eq / straight_debt_risk_shifting_wealth_transfer).clamp(0.0, 1.0);
    let report = LewisRogalskiSewardConvertibleMenuReport {
        zero_coupon_risky_principal_pv,
        risky_coupon_annuity_factor,
        debt_like_par_equilibrium_coupon_rate,
        equity_like_par_equilibrium_coupon_rate,
        coupon_tradeoff_slope_per_unit_conversion_ratio,
        debt_like_straight_bond_floor,
        equity_like_straight_bond_floor,
        debt_like_convertible_vega,
        equity_like_convertible_vega,
        straight_debt_risk_shifting_wealth_transfer,
        debt_like_convertible_risk_shifting_net_incentive,
        equity_like_convertible_risk_shifting_net_incentive,
        risk_shifting_attenuation_efficiency_ratio,
    };
    if [
        report.zero_coupon_risky_principal_pv,
        report.risky_coupon_annuity_factor,
        report.debt_like_par_equilibrium_coupon_rate,
        report.equity_like_par_equilibrium_coupon_rate,
        report.coupon_tradeoff_slope_per_unit_conversion_ratio,
        report.debt_like_straight_bond_floor,
        report.equity_like_straight_bond_floor,
        report.debt_like_convertible_vega,
        report.equity_like_convertible_vega,
        report.straight_debt_risk_shifting_wealth_transfer,
        report.debt_like_convertible_risk_shifting_net_incentive,
        report.equity_like_convertible_risk_shifting_net_incentive,
        report.risk_shifting_attenuation_efficiency_ratio,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || report.zero_coupon_risky_principal_pv < f64::MIN_POSITIVE
        || report.risky_coupon_annuity_factor < f64::MIN_POSITIVE
        || report.debt_like_straight_bond_floor < f64::MIN_POSITIVE
        || report.equity_like_straight_bond_floor < f64::MIN_POSITIVE
        || report.debt_like_convertible_vega < f64::MIN_POSITIVE
        || report.equity_like_convertible_vega < f64::MIN_POSITIVE
        || report.straight_debt_risk_shifting_wealth_transfer < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Scalar Taylor attribution for a convertible held with a fixed initial delta
/// hedge. Gamma is quoted per 100 parity and vega per volatility point.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerMultiFactorReturnAttributionSpec {
    pub initial_convertible_dirty_price: f64,
    pub terminal_convertible_dirty_price: f64,
    pub initial_spot_price: f64,
    pub terminal_spot_price: f64,
    pub conversion_ratio: f64,
    pub parity_delta: f64,
    pub parity_gamma_per_100: f64,
    pub vega_per_vol_point: f64,
    pub modified_rate_duration_years: f64,
    pub credit_spread_duration_years: f64,
    pub risk_free_rate_shift_bps: f64,
    pub credit_spread_shift_bps: f64,
    pub implied_volatility_shift_points: f64,
    pub coupon_rate_per_100: f64,
    pub stock_dividend_yield: f64,
    pub repo_funding_rate: f64,
    pub stock_borrow_fee_rate: f64,
    pub holding_period_years: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerMultiFactorReturnAttributionReport {
    pub initial_parity: f64,
    pub terminal_parity: f64,
    pub parity_change: f64,
    pub realized_unhedged_total_pnl: f64,
    pub equity_delta_pnl_component: f64,
    pub equity_gamma_convexity_pnl_component: f64,
    pub interest_rate_duration_pnl_component: f64,
    pub credit_spread_pnl_component: f64,
    pub implied_volatility_vega_pnl_component: f64,
    pub net_hedged_carry_pnl_component: f64,
    pub model_explained_unhedged_pnl: f64,
    pub unexplained_valuation_alpha_residual: f64,
    pub delta_hedged_convertible_arbitrage_pnl: f64,
    pub annualized_delta_hedged_return_on_equity: f64,
}

/// Decompose observed PnL into equity, rates, credit, volatility, carry and a
/// residual in the De Spiegeleer--Schoutens / Calamos / Connolly framework.
/// Annualization uses the initial dirty price, not a separate leveraged margin
/// account; the residual is a model diagnostic rather than proven trading alpha.
pub fn evaluate_convertible_multi_factor_return_attribution(
    spec: &DeSpiegeleerMultiFactorReturnAttributionSpec,
) -> Result<DeSpiegeleerMultiFactorReturnAttributionReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "convertible multi-factor return attribution is invalid".into(),
        )
    };
    if [
        spec.initial_convertible_dirty_price,
        spec.terminal_convertible_dirty_price,
        spec.initial_spot_price,
        spec.terminal_spot_price,
        spec.conversion_ratio,
        spec.parity_delta,
        spec.parity_gamma_per_100,
        spec.vega_per_vol_point,
        spec.modified_rate_duration_years,
        spec.credit_spread_duration_years,
        spec.risk_free_rate_shift_bps,
        spec.credit_spread_shift_bps,
        spec.implied_volatility_shift_points,
        spec.coupon_rate_per_100,
        spec.stock_dividend_yield,
        spec.repo_funding_rate,
        spec.stock_borrow_fee_rate,
        spec.holding_period_years,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.initial_convertible_dirty_price <= 0.0
        || spec.terminal_convertible_dirty_price <= 0.0
        || spec.initial_spot_price <= 0.0
        || spec.terminal_spot_price <= 0.0
        || spec.conversion_ratio <= 0.0
        || !(0.01..=1.0).contains(&spec.parity_delta)
        || !(0.0..=5.0).contains(&spec.parity_gamma_per_100)
        || !(0.0..=5.0).contains(&spec.vega_per_vol_point)
        || !(0.0..=30.0).contains(&spec.modified_rate_duration_years)
        || !(0.0..=30.0).contains(&spec.credit_spread_duration_years)
        || !(-1000.0..=1000.0).contains(&spec.risk_free_rate_shift_bps)
        || !(-2000.0..=2000.0).contains(&spec.credit_spread_shift_bps)
        || !(-100.0..=100.0).contains(&spec.implied_volatility_shift_points)
        || !(0.0..=30.0).contains(&spec.coupon_rate_per_100)
        || !(0.0..=0.25).contains(&spec.stock_dividend_yield)
        || !(-0.05..=0.25).contains(&spec.repo_funding_rate)
        || !(0.0..=0.25).contains(&spec.stock_borrow_fee_rate)
        || !(1.0 / 365.0..=2.0).contains(&spec.holding_period_years)
    {
        return Err(invalid());
    }

    let initial_parity = spec.conversion_ratio * spec.initial_spot_price;
    let terminal_parity = spec.conversion_ratio * spec.terminal_spot_price;
    let parity_change = terminal_parity - initial_parity;
    let coupon_cashflow = spec.coupon_rate_per_100 * spec.holding_period_years;
    let realized_unhedged_total_pnl = (spec.terminal_convertible_dirty_price
        - spec.initial_convertible_dirty_price)
        + coupon_cashflow;
    let equity_delta_pnl_component = spec.parity_delta * parity_change;
    let equity_gamma_convexity_pnl_component =
        0.5 * (spec.parity_gamma_per_100 / 100.0) * parity_change * parity_change;
    let interest_rate_duration_pnl_component = -spec.initial_convertible_dirty_price
        * spec.modified_rate_duration_years
        * (spec.risk_free_rate_shift_bps * 1e-4);
    let credit_spread_pnl_component = -spec.initial_convertible_dirty_price
        * spec.credit_spread_duration_years
        * (spec.credit_spread_shift_bps * 1e-4);
    let implied_volatility_vega_pnl_component =
        spec.vega_per_vol_point * spec.implied_volatility_shift_points;
    let short_stock_notional = spec.parity_delta * initial_parity;
    let net_hedged_carry_pnl_component = (spec.coupon_rate_per_100
        - spec.initial_convertible_dirty_price * spec.repo_funding_rate
        - short_stock_notional * (spec.stock_dividend_yield + spec.stock_borrow_fee_rate))
        * spec.holding_period_years;
    let model_explained_unhedged_pnl = coupon_cashflow
        + equity_delta_pnl_component
        + equity_gamma_convexity_pnl_component
        + interest_rate_duration_pnl_component
        + credit_spread_pnl_component
        + implied_volatility_vega_pnl_component;
    let unexplained_valuation_alpha_residual =
        realized_unhedged_total_pnl - model_explained_unhedged_pnl;
    let delta_hedged_convertible_arbitrage_pnl = (spec.terminal_convertible_dirty_price
        - spec.initial_convertible_dirty_price)
        - equity_delta_pnl_component
        + net_hedged_carry_pnl_component;
    let annualized_delta_hedged_return_on_equity = delta_hedged_convertible_arbitrage_pnl
        / (spec.initial_convertible_dirty_price * spec.holding_period_years);
    let report = DeSpiegeleerMultiFactorReturnAttributionReport {
        initial_parity,
        terminal_parity,
        parity_change,
        realized_unhedged_total_pnl,
        equity_delta_pnl_component,
        equity_gamma_convexity_pnl_component,
        interest_rate_duration_pnl_component,
        credit_spread_pnl_component,
        implied_volatility_vega_pnl_component,
        net_hedged_carry_pnl_component,
        model_explained_unhedged_pnl,
        unexplained_valuation_alpha_residual,
        delta_hedged_convertible_arbitrage_pnl,
        annualized_delta_hedged_return_on_equity,
    };
    if [
        report.initial_parity,
        report.terminal_parity,
        report.parity_change,
        report.realized_unhedged_total_pnl,
        report.equity_delta_pnl_component,
        report.equity_gamma_convexity_pnl_component,
        report.interest_rate_duration_pnl_component,
        report.credit_spread_pnl_component,
        report.implied_volatility_vega_pnl_component,
        report.net_hedged_carry_pnl_component,
        report.model_explained_unhedged_pnl,
        report.unexplained_valuation_alpha_residual,
        report.delta_hedged_convertible_arbitrage_pnl,
        report.annualized_delta_hedged_return_on_equity,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.initial_parity < f64::MIN_POSITIVE
        || report.terminal_parity < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Two-type backdoor-equity financing diagnostics under supplied information and distress costs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SteinBackdoorEquitySignalingIssuanceSpec {
    pub required_capex_financing_million: f64,
    pub project_net_present_value_million: f64,
    pub good_type_assets_in_place_million: f64,
    pub bad_type_assets_in_place_million: f64,
    pub prior_good_type_probability: f64,
    pub financial_distress_deadweight_cost_million: f64,
    pub straight_debt_default_prob_good_type: f64,
    pub straight_debt_default_prob_bad_type: f64,
    pub convertible_call_forcing_success_prob_good_type: f64,
    pub convertible_call_forcing_success_prob_bad_type: f64,
    pub conversion_ratio: f64,
    pub par_value: f64,
    pub call_redemption_price: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SteinBackdoorEquitySignalingIssuanceReport {
    pub pooling_assets_in_place_value_million: f64,
    pub good_type_true_total_firm_value_million: f64,
    pub pooling_total_firm_value_million: f64,
    pub seasoned_equity_ownership_share_demanded: f64,
    pub good_type_seasoned_equity_adverse_selection_loss_million: f64,
    pub good_type_straight_debt_expected_distress_cost_million: f64,
    pub bad_type_straight_debt_expected_distress_cost_million: f64,
    pub good_type_convertible_expected_distress_cost_million: f64,
    pub bad_type_convertible_expected_distress_cost_million: f64,
    pub bad_type_mimicry_deterrence_slack_million: f64,
    pub good_type_convertible_net_financing_advantage_million: f64,
    pub minimum_stock_price_for_forced_conversion: f64,
    pub is_separating_convertible_equilibrium_feasible: bool,
}

/// Evaluate the prescribed Stein / Lewis--Rogalski--Seward / Brennan--Kraus signaling scenario.
pub fn evaluate_stein_backdoor_equity_signaling_and_issuance(
    spec: &SteinBackdoorEquitySignalingIssuanceSpec,
) -> Result<SteinBackdoorEquitySignalingIssuanceReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "backdoor-equity signaling issuance inputs or results are invalid".into(),
        )
    };
    if [
        spec.required_capex_financing_million,
        spec.project_net_present_value_million,
        spec.good_type_assets_in_place_million,
        spec.bad_type_assets_in_place_million,
        spec.prior_good_type_probability,
        spec.financial_distress_deadweight_cost_million,
        spec.straight_debt_default_prob_good_type,
        spec.straight_debt_default_prob_bad_type,
        spec.convertible_call_forcing_success_prob_good_type,
        spec.convertible_call_forcing_success_prob_bad_type,
        spec.conversion_ratio,
        spec.par_value,
        spec.call_redemption_price,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.required_capex_financing_million <= 0.0
        || spec.project_net_present_value_million < 0.0
        || spec.good_type_assets_in_place_million <= spec.bad_type_assets_in_place_million
        || spec.bad_type_assets_in_place_million <= 0.0
        || !(0.05..=0.95).contains(&spec.prior_good_type_probability)
        || spec.financial_distress_deadweight_cost_million <= 0.0
        || spec.straight_debt_default_prob_good_type <= 0.0
        || spec.straight_debt_default_prob_good_type >= spec.straight_debt_default_prob_bad_type
        || spec.straight_debt_default_prob_bad_type > 1.0
        || spec.convertible_call_forcing_success_prob_bad_type < 0.0
        || spec.convertible_call_forcing_success_prob_bad_type
            >= spec.convertible_call_forcing_success_prob_good_type
        || spec.convertible_call_forcing_success_prob_good_type > 1.0
        || spec.conversion_ratio <= 0.0
        || spec.par_value <= 0.0
        || spec.call_redemption_price < spec.par_value
    {
        return Err(invalid());
    }

    let pooling_assets_in_place_value_million = spec.prior_good_type_probability
        * spec.good_type_assets_in_place_million
        + (1.0 - spec.prior_good_type_probability) * spec.bad_type_assets_in_place_million;
    let good_type_true_total_firm_value_million = spec.good_type_assets_in_place_million
        + spec.required_capex_financing_million
        + spec.project_net_present_value_million;
    let pooling_total_firm_value_million = pooling_assets_in_place_value_million
        + spec.required_capex_financing_million
        + spec.project_net_present_value_million;
    let bad_type_total_firm_value_million = spec.bad_type_assets_in_place_million
        + spec.required_capex_financing_million
        + spec.project_net_present_value_million;
    if spec.required_capex_financing_million >= pooling_total_firm_value_million {
        return Err(invalid());
    }
    let seasoned_equity_ownership_share_demanded =
        spec.required_capex_financing_million / pooling_total_firm_value_million;
    let good_type_seasoned_equity_adverse_selection_loss_million =
        seasoned_equity_ownership_share_demanded * good_type_true_total_firm_value_million
            - spec.required_capex_financing_million;
    let good_type_straight_debt_expected_distress_cost_million =
        spec.straight_debt_default_prob_good_type * spec.financial_distress_deadweight_cost_million;
    let bad_type_straight_debt_expected_distress_cost_million =
        spec.straight_debt_default_prob_bad_type * spec.financial_distress_deadweight_cost_million;
    let good_type_convertible_expected_distress_cost_million = spec
        .straight_debt_default_prob_good_type
        * (1.0 - spec.convertible_call_forcing_success_prob_good_type)
        * spec.financial_distress_deadweight_cost_million;
    let bad_type_convertible_expected_distress_cost_million = spec
        .straight_debt_default_prob_bad_type
        * (1.0 - spec.convertible_call_forcing_success_prob_bad_type)
        * spec.financial_distress_deadweight_cost_million;
    let bad_type_mimicry_gain_million = spec.required_capex_financing_million
        * (pooling_total_firm_value_million - bad_type_total_firm_value_million)
        / pooling_total_firm_value_million;
    let bad_type_mimicry_deterrence_slack_million =
        bad_type_convertible_expected_distress_cost_million - bad_type_mimicry_gain_million;
    let good_type_convertible_net_financing_advantage_million =
        good_type_seasoned_equity_adverse_selection_loss_million
            .min(good_type_straight_debt_expected_distress_cost_million)
            - good_type_convertible_expected_distress_cost_million;
    let minimum_stock_price_for_forced_conversion =
        spec.call_redemption_price / spec.conversion_ratio;
    let is_separating_convertible_equilibrium_feasible = bad_type_mimicry_deterrence_slack_million
        > 0.0
        && good_type_convertible_net_financing_advantage_million > 0.0;
    let report = SteinBackdoorEquitySignalingIssuanceReport {
        pooling_assets_in_place_value_million,
        good_type_true_total_firm_value_million,
        pooling_total_firm_value_million,
        seasoned_equity_ownership_share_demanded,
        good_type_seasoned_equity_adverse_selection_loss_million,
        good_type_straight_debt_expected_distress_cost_million,
        bad_type_straight_debt_expected_distress_cost_million,
        good_type_convertible_expected_distress_cost_million,
        bad_type_convertible_expected_distress_cost_million,
        bad_type_mimicry_deterrence_slack_million,
        good_type_convertible_net_financing_advantage_million,
        minimum_stock_price_for_forced_conversion,
        is_separating_convertible_equilibrium_feasible,
    };
    if [
        report.pooling_assets_in_place_value_million,
        report.good_type_true_total_firm_value_million,
        report.pooling_total_firm_value_million,
        report.seasoned_equity_ownership_share_demanded,
        report.good_type_seasoned_equity_adverse_selection_loss_million,
        report.good_type_straight_debt_expected_distress_cost_million,
        report.bad_type_straight_debt_expected_distress_cost_million,
        report.good_type_convertible_expected_distress_cost_million,
        report.bad_type_convertible_expected_distress_cost_million,
        report.bad_type_mimicry_deterrence_slack_million,
        report.good_type_convertible_net_financing_advantage_million,
        report.minimum_stock_price_for_forced_conversion,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.pooling_assets_in_place_value_million < f64::MIN_POSITIVE
        || report.good_type_true_total_firm_value_million < f64::MIN_POSITIVE
        || report.pooling_total_firm_value_million < f64::MIN_POSITIVE
        || report.seasoned_equity_ownership_share_demanded < f64::MIN_POSITIVE
        || report.minimum_stock_price_for_forced_conversion < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Real-option financing diagnostics, separate from the legacy milestone-growth model.
pub mod mayers_sequential_financing {
    use super::{InstrumentError, brc_log_price_ratio};
    use ql_math::norm_cdf;
    use serde::{Deserialize, Serialize};

    /// Sequential expansion financing with conversion-trigger agency mismatch.
    #[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
    pub struct MayersSequentialFinancingConvertibleSpec {
        pub initial_project_asset_value_million: f64,
        pub second_stage_expansion_capex_million: f64,
        pub second_stage_option_expiry_years: f64,
        pub project_asset_volatility: f64,
        pub risk_free_rate: f64,
        pub convertible_par_million: f64,
        pub conversion_ownership_share: f64,
        pub manager_overinvestment_private_benefit_million: f64,
        pub external_refinancing_issuance_cost_rate: f64,
        pub free_cash_flow_retention_million: f64,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
    pub struct MayersSequentialFinancingConvertibleReport {
        pub first_best_expansion_option_pv_million: f64,
        pub risk_neutral_expansion_success_probability: f64,
        pub risk_neutral_no_expansion_probability: f64,
        pub upfront_equity_overinvestment_agency_loss_million: f64,
        pub sequential_debt_refinancing_transaction_cost_pv_million: f64,
        pub convertible_conversion_threshold_asset_value_million: f64,
        pub convertible_residual_agency_mismatch_loss_million: f64,
        pub mayers_convertible_net_synergy_over_debt_roll_million: f64,
        pub mayers_convertible_net_synergy_over_upfront_equity_million: f64,
        pub is_convertible_optimal_sequential_instrument: bool,
    }

    pub fn evaluate_mayers_sequential_financing_convertible(
        spec: &MayersSequentialFinancingConvertibleSpec,
    ) -> Result<MayersSequentialFinancingConvertibleReport, InstrumentError> {
        let invalid = || {
            InstrumentError::InvalidInput(
                "Mayers sequential financing convertible inputs or results are invalid".into(),
            )
        };
        if [
            spec.initial_project_asset_value_million,
            spec.second_stage_expansion_capex_million,
            spec.second_stage_option_expiry_years,
            spec.project_asset_volatility,
            spec.risk_free_rate,
            spec.convertible_par_million,
            spec.conversion_ownership_share,
            spec.manager_overinvestment_private_benefit_million,
            spec.external_refinancing_issuance_cost_rate,
            spec.free_cash_flow_retention_million,
        ]
        .iter()
        .any(|value| !value.is_finite())
            || spec.initial_project_asset_value_million <= 0.0
            || spec.second_stage_expansion_capex_million <= 0.0
            || !(0.25..=15.0).contains(&spec.second_stage_option_expiry_years)
            || !(0.05..=1.50).contains(&spec.project_asset_volatility)
            || !(-0.02..=0.25).contains(&spec.risk_free_rate)
            || spec.convertible_par_million <= 0.0
            || !(0.05..=0.90).contains(&spec.conversion_ownership_share)
            || spec.manager_overinvestment_private_benefit_million < 0.0
            || !(0.0..=0.20).contains(&spec.external_refinancing_issuance_cost_rate)
            || spec.free_cash_flow_retention_million < 0.0
        {
            return Err(invalid());
        }

        let df = (-spec.risk_free_rate * spec.second_stage_option_expiry_years).exp();
        let pv_capex = spec.second_stage_expansion_capex_million * df;
        let v = spec.project_asset_volatility * spec.second_stage_option_expiry_years.sqrt();
        let d1 = (brc_log_price_ratio(spec.initial_project_asset_value_million, pv_capex)
            + 0.5 * v * v)
            / v;
        let d2 = d1 - v;
        let first_best_expansion_option_pv_million =
            spec.initial_project_asset_value_million * norm_cdf(d1) - pv_capex * norm_cdf(d2);
        let risk_neutral_expansion_success_probability = norm_cdf(d2);
        let risk_neutral_no_expansion_probability = norm_cdf(-d2);
        let upfront_equity_overinvestment_agency_loss_million = df
            * risk_neutral_no_expansion_probability
            * (spec.manager_overinvestment_private_benefit_million
                + 0.25 * spec.free_cash_flow_retention_million);
        let sequential_debt_refinancing_transaction_cost_pv_million = df
            * risk_neutral_expansion_success_probability
            * spec.external_refinancing_issuance_cost_rate
            * spec.second_stage_expansion_capex_million;
        let convertible_conversion_threshold_asset_value_million = (spec.convertible_par_million
            / spec.conversion_ownership_share
            - spec.free_cash_flow_retention_million)
            .max(0.01 * spec.second_stage_expansion_capex_million);
        let d2_conv = (brc_log_price_ratio(
            spec.initial_project_asset_value_million,
            convertible_conversion_threshold_asset_value_million * df,
        ) - 0.5 * v * v)
            / v;
        let p_conv = norm_cdf(d2_conv);
        let convertible_residual_agency_mismatch_loss_million = df
            * (p_conv - risk_neutral_expansion_success_probability).abs()
            * (spec.manager_overinvestment_private_benefit_million
                + spec.external_refinancing_issuance_cost_rate
                    * spec.second_stage_expansion_capex_million);
        let mayers_convertible_net_synergy_over_debt_roll_million =
            sequential_debt_refinancing_transaction_cost_pv_million
                - convertible_residual_agency_mismatch_loss_million;
        let mayers_convertible_net_synergy_over_upfront_equity_million =
            upfront_equity_overinvestment_agency_loss_million
                - convertible_residual_agency_mismatch_loss_million;
        let is_convertible_optimal_sequential_instrument =
            mayers_convertible_net_synergy_over_debt_roll_million > 0.0
                && mayers_convertible_net_synergy_over_upfront_equity_million > 0.0;
        let report = MayersSequentialFinancingConvertibleReport {
            first_best_expansion_option_pv_million,
            risk_neutral_expansion_success_probability,
            risk_neutral_no_expansion_probability,
            upfront_equity_overinvestment_agency_loss_million,
            sequential_debt_refinancing_transaction_cost_pv_million,
            convertible_conversion_threshold_asset_value_million,
            convertible_residual_agency_mismatch_loss_million,
            mayers_convertible_net_synergy_over_debt_roll_million,
            mayers_convertible_net_synergy_over_upfront_equity_million,
            is_convertible_optimal_sequential_instrument,
        };
        if [
            report.first_best_expansion_option_pv_million,
            report.risk_neutral_expansion_success_probability,
            report.risk_neutral_no_expansion_probability,
            report.upfront_equity_overinvestment_agency_loss_million,
            report.sequential_debt_refinancing_transaction_cost_pv_million,
            report.convertible_conversion_threshold_asset_value_million,
            report.convertible_residual_agency_mismatch_loss_million,
            report.mayers_convertible_net_synergy_over_debt_roll_million,
            report.mayers_convertible_net_synergy_over_upfront_equity_million,
        ]
        .iter()
        .any(|value| !value.is_finite())
            || report.first_best_expansion_option_pv_million < f64::MIN_POSITIVE
            || report.risk_neutral_expansion_success_probability < f64::MIN_POSITIVE
            || report.risk_neutral_no_expansion_probability < f64::MIN_POSITIVE
            || report.convertible_conversion_threshold_asset_value_million < f64::MIN_POSITIVE
        {
            return Err(invalid());
        }
        Ok(report)
    }
}

pub use mayers_sequential_financing::{
    MayersSequentialFinancingConvertibleReport as MayersSequentialFinancingRealOptionConvertibleReport,
    MayersSequentialFinancingConvertibleSpec as MayersSequentialFinancingRealOptionConvertibleSpec,
    evaluate_mayers_sequential_financing_convertible,
};

/// Supplied issuance-allocation and short-hedging price-impact assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChoiGetmanskyConvertibleArbitrageIssuanceImpactSpec {
    pub issue_par_amount_million: f64,
    pub arbitrage_fund_allotment_share: f64,
    pub initial_conversion_ratio: f64,
    pub pre_announcement_spot_price: f64,
    pub initial_equity_delta: f64,
    pub average_daily_equity_volume_million_shares: f64,
    pub hedging_execution_window_days: usize,
    pub kyle_temporary_impact_lambda_bps_per_adv: f64,
    pub adverse_selection_permanent_impact_bps: f64,
    pub post_issuance_liquidity_turnover_uplift_ratio: f64,
    pub offering_underpricing_discount_pct: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChoiGetmanskyConvertibleArbitrageIssuanceImpactReport {
    pub total_underlying_conversion_shares_million: f64,
    pub arbitrage_initial_short_hedge_shares_million: f64,
    pub daily_short_hedging_adv_fraction: f64,
    pub temporary_hedging_price_pressure_pct: f64,
    pub permanent_information_price_drop_pct: f64,
    pub announcement_total_cumulative_abnormal_return_pct: f64,
    pub offering_date_depressed_spot_price: f64,
    pub post_hedging_rebound_equilibrium_spot_price: f64,
    pub arbitrageur_underpricing_plus_rebound_capture_million: f64,
    pub net_issuer_effective_all_in_issuance_cost_pct: f64,
    pub is_liquidity_provision_dominating_price_impact: bool,
}

/// Decompose temporary hedging pressure and permanent information effects.
/// This deterministic scenario is not a calibrated empirical issuance forecast.
pub fn evaluate_choi_getmansky_convertible_issuance_arbitrage_impact(
    spec: &ChoiGetmanskyConvertibleArbitrageIssuanceImpactSpec,
) -> Result<ChoiGetmanskyConvertibleArbitrageIssuanceImpactReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid convertible issuance arbitrage impact inputs or results".into(),
        )
    };
    if [
        spec.issue_par_amount_million,
        spec.arbitrage_fund_allotment_share,
        spec.initial_conversion_ratio,
        spec.pre_announcement_spot_price,
        spec.initial_equity_delta,
        spec.average_daily_equity_volume_million_shares,
        spec.kyle_temporary_impact_lambda_bps_per_adv,
        spec.adverse_selection_permanent_impact_bps,
        spec.post_issuance_liquidity_turnover_uplift_ratio,
        spec.offering_underpricing_discount_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.issue_par_amount_million <= 0.0
        || !(0.05..=0.95).contains(&spec.arbitrage_fund_allotment_share)
        || spec.initial_conversion_ratio <= 0.0
        || spec.pre_announcement_spot_price <= 0.0
        || !(0.05..=1.0).contains(&spec.initial_equity_delta)
        || spec.average_daily_equity_volume_million_shares <= 0.0
        || !(1..=30).contains(&spec.hedging_execution_window_days)
        || !(0.0..=500.0).contains(&spec.kyle_temporary_impact_lambda_bps_per_adv)
        || !(0.0..=1000.0).contains(&spec.adverse_selection_permanent_impact_bps)
        || !(0.0..=2.0).contains(&spec.post_issuance_liquidity_turnover_uplift_ratio)
        || !(0.0..=0.20).contains(&spec.offering_underpricing_discount_pct)
    {
        return Err(invalid());
    }
    let total_underlying_conversion_shares_million =
        (spec.issue_par_amount_million / 100.0) * spec.initial_conversion_ratio;
    let arbitrage_initial_short_hedge_shares_million = spec.arbitrage_fund_allotment_share
        * spec.initial_equity_delta
        * total_underlying_conversion_shares_million;
    let daily_short_hedging_adv_fraction = arbitrage_initial_short_hedge_shares_million
        / ((spec.hedging_execution_window_days as f64)
            * spec.average_daily_equity_volume_million_shares);
    let temporary_hedging_price_pressure_pct =
        1e-4 * spec.kyle_temporary_impact_lambda_bps_per_adv * daily_short_hedging_adv_fraction;
    let permanent_information_price_drop_pct = 1e-4
        * spec.adverse_selection_permanent_impact_bps
        * (1.0 - 0.5 * spec.arbitrage_fund_allotment_share);
    let announcement_total_cumulative_abnormal_return_pct =
        -(temporary_hedging_price_pressure_pct + permanent_information_price_drop_pct);
    let offering_date_depressed_spot_price = spec.pre_announcement_spot_price
        * (-temporary_hedging_price_pressure_pct - permanent_information_price_drop_pct).exp();
    let post_hedging_rebound_equilibrium_spot_price = spec.pre_announcement_spot_price
        * (-permanent_information_price_drop_pct
            + 0.01 * spec.post_issuance_liquidity_turnover_uplift_ratio)
            .exp();
    let arbitrageur_underpricing_plus_rebound_capture_million = spec.issue_par_amount_million
        * spec.arbitrage_fund_allotment_share
        * spec.offering_underpricing_discount_pct
        + 0.5
            * arbitrage_initial_short_hedge_shares_million
            * (post_hedging_rebound_equilibrium_spot_price - offering_date_depressed_spot_price)
                .max(0.0);
    let net_issuer_effective_all_in_issuance_cost_pct = spec.offering_underpricing_discount_pct
        + permanent_information_price_drop_pct
        + 0.5 * temporary_hedging_price_pressure_pct;
    let is_liquidity_provision_dominating_price_impact = temporary_hedging_price_pressure_pct
        > permanent_information_price_drop_pct
        && post_hedging_rebound_equilibrium_spot_price > offering_date_depressed_spot_price;
    let report = ChoiGetmanskyConvertibleArbitrageIssuanceImpactReport {
        total_underlying_conversion_shares_million,
        arbitrage_initial_short_hedge_shares_million,
        daily_short_hedging_adv_fraction,
        temporary_hedging_price_pressure_pct,
        permanent_information_price_drop_pct,
        announcement_total_cumulative_abnormal_return_pct,
        offering_date_depressed_spot_price,
        post_hedging_rebound_equilibrium_spot_price,
        arbitrageur_underpricing_plus_rebound_capture_million,
        net_issuer_effective_all_in_issuance_cost_pct,
        is_liquidity_provision_dominating_price_impact,
    };
    if [
        report.total_underlying_conversion_shares_million,
        report.arbitrage_initial_short_hedge_shares_million,
        report.daily_short_hedging_adv_fraction,
        report.temporary_hedging_price_pressure_pct,
        report.permanent_information_price_drop_pct,
        report.announcement_total_cumulative_abnormal_return_pct,
        report.offering_date_depressed_spot_price,
        report.post_hedging_rebound_equilibrium_spot_price,
        report.arbitrageur_underpricing_plus_rebound_capture_million,
        report.net_issuer_effective_all_in_issuance_cost_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.total_underlying_conversion_shares_million < f64::MIN_POSITIVE
        || report.arbitrage_initial_short_hedge_shares_million < f64::MIN_POSITIVE
        || report.offering_date_depressed_spot_price < f64::MIN_POSITIVE
        || report.post_hedging_rebound_equilibrium_spot_price < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied equity-credit baskets and financing costs, not an agency rating rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerRatingAgencyEquityCreditConvertibleSpec {
    pub pre_issue_debt_million: f64,
    pub pre_issue_book_equity_million: f64,
    pub pre_issue_ebitda_million: f64,
    pub hybrid_issue_notional_million: f64,
    pub mandatory_conversion_horizon_years: f64,
    pub is_mandatory_convertible: bool,
    pub has_deferrable_non_cumulative_coupons: bool,
    pub nominal_coupon_rate: f64,
    pub tax_deductible_coupon_fraction: f64,
    pub corporate_tax_rate: f64,
    pub straight_debt_pre_tax_yield: f64,
    pub cost_of_common_equity: f64,
    pub max_rating_grade_adjusted_leverage_multiple: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DeSpiegeleerRatingAgencyEquityCreditConvertibleReport {
    pub assigned_equity_credit_weight: f64,
    pub rating_agency_effective_debt_add_million: f64,
    pub rating_agency_effective_equity_add_million: f64,
    pub straight_debt_post_issue_leverage_multiple: f64,
    pub hybrid_adjusted_post_issue_leverage_multiple: f64,
    pub leverage_headroom_vs_downgrade_trigger: f64,
    pub after_tax_hybrid_cash_financing_cost_rate: f64,
    pub blended_economic_capital_cost_rate: f64,
    pub annual_wacc_savings_vs_common_equity_million: f64,
    pub preserves_investment_grade_leverage_ceiling: bool,
}

pub fn evaluate_rating_agency_equity_credit_and_hybrid_wacc(
    spec: &DeSpiegeleerRatingAgencyEquityCreditConvertibleSpec,
) -> Result<DeSpiegeleerRatingAgencyEquityCreditConvertibleReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid rating-agency equity-credit and hybrid capital-cost inputs or results".into(),
        )
    };
    if [
        spec.pre_issue_debt_million,
        spec.pre_issue_book_equity_million,
        spec.pre_issue_ebitda_million,
        spec.hybrid_issue_notional_million,
        spec.mandatory_conversion_horizon_years,
        spec.nominal_coupon_rate,
        spec.tax_deductible_coupon_fraction,
        spec.corporate_tax_rate,
        spec.straight_debt_pre_tax_yield,
        spec.cost_of_common_equity,
        spec.max_rating_grade_adjusted_leverage_multiple,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.pre_issue_debt_million < 0.0
        || spec.pre_issue_book_equity_million <= 0.0
        || spec.pre_issue_ebitda_million <= 0.0
        || spec.hybrid_issue_notional_million <= 0.0
        || !(0.5..=60.0).contains(&spec.mandatory_conversion_horizon_years)
        || !(0.0..=0.25).contains(&spec.nominal_coupon_rate)
        || !(0.0..=1.0).contains(&spec.tax_deductible_coupon_fraction)
        || !(0.0..=0.50).contains(&spec.corporate_tax_rate)
        || !(0.005..=0.25).contains(&spec.straight_debt_pre_tax_yield)
        || !(0.02..=0.35).contains(&spec.cost_of_common_equity)
        || spec.cost_of_common_equity <= spec.straight_debt_pre_tax_yield
        || !(1.0..=10.0).contains(&spec.max_rating_grade_adjusted_leverage_multiple)
    {
        return Err(invalid());
    }
    let assigned_equity_credit_weight = if spec.is_mandatory_convertible {
        if spec.mandatory_conversion_horizon_years <= 3.0 {
            1.0
        } else if spec.mandatory_conversion_horizon_years <= 5.0 {
            0.75
        } else {
            0.50
        }
    } else if spec.has_deferrable_non_cumulative_coupons {
        if spec.mandatory_conversion_horizon_years >= 20.0 {
            0.50
        } else {
            0.25
        }
    } else {
        0.0
    };
    let rating_agency_effective_debt_add_million =
        (1.0 - assigned_equity_credit_weight) * spec.hybrid_issue_notional_million;
    let rating_agency_effective_equity_add_million =
        assigned_equity_credit_weight * spec.hybrid_issue_notional_million;
    let straight_debt_post_issue_leverage_multiple = (spec.pre_issue_debt_million
        + spec.hybrid_issue_notional_million)
        / spec.pre_issue_ebitda_million;
    let hybrid_adjusted_post_issue_leverage_multiple = (spec.pre_issue_debt_million
        + rating_agency_effective_debt_add_million)
        / spec.pre_issue_ebitda_million;
    let leverage_headroom_vs_downgrade_trigger = spec.max_rating_grade_adjusted_leverage_multiple
        - hybrid_adjusted_post_issue_leverage_multiple;
    let after_tax_hybrid_cash_financing_cost_rate = spec.nominal_coupon_rate
        * (1.0 - spec.tax_deductible_coupon_fraction * spec.corporate_tax_rate);
    let blended_economic_capital_cost_rate = (1.0 - assigned_equity_credit_weight)
        * spec.straight_debt_pre_tax_yield
        * (1.0 - spec.corporate_tax_rate)
        + assigned_equity_credit_weight * after_tax_hybrid_cash_financing_cost_rate;
    let annual_wacc_savings_vs_common_equity_million = spec.hybrid_issue_notional_million
        * assigned_equity_credit_weight
        * (spec.cost_of_common_equity - after_tax_hybrid_cash_financing_cost_rate);
    let preserves_investment_grade_leverage_ceiling = hybrid_adjusted_post_issue_leverage_multiple
        <= spec.max_rating_grade_adjusted_leverage_multiple;
    let report = DeSpiegeleerRatingAgencyEquityCreditConvertibleReport {
        assigned_equity_credit_weight,
        rating_agency_effective_debt_add_million,
        rating_agency_effective_equity_add_million,
        straight_debt_post_issue_leverage_multiple,
        hybrid_adjusted_post_issue_leverage_multiple,
        leverage_headroom_vs_downgrade_trigger,
        after_tax_hybrid_cash_financing_cost_rate,
        blended_economic_capital_cost_rate,
        annual_wacc_savings_vs_common_equity_million,
        preserves_investment_grade_leverage_ceiling,
    };
    if [
        report.assigned_equity_credit_weight,
        report.rating_agency_effective_debt_add_million,
        report.rating_agency_effective_equity_add_million,
        report.straight_debt_post_issue_leverage_multiple,
        report.hybrid_adjusted_post_issue_leverage_multiple,
        report.leverage_headroom_vs_downgrade_trigger,
        report.after_tax_hybrid_cash_financing_cost_rate,
        report.blended_economic_capital_cost_rate,
        report.annual_wacc_savings_vs_common_equity_million,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.straight_debt_post_issue_leverage_multiple < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Dividend-ratchet and call-delay diagnostics with risky-floor-plus-call values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GrundyVerwijmerenDividendProtectedCallDelaySpec {
    pub par_value: f64,
    pub initial_conversion_ratio: f64,
    pub spot_price: f64,
    pub coupon_rate: f64,
    pub stock_dividend_yield: f64,
    pub dividend_protection_threshold_yield: f64,
    pub has_full_dividend_conversion_ratchet: bool,
    pub call_trigger_price_per_100: f64,
    pub remaining_maturity_years: f64,
    pub risk_free_rate: f64,
    pub credit_spread: f64,
    pub equity_volatility: f64,
    pub corporate_tax_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GrundyVerwijmerenDividendProtectedCallDelayReport {
    pub unprotected_excess_dividend_yield: f64,
    pub dividend_ratchet_adjusted_conversion_ratio: f64,
    pub effective_conversion_parity: f64,
    pub unprotected_voluntary_conversion_threshold_parity: f64,
    pub annual_after_tax_coupon_minus_unprotected_dividend: f64,
    pub issuer_optimal_call_delay_cushion_pct: f64,
    pub effective_issuer_call_trigger_parity: f64,
    pub straight_bond_floor: f64,
    pub unprotected_convertible_fair_value: f64,
    pub dividend_protected_convertible_fair_value: f64,
    pub dividend_protection_holder_value_uplift: f64,
    pub eliminates_dividend_induced_call_delay: bool,
}

/// Evaluate the supplied closed-form dividend-protection scenario, not an
/// optimal-stopping model. The call trigger is in the same units as par value.
pub fn evaluate_grundy_verwijmeren_dividend_protected_call_delay(
    spec: &GrundyVerwijmerenDividendProtectedCallDelaySpec,
) -> Result<GrundyVerwijmerenDividendProtectedCallDelayReport, InstrumentError> {
    let invalid = || {
        InstrumentError::InvalidInput(
            "invalid Grundy-Verwijmeren dividend-protected call-delay inputs or result".into(),
        )
    };
    if [
        spec.par_value,
        spec.initial_conversion_ratio,
        spec.spot_price,
        spec.coupon_rate,
        spec.stock_dividend_yield,
        spec.dividend_protection_threshold_yield,
        spec.call_trigger_price_per_100,
        spec.remaining_maturity_years,
        spec.risk_free_rate,
        spec.credit_spread,
        spec.equity_volatility,
        spec.corporate_tax_rate,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.par_value <= 0.0
        || spec.initial_conversion_ratio <= 0.0
        || spec.spot_price <= 0.0
        || !(0.0..=0.25).contains(&spec.coupon_rate)
        || !(0.001..=0.25).contains(&spec.stock_dividend_yield)
        || !(0.0..=0.25).contains(&spec.dividend_protection_threshold_yield)
        || spec.dividend_protection_threshold_yield > spec.stock_dividend_yield
        || spec.call_trigger_price_per_100 < spec.par_value
        || spec.call_trigger_price_per_100 > 2.5 * spec.par_value
        || !(0.25..=30.0).contains(&spec.remaining_maturity_years)
        || !(-0.02..=0.25).contains(&spec.risk_free_rate)
        || !(0.0005..=0.30).contains(&spec.credit_spread)
        || !(0.05..=1.50).contains(&spec.equity_volatility)
        || !(0.0..=0.50).contains(&spec.corporate_tax_rate)
    {
        return Err(invalid());
    }
    let unprotected_excess_dividend_yield = if spec.has_full_dividend_conversion_ratchet {
        spec.dividend_protection_threshold_yield
    } else {
        spec.stock_dividend_yield
    };
    let q_prot = (spec.stock_dividend_yield - unprotected_excess_dividend_yield).max(0.0);
    let dividend_ratchet_adjusted_conversion_ratio =
        spec.initial_conversion_ratio * (q_prot * spec.remaining_maturity_years).exp();
    let effective_conversion_parity = dividend_ratchet_adjusted_conversion_ratio * spec.spot_price;
    let unprotected_voluntary_conversion_threshold_parity =
        spec.par_value * spec.coupon_rate / spec.stock_dividend_yield;
    let annual_after_tax_coupon_minus_unprotected_dividend =
        spec.par_value * spec.coupon_rate * (1.0 - spec.corporate_tax_rate)
            - unprotected_excess_dividend_yield * spec.call_trigger_price_per_100;
    let issuer_optimal_call_delay_cushion_pct = if spec.has_full_dividend_conversion_ratchet
        && annual_after_tax_coupon_minus_unprotected_dividend > 0.0
    {
        0.0
    } else {
        ((unprotected_voluntary_conversion_threshold_parity - spec.call_trigger_price_per_100)
            / spec.call_trigger_price_per_100)
            .clamp(0.0, 1.0)
    };
    let effective_issuer_call_trigger_parity =
        spec.call_trigger_price_per_100 * (1.0 + issuer_optimal_call_delay_cushion_pct);
    let y_risky = spec.risk_free_rate + spec.credit_spread;
    let annuity = cont_annuity(y_risky, spec.remaining_maturity_years);
    let straight_bond_floor = spec.par_value * spec.coupon_rate * annuity
        + spec.par_value * (-y_risky * spec.remaining_maturity_years).exp();
    let k_floor_unprot = straight_bond_floor
        * (spec.risk_free_rate * spec.remaining_maturity_years).exp()
        / spec.initial_conversion_ratio;
    let k_floor_prot = straight_bond_floor
        * (spec.risk_free_rate * spec.remaining_maturity_years).exp()
        / dividend_ratchet_adjusted_conversion_ratio;
    let unprotected_convertible_fair_value = straight_bond_floor
        + spec.initial_conversion_ratio
            * de_spiegeleer_bsm_call(
                spec.spot_price,
                k_floor_unprot,
                spec.stock_dividend_yield,
                spec.remaining_maturity_years,
                spec.risk_free_rate,
                spec.equity_volatility,
            );
    let dividend_protected_convertible_fair_value = straight_bond_floor
        + dividend_ratchet_adjusted_conversion_ratio
            * de_spiegeleer_bsm_call(
                spec.spot_price,
                k_floor_prot,
                unprotected_excess_dividend_yield,
                spec.remaining_maturity_years,
                spec.risk_free_rate,
                spec.equity_volatility,
            );
    let dividend_protection_holder_value_uplift =
        (dividend_protected_convertible_fair_value - unprotected_convertible_fair_value).max(0.0);
    let eliminates_dividend_induced_call_delay = issuer_optimal_call_delay_cushion_pct == 0.0;
    let report = GrundyVerwijmerenDividendProtectedCallDelayReport {
        unprotected_excess_dividend_yield,
        dividend_ratchet_adjusted_conversion_ratio,
        effective_conversion_parity,
        unprotected_voluntary_conversion_threshold_parity,
        annual_after_tax_coupon_minus_unprotected_dividend,
        issuer_optimal_call_delay_cushion_pct,
        effective_issuer_call_trigger_parity,
        straight_bond_floor,
        unprotected_convertible_fair_value,
        dividend_protected_convertible_fair_value,
        dividend_protection_holder_value_uplift,
        eliminates_dividend_induced_call_delay,
    };
    if [
        report.unprotected_excess_dividend_yield,
        report.dividend_ratchet_adjusted_conversion_ratio,
        report.effective_conversion_parity,
        report.unprotected_voluntary_conversion_threshold_parity,
        report.annual_after_tax_coupon_minus_unprotected_dividend,
        report.issuer_optimal_call_delay_cushion_pct,
        report.effective_issuer_call_trigger_parity,
        report.straight_bond_floor,
        report.unprotected_convertible_fair_value,
        report.dividend_protected_convertible_fair_value,
        report.dividend_protection_holder_value_uplift,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || report.dividend_ratchet_adjusted_conversion_ratio < f64::MIN_POSITIVE
        || report.effective_conversion_parity < f64::MIN_POSITIVE
        || report.effective_issuer_call_trigger_parity < f64::MIN_POSITIVE
        || report.straight_bond_floor < f64::MIN_POSITIVE
        || report.unprotected_convertible_fair_value < f64::MIN_POSITIVE
        || report.dividend_protected_convertible_fair_value < f64::MIN_POSITIVE
    {
        return Err(invalid());
    }
    Ok(report)
}
