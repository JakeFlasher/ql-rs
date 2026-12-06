//! Delisting early warning, Nine Measures and par-delisting exits, maturity T-3 settlement, and BSE/NEEQ transfer-board custodial analytics.

use super::super::common::all_finite;
use super::super::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDelistingCreditDistressWarningSpec {
    pub current_stock_price_yuan: f64,
    pub consecutive_days_below_one_yuan: usize,
    pub current_conversion_price_yuan: f64,
    pub audited_bps_floor_yuan: f64,
    pub cb_market_price_per_100: f64,
    pub maturity_redemption_price_per_100: f64,
    pub remaining_maturity_years: f64,
    pub unencumbered_liquidation_assets_million_yuan: f64,
    pub total_pari_passu_debt_million_yuan: f64,
    pub bankruptcy_legal_and_time_discount_ratio: f64,
    pub estimated_delisting_or_default_probability: f64,
}

impl CbDelistingCreditDistressWarningSpec {
    /// Derive price and maturity fields without replacing the existing recovery scenarios.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        consecutive_days_below_one_yuan: usize,
        audited_bps_floor_yuan: f64,
        maturity_redemption_price_per_100: f64,
        unencumbered_liquidation_assets_million_yuan: f64,
        total_pari_passu_debt_million_yuan: f64,
        bankruptcy_legal_and_time_discount_ratio: f64,
        estimated_delisting_or_default_probability: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let current_stock_price_yuan = ctx.market.spot.clamp(0.06, 10.0);
        let current_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(0.51, 500.0);
        let cb_market_price_per_100 = bridge.effective_dirty_price_per_100.clamp(15.01, 130.0);
        let remaining_maturity_years = bridge.remaining_maturity_years.clamp(0.06, 6.0);
        Ok(Self {
            current_stock_price_yuan,
            consecutive_days_below_one_yuan,
            current_conversion_price_yuan,
            audited_bps_floor_yuan,
            cb_market_price_per_100,
            maturity_redemption_price_per_100,
            remaining_maturity_years,
            unencumbered_liquidation_assets_million_yuan,
            total_pari_passu_debt_million_yuan,
            bankruptcy_legal_and_time_discount_ratio,
            estimated_delisting_or_default_probability,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDelistingCreditDistressWarningReport {
    pub remaining_trading_days_before_par_delisting_lock: usize,
    pub required_daily_rebound_rate_to_reclaim_one_yuan: f64,
    pub maximum_parity_achievable_at_bps_floor_100: f64,
    pub is_downward_reset_blocked_from_restoring_par: bool,
    pub estimated_default_recovery_per_100: f64,
    pub probability_weighted_expected_payoff_per_100: f64,
    pub market_implied_default_probability: f64,
    pub distressed_annualized_ytm_rate: f64,
    pub distress_alert_severity_code: u8,
}

pub fn evaluate_cb_delisting_and_credit_distress_early_warning(
    spec: &CbDelistingCreditDistressWarningSpec,
) -> Result<CbDelistingCreditDistressWarningReport, crate::errors::CcbError> {
    let finite_inputs = [
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.audited_bps_floor_yuan,
        spec.cb_market_price_per_100,
        spec.maturity_redemption_price_per_100,
        spec.remaining_maturity_years,
        spec.unencumbered_liquidation_assets_million_yuan,
        spec.total_pari_passu_debt_million_yuan,
        spec.bankruptcy_legal_and_time_discount_ratio,
        spec.estimated_delisting_or_default_probability,
    ];
    if !all_finite(&finite_inputs)
        || spec.current_stock_price_yuan <= 0.05
        || spec.current_stock_price_yuan > 10.0
        || spec.consecutive_days_below_one_yuan > 19
        || spec.current_conversion_price_yuan <= 0.5
        || spec.current_conversion_price_yuan > 500.0
        || !(1.0..=200.0).contains(&spec.audited_bps_floor_yuan)
        || spec.cb_market_price_per_100 <= 15.0
        || spec.cb_market_price_per_100 > 130.0
        || !(100.0..=130.0).contains(&spec.maturity_redemption_price_per_100)
        || spec.remaining_maturity_years <= 0.05
        || spec.remaining_maturity_years > 6.0
        || !(0.0..=200_000.0).contains(&spec.unencumbered_liquidation_assets_million_yuan)
        || spec.total_pari_passu_debt_million_yuan <= 1.0
        || spec.total_pari_passu_debt_million_yuan > 500_000.0
        || !(0.0..=0.80).contains(&spec.bankruptcy_legal_and_time_discount_ratio)
        || !(0.0..=1.0).contains(&spec.estimated_delisting_or_default_probability)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB delisting and credit-distress inputs are outside the finite domain".into(),
        ));
    }

    let remaining_trading_days_before_par_delisting_lock =
        20 - spec.consecutive_days_below_one_yuan;
    let required_daily_rebound_rate_to_reclaim_one_yuan = if spec.current_stock_price_yuan >= 1.0 {
        0.0
    } else {
        (1.0 / spec.current_stock_price_yuan)
            .powf(1.0 / remaining_trading_days_before_par_delisting_lock as f64)
            - 1.0
    };
    let effective_reset_floor = spec.audited_bps_floor_yuan.max(1.0);
    let maximum_parity_achievable_at_bps_floor_100 =
        100.0 * spec.current_stock_price_yuan / effective_reset_floor;
    let is_downward_reset_blocked_from_restoring_par =
        maximum_parity_achievable_at_bps_floor_100 < 100.0;
    let raw_coverage = (spec.unencumbered_liquidation_assets_million_yuan
        / spec.total_pari_passu_debt_million_yuan)
        .clamp(0.0, 1.0);
    let estimated_default_recovery_per_100 =
        100.0 * raw_coverage * (1.0 - spec.bankruptcy_legal_and_time_discount_ratio);
    let probability_weighted_expected_payoff_per_100 = (1.0
        - spec.estimated_delisting_or_default_probability)
        * spec.maturity_redemption_price_per_100
        + spec.estimated_delisting_or_default_probability * estimated_default_recovery_per_100;
    let denom =
        (spec.maturity_redemption_price_per_100 - estimated_default_recovery_per_100).max(1.0);
    let market_implied_default_probability =
        ((spec.maturity_redemption_price_per_100 - spec.cb_market_price_per_100) / denom)
            .clamp(0.0, 1.0);
    let distressed_annualized_ytm_rate = (spec.maturity_redemption_price_per_100
        / spec.cb_market_price_per_100)
        .powf(1.0 / spec.remaining_maturity_years)
        - 1.0;
    let distress_alert_severity_code =
        if spec.current_stock_price_yuan < 1.0 && spec.consecutive_days_below_one_yuan >= 10 {
            3
        } else if spec.current_stock_price_yuan < 1.5 || spec.cb_market_price_per_100 < 80.0 {
            2
        } else {
            1
        };

    let report = CbDelistingCreditDistressWarningReport {
        remaining_trading_days_before_par_delisting_lock,
        required_daily_rebound_rate_to_reclaim_one_yuan,
        maximum_parity_achievable_at_bps_floor_100,
        is_downward_reset_blocked_from_restoring_par,
        estimated_default_recovery_per_100,
        probability_weighted_expected_payoff_per_100,
        market_implied_default_probability,
        distressed_annualized_ytm_rate,
        distress_alert_severity_code,
    };
    let report_values = [
        report.required_daily_rebound_rate_to_reclaim_one_yuan,
        report.maximum_parity_achievable_at_bps_floor_100,
        report.estimated_default_recovery_per_100,
        report.probability_weighted_expected_payoff_per_100,
        report.market_implied_default_probability,
        report.distressed_annualized_ytm_rate,
    ];
    if !all_finite(&report_values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB delisting and credit-distress result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNineMeasuresDelistingAndNeeqTransferSpec {
    pub is_trading_class_par_or_mcap_delisting: bool,
    pub pre_delisting_cb_price_yuan: f64,
    pub consolidation_period_daily_haircut_rate: f64,
    pub neeq_illiquidity_discount_rate: f64,
    pub issuer_senior_unsecured_recovery_rate: f64,
    pub guarantor_or_collateral_supplement_rate: f64,
    pub court_enforcement_years: f64,
    pub distressed_discount_rate: f64,
}

impl CbNineMeasuresDelistingAndNeeqTransferSpec {
    /// Bind the bridge price to the existing delisting and recovery scenario.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        is_trading_class_par_or_mcap_delisting: bool,
        consolidation_period_daily_haircut_rate: f64,
        neeq_illiquidity_discount_rate: f64,
        issuer_senior_unsecured_recovery_rate: f64,
        guarantor_or_collateral_supplement_rate: f64,
        court_enforcement_years: f64,
        distressed_discount_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            is_trading_class_par_or_mcap_delisting,
            pre_delisting_cb_price_yuan: bridge.effective_dirty_price_per_100.clamp(15.0, 150.0),
            consolidation_period_daily_haircut_rate,
            neeq_illiquidity_discount_rate,
            issuer_senior_unsecured_recovery_rate,
            guarantor_or_collateral_supplement_rate,
            court_enforcement_years,
            distressed_discount_rate,
        };
        let _ = evaluate_cb_nine_measures_delisting_and_neeq_transfer_recovery(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNineMeasuresDelistingAndNeeqTransferReport {
    pub consolidation_trading_days_available: usize,
    pub expected_consolidation_exit_price_yuan: f64,
    pub total_claim_recovery_rate_with_enhancement: f64,
    pub discounted_court_recovery_present_value_yuan: f64,
    pub neeq_secondary_clearing_price_yuan: f64,
    pub hold_to_resolution_vs_neeq_sale_advantage_yuan: f64,
    pub skips_consolidation_period_directly_to_neeq: bool,
}

pub fn evaluate_cb_nine_measures_delisting_and_neeq_transfer_recovery(
    spec: &CbNineMeasuresDelistingAndNeeqTransferSpec,
) -> Result<CbNineMeasuresDelistingAndNeeqTransferReport, crate::errors::CcbError> {
    let valid = spec.pre_delisting_cb_price_yuan.is_finite()
        && (15.0..=150.0).contains(&spec.pre_delisting_cb_price_yuan)
        && spec.consolidation_period_daily_haircut_rate.is_finite()
        && (0.005..=0.15).contains(&spec.consolidation_period_daily_haircut_rate)
        && spec.neeq_illiquidity_discount_rate.is_finite()
        && (0.05..=0.70).contains(&spec.neeq_illiquidity_discount_rate)
        && spec.issuer_senior_unsecured_recovery_rate.is_finite()
        && (0.0..=1.0).contains(&spec.issuer_senior_unsecured_recovery_rate)
        && spec.guarantor_or_collateral_supplement_rate.is_finite()
        && (0.0..=1.0).contains(&spec.guarantor_or_collateral_supplement_rate)
        && spec.court_enforcement_years.is_finite()
        && (0.25..=6.0).contains(&spec.court_enforcement_years)
        && spec.distressed_discount_rate.is_finite()
        && (0.03..=0.40).contains(&spec.distressed_discount_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid Nine Measures delisting and NEEQ transfer market data".into(),
        ));
    }

    let skips_consolidation_period_directly_to_neeq = spec.is_trading_class_par_or_mcap_delisting;
    let consolidation_trading_days_available = if skips_consolidation_period_directly_to_neeq {
        0
    } else {
        15
    };
    let expected_consolidation_exit_price_yuan = if skips_consolidation_period_directly_to_neeq {
        spec.pre_delisting_cb_price_yuan * (1.0 - spec.neeq_illiquidity_discount_rate)
    } else {
        spec.pre_delisting_cb_price_yuan
            * (1.0 - spec.consolidation_period_daily_haircut_rate).powi(5)
    };
    let total_claim_recovery_rate_with_enhancement = (spec.issuer_senior_unsecured_recovery_rate
        + spec.guarantor_or_collateral_supplement_rate)
        .clamp(0.0, 1.0);
    let discounted_court_recovery_present_value_yuan = 100.0
        * total_claim_recovery_rate_with_enhancement
        * (-spec.distressed_discount_rate * spec.court_enforcement_years).exp();
    let neeq_secondary_clearing_price_yuan =
        discounted_court_recovery_present_value_yuan * (1.0 - spec.neeq_illiquidity_discount_rate);
    let hold_to_resolution_vs_neeq_sale_advantage_yuan =
        discounted_court_recovery_present_value_yuan - neeq_secondary_clearing_price_yuan;
    let report = CbNineMeasuresDelistingAndNeeqTransferReport {
        consolidation_trading_days_available,
        expected_consolidation_exit_price_yuan,
        total_claim_recovery_rate_with_enhancement,
        discounted_court_recovery_present_value_yuan,
        neeq_secondary_clearing_price_yuan,
        hold_to_resolution_vs_neeq_sale_advantage_yuan,
        skips_consolidation_period_directly_to_neeq,
    };
    let numeric_fields = [
        report.expected_consolidation_exit_price_yuan,
        report.total_claim_recovery_rate_with_enhancement,
        report.discounted_court_recovery_present_value_yuan,
        report.neeq_secondary_clearing_price_yuan,
        report.hold_to_resolution_vs_neeq_sale_advantage_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "Nine Measures delisting and NEEQ transfer result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// One-yuan closing-price countdown and conversion-versus-recovery scenario.
/// The dirty quote is validated context, not a third exit alternative.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStockParDelistingCountdownAndConversionExitSpec {
    pub current_stock_price_yuan: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_price_yuan: f64,
    pub consecutive_sub_one_yuan_days: usize,
    pub stock_daily_limit_up_rate: f64,
    pub stock_annualized_volatility: f64,
    pub t1_converted_stock_exit_slippage_rate: f64,
    pub neeq_distressed_debt_present_value_per_100: f64,
}

impl CbStockParDelistingCountdownAndConversionExitSpec {
    /// Bridge bounded stock, dirty-price, conversion-price, and volatility inputs.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        consecutive_sub_one_yuan_days: usize,
        stock_daily_limit_up_rate: f64,
        t1_converted_stock_exit_slippage_rate: f64,
        neeq_distressed_debt_present_value_per_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let stock_annualized_volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.50, |surface| surface.flat_volatility.clamp(0.05, 2.0));
        let spec = Self {
            current_stock_price_yuan: ctx.market.spot.clamp(0.05, 2.0),
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100.clamp(10.0, 200.0),
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date)
                .clamp(1.0, 500.0),
            consecutive_sub_one_yuan_days,
            stock_daily_limit_up_rate,
            stock_annualized_volatility,
            t1_converted_stock_exit_slippage_rate,
            neeq_distressed_debt_present_value_per_100,
        };
        let _ = evaluate_cb_stock_par_delisting_countdown_and_conversion_exit(&spec)?;
        Ok(spec)
    }
}

/// Continuous-price escape bound and two-alternative pre-halt value comparison.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStockParDelistingCountdownAndConversionExitReport {
    pub remaining_trading_days_to_day20: usize,
    pub limit_up_escape_floor_stock_price_yuan: f64,
    pub max_reachable_stock_price_by_day20_yuan: f64,
    pub is_face_value_delisting_mathematically_locked: bool,
    pub is_agm_downward_reset_blocked_by_time_or_par: bool,
    pub risk_neutral_escape_above_par_probability: f64,
    pub current_conversion_parity_per_100: f64,
    pub net_emergency_conversion_exit_value_per_100: f64,
    pub optimal_pre_halt_exit_floor_per_100: f64,
    pub should_convert_and_sell_stock_before_halt: bool,
}

fn cb_stock_par_delisting_countdown_inputs_valid(
    spec: &CbStockParDelistingCountdownAndConversionExitSpec,
) -> bool {
    [
        spec.current_stock_price_yuan,
        spec.current_cb_dirty_price_per_100,
        spec.current_conversion_price_yuan,
        spec.stock_daily_limit_up_rate,
        spec.stock_annualized_volatility,
        spec.t1_converted_stock_exit_slippage_rate,
        spec.neeq_distressed_debt_present_value_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.05..=2.0).contains(&spec.current_stock_price_yuan)
        && (10.0..=200.0).contains(&spec.current_cb_dirty_price_per_100)
        && (1.0..=500.0).contains(&spec.current_conversion_price_yuan)
        && (1..=20).contains(&spec.consecutive_sub_one_yuan_days)
        && (0.05..=0.20).contains(&spec.stock_daily_limit_up_rate)
        && (0.05..=2.0).contains(&spec.stock_annualized_volatility)
        && (0.0..=0.30).contains(&spec.t1_converted_stock_exit_slippage_rate)
        && (0.0..=100.0).contains(&spec.neeq_distressed_debt_present_value_per_100)
}

/// Evaluate the specified capped-growth bound and zero-drift terminal-lognormal
/// probability proxy, not a first-passage probability or an execution guarantee.
/// Conversion timing, price ticks, suspensions, and recovery enforceability are
/// caller responsibilities; the value comparison remains defined on day twenty.
pub fn evaluate_cb_stock_par_delisting_countdown_and_conversion_exit(
    spec: &CbStockParDelistingCountdownAndConversionExitSpec,
) -> Result<CbStockParDelistingCountdownAndConversionExitReport, crate::errors::CcbError> {
    if !cb_stock_par_delisting_countdown_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB stock par delisting countdown input is invalid".into(),
        ));
    }
    let remaining_trading_days_to_day20 =
        20usize.saturating_sub(spec.consecutive_sub_one_yuan_days);
    let rem_f64 = remaining_trading_days_to_day20 as f64;
    let limit_up_escape_floor_stock_price_yuan =
        (1.0 + spec.stock_daily_limit_up_rate).powf(-rem_f64);
    let max_reachable_stock_price_by_day20_yuan =
        spec.current_stock_price_yuan * (1.0 + spec.stock_daily_limit_up_rate).powf(rem_f64);
    let is_face_value_delisting_mathematically_locked =
        max_reachable_stock_price_by_day20_yuan < 1.0 - 1e-12;
    let is_agm_downward_reset_blocked_by_time_or_par = remaining_trading_days_to_day20 < 11
        || spec.current_stock_price_yuan < 1.0
        || spec.current_conversion_price_yuan <= 1.0;
    let risk_neutral_escape_above_par_probability = if spec.current_stock_price_yuan >= 1.0 {
        1.0
    } else if is_face_value_delisting_mathematically_locked || remaining_trading_days_to_day20 == 0
    {
        0.0
    } else {
        let dt = rem_f64 / 242.0;
        let z_esc = (spec.current_stock_price_yuan.ln()
            - 0.5 * spec.stock_annualized_volatility * spec.stock_annualized_volatility * dt)
            / (spec.stock_annualized_volatility * dt.sqrt());
        ql_math::norm_cdf(z_esc).clamp(0.0, 1.0)
    };
    let current_conversion_parity_per_100 =
        (100.0 / spec.current_conversion_price_yuan) * spec.current_stock_price_yuan;
    let net_emergency_conversion_exit_value_per_100 =
        current_conversion_parity_per_100 * (1.0 - spec.t1_converted_stock_exit_slippage_rate);
    let optimal_pre_halt_exit_floor_per_100 = net_emergency_conversion_exit_value_per_100
        .max(spec.neeq_distressed_debt_present_value_per_100);
    let should_convert_and_sell_stock_before_halt = net_emergency_conversion_exit_value_per_100
        > spec.neeq_distressed_debt_present_value_per_100;
    let report = CbStockParDelistingCountdownAndConversionExitReport {
        remaining_trading_days_to_day20,
        limit_up_escape_floor_stock_price_yuan,
        max_reachable_stock_price_by_day20_yuan,
        is_face_value_delisting_mathematically_locked,
        is_agm_downward_reset_blocked_by_time_or_par,
        risk_neutral_escape_above_par_probability,
        current_conversion_parity_per_100,
        net_emergency_conversion_exit_value_per_100,
        optimal_pre_halt_exit_floor_per_100,
        should_convert_and_sell_stock_before_halt,
    };
    if [
        report.limit_up_escape_floor_stock_price_yuan,
        report.max_reachable_stock_price_by_day20_yuan,
        report.risk_neutral_escape_above_par_probability,
        report.current_conversion_parity_per_100,
        report.net_emergency_conversion_exit_value_per_100,
        report.optimal_pre_halt_exit_floor_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB stock par delisting countdown result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Post-call residual-float scenario with a supplied trading-halt lead and redline.
/// This is an endpoint screen, not an exchange calendar or a legal eligibility engine.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingSpec {
    pub pre_call_notice_outstanding_par_yuan: f64,
    pub statutory_min_float_delisting_threshold_yuan: f64,
    pub spot_price: f64,
    pub conversion_price: f64,
    pub cb_market_clean_price: f64,
    pub call_redemption_price_with_accrued_yuan: f64,
    pub total_notice_to_redemption_record_days: usize,
    pub conversion_only_trading_halt_lead_days: usize,
    pub daily_rational_conversion_attrition_rate: f64,
    pub halt_window_broker_reminder_conversion_rate: f64,
    pub retail_zombie_unconverted_floor_ratio: f64,
    pub speculative_intraday_turnover_multiple: f64,
}

impl CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        statutory_min_float_delisting_threshold_yuan: f64,
        call_redemption_price_with_accrued_yuan: f64,
        total_notice_to_redemption_record_days: usize,
        conversion_only_trading_halt_lead_days: usize,
        daily_rational_conversion_attrition_rate: f64,
        halt_window_broker_reminder_conversion_rate: f64,
        retail_zombie_unconverted_floor_ratio: f64,
        speculative_intraday_turnover_multiple: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            pre_call_notice_outstanding_par_yuan: (ctx.contract.state.outstanding_principal
                * 1_000_000.0)
                .max(1_000_000.0),
            statutory_min_float_delisting_threshold_yuan,
            spot_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            cb_market_clean_price: bridge.effective_clean_price_per_100.max(1.0),
            call_redemption_price_with_accrued_yuan,
            total_notice_to_redemption_record_days,
            conversion_only_trading_halt_lead_days,
            daily_rational_conversion_attrition_rate,
            halt_window_broker_reminder_conversion_rate,
            retail_zombie_unconverted_floor_ratio,
            speculative_intraday_turnover_multiple,
        };
        evaluate_cb_post_call_notice_unconverted_residual_squeeze_and_delisting(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingReport {
    pub conversion_parity: f64,
    pub call_notice_premium_over_parity_pct: f64,
    pub active_trading_window_days: usize,
    pub projected_outstanding_par_at_t_minus_3_yuan: f64,
    pub projected_final_unconverted_par_at_t0_yuan: f64,
    pub final_unconverted_residual_ratio: f64,
    pub per_bond_unconverted_forfeiture_loss_yuan: f64,
    pub per_bond_unconverted_forfeiture_loss_pct: f64,
    pub aggregate_retail_zombie_wealth_destruction_yuan: f64,
    pub issuer_cash_redemption_outlay_yuan: f64,
    pub doomsday_wheel_float_squeeze_amplification: f64,
    pub triggers_early_30m_float_halt_before_t_minus_3: bool,
}

/// Apply daily active-window attrition and one aggregate reminder capture rate.
/// Forfeiture uses the better of clean price and parity; the float screen is strict.
pub fn evaluate_cb_post_call_notice_unconverted_residual_squeeze_and_delisting(
    spec: &CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingSpec,
) -> Result<CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "invalid cb post call notice unconverted residual squeeze and delisting spec"
                .to_string(),
        )
    };
    if [
        spec.pre_call_notice_outstanding_par_yuan,
        spec.statutory_min_float_delisting_threshold_yuan,
        spec.spot_price,
        spec.conversion_price,
        spec.cb_market_clean_price,
        spec.call_redemption_price_with_accrued_yuan,
        spec.daily_rational_conversion_attrition_rate,
        spec.halt_window_broker_reminder_conversion_rate,
        spec.retail_zombie_unconverted_floor_ratio,
        spec.speculative_intraday_turnover_multiple,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.pre_call_notice_outstanding_par_yuan <= 0.0
        || spec.statutory_min_float_delisting_threshold_yuan <= 0.0
        || spec.spot_price <= 0.0
        || spec.conversion_price <= 0.0
        || spec.cb_market_clean_price <= 0.0
        || spec.call_redemption_price_with_accrued_yuan < 100.0
        || !(4..=120).contains(&spec.total_notice_to_redemption_record_days)
        || spec.conversion_only_trading_halt_lead_days == 0
        || spec.conversion_only_trading_halt_lead_days
            >= spec.total_notice_to_redemption_record_days
        || spec.daily_rational_conversion_attrition_rate <= 0.0
        || spec.daily_rational_conversion_attrition_rate >= 1.0
        || !(0.0..1.0).contains(&spec.halt_window_broker_reminder_conversion_rate)
        || !(0.0..=0.50).contains(&spec.retail_zombie_unconverted_floor_ratio)
        || !(0.0..=50.0).contains(&spec.speculative_intraday_turnover_multiple)
    {
        return Err(invalid());
    }
    let active_trading_window_days =
        spec.total_notice_to_redemption_record_days - spec.conversion_only_trading_halt_lead_days;
    let conversion_parity = 100.0 / spec.conversion_price * spec.spot_price;
    let call_notice_premium_over_parity_pct =
        (spec.cb_market_clean_price - conversion_parity) / conversion_parity * 100.0;
    let survival = (1.0 - spec.daily_rational_conversion_attrition_rate)
        .powi(active_trading_window_days as i32);
    let residual_at_halt = spec.retail_zombie_unconverted_floor_ratio
        + (1.0 - spec.retail_zombie_unconverted_floor_ratio) * survival;
    let projected_outstanding_par_at_t_minus_3_yuan =
        spec.pre_call_notice_outstanding_par_yuan * residual_at_halt;
    let final_unconverted_residual_ratio = spec.retail_zombie_unconverted_floor_ratio
        + (1.0 - spec.retail_zombie_unconverted_floor_ratio)
            * survival
            * (1.0 - spec.halt_window_broker_reminder_conversion_rate);
    let projected_final_unconverted_par_at_t0_yuan =
        spec.pre_call_notice_outstanding_par_yuan * final_unconverted_residual_ratio;
    let reference_exit_value = conversion_parity.max(spec.cb_market_clean_price);
    let per_bond_unconverted_forfeiture_loss_yuan =
        (reference_exit_value - spec.call_redemption_price_with_accrued_yuan).max(0.0);
    let per_bond_unconverted_forfeiture_loss_pct =
        per_bond_unconverted_forfeiture_loss_yuan / reference_exit_value * 100.0;
    let aggregate_retail_zombie_wealth_destruction_yuan = projected_final_unconverted_par_at_t0_yuan
        / 100.0
        * per_bond_unconverted_forfeiture_loss_yuan;
    let issuer_cash_redemption_outlay_yuan = projected_final_unconverted_par_at_t0_yuan / 100.0
        * spec.call_redemption_price_with_accrued_yuan;
    let doomsday_wheel_float_squeeze_amplification =
        spec.speculative_intraday_turnover_multiple / residual_at_halt.max(0.01);
    let triggers_early_30m_float_halt_before_t_minus_3 = projected_outstanding_par_at_t_minus_3_yuan
        < spec.statutory_min_float_delisting_threshold_yuan;
    let report = CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingReport {
        conversion_parity,
        call_notice_premium_over_parity_pct,
        active_trading_window_days,
        projected_outstanding_par_at_t_minus_3_yuan,
        projected_final_unconverted_par_at_t0_yuan,
        final_unconverted_residual_ratio,
        per_bond_unconverted_forfeiture_loss_yuan,
        per_bond_unconverted_forfeiture_loss_pct,
        aggregate_retail_zombie_wealth_destruction_yuan,
        issuer_cash_redemption_outlay_yuan,
        doomsday_wheel_float_squeeze_amplification,
        triggers_early_30m_float_halt_before_t_minus_3,
    };
    if [
        report.conversion_parity,
        report.call_notice_premium_over_parity_pct,
        report.projected_outstanding_par_at_t_minus_3_yuan,
        report.projected_final_unconverted_par_at_t0_yuan,
        report.final_unconverted_residual_ratio,
        report.per_bond_unconverted_forfeiture_loss_yuan,
        report.per_bond_unconverted_forfeiture_loss_pct,
        report.aggregate_retail_zombie_wealth_destruction_yuan,
        report.issuer_cash_redemption_outlay_yuan,
        report.doomsday_wheel_float_squeeze_amplification,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// BSE/NEEQ liquidity and conditional transfer-board re-rating scenario.
/// Daily price limits and investor eligibility motivate the inputs, but are not
/// simulated as path-dependent trading constraints by this closed-form model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossListingBseAndNneeqTransferBoardConvertibleValuationSpec {
    pub pure_bond_floor_per_100: f64,
    pub pre_transfer_stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub remaining_maturity_years: f64,
    pub risk_free_rate: f64,
    pub bse_stock_annual_volatility: f64,
    pub bse_illiquidity_option_haircut_ratio: f64,
    pub transfer_board_approval_probability: f64,
    pub transfer_board_equity_valuation_rerating_multiple: f64,
    pub post_transfer_illiquidity_haircut_ratio: f64,
    pub bse_daily_turnover_million_yuan: f64,
    pub main_board_peer_daily_turnover_million_yuan: f64,
}

impl CbCrossListingBseAndNneeqTransferBoardConvertibleValuationSpec {
    /// Derive the floor, prices, maturity, zero rate and flat equity volatility.
    /// Use the established 30% volatility fallback when no surface is supplied.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        bse_illiquidity_option_haircut_ratio: f64,
        transfer_board_approval_probability: f64,
        transfer_board_equity_valuation_rerating_multiple: f64,
        post_transfer_illiquidity_haircut_ratio: f64,
        bse_daily_turnover_million_yuan: f64,
        main_board_peer_daily_turnover_million_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let pure_bond_floor_per_100 = bridge.engine_bond_floor_per_100.clamp(60.0, 130.0);
        let pre_transfer_stock_price_yuan = ctx.market.spot.clamp(1.0, 500.0);
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let remaining_maturity_years = bridge.remaining_maturity_years.clamp(0.25, 6.0);
        let risk_free_rate = ctx
            .market
            .discount_view(crate::market::CurveExtrapolation::FlatForward)
            .zero_rate(remaining_maturity_years)?
            .clamp(0.005, 0.08);
        let bse_stock_annual_volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.30, |surface| surface.flat_volatility)
            .clamp(0.10, 1.50);
        Ok(Self {
            pure_bond_floor_per_100,
            pre_transfer_stock_price_yuan,
            conversion_price_yuan,
            remaining_maturity_years,
            risk_free_rate,
            bse_stock_annual_volatility,
            bse_illiquidity_option_haircut_ratio,
            transfer_board_approval_probability,
            transfer_board_equity_valuation_rerating_multiple,
            post_transfer_illiquidity_haircut_ratio,
            bse_daily_turnover_million_yuan,
            main_board_peer_daily_turnover_million_yuan,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossListingBseAndNneeqTransferBoardConvertibleValuationReport {
    pub pre_transfer_conversion_parity_per_100: f64,
    pub post_transfer_expected_parity_per_100: f64,
    pub standalone_bse_unhaircut_option_value_per_100: f64,
    pub standalone_bse_liquidity_adjusted_cb_value_per_100: f64,
    pub post_transfer_conditional_cb_value_per_100: f64,
    pub probability_weighted_transfer_board_cb_value_per_100: f64,
    pub embedded_transfer_board_rerating_option_uplift_per_100: f64,
    pub bse_vs_main_board_turnover_ratio: f64,
    pub bse_illiquidity_discount_per_100: f64,
    pub effective_probability_weighted_equity_delta: f64,
    pub is_transfer_board_option_dominant_driver: bool,
}

/// Price the two parity-call states and their supplied approval-probability mix.
/// The reported delta is the specified state-weighted parity delta, without an
/// additional conversion-ratio or re-rating chain-rule multiplier.
pub fn evaluate_cb_cross_listing_bse_and_nneeq_transfer_board_convertible_valuation(
    spec: &CbCrossListingBseAndNneeqTransferBoardConvertibleValuationSpec,
) -> Result<CbCrossListingBseAndNneeqTransferBoardConvertibleValuationReport, crate::errors::CcbError>
{
    let domains = [
        (spec.pure_bond_floor_per_100, 50.0, 140.0),
        (spec.pre_transfer_stock_price_yuan, 1.0, 500.0),
        (spec.conversion_price_yuan, 1.0, 500.0),
        (spec.remaining_maturity_years, 0.10, 6.0),
        (spec.risk_free_rate, 0.0, 0.10),
        (spec.bse_stock_annual_volatility, 0.10, 1.50),
        (spec.bse_illiquidity_option_haircut_ratio, 0.02, 0.50),
        (spec.transfer_board_approval_probability, 0.0, 1.0),
        (
            spec.transfer_board_equity_valuation_rerating_multiple,
            1.0,
            3.0,
        ),
        (
            spec.post_transfer_illiquidity_haircut_ratio,
            0.0,
            spec.bse_illiquidity_option_haircut_ratio,
        ),
        (spec.bse_daily_turnover_million_yuan, 0.5, 5_000.0),
        (
            spec.main_board_peer_daily_turnover_million_yuan,
            spec.bse_daily_turnover_million_yuan,
            50_000.0,
        ),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB BSE/NEEQ transfer-board convertible valuation specification".into(),
        ));
    }
    let conversion_ratio = 100.0 / spec.conversion_price_yuan;
    let pre_transfer_conversion_parity_per_100 =
        conversion_ratio * spec.pre_transfer_stock_price_yuan;
    let post_transfer_stock_price_yuan =
        spec.pre_transfer_stock_price_yuan * spec.transfer_board_equity_valuation_rerating_multiple;
    let post_transfer_expected_parity_per_100 = conversion_ratio * post_transfer_stock_price_yuan;
    let t = spec.remaining_maturity_years;
    let sigma = spec.bse_stock_annual_volatility;
    let width = sigma * t.sqrt();
    let d1 = |parity: f64| {
        ((parity / spec.pure_bond_floor_per_100).ln()
            + (spec.risk_free_rate + 0.5 * sigma * sigma) * t)
            / width
    };
    let call = |parity: f64| {
        (parity * ql_math::norm_cdf(d1(parity))
            - spec.pure_bond_floor_per_100
                * (-spec.risk_free_rate * t).exp()
                * ql_math::norm_cdf(d1(parity) - width))
        .max(0.0)
    };
    let standalone_bse_unhaircut_option_value_per_100 =
        call(pre_transfer_conversion_parity_per_100);
    let bse_illiquidity_discount_per_100 =
        standalone_bse_unhaircut_option_value_per_100 * spec.bse_illiquidity_option_haircut_ratio;
    let standalone_bse_liquidity_adjusted_cb_value_per_100 = spec.pure_bond_floor_per_100
        + standalone_bse_unhaircut_option_value_per_100
            * (1.0 - spec.bse_illiquidity_option_haircut_ratio);
    let post_transfer_option_value_per_100 = call(post_transfer_expected_parity_per_100)
        * (1.0 - spec.post_transfer_illiquidity_haircut_ratio);
    let post_transfer_conditional_cb_value_per_100 =
        spec.pure_bond_floor_per_100 + post_transfer_option_value_per_100;
    let probability_weighted_transfer_board_cb_value_per_100 = (1.0
        - spec.transfer_board_approval_probability)
        * standalone_bse_liquidity_adjusted_cb_value_per_100
        + spec.transfer_board_approval_probability * post_transfer_conditional_cb_value_per_100;
    let embedded_transfer_board_rerating_option_uplift_per_100 =
        (probability_weighted_transfer_board_cb_value_per_100
            - standalone_bse_liquidity_adjusted_cb_value_per_100)
            .max(0.0);
    let bse_vs_main_board_turnover_ratio =
        spec.bse_daily_turnover_million_yuan / spec.main_board_peer_daily_turnover_million_yuan;
    let delta_bse = (1.0 - spec.bse_illiquidity_option_haircut_ratio)
        * ql_math::norm_cdf(d1(pre_transfer_conversion_parity_per_100));
    let delta_post = (1.0 - spec.post_transfer_illiquidity_haircut_ratio)
        * ql_math::norm_cdf(d1(post_transfer_expected_parity_per_100));
    let effective_probability_weighted_equity_delta =
        (1.0 - spec.transfer_board_approval_probability) * delta_bse
            + spec.transfer_board_approval_probability * delta_post;
    let is_transfer_board_option_dominant_driver =
        embedded_transfer_board_rerating_option_uplift_per_100 > bse_illiquidity_discount_per_100;
    let report = CbCrossListingBseAndNneeqTransferBoardConvertibleValuationReport {
        pre_transfer_conversion_parity_per_100,
        post_transfer_expected_parity_per_100,
        standalone_bse_unhaircut_option_value_per_100,
        standalone_bse_liquidity_adjusted_cb_value_per_100,
        post_transfer_conditional_cb_value_per_100,
        probability_weighted_transfer_board_cb_value_per_100,
        embedded_transfer_board_rerating_option_uplift_per_100,
        bse_vs_main_board_turnover_ratio,
        bse_illiquidity_discount_per_100,
        effective_probability_weighted_equity_delta,
        is_transfer_board_option_dominant_driver,
    };
    if [
        report.pre_transfer_conversion_parity_per_100,
        report.post_transfer_expected_parity_per_100,
        report.standalone_bse_unhaircut_option_value_per_100,
        report.standalone_bse_liquidity_adjusted_cb_value_per_100,
        report.post_transfer_conditional_cb_value_per_100,
        report.probability_weighted_transfer_board_cb_value_per_100,
        report.embedded_transfer_board_rerating_option_uplift_per_100,
        report.bse_vs_main_board_turnover_ratio,
        report.bse_illiquidity_discount_per_100,
        report.effective_probability_weighted_equity_delta,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB BSE/NEEQ transfer-board convertible valuation result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Supplied maturity cash-settlement and conversion-only-window scenario.
/// Window length, tax convention and cash lag are explicit, not calendar rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementSpec {
    pub gross_maturity_redemption_price_per_100: f64,
    pub final_year_stated_coupon_per_100: f64,
    pub last_trading_day_clean_quote_per_100: f64,
    pub last_trading_day_accrued_interest_per_100: f64,
    pub stock_price_on_last_trading_day_yuan: f64,
    pub conversion_price_yuan: f64,
    pub stock_annual_volatility: f64,
    pub conversion_only_window_trading_days: usize,
    pub csdc_cash_settlement_lag_calendar_days: usize,
    pub annual_money_market_funding_rate: f64,
    pub is_taxed_on_full_redemption_premium_above_par: bool,
}

impl CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementSpec {
    /// Bridge clean quote, accrual, spot, conversion price and flat volatility
    /// (30% when the market snapshot has no equity surface).
    /// Redemption, withholding and settlement assumptions remain caller-supplied.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        gross_maturity_redemption_price_per_100: f64,
        final_year_stated_coupon_per_100: f64,
        conversion_only_window_trading_days: usize,
        csdc_cash_settlement_lag_calendar_days: usize,
        annual_money_market_funding_rate: f64,
        is_taxed_on_full_redemption_premium_above_par: bool,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let last_trading_day_clean_quote_per_100 =
            bridge.effective_clean_price_per_100.clamp(95.0, 150.0);
        let last_trading_day_accrued_interest_per_100 =
            bridge.accrued_interest_per_100.clamp(0.0, 5.0);
        let stock_price_on_last_trading_day_yuan = ctx.market.spot.clamp(1.0, 500.0);
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let stock_annual_volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map(|surface| surface.flat_volatility)
            .unwrap_or(0.30)
            .clamp(0.10, 1.50);
        Ok(Self {
            gross_maturity_redemption_price_per_100,
            final_year_stated_coupon_per_100,
            last_trading_day_clean_quote_per_100,
            last_trading_day_accrued_interest_per_100,
            stock_price_on_last_trading_day_yuan,
            conversion_price_yuan,
            stock_annual_volatility,
            conversion_only_window_trading_days,
            csdc_cash_settlement_lag_calendar_days,
            annual_money_market_funding_rate,
            is_taxed_on_full_redemption_premium_above_par,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementReport {
    pub last_trading_day_dirty_quote_per_100: f64,
    pub retail_withholding_tax_per_100: f64,
    pub retail_net_maturity_cash_payout_per_100: f64,
    pub institutional_gross_maturity_cash_payout_per_100: f64,
    pub institutional_funding_lag_cost_per_100: f64,
    pub conversion_parity_on_last_trading_day_per_100: f64,
    pub embedded_3day_conversion_window_call_option_per_100: f64,
    pub institutional_total_hold_to_maturity_value_per_100: f64,
    pub institutional_arbitrage_spread_over_last_dirty_quote_per_100: f64,
    pub retail_sell_on_last_trading_day_advantage_per_100: f64,
    pub should_retail_exit_before_t_minus_3_trading_stop: bool,
}

/// Compare dirty proceeds with the supplied hold-value proxy. Both investor
/// classes use the same gross-redemption-strike European call and funding cost;
/// the retail difference is withholding, not an independently optimized option.
pub fn evaluate_cb_maturity_principal_and_final_coupon_t_minus_3_delisting_settlement(
    spec: &CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementSpec,
) -> Result<
    CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementReport,
    crate::errors::CcbError,
> {
    let domains = [
        (spec.gross_maturity_redemption_price_per_100, 103.0, 130.0),
        (spec.final_year_stated_coupon_per_100, 1.0, 6.0),
        (spec.last_trading_day_clean_quote_per_100, 95.0, 150.0),
        (spec.last_trading_day_accrued_interest_per_100, 0.0, 5.0),
        (spec.stock_price_on_last_trading_day_yuan, 1.0, 500.0),
        (spec.conversion_price_yuan, 1.0, 500.0),
        (spec.stock_annual_volatility, 0.10, 1.50),
        (spec.annual_money_market_funding_rate, 0.005, 0.10),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
        || spec.final_year_stated_coupon_per_100
            > spec.gross_maturity_redemption_price_per_100 - 100.0
        || !(1..=5).contains(&spec.conversion_only_window_trading_days)
        || !(1..=10).contains(&spec.csdc_cash_settlement_lag_calendar_days)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB maturity principal and final coupon settlement specification".into(),
        ));
    }
    let last_trading_day_dirty_quote_per_100 =
        spec.last_trading_day_clean_quote_per_100 + spec.last_trading_day_accrued_interest_per_100;
    let taxable_base_per_100 = if spec.is_taxed_on_full_redemption_premium_above_par {
        (spec.gross_maturity_redemption_price_per_100 - 100.0).max(0.0)
    } else {
        spec.final_year_stated_coupon_per_100
    };
    let retail_withholding_tax_per_100 = 0.20 * taxable_base_per_100;
    let retail_net_maturity_cash_payout_per_100 =
        spec.gross_maturity_redemption_price_per_100 - retail_withholding_tax_per_100;
    let institutional_gross_maturity_cash_payout_per_100 =
        spec.gross_maturity_redemption_price_per_100;
    let institutional_funding_lag_cost_per_100 = last_trading_day_dirty_quote_per_100
        * spec.annual_money_market_funding_rate
        * (spec.csdc_cash_settlement_lag_calendar_days as f64 / 365.0);
    let conversion_parity_on_last_trading_day_per_100 =
        (100.0 / spec.conversion_price_yuan) * spec.stock_price_on_last_trading_day_yuan;
    let tau = spec.conversion_only_window_trading_days as f64 / 242.0;
    let r = spec.annual_money_market_funding_rate;
    let sigma = spec.stock_annual_volatility;
    let sigma_sqrt_tau = sigma * tau.sqrt();
    let parity = conversion_parity_on_last_trading_day_per_100;
    let strike = spec.gross_maturity_redemption_price_per_100;
    let d1 = ((parity / strike).ln() + (r + 0.5 * sigma * sigma) * tau) / sigma_sqrt_tau;
    let d2 = d1 - sigma_sqrt_tau;
    let embedded_3day_conversion_window_call_option_per_100 = (parity * ql_math::norm_cdf(d1)
        - strike * (-r * tau).exp() * ql_math::norm_cdf(d2))
    .max(0.0);
    let institutional_total_hold_to_maturity_value_per_100 =
        institutional_gross_maturity_cash_payout_per_100 - institutional_funding_lag_cost_per_100
            + embedded_3day_conversion_window_call_option_per_100;
    let institutional_arbitrage_spread_over_last_dirty_quote_per_100 =
        institutional_total_hold_to_maturity_value_per_100 - last_trading_day_dirty_quote_per_100;
    let retail_hold_value_per_100 = retail_net_maturity_cash_payout_per_100
        - institutional_funding_lag_cost_per_100
        + embedded_3day_conversion_window_call_option_per_100;
    let retail_sell_on_last_trading_day_advantage_per_100 =
        last_trading_day_dirty_quote_per_100 - retail_hold_value_per_100;
    let should_retail_exit_before_t_minus_3_trading_stop =
        retail_sell_on_last_trading_day_advantage_per_100 > 0.0;
    let report = CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementReport {
        last_trading_day_dirty_quote_per_100,
        retail_withholding_tax_per_100,
        retail_net_maturity_cash_payout_per_100,
        institutional_gross_maturity_cash_payout_per_100,
        institutional_funding_lag_cost_per_100,
        conversion_parity_on_last_trading_day_per_100,
        embedded_3day_conversion_window_call_option_per_100,
        institutional_total_hold_to_maturity_value_per_100,
        institutional_arbitrage_spread_over_last_dirty_quote_per_100,
        retail_sell_on_last_trading_day_advantage_per_100,
        should_retail_exit_before_t_minus_3_trading_stop,
    };
    if [
        report.last_trading_day_dirty_quote_per_100,
        report.retail_withholding_tax_per_100,
        report.retail_net_maturity_cash_payout_per_100,
        report.institutional_gross_maturity_cash_payout_per_100,
        report.institutional_funding_lag_cost_per_100,
        report.conversion_parity_on_last_trading_day_per_100,
        report.embedded_3day_conversion_window_call_option_per_100,
        report.institutional_total_hold_to_maturity_value_per_100,
        report.institutional_arbitrage_spread_over_last_dirty_quote_per_100,
        report.retail_sell_on_last_trading_day_advantage_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB maturity principal and final coupon settlement result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Scenario inputs for synchronized stock/CB delisting and discounted board
/// recovery. Trigger flags, continuation probability and recovery are supplied
/// assumptions, not a determination of listing-rule applicability.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoverySpec {
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub consecutive_days_below_one_yuan: usize,
    pub daily_sub_one_yuan_continuation_prob: f64,
    pub triggers_financial_or_audit_delisting: bool,
    pub statutory_stock_par_floor_yuan: f64,
    pub expected_neeq_delisting_board_recovery_per_100: f64,
    pub neeq_transfer_illiquidity_discount_rate: f64,
}

impl CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoverySpec {
    /// Use the resolved conversion price (floored at one yuan) and unified dirty
    /// price (bounded to 15..=150); leave observed stock spot unaltered.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        consecutive_days_below_one_yuan: usize,
        daily_sub_one_yuan_continuation_prob: f64,
        triggers_financial_or_audit_delisting: bool,
        statutory_stock_par_floor_yuan: f64,
        expected_neeq_delisting_board_recovery_per_100: f64,
        neeq_transfer_illiquidity_discount_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let conversion_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        if !conversion_price.is_finite() || conversion_price <= 0.0 {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB face-value and financial delisting trigger and cross-asset recovery input is invalid"
                    .into(),
            ));
        }
        let spec = Self {
            current_stock_price_yuan: ctx.market.spot,
            current_conversion_price_yuan: conversion_price.max(1.0),
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100.clamp(15.0, 150.0),
            consecutive_days_below_one_yuan,
            daily_sub_one_yuan_continuation_prob,
            triggers_financial_or_audit_delisting,
            statutory_stock_par_floor_yuan,
            expected_neeq_delisting_board_recovery_per_100,
            neeq_transfer_illiquidity_discount_rate,
        };
        evaluate_cb_face_value_and_financial_delisting_trigger_and_cross_asset_recovery(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoveryReport {
    pub remaining_days_to_face_value_delisting: usize,
    pub face_value_delisting_trigger_probability: f64,
    pub total_mandatory_delisting_probability: f64,
    pub delisting_consolidation_trading_days: usize,
    pub max_parity_at_par_floor_reset_per_100: f64,
    pub is_reset_debt_to_equity_rescue_paralyzed: bool,
    pub net_neeq_delisting_board_value_per_100: f64,
    pub probability_weighted_expected_cb_value_per_100: f64,
    pub expected_delisting_drawdown_pct: f64,
}

/// Evaluate the specified 20-close face-value trigger, 0/15-day consolidation
/// convention and par-floor rescue constraint. Recovery and capped continuation
/// value are scenario marks, not executable NEEQ STAQ/NET transfer prices.
pub fn evaluate_cb_face_value_and_financial_delisting_trigger_and_cross_asset_recovery(
    spec: &CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoverySpec,
) -> Result<
    CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoveryReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB face-value and financial delisting trigger and cross-asset recovery input is invalid"
                .into(),
        )
    };
    if [
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.current_cb_dirty_price_per_100,
        spec.daily_sub_one_yuan_continuation_prob,
        spec.statutory_stock_par_floor_yuan,
        spec.expected_neeq_delisting_board_recovery_per_100,
        spec.neeq_transfer_illiquidity_discount_rate,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.current_stock_price_yuan <= 0.05
        || spec.current_stock_price_yuan > 50.0
        || !(1.0..=200.0).contains(&spec.current_conversion_price_yuan)
        || spec.current_cb_dirty_price_per_100 <= 10.0
        || spec.current_cb_dirty_price_per_100 > 150.0
        || spec.consecutive_days_below_one_yuan > 20
        || !(0.0..=1.0).contains(&spec.daily_sub_one_yuan_continuation_prob)
        || !(0.10..=1.0).contains(&spec.statutory_stock_par_floor_yuan)
        || !(5.0..=95.0).contains(&spec.expected_neeq_delisting_board_recovery_per_100)
        || !(0.0..=0.60).contains(&spec.neeq_transfer_illiquidity_discount_rate)
    {
        return Err(invalid());
    }
    let remaining_days_to_face_value_delisting =
        20usize.saturating_sub(spec.consecutive_days_below_one_yuan);
    let face_value_delisting_trigger_probability = if spec.consecutive_days_below_one_yuan >= 20 {
        1.0
    } else if spec.current_stock_price_yuan >= 1.0 && spec.consecutive_days_below_one_yuan == 0 {
        spec.daily_sub_one_yuan_continuation_prob.powi(20)
    } else {
        spec.daily_sub_one_yuan_continuation_prob
            .powi(remaining_days_to_face_value_delisting as i32)
    };
    let total_mandatory_delisting_probability = if spec.triggers_financial_or_audit_delisting {
        1.0
    } else {
        face_value_delisting_trigger_probability.clamp(0.0, 1.0)
    };
    let delisting_consolidation_trading_days = if spec.consecutive_days_below_one_yuan >= 20 {
        0
    } else if spec.triggers_financial_or_audit_delisting {
        15
    } else {
        0
    };
    let effective_reset_floor = spec
        .statutory_stock_par_floor_yuan
        .min(spec.current_conversion_price_yuan);
    let max_parity_at_par_floor_reset_per_100 =
        (100.0 / effective_reset_floor) * spec.current_stock_price_yuan;
    let is_reset_debt_to_equity_rescue_paralyzed =
        max_parity_at_par_floor_reset_per_100 < 100.0 - 1e-12;
    let net_neeq_delisting_board_value_per_100 = spec
        .expected_neeq_delisting_board_recovery_per_100
        * (1.0 - spec.neeq_transfer_illiquidity_discount_rate);
    let surviving_continuation_value = max_parity_at_par_floor_reset_per_100
        .max(spec.current_cb_dirty_price_per_100)
        .min(115.0);
    let probability_weighted_expected_cb_value_per_100 = total_mandatory_delisting_probability
        * net_neeq_delisting_board_value_per_100
        + (1.0 - total_mandatory_delisting_probability) * surviving_continuation_value;
    let expected_delisting_drawdown_pct = ((spec.current_cb_dirty_price_per_100
        - probability_weighted_expected_cb_value_per_100)
        / spec.current_cb_dirty_price_per_100)
        .max(0.0);
    let report = CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoveryReport {
        remaining_days_to_face_value_delisting,
        face_value_delisting_trigger_probability,
        total_mandatory_delisting_probability,
        delisting_consolidation_trading_days,
        max_parity_at_par_floor_reset_per_100,
        is_reset_debt_to_equity_rescue_paralyzed,
        net_neeq_delisting_board_value_per_100,
        probability_weighted_expected_cb_value_per_100,
        expected_delisting_drawdown_pct,
    };
    if [
        report.face_value_delisting_trigger_probability,
        report.total_mandatory_delisting_probability,
        report.max_parity_at_par_floor_reset_per_100,
        report.net_neeq_delisting_board_value_per_100,
        report.probability_weighted_expected_cb_value_per_100,
        report.expected_delisting_drawdown_pct,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Exit-value scenario for custodial confirmation delays and NEEQ auction tiers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierSpec {
    pub last_exchange_cb_dirty_price_per_100: f64,
    pub delisting_to_neeq_transition_calendar_days: usize,
    pub neeq_weekly_call_auction_sessions: usize,
    pub holder_on_time_custodial_confirmation_prob: f64,
    pub unconfirmed_account_delay_calendar_days: usize,
    pub funding_and_opportunity_cost_annual_rate: f64,
    pub base_five_session_neeq_liquidity_haircut: f64,
    pub session_scarcity_haircut_addon_per_missing_day: f64,
    pub estimated_default_claim_recovery_per_100: f64,
}

impl CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        delisting_to_neeq_transition_calendar_days: usize,
        neeq_weekly_call_auction_sessions: usize,
        holder_on_time_custodial_confirmation_prob: f64,
        unconfirmed_account_delay_calendar_days: usize,
        funding_and_opportunity_cost_annual_rate: f64,
        base_five_session_neeq_liquidity_haircut: f64,
        session_scarcity_haircut_addon_per_missing_day: f64,
        estimated_default_claim_recovery_per_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            last_exchange_cb_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(15.0, 150.0),
            delisting_to_neeq_transition_calendar_days,
            neeq_weekly_call_auction_sessions,
            holder_on_time_custodial_confirmation_prob,
            unconfirmed_account_delay_calendar_days,
            funding_and_opportunity_cost_annual_rate,
            base_five_session_neeq_liquidity_haircut,
            session_scarcity_haircut_addon_per_missing_day,
            estimated_default_claim_recovery_per_100,
        };
        let _ =
            evaluate_cb_post_delisting_neeq_custodial_confirmation_and_call_auction_tier(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierReport {
    pub effective_neeq_call_auction_illiquidity_haircut: f64,
    pub confirmed_holder_lockup_years: f64,
    pub unconfirmed_holder_total_lockup_years: f64,
    pub neeq_resumption_clearing_price_per_100: f64,
    pub confirmed_holder_present_value_per_100: f64,
    pub unconfirmed_holder_present_value_per_100: f64,
    pub custodial_confirmation_delay_penalty_per_100: f64,
    pub probability_weighted_exit_present_value_per_100: f64,
    pub optimal_to_sell_before_exchange_delisting: bool,
}

pub fn evaluate_cb_post_delisting_neeq_custodial_confirmation_and_call_auction_tier(
    spec: &CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierSpec,
) -> Result<CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierReport, crate::errors::CcbError>
{
    if [
        spec.last_exchange_cb_dirty_price_per_100,
        spec.holder_on_time_custodial_confirmation_prob,
        spec.funding_and_opportunity_cost_annual_rate,
        spec.base_five_session_neeq_liquidity_haircut,
        spec.session_scarcity_haircut_addon_per_missing_day,
        spec.estimated_default_claim_recovery_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(15.0..=150.0).contains(&spec.last_exchange_cb_dirty_price_per_100)
        || !(15..=180).contains(&spec.delisting_to_neeq_transition_calendar_days)
        || !(1..=5).contains(&spec.neeq_weekly_call_auction_sessions)
        || !(0.10..=1.0).contains(&spec.holder_on_time_custodial_confirmation_prob)
        || !(10..=365).contains(&spec.unconfirmed_account_delay_calendar_days)
        || !(0.02..=0.30).contains(&spec.funding_and_opportunity_cost_annual_rate)
        || !(0.05..=0.50).contains(&spec.base_five_session_neeq_liquidity_haircut)
        || !(0.01..=0.12).contains(&spec.session_scarcity_haircut_addon_per_missing_day)
        || !(5.0..=100.0).contains(&spec.estimated_default_claim_recovery_per_100)
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid post-delisting custodial confirmation and call-auction tier inputs".into(),
        ));
    }
    let effective_neeq_call_auction_illiquidity_haircut = (spec
        .base_five_session_neeq_liquidity_haircut
        + (5 - spec.neeq_weekly_call_auction_sessions) as f64
            * spec.session_scarcity_haircut_addon_per_missing_day)
        .clamp(0.05, 0.85);
    let confirmed_holder_lockup_years =
        spec.delisting_to_neeq_transition_calendar_days as f64 / 365.0;
    let unconfirmed_holder_total_lockup_years = (spec.delisting_to_neeq_transition_calendar_days
        + spec.unconfirmed_account_delay_calendar_days)
        as f64
        / 365.0;
    let neeq_resumption_clearing_price_per_100 = spec
        .estimated_default_claim_recovery_per_100
        .max(spec.last_exchange_cb_dirty_price_per_100)
        * (1.0 - effective_neeq_call_auction_illiquidity_haircut);
    let confirmed_holder_present_value_per_100 = neeq_resumption_clearing_price_per_100
        * (-spec.funding_and_opportunity_cost_annual_rate * confirmed_holder_lockup_years).exp();
    let unconfirmed_holder_present_value_per_100 = neeq_resumption_clearing_price_per_100
        * (-spec.funding_and_opportunity_cost_annual_rate * unconfirmed_holder_total_lockup_years)
            .exp();
    let custodial_confirmation_delay_penalty_per_100 =
        confirmed_holder_present_value_per_100 - unconfirmed_holder_present_value_per_100;
    let probability_weighted_exit_present_value_per_100 =
        spec.holder_on_time_custodial_confirmation_prob * confirmed_holder_present_value_per_100
            + (1.0 - spec.holder_on_time_custodial_confirmation_prob)
                * unconfirmed_holder_present_value_per_100;
    let optimal_to_sell_before_exchange_delisting =
        spec.last_exchange_cb_dirty_price_per_100 > probability_weighted_exit_present_value_per_100;
    Ok(
        CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierReport {
            effective_neeq_call_auction_illiquidity_haircut,
            confirmed_holder_lockup_years,
            unconfirmed_holder_total_lockup_years,
            neeq_resumption_clearing_price_per_100,
            confirmed_holder_present_value_per_100,
            unconfirmed_holder_present_value_per_100,
            custodial_confirmation_delay_penalty_per_100,
            probability_weighted_exit_present_value_per_100,
            optimal_to_sell_before_exchange_delisting,
        },
    )
}
