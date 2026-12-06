use crate::analytics::common::all_finite;
use crate::analytics::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMicroCapSpeculativeBubbleCrashSpec {
    pub cb_market_dirty_price_100: f64,
    pub conversion_parity_100: f64,
    pub fundamental_bachelier_or_bs_fair_cb_price_100: f64,
    pub call_redemption_dirty_price_100: f64,
    pub remaining_outstanding_par_million_cny: f64,
    pub daily_turnover_volume_million_cny: f64,
    pub days_to_forced_call_last_trading_day: usize,
    pub expected_stock_impact_drawdown_on_unwind_ratio: f64,
}

impl CbMicroCapSpeculativeBubbleCrashSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        call_redemption_dirty_price_100: f64,
        remaining_outstanding_par_million_cny: f64,
        daily_turnover_volume_million_cny: f64,
        days_to_forced_call_last_trading_day: usize,
        expected_stock_impact_drawdown_on_unwind_ratio: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let fundamental_bachelier_or_bs_fair_cb_price_100 = (bridge.engine_bond_floor_per_100
            + bridge.engine_equity_option_value_per_100)
            .max(bridge.parity_per_100);
        let spec = Self {
            cb_market_dirty_price_100: bridge.effective_dirty_price_per_100,
            conversion_parity_100: bridge.parity_per_100,
            fundamental_bachelier_or_bs_fair_cb_price_100,
            call_redemption_dirty_price_100,
            remaining_outstanding_par_million_cny,
            daily_turnover_volume_million_cny,
            days_to_forced_call_last_trading_day,
            expected_stock_impact_drawdown_on_unwind_ratio,
        };
        let _ = evaluate_cb_micro_cap_speculative_bubble_and_forced_call_crash(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMicroCapSpeculativeBubbleCrashReport {
    pub daily_turnover_multiple: f64,
    pub speculative_bubble_over_fair_value_100: f64,
    pub speculative_bubble_share_of_market_price: f64,
    pub post_unwind_conversion_parity_100: f64,
    pub forced_call_terminal_convergence_value_100: f64,
    pub forced_call_cliff_expected_loss_100: f64,
    pub forced_call_cliff_expected_drawdown_ratio: f64,
    pub daily_implied_premium_decay_100: f64,
    pub float_scarcity_squeeze_intensity: f64,
    pub turnover_frenzy_intensity: f64,
    pub tail_crash_hazard_score: f64,
}

pub fn evaluate_cb_micro_cap_speculative_bubble_and_forced_call_crash(
    spec: &CbMicroCapSpeculativeBubbleCrashSpec,
) -> Result<CbMicroCapSpeculativeBubbleCrashReport, crate::errors::CcbError> {
    if !spec.cb_market_dirty_price_100.is_finite() || spec.cb_market_dirty_price_100 <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB market dirty price must be finite and positive".into(),
        ));
    }
    if !spec.conversion_parity_100.is_finite() || spec.conversion_parity_100 <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "conversion parity must be finite and positive".into(),
        ));
    }
    if !spec
        .fundamental_bachelier_or_bs_fair_cb_price_100
        .is_finite()
        || spec.fundamental_bachelier_or_bs_fair_cb_price_100 <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "fundamental fair CB price must be finite and positive".into(),
        ));
    }
    if !spec.call_redemption_dirty_price_100.is_finite()
        || !(100.0..=110.0).contains(&spec.call_redemption_dirty_price_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "call redemption dirty price must be finite and in [100, 110]".into(),
        ));
    }
    if !spec.remaining_outstanding_par_million_cny.is_finite()
        || spec.remaining_outstanding_par_million_cny <= 0.0
        || spec.remaining_outstanding_par_million_cny > 50_000.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "remaining outstanding par must be finite and in (0, 50000]".into(),
        ));
    }
    if !spec.daily_turnover_volume_million_cny.is_finite()
        || spec.daily_turnover_volume_million_cny < 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "daily turnover volume must be finite and non-negative".into(),
        ));
    }
    if !(1..=60).contains(&spec.days_to_forced_call_last_trading_day) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "days to forced call must be in [1, 60]".into(),
        ));
    }
    if !spec
        .expected_stock_impact_drawdown_on_unwind_ratio
        .is_finite()
        || !(0.0..=0.50).contains(&spec.expected_stock_impact_drawdown_on_unwind_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "expected stock drawdown ratio must be finite and in [0, 0.50]".into(),
        ));
    }

    let daily_turnover_multiple =
        spec.daily_turnover_volume_million_cny / spec.remaining_outstanding_par_million_cny;
    let speculative_bubble_over_fair_value_100 = (spec.cb_market_dirty_price_100
        - spec.fundamental_bachelier_or_bs_fair_cb_price_100)
        .max(0.0);
    let speculative_bubble_share_of_market_price =
        speculative_bubble_over_fair_value_100 / spec.cb_market_dirty_price_100;
    let post_unwind_conversion_parity_100 =
        spec.conversion_parity_100 * (1.0 - spec.expected_stock_impact_drawdown_on_unwind_ratio);
    let forced_call_terminal_convergence_value_100 =
        post_unwind_conversion_parity_100.max(spec.call_redemption_dirty_price_100);
    let forced_call_cliff_expected_loss_100 =
        (spec.cb_market_dirty_price_100 - forced_call_terminal_convergence_value_100).max(0.0);
    let forced_call_cliff_expected_drawdown_ratio =
        forced_call_cliff_expected_loss_100 / spec.cb_market_dirty_price_100;
    let daily_implied_premium_decay_100 =
        forced_call_cliff_expected_loss_100 / (spec.days_to_forced_call_last_trading_day as f64);
    let float_scarcity_squeeze_intensity = (1.0
        - (spec.remaining_outstanding_par_million_cny / 300.0).clamp(0.0, 1.0))
    .clamp(0.0, 1.0);
    let turnover_frenzy_intensity = (daily_turnover_multiple / 5.0).clamp(0.0, 1.0);
    let tail_crash_hazard_score = (0.45 * speculative_bubble_share_of_market_price.clamp(0.0, 1.0)
        + 0.30 * float_scarcity_squeeze_intensity
        + 0.25 * turnover_frenzy_intensity)
        .clamp(0.0, 1.0);

    let report = CbMicroCapSpeculativeBubbleCrashReport {
        daily_turnover_multiple,
        speculative_bubble_over_fair_value_100,
        speculative_bubble_share_of_market_price,
        post_unwind_conversion_parity_100,
        forced_call_terminal_convergence_value_100,
        forced_call_cliff_expected_loss_100,
        forced_call_cliff_expected_drawdown_ratio,
        daily_implied_premium_decay_100,
        float_scarcity_squeeze_intensity,
        turnover_frenzy_intensity,
        tail_crash_hazard_score,
    };
    if [
        report.daily_turnover_multiple,
        report.speculative_bubble_over_fair_value_100,
        report.speculative_bubble_share_of_market_price,
        report.post_unwind_conversion_parity_100,
        report.forced_call_terminal_convergence_value_100,
        report.forced_call_cliff_expected_loss_100,
        report.forced_call_cliff_expected_drawdown_ratio,
        report.daily_implied_premium_decay_100,
        report.float_scarcity_squeeze_intensity,
        report.turnover_frenzy_intensity,
        report.tail_crash_hazard_score,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "micro-cap forced-call crash result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpeculativeFloatTurnoverRiskSpec {
    pub remaining_outstanding_par_million_yuan: f64,
    pub locked_or_long_term_held_fraction: f64,
    pub daily_trading_volume_par_million_yuan: f64,
    pub cb_market_price_100: f64,
    pub conversion_parity_100: f64,
    pub pure_bond_floor_100: f64,
    pub theoretical_embedded_call_value_100: f64,
    pub cumulative_3d_price_deviation_ratio: f64,
    pub regulatory_halt_base_probability_at_threshold: f64,
    pub post_halt_bubble_collapse_retention_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpeculativeFloatTurnoverRiskReport {
    pub effective_free_float_par_million_yuan: f64,
    pub effective_free_float_market_value_million_yuan: f64,
    pub nominal_daily_turnover_multiple: f64,
    pub effective_float_daily_turnover_multiple: f64,
    pub fundamental_intrinsic_anchor_100: f64,
    pub fundamental_fair_cb_value_100: f64,
    pub speculative_float_bubble_100: f64,
    pub speculative_bubble_share_of_price_ratio: f64,
    pub triggers_3d_30pct_abnormal_fluctuation_notice: bool,
    pub regulatory_surveillance_intensity_score: f64,
    pub implied_regulatory_halt_or_monitoring_probability: f64,
    pub post_halt_collapsed_cb_price_100: f64,
    pub expected_regulatory_drawdown_loss_100: f64,
    pub expected_post_risk_cb_price_100: f64,
}

pub fn evaluate_cb_speculative_float_turnover_and_regulatory_halt_risk(
    spec: &CbSpeculativeFloatTurnoverRiskSpec,
) -> Result<CbSpeculativeFloatTurnoverRiskReport, crate::errors::CcbError> {
    if !spec.remaining_outstanding_par_million_yuan.is_finite()
        || spec.remaining_outstanding_par_million_yuan <= 10.0
        || spec.remaining_outstanding_par_million_yuan > 5000.0
        || !spec.locked_or_long_term_held_fraction.is_finite()
        || !(0.0..=0.90).contains(&spec.locked_or_long_term_held_fraction)
        || !spec.daily_trading_volume_par_million_yuan.is_finite()
        || spec.daily_trading_volume_par_million_yuan < 0.0
        || !spec.cb_market_price_100.is_finite()
        || !(100.0..=600.0).contains(&spec.cb_market_price_100)
        || !spec.conversion_parity_100.is_finite()
        || !(20.0..=400.0).contains(&spec.conversion_parity_100)
        || !spec.pure_bond_floor_100.is_finite()
        || !(60.0..=130.0).contains(&spec.pure_bond_floor_100)
        || !spec.theoretical_embedded_call_value_100.is_finite()
        || !(0.0..=200.0).contains(&spec.theoretical_embedded_call_value_100)
        || !spec.cumulative_3d_price_deviation_ratio.is_finite()
        || !(-0.60..=2.0).contains(&spec.cumulative_3d_price_deviation_ratio)
        || !spec
            .regulatory_halt_base_probability_at_threshold
            .is_finite()
        || !(0.0..=1.0).contains(&spec.regulatory_halt_base_probability_at_threshold)
        || !spec.post_halt_bubble_collapse_retention_ratio.is_finite()
        || !(0.0..=1.0).contains(&spec.post_halt_bubble_collapse_retention_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "speculative-float turnover inputs violate their finite domains".into(),
        ));
    }

    let effective_free_float_par_million_yuan = spec.remaining_outstanding_par_million_yuan
        * (1.0 - spec.locked_or_long_term_held_fraction);
    let effective_free_float_market_value_million_yuan =
        effective_free_float_par_million_yuan * (spec.cb_market_price_100 / 100.0);
    let nominal_daily_turnover_multiple =
        spec.daily_trading_volume_par_million_yuan / spec.remaining_outstanding_par_million_yuan;
    let effective_float_daily_turnover_multiple =
        spec.daily_trading_volume_par_million_yuan / effective_free_float_par_million_yuan;
    let fundamental_intrinsic_anchor_100 = spec.conversion_parity_100.max(spec.pure_bond_floor_100);
    let fundamental_fair_cb_value_100 = (spec.pure_bond_floor_100
        + spec.theoretical_embedded_call_value_100)
        .max(spec.conversion_parity_100);
    let speculative_float_bubble_100 =
        (spec.cb_market_price_100 - fundamental_fair_cb_value_100).max(0.0);
    let speculative_bubble_share_of_price_ratio =
        speculative_float_bubble_100 / spec.cb_market_price_100;
    let triggers_3d_30pct_abnormal_fluctuation_notice =
        spec.cumulative_3d_price_deviation_ratio.abs() >= 0.30;
    let regulatory_surveillance_intensity_score = (effective_float_daily_turnover_multiple / 5.0)
        .min(3.0)
        + (speculative_bubble_share_of_price_ratio / 0.25).min(3.0)
        + (spec.cumulative_3d_price_deviation_ratio.max(0.0) / 0.30).min(3.0);
    let implied_regulatory_halt_or_monitoring_probability = (spec
        .regulatory_halt_base_probability_at_threshold
        * (regulatory_surveillance_intensity_score / 3.0))
        .clamp(0.0, 1.0);
    let post_halt_collapsed_cb_price_100 = fundamental_fair_cb_value_100
        + speculative_float_bubble_100 * spec.post_halt_bubble_collapse_retention_ratio;
    let expected_regulatory_drawdown_loss_100 = implied_regulatory_halt_or_monitoring_probability
        * (spec.cb_market_price_100 - post_halt_collapsed_cb_price_100);
    let expected_post_risk_cb_price_100 =
        spec.cb_market_price_100 - expected_regulatory_drawdown_loss_100;

    let report = CbSpeculativeFloatTurnoverRiskReport {
        effective_free_float_par_million_yuan,
        effective_free_float_market_value_million_yuan,
        nominal_daily_turnover_multiple,
        effective_float_daily_turnover_multiple,
        fundamental_intrinsic_anchor_100,
        fundamental_fair_cb_value_100,
        speculative_float_bubble_100,
        speculative_bubble_share_of_price_ratio,
        triggers_3d_30pct_abnormal_fluctuation_notice,
        regulatory_surveillance_intensity_score,
        implied_regulatory_halt_or_monitoring_probability,
        post_halt_collapsed_cb_price_100,
        expected_regulatory_drawdown_loss_100,
        expected_post_risk_cb_price_100,
    };
    if [
        report.effective_free_float_par_million_yuan,
        report.effective_free_float_market_value_million_yuan,
        report.nominal_daily_turnover_multiple,
        report.effective_float_daily_turnover_multiple,
        report.fundamental_intrinsic_anchor_100,
        report.fundamental_fair_cb_value_100,
        report.speculative_float_bubble_100,
        report.speculative_bubble_share_of_price_ratio,
        report.regulatory_surveillance_intensity_score,
        report.implied_regulatory_halt_or_monitoring_probability,
        report.post_halt_collapsed_cb_price_100,
        report.expected_regulatory_drawdown_loss_100,
        report.expected_post_risk_cb_price_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "speculative-float turnover result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHolderStructureChipOverhangSpec {
    pub total_outstanding_par_million_yuan: f64,
    pub major_shareholder_unsold_par_fraction: f64,
    pub institutional_bond_fund_par_fraction: f64,
    pub average_daily_turnover_par_million_yuan: f64,
    pub insider_planned_sell_fraction_over_20_days: f64,
    pub stress_bond_fund_redemption_liquidation_fraction: f64,
    pub price_impact_bps_per_ten_pct_adv_sold: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHolderStructureChipOverhangReport {
    pub locked_or_concentrated_par_fraction: f64,
    pub effective_free_float_par_million_yuan: f64,
    pub insider_daily_sell_pressure_par_million_yuan: f64,
    pub insider_sell_to_adv_ratio: f64,
    pub estimated_insider_overhang_price_drag_bps: f64,
    pub stress_institutional_redemption_sell_par_million_yuan: f64,
    pub stress_redemption_to_adv_multiple: f64,
    pub stress_redemption_stampede_drawdown_bps: f64,
    pub chip_fragility_regime_code: u8,
}

pub fn evaluate_cb_holder_concentration_insider_overhang_and_redemption_stampede(
    spec: &CbHolderStructureChipOverhangSpec,
) -> Result<CbHolderStructureChipOverhangReport, crate::errors::CcbError> {
    let finite_domain = spec.total_outstanding_par_million_yuan.is_finite()
        && spec.major_shareholder_unsold_par_fraction.is_finite()
        && spec.institutional_bond_fund_par_fraction.is_finite()
        && spec.average_daily_turnover_par_million_yuan.is_finite()
        && spec.insider_planned_sell_fraction_over_20_days.is_finite()
        && spec
            .stress_bond_fund_redemption_liquidation_fraction
            .is_finite()
        && spec.price_impact_bps_per_ten_pct_adv_sold.is_finite()
        && spec.total_outstanding_par_million_yuan > 10.0
        && spec.total_outstanding_par_million_yuan <= 50_000.0
        && (0.0..=0.85).contains(&spec.major_shareholder_unsold_par_fraction)
        && (0.0..=0.85).contains(&spec.institutional_bond_fund_par_fraction)
        && spec.major_shareholder_unsold_par_fraction + spec.institutional_bond_fund_par_fraction
            <= 0.95
        && spec.average_daily_turnover_par_million_yuan > 0.5
        && spec.average_daily_turnover_par_million_yuan <= 20_000.0
        && (0.0..=1.0).contains(&spec.insider_planned_sell_fraction_over_20_days)
        && (0.0..=0.60).contains(&spec.stress_bond_fund_redemption_liquidation_fraction)
        && (1.0..=200.0).contains(&spec.price_impact_bps_per_ten_pct_adv_sold);
    if !finite_domain {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB holder concentration and redemption-stampede input is invalid".into(),
        ));
    }

    let locked_or_concentrated_par_fraction =
        spec.major_shareholder_unsold_par_fraction + spec.institutional_bond_fund_par_fraction;
    let effective_free_float_par_million_yuan = spec.total_outstanding_par_million_yuan
        * (1.0 - spec.major_shareholder_unsold_par_fraction);
    let insider_daily_sell_pressure_par_million_yuan = (spec.total_outstanding_par_million_yuan
        * spec.major_shareholder_unsold_par_fraction
        * spec.insider_planned_sell_fraction_over_20_days)
        / 20.0;
    let insider_sell_to_adv_ratio =
        insider_daily_sell_pressure_par_million_yuan / spec.average_daily_turnover_par_million_yuan;
    let estimated_insider_overhang_price_drag_bps =
        (insider_sell_to_adv_ratio / 0.10) * spec.price_impact_bps_per_ten_pct_adv_sold;
    let stress_institutional_redemption_sell_par_million_yuan = spec
        .total_outstanding_par_million_yuan
        * spec.institutional_bond_fund_par_fraction
        * spec.stress_bond_fund_redemption_liquidation_fraction;
    let stress_redemption_to_adv_multiple = stress_institutional_redemption_sell_par_million_yuan
        / spec.average_daily_turnover_par_million_yuan;
    let stress_redemption_stampede_drawdown_bps =
        (stress_redemption_to_adv_multiple / 0.10) * spec.price_impact_bps_per_ten_pct_adv_sold;
    let chip_fragility_regime_code =
        if stress_redemption_to_adv_multiple >= 1.5 || insider_sell_to_adv_ratio >= 0.30 {
            3
        } else if stress_redemption_to_adv_multiple >= 0.5 || insider_sell_to_adv_ratio >= 0.10 {
            2
        } else {
            1
        };

    let report = CbHolderStructureChipOverhangReport {
        locked_or_concentrated_par_fraction,
        effective_free_float_par_million_yuan,
        insider_daily_sell_pressure_par_million_yuan,
        insider_sell_to_adv_ratio,
        estimated_insider_overhang_price_drag_bps,
        stress_institutional_redemption_sell_par_million_yuan,
        stress_redemption_to_adv_multiple,
        stress_redemption_stampede_drawdown_bps,
        chip_fragility_regime_code,
    };
    let numeric_fields = [
        report.locked_or_concentrated_par_fraction,
        report.effective_free_float_par_million_yuan,
        report.insider_daily_sell_pressure_par_million_yuan,
        report.insider_sell_to_adv_ratio,
        report.estimated_insider_overhang_price_drag_bps,
        report.stress_institutional_redemption_sell_par_million_yuan,
        report.stress_redemption_to_adv_multiple,
        report.stress_redemption_stampede_drawdown_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB holder concentration and redemption-stampede result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSmallCapSpeculativeBubbleRiskSpec {
    pub market_cb_price_yuan: f64,
    pub conversion_parity_100: f64,
    pub pure_bond_floor_yuan: f64,
    pub model_fair_option_time_value_yuan: f64,
    pub remaining_outstanding_par_million_yuan: f64,
    pub daily_trading_turnover_million_yuan: f64,
    pub days_to_potential_soft_call_trigger: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSmallCapSpeculativeBubbleRiskReport {
    pub observed_conversion_premium_rate: f64,
    pub double_high_index_score: f64,
    pub fundamental_fair_cb_price_yuan: f64,
    pub speculative_bubble_overpricing_yuan: f64,
    pub speculative_bubble_fraction_of_price: f64,
    pub daily_float_turnover_velocity_multiple: f64,
    pub call_or_regulatory_clampdown_crash_drawdown_pct: f64,
    pub speculative_daemon_risk_tier_code: u8,
}

pub fn evaluate_cb_small_cap_speculative_bubble_and_clampdown_crash_risk(
    spec: &CbSmallCapSpeculativeBubbleRiskSpec,
) -> Result<CbSmallCapSpeculativeBubbleRiskReport, crate::errors::CcbError> {
    let valid = [
        spec.market_cb_price_yuan,
        spec.conversion_parity_100,
        spec.pure_bond_floor_yuan,
        spec.model_fair_option_time_value_yuan,
        spec.remaining_outstanding_par_million_yuan,
        spec.daily_trading_turnover_million_yuan,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (100.0..=600.0).contains(&spec.market_cb_price_yuan)
        && (40.0..=300.0).contains(&spec.conversion_parity_100)
        && (60.0..=120.0).contains(&spec.pure_bond_floor_yuan)
        && (1.0..=60.0).contains(&spec.model_fair_option_time_value_yuan)
        && (10.0..=5_000.0).contains(&spec.remaining_outstanding_par_million_yuan)
        && (5.0..=50_000.0).contains(&spec.daily_trading_turnover_million_yuan)
        && spec.days_to_potential_soft_call_trigger <= 120;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB small-cap speculative bubble risk input is invalid".into(),
        ));
    }

    let observed_conversion_premium_rate =
        (spec.market_cb_price_yuan - spec.conversion_parity_100) / spec.conversion_parity_100;
    let double_high_index_score =
        spec.market_cb_price_yuan + 100.0 * observed_conversion_premium_rate;
    let fundamental_fair_cb_price_yuan = spec.conversion_parity_100.max(spec.pure_bond_floor_yuan)
        + spec.model_fair_option_time_value_yuan;
    let speculative_bubble_overpricing_yuan =
        (spec.market_cb_price_yuan - fundamental_fair_cb_price_yuan).max(0.0);
    let speculative_bubble_fraction_of_price =
        speculative_bubble_overpricing_yuan / spec.market_cb_price_yuan;
    let remaining_market_value_million =
        spec.remaining_outstanding_par_million_yuan * (spec.market_cb_price_yuan / 100.0);
    let daily_float_turnover_velocity_multiple =
        spec.daily_trading_turnover_million_yuan / remaining_market_value_million;
    let post_clampdown_anchor_yuan = spec.conversion_parity_100.max(spec.pure_bond_floor_yuan);
    let call_or_regulatory_clampdown_crash_drawdown_pct =
        ((spec.market_cb_price_yuan - post_clampdown_anchor_yuan) / spec.market_cb_price_yuan)
            .max(0.0);
    let speculative_daemon_risk_tier_code = if speculative_bubble_fraction_of_price >= 0.25
        && (spec.remaining_outstanding_par_million_yuan <= 300.0
            || daily_float_turnover_velocity_multiple >= 3.0)
    {
        3
    } else if double_high_index_score >= 175.0 || speculative_bubble_fraction_of_price >= 0.12 {
        2
    } else {
        1
    };
    let report = CbSmallCapSpeculativeBubbleRiskReport {
        observed_conversion_premium_rate,
        double_high_index_score,
        fundamental_fair_cb_price_yuan,
        speculative_bubble_overpricing_yuan,
        speculative_bubble_fraction_of_price,
        daily_float_turnover_velocity_multiple,
        call_or_regulatory_clampdown_crash_drawdown_pct,
        speculative_daemon_risk_tier_code,
    };
    let numeric_fields = [
        report.observed_conversion_premium_rate,
        report.double_high_index_score,
        report.fundamental_fair_cb_price_yuan,
        report.speculative_bubble_overpricing_yuan,
        report.speculative_bubble_fraction_of_price,
        report.daily_float_turnover_velocity_multiple,
        report.call_or_regulatory_clampdown_crash_drawdown_pct,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB small-cap speculative bubble risk result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for retail suitability attenuation and small-float speculative
/// velocity in Chinese convertible bonds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRetailSuitabilitySegmentationSpec {
    pub required_asset_threshold_ten_thousand_yuan: f64,
    pub required_experience_months: usize,
    pub remaining_free_float_par_million_yuan: f64,
    pub baseline_institutional_fair_price_per_100: f64,
    pub market_retail_leverage_sentiment_index: f64,
    pub pareto_wealth_tail_exponent: f64,
}

impl CbRetailSuitabilitySegmentationSpec {
    /// Resolve the institutional baseline through the validated per-100 bridge.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        required_asset_threshold_ten_thousand_yuan: f64,
        required_experience_months: usize,
        remaining_free_float_par_million_yuan: f64,
        market_retail_leverage_sentiment_index: f64,
        pareto_wealth_tail_exponent: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            required_asset_threshold_ten_thousand_yuan,
            required_experience_months,
            remaining_free_float_par_million_yuan,
            baseline_institutional_fair_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(1.0, 500.0),
            market_retail_leverage_sentiment_index,
            pareto_wealth_tail_exponent,
        };
        if !cb_retail_suitability_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB retail suitability segmentation input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Retail participation, turnover velocity, and small-float valuation
/// diagnostics after a suitability barrier is applied.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRetailSuitabilitySegmentationReport {
    pub qualifying_retail_account_fraction: f64,
    pub small_float_scarcity_multiplier: f64,
    pub expected_daily_turnover_velocity: f64,
    pub speculative_microstructure_premium_per_100: f64,
    pub suitability_adjusted_equilibrium_price_per_100: f64,
    pub star_board_vs_main_board_valuation_discount_per_100: f64,
    pub is_high_velocity_speculative_daemon_regime: bool,
}

fn cb_retail_suitability_inputs_valid(spec: &CbRetailSuitabilitySegmentationSpec) -> bool {
    let finite_fields = [
        spec.required_asset_threshold_ten_thousand_yuan,
        spec.remaining_free_float_par_million_yuan,
        spec.baseline_institutional_fair_price_per_100,
        spec.market_retail_leverage_sentiment_index,
        spec.pareto_wealth_tail_exponent,
    ];
    all_finite(&finite_fields)
        && (10.0..=500.0).contains(&spec.required_asset_threshold_ten_thousand_yuan)
        && (0..=120).contains(&spec.required_experience_months)
        && spec.remaining_free_float_par_million_yuan > 0.0
        && spec.remaining_free_float_par_million_yuan <= 50_000.0
        && spec.baseline_institutional_fair_price_per_100 > 0.0
        && spec.baseline_institutional_fair_price_per_100 <= 500.0
        && spec.market_retail_leverage_sentiment_index > 0.0
        && spec.market_retail_leverage_sentiment_index <= 10.0
        && (0.5..=3.0).contains(&spec.pareto_wealth_tail_exponent)
}

/// Evaluate the 100k versus 500k suitability barrier and its interaction with
/// Pareto wealth participation, float scarcity, and retail velocity.
pub fn evaluate_cb_retail_suitability_segmentation(
    spec: &CbRetailSuitabilitySegmentationSpec,
) -> Result<CbRetailSuitabilitySegmentationReport, crate::errors::CcbError> {
    if !cb_retail_suitability_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB retail suitability segmentation input is invalid".into(),
        ));
    }
    let experience_attenuation =
        (-0.015 * spec.required_experience_months.saturating_sub(12) as f64).exp();
    let qualifying_retail_account_fraction = (10.0
        / spec.required_asset_threshold_ten_thousand_yuan.max(10.0))
    .powf(spec.pareto_wealth_tail_exponent)
        * experience_attenuation;
    let small_float_scarcity_multiplier =
        (500.0 / spec.remaining_free_float_par_million_yuan.max(50.0)).powf(0.65);
    let expected_daily_turnover_velocity = 0.25
        * qualifying_retail_account_fraction
        * small_float_scarcity_multiplier
        * spec.market_retail_leverage_sentiment_index;
    let speculative_microstructure_premium_per_100 =
        12.0 * expected_daily_turnover_velocity.ln_1p();
    let suitability_adjusted_equilibrium_price_per_100 =
        spec.baseline_institutional_fair_price_per_100 + speculative_microstructure_premium_per_100;
    let main_board_account_fraction = experience_attenuation;
    let main_board_velocity = 0.25
        * main_board_account_fraction
        * small_float_scarcity_multiplier
        * spec.market_retail_leverage_sentiment_index;
    let main_board_premium = 12.0 * main_board_velocity.ln_1p();
    let star_board_vs_main_board_valuation_discount_per_100 =
        (main_board_premium - speculative_microstructure_premium_per_100).max(0.0);
    let report = CbRetailSuitabilitySegmentationReport {
        qualifying_retail_account_fraction,
        small_float_scarcity_multiplier,
        expected_daily_turnover_velocity,
        speculative_microstructure_premium_per_100,
        suitability_adjusted_equilibrium_price_per_100,
        star_board_vs_main_board_valuation_discount_per_100,
        is_high_velocity_speculative_daemon_regime: expected_daily_turnover_velocity >= 1.50
            && spec.remaining_free_float_par_million_yuan <= 250.0,
    };
    let numeric_fields = [
        report.qualifying_retail_account_fraction,
        report.small_float_scarcity_multiplier,
        report.expected_daily_turnover_velocity,
        report.speculative_microstructure_premium_per_100,
        report.suitability_adjusted_equilibrium_price_per_100,
        report.star_board_vs_main_board_valuation_discount_per_100,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB retail suitability segmentation result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Supplied fundamental/sentiment shocks and session-cap scenarios. The caps are
/// not a venue-rule lookup, and the sentiment fraction is not an estimated forecast.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEveningAnnouncementHeadlineSentimentShockSpec {
    pub pre_announcement_close_dirty_price_per_100: f64,
    pub fundamental_clause_repricing_return: f64,
    pub overnight_retail_sentiment_impulse_return: f64,
    pub opening_call_auction_return_cap: f64,
    pub daily_price_limit_return_cap: f64,
    pub intraday_sentiment_mean_reversion_fraction: f64,
    pub auction_order_imbalance_to_depth_ratio: f64,
    pub execution_slippage_per_imbalance_unit_bps: f64,
    pub round_trip_t0_commission_and_spread_bps: f64,
}

impl CbEveningAnnouncementHeadlineSentimentShockSpec {
    /// Use the effective dirty quote as the pre-announcement close. Shocks,
    /// session caps, and execution assumptions are not inferred from contract terms.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        fundamental_clause_repricing_return: f64,
        overnight_retail_sentiment_impulse_return: f64,
        opening_call_auction_return_cap: f64,
        daily_price_limit_return_cap: f64,
        intraday_sentiment_mean_reversion_fraction: f64,
        auction_order_imbalance_to_depth_ratio: f64,
        execution_slippage_per_imbalance_unit_bps: f64,
        round_trip_t0_commission_and_spread_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            pre_announcement_close_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            fundamental_clause_repricing_return,
            overnight_retail_sentiment_impulse_return,
            opening_call_auction_return_cap,
            daily_price_limit_return_cap,
            intraday_sentiment_mean_reversion_fraction,
            auction_order_imbalance_to_depth_ratio,
            execution_slippage_per_imbalance_unit_bps,
            round_trip_t0_commission_and_spread_bps,
        };
        evaluate_cb_evening_announcement_headline_sentiment_shock(&candidate)?;
        Ok(candidate)
    }
}

/// Opening truncation and conditional intraday drift, with direction +1 for a
/// positive return, -1 for a negative return, and zero when costs exhaust the edge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEveningAnnouncementHeadlineSentimentShockReport {
    pub unconstrained_desired_open_return: f64,
    pub realized_call_auction_open_return: f64,
    pub realized_call_auction_open_price_per_100: f64,
    pub is_call_auction_capped_by_exchange_cage: bool,
    pub unexecuted_auction_truncation_backlog_return: f64,
    pub expected_intraday_sentiment_fade_return: f64,
    pub expected_open_to_close_intraday_return: f64,
    pub expected_closing_dirty_price_per_100: f64,
    pub total_execution_and_imbalance_slippage_bps: f64,
    pub net_intraday_t0_post_open_strategy_edge_bps: f64,
    pub recommended_post_open_t0_direction: i8,
}

/// Clear a bounded opening shock, then release daily-bounded backlog and fade
/// retail sentiment. Intraday return is rebased to the open, not the prior close;
/// a negative direction presumes a feasible sale or short and does not provide one.
pub fn evaluate_cb_evening_announcement_headline_sentiment_shock(
    spec: &CbEveningAnnouncementHeadlineSentimentShockSpec,
) -> Result<CbEveningAnnouncementHeadlineSentimentShockReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.pre_announcement_close_dirty_price_per_100,
        spec.fundamental_clause_repricing_return,
        spec.overnight_retail_sentiment_impulse_return,
        spec.opening_call_auction_return_cap,
        spec.daily_price_limit_return_cap,
        spec.intraday_sentiment_mean_reversion_fraction,
        spec.auction_order_imbalance_to_depth_ratio,
        spec.execution_slippage_per_imbalance_unit_bps,
        spec.round_trip_t0_commission_and_spread_bps,
    ];
    if !all_finite(&finite_fields)
        || !(spec.pre_announcement_close_dirty_price_per_100 > 40.0
            && spec.pre_announcement_close_dirty_price_per_100 <= 500.0
            && (-0.35..=0.35).contains(&spec.fundamental_clause_repricing_return)
            && (-0.25..=0.25).contains(&spec.overnight_retail_sentiment_impulse_return)
            && spec.opening_call_auction_return_cap > 0.01
            && spec.opening_call_auction_return_cap <= 0.30
            && (0.10..=0.30).contains(&spec.daily_price_limit_return_cap)
            && spec.opening_call_auction_return_cap <= spec.daily_price_limit_return_cap
            && (0.0..=1.0).contains(&spec.intraday_sentiment_mean_reversion_fraction)
            && (0.0..=10.0).contains(&spec.auction_order_imbalance_to_depth_ratio)
            && (0.0..=50.0).contains(&spec.execution_slippage_per_imbalance_unit_bps)
            && (0.0..=150.0).contains(&spec.round_trip_t0_commission_and_spread_bps))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB evening announcement headline sentiment shock input is invalid".into(),
        ));
    }
    let unconstrained_desired_open_return =
        spec.fundamental_clause_repricing_return + spec.overnight_retail_sentiment_impulse_return;
    let realized_call_auction_open_return = unconstrained_desired_open_return.clamp(
        -spec.opening_call_auction_return_cap,
        spec.opening_call_auction_return_cap,
    );
    let realized_call_auction_open_price_per_100 =
        spec.pre_announcement_close_dirty_price_per_100 * (1.0 + realized_call_auction_open_return);
    let is_call_auction_capped_by_exchange_cage =
        unconstrained_desired_open_return.abs() > spec.opening_call_auction_return_cap;
    let daily_bounded_return = unconstrained_desired_open_return.clamp(
        -spec.daily_price_limit_return_cap,
        spec.daily_price_limit_return_cap,
    );
    let unexecuted_auction_truncation_backlog_return =
        daily_bounded_return - realized_call_auction_open_return;
    let expected_intraday_sentiment_fade_return = -spec.intraday_sentiment_mean_reversion_fraction
        * spec.overnight_retail_sentiment_impulse_return;
    let close_return_from_prev = (realized_call_auction_open_return
        + unexecuted_auction_truncation_backlog_return
        + expected_intraday_sentiment_fade_return)
        .clamp(
            -spec.daily_price_limit_return_cap,
            spec.daily_price_limit_return_cap,
        );
    let expected_closing_dirty_price_per_100 =
        spec.pre_announcement_close_dirty_price_per_100 * (1.0 + close_return_from_prev);
    let expected_open_to_close_intraday_return =
        expected_closing_dirty_price_per_100 / realized_call_auction_open_price_per_100 - 1.0;
    let total_execution_and_imbalance_slippage_bps = spec.round_trip_t0_commission_and_spread_bps
        + spec.auction_order_imbalance_to_depth_ratio
            * spec.execution_slippage_per_imbalance_unit_bps;
    let net_intraday_t0_post_open_strategy_edge_bps = 10_000.0
        * expected_open_to_close_intraday_return.abs()
        - total_execution_and_imbalance_slippage_bps;
    let recommended_post_open_t0_direction = if net_intraday_t0_post_open_strategy_edge_bps > 0.0 {
        if expected_open_to_close_intraday_return > 0.0 {
            1
        } else if expected_open_to_close_intraday_return < 0.0 {
            -1
        } else {
            0
        }
    } else {
        0
    };
    let report = CbEveningAnnouncementHeadlineSentimentShockReport {
        unconstrained_desired_open_return,
        realized_call_auction_open_return,
        realized_call_auction_open_price_per_100,
        is_call_auction_capped_by_exchange_cage,
        unexecuted_auction_truncation_backlog_return,
        expected_intraday_sentiment_fade_return,
        expected_open_to_close_intraday_return,
        expected_closing_dirty_price_per_100,
        total_execution_and_imbalance_slippage_bps,
        net_intraday_t0_post_open_strategy_edge_bps,
        recommended_post_open_t0_direction,
    };
    if [
        report.unconstrained_desired_open_return,
        report.realized_call_auction_open_return,
        report.realized_call_auction_open_price_per_100,
        report.unexecuted_auction_truncation_backlog_return,
        report.expected_intraday_sentiment_fade_return,
        report.expected_open_to_close_intraday_return,
        report.expected_closing_dirty_price_per_100,
        report.total_execution_and_imbalance_slippage_bps,
        report.net_intraday_t0_post_open_strategy_edge_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB evening announcement headline sentiment shock result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Small-float speculative turnover and coordinated-exit stress assumptions.
/// Annual volatility is validated context, not an input to the supplied hazard.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHighPriceSpeculativeFloatControlAndTurnaroundVelocitySpec {
    pub total_outstanding_par_million_yuan: f64,
    pub locked_insider_and_pledged_par_fraction: f64,
    pub current_speculative_cb_price_per_100: f64,
    pub fundamental_fair_cb_value_per_100: f64,
    pub top5_dragon_tiger_seat_net_buy_share_of_float: f64,
    pub daily_t0_turnover_multiple_of_free_float: f64,
    pub intraday_round_trip_volatility_annual: f64,
    pub is_placed_on_exchange_key_monitoring_list: bool,
    pub seat_coordinated_exit_dump_fraction: f64,
    pub retail_bid_depth_absorption_fraction_of_float: f64,
}

impl CbHighPriceSpeculativeFloatControlAndTurnaroundVelocitySpec {
    /// Bridge the dirty quote and surface volatility (30% when absent), without
    /// clamping. Fair value and trading assumptions remain caller supplied.
    /// Resolved per-unit principal is the existing million-yuan float proxy;
    /// replace it with observed issue-level par when available.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        locked_insider_and_pledged_par_fraction: f64,
        fundamental_fair_cb_value_per_100: f64,
        top5_dragon_tiger_seat_net_buy_share_of_float: f64,
        daily_t0_turnover_multiple_of_free_float: f64,
        is_placed_on_exchange_key_monitoring_list: bool,
        seat_coordinated_exit_dump_fraction: f64,
        retail_bid_depth_absorption_fraction_of_float: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            total_outstanding_par_million_yuan: ctx.contract.state.outstanding_principal,
            locked_insider_and_pledged_par_fraction,
            current_speculative_cb_price_per_100: bridge.effective_dirty_price_per_100,
            fundamental_fair_cb_value_per_100,
            top5_dragon_tiger_seat_net_buy_share_of_float,
            daily_t0_turnover_multiple_of_free_float,
            intraday_round_trip_volatility_annual: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility),
            is_placed_on_exchange_key_monitoring_list,
            seat_coordinated_exit_dump_fraction,
            retail_bid_depth_absorption_fraction_of_float,
        };
        evaluate_cb_high_price_speculative_float_control_and_turnaround_velocity(&candidate)?;
        Ok(candidate)
    }
}

/// Model cornering, intervention, and bubble-collapse diagnostics.
/// Premium and drawdown fields are fractions; notionals are in million yuan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHighPriceSpeculativeFloatControlAndTurnaroundVelocityReport {
    pub effective_free_float_par_million_yuan: f64,
    pub effective_free_float_market_value_million_yuan: f64,
    pub speculative_bubble_overvaluation_per_100: f64,
    pub speculative_bubble_premium_over_fair_pct: f64,
    pub daily_turnover_notional_million_yuan: f64,
    pub hot_money_float_cornering_index: f64,
    pub exchange_regulatory_intervention_hazard_prob: f64,
    pub seat_dump_to_bid_depth_imbalance_multiple: f64,
    pub post_monitoring_crash_price_per_100: f64,
    pub expected_speculative_bubble_drawdown_pct: f64,
    pub is_extreme_speculative_monster_cb_regime: bool,
}

fn cb_high_price_speculative_float_control_inputs_valid(
    spec: &CbHighPriceSpeculativeFloatControlAndTurnaroundVelocitySpec,
) -> bool {
    [
        spec.total_outstanding_par_million_yuan,
        spec.locked_insider_and_pledged_par_fraction,
        spec.current_speculative_cb_price_per_100,
        spec.fundamental_fair_cb_value_per_100,
        spec.top5_dragon_tiger_seat_net_buy_share_of_float,
        spec.daily_t0_turnover_multiple_of_free_float,
        spec.intraday_round_trip_volatility_annual,
        spec.seat_coordinated_exit_dump_fraction,
        spec.retail_bid_depth_absorption_fraction_of_float,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (10.0..=5_000.0).contains(&spec.total_outstanding_par_million_yuan)
        && (0.0..=0.90).contains(&spec.locked_insider_and_pledged_par_fraction)
        && (100.0..=600.0).contains(&spec.current_speculative_cb_price_per_100)
        && (70.0..=400.0).contains(&spec.fundamental_fair_cb_value_per_100)
        && spec.fundamental_fair_cb_value_per_100 <= spec.current_speculative_cb_price_per_100
        && (0.01..=0.85).contains(&spec.top5_dragon_tiger_seat_net_buy_share_of_float)
        && (0.1..=35.0).contains(&spec.daily_t0_turnover_multiple_of_free_float)
        && (0.10..=3.00).contains(&spec.intraday_round_trip_volatility_annual)
        && (0.05..=1.00).contains(&spec.seat_coordinated_exit_dump_fraction)
        && (0.01..=0.50).contains(&spec.retail_bid_depth_absorption_fraction_of_float)
}

/// Stress the bubble above fair value with seat-dump/bid-depth imbalance.
/// Key monitoring forces the scenario hazard to one, not a measured crash
/// probability; this function neither identifies seats nor predicts enforcement.
pub fn evaluate_cb_high_price_speculative_float_control_and_turnaround_velocity(
    spec: &CbHighPriceSpeculativeFloatControlAndTurnaroundVelocitySpec,
) -> Result<CbHighPriceSpeculativeFloatControlAndTurnaroundVelocityReport, crate::errors::CcbError>
{
    if !cb_high_price_speculative_float_control_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB high-price speculative float control input is invalid".into(),
        ));
    }
    let effective_free_float_par_million_yuan = spec.total_outstanding_par_million_yuan
        * (1.0 - spec.locked_insider_and_pledged_par_fraction);
    let effective_free_float_market_value_million_yuan =
        effective_free_float_par_million_yuan * (spec.current_speculative_cb_price_per_100 / 100.0);
    let speculative_bubble_overvaluation_per_100 = (spec.current_speculative_cb_price_per_100
        - spec.fundamental_fair_cb_value_per_100)
        .max(0.0);
    let speculative_bubble_premium_over_fair_pct =
        speculative_bubble_overvaluation_per_100 / spec.fundamental_fair_cb_value_per_100;
    let daily_turnover_notional_million_yuan = effective_free_float_market_value_million_yuan
        * spec.daily_t0_turnover_multiple_of_free_float;
    let float_scarcity_multiplier = (200.0 / effective_free_float_par_million_yuan.max(20.0))
        .sqrt()
        .clamp(0.5, 3.0);
    let hot_money_float_cornering_index = (spec.top5_dragon_tiger_seat_net_buy_share_of_float
        * float_scarcity_multiplier
        * (1.0 + 0.05 * spec.daily_t0_turnover_multiple_of_free_float))
        .clamp(0.0, 5.0);
    let base_hazard = 0.25 * (speculative_bubble_premium_over_fair_pct / 0.50).min(1.5)
        + 0.25 * (spec.daily_t0_turnover_multiple_of_free_float / 10.0).min(1.5)
        + 0.20 * (hot_money_float_cornering_index / 1.5).min(1.5);
    let exchange_regulatory_intervention_hazard_prob =
        if spec.is_placed_on_exchange_key_monitoring_list {
            1.0
        } else {
            base_hazard.clamp(0.02, 0.95)
        };
    let seat_dump_par_fraction_of_float = spec.top5_dragon_tiger_seat_net_buy_share_of_float
        * spec.seat_coordinated_exit_dump_fraction;
    let seat_dump_to_bid_depth_imbalance_multiple =
        seat_dump_par_fraction_of_float / spec.retail_bid_depth_absorption_fraction_of_float;
    let bubble_collapse_fraction = (exchange_regulatory_intervention_hazard_prob
        * (1.0 - (-0.65 * seat_dump_to_bid_depth_imbalance_multiple).exp()))
    .clamp(0.0, 0.98);
    let post_monitoring_crash_price_per_100 = (spec.current_speculative_cb_price_per_100
        - bubble_collapse_fraction * speculative_bubble_overvaluation_per_100)
        .max(spec.fundamental_fair_cb_value_per_100);
    let expected_speculative_bubble_drawdown_pct = (spec.current_speculative_cb_price_per_100
        - post_monitoring_crash_price_per_100)
        / spec.current_speculative_cb_price_per_100;
    let is_extreme_speculative_monster_cb_regime = effective_free_float_par_million_yuan <= 250.0
        && speculative_bubble_premium_over_fair_pct >= 0.35
        && spec.daily_t0_turnover_multiple_of_free_float >= 5.0;
    let report = CbHighPriceSpeculativeFloatControlAndTurnaroundVelocityReport {
        effective_free_float_par_million_yuan,
        effective_free_float_market_value_million_yuan,
        speculative_bubble_overvaluation_per_100,
        speculative_bubble_premium_over_fair_pct,
        daily_turnover_notional_million_yuan,
        hot_money_float_cornering_index,
        exchange_regulatory_intervention_hazard_prob,
        seat_dump_to_bid_depth_imbalance_multiple,
        post_monitoring_crash_price_per_100,
        expected_speculative_bubble_drawdown_pct,
        is_extreme_speculative_monster_cb_regime,
    };
    if [
        report.effective_free_float_par_million_yuan,
        report.effective_free_float_market_value_million_yuan,
        report.speculative_bubble_overvaluation_per_100,
        report.speculative_bubble_premium_over_fair_pct,
        report.daily_turnover_notional_million_yuan,
        report.hot_money_float_cornering_index,
        report.exchange_regulatory_intervention_hazard_prob,
        report.seat_dump_to_bid_depth_imbalance_multiple,
        report.post_monitoring_crash_price_per_100,
        report.expected_speculative_bubble_drawdown_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB high-price speculative float control result is non-finite".into(),
        ));
    }
    Ok(report)
}
