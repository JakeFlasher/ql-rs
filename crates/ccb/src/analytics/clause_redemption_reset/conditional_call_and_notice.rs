//! Conditional soft-call counters, day-15 board call binary games, non-redemption commitment and recount windows, redemption notice cliffs, and call-driven conversion supply floods.

use crate::analytics::CbAnalyticsContext;
use crate::analytics::common::{all_finite, cash_products, reported_call, validated_bridge};
use ql_ad::ScaledJetCoeff;
use ql_math::scaled_math::{log_ratio, mul_ratio};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRedemptionAnnouncementCliffSpec {
    pub spot_price: f64,
    pub conversion_price: f64,
    pub bond_clean_price: f64,
    pub pure_bond_floor_100: f64,
    pub remaining_maturity_years: f64,
    pub non_call_commitment_months: usize,
    pub stock_volatility: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub outstanding_cb_par_cny: f64,
    pub stock_free_float_market_cap_cny: f64,
    pub post_call_conversion_sell_fraction: f64,
    pub stock_price_impact_elasticity: f64,
    pub post_call_arbitrage_discount_rate: f64,
    pub controlling_shareholder_cb_holding_ratio: f64,
    pub fundraising_project_completion_ratio: f64,
}

impl CbRedemptionAnnouncementCliffSpec {
    /// Bridge current prices, floor, remaining maturity and its zero rate, with
    /// a 30% volatility fallback. Six months of non-call protection, zero dividend
    /// yield, aggregate par/free float and selling/board inputs are illustrative;
    /// this does not infer an actual announcement or commitment from maturity.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            spot_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            bond_clean_price: bridge.effective_clean_price_per_100,
            pure_bond_floor_100: bridge.engine_bond_floor_per_100,
            remaining_maturity_years: bridge.remaining_maturity_years,
            non_call_commitment_months: 6,
            stock_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility),
            risk_free_rate: ctx
                .market
                .discount_view(crate::market::CurveExtrapolation::FlatForward)
                .zero_rate(bridge.remaining_maturity_years)?,
            dividend_yield: 0.0,
            outstanding_cb_par_cny: 1_000_000_000.0,
            stock_free_float_market_cap_cny: 10_000_000_000.0,
            post_call_conversion_sell_fraction: 0.50,
            stock_price_impact_elasticity: 1.0,
            post_call_arbitrage_discount_rate: 0.01,
            controlling_shareholder_cb_holding_ratio: 0.20,
            fundraising_project_completion_ratio: 0.80,
        };
        evaluate_cb_redemption_announcement_cliff(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRedemptionAnnouncementCliffReport {
    pub pre_announcement_parity: f64,
    pub pre_announcement_premium_rate: f64,
    pub post_call_stock_dilution_impact_pct: f64,
    pub post_call_equilibrium_parity: f64,
    pub post_call_exercised_bond_price: f64,
    pub call_exercised_cliff_return_pct: f64,
    pub non_call_protection_option_value_100: f64,
    pub post_waiver_fair_bond_price: f64,
    pub call_waived_return_pct: f64,
    pub board_call_exercise_probability: f64,
    pub expected_event_adjusted_bond_price: f64,
    pub expected_event_return_bps: f64,
}

pub fn evaluate_cb_redemption_announcement_cliff(
    spec: &CbRedemptionAnnouncementCliffSpec,
) -> Result<CbRedemptionAnnouncementCliffReport, crate::errors::CcbError> {
    let floating_inputs = [
        spec.spot_price,
        spec.conversion_price,
        spec.bond_clean_price,
        spec.pure_bond_floor_100,
        spec.remaining_maturity_years,
        spec.stock_volatility,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.outstanding_cb_par_cny,
        spec.stock_free_float_market_cap_cny,
        spec.post_call_conversion_sell_fraction,
        spec.stock_price_impact_elasticity,
        spec.post_call_arbitrage_discount_rate,
        spec.controlling_shareholder_cb_holding_ratio,
        spec.fundraising_project_completion_ratio,
    ];
    if !all_finite(&floating_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "redemption cliff inputs must be finite".into(),
        ));
    }
    if spec.spot_price <= 0.0
        || spec.conversion_price <= 0.0
        || spec.bond_clean_price <= 0.0
        || spec.pure_bond_floor_100 <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "spot, conversion, bond, and floor prices must be positive".into(),
        ));
    }
    if spec.remaining_maturity_years <= 0.0 || spec.remaining_maturity_years > 6.0 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "remaining maturity must be in (0, 6] years".into(),
        ));
    }
    if !(3..=12).contains(&spec.non_call_commitment_months) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "non-call commitment must be between three and twelve months".into(),
        ));
    }
    if spec.stock_volatility <= 0.0 || spec.stock_volatility >= 3.0 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "stock volatility must be in (0, 3)".into(),
        ));
    }
    if spec.dividend_yield < 0.0
        || spec.outstanding_cb_par_cny <= 0.0
        || spec.stock_free_float_market_cap_cny <= 0.0
        || !(0.0..=1.0).contains(&spec.post_call_conversion_sell_fraction)
        || !(0.0..=2.0).contains(&spec.stock_price_impact_elasticity)
        || !(0.0..=0.05).contains(&spec.post_call_arbitrage_discount_rate)
        || !(0.0..=1.0).contains(&spec.controlling_shareholder_cb_holding_ratio)
        || !(0.0..=1.0).contains(&spec.fundraising_project_completion_ratio)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "redemption cliff inputs are outside their domains".into(),
        ));
    }

    let pre_announcement_parity = mul_ratio(100., spec.spot_price, spec.conversion_price);
    let pre_announcement_premium_rate =
        (spec.bond_clean_price - pre_announcement_parity) / pre_announcement_parity;
    let post_call_stock_dilution_impact_pct =
        (ScaledJetCoeff::from_f64(spec.outstanding_cb_par_cny)
            * spec.post_call_conversion_sell_fraction
            * spec.stock_price_impact_elasticity
            / spec.stock_free_float_market_cap_cny)
            .to_f64()
            .clamp(0.0, 0.30);
    let post_call_equilibrium_parity =
        pre_announcement_parity * (1.0 - post_call_stock_dilution_impact_pct);
    let post_call_exercised_bond_price =
        post_call_equilibrium_parity * (1.0 - spec.post_call_arbitrage_discount_rate);
    let call_exercised_cliff_return_pct =
        (post_call_exercised_bond_price - spec.bond_clean_price) / spec.bond_clean_price;

    let tau_protect =
        (spec.non_call_commitment_months as f64 / 12.0).min(spec.remaining_maturity_years);
    let non_call_protection_option_value_100 = ql_vol::black_scholes_price(
        pre_announcement_parity,
        100.,
        spec.stock_volatility,
        tau_protect,
        spec.risk_free_rate,
        spec.dividend_yield,
        true,
    );
    let post_waiver_fair_bond_price = pre_announcement_parity
        .max(spec.pure_bond_floor_100 + non_call_protection_option_value_100);
    let call_waived_return_pct =
        (post_waiver_fair_bond_price - spec.bond_clean_price) / spec.bond_clean_price;

    let maturity_urgency = (1.0 - (spec.remaining_maturity_years / 6.0).clamp(0.0, 1.0)).powi(2);
    let project_readiness = spec.fundraising_project_completion_ratio;
    let insider_premium_preservation_brake =
        1.0 - 0.70 * spec.controlling_shareholder_cb_holding_ratio;
    let board_call_exercise_probability =
        ((0.25 + 0.45 * maturity_urgency + 0.30 * project_readiness)
            * insider_premium_preservation_brake)
            .clamp(0.0, 1.0);
    let expected_event_adjusted_bond_price = board_call_exercise_probability
        * post_call_exercised_bond_price
        + (1.0 - board_call_exercise_probability) * post_waiver_fair_bond_price;
    let expected_event_return_bps = 10_000.0
        * (expected_event_adjusted_bond_price - spec.bond_clean_price)
        / spec.bond_clean_price;

    let report = CbRedemptionAnnouncementCliffReport {
        pre_announcement_parity,
        pre_announcement_premium_rate,
        post_call_stock_dilution_impact_pct,
        post_call_equilibrium_parity,
        post_call_exercised_bond_price,
        call_exercised_cliff_return_pct,
        non_call_protection_option_value_100,
        post_waiver_fair_bond_price,
        call_waived_return_pct,
        board_call_exercise_probability,
        expected_event_adjusted_bond_price,
        expected_event_return_bps,
    };
    if [
        report.pre_announcement_parity,
        report.pre_announcement_premium_rate,
        report.post_call_stock_dilution_impact_pct,
        report.post_call_equilibrium_parity,
        report.post_call_exercised_bond_price,
        report.call_exercised_cliff_return_pct,
        report.non_call_protection_option_value_100,
        report.post_waiver_fair_bond_price,
        report.call_waived_return_pct,
        report.board_call_exercise_probability,
        report.expected_event_adjusted_bond_price,
        report.expected_event_return_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "redemption cliff result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for prospectus soft-call counter interruption and rolling-window
/// count-reset analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSoftCallCounterInterruptionGameSpec {
    pub current_stock_price: f64,
    pub conversion_price: f64,
    pub soft_call_trigger_ratio: f64,
    pub required_qualifying_days: usize,
    pub rolling_window_days: usize,
    pub accumulated_qualifying_days: usize,
    pub elapsed_window_days: usize,
    pub current_cb_market_price_100: f64,
    pub forced_call_notice_compressed_premium_ratio: f64,
    pub counter_interruption_preserved_premium_ratio: f64,
    pub daily_stock_log_volatility: f64,
}

impl CbSoftCallCounterInterruptionGameSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        soft_call_trigger_ratio: f64,
        required_qualifying_days: usize,
        rolling_window_days: usize,
        accumulated_qualifying_days: usize,
        elapsed_window_days: usize,
        forced_call_notice_compressed_premium_ratio: f64,
        counter_interruption_preserved_premium_ratio: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let annual_vol = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.35, |s| s.flat_volatility);
        let spec = Self {
            current_stock_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            soft_call_trigger_ratio,
            required_qualifying_days,
            rolling_window_days,
            accumulated_qualifying_days,
            elapsed_window_days,
            daily_stock_log_volatility: (annual_vol / 252.0_f64.sqrt()).clamp(0.001, 0.20),
            current_cb_market_price_100: bridge.effective_dirty_price_per_100.clamp(90.0, 400.0),
            forced_call_notice_compressed_premium_ratio,
            counter_interruption_preserved_premium_ratio,
        };
        let _ = evaluate_cb_soft_call_counter_interruption_and_window_game(&spec)?;
        Ok(spec)
    }
}

/// Report from the soft-call count-reset/window-gaming analyzer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSoftCallCounterInterruptionGameReport {
    pub trigger_stock_price: f64,
    pub conversion_parity_100: f64,
    pub remaining_needed_qualifying_days: usize,
    pub remaining_window_days: usize,
    pub max_allowable_miss_days_in_current_window: usize,
    pub is_knife_edge_must_qualify_every_remaining_day: bool,
    pub stock_buffer_over_trigger_ratio: f64,
    pub single_day_qualify_probability: f64,
    pub single_day_interruption_probability: f64,
    pub window_call_trigger_completion_probability: f64,
    pub window_counter_interruption_probability: f64,
    pub forced_call_post_notice_cb_price_100: f64,
    pub interrupted_counter_cb_price_100: f64,
    pub premium_preservation_spread_100: f64,
    pub probability_weighted_expected_cb_price_100: f64,
    pub expected_mark_to_market_return_ratio: f64,
}

/// Quantify the probability of completing a 15/30-style soft-call window and
/// the value preserved when holders interrupt the count before notice.
/// The remaining daily indicators are independent draws with the same
/// one-day probability implied by today's spot.
pub fn evaluate_cb_soft_call_counter_interruption_and_window_game(
    spec: &CbSoftCallCounterInterruptionGameSpec,
) -> Result<CbSoftCallCounterInterruptionGameReport, crate::errors::CcbError> {
    if !spec.current_stock_price.is_finite()
        || spec.current_stock_price <= 0.0
        || !spec.conversion_price.is_finite()
        || spec.conversion_price <= 0.0
        || !spec.soft_call_trigger_ratio.is_finite()
        || !(1.10..=1.60).contains(&spec.soft_call_trigger_ratio)
        || !(5..=30).contains(&spec.required_qualifying_days)
        || !(spec.required_qualifying_days..=60).contains(&spec.rolling_window_days)
        || spec.accumulated_qualifying_days >= spec.required_qualifying_days
        || spec.elapsed_window_days < spec.accumulated_qualifying_days
        || spec.elapsed_window_days >= spec.rolling_window_days
        || !spec.current_cb_market_price_100.is_finite()
        || !(90.0..=400.0).contains(&spec.current_cb_market_price_100)
        || !spec.forced_call_notice_compressed_premium_ratio.is_finite()
        || !(-0.05..=0.15).contains(&spec.forced_call_notice_compressed_premium_ratio)
        || !spec
            .counter_interruption_preserved_premium_ratio
            .is_finite()
        || spec.counter_interruption_preserved_premium_ratio
            <= spec.forced_call_notice_compressed_premium_ratio
        || spec.counter_interruption_preserved_premium_ratio > 1.0
        || !spec.daily_stock_log_volatility.is_finite()
        || !(0.001..=0.20).contains(&spec.daily_stock_log_volatility)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "soft-call counter-interruption inputs are outside their domains".into(),
        ));
    }

    let trigger_stock_price = spec.conversion_price * spec.soft_call_trigger_ratio;
    let conversion_parity_100 = mul_ratio(100.0, spec.current_stock_price, spec.conversion_price);
    let remaining_needed_qualifying_days =
        spec.required_qualifying_days - spec.accumulated_qualifying_days;
    let remaining_window_days = spec.rolling_window_days - spec.elapsed_window_days;
    let max_allowable_miss_days_in_current_window =
        remaining_window_days.saturating_sub(remaining_needed_qualifying_days);
    let is_knife_edge_must_qualify_every_remaining_day =
        remaining_window_days == remaining_needed_qualifying_days;
    let stock_buffer_over_trigger_ratio =
        (spec.current_stock_price - trigger_stock_price) / trigger_stock_price;
    let single_day_qualify_z = (log_ratio(spec.current_stock_price, trigger_stock_price)
        - 0.5 * spec.daily_stock_log_volatility * spec.daily_stock_log_volatility)
        / spec.daily_stock_log_volatility;
    let single_day_qualify_probability = ql_math::norm_cdf(single_day_qualify_z);
    let single_day_interruption_probability = ql_math::norm_cdf(-single_day_qualify_z);

    // P(X >= k) = I_p(k, n-k+1). Evaluate from the rarer daily event so
    // neither the input nor the small window tail is lost to subtraction.
    let (window_call_trigger_completion_probability, window_counter_interruption_probability) =
        if remaining_window_days < remaining_needed_qualifying_days {
            (0., 1.)
        } else {
            let k = remaining_needed_qualifying_days as f64;
            let misses = (max_allowable_miss_days_in_current_window + 1) as f64;
            if single_day_qualify_z > 0. {
                ql_math::try_incomplete_beta_tails_f64(
                    misses,
                    k,
                    single_day_interruption_probability,
                )
                .map(|(miss, success)| (success, miss))
            } else {
                ql_math::try_incomplete_beta_tails_f64(k, misses, single_day_qualify_probability)
            }
            .map_err(|_| {
                crate::errors::CcbError::InvalidMarketData(
                    "soft-call completion probability could not be calculated".into(),
                )
            })?
        };
    let forced_call_post_notice_cb_price_100 =
        conversion_parity_100 * (1.0 + spec.forced_call_notice_compressed_premium_ratio);
    let interrupted_counter_cb_price_100 =
        conversion_parity_100 * (1.0 + spec.counter_interruption_preserved_premium_ratio);
    let premium_preservation_spread_100 = conversion_parity_100
        * (spec.counter_interruption_preserved_premium_ratio
            - spec.forced_call_notice_compressed_premium_ratio);
    let (base, adjustment) =
        if window_call_trigger_completion_probability >= window_counter_interruption_probability {
            (
                forced_call_post_notice_cb_price_100,
                window_counter_interruption_probability * premium_preservation_spread_100,
            )
        } else {
            (
                interrupted_counter_cb_price_100,
                -window_call_trigger_completion_probability * premium_preservation_spread_100,
            )
        };
    let probability_weighted_expected_cb_price_100 = base + adjustment;
    let expected_mark_to_market_return_ratio =
        (base - spec.current_cb_market_price_100 + adjustment) / spec.current_cb_market_price_100;
    let report = CbSoftCallCounterInterruptionGameReport {
        trigger_stock_price,
        conversion_parity_100,
        remaining_needed_qualifying_days,
        remaining_window_days,
        max_allowable_miss_days_in_current_window,
        is_knife_edge_must_qualify_every_remaining_day,
        stock_buffer_over_trigger_ratio,
        single_day_qualify_probability,
        single_day_interruption_probability,
        window_call_trigger_completion_probability,
        window_counter_interruption_probability,
        forced_call_post_notice_cb_price_100,
        interrupted_counter_cb_price_100,
        premium_preservation_spread_100,
        probability_weighted_expected_cb_price_100,
        expected_mark_to_market_return_ratio,
    };
    if [
        report.trigger_stock_price,
        report.conversion_parity_100,
        report.stock_buffer_over_trigger_ratio,
        report.single_day_qualify_probability,
        report.single_day_interruption_probability,
        report.window_call_trigger_completion_probability,
        report.window_counter_interruption_probability,
        report.forced_call_post_notice_cb_price_100,
        report.interrupted_counter_cb_price_100,
        report.premium_preservation_spread_100,
        report.probability_weighted_expected_cb_price_100,
        report.expected_mark_to_market_return_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "soft-call counter-interruption result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRedemptionNoticeCliffSpec {
    pub outstanding_cb_par_at_notice_million_yuan: f64,
    pub pre_notice_cb_market_price: f64,
    pub pre_notice_stock_price: f64,
    pub conversion_price: f64,
    pub redemption_call_price_per_100_par: f64,
    pub expected_conversion_arbitrage_discount_ratio: f64,
    pub stock_impact_drop_from_forced_conversion_selling_ratio: f64,
    pub unconverted_retail_forfeiture_fraction: f64,
}

impl CbRedemptionNoticeCliffSpec {
    /// Derive market fields from the unified bridge, retaining the existing cliff scenarios.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        redemption_call_price_per_100_par: f64,
        expected_conversion_arbitrage_discount_ratio: f64,
        stock_impact_drop_from_forced_conversion_selling_ratio: f64,
        unconverted_retail_forfeiture_fraction: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let outstanding_cb_par_at_notice_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(1.01, 50_000.0);
        let pre_notice_cb_market_price = bridge.effective_dirty_price_per_100.clamp(105.01, 500.0);
        let pre_notice_stock_price = ctx.market.spot;
        let conversion_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        Ok(Self {
            outstanding_cb_par_at_notice_million_yuan,
            pre_notice_cb_market_price,
            pre_notice_stock_price,
            conversion_price,
            redemption_call_price_per_100_par,
            expected_conversion_arbitrage_discount_ratio,
            stock_impact_drop_from_forced_conversion_selling_ratio,
            unconverted_retail_forfeiture_fraction,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRedemptionNoticeCliffReport {
    pub pre_notice_conversion_parity_100: f64,
    pub pre_notice_conversion_premium_ratio: f64,
    pub premium_compression_loss_per_100_par: f64,
    pub post_notice_equilibrium_stock_price: f64,
    pub post_notice_equilibrium_parity_100: f64,
    pub post_notice_equilibrium_cb_price: f64,
    pub total_holder_drawdown_from_notice_ratio: f64,
    pub forfeited_holder_loss_per_100_par: f64,
    pub aggregate_retail_forfeiture_windfall_to_issuer_million_yuan: f64,
}

pub fn evaluate_cb_redemption_notice_premium_collapse_and_forfeiture_cliff(
    spec: &CbRedemptionNoticeCliffSpec,
) -> Result<CbRedemptionNoticeCliffReport, crate::errors::CcbError> {
    let valid = spec.outstanding_cb_par_at_notice_million_yuan.is_finite()
        && spec.outstanding_cb_par_at_notice_million_yuan > 1.0
        && spec.outstanding_cb_par_at_notice_million_yuan <= 50_000.0
        && spec.pre_notice_cb_market_price.is_finite()
        && spec.pre_notice_cb_market_price > 105.0
        && spec.pre_notice_cb_market_price <= 500.0
        && spec.pre_notice_stock_price.is_finite()
        && spec.pre_notice_stock_price > 0.0
        && spec.conversion_price.is_finite()
        && spec.conversion_price > 0.0
        && spec.redemption_call_price_per_100_par.is_finite()
        && (100.0..=105.0).contains(&spec.redemption_call_price_per_100_par)
        && spec
            .expected_conversion_arbitrage_discount_ratio
            .is_finite()
        && (0.0..=0.08).contains(&spec.expected_conversion_arbitrage_discount_ratio)
        && spec
            .stock_impact_drop_from_forced_conversion_selling_ratio
            .is_finite()
        && (0.0..=0.25).contains(&spec.stock_impact_drop_from_forced_conversion_selling_ratio)
        && spec.unconverted_retail_forfeiture_fraction.is_finite()
        && (0.0..=0.10).contains(&spec.unconverted_retail_forfeiture_fraction);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond redemption-notice cliff fields are outside their finite domains"
                .into(),
        ));
    }

    let pre_notice_conversion_parity_100 =
        mul_ratio(100., spec.pre_notice_stock_price, spec.conversion_price);
    let pre_notice_conversion_premium_ratio = (spec.pre_notice_cb_market_price
        - pre_notice_conversion_parity_100)
        / pre_notice_conversion_parity_100;
    let premium_compression_loss_per_100_par =
        (spec.pre_notice_cb_market_price - pre_notice_conversion_parity_100).max(0.0);
    let post_notice_equilibrium_stock_price = spec.pre_notice_stock_price
        * (1.0 - spec.stock_impact_drop_from_forced_conversion_selling_ratio);
    let post_notice_equilibrium_parity_100 = mul_ratio(
        100.,
        post_notice_equilibrium_stock_price,
        spec.conversion_price,
    );
    let post_notice_equilibrium_cb_price = (post_notice_equilibrium_parity_100
        * (1.0 - spec.expected_conversion_arbitrage_discount_ratio))
        .max(spec.redemption_call_price_per_100_par);
    let total_holder_drawdown_from_notice_ratio = (spec.pre_notice_cb_market_price
        - post_notice_equilibrium_cb_price)
        / spec.pre_notice_cb_market_price;
    let forfeited_holder_loss_per_100_par =
        (post_notice_equilibrium_cb_price - spec.redemption_call_price_per_100_par).max(0.0);
    let aggregate_retail_forfeiture_windfall_to_issuer_million_yuan = spec
        .outstanding_cb_par_at_notice_million_yuan
        * spec.unconverted_retail_forfeiture_fraction
        * (forfeited_holder_loss_per_100_par / 100.0);
    let report = CbRedemptionNoticeCliffReport {
        pre_notice_conversion_parity_100,
        pre_notice_conversion_premium_ratio,
        premium_compression_loss_per_100_par,
        post_notice_equilibrium_stock_price,
        post_notice_equilibrium_parity_100,
        post_notice_equilibrium_cb_price,
        total_holder_drawdown_from_notice_ratio,
        forfeited_holder_loss_per_100_par,
        aggregate_retail_forfeiture_windfall_to_issuer_million_yuan,
    };
    if [
        report.pre_notice_conversion_parity_100,
        report.pre_notice_conversion_premium_ratio,
        report.premium_compression_loss_per_100_par,
        report.post_notice_equilibrium_stock_price,
        report.post_notice_equilibrium_parity_100,
        report.post_notice_equilibrium_cb_price,
        report.total_holder_drawdown_from_notice_ratio,
        report.forfeited_holder_loss_per_100_par,
        report.aggregate_retail_forfeiture_windfall_to_issuer_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond redemption-notice cliff result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNonRedemptionCommitmentWindowSpec {
    pub market_cb_price_yuan: f64,
    pub stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub pure_bond_floor_yuan: f64,
    pub remaining_commitment_trading_days: usize,
    pub minimum_recount_days_after_expiry: usize,
    pub annualized_stock_volatility: f64,
    pub risk_free_rate_annual: f64,
}

impl CbNonRedemptionCommitmentWindowSpec {
    /// Bridge resolved prices into the existing trading-day commitment model.
    /// Floor and day-count scenarios remain explicit; the evaluator owns their domains.
    /// Use the market flat volatility, or 30% when no equity surface is supplied.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pure_bond_floor_yuan: f64,
        remaining_commitment_trading_days: usize,
        minimum_recount_days_after_expiry: usize,
        risk_free_rate_annual: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        Ok(Self {
            market_cb_price_yuan: bridge.effective_dirty_price_per_100.clamp(110.0, 400.0),
            stock_price_yuan: ctx.market.spot.clamp(1.0, 1_000.0),
            conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date)
                .clamp(1.0, 1_000.0),
            pure_bond_floor_yuan,
            remaining_commitment_trading_days,
            minimum_recount_days_after_expiry,
            annualized_stock_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility)
                .clamp(0.05, 2.0),
            risk_free_rate_annual,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNonRedemptionCommitmentWindowReport {
    pub conversion_value_yuan: f64,
    pub observed_conversion_premium_rate: f64,
    pub effective_protected_trading_days: usize,
    pub effective_protected_years: f64,
    pub protected_window_embedded_put_value_yuan: f64,
    pub theoretical_protected_cb_fair_value_yuan: f64,
    pub commitment_expiry_premium_compression_risk_yuan: f64,
}

pub fn evaluate_cb_non_redemption_commitment_window_and_recount_game(
    spec: &CbNonRedemptionCommitmentWindowSpec,
) -> Result<CbNonRedemptionCommitmentWindowReport, crate::errors::CcbError> {
    let valid = [
        spec.market_cb_price_yuan,
        spec.stock_price_yuan,
        spec.conversion_price_yuan,
        spec.pure_bond_floor_yuan,
        spec.annualized_stock_volatility,
        spec.risk_free_rate_annual,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (110.0..=400.0).contains(&spec.market_cb_price_yuan)
        && (2.0..=500.0).contains(&spec.stock_price_yuan)
        && (1.0..=300.0).contains(&spec.conversion_price_yuan)
        && (80.0..=125.0).contains(&spec.pure_bond_floor_yuan)
        && spec.remaining_commitment_trading_days <= 252
        && (10..=30).contains(&spec.minimum_recount_days_after_expiry)
        && (0.10..=1.20).contains(&spec.annualized_stock_volatility)
        && (0.005..=0.10).contains(&spec.risk_free_rate_annual);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB non-redemption commitment window input is invalid".into(),
        ));
    }

    let conversion_value_yuan = (100.0 / spec.conversion_price_yuan) * spec.stock_price_yuan;
    let observed_conversion_premium_rate =
        (spec.market_cb_price_yuan - conversion_value_yuan) / conversion_value_yuan;
    let effective_protected_trading_days =
        spec.remaining_commitment_trading_days + spec.minimum_recount_days_after_expiry;
    let effective_protected_years = effective_protected_trading_days as f64 / 242.0;
    let protected_window_embedded_put_value_yuan = ql_vol::black_scholes_price(
        conversion_value_yuan,
        spec.pure_bond_floor_yuan,
        spec.annualized_stock_volatility,
        effective_protected_years,
        spec.risk_free_rate_annual,
        0.,
        false,
    )
    .max(0.);
    let theoretical_protected_cb_fair_value_yuan =
        conversion_value_yuan + protected_window_embedded_put_value_yuan;
    let commitment_expiry_premium_compression_risk_yuan =
        (spec.market_cb_price_yuan - conversion_value_yuan).max(0.0);
    let report = CbNonRedemptionCommitmentWindowReport {
        conversion_value_yuan,
        observed_conversion_premium_rate,
        effective_protected_trading_days,
        effective_protected_years,
        protected_window_embedded_put_value_yuan,
        theoretical_protected_cb_fair_value_yuan,
        commitment_expiry_premium_compression_risk_yuan,
    };
    let numeric_fields = [
        report.conversion_value_yuan,
        report.observed_conversion_premium_rate,
        report.effective_protected_years,
        report.protected_window_embedded_put_value_yuan,
        report.theoretical_protected_cb_fair_value_yuan,
        report.commitment_expiry_premium_compression_risk_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB non-redemption commitment window result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a sequential non-call commitment recount and renewal chain.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMultiCycleNonCallRecountSpec {
    pub current_commitment_remaining_trading_days: usize,
    pub statutory_post_expiry_recount_min_days: usize,
    pub expected_daily_trigger_qualification_prob: f64,
    pub fundraising_project_completion_ratio: f64,
    pub controlling_shareholder_remaining_holding_ratio: f64,
    pub next_commitment_duration_trading_days: usize,
    pub remaining_maturity_trading_days: usize,
    pub annualized_time_value_theta_per_100: f64,
}

impl CbMultiCycleNonCallRecountSpec {
    /// Bridge the commitment-chain inputs from a resolved CB analytics context.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        current_commitment_remaining_trading_days: usize,
        expected_daily_trigger_qualification_prob: f64,
        fundraising_project_completion_ratio: f64,
        controlling_shareholder_remaining_holding_ratio: f64,
        next_commitment_duration_trading_days: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let remaining_maturity_trading_days =
            ((bridge.remaining_maturity_years * 242.0).round() as usize).clamp(20, 1_500);
        let annualized_time_value_theta_per_100 = (bridge.engine_equity_option_value_per_100
            / bridge.remaining_maturity_years.max(0.5))
        .clamp(1.0, 35.0);
        let spec = Self {
            current_commitment_remaining_trading_days,
            statutory_post_expiry_recount_min_days: 15,
            expected_daily_trigger_qualification_prob,
            fundraising_project_completion_ratio,
            controlling_shareholder_remaining_holding_ratio,
            next_commitment_duration_trading_days,
            remaining_maturity_trading_days,
            annualized_time_value_theta_per_100,
        };
        if !cb_multi_cycle_non_call_recount_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB multi-cycle non-call recount input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Expected protection and option-time-value outputs for a multi-cycle chain.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMultiCycleNonCallRecountReport {
    pub expected_recount_accumulation_trading_days: f64,
    pub single_cycle_guaranteed_protection_days: f64,
    pub renewal_commitment_probability: f64,
    pub expected_multi_cycle_protection_trading_days: f64,
    pub effective_protected_life_years: f64,
    pub preserved_option_time_value_per_100: f64,
}

fn cb_multi_cycle_non_call_recount_inputs_valid(spec: &CbMultiCycleNonCallRecountSpec) -> bool {
    let finite_fields = [
        spec.expected_daily_trigger_qualification_prob,
        spec.fundraising_project_completion_ratio,
        spec.controlling_shareholder_remaining_holding_ratio,
        spec.annualized_time_value_theta_per_100,
    ];
    all_finite(&finite_fields)
        && spec.current_commitment_remaining_trading_days <= 250
        && (10..=20).contains(&spec.statutory_post_expiry_recount_min_days)
        && spec.expected_daily_trigger_qualification_prob > 0.05
        && spec.expected_daily_trigger_qualification_prob <= 1.0
        && (0.0..=1.0).contains(&spec.fundraising_project_completion_ratio)
        && (0.0..=1.0).contains(&spec.controlling_shareholder_remaining_holding_ratio)
        && (60..=250).contains(&spec.next_commitment_duration_trading_days)
        && (20..=1_500).contains(&spec.remaining_maturity_trading_days)
        && spec.annualized_time_value_theta_per_100 > 0.0
        && spec.annualized_time_value_theta_per_100 <= 35.0
}

/// Use the statutory minimum for guaranteed protection and k/p as the
/// expected recount proxy. The renewal and expiry scenarios each end at
/// maturity. The time-value proxy uses their weighted life on a 242-day year.
pub fn evaluate_cb_multi_cycle_non_call_recount_and_chaining(
    spec: &CbMultiCycleNonCallRecountSpec,
) -> Result<CbMultiCycleNonCallRecountReport, crate::errors::CcbError> {
    if !cb_multi_cycle_non_call_recount_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB multi-cycle non-call recount input is invalid".into(),
        ));
    }

    let expected_recount_accumulation_trading_days = spec.statutory_post_expiry_recount_min_days
        as f64
        / spec.expected_daily_trigger_qualification_prob;
    let remaining_maturity = spec.remaining_maturity_trading_days as f64;
    let commitment = spec.current_commitment_remaining_trading_days as f64;
    let single_cycle_guaranteed_protection_days =
        (commitment + spec.statutory_post_expiry_recount_min_days as f64).min(remaining_maturity);
    let first_decision =
        (commitment + expected_recount_accumulation_trading_days).min(remaining_maturity);
    let unspent_project_incentive = 1.0 - spec.fundraising_project_completion_ratio;
    let renewal_commitment_probability = (0.55 * unspent_project_incentive
        + 0.45 * spec.controlling_shareholder_remaining_holding_ratio)
        .clamp(0.0, 0.95);
    let renewal_extension = (spec.next_commitment_duration_trading_days as f64
        + expected_recount_accumulation_trading_days)
        .min(remaining_maturity - first_decision);
    let expected_multi_cycle_protection_trading_days =
        first_decision + renewal_commitment_probability * renewal_extension;
    let effective_protected_life_years = expected_multi_cycle_protection_trading_days / 242.0;
    let preserved_option_time_value_per_100 =
        spec.annualized_time_value_theta_per_100 * -(-effective_protected_life_years).exp_m1();
    let report = CbMultiCycleNonCallRecountReport {
        expected_recount_accumulation_trading_days,
        single_cycle_guaranteed_protection_days,
        renewal_commitment_probability,
        expected_multi_cycle_protection_trading_days,
        effective_protected_life_years,
        preserved_option_time_value_per_100,
    };
    let outputs = [
        report.expected_recount_accumulation_trading_days,
        report.single_cycle_guaranteed_protection_days,
        report.renewal_commitment_probability,
        report.expected_multi_cycle_protection_trading_days,
        report.effective_protected_life_years,
        report.preserved_option_time_value_per_100,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB multi-cycle non-call recount result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for estimating the forced-conversion share supply wave between a
/// conditional call notice and the final conversion halt.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCallConversionSupplyFloodSpec {
    pub remaining_unconverted_cb_par_million_yuan: f64,
    pub conversion_price_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub remaining_conversion_window_days: usize,
    pub converted_share_immediate_sell_fraction: f64,
    pub stock_average_daily_turnover_million_yuan: f64,
    pub stock_free_float_market_cap_million_yuan: f64,
    pub stock_price_impact_elasticity: f64,
    pub round_trip_arb_friction_bps: f64,
}

impl CbCallConversionSupplyFloodSpec {
    /// Build the supply-flood inputs from a resolved contract and market view.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        remaining_unconverted_cb_par_million_yuan: f64,
        remaining_conversion_window_days: usize,
        converted_share_immediate_sell_fraction: f64,
        stock_average_daily_turnover_million_yuan: f64,
        stock_free_float_market_cap_million_yuan: f64,
        stock_price_impact_elasticity: f64,
        round_trip_arb_friction_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            remaining_unconverted_cb_par_million_yuan,
            conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            current_stock_price_yuan: ctx.market.spot,
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            remaining_conversion_window_days,
            converted_share_immediate_sell_fraction,
            stock_average_daily_turnover_million_yuan,
            stock_free_float_market_cap_million_yuan,
            stock_price_impact_elasticity,
            round_trip_arb_friction_bps,
        };
        if !cb_call_conversion_supply_flood_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB call-conversion supply-flood input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Supply, dilution, price-pressure, and inventory-conversion arbitrage
/// diagnostics for a conditional call conversion window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCallConversionSupplyFloodReport {
    pub total_new_shares_to_be_issued_million: f64,
    pub float_dilution_expansion_pct: f64,
    pub daily_converted_equity_selling_flow_million_yuan: f64,
    pub daily_selling_to_stock_adv_ratio: f64,
    pub cumulative_window_stock_price_pressure_pct: f64,
    pub current_conversion_parity_per_100: f64,
    pub negative_premium_discount_spread_per_100: f64,
    pub net_t1_inventory_conversion_arb_yield_bps: f64,
    pub is_discount_conversion_arbitrage_open: bool,
}

fn cb_call_conversion_supply_flood_inputs_valid(spec: &CbCallConversionSupplyFloodSpec) -> bool {
    let finite_fields = [
        spec.remaining_unconverted_cb_par_million_yuan,
        spec.conversion_price_yuan,
        spec.current_stock_price_yuan,
        spec.current_cb_dirty_price_per_100,
        spec.converted_share_immediate_sell_fraction,
        spec.stock_average_daily_turnover_million_yuan,
        spec.stock_free_float_market_cap_million_yuan,
        spec.stock_price_impact_elasticity,
        spec.round_trip_arb_friction_bps,
    ];
    all_finite(&finite_fields)
        && spec.remaining_unconverted_cb_par_million_yuan > 0.0
        && spec.conversion_price_yuan > 0.0
        && spec.conversion_price_yuan <= 2_000.0
        && spec.current_stock_price_yuan > 0.0
        && spec.current_stock_price_yuan <= 2_000.0
        && spec.current_cb_dirty_price_per_100 > 0.0
        && spec.current_cb_dirty_price_per_100 <= 500.0
        && (1..=60).contains(&spec.remaining_conversion_window_days)
        && (0.0..=1.0).contains(&spec.converted_share_immediate_sell_fraction)
        && spec.stock_average_daily_turnover_million_yuan > 0.0
        && spec.stock_free_float_market_cap_million_yuan > 0.0
        && (0.0..=2.0).contains(&spec.stock_price_impact_elasticity)
        && (0.0..=500.0).contains(&spec.round_trip_arb_friction_bps)
}

/// Evaluate forced-conversion supply, dilution pressure, and the T+1
/// inventory conversion trade for a callable Chinese convertible bond.
pub fn evaluate_cb_call_conversion_supply_flood(
    spec: &CbCallConversionSupplyFloodSpec,
) -> Result<CbCallConversionSupplyFloodReport, crate::errors::CcbError> {
    if !cb_call_conversion_supply_flood_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB call-conversion supply-flood input is invalid".into(),
        ));
    }
    let window_days = spec.remaining_conversion_window_days as f64;
    let price = spec.current_cb_dirty_price_per_100;
    let strike = spec.conversion_price_yuan;
    let stock = spec.current_stock_price_yuan;
    let shares = ScaledJetCoeff::from_f64(spec.remaining_unconverted_cb_par_million_yuan) / strike;
    let total_new_shares_to_be_issued_million = shares.to_f64();
    let value = shares * stock;
    let float_dilution_expansion_pct =
        (value / spec.stock_free_float_market_cap_million_yuan).to_f64();
    let daily_flow = value * spec.converted_share_immediate_sell_fraction / window_days;
    let daily_converted_equity_selling_flow_million_yuan = daily_flow.to_f64();
    let daily_selling_to_stock_adv_ratio =
        (daily_flow / spec.stock_average_daily_turnover_million_yuan).to_f64();
    let cumulative_window_stock_price_pressure_pct = -((spec.stock_price_impact_elasticity
        * window_days.sqrt()
        * daily_selling_to_stock_adv_ratio)
        .min(0.35));
    let current_conversion_parity_per_100 = mul_ratio(100., stock, strike);
    // Compare the quoted stock proceeds and acquisition cost before
    // rounding parity or converting the edge to basis points.
    let discount = cash_products([[100., stock], [-price, strike]]);
    let negative_premium_discount_spread_per_100 = discount.max(0.) / strike;
    let fee = spec.round_trip_arb_friction_bps;
    let net_t1_inventory_conversion_arb_yield_bps = if discount > 0. {
        let net = cash_products([
            [1e6, stock, 1.],
            [-1e4, price, strike],
            [-fee, price, strike],
        ]);
        (ScaledJetCoeff::from_f64(net) / price / strike).to_f64()
    } else {
        -fee
    };
    let report = CbCallConversionSupplyFloodReport {
        total_new_shares_to_be_issued_million,
        float_dilution_expansion_pct,
        daily_converted_equity_selling_flow_million_yuan,
        daily_selling_to_stock_adv_ratio,
        cumulative_window_stock_price_pressure_pct,
        current_conversion_parity_per_100,
        negative_premium_discount_spread_per_100,
        net_t1_inventory_conversion_arb_yield_bps,
        is_discount_conversion_arbitrage_open: net_t1_inventory_conversion_arb_yield_bps > 0.0,
    };
    let numeric_fields = [
        report.total_new_shares_to_be_issued_million,
        report.float_dilution_expansion_pct,
        report.daily_converted_equity_selling_flow_million_yuan,
        report.daily_selling_to_stock_adv_ratio,
        report.cumulative_window_stock_price_pressure_pct,
        report.current_conversion_parity_per_100,
        report.negative_premium_discount_spread_per_100,
        report.net_t1_inventory_conversion_arb_yield_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB call-conversion supply-flood result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Conditional trigger-day call versus forbearance scenario assumptions.
/// Trigger satisfaction and the issuer's protection commitment are external inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDay15BoardCallBinaryGameSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub current_parity_per_100: f64,
    pub call_redemption_price_per_100: f64,
    pub estimated_board_call_exercise_probability: f64,
    pub call_conversion_discount_pct: f64,
    pub forbearance_protection_months: f64,
    pub monthly_option_theta_rebound_per_100: f64,
    pub max_overnight_gap_loss_tolerance_per_100: f64,
}

impl CbDay15BoardCallBinaryGameSpec {
    /// Bridge dirty price, parity, and call redemption price from `CbAnalyticsContext`.
    /// Use the active issuer-call window, falling back to the first window;
    /// normalize its cash price to per 100 before applying the scenario clamp.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        estimated_board_call_exercise_probability: f64,
        call_conversion_discount_pct: f64,
        forbearance_protection_months: f64,
        monthly_option_theta_rebound_per_100: f64,
        max_overnight_gap_loss_tolerance_per_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let (call, _) = reported_call(ctx.contract)?;
        let call_redemption_price_per_100 = call.map_or(100.0, |call| {
            (call.price * 100.0 / ctx.contract.spec.spec.face_per_unit).clamp(100.0, 115.0)
        });
        let spec = Self {
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            current_parity_per_100: bridge.parity_per_100,
            call_redemption_price_per_100,
            estimated_board_call_exercise_probability,
            call_conversion_discount_pct,
            forbearance_protection_months,
            monthly_option_theta_rebound_per_100,
            max_overnight_gap_loss_tolerance_per_100,
        };
        // Preserve raw quote passthrough for existing callers, including quotes
        // outside the evaluator domain. Validate all other scenario inputs here.
        let validation_spec = Self {
            current_cb_dirty_price_per_100: spec.current_cb_dirty_price_per_100.clamp(100.0, 400.0),
            ..spec
        };
        let _ = evaluate_cb_day15_board_call_binary_game(&validation_spec)?;
        Ok(spec)
    }
}

/// Binary overnight PnL, break-even probability, and the prescribed gap-budget rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDay15BoardCallBinaryGameReport {
    pub vulnerable_conversion_premium_per_100: f64,
    pub post_call_announcement_fair_price_per_100: f64,
    pub call_exercised_cliff_loss_per_100: f64,
    pub forbearance_granted_rebound_gain_per_100: f64,
    pub expected_overnight_binary_pnl_per_100: f64,
    pub breakeven_call_exercise_probability: f64,
    pub optimal_pre_close_derisk_fraction: f64,
    pub recommends_full_exit_before_day15_close: bool,
}

/// Evaluate the supplied call/forbearance payoffs, not a legal trigger detector
/// or a calibrated board probability. Exit flags implement the scenario rule.
pub fn evaluate_cb_day15_board_call_binary_game(
    spec: &CbDay15BoardCallBinaryGameSpec,
) -> Result<CbDay15BoardCallBinaryGameReport, crate::errors::CcbError> {
    let valid = [
        spec.current_cb_dirty_price_per_100,
        spec.current_parity_per_100,
        spec.call_redemption_price_per_100,
        spec.estimated_board_call_exercise_probability,
        spec.call_conversion_discount_pct,
        spec.forbearance_protection_months,
        spec.monthly_option_theta_rebound_per_100,
        spec.max_overnight_gap_loss_tolerance_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (100.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        && (100.0..=400.0).contains(&spec.current_parity_per_100)
        && (100.0..=115.0).contains(&spec.call_redemption_price_per_100)
        && (0.0..=1.0).contains(&spec.estimated_board_call_exercise_probability)
        && (0.0..=0.15).contains(&spec.call_conversion_discount_pct)
        && (3.0..=24.0).contains(&spec.forbearance_protection_months)
        && (0.0..=5.0).contains(&spec.monthly_option_theta_rebound_per_100)
        && (0.5..=100.0).contains(&spec.max_overnight_gap_loss_tolerance_per_100);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb day15 board call binary game spec".to_string(),
        ));
    }

    let vulnerable_conversion_premium_per_100 =
        (spec.current_cb_dirty_price_per_100 - spec.current_parity_per_100).max(0.0);
    let discounted_parity_per_100 =
        spec.current_parity_per_100 * (1.0 - spec.call_conversion_discount_pct);
    let post_call_announcement_fair_price_per_100 =
        discounted_parity_per_100.max(spec.call_redemption_price_per_100);
    let call_exercised_cliff_loss_per_100 =
        (spec.current_cb_dirty_price_per_100 - post_call_announcement_fair_price_per_100).max(0.0);
    let forbearance_granted_rebound_gain_per_100 =
        spec.forbearance_protection_months * spec.monthly_option_theta_rebound_per_100;
    let expected_overnight_binary_pnl_per_100 = (1.0
        - spec.estimated_board_call_exercise_probability)
        * forbearance_granted_rebound_gain_per_100
        - spec.estimated_board_call_exercise_probability * call_exercised_cliff_loss_per_100;
    let total_binary_span =
        call_exercised_cliff_loss_per_100 + forbearance_granted_rebound_gain_per_100;
    let breakeven_call_exercise_probability = if total_binary_span <= 1e-12 {
        0.0
    } else {
        forbearance_granted_rebound_gain_per_100 / total_binary_span
    };
    let retained_fraction_by_gap_limit = if call_exercised_cliff_loss_per_100 <= 1e-12 {
        1.0
    } else {
        (spec.max_overnight_gap_loss_tolerance_per_100 / call_exercised_cliff_loss_per_100)
            .clamp(0.0, 1.0)
    };
    let optimal_pre_close_derisk_fraction = if expected_overnight_binary_pnl_per_100 <= 0.0 {
        1.0
    } else {
        1.0 - retained_fraction_by_gap_limit
    };
    let recommends_full_exit_before_day15_close = expected_overnight_binary_pnl_per_100 <= 0.0
        || spec.estimated_board_call_exercise_probability > breakeven_call_exercise_probability;
    if [
        vulnerable_conversion_premium_per_100,
        post_call_announcement_fair_price_per_100,
        call_exercised_cliff_loss_per_100,
        forbearance_granted_rebound_gain_per_100,
        expected_overnight_binary_pnl_per_100,
        breakeven_call_exercise_probability,
        optimal_pre_close_derisk_fraction,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb day15 board call binary game spec".to_string(),
        ));
    }
    Ok(CbDay15BoardCallBinaryGameReport {
        vulnerable_conversion_premium_per_100,
        post_call_announcement_fair_price_per_100,
        call_exercised_cliff_loss_per_100,
        forbearance_granted_rebound_gain_per_100,
        expected_overnight_binary_pnl_per_100,
        breakeven_call_exercise_probability,
        optimal_pre_close_derisk_fraction,
        recommends_full_exit_before_day15_close,
    })
}

/// Supplied call-count and waiver scenario, not a regulatory eligibility check.
/// The parity threshold is validated metadata; qualifying counts are inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreConditionCallCountResetAndBoardWaiverExpiryCycleSpec {
    pub current_cb_price: f64,
    pub current_parity_value: f64,
    pub call_trigger_parity_threshold: f64,
    pub required_qualifying_days: usize,
    pub rolling_window_days: usize,
    pub mandatory_pre_warning_lead_days: usize,
    pub current_accumulated_qualifying_days: usize,
    pub in_active_non_call_waiver_period: bool,
    pub remaining_waiver_commitment_trading_days: usize,
    pub daily_prob_stock_above_trigger: f64,
    pub daily_time_value_theta_cny: f64,
    pub call_exercise_probability_at_decision: f64,
}

impl CbPreConditionCallCountResetAndBoardWaiverExpiryCycleSpec {
    /// Bridge dirty price and parity per 100; supplied counts, waiver terms
    /// and probabilities are not inferred from the market quote.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        call_trigger_parity_threshold: f64,
        required_qualifying_days: usize,
        rolling_window_days: usize,
        mandatory_pre_warning_lead_days: usize,
        current_accumulated_qualifying_days: usize,
        in_active_non_call_waiver_period: bool,
        remaining_waiver_commitment_trading_days: usize,
        daily_prob_stock_above_trigger: f64,
        daily_time_value_theta_cny: f64,
        call_exercise_probability_at_decision: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let candidate = Self {
            current_cb_price: bridge.effective_dirty_price_per_100,
            current_parity_value: bridge.parity_per_100,
            call_trigger_parity_threshold,
            required_qualifying_days,
            rolling_window_days,
            mandatory_pre_warning_lead_days,
            current_accumulated_qualifying_days,
            in_active_non_call_waiver_period,
            remaining_waiver_commitment_trading_days,
            daily_prob_stock_above_trigger,
            daily_time_value_theta_cny,
            call_exercise_probability_at_decision,
        };
        let _ =
            evaluate_cb_pre_condition_call_count_reset_and_board_waiver_expiry_cycle(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreConditionCallCountResetAndBoardWaiverExpiryCycleReport {
    pub effective_counted_days_after_rule: usize,
    pub pre_warning_announcement_triggered: bool,
    pub trading_days_until_pre_warning: usize,
    pub guaranteed_minimum_call_free_trading_days: usize,
    pub expected_trading_days_to_next_board_decision: f64,
    pub zeroed_out_historical_qualifying_days: usize,
    pub post_waiver_safety_window_valuation_uplift_cny: f64,
    pub call_compression_expected_drag_cny: f64,
    pub net_cycle_adjusted_cb_fair_price: f64,
    pub in_post_waiver_protected_recount_window: bool,
}

/// Reset historical qualifying days during a waiver and apply the supplied
/// warning lead, expected waiting time, theta uplift and premium compression.
/// The supplied commitment duration enters the expected decision time even
/// when the waiver is inactive. Only an active waiver clears prior counts.
pub fn evaluate_cb_pre_condition_call_count_reset_and_board_waiver_expiry_cycle(
    spec: &CbPreConditionCallCountResetAndBoardWaiverExpiryCycleSpec,
) -> Result<CbPreConditionCallCountResetAndBoardWaiverExpiryCycleReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB pre-condition call count reset and board waiver expiry cycle input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.current_cb_price,
        spec.current_parity_value,
        spec.call_trigger_parity_threshold,
        spec.daily_prob_stock_above_trigger,
        spec.daily_time_value_theta_cny,
        spec.call_exercise_probability_at_decision,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.current_cb_price > 0.0
        && spec.current_parity_value > 0.0
        && spec.call_trigger_parity_threshold > 0.0
        && (10..=30).contains(&spec.required_qualifying_days)
        && spec.rolling_window_days >= spec.required_qualifying_days
        && spec.rolling_window_days <= 45
        && spec.mandatory_pre_warning_lead_days >= 1
        && spec.mandatory_pre_warning_lead_days < spec.required_qualifying_days
        && spec.current_accumulated_qualifying_days <= spec.required_qualifying_days
        && spec.remaining_waiver_commitment_trading_days <= 500
        && spec.daily_prob_stock_above_trigger > 0.0
        && spec.daily_prob_stock_above_trigger <= 1.0
        && (0.0..=10.0).contains(&spec.daily_time_value_theta_cny)
        && (0.0..=1.0).contains(&spec.call_exercise_probability_at_decision);
    if !valid {
        return Err(invalid());
    }
    let (effective_counted_days_after_rule, zeroed_out_historical_qualifying_days) =
        if spec.in_active_non_call_waiver_period {
            (0, spec.current_accumulated_qualifying_days)
        } else {
            (spec.current_accumulated_qualifying_days, 0)
        };
    let warning_threshold_days =
        spec.required_qualifying_days - spec.mandatory_pre_warning_lead_days;
    let pre_warning_announcement_triggered = !spec.in_active_non_call_waiver_period
        && effective_counted_days_after_rule >= warning_threshold_days;
    let remaining_days_to_trigger = spec
        .required_qualifying_days
        .saturating_sub(effective_counted_days_after_rule);
    let guaranteed_minimum_call_free_trading_days = if spec.in_active_non_call_waiver_period {
        spec.remaining_waiver_commitment_trading_days + spec.required_qualifying_days
    } else {
        remaining_days_to_trigger
    };
    let trading_days_until_pre_warning = if spec.in_active_non_call_waiver_period {
        spec.remaining_waiver_commitment_trading_days + warning_threshold_days
    } else {
        warning_threshold_days.saturating_sub(effective_counted_days_after_rule)
    };
    let expected_trading_days_to_next_board_decision =
        (spec.remaining_waiver_commitment_trading_days as f64)
            + (remaining_days_to_trigger as f64) / spec.daily_prob_stock_above_trigger;
    let post_waiver_safety_window_valuation_uplift_cny =
        (guaranteed_minimum_call_free_trading_days as f64) * spec.daily_time_value_theta_cny;
    let excess_premium_over_parity = (spec.current_cb_price - spec.current_parity_value).max(0.0);
    let urgency_weight = 1.0
        - ((guaranteed_minimum_call_free_trading_days as f64)
            / ((spec.rolling_window_days + spec.remaining_waiver_commitment_trading_days).max(1)
                as f64))
            .min(1.0);
    let call_compression_expected_drag_cny =
        excess_premium_over_parity * spec.call_exercise_probability_at_decision * urgency_weight;
    let net_cycle_adjusted_cb_fair_price = (spec.current_parity_value
        + post_waiver_safety_window_valuation_uplift_cny
        - call_compression_expected_drag_cny)
        .max(spec.current_parity_value.min(spec.current_cb_price));
    let in_post_waiver_protected_recount_window = spec.in_active_non_call_waiver_period
        || effective_counted_days_after_rule < warning_threshold_days;
    let report = CbPreConditionCallCountResetAndBoardWaiverExpiryCycleReport {
        effective_counted_days_after_rule,
        pre_warning_announcement_triggered,
        trading_days_until_pre_warning,
        guaranteed_minimum_call_free_trading_days,
        expected_trading_days_to_next_board_decision,
        zeroed_out_historical_qualifying_days,
        post_waiver_safety_window_valuation_uplift_cny,
        call_compression_expected_drag_cny,
        net_cycle_adjusted_cb_fair_price,
        in_post_waiver_protected_recount_window,
    };
    if [
        report.expected_trading_days_to_next_board_decision,
        report.post_waiver_safety_window_valuation_uplift_cny,
        report.call_compression_expected_drag_cny,
        report.net_cycle_adjusted_cb_fair_price,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}
