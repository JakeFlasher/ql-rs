use crate::analytics::CbAnalyticsContext;
use crate::analytics::common::{all_finite, cash_products, validated_bridge};
use crate::state::whole_share_entitlement;
use ql_ad::{Real, ScaledJetCoeff as Wide};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBlockTradeDiscountBridgeArbSpec {
    pub secondary_market_close_price_yuan: f64,
    pub block_trade_negotiated_discount_rate: f64,
    pub block_notional_par_million_yuan: f64,
    pub average_daily_secondary_turnover_million_yuan: f64,
    pub liquidation_horizon_days: usize,
    pub overnight_funding_rate_annualized: f64,
    pub round_trip_fee_and_tax_bps: f64,
    pub market_impact_bps_per_ten_pct_adv: f64,
    pub overnight_unhedged_gap_std_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBlockTradeDiscountBridgeArbReport {
    pub block_purchase_price_yuan: f64,
    pub gross_discount_spread_bps: f64,
    pub daily_liquidation_adv_participation_rate: f64,
    pub estimated_market_impact_cost_bps: f64,
    pub funding_and_fee_cost_bps: f64,
    pub net_expected_bridge_arb_spread_bps: f64,
    pub net_expected_profit_million_yuan: f64,
    pub breakeven_discount_rate: f64,
    pub bridge_arb_sharpe_like_ratio: f64,
}

pub fn evaluate_cb_block_trade_discount_bridge_arbitrage(
    spec: &CbBlockTradeDiscountBridgeArbSpec,
) -> Result<CbBlockTradeDiscountBridgeArbReport, crate::errors::CcbError> {
    let valid = (70.0..=400.0).contains(&spec.secondary_market_close_price_yuan)
        && (0.002..=0.15).contains(&spec.block_trade_negotiated_discount_rate)
        && spec.block_notional_par_million_yuan >= 1.0
        && spec.block_notional_par_million_yuan <= 5_000.0
        && spec.average_daily_secondary_turnover_million_yuan >= 5.0
        && spec.average_daily_secondary_turnover_million_yuan <= 20_000.0
        && (1..=20).contains(&spec.liquidation_horizon_days)
        && (0.0..=0.20).contains(&spec.overnight_funding_rate_annualized)
        && (0.0..=100.0).contains(&spec.round_trip_fee_and_tax_bps)
        && (1.0..=200.0).contains(&spec.market_impact_bps_per_ten_pct_adv)
        && (5.0..=500.0).contains(&spec.overnight_unhedged_gap_std_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB block-trade discount bridge-arbitrage input is invalid".into(),
        ));
    }

    let block_purchase_price_yuan =
        spec.secondary_market_close_price_yuan * (1.0 - spec.block_trade_negotiated_discount_rate);
    let gross_discount_spread_bps = 10_000.0 * spec.block_trade_negotiated_discount_rate;
    let total_market_value_million =
        spec.block_notional_par_million_yuan * (spec.secondary_market_close_price_yuan / 100.0);
    let daily_liquidation_mv_million =
        total_market_value_million / spec.liquidation_horizon_days as f64;
    let daily_liquidation_adv_participation_rate =
        daily_liquidation_mv_million / spec.average_daily_secondary_turnover_million_yuan;
    let estimated_market_impact_cost_bps =
        (daily_liquidation_adv_participation_rate / 0.10) * spec.market_impact_bps_per_ten_pct_adv;
    let funding_cost_bps = 10_000.0
        * spec.overnight_funding_rate_annualized
        * (spec.liquidation_horizon_days as f64 / 365.0);
    let funding_and_fee_cost_bps = funding_cost_bps + spec.round_trip_fee_and_tax_bps;
    let total_cost_bps = estimated_market_impact_cost_bps + funding_and_fee_cost_bps;
    let net_expected_bridge_arb_spread_bps = gross_discount_spread_bps - total_cost_bps;
    let net_expected_profit_million_yuan =
        total_market_value_million * (net_expected_bridge_arb_spread_bps / 10_000.0);
    let breakeven_discount_rate = total_cost_bps / 10_000.0;
    let horizon_risk_bps =
        spec.overnight_unhedged_gap_std_bps * (spec.liquidation_horizon_days as f64).sqrt();
    let bridge_arb_sharpe_like_ratio = net_expected_bridge_arb_spread_bps / horizon_risk_bps;

    let report = CbBlockTradeDiscountBridgeArbReport {
        block_purchase_price_yuan,
        gross_discount_spread_bps,
        daily_liquidation_adv_participation_rate,
        estimated_market_impact_cost_bps,
        funding_and_fee_cost_bps,
        net_expected_bridge_arb_spread_bps,
        net_expected_profit_million_yuan,
        breakeven_discount_rate,
        bridge_arb_sharpe_like_ratio,
    };
    let numeric_fields = [
        report.block_purchase_price_yuan,
        report.gross_discount_spread_bps,
        report.daily_liquidation_adv_participation_rate,
        report.estimated_market_impact_cost_bps,
        report.funding_and_fee_cost_bps,
        report.net_expected_bridge_arb_spread_bps,
        report.net_expected_profit_million_yuan,
        report.breakeven_discount_rate,
        report.bridge_arb_sharpe_like_ratio,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB block-trade discount bridge-arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFractionalShareConversionRoundingArbSpec {
    pub stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub single_lot_par_yuan: f64,
    pub max_lot_search_multiple: usize,
}

impl CbFractionalShareConversionRoundingArbSpec {
    /// Resolve prices first; lot size and search bounds remain evaluator-owned.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        single_lot_par_yuan: f64,
        max_lot_search_multiple: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        validated_bridge(ctx)?;
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let stock_price_yuan = ctx
            .market
            .spot
            .max(conversion_price_yuan + 0.01)
            .clamp(2.0, 1_000.0);
        Ok(Self {
            stock_price_yuan,
            conversion_price_yuan,
            single_lot_par_yuan,
            max_lot_search_multiple,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFractionalShareConversionRoundingArbReport {
    pub single_lot_exact_shares: f64,
    pub single_lot_integer_shares_credited: f64,
    pub single_lot_fractional_share_remainder: f64,
    pub single_lot_cash_refund_yuan: f64,
    pub single_lot_effective_conversion_value_yuan: f64,
    pub single_lot_fractional_leakage_yuan: f64,
    pub optimal_lot_multiple_minimizing_per_lot_leakage: usize,
    pub min_per_lot_fractional_leakage_yuan: f64,
}

pub fn evaluate_cb_fractional_share_conversion_rounding_arbitrage(
    spec: &CbFractionalShareConversionRoundingArbSpec,
) -> Result<CbFractionalShareConversionRoundingArbReport, crate::errors::CcbError> {
    let valid = (2.0..=1_000.0).contains(&spec.stock_price_yuan)
        && (1.0..=500.0).contains(&spec.conversion_price_yuan)
        && spec.stock_price_yuan > spec.conversion_price_yuan
        && (100.0..=10_000.0).contains(&spec.single_lot_par_yuan)
        && (1..=100).contains(&spec.max_lot_search_multiple);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB fractional share conversion rounding input is invalid".into(),
        ));
    }

    let entitlement = |lots: usize| {
        whole_share_entitlement(
            lots as f64,
            spec.single_lot_par_yuan,
            spec.conversion_price_yuan,
        )
        .ok_or_else(|| {
            crate::errors::CcbError::InvalidMarketData(
                "CB fractional share entitlement overflow".into(),
            )
        })
    };
    let single_lot_exact_shares = spec.single_lot_par_yuan / spec.conversion_price_yuan;
    let (whole, single_lot_cash_refund_yuan) = entitlement(1)?;
    let single_lot_integer_shares_credited = whole as f64;
    let single_lot_fractional_share_remainder =
        single_lot_cash_refund_yuan / spec.conversion_price_yuan;
    let single_lot_effective_conversion_value_yuan =
        single_lot_integer_shares_credited * spec.stock_price_yuan + single_lot_cash_refund_yuan;
    let premium = spec.stock_price_yuan - spec.conversion_price_yuan;
    let single_lot_fractional_leakage_yuan = single_lot_fractional_share_remainder * premium;

    // With positive premium, minimizing remainder per lot is equivalent
    // to maximizing whole shares per lot. Strict comparison keeps the first tie.
    let mut best = (1, whole, single_lot_cash_refund_yuan);
    for lots in 2..=spec.max_lot_search_multiple {
        let (shares, refund) = entitlement(lots)?;
        if shares * best.0 as u64 > best.1 * lots as u64 {
            best = (lots, shares, refund);
        }
    }
    let optimal_lot_multiple_minimizing_per_lot_leakage = best.0;
    let min_per_lot_fractional_leakage_yuan =
        best.2 / spec.conversion_price_yuan * premium / best.0 as f64;
    let report = CbFractionalShareConversionRoundingArbReport {
        single_lot_exact_shares,
        single_lot_integer_shares_credited,
        single_lot_fractional_share_remainder,
        single_lot_cash_refund_yuan,
        single_lot_effective_conversion_value_yuan,
        single_lot_fractional_leakage_yuan,
        optimal_lot_multiple_minimizing_per_lot_leakage,
        min_per_lot_fractional_leakage_yuan,
    };
    let numeric_fields = [
        report.single_lot_exact_shares,
        report.single_lot_integer_shares_credited,
        report.single_lot_fractional_share_remainder,
        report.single_lot_cash_refund_yuan,
        report.single_lot_effective_conversion_value_yuan,
        report.single_lot_fractional_leakage_yuan,
        report.min_per_lot_fractional_leakage_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB fractional share conversion rounding result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCallRedemptionTradingHaltWindowSpec {
    pub current_stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub current_cb_price_yuan: f64,
    pub call_redemption_clean_price_yuan: f64,
    pub accrued_interest_per_note_yuan: f64,
    pub trading_days_until_r3_halt: usize,
    pub conversion_only_freeze_trading_days: usize,
    pub daily_stock_volatility: f64,
    pub unconverted_retail_dormant_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCallRedemptionTradingHaltWindowReport {
    pub conversion_parity_yuan: f64,
    pub call_redemption_dirty_payout_yuan: f64,
    pub forced_redemption_loss_per_note_yuan: f64,
    pub forced_redemption_loss_pct: f64,
    pub freeze_window_volatility_haircut_yuan: f64,
    pub rational_r3_last_trade_ceiling_price_yuan: f64,
    pub required_premium_compression_to_r3_yuan: f64,
    pub expected_dormant_holder_wealth_transfer_per_100m_par_million_yuan: f64,
}

pub fn evaluate_cb_call_redemption_r3_trading_halt_and_conversion_freeze(
    spec: &CbCallRedemptionTradingHaltWindowSpec,
) -> Result<CbCallRedemptionTradingHaltWindowReport, crate::errors::CcbError> {
    let valid = (2.0..=500.0).contains(&spec.current_stock_price_yuan)
        && (1.0..=500.0).contains(&spec.conversion_price_yuan)
        && (100.0..=400.0).contains(&spec.current_cb_price_yuan)
        && (100.0..=103.0).contains(&spec.call_redemption_clean_price_yuan)
        && (0.0..=3.0).contains(&spec.accrued_interest_per_note_yuan)
        && spec.trading_days_until_r3_halt <= 15
        && (1..=5).contains(&spec.conversion_only_freeze_trading_days)
        && (0.005..=0.08).contains(&spec.daily_stock_volatility)
        && (0.001..=0.25).contains(&spec.unconverted_retail_dormant_ratio);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB call-redemption R-3 halt and conversion-freeze input is invalid".into(),
        ));
    }

    let conversion_parity_yuan =
        (100.0 / spec.conversion_price_yuan) * spec.current_stock_price_yuan;
    let call_redemption_dirty_payout_yuan =
        spec.call_redemption_clean_price_yuan + spec.accrued_interest_per_note_yuan;
    let forced_redemption_loss_per_note_yuan =
        (spec.current_cb_price_yuan - call_redemption_dirty_payout_yuan).max(0.0);
    let forced_redemption_loss_pct =
        forced_redemption_loss_per_note_yuan / spec.current_cb_price_yuan;
    let freeze_window_volatility_haircut_yuan = conversion_parity_yuan
        * spec.daily_stock_volatility
        * (spec.conversion_only_freeze_trading_days as f64).sqrt();
    let rational_r3_last_trade_ceiling_price_yuan = (conversion_parity_yuan
        - 0.5 * freeze_window_volatility_haircut_yuan)
        .max(call_redemption_dirty_payout_yuan);
    let required_premium_compression_to_r3_yuan =
        (spec.current_cb_price_yuan - rational_r3_last_trade_ceiling_price_yuan).max(0.0);
    let expected_dormant_holder_wealth_transfer_per_100m_par_million_yuan = 100.0
        * spec.unconverted_retail_dormant_ratio
        * ((conversion_parity_yuan - call_redemption_dirty_payout_yuan).max(0.0) / 100.0);
    let report = CbCallRedemptionTradingHaltWindowReport {
        conversion_parity_yuan,
        call_redemption_dirty_payout_yuan,
        forced_redemption_loss_per_note_yuan,
        forced_redemption_loss_pct,
        freeze_window_volatility_haircut_yuan,
        rational_r3_last_trade_ceiling_price_yuan,
        required_premium_compression_to_r3_yuan,
        expected_dormant_holder_wealth_transfer_per_100m_par_million_yuan,
    };
    let numeric_fields = [
        report.conversion_parity_yuan,
        report.call_redemption_dirty_payout_yuan,
        report.forced_redemption_loss_per_note_yuan,
        report.forced_redemption_loss_pct,
        report.freeze_window_volatility_haircut_yuan,
        report.rational_r3_last_trade_ceiling_price_yuan,
        report.required_premium_compression_to_r3_yuan,
        report.expected_dormant_holder_wealth_transfer_per_100m_par_million_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB call-redemption R-3 halt and conversion-freeze result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for comparing direct stock borrowing against an index-futures
/// cross-hedge when gamma scalping a Chinese convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbGammaScalpingHedgeBasisSpec {
    pub cb_dirty_price_per_100: f64,
    pub parity_per_100: f64,
    pub parity_delta: f64,
    pub parity_dollar_gamma_per_100: f64,
    pub cb_implied_volatility: f64,
    pub expected_realized_stock_volatility: f64,
    pub single_stock_borrow_fee_rate: f64,
    pub short_margin_opportunity_cost_rate: f64,
    pub index_futures_annualized_discount_rate: f64,
    pub stock_to_index_beta: f64,
    pub stock_index_r_squared: f64,
}

impl CbGammaScalpingHedgeBasisSpec {
    /// Resolve dirty price, parity, and implied volatility from the core context.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        parity_delta: f64,
        parity_dollar_gamma_per_100: f64,
        expected_realized_stock_volatility: f64,
        single_stock_borrow_fee_rate: f64,
        short_margin_opportunity_cost_rate: f64,
        index_futures_annualized_discount_rate: f64,
        stock_to_index_beta: f64,
        stock_index_r_squared: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let candidate = Self {
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            parity_per_100: bridge.parity_per_100,
            parity_delta,
            parity_dollar_gamma_per_100,
            cb_implied_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .ok_or_else(|| {
                    crate::errors::CcbError::InvalidMarketData(
                        "CB gamma-scalping context requires equity volatility".into(),
                    )
                })?
                .flat_volatility,
            expected_realized_stock_volatility,
            single_stock_borrow_fee_rate,
            short_margin_opportunity_cost_rate,
            index_futures_annualized_discount_rate,
            stock_to_index_beta,
            stock_index_r_squared,
        };
        validate_cb_gamma_scalping_hedge_basis_spec(&candidate)?;
        Ok(candidate)
    }
}

/// Carry, breakeven volatility, and idiosyncratic-risk diagnostics for the
/// two hedge channels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbGammaScalpingHedgeBasisReport {
    pub annual_direct_short_hedge_cost_per_100: f64,
    pub annual_futures_cross_hedge_cost_per_100: f64,
    pub breakeven_realized_vol_direct_short: f64,
    pub breakeven_realized_vol_futures_cross_hedge: f64,
    pub expected_annual_net_gamma_pnl_direct_short_per_100: f64,
    pub expected_annual_net_gamma_pnl_futures_per_100: f64,
    pub unhedged_idiosyncratic_annual_vol_per_100: f64,
    /// Net futures PnL divided by residual volatility. Zero at exact replication.
    pub information_ratio_futures_vs_idiosyncratic_risk: f64,
    pub optimal_hedge_channel_is_direct_short: bool,
}

fn validate_cb_gamma_scalping_hedge_basis_spec(
    spec: &CbGammaScalpingHedgeBasisSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite_fields = [
        spec.cb_dirty_price_per_100,
        spec.parity_per_100,
        spec.parity_delta,
        spec.parity_dollar_gamma_per_100,
        spec.cb_implied_volatility,
        spec.expected_realized_stock_volatility,
        spec.single_stock_borrow_fee_rate,
        spec.short_margin_opportunity_cost_rate,
        spec.index_futures_annualized_discount_rate,
        spec.stock_to_index_beta,
        spec.stock_index_r_squared,
    ];
    let valid = all_finite(&finite_fields)
        && spec.cb_dirty_price_per_100 > 0.0
        && spec.cb_dirty_price_per_100 <= 500.0
        && spec.parity_per_100 > 0.0
        && spec.parity_per_100 <= 500.0
        && spec.parity_delta > 0.0
        && spec.parity_delta <= 1.0
        && spec.parity_dollar_gamma_per_100 > 0.0
        && spec.parity_dollar_gamma_per_100 <= 200.0
        && spec.cb_implied_volatility > 0.0
        && spec.cb_implied_volatility <= 2.0
        && spec.expected_realized_stock_volatility > 0.0
        && spec.expected_realized_stock_volatility <= 2.0
        && spec.single_stock_borrow_fee_rate >= 0.0
        && spec.single_stock_borrow_fee_rate <= 0.50
        && spec.short_margin_opportunity_cost_rate >= 0.0
        && spec.short_margin_opportunity_cost_rate <= 0.20
        && spec.index_futures_annualized_discount_rate >= -0.20
        && spec.index_futures_annualized_discount_rate <= 0.40
        && spec.stock_to_index_beta > 0.0
        && spec.stock_to_index_beta <= 3.0
        && spec.stock_index_r_squared >= 0.0
        && spec.stock_index_r_squared <= 1.0;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB gamma-scalping hedge-basis input".into(),
        ));
    }
    Ok(())
}

/// Compare direct securities lending with an IC/IM futures beta hedge and
/// compute the gamma-scalping volatility breakevens.
pub fn evaluate_cb_gamma_scalping_hedge_basis(
    spec: &CbGammaScalpingHedgeBasisSpec,
) -> Result<CbGammaScalpingHedgeBasisReport, crate::errors::CcbError> {
    validate_cb_gamma_scalping_hedge_basis_spec(spec)?;
    let exposure = Wide::from_f64(spec.parity_delta) * spec.parity_per_100;
    let fee = spec.single_stock_borrow_fee_rate;
    let margin = spec.short_margin_opportunity_cost_rate;
    let beta = spec.stock_to_index_beta;
    let discount = spec.index_futures_annualized_discount_rate.max(0.);
    let direct = exposure * cash_products([[fee], [margin]]);
    let futures = exposure * beta * discount;
    let implied = Wide::from_f64(spec.cb_implied_volatility);
    let realized = Wide::from_f64(spec.expected_realized_stock_volatility);
    let gamma = spec.parity_dollar_gamma_per_100;
    // The volatility can fit in f64 even when its square cannot.
    let breakeven = |cost: Wide| {
        ql_math::scaled_math::scaled_sqrt(implied * implied + cost * 2. / gamma).to_f64()
    };
    let gross = (realized - implied) * (realized + implied) * gamma * 0.5;
    let residual = exposure * realized * (1. - spec.stock_index_r_squared).sqrt();
    let information_ratio_futures_vs_idiosyncratic_risk = if residual.is_zero() {
        0.
    } else {
        ((gross - futures) / residual).to_f64()
    };
    let report = CbGammaScalpingHedgeBasisReport {
        annual_direct_short_hedge_cost_per_100: direct.to_f64(),
        annual_futures_cross_hedge_cost_per_100: futures.to_f64(),
        breakeven_realized_vol_direct_short: breakeven(direct),
        breakeven_realized_vol_futures_cross_hedge: breakeven(futures),
        expected_annual_net_gamma_pnl_direct_short_per_100: (gross - direct).to_f64(),
        expected_annual_net_gamma_pnl_futures_per_100: (gross - futures).to_f64(),
        unhedged_idiosyncratic_annual_vol_per_100: residual.to_f64(),
        information_ratio_futures_vs_idiosyncratic_risk,
        optimal_hedge_channel_is_direct_short: cash_products([
            [fee, 1.],
            [margin, 1.],
            [-beta, discount],
        ]) <= 0.,
    };
    let outputs = [
        report.annual_direct_short_hedge_cost_per_100,
        report.annual_futures_cross_hedge_cost_per_100,
        report.breakeven_realized_vol_direct_short,
        report.breakeven_realized_vol_futures_cross_hedge,
        report.expected_annual_net_gamma_pnl_direct_short_per_100,
        report.expected_annual_net_gamma_pnl_futures_per_100,
        report.unhedged_idiosyncratic_annual_vol_per_100,
        report.information_ratio_futures_vs_idiosyncratic_risk,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB gamma-scalping hedge-basis result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Configuration for Chinese convertible-bond price-cage and suitability analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPriceCageAndSuitabilitySpec {
    pub reference_price: f64,
    pub previous_close_price: f64,
    pub tick_size: f64,
    pub cage_pct: f64,
    pub cage_min_ticks: usize,
    pub is_listing_day: bool,
    pub target_order_price: f64,
    pub board_asset_threshold_wan: f64,
    pub baseline_unrestricted_turnover_rate: f64,
    pub threshold_decay_sensitivity: f64,
}

impl CbPriceCageAndSuitabilitySpec {
    /// Use the effective clean quote per 100 for both reference prices; cage
    /// and participation assumptions remain explicit scenario inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        tick_size: f64,
        cage_pct: f64,
        cage_min_ticks: usize,
        is_listing_day: bool,
        target_order_price: f64,
        board_asset_threshold_wan: f64,
        baseline_unrestricted_turnover_rate: f64,
        threshold_decay_sensitivity: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let candidate = Self {
            reference_price: bridge.effective_clean_price_per_100.max(1.0),
            previous_close_price: bridge.effective_clean_price_per_100.max(1.0),
            tick_size,
            cage_pct,
            cage_min_ticks,
            is_listing_day,
            target_order_price,
            board_asset_threshold_wan,
            baseline_unrestricted_turnover_rate,
            threshold_decay_sensitivity,
        };
        let _ = evaluate_cb_price_cage_and_suitability_microstructure(&candidate)?;
        Ok(candidate)
    }
}

/// Output of Chinese convertible-bond price-cage and suitability analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPriceCageAndSuitabilityReport {
    pub cage_half_width: f64,
    pub cage_lower_price: f64,
    pub cage_upper_price: f64,
    pub daily_lower_limit_price: f64,
    pub daily_upper_limit_price: f64,
    pub is_order_within_price_cage: bool,
    pub cumulative_return_from_prev_close: f64,
    pub triggers_twenty_pct_suspension: bool,
    pub triggers_thirty_pct_suspension: bool,
    pub suitability_participation_factor: f64,
    pub adjusted_expected_turnover_rate: f64,
    /// Number of fixed half-width increments to the daily-clipped target,
    /// including the initial order. A target at the first edge needs one.
    pub required_cage_slices_to_reach_target: usize,
}

/// Configurable scenario using a continuous reference and the supplied
/// tick floor, width and participation model. For the venue-specific
/// listing-day order test, see [`crate::evaluate_chinese_cb_trading_microstructure`].
pub fn evaluate_cb_price_cage_and_suitability_microstructure(
    spec: &CbPriceCageAndSuitabilitySpec,
) -> Result<CbPriceCageAndSuitabilityReport, crate::errors::CcbError> {
    let finite = all_finite(&[
        spec.reference_price,
        spec.previous_close_price,
        spec.tick_size,
        spec.cage_pct,
        spec.target_order_price,
        spec.board_asset_threshold_wan,
        spec.baseline_unrestricted_turnover_rate,
        spec.threshold_decay_sensitivity,
    ]);
    if !finite
        || spec.reference_price <= 0.0
        || spec.previous_close_price <= 0.0
        || spec.tick_size <= 0.0
        || spec.cage_pct <= 0.0
        || spec.cage_pct > 0.20
        || spec.cage_min_ticks == 0
        || spec.target_order_price <= 0.0
        || spec.board_asset_threshold_wan < 0.0
        || spec.baseline_unrestricted_turnover_rate <= 0.0
        || spec.baseline_unrestricted_turnover_rate > 20.0
        || spec.threshold_decay_sensitivity < 0.0
    {
        return Err(crate::errors::CcbError::InvalidInput(
            "invalid Chinese convertible-bond price-cage and suitability input".into(),
        ));
    }
    let band = |factor: f64| cash_products([[spec.previous_close_price, factor]]);
    let (daily_lower_limit_price, daily_upper_limit_price) = if spec.is_listing_day {
        (band(0.567), band(1.573))
    } else {
        (band(0.8), band(1.2))
    };
    let effective_ref = spec
        .reference_price
        .clamp(daily_lower_limit_price, daily_upper_limit_price);
    let cage_half_width = cash_products([[effective_ref, spec.cage_pct]]).max(cash_products([[
        spec.cage_min_ticks as f64,
        spec.tick_size,
    ]]));
    let cage_lower_price =
        cash_products([[effective_ref], [-cage_half_width]]).max(daily_lower_limit_price);
    let cage_upper_price =
        cash_products([[effective_ref], [cage_half_width]]).min(daily_upper_limit_price);
    let is_order_within_price_cage =
        (cage_lower_price..=cage_upper_price).contains(&spec.target_order_price);
    let cumulative_return_from_prev_close =
        (spec.reference_price - spec.previous_close_price) / spec.previous_close_price;
    let triggers_twenty_pct_suspension =
        spec.is_listing_day && cumulative_return_from_prev_close.abs() >= 0.20 - 1e-12;
    let triggers_thirty_pct_suspension =
        spec.is_listing_day && cumulative_return_from_prev_close.abs() >= 0.30 - 1e-12;
    let clamped_target = spec
        .target_order_price
        .clamp(daily_lower_limit_price, daily_upper_limit_price);
    // Check the remainder against the quoted endpoints before taking the
    // ceiling. A binary subtraction can add a slice at an exact boundary.
    let upper = clamped_target.max(effective_ref);
    let lower = clamped_target.min(effective_ref);
    let whole = ((upper - lower) / cage_half_width) as usize;
    let more = cash_products([[upper, 1.], [-lower, 1.], [-cage_half_width, whole as f64]]) > 0.;
    let required_cage_slices_to_reach_target = whole.saturating_add(usize::from(more)).max(1);
    let suitability_participation_factor = (-spec.threshold_decay_sensitivity
        * (spec.board_asset_threshold_wan / 10.0))
        .exp()
        .clamp(0.05, 1.0);
    let adjusted_expected_turnover_rate =
        spec.baseline_unrestricted_turnover_rate * suitability_participation_factor;
    let report = CbPriceCageAndSuitabilityReport {
        cage_half_width,
        cage_lower_price,
        cage_upper_price,
        daily_lower_limit_price,
        daily_upper_limit_price,
        is_order_within_price_cage,
        cumulative_return_from_prev_close,
        triggers_twenty_pct_suspension,
        triggers_thirty_pct_suspension,
        suitability_participation_factor,
        adjusted_expected_turnover_rate,
        required_cage_slices_to_reach_target,
    };
    if !all_finite(&[
        report.cage_half_width,
        report.cage_lower_price,
        report.cage_upper_price,
        report.daily_lower_limit_price,
        report.daily_upper_limit_price,
        report.cumulative_return_from_prev_close,
        report.suitability_participation_factor,
        report.adjusted_expected_turnover_rate,
    ]) {
        return Err(crate::errors::CcbError::InvalidInput(
            "Chinese convertible-bond price-cage and suitability result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Block-trade discount and overnight liquidation scenario; one lot is 1,000 par.
/// The supplied size/price screens are model conventions, not venue certification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSzseSseBlockTradeAndOvernightVwapArbSpec {
    pub block_trade_lots: usize,
    pub previous_close_dirty_price_per_100: f64,
    pub closing_continuous_dirty_price_per_100: f64,
    pub negotiated_block_discount_rate: f64,
    pub pre_held_t0_inventory_hedge_fraction: f64,
    pub cb_overnight_gap_volatility: f64,
    pub risk_aversion_var_z_multiplier: f64,
    pub cb_average_daily_turnover_million_yuan: f64,
    pub next_day_twap_impact_coeff_bps: f64,
    pub round_trip_exchange_and_broker_fee_bps: f64,
}

impl CbSzseSseBlockTradeAndOvernightVwapArbSpec {
    /// Bridge the dirty quote and annual equity volatility into the overnight proxy.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        block_trade_lots: usize,
        previous_close_dirty_price_per_100: f64,
        negotiated_block_discount_rate: f64,
        pre_held_t0_inventory_hedge_fraction: f64,
        risk_aversion_var_z_multiplier: f64,
        cb_average_daily_turnover_million_yuan: f64,
        next_day_twap_impact_coeff_bps: f64,
        round_trip_exchange_and_broker_fee_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let annual_vol = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.30, |surface| surface.flat_volatility);
        if !annual_vol.is_finite() || annual_vol <= 0.0 {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB SSE/SZSE block trade and overnight VWAP arb input is invalid".into(),
            ));
        }
        let spec = Self {
            block_trade_lots,
            previous_close_dirty_price_per_100,
            closing_continuous_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(50.0, 500.0),
            negotiated_block_discount_rate,
            pre_held_t0_inventory_hedge_fraction,
            cb_overnight_gap_volatility: (annual_vol / 242.0_f64.sqrt()).clamp(0.001, 0.20),
            risk_aversion_var_z_multiplier,
            cb_average_daily_turnover_million_yuan,
            next_day_twap_impact_coeff_bps,
            round_trip_exchange_and_broker_fee_bps,
        };
        if !cb_szse_sse_block_trade_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB SSE/SZSE block trade and overnight VWAP arb input is invalid".into(),
            ));
        }
        let _ = evaluate_cb_szse_sse_block_trade_and_overnight_vwap_arb(&spec)?;
        Ok(spec)
    }
}

/// Eligibility screens and discount capture net of overnight risk and friction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSzseSseBlockTradeAndOvernightVwapArbReport {
    pub block_par_notional_yuan: f64,
    pub negotiated_block_execution_price_per_100: f64,
    pub block_transaction_notional_yuan: f64,
    pub meets_exchange_minimum_block_size: bool,
    pub is_within_daily_twenty_pct_price_bounds: bool,
    pub gross_discount_capture_yuan: f64,
    pub unhedged_overnight_gap_risk_charge_yuan: f64,
    pub next_day_twap_market_impact_cost_yuan: f64,
    pub total_fee_and_execution_friction_yuan: f64,
    pub risk_adjusted_net_block_arb_pnl_yuan: f64,
    pub is_executable_profitable_block_arb: bool,
}

fn cb_szse_sse_block_trade_inputs_valid(spec: &CbSzseSseBlockTradeAndOvernightVwapArbSpec) -> bool {
    all_finite(&[
        spec.previous_close_dirty_price_per_100,
        spec.closing_continuous_dirty_price_per_100,
        spec.negotiated_block_discount_rate,
        spec.pre_held_t0_inventory_hedge_fraction,
        spec.cb_overnight_gap_volatility,
        spec.risk_aversion_var_z_multiplier,
        spec.cb_average_daily_turnover_million_yuan,
        spec.next_day_twap_impact_coeff_bps,
        spec.round_trip_exchange_and_broker_fee_bps,
    ]) && (100..=5_000_000).contains(&spec.block_trade_lots)
        && (50.0..=500.0).contains(&spec.previous_close_dirty_price_per_100)
        && (50.0..=500.0).contains(&spec.closing_continuous_dirty_price_per_100)
        && (0.0..=0.25).contains(&spec.negotiated_block_discount_rate)
        && (0.0..=1.0).contains(&spec.pre_held_t0_inventory_hedge_fraction)
        && (0.001..=0.20).contains(&spec.cb_overnight_gap_volatility)
        && (0.0..=4.0).contains(&spec.risk_aversion_var_z_multiplier)
        && (1.0..=50_000.0).contains(&spec.cb_average_daily_turnover_million_yuan)
        && (0.0..=500.0).contains(&spec.next_day_twap_impact_coeff_bps)
        && (0.0..=100.0).contains(&spec.round_trip_exchange_and_broker_fee_bps)
}

/// Model T+1 liquidation risk after selling pre-held T+0 inventory at the close.
/// The API name retains VWAP terminology; impact uses the specified TWAP proxy.
pub fn evaluate_cb_szse_sse_block_trade_and_overnight_vwap_arb(
    spec: &CbSzseSseBlockTradeAndOvernightVwapArbSpec,
) -> Result<CbSzseSseBlockTradeAndOvernightVwapArbReport, crate::errors::CcbError> {
    if !cb_szse_sse_block_trade_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB SSE/SZSE block trade and overnight VWAP arb input is invalid".into(),
        ));
    }
    let block_par_notional_yuan = 1_000.0 * (spec.block_trade_lots as f64);
    let negotiated_block_execution_price_per_100 =
        spec.closing_continuous_dirty_price_per_100 * (1.0 - spec.negotiated_block_discount_rate);
    let block_transaction_notional_yuan =
        block_par_notional_yuan * (negotiated_block_execution_price_per_100 / 100.0);
    let meets_exchange_minimum_block_size =
        spec.block_trade_lots >= 1_000 || block_transaction_notional_yuan >= 1_000_000.0;
    let is_within_daily_twenty_pct_price_bounds = negotiated_block_execution_price_per_100
        >= 0.80 * spec.previous_close_dirty_price_per_100 - 1e-9
        && negotiated_block_execution_price_per_100
            <= 1.20 * spec.previous_close_dirty_price_per_100 + 1e-9;
    let gross_discount_capture_yuan = block_par_notional_yuan
        * ((spec.closing_continuous_dirty_price_per_100
            - negotiated_block_execution_price_per_100)
            / 100.0);
    let unhedged_fraction = 1.0 - spec.pre_held_t0_inventory_hedge_fraction;
    let unhedged_overnight_gap_risk_charge_yuan = block_transaction_notional_yuan
        * unhedged_fraction
        * spec.risk_aversion_var_z_multiplier
        * spec.cb_overnight_gap_volatility;
    let adv_participation = (block_transaction_notional_yuan / 1_000_000.0)
        / spec.cb_average_daily_turnover_million_yuan;
    let next_day_twap_market_impact_cost_yuan = block_transaction_notional_yuan
        * unhedged_fraction
        * spec.next_day_twap_impact_coeff_bps
        * 1e-4
        * adv_participation.sqrt();
    let total_fee_and_execution_friction_yuan =
        block_transaction_notional_yuan * spec.round_trip_exchange_and_broker_fee_bps * 1e-4
            + next_day_twap_market_impact_cost_yuan;
    let risk_adjusted_net_block_arb_pnl_yuan = gross_discount_capture_yuan
        - unhedged_overnight_gap_risk_charge_yuan
        - total_fee_and_execution_friction_yuan;
    let is_executable_profitable_block_arb = meets_exchange_minimum_block_size
        && is_within_daily_twenty_pct_price_bounds
        && risk_adjusted_net_block_arb_pnl_yuan > 0.0;
    let report = CbSzseSseBlockTradeAndOvernightVwapArbReport {
        block_par_notional_yuan,
        negotiated_block_execution_price_per_100,
        block_transaction_notional_yuan,
        meets_exchange_minimum_block_size,
        is_within_daily_twenty_pct_price_bounds,
        gross_discount_capture_yuan,
        unhedged_overnight_gap_risk_charge_yuan,
        next_day_twap_market_impact_cost_yuan,
        total_fee_and_execution_friction_yuan,
        risk_adjusted_net_block_arb_pnl_yuan,
        is_executable_profitable_block_arb,
    };
    if !all_finite(&[
        report.block_par_notional_yuan,
        report.negotiated_block_execution_price_per_100,
        report.block_transaction_notional_yuan,
        report.gross_discount_capture_yuan,
        report.unhedged_overnight_gap_risk_charge_yuan,
        report.next_day_twap_market_impact_cost_yuan,
        report.total_fee_and_execution_friction_yuan,
        report.risk_adjusted_net_block_arb_pnl_yuan,
    ]) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB SSE/SZSE block trade and overnight VWAP arb result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// One-day inventory-skew and two-sided quoting scenario with supplied exchange thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationSpec {
    pub cb_mid_price_per_100: f64,
    pub net_inventory_par_million_yuan: f64,
    pub max_inventory_limit_par_million_yuan: f64,
    pub unhedged_daily_return_volatility: f64,
    pub inventory_risk_aversion_gamma: f64,
    pub order_arrival_intensity_kappa: f64,
    pub exchange_max_allowed_bid_ask_spread_bps: f64,
    pub daily_effective_quote_time_participation_ratio: f64,
    pub exchange_min_required_quote_participation_ratio: f64,
    pub expected_daily_market_making_turnover_million_yuan: f64,
    pub adverse_selection_informed_flow_cost_bps: f64,
    pub exchange_handling_fee_rebate_bps: f64,
}

impl CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationSpec {
    /// Derive the per-100 midpoint from the unified contract bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        net_inventory_par_million_yuan: f64,
        max_inventory_limit_par_million_yuan: f64,
        unhedged_daily_return_volatility: f64,
        inventory_risk_aversion_gamma: f64,
        order_arrival_intensity_kappa: f64,
        exchange_max_allowed_bid_ask_spread_bps: f64,
        daily_effective_quote_time_participation_ratio: f64,
        exchange_min_required_quote_participation_ratio: f64,
        expected_daily_market_making_turnover_million_yuan: f64,
        adverse_selection_informed_flow_cost_bps: f64,
        exchange_handling_fee_rebate_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let cb_mid_price_per_100 = bridge.effective_dirty_price_per_100.clamp(70.0, 300.0);
        Ok(Self {
            cb_mid_price_per_100,
            net_inventory_par_million_yuan,
            max_inventory_limit_par_million_yuan,
            unhedged_daily_return_volatility,
            inventory_risk_aversion_gamma,
            order_arrival_intensity_kappa,
            exchange_max_allowed_bid_ask_spread_bps,
            daily_effective_quote_time_participation_ratio,
            exchange_min_required_quote_participation_ratio,
            expected_daily_market_making_turnover_million_yuan,
            adverse_selection_informed_flow_cost_bps,
            exchange_handling_fee_rebate_bps,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationReport {
    pub inventory_utilization_ratio: f64,
    pub reservation_mid_price_skew_bps: f64,
    pub reservation_mid_price_per_100: f64,
    pub unconstrained_optimal_spread_bps: f64,
    pub effective_quoted_spread_bps: f64,
    pub quoted_bid_price_per_100: f64,
    pub quoted_ask_price_per_100: f64,
    pub daily_gross_spread_and_rebate_revenue_yuan: f64,
    pub daily_inventory_and_adverse_selection_cost_yuan: f64,
    pub expected_daily_net_market_making_pnl_yuan: f64,
    pub qualifies_for_exchange_fee_rebate_tier: bool,
    pub triggers_spread_cap_binding_or_exemption_request: bool,
}

/// Evaluate the supplied Avellaneda-Stoikov inventory and fee-rebate approximation.
/// Participation alone determines the modeled rebate; the exemption flag is a risk
/// signal, not an exchange approval or a simulation of quote size and limit locks.
pub fn evaluate_cb_securities_firm_market_maker_inventory_spread_and_quote_obligation(
    spec: &CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationSpec,
) -> Result<
    CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationReport,
    crate::errors::CcbError,
> {
    let domains = [
        (spec.cb_mid_price_per_100, 50.0, 500.0),
        (spec.max_inventory_limit_par_million_yuan, 5.0, 5_000.0),
        (
            spec.net_inventory_par_million_yuan,
            -spec.max_inventory_limit_par_million_yuan,
            spec.max_inventory_limit_par_million_yuan,
        ),
        (spec.unhedged_daily_return_volatility, 0.001, 0.10),
        (spec.inventory_risk_aversion_gamma, 0.1, 50.0),
        (spec.order_arrival_intensity_kappa, 1.0, 500.0),
        (spec.exchange_max_allowed_bid_ask_spread_bps, 5.0, 200.0),
        (
            spec.daily_effective_quote_time_participation_ratio,
            0.0,
            1.0,
        ),
        (
            spec.exchange_min_required_quote_participation_ratio,
            0.50,
            0.95,
        ),
        (
            spec.expected_daily_market_making_turnover_million_yuan,
            1.0,
            10_000.0,
        ),
        (spec.adverse_selection_informed_flow_cost_bps, 0.0, 100.0),
        (spec.exchange_handling_fee_rebate_bps, 0.0, 20.0),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB market-maker inventory and quote obligation specification".into(),
        ));
    }
    let inventory_utilization_ratio =
        spec.net_inventory_par_million_yuan / spec.max_inventory_limit_par_million_yuan;
    let daily_var = spec.unhedged_daily_return_volatility * spec.unhedged_daily_return_volatility;
    let reservation_mid_price_skew_bps =
        -10_000.0 * inventory_utilization_ratio * spec.inventory_risk_aversion_gamma * daily_var;
    let reservation_mid_price_per_100 =
        (spec.cb_mid_price_per_100 * (1.0 + reservation_mid_price_skew_bps * 1e-4)).max(1.0);
    let liquidity_component_bps = 10_000.0
        * (2.0 / spec.inventory_risk_aversion_gamma)
        * (spec.inventory_risk_aversion_gamma / spec.order_arrival_intensity_kappa).ln_1p();
    let unconstrained_optimal_spread_bps =
        10_000.0 * spec.inventory_risk_aversion_gamma * daily_var
            + liquidity_component_bps
            + spec.adverse_selection_informed_flow_cost_bps;
    let effective_quoted_spread_bps =
        unconstrained_optimal_spread_bps.min(spec.exchange_max_allowed_bid_ask_spread_bps);
    let half_spread_price = spec.cb_mid_price_per_100 * 0.5 * (effective_quoted_spread_bps * 1e-4);
    let quoted_bid_price_per_100 = (reservation_mid_price_per_100 - half_spread_price).max(0.01);
    let quoted_ask_price_per_100 = reservation_mid_price_per_100 + half_spread_price;
    let qualifies_for_exchange_fee_rebate_tier = spec
        .daily_effective_quote_time_participation_ratio
        >= spec.exchange_min_required_quote_participation_ratio;
    let effective_rebate_bps = if qualifies_for_exchange_fee_rebate_tier {
        spec.exchange_handling_fee_rebate_bps
    } else {
        0.0
    };
    let daily_gross_spread_and_rebate_revenue_yuan = spec
        .expected_daily_market_making_turnover_million_yuan
        * 1_000_000.0
        * ((0.5 * effective_quoted_spread_bps + effective_rebate_bps) * 1e-4);
    let inventory_market_value_yuan = spec.net_inventory_par_million_yuan.abs()
        * (spec.cb_mid_price_per_100 / 100.0)
        * 1_000_000.0;
    let daily_inventory_risk_charge_yuan =
        0.5 * spec.inventory_risk_aversion_gamma * daily_var * inventory_market_value_yuan;
    let daily_adverse_selection_yuan = spec.expected_daily_market_making_turnover_million_yuan
        * 1_000_000.0
        * (spec.adverse_selection_informed_flow_cost_bps * 1e-4);
    let daily_inventory_and_adverse_selection_cost_yuan =
        daily_inventory_risk_charge_yuan + daily_adverse_selection_yuan;
    let expected_daily_net_market_making_pnl_yuan = daily_gross_spread_and_rebate_revenue_yuan
        - daily_inventory_and_adverse_selection_cost_yuan;
    let triggers_spread_cap_binding_or_exemption_request = unconstrained_optimal_spread_bps
        > spec.exchange_max_allowed_bid_ask_spread_bps
        || cash_products([
            [spec.net_inventory_par_million_yuan.abs(), 1.],
            [-spec.max_inventory_limit_par_million_yuan, 0.90],
        ]) >= 0.;
    let report = CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationReport {
        inventory_utilization_ratio,
        reservation_mid_price_skew_bps,
        reservation_mid_price_per_100,
        unconstrained_optimal_spread_bps,
        effective_quoted_spread_bps,
        quoted_bid_price_per_100,
        quoted_ask_price_per_100,
        daily_gross_spread_and_rebate_revenue_yuan,
        daily_inventory_and_adverse_selection_cost_yuan,
        expected_daily_net_market_making_pnl_yuan,
        qualifies_for_exchange_fee_rebate_tier,
        triggers_spread_cap_binding_or_exemption_request,
    };
    if !all_finite(&[
        report.inventory_utilization_ratio,
        report.reservation_mid_price_skew_bps,
        report.reservation_mid_price_per_100,
        report.unconstrained_optimal_spread_bps,
        report.effective_quoted_spread_bps,
        report.quoted_bid_price_per_100,
        report.quoted_ask_price_per_100,
        report.daily_gross_spread_and_rebate_revenue_yuan,
        report.daily_inventory_and_adverse_selection_cost_yuan,
        report.expected_daily_net_market_making_pnl_yuan,
    ]) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB market-maker inventory and quote obligation result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Bilateral quoting scenario with caller-supplied spread and presence duties.
/// These assumptions are not a determination of current exchange requirements.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationSpec {
    pub cb_mid_price_100: f64,
    pub cb_effective_delta: f64,
    pub underlying_stock_daily_volatility: f64,
    pub current_inventory_lots: f64,
    pub max_inventory_limit_lots: f64,
    pub inventory_risk_aversion_gamma: f64,
    pub unconstrained_optimal_spread_100: f64,
    pub exchange_max_allowed_spread_cap_100: f64,
    pub required_min_presence_time_ratio: f64,
    pub actual_presence_time_ratio: f64,
    pub daily_matched_turnover_million_cny: f64,
    pub toxic_informed_flow_share: f64,
    pub adverse_selection_loss_per_toxic_100: f64,
    pub exchange_fee_rebate_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationReport {
    pub daily_cb_price_variance_100: f64,
    pub normalized_inventory_utilization_ratio: f64,
    pub inventory_reservation_price_skew_100: f64,
    pub reservation_mid_price_100: f64,
    pub effective_quoted_spread_100: f64,
    pub spread_cap_binding_compression_100: f64,
    pub quoted_bid_price_100: f64,
    pub quoted_ask_price_100: f64,
    pub meets_exchange_presence_obligation: bool,
    pub gross_spread_capture_thousand_cny: f64,
    pub toxic_flow_adverse_selection_cost_thousand_cny: f64,
    pub earned_exchange_fee_rebate_thousand_cny: f64,
    pub net_daily_market_making_pnl_thousand_cny: f64,
}

/// Evaluate inventory-skewed quotes and spread/adverse-selection/rebate PnL.
/// Reservation prices are not clipped; extreme risk assumptions can imply a
/// negative bid and remain visible as a scenario diagnostic.
pub fn evaluate_cb_securities_firm_market_maker_bilateral_quote_inventory_and_spread_obligation(
    spec: &CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationSpec,
) -> Result<
    CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "CB securities-firm bilateral quoting inventory and spread obligation is invalid"
                .into(),
        )
    };
    if !all_finite(&[
        spec.cb_mid_price_100,
        spec.cb_effective_delta,
        spec.underlying_stock_daily_volatility,
        spec.current_inventory_lots,
        spec.max_inventory_limit_lots,
        spec.inventory_risk_aversion_gamma,
        spec.unconstrained_optimal_spread_100,
        spec.exchange_max_allowed_spread_cap_100,
        spec.required_min_presence_time_ratio,
        spec.actual_presence_time_ratio,
        spec.daily_matched_turnover_million_cny,
        spec.toxic_informed_flow_share,
        spec.adverse_selection_loss_per_toxic_100,
        spec.exchange_fee_rebate_bps,
    ]) || spec.cb_mid_price_100 <= 0.0
        || !(0.0..=1.0).contains(&spec.cb_effective_delta)
        || spec.underlying_stock_daily_volatility <= 0.0
        || spec.max_inventory_limit_lots <= 0.0
        || spec.current_inventory_lots.abs() > spec.max_inventory_limit_lots
        || spec.inventory_risk_aversion_gamma <= 0.0
        || spec.unconstrained_optimal_spread_100 <= 0.0
        || spec.exchange_max_allowed_spread_cap_100 <= 0.0
        || !(0.0..=1.0).contains(&spec.required_min_presence_time_ratio)
        || spec.required_min_presence_time_ratio <= 0.0
        || !(0.0..=1.0).contains(&spec.actual_presence_time_ratio)
        || spec.daily_matched_turnover_million_cny < 0.0
        || !(0.0..=1.0).contains(&spec.toxic_informed_flow_share)
        || spec.adverse_selection_loss_per_toxic_100 < 0.0
        || spec.exchange_fee_rebate_bps < 0.0
    {
        return Err(invalid());
    }

    let move_size = Wide::from_f64(spec.cb_mid_price_100)
        * spec.cb_effective_delta
        * spec.underlying_stock_daily_volatility;
    let variance = move_size * move_size;
    let utilization = Wide::from_f64(spec.current_inventory_lots) / spec.max_inventory_limit_lots;
    let daily_cb_price_variance_100 = variance.to_f64();
    let normalized_inventory_utilization_ratio = utilization.to_f64();
    let inventory_reservation_price_skew_100 =
        (-utilization * spec.inventory_risk_aversion_gamma * variance).to_f64();
    let reservation_mid_price_100 = spec.cb_mid_price_100 + inventory_reservation_price_skew_100;
    let effective_quoted_spread_100 = spec
        .unconstrained_optimal_spread_100
        .min(spec.exchange_max_allowed_spread_cap_100);
    let spread_cap_binding_compression_100 =
        (spec.unconstrained_optimal_spread_100 - spec.exchange_max_allowed_spread_cap_100).max(0.0);
    let quoted_bid_price_100 = reservation_mid_price_100 - 0.5 * effective_quoted_spread_100;
    let quoted_ask_price_100 = reservation_mid_price_100 + 0.5 * effective_quoted_spread_100;
    let meets_exchange_presence_obligation =
        spec.actual_presence_time_ratio >= spec.required_min_presence_time_ratio;
    // Per-100 spread and adverse selection use traded units. Rebates
    // use traded cash. Apply the million-to-thousand conversion only once.
    let cash = Wide::from_f64(spec.daily_matched_turnover_million_cny) * 1000.;
    let units = cash / spec.cb_mid_price_100;
    let half = Wide::from_f64(effective_quoted_spread_100) * 0.5;
    let capture = units * half * (1. - spec.toxic_informed_flow_share);
    let markout = Wide::from_f64(spec.adverse_selection_loss_per_toxic_100) - half;
    let loss = if markout.hi > 0. {
        units * spec.toxic_informed_flow_share * markout
    } else {
        Wide::ZERO
    };
    let rebate = if meets_exchange_presence_obligation {
        cash * spec.exchange_fee_rebate_bps / 10000.
    } else {
        Wide::ZERO
    };
    let report = CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationReport {
        daily_cb_price_variance_100,
        normalized_inventory_utilization_ratio,
        inventory_reservation_price_skew_100,
        reservation_mid_price_100,
        effective_quoted_spread_100,
        spread_cap_binding_compression_100,
        quoted_bid_price_100,
        quoted_ask_price_100,
        meets_exchange_presence_obligation,
        gross_spread_capture_thousand_cny: capture.to_f64(),
        toxic_flow_adverse_selection_cost_thousand_cny: loss.to_f64(),
        earned_exchange_fee_rebate_thousand_cny: rebate.to_f64(),
        net_daily_market_making_pnl_thousand_cny: (capture - loss + rebate).to_f64(),
    };
    if !all_finite(&[
        report.daily_cb_price_variance_100,
        report.normalized_inventory_utilization_ratio,
        report.inventory_reservation_price_skew_100,
        report.reservation_mid_price_100,
        report.effective_quoted_spread_100,
        report.spread_cap_binding_compression_100,
        report.quoted_bid_price_100,
        report.quoted_ask_price_100,
        report.gross_spread_capture_thousand_cny,
        report.toxic_flow_adverse_selection_cost_thousand_cny,
        report.earned_exchange_fee_rebate_thousand_cny,
        report.net_daily_market_making_pnl_thousand_cny,
    ]) {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied DMA latency, FIFO queue decay and price-cage execution assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateSpec {
    pub cb_reference_price_100: f64,
    pub target_breakout_move_100: f64,
    pub breakout_price_velocity_100_per_sec: f64,
    pub dma_tick_to_trade_latency_ms: f64,
    pub order_submission_price_offset_100: f64,
    pub queue_decay_half_life_ms: f64,
    pub price_dispersion_noise_std_100: f64,
    pub round_trip_commission_and_slippage_100: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateReport {
    pub exchange_price_cage_max_offset_100: f64,
    pub exchange_price_cage_upper_limit_100: f64,
    pub latency_price_drift_100: f64,
    pub effective_arrival_price_100: f64,
    pub price_cage_headroom_at_arrival_100: f64,
    pub price_cage_order_rejection_probability: f64,
    pub fifo_queue_fill_probability: f64,
    pub effective_execution_probability: f64,
    pub uncaptured_move_due_to_latency_100: f64,
    pub expected_net_t0_alpha_per_100: f64,
}

/// Reduced-form DMA scenario with a 2% / 0.10 price offset, logistic
/// rejection noise and independent exponential queue survival. These are
/// scenario assumptions, separate from the dated exchange order rules.
pub fn evaluate_cb_brokerage_quantitative_dma_co_location_latency_and_price_cage_reject_rate(
    spec: &CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateSpec,
) -> Result<
    CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "DMA latency and price-cage execution inputs or results are invalid".into(),
        )
    };
    if !all_finite(&[
        spec.cb_reference_price_100,
        spec.target_breakout_move_100,
        spec.breakout_price_velocity_100_per_sec,
        spec.dma_tick_to_trade_latency_ms,
        spec.order_submission_price_offset_100,
        spec.queue_decay_half_life_ms,
        spec.price_dispersion_noise_std_100,
        spec.round_trip_commission_and_slippage_100,
    ]) || spec.cb_reference_price_100 <= 0.0
        || spec.target_breakout_move_100 <= 0.0
        || spec.breakout_price_velocity_100_per_sec <= 0.0
        || !(0.0..=5_000.0).contains(&spec.dma_tick_to_trade_latency_ms)
        || spec.dma_tick_to_trade_latency_ms <= 0.0
        || spec.order_submission_price_offset_100 < 0.0
        || spec.queue_decay_half_life_ms <= 0.0
        || spec.price_dispersion_noise_std_100 <= 0.0
        || spec.round_trip_commission_and_slippage_100 < 0.0
    {
        return Err(invalid());
    }

    let exchange_price_cage_max_offset_100 =
        cash_products([[spec.cb_reference_price_100, 0.02]]).max(0.10);
    let exchange_price_cage_upper_limit_100 =
        spec.cb_reference_price_100 + exchange_price_cage_max_offset_100;
    let latency_price_drift_100 = cash_products([[
        spec.breakout_price_velocity_100_per_sec,
        spec.dma_tick_to_trade_latency_ms,
        0.001,
    ]]);
    let effective_arrival_price_100 = spec.cb_reference_price_100 + latency_price_drift_100;
    let price_cage_headroom_at_arrival_100 = cash_products([
        [exchange_price_cage_max_offset_100],
        [-spec.order_submission_price_offset_100],
        [latency_price_drift_100],
    ]);
    let z = price_cage_headroom_at_arrival_100 / spec.price_dispersion_noise_std_100;
    let small = (-z.abs()).exp();
    let rejection = if z >= 0. { small } else { 1. };
    let price_cage_order_rejection_probability = rejection / (1. + small);
    let log_fill = -core::f64::consts::LN_2
        * (spec.dma_tick_to_trade_latency_ms / spec.queue_decay_half_life_ms);
    let fifo_queue_fill_probability = log_fill.exp();
    // Log acceptance is min(z, 0) - log(1 + exp(-|z|)). Carry the tail
    // through the payoff even if execution alone underflows.
    let execution = Wide::from_log_product(1. / (1. + small), log_fill + z.min(0.));
    let effective_execution_probability = execution.to_f64();
    let uncaptured_move_due_to_latency_100 =
        spec.target_breakout_move_100.min(latency_price_drift_100);
    let net_move = cash_products([
        [spec.target_breakout_move_100],
        [-uncaptured_move_due_to_latency_100],
        [-spec.round_trip_commission_and_slippage_100],
    ]);
    let expected_net_t0_alpha_per_100 = (execution * net_move).to_f64();
    let report = CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateReport {
        exchange_price_cage_max_offset_100,
        exchange_price_cage_upper_limit_100,
        latency_price_drift_100,
        effective_arrival_price_100,
        price_cage_headroom_at_arrival_100,
        price_cage_order_rejection_probability,
        fifo_queue_fill_probability,
        effective_execution_probability,
        uncaptured_move_due_to_latency_100,
        expected_net_t0_alpha_per_100,
    };
    if !all_finite(&[
        report.exchange_price_cage_max_offset_100,
        report.exchange_price_cage_upper_limit_100,
        report.latency_price_drift_100,
        report.effective_arrival_price_100,
        report.price_cage_headroom_at_arrival_100,
        report.price_cage_order_rejection_probability,
        report.fifo_queue_fill_probability,
        report.effective_execution_probability,
        report.uncaptured_move_due_to_latency_100,
        report.expected_net_t0_alpha_per_100,
    ]) {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied cash-in-lieu, equity execution cost, and conversion-batch assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFractionalShareCashInLieuAndOddLotConversionOptimizationSpec {
    pub cb_lots_to_convert: usize,
    pub stock_spot_price_yuan: f64,
    pub effective_conversion_price_yuan: f64,
    pub cb_dirty_price_per_100: f64,
    pub odd_lot_liquidation_slippage_bps: f64,
    pub standard_equity_sell_fee_bps: f64,
    pub min_commission_floor_yuan: f64,
    pub max_batch_search_lots: usize,
}

impl CbFractionalShareCashInLieuAndOddLotConversionOptimizationSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_lots_to_convert: usize,
        odd_lot_liquidation_slippage_bps: f64,
        standard_equity_sell_fee_bps: f64,
        min_commission_floor_yuan: f64,
        max_batch_search_lots: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let effective_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let spec = Self {
            cb_lots_to_convert,
            stock_spot_price_yuan: ctx.market.spot.clamp(1.0, 500.0),
            effective_conversion_price_yuan,
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100.clamp(70.0, 500.0),
            odd_lot_liquidation_slippage_bps,
            standard_equity_sell_fee_bps,
            min_commission_floor_yuan,
            max_batch_search_lots,
        };
        let _ =
            evaluate_cb_fractional_share_cash_in_lieu_and_odd_lot_conversion_optimization(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFractionalShareCashInLieuAndOddLotConversionOptimizationReport {
    pub exact_unrounded_converted_shares: f64,
    pub whole_converted_shares: usize,
    pub fractional_share_remainder: f64,
    pub csdc_cash_in_lieu_refund_yuan: f64,
    pub fractional_share_forfeited_gain_yuan: f64,
    pub board_lot_100_share_count: usize,
    pub odd_lot_remainder_shares: usize,
    pub odd_lot_execution_slippage_and_fee_drag_yuan: f64,
    pub net_realized_conversion_proceeds_per_100: f64,
    pub optimal_batch_conversion_lots: usize,
    pub friction_saved_by_optimal_batch_bps: f64,
}

/// Search the bounded batch range, retaining the smallest batch on equal
/// costs. The cash leg refunds unconverted principal at the strike. No
/// accrued coupon on that residual principal is supplied in this scenario.
pub fn evaluate_cb_fractional_share_cash_in_lieu_and_odd_lot_conversion_optimization(
    spec: &CbFractionalShareCashInLieuAndOddLotConversionOptimizationSpec,
) -> Result<CbFractionalShareCashInLieuAndOddLotConversionOptimizationReport, crate::errors::CcbError>
{
    if !all_finite(&[
        spec.stock_spot_price_yuan,
        spec.effective_conversion_price_yuan,
        spec.cb_dirty_price_per_100,
        spec.odd_lot_liquidation_slippage_bps,
        spec.standard_equity_sell_fee_bps,
        spec.min_commission_floor_yuan,
    ]) || !(1..=100_000).contains(&spec.cb_lots_to_convert)
        || !(1.0..=500.0).contains(&spec.stock_spot_price_yuan)
        || !(1.0..=500.0).contains(&spec.effective_conversion_price_yuan)
        || !(70.0..=500.0).contains(&spec.cb_dirty_price_per_100)
        || !(0.0..=300.0).contains(&spec.odd_lot_liquidation_slippage_bps)
        || !(1.0..=50.0).contains(&spec.standard_equity_sell_fee_bps)
        || !(0.0..=20.0).contains(&spec.min_commission_floor_yuan)
        || !(1..=50).contains(&spec.max_batch_search_lots)
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid fractional-share cash-in-lieu and odd-lot conversion inputs".into(),
        ));
    }
    struct Batch {
        raw_shares: f64,
        whole_shares: usize,
        fractional_remainder: f64,
        cash_in_lieu: f64,
        forfeited_gain: f64,
        gross_equity: f64,
        drag: f64,
        lots: usize,
        floor_binds: bool,
    }
    let batch = |lots: usize| -> Result<Batch, crate::errors::CcbError> {
        let raw_shares = (1000.0 * lots as f64) / spec.effective_conversion_price_yuan;
        let (whole, cash_in_lieu) =
            whole_share_entitlement(lots as f64, 1000., spec.effective_conversion_price_yuan)
                .ok_or_else(|| {
                    crate::errors::CcbError::InvalidSpec("odd-lot entitlement overflow".into())
                })?;
        let whole_shares = whole as usize;
        let fractional_remainder = cash_in_lieu / spec.effective_conversion_price_yuan;
        let forfeited_gain = fractional_remainder
            * (spec.stock_spot_price_yuan - spec.effective_conversion_price_yuan);
        let gross_equity = whole_shares as f64 * spec.stock_spot_price_yuan;
        let drag = (whole_shares % 100) as f64
            * spec.stock_spot_price_yuan
            * (spec.odd_lot_liquidation_slippage_bps * 1e-4)
            + spec
                .min_commission_floor_yuan
                .max(gross_equity * (spec.standard_equity_sell_fee_bps * 1e-4));
        let floor_binds = gross_equity * spec.standard_equity_sell_fee_bps
            <= spec.min_commission_floor_yuan * 10_000.;
        Ok(Batch {
            raw_shares,
            whole_shares,
            fractional_remainder,
            cash_in_lieu,
            forfeited_gain,
            gross_equity,
            drag,
            lots,
            floor_binds,
        })
    };
    // Per-lot conversion loss has a common 1000 * (S-K)⁺ / K term.
    // Compare the remaining whole-share and fee legs by cross multiplication.
    let gap = |a: &Batch, b: &Batch| {
        let count = |q: fn(&Batch) -> usize| {
            Wide::from_f64((q(a) * b.lots) as f64 - (q(b) * a.lots) as f64)
        };
        let spot = spec.stock_spot_price_yuan;
        f64::sum_products(&[
            (
                count(|v| v.whole_shares % 100),
                [spot, spec.odd_lot_liquidation_slippage_bps],
            ),
            (
                count(|v| if v.floor_binds { 0 } else { v.whole_shares }),
                [spot, spec.standard_equity_sell_fee_bps],
            ),
            (
                count(|v| usize::from(v.floor_binds)),
                [spec.min_commission_floor_yuan, 10000.],
            ),
            (
                -count(|v| v.whole_shares),
                [
                    (spot - spec.effective_conversion_price_yuan).max(0.),
                    10000.,
                ],
            ),
        ])
    };
    let current = batch(spec.cb_lots_to_convert)?;
    let mut best = batch(1)?;
    for lots in 2..=spec.max_batch_search_lots {
        let trial = batch(lots)?;
        if gap(&trial, &best) < 0. {
            best = trial;
        }
    }
    Ok(
        CbFractionalShareCashInLieuAndOddLotConversionOptimizationReport {
            exact_unrounded_converted_shares: current.raw_shares,
            whole_converted_shares: current.whole_shares,
            fractional_share_remainder: current.fractional_remainder,
            csdc_cash_in_lieu_refund_yuan: current.cash_in_lieu,
            fractional_share_forfeited_gain_yuan: current.forfeited_gain,
            board_lot_100_share_count: current.whole_shares / 100,
            odd_lot_remainder_shares: current.whole_shares % 100,
            odd_lot_execution_slippage_and_fee_drag_yuan: current.drag,
            net_realized_conversion_proceeds_per_100: (current.gross_equity + current.cash_in_lieu
                - current.drag)
                / (10.0 * spec.cb_lots_to_convert as f64),
            optimal_batch_conversion_lots: best.lots,
            friction_saved_by_optimal_batch_bps: gap(&current, &best).max(0.)
                / (10. * current.lots as f64 * best.lots as f64 * spec.cb_dirty_price_per_100),
        },
    )
}

/// Additive dirty-price attribution using supplied bond, option and clause inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHybridCampisiOptionGreeksAndClauseAttributionSpec {
    pub start_cb_dirty_price_per_100: f64,
    pub end_cb_dirty_price_per_100: f64,
    pub period_coupon_cash_received_per_100: f64,
    pub start_bond_floor_per_100: f64,
    pub bond_floor_pull_to_par_yield_annual: f64,
    pub bond_floor_modified_duration_years: f64,
    pub holding_period_years: f64,
    pub benchmark_treasury_yield_change_bps: f64,
    pub credit_spread_change_bps: f64,
    pub start_conversion_parity_per_100: f64,
    pub underlying_stock_period_return: f64,
    pub option_parity_delta: f64,
    pub option_parity_gamma_per_100: f64,
    pub option_vega_per_vol_point_100: f64,
    pub implied_volatility_change_vol_points: f64,
    pub option_theta_annual_per_100: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHybridCampisiOptionGreeksAndClauseAttributionReport {
    pub realized_total_dirty_return_per_100: f64,
    pub campisi_income_and_pull_to_par_per_100: f64,
    pub campisi_treasury_curve_shift_per_100: f64,
    pub campisi_credit_spread_shift_per_100: f64,
    pub total_pure_bond_campisi_contribution_per_100: f64,
    pub equity_delta_linear_contribution_per_100: f64,
    pub equity_gamma_convexity_contribution_per_100: f64,
    pub vega_and_theta_valuation_contribution_per_100: f64,
    pub unexplained_clause_event_alpha_per_100: f64,
    pub realized_total_return_pct: f64,
}

pub fn evaluate_cb_hybrid_campisi_option_greeks_and_clause_attribution(
    spec: &CbHybridCampisiOptionGreeksAndClauseAttributionSpec,
) -> Result<CbHybridCampisiOptionGreeksAndClauseAttributionReport, crate::errors::CcbError> {
    if !all_finite(&[
        spec.start_cb_dirty_price_per_100,
        spec.end_cb_dirty_price_per_100,
        spec.period_coupon_cash_received_per_100,
        spec.start_bond_floor_per_100,
        spec.bond_floor_pull_to_par_yield_annual,
        spec.bond_floor_modified_duration_years,
        spec.holding_period_years,
        spec.benchmark_treasury_yield_change_bps,
        spec.credit_spread_change_bps,
        spec.start_conversion_parity_per_100,
        spec.underlying_stock_period_return,
        spec.option_parity_delta,
        spec.option_parity_gamma_per_100,
        spec.option_vega_per_vol_point_100,
        spec.implied_volatility_change_vol_points,
        spec.option_theta_annual_per_100,
    ]) || !(60.0..=400.0).contains(&spec.start_cb_dirty_price_per_100)
        || !(60.0..=400.0).contains(&spec.end_cb_dirty_price_per_100)
        || !(0.0..=10.0).contains(&spec.period_coupon_cash_received_per_100)
        || !(50.0..=140.0).contains(&spec.start_bond_floor_per_100)
        || !(0.0..=0.15).contains(&spec.bond_floor_pull_to_par_yield_annual)
        || !(0.25..=6.0).contains(&spec.bond_floor_modified_duration_years)
        || !(0.002..=2.0).contains(&spec.holding_period_years)
        || !(-300.0..=300.0).contains(&spec.benchmark_treasury_yield_change_bps)
        || !(-500.0..=500.0).contains(&spec.credit_spread_change_bps)
        || !(30.0..=400.0).contains(&spec.start_conversion_parity_per_100)
        || !(-0.60..=1.50).contains(&spec.underlying_stock_period_return)
        || !(0.0..=1.0).contains(&spec.option_parity_delta)
        || !(0.0..=0.10).contains(&spec.option_parity_gamma_per_100)
        || !(0.0..=5.0).contains(&spec.option_vega_per_vol_point_100)
        || !(-50.0..=50.0).contains(&spec.implied_volatility_change_vol_points)
        || !(-30.0..=0.0).contains(&spec.option_theta_annual_per_100)
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid hybrid Campisi, option-Greeks and clause-attribution inputs".into(),
        ));
    }
    let realized_total_dirty_return_per_100 = (spec.end_cb_dirty_price_per_100
        - spec.start_cb_dirty_price_per_100)
        + spec.period_coupon_cash_received_per_100;
    let campisi_income_and_pull_to_par_per_100 = spec.period_coupon_cash_received_per_100
        + spec.start_bond_floor_per_100
            * spec.bond_floor_pull_to_par_yield_annual
            * spec.holding_period_years;
    let campisi_treasury_curve_shift_per_100 = -spec.start_bond_floor_per_100
        * spec.bond_floor_modified_duration_years
        * (spec.benchmark_treasury_yield_change_bps * 1e-4);
    let campisi_credit_spread_shift_per_100 = -spec.start_bond_floor_per_100
        * spec.bond_floor_modified_duration_years
        * (spec.credit_spread_change_bps * 1e-4);
    let total_pure_bond_campisi_contribution_per_100 = campisi_income_and_pull_to_par_per_100
        + campisi_treasury_curve_shift_per_100
        + campisi_credit_spread_shift_per_100;
    let delta_parity_100 =
        spec.start_conversion_parity_per_100 * spec.underlying_stock_period_return;
    let equity_delta_linear_contribution_per_100 = spec.option_parity_delta * delta_parity_100;
    let equity_gamma_convexity_contribution_per_100 =
        0.5 * spec.option_parity_gamma_per_100 * delta_parity_100 * delta_parity_100;
    let vega_and_theta_valuation_contribution_per_100 = spec.option_vega_per_vol_point_100
        * spec.implied_volatility_change_vol_points
        + spec.option_theta_annual_per_100 * spec.holding_period_years;
    let unexplained_clause_event_alpha_per_100 = realized_total_dirty_return_per_100
        - (total_pure_bond_campisi_contribution_per_100
            + equity_delta_linear_contribution_per_100
            + equity_gamma_convexity_contribution_per_100
            + vega_and_theta_valuation_contribution_per_100);
    let realized_total_return_pct =
        realized_total_dirty_return_per_100 / spec.start_cb_dirty_price_per_100;
    Ok(CbHybridCampisiOptionGreeksAndClauseAttributionReport {
        realized_total_dirty_return_per_100,
        campisi_income_and_pull_to_par_per_100,
        campisi_treasury_curve_shift_per_100,
        campisi_credit_spread_shift_per_100,
        total_pure_bond_campisi_contribution_per_100,
        equity_delta_linear_contribution_per_100,
        equity_gamma_convexity_contribution_per_100,
        vega_and_theta_valuation_contribution_per_100,
        unexplained_clause_event_alpha_per_100,
        realized_total_return_pct,
    })
}

/// Suspension-window risk charges for a supplied apparent conversion discount.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMandatoryConversionSuspensionWindowAndArbitrageLockSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_parity_per_100: f64,
    pub suspension_remaining_trading_days: usize,
    pub underlying_stock_annual_volatility: f64,
    pub daily_stock_borrow_and_funding_rate: f64,
    pub short_hedge_coverage_ratio: f64,
    pub expected_resumption_day_conversion_rush_pct: f64,
    pub resumption_day_stock_impact_coeff: f64,
    pub round_trip_execution_cost_bps: f64,
}

impl CbMandatoryConversionSuspensionWindowAndArbitrageLockSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        suspension_remaining_trading_days: usize,
        daily_stock_borrow_and_funding_rate: f64,
        short_hedge_coverage_ratio: f64,
        expected_resumption_day_conversion_rush_pct: f64,
        resumption_day_stock_impact_coeff: f64,
        round_trip_execution_cost_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let underlying_stock_annual_volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.35, |s| s.flat_volatility)
            .clamp(0.05, 1.50);
        let spec = Self {
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100.clamp(80.0, 400.0),
            current_conversion_parity_per_100: bridge.parity_per_100.clamp(80.0, 450.0),
            suspension_remaining_trading_days,
            underlying_stock_annual_volatility,
            daily_stock_borrow_and_funding_rate,
            short_hedge_coverage_ratio,
            expected_resumption_day_conversion_rush_pct,
            resumption_day_stock_impact_coeff,
            round_trip_execution_cost_bps,
        };
        let _ = evaluate_cb_mandatory_conversion_suspension_window_and_arbitrage_lock(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMandatoryConversionSuspensionWindowAndArbitrageLockReport {
    pub apparent_negative_premium_spread_per_100: f64,
    pub apparent_negative_premium_rate_bps: f64,
    pub total_locked_trading_days_including_t1: usize,
    pub unhedged_suspension_volatility_risk_charge_per_100: f64,
    pub suspension_window_borrow_and_funding_cost_per_100: f64,
    pub resumption_day_supply_impact_parity_loss_per_100: f64,
    pub round_trip_execution_cost_per_100: f64,
    pub risk_adjusted_net_suspension_arbitrage_edge_per_100: f64,
    pub is_apparent_negative_premium_a_value_trap: bool,
}

pub fn evaluate_cb_mandatory_conversion_suspension_window_and_arbitrage_lock(
    spec: &CbMandatoryConversionSuspensionWindowAndArbitrageLockSpec,
) -> Result<CbMandatoryConversionSuspensionWindowAndArbitrageLockReport, crate::errors::CcbError> {
    if !all_finite(&[
        spec.current_cb_dirty_price_per_100,
        spec.current_conversion_parity_per_100,
        spec.underlying_stock_annual_volatility,
        spec.daily_stock_borrow_and_funding_rate,
        spec.short_hedge_coverage_ratio,
        spec.expected_resumption_day_conversion_rush_pct,
        spec.resumption_day_stock_impact_coeff,
        spec.round_trip_execution_cost_bps,
    ]) || !(80.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        || !(80.0..=450.0).contains(&spec.current_conversion_parity_per_100)
        || !(1..=15).contains(&spec.suspension_remaining_trading_days)
        || !(0.05..=1.50).contains(&spec.underlying_stock_annual_volatility)
        || !(0.0..=0.002).contains(&spec.daily_stock_borrow_and_funding_rate)
        || !(0.0..=1.0).contains(&spec.short_hedge_coverage_ratio)
        || !(0.0..=0.30).contains(&spec.expected_resumption_day_conversion_rush_pct)
        || !(0.0..=1.50).contains(&spec.resumption_day_stock_impact_coeff)
        || !(0.0..=150.0).contains(&spec.round_trip_execution_cost_bps)
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid mandatory conversion suspension and arbitrage lock inputs".into(),
        ));
    }
    let apparent_negative_premium_spread_per_100 =
        spec.current_conversion_parity_per_100 - spec.current_cb_dirty_price_per_100;
    let apparent_negative_premium_rate_bps =
        (apparent_negative_premium_spread_per_100 / spec.current_cb_dirty_price_per_100) * 10_000.0;
    let total_locked_trading_days_including_t1 = spec.suspension_remaining_trading_days + 1;
    let unhedged_suspension_volatility_risk_charge_per_100 = (1.0
        - spec.short_hedge_coverage_ratio)
        * spec.current_conversion_parity_per_100
        * spec.underlying_stock_annual_volatility
        * ((total_locked_trading_days_including_t1 as f64) / 252.0).sqrt();
    let suspension_window_borrow_and_funding_cost_per_100 = spec.current_cb_dirty_price_per_100
        * spec.daily_stock_borrow_and_funding_rate
        * (total_locked_trading_days_including_t1 as f64);
    let resumption_day_supply_impact_parity_loss_per_100 = (1.0 - spec.short_hedge_coverage_ratio)
        * spec.current_conversion_parity_per_100
        * spec.resumption_day_stock_impact_coeff
        * spec.expected_resumption_day_conversion_rush_pct;
    let round_trip_execution_cost_per_100 =
        spec.current_cb_dirty_price_per_100 * (spec.round_trip_execution_cost_bps * 1e-4);
    let risk_adjusted_net_suspension_arbitrage_edge_per_100 =
        apparent_negative_premium_spread_per_100
            - unhedged_suspension_volatility_risk_charge_per_100
            - suspension_window_borrow_and_funding_cost_per_100
            - resumption_day_supply_impact_parity_loss_per_100
            - round_trip_execution_cost_per_100;
    let is_apparent_negative_premium_a_value_trap = apparent_negative_premium_spread_per_100 > 0.0
        && risk_adjusted_net_suspension_arbitrage_edge_per_100 <= 0.0;
    Ok(
        CbMandatoryConversionSuspensionWindowAndArbitrageLockReport {
            apparent_negative_premium_spread_per_100,
            apparent_negative_premium_rate_bps,
            total_locked_trading_days_including_t1,
            unhedged_suspension_volatility_risk_charge_per_100,
            suspension_window_borrow_and_funding_cost_per_100,
            resumption_day_supply_impact_parity_loss_per_100,
            round_trip_execution_cost_per_100,
            risk_adjusted_net_suspension_arbitrage_edge_per_100,
            is_apparent_negative_premium_a_value_trap,
        },
    )
}
