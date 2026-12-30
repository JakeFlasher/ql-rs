use crate::analytics::CbAnalyticsContext;
use crate::analytics::common::{all_finite, cash_products, validated_bridge};
use ql_ad::ScaledJetCoeff as Wide;
use serde::{Deserialize, Serialize};

/// Inputs for comparing direct stock borrowing, an OTC total-return swap, and
/// an index-futures beta proxy as delta-neutral hedges for a convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHedgingChannelComparisonSpec {
    pub cb_notional_million_yuan: f64,
    pub cb_delta_hedge_ratio: f64,
    pub expected_gross_gamma_scalping_and_coupon_alpha_rate: f64,
    pub direct_stock_borrow_annual_fee_rate: f64,
    pub annual_expected_recall_events: f64,
    pub per_recall_execution_slippage_ratio: f64,
    pub trs_total_return_swap_annual_spread_rate: f64,
    pub trs_margin_deposit_ratio: f64,
    pub funding_opportunity_cost_rate: f64,
    pub index_futures_annualized_backwardation_drag_rate: f64,
    pub idiosyncratic_basis_tracking_error_annual_vol: f64,
    pub risk_aversion_penalty_lambda: f64,
}

/// Net carry and selected-channel output for the delta-neutral hedge
/// comparison.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHedgingChannelComparisonReport {
    pub direct_borrow_all_in_annual_cost_rate: f64,
    pub direct_borrow_net_annual_alpha_rate: f64,
    pub trs_all_in_annual_cost_rate: f64,
    pub trs_net_annual_alpha_rate: f64,
    pub index_futures_basis_and_risk_penalty_rate: f64,
    pub index_futures_risk_adjusted_net_alpha_rate: f64,
    pub optimal_channel_code: u8,
    pub optimal_channel_net_alpha_rate: f64,
    pub optimal_expected_annual_net_profit_million_yuan: f64,
    pub is_convertible_arbitrage_viable: bool,
}

// Each route costs exposure × (base + quantity × rate). Compare before
// rounding the three costs or net returns. Equal costs keep caller order.
fn hedge_channels(gross: f64, exposure: f64, routes: [[f64; 3]; 3]) -> ([f64; 3], [f64; 3], usize) {
    let costs = routes
        .map(|[base, qty, rate]| cash_products([[exposure, base, 1.], [exposure, qty, rate]]));
    let net = routes.map(|[base, qty, rate]| {
        cash_products([
            [gross, 1., 1.],
            [-exposure, base, 1.],
            [-exposure, qty, rate],
        ])
    });
    let mut best = 0;
    for (i, &[base, qty, rate]) in routes.iter().enumerate().skip(1) {
        let [b, q, r] = routes[best];
        if cash_products([[base, 1.], [qty, rate], [-b, 1.], [-q, r]]) < 0. {
            best = i;
        }
    }
    (costs, net, best)
}

/// Compare deterministic net alpha across three practical delta-neutral
/// hedging channels for a Chinese convertible-bond arbitrage trade.
pub fn evaluate_cb_delta_hedge_channel_selection_and_net_arb_carry(
    spec: &CbHedgingChannelComparisonSpec,
) -> Result<CbHedgingChannelComparisonReport, crate::errors::CcbError> {
    let valid = spec.cb_notional_million_yuan > 1.0
        && spec.cb_notional_million_yuan <= 5_000.0
        && spec.cb_delta_hedge_ratio > 0.10
        && spec.cb_delta_hedge_ratio <= 1.0
        && spec.expected_gross_gamma_scalping_and_coupon_alpha_rate > 0.0
        && spec.expected_gross_gamma_scalping_and_coupon_alpha_rate <= 0.50
        && (0.01..=0.30).contains(&spec.direct_stock_borrow_annual_fee_rate)
        && (0.0..=20.0).contains(&spec.annual_expected_recall_events)
        && (0.0..=0.05).contains(&spec.per_recall_execution_slippage_ratio)
        && (0.01..=0.30).contains(&spec.trs_total_return_swap_annual_spread_rate)
        && (0.10..=1.0).contains(&spec.trs_margin_deposit_ratio)
        && (0.0..=0.15).contains(&spec.funding_opportunity_cost_rate)
        && (-0.10..=0.30).contains(&spec.index_futures_annualized_backwardation_drag_rate)
        && spec.idiosyncratic_basis_tracking_error_annual_vol > 0.0
        && spec.idiosyncratic_basis_tracking_error_annual_vol <= 0.60
        && (0.0..=10.0).contains(&spec.risk_aversion_penalty_lambda);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond hedging channel fields are outside their finite domains".into(),
        ));
    }

    let h = spec.cb_delta_hedge_ratio;
    let sigma = spec.idiosyncratic_basis_tracking_error_annual_vol;
    // The common outer hedge ratio supplies the second power of h.
    let risk_per_hedge = cash_products([[0.5, spec.risk_aversion_penalty_lambda, h, sigma, sigma]]);
    let (costs, net, best) = hedge_channels(
        spec.expected_gross_gamma_scalping_and_coupon_alpha_rate,
        h,
        [
            [
                spec.direct_stock_borrow_annual_fee_rate,
                spec.annual_expected_recall_events,
                spec.per_recall_execution_slippage_ratio,
            ],
            [
                spec.trs_total_return_swap_annual_spread_rate,
                spec.trs_margin_deposit_ratio,
                spec.funding_opportunity_cost_rate,
            ],
            [
                spec.index_futures_annualized_backwardation_drag_rate
                    .max(0.),
                1.,
                risk_per_hedge,
            ],
        ],
    );
    let [
        direct_borrow_all_in_annual_cost_rate,
        trs_all_in_annual_cost_rate,
        index_futures_basis_and_risk_penalty_rate,
    ] = costs;
    let [
        direct_borrow_net_annual_alpha_rate,
        trs_net_annual_alpha_rate,
        index_futures_risk_adjusted_net_alpha_rate,
    ] = net;
    let optimal_channel_code = best as u8 + 1;
    let optimal_channel_net_alpha_rate = net[best];
    let report = CbHedgingChannelComparisonReport {
        direct_borrow_all_in_annual_cost_rate,
        direct_borrow_net_annual_alpha_rate,
        trs_all_in_annual_cost_rate,
        trs_net_annual_alpha_rate,
        index_futures_basis_and_risk_penalty_rate,
        index_futures_risk_adjusted_net_alpha_rate,
        optimal_channel_code,
        optimal_channel_net_alpha_rate,
        optimal_expected_annual_net_profit_million_yuan: spec.cb_notional_million_yuan
            * optimal_channel_net_alpha_rate,
        is_convertible_arbitrage_viable: optimal_channel_net_alpha_rate > 0.0,
    };
    if !all_finite(&[
        report.direct_borrow_all_in_annual_cost_rate,
        report.direct_borrow_net_annual_alpha_rate,
        report.trs_all_in_annual_cost_rate,
        report.trs_net_annual_alpha_rate,
        report.index_futures_basis_and_risk_penalty_rate,
        report.index_futures_risk_adjusted_net_alpha_rate,
        report.optimal_channel_net_alpha_rate,
        report.optimal_expected_annual_net_profit_million_yuan,
    ]) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond hedging channel result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarginShortMaintenanceStressSpec {
    pub cash_collateral_million_yuan: f64,
    pub long_cb_market_value_million_yuan: f64,
    pub short_stock_proceeds_locked_million_yuan: f64,
    pub short_stock_market_liability_million_yuan: f64,
    pub margin_loan_debt_million_yuan: f64,
    pub cb_effective_delta: f64,
    pub stress_stock_squeeze_rally_return: f64,
    pub stress_cb_valuation_compression_drag_ratio: f64,
    pub maintenance_margin_call_line_ratio: f64,
    pub target_restoration_maintenance_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarginShortMaintenanceStressReport {
    pub initial_total_collateral_assets_million_yuan: f64,
    pub initial_total_margin_liabilities_million_yuan: f64,
    pub initial_maintenance_collateral_ratio: f64,
    pub post_stress_cb_market_value_million_yuan: f64,
    pub post_stress_short_stock_liability_million_yuan: f64,
    pub post_stress_maintenance_collateral_ratio: f64,
    pub is_margin_call_triggered: bool,
    pub required_cash_margin_top_up_million_yuan: f64,
    /// Largest stock rally up to the 100% scenario ceiling the initial
    /// book can absorb, excluding the separate CB compression shock.
    /// Zero if the initial book already breaches the line.
    pub max_tolerable_stock_squeeze_return_before_margin_call: f64,
}

pub fn evaluate_cb_margin_short_collateral_maintenance_and_squeeze_stress(
    spec: &CbMarginShortMaintenanceStressSpec,
) -> Result<CbMarginShortMaintenanceStressReport, crate::errors::CcbError> {
    let finite_domain = (0.0..=10_000.0).contains(&spec.cash_collateral_million_yuan)
        && spec.long_cb_market_value_million_yuan > 0.0
        && spec.long_cb_market_value_million_yuan <= 10_000.0
        && spec.short_stock_proceeds_locked_million_yuan > 0.0
        && spec.short_stock_proceeds_locked_million_yuan <= 10_000.0
        && spec.short_stock_market_liability_million_yuan > 0.0
        && spec.short_stock_market_liability_million_yuan <= 10_000.0
        && (0.0..=10_000.0).contains(&spec.margin_loan_debt_million_yuan)
        && (0.0..=1.0).contains(&spec.cb_effective_delta)
        && (0.01..=1.0).contains(&spec.stress_stock_squeeze_rally_return)
        && (0.0..=0.30).contains(&spec.stress_cb_valuation_compression_drag_ratio)
        && (1.10..=1.60).contains(&spec.maintenance_margin_call_line_ratio)
        && (1.20..=2.00).contains(&spec.target_restoration_maintenance_ratio)
        && spec.target_restoration_maintenance_ratio >= spec.maintenance_margin_call_line_ratio;
    if !finite_domain {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB margin-short maintenance stress input is invalid".into(),
        ));
    }

    let cash = spec.cash_collateral_million_yuan;
    let proceeds = spec.short_stock_proceeds_locked_million_yuan;
    let debt = spec.margin_loan_debt_million_yuan;
    let long = spec.long_cb_market_value_million_yuan;
    let short = spec.short_stock_market_liability_million_yuan;
    let delta = spec.cb_effective_delta;
    let rally = spec.stress_stock_squeeze_rally_return;
    let drag = spec.stress_cb_valuation_compression_drag_ratio;
    let line = spec.maintenance_margin_call_line_ratio;
    // Test signed collateral surplus before rounding the reported ratio.
    // Exactly meeting the line does not trigger a restoration payment.
    let surplus = |rate, squeeze, compression| {
        cash_products([
            [cash, 1., 1.],
            [proceeds, 1., 1.],
            [long, 1., 1.],
            [long, delta, squeeze],
            [-long, compression, 1.],
            [-short, rate, 1.],
            [-short, rate, squeeze],
            [-debt, rate, 1.],
        ])
    };
    let initial_total_collateral_assets_million_yuan = cash + long + proceeds;
    let initial_total_margin_liabilities_million_yuan = short + debt;
    let initial_maintenance_collateral_ratio = initial_total_collateral_assets_million_yuan
        / initial_total_margin_liabilities_million_yuan;
    let post_stress_cb_market_value_million_yuan = long * (1. + delta * rally - drag);
    let post_stress_short_stock_liability_million_yuan = short * (1. + rally);
    let post_stress_assets = cash + post_stress_cb_market_value_million_yuan + proceeds;
    let post_stress_liabilities = post_stress_short_stock_liability_million_yuan + debt;
    let stressed_surplus = surplus(line, rally, drag);
    let post_stress_maintenance_collateral_ratio = if stressed_surplus == 0. {
        line
    } else {
        post_stress_assets / post_stress_liabilities
    };
    let is_margin_call_triggered = stressed_surplus < 0.;
    let required_cash_margin_top_up_million_yuan = if is_margin_call_triggered {
        -surplus(spec.target_restoration_maintenance_ratio, rally, drag)
    } else {
        0.
    };
    let initial_excess = surplus(line, 0., 0.);
    let erosion = cash_products([[line, short], [-long, delta]]);
    let max_tolerable_stock_squeeze_return_before_margin_call = if initial_excess < 0. {
        0.
    } else if erosion <= initial_excess {
        1.
    } else {
        initial_excess / erosion
    };
    let report = CbMarginShortMaintenanceStressReport {
        initial_total_collateral_assets_million_yuan,
        initial_total_margin_liabilities_million_yuan,
        initial_maintenance_collateral_ratio,
        post_stress_cb_market_value_million_yuan,
        post_stress_short_stock_liability_million_yuan,
        post_stress_maintenance_collateral_ratio,
        is_margin_call_triggered,
        required_cash_margin_top_up_million_yuan,
        max_tolerable_stock_squeeze_return_before_margin_call,
    };
    let numeric_fields = [
        report.initial_total_collateral_assets_million_yuan,
        report.initial_total_margin_liabilities_million_yuan,
        report.initial_maintenance_collateral_ratio,
        report.post_stress_cb_market_value_million_yuan,
        report.post_stress_short_stock_liability_million_yuan,
        report.post_stress_maintenance_collateral_ratio,
        report.required_cash_margin_top_up_million_yuan,
        report.max_tolerable_stock_squeeze_return_before_margin_call,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB margin-short maintenance stress result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShortSaleLendingRegimeSwitchSpec {
    pub gross_cb_delta_arb_expected_return_bps: f64,
    pub broker_securities_lending_fee_bps: f64,
    pub short_margin_requirement_ratio: f64,
    pub funding_opportunity_cost_bps: f64,
    pub synthetic_option_put_call_parity_implied_borrow_bps: f64,
    pub option_bid_ask_roll_cost_bps: f64,
    pub index_futures_backwardation_drag_bps: f64,
    pub idiosyncratic_basis_risk_penalty_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShortSaleLendingRegimeSwitchReport {
    pub margin_capital_lockup_drag_bps: f64,
    pub all_in_direct_broker_short_cost_bps: f64,
    pub all_in_synthetic_option_short_cost_bps: f64,
    pub all_in_index_futures_beta_hedge_cost_bps: f64,
    pub minimum_all_in_hedge_cost_bps: f64,
    pub post_reform_net_cb_arb_spread_bps: f64,
    pub optimal_hedge_channel_code: u8,
}

pub fn evaluate_cb_short_sale_lending_regime_switch_and_synthetic_short_cost(
    spec: &CbShortSaleLendingRegimeSwitchSpec,
) -> Result<CbShortSaleLendingRegimeSwitchReport, crate::errors::CcbError> {
    let valid = (0.0..=5_000.0).contains(&spec.gross_cb_delta_arb_expected_return_bps)
        && (50.0..=3_000.0).contains(&spec.broker_securities_lending_fee_bps)
        && (0.50..=1.50).contains(&spec.short_margin_requirement_ratio)
        && (50.0..=1_000.0).contains(&spec.funding_opportunity_cost_bps)
        && (0.0..=3_000.0).contains(&spec.synthetic_option_put_call_parity_implied_borrow_bps)
        && (5.0..=1_000.0).contains(&spec.option_bid_ask_roll_cost_bps)
        && (-500.0..=3_000.0).contains(&spec.index_futures_backwardation_drag_bps)
        && (10.0..=2_000.0).contains(&spec.idiosyncratic_basis_risk_penalty_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB short-sale lending regime switch input is invalid".into(),
        ));
    }

    let margin_capital_lockup_drag_bps =
        spec.short_margin_requirement_ratio * spec.funding_opportunity_cost_bps;
    let (costs, net, best) = hedge_channels(
        spec.gross_cb_delta_arb_expected_return_bps,
        1.,
        [
            [
                spec.broker_securities_lending_fee_bps,
                spec.short_margin_requirement_ratio,
                spec.funding_opportunity_cost_bps,
            ],
            [
                spec.synthetic_option_put_call_parity_implied_borrow_bps,
                1.,
                spec.option_bid_ask_roll_cost_bps,
            ],
            [
                spec.index_futures_backwardation_drag_bps.max(0.),
                1.,
                spec.idiosyncratic_basis_risk_penalty_bps,
            ],
        ],
    );
    let [
        all_in_direct_broker_short_cost_bps,
        all_in_synthetic_option_short_cost_bps,
        all_in_index_futures_beta_hedge_cost_bps,
    ] = costs;
    let minimum_all_in_hedge_cost_bps = costs[best];
    let post_reform_net_cb_arb_spread_bps = net[best];
    let optimal_hedge_channel_code = best as u8 + 1;
    let report = CbShortSaleLendingRegimeSwitchReport {
        margin_capital_lockup_drag_bps,
        all_in_direct_broker_short_cost_bps,
        all_in_synthetic_option_short_cost_bps,
        all_in_index_futures_beta_hedge_cost_bps,
        minimum_all_in_hedge_cost_bps,
        post_reform_net_cb_arb_spread_bps,
        optimal_hedge_channel_code,
    };
    let numeric_fields = [
        report.margin_capital_lockup_drag_bps,
        report.all_in_direct_broker_short_cost_bps,
        report.all_in_synthetic_option_short_cost_bps,
        report.all_in_index_futures_beta_hedge_cost_bps,
        report.minimum_all_in_hedge_cost_bps,
        report.post_reform_net_cb_arb_spread_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB short-sale lending regime switch result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Credit-account collateral and short-stock recall scenario, in million yuan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarginFinancingAndSecLendingRecallSpec {
    pub held_cb_par_million_yuan: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub broker_cb_collateral_discount_factor: f64,
    pub cash_margin_posted_million_yuan: f64,
    pub margin_loan_balance_million_yuan: f64,
    pub shorted_stock_shares_million: f64,
    pub initial_short_sale_stock_price_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub recall_buy_in_slippage_bps: f64,
}

impl CbMarginFinancingAndSecLendingRecallSpec {
    /// Use the effective dirty quote and market spot without scenario clamping.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        held_cb_par_million_yuan: f64,
        broker_cb_collateral_discount_factor: f64,
        cash_margin_posted_million_yuan: f64,
        margin_loan_balance_million_yuan: f64,
        shorted_stock_shares_million: f64,
        initial_short_sale_stock_price_yuan: f64,
        recall_buy_in_slippage_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            held_cb_par_million_yuan,
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            broker_cb_collateral_discount_factor,
            cash_margin_posted_million_yuan,
            margin_loan_balance_million_yuan,
            shorted_stock_shares_million,
            initial_short_sale_stock_price_yuan,
            current_stock_price_yuan: ctx.market.spot,
            recall_buy_in_slippage_bps,
        };
        let _ = evaluate_cb_margin_financing_collateral_and_sec_lending_recall(&spec)?;
        Ok(spec)
    }
}

/// Collateral, maintenance-line, cash-restoration, and recall-cost diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarginFinancingAndSecLendingRecallReport {
    pub effective_cb_margin_collateral_million_yuan: f64,
    pub total_credit_account_assets_million_yuan: f64,
    pub total_credit_account_liabilities_million_yuan: f64,
    pub current_maintenance_guarantee_ratio: f64,
    pub breaches_130pct_liquidation_line: bool,
    pub required_top_up_cash_to_140pct_million_yuan: f64,
    pub forced_recall_buy_in_friction_cost_million_yuan: f64,
    pub short_squeeze_mark_to_market_loss_million_yuan: f64,
}

/// Apply the specified 130%/140% maintenance scenario. Account assets include
/// undiscounted CB market value; discounted collateral is reported separately.
/// Recall friction is a buy-in scenario cost, not conditional on a line breach.
pub fn evaluate_cb_margin_financing_collateral_and_sec_lending_recall(
    spec: &CbMarginFinancingAndSecLendingRecallSpec,
) -> Result<CbMarginFinancingAndSecLendingRecallReport, crate::errors::CcbError> {
    let valid = (1.0..=10_000.0).contains(&spec.held_cb_par_million_yuan)
        && (50.0..=300.0).contains(&spec.current_cb_dirty_price_per_100)
        && (0.10..=0.80).contains(&spec.broker_cb_collateral_discount_factor)
        && (0.0..=10_000.0).contains(&spec.cash_margin_posted_million_yuan)
        && (0.0..=10_000.0).contains(&spec.margin_loan_balance_million_yuan)
        && (0.01..=10_000.0).contains(&spec.shorted_stock_shares_million)
        && (0.5..=500.0).contains(&spec.initial_short_sale_stock_price_yuan)
        && (0.5..=500.0).contains(&spec.current_stock_price_yuan)
        && (0.0..=500.0).contains(&spec.recall_buy_in_slippage_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb margin financing and sec lending recall spec".to_string(),
        ));
    }

    let par = spec.held_cb_par_million_yuan;
    let price = spec.current_cb_dirty_price_per_100;
    let shares = spec.shorted_stock_shares_million;
    let opening = spec.initial_short_sale_stock_price_yuan;
    let spot = spec.current_stock_price_yuan;
    let loan = spec.margin_loan_balance_million_yuan;
    let cash = spec.cash_margin_posted_million_yuan;
    let cb_market_value = cash_products([[par, price, 0.01]]);
    let effective_cb_margin_collateral_million_yuan =
        cb_market_value * spec.broker_cb_collateral_discount_factor;
    let total_credit_account_assets_million_yuan = cash + cb_market_value + shares * opening;
    let current_short_liability = shares * spot;
    let total_credit_account_liabilities_million_yuan = loan + current_short_liability;
    let current_maintenance_guarantee_ratio =
        total_credit_account_assets_million_yuan / total_credit_account_liabilities_million_yuan;
    let deficit = |line| {
        cash_products([
            [line, loan, 1.],
            [line, shares, spot],
            [-cash, 1., 1.],
            [-par, price, 0.01],
            [-shares, opening, 1.],
        ])
    };
    let breaches_130pct_liquidation_line = deficit(1.30) > 0.;
    let required_top_up_cash_to_140pct_million_yuan = deficit(1.40).max(0.);
    let forced_recall_buy_in_friction_cost_million_yuan =
        current_short_liability * (spec.recall_buy_in_slippage_bps * 1e-4);
    let short_squeeze_mark_to_market_loss_million_yuan =
        cash_products([[shares, spot], [-shares, opening]]).max(0.);
    if !all_finite(&[
        effective_cb_margin_collateral_million_yuan,
        total_credit_account_assets_million_yuan,
        total_credit_account_liabilities_million_yuan,
        current_maintenance_guarantee_ratio,
        required_top_up_cash_to_140pct_million_yuan,
        forced_recall_buy_in_friction_cost_million_yuan,
        short_squeeze_mark_to_market_loss_million_yuan,
    ]) {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb margin financing and sec lending recall spec".to_string(),
        ));
    }
    Ok(CbMarginFinancingAndSecLendingRecallReport {
        effective_cb_margin_collateral_million_yuan,
        total_credit_account_assets_million_yuan,
        total_credit_account_liabilities_million_yuan,
        current_maintenance_guarantee_ratio,
        breaches_130pct_liquidation_line,
        required_top_up_cash_to_140pct_million_yuan,
        forced_recall_buy_in_friction_cost_million_yuan,
        short_squeeze_mark_to_market_loss_million_yuan,
    })
}

/// Conditional physical-borrow versus synthetic-option-short cost assumptions.
/// No borrow availability, option eligibility, or legal exemption is inferred.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRefinancingSecLendingAndSyntheticShortSpec {
    pub hedge_notional_million_yuan: f64,
    pub holding_horizon_trading_days: usize,
    pub csf_wholesale_lending_rate_annual: f64,
    pub broker_retail_lending_spread_annual: f64,
    pub uptick_short_execution_drag_bps: f64,
    pub expected_gross_gamma_scalping_yield_annual: f64,
    pub t_plus_one_hedge_efficiency_haircut_ratio: f64,
    pub synthetic_option_combo_implied_borrow_rate_annual: f64,
    pub option_combo_roll_and_bid_ask_cost_annual: f64,
}

impl CbRefinancingSecLendingAndSyntheticShortSpec {
    /// Bridge the existing principal/dirty-price notional proxy and validate the
    /// supplied borrow scenario. This does not establish borrow availability.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        holding_horizon_trading_days: usize,
        csf_wholesale_lending_rate_annual: f64,
        broker_retail_lending_spread_annual: f64,
        uptick_short_execution_drag_bps: f64,
        expected_gross_gamma_scalping_yield_annual: f64,
        t_plus_one_hedge_efficiency_haircut_ratio: f64,
        synthetic_option_combo_implied_borrow_rate_annual: f64,
        option_combo_roll_and_bid_ask_cost_annual: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            hedge_notional_million_yuan: (ctx.contract.state.outstanding_principal
                * (bridge.effective_dirty_price_per_100 / 100.0))
                .clamp(1.0, 10_000.0),
            holding_horizon_trading_days,
            csf_wholesale_lending_rate_annual,
            broker_retail_lending_spread_annual,
            uptick_short_execution_drag_bps,
            expected_gross_gamma_scalping_yield_annual,
            t_plus_one_hedge_efficiency_haircut_ratio,
            synthetic_option_combo_implied_borrow_rate_annual,
            option_combo_roll_and_bid_ask_cost_annual,
        };
        let _ = evaluate_cb_refinancing_sec_lending_and_synthetic_short(&spec)?;
        Ok(spec)
    }
}

/// Annualized costs and horizon PnL under the supplied gamma-efficiency assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRefinancingSecLendingAndSyntheticShortReport {
    pub holding_horizon_years: f64,
    pub all_in_physical_sec_lending_rate_annual: f64,
    pub physical_sec_lending_total_cost_million_yuan: f64,
    pub all_in_synthetic_option_short_rate_annual: f64,
    pub synthetic_option_short_total_cost_million_yuan: f64,
    pub effective_post_t1_gamma_yield_annual: f64,
    pub net_arbitrage_pnl_with_physical_short_million_yuan: f64,
    pub net_arbitrage_pnl_with_synthetic_short_million_yuan: f64,
    pub recommends_synthetic_option_short_substitution: bool,
}

/// Compare a one-off uptick drag plus physical carry with an unhaircut synthetic
/// gamma leg on a 242-trading-day year. The recommendation is strictly relative PnL.
pub fn evaluate_cb_refinancing_sec_lending_and_synthetic_short(
    spec: &CbRefinancingSecLendingAndSyntheticShortSpec,
) -> Result<CbRefinancingSecLendingAndSyntheticShortReport, crate::errors::CcbError> {
    let valid = (1.0..=10_000.0).contains(&spec.hedge_notional_million_yuan)
        && (1..=242).contains(&spec.holding_horizon_trading_days)
        && (0.005..=0.25).contains(&spec.csf_wholesale_lending_rate_annual)
        && (0.0..=0.15).contains(&spec.broker_retail_lending_spread_annual)
        && (0.0..=200.0).contains(&spec.uptick_short_execution_drag_bps)
        && (0.0..=0.60).contains(&spec.expected_gross_gamma_scalping_yield_annual)
        && (0.0..=0.80).contains(&spec.t_plus_one_hedge_efficiency_haircut_ratio)
        && (0.0..=0.35).contains(&spec.synthetic_option_combo_implied_borrow_rate_annual)
        && (0.0..=0.15).contains(&spec.option_combo_roll_and_bid_ask_cost_annual);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb refinancing sec lending and synthetic short spec".to_string(),
        ));
    }

    let holding_horizon_years = spec.holding_horizon_trading_days as f64 / 242.0;
    let annualized_uptick_drag =
        (spec.uptick_short_execution_drag_bps / 10_000.0) / holding_horizon_years;
    let all_in_physical_sec_lending_rate_annual = cash_products([
        [spec.csf_wholesale_lending_rate_annual],
        [spec.broker_retail_lending_spread_annual],
        [annualized_uptick_drag],
    ]);
    let physical_sec_lending_total_cost_million_yuan = spec.hedge_notional_million_yuan
        * all_in_physical_sec_lending_rate_annual
        * holding_horizon_years;
    let all_in_synthetic_option_short_rate_annual = cash_products([
        [spec.synthetic_option_combo_implied_borrow_rate_annual],
        [spec.option_combo_roll_and_bid_ask_cost_annual],
    ]);
    let synthetic_option_short_total_cost_million_yuan = spec.hedge_notional_million_yuan
        * all_in_synthetic_option_short_rate_annual
        * holding_horizon_years;
    let effective_post_t1_gamma_yield_annual = spec.expected_gross_gamma_scalping_yield_annual
        * (1.0 - spec.t_plus_one_hedge_efficiency_haircut_ratio);
    let gross_gamma_pnl_physical = spec.hedge_notional_million_yuan
        * effective_post_t1_gamma_yield_annual
        * holding_horizon_years;
    let gross_gamma_pnl_synthetic = spec.hedge_notional_million_yuan
        * spec.expected_gross_gamma_scalping_yield_annual
        * holding_horizon_years;
    let net_arbitrage_pnl_with_physical_short_million_yuan =
        gross_gamma_pnl_physical - physical_sec_lending_total_cost_million_yuan;
    let net_arbitrage_pnl_with_synthetic_short_million_yuan =
        gross_gamma_pnl_synthetic - synthetic_option_short_total_cost_million_yuan;
    // Cancel common notional and multiply the relative PnL by 242.
    // The one-off uptick charge is independent of the holding horizon.
    let days = spec.holding_horizon_trading_days as f64;
    let recommends_synthetic_option_short_substitution = cash_products([
        [
            days,
            spec.expected_gross_gamma_scalping_yield_annual,
            spec.t_plus_one_hedge_efficiency_haircut_ratio,
        ],
        [days, spec.csf_wholesale_lending_rate_annual, 1.],
        [days, spec.broker_retail_lending_spread_annual, 1.],
        [
            -days,
            spec.synthetic_option_combo_implied_borrow_rate_annual,
            1.,
        ],
        [-days, spec.option_combo_roll_and_bid_ask_cost_annual, 1.],
        [242., spec.uptick_short_execution_drag_bps, 1e-4],
    ]) > 0.;
    if !all_finite(&[
        holding_horizon_years,
        all_in_physical_sec_lending_rate_annual,
        physical_sec_lending_total_cost_million_yuan,
        all_in_synthetic_option_short_rate_annual,
        synthetic_option_short_total_cost_million_yuan,
        effective_post_t1_gamma_yield_annual,
        net_arbitrage_pnl_with_physical_short_million_yuan,
        net_arbitrage_pnl_with_synthetic_short_million_yuan,
    ]) {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb refinancing sec lending and synthetic short spec".to_string(),
        ));
    }
    Ok(CbRefinancingSecLendingAndSyntheticShortReport {
        holding_horizon_years,
        all_in_physical_sec_lending_rate_annual,
        physical_sec_lending_total_cost_million_yuan,
        all_in_synthetic_option_short_rate_annual,
        synthetic_option_short_total_cost_million_yuan,
        effective_post_t1_gamma_yield_annual,
        net_arbitrage_pnl_with_physical_short_million_yuan,
        net_arbitrage_pnl_with_synthetic_short_million_yuan,
        recommends_synthetic_option_short_substitution,
    })
}

/// Broker OTC income-swap margin and same-day hedge-unwind scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallSpec {
    pub entry_cb_dirty_price: f64,
    pub current_cb_dirty_price: f64,
    pub swap_notional_cny: f64,
    pub initial_margin_ratio: f64,
    pub warning_margin_ratio: f64,
    pub liquidation_margin_ratio: f64,
    pub broker_funding_rate_annual: f64,
    pub holding_days_elapsed: usize,
    pub available_cash_buffer_cny: f64,
    pub cb_daily_order_book_depth_cny: f64,
}

impl CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallSpec {
    /// Mark the swap at the bridge's effective dirty quote per 100 face.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        entry_cb_dirty_price: f64,
        swap_notional_cny: f64,
        initial_margin_ratio: f64,
        warning_margin_ratio: f64,
        liquidation_margin_ratio: f64,
        broker_funding_rate_annual: f64,
        holding_days_elapsed: usize,
        available_cash_buffer_cny: f64,
        cb_daily_order_book_depth_cny: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let candidate = Self {
            entry_cb_dirty_price,
            current_cb_dirty_price: bridge.effective_dirty_price_per_100,
            swap_notional_cny,
            initial_margin_ratio,
            warning_margin_ratio,
            liquidation_margin_ratio,
            broker_funding_rate_annual,
            holding_days_elapsed,
            available_cash_buffer_cny,
            cb_daily_order_book_depth_cny,
        };
        let _ = evaluate_cb_broker_otc_income_swap_and_trs_leverage_margin_call(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallReport {
    pub effective_gross_leverage_multiple: f64,
    pub accrued_broker_financing_cost_cny: f64,
    pub mark_to_market_pnl_cny: f64,
    pub current_margin_equity_cny: f64,
    pub current_maintenance_margin_ratio: f64,
    pub cb_price_at_liquidation_line: f64,
    pub variation_margin_call_required_cny: f64,
    pub unfunded_margin_shortfall_cny: f64,
    pub forced_t0_hedge_book_unwind_cny: f64,
    pub liquidation_slippage_bps: f64,
    pub trs_forced_liquidation_triggered: bool,
}

/// Financing uses simple ACT/365 on the initially financed principal.
/// Falling strictly below the warning line calls for restoration to initial
/// margin. At or below the liquidation line an unfunded call forces unwind.
/// The thresholds and execution impact are supplied scenario assumptions.
pub fn evaluate_cb_broker_otc_income_swap_and_trs_leverage_margin_call(
    spec: &CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallSpec,
) -> Result<CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB broker OTC income swap and TRS leverage margin call input is invalid".into(),
        )
    };
    let valid = all_finite(&[
        spec.entry_cb_dirty_price,
        spec.current_cb_dirty_price,
        spec.swap_notional_cny,
        spec.initial_margin_ratio,
        spec.warning_margin_ratio,
        spec.liquidation_margin_ratio,
        spec.broker_funding_rate_annual,
        spec.available_cash_buffer_cny,
        spec.cb_daily_order_book_depth_cny,
    ]) && spec.entry_cb_dirty_price > 0.0
        && spec.current_cb_dirty_price > 0.0
        && spec.swap_notional_cny > 0.0
        && (0.15..=1.0).contains(&spec.initial_margin_ratio)
        && spec.warning_margin_ratio > 0.05
        && spec.warning_margin_ratio < spec.initial_margin_ratio
        && spec.liquidation_margin_ratio > 0.01
        && spec.liquidation_margin_ratio < spec.warning_margin_ratio
        && (0.0..=0.20).contains(&spec.broker_funding_rate_annual)
        && spec.holding_days_elapsed <= 1825
        && spec.available_cash_buffer_cny >= 0.0
        && spec.cb_daily_order_book_depth_cny > 0.0;
    if !valid {
        return Err(invalid());
    }
    let initial = spec.initial_margin_ratio;
    let rate = spec.broker_funding_rate_annual;
    let days = spec.holding_days_elapsed as f64;
    let notional = spec.swap_notional_cny;
    let entry = spec.entry_cb_dirty_price;
    let current = spec.current_cb_dirty_price;
    let effective_gross_leverage_multiple = 1. / initial;
    let financing_drag = cash_products([[rate, days, 1.], [-rate, days, initial]]) / 365.;
    let accrued_broker_financing_cost_cny = cash_products([
        [notional, rate, days / 365., 1.],
        [-notional, rate, days / 365., initial],
    ]);
    let move_size = Wide::from_f64(cash_products([[current], [-entry]])) / entry;
    let mark_to_market_pnl_cny = (move_size * notional).to_f64();
    let current_maintenance_margin_ratio =
        (Wide::from_f64(initial) + move_size - Wide::from_f64(financing_drag)).to_f64();
    let current_margin_equity_cny = cash_products([
        [notional, initial],
        [mark_to_market_pnl_cny, 1.],
        [-accrued_broker_financing_cost_cny, 1.],
    ]);
    let cb_price_at_liquidation_line = cash_products([
        [entry, 1.],
        [-entry, initial],
        [entry, spec.liquidation_margin_ratio],
        [entry, financing_drag],
    ]);
    // Scale by entry × 365 so neither ACT/365 nor the reported margin
    // ratio is rounded before a comparison with an exact decimal line.
    let margin_gap = |line| {
        cash_products([
            [current, 365., 1., 1.],
            [-entry, 365., 1., 1.],
            [entry, 365., initial, 1.],
            [-entry, 365., line, 1.],
            [-entry, rate, days, 1.],
            [entry, rate, days, initial],
        ])
    };
    let variation_margin_call_required_cny = if margin_gap(spec.warning_margin_ratio) < 0. {
        cash_products([
            [accrued_broker_financing_cost_cny],
            [-mark_to_market_pnl_cny],
        ])
        .max(0.)
    } else {
        0.
    };
    let unfunded_margin_shortfall_cny =
        (variation_margin_call_required_cny - spec.available_cash_buffer_cny).max(0.);
    let trs_forced_liquidation_triggered =
        margin_gap(spec.liquidation_margin_ratio) <= 0. && unfunded_margin_shortfall_cny > 0.;
    let forced_t0_hedge_book_unwind_cny = if trs_forced_liquidation_triggered {
        (unfunded_margin_shortfall_cny / spec.initial_margin_ratio).min(spec.swap_notional_cny)
    } else {
        0.0
    };
    let liquidation_slippage_bps =
        (forced_t0_hedge_book_unwind_cny / spec.cb_daily_order_book_depth_cny) * 65.0;
    let report = CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallReport {
        effective_gross_leverage_multiple,
        accrued_broker_financing_cost_cny,
        mark_to_market_pnl_cny,
        current_margin_equity_cny,
        current_maintenance_margin_ratio,
        cb_price_at_liquidation_line,
        variation_margin_call_required_cny,
        unfunded_margin_shortfall_cny,
        forced_t0_hedge_book_unwind_cny,
        liquidation_slippage_bps,
        trs_forced_liquidation_triggered,
    };
    if !all_finite(&[
        report.effective_gross_leverage_multiple,
        report.accrued_broker_financing_cost_cny,
        report.mark_to_market_pnl_cny,
        report.current_margin_equity_cny,
        report.current_maintenance_margin_ratio,
        report.cb_price_at_liquidation_line,
        report.variation_margin_call_required_cny,
        report.unfunded_margin_shortfall_cny,
        report.forced_t0_hedge_book_unwind_cny,
        report.liquidation_slippage_bps,
    ]) {
        return Err(invalid());
    }
    Ok(report)
}

/// Pre-record-date lending recall and forced convertible-arbitrage unwind scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_parity_per_100: f64,
    pub cb_hedge_delta: f64,
    pub total_arb_hedged_cb_par_million_yuan: f64,
    pub pre_agm_lender_recall_fraction: f64,
    pub recall_notice_buy_in_window_days: usize,
    pub stock_average_daily_turnover_million_yuan: f64,
    pub cb_average_daily_turnover_million_yuan: f64,
    pub stock_buy_in_impact_coeff_bps: f64,
    pub cb_unwind_sell_impact_coeff_bps: f64,
    pub replacement_borrow_unavailable_fraction: f64,
}

impl CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_hedge_delta: f64,
        total_arb_hedged_cb_par_million_yuan: f64,
        pre_agm_lender_recall_fraction: f64,
        recall_notice_buy_in_window_days: usize,
        stock_average_daily_turnover_million_yuan: f64,
        cb_average_daily_turnover_million_yuan: f64,
        stock_buy_in_impact_coeff_bps: f64,
        cb_unwind_sell_impact_coeff_bps: f64,
        replacement_borrow_unavailable_fraction: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let candidate = Self {
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            current_conversion_parity_per_100: bridge.parity_per_100,
            cb_hedge_delta,
            total_arb_hedged_cb_par_million_yuan,
            pre_agm_lender_recall_fraction,
            recall_notice_buy_in_window_days,
            stock_average_daily_turnover_million_yuan,
            cb_average_daily_turnover_million_yuan,
            stock_buy_in_impact_coeff_bps,
            cb_unwind_sell_impact_coeff_bps,
            replacement_borrow_unavailable_fraction,
        };
        let _ =
            evaluate_cb_pre_agm_record_date_sec_lending_recall_and_arb_unwind_squeeze(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeReport {
    pub forced_stock_buy_in_notional_million_yuan: f64,
    pub forced_cb_unwind_notional_million_yuan: f64,
    pub daily_stock_buy_in_adv_participation: f64,
    pub daily_cb_unwind_adv_participation: f64,
    pub stock_short_squeeze_upward_impact_bps: f64,
    pub cb_forced_selling_downward_impact_bps: f64,
    pub pre_squeeze_conversion_premium_rate: f64,
    pub post_squeeze_conversion_premium_rate: f64,
    pub arb_book_double_squeeze_loss_per_100_yuan: f64,
    pub triggers_severe_pre_agm_basis_inversion: bool,
}

/// Apply square-root execution impacts to the two legs of the recalled book.
pub fn evaluate_cb_pre_agm_record_date_sec_lending_recall_and_arb_unwind_squeeze(
    spec: &CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeSpec,
) -> Result<CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB pre-AGM record-date securities lending recall and arb unwind squeeze input is invalid".into(),
        )
    };
    let valid = (60.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        && (30.0..=400.0).contains(&spec.current_conversion_parity_per_100)
        && (0.10..=1.00).contains(&spec.cb_hedge_delta)
        && (5.0..=10_000.0).contains(&spec.total_arb_hedged_cb_par_million_yuan)
        && (0.0..=1.0).contains(&spec.pre_agm_lender_recall_fraction)
        && (1..=10).contains(&spec.recall_notice_buy_in_window_days)
        && (5.0..=50_000.0).contains(&spec.stock_average_daily_turnover_million_yuan)
        && (2.0..=50_000.0).contains(&spec.cb_average_daily_turnover_million_yuan)
        && (5.0..=500.0).contains(&spec.stock_buy_in_impact_coeff_bps)
        && (5.0..=500.0).contains(&spec.cb_unwind_sell_impact_coeff_bps)
        && (0.0..=1.0).contains(&spec.replacement_borrow_unavailable_fraction);
    if !valid {
        return Err(invalid());
    }
    let effective_unwind_fraction =
        spec.pre_agm_lender_recall_fraction * spec.replacement_borrow_unavailable_fraction;
    let forced_cb_unwind_notional_million_yuan = spec.total_arb_hedged_cb_par_million_yuan
        * (spec.current_cb_dirty_price_per_100 / 100.0)
        * effective_unwind_fraction;
    let forced_stock_buy_in_notional_million_yuan = spec.total_arb_hedged_cb_par_million_yuan
        * (spec.current_conversion_parity_per_100 / 100.0)
        * spec.cb_hedge_delta
        * effective_unwind_fraction;
    let window = spec.recall_notice_buy_in_window_days as f64;
    let daily_stock_buy_in_adv_participation = (forced_stock_buy_in_notional_million_yuan / window)
        / spec.stock_average_daily_turnover_million_yuan;
    let daily_cb_unwind_adv_participation = (forced_cb_unwind_notional_million_yuan / window)
        / spec.cb_average_daily_turnover_million_yuan;
    let stock_short_squeeze_upward_impact_bps =
        spec.stock_buy_in_impact_coeff_bps * daily_stock_buy_in_adv_participation.sqrt();
    let cb_forced_selling_downward_impact_bps =
        spec.cb_unwind_sell_impact_coeff_bps * daily_cb_unwind_adv_participation.sqrt();
    let pre_squeeze_conversion_premium_rate = (spec.current_cb_dirty_price_per_100
        - spec.current_conversion_parity_per_100)
        / spec.current_conversion_parity_per_100;
    let post_squeeze_cb_price = (spec.current_cb_dirty_price_per_100
        * (1.0 - cb_forced_selling_downward_impact_bps * 1e-4))
        .max(1.0);
    let post_squeeze_parity = spec.current_conversion_parity_per_100
        * (1.0 + stock_short_squeeze_upward_impact_bps * 1e-4);
    let post_squeeze_conversion_premium_rate =
        (post_squeeze_cb_price - post_squeeze_parity) / post_squeeze_parity;
    let cb_leg_slippage_loss_per_100 = spec.current_cb_dirty_price_per_100 - post_squeeze_cb_price;
    let short_stock_leg_squeeze_loss_per_100 =
        spec.cb_hedge_delta * (post_squeeze_parity - spec.current_conversion_parity_per_100);
    let arb_book_double_squeeze_loss_per_100_yuan = (cb_leg_slippage_loss_per_100
        + short_stock_leg_squeeze_loss_per_100)
        * effective_unwind_fraction;
    let triggers_severe_pre_agm_basis_inversion =
        (pre_squeeze_conversion_premium_rate - post_squeeze_conversion_premium_rate) >= 0.015
            || post_squeeze_conversion_premium_rate < 0.0;
    let report = CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeReport {
        forced_stock_buy_in_notional_million_yuan,
        forced_cb_unwind_notional_million_yuan,
        daily_stock_buy_in_adv_participation,
        daily_cb_unwind_adv_participation,
        stock_short_squeeze_upward_impact_bps,
        cb_forced_selling_downward_impact_bps,
        pre_squeeze_conversion_premium_rate,
        post_squeeze_conversion_premium_rate,
        arb_book_double_squeeze_loss_per_100_yuan,
        triggers_severe_pre_agm_basis_inversion,
    };
    if !all_finite(&[
        report.forced_stock_buy_in_notional_million_yuan,
        report.forced_cb_unwind_notional_million_yuan,
        report.daily_stock_buy_in_adv_participation,
        report.daily_cb_unwind_adv_participation,
        report.stock_short_squeeze_upward_impact_bps,
        report.cb_forced_selling_downward_impact_bps,
        report.pre_squeeze_conversion_premium_rate,
        report.post_squeeze_conversion_premium_rate,
        report.arb_book_double_squeeze_loss_per_100_yuan,
    ]) {
        return Err(invalid());
    }
    Ok(report)
}

/// Margin-account stress scenario for a collateral-rate cut or directory exit.
/// The supplied maintenance threshold and effective collateral adjustment are
/// modeling assumptions, not a determination of current exchange/broker rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarginTradingCollateralDirectoryExclusionAndLeveragedUnwindSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub margin_accounts_cb_holding_mv_million_yuan: f64,
    pub margin_accounts_other_collateral_mv_million_yuan: f64,
    pub margin_accounts_total_debit_liability_million_yuan: f64,
    pub pre_cut_cb_collateral_conversion_rate: f64,
    pub post_cut_cb_collateral_conversion_rate: f64,
    pub statutory_maintenance_guarantee_ratio: f64,
    pub shortfall_forced_cb_liquidation_fraction: f64,
    pub cb_average_daily_turnover_million_yuan: f64,
    pub deleveraging_price_impact_coeff_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarginTradingCollateralDirectoryExclusionAndLeveragedUnwindReport {
    pub lost_margin_collateral_capacity_million_yuan: f64,
    pub gross_maintenance_guarantee_ratio: f64,
    pub post_cut_effective_maintenance_ratio: f64,
    pub triggers_margin_call_cure_requirement: bool,
    pub required_margin_cure_notional_million_yuan: f64,
    pub forced_cb_deleveraging_sell_flow_million_yuan: f64,
    pub forced_sell_flow_to_adv_ratio: f64,
    pub expected_deleveraging_price_drop_bps: f64,
    pub post_deleveraging_cb_dirty_price_per_100: f64,
}

/// Evaluate lost capacity and a capped square-root-impact unwind. Capacity loss
/// can drive sales even without a margin call; the post-sale mark is floored at
/// 50 per 100 par and is not a recursive account liquidation simulation.
pub fn evaluate_cb_margin_trading_collateral_directory_exclusion_and_leveraged_unwind(
    spec: &CbMarginTradingCollateralDirectoryExclusionAndLeveragedUnwindSpec,
) -> Result<
    CbMarginTradingCollateralDirectoryExclusionAndLeveragedUnwindReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB margin trading collateral directory exclusion and leveraged unwind input is invalid"
                .into(),
        )
    };
    if !all_finite(&[
        spec.current_cb_dirty_price_per_100,
        spec.margin_accounts_cb_holding_mv_million_yuan,
        spec.margin_accounts_other_collateral_mv_million_yuan,
        spec.margin_accounts_total_debit_liability_million_yuan,
        spec.pre_cut_cb_collateral_conversion_rate,
        spec.post_cut_cb_collateral_conversion_rate,
        spec.statutory_maintenance_guarantee_ratio,
        spec.shortfall_forced_cb_liquidation_fraction,
        spec.cb_average_daily_turnover_million_yuan,
        spec.deleveraging_price_impact_coeff_bps,
    ]) || !(80.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        || !(spec.margin_accounts_cb_holding_mv_million_yuan > 0.0
            && spec.margin_accounts_cb_holding_mv_million_yuan <= 20_000.0)
        || !(0.0..=100_000.0).contains(&spec.margin_accounts_other_collateral_mv_million_yuan)
        || !(spec.margin_accounts_total_debit_liability_million_yuan > 0.0
            && spec.margin_accounts_total_debit_liability_million_yuan <= 100_000.0)
        || !(spec.pre_cut_cb_collateral_conversion_rate > 0.0
            && spec.pre_cut_cb_collateral_conversion_rate <= 0.80)
        || !(0.0..=spec.pre_cut_cb_collateral_conversion_rate)
            .contains(&spec.post_cut_cb_collateral_conversion_rate)
        || !(1.10..=1.60).contains(&spec.statutory_maintenance_guarantee_ratio)
        || !(0.0..=1.0).contains(&spec.shortfall_forced_cb_liquidation_fraction)
        || !(spec.cb_average_daily_turnover_million_yuan > 0.0
            && spec.cb_average_daily_turnover_million_yuan <= 50_000.0)
        || !(5.0..=500.0).contains(&spec.deleveraging_price_impact_coeff_bps)
    {
        return Err(invalid());
    }

    let rate_cut =
        spec.pre_cut_cb_collateral_conversion_rate - spec.post_cut_cb_collateral_conversion_rate;
    let lost_margin_collateral_capacity_million_yuan =
        spec.margin_accounts_cb_holding_mv_million_yuan * rate_cut;
    let gross_maintenance_guarantee_ratio = (spec.margin_accounts_cb_holding_mv_million_yuan
        + spec.margin_accounts_other_collateral_mv_million_yuan)
        / spec.margin_accounts_total_debit_liability_million_yuan;
    let effective_collateral_after_cut = spec.margin_accounts_other_collateral_mv_million_yuan
        + spec.margin_accounts_cb_holding_mv_million_yuan * (1.0 - rate_cut);
    let post_cut_effective_maintenance_ratio =
        effective_collateral_after_cut / spec.margin_accounts_total_debit_liability_million_yuan;
    let triggers_margin_call_cure_requirement =
        post_cut_effective_maintenance_ratio < spec.statutory_maintenance_guarantee_ratio - 1e-12;
    let target_effective_collateral = spec.margin_accounts_total_debit_liability_million_yuan
        * spec.statutory_maintenance_guarantee_ratio;
    let required_margin_cure_notional_million_yuan =
        (target_effective_collateral - effective_collateral_after_cut).max(0.0);
    let forced_cb_deleveraging_sell_flow_million_yuan = (required_margin_cure_notional_million_yuan
        .max(lost_margin_collateral_capacity_million_yuan)
        * spec.shortfall_forced_cb_liquidation_fraction)
        .min(spec.margin_accounts_cb_holding_mv_million_yuan);
    let forced_sell_flow_to_adv_ratio =
        forced_cb_deleveraging_sell_flow_million_yuan / spec.cb_average_daily_turnover_million_yuan;
    let expected_deleveraging_price_drop_bps =
        spec.deleveraging_price_impact_coeff_bps * forced_sell_flow_to_adv_ratio.sqrt();
    let post_deleveraging_cb_dirty_price_per_100 = (spec.current_cb_dirty_price_per_100
        * (1.0 - expected_deleveraging_price_drop_bps * 1e-4))
        .max(50.0);
    let report = CbMarginTradingCollateralDirectoryExclusionAndLeveragedUnwindReport {
        lost_margin_collateral_capacity_million_yuan,
        gross_maintenance_guarantee_ratio,
        post_cut_effective_maintenance_ratio,
        triggers_margin_call_cure_requirement,
        required_margin_cure_notional_million_yuan,
        forced_cb_deleveraging_sell_flow_million_yuan,
        forced_sell_flow_to_adv_ratio,
        expected_deleveraging_price_drop_bps,
        post_deleveraging_cb_dirty_price_per_100,
    };
    if !all_finite(&[
        report.lost_margin_collateral_capacity_million_yuan,
        report.gross_maintenance_guarantee_ratio,
        report.post_cut_effective_maintenance_ratio,
        report.required_margin_cure_notional_million_yuan,
        report.forced_cb_deleveraging_sell_flow_million_yuan,
        report.forced_sell_flow_to_adv_ratio,
        report.expected_deleveraging_price_drop_bps,
        report.post_deleveraging_cb_dirty_price_per_100,
    ]) {
        return Err(invalid());
    }
    Ok(report)
}
