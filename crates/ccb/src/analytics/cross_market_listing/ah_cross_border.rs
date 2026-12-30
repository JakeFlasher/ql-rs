//! A-H dual-listed parity, HKEX Chapter 28, QFII/RQFII and Swap Connect TRS hedging, and offshore cross-currency SBLC analytics.

use super::super::CbAnalyticsContext;
use super::super::common::all_finite;
use super::listing_bridge;
use super::signed_sum;
use ql_math::scaled_math::mul_ratio;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAhCrossMarketRelativeValueSpec {
    pub a_share_spot_cny: f64,
    pub h_share_spot_hkd: f64,
    pub hkd_to_cny_spot_fx: f64,
    pub hkd_to_cny_annual_fx_hedging_cost_rate: f64,
    pub holding_horizon_years: f64,
    pub onshore_cb_clean_price_100_cny: f64,
    pub onshore_conversion_price_cny: f64,
    pub onshore_bond_floor_100_cny: f64,
    pub offshore_cb_clean_price_100_hkd: f64,
    pub offshore_conversion_price_hkd: f64,
    pub offshore_bond_floor_100_hkd: f64,
    pub cross_border_borrow_and_friction_cost_100: f64,
}

impl CbAhCrossMarketRelativeValueSpec {
    /// Combine resolved onshore terms with caller-supplied offshore assumptions.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        h_share_spot_hkd: f64,
        hkd_to_cny_spot_fx: f64,
        hkd_to_cny_annual_fx_hedging_cost_rate: f64,
        holding_horizon_years: f64,
        onshore_bond_floor_100_cny: f64,
        offshore_cb_clean_price_100_hkd: f64,
        offshore_conversion_price_hkd: f64,
        offshore_bond_floor_100_hkd: f64,
        cross_border_borrow_and_friction_cost_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = listing_bridge(ctx)?;
        let spec = Self {
            a_share_spot_cny: ctx.market.spot,
            h_share_spot_hkd,
            hkd_to_cny_spot_fx,
            hkd_to_cny_annual_fx_hedging_cost_rate,
            holding_horizon_years,
            onshore_cb_clean_price_100_cny: bridge.effective_clean_price_per_100,
            onshore_conversion_price_cny: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            onshore_bond_floor_100_cny,
            offshore_cb_clean_price_100_hkd,
            offshore_conversion_price_hkd,
            offshore_bond_floor_100_hkd,
            cross_border_borrow_and_friction_cost_100,
        };
        evaluate_cb_ah_cross_market_relative_value(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAhCrossMarketRelativeValueReport {
    pub h_share_spot_cny_equivalent: f64,
    pub ah_equity_premium_ratio: f64,
    pub onshore_conversion_parity_100: f64,
    pub offshore_conversion_parity_100: f64,
    pub onshore_conversion_premium_ratio: f64,
    pub offshore_conversion_premium_ratio: f64,
    pub onshore_embedded_option_value_100: f64,
    pub offshore_embedded_option_value_100: f64,
    pub fx_hedging_carry_cost_100: f64,
    pub cross_market_conversion_premium_spread: f64,
    pub fx_adjusted_net_arbitrage_edge_100: f64,
}

pub fn evaluate_cb_ah_cross_market_relative_value(
    spec: &CbAhCrossMarketRelativeValueSpec,
) -> Result<CbAhCrossMarketRelativeValueReport, crate::errors::CcbError> {
    if !spec.a_share_spot_cny.is_finite()
        || spec.a_share_spot_cny <= 0.0
        || !spec.h_share_spot_hkd.is_finite()
        || spec.h_share_spot_hkd <= 0.0
        || !spec.hkd_to_cny_spot_fx.is_finite()
        || !(spec.hkd_to_cny_spot_fx > 0.1 && spec.hkd_to_cny_spot_fx < 5.0)
        || !spec.hkd_to_cny_annual_fx_hedging_cost_rate.is_finite()
        || !(-0.20..=0.20).contains(&spec.hkd_to_cny_annual_fx_hedging_cost_rate)
        || !spec.holding_horizon_years.is_finite()
        || !(spec.holding_horizon_years > 0.0 && spec.holding_horizon_years <= 10.0)
        || !spec.onshore_cb_clean_price_100_cny.is_finite()
        || spec.onshore_cb_clean_price_100_cny <= 0.0
        || !spec.onshore_conversion_price_cny.is_finite()
        || spec.onshore_conversion_price_cny <= 0.0
        || !spec.onshore_bond_floor_100_cny.is_finite()
        || !(spec.onshore_bond_floor_100_cny > 0.0 && spec.onshore_bond_floor_100_cny <= 150.0)
        || !spec.offshore_cb_clean_price_100_hkd.is_finite()
        || spec.offshore_cb_clean_price_100_hkd <= 0.0
        || !spec.offshore_conversion_price_hkd.is_finite()
        || spec.offshore_conversion_price_hkd <= 0.0
        || !spec.offshore_bond_floor_100_hkd.is_finite()
        || !(spec.offshore_bond_floor_100_hkd > 0.0 && spec.offshore_bond_floor_100_hkd <= 150.0)
        || !spec.cross_border_borrow_and_friction_cost_100.is_finite()
        || !(0.0..=20.0).contains(&spec.cross_border_borrow_and_friction_cost_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-market convertible-bond inputs are outside their domains".into(),
        ));
    }

    let h_share_spot_cny_equivalent = spec.h_share_spot_hkd * spec.hkd_to_cny_spot_fx;
    let ah_equity_premium_ratio =
        (spec.a_share_spot_cny - h_share_spot_cny_equivalent) / h_share_spot_cny_equivalent;
    let onshore_conversion_parity_100 = mul_ratio(
        100.,
        spec.a_share_spot_cny,
        spec.onshore_conversion_price_cny,
    );
    let offshore_conversion_parity_100 = mul_ratio(
        100.,
        spec.h_share_spot_hkd,
        spec.offshore_conversion_price_hkd,
    );
    let onshore_conversion_premium_ratio = (spec.onshore_cb_clean_price_100_cny
        - onshore_conversion_parity_100)
        / onshore_conversion_parity_100;
    let offshore_conversion_premium_ratio = (spec.offshore_cb_clean_price_100_hkd
        - offshore_conversion_parity_100)
        / offshore_conversion_parity_100;
    let onshore_embedded_option_value_100 =
        (spec.onshore_cb_clean_price_100_cny - spec.onshore_bond_floor_100_cny).max(0.0);
    let offshore_embedded_option_value_100 =
        (spec.offshore_cb_clean_price_100_hkd - spec.offshore_bond_floor_100_hkd).max(0.0);
    let fx_hedging_carry_cost_100 =
        100.0 * spec.hkd_to_cny_annual_fx_hedging_cost_rate * spec.holding_horizon_years;
    let cross_market_conversion_premium_spread =
        onshore_conversion_premium_ratio - offshore_conversion_premium_ratio;
    let fx_adjusted_net_arbitrage_edge_100 = (onshore_embedded_option_value_100
        - offshore_embedded_option_value_100)
        - fx_hedging_carry_cost_100
        - spec.cross_border_borrow_and_friction_cost_100;
    let report = CbAhCrossMarketRelativeValueReport {
        h_share_spot_cny_equivalent,
        ah_equity_premium_ratio,
        onshore_conversion_parity_100,
        offshore_conversion_parity_100,
        onshore_conversion_premium_ratio,
        offshore_conversion_premium_ratio,
        onshore_embedded_option_value_100,
        offshore_embedded_option_value_100,
        fx_hedging_carry_cost_100,
        cross_market_conversion_premium_spread,
        fx_adjusted_net_arbitrage_edge_100,
    };
    if [
        report.h_share_spot_cny_equivalent,
        report.ah_equity_premium_ratio,
        report.onshore_conversion_parity_100,
        report.offshore_conversion_parity_100,
        report.onshore_conversion_premium_ratio,
        report.offshore_conversion_premium_ratio,
        report.onshore_embedded_option_value_100,
        report.offshore_embedded_option_value_100,
        report.fx_hedging_carry_cost_100,
        report.cross_market_conversion_premium_spread,
        report.fx_adjusted_net_arbitrage_edge_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-market convertible-bond result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossMarketAhRelativeValueSpec {
    pub a_share_price_rmb: f64,
    pub h_share_price_hkd: f64,
    pub hkd_to_rmb_spot_rate: f64,
    pub onshore_cb_price_per_100: f64,
    pub onshore_cb_conversion_price_rmb: f64,
    pub onshore_cb_ytm_rate: f64,
    pub offshore_cb_price_per_100: f64,
    pub offshore_cb_conversion_price_hkd: f64,
    pub offshore_cb_ytm_rate: f64,
    pub fx_hedging_annual_cost_rate: f64,
    pub offshore_short_stock_borrow_fee_rate: f64,
    pub onshore_short_stock_borrow_fee_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossMarketAhRelativeValueReport {
    pub h_share_price_in_rmb: f64,
    pub ah_premium_index_100: f64,
    pub onshore_cb_parity_100: f64,
    pub onshore_cb_conversion_premium_ratio: f64,
    pub offshore_cb_parity_100: f64,
    pub offshore_cb_conversion_premium_ratio: f64,
    pub offshore_vs_onshore_conversion_premium_discount: f64,
    pub fx_hedged_offshore_ytm_pickup_rate: f64,
    pub offshore_vs_onshore_short_borrow_cost_saving_rate: f64,
    pub composite_offshore_relative_value_edge_score: f64,
}

pub fn evaluate_cb_cross_market_ah_relative_value_and_carry_edge(
    spec: &CbCrossMarketAhRelativeValueSpec,
) -> Result<CbCrossMarketAhRelativeValueReport, crate::errors::CcbError> {
    let valid = spec.a_share_price_rmb.is_finite()
        && spec.a_share_price_rmb > 0.0
        && spec.h_share_price_hkd.is_finite()
        && spec.h_share_price_hkd > 0.0
        && spec.hkd_to_rmb_spot_rate.is_finite()
        && spec.hkd_to_rmb_spot_rate > 0.5
        && spec.hkd_to_rmb_spot_rate <= 1.5
        && spec.onshore_cb_price_per_100.is_finite()
        && spec.onshore_cb_price_per_100 > 70.0
        && spec.onshore_cb_price_per_100 <= 300.0
        && spec.onshore_cb_conversion_price_rmb.is_finite()
        && spec.onshore_cb_conversion_price_rmb > 0.0
        && spec.onshore_cb_ytm_rate.is_finite()
        && (-0.20..=0.20).contains(&spec.onshore_cb_ytm_rate)
        && spec.offshore_cb_price_per_100.is_finite()
        && spec.offshore_cb_price_per_100 > 50.0
        && spec.offshore_cb_price_per_100 <= 300.0
        && spec.offshore_cb_conversion_price_hkd.is_finite()
        && spec.offshore_cb_conversion_price_hkd > 0.0
        && spec.offshore_cb_ytm_rate.is_finite()
        && (-0.10..=0.35).contains(&spec.offshore_cb_ytm_rate)
        && spec.fx_hedging_annual_cost_rate.is_finite()
        && (-0.08..=0.08).contains(&spec.fx_hedging_annual_cost_rate)
        && spec.offshore_short_stock_borrow_fee_rate.is_finite()
        && (0.002..=0.20).contains(&spec.offshore_short_stock_borrow_fee_rate)
        && spec.onshore_short_stock_borrow_fee_rate.is_finite()
        && (0.005..=0.30).contains(&spec.onshore_short_stock_borrow_fee_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-market A+H relative-value fields are outside their finite domains".into(),
        ));
    }

    let h_share_price_in_rmb = spec.h_share_price_hkd * spec.hkd_to_rmb_spot_rate;
    let ah_premium_index_100 = mul_ratio(100., spec.a_share_price_rmb, h_share_price_in_rmb);
    let onshore_cb_parity_100 = mul_ratio(
        100.,
        spec.a_share_price_rmb,
        spec.onshore_cb_conversion_price_rmb,
    );
    let onshore_cb_conversion_premium_ratio =
        (spec.onshore_cb_price_per_100 - onshore_cb_parity_100) / onshore_cb_parity_100;
    let offshore_cb_parity_100 = mul_ratio(
        100.,
        spec.h_share_price_hkd,
        spec.offshore_cb_conversion_price_hkd,
    );
    let offshore_cb_conversion_premium_ratio =
        (spec.offshore_cb_price_per_100 - offshore_cb_parity_100) / offshore_cb_parity_100;
    let offshore_vs_onshore_conversion_premium_discount =
        onshore_cb_conversion_premium_ratio - offshore_cb_conversion_premium_ratio;
    let fx_hedged_offshore_ytm_pickup_rate =
        (spec.offshore_cb_ytm_rate - spec.fx_hedging_annual_cost_rate) - spec.onshore_cb_ytm_rate;
    let offshore_vs_onshore_short_borrow_cost_saving_rate =
        spec.onshore_short_stock_borrow_fee_rate - spec.offshore_short_stock_borrow_fee_rate;
    let composite_offshore_relative_value_edge_score =
        offshore_vs_onshore_conversion_premium_discount
            + fx_hedged_offshore_ytm_pickup_rate
            + offshore_vs_onshore_short_borrow_cost_saving_rate;
    let report = CbCrossMarketAhRelativeValueReport {
        h_share_price_in_rmb,
        ah_premium_index_100,
        onshore_cb_parity_100,
        onshore_cb_conversion_premium_ratio,
        offshore_cb_parity_100,
        offshore_cb_conversion_premium_ratio,
        offshore_vs_onshore_conversion_premium_discount,
        fx_hedged_offshore_ytm_pickup_rate,
        offshore_vs_onshore_short_borrow_cost_saving_rate,
        composite_offshore_relative_value_edge_score,
    };
    if [
        report.h_share_price_in_rmb,
        report.ah_premium_index_100,
        report.onshore_cb_parity_100,
        report.onshore_cb_conversion_premium_ratio,
        report.offshore_cb_parity_100,
        report.offshore_cb_conversion_premium_ratio,
        report.offshore_vs_onshore_conversion_premium_discount,
        report.fx_hedged_offshore_ytm_pickup_rate,
        report.offshore_vs_onshore_short_borrow_cost_saving_rate,
        report.composite_offshore_relative_value_edge_score,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-market A+H relative-value result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a fixed-FX offshore convertible bond issued by an HKEX-listed
/// H-share or red-chip issuer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHkexChapter28CrossBorderConvertibleSpec {
    pub note_par_usd: f64,
    pub contractual_fixed_fx_hkd_per_usd: f64,
    pub current_spot_fx_hkd_per_usd: f64,
    pub conversion_price_hkd: f64,
    pub h_share_spot_price_hkd: f64,
    pub existing_issued_shares_million: f64,
    pub general_mandate_available_ratio: f64,
    pub total_cb_issue_size_million_usd: f64,
}

impl CbHkexChapter28CrossBorderConvertibleSpec {
    /// Resolve note denomination, current conversion terms, and spot from the
    /// context, then validate the offshore FX and share-capacity inputs.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        contractual_fixed_fx_hkd_per_usd: f64,
        current_spot_fx_hkd_per_usd: f64,
        existing_issued_shares_million: f64,
        general_mandate_available_ratio: f64,
        total_cb_issue_size_million_usd: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let spec = Self {
            note_par_usd: ctx.contract.spec.spec.face_per_unit,
            contractual_fixed_fx_hkd_per_usd,
            current_spot_fx_hkd_per_usd,
            conversion_price_hkd: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            h_share_spot_price_hkd: ctx.market.spot,
            existing_issued_shares_million,
            general_mandate_available_ratio,
            total_cb_issue_size_million_usd,
        };
        validate_cb_hkex_chapter28_cross_border_convertible_spec(&spec)?;
        Ok(spec)
    }
}

/// Fixed-FX parity and share capacity under an assumed contractual cash
/// settlement of shares above the supplied mandate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHkexChapter28CrossBorderConvertibleReport {
    pub fixed_fx_conversion_ratio_shares_per_note: f64,
    pub spot_fx_translated_parity_per_100_usd: f64,
    pub unadjusted_fixed_fx_parity_per_100_usd: f64,
    pub fx_translation_basis_per_100_usd: f64,
    pub full_conversion_required_shares_million: f64,
    pub general_mandate_share_cap_million: f64,
    pub excess_shares_above_general_mandate_million: f64,
    pub mandatory_cash_settlement_share_fraction: f64,
    pub issuer_cash_settlement_liability_million_usd: f64,
    pub breaches_hkex_general_mandate_cap: bool,
}

fn validate_cb_hkex_chapter28_cross_border_convertible_spec(
    spec: &CbHkexChapter28CrossBorderConvertibleSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite = [
        spec.note_par_usd,
        spec.contractual_fixed_fx_hkd_per_usd,
        spec.current_spot_fx_hkd_per_usd,
        spec.conversion_price_hkd,
        spec.h_share_spot_price_hkd,
        spec.existing_issued_shares_million,
        spec.general_mandate_available_ratio,
        spec.total_cb_issue_size_million_usd,
    ];
    let valid = all_finite(&finite)
        && spec.note_par_usd > 0.0
        && spec.contractual_fixed_fx_hkd_per_usd > 0.0
        && spec.current_spot_fx_hkd_per_usd > 0.0
        && spec.conversion_price_hkd > 0.0
        && spec.h_share_spot_price_hkd > 0.0
        && spec.existing_issued_shares_million > 0.0
        && (0.0..=0.20).contains(&spec.general_mandate_available_ratio)
        && spec.total_cb_issue_size_million_usd > 0.0;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid HKEX cross-border convertible input".into(),
        ));
    }
    Ok(())
}

// Both rates are quoted in local currency per USD. Keep their difference
// before translating, even when both rounded parity levels are identical.
fn fixed_fx_parity(spot: f64, conversion: f64, fixed: f64, current: f64) -> (f64, f64, f64) {
    let base = ql_ad::ScaledJetCoeff::from_f64(100.) * spot / conversion;
    (
        base.to_f64(),
        (base * fixed / current).to_f64(),
        (base * (fixed - current) / current).to_f64(),
    )
}

/// Evaluate the fixed-FX cash settlement scenario. HKEX mandate approval
/// and any right to settle in cash must be established separately.
pub fn evaluate_cb_hkex_chapter28_cross_border_convertible(
    spec: &CbHkexChapter28CrossBorderConvertibleSpec,
) -> Result<CbHkexChapter28CrossBorderConvertibleReport, crate::errors::CcbError> {
    validate_cb_hkex_chapter28_cross_border_convertible_spec(spec)?;
    let shares = |par| {
        mul_ratio(
            par,
            spec.contractual_fixed_fx_hkd_per_usd,
            spec.conversion_price_hkd,
        )
    };
    let fixed_fx_conversion_ratio_shares_per_note = shares(spec.note_par_usd);
    let (
        unadjusted_fixed_fx_parity_per_100_usd,
        spot_fx_translated_parity_per_100_usd,
        fx_translation_basis_per_100_usd,
    ) = fixed_fx_parity(
        spec.h_share_spot_price_hkd,
        spec.conversion_price_hkd,
        spec.contractual_fixed_fx_hkd_per_usd,
        spec.current_spot_fx_hkd_per_usd,
    );
    let full_conversion_required_shares_million = shares(spec.total_cb_issue_size_million_usd);
    let general_mandate_share_cap_million =
        spec.general_mandate_available_ratio * spec.existing_issued_shares_million;
    let excess_shares_above_general_mandate_million =
        (full_conversion_required_shares_million - general_mandate_share_cap_million).max(0.0);
    let mandatory_cash_settlement_share_fraction =
        excess_shares_above_general_mandate_million / full_conversion_required_shares_million;
    let issuer_cash_settlement_liability_million_usd = mul_ratio(
        excess_shares_above_general_mandate_million,
        spec.h_share_spot_price_hkd,
        spec.current_spot_fx_hkd_per_usd,
    );
    let report = CbHkexChapter28CrossBorderConvertibleReport {
        fixed_fx_conversion_ratio_shares_per_note,
        spot_fx_translated_parity_per_100_usd,
        unadjusted_fixed_fx_parity_per_100_usd,
        fx_translation_basis_per_100_usd,
        full_conversion_required_shares_million,
        general_mandate_share_cap_million,
        excess_shares_above_general_mandate_million,
        mandatory_cash_settlement_share_fraction,
        issuer_cash_settlement_liability_million_usd,
        breaches_hkex_general_mandate_cap: excess_shares_above_general_mandate_million > 0.0,
    };
    let values = [
        report.fixed_fx_conversion_ratio_shares_per_note,
        report.spot_fx_translated_parity_per_100_usd,
        report.unadjusted_fixed_fx_parity_per_100_usd,
        report.fx_translation_basis_per_100_usd,
        report.full_conversion_required_shares_million,
        report.general_mandate_share_cap_million,
        report.excess_shares_above_general_mandate_million,
        report.mandatory_cash_settlement_share_fraction,
        report.issuer_cash_settlement_liability_million_usd,
    ];
    if !all_finite(&values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "HKEX cross-border convertible result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for an offshore QFII/RQFII cross-border convertible-bond carry
/// and TRS delta-hedge basis trade.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossBorderQfiiConnectArbitrageSpec {
    pub cb_dirty_price_per_100: f64,
    pub cb_coupon_rate_annual: f64,
    pub equity_delta_ratio: f64,
    pub underlying_stock_dividend_yield: f64,
    pub offshore_usd_funding_rate: f64,
    pub usd_cnh_fx_swap_points_annual_rate: f64,
    pub offshore_trs_short_borrow_spread_rate: f64,
    pub is_qfii_bond_tax_exempt_window_active: bool,
    pub expected_annual_gamma_scalping_yield: f64,
}

impl CbCrossBorderQfiiConnectArbitrageSpec {
    /// Resolve the per-100 dirty price and validate all offshore carry inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_coupon_rate_annual: f64,
        equity_delta_ratio: f64,
        underlying_stock_dividend_yield: f64,
        offshore_usd_funding_rate: f64,
        usd_cnh_fx_swap_points_annual_rate: f64,
        offshore_trs_short_borrow_spread_rate: f64,
        is_qfii_bond_tax_exempt_window_active: bool,
        expected_annual_gamma_scalping_yield: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = listing_bridge(ctx)?;
        let spec = Self {
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            cb_coupon_rate_annual,
            equity_delta_ratio,
            underlying_stock_dividend_yield,
            offshore_usd_funding_rate,
            usd_cnh_fx_swap_points_annual_rate,
            offshore_trs_short_borrow_spread_rate,
            is_qfii_bond_tax_exempt_window_active,
            expected_annual_gamma_scalping_yield,
        };
        if !cb_cross_border_qfii_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "cross-border QFII/RQFII arbitrage input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Results for an offshore QFII/RQFII carry and FX-swapped TRS hedge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossBorderQfiiConnectArbitrageReport {
    pub implied_cny_swapped_funding_rate: f64,
    pub fx_swap_funding_advantage_bps: f64,
    pub effective_coupon_tax_rate: f64,
    pub after_tax_cb_coupon_carry_rate: f64,
    pub short_trs_dividend_and_borrow_drag_rate: f64,
    pub net_hedged_carry_before_gamma_rate: f64,
    pub total_expected_arbitrage_return_rate: f64,
    pub is_cross_border_arb_positive_carry: bool,
}

fn cb_cross_border_qfii_inputs_valid(spec: &CbCrossBorderQfiiConnectArbitrageSpec) -> bool {
    let finite_fields = [
        spec.cb_dirty_price_per_100,
        spec.cb_coupon_rate_annual,
        spec.equity_delta_ratio,
        spec.underlying_stock_dividend_yield,
        spec.offshore_usd_funding_rate,
        spec.usd_cnh_fx_swap_points_annual_rate,
        spec.offshore_trs_short_borrow_spread_rate,
        spec.expected_annual_gamma_scalping_yield,
    ];
    all_finite(&finite_fields)
        && spec.cb_dirty_price_per_100 > 0.0
        && spec.cb_dirty_price_per_100 <= 500.0
        && (0.0..=0.20).contains(&spec.cb_coupon_rate_annual)
        && (0.0..=1.0).contains(&spec.equity_delta_ratio)
        && (0.0..=0.25).contains(&spec.underlying_stock_dividend_yield)
        && (0.0..=0.25).contains(&spec.offshore_usd_funding_rate)
        && (-0.15..=0.15).contains(&spec.usd_cnh_fx_swap_points_annual_rate)
        && (0.0..=0.30).contains(&spec.offshore_trs_short_borrow_spread_rate)
        && (0.0..=1.0).contains(&spec.expected_annual_gamma_scalping_yield)
}

/// Evaluate FX-swapped CNY funding, coupon tax asymmetry, and offshore TRS
/// delta-hedge carry for a cross-border CB arbitrage.
pub fn evaluate_cb_cross_border_qfii_connect_arbitrage(
    spec: &CbCrossBorderQfiiConnectArbitrageSpec,
) -> Result<CbCrossBorderQfiiConnectArbitrageReport, crate::errors::CcbError> {
    if !cb_cross_border_qfii_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-border QFII/RQFII arbitrage input is invalid".into(),
        ));
    }
    let implied_cny_swapped_funding_rate =
        spec.offshore_usd_funding_rate + spec.usd_cnh_fx_swap_points_annual_rate;
    let fx_swap_funding_advantage_bps = -spec.usd_cnh_fx_swap_points_annual_rate * 10_000.0;
    let effective_coupon_tax_rate = if spec.is_qfii_bond_tax_exempt_window_active {
        0.0
    } else {
        0.10 + 0.06 / 1.06
    };
    let after_tax_cb_coupon_carry_rate =
        100.0 * spec.cb_coupon_rate_annual * (1.0 - effective_coupon_tax_rate)
            / spec.cb_dirty_price_per_100;
    let short_trs_dividend_and_borrow_drag_rate = spec.equity_delta_ratio
        * (spec.offshore_trs_short_borrow_spread_rate + spec.underlying_stock_dividend_yield);
    let net_hedged_carry_before_gamma_rate = signed_sum([
        after_tax_cb_coupon_carry_rate,
        -spec.offshore_usd_funding_rate,
        -spec.usd_cnh_fx_swap_points_annual_rate,
        -short_trs_dividend_and_borrow_drag_rate,
    ]);
    let total_expected_arbitrage_return_rate =
        net_hedged_carry_before_gamma_rate + spec.expected_annual_gamma_scalping_yield;
    let report = CbCrossBorderQfiiConnectArbitrageReport {
        implied_cny_swapped_funding_rate,
        fx_swap_funding_advantage_bps,
        effective_coupon_tax_rate,
        after_tax_cb_coupon_carry_rate,
        short_trs_dividend_and_borrow_drag_rate,
        net_hedged_carry_before_gamma_rate,
        total_expected_arbitrage_return_rate,
        is_cross_border_arb_positive_carry: net_hedged_carry_before_gamma_rate > 0.0,
    };
    let numeric_fields = [
        report.implied_cny_swapped_funding_rate,
        report.fx_swap_funding_advantage_bps,
        report.effective_coupon_tax_rate,
        report.after_tax_cb_coupon_carry_rate,
        report.short_trs_dividend_and_borrow_drag_rate,
        report.net_hedged_carry_before_gamma_rate,
        report.total_expected_arbitrage_return_rate,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-border QFII/RQFII arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// A/H dual anchors with supplied FX, investor-specific dividend taxes, and a
/// historical half-life convergence scenario; not an executable arbitrage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossMarketDualListedAhConversionParitySpec {
    pub cb_market_price_per_100: f64,
    pub onshore_a_share_spot_yuan: f64,
    pub offshore_h_share_spot_hkd: f64,
    pub hkd_to_cny_exchange_rate: f64,
    pub conversion_price_yuan: f64,
    pub historical_equilibrium_ah_premium_ratio: f64,
    pub southbound_connect_dividend_tax_rate: f64,
    pub onshore_a_share_dividend_tax_rate: f64,
    pub annual_dividend_yield_on_h_share: f64,
    pub ah_convergence_speed_half_life_years: f64,
    pub evaluation_horizon_years: f64,
}

impl CbCrossMarketDualListedAhConversionParitySpec {
    /// Use the effective dirty quote, market spot, and current conversion price.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        offshore_h_share_spot_hkd: f64,
        hkd_to_cny_exchange_rate: f64,
        historical_equilibrium_ah_premium_ratio: f64,
        southbound_connect_dividend_tax_rate: f64,
        onshore_a_share_dividend_tax_rate: f64,
        annual_dividend_yield_on_h_share: f64,
        ah_convergence_speed_half_life_years: f64,
        evaluation_horizon_years: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = listing_bridge(ctx)?;
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            cb_market_price_per_100: bridge.effective_dirty_price_per_100,
            onshore_a_share_spot_yuan: ctx.market.spot,
            offshore_h_share_spot_hkd,
            hkd_to_cny_exchange_rate,
            conversion_price_yuan,
            historical_equilibrium_ah_premium_ratio,
            southbound_connect_dividend_tax_rate,
            onshore_a_share_dividend_tax_rate,
            annual_dividend_yield_on_h_share,
            ah_convergence_speed_half_life_years,
            evaluation_horizon_years,
        };
        let _ = evaluate_cb_cross_market_dual_listed_ah_conversion_parity(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossMarketDualListedAhConversionParityReport {
    pub h_share_spot_in_cny_yuan: f64,
    pub observed_ah_premium_ratio: f64,
    pub tax_adjusted_equilibrium_ah_premium_floor: f64,
    pub excess_ah_valuation_premium_ratio: f64,
    pub onshore_a_share_conversion_parity_per_100: f64,
    pub offshore_h_share_implied_parity_per_100: f64,
    pub nominal_a_share_conversion_premium_ratio: f64,
    pub look_through_h_share_conversion_premium_ratio: f64,
    pub expected_post_convergence_ah_premium_ratio: f64,
    pub ah_convergence_adjusted_parity_per_100: f64,
    pub cb_vs_h_share_carry_adjusted_edge_bps: f64,
    pub is_cb_cheaper_than_h_share_on_convergence_adjusted_basis: bool,
}

/// Compare A-share conversion value with an FX-converted H-share look-through
/// anchor. The tax floor assumes equal gross dividends across the two classes;
/// the horizon return is simple annualized parity return, not a CB cash-flow IRR.
pub fn evaluate_cb_cross_market_dual_listed_ah_conversion_parity(
    spec: &CbCrossMarketDualListedAhConversionParitySpec,
) -> Result<CbCrossMarketDualListedAhConversionParityReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.cb_market_price_per_100,
        spec.onshore_a_share_spot_yuan,
        spec.offshore_h_share_spot_hkd,
        spec.hkd_to_cny_exchange_rate,
        spec.conversion_price_yuan,
        spec.historical_equilibrium_ah_premium_ratio,
        spec.southbound_connect_dividend_tax_rate,
        spec.onshore_a_share_dividend_tax_rate,
        spec.annual_dividend_yield_on_h_share,
        spec.ah_convergence_speed_half_life_years,
        spec.evaluation_horizon_years,
    ];
    let valid = all_finite(&finite_fields)
        && (50.0..=500.0).contains(&spec.cb_market_price_per_100)
        && (0.5..=1_000.0).contains(&spec.onshore_a_share_spot_yuan)
        && (0.5..=1_000.0).contains(&spec.offshore_h_share_spot_hkd)
        && (0.50..=1.50).contains(&spec.hkd_to_cny_exchange_rate)
        && (0.5..=1_000.0).contains(&spec.conversion_price_yuan)
        && (-0.30..=3.00).contains(&spec.historical_equilibrium_ah_premium_ratio)
        && (0.0..=0.35).contains(&spec.southbound_connect_dividend_tax_rate)
        && (0.0..=0.35).contains(&spec.onshore_a_share_dividend_tax_rate)
        && spec.onshore_a_share_dividend_tax_rate <= spec.southbound_connect_dividend_tax_rate
        && (0.0..=0.25).contains(&spec.annual_dividend_yield_on_h_share)
        && (0.10..=10.0).contains(&spec.ah_convergence_speed_half_life_years)
        && (0.05..=6.0).contains(&spec.evaluation_horizon_years);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb cross-market dual-listed ah conversion parity spec".to_string(),
        ));
    }
    let h_share_spot_in_cny_yuan = spec.offshore_h_share_spot_hkd * spec.hkd_to_cny_exchange_rate;
    let observed_ah_premium_ratio = spec.onshore_a_share_spot_yuan / h_share_spot_in_cny_yuan - 1.0;
    let tax_adjusted_equilibrium_ah_premium_floor = (1.0 - spec.onshore_a_share_dividend_tax_rate)
        / (1.0 - spec.southbound_connect_dividend_tax_rate).max(0.01)
        - 1.0;
    let anchor_ah_premium = spec
        .historical_equilibrium_ah_premium_ratio
        .max(tax_adjusted_equilibrium_ah_premium_floor);
    let excess_ah_valuation_premium_ratio = observed_ah_premium_ratio - anchor_ah_premium;
    let conversion_ratio = 100.0 / spec.conversion_price_yuan;
    let onshore_a_share_conversion_parity_per_100 =
        conversion_ratio * spec.onshore_a_share_spot_yuan;
    let offshore_h_share_implied_parity_per_100 = conversion_ratio * h_share_spot_in_cny_yuan;
    let nominal_a_share_conversion_premium_ratio =
        spec.cb_market_price_per_100 / onshore_a_share_conversion_parity_per_100 - 1.0;
    let look_through_h_share_conversion_premium_ratio =
        spec.cb_market_price_per_100 / offshore_h_share_implied_parity_per_100 - 1.0;
    let retain_factor =
        0.5_f64.powf(spec.evaluation_horizon_years / spec.ah_convergence_speed_half_life_years);
    let expected_post_convergence_ah_premium_ratio =
        anchor_ah_premium + retain_factor * excess_ah_valuation_premium_ratio;
    let ah_convergence_adjusted_parity_per_100 = offshore_h_share_implied_parity_per_100
        * (1.0 + expected_post_convergence_ah_premium_ratio);
    let after_tax_h_dividend_carry =
        spec.annual_dividend_yield_on_h_share * (1.0 - spec.southbound_connect_dividend_tax_rate);
    let annualized_convergence_parity_return =
        (ah_convergence_adjusted_parity_per_100 / spec.cb_market_price_per_100 - 1.0)
            / spec.evaluation_horizon_years;
    let cb_vs_h_share_carry_adjusted_edge_bps =
        10_000.0 * (annualized_convergence_parity_return - after_tax_h_dividend_carry);
    let is_cb_cheaper_than_h_share_on_convergence_adjusted_basis =
        ah_convergence_adjusted_parity_per_100 >= spec.cb_market_price_per_100
            && cb_vs_h_share_carry_adjusted_edge_bps > 0.0;
    let report = CbCrossMarketDualListedAhConversionParityReport {
        h_share_spot_in_cny_yuan,
        observed_ah_premium_ratio,
        tax_adjusted_equilibrium_ah_premium_floor,
        excess_ah_valuation_premium_ratio,
        onshore_a_share_conversion_parity_per_100,
        offshore_h_share_implied_parity_per_100,
        nominal_a_share_conversion_premium_ratio,
        look_through_h_share_conversion_premium_ratio,
        expected_post_convergence_ah_premium_ratio,
        ah_convergence_adjusted_parity_per_100,
        cb_vs_h_share_carry_adjusted_edge_bps,
        is_cb_cheaper_than_h_share_on_convergence_adjusted_basis,
    };
    if [
        report.h_share_spot_in_cny_yuan,
        report.observed_ah_premium_ratio,
        report.tax_adjusted_equilibrium_ah_premium_floor,
        report.excess_ah_valuation_premium_ratio,
        report.onshore_a_share_conversion_parity_per_100,
        report.offshore_h_share_implied_parity_per_100,
        report.nominal_a_share_conversion_premium_ratio,
        report.look_through_h_share_conversion_premium_ratio,
        report.expected_post_convergence_ah_premium_ratio,
        report.ah_convergence_adjusted_parity_per_100,
        report.cb_vs_h_share_carry_adjusted_edge_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb cross-market dual-listed ah conversion parity spec".to_string(),
        ));
    }
    Ok(report)
}

/// Cross-market parity and hedge-cost scenario with supplied FX, borrow and beta.
/// A/H shares are not assumed interchangeable; no dividend-tax cash flows are modeled.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAhDualListedPremiumParityAndSouthboundHedgeSpec {
    pub a_share_spot_price_cny: f64,
    pub h_share_spot_price_hkd: f64,
    pub hkd_to_cny_spot_fx: f64,
    pub cb_conversion_price_cny: f64,
    pub cb_dirty_price_per_100: f64,
    pub cb_equity_delta: f64,
    pub a_share_sec_lending_rate_annual: f64,
    pub h_share_stock_borrow_rate_annual: f64,
    pub cny_hkd_fx_hedging_cost_annual: f64,
    pub expected_ah_premium_compression_pct: f64,
    pub ah_cross_market_hedge_beta: f64,
}

impl CbAhDualListedPremiumParityAndSouthboundHedgeSpec {
    /// Resolve A-share spot, current conversion price and the per-100 dirty quote.
    /// H-share/FX observations, normalized CB delta and hedge assumptions are
    /// supplied explicitly; bridge outputs are validated without clamping.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        h_share_spot_price_hkd: f64,
        hkd_to_cny_spot_fx: f64,
        cb_equity_delta: f64,
        a_share_sec_lending_rate_annual: f64,
        h_share_stock_borrow_rate_annual: f64,
        cny_hkd_fx_hedging_cost_annual: f64,
        expected_ah_premium_compression_pct: f64,
        ah_cross_market_hedge_beta: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = listing_bridge(ctx)?;
        let candidate = Self {
            a_share_spot_price_cny: ctx.market.spot,
            h_share_spot_price_hkd,
            hkd_to_cny_spot_fx,
            cb_conversion_price_cny: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            cb_equity_delta,
            a_share_sec_lending_rate_annual,
            h_share_stock_borrow_rate_annual,
            cny_hkd_fx_hedging_cost_annual,
            expected_ah_premium_compression_pct,
            ah_cross_market_hedge_beta,
        };
        evaluate_cb_ah_dual_listed_premium_parity_and_southbound_hedge(&candidate)?;
        Ok(candidate)
    }
}

/// Per-100 comparative hedge advantage, not a total-return or arbitrage guarantee.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAhDualListedPremiumParityAndSouthboundHedgeReport {
    pub h_share_cny_equivalent_spot_price: f64,
    pub ah_price_premium_ratio: f64,
    pub a_share_conversion_parity_per_100: f64,
    pub h_share_look_through_parity_per_100: f64,
    pub ah_embedded_parity_wedge_per_100: f64,
    pub domestic_a_share_conversion_premium_rate: f64,
    pub h_share_look_through_conversion_premium_rate: f64,
    pub annual_a_share_short_hedge_cost_per_100: f64,
    pub annual_h_share_cross_hedge_cost_per_100: f64,
    pub annual_borrow_cost_saving_via_h_share_per_100: f64,
    pub expected_ah_convergence_basis_drag_per_100: f64,
    pub net_h_share_vs_a_share_hedge_advantage_per_100: f64,
    pub prefers_h_share_short_over_a_share_lending: bool,
}

/// Apply the prescribed positive-wedge basis drag and strict hedge-preference test.
pub fn evaluate_cb_ah_dual_listed_premium_parity_and_southbound_hedge(
    spec: &CbAhDualListedPremiumParityAndSouthboundHedgeSpec,
) -> Result<CbAhDualListedPremiumParityAndSouthboundHedgeReport, crate::errors::CcbError> {
    let valid = [
        spec.a_share_spot_price_cny,
        spec.h_share_spot_price_hkd,
        spec.hkd_to_cny_spot_fx,
        spec.cb_conversion_price_cny,
        spec.cb_dirty_price_per_100,
        spec.cb_equity_delta,
        spec.a_share_sec_lending_rate_annual,
        spec.h_share_stock_borrow_rate_annual,
        spec.cny_hkd_fx_hedging_cost_annual,
        spec.expected_ah_premium_compression_pct,
        spec.ah_cross_market_hedge_beta,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (1.0..=500.0).contains(&spec.a_share_spot_price_cny)
        && (1.0..=500.0).contains(&spec.h_share_spot_price_hkd)
        && (0.70..=1.20).contains(&spec.hkd_to_cny_spot_fx)
        && (1.0..=500.0).contains(&spec.cb_conversion_price_cny)
        && (60.0..=400.0).contains(&spec.cb_dirty_price_per_100)
        && (0.05..=1.00).contains(&spec.cb_equity_delta)
        && (0.0..=0.30).contains(&spec.a_share_sec_lending_rate_annual)
        && (0.0..=0.20).contains(&spec.h_share_stock_borrow_rate_annual)
        && (-0.05..=0.10).contains(&spec.cny_hkd_fx_hedging_cost_annual)
        && (-0.30..=0.50).contains(&spec.expected_ah_premium_compression_pct)
        && (0.30..=1.50).contains(&spec.ah_cross_market_hedge_beta);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb ah dual listed premium parity and southbound hedge spec".into(),
        ));
    }
    let h_share_cny_equivalent_spot_price = spec.h_share_spot_price_hkd * spec.hkd_to_cny_spot_fx;
    let ah_price_premium_ratio = (spec.a_share_spot_price_cny - h_share_cny_equivalent_spot_price)
        / h_share_cny_equivalent_spot_price;
    let a_share_conversion_parity_per_100 =
        (100.0 / spec.cb_conversion_price_cny) * spec.a_share_spot_price_cny;
    let h_share_look_through_parity_per_100 =
        (100.0 / spec.cb_conversion_price_cny) * h_share_cny_equivalent_spot_price;
    let ah_embedded_parity_wedge_per_100 =
        a_share_conversion_parity_per_100 - h_share_look_through_parity_per_100;
    let domestic_a_share_conversion_premium_rate = (spec.cb_dirty_price_per_100
        - a_share_conversion_parity_per_100)
        / a_share_conversion_parity_per_100;
    let h_share_look_through_conversion_premium_rate = (spec.cb_dirty_price_per_100
        - h_share_look_through_parity_per_100)
        / h_share_look_through_parity_per_100;
    let delta_hedged_equity_notional_per_100 =
        spec.cb_equity_delta * a_share_conversion_parity_per_100;
    let annual_a_share_short_hedge_cost_per_100 =
        delta_hedged_equity_notional_per_100 * spec.a_share_sec_lending_rate_annual;
    let h_share_hedge_notional_per_100 =
        delta_hedged_equity_notional_per_100 * spec.ah_cross_market_hedge_beta;
    let annual_h_share_cross_hedge_cost_per_100 = h_share_hedge_notional_per_100
        * (spec.h_share_stock_borrow_rate_annual + spec.cny_hkd_fx_hedging_cost_annual);
    let annual_borrow_cost_saving_via_h_share_per_100 =
        annual_a_share_short_hedge_cost_per_100 - annual_h_share_cross_hedge_cost_per_100;
    let expected_ah_convergence_basis_drag_per_100 = spec.cb_equity_delta
        * ah_embedded_parity_wedge_per_100.max(0.0)
        * spec.expected_ah_premium_compression_pct;
    let net_h_share_vs_a_share_hedge_advantage_per_100 =
        annual_borrow_cost_saving_via_h_share_per_100 - expected_ah_convergence_basis_drag_per_100;
    let prefers_h_share_short_over_a_share_lending =
        net_h_share_vs_a_share_hedge_advantage_per_100 > 0.0;
    let report = CbAhDualListedPremiumParityAndSouthboundHedgeReport {
        h_share_cny_equivalent_spot_price,
        ah_price_premium_ratio,
        a_share_conversion_parity_per_100,
        h_share_look_through_parity_per_100,
        ah_embedded_parity_wedge_per_100,
        domestic_a_share_conversion_premium_rate,
        h_share_look_through_conversion_premium_rate,
        annual_a_share_short_hedge_cost_per_100,
        annual_h_share_cross_hedge_cost_per_100,
        annual_borrow_cost_saving_via_h_share_per_100,
        expected_ah_convergence_basis_drag_per_100,
        net_h_share_vs_a_share_hedge_advantage_per_100,
        prefers_h_share_short_over_a_share_lending,
    };
    if [
        report.h_share_cny_equivalent_spot_price,
        report.ah_price_premium_ratio,
        report.a_share_conversion_parity_per_100,
        report.h_share_look_through_parity_per_100,
        report.ah_embedded_parity_wedge_per_100,
        report.domestic_a_share_conversion_premium_rate,
        report.h_share_look_through_conversion_premium_rate,
        report.annual_a_share_short_hedge_cost_per_100,
        report.annual_h_share_cross_hedge_cost_per_100,
        report.annual_borrow_cost_saving_via_h_share_per_100,
        report.expected_ah_convergence_basis_drag_per_100,
        report.net_h_share_vs_a_share_hedge_advantage_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb ah dual listed premium parity and southbound hedge spec".into(),
        ));
    }
    Ok(report)
}

/// Supplied direct-custody and synthetic cross-border CB arbitrage cost scenarios.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingSpec {
    pub cb_notional_million_yuan: f64,
    pub cb_delta_hedge_ratio: f64,
    pub expected_gross_cb_gamma_and_carry_annual_rate: f64,
    pub annual_cb_coupon_yield_rate: f64,
    pub treaty_coupon_withholding_tax_rate: f64,
    pub onshore_stock_borrow_annual_fee_rate: f64,
    pub qfii_custody_and_clearing_annual_fee_rate: f64,
    pub usd_sofr_funding_annual_rate: f64,
    pub fx_cnh_usd_forward_points_annualized_carry_rate: f64,
    pub trs_onshore_broker_annual_financing_spread_rate: f64,
    pub trs_initial_margin_ratio: f64,
    pub trs_usd_margin_interest_rebate_rate: f64,
}

impl CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_delta_hedge_ratio: f64,
        expected_gross_cb_gamma_and_carry_annual_rate: f64,
        treaty_coupon_withholding_tax_rate: f64,
        onshore_stock_borrow_annual_fee_rate: f64,
        qfii_custody_and_clearing_annual_fee_rate: f64,
        usd_sofr_funding_annual_rate: f64,
        fx_cnh_usd_forward_points_annualized_carry_rate: f64,
        trs_onshore_broker_annual_financing_spread_rate: f64,
        trs_initial_margin_ratio: f64,
        trs_usd_margin_interest_rebate_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _bridge = listing_bridge(ctx)?;
        let cb_notional_million_yuan =
            (ctx.contract.state.outstanding_principal * 0.15).clamp(5.0, 5_000.0);
        let annual_cb_coupon_yield_rate = ctx
            .contract
            .coupons
            .last()
            .and_then(|coupon| coupon.rate)
            .unwrap_or(0.015)
            .clamp(0.0, 0.08);
        Ok(Self {
            cb_notional_million_yuan,
            cb_delta_hedge_ratio,
            expected_gross_cb_gamma_and_carry_annual_rate,
            annual_cb_coupon_yield_rate,
            treaty_coupon_withholding_tax_rate,
            onshore_stock_borrow_annual_fee_rate,
            qfii_custody_and_clearing_annual_fee_rate,
            usd_sofr_funding_annual_rate,
            fx_cnh_usd_forward_points_annualized_carry_rate,
            trs_onshore_broker_annual_financing_spread_rate,
            trs_initial_margin_ratio,
            trs_usd_margin_interest_rebate_rate,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingReport {
    pub annual_withholding_tax_drag_rate: f64,
    pub annual_delta_hedge_borrow_cost_rate: f64,
    pub qfii_funded_all_in_annual_cost_rate: f64,
    pub qfii_fx_hedged_net_annual_return_on_notional: f64,
    pub trs_all_in_annual_cost_rate: f64,
    pub trs_net_annual_return_on_notional: f64,
    pub trs_posted_initial_margin_million_yuan_equiv: f64,
    pub trs_leveraged_return_on_margin_capital: f64,
    pub trs_vs_qfii_capital_efficiency_pickup_rate: f64,
    pub expected_annual_trs_net_profit_million_yuan: f64,
    pub is_cross_border_trs_capital_accretive_over_qfii: bool,
}

/// Compare supplied QFII custody/FX costs with a TRS funded on posted margin.
/// Tax, eligibility and financing parameters are scenarios, not regulatory determinations.
pub fn evaluate_cb_qfii_and_swap_connect_cross_border_total_return_swap_hedging(
    spec: &CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingSpec,
) -> Result<CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingReport, crate::errors::CcbError> {
    let domains = [
        (spec.cb_notional_million_yuan, 5.0, 10_000.0),
        (spec.cb_delta_hedge_ratio, 0.0, 1.0),
        (
            spec.expected_gross_cb_gamma_and_carry_annual_rate,
            -0.10,
            0.40,
        ),
        (spec.annual_cb_coupon_yield_rate, 0.0, 0.08),
        (spec.treaty_coupon_withholding_tax_rate, 0.0, 0.20),
        (spec.onshore_stock_borrow_annual_fee_rate, 0.0, 0.25),
        (spec.qfii_custody_and_clearing_annual_fee_rate, 0.0, 0.02),
        (spec.usd_sofr_funding_annual_rate, 0.0, 0.10),
        (
            spec.fx_cnh_usd_forward_points_annualized_carry_rate,
            -0.08,
            0.08,
        ),
        (
            spec.trs_onshore_broker_annual_financing_spread_rate,
            0.002,
            0.10,
        ),
        (spec.trs_initial_margin_ratio, 0.10, 0.50),
        (
            spec.trs_usd_margin_interest_rebate_rate,
            0.0,
            spec.usd_sofr_funding_annual_rate,
        ),
    ];
    if domains
        .iter()
        .any(|&(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-border CB hedge inputs are outside their finite domains".into(),
        ));
    }
    let annual_withholding_tax_drag_rate =
        spec.annual_cb_coupon_yield_rate * spec.treaty_coupon_withholding_tax_rate;
    let annual_delta_hedge_borrow_cost_rate =
        spec.cb_delta_hedge_ratio * spec.onshore_stock_borrow_annual_fee_rate;
    let qfii_funded_all_in_annual_cost_rate = spec.usd_sofr_funding_annual_rate
        - spec.fx_cnh_usd_forward_points_annualized_carry_rate
        + spec.qfii_custody_and_clearing_annual_fee_rate
        + annual_withholding_tax_drag_rate
        + annual_delta_hedge_borrow_cost_rate;
    let qfii_fx_hedged_net_annual_return_on_notional =
        spec.expected_gross_cb_gamma_and_carry_annual_rate - qfii_funded_all_in_annual_cost_rate;
    let trs_margin_funding_drag_rate = spec.trs_initial_margin_ratio
        * (spec.usd_sofr_funding_annual_rate - spec.trs_usd_margin_interest_rebate_rate);
    let trs_all_in_annual_cost_rate = spec.trs_onshore_broker_annual_financing_spread_rate
        + annual_withholding_tax_drag_rate
        + annual_delta_hedge_borrow_cost_rate
        + trs_margin_funding_drag_rate;
    let trs_net_annual_return_on_notional =
        spec.expected_gross_cb_gamma_and_carry_annual_rate - trs_all_in_annual_cost_rate;
    let trs_posted_initial_margin_million_yuan_equiv =
        spec.cb_notional_million_yuan * spec.trs_initial_margin_ratio;
    let trs_leveraged_return_on_margin_capital =
        trs_net_annual_return_on_notional / spec.trs_initial_margin_ratio;
    let trs_vs_qfii_capital_efficiency_pickup_rate =
        trs_leveraged_return_on_margin_capital - qfii_fx_hedged_net_annual_return_on_notional;
    let expected_annual_trs_net_profit_million_yuan =
        spec.cb_notional_million_yuan * trs_net_annual_return_on_notional;
    let is_cross_border_trs_capital_accretive_over_qfii = trs_leveraged_return_on_margin_capital
        > qfii_fx_hedged_net_annual_return_on_notional
        && trs_net_annual_return_on_notional > 0.0;
    let report = CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingReport {
        annual_withholding_tax_drag_rate,
        annual_delta_hedge_borrow_cost_rate,
        qfii_funded_all_in_annual_cost_rate,
        qfii_fx_hedged_net_annual_return_on_notional,
        trs_all_in_annual_cost_rate,
        trs_net_annual_return_on_notional,
        trs_posted_initial_margin_million_yuan_equiv,
        trs_leveraged_return_on_margin_capital,
        trs_vs_qfii_capital_efficiency_pickup_rate,
        expected_annual_trs_net_profit_million_yuan,
        is_cross_border_trs_capital_accretive_over_qfii,
    };
    if [
        report.annual_withholding_tax_drag_rate,
        report.annual_delta_hedge_borrow_cost_rate,
        report.qfii_funded_all_in_annual_cost_rate,
        report.qfii_fx_hedged_net_annual_return_on_notional,
        report.trs_all_in_annual_cost_rate,
        report.trs_net_annual_return_on_notional,
        report.trs_posted_initial_margin_million_yuan_equiv,
        report.trs_leveraged_return_on_margin_capital,
        report.trs_vs_qfii_capital_efficiency_pickup_rate,
        report.expected_annual_trs_net_profit_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-border CB hedge result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// CCS/CDS-stripped offshore-versus-onshore scenario, with prices and parity per
/// 100 par. Yields and spreads are annual decimals; the floor is a bounded proxy,
/// not a cash-flow-replicating cross-currency swap valuation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleBondCrossCurrencySwapAndOffshoreEuroCbSyntheticParitySpec {
    pub onshore_rmb_cb_dirty_price_per_100: f64,
    pub onshore_rmb_cb_pure_bond_floor_per_100: f64,
    pub onshore_rmb_cb_parity_per_100: f64,
    pub offshore_euro_cb_dirty_price_per_100: f64,
    pub offshore_euro_cb_parity_per_100: f64,
    pub offshore_foreign_currency_ytm_annual: f64,
    pub ccs_fx_hedging_basis_pickup_annual: f64,
    pub offshore_issuer_cds_spread_annual: f64,
    pub onshore_funding_benchmark_yield_annual: f64,
    pub remaining_maturity_years: f64,
    pub cross_border_qdii_or_trs_channel_cost_annual: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleBondCrossCurrencySwapAndOffshoreEuroCbSyntheticParityReport {
    pub fx_hedged_rmb_equivalent_offshore_ytm_annual: f64,
    pub cds_stripped_synthetic_asset_swap_spread_bps: f64,
    pub offshore_ccs_hedged_synthetic_bond_floor_per_100: f64,
    pub onshore_implied_embedded_option_cost_per_100: f64,
    pub offshore_implied_embedded_option_cost_per_100: f64,
    pub parity_normalized_option_cheapness_edge_per_100: f64,
    pub net_cross_border_synthetic_arbitrage_carry_bps: f64,
    pub is_offshore_euro_cb_synthetically_cheaper: bool,
}

/// Compare nonnegative option-cost residuals after parity normalization. Positive
/// modeled carry is not guaranteed arbitrage or evidence of channel eligibility.
pub fn evaluate_cb_convertible_bond_cross_currency_swap_and_offshore_euro_cb_synthetic_parity(
    spec: &CbConvertibleBondCrossCurrencySwapAndOffshoreEuroCbSyntheticParitySpec,
) -> Result<
    CbConvertibleBondCrossCurrencySwapAndOffshoreEuroCbSyntheticParityReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB cross-currency swap and offshore Euro-CB synthetic parity input is invalid".into(),
        )
    };
    let valid = [
        spec.onshore_rmb_cb_dirty_price_per_100,
        spec.onshore_rmb_cb_pure_bond_floor_per_100,
        spec.onshore_rmb_cb_parity_per_100,
        spec.offshore_euro_cb_dirty_price_per_100,
        spec.offshore_euro_cb_parity_per_100,
        spec.offshore_foreign_currency_ytm_annual,
        spec.ccs_fx_hedging_basis_pickup_annual,
        spec.offshore_issuer_cds_spread_annual,
        spec.onshore_funding_benchmark_yield_annual,
        spec.remaining_maturity_years,
        spec.cross_border_qdii_or_trs_channel_cost_annual,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (70.0..=300.0).contains(&spec.onshore_rmb_cb_dirty_price_per_100)
        && (60.0..=130.0).contains(&spec.onshore_rmb_cb_pure_bond_floor_per_100)
        && (30.0..=280.0).contains(&spec.onshore_rmb_cb_parity_per_100)
        && (60.0..=280.0).contains(&spec.offshore_euro_cb_dirty_price_per_100)
        && (30.0..=280.0).contains(&spec.offshore_euro_cb_parity_per_100)
        && (-0.05..=0.25).contains(&spec.offshore_foreign_currency_ytm_annual)
        && (-0.08..=0.08).contains(&spec.ccs_fx_hedging_basis_pickup_annual)
        && (0.002..=0.15).contains(&spec.offshore_issuer_cds_spread_annual)
        && (0.01..=0.08).contains(&spec.onshore_funding_benchmark_yield_annual)
        && (0.25..=6.0).contains(&spec.remaining_maturity_years)
        && (0.0..=0.06).contains(&spec.cross_border_qdii_or_trs_channel_cost_annual);
    if !valid {
        return Err(invalid());
    }

    let fx_hedged_rmb_equivalent_offshore_ytm_annual =
        spec.offshore_foreign_currency_ytm_annual + spec.ccs_fx_hedging_basis_pickup_annual;
    let cds_stripped_synthetic_asset_swap_spread_bps = 10_000.0
        * (fx_hedged_rmb_equivalent_offshore_ytm_annual
            - spec.offshore_issuer_cds_spread_annual
            - spec.onshore_funding_benchmark_yield_annual
            - spec.cross_border_qdii_or_trs_channel_cost_annual);

    let effective_offshore_discount_rate = (spec.onshore_funding_benchmark_yield_annual
        + spec.offshore_issuer_cds_spread_annual
        - spec.ccs_fx_hedging_basis_pickup_annual)
        .max(0.001);
    let offshore_ccs_hedged_synthetic_bond_floor_per_100 = 100.0
        * (-(effective_offshore_discount_rate
            - spec.offshore_foreign_currency_ytm_annual.max(0.0))
            * spec.remaining_maturity_years)
            .exp()
            .clamp(0.55, 1.25);

    let onshore_implied_embedded_option_cost_per_100 = (spec.onshore_rmb_cb_dirty_price_per_100
        - spec.onshore_rmb_cb_pure_bond_floor_per_100)
        .max(0.0);
    let offshore_implied_embedded_option_cost_per_100 = (spec.offshore_euro_cb_dirty_price_per_100
        - offshore_ccs_hedged_synthetic_bond_floor_per_100)
        .max(0.0);

    let onshore_option_to_parity =
        onshore_implied_embedded_option_cost_per_100 / spec.onshore_rmb_cb_parity_per_100;
    let offshore_option_to_parity =
        offshore_implied_embedded_option_cost_per_100 / spec.offshore_euro_cb_parity_per_100;
    let parity_normalized_option_cheapness_edge_per_100 =
        100.0 * (onshore_option_to_parity - offshore_option_to_parity);

    let net_cross_border_synthetic_arbitrage_carry_bps =
        cds_stripped_synthetic_asset_swap_spread_bps
            + (parity_normalized_option_cheapness_edge_per_100 / spec.remaining_maturity_years)
                * 100.0;
    let is_offshore_euro_cb_synthetically_cheaper = parity_normalized_option_cheapness_edge_per_100
        > 0.0
        && net_cross_border_synthetic_arbitrage_carry_bps > 25.0;

    let report = CbConvertibleBondCrossCurrencySwapAndOffshoreEuroCbSyntheticParityReport {
        fx_hedged_rmb_equivalent_offshore_ytm_annual,
        cds_stripped_synthetic_asset_swap_spread_bps,
        offshore_ccs_hedged_synthetic_bond_floor_per_100,
        onshore_implied_embedded_option_cost_per_100,
        offshore_implied_embedded_option_cost_per_100,
        parity_normalized_option_cheapness_edge_per_100,
        net_cross_border_synthetic_arbitrage_carry_bps,
        is_offshore_euro_cb_synthetically_cheaper,
    };
    if ![
        report.fx_hedged_rmb_equivalent_offshore_ytm_annual,
        report.cds_stripped_synthetic_asset_swap_spread_bps,
        report.offshore_ccs_hedged_synthetic_bond_floor_per_100,
        report.onshore_implied_embedded_option_cost_per_100,
        report.offshore_implied_embedded_option_cost_per_100,
        report.parity_normalized_option_cheapness_edge_per_100,
        report.net_cross_border_synthetic_arbitrage_carry_bps,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Direct custody versus synthetic exposure under supplied financing, tax and
/// hedge-cost assumptions. No jurisdictional tax eligibility is inferred.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisSpec {
    pub target_cb_notional_million_yuan: f64,
    pub expected_annual_cb_total_return_rate: f64,
    pub annual_cb_coupon_yield_rate: f64,
    pub qfii_effective_coupon_tax_rate: f64,
    pub qfii_custody_and_fx_hedge_drag_rate: f64,
    pub trs_initial_margin_ratio: f64,
    pub trs_broker_financing_rate_annual: f64,
    pub trs_balance_sheet_quota_fee_rate: f64,
    pub trs_synthetic_coupon_tax_passthrough_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisReport {
    pub qfii_net_annual_return_on_notional_rate: f64,
    pub qfii_net_annual_profit_million_yuan: f64,
    pub trs_posted_margin_collateral_million_yuan: f64,
    pub trs_total_all_in_drag_rate_on_notional: f64,
    pub trs_net_annual_profit_million_yuan: f64,
    pub trs_return_on_posted_margin_rate: f64,
    pub trs_vs_qfii_notional_basis_advantage_bps: f64,
    pub trs_capital_efficiency_roe_uplift: f64,
}

/// Finance only the uncollateralized fraction. Quota fees and coupon withholding
/// apply to notional; ROE uses posted margin and does not model future margin calls.
pub fn evaluate_cb_qfii_rqfii_total_return_swap_cross_border_margin_and_withholding_basis(
    spec: &CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisSpec,
) -> Result<
    CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB QFII/RQFII versus cross-border TRS margin and withholding basis input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.target_cb_notional_million_yuan,
        spec.expected_annual_cb_total_return_rate,
        spec.annual_cb_coupon_yield_rate,
        spec.qfii_effective_coupon_tax_rate,
        spec.qfii_custody_and_fx_hedge_drag_rate,
        spec.trs_initial_margin_ratio,
        spec.trs_broker_financing_rate_annual,
        spec.trs_balance_sheet_quota_fee_rate,
        spec.trs_synthetic_coupon_tax_passthrough_rate,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (1.0..=50_000.0).contains(&spec.target_cb_notional_million_yuan)
        && (-0.30..=0.60).contains(&spec.expected_annual_cb_total_return_rate)
        && (0.0..=0.08).contains(&spec.annual_cb_coupon_yield_rate)
        && (0.0..=0.20).contains(&spec.qfii_effective_coupon_tax_rate)
        && (-0.05..=0.08).contains(&spec.qfii_custody_and_fx_hedge_drag_rate)
        && (0.10..=1.00).contains(&spec.trs_initial_margin_ratio)
        && (0.0..=0.15).contains(&spec.trs_broker_financing_rate_annual)
        && (0.0..=0.05).contains(&spec.trs_balance_sheet_quota_fee_rate)
        && (0.0..=0.20).contains(&spec.trs_synthetic_coupon_tax_passthrough_rate);
    if !valid {
        return Err(invalid());
    }

    let qfii_coupon_tax_drag =
        spec.annual_cb_coupon_yield_rate * spec.qfii_effective_coupon_tax_rate;
    let qfii_net_annual_return_on_notional_rate = signed_sum([
        spec.expected_annual_cb_total_return_rate,
        -qfii_coupon_tax_drag,
        -spec.qfii_custody_and_fx_hedge_drag_rate,
    ]);
    let qfii_net_annual_profit_million_yuan =
        spec.target_cb_notional_million_yuan * qfii_net_annual_return_on_notional_rate;
    let trs_posted_margin_collateral_million_yuan =
        spec.target_cb_notional_million_yuan * spec.trs_initial_margin_ratio;
    let trs_financed_fraction = 1.0 - spec.trs_initial_margin_ratio;
    let trs_total_all_in_drag_rate_on_notional = trs_financed_fraction
        * spec.trs_broker_financing_rate_annual
        + spec.trs_balance_sheet_quota_fee_rate
        + spec.annual_cb_coupon_yield_rate * spec.trs_synthetic_coupon_tax_passthrough_rate;
    let trs_net_rate_on_notional =
        spec.expected_annual_cb_total_return_rate - trs_total_all_in_drag_rate_on_notional;
    let trs_net_annual_profit_million_yuan =
        spec.target_cb_notional_million_yuan * trs_net_rate_on_notional;
    let trs_return_on_posted_margin_rate = trs_net_rate_on_notional / spec.trs_initial_margin_ratio;
    let cost_saving = signed_sum([
        qfii_coupon_tax_drag,
        spec.qfii_custody_and_fx_hedge_drag_rate,
        -trs_total_all_in_drag_rate_on_notional,
    ]);
    let trs_vs_qfii_notional_basis_advantage_bps = 10_000.0 * cost_saving;
    let trs_capital_efficiency_roe_uplift =
        trs_financed_fraction.mul_add(trs_return_on_posted_margin_rate, cost_saving);

    let report = CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisReport {
        qfii_net_annual_return_on_notional_rate,
        qfii_net_annual_profit_million_yuan,
        trs_posted_margin_collateral_million_yuan,
        trs_total_all_in_drag_rate_on_notional,
        trs_net_annual_profit_million_yuan,
        trs_return_on_posted_margin_rate,
        trs_vs_qfii_notional_basis_advantage_bps,
        trs_capital_efficiency_roe_uplift,
    };
    if ![
        report.qfii_net_annual_return_on_notional_rate,
        report.qfii_net_annual_profit_million_yuan,
        report.trs_posted_margin_collateral_million_yuan,
        report.trs_total_all_in_drag_rate_on_notional,
        report.trs_net_annual_profit_million_yuan,
        report.trs_return_on_posted_margin_rate,
        report.trs_vs_qfii_notional_basis_advantage_bps,
        report.trs_capital_efficiency_roe_uplift,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Fixed-FX conversion parity and survival-weighted bank support for an offshore CB.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcSpec {
    pub offshore_cb_price_100_usd: f64,
    pub underlying_share_spot_local_ccy: f64,
    pub conversion_price_local_ccy: f64,
    pub contractual_fixed_fx_local_per_usd: f64,
    pub current_spot_fx_local_per_usd: f64,
    pub remaining_years: f64,
    pub standalone_unenhanced_bond_floor_100_usd: f64,
    pub sblc_bank_enhanced_bond_floor_100_usd: f64,
    /// Annual default intensity in the exponential survival model.
    pub sblc_bank_default_probability_annual: f64,
    pub fx_forward_hedge_cost_annual_rate: f64,
}

impl CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        contractual_fixed_fx_local_per_usd: f64,
        current_spot_fx_local_per_usd: f64,
        standalone_unenhanced_bond_floor_100_usd: f64,
        sblc_bank_enhanced_bond_floor_100_usd: f64,
        sblc_bank_default_probability_annual: f64,
        fx_forward_hedge_cost_annual_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = listing_bridge(ctx)?;
        let spec = Self {
            offshore_cb_price_100_usd: bridge.effective_dirty_price_per_100,
            underlying_share_spot_local_ccy: ctx.market.spot,
            conversion_price_local_ccy: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            contractual_fixed_fx_local_per_usd,
            current_spot_fx_local_per_usd,
            remaining_years: bridge.remaining_maturity_years.clamp(0.05, 10.0),
            standalone_unenhanced_bond_floor_100_usd,
            sblc_bank_enhanced_bond_floor_100_usd,
            sblc_bank_default_probability_annual,
            fx_forward_hedge_cost_annual_rate,
        };
        evaluate_cb_cross_currency_offshore_usd_cnh_convertible_fixed_fx_parity_and_sblc(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcReport {
    pub fixed_fx_conversion_ratio_per_100_usd: f64,
    pub unadjusted_fixed_fx_parity_100_usd: f64,
    pub spot_fx_mark_to_market_parity_100_usd: f64,
    pub fixed_vs_spot_fx_quanto_basis_100_usd: f64,
    pub survival_weighted_sblc_bond_floor_100_usd: f64,
    pub sblc_credit_enhancement_uplift_100_usd: f64,
    pub fx_hedged_effective_conversion_parity_100_usd: f64,
    pub cross_currency_conversion_premium_rate: f64,
    pub net_offshore_parity_arbitrage_edge_100_usd: f64,
}

pub fn evaluate_cb_cross_currency_offshore_usd_cnh_convertible_fixed_fx_parity_and_sblc(
    spec: &CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcSpec,
) -> Result<
    CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "offshore fixed-FX parity and bank support inputs or results are invalid".into(),
        )
    };
    if [
        spec.offshore_cb_price_100_usd,
        spec.underlying_share_spot_local_ccy,
        spec.conversion_price_local_ccy,
        spec.contractual_fixed_fx_local_per_usd,
        spec.current_spot_fx_local_per_usd,
        spec.remaining_years,
        spec.standalone_unenhanced_bond_floor_100_usd,
        spec.sblc_bank_enhanced_bond_floor_100_usd,
        spec.sblc_bank_default_probability_annual,
        spec.fx_forward_hedge_cost_annual_rate,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.offshore_cb_price_100_usd <= 0.0
        || spec.underlying_share_spot_local_ccy <= 0.0
        || spec.conversion_price_local_ccy <= 0.0
        || spec.contractual_fixed_fx_local_per_usd <= 0.0
        || spec.current_spot_fx_local_per_usd <= 0.0
        || !(0.0..=10.0).contains(&spec.remaining_years)
        || spec.remaining_years <= 0.0
        || spec.standalone_unenhanced_bond_floor_100_usd <= 0.0
        || spec.sblc_bank_enhanced_bond_floor_100_usd
            < spec.standalone_unenhanced_bond_floor_100_usd
        || !(0.0..=0.20).contains(&spec.sblc_bank_default_probability_annual)
        || !(-0.20..0.20).contains(&spec.fx_forward_hedge_cost_annual_rate)
    {
        return Err(invalid());
    }

    let fixed_fx_conversion_ratio_per_100_usd = mul_ratio(
        100.,
        spec.contractual_fixed_fx_local_per_usd,
        spec.conversion_price_local_ccy,
    );
    let (
        unadjusted_fixed_fx_parity_100_usd,
        spot_fx_mark_to_market_parity_100_usd,
        fixed_vs_spot_fx_quanto_basis_100_usd,
    ) = fixed_fx_parity(
        spec.underlying_share_spot_local_ccy,
        spec.conversion_price_local_ccy,
        spec.contractual_fixed_fx_local_per_usd,
        spec.current_spot_fx_local_per_usd,
    );
    let bank_survival_prob =
        (-spec.sblc_bank_default_probability_annual * spec.remaining_years).exp();
    let sblc_credit_enhancement_uplift_100_usd = bank_survival_prob
        * (spec.sblc_bank_enhanced_bond_floor_100_usd
            - spec.standalone_unenhanced_bond_floor_100_usd);
    let survival_weighted_sblc_bond_floor_100_usd =
        spec.standalone_unenhanced_bond_floor_100_usd + sblc_credit_enhancement_uplift_100_usd;
    let fx_hedged_effective_conversion_parity_100_usd = spot_fx_mark_to_market_parity_100_usd
        * (-spec.fx_forward_hedge_cost_annual_rate * spec.remaining_years).exp();
    let cross_currency_conversion_premium_rate = (spec.offshore_cb_price_100_usd
        - spot_fx_mark_to_market_parity_100_usd)
        / spot_fx_mark_to_market_parity_100_usd;
    let net_offshore_parity_arbitrage_edge_100_usd = fx_hedged_effective_conversion_parity_100_usd
        .max(survival_weighted_sblc_bond_floor_100_usd)
        - spec.offshore_cb_price_100_usd;
    let report = CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcReport {
        fixed_fx_conversion_ratio_per_100_usd,
        unadjusted_fixed_fx_parity_100_usd,
        spot_fx_mark_to_market_parity_100_usd,
        fixed_vs_spot_fx_quanto_basis_100_usd,
        survival_weighted_sblc_bond_floor_100_usd,
        sblc_credit_enhancement_uplift_100_usd,
        fx_hedged_effective_conversion_parity_100_usd,
        cross_currency_conversion_premium_rate,
        net_offshore_parity_arbitrage_edge_100_usd,
    };
    if [
        report.fixed_fx_conversion_ratio_per_100_usd,
        report.unadjusted_fixed_fx_parity_100_usd,
        report.spot_fx_mark_to_market_parity_100_usd,
        report.fixed_vs_spot_fx_quanto_basis_100_usd,
        report.survival_weighted_sblc_bond_floor_100_usd,
        report.sblc_credit_enhancement_uplift_100_usd,
        report.fx_hedged_effective_conversion_parity_100_usd,
        report.cross_currency_conversion_premium_rate,
        report.net_offshore_parity_arbitrage_edge_100_usd,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}
