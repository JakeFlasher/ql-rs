use ccb::evaluate_cb_insurance_cross_phase_two_solvency_capital_charge_and_return_on_capital as capital;
use ccb::evaluate_cb_investor_crowding_and_liquidation_impact as crowding;
use ccb::evaluate_cb_mutual_fund_mandate_concentration_and_leverage_cap as limits;
use ccb::*;
fn close(x: f64, w: f64) {
    assert!((x / w - 1.).abs() < 3e-14, "{x:e} expected {w:e}");
}
fn investor() -> CbInvestorCrowdingSpec {
    CbInvestorCrowdingSpec {
        outstanding_par_rmb: 1.,
        locked_strategic_holder_share: 1_f64.next_down(),
        mutual_fund_share: 1e-13,
        pension_and_insurance_share: 0.,
        broker_and_hedge_fund_share: 0.,
        top_ten_holder_ratio: 1.,
        clean_price_100: 100.,
        average_daily_turnover_rmb: 1.,
        daily_return_volatility: 0.015,
        bid_ask_spread_bps: 0.,
        own_position_par_rmb: 1e-16,
        max_daily_participation_rate: 0.1,
        stress_fund_redemption_shock: 0.5,
        square_root_impact_coeff: 0.7,
    }
}
fn insurer() -> CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalSpec {
    CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalSpec {
        cb_position_market_value_million_yuan: 100.,
        bond_floor_to_market_value_ratio: 0.8,
        effective_equity_delta: 0.,
        fixed_income_modified_duration_years: 1e-200,
        cross_interest_rate_shock_bps_rate: 0.01,
        cross_credit_spread_risk_factor: 0.02,
        cross_equity_base_risk_factor: 0.35,
        cross_characteristic_coefficient_k: 0.1,
        fixed_income_equity_correlation_rho: 0.5,
        expected_annual_cb_return_rate: 0.08,
        target_solvency_adequacy_ratio: 1.5,
    }
}
#[test]
fn holdings_are_limited_by_tradable_par_in_any_currency_unit() {
    let mut s = investor();
    assert!(matches!(
        crowding(&s),
        Err(ccb::errors::CbPricingError::InvalidRequest(_))
    ));
    s.mutual_fund_share = 0.;
    s.own_position_par_rmb = 2e-16;
    assert!(crowding(&s).is_err());
    s.own_position_par_rmb = 1e-16;
    s.mutual_fund_share = 1. - s.locked_strategic_holder_share;
    let p = crowding(&s).unwrap();
    assert_eq!(p.institutional_free_float_share, 1.);
}

#[test]
fn own_inventory_and_coholder_sales_cannot_exceed_the_float() {
    for par in [100., 1e200, 1e308] {
        let s = CbInvestorCrowdingSpec {
            outstanding_par_rmb: par,
            clean_price_100: 200.,
            locked_strategic_holder_share: 0.5,
            own_position_par_rmb: 0.4 * par,
            mutual_fund_share: 0.5,
            stress_fund_redemption_shock: 1.,
            average_daily_turnover_rmb: par,
            ..investor()
        };
        let p = crowding(&s).unwrap();
        close(p.free_float_market_value_rmb, par);
        close(p.own_position_market_value_rmb, 0.8 * par);
        close(p.stress_coholder_fire_sale_rmb, 0.2 * par);
        close(p.days_to_liquidate_own_position, 8.);
        close(
            p.stress_fire_sale_slippage_bps,
            (1. + p.holder_crowding_hhi)
                * 1e4
                * s.daily_return_volatility
                * s.square_root_impact_coeff,
        );
    }
}

#[test]
fn tiny_participation_still_has_square_root_impact() {
    let s = CbInvestorCrowdingSpec {
        outstanding_par_rmb: 1.,
        locked_strategic_holder_share: 0.,
        own_position_par_rmb: 1e-200,
        mutual_fund_share: 0.,
        average_daily_turnover_rmb: 1e200,
        ..investor()
    };
    let p = crowding(&s).unwrap();
    close(
        p.normal_liquidation_slippage_bps,
        1e4 * s.daily_return_volatility * s.square_root_impact_coeff * 1e-200,
    );
}

#[test]
fn correlated_capital_is_homogeneous_through_very_short_duration() {
    for duration in [1e-200, 1e-290, 0.5] {
        let p = capital(
            &CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalSpec {
                fixed_income_modified_duration_years: duration,
                ..insurer()
            },
        )
        .unwrap();
        // Loadings on independent factors are 1% + rho*2% and 2% sqrt(1-rho²).
        let required = 80. * duration * 0.02_f64.hypot(0.02 * 0.75_f64.sqrt());
        close(p.fixed_income_module_minimum_capital_million_yuan, required);
        close(p.diversified_minimum_capital_million_yuan, required);
        close(
            p.solvency_adjusted_return_on_target_capital,
            8. / (1.5 * required),
        );
    }
    let bad = CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalSpec {
        fixed_income_modified_duration_years: f64::from_bits(1),
        ..insurer()
    };
    assert!(capital(&bad).is_err());
}

#[test]
fn a_small_equity_module_still_earns_diversification_relief() {
    for rho in [0., 0.5, 1_f64.next_down(), 1.] {
        let p = capital(
            &CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalSpec {
                fixed_income_modified_duration_years: 1.,
                effective_equity_delta: 1e-30,
                fixed_income_equity_correlation_rho: rho,
                ..insurer()
            },
        )
        .unwrap();
        let benefit = p.cross_module_diversification_benefit_million_yuan;
        if rho == 1. {
            assert_eq!(benefit, 0.);
        } else {
            close(
                benefit,
                p.equity_module_minimum_capital_million_yuan * (1. - rho),
            );
        }
    }
}

#[test]
fn a_small_fund_contributes_its_share_of_a_manager_sell_down() {
    let s = CbMutualFundMandateConcentrationAndLeverageCapSpec {
        fund_nav_yuan: 1.,
        fund_total_gross_assets_yuan: 1.,
        statutory_max_leverage_ratio: 1.4,
        target_cb_holding_market_value_yuan: 1e-200,
        same_issuer_equity_holding_market_value_yuan: 0.,
        single_issuer_nav_cap_ratio: 0.10,
        target_cb_total_issue_market_value_yuan: 2e200,
        manager_complex_aggregate_cb_holding_yuan: 1e200,
        single_manager_issue_cap_ratio: 0.25,
        portfolio_total_equity_and_cb_delta_exposure_yuan: 0.,
        mandate_equity_exposure_cap_ratio: 1.,
        statutory_remediation_trading_days: 5,
    };
    let p = limits(&s).unwrap();
    close(p.binding_forced_cb_sell_down_yuan, 0.5e-200);
    close(p.daily_remediation_liquidation_pace_yuan, 1e-201);
}
