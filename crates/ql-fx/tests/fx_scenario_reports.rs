use ql_ad::{Dual, Real};
use ql_fx::*;

fn close(x: f64, expected: f64, tol: f64) {
    assert!((x - expected).abs() <= tol, "{x:?} vs {expected:?}");
}

#[test]
fn habit_log_excess_is_half_the_sdf_variance_difference() {
    let c = Dual::<1>::from_f64;
    let input = VerdelhanHabitExchangeRateSpec {
        domestic_surplus_consumption_ratio_sd: Dual::variable(0.048, 0),
        foreign_surplus_consumption_ratio_sf: c(0.068),
        steady_state_surplus_ratio_sbar: c(0.058),
        utility_curvature_gamma: c(2.2),
        consumption_volatility_sigma_c: c(0.015),
        international_trade_cost_wedge_tau: c(0.),
    };
    let price = evaluate_verdelhan_external_habit_fx_forward_premium;
    let p = price(&input);
    let scale = (2.2_f64 * 0.015 / 0.058).powi(2);
    let sdf = |s: f64| scale * (1. - 2. * (s / 0.058).ln()).max(0.058_f64.powi(2));
    close(
        p.expected_habit_fx_excess_return_bps.val,
        5000. * (sdf(0.048) - sdf(0.068)),
        1e-12,
    );
    close(
        p.expected_habit_fx_excess_return_bps.d[0],
        -10000. * scale / 0.048,
        3e-11,
    );
    let mut s = input;
    s.foreign_surplus_consumption_ratio_sf = c(0.11);
    close(
        price(&s).expected_habit_fx_excess_return_bps.val,
        5000. * (sdf(0.048) - sdf(0.11)),
        1e-12,
    );
    s.consumption_volatility_sigma_c = c(0.);
    assert_eq!(price(&s).expected_habit_fx_excess_return_bps.val, 0.);
}

#[test]
fn shipping_exposure_and_precautionary_saving_have_zero_risk_limits() {
    let mut s = ReadyRoussanovWardCommodityFxSpec {
        commodity_export_specialization: 0.,
        shipping_capacity_utilization: 0.,
        risk_aversion_gamma: 3.,
        global_productivity_vol: 0.03,
        commodity_supply_vol: 0.04,
    };
    let price = evaluate_ready_roussanov_ward_commodity_importer_exporter_fx;
    let p = price(&s);
    assert_eq!(p.terms_of_trade_fx_beta, 0.);
    assert_eq!(p.commodity_currency_carry_premium_bps, 0.);
    s.commodity_export_specialization = 1.;
    s.global_productivity_vol = 0.;
    s.commodity_supply_vol = 0.;
    let p = price(&s);
    assert_eq!(p.real_interest_rate_differential_bps, 0.);
    assert_eq!(p.safe_haven_precautionary_discount_bps, 0.);
}

#[test]
fn level_premium_sums_the_reported_annual_forward_path() {
    let term = |k: f64| {
        evaluate_engel_interest_rate_fx_level_risk_premium_reversal(
            &EngelFxLevelRiskPremiumReversalSpec {
                real_rate_differential_bps: 170.,
                short_run_liquidity_shock: 0.42,
                rate_differential_persistence: 0.84,
                reversal_decay_speed: 0.3,
                horizon_years: k,
            },
        )
    };
    let p = term(0.);
    close(
        p.horizon_k_forward_risk_premium_bps,
        p.short_run_fx_risk_premium_bps,
        1e-13,
    );
    let sum = (0..200)
        .map(|k| term(k as f64).horizon_k_forward_risk_premium_bps)
        .sum::<f64>();
    close(p.infinite_horizon_cumulative_rp_bps, sum, 2e-12);
    close(p.real_fx_level_excess_strength_bps, -sum, 2e-12);
}

#[test]
fn regime_probabilities_keep_deflation_zero_spread_and_signed_loadings() {
    let p = evaluate_bansal_dahlquist_state_dependent_uip_asymmetry(
        &BansalDahlquistStateDependentUipSpec {
            nominal_rate_differential_bps: -75.,
            foreign_inflation_rate: -0.01,
            institutional_development_score: 0.5,
            global_dollar_volatility: 0.,
            sovereign_risk_spread_bps: 0.,
        },
    );
    let w = 1. / (1. + (-1.26_f64).exp());
    close(p.developed_anomaly_regime_weight, w, 2e-15);
    close(
        p.expected_fx_depreciation_bps + p.expected_currency_excess_return_bps,
        -75.,
        2e-14,
    );
    let p = evaluate_christiansen_ranaldo_soderlind_regime_fx_carry_beta(
        &ChristiansenRanaldoSoderlindCarrySpec {
            tranquil_equity_beta: 0.3,
            crisis_equity_beta_increment: -0.5,
            fx_volatility_regime_gap: 0.,
            transition_steepness: 15.,
            equity_risk_premium: -0.04,
        },
    );
    assert_eq!(p.logistic_turbulence_weight, 0.5);
    close(p.state_dependent_equity_beta, 0.05, 1e-16);
    close(
        p.regime_conditional_carry_premium_bps,
        10000. * (-0.002 - 0.025 * p.state_dependent_bond_beta),
        1e-13,
    );
}

#[test]
fn external_imbalance_and_currency_bias_allow_zero_exposure() {
    let p = evaluate_della_corte_riddiough_sarno_global_imbalance_fx(
        &DellaCorteRiddioughSarnoGlobalImbalanceConfig {
            net_foreign_debt_to_gdp: 0.,
            foreign_currency_liability_share: 0.,
            intermediary_risk_aversion_gamma: 1.35,
            interest_rate_differential_bps: 0.,
            global_funding_illiquidity_shock: 0.30,
        },
    );
    assert_eq!(p.external_imbalance_vulnerability, 0.);
    assert_eq!(p.global_imbalance_fx_premium_bps, 0.);
    let p = evaluate_maggiori_neiman_schreger_currency_capital_allocation(
        &MaggioriNeimanSchregerCurrencyAllocSpec {
            investor_home_currency_bias: 0.,
            issuer_fx_hedging_cost_bps: 0.,
            global_dollar_portfolio_share: 0.,
            firm_international_size_factor: 1.,
            local_currency_yield_spread_bps: -70.,
        },
    );
    assert_eq!(p.currency_denomination_yield_wedge_bps, 0.);
    assert_eq!(p.foreign_investor_allocation_share, 0.);
    assert_eq!(p.dollar_international_financing_discount_bps, 0.);
}

#[test]
fn no_liquidity_shock_keeps_signed_carry_and_only_actual_costs() {
    let price = |carry, cost| {
        evaluate_mancini_ranaldo_wrampelmeyer_fx_illiquidity_carry(
            &ManciniRanaldoWrampelmeyerFxLiquiditySpec {
                interest_rate_carry_bps: carry,
                systematic_fx_illiquidity_bps: 0.,
                currency_illiquidity_beta_spread: 1.45,
                effective_bid_ask_cost_bps: cost,
                liquidity_risk_price_gamma: 2.2,
            },
        )
    };
    let p = price(-75., 0.);
    assert_eq!(p.fx_illiquidity_risk_premium_bps, 0.);
    assert_eq!(p.illiquidity_spiral_drawdown_bps, 0.);
    assert_eq!(p.net_liquidity_adjusted_carry_bps, -75.);
    assert_eq!(price(0., 2.).net_liquidity_adjusted_carry_bps, -8.);
    assert!(price(0., 0.).illiquidity_premium_share_of_carry.is_nan());
}

#[test]
fn effective_round_trip_cost_is_charged_on_turnover() {
    let price = |turn, cost| {
        evaluate_menkhoff_sarno_schmeling_schrimpf_fx_momentum_limits(
            &MenkhoffSarnoSchmelingSchrimpfFxMomentumSpec {
                formation_period_excess_return: 0.085,
                idiosyncratic_fx_volatility: 0.11,
                effective_transaction_cost_bps: cost,
                country_convertibility_risk: 1.35,
                monthly_turnover_fraction: turn,
            },
        )
    };
    for (turn, cost) in [(0., 18.), (0.32, 0.), (0.32, 18.)] {
        let p = price(turn, cost);
        let drag = 12. * turn * cost;
        close(p.annualized_transaction_cost_drag_bps, drag, 1e-13);
        close(
            p.net_fx_momentum_return_bps,
            p.gross_fx_momentum_return_bps - drag,
            1e-13,
        );
    }
}

#[test]
fn full_rebalancing_eliminates_inactivity_wedge_and_overshoot() {
    let p = evaluate_bacchetta_van_wincoop_infrequent_fx_portfolio(
        &BacchettaVanWincoopInfrequentFxSpec {
            interest_rate_differential_bps: 180.,
            active_rebalancing_investor_share: 1.,
            rate_differential_persistence_rho: 0.84,
            fx_risk_aversion_variance_product: 0.36,
            passive_portfolio_drift_factor: 0.48,
        },
    );
    assert_eq!(p.implied_fama_uip_slope_beta, 1.);
    assert_eq!(p.delayed_overshooting_amplification, 1.);
    assert_eq!(p.expected_currency_excess_return_bps, 0.);
    assert_eq!(p.infrequent_rebalancing_premium_bps, 0.);
}

#[test]
fn trade_and_valuation_shares_exhaust_the_imbalance() {
    let terms = |mu, gamma, trade| {
        evaluate_gourinchas_rey_external_valuation_fx(&GourinchasReyExternalAdjustmentSpec {
            cyclical_external_imbalance_nxa: -0.045,
            gross_external_asset_weight: mu,
            fx_valuation_pass_through: gamma,
            trade_channel_adjustment_speed: trade,
            exorbitant_privilege_return_wedge: 0.028,
        })
    };
    for mu in [2.85, -2.85] {
        let p = terms(mu, 0.62, 0.24);
        close(
            p.trade_channel_contribution_pct + 100. * p.valuation_channel_adjustment_share,
            100.,
            2e-14,
        );
    }
    assert_eq!(terms(2.85, 0., 0.24).trade_channel_contribution_pct, 100.);
    assert_eq!(terms(2.85, 0.62, 0.).trade_channel_contribution_pct, 0.);
    assert!(
        terms(2.85, 0., 0.)
            .valuation_channel_adjustment_share
            .is_nan()
    );
}

#[test]
fn no_disaster_or_no_exposure_has_no_crash_premium() {
    let price = |p, b| {
        evaluate_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash(
            &FarhiFraibergerGabaixFxCrashSpec {
                interest_rate_carry_differential: 0.,
                risk_reversal_25d_skew: 0.,
                atm_gaussian_volatility: 0.,
                global_disaster_probability: p,
                disaster_depreciation_exposure: b,
            },
        )
    };
    for (p, b) in [(0., 0.22), (0.035, 0.)] {
        let q = price(p, b);
        assert_eq!(q.disaster_crash_risk_premium_pct, 0.);
        assert_eq!(q.gaussian_diffusive_premium_pct, 0.);
        assert!(q.disaster_share_of_carry_return.is_nan());
    }
    let small = price(0.01, 1e-20);
    close(small.disaster_crash_risk_premium_pct, 2.2e-20, 1e-35);
}

#[test]
fn a_signed_policy_order_moves_the_market_symmetrically() {
    let price = |size| {
        evaluate_pasquariello_central_bank_intervention_microstructure_fx(
            &PasquarielloCentralBankFxSpec {
                intervention_order_size: size,
                policy_signal_precision: 0.65,
                competing_informed_dealers: 8.,
                liquidity_flow_volatility: 2.2,
                dealer_inventory_aversion: 0.18,
            },
        )
    };
    let base = price(0.);
    assert_eq!(base.transitory_spread_widening_bps, 0.);
    assert_eq!(base.total_intervention_fx_move_bps, 0.);
    let (a, b) = (price(1.5), price(-1.5));
    assert_eq!(
        a.transitory_spread_widening_bps,
        b.transitory_spread_widening_bps
    );
    assert_eq!(
        a.total_intervention_fx_move_bps,
        -b.total_intervention_fx_move_bps
    );
    assert!(price(1e-10).transitory_spread_widening_bps > 0.);
}

#[test]
fn harch_forecasts_reproduce_annualized_window_means() {
    let price = |x, c| {
        evaluate_muller_dacorogna_harch_multi_horizon_fx_volatility(&MullerDacorognaHarchFxSpec {
            intraday_dealer_return_sq: x,
            medium_horizon_return_sq: x,
            coarse_macro_return_sq: x,
            coarse_to_fine_transmission: c,
            baseline_fx_variance: 0.,
        })
    };
    let p = price(0., 0.);
    assert_eq!(p.harch_conditional_variance, 0.);
    assert_eq!(p.harch_annualized_volatility, 0.);
    assert!(p.coarse_to_fine_asymmetry_ratio.is_nan());
    for x in [2.52e-9, 0.0252] {
        let p = price(x, 0.46);
        close(p.harch_conditional_variance, 0.92 * x, x * 1e-15);
        close(p.harch_annualized_volatility, (0.92 * x).sqrt(), 1e-15);
        close(p.heterogeneous_persistence_score, 0.92, 1e-15);
        close(p.coarse_to_fine_asymmetry_ratio, 0.46 / 0.18, 1e-15);
    }
}

#[test]
fn zero_crowding_leaves_signed_carry_and_no_stress_cost_surge() {
    let p = evaluate_melvin_taylor_fx_crisis_liquidity_carry_drawdown(&MelvinTaylorFxCrisisSpec {
        carry_rate_differential: -0.015,
        fx_volatility_shock: 0.16,
        funding_liquidity_stress: 0.,
        carry_crowding_intensity: 0.,
    });
    assert_eq!(p.transaction_cost_surge_multiplier, 1.);
    assert_eq!(p.carry_unwind_drawdown_pct, 0.);
    assert_eq!(p.crisis_adjusted_carry_return, -0.015);
}

#[test]
fn a_single_signal_snapshot_does_not_identify_forecast_accuracy() {
    let p = evaluate_sarno_valente_time_varying_fundamentals_fx_selection(
        &SarnoValenteEvolvingFxSpec {
            monetary_ppp_signal: 0.,
            taylor_rule_rate_signal: 0.,
            net_foreign_asset_signal: 0.,
            regime_instability_intensity: 0.,
        },
    );
    assert_eq!(p.dynamic_taylor_model_weight, 0.5);
    assert_eq!(p.dynamic_selected_fx_forecast, 0.);
    assert!(p.static_model_overfitting_penalty_pct.is_nan());
    assert!(p.clark_west_predictive_score.is_nan());
}

#[test]
fn pure_flow_news_reverses_and_zero_impact_ignores_flow() {
    let price = |lam| {
        evaluate_froot_ramadorai_institutional_cross_border_fx_flow(
            &FrootRamadoraiInstitutionalFxFlowSpec {
                standardized_institutional_flow: 1.45,
                real_interest_rate_differential_shock: 0.,
                flow_price_pressure_lambda_bps: lam,
                expected_return_decay_speed: 0.38,
            },
        )
    };
    assert_eq!(price(0.).short_horizon_flow_appreciation_bps, 0.);
    let p = price(42.);
    assert_eq!(p.long_horizon_post_reversal_return_bps, 0.);
    assert_eq!(
        p.transitory_expected_return_news_bps,
        -p.short_horizon_flow_appreciation_bps
    );
}

#[test]
fn a_hard_peg_eliminates_currency_variation_but_preserves_fundamentals() {
    let price = |tf, peg| {
        evaluate_flood_rose_virtual_fundamentals_exchange_rate_regime(
            &FloodRoseVirtualFundamentalsFxSpec {
                traditional_fundamental_volatility: tf,
                money_demand_interest_elasticity: 0.50,
                floating_regime_portfolio_shift_vol: 0.115,
                peg_commitment_intensity: peg,
                interest_differential_volatility: 0.018,
            },
        )
    };
    let p = price(0.032, 1.);
    assert_eq!(p.traditional_macro_fundamental_volatility, 0.032);
    assert_eq!(p.realized_regime_fx_volatility, 0.);
    assert_eq!(p.virtual_fundamental_volatility, 0.009);
    let p = price(0., 0.);
    assert_eq!(p.realized_regime_fx_volatility, 0.115);
    assert!(p.exchange_rate_disconnect_ratio.is_nan());
}

#[test]
fn foreign_return_and_value_news_use_foreign_less_home_carry() {
    let p = evaluate_engel_interest_rate_fx_level_risk_premium_reversal(
        &EngelFxLevelRiskPremiumReversalSpec {
            real_rate_differential_bps: 100.,
            short_run_liquidity_shock: 0.,
            rate_differential_persistence: 0.84,
            reversal_decay_speed: 0.3,
            horizon_years: 0.,
        },
    );
    assert_eq!(p.short_run_fx_risk_premium_bps, -65.);
    let p = evaluate_froot_ramadorai_institutional_cross_border_fx_flow(
        &FrootRamadoraiInstitutionalFxFlowSpec {
            standardized_institutional_flow: 0.,
            real_interest_rate_differential_shock: 0.01,
            flow_price_pressure_lambda_bps: 42.,
            expected_return_decay_speed: 0.35,
        },
    );
    // The scenario sums foreign rate news with cumulative multiplier 1/(0.15+0.35).
    assert_eq!(p.permanent_intrinsic_value_news_bps, -200.);
    assert_eq!(p.long_horizon_post_reversal_return_bps, -200.);
}

#[test]
fn invalid_surplus_and_option_quotes_cannot_become_finite_cash() {
    let v = evaluate_verdelhan_external_habit_fx_forward_premium(&VerdelhanHabitExchangeRateSpec {
        domestic_surplus_consumption_ratio_sd: 0.,
        foreign_surplus_consumption_ratio_sf: 0.06,
        steady_state_surplus_ratio_sbar: 0.05,
        utility_curvature_gamma: 2.,
        consumption_volatility_sigma_c: 0.02,
        international_trade_cost_wedge_tau: 0.3,
    });
    let q = evaluate_farhi_fraiberger_gabaix_ranciere_verdelhan_fx_crash(
        &FarhiFraibergerGabaixFxCrashSpec {
            interest_rate_carry_differential: 0.02,
            risk_reversal_25d_skew: f64::NAN,
            atm_gaussian_volatility: 0.1,
            global_disaster_probability: 0.02,
            disaster_depreciation_exposure: 0.1,
        },
    );
    assert!(v.expected_habit_fx_excess_return_bps.is_nan());
    assert!(q.crash_hedged_carry_return_pct.is_nan());
}
