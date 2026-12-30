use ql_ad::{Dual, Dual2};
use ql_models::*;

#[test]
fn signed_clean_surplus_and_zero_cost_of_equity_preserve_the_accounting_identity() {
    let c = Dual::<1>::from_value;
    let spec = OhlsonPenmanLinearInfoDynamicsSpec {
        current_book_value_bt: c(-10.),
        current_earnings_xt: c(4.),
        current_dividends_dt: c(1.),
        other_information_shock_nu: c(0.),
        cost_of_equity_re: Dual::variable(0., 0),
        abnormal_earnings_persistence_omega: c(0.8),
        other_info_persistence_gamma: c(0.3),
    };
    let value = evaluate_ohlson_penman_linear_information_dynamics(&spec);
    assert_eq!(value.prior_clean_surplus_book_value.val, -13.);
    assert_eq!(value.current_abnormal_earnings.val, 4.);
    assert_eq!(value.current_abnormal_earnings.d[0], 13.);
    for price in [
        value.lid_intrinsic_equity_value,
        value.weighted_earnings_book_value,
    ] {
        assert!((price.val - 6.).abs() < 1e-14);
        assert!((price.d[0] + 28.).abs() < 1e-13);
    }
    let zero =
        evaluate_ohlson_penman_linear_information_dynamics(&OhlsonPenmanLinearInfoDynamicsSpec {
            current_book_value_bt: c(0.),
            ..spec
        });
    assert!(zero.implied_price_to_book_ratio.val.is_nan());
    assert!((zero.lid_intrinsic_equity_value.val - 16.).abs() < 1e-14);
}

#[test]
fn cay_kelly_weight_maximizes_log_growth_for_long_and_short_positions() {
    let c = Dual2::<1>::from_value;
    for premium in [-0.04, 0., 0.04] {
        let p = evaluate_lettau_ludvigson_cay_consumption_wealth_forecast(
            &LettauLudvigsonCayForecastSpec {
                log_consumption_c: c(10.),
                log_asset_wealth_a: c(10.),
                log_labor_income_y: c(10.),
                asset_wealth_cointegrating_share_omega: c(0.25),
                unconditional_equity_premium_gamma0: c(premium),
                cay_predictive_slope_beta_cay: c(1.),
                conditional_market_volatility_sigma_m: Dual2::variable(0.2, 0),
            },
        );
        let w = p.kelly_optimal_equity_allocation;
        assert!((premium - 0.2 * 0.2 * w.val).abs() < 1e-16);
        assert!((w.d1[0] + 10. * w.val).abs() < 1e-14);
        assert!((w.d2[0][0] - 150. * w.val).abs() < 1e-12);
    }
}

#[test]
fn news_risk_prices_are_applied_once_to_supplied_signed_covariances() {
    let c = Dual::<2>::from_value;
    for gamma in [1., 1.01, 2.] {
        for persistence in [0.2, 0.8, 0.999] {
            let p = evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(
                &CampbellVuolteenahoBadGoodBetaIcapmSpec {
                    cash_flow_news_covariance_cov_cf: Dual::variable(0.01, 0),
                    discount_rate_news_covariance_cov_dr: Dual::variable(-0.02, 1),
                    market_return_variance_var_m: c(0.04),
                    investor_relative_risk_aversion_gamma: c(gamma),
                    log_linearization_discount_rho: c(0.9),
                    return_forecasting_var_persistence_phi: c(persistence),
                    idiosyncratic_alpha_adjustment_xi: c(0.2),
                },
            );
            assert_eq!(p.total_capm_beta_m.val, -0.25);
            let prem = p.icapm_two_beta_required_risk_premium;
            assert!((prem.val - (gamma * 0.01 - 0.02)).abs() < 2e-18);
            assert_eq!(prem.d, [gamma, 1.]);
            assert!(p.single_beta_capm_value_alpha.val.is_nan());
        }
    }
}

#[test]
fn concentrated_loss_prices_the_same_excess_return_in_both_states() {
    let spec = MankiwShockConcentrationEquityPremiumSdfSpec {
        aggregate_consumption_volatility: 0.015_f64,
        aggregate_recession_drop: 0.091,
        affected_population_fraction: 0.1,
        relative_risk_aversion: 1.,
        recession_equity_sensitivity: 1.,
    };
    let p = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(&spec);
    assert!((p.affected_marginal_utility_wedge - (1. / 0.09 - 1.)).abs() < 2e-14);
    for (premium, mu_bad) in [
        (p.complete_market_equity_premium_pct, 1. / 0.909),
        (p.concentrated_shock_equity_premium_pct, 0.9 + 0.1 / 0.09),
    ] {
        // Euler condition with unit marginal utility in the good state.
        assert!(((premium + 1.5) + mu_bad * (premium - 1.5)).abs() < 4e-15);
    }
    assert!(
        (p.concentrated_shock_equity_premium_pct
            - p.complete_market_equity_premium_pct
            - p.concentration_prudence_surcharge_pct)
            .abs()
            < 2e-16
    );
    let common = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(
        &MankiwShockConcentrationEquityPremiumSdfSpec {
            affected_population_fraction: 1.,
            ..spec
        },
    );
    assert_eq!(common.concentration_prudence_surcharge_pct, 0.);
    let invalid = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(
        &MankiwShockConcentrationEquityPremiumSdfSpec {
            affected_population_fraction: 0.09,
            ..spec
        },
    );
    assert!(invalid.affected_marginal_utility_wedge.is_nan());
}

#[test]
fn tiny_concentration_effect_retains_its_prudence_curvature() {
    let c = Dual2::<1>::from_value;
    for loss in [0., 1e-23] {
        let p = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(
            &MankiwShockConcentrationEquityPremiumSdfSpec {
                aggregate_consumption_volatility: c(0.01),
                aggregate_recession_drop: Dual2::variable(loss, 0),
                affected_population_fraction: c(0.25),
                relative_risk_aversion: c(2.),
                recession_equity_sensitivity: c(1.),
            },
        );
        let premium = p.concentration_prudence_surcharge_pct;
        // The extra price is γ(γ+1)(1/λ−1)δ²/4 times the equity exposure.
        assert!((premium.val - 4.5 * loss * loss).abs() < 1e-60);
        assert!((premium.d1[0] - 9. * loss).abs() < 1e-36);
        assert!((premium.d2[0][0] - 9.).abs() < 1e-14);
    }
}

#[test]
fn dividend_strip_premia_match_the_quarterly_recursion_even_at_repeated_roots() {
    let c = Dual::<1>::from_value;
    let params = |years, phi, rho| LettauWachterDurationSdfConfig {
        value_strip_duration_years: c(6.5),
        growth_strip_duration_years: c(years),
        dividend_growth_volatility: c(0.115),
        risk_price_persistence: c(phi),
        discount_rate_cashflow_correlation: Dual::variable(rho, 0),
    };
    for (phi, rho) in [(0.87, 0.), (0.87, -0.58), (0.91, 0.), (1., 0.)] {
        let equal = evaluate_lettau_wachter_cash_flow_duration_sdf(&params(6.5, phi, rho));
        assert_eq!(equal.value_minus_growth_duration_spread_pct.val, 0.);
        let p = evaluate_lettau_wachter_cash_flow_duration_sdf(&params(22., phi, rho));
        let cfg = params(22., phi, rho);
        let mut bx = c(0.);
        let mut bz = 0.;
        let u = cfg.discount_rate_cashflow_correlation * 0.12;
        let phi_x = phi.powf(0.25);
        for n in 1..=88 {
            let projected = c(0.115 / 2. - bz * 0.0016 * 0.83) + u * bx;
            if n == 26 || n == 88 {
                let premium = if n == 26 {
                    p.short_duration_value_return_pct
                } else {
                    p.long_duration_growth_return_pct
                };
                let expected = projected * 0.625 * 400.;
                assert!((premium.val - expected.val).abs() <= 2e-14 * expected.val.abs().max(1.));
                assert!(
                    (premium.d[0] - expected.d[0]).abs() <= 4e-14 * expected.d[0].abs().max(1.)
                );
            }
            bx = bx * phi_x - projected;
            bz = 1. + bz * 0.91_f64.powf(0.25);
        }
        assert!(p.growth_capm_beta_exaggeration.val.is_nan());
    }
}

#[test]
fn labor_share_prices_only_consumption_covariance() {
    let spec = SantosVeronesiLaborShareSdfConfig {
        labor_income_share: 0.98_f64,
        steady_state_labor_share: 0.5,
        share_mean_reversion: 0.2,
        consumption_volatility: 0.,
        share_volatility: 0.2,
        risk_aversion_gamma: 4.,
        corr_consumption_dividend_share: 0.,
    };
    let p = evaluate_santos_veronesi_labor_income_share_sdf(&spec);
    assert!((p.dividend_consumption_share - 0.02).abs() < 2e-17);
    assert!(p.conditional_equity_volatility_pct > 0.);
    assert_eq!(p.conditional_equity_premium_bps, 0.);
    let p = evaluate_santos_veronesi_labor_income_share_sdf(&SantosVeronesiLaborShareSdfConfig {
        consumption_volatility: 0.015,
        ..spec
    });
    assert!((p.conditional_equity_premium_bps - 9.).abs() < 1e-14);
}

#[test]
fn log_utility_reduces_the_labor_share_price_and_premium_to_the_closed_form() {
    let p = SantosVeronesiLaborShareSdfConfig {
        labor_income_share: 0.8_f64,
        steady_state_labor_share: 0.9,
        share_mean_reversion: 0.1,
        consumption_volatility: 0.02,
        share_volatility: 0.25,
        risk_aversion_gamma: 1.,
        corr_consumption_dividend_share: -0.5,
    }
    .evaluate_with_rates(0.05, 0.02);
    // Santos & Veronesi Eqs. (22), (25). Half of the dividend-share
    // exposure is reflected in the price, giving −0.05 correlated risk.
    assert!((p.cash_flow_duration_multiplier - 2. / 3.).abs() < 1e-15);
    assert!((p.conditional_equity_premium_bps + 6.).abs() < 1e-14);
    assert!((p.conditional_equity_volatility_pct - 0.0084_f64.sqrt() * 100.).abs() < 1e-13);
}

#[test]
fn signed_earnings_yields_remain_available_without_a_positive_multiple() {
    let c = Dual::<1>::from_value;
    for earnings in [-1., 0.] {
        let p = evaluate_campbell_shiller_cape_excess_yield_forecast(
            &CampbellShillerCapeExcessYieldSpec {
                real_equity_index_price_p: c(100.),
                ten_year_real_average_earnings_e10: Dual::variable(earnings, 0),
                historical_mean_log_cape: c(3.),
                annual_valuation_reversion_speed_phi: c(0.065),
                expected_real_earnings_growth_g: c(0.018),
                dividend_payout_ratio_d: c(0.45),
                ten_year_real_bond_yield_y10: c(0.02),
            },
        );
        assert_eq!(
            p.cyclically_adjusted_earnings_yield_caey.val,
            earnings / 100.
        );
        assert_eq!(p.shiller_excess_cape_yield_ecy.val, earnings / 100. - 0.02);
        assert_eq!(p.shiller_excess_cape_yield_ecy.d[0], 0.01);
        assert!(p.cyclically_adjusted_pe_cape.val.is_nan());
        assert!(p.valuation_reversion_annual_drag.val.is_nan());
    }
}

#[test]
fn the_limit_of_the_uninsured_share_curvature_survives_an_active_risk_aversion() {
    let c = Dual2::<2>::from_value;
    let share = 1.0_f64.next_down();
    let loss = share.next_down();
    let q = evaluate_mankiw_idiosyncratic_shock_concentration_equity_premium_sdf(
        &MankiwShockConcentrationEquityPremiumSdfSpec {
            aggregate_consumption_volatility: c(0.01),
            aggregate_recession_drop: c(loss),
            affected_population_fraction: Dual2::variable(share, 0),
            relative_risk_aversion: Dual2::variable(1., 1),
            recession_equity_sensitivity: c(1.),
        },
    );
    // With log utility the premium is λδ/[2(λ−δ)+λδ].
    let den = 2. * (share - loss) + share * loss;
    let expected = 4. * loss * loss * (2. + loss) / den.powi(3);
    assert!((q.concentration_prudence_surcharge_pct.d2[0][0] - expected).abs() < 4e-14);
}

#[test]
fn the_capm_comparison_uses_the_supplied_market_premium() {
    let report = evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(
        &CampbellVuolteenahoBadGoodBetaIcapmSpec {
            cash_flow_news_covariance_cov_cf: 0.01_f64,
            discount_rate_news_covariance_cov_dr: 0.02,
            market_return_variance_var_m: 0.04,
            investor_relative_risk_aversion_gamma: 2.,
            log_linearization_discount_rho: 0.9,
            return_forecasting_var_persistence_phi: 0.8,
            idiosyncratic_alpha_adjustment_xi: 0.,
        },
    );
    assert!((report.capm_alpha(0.06) + 0.005).abs() < 1e-17);
}

#[test]
fn conditional_ccapm_requires_a_signed_consumption_correlation() {
    let c = Dual::<1>::from_value;
    let s = LettauLudvigsonCayConditionalRiskPremiumSpec {
        log_consumption_c: c(1.),
        log_asset_wealth_a: c(0.),
        log_labor_income_y: c(0.),
        asset_wealth_cointegration_share_omega: c(0.25),
        baseline_risk_aversion_gamma0: c(3.),
        cay_conditioning_sensitivity_gamma1: c(2.),
        consumption_volatility_sigma_c: c(0.02),
        equity_return_volatility_sigma_m: Dual::variable(0.1, 0),
    };
    let partial = evaluate_lettau_ludvigson_cay_conditional_equity_premium(&s);
    assert_eq!(partial.conditional_effective_risk_aversion.val, 5.);
    assert!(partial.conditional_equity_risk_premium.val.is_nan());
    let full = s.try_with_consumption_market_correlation(c(-0.4)).unwrap();
    assert!((full.conditional_sharpe_ratio.val + 0.04).abs() < 2e-17);
    assert_eq!(full.conditional_sharpe_ratio.d[0], 0.);
    assert!((full.conditional_equity_risk_premium.val + 0.004).abs() < 3e-18);
    assert_eq!(
        full.conditional_equity_risk_premium.d[0],
        full.conditional_sharpe_ratio.val
    );
    assert!(s.try_with_consumption_market_correlation(c(-1.01)).is_err());
    let flat = LettauLudvigsonCayConditionalRiskPremiumSpec {
        consumption_volatility_sigma_c: c(0.),
        ..s
    };
    assert_eq!(
        evaluate_lettau_ludvigson_cay_conditional_equity_premium(&flat)
            .conditional_equity_risk_premium
            .val,
        0.
    );
}

#[test]
fn joint_stock_bond_pricing_distinguishes_cashflow_signals_from_risk_prices() {
    let s = KoijenLustigVanNieuwerburghCyclicalSdfConfig {
        cochrane_piazzesi_bond_factor: -0.02_f64,
        nominal_yield_level_factor: 0.,
        value_cyclical_cashflow_beta: 2.,
        macro_business_cycle_risk_price: 0.5,
        stock_bond_nominal_correlation: -0.25,
    };
    let unknown = evaluate_koijen_lustig_van_nieuwerburgh_bond_stock_cyclical_sdf(&s);
    assert!(
        unknown.cyclical_value_premium_pct.is_nan() && unknown.long_bond_term_premium_pct.is_nan()
    );
    assert_eq!(s.try_cyclical_cashflow_contribution_pct().unwrap(), -4.);
    let p = s
        .try_with_news_covariances(0.3, -0.2, [0.01, 0.02, -0.003], [-0.02, 0.04, 0.05], 0.2)
        .unwrap();
    assert!((p.cyclical_value_premium_pct + 0.25).abs() < 1e-14);
    assert!((p.long_bond_term_premium_pct - 1.10).abs() < 1e-14);
    assert!((p.joint_sdf_maximum_sharpe_ratio.powi(2) - 0.04_f64.exp_m1()).abs() < 2e-16);
    assert!(p.cross_market_timing_sharpe_uplift_pct.is_nan());
    assert!(
        s.try_with_news_covariances(0.3, -0.2, [0.; 3], [0.; 3], -0.1)
            .is_err()
    );
}

#[test]
fn cash_flow_habit_moments_reduce_to_log_utility_and_aggregate_wealth() {
    let s = MenzlySantosVeronesiSdfConfig {
        asset_cash_flow_share: 0.08_f64,
        long_run_cash_flow_share: 0.04,
        share_mean_reversion_speed: 0.08,
        inverse_surplus_consumption_y: 1.,
        consumption_growth_volatility: 0.02,
        cash_flow_consumption_beta: 1.5,
    };
    let p = evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf(&s);
    // Proposition 4. With discount 4%, φ/r × s̄/s = 1.
    assert!((p.equilibrium_price_dividend_ratio - 2. / 0.12).abs() < 5e-15);
    assert!((p.conditional_expected_return_bps - 7.).abs() < 1e-14);
    assert_eq!(p.conditional_sdf_beta, 1.75);

    let aggregate = MenzlySantosVeronesiSdfConfig {
        asset_cash_flow_share: 1.,
        long_run_cash_flow_share: 1.,
        cash_flow_consumption_beta: 0.,
        inverse_surplus_consumption_y: 34.,
        consumption_growth_volatility: 0.01,
        ..s
    };
    let a = evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf(&aggregate);
    // Proposition 1, Eqs. (17)–(19), evaluated at mean inverse surplus.
    let load = 79.39 * (1. - 20. / 34.);
    assert!((a.equilibrium_price_dividend_ratio - 25.).abs() < 1e-13);
    assert!((a.conditional_expected_return_bps - (1. + load) * (1. + 0.8 * load)).abs() < 1e-12);
    let alternative = MenzlySantosVeronesiSdfConfig {
        inverse_surplus_consumption_y: 6.5,
        ..s
    };
    let missing = evaluate_menzly_santos_veronesi_cash_flow_share_predictability_sdf(&alternative);
    assert!(missing.equilibrium_price_dividend_ratio.is_nan());
    assert!((missing.share_mean_reversion_multiplier - 2. / 3.).abs() < 1e-15);
    assert!(alternative.try_with_habit(&Default::default()).is_err());
    let habit = MenzlySantosVeronesiHabit {
        inverse_surplus_floor: 5.,
        inverse_surplus_mean: 6.5,
        habit_sensitivity: 2.,
        ..Default::default()
    };
    assert!(
        alternative
            .try_with_habit(&habit)
            .unwrap()
            .conditional_expected_return_bps
            .is_finite()
    );
}

#[test]
fn shares_technology_and_income_are_identifiable_before_solving_household_policies() {
    let g = GuvenenLimitedParticipationConfig {
        stockholder_consumption_share: 0.32_f64,
        stockholder_eis: 0.5,
        non_stockholder_eis: 0.12,
        stockholder_risk_aversion: 6.,
        aggregate_output_volatility: 0.022,
    };
    let k = KrusellSmithHeterogeneityConfig {
        aggregate_capital_output_ratio: 12.4_f64,
        constrained_household_share: 0.22,
        idiosyncratic_income_volatility: 0.14,
        aggregate_tfp_volatility: 0.018,
        risk_aversion_gamma: 4.5,
    };
    let c = CampbellMankiwRuleOfThumbConfig {
        rule_of_thumb_income_share_lambda: 0.01_f64,
        expected_income_growth: 0.022,
        optimizer_intertemporal_elasticity: 0.45,
        disposable_income_volatility: 0.,
        optimizer_risk_aversion_gamma: 6.5,
    };
    let guv = evaluate_guvenen_limited_stock_market_participation_sdf(&g);
    let ks = evaluate_krusell_smith_wealth_heterogeneity_precautionary_sdf(&k);
    let cm = evaluate_campbell_mankiw_rule_of_thumb_consumption_sdf(&c);
    assert!(guv.limited_participation_equity_premium_bps.is_nan());
    assert!(ks.heterogeneous_wealth_equity_premium_bps.is_nan());
    assert!(cm.campbell_mankiw_equity_premium_bps.is_nan());
    assert!((g.try_consumption_weighted_eis().unwrap() - 0.2416).abs() < 1e-15);
    assert!(
        (k.try_net_capital_rental_rate_bps(0.36, 0.025).unwrap() - 40.32258064516129).abs() < 1e-13
    );
    assert!(k.try_net_capital_rental_rate_bps(0.36, 1.1).is_err());
    assert_eq!(cm.excess_income_sensitivity_beta, 0.01);
    let moments = AnnualSdfReturnMoments {
        mean_discount_factor: 0.95,
        discount_factor_volatility: 0.15,
        equity_return_volatility: 0.2,
        discount_factor_return_correlation: -1.,
    };
    let guv = GuvenenLimitedParticipationReport::try_from_moments(0.022, &moments).unwrap();
    let ks = KrusellSmithHeterogeneityReport::try_from_moments(&moments, 600., 0.4, 0.25).unwrap();
    let cm = c.try_with_optimizer_moments(0.015, &moments).unwrap();
    assert_eq!(ks.mpc_heterogeneity_multiplier, 1.6);
    assert_eq!(
        ks.precautionary_rate_depression_bps,
        600. - ks.equilibrium_real_rate_bps
    );
    assert_eq!(
        ks.heterogeneous_wealth_equity_premium_bps,
        guv.limited_participation_equity_premium_bps
    );
    assert_eq!(
        cm.campbell_mankiw_equity_premium_bps,
        ks.heterogeneous_wealth_equity_premium_bps
    );
    // Two equally likely states with discount factors 0.8 and 1.1.
    let gross = 1.
        + (cm.equilibrium_real_interest_rate_bps + cm.campbell_mankiw_equity_premium_bps) / 10_000.;
    assert!((0.5 * (0.8 * (gross + 0.2) + 1.1 * (gross - 0.2)) - 1.).abs() < 1e-15);
    assert!(
        c.try_with_optimizer_moments(
            0.015,
            &AnnualSdfReturnMoments {
                mean_discount_factor: 0.,
                ..moments
            }
        )
        .is_err()
    );
}

#[test]
fn countercyclical_wedges_keep_their_sign_and_the_two_premia_share_log_units() {
    let s = StoreslettenTelmerYaronOlgConfig {
        aggregate_consumption_volatility: 0.02_f64,
        expansion_idiosyncratic_volatility: 0.21,
        recession_idiosyncratic_volatility: 0.12,
        income_shock_persistence_rho: 0.94,
        risk_aversion_gamma: 2.,
    };
    let p = evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(&s);
    assert_eq!(p.representative_agent_premium_bps, 8.);
    assert!((p.countercyclical_idiosyncratic_variance_wedge + 0.0297).abs() < 1e-15);
    assert!(p.sty_equilibrium_equity_premium_bps.is_nan());
    let moments = AnnualSdfReturnMoments {
        mean_discount_factor: 0.95,
        discount_factor_volatility: 0.15,
        equity_return_volatility: 0.2,
        discount_factor_return_correlation: -1.,
    };
    let full = s.try_with_equilibrium_moments(&moments).unwrap();
    assert!((full.sty_equilibrium_equity_premium_bps - 10_000. * 0.03_f64.ln_1p()).abs() < 1e-13);
    assert_eq!(
        full.olg_idiosyncratic_risk_amplification_bps,
        full.sty_equilibrium_equity_premium_bps - 8.
    );
}

#[test]
fn signed_stockholder_covariance_and_aggregate_correlation_are_separate_estimates() {
    let s = MankiwZeldesStockholderConfig {
        aggregate_consumption_volatility: 0.021_f64,
        stockholder_volatility_multiplier: 0.031 / 0.021,
        stockholder_return_correlation: -0.319,
        equity_market_volatility: 0.145,
        stockholder_risk_aversion: 2.,
    };
    let p = evaluate_mankiw_zeldes_stockholder_consumption_segmentation_sdf(&s);
    assert!(p.aggregate_ccapm_equity_premium_bps.is_nan());
    assert!(p.segmentation_amplification_ratio.is_nan());
    assert!((p.stockholder_return_covariance + 0.031 * 0.145 * 0.319).abs() < 1e-18);
    let a = s.try_with_aggregate_correlation(0.26).unwrap();
    assert!((a.aggregate_ccapm_equity_premium_bps - 15.834).abs() < 1e-13);
    assert!((a.segmentation_amplification_ratio + 0.031 * 0.319 / (0.021 * 0.26)).abs() < 1e-14);
    let zero = s.try_with_aggregate_correlation(0.).unwrap();
    assert_eq!(zero.aggregate_ccapm_equity_premium_bps, 0.);
    assert!(zero.segmentation_amplification_ratio.is_nan());
    assert!(s.try_with_aggregate_correlation(f64::NAN).is_err());
}

#[test]
fn thin_share_curvature_survives_the_inverse_share_in_price_dividend() {
    let c = Dual2::<1>::from_value;
    let cfg = MenzlySantosVeronesiSdfConfig {
        asset_cash_flow_share: Dual2::variable(0.0001, 0),
        long_run_cash_flow_share: c(0.055),
        share_mean_reversion_speed: c(0.18),
        inverse_surplus_consumption_y: c(21.),
        consumption_growth_volatility: c(0.01),
        cash_flow_consumption_beta: c(1.4),
    };
    let p = cfg.try_with_habit(&Default::default()).unwrap();
    // Independent high-precision solution of the discounted (Y, Ys, s) moments.
    assert!((p.conditional_expected_return_bps.d2[0][0] - 2.1636939915521696).abs() < 2e-12);
}

#[test]
fn rejected_pricing_moments_restore_the_callers_active_tape() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let [m, beta] = TapeScope::with_active(|t| [t.input(0.95), t.input(2.)]);
    let seed = m * beta;
    let before = TapeScope::with_active(|t| t.len());
    let moments = AnnualSdfReturnMoments {
        mean_discount_factor: m,
        discount_factor_volatility: c(0.15),
        equity_return_volatility: c(0.2),
        discount_factor_return_correlation: c(-1.),
    };
    // This fails only after rates and the premium have been evaluated.
    let late = KrusellSmithHeterogeneityReport::try_from_moments(&moments, c(600.), c(0.4), c(0.));
    assert!(matches!(late, Err(ModelsError::InvalidInput(_))));
    assert_eq!(before, TapeScope::with_active(|t| t.len()));

    // Finite inputs can still overflow when reporting a percentage.
    let cfg = KoijenLustigVanNieuwerburghCyclicalSdfConfig {
        cochrane_piazzesi_bond_factor: c(1e307),
        nominal_yield_level_factor: c(0.),
        value_cyclical_cashflow_beta: beta,
        macro_business_cycle_risk_price: c(1.),
        stock_bond_nominal_correlation: c(0.),
    };
    assert!(matches!(
        cfg.try_cyclical_cashflow_contribution_pct(),
        Err(ModelsError::InvalidInput(_))
    ));
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    let msv = MenzlySantosVeronesiSdfConfig {
        asset_cash_flow_share: m,
        long_run_cash_flow_share: c(0.055),
        share_mean_reversion_speed: c(0.18),
        inverse_surplus_consumption_y: c(6.5),
        consumption_growth_volatility: c(0.01),
        cash_flow_consumption_beta: beta,
    };
    assert!(msv.try_with_habit(&Default::default()).is_err());
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    assert_eq!(TapeScope::gradient_from(seed).gradient(m), 2.);
    let p = GuvenenLimitedParticipationReport::try_from_moments(c(0.022), &moments).unwrap();
    let rate = TapeScope::gradient_from(p.equilibrium_risk_free_rate_bps);
    assert!((rate.gradient(m) + 10_000. / 0.95_f64.powi(2)).abs() < 1e-10);
}

#[test]
fn nonfinite_derivative_lanes_are_invalid_even_when_a_loading_is_zero() {
    let c = Dual::<1>::from_value;
    let s = KoijenLustigVanNieuwerburghCyclicalSdfConfig {
        cochrane_piazzesi_bond_factor: Dual {
            val: 0.03,
            d: [f64::NAN],
        },
        nominal_yield_level_factor: c(0.),
        value_cyclical_cashflow_beta: c(0.),
        macro_business_cycle_risk_price: c(1.),
        stock_bond_nominal_correlation: c(0.),
    };
    assert!(matches!(
        s.try_cyclical_cashflow_contribution_pct(),
        Err(ModelsError::InvalidInput(_))
    ));
}
