use ql_ad::{Dual, Dual2, Real};
use ql_models::*;

#[test]
fn penman_reports_agree_with_signed_net_debt_and_direct_earnings() {
    type D = Dual<1>;
    let c = D::from_value;
    for (debt, scale, eps) in [
        (-100., 1., -1.),
        (0., 1., 0.),
        (120., 1., 1.),
        (-100., 1e-20, 1e-16),
        (-100., 1e20, 1e-10),
    ] {
        let nfo = D::variable(debt, 0) * scale;
        let a =
            evaluate_penman_reoi_and_ohlson_juettner_aeg_valuation(&PenmanReoiOhlsonJuettnerSpec {
                net_operating_assets_0: c(500. * scale),
                net_financial_obligations_0: nfo,
                operating_income_after_tax_1: c(72. * scale),
                operating_income_after_tax_2: c(74.16 * scale),
                net_financial_expense_after_tax_1: nfo * 0.04,
                wacc: c(0.09),
                terminal_reoi_growth: c(0.03),
                current_share_price: c(40. * scale),
                forward_eps_1: D::variable(eps, 0) * scale,
                forward_eps_2: c(2. * scale),
                forward_dps_1: c(0.),
                perpetual_aeg_growth: c(0.02),
            });
        let b = evaluate_penman_nissim_dupont_and_reoi_valuation(
            &PenmanNissimDuPontReoiValuationSpec {
                net_operating_assets_0: c(500. * scale),
                net_financial_obligations_0: nfo,
                sales_revenue_1: c(650. * scale),
                after_tax_operating_income_1: c(72. * scale),
                after_tax_net_financial_expense_1: nfo * 0.04,
                required_return_operations_rho: c(0.09),
                perpetual_growth_g: c(0.03),
            },
        );
        for roe in [a.penman_roe, b.return_on_common_equity_roe] {
            assert!((roe.val - (72. - 0.04 * debt) / (500. - debt)).abs() < 1e-15);
            assert!((roe.d[0] - 52. / (500. - debt).powi(2)).abs() < 1e-17);
        }
        for nbc in [a.net_borrowing_cost_nbc, b.net_borrowing_cost_nbc] {
            assert_eq!(nbc.val, if debt == 0. { 0. } else { 0.04 });
        }
        for equity in [
            a.reoi_intrinsic_equity_value,
            b.intrinsic_common_equity_value,
        ] {
            assert!((equity.val / scale - (950. - debt)).abs() < 1e-12);
            assert_eq!(equity.d[0], -scale);
        }
        // Reprice the abnormal earnings stream without dividing by the first EPS.
        let rate = a.ohlson_juettner_implied_cost_of_equity;
        assert!((40. * rate.val * (rate.val - 0.02) + 1.02 * eps - 2.).abs() < 2e-15);
        assert!((rate.d[0] + 1.02 / (40. * (2. * rate.val - 0.02))).abs() < 1e-15);
        assert!(a.dupont_identity_conservation_error.val < 2e-15);
        assert!(b.dupont_roe_conservation_error.val < 2e-15);
    }
}

#[test]
fn mccall_bellman_threshold_and_acceptance_are_invariant_to_currency_units() {
    let model = |scale, beta, probs| {
        evaluate_ljungqvist_sargent_mccall_bellman_search(&LjungqvistSargentMccallSearchSpec {
            offer_states: [40., 55., 72., 95.].map(|x| x * scale),
            offer_probabilities: probs,
            waiting_compensation_c: 32. * scale,
            discount_factor_beta: beta,
        })
    };
    for scale in [0.01, 1., 1e3] {
        let r = model(scale, 0.9, [0.25, 0.35, 0.25, 0.15]);
        assert!((r.reservation_threshold_w_bar / scale - 70.05434782608695).abs() < 3e-14);
        assert_eq!(r.acceptance_probability_per_period, 0.4);
        assert_eq!(r.expected_stopping_duration_periods, 2.5);
    }
    type D = Dual<1>;
    let c = D::from_value;
    let r = evaluate_ljungqvist_sargent_mccall_bellman_search(&LjungqvistSargentMccallSearchSpec {
        offer_states: [D::variable(95., 0), c(40.), c(72.), c(55.)],
        offer_probabilities: [0.01, 0.25, 0.39, 0.35].map(c),
        waiting_compensation_c: c(32.),
        discount_factor_beta: c(0.995),
    });
    // Only the 95 offer clears the exact Bellman threshold.
    assert!((r.reservation_threshold_w_bar.val - 73.92976588628763).abs() < 3e-14);
    assert!((r.reservation_threshold_w_bar.d[0] - 0.00995 / 0.01495).abs() < 1e-15);
    assert!(r.bellman_reservation_residual.val < 2e-14);
    let tie =
        evaluate_ljungqvist_sargent_mccall_bellman_search(&LjungqvistSargentMccallSearchSpec {
            offer_states: [2., 1., 1., 1.],
            offer_probabilities: [0.5, 0.125, 0.25, 0.125],
            waiting_compensation_c: 2.,
            discount_factor_beta: 0.5,
        });
    assert_eq!(tie.acceptance_probability_per_period, 0.25);
    let rare =
        evaluate_ljungqvist_sargent_mccall_bellman_search(&LjungqvistSargentMccallSearchSpec {
            offer_states: [95., 40., 55., 72.],
            offer_probabilities: [1e-8, 0.25, 0.35, 0.4 - 1e-8],
            waiting_compensation_c: 90.,
            discount_factor_beta: 0.99,
        });
    assert_eq!(rare.expected_stopping_duration_periods, 1e8);
}

#[test]
fn arrow_debreu_bound_handles_deterministic_states_and_cash_rescaling() {
    let model = |growth, payoff| {
        evaluate_mascolell_cochrane_arrow_debreu_sdf(&MasColellCochraneArrowDebreuSdfSpec {
            state_probabilities: [0.3, 0.4, 0.3],
            consumption_growth_ratios: growth,
            equity_payoff_states: payoff,
            subjective_discount_beta: 0.99,
            crra_risk_aversion_gamma: 2.,
        })
    };
    for payoff in [[1.; 3], [1. - 1e-9, 1., 1. + 1e-9]] {
        let r = model([1.; 3], payoff);
        assert_eq!(r.equity_sharpe_ratio, 0.);
        assert_eq!(r.hansen_jagannathan_bound_slack, 0.);
        assert_eq!(r.ccapm_equity_risk_premium, 0.);
    }
    for scale in [1., 1e-14, 1e14] {
        let r = model([0.98, 1.02, 1.05], [0.8, 1.1, 1.4].map(|x| x * scale));
        assert!((r.ccapm_equity_risk_premium - 0.0119489083580634).abs() < 1e-15);
        assert!((r.equity_sharpe_ratio - 0.05364253499722285).abs() < 2e-15);
        assert!(r.hansen_jagannathan_bound_slack >= 0.);
    }
    // A common discount change scales the premium and volatility equally.
    let c = Dual::<1>::from_value;
    let r = evaluate_mascolell_cochrane_arrow_debreu_sdf(&MasColellCochraneArrowDebreuSdfSpec {
        state_probabilities: [0.3, 0.4, 0.3].map(c),
        consumption_growth_ratios: [0.98, 1.02, 1.05].map(c),
        equity_payoff_states: [0.8e-14, 1.1e-14, 1.4e-14].map(c),
        subjective_discount_beta: Dual::variable(0.99, 0),
        crra_risk_aversion_gamma: c(2.),
    });
    let premium = r.ccapm_equity_risk_premium;
    assert!((premium.d[0] * 0.99 + premium.val).abs() < 1e-15);
    assert!(r.equity_sharpe_ratio.d[0].abs() < 1e-15);
}

#[test]
fn bgk_barrier_matches_integrated_brownian_bridge_survival() {
    type D = Dual<1>;
    let c = D::from_value;
    let price = |k, h, vol| {
        evaluate_broadie_glasserman_kou_discrete_barrier_lookback(
            &BroadieGlassermanKouDiscreteBarrierSpec {
                spot_price: c(100.),
                strike_price: D::variable(k, 0),
                down_barrier_h: c(h),
                risk_free_rate: c(0.04),
                dividend_yield: c(0.01),
                volatility: c(vol),
                maturity_years: c(1.),
                monitoring_steps_m: c(50.),
            },
        )
    };
    // Integrate discounted payoff times 1-exp(-2 log(S/H)log(S_T/H)/(sigma^2 T))
    // over the lognormal terminal distribution above max(H,K), for each barrier.
    for (k, continuous, shifted) in [
        (60., 22.24097803549414, 24.973496446855536),
        (80., 15.015938899309462, 16.63541448009109),
        (90., 11.403419331217122, 12.467038843180236),
        (100., 7.914497349216941, 8.51722557902364),
    ] {
        let r = price(k, 90., 0.22);
        assert!((r.continuous_down_and_out_call.val - continuous).abs() < 1e-13);
        assert!((r.discrete_bgk_down_and_out_call.val - shifted).abs() < 1e-13);
        if k < 90. {
            let slope = (15.015938899309462 - 22.24097803549414) / 20.;
            assert!((r.continuous_down_and_out_call.d[0] - slope).abs() < 1e-15);
        }
    }
    assert_eq!(price(80., 100., 0.22).continuous_down_and_out_call.val, 0.);
    let adjacent = price(100., 100_f64.next_down(), 0.22);
    assert!((adjacent.continuous_down_and_out_call.val - 1.7150871465314558e-14).abs() < 1e-27);
    // Both endpoints are near a touch and in the far tail under negative carry.
    let tail = evaluate_broadie_glasserman_kou_discrete_barrier_lookback(
        &BroadieGlassermanKouDiscreteBarrierSpec {
            spot_price: 100.,
            strike_price: 100.,
            down_barrier_h: 99.999999999999,
            risk_free_rate: -0.00120012,
            dividend_yield: 0.,
            volatility: 0.00010001,
            maturity_years: 1.,
            monitoring_steps_m: 52.,
        },
    );
    assert!((tail.continuous_down_and_out_call / 4.749439464782372e-47_f64 - 1.).abs() < 4e-10);
    for vol in [0., 0.0001] {
        let r = price(80., 90., vol);
        let deterministic = 100. * (-0.01_f64).exp() - 80. * (-0.04_f64).exp();
        assert!((r.continuous_down_and_out_call.val - deterministic).abs() < 1e-13);
        assert!(r.discrete_bgk_down_and_out_call.all_lanes_finite());
    }
}

#[test]
fn bgk_floating_call_prices_extrema_and_one_expiry_check() {
    let c = Dual2::<1>::from_value;
    let quote = |m| {
        evaluate_broadie_glasserman_kou_discrete_barrier_lookback(
            &BroadieGlassermanKouDiscreteBarrierSpec {
                spot_price: c(100.),
                strike_price: c(90.),
                down_barrier_h: c(80.),
                risk_free_rate: c(0.05),
                dividend_yield: c(0.),
                volatility: c(0.30),
                maturity_years: c(0.20),
                monitoring_steps_m: Dual2::variable(m, 0),
            },
        )
    };
    // Broadie, Glasserman & Kou, Table 5. A single future fixing leaves
    // only the vanilla call struck at today's observed minimum.
    let a = quote(1.);
    assert!((a.continuous_lookback_call.val - 10.71902).abs() < 5e-6);
    assert!((a.discrete_bgk_lookback_call.val - 5.83401405147627).abs() < 5e-14);
    // Integrate exp(a-x) Pr(min log(S/S0) <= -x) from a to infinity
    // with a = beta sigma sqrt(T/m), then differentiate that integral.
    let shifted = quote(50.).discrete_bgk_lookback_call;
    assert!((shifted.val - 9.763039611802182).abs() < 5e-14);
    assert!((shifted.d1[0] - 0.009_249_865_548_789_92).abs() < 5e-16);
    assert!((shifted.d2[0][0] + 0.0002712898186655099).abs() < 5e-17);
}

#[test]
fn barro_rietz_valid_default_losses_have_the_published_premium_sensitivity() {
    type D = Dual<1>;
    let c = D::from_value;
    for (loss, expected) in [(0.0001, 0.00608646796875), (0.199, 0.0009259453125)] {
        let r = evaluate_barro_rietz_rare_macro_disaster_partial_default_sdf(
            &BarroRietzRareDisasterSdfSpec {
                disaster_probability_p: c(0.018),
                disaster_contraction_fraction_b: c(0.2),
                sovereign_partial_default_loss_qd: D::variable(loss, 0),
                relative_risk_aversion_gamma: c(4.),
                normal_consumption_volatility_sigma_c: c(0.015),
                corporate_leverage_ratio_l: c(0.5),
            },
        );
        assert!((r.unlevered_barro_equity_risk_premium.val - expected).abs() < 1e-16);
        assert!((r.unlevered_barro_equity_risk_premium.d[0] + 0.0259453125).abs() < 1e-16);
        assert!((r.levered_barro_equity_risk_premium.val - 1.5 * expected).abs() < 1e-16);
    }
}

#[test]
fn campbell_cochrane_habit_sensitivity_stops_at_the_surplus_boundary() {
    type D = Dual<1>;
    let c = D::from_value;
    for deviation in [0.499, 0.5, 0.51] {
        let r = evaluate_campbell_cochrane_external_habit_sdf(&CampbellCochraneExternalHabitSpec {
            utility_curvature_gamma: c(2.),
            consumption_growth_mean_gc: c(0.0189),
            consumption_growth_vol_sigmac: c(0.015),
            log_surplus_persistence_phis: c(0.87),
            subjective_discount_rate_rho_time: c(0.0116),
            current_log_surplus_deviation_ds: D::variable(deviation, 0),
        });
        assert!(
            r.steady_state_surplus_ratio_sbar.val.ln() + deviation > r.max_log_surplus_smax.val
        );
        assert_eq!(r.sensitivity_function_lambda_s.val, 0.);
        assert_eq!(r.sensitivity_function_lambda_s.d[0], 0.);
        assert_eq!(r.local_effective_risk_aversion.val, 2.);
    }
}

#[test]
fn gaussian_channel_capacity_and_kalman_posterior_hold_at_both_limits() {
    type D = Dual<1>;
    let c = D::from_value;
    let model = |bits, sig_a, sig_e| {
        evaluate_blanchard_lhuillier_lorenzoni_news_noise_kalman_filter(
            &BlanchardLhuillierLorenzoniNewsNoiseSpec {
                fundamental_productivity_vol_sigma_a: c(sig_a),
                exogenous_news_noise_vol_sigma_e: c(sig_e),
                shannon_channel_capacity_bits_kappa: D::variable(bits, 0),
                observed_macro_news_signal_s: c(0.025),
                consumption_demand_elasticity_gamma_c: c(0.85),
                phillips_curve_slope_kappa_pc: c(0.18),
            },
        )
    };
    let prior = 0.015_f64.powi(2);
    for bits in [1e-14, 0.01, 1.5, 50.] {
        let r = model(bits, 0.015, 0.);
        let noise = r.rational_inattention_endogenous_noise_var;
        let capacity = (c(prior) / noise).ln_1p() / std::f64::consts::LN_2 * 0.5;
        assert!((capacity.val / bits - 1.).abs() < 1e-14);
        assert!((capacity.d[0] - 1.).abs() < 1e-14);
        let post = r.posterior_fundamental_variance;
        assert!((post.val / prior * (2. * bits).exp2() - 1.).abs() < 1e-14);
        assert!((post.d[0] / post.val + 2. * std::f64::consts::LN_2).abs() < 1e-14);
    }
    let no_signal = model(0., 0.015, 0.02);
    assert_eq!(
        no_signal.rational_inattention_endogenous_noise_var.val,
        f64::INFINITY
    );
    assert_eq!(no_signal.optimal_kalman_signal_extraction_gain.val, 0.);
    assert_eq!(no_signal.posterior_fundamental_variance.val, prior);
    let unbounded = model(1000., 0.015, 0.02);
    let gain = unbounded.optimal_kalman_signal_extraction_gain;
    assert!((gain.val - prior / (prior + 0.02_f64.powi(2))).abs() < 1e-15);
    assert!(gain.all_lanes_finite());
    assert_eq!(model(0.5, 0., 0.).posterior_fundamental_variance.val, 0.);
}

#[test]
fn jermann_capital_volatility_vanishes_without_adjustment_costs() {
    type D = Dual<1>;
    let c = D::from_value;
    // Independent high-precision solution of the quarterly Euler equations,
    // with adjustment-cost slopes from symmetric parameter perturbations.
    for (curvature, sigma, expected, slope) in [
        (0., 0.018, 0., 0.053_695_502_101_138_4),
        (
            1e-6,
            0.018,
            5.369_549_938_336_004e-8,
            0.053_695_496_665_582_02,
        ),
        (
            0.04,
            0.0001,
            1.190_830_626_566_238_4e-5,
            0.000_297_110_203_417_307_1,
        ),
        (
            4.35,
            0.018,
            0.198_870_065_772_527_14,
            0.039_974_750_932_996_63,
        ),
        (4.35, 0., 0., 0.),
    ] {
        let k = D::variable(curvature, 0);
        let a = evaluate_jermann_habit_capital_adjustment_cost_sdf(
            &JermannHabitCapitalAdjustmentSdfConfig {
                habit_persistence_parameter_b: c(0.82),
                capital_adjustment_curvature: k,
                productivity_shock_volatility: c(sigma),
                utility_curvature_tau: c(5.),
                financial_leverage_multiplier: c(1.65),
            },
        );
        let b = evaluate_jermann_production_capital_adjustment_habit_sdf(
            &JermannProductionCapitalAdjustmentSdfSpec {
                capital_adjustment_curvature: k,
                habit_persistence_parameter: c(0.82),
                utility_curvature_tau: c(5.),
                tfp_shock_volatility: c(sigma),
                equity_leverage_multiplier: c(1.65),
            },
        );
        let q = a.marginal_tobins_q_volatility;
        assert!((q.val - expected).abs() < 2e-14);
        assert!((q.d[0] - slope).abs() < 2e-14);
        assert_eq!(b.marginal_tobin_q_volatility.val, q.val);
        assert_eq!(b.marginal_tobin_q_volatility.d, q.d);
        let premium = a.production_habit_equity_premium_bps / 100.;
        let rate = a.equilibrium_real_risk_free_rate_bps / 100.;
        assert_eq!(b.production_equity_risk_premium_pct.val, premium.val);
        assert_eq!(b.production_equity_risk_premium_pct.d, premium.d);
        assert_eq!(b.equilibrium_real_risk_free_rate_pct.val, rate.val);
        assert_eq!(b.equilibrium_real_risk_free_rate_pct.d, rate.d);
    }
}

#[test]
fn gabaix_no_disaster_premia_use_current_resilience_and_only_supplied_deviations() {
    type D = Dual<2>;
    let c = D::from_value;
    let first = |deviation| {
        evaluate_gabaix_rare_disaster_resilience(&GabaixRareDisasterResilienceSpec {
            disaster_probability_p: c(0.018),
            consumption_recovery_in_disaster_b: c(0.72),
            dividend_recovery_in_disaster_f: c(0.55),
            crra_risk_aversion_gamma: c(4.),
            time_preference_rate_rho: c(0.025),
            normal_growth_rate_g: c(0.02),
            resilience_deviation_h_hat: D::variable(deviation, 0),
            resilience_mean_reversion_phi_h: D::variable(0.2, 1),
        })
    };
    let r = first(-0.008);
    // Proposition 1 gives r_e = delta - H_t, conditional on no disaster.
    let re = 0.025 + 4. * 0.02 - (r.baseline_equity_resilience_h_star.val - 0.008);
    assert!(
        (r.conditional_equity_risk_premium.val + r.disaster_depressed_risk_free_rate.val - re)
            .abs()
            < 1e-15
    );
    assert_eq!(r.conditional_equity_risk_premium.d, [-1., 0.]);
    assert!((r.linearity_generating_price_dividend_ratio.val - 14.660294836612076).abs() < 1e-13);
    let at_baseline = first(0.);
    assert!((at_baseline.conditional_equity_risk_premium.val - 0.03014081790123457).abs() < 1e-15);

    let dynamic = |p, baseline, sigma, fd, rho, phi| {
        evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle(
            &GabaixVariableRareDisasterSpec {
                risk_aversion_gamma: c(4.),
                time_preference_rho: c(rho),
                normal_consumption_growth_gc: c(0.02),
                consumption_volatility_sigma_c: c(sigma),
                current_disaster_probability_pt: D::variable(p, 0),
                baseline_disaster_probability_p_star: c(baseline),
                consumption_disaster_recovery_bc: c(0.72),
                dividend_disaster_recovery_fd: c(fd),
                resilience_mean_reversion_phi_h: D::variable(phi, 1),
            },
        )
    };
    let same = dynamic(0.018, 0.018, 0., 0.55, 0.025, 0.2);
    assert!(
        (same.conditional_equity_risk_premium.val
            - at_baseline.conditional_equity_risk_premium.val)
            .abs()
            < 1e-15
    );
    let r = dynamic(0.022, 0.017, 0.018, 0.55, 0.035, 0.18);
    assert!((r.equilibrium_price_dividend_ratio.val - 13.558975836639558).abs() < 1e-13);
    assert!((r.conditional_equity_risk_premium.val - 0.03813477743484225).abs() < 1e-15);
    assert!((r.conditional_equity_risk_premium.d[0] - 0.45 / 0.72_f64.powi(4)).abs() < 1e-15);

    for (p, sigma, fd) in [
        (0.017, 0.018, 0.18),
        (0., 0., 0.55),
        (1e-6, 1e-6, 0.01),
        (0.017, 0., 1.),
    ] {
        let baseline = evaluate_gabaix_rare_disasters_time_varying_resilience_equity_premium(
            &GabaixRareDisastersResilienceSpec {
                subjective_discount_rate_rho: c(0.032),
                relative_risk_aversion_gamma: c(4.),
                normal_consumption_growth_g_c: c(0.02),
                normal_consumption_volatility_sigma_c: c(sigma),
                disaster_probability_p: D::variable(p, 0),
                consumption_recovery_fraction_b_c: c(0.72),
                dividend_recovery_fraction_b_d: c(fd),
                resilience_mean_reversion_phi_h: D::variable(0.18, 1),
            },
        );
        let r = dynamic(p, p, sigma, fd, 0.032, 0.18);
        let spread = 0.032 + 3. * 0.020 - 6. * sigma * sigma - p * (fd / 0.72_f64.powi(4) - 1.);
        assert!((baseline.gabaix_equilibrium_price_dividend_ratio.val * spread - 1.).abs() < 1e-15);
        assert_eq!(baseline.gabaix_equilibrium_price_dividend_ratio.d[1], 0.);
        assert!(
            (baseline.rare_disaster_equity_risk_premium.val
                - (4. * sigma * sigma + p * (1. - fd) / 0.72_f64.powi(4)))
            .abs()
                < 1e-15
        );
        assert_eq!(
            baseline.rare_disaster_equity_risk_premium.into_parts(),
            r.conditional_equity_risk_premium.into_parts()
        );
        assert_eq!(
            baseline.equilibrium_real_risk_free_rate.into_parts(),
            r.real_risk_free_rate.into_parts()
        );
    }
}

#[test]
fn monetary_units_leave_valuation_ratios_and_credit_multipliers_unchanged() {
    for s in [1e-100, 1., 1e150] {
        let o = evaluate_ohlson_penman_linear_information_dynamics(
            &OhlsonPenmanLinearInfoDynamicsSpec {
                current_book_value_bt: 80. * s,
                current_earnings_xt: 7. * s,
                current_dividends_dt: 2. * s,
                other_information_shock_nu: 0.5 * s,
                cost_of_equity_re: 0.08,
                abnormal_earnings_persistence_omega: 0.6,
                other_info_persistence_gamma: 0.3,
            },
        );
        // Previous book 75, residual earnings 1. Both valuation forms use the same currency.
        assert!((o.implied_price_to_book_ratio - 1.0336538461538463_f64).abs() < 2e-15);
        assert!(o.ohlson_weighted_book_earnings_error / s < 4e-14);
        let y = evaluate_campbell_shiller_cape_excess_yield_forecast(
            &CampbellShillerCapeExcessYieldSpec {
                real_equity_index_price_p: 100. * s,
                ten_year_real_average_earnings_e10: 4. * s,
                historical_mean_log_cape: 3.,
                annual_valuation_reversion_speed_phi: 0.,
                expected_real_earnings_growth_g: 0.02,
                dividend_payout_ratio_d: 0.,
                ten_year_real_bond_yield_y10: 0.03,
            },
        );
        assert!((y.cyclically_adjusted_pe_cape - 25.).abs() < 1e-14);
        assert_eq!(y.expected_annualized_real_equity_return, 0.02);
        let b = evaluate_bernanke_gertler_gilchrist_financial_accelerator(
            &BernankeGertlerGilchristAcceleratorSpec {
                capital_asset_value_qk: 100. * s,
                entrepreneur_net_worth_n: 25. * s,
                csv_auditing_cost_fraction_mu: 0.,
                efp_leverage_elasticity_nu: 0.2,
                risk_free_real_rate_r: 1e-18,
                unexpected_asset_price_shock_dq: 0.02,
            },
        );
        assert_eq!(b.entrepreneurial_leverage_ratio_l, 4.);
        assert_eq!(b.required_expected_return_on_capital, 1e-18);
        let k = evaluate_kiyotaki_moore_collateral_credit_cycle_multiplier(
            &KiyotakiMooreCollateralCycleSpec {
                land_asset_price_q: 100. * s,
                expected_next_land_price_q_next: 101. * s,
                gross_interest_rate_r_gross: 1.05,
                farmer_productivity_a: 10. * s,
                existing_land_holding_k_prev: 2.,
                inherited_debt_b_prev: 150. * s,
                intertemporal_price_elasticity_eta: 0.05,
            },
        );
        // Down payment = 80/21, equity = 62.50.
        assert!((k.collateral_constrained_land_demand - 16.40625).abs() < 2e-13);
        assert!((k.maximum_pledgeable_debt_capacity / s - 1578.125).abs() < 2e-11);
    }
}

#[test]
fn separable_preferences_identify_the_same_risk_free_rate_and_zero_wealth_exposure() {
    type D = Dual2<1>;
    let c = D::from_value;
    for gamma in [1., 6., 10.] {
        for vol in [0., 1e-6, 0.018] {
            let sigma = D::variable(vol, 0);
            let beta = 0.985_f64;
            let rate = -beta.ln() + gamma * 0.018 - 0.5 * gamma * gamma * vol * vol;
            let l = evaluate_lucas_mehra_prescott_endowment_tree_equity_premium(
                &LucasMehraPrescottEndowmentTreeSpec {
                    mean_consumption_growth_mu_c: c(0.018),
                    consumption_growth_vol_sigma_c: sigma,
                    dividend_consumption_leverage_lambda: c(1.),
                    crra_risk_aversion_gamma: c(gamma),
                    subjective_discount_factor_beta: c(beta),
                    historical_observed_equity_premium: c(0.06),
                },
            );
            let a = evaluate_abel_catching_up_with_the_joneses_habit_sdf(
                &AbelCatchingUpWithTheJonesesConfig {
                    relative_risk_aversion_alpha: c(gamma),
                    external_habit_benchmark_gamma: c(0.),
                    mean_consumption_growth: c(0.018),
                    consumption_growth_volatility: sigma,
                    subjective_discount_beta: c(beta),
                },
            );
            let z = evaluate_epstein_zin_weil_recursive_utility_sdf(
                &EpsteinZinWeilRecursiveUtilitySdfSpec {
                    subjective_discount_beta: c(beta),
                    relative_risk_aversion_gamma: c(gamma),
                    intertemporal_elasticity_psi: c(1. / gamma),
                    expected_consumption_growth_gc: c(0.018),
                    consumption_growth_volatility_sigma_c: sigma,
                    wealth_portfolio_return_volatility_sigma_w: c(0.15),
                    consumption_wealth_correlation_rho_cw: c(0.4),
                },
            );
            for rf in [
                l.equilibrium_log_risk_free_rate,
                a.expected_risk_free_rate_bps / 1e4,
                z.equilibrium_real_risk_free_rate,
            ] {
                assert!((rf.val - rate).abs() < 1e-15, "{rf:?}");
                assert!((rf.d1[0] + gamma * gamma * vol).abs() < 1e-14);
                assert!((rf.d2[0][0] + gamma * gamma).abs() < 1e-12);
            }
            assert_eq!(a.catching_up_habit_rate_wedge_bps.val, 0.);
            assert_eq!(a.risk_free_rate_volatility_bps.val, 0.);
            assert_eq!(z.wealth_return_continuation_risk_price.val, 0.);
            assert!(
                (z.hansen_jagannathan_max_sharpe_bound.val - (gamma * vol).powi(2).exp_m1().sqrt())
                    .abs()
                    < 1e-15
            );
            assert!((z.log_sdf_variance.d2[0][0] - 2. * gamma * gamma).abs() < 1e-13);
        }
    }
}

#[test]
fn intensity_and_filter_loadings_solve_their_riccati_equations_to_zero_shock_size() {
    type D = Dual2<1>;
    let c = D::from_value;
    for x in [0., 1e-10, 0.03] {
        let sigma = D::variable(x, 0);
        let w = evaluate_wachter_time_varying_disaster_intensity_equity_volatility(
            &WachterDisasterVolatilitySpec {
                current_disaster_intensity_lambda: c(0.0355),
                long_run_disaster_intensity_lambda_bar: c(0.0355),
                intensity_mean_reversion_kappa: c(0.08),
                intensity_volatility_sigma_lambda: sigma,
                diffusive_consumption_volatility_sigma_c: c(0.02),
                relative_risk_aversion_gamma: c(3.),
                disaster_contraction_fraction_b: c(0.22),
                dividend_leverage_phi: c(2.6),
            },
        );
        let b = w.wealth_intensity_loading_b_lambda;
        let residual = (b * sigma) * (b * sigma) * 0.5 - b * 0.092 + (1. / 0.78_f64.powi(2) - 1.);
        assert!(b.val > 0. && w.equilibrium_equity_risk_premium.val.is_finite());
        assert!(
            residual.val.abs() < 5e-16
                && residual.d1[0].abs() < 2e-15
                && residual.d2[0][0].abs() < 2e-13
        );
        let q = evaluate_ai_information_quality_long_run_risk_sdf(&AiInformationQualityLrrConfig {
            growth_mean_reversion_kappa: c(0.14),
            latent_growth_volatility: sigma,
            signal_information_precision: c(1.85),
            risk_aversion_gamma: c(8.),
            intertemporal_substitution_psi: c(1.5),
        })
        .kalman_posterior_growth_variance;
        let residual = sigma * sigma - q * 0.28 - q * q * 1.85;
        assert!(
            residual.val.abs() <= 4e-16 * x * x
                && residual.d1[0].abs() <= 8e-16 * x
                && residual.d2[0][0].abs() < 2e-15
        );
    }
}

#[test]
fn cay_forecasts_share_the_log_residual_and_keep_small_market_risk() {
    let c = Dual::<1>::from_value;
    let a = evaluate_lettau_ludvigson_cay_consumption_wealth_forecast(
        &LettauLudvigsonCayForecastSpec {
            log_consumption_c: 10.,
            log_asset_wealth_a: 12.,
            log_labor_income_y: 9.,
            asset_wealth_cointegrating_share_omega: 0.01,
            unconditional_equity_premium_gamma0: 0.05,
            cay_predictive_slope_beta_cay: 0.1,
            conditional_market_volatility_sigma_m: 0.02,
        },
    );
    let b = LettauLudvigsonCayConditionalRiskPremiumSpec {
        log_consumption_c: c(10.),
        log_asset_wealth_a: c(12.),
        log_labor_income_y: c(9.),
        asset_wealth_cointegration_share_omega: c(0.01),
        baseline_risk_aversion_gamma0: c(4.),
        cay_conditioning_sensitivity_gamma1: c(1.),
        consumption_volatility_sigma_c: c(0.01),
        equity_return_volatility_sigma_m: Dual::variable(0., 0),
    }
    .try_with_consumption_market_correlation(c(0.65))
    .unwrap();
    assert_eq!(
        a.cointegrating_residual_cay,
        b.cointegrating_residual_cay.val
    );
    assert!((a.conditional_market_sharpe_ratio - 7.35).abs() < 1e-14);
    assert_eq!(
        b.conditional_sharpe_ratio.val,
        b.conditional_equity_risk_premium.d[0]
    );
    assert!((b.conditional_sharpe_ratio.val - 4.97 * 0.01 * 0.65).abs() < 1e-15);
    assert_eq!(b.conditional_sharpe_ratio.d[0], 0.);
}

#[test]
fn aggregate_betas_do_not_depend_on_the_scale_of_the_variance() {
    for s in [1., 1e-8, 1e-80] {
        let c = evaluate_campbell_vuolteenaho_bad_beta_good_beta_icapm(
            &CampbellVuolteenahoBadGoodBetaIcapmSpec {
                cash_flow_news_covariance_cov_cf: 0.01 * s,
                discount_rate_news_covariance_cov_dr: 0.02 * s,
                market_return_variance_var_m: 0.04 * s,
                investor_relative_risk_aversion_gamma: 2.,
                log_linearization_discount_rho: 0.9,
                return_forecasting_var_persistence_phi: 0.8,
                idiosyncratic_alpha_adjustment_xi: 0.,
            },
        );
        assert_eq!(c.total_capm_beta_m, 0.75);
        let y =
            evaluate_yogo_nonseparable_durable_consumption_sdf(&YogoNonseparableDurableConfig {
                nondurable_consumption_cov: 0.01 * s,
                durable_consumption_cov: 0.02 * s,
                wealth_portfolio_cov: 0.03 * s,
                risk_aversion_gamma: 2.,
                durable_nondurable_complementarity: 0.5,
            });
        assert!((y.total_durable_sdf_excess_return / s - 339_413. / 6_100_000.).abs() < 2e-16);
        let m = MankiwZeldesStockholderConfig {
            aggregate_consumption_volatility: 0.02 * s,
            stockholder_volatility_multiplier: 1.02,
            stockholder_return_correlation: 0.5,
            equity_market_volatility: 0.20,
            stockholder_risk_aversion: 2.,
        }
        .try_with_aggregate_correlation(0.26)
        .unwrap();
        assert!((m.stockholder_return_covariance / s - 0.00204).abs() < 2e-17);
        assert!((m.segmentation_amplification_ratio - 1.02 * 0.5 / 0.26).abs() < 1e-14);
    }
}

#[test]
fn regime_and_disaster_excess_premia_vanish_with_the_underlying_distortion() {
    let c = Dual::<1>::from_value;
    let s = evaluate_storesletten_telmer_yaron_countercyclical_idiosyncratic_olg_sdf(
        &StoreslettenTelmerYaronOlgConfig {
            aggregate_consumption_volatility: c(0.022),
            expansion_idiosyncratic_volatility: c(0.12),
            recession_idiosyncratic_volatility: Dual::variable(0.12_f64.next_up(), 0),
            income_shock_persistence_rho: c(0.94),
            risk_aversion_gamma: c(7.5),
        },
    );
    let wedge = s.countercyclical_idiosyncratic_variance_wedge;
    assert!((wedge.val / (0.12_f64.next_up() - 0.12) - 0.24).abs() < 2e-16);
    assert!((wedge.d[0] - 2. * 0.12_f64.next_up()).abs() < 4e-17);
    for (p, b) in [(0.0_f64, 0.22), (1e-10, 1e-18), (0.018, 0.22)] {
        let g = evaluate_gourio_time_varying_disaster_business_cycle_sdf(
            &GourioDisasterBusinessCycleSdfConfig {
                disaster_arrival_probability: p,
                disaster_capital_destruction_fraction: b,
                epstein_zin_risk_aversion: 2.,
                intertemporal_elasticity_psi: 1.5,
                corporate_leverage_ratio: 0.,
            },
        );
        // A two-state change of measure normalizes the price of both states.
        let survival_weight = (1. - p) * (1. - b) * (1. - b);
        let q = p / (p + survival_weight);
        assert!((g.risk_neutral_disaster_intensity - q).abs() <= 3e-15 * q);
        let expected = 1e4 * p * (1. - p) * b * b * (2. - b) / (survival_weight + p * (1. - b));
        assert!((g.countercyclical_equity_premium_bps - expected).abs() <= 3e-15 * expected);
        assert_eq!(g.corporate_disaster_credit_spread_bps, 0.);
    }
    let h = evaluate_hansen_sargent_tallarini_robust_permanent_income_pricing_sdf(
        &HansenSargentTallariniRobustPricingSdfSpec {
            consumption_growth_volatility: 0.02,
            baseline_risk_aversion: 4.,
            robustness_sensitivity_inverse_theta: 0.,
            subjective_discount_rate: 0.03,
            detection_sample_years: 0.25,
        },
    );
    assert_eq!(h.detection_error_probability, 0.5);
    assert_eq!(h.worst_case_drift_distortion, 0.);
}

#[test]
fn intermediary_and_nominal_risk_use_the_continuous_zero_volatility_limits() {
    let c = Dual::<1>::from_value;
    let i = evaluate_brunnermeier_sannikov_intermediary_volatility_paradox(
        &BrunnermeierSannikovVolatilityParadoxSpec {
            intermediary_wealth_share_eta: c(0.25),
            fundamental_capital_volatility_sigma: Dual::variable(0., 0),
            expert_productivity_wedge_delta_a: c(0.01),
            fire_sale_illiquidity_sensitivity_phi: c(1e-20),
            household_discount_rate_rho: c(0.05),
            intermediary_leverage_ratio: c(3.),
        },
    );
    assert!((i.equilibrium_capital_price_q.val - 0.85).abs() < 2e-16);
    assert!((i.volatility_paradox_amplification_ratio.val - 17. / 15.).abs() < 5e-16);
    assert!((i.amplified_total_return_volatility.d[0] - 17. / 15.).abs() < 4e-16);
    let b = evaluate_labadie_stochastic_inflation_cash_in_advance_equity_premium_sdf(
        &LabadieStochasticInflationSdfSpec {
            relative_risk_aversion_gamma: c(4.),
            real_consumption_volatility: c(0.02),
            inflation_volatility: Dual::variable(0., 0),
            real_inflation_correlation: c(-1.),
            expected_inflation_rate: c(0.015),
        },
    );
    assert_eq!(b.inflation_risk_premium_bps.val, 0.);
    assert_eq!(b.nominal_real_equity_premium_wedge_bps.val, 0.);
    // d premium / d sigma_p = -R_f gamma rho sigma_c at zero inflation risk.
    assert!((b.inflation_risk_premium_bps.d[0] - 800. * 0.0888_f64.exp()).abs() < 3e-13);
}

#[test]
fn flexible_wages_retired_debt_and_no_intangibles_keep_their_baselines() {
    let c = Dual2::<1>::from_value;
    let x = Dual2::variable(0., 0);
    let debt = evaluate_gomes_jermann_schmid_sticky_nominal_debt_leverage_sdf(
        &GomesJermannSchmidStickyLeverageSdfConfig {
            nominal_debt_to_output_ratio: c(0.5),
            unanticipated_deflation_shock: c(0.02),
            debt_maturity_stickiness: x,
            default_overhang_sensitivity: c(0.3),
            sdf_real_kernel_volatility: c(0.4),
        },
    );
    assert_eq!(debt.real_debt_burden_surge_bps.val, 0.);
    assert_eq!(debt.debt_overhang_investment_wedge_bps.val, 0.);
    assert!((debt.real_debt_burden_surge_bps.d1[0] - 100. / 0.98).abs() < 1e-13);
    let wage = evaluate_favilukis_lin_sticky_wage_operating_leverage_sdf(
        &FavilukisLinStickyWageSdfConfig {
            wage_stickiness_fraction: x,
            labor_cost_to_output_share: c(0.5),
            capital_labor_complementarity: c(1.),
            aggregate_tfp_volatility: c(0.02),
            sdf_market_price_of_risk: c(0.25),
        },
    );
    assert_eq!(wage.sticky_wage_operating_leverage_multiplier.val, 1.);
    assert_eq!(wage.value_minus_growth_wage_spread_bps.val, 0.);
    assert_eq!(wage.amplified_profit_volatility.d1[0], 0.02);
    let hall = evaluate_hall_capital_accumulation_intangible_tobin_q_sdf(
        &HallCapitalAccumulationIntangibleConfig {
            net_physical_investment_rate: c(0.04),
            physical_adjustment_cost_alpha: c(0.25),
            intangible_capital_ratio: x,
            intangible_obsolescence_rate: c(0.1),
            sdf_pricing_kernel_volatility: c(0.2),
        },
    );
    assert_eq!(hall.intangible_augmented_average_q.val, 1.01);
    assert_eq!(hall.intangible_market_value_share.val, 0.);
    let shock = evaluate_kogan_papanikolaou_investment_specific_technology_sdf(
        &KoganPapanikolaouIstShockSdfSpec {
            disembodied_tfp_price_of_risk_gamma_z: c(2.),
            ist_negative_price_of_risk_gamma_x: c(1.),
            tfp_shock_volatility_sigma_z: c(0.),
            ist_shock_volatility_sigma_x: x,
            growth_firm_pvgo_share_fg: c(0.99),
            value_firm_pvgo_share_fv: c(0.01),
        },
    );
    assert_eq!(shock.growth_firm_expected_excess_return.val, 0.);
    // Kogan and Papanikolaou, Proposition 3 and Table II.
    let elasticity = 0.85_f64 / (1. - 0.85);
    assert!((shock.value_minus_growth_ist_premium.d2[0][0] - 2. * elasticity * 0.98).abs() < 5e-15);
}

#[test]
fn no_credit_intervention_preserves_private_leverage_and_the_policy_slope() {
    type D = Dual<1>;
    let c = D::from_value;
    for psi in [0., 1e-20, 0.9] {
        let v = evaluate_gertler_karadi_intermediary_credit_policy(
            &GertlerKaradiUnconventionalMonetaryPolicySpec {
                risk_free_deposit_rate_r: c(0.01),
                moral_hazard_divertible_fraction_lambda: c(0.4),
                franchise_net_worth_multiplier_nu: c(0.2),
                excess_return_shadow_value_mu: c(0.375),
                central_bank_intermediation_share_psi: D::variable(psi, 0),
                central_bank_efficiency_cost_tau: c(0.002),
                capital_quality_shock_xi: c(0.08),
            },
        );
        let private = 0.2 / (0.4 - 0.375);
        assert_eq!(v.endogenous_private_leverage_ratio_phi.val, private);
        assert_eq!(
            v.total_intermediation_leverage_phi_c.val,
            private / (1. - psi)
        );
        let slope = private / (1. - psi).powi(2);
        assert!((v.total_intermediation_leverage_phi_c.d[0] / slope - 1.).abs() < 3e-16);
        assert!(v.equilibrium_credit_spread_bps.val.is_nan());
        if psi == 0. {
            assert_eq!(v.unconventional_policy_spread_relief_bps.val, 0.);
        } else {
            assert!(v.unconventional_policy_spread_relief_bps.val.is_nan());
        }
    }
    let loan = DrechslerSavovSchnablDepositChannelSpec {
        fed_funds_policy_rate_f: c(0.01),
        bank_branch_herfindahl_hhi: c(0.5),
        household_cash_substitution_elasticity_eps: c(2.),
        bank_liquidity_management_cost_c: c(0.),
        wholesale_funding_sensitivity_delta: c(0.5),
        loan_illiquidity_spread_alpha: c(0.),
        aggregate_liquidity_demand_kappa: c(1.),
        policy_rate_hike_shock_df: D::variable(0., 0),
    }
    .try_with_household_preferences(c(0.25), c(1.1), c(1.))
    .unwrap();
    assert_eq!(loan.bank_lending_contraction_rate.val, 0.);
    assert_eq!(loan.bank_lending_contraction_rate.d[0], -0.5 * 0.25 / 0.01);
}

#[test]
fn macro_filters_keep_zero_information_and_small_positive_state_gaps() {
    type D = Dual2<1>;
    let c = D::from_value;
    let lw = evaluate_laubach_williams_natural_rate_r_star(&LaubachWilliamsNaturalRateRStarSpec {
        prior_trend_growth_g0: c(0.02),
        prior_other_factor_z0: c(0.005),
        nominal_policy_rate_i: c(0.07),
        expected_inflation_pi_e: c(0.04),
        realized_core_inflation_pi: c(0.046),
        is_curve_surprise_dy: c(0.01),
        is_rate_sensitivity_a_r: c(0.25),
        phillips_slope_b_y: c(0.5),
        signal_to_noise_ratio_lambda_z: D::variable(0., 0),
    });
    assert_eq!(
        lw.prior_natural_real_rate_r_star.val,
        lw.posterior_natural_real_rate_r_star.val
    );
    assert_eq!(lw.kalman_gain_on_r_star.d1[0], 1. / 0.25);
    for p in [0.001, 0.75, 0.999] {
        let v =
            evaluate_veronesi_bayesian_regime_learning_sdf(&VeronesiBayesianLearningSdfConfig {
                high_growth_posterior_prob: c(p),
                high_state_growth_rate: D::variable(0.0200001, 0),
                low_state_growth_rate: c(0.02),
                dividend_signal_volatility: c(1e-5),
                regime_switching_intensity: c(0.2),
                investor_risk_aversion: c(4.),
            });
        assert_eq!(v.filtered_expected_growth.d1[0], p);
        assert!((v.posterior_belief_volatility.d1[0] * 1e-5 - p * (1. - p)).abs() < 1e-16);
    }
    let p = evaluate_pastor_veronesi_political_uncertainty_risk_premium(
        &PastorVeronesiPoliticalUncertaintySpec {
            perceived_policy_impact_g_hat: c(-0.003598),
            prior_policy_uncertainty_sigma_g0: D::variable(0., 0),
            fundamental_macro_volatility_sigma_m: c(1e-20),
            political_cost_dispersion_sigma_pol: c(0.01),
            investor_risk_aversion_gamma: c(3.5),
            bayesian_learning_duration_tau: c(2.),
        },
    );
    assert_eq!(p.posterior_policy_uncertainty_variance.d2[0][0], 2.);
    // A ten-year horizon puts the switch threshold nine standard deviations away.
    // The rare hold still contributes to the volatility of the announcement return.
    assert!(
        (p.total_equity_return_volatility.val
            / (-(-0.03598_f64).exp_m1() * 1.1285884059538406e-19_f64.sqrt())
            - 1.)
            .abs()
            < 1e-13
    );
}

#[test]
fn separable_benchmark_preserves_a_finite_implied_gamma_and_perfect_hedge() {
    let v = evaluate_lucas_mehra_prescott_endowment_tree_equity_premium(
        &LucasMehraPrescottEndowmentTreeSpec {
            mean_consumption_growth_mu_c: 0.018,
            consumption_growth_vol_sigma_c: 1e-200,
            dividend_consumption_leverage_lambda: 1.,
            crra_risk_aversion_gamma: 6.,
            subjective_discount_factor_beta: 0.985,
            historical_observed_equity_premium: 1e-300,
        },
    );
    assert!((v.implied_puzzle_risk_aversion_gamma / 1e100_f64 - 1.).abs() < 1e-15);
    let c = Dual2::<1>::from_value;
    let z =
        evaluate_epstein_zin_weil_recursive_utility_sdf(&EpsteinZinWeilRecursiveUtilitySdfSpec {
            subjective_discount_beta: c(0.985),
            relative_risk_aversion_gamma: c(1.5),
            intertemporal_elasticity_psi: c(2.),
            expected_consumption_growth_gc: c(0.018),
            consumption_growth_volatility_sigma_c: Dual2::variable(0.04, 0),
            wealth_portfolio_return_volatility_sigma_w: c(0.01),
            consumption_wealth_correlation_rho_cw: c(1.),
        });
    assert_eq!(z.hansen_jagannathan_max_sharpe_bound.val, 0.);
    assert_eq!(z.log_sdf_variance.val, 0.);
    assert_eq!(z.log_sdf_variance.d2[0][0], 0.5);
}

#[test]
fn shared_dividend_and_consumption_shocks_recover_the_wealth_claim() {
    type D = Dual2<1>;
    let c = D::from_value;
    let equity = |psi, leverage| {
        evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium(
            &BansalYaronLongRunRiskSpec {
                risk_aversion_gamma: c(3.),
                eis_psi: c(psi),
                growth_persistence_rho_x: c(0.5),
                growth_shock_scale_phi_e: c(0.375),
                volatility_persistence_nu: c(0.25),
                vol_of_vol_sigma_w: c(0.01),
                current_consumption_vol_sigma_t: c(0.1),
                dividend_leverage_phi_d: D::variable(leverage, 0),
                campbell_shiller_kappa1: c(0.8),
            },
        )
    };
    for psi in [2., 1.00000000001, 1.] {
        let w = evaluate_bansal_yaron_long_run_risks_sdf(&BansalYaronLongRunRisksSpec {
            relative_risk_aversion_gamma: 3.,
            elasticity_intertemporal_sub_psi: psi,
            campbell_shiller_kappa1: 0.8,
            growth_persistence_rho_x: 0.5,
            volatility_persistence_nu_sigma: 0.25,
            growth_shock_scale_phi_e: 0.375,
            baseline_consumption_vol_sigma: 0.1,
            vol_of_vol_sigma_w: 0.01,
        });
        let e = equity(psi, 1.);
        assert!(
            (e.conditional_equity_risk_premium.val - w.total_consumption_claim_risk_premium).abs()
                < 2e-16
        );
    }
    // With unit consumption exposure, direct Euler matching gives
    // A2,m = -5/4, beta_e = 3/4, lambda_e = 5/4 and lambda_w = -1/32.
    let premium = equity(2., 2.).conditional_equity_risk_premium;
    assert!((premium.val - 0.0396875).abs() < 2e-16);
    assert!((premium.d1[0] - 0.006328125).abs() < 2e-17);
    assert!((premium.d2[0][0] + 0.000078125).abs() < 2e-18);
    assert!(
        (equity(1.0_f64.next_up(), 2.)
            .conditional_equity_risk_premium
            .val
            - 0.03509375)
            .abs()
            < 2e-16
    );
}

#[test]
fn persistent_growth_keeps_the_direct_consumption_premium() {
    // Power utility (gamma = 1/psi) removes both long-run risk prices.
    let crra = evaluate_bansal_yaron_long_run_risks_sdf(&BansalYaronLongRunRisksSpec {
        relative_risk_aversion_gamma: 20.,
        elasticity_intertemporal_sub_psi: 0.05,
        campbell_shiller_kappa1: 0.8,
        growth_persistence_rho_x: 0.5,
        volatility_persistence_nu_sigma: 0.25,
        growth_shock_scale_phi_e: 0.375,
        baseline_consumption_vol_sigma: 0.1,
        vol_of_vol_sigma_w: 0.01,
    });
    assert_eq!(crra.epstein_zin_theta, 1.);
    assert_eq!(crra.market_price_of_long_run_growth_risk_lambda_e, 0.);
    assert_eq!(crra.market_price_of_volatility_risk_lambda_w, 0.);
    assert!((crra.total_consumption_claim_risk_premium - 0.2).abs() < 2e-16);

    let k = 0.99999_f64;
    for shock in [0., 1e-5] {
        let report = evaluate_bansal_yaron_long_run_risk_stochastic_vol_equity_premium(
            &BansalYaronLongRunRiskSpec {
                risk_aversion_gamma: 3.,
                eis_psi: 2.,
                growth_persistence_rho_x: k,
                growth_shock_scale_phi_e: shock,
                volatility_persistence_nu: k,
                vol_of_vol_sigma_w: 0.,
                current_consumption_vol_sigma_t: 0.1,
                dividend_leverage_phi_d: 2.,
                campbell_shiller_kappa1: k,
            },
        );
        let q = k * shock / ((1. - k) * (1. + k));
        let expected = 0.03 + 0.01 * (2.5 * q) * (1.5 * q);
        assert!((report.conditional_equity_risk_premium - expected).abs() < 1e-16);
    }
}

#[test]
fn long_run_risk_keeps_small_variance_and_prices_the_published_growth_process() {
    type D = Dual2<2>;
    let c = D::from_value;
    let spec = BansalKikuShaliastovichYaronVolatilityLrrSpec {
        relative_risk_aversion_gamma: c(1.05),
        intertemporal_elasticity_psi: c(1.01),
        growth_news_persistence_rho_x: c(0.999),
        volatility_persistence_nu_sigma: c(0.9995),
        spot_macro_variance_sigma2: D::variable(1e-14, 0),
        volatility_of_variance_sigma_w: D::variable(1e-10, 1),
        dividend_leverage_phi_d: c(3.),
    };
    let report = evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(&spec);
    let prem = report.total_bksy_equity_risk_premium;
    // The local annual premium is linear in current variance and quadratic
    // in the variance shock. These identities also detect hard parameter floors.
    let vol = report.volatility_channel_equity_risk_premium.val;
    assert!((prem.d1[0] * 1e-14 + vol - prem.val).abs() < 1e-25);
    assert!((prem.d1[1] * 1e-10 / vol - 2.).abs() < 2e-14);
    assert!((prem.d2[1][1] * 1e-20 / vol - 2.).abs() < 2e-14);
    let lambda = (1.05 - 1. / 1.01) * 0.99 * 0.045 / (1. - 0.99 * 0.999);
    assert!((report.market_price_of_growth_news_lambda_x.val - lambda).abs() < 1e-14);
    let zero = evaluate_bansal_kiku_shaliastovich_yaron_macro_volatility_lrr(
        &BansalKikuShaliastovichYaronVolatilityLrrSpec {
            spot_macro_variance_sigma2: c(0.),
            volatility_of_variance_sigma_w: c(0.),
            ..spec
        },
    );
    assert_eq!(zero.total_bksy_equity_risk_premium.val, 0.);
    // BKY Table 1, monthly inputs. Solve the wealth and market fixed
    // points independently at full precision before annualizing returns.
    let config = BansalKikuYaronLrrConfig {
        expected_growth_persistence_rho: 0.975,
        stochastic_volatility_persistence_nu: 0.999,
        risk_aversion_gamma: 10.,
        intertemporal_substitution_psi: 1.5,
        dividend_leverage_phi: 2.5,
    };
    let bky = evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&config);
    assert!((bky.wealth_consumption_growth_loading - 12.700_348_645_580_751).abs() < 1e-10);
    assert!((bky.volatility_of_consumption_premium_bps - 276.031_709_316_583_9).abs() < 1e-8);
    assert!((bky.long_run_growth_premium_bps - 204.723_951_208_625_7).abs() < 1e-8);
    assert!((bky.total_lrr_equity_premium_bps - 642.496_460_525_209_6).abs() < 1e-8);
    // This low-risk case has a finite wealth claim but no stationary market price.
    let no_market =
        evaluate_bansal_kiku_yaron_cash_flow_volatility_lrr_sdf(&BansalKikuYaronLrrConfig {
            expected_growth_persistence_rho: 0.95,
            stochastic_volatility_persistence_nu: 0.9985,
            risk_aversion_gamma: 1.05,
            intertemporal_substitution_psi: 1.01,
            dividend_leverage_phi: 3.,
        });
    assert!(no_market.wealth_consumption_growth_loading.is_finite());
    assert!(no_market.total_lrr_equity_premium_bps.is_nan());
}

#[test]
fn damodaran_current_tax_deduction_and_research_asset_use_different_clocks() {
    // Investment Valuation, Illustration 10.3. Amgen's published
    // adjustment is 5594(1−.35) + 3030 − 1694, about 4972 million.
    // Two older expenses with that mean also check newest-first weights.
    let c = Dual2::<1>::from_value;
    let r = try_evaluate_damodaran_rd_capitalization_and_patent_real_option(
        &DamodaranRdCapitalizationRealOptionSpec {
            reported_ebit: c(5594.),
            reported_invested_capital: c(15_000.),
            effective_tax_rate: c(0.35),
            current_rd_expense: Dual2::variable(3030., 0),
            historical_rd_expenses: vec![c(2000.), c(1388.)],
            patent_project_pv: c(10.),
            patent_development_cost: c(10.),
            patent_life_years: c(5.),
            project_volatility: c(0.35),
            risk_free_rate: c(0.05),
            abandonment_salvage_value: c(0.),
        },
    )
    .unwrap();
    assert_eq!(r.current_rd_amortization.val, 1694.);
    assert_eq!(r.unamortized_research_asset.val, 4030.);
    assert_eq!(r.adjusted_operating_ebit.val, 6930.);
    let nopat = r.rd_adjusted_after_tax_roic * r.adjusted_invested_capital;
    assert!((nopat.val - 4972.1).abs() < 1e-12);
    assert!((nopat.d1[0] - 1.).abs() < 5e-16 && nopat.d2[0][0].abs() < 1e-19);
}

#[test]
fn patent_at_forward_and_worthless_salvage_follow_cash_units() {
    let c = Dual2::<1>::from_value;
    for value in [1e-180, 1., 1e180] {
        let model = |salvage| {
            try_evaluate_damodaran_rd_capitalization_and_patent_real_option(
                &DamodaranRdCapitalizationRealOptionSpec {
                    reported_ebit: c(120.),
                    reported_invested_capital: c(800.),
                    effective_tax_rate: c(0.25),
                    current_rd_expense: c(50.),
                    historical_rd_expenses: vec![c(45.), c(40.), c(35.)],
                    patent_project_pv: c(value),
                    patent_development_cost: c(value),
                    patent_life_years: c(4.),
                    project_volatility: Dual2::variable(1., 0) * 1e-20,
                    risk_free_rate: c(0.25),
                    abandonment_salvage_value: c(salvage),
                },
            )
            .unwrap()
        };
        let r = model(value);
        let unit = (-1_f64).exp() * 2e-20 / (2. * std::f64::consts::PI).sqrt();
        for v in [
            r.patent_commercialization_option_value,
            r.abandonment_put_option_value,
        ] {
            assert!((v.val / value / unit - 1.).abs() < 1e-14);
            assert!((v.d1[0] / value / unit - 1.).abs() < 1e-14);
        }
        assert_eq!(model(0.).abandonment_put_option_value.val, 0.);
    }
}

#[test]
fn economic_profit_and_cash_flow_preserve_a_positive_perpetuity_spread() {
    let c = Dual2::<1>::from_value;
    let gap = 2f64.powi(-40);
    for cash in [1e-180, 1., 1e180] {
        let w = Dual2::variable(0.125, 0);
        let r = evaluate_koller_mckinsey_kvd_dcf_and_eva_valuation(
            &KollerMckinseyKvdEvaValuationSpec {
                invested_capital_0: c(64. * cash),
                noplat_1: c(8. * cash),
                ronic: c(0.25),
                wacc: w,
                perpetual_growth_g: c(0.125 - gap),
                net_debt: c(0.),
                diluted_shares: c(1.),
            },
        );
        let value = 4. / gap + 32.;
        for v in [
            r.kvd_dcf_enterprise_value,
            r.economic_profit_eva_enterprise_value,
        ] {
            assert!((v.val / cash / value - 1.).abs() < 2e-14);
            assert!((v.d1[0] / cash * gap / value + 1.).abs() < 2e-14);
            assert!((v.d2[0][0] / cash * gap * gap / value - 2.).abs() < 2e-14);
        }
        assert!(r.dcf_eva_equivalence_error.val / cash / value < 2e-14);
    }
    let g = 0.1_f64;
    for w in [0.2, 0.5] {
        let r = evaluate_koller_mckinsey_kvd_dcf_and_eva_valuation(
            &KollerMckinseyKvdEvaValuationSpec {
                invested_capital_0: 10.,
                noplat_1: 1.,
                ronic: g.next_up(),
                wacc: w,
                perpetual_growth_g: g,
                net_debt: 0.,
                diluted_shares: 1.,
            },
        );
        let value = (g.next_up() - g) / g.next_up() / (w - g);
        for v in [
            r.kvd_dcf_enterprise_value,
            r.economic_profit_eva_enterprise_value,
        ] {
            assert!((v / value - 1.).abs() < 1e-14, "{v} {value}");
        }
    }
}

#[test]
fn state_price_bound_survives_tiny_time_discount_and_risk_aversion() {
    let model = |beta, gamma| {
        evaluate_mascolell_cochrane_arrow_debreu_sdf(&MasColellCochraneArrowDebreuSdfSpec {
            state_probabilities: [0.25, 0.5, 0.25],
            consumption_growth_ratios: [0.5, 1., 2.],
            equity_payoff_states: [1., 2., 3.],
            subjective_discount_beta: beta,
            crra_risk_aversion_gamma: gamma,
        })
    };
    let base = model(1., 1.);
    let r = model(1e-180, 1.);
    assert!((r.equity_sharpe_ratio - base.equity_sharpe_ratio).abs() < 2e-15);
    assert!((r.sdf_volatility_to_mean_ratio - base.sdf_volatility_to_mean_ratio).abs() < 2e-15);
    assert!((r.ccapm_equity_risk_premium * 1e-180 - base.ccapm_equity_risk_premium).abs() < 5e-15);
    for gamma in [1e-20, 1e-180] {
        let r = model(1., gamma);
        let slope = std::f64::consts::LN_2 / 2f64.sqrt();
        assert!((r.sdf_volatility_to_mean_ratio / gamma - slope).abs() < 1e-15);
        assert!((r.equity_sharpe_ratio / gamma - slope).abs() < 1e-15);
        assert!((r.ccapm_equity_risk_premium / gamma - std::f64::consts::LN_2 / 4.).abs() < 1e-15);
        let c = Dual2::<1>::from_value;
        let r =
            evaluate_mascolell_cochrane_arrow_debreu_sdf(&MasColellCochraneArrowDebreuSdfSpec {
                state_probabilities: [0.25, 0.5, 0.25].map(c),
                consumption_growth_ratios: [0.5, 1., 2.].map(c),
                equity_payoff_states: [1., 2., 3.].map(c),
                subjective_discount_beta: c(1.),
                crra_risk_aversion_gamma: Dual2::variable(gamma, 0),
            });
        // Reciprocal consumption states have symmetric log growth, so the
        // positive-γ bound is linear plus cubic terms at the origin.
        for value in [r.sdf_volatility_to_mean_ratio, r.equity_sharpe_ratio] {
            assert!((value.d1[0] - slope).abs() < 1e-15);
            assert!(value.d2[0][0].abs() < 1e-15);
        }
    }
}

#[test]
fn consumption_premium_prices_covariance_and_discounts_at_the_supplied_rate() {
    type D = Dual2<2>;
    let c = D::from_value;
    for cov in [-0.0036, 0., 0.0036] {
        let spec = MertonConsumptionCapmSpec {
            consumption_growth: c(0.02),
            consumption_volatility: c(0.018),
            covariance_with_market: D::variable(cov, 0),
            relative_risk_aversion: D::variable(3., 1),
            risk_free_rate: c(-0.02),
            horizon: c(1.5),
        };
        let report = evaluate_merton_consumption_capm_equity_premium(&spec);
        let premium = report.equity_premium;
        assert_eq!(premium.val, 3. * cov);
        assert_eq!(premium.d1, [3., cov]);
        assert_eq!(premium.d2, [[0., 1.], [1., 0.]]);
        assert_eq!(report.stochastic_discount_factor_loading.val, -3. * 0.018);
        // Only the projection on consumption risk is identified by the inputs.
        let sharpe = if cov == 0. {
            0.
        } else {
            cov.signum() * 3. * 0.018
        };
        assert_eq!(report.sharpe_ratio.val, sharpe);
        let longer = evaluate_merton_consumption_capm_equity_premium(&MertonConsumptionCapmSpec {
            consumption_growth: c(-0.12),
            horizon: c(3.),
            ..spec
        });
        assert_eq!(longer.equity_premium.into_parts(), premium.into_parts());
        assert_eq!(report.terminal_discount_factor.val, 0.03f64.exp());
        assert!(
            (longer.terminal_discount_factor.val - report.terminal_discount_factor.val.powi(2))
                .abs()
                < 5e-16
        );
    }
}

#[test]
fn merton_validation_preserves_zero_volatility_and_checks_all_lanes() {
    let c = Dual2::<1>::from_value;
    let mut m = MertonConsumptionCapmSpec {
        consumption_growth: c(0.02),
        consumption_volatility: c(0.018),
        covariance_with_market: c(0.006),
        relative_risk_aversion: c(3.),
        risk_free_rate: c(0.03),
        horizon: c(1.5),
    };
    assert_eq!(m.validate(), Ok(()));
    m.consumption_volatility = Dual2::variable(0., 0);
    assert!(m.validate().is_err());
    m.covariance_with_market = c(0.);
    assert_eq!(m.validate(), Ok(()));
    let premium = evaluate_merton_consumption_capm_equity_premium(&m).equity_premium;
    assert_eq!(premium.d1, [0.]);
    assert_eq!(premium.d2, [[0.]]);
    m.relative_risk_aversion.val = -1.;
    assert!(m.validate().is_err());
    m.relative_risk_aversion.val = 3.;
    m.consumption_volatility.val = -1e-8;
    assert_eq!(
        m.validate(),
        Err("consumption volatility must be non-negative")
    );
    m.consumption_volatility.val = 0.018;
    m.covariance_with_market.d2[0][0] = f64::NAN;
    assert_eq!(m.validate(), Err("non-finite parameter"));
}

#[test]
fn constantinides_duffie_affine_premium_prices_only_aggregate_risk() {
    let c = Dual2::<2>::from_value;
    for (beta, gamma, dc, y0, b, sigma) in [
        (0.985, 4.5, -0.012, 0.0085, 0.65, 0.022),
        (0.75, 0.25, 0., 1e-8, 0.001, 1e-5),
        (0.9999, 2., -0.02, 0., 0.5, 0.),
        (0.99, 2., 0.05, 0.001, 0.1, 0.01),
    ] {
        let r = evaluate_constantinides_duffie_heterogeneous_idiosyncratic_sdf(
            &ConstantinidesDuffieHeterogeneousSdfSpec {
                subjective_discount_factor_beta: c(beta),
                relative_risk_aversion_gamma: c(gamma),
                aggregate_consumption_growth_dc: Dual2::variable(dc, 0),
                baseline_idiosyncratic_variance_y02: c(y0),
                countercyclical_variance_slope_b: c(b),
                aggregate_consumption_volatility_sigma_c: Dual2::variable(sigma, 1),
            },
        );
        let y2 = (y0 + b * (sigma * sigma - dc)).max(0.);
        let curvature = 0.5 * gamma * (gamma + 1.);
        assert!((r.realized_idiosyncratic_variance_y2.val - y2).abs() < 1e-16);
        assert!(
            (r.constantinides_duffie_sdf.val - beta * (curvature * y2 - gamma * dc).exp()).abs()
                < 1e-15
        );
        let price = gamma + curvature * b;
        let premium = r.implied_heterogeneous_equity_premium;
        assert!((premium.val - price * sigma * sigma).abs() < 1e-17);
        assert_eq!(premium.d1[0], 0.);
        assert!((premium.d1[1] - 2. * price * sigma).abs() < 1e-15);
        assert_eq!(premium.d2[1][1], 2. * price);
    }
}

#[test]
fn a_short_dividend_strip_recovers_the_actual_parity_cash_flow_and_duration() {
    let c = Dual2::<2>::from_value;
    for spot in [1.4e-5, 1400.] {
        for t in [1e-18, 1e-5, 1.5] {
            let r = evaluate_van_binsbergen_brandt_koijen_short_dividend_strip_sdf(
                &VanBinsbergenBrandtKoijenStripSdfConfig {
                    index_spot: c(spot),
                    call_option_price: c(spot * 0.01),
                    put_option_price: c(spot * 0.01),
                    option_strike: c(spot),
                    risk_free_rate: c(0.03),
                    short_horizon_risk_premium: c(0.095),
                    long_horizon_risk_premium: c(0.055),
                    risk_premium_mean_reversion: Dual2::variable(0., 1),
                    expected_dividend_growth: c(0.022),
                    strip_maturity: Dual2::variable(t, 0),
                },
            );
            let pv = r.synthetic_dividend_strip_price;
            assert!((pv.val / spot / -(-0.03 * t).exp_m1() - 1.).abs() < 2e-15);
            assert!((pv.d1[0] / spot - 0.03 * (-0.03 * t).exp()).abs() < 1e-16);
            let rp = r.strip_expected_excess_return_bps;
            assert_eq!(rp.val, 950.);
            assert!((rp.d1[1] / t + 200.).abs() < 1e-12);
            assert!((rp.d2[0][1] + 200.).abs() < 1e-12);
            assert!((r.equity_term_structure_slope_bps.val + 400.).abs() < 1e-12);
            assert!((r.implied_strip_yield_bps.val - 1030.).abs() < 1e-12);
        }
    }
}

#[test]
fn cumulative_parity_and_the_dated_equity_yield_value_distinct_cash_flows() {
    let k = 2f64.powi(54);
    let t = 1.5;
    let r = evaluate_van_binsbergen_brandt_koijen_short_dividend_strip_sdf(
        &VanBinsbergenBrandtKoijenStripSdfConfig {
            index_spot: 5.5,
            call_option_price: 0.25,
            put_option_price: k - 4.,
            option_strike: k,
            risk_free_rate: 0.,
            short_horizon_risk_premium: 0.095,
            long_horizon_risk_premium: 0.055,
            risk_premium_mean_reversion: 0.45,
            expected_dividend_growth: 0.022,
            strip_maturity: t,
        },
    );
    assert_eq!(r.synthetic_dividend_strip_price, 5.5 - 4. - 0.25);
    // Discount a unit dividend growing at 2.2% by the integrated premium.
    let integral = 0.055 * t + 0.04 * (1. - (-0.45 * t).exp()) / 0.45;
    let dated = (0.022 * t).exp() * (-integral).exp();
    assert!(((-r.implied_strip_yield_bps * t / 10_000.).exp() - dated).abs() < 1e-15);
}

#[test]
fn gabaix_probability_weights_the_disaster_kernel_before_overflow() {
    let c = Dual2::<1>::from_value;
    // B^(-16) is 2^1024 or 2^1056. The intensity is 1/16 or zero.
    for (n, p, intensity) in [
        (64, f64::from_bits(1 << 46), 0.0625),
        (66, f64::from_bits(1 << 14), 0.0625),
        (66, 0., 0.),
    ] {
        let r = evaluate_gabaix_rare_disaster_resilience(&GabaixRareDisasterResilienceSpec {
            disaster_probability_p: c(p),
            consumption_recovery_in_disaster_b: Dual2::variable(1., 0) * 2f64.powi(-n),
            dividend_recovery_in_disaster_f: c(0.25),
            crra_risk_aversion_gamma: c(16.),
            time_preference_rate_rho: c(0.025),
            normal_growth_rate_g: c(0.02),
            resilience_deviation_h_hat: c(0.),
            resilience_mean_reversion_phi_h: c(0.2),
        });
        let q = r.risk_neutral_disaster_intensity;
        assert!((q.val - intensity).abs() < 1e-15);
        assert!((q.d1[0] + 16. * intensity).abs() < 1e-14);
        assert!((q.d2[0][0] - 272. * intensity).abs() < 1e-13);
        assert!((r.conditional_equity_risk_premium.val - intensity * 0.75).abs() < 1e-15);
        assert!((r.baseline_equity_resilience_h_star.val - intensity * 0.25).abs() < 1e-15);
        assert!(
            r.linearity_generating_price_dividend_ratio
                .all_lanes_finite()
        );
    }
}

#[test]
fn economic_profit_has_no_pole_at_zero_wacc_for_a_declining_firm() {
    let c = Dual2::<1>::from_value;
    for w in [0., 1e-20, -0.005] {
        let r = evaluate_koller_mckinsey_kvd_dcf_and_eva_valuation(
            &KollerMckinseyKvdEvaValuationSpec {
                invested_capital_0: c(10.),
                noplat_1: c(1.),
                ronic: c(0.05),
                wacc: Dual2::variable(w, 0),
                perpetual_growth_g: c(-0.01),
                net_debt: c(0.),
                diluted_shares: c(1.),
            },
        );
        // Annual disinvestment adds 20% to distributable operating profit.
        let spread = w + 0.01;
        for v in [
            r.kvd_dcf_enterprise_value,
            r.economic_profit_eva_enterprise_value,
        ] {
            assert!((v.val * spread - 1.2).abs() < 1e-15);
            assert!((v.d1[0] * spread.powi(2) + 1.2).abs() < 1e-15);
            assert!((v.d2[0][0] * spread.powi(3) - 2.4).abs() < 2e-15);
        }
        assert!(r.dcf_eva_equivalence_error.val < 1e-12);
    }

    // When WACC equals RONIC the value is NOPLAT / RONIC. Even
    // representable enterprise values can have a subnormal first FCF.
    let g = 0.1_f64;
    for (noplat, ronic, growth, wacc, expected) in [
        (1e-308, g.next_up(), g, g.next_up(), 1e-308 / g.next_up()),
        (1e-320, 1e-320, -0.03, 0.01, 0.75),
    ] {
        let r = evaluate_koller_mckinsey_kvd_dcf_and_eva_valuation(
            &KollerMckinseyKvdEvaValuationSpec {
                invested_capital_0: 1.,
                noplat_1: noplat,
                ronic,
                wacc,
                perpetual_growth_g: growth,
                net_debt: 0.,
                diluted_shares: 1.,
            },
        );
        assert!((r.kvd_dcf_enterprise_value / expected - 1.).abs() < 1e-14);
        assert!((r.economic_profit_eva_enterprise_value / expected - 1.).abs() < 1e-14);
    }
}

#[test]
fn habit_and_externality_formulas_preserve_small_positive_inputs() {
    let c = Dual2::<1>::from_value;
    for (gamma, sigma, phi) in [(0.2, 1e-5, 0.87), (2., 1e-5, 0.99999)] {
        let r = evaluate_campbell_cochrane_external_habit_sdf(&CampbellCochraneExternalHabitSpec {
            utility_curvature_gamma: c(gamma),
            consumption_growth_mean_gc: c(0.0189),
            consumption_growth_vol_sigmac: Dual2::variable(sigma, 0),
            log_surplus_persistence_phis: c(phi),
            subjective_discount_rate_rho_time: c(0.0116),
            current_log_surplus_deviation_ds: c(0.),
        });
        let ratio = (gamma / (1. - phi)).sqrt();
        let rf = 0.0116 + gamma * (0.0189 - 0.5 * (1. - phi));
        assert_eq!(r.steady_state_surplus_ratio_sbar.val, sigma * ratio);
        assert_eq!(r.steady_state_surplus_ratio_sbar.d1, [ratio]);
        assert!((r.real_risk_free_rate_rf.val - rf).abs() < 1e-16);
    }

    for (sigma, gamma, sc, sd) in [
        (1.02, 0.97, 1e-5, 1e-3),
        (4., -0.98, 0.022, 0.14),
        (4., 1e-18, 0.022, 0.14),
        (4., 0.2, 0., 0.14),
    ] {
        let r = evaluate_gali_keeping_up_with_the_joneses_consumption_externalities_sdf(
            &GaliKeepingUpWithTheJonesesConfig {
                individual_risk_aversion_sigma: c(sigma),
                consumption_externality_gamma: Dual2::variable(gamma, 0),
                mean_consumption_growth: c(0.019),
                consumption_growth_volatility: c(sc),
                equity_dividend_volatility: c(sd),
            },
        );
        assert_eq!(r.social_effective_risk_aversion.val, sigma - gamma);
        assert_eq!(r.social_effective_risk_aversion.d1, [-1.]);
        let wedge = 0.019 - (sigma - 0.5 * gamma) * sc * sc;
        let bps = r.externality_risk_free_compression_bps;
        assert!((bps.val / (10_000. * gamma) - wedge).abs() < 1e-16);
        assert!((bps.d2[0][0] / 10_000. - sc * sc).abs() < 1e-16);
        let erp = (sigma - gamma) * 0.75 * sc * sd;
        assert!((r.gali_externality_equity_premium_bps.val / 10_000. - erp).abs() < 1e-16);
    }
}

#[test]
fn the_kalman_innovation_accounts_for_the_resolved_growth_variance() {
    let c = Dual2::<1>::from_value;
    for (kappa, sigma, precision) in [
        (0.14, 0.016, 0.),
        (0.14, 0.016, 1.85),
        (0.14, 0.016, 1e16),
        (1e-200, 1e-200, 1.),
        (1e-300, 1e-100, 0.),
    ] {
        let x = Dual2::variable(1., 0);
        let r = evaluate_ai_information_quality_long_run_risk_sdf(&AiInformationQualityLrrConfig {
            growth_mean_reversion_kappa: c(kappa),
            latent_growth_volatility: x * sigma,
            signal_information_precision: c(precision),
            risk_aversion_gamma: c(8.),
            intertemporal_substitution_psi: c(1.5),
        });
        let q = r.kalman_posterior_growth_variance / sigma;
        let z = r.filtered_growth_innovation_vol / sigma;
        // Stationarity splits innovation variance into filtering error and
        // changes to the conditional mean, Eqs. (19) and (20) for rho=0.
        let balance = x * x - q * (2. * kappa / sigma) - z * z;
        assert!(balance.val.abs() < 1e-14);
        assert!(balance.d1[0].abs() < 1e-14);
        assert!(balance.d2[0][0].abs() < 1e-13);
        assert!((z.val - q.val * precision.sqrt()).abs() < 1e-14);
    }
}

#[test]
fn posterior_growth_and_belief_volatility_avoid_intermediate_overflow() {
    for (p, h, l, sigma) in [
        (1f64.next_down(), 2f64.powi(-54), -1., 0.2),
        (1e-310, 0.05, 0.01, 1e-312),
    ] {
        let r =
            evaluate_veronesi_bayesian_regime_learning_sdf(&VeronesiBayesianLearningSdfConfig {
                high_growth_posterior_prob: p,
                high_state_growth_rate: h,
                low_state_growth_rate: l,
                dividend_signal_volatility: sigma,
                regime_switching_intensity: 0.2,
                investor_risk_aversion: 4.,
            });
        let growth = p * h + (1. - p) * l;
        let vol = (p / sigma) * (1. - p) * (h - l);
        assert!((r.filtered_expected_growth / growth - 1.).abs() < 1e-15);
        assert!((r.posterior_belief_volatility / vol - 1.).abs() < 1e-15);
    }
}

#[test]
fn the_markov_tree_prices_both_states_and_matches_two_period_path_moments() {
    type D = Dual2<2>;
    let c = D::from_value;
    let (p, q) = (0.92, 0.68);
    let growth = [D::variable(0.028, 0), c(-0.035)];
    let gamma = D::variable(4.2, 1);
    let r = evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(
        &CecchettiLamMarkMarkovSwitchingConfig {
            expansion_growth_rate: growth[0],
            contraction_growth_rate: growth[1],
            expansion_persistence_prob: c(p),
            contraction_persistence_prob: c(q),
            relative_risk_aversion_gamma: gamma,
        },
    );
    let v = [
        r.expansion_price_dividend_ratio,
        r.contraction_price_dividend_ratio,
    ];
    let prob = [[p, 1. - p], [1. - q, q]];
    let stationary = [(1. - q) / (2. - p - q), (1. - p) / (2. - p - q)];
    let m = growth.map(|mu| (-gamma * mu).exp() * 0.96);
    let returns =
        v.map(|price| std::array::from_fn::<_, 2, _>(|j| growth[j].exp() * (v[j] + 1.) / price));
    let zero = |x: D| {
        assert!(x.val.abs() < 1e-11, "{x:?}");
        assert!(x.d1.iter().all(|v| v.abs() < 1e-9), "{x:?}");
        assert!(x.d2.iter().flatten().all(|v| v.abs() < 1e-7), "{x:?}");
    };
    let (mut mean, mut risk_free) = (D::zero(), D::zero());
    for i in 0..2 {
        let [a, b] = prob[i];
        let [h, l] = returns[i];
        zero(h * m[0] * a + l * m[1] * b - 1.);
        mean += (h * a + l * b) * stationary[i];
        risk_free += c(stationary[i]) / (m[0] * a + m[1] * b);
    }
    zero(r.markov_regime_equity_premium_bps * 1e-4 - (mean - risk_free));
    // This claim hedges bad states. The equilibrium premium is negative.
    assert!((r.markov_regime_equity_premium_bps.val + 70.8394563581899).abs() < 1e-10);
    let (mut cov, mut var) = (D::zero(), D::zero());
    for i in 0..2 {
        for j in 0..2 {
            let first = returns[i][j] - mean;
            let weight = stationary[i] * prob[i][j];
            var += first * first * weight;
            for k in 0..2 {
                cov += first * (returns[j][k] - mean) * (weight * prob[j][k]);
            }
        }
    }
    zero(r.equilibrium_return_autocorrelation - cov / var);
}

#[test]
fn log_utility_and_deterministic_growth_fix_the_markov_tree_limits() {
    let model = |high, low, p, q, gamma| {
        evaluate_cecchetti_lam_mark_markov_switching_dividend_sdf(
            &CecchettiLamMarkMarkovSwitchingConfig {
                expansion_growth_rate: high,
                contraction_growth_rate: low,
                expansion_persistence_prob: p,
                contraction_persistence_prob: q,
                relative_risk_aversion_gamma: gamma,
            },
        )
    };
    for (p, q) in [(0.92, 0.68), (0.5, 0.5), (0.02, 0.30)] {
        let r = model(0.028, -0.035, p, q, 1.);
        // Log utility gives P/D = β/(1−β) and returns proportional to growth.
        assert!((r.expansion_price_dividend_ratio - 24.).abs() < 1e-12);
        assert!((r.contraction_price_dividend_ratio - 24.).abs() < 1e-12);
        assert!((r.equilibrium_return_autocorrelation - (p + q - 1.)).abs() < 1e-14);
    }
    let flat = model(0.005, 0.005, 0.92, 0.68, 4.2);
    assert_eq!(flat.markov_regime_equity_premium_bps, 0.);
    assert_eq!(flat.equilibrium_return_autocorrelation, 0.);
    // Even when 1−q rounds to one, q times marginal utility is material.
    // For log utility E[R] and Rf are the arithmetic and harmonic means
    // of gross growth, respectively, divided by β.
    let (p, q, loss) = (0.9, 1e-20, (-40_f64).exp());
    let rare = model(0., -40., p, q, 1.);
    let excess = |h: f64, l: f64| h + l * loss - 1. / (h + l / loss);
    let mean = ((1. - q) * excess(p, 1. - p) + (1. - p) * excess(1. - q, q)) / (2. - p - q);
    assert!((rare.markov_regime_equity_premium_bps * 0.96e-4 - mean).abs() < 1e-14);
    // Equal-state Gordon ratio 1 / expm1(μ − log β), evaluated at
    // 75 digits using the binary inputs β = 0.96 and μ below.
    let mu = -0.04082199452024517;
    let near = model(mu, mu, 0.92, 0.68, 2.);
    assert!((near.expansion_price_dividend_ratio / 100_001_645_379_030.98 - 1.).abs() < 1e-13);
    let divergent = model(-0.1, -0.2, 0.92, 0.68, 4.2);
    assert!(divergent.expansion_price_dividend_ratio.is_nan());
    assert!(divergent.markov_regime_equity_premium_bps.is_nan());
}

#[test]
fn the_lognormal_dividend_tree_prices_the_levered_shock_and_reports_log_premia() {
    type D = Dual2<2>;
    let c = D::from_value;
    let model = |beta, gamma, lambda, sigma| {
        evaluate_lucas_mehra_prescott_endowment_tree_equity_premium(
            &LucasMehraPrescottEndowmentTreeSpec {
                mean_consumption_growth_mu_c: c(0.018),
                consumption_growth_vol_sigma_c: D::variable(sigma, 0),
                dividend_consumption_leverage_lambda: c(lambda),
                crra_risk_aversion_gamma: c(gamma),
                subjective_discount_factor_beta: D::variable(beta, 1),
                historical_observed_equity_premium: c(0.0618),
            },
        )
    };
    for vol in [0., 0.1] {
        let v = model(0.96, 1., 1., vol).lucas_tree_price_dividend_ratio;
        assert!((v.val - 24.).abs() < 1e-12);
        assert_eq!((v.d1[0], v.d2[0][0]), (0., 0.));
        assert!((v.d1[1] - 625.).abs() < 1e-10);
        assert!((v.d2[1][1] - 31_250.).abs() < 1e-8);
    }

    // E[R] = (1 + D/P) E[D'/D]. Income and consumption have
    // equal log drift. The return's log variance is λ²σ².
    let r = model(0.99, 2.5, 3., 0.036);
    let v = r.lucas_tree_price_dividend_ratio;
    assert!((v.val - 26.611914106861743).abs() < 1e-12);
    let vol = D::variable(0.036, 0) * 3.;
    let gross = (D::one() + D::one() / v) * (vol * vol * 0.5 + 0.018).exp();
    let error =
        gross.ln() - r.equilibrium_log_risk_free_rate - r.theoretical_crra_equity_risk_premium;
    assert!(error.val.abs() < 1e-15);
    assert!(error.d1.iter().all(|e| e.abs() < 1e-14));
    assert!(error.d2.iter().flatten().all(|e| e.abs() < 1e-12));
    let divergent = model(0.96, 1., 10., 0.1);
    assert!(divergent.lucas_tree_price_dividend_ratio.val.is_nan());
    assert!(divergent.equilibrium_log_risk_free_rate.all_lanes_finite());
}

#[test]
fn gabaix_prices_require_a_positive_discount_spread_in_all_three_reports() {
    // At gamma = 1 the growth terms cancel. With B = 1/4 and F = 1/2
    // the baseline resilience equals p, so the exact spread is rho - p.
    for rho in [0.0625, 0.125, 0.125_f64.next_up(), 0.25] {
        let a = evaluate_gabaix_rare_disaster_resilience(&GabaixRareDisasterResilienceSpec {
            disaster_probability_p: 0.125,
            consumption_recovery_in_disaster_b: 0.25,
            dividend_recovery_in_disaster_f: 0.5,
            crra_risk_aversion_gamma: 1.,
            time_preference_rate_rho: rho,
            normal_growth_rate_g: 0.,
            resilience_deviation_h_hat: 0.,
            resilience_mean_reversion_phi_h: 0.25,
        });
        let b = evaluate_gabaix_variable_rare_disaster_resilience_equity_puzzle(
            &GabaixVariableRareDisasterSpec {
                risk_aversion_gamma: 1.,
                time_preference_rho: rho,
                normal_consumption_growth_gc: 0.,
                consumption_volatility_sigma_c: 0.,
                current_disaster_probability_pt: 0.125,
                baseline_disaster_probability_p_star: 0.125,
                consumption_disaster_recovery_bc: 0.25,
                dividend_disaster_recovery_fd: 0.5,
                resilience_mean_reversion_phi_h: 0.25,
            },
        );
        let c = evaluate_gabaix_rare_disasters_time_varying_resilience_equity_premium(
            &GabaixRareDisastersResilienceSpec {
                subjective_discount_rate_rho: rho,
                relative_risk_aversion_gamma: 1.,
                normal_consumption_growth_g_c: 0.,
                normal_consumption_volatility_sigma_c: 0.,
                disaster_probability_p: 0.125,
                consumption_recovery_fraction_b_c: 0.25,
                dividend_recovery_fraction_b_d: 0.5,
                resilience_mean_reversion_phi_h: 0.25,
            },
        );
        assert_eq!(a.effective_equity_discount_rate_delta_d, rho - 0.125);
        for premium in [
            a.conditional_equity_risk_premium,
            b.conditional_equity_risk_premium,
            c.rare_disaster_equity_risk_premium,
        ] {
            assert_eq!(premium, 0.25);
        }
        for pd in [
            a.linearity_generating_price_dividend_ratio,
            b.equilibrium_price_dividend_ratio,
            c.gabaix_equilibrium_price_dividend_ratio,
        ] {
            if rho <= 0.125 {
                assert!(pd.is_nan(), "{rho} gave {pd}");
            } else {
                assert_eq!(pd, 1. / (rho - 0.125));
            }
        }
    }
}

#[test]
fn gabaix_retains_the_positive_price_at_the_resilience_boundary() {
    let c = Dual2::<1>::from_value;
    let s = GabaixRareDisasterResilienceSpec {
        disaster_probability_p: c(0.5),
        consumption_recovery_in_disaster_b: c(0.5),
        dividend_recovery_in_disaster_f: c(0.5),
        crra_risk_aversion_gamma: c(1.),
        time_preference_rate_rho: Dual2::variable(2_f64.powi(-60), 0),
        normal_growth_rate_g: c(0.),
        resilience_deviation_h_hat: c(-0.25),
        resilience_mean_reversion_phi_h: c(0.25),
    };
    let price = |spec| {
        evaluate_gabaix_rare_disaster_resilience(&spec).linearity_generating_price_dividend_ratio
    };
    // (1 - phi / (rho+phi)) / rho = 1 / (rho+phi).
    let r = price(s);
    assert_eq!(r.val, 4.);
    assert_eq!(r.d1, [-16.]);
    assert_eq!(r.d2, [[128.]]);
    for x in [-1e-10, 1.001, f64::NAN] {
        assert!(
            price(GabaixRareDisasterResilienceSpec {
                disaster_probability_p: c(x),
                ..s
            })
            .val
            .is_nan()
        );
    }
    assert!(
        price(GabaixRareDisasterResilienceSpec {
            resilience_deviation_h_hat: c(-0.4),
            ..s
        })
        .val
        .is_nan()
    );
}

#[test]
fn gabaix_discount_spread_retains_growth_after_baseline_resilience_cancels() {
    let c = Dual2::<1>::from_value;
    let growth = 2_f64.powi(-60);
    // F B^(-gamma) = 2, so H* = p = rho, leaving only (gamma-1)g.
    let r = evaluate_gabaix_rare_disaster_resilience(&GabaixRareDisasterResilienceSpec {
        disaster_probability_p: c(0.125),
        consumption_recovery_in_disaster_b: c(0.5),
        dividend_recovery_in_disaster_f: c(0.5),
        crra_risk_aversion_gamma: c(2.),
        time_preference_rate_rho: c(0.125),
        normal_growth_rate_g: Dual2::variable(growth, 0),
        resilience_deviation_h_hat: c(0.),
        resilience_mean_reversion_phi_h: c(0.125),
    });
    let d = r.effective_equity_discount_rate_delta_d;
    assert_eq!((d.val, d.d1[0]), (growth, 1.));
    let pd = r.linearity_generating_price_dividend_ratio;
    assert_eq!(pd.val, 1. / growth);
    assert_eq!(pd.d1[0], -1. / growth.powi(2));
    assert_eq!(pd.d2[0][0], 2. / growth.powi(3));
}

#[test]
fn gabaix_disaster_recoveries_can_cancel_before_rounding() {
    // At F = B^gamma the current and baseline resilience are exactly zero.
    let s = GabaixRareDisasterResilienceSpec {
        disaster_probability_p: 0.5,
        consumption_recovery_in_disaster_b: 0.75,
        dividend_recovery_in_disaster_f: 0.5625,
        crra_risk_aversion_gamma: 2.,
        time_preference_rate_rho: 2_f64.powi(-120),
        normal_growth_rate_g: 0.,
        resilience_deviation_h_hat: -0.25,
        resilience_mean_reversion_phi_h: 0.25,
    };
    let r = evaluate_gabaix_rare_disaster_resilience(&s);
    assert_eq!(r.baseline_equity_resilience_h_star, 0.);
    assert_eq!(r.linearity_generating_price_dividend_ratio, 4.);
    // The true spread is positive even though H* rounds to exactly rho.
    let r = evaluate_gabaix_rare_disaster_resilience(&GabaixRareDisasterResilienceSpec {
        consumption_recovery_in_disaster_b: 0.72,
        dividend_recovery_in_disaster_f: 0.25,
        crra_risk_aversion_gamma: 8.,
        time_preference_rate_rho: 1.230812573836653,
        resilience_deviation_h_hat: 0.,
        ..s
    });

    let ratio = r.linearity_generating_price_dividend_ratio;
    assert!((ratio / 1.8676359725964676e16 - 1.).abs() < 5e-14);
    assert_eq!(r.baseline_equity_resilience_h_star, 1.230812573836653);
}

#[test]
fn gabaix_tiny_dividend_losses_keep_finite_jump_premia() {
    // The intensity is 2^1039 but the loss is only 2^-53, or zero.
    for fd in [1_f64.next_down(), 1.] {
        let r = evaluate_gabaix_rare_disaster_resilience(&GabaixRareDisasterResilienceSpec {
            disaster_probability_p: 0.5,
            consumption_recovery_in_disaster_b: 2_f64.powi(-65),
            dividend_recovery_in_disaster_f: fd,
            crra_risk_aversion_gamma: 16.,
            time_preference_rate_rho: 0.02,
            normal_growth_rate_g: 0.02,
            resilience_deviation_h_hat: 0.,
            resilience_mean_reversion_phi_h: 0.25,
        });
        let (premium, skew) = if fd == 1. {
            (0., 0.)
        } else {
            (2_f64.powi(986), 2_f64.powi(933))
        };
        assert_eq!(r.conditional_equity_risk_premium, premium);
        assert_eq!(r.disaster_jump_variance_skew_premium, skew);
    }
}

#[test]
fn wachter_disaster_model_matches_oracle_consumption_limit_and_zero_vol_dual2() {
    use ql_ad::{TapeScope, TapeVar};

    // Equal normal-time drifts and a fixed 22% jump, with beta from Table I.
    let base = WachterDisasterVolatilitySpec {
        current_disaster_intensity_lambda: 0.0355,
        long_run_disaster_intensity_lambda_bar: 0.0355,
        intensity_mean_reversion_kappa: 0.08,
        intensity_volatility_sigma_lambda: 0.067,
        diffusive_consumption_volatility_sigma_c: 0.02,
        relative_risk_aversion_gamma: 3.0,
        disaster_contraction_fraction_b: 0.22,
        dividend_leverage_phi: 2.6,
    };
    let legacy = evaluate_wachter_time_varying_disaster_intensity_equity_volatility(&base);
    let checked = base.try_with_time_preference(0.012).unwrap();
    assert_eq!(legacy, checked);
    let w_jump = 0.78_f64.powi(-2) - 1.0;
    let riccati_res = 0.5 * (legacy.wealth_intensity_loading_b_lambda * 0.067).powi(2)
        - (0.08 + 0.012) * legacy.wealth_intensity_loading_b_lambda
        + w_jump;
    assert!(riccati_res.abs() < 1e-15);
    assert!((legacy.wealth_intensity_loading_b_lambda - 8.950878999633).abs() < 1e-11);
    assert!((legacy.equity_intensity_loading_b_eq - (-5.707017596971)).abs() < 1e-11);
    assert!((legacy.equilibrium_equity_return_volatility - 0.126226457794).abs() < 1e-11);
    assert!((legacy.equilibrium_equity_risk_premium - 0.029965414804).abs() < 1e-11);

    // Consumption claim (phi = 1). P/D = 1/beta is independent of lambda_t, so b_eq = 0.
    let c = Dual2::<1>::from_value;
    for beta_val in [0.012, 0.03] {
        let claim = WachterDisasterVolatilitySpec {
            current_disaster_intensity_lambda: c(0.0355),
            long_run_disaster_intensity_lambda_bar: c(0.0355),
            intensity_mean_reversion_kappa: c(0.08),
            intensity_volatility_sigma_lambda: Dual2::variable(0.067, 0),
            diffusive_consumption_volatility_sigma_c: c(0.02),
            relative_risk_aversion_gamma: c(3.0),
            disaster_contraction_fraction_b: c(0.22),
            dividend_leverage_phi: c(1.0),
        }
        .try_with_time_preference(c(beta_val))
        .unwrap();
        assert_eq!(claim.equity_intensity_loading_b_eq.val, 0.0);
        assert_eq!(claim.equity_intensity_loading_b_eq.d1[0], 0.0);
        assert_eq!(claim.equity_intensity_loading_b_eq.d2[0][0], 0.0);
        let expected_vol = (0.02_f64.powi(2) + 0.0355 * 0.22_f64.powi(2)).sqrt();
        let expected_erp = 3.0 * 0.02_f64.powi(2) + 0.0355 * (0.78_f64.powi(-3) - 1.0) * 0.22;
        assert!((claim.equilibrium_equity_return_volatility.val - expected_vol).abs() < 1e-15);
        assert!((claim.equilibrium_equity_risk_premium.val - expected_erp).abs() < 1e-15);
    }

    // Zero intensity volatility still has second-order risk.
    let zero_vol = WachterDisasterVolatilitySpec {
        current_disaster_intensity_lambda: c(0.0355),
        long_run_disaster_intensity_lambda_bar: c(0.0355),
        intensity_mean_reversion_kappa: c(0.08),
        intensity_volatility_sigma_lambda: Dual2::variable(0.0, 0),
        diffusive_consumption_volatility_sigma_c: c(0.02),
        relative_risk_aversion_gamma: c(3.0),
        disaster_contraction_fraction_b: c(0.22),
        dividend_leverage_phi: c(2.6),
    }
    .try_with_time_preference(c(0.012))
    .unwrap();
    let bl = zero_vol.wealth_intensity_loading_b_lambda;
    let be = zero_vol.equity_intensity_loading_b_eq;
    assert!((bl.val - 6.99625532401452).abs() < 1e-13);
    assert!(bl.d1[0].abs() < 1e-15);
    assert!((bl.d2[0][0] - 532.039006073930).abs() < 1e-10);
    assert!((be.val - (-4.768821145493395)).abs() < 1e-13);
    assert!(be.d1[0].abs() < 1e-15);
    assert!((be.d2[0][0] - (-287.12058376900757)).abs() < 1e-10);
    assert!(
        zero_vol
            .equilibrium_equity_return_volatility
            .all_lanes_finite()
    );
    assert!(zero_vol.equilibrium_equity_risk_premium.all_lanes_finite());

    // Domain errors leave the active tape intact.
    let guard = TapeScope::guard_with_hessian();
    let lam_var = TapeScope::with_active(|t| t.input(0.0355));
    let tc = TapeVar::from_f64;
    let before = TapeScope::with_active(|t| t.len());
    let tape_base = WachterDisasterVolatilitySpec {
        current_disaster_intensity_lambda: lam_var,
        long_run_disaster_intensity_lambda_bar: tc(0.0355),
        intensity_mean_reversion_kappa: tc(0.08),
        intensity_volatility_sigma_lambda: tc(0.067),
        diffusive_consumption_volatility_sigma_c: tc(0.02),
        relative_risk_aversion_gamma: tc(3.0),
        disaster_contraction_fraction_b: tc(0.22),
        dividend_leverage_phi: tc(2.6),
    };
    let invalid_cases = [
        (tape_base, tc(0.0)),
        (
            WachterDisasterVolatilitySpec {
                disaster_contraction_fraction_b: tc(1.0),
                ..tape_base
            },
            tc(0.012),
        ),
        (
            WachterDisasterVolatilitySpec {
                intensity_volatility_sigma_lambda: tc(0.5),
                ..tape_base
            },
            tc(0.012),
        ),
        (
            WachterDisasterVolatilitySpec {
                intensity_mean_reversion_kappa: tc(0.0),
                intensity_volatility_sigma_lambda: tc(0.0),
                ..tape_base
            },
            tc(0.012),
        ),
        (
            WachterDisasterVolatilitySpec {
                relative_risk_aversion_gamma: tc(-1.),
                ..tape_base
            },
            tc(0.01),
        ),
        (
            WachterDisasterVolatilitySpec {
                dividend_leverage_phi: tc(0.5),
                ..tape_base
            },
            tc(0.012),
        ),
    ];
    for (bad_spec, beta_bad) in invalid_cases {
        let err = bad_spec.try_with_time_preference(beta_bad).unwrap_err();
        assert!(matches!(err, ModelsError::InvalidInput(_)));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    let no_disaster = WachterDisasterVolatilitySpec {
        diffusive_consumption_volatility_sigma_c: tc(0.25),
        disaster_contraction_fraction_b: tc(0.0),
        dividend_leverage_phi: tc(15.0),
        ..tape_base
    };
    assert!(
        no_disaster
            .try_with_growth_and_discount(tc(0.0252), tc(0.01))
            .is_err()
    );
    assert!(
        tape_base
            .try_with_growth_and_discount(tc(0.0252), tc(0.012))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let bad_legacy = evaluate_wachter_time_varying_disaster_intensity_equity_volatility(
        &WachterDisasterVolatilitySpec {
            intensity_volatility_sigma_lambda: 0.5,
            ..base
        },
    );
    assert!(bad_legacy.wealth_intensity_loading_b_lambda.is_nan());
    assert!(bad_legacy.equity_intensity_loading_b_eq.is_nan());
    assert!(bad_legacy.equilibrium_equity_return_volatility.is_nan());
    assert!(bad_legacy.equilibrium_equity_risk_premium.is_nan());
    let out = lam_var * lam_var;
    assert!((guard.stop().unwrap().gradient_from(out).gradient(lam_var) - 0.071).abs() < 1e-15);
}

#[test]
fn wachter_deterministic_intensity_prices_early_and_late_strips() {
    // At lambda = lambda_bar and sigma_lambda = 0 the strip weight is
    // exp(-alpha t), and b(t) = -J (1 - exp(-k t)) / k.
    let j = (1. - 0.78_f64.powf(1.6)) / 0.78_f64.powi(2);
    let alpha = 0.012 + 1.6 * 3. * 0.02_f64.powi(2) + 0.0355 * j;
    let c = Dual2::<2>::from_value;
    for k in [1e-12, 1e-4, 0.08, 10., 100.] {
        let x = WachterDisasterVolatilitySpec {
            current_disaster_intensity_lambda: c(0.0355),
            long_run_disaster_intensity_lambda_bar: c(0.0355),
            intensity_mean_reversion_kappa: Dual2::variable(k, 0),
            intensity_volatility_sigma_lambda: Dual2::variable(0., 1),
            diffusive_consumption_volatility_sigma_c: c(0.02),
            relative_risk_aversion_gamma: c(3.),
            disaster_contraction_fraction_b: c(0.22),
            dividend_leverage_phi: c(2.6),
        }
        .try_with_time_preference(c(0.012))
        .unwrap()
        .equity_intensity_loading_b_eq;
        let rate = k + alpha;
        assert!((x.val * rate / j + 1.).abs() < 5e-14);
        assert!((x.d1[0] * rate.powi(2) / j - 1.).abs() < 5e-14);
        assert!((x.d2[0][0] * rate.powi(3) / j + 2.).abs() < 1e-12);
        assert_eq!(x.d1[1], 0.);
        // Laplace transform of the variance perturbation in A27.
        if k == 1e-12 {
            assert!((x.d2[1][1] + 3_499.813_021_514_854_6).abs() < 1e-9);
        }
    }
}

#[test]
fn wachter_power_dividend_prices_and_mixed_risk_match_strip_moments() {
    // Table I normal-time drift, with a single 25% jump in place of
    // the paper's empirical distribution. A 22% jump makes G divergent.
    let c = Dual2::<2>::from_value;
    let model = WachterDisasterVolatilitySpec {
        current_disaster_intensity_lambda: Dual2::variable(0.0355, 1),
        long_run_disaster_intensity_lambda_bar: c(0.0355),
        intensity_mean_reversion_kappa: c(0.08),
        intensity_volatility_sigma_lambda: c(0.067),
        diffusive_consumption_volatility_sigma_c: c(0.02),
        relative_risk_aversion_gamma: c(3.),
        disaster_contraction_fraction_b: c(0.25),
        dividend_leverage_phi: c(2.6),
    };
    let r = model
        .try_with_growth_and_discount(Dual2::variable(0.0252, 0), c(0.012))
        .unwrap();
    // G'/G = E[b(t)]. The first and second partials are joint central
    // moments with (phi-1)t and b(t), integrated at 66 decimal digits.
    let b = r.equity_intensity_loading_b_eq;
    assert!((b.val + 10.990_123_813_493_103).abs() < 2e-13);
    assert!((b.d1[0] + 235.751_722_753_454_35).abs() < 2e-11);
    assert!((b.d1[1] - 6.580_208_987_613_106).abs() < 2e-12);
    assert!((b.d2[0][0] + 9_248.784_343_747_976).abs() < 2e-9);
    assert!((b.d2[0][1] + 1_090.571_551_769_305_7).abs() < 2e-10);
    assert!((b.d2[1][1] - 42.529_768_377_813_21).abs() < 2e-11);
    assert!((r.equilibrium_equity_return_volatility.val - 0.178_323_075_419_334_86).abs() < 1e-14);
    assert!((r.equilibrium_equity_risk_premium.val - 0.049_620_536_212_386_5).abs() < 1e-14);
    assert!(
        WachterDisasterVolatilitySpec {
            disaster_contraction_fraction_b: c(0.22),
            ..model
        }
        .try_with_growth_and_discount(c(0.0252), c(0.012))
        .is_err()
    );
}
