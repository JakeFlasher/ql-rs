use ql_ad::{Dual2, Real};
use ql_curves::*;

type D = Dual2<1>;
fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual:.17e} vs {expected:.17e}"
    );
}

#[test]
fn continuous_treasury_coupon_matches_discount_integral() {
    // Independent integration of GSW eq. 21, followed by eq. 8.
    for (t, tau1, tau2, zero, par) in [
        (10., 1.8, 6.5, 0.04304897258737687, 0.04305361705743172),
        (0.25, 1.8, 6.5, 0.034748679657075954, 0.03474624785746001),
        (30., 0.025, 9., 0.04246876191351427, 0.042386493018777595),
    ] {
        let r = evaluate_gurkaynak_sack_wright_svensson_treasury_forward_curve(
            &GswSvenssonTreasuryCurveSpec {
                svensson_beta0: 0.045,
                svensson_beta1: -0.012,
                svensson_beta2: 0.018,
                svensson_beta3: -0.010,
                svensson_tau1: tau1,
                svensson_tau2: tau2,
                maturity_years_t: t,
                on_the_run_par_yield_y_otr: par,
            },
        );
        near(r.svensson_zero_coupon_yield, zero, 3e-16);
        near(r.off_the_run_implied_par_yield, par, 3e-15);
        near(r.off_the_run_liquidity_spread_bps, 0., 3e-11);
    }
}

#[test]
fn flat_continuous_coupon_retains_sign_and_atm_sensitivities() {
    let c = D::from_value;
    for rate in [-0.08, -1e-18, 0., 1e-18, 0.12] {
        let r = evaluate_gurkaynak_sack_wright_svensson_treasury_forward_curve(
            &GswSvenssonTreasuryCurveSpec {
                svensson_beta0: D::variable(rate, 0),
                svensson_beta1: c(0.),
                svensson_beta2: c(0.),
                svensson_beta3: c(0.),
                svensson_tau1: c(2.),
                svensson_tau2: c(5.),
                maturity_years_t: c(10.),
                on_the_run_par_yield_y_otr: c(rate),
            },
        )
        .off_the_run_implied_par_yield;
        near(r.val, rate, 3e-15 * rate.abs());
        near(r.d1[0], 1., 3e-14);
        near(r.d2[0][0], 0., 2e-13);
    }
}

fn gaussian<T: Real>(k: T, sigma: T, t: T) -> JoslinSingletonZhuGdtsmSpec<T> {
    JoslinSingletonZhuGdtsmSpec {
        risk_neutral_long_run_mean_r_inf_q: T::from_f64(0.045),
        physical_long_run_mean_r_inf_p: T::from_f64(0.032),
        risk_neutral_decay_speeds_kappa_q: [k; 3],
        physical_decay_speeds_kappa_p: [k; 3],
        canonical_factor_states_x: [0.015, 0.008, 0.012].map(T::from_f64),
        factor_volatilities_sigma: [sigma; 3],
        bond_maturity_years_tau: t,
    }
}

#[test]
fn gaussian_zero_speed_retains_brownian_convexity_and_drift_derivatives() {
    let c = D::from_value;
    let r = evaluate_joslin_singleton_zhu_canonical_gdtsm_term_premium(&gaussian(
        D::variable(0., 0),
        c(0.01),
        c(10.),
    ));
    near(r.expectations_hypothesis_yield_p.val, 0.035, 1e-17);
    near(r.canonical_zero_coupon_yield_q.val, 0.030, 1e-17);
    // Mean drift contributes (mu−r) T/2. Squared bond loading contributes sigma² T³/8.
    near(
        r.canonical_yield_term_premium.d1[0],
        0.013 * 5. + 3. * 0.0001 * 1000. / 8.,
        1e-15,
    );
    near(r.instantaneous_market_price_of_risk_norm.val, 0., 0.);
}

#[test]
fn gaussian_short_tenor_and_noiseless_factors_have_no_volatility_floor() {
    let run = evaluate_joslin_singleton_zhu_canonical_gdtsm_term_premium;
    let mut s = gaussian(0.0001, 0., 0.0001);
    s.factor_volatilities_sigma = [0.0065, 0.008, 0.0095];
    let r = run(&s);
    near(r.canonical_zero_coupon_yield_q, 0.035000000049672506, 2e-17);
    near(r.canonical_yield_term_premium, 6.46725e-11, 1e-18);
    s = gaussian(0.2, 0., 4.);
    assert!(run(&s).instantaneous_market_price_of_risk_norm.is_nan());
    s.physical_long_run_mean_r_inf_p = s.risk_neutral_long_run_mean_r_inf_q;
    assert_eq!(run(&s).canonical_yield_term_premium, 0.);
    assert_eq!(run(&s).instantaneous_market_price_of_risk_norm, 0.);
    s.factor_volatilities_sigma = [1e-14; 3];
    assert!(run(&s).canonical_yield_term_premium < 0.);
}

#[test]
fn survey_decomposition_uses_signed_biases_at_the_supplied_horizon() {
    let run = |rp, er| {
        evaluate_froot_survey_expectations_hypothesis_decomposition(
            &FrootSurveyExpectationsHypothesisSpec {
                yield_spread_bps: 120.,
                survey_expected_change_bps: 40.,
                risk_premium_slope_bias: rp,
                expectation_error_slope_bias: er,
                maturity_years: 9.5,
            },
        )
    };
    let r = run(0.82, 0.45);
    assert_eq!(r.survey_ex_ante_term_premium_bps, 80.);
    near(r.survey_expectations_slope, 0.18, 1e-16);
    near(r.realized_regression_slope, -0.27, 1e-16);
    assert_eq!(run(-0.25, 0.5).risk_premium_rejection_share, -1.);
    let r = run(0., 0.);
    assert_eq!(r.realized_regression_slope, 1.);
    assert!(r.risk_premium_rejection_share.is_nan());
}

fn quadratic<T: Real>(x1: T, x2: T, t: T) -> AhnDittmarGallantQuadraticTermStructureSpec<T> {
    AhnDittmarGallantQuadraticTermStructureSpec {
        floor_rate_alpha0: T::from_f64(0.011),
        gaussian_state_x1: x1,
        gaussian_state_x2: x2,
        quadratic_matrix_psi: T::from_f64(0.8),
        mean_reversion_kappa_q: T::from_f64(0.32),
        maturity_years: t,
    }
}

#[test]
fn quadratic_bonds_match_coupled_riccati_prices_gradients_and_jensen_gap() {
    // DOP853 on the full two-state equations for -log(P), starting at zero.
    // C'=Psi-2kC-2vC², B'=beta-kB-2vCB, A'=a+v tr(C)-v B'B/2.
    for (t, k, x1, x2, y, vol, drag) in [
        (
            4.5,
            0.32,
            0.16,
            0.10,
            504.283103038235,
            170.64174210398437,
            16.083007694177795,
        ),
        (
            0.25,
            0.32,
            0.16,
            0.10,
            501.83270445247314,
            470.67865571664163,
            0.23931260244414165,
        ),
        (
            50.,
            0.32,
            0.16,
            0.10,
            480.3022076154753,
            16.56937352751771,
            24.610291702280296,
        ),
        (
            5.,
            0.,
            -0.03,
            0.22,
            904.8431458144279,
            280.93652510152083,
            97.53685418557215,
        ),
    ] {
        let mut s = quadratic(x1, x2, t);
        s.mean_reversion_kappa_q = k;
        let r = evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure(&s);
        near(r.quadratic_zero_yield_bps, y, 2e-11);
        near(r.state_dependent_yield_vol_bps, vol, 2e-11);
        near(r.quadratic_convexity_drag_bps, drag, 2e-11);
    }
}

#[test]
fn quadratic_yield_volatility_agrees_with_state_gradient_and_short_rate() {
    let c = D::from_value;
    let run = evaluate_ahn_dittmar_gallant_quadratic_gaussian_term_structure;
    for t in [0., 1e-9, 0.25, 4.5] {
        let r = run(&quadratic(D::variable(0.16, 0), c(0.1), c(t)));
        let v = run(&quadratic(c(0.16), D::variable(0.1, 0), c(t)));
        let y = r.quadratic_zero_yield_bps;
        near(
            r.state_dependent_yield_vol_bps.val,
            0.14 * y.d1[0].hypot(v.quadratic_zero_yield_bps.d1[0]),
            2e-12,
        );
        if t == 0. {
            near(y.val, 498.2, 1e-12);
            near(y.d2[0][0], 16000., 1e-10);
        } else if t < 1e-6 {
            // Small-time Jensen drag equals instantaneous rate variance * T² / 6.
            near(
                r.quadratic_convexity_drag_bps.val / t.powi(2),
                506.779425_f64.powi(2) / 60000.,
                5e-8,
            );
        }
    }
}

#[test]
fn macro_news_enters_the_factor_transition_and_leaves_todays_curve_fixed() {
    let c = D::from_value;
    let r = evaluate_diebold_rudebusch_aruoba_macro_yield_curve_factor(
        &DieboldRudebuschAruobaMacroYieldSpec {
            latent_level_factor_l: c(0.042),
            latent_slope_factor_s: c(-0.015),
            latent_curvature_factor_c: c(0.008),
            macro_capacity_utilization_gap: D::variable(0.018, 0),
            maturity_years: c(5.),
        },
    );
    near(r.dra_macro_implied_yield_bps.val, 404.20954595239573, 2e-12);
    assert_eq!(r.dra_macro_implied_yield_bps.d1[0], 0.);
    near(
        r.macro_tightening_slope_impulse_bps.d1[0],
        300. * r.nelson_siegel_slope_loading.val,
        1e-12,
    );
}

#[test]
fn kuttner_uses_a_futures_price_change_and_daily_treasury_regression() {
    let run = |price, elapsed, t| {
        evaluate_kuttner_monetary_policy_surprises_bill_bond_yield(
            &KuttnerMonetarySurpriseYieldSpec {
                raw_target_rate_change_bps: 25.,
                spot_month_futures_change_bps: price,
                month_elapsed_day_fraction: elapsed,
                policy_persistence_factor: 0.82,
                bond_maturity_years: t,
            },
        )
    };
    let r = run(8.5, 0.5, 5.);
    assert_eq!(r.unanticipated_kuttner_surprise_bps, -17.);
    assert_eq!(r.anticipated_policy_change_bps, 42.);
    near(r.bill_yield_reaction_bps, -3.402, 3e-15);
    near(r.bond_yield_reaction_bps, -10.613, 3e-15);
    near(
        run(-8.5, 1. / 30., 2.).unanticipated_kuttner_surprise_bps,
        8.5 * 30. / 29.,
        2e-15,
    );
    near(run(0., 0.5, 7.5).bond_yield_reaction_bps, -1.65, 5e-16);
    assert!(
        run(-8.5, 1., 2.)
            .unanticipated_kuttner_surprise_bps
            .is_nan()
    );
    assert!(run(-8.5, 0.5, 31.).bond_yield_reaction_bps.is_nan());
}

#[test]
fn errors_in_variables_attenuates_the_surprise_contrast_at_fixed_target() {
    let run = |signal, noise, t| {
        evaluate_poole_rasche_thornton_market_anticipation_monetary_policy(
            &PooleRascheThorntonPolicyAnticipationSpec {
                unanticipated_target_shock_bps: 25.,
                anticipated_target_change_bps: 50.,
                policy_shock_variance_bps2: signal,
                futures_noise_variance_bps2: noise,
                maturity_years: t,
            },
        )
    };
    let r = run(144., 36., 2.);
    assert_eq!(r.structural_surprise_response_slope, 0.364);
    near(r.attenuated_ols_slope, 0.015 + 0.8 * (0.364 - 0.015), 1e-16);
    near(r.predicted_yield_change_bps, 8.105, 3e-15);
    assert_eq!(run(1e-16, 0., 2.).ols_noise_attenuation_factor, 1.);
    assert_eq!(run(1e308, 1e308, 2.).ols_noise_attenuation_factor, 0.5);
    assert_eq!(run(0., 1., 30.).attenuated_ols_slope, -0.050);
    assert_eq!(run(1., 0., 30.).structural_surprise_response_slope, -0.075);
    assert!(run(0., 0., 2.).ols_noise_attenuation_factor.is_nan());
}

fn kernel<T: Real>(phi: T, theta: T, t: T) -> BackusZinArmaYieldCurveMetrics<T> {
    evaluate_backus_zin_reverse_engineering_arma_yield_curve(&BackusZinArmaYieldCurveSpec {
        unconditional_kernel_drift: T::from_f64(0.065),
        kernel_ar_persistence_phi: phi,
        kernel_ma_loading_theta: theta,
        kernel_innovation_volatility: T::from_f64(0.085),
        maturity_years: t,
    })
}

#[test]
fn arma_prices_are_sums_of_one_period_forwards() {
    for phi in [0.82_f64, 0.3, 1. - 1e-12] {
        let theta = 0.25;
        let mut a = 1_f64;
        let mut sum = 0.;
        for n in 1..=12 {
            sum += 0.065 - 0.5 * (0.085 * a).powi(2);
            a += (phi + theta) * phi.powi(n - 1);
            let r = kernel(phi, theta, n as f64);
            near(r.cumulative_ma_kernel_loading, a, 2e-14);
            near(r.arma_zero_coupon_yield, sum / n as f64, 5e-16);
            near(
                r.maturity_yield_volatility,
                0.085 * (a - 1.) / n as f64,
                2e-16,
            );
            near(
                r.arma_forward_rate,
                0.065 - 0.5 * (0.085 * a).powi(2),
                2e-15,
            );
        }
        let r = kernel(phi, -phi, 5.);
        assert_eq!(r.maturity_yield_volatility, 0.);
        near(r.arma_zero_coupon_yield, 0.0613875, 1e-17);
    }
}

#[test]
fn arma_stub_extends_the_last_forward_with_live_horizon() {
    let c = D::from_value;
    let t = D::variable(5.25, 0);
    let r = kernel(c(0.82), c(0.25), t);
    let discount_exponent = t * r.arma_zero_coupon_yield;
    near(discount_exponent.d1[0], r.arma_forward_rate.val, 1e-16);
    near(discount_exponent.d2[0][0], 0., 1e-16);
}

#[test]
fn one_year_bond_held_to_maturity_has_no_excess_return() {
    let run = |n| {
        evaluate_joslin_priebsch_singleton_unspanned_macro_term_structure(
            &JoslinPriebschSingletonUnspannedMacroSpec {
                yield_curve_level_l: 0.042,
                yield_curve_slope_s: -0.014,
                yield_curve_curvature_c: 0.008,
                real_output_growth_g: 0.024,
                core_inflation_gap_pi: 0.015,
                macro_on_yields_projection_beta: 0.25,
                spanned_slope_risk_price_lambda_p: 0.18,
                unspanned_macro_risk_price_lambda_m: -0.22,
                q_measure_decay_kappa_q: 0.45,
                bond_maturity_years_n: n,
            },
        )
    };
    let r = run(1.);
    assert_eq!(r.total_expected_bond_excess_return, 0.);
    assert_eq!(r.spanned_yield_curve_bond_risk_premium, 0.);
    assert_eq!(r.unspanned_macro_bond_risk_premium, 0.);
    assert!(r.unspanned_risk_premium_variance_share.is_nan());
    assert!(run(0.5).total_expected_bond_excess_return.is_nan());
    assert!(run(0.5).spanned_model_zero_yield.is_finite());
    near(
        run(1.0001).unspanned_macro_bond_risk_premium,
        0.0001 * 0.22 * 0.00935,
        1e-19,
    );
}

#[test]
fn fomc_path_residual_uses_the_supplied_projection_with_zero_decay_limit() {
    let c = D::from_value;
    let r = evaluate_gurkaynak_sack_swanson_fomc_target_path_factors(
        &GurkaynakSackSwansonFomcTargetPathSpec {
            pre_fomc_treasury_yield_y0: c(0.0415),
            fed_funds_target_surprise_dmp1: c(0.0005),
            year_ahead_futures_surprise_ded4: c(0.0022),
            target_to_path_projection_alpha: c(-0.2),
            target_factor_decay_kappa_t: c(0.),
            path_factor_hump_decay_kappa_p: D::variable(0., 0),
            maturity_years_tau: c(5.),
        },
    );
    near(r.orthogonal_path_factor_shock_bps.val, 23., 4e-15);
    near(r.post_fomc_treasury_yield.val, 0.042, 1e-17);
    near(
        r.total_treasury_yield_response_bps.d1[0],
        23. * 2.2 * 2.5,
        5e-14,
    );
}

#[test]
fn survey_path_does_not_identify_a_term_premium_without_yields() {
    let c = D::from_value;
    let r = evaluate_crump_eusepi_moench_survey_anchored_term_structure(
        &CrumpEusepiMoenchSurveyAnchoredTermStructureConfig {
            survey_long_run_inflation_endpoint: c(0.021),
            survey_long_run_real_rate_endpoint: c(0.010),
            cyclical_short_rate_gap: c(-0.007),
            cyclical_gap_mean_reversion: D::variable(0., 0),
            survey_inflation_disagreement_vol: c(0.013),
        },
    );
    for z in r.tenor_profile {
        let t = z.maturity_years.val;
        let y = z.subjective_expected_short_rate_path;
        near(y.val, 0.024, 5e-18);
        near(y.d1[0], 0.007 * t / 2., 1e-17);
        near(y.d2[0][0], -0.007 * t * t / 3., 1e-16);
        assert!(z.fitted_nominal_yield.val.is_nan() && z.survey_anchored_term_premium.val.is_nan());
    }
    assert!(r.ten_year_survey_term_premium.val.is_nan());
    assert!(r.five_by_five_forward_term_premium.val.is_nan());
}

#[test]
fn unspanned_macro_shocks_cannot_move_a_current_canonical_yield() {
    let c = D::from_value;
    let r = evaluate_joslin_le_singleton_macro_canonical_yield(&JoslinLeSingletonMacroYieldSpec {
        canonical_level_factor_p1: c(0.044),
        canonical_slope_factor_p2: c(0.014),
        macro_real_growth_gro: D::variable(0.025, 0),
        macro_core_inflation_inf: c(0.028),
        risk_neutral_decay_kappa_q: c(0.48),
    });
    near(
        r.spanned_risk_neutral_yield_bps.val,
        416.131346273847,
        1e-12,
    );
    assert_eq!(
        r.spanned_risk_neutral_yield_bps,
        r.total_macro_canonical_yield_bps
    );
    assert_eq!(r.total_macro_canonical_yield_bps.d1[0], 0.);
    assert!(r.macro_unspanned_risk_premium_bps.val.is_nan());
    assert!(r.physical_expected_short_rate_bps.val.is_nan());
}

#[test]
fn hidden_survey_loading_cancels_only_in_current_prices() {
    let c = D::from_value;
    let r = evaluate_chernov_mueller_hidden_survey_inflation_yield(
        &ChernovMuellerSurveyInflationYieldSpec {
            real_short_rate_factor: c(0.015),
            yield_spanned_inflation_factor: c(0.024),
            hidden_survey_inflation_factor: D::variable(0.008, 0),
            survey_factor_risk_price_lambda: c(0.42),
            survey_inflation_persistence_rho: c(0.88),
        },
    );
    near(r.nominal_ten_year_yield_bps.val, 390., 1e-13);
    assert_eq!(r.nominal_ten_year_yield_bps.d1[0], 0.);
    near(
        r.survey_expected_ten_year_inflation_bps.val,
        288.0999349327065,
        1e-12,
    );
    let load = r.survey_expected_ten_year_inflation_bps.d1[0];
    near(load, 1000. * (1. - 0.88_f64.powi(10)) / 0.12, 3e-12);
    assert_eq!(r.inflation_risk_premium_wedge_bps.d1[0], -load);
}

#[test]
fn revised_endpoint_forward_is_the_expected_instantaneous_short_rate() {
    let run = |k, g| {
        evaluate_kozicki_tinsley_shifting_endpoint_term_structure(
            &KozickiTinsleyShiftingEndpointSpec {
                perceived_inflation_endpoint: 0.026,
                cyclical_short_rate_gap: -0.008,
                cyclical_mean_reversion_speed: k,
                endpoint_learning_gain: g,
                recent_inflation_surprise: 0.011,
            },
        )
    };
    let r = run(0.34, 0.18);
    near(r.distant_10y_forward_rate_bps, 427.1301384031739, 2e-13);
    near(
        r.shifting_endpoint_slope_10y_2y_bps,
        35.30090136782065,
        5e-14,
    );
    assert!(r.endpoint_variance_share.is_nan());
    near(run(0., 0.).distant_10y_forward_rate_bps, 330., 1e-13);
    near(
        run(1e-18, 0.).shifting_endpoint_slope_10y_2y_bps,
        3.2e-16,
        2e-31,
    );
}

#[test]
fn learning_five_by_five_inflation_averages_only_the_second_five_years() {
    let run = |gain| {
        evaluate_orphanides_wei_evolving_macro_term_structure(&OrphanidesWeiMacroLearningSpec {
            perceived_growth_trend: 0.021,
            perceived_inflation_persistence: 0.82,
            survey_forecast_dispersion: 0.0065,
            constant_gain_parameter: gain,
            current_macro_shock: 0.008,
        })
    };
    let r = run(0.06);
    let shock = |i| 80. * (0.06 + 0.94 * 0.82_f64.powi(i));
    near(
        r.learning_implied_10y_yield_bps,
        410. + (0..10).map(shock).sum::<f64>() / 10.,
        2e-13,
    );
    near(
        r.perceived_5y5y_inflation_bps,
        200. + (5..10).map(shock).sum::<f64>() / 5.,
        2e-13,
    );
    assert!(r.learning_uncertainty_term_premium_bps.is_nan());
    assert_eq!(run(0.).excess_long_yield_sensitivity_ratio, 1.);
}

#[test]
fn survey_policy_blend_counts_the_baseline_once_and_prices_only_inflation_risk() {
    let c = D::from_value;
    let run = |t, rho| {
        evaluate_chun_survey_monetary_policy_term_structure(&ChunSurveyMonetaryYieldSpec {
            baseline_short_rate: c(0.015),
            survey_inflation_forecast: D::variable(0.024, 0),
            survey_output_gap_forecast: c(0.006),
            survey_fed_funds_forecast: c(0.038),
            taylor_inflation_weight: c(1.5),
            taylor_output_gap_weight: c(0.5),
            policy_smoothing_inertia: c(rho),
            inflation_mean_reversion: c(0.28),
            output_gap_mean_reversion: c(0.55),
            policy_mean_reversion: c(0.85),
            inflation_risk_price: c(1.85),
            inflation_forecast_vol: c(0.012),
            maturity: c(t),
        })
    };
    let r = run(0., 1.);
    near(r.fitted_bond_yield_bps.val, 380., 1e-13);
    assert_eq!(run(5., 1.).survey_term_premium_bps.val, 0.);
    near(
        run(0., 0.72).expectations_hypothesis_yield_bps.val,
        424.8,
        1e-13,
    );
    // Numerical integration of the OU mean and squared shock loading.
    let r = run(5., 0.72);
    near(
        r.expectations_hypothesis_yield_bps.val,
        245.51319769633378,
        2e-13,
    );
    near(r.survey_term_premium_bps.val, -154.217505003571, 2e-13);
    near(
        r.inflation_survey_pass_through.val * 10000.,
        r.fitted_bond_yield_bps.d1[0],
        1e-12,
    );
}

#[test]
fn macro_risk_price_shifts_the_ou_drift_before_pricing_convexity() {
    let run = |k, vol| {
        evaluate_ireland_macro_no_arbitrage_term_structure(&IrelandMacroTermStructureSpec {
            current_policy_rate: 0.035,
            steady_state_short_rate: 0.042,
            output_gap: -0.015,
            inflation_gap: 0.008,
            policy_mean_reversion: k,
            short_rate_volatility: vol,
            output_gap_risk_price_slope: 18.,
            maturity_years: 7.,
        })
    };
    assert_eq!(run(0.32, 0.).macro_bond_term_premium_bps, 0.);
    near(
        run(0.32, 0.012).nominal_bond_yield_bps,
        227.7087648185299,
        4e-13,
    );
    let r = run(0., 0.012);
    let drift = -0.716 * 0.012 * 7. / 2.;
    let jensen = 0.012 * 0.012 * 49. / 6.;
    near(
        r.nominal_bond_yield_bps,
        350. + 10000. * (drift - jensen),
        2e-13,
    );
}

fn regimes<T: Real>(high: T, lambda: T, t: T) -> BansalZhouRegimeTermStructureMetrics<T> {
    evaluate_bansal_zhou_regime_switching_term_structure(&BansalZhouRegimeTermStructureSpec {
        normal_regime_short_rate: T::from_f64(0.036),
        stress_regime_short_rate: high,
        stress_regime_probability: T::from_f64(0.28),
        regime_shift_risk_price: lambda,
        factor_mean_reversion: T::from_f64(0.42),
        maturity_years: t,
    })
}

#[test]
fn regime_discount_matches_two_state_generator_and_instantaneous_rate() {
    // -ln([1-p,p] exp((G_Q-diag(r)) t) [1,1]') / t using scipy.linalg.expm.
    for (t, y) in [
        (0.1, 0.04218445891282195),
        (7., 0.042950786659287754),
        (150., 0.043299915819528606),
    ] {
        near(
            regimes(0.058, 0.35, t).regime_switching_bond_yield,
            y,
            2e-15,
        );
    }
    let c = D::from_value;
    let r = regimes(c(0.058), c(0.35), D::variable(0., 0));
    let q = r.risk_neutral_stress_probability.val;
    near(r.regime_switching_bond_yield.val, 0.04216, 1e-17);
    let gap = 0.022;
    let fwd_slope = gap * 0.42 * (q - 0.28) - gap * gap * 0.28 * 0.72;
    near(r.regime_switching_bond_yield.d1[0], fwd_slope / 2., 1e-18);
}

#[test]
fn equal_regime_rates_carry_no_premium_but_keep_their_relative_sensitivity() {
    let c = D::from_value;
    let r = regimes(D::variable(0.036, 0), c(0.35), c(7.));
    assert_eq!(r.regime_shift_term_premium_bps.val, 0.);
    let q = r.risk_neutral_stress_probability.val;
    near(
        r.regime_switching_bond_yield.d1[0],
        q + (0.28 - q) * (1. - (-2.94_f64).exp()) / 2.94,
        1e-15,
    );
    assert_eq!(regimes(0.058, 0., 7.).risk_neutral_stress_probability, 0.28);
}

#[test]
fn signed_announcement_sensitivities_apply_at_the_quoted_tenor() {
    let run = |a, b| {
        evaluate_fleming_remolona_macro_announcement_yield_curve_response(
            &FlemingRemolonaMacroAnnouncementSpec {
                macro_surprise_z: 1.5,
                stage1_public_info_sensitivity_bps: a,
                stage2_order_flow_learning_bps: b,
                maturity_years: 3.,
                dealer_liquidity_withdrawal_intensity: 0.55,
            },
        )
    };
    assert_eq!(run(0., 0.).total_announcement_yield_shift_bps, 0.);
    let r = run(-5., 2.);
    assert_eq!(r.stage1_instantaneous_yield_jump_bps, -7.5);
    assert_eq!(r.stage2_order_flow_yield_adjustment_bps, 3.);
    assert_eq!(r.total_announcement_yield_shift_bps, -4.5);
    assert!(r.stage1_bid_ask_widening_multiplier.is_nan());
}

#[test]
fn persistent_target_changes_match_the_poisson_event_sum() {
    let run = |hazard, step, rho| {
        evaluate_balduzzi_bertola_foresi_target_change_term_structure(
            &BalduzziBertolaForesiTargetTermStructureSpec {
                current_target_rate_bps: 425.,
                target_change_arrival_hazard: hazard,
                expected_target_step_bps: step,
                expectations_error_persistence: rho,
                maturity_years: 0.5,
            },
        )
    };
    assert_eq!(run(0., 25., 0.58).yield_minus_target_spread_bps, 0.);
    assert_eq!(run(2.4, 0., 0.58).target_anticipation_yield_vol_bps, 0.);
    // Average over arrival counts, each moving the target by step * sum(rho^j).
    let r = run(2.4, 25., 0.58);
    near(r.yield_minus_target_spread_bps, 12.768020462002163, 2e-14);
    near(
        r.target_anticipation_yield_vol_bps,
        30.422177919028027,
        3e-14,
    );
    assert!(r.expectations_hypothesis_slope_beta.is_nan());
    near(
        run(2.4, -25., 1.).yield_minus_target_spread_bps,
        -15.,
        1e-14,
    );
}

#[test]
fn rare_low_rate_regime_survives_the_discount_tail() {
    let r =
        evaluate_bansal_zhou_regime_switching_term_structure(&BansalZhouRegimeTermStructureSpec {
            normal_regime_short_rate: 0.05,
            stress_regime_short_rate: 0.14,
            stress_regime_probability: 1. - 1e-14,
            regime_shift_risk_price: 0.2,
            factor_mean_reversion: 0.01,
            maturity_years: 10_000.,
        });
    // 70-digit two-state matrix exponential, including the small initial weight.
    near(r.regime_switching_bond_yield, 0.06320201169610454, 3e-16);
}
#[test]
fn cycle_factor_scales_with_the_initial_ten_year_duration() {
    let run = || {
        evaluate_cieslak_povala_trend_inflation_bond_cycle(&CieslakPovalaTrendInflationCycleSpec {
            short_rate_y1: 0.042,
            intermediate_yield_y5: 0.046,
            long_yield_y10: 0.049,
            discounted_cpi_trend_tau: 0.026,
            short_rate_inflation_loading_b1: 1.05,
            long_yield_inflation_loading_b10: 0.92,
            real_rate_cycle_return_loading_gamma_c: 0.28,
            short_rate_cycle_return_loading_gamma_1: 0.14,
        })
    };

    let r = run();
    near(r.return_forecasting_factor_cf, 0.0043078, 1e-17);
    near(r.expected_10y_bond_excess_return, 0.043078, 1e-16);
}

#[test]
fn duration_demand_clears_the_market_for_both_investor_groups() {
    let run = |share, theta| {
        evaluate_hanson_stein_greenwood_vayanos_duration_term_premium(
            &HansonSteinGreenwoodVayanosDurationSupplySpec {
                short_real_rate_r1: 0.018,
                expected_future_short_rate_er2: 0.02,
                net_duration_supply_s: 4.5,
                mbs_convexity_supply_shock_m: 0.85,
                arbitrageur_risk_aversion_gamma: 22.0,
                short_rate_volatility_sigma_r: 0.014,
                yield_oriented_investor_share_alpha: share,
                reaching_for_yield_sensitivity_theta: theta,
            },
        )
    };

    let risk = 22. * 0.014 * 0.014;
    let r = run(0.45, 18.);
    let f = 2. * r.equilibrium_long_real_yield - 0.018;
    let buyer = 0.45 * 18. * (f - 0.018);
    let arbitrageur = 0.55 * (f - 0.020) / risk;
    near(buyer + arbitrageur, 5.35, 5e-15);
    near(r.arbitrageur_residual_duration_supply, arbitrageur, 5e-15);
    near(
        run(0.45, 1. / risk).equilibrium_forward_term_premium,
        5.35 * risk - 0.45 * 0.002,
        1e-16,
    );
    assert_eq!(run(0., 18.).monetary_recruitment_term_premium_slope, 0.);
}

#[test]
fn uncertainty_components_vanish_with_dispersion_and_have_finite_zero_decay() {
    let run = |pi, growth, k| {
        evaluate_wright_inflation_uncertainty_term_premium(
            &WrightInflationUncertaintyTermPremiumSpec {
                survey_inflation_forecast_dispersion_sigma_pi: pi,
                survey_growth_forecast_dispersion_sigma_g: growth,
                inflation_targeting_credibility_theta_it: 0.65,
                inflation_growth_uncertainty_correlation_rho: 0.35,
                inflation_uncertainty_slope_beta_pi: 0.85,
                real_growth_uncertainty_slope_beta_g: 0.32,
                maturity_decay_kappa_pi: k,
                maturity_years_tau: 10.0,
            },
        )
    };

    assert_eq!(run(0., 0., 0.18).total_nominal_term_premium_bps, 0.);
    let r = run(0.0045, 0., 0.);
    near(
        r.inflation_risk_premium_bps,
        10000. * 0.85 * 0.0045 * (1. - 0.55 * 0.65) * 10.,
        1e-12,
    );
    assert_eq!(r.real_term_premium_bps, 0.);
}

#[test]
fn macro_projection_uses_unit_loadings_at_the_short_end() {
    let run = |t| {
        evaluate_bikbov_chernov_macro_yield_curve_projection(&BikbovChernovMacroYieldCurveSpec {
            real_activity_factor_g: -0.008,
            inflation_factor_pi: 0.026,
            latent_financial_factor_fl: 0.012,
            real_activity_decay_kappa_g: 0.55,
            inflation_decay_kappa_pi: 0.18,
            latent_decay_kappa_l: 0.35,
            unconditional_short_rate_r0: 0.022,
            maturity_years_tau: t,
        })
    };

    let r = run(0.);
    near(r.total_nominal_yield_bps, 520., 3e-13);
    near(r.macro_spanned_yield_component_bps, 400., 3e-13);
    assert!(r.macro_projected_bond_risk_premium_bps.is_nan());
    assert!(r.macro_projection_r2_share.is_nan());
}

#[test]
fn macro_and_forward_predictors_quote_excess_returns_in_percentage_points() {
    let run = |n, beta| {
        evaluate_ludvigson_ng_macro_pca_bond_risk_premium(&LudvigsonNgMacroPcaBondPremiumSpec {
            real_activity_factor_f1: -0.85,
            inflation_factor_f_pi: 0.65,
            stock_market_factor_f8: 0.4,
            cochrane_piazzesi_tent_factor_cp: 1.15,
            macro_factor_loading_beta_ln: beta,
            bond_maturity_years_n: n,
        })
    };

    let r = run(5., 0.78);
    near(
        r.unspanned_macro_return_contribution_bps,
        100. * 0.98 * 0.78 * 1.0760425,
        1e-12,
    );
    near(r.spanned_cp_return_contribution_bps, 132. * 1.15, 1e-12);
    assert!(r.macro_incremental_r2_share.is_nan());
    assert_eq!(run(1., 0.78).expected_excess_bond_return_bps, 0.);
    assert_eq!(run(2., 0.).unspanned_macro_return_contribution_bps, 0.);
}

#[test]
fn quarterly_policy_zero_is_the_mean_of_target_and_gap_paths() {
    let run = |t| {
        evaluate_bekaert_cho_moreno_new_keynesian_inflation_target_yield(
            &BekaertChoMorenoNewKeynesianYieldSpec {
                shifting_inflation_target: 0.022,
                inflation_gap: 0.006,
                output_gap: 0.009,
                policy_rate_smoothing_rho: 0.75,
                target_persistence_phi: 0.98,
                maturity_years: t,
            },
        )
    };

    let r = run(9.);
    near(r.implied_policy_short_rate_bps, 392.8975, 2e-13);
    near(r.model_zero_yield_bps, 310.45118551836476, 5e-13);
    near(
        run(0.25).model_zero_yield_bps,
        r.implied_policy_short_rate_bps,
        1e-13,
    );
    near(run(0.25).cyclical_macro_slope_bps, 0., 1e-14);
}

#[test]
fn matched_age_liquidity_spread_is_zero_for_two_new_bonds() {
    let run = |age, factor, repo| {
        evaluate_fontaine_garcia_bond_liquidity_funding_factor(&FontaineGarciaBondLiquidityConfig {
            funding_liquidity_factor: factor,
            bond_age_years: age,
            repo_specialness_bps: repo,
            intermediary_funding_shadow_cost: 0.52,
            age_liquidity_decay_rate: 0.82,
        })
    };

    assert_eq!(run(0., 1.3, 23.).off_the_run_yield_spread_bps, 0.);
    assert_eq!(run(2., 0., 0.).off_the_run_yield_spread_bps, 0.);
    let r = run(2., 1.3, 23.);
    near(r.off_the_run_yield_spread_bps, 13.35357444535411, 1e-13);
    assert!(r.excess_return_predictability_r2_gain.is_nan());
    assert!(r.liquidity_adjusted_bond_risk_premium_bps.is_nan());
    assert!(r.on_the_run_price_premium_pct.is_nan());
}

#[test]
fn monthly_policy_impulse_reverts_without_an_invented_affine_premium() {
    let run = |t| {
        evaluate_hordahl_tristani_vestin_macro_term_structure(
            &HordahlTristaniVestinMacroTermStructureConfig {
                central_bank_inflation_target: 0.022,
                realized_inflation_gap: 0.008,
                output_gap: 0.006,
                policy_inertia_rho: 0.72,
                bond_maturity_years: t,
            },
        )
    };

    let z = run(1. / 12.);
    let shock = (1. - 0.72) * (2.087 * 0.008 + 1.243 * 0.006);
    near(z.systematic_short_rate, 0.04 + shock, 3e-17);
    near(
        z.expectations_component_yield,
        z.systematic_short_rate,
        1e-17,
    );
    let a = run(5.);
    near(
        a.expectations_component_yield,
        0.04 + shock * (1. - 0.72_f64.powi(60)) / (0.28 * 60.),
        3e-17,
    );
    assert!(a.macro_affine_term_premium_bps.is_nan() && a.nominal_zero_yield.is_nan());
}

#[test]
fn permanent_inflation_shocks_enter_with_remaining_annual_exposures() {
    let run = |n, vol| {
        evaluate_campbell_sunderam_viceira_nominal_bond_hedge(
            &CampbellSunderamViceiraBondRiskSpec {
                inflation_real_covariance_psi: -0.38,
                permanent_inflation_vol_bps: vol,
                real_sdf_volatility: 0.42,
                bond_maturity_years: n,
                real_rate_persistence: 0.88,
            },
        )
    };

    let r = run(10., 65.);
    near(r.total_nominal_term_premium_bps, -52.703625, 2e-13);
    assert_eq!(run(1., 65.).total_nominal_term_premium_bps, 0.);
    assert_eq!(run(10., 0.).total_nominal_term_premium_bps, 0.);
    assert!(r.nominal_bond_equity_beta.is_nan());
}

#[test]
fn frozen_local_risk_aversion_gives_the_gaussian_fisher_correction() {
    let run = |vol, pi| {
        evaluate_bekaert_engstrom_grenadier_moody_investor_term_structure(
            &BekaertEngstromGrenadierTermSpec {
                real_consumption_growth: 0.02,
                expected_inflation: 0.024,
                investor_risk_aversion_state: 4.5,
                consumption_volatility: vol,
                inflation_volatility: pi,
                consumption_inflation_corr: -0.35,
                risk_aversion_mean_reversion: 0.25,
                maturity_years: 10.0,
            },
        )
    };

    let r = run(0.018, 0.014);
    near(r.real_short_rate_bps, 1017.195, 3e-13);
    near(r.inflation_risk_premium_bps, 3.969, 1e-14);
    near(r.nominal_bond_yield_bps, 1260.184, 5e-13);
    assert_eq!(run(0., 0.).inflation_risk_premium_bps, 0.);
}

#[test]
fn near_unit_persistence_mixes_quarterly_roots_before_forecasting() {
    let run = |w, rho| {
        evaluate_jardet_monfort_pegoraro_near_cointegrated_term_structure(
            &JardetMonfortPegoraroTermStructureSpec {
                short_rate_level: 0.038,
                long_short_spread: 0.014,
                near_cointegration_weight: w,
                stationary_persistence: rho,
                macro_risk_price: 0.24,
                maturity_years: 10.0,
            },
        )
    };

    let r = run(0.68, 0.86);
    near(r.effective_persistence, 0.90224, 2e-16);
    near(r.expected_average_short_rate, 0.048478254330886386, 4e-17);
    near(run(1., 1.).expected_average_short_rate, 0.038, 1e-17);
    assert!(r.fitted_bond_yield.is_nan() && r.near_cointegrated_term_premium.is_nan());
}

#[test]
fn habit_curvature_does_not_identify_a_monetary_risk_premium() {
    let run = |surplus, vol| {
        evaluate_buraschi_jiltsov_monetary_habit_inflation_risk_premium(
            &BuraschiJiltsovMonetaryHabitSpec {
                real_short_rate: 0.022,
                expected_inflation_rate: 0.028,
                habit_surplus_consumption_ratio: surplus,
                monetary_growth_volatility: vol,
                maturity_years: 10.0,
            },
        )
    };

    let r = run(0.75, 0.034);
    near(r.local_habit_risk_aversion, 2. / 0.75, 1e-15);
    assert!(r.inflation_risk_premium_bps.is_nan());
    assert!(r.nominal_habit_bond_yield.is_nan());
    assert_eq!(run(0.085, 0.).inflation_risk_premium_bps, 0.);
}

#[test]
fn esscher_arma_one_period_bond_has_no_future_innovation_exposure() {
    let run = |t, theta| {
        evaluate_monfort_pegoraro_switching_varma_term_structure(
            &MonfortPegoraroSwitchingVarmaSpec {
                current_short_rate: 0.038,
                lagged_ma_innovation: 0.0085,
                moving_average_theta: theta,
                esscher_regime_risk_price: 0.36,
                maturity_years: t,
            },
        )
    };

    let r = run(1., 0.42);
    assert_eq!(r.switching_varma_bond_yield, 0.038);
    assert_eq!(r.esscher_regime_term_premium_bps, 0.);
    assert_eq!(run(5., 0.).varma_lag_loading, 0.);
    let y = run(5., 0.42);
    near(y.varma_lag_loading, 0.255676512, 2e-16);
    near(y.expectations_varma_yield, 0.041376538544, 1e-17);
    near(y.switching_varma_bond_yield, 0.05004368832917443, 2e-17);
}

#[test]
fn long_run_risk_prices_match_frozen_variance_epstein_zin_recursion() {
    // Table 4 quarterly parameters, zero volatility-of-volatility.
    // 70-digit solve of (A8), then the two-state matrix recursion (A13).
    let s = BansalShaliastovichBondUncertaintyConfig::default();
    let r = evaluate_bansal_shaliastovich_bond_inflation_uncertainty_premia(&s);
    near(
        r.real_uncertainty_yield_depression,
        -0.0005681326276709733,
        1e-17,
    );
    near(
        r.ten_year_real_bond_risk_premium,
        -0.006787225801918328,
        3e-16,
    );
    for (actual, expected) in r.maturity_nominal_bond_premia.into_iter().zip([
        0.007843516338018032,
        0.020188142473408822,
        0.03727274109071052,
        0.06124246109488127,
    ]) {
        near(actual, expected, 2e-15);
    }
    assert!(r.inflation_uncertainty_premium_share.is_nan());
    assert!(r.campbell_shiller_predictability_slope.is_nan());
}

#[test]
fn consumption_uncertainty_hedges_and_implicit_discount_has_live_curvature() {
    use ql_ad::{Jet1, TapeScope};
    fn quote<T: Real>(vol: T) -> T {
        evaluate_bansal_shaliastovich_bond_inflation_uncertainty_premia(
            &BansalShaliastovichBondUncertaintyConfig {
                real_growth_uncertainty_vol: vol,
                inflation_uncertainty_vol: T::from_f64(0.00111),
                inflation_real_growth_loading: T::from_f64(0.047),
                relative_risk_aversion: T::from_f64(20.90),
                elasticity_of_intertemporal_substitution: T::from_f64(1.81),
            },
        )
        .ten_year_nominal_bond_risk_premium
    }
    let y = quote(Jet1::<D> {
        v: D::variable(0.00109, 0),
        dv: D::one(),
    });
    near(y.v.d1[0], -3.193482537228244, 1e-12);
    near(y.v.d2[0][0], -2909.4179601799688, 1e-9);
    near(y.dv.d2[0][0], 55_660.136_744_990_59, 1e-7);
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|tx| tx.input(0.00109));
    let out = quote(x);
    let (_, gradient, hessian) = guard.stop().unwrap().value_grad_and_hessian(&out, &[x]);
    near(gradient[0], y.v.d1[0], 1e-12);
    near(hessian[0][0], y.v.d2[0][0], 1e-9);
}
