use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_portfolio::*;

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-13 * (1. + expected.abs()),
        "{actual} vs {expected}"
    );
}

fn pot(losses: &[f64], confidence: f64) -> McNeilEmbrechtsPotGpdBacktestReport {
    evaluate_mcneil_embrechts_pot_gpd_and_christoffersen_backtest(
        &McNeilEmbrechtsPotGpdBacktestSpec {
            historical_losses: losses.to_vec(),
            threshold_u: 1.,
            confidence_alpha: confidence,
            spectral_risk_aversion_k: 0.,
            backtest_var_threshold: 3.,
        },
    )
}

#[test]
fn pwm_on_uniform_excesses_obeys_the_fitted_endpoint() {
    // The four strict excesses [1,2,3,4] have L1=5/2, L2=5/6.
    let losses = [2., 4., 1., 5., 3.];
    let r = pot(&losses, 0.95);
    assert_eq!(r.exceedance_count, 4);
    close(r.fitted_gpd_xi, -1.);
    close(r.fitted_gpd_beta, 5.);
    close(r.pot_gpd_var, 5.6875);
    close(r.pot_gpd_expected_shortfall, (5.6875 + 6.) / 2.);

    let threshold = pot(&losses, 0.2);
    close(threshold.pot_gpd_var, 1.);
    close(threshold.pot_gpd_expected_shortfall, 3.5);
    let outside = pot(&losses, 0.19);
    close(outside.fitted_gpd_xi, -1.);
    assert!(outside.pot_gpd_var.is_nan());
    assert!(outside.pot_gpd_expected_shortfall.is_nan());
}

#[test]
fn zero_shape_and_zero_aversion_are_smooth_in_any_loss_units() {
    let c = Dual2::<2>::from_value;
    for scale in [1., 1e-24, 1e180] {
        let r = evaluate_mcneil_embrechts_pot_gpd_and_christoffersen_backtest(
            &McNeilEmbrechtsPotGpdBacktestSpec {
                historical_losses: [4., 2., 1., 0.].map(|x| c(x * scale)).to_vec(),
                threshold_u: c(scale),
                confidence_alpha: Dual2::variable(0.95, 0),
                spectral_risk_aversion_k: Dual2::variable(0., 1),
                backtest_var_threshold: c(3. * scale),
            },
        );
        close(r.fitted_gpd_xi.val, 0.);
        close(r.fitted_gpd_beta.val / scale, 2.);
        close(r.pot_gpd_var.val / scale, 1. + 2. * 10_f64.ln());
        close(
            r.pot_gpd_expected_shortfall.val / scale,
            3. + 2. * 10_f64.ln(),
        );
        close(r.pot_gpd_var.d1[0] / scale, 40.);
        close(r.pot_gpd_var.d2[0][0] / scale, 800.);
        // At zero, exponential rank weights have a uniform distribution.
        let risk = r.spectral_risk_measure;
        close(risk.val / scale, 1.75);
        close(risk.d1[1] / scale, 13. / 32.);
        close(risk.d2[1][1] / scale, 1. / 64.);
        close(r.kupiec_lr_uc.d1[0], 2. * (1. / 0.05 - 3. / 0.95));
        close(r.kupiec_lr_uc.d2[0][0], 2. * (400. + 3. / 0.95_f64.powi(2)));
    }
}

#[test]
fn no_fit_preserves_spectrum_and_all_day_coverage_in_time_order() {
    for losses in [&[4., 0., 1., 0.][..], &[1., 1.], &[4., 4., 4.], &[3.]] {
        let r = pot(losses, 0.95);
        assert!(r.fitted_gpd_xi.is_nan() && r.fitted_gpd_beta.is_nan());
        assert!(r.pot_gpd_var.is_nan() && r.pot_gpd_expected_shortfall.is_nan());
        close(
            r.spectral_risk_measure,
            losses.iter().sum::<f64>() / losses.len() as f64,
        );
        let flags: Vec<_> = losses.iter().map(|&x| x > 3.).collect();
        let coverage = christoffersen_test(&flags, 0.95).unwrap();
        assert_eq!(
            r.transition_counts_n00_n01_n10_n11,
            [coverage.n00, coverage.n01, coverage.n10, coverage.n11]
        );
        assert_eq!(r.christoffersen_lr_ind, coverage.lr_ind);
        assert_eq!(r.christoffersen_lr_cc, coverage.lr_cc);
    }
    let r = pot(&[4., 2., 1., 0.], 0.95);
    assert_eq!(r.transition_counts_n00_n01_n10_n11, [2, 0, 1, 0]);
    close(
        r.kupiec_lr_uc,
        2. * (5_f64.ln() + 3. * (0.75_f64 / 0.95).ln()),
    );
}

#[test]
fn conditional_gpd_exponential_limit_has_shape_derivatives() {
    let c = Dual2::<1>::from_value;
    let l = 10_f64.ln();
    for xi in [0., 1e-16, -1e-16] {
        let r = evaluate_mcneil_frey_garch_filtered_evt_pot_tail_risk(
            &McNeilFreyConditionalEvtGarchRiskSpec {
                conditional_loss_mean_mu: c(-3.),
                garch_omega: c(1.),
                garch_arch_shock_term: c(2.),
                garch_lagged_variance_term: c(1.),
                standardized_pot_threshold_u: c(1.),
                threshold_exceedance_rate_pu: c(0.1),
                gpd_shape_index_xi: Dual2::variable(xi, 0),
                gpd_scale_beta: c(1.),
            },
        );
        close(r.standardized_evt_quantile_z.val, 1. + l);
        close(r.standardized_evt_quantile_z.d1[0], l * l / 2.);
        close(r.standardized_evt_quantile_z.d2[0][0], l.powi(3) / 3.);
        close(r.conditional_evt_garch_es99.val, 1. + 2. * l);
        close(r.conditional_evt_garch_es99.d1[0], l * l + 2. * (l + 1.));
    }
}

#[test]
fn median_shortfall_influence_changes_sign_at_the_median_of_the_tail() {
    let var = 20_f64.ln();
    let ms = 40_f64.ln();
    let eps = 0.001;
    let run = |z| {
        evaluate_cont_deguest_scandolo_tail_risk_influence_sensitivity(
            &ContDeguestScandoloRobustRiskSpec {
                loss_location_mu: 0.,
                tail_scale_s: 1.,
                tail_index_xi: 0.,
                tail_probability_p: 0.05,
                contamination_epsilon: eps,
                stress_outlier_loss_z: z,
            },
        )
    };
    let median = run(var).baseline_median_shortfall;
    close(median, ms);
    for (z, influence) in [(0., -1.), (var + 0.2, -1.), (median, 0.), (5., 39.)] {
        let r = run(z);
        let es = var + 1.;
        close(r.baseline_value_at_risk, var);
        close(r.baseline_expected_shortfall, es);
        close(
            r.contaminated_median_to_expected_shortfall_ratio,
            (ms + eps * influence) / (es + eps * (20. * (z - var).max(0.) - 1.)),
        );
    }
}

#[test]
fn gaussian_extreme_tails_and_exact_hit_boundaries() {
    let spec = ChristoffersenBouchaudVarBacktestAndCumulantSpec {
        total_days_t: 250,
        count_n00: 250.,
        count_n01: 0.,
        count_n10: 0.,
        count_n11: 0.,
        var_tail_probability_p: 1e-10,
        portfolio_mean_loss: 0.,
        portfolio_std_loss: 1.,
        loss_skewness_gamma1: 0.,
        loss_excess_kurtosis_gamma2: 0.,
    };
    let r = evaluate_christoffersen_bouchaud_var_backtest_and_cumulant_es(&spec);
    close(r.gaussian_var, 6.361340902404056);
    close(r.gram_charlier_expected_shortfall, 6.51158799707551);
    close(r.kupiec_unconditional_lr_uc, -500. * (-1e-10_f64).ln_1p());
    assert_eq!(r.christoffersen_independence_lr_ind, 0.);
    let r = evaluate_christoffersen_bouchaud_var_backtest_and_cumulant_es(
        &ChristoffersenBouchaudVarBacktestAndCumulantSpec {
            count_n00: 0.,
            count_n11: 250.,
            var_tail_probability_p: 1e-15,
            ..spec
        },
    );
    close(r.kupiec_unconditional_lr_uc, -500. * 1e-15_f64.ln());
    assert_eq!(r.christoffersen_independence_lr_ind, 0.);
}

#[test]
fn hill_weissman_preserves_near_unit_shape_and_loss_units() {
    let xi = 0.98_f64;
    for scale in [1., 1e-30, 1e180] {
        let r = try_evaluate_embrechts_hill_pickands_and_subexponential_tail(
            &EmbrechtsHillPickandsSubexponentialSpec {
                loss_samples: [1., xi.exp(), 0.5, 0.7].map(|x| x * scale).to_vec(),
                tail_order_k: 1,
                extreme_tail_prob: 0.01,
                portfolio_positions_count: 2,
            },
        )
        .unwrap();
        close(r.hill_xi_tail_index, xi);
        close(r.pickands_xi_tail_index, (2. * xi.exp_m1()).log2());
        close(r.weissman_extreme_var / scale, 25_f64.powf(xi));
        close(r.weissman_extreme_es / scale, 25_f64.powf(xi) / (1. - xi));
    }
}

#[test]
fn checked_hill_rejects_bad_spacings_and_divergent_es_without_recording() {
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    for (peak, threshold, p) in [
        (4., 1., 0.01),
        (2., -1., 0.01),
        (1., 1., 0.01),
        (2., 1., 0.),
        (2., 1., 1.),
    ] {
        let x = TapeScope::with_active(|t| t.input(peak));
        let spec = EmbrechtsHillPickandsSubexponentialSpec {
            loss_samples: vec![x, c(threshold), c(-2.), c(-3.)],
            tail_order_k: 1,
            extreme_tail_prob: c(p),
            portfolio_positions_count: 2,
        };
        let before = TapeScope::with_active(|t| t.len());
        assert!(try_evaluate_embrechts_hill_pickands_and_subexponential_tail(&spec).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
}

fn expectile<T: Real>(
    tau: T,
    shock: f64,
    contamination: f64,
) -> BelliniContExpectileRiskMeasureReport<T> {
    evaluate_bellini_cont_expectile_evar_influence_sensitivity(
        &BelliniContExpectileRiskMeasureSpec {
            loss_mean_mu: T::zero(),
            loss_volatility_sigma: T::one(),
            tail_asymmetry_tau: tau,
            contamination_loss_shock_z: T::from_f64(shock),
            contamination_weight_eps: T::from_f64(contamination),
        },
    )
}

#[test]
fn gaussian_expectile_satisfies_asymmetric_first_moment_balance() {
    // Independent high-precision integrations of the two one-sided deviations.
    for (tau, expected) in [
        (0.95, 1.1401711458357418),
        (0.99999, 3.619032863296357),
        (0.999999999999, 6.486421680475934),
    ] {
        let r = expectile(tau, -1., 0.);
        let e = r.standardized_gaussian_expectile;
        close(e, expected);
        let right = ql_math::norm_pdf(e) - e * ql_math::norm_cdf(-e);
        let left = e + right;
        close(tau * right / ((1. - tau) * left), 1.);
        assert!(r.hampel_expectile_influence_function < 0.);
        assert_eq!(r.contaminated_robust_expectile, e);
        let above = expectile(tau, e + 1., 0.00001);
        let slope = (1. - tau) * ql_math::norm_cdf(e) + tau * ql_math::norm_cdf(-e);
        close(above.hampel_expectile_influence_function, tau / slope);
        close(above.contaminated_robust_expectile, e + 1e-5 * tau / slope);
    }
}

#[test]
fn gaussian_expectile_jets_include_the_symmetric_mean_limit() {
    let pi = std::f64::consts::PI;
    let r = expectile(Dual2::<1>::variable(0.5, 0), -3., 0.1);
    let e = r.standardized_gaussian_expectile;
    close(e.val, 0.);
    close(e.d1[0], (8. / pi).sqrt());
    close(e.d2[0][0], 0.);
    close(r.hampel_expectile_influence_function.val, -3.);
    close(r.contaminated_robust_expectile.val, -0.3);
    close(r.expectile_to_var_tail_ratio.val, 2. / pi);
    close(r.expectile_to_var_tail_ratio.d1[0], 0.);
    close(
        r.expectile_to_var_tail_ratio.d2[0][0],
        4. / pi * (4. / pi - pi / 3.),
    );
    let r = expectile(Dual2::<1>::variable(0.975, 0), -1., 0.);
    close(r.standardized_gaussian_expectile.d1[0], 14.438224206806964);
    close(
        r.standardized_gaussian_expectile.d2[0][0],
        528.8653392342443,
    );
    let _guard = TapeScope::guard();
    let t = TapeScope::with_active(|t| t.input(0.975));
    let v = expectile(t, -1., 0.).coherent_expectile_risk_measure;
    close(
        TapeScope::gradient_from(v).gradient(t),
        r.standardized_gaussian_expectile.d1[0],
    );
}

fn compound<T: Real>(
    sigma: T,
    lambda: f64,
    mu: f64,
    delta: f64,
    alpha: f64,
) -> AhmadiJavidEntropicVarAnalytics<T> {
    evaluate_ahmadi_javid_follmer_schied_entropic_var_evar(&AhmadiJavidEntropicVarSpec {
        mean_diffusive_loss_mu: T::zero(),
        diffusive_loss_volatility_sigma: sigma,
        jump_loss_intensity_lambda: T::from_f64(lambda),
        mean_jump_loss_mu_j: T::from_f64(mu),
        jump_loss_volatility_delta_j: T::from_f64(delta),
        tail_significance_alpha: T::from_f64(alpha),
    })
}

#[test]
fn compound_evar_matches_gaussian_poisson_and_maximum_mass_limits() {
    for sigma in [1e-170, 1e-6, 1., 1e170] {
        let r = compound(sigma, 0., 12., 1., 1e-12);
        let unit = (-2. * 1e-12_f64.ln()).sqrt();
        close(r.gaussian_benchmark_evar / sigma, unit);
        close(r.jump_diffusion_entropic_var / sigma, unit);
        close(r.optimal_chernoff_saddlepoint_z * sigma, unit);
        assert_eq!(r.worst_case_tilted_jump_intensity, 0.);
    }
    let e = std::f64::consts::E;
    for (mu, delta, expected) in [(1., 0., e), (0., 1., e.sqrt())] {
        let r = compound(0., 1., mu, delta, 1. / e);
        close(r.jump_diffusion_entropic_var, expected);
        close(r.worst_case_tilted_jump_intensity, expected);
        close(r.optimal_chernoff_saddlepoint_z, 1.);
    }
    let r = compound(0., 1., -1., 0., 0.1);
    assert_eq!(r.optimal_chernoff_saddlepoint_z, f64::INFINITY);
    assert_eq!(r.jump_diffusion_entropic_var, 0.);
    assert_eq!(r.worst_case_tilted_jump_intensity, 0.);
}

#[test]
fn compound_evar_solves_untruncated_saddlepoint_and_envelope_greeks() {
    // Minimized the original Chernoff objective by high-precision symmetric secants.
    let solve = |s| compound(s, 1e-6, 12., 1., 0.01);
    let r = solve(Dual2::<1>::variable(1., 0));
    let z = r.optimal_chernoff_saddlepoint_z;
    let v = r.jump_diffusion_entropic_var;
    close(z.val, 1.0168514115314913);
    close(r.worst_case_tilted_jump_intensity.val, 0.33410491351113725);
    close(v.val, 5.365845426568545);
    close(v.d1[0], z.val);
    close(v.d2[0][0], 0.9993026419473721);
    close(z.d1[0], -0.017548769584119217);
    for unit in [1e-180, 1., 1e180] {
        let r = compound(unit, 1e-6, 12. * unit, unit, 0.01);
        close(r.jump_diffusion_entropic_var / unit, v.val);
        close(r.optimal_chernoff_saddlepoint_z * unit, z.val);
    }
    let _guard = TapeScope::guard();
    let s = TapeScope::with_active(|t| t.input(1.));
    let v = compound(s, 1e-6, 12., 1., 0.01).jump_diffusion_entropic_var;
    close(TapeScope::gradient_from(v).gradient(s), z.val);
}

#[test]
fn nested_entropic_roots_recover_planted_risk_aversion() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let x = J::variable(Jet1::variable(Dual2::variable(1., 0)));
    // For N ~ Poisson(1), the tilt x gives KL = 1 + (x−1) exp(x).
    let r = evaluate_ahmadi_javid_follmer_schied_entropic_var_evar(&AhmadiJavidEntropicVarSpec {
        mean_diffusive_loss_mu: c(0.),
        diffusive_loss_volatility_sigma: c(0.),
        jump_loss_intensity_lambda: c(1.),
        mean_jump_loss_mu_j: c(1.),
        jump_loss_volatility_delta_j: c(0.),
        tail_significance_alpha: ((c(1.) - x) * x.exp() - 1.).exp(),
    });
    // The compensated cumulant vanishes at x with this choice of drift.
    let a = evaluate_aumann_serrano_economic_riskiness_index(&AumannSerranoEconomicRiskinessSpec {
        expected_payoff_mu: x * 0.5 + (x.exp_m1() / x - 1.) * 0.15,
        gaussian_payoff_volatility: c(1.),
        tail_loss_probability: c(0.15),
        tail_loss_severity: c(1.),
    });
    for diff in [
        r.optimal_chernoff_saddlepoint_z - x,
        r.jump_diffusion_entropic_var - x.exp(),
        a.critical_cara_acceptance_alpha - x,
    ] {
        close(diff.v.dv.d2[0][0], 0.);
        close(diff.dv.dv.d2[0][0], 0.);
    }
}

#[test]
fn tiny_severity_reaches_the_gaussian_risk_limit_smoothly() {
    let c = Dual2::<1>::from_value;
    let a = evaluate_aumann_serrano_economic_riskiness_index(&AumannSerranoEconomicRiskinessSpec {
        expected_payoff_mu: c(1.),
        gaussian_payoff_volatility: c(1.),
        tail_loss_probability: c(0.1),
        tail_loss_severity: Dual2::variable(1e-156, 0),
    });
    let risk = a.aumann_serrano_riskiness_index;
    // R = (σ² + λ L²) / (2 μ) + O(L³).
    close(risk.val, 0.5);
    close(risk.d1[0] / 1e-156, 0.1);
    close(risk.d2[0][0], 0.1);
    // The volatility/mean ratio overflows here, although both risks fit.
    let a = evaluate_aumann_serrano_economic_riskiness_index(&AumannSerranoEconomicRiskinessSpec {
        expected_payoff_mu: 1e-320,
        gaussian_payoff_volatility: 1e-9,
        tail_loss_probability: 0.5,
        tail_loss_severity: 1e-12,
    });
    close(a.gaussian_benchmark_riskiness / (5e-19 / 1e-320), 1.);
    close(a.tail_riskiness_amplification_ratio, 1.0000005);
}

#[test]
fn finite_cara_thresholds_survive_large_jump_exponents() {
    // Independent 95-digit roots of the compensated cumulant in αL.
    for (mu, p, sigma, loss, exponent) in [
        (1., 1e-310, 1e-5, 1., 720.3811592519188),
        (1e300, 0.1, 1., 1e-80, 884.0694560604867),
    ] {
        let r =
            evaluate_aumann_serrano_economic_riskiness_index(&AumannSerranoEconomicRiskinessSpec {
                expected_payoff_mu: mu,
                gaussian_payoff_volatility: sigma,
                tail_loss_probability: p,
                tail_loss_severity: loss,
            });
        close(r.critical_cara_acceptance_alpha * loss, exponent);
    }
}

#[test]
fn negative_jumps_leave_an_interior_tilt_for_any_positive_diffusion() {
    // Above the no-jump atom's entropy cost, the remaining unit of KL is
    // carried by the Gaussian. exp(−√2/σ) is below the floating point range.
    for sigma in [1e-6, 1e-165, 1e-300] {
        let r = compound(
            Dual2::<1>::variable(1., 0) * sigma,
            1.,
            -1.,
            0.,
            (-2f64).exp(),
        );
        let tilt = r.optimal_chernoff_saddlepoint_z * sigma;
        let risk = r.jump_diffusion_entropic_var / sigma;
        close(tilt.val, 2f64.sqrt());
        close(tilt.d1[0], -2f64.sqrt());
        close(tilt.d2[0][0], 2. * 2f64.sqrt());
        close(risk.val, 2f64.sqrt());
        close(risk.d1[0], 2f64.sqrt());
        close(risk.d2[0][0], 0.);
    }
}

#[test]
fn empirical_tilt_retains_the_gap_between_two_dominant_losses() {
    let c = Dual2::<1>::from_value;
    // The discarded mass is below the floating-point range. On the first
    // two atoms q log(4q)+(1−q) log(4−4q)=−log(.3).
    let q = 0.04460793210601285;
    for gap in [1e-20, 1e-160, 1e-175, 1e-300, 1e-310] {
        let returns = [c(0.), Dual2::variable(1., 0) * gap, c(1.), c(1.)];
        let ev = try_entropic_value_at_risk_v16(&returns, 0.7).unwrap() / gap;
        let scenario = try_evaluate_ahmadi_javid_entropic_var_portfolio(
            &AhmadiJavidEntropicVarPortfolioSpec {
                scenario_returns: returns.map(|x| vec![x]).into(),
                scenario_probabilities: vec![c(0.25); 4],
                initial_weights: vec![c(1.)],
                tail_alpha: c(0.3),
                risk_aversion_lambda: c(0.),
            },
        )
        .unwrap();
        for value in [ev, scenario.exact_chernoff_evar / gap] {
            close(value.val, -q);
            close(value.d1[0], -q);
            close(value.d2[0][0], 0.);
        }
    }
}

#[test]
fn opposite_extreme_losses_have_finite_evar_and_scale_sensitivity() {
    // At losses [-1,0,0,1] the log MGF is 2 log cosh(t/2).
    // Solving t tanh(t/2) - 2 log cosh(t/2) = -log(0.4) gives
    // t = 2.7004382114710218 and EVaR = tanh(t/2).
    let c = Dual2::<1>::from_value;
    for scale in [1., 1e308, f64::MAX] {
        let x = Dual2::variable(1., 0) * scale;
        let v = try_entropic_value_at_risk_v16(&[-x, c(0.), c(0.), x], 0.6).unwrap() / scale;
        close(v.val, 0.8741049936959738);
        close(v.d1[0], v.val);
        close(v.d2[0][0], 0.);
    }
}

#[test]
fn near_fair_gain_survives_rounding_of_its_probability_weighted_amount() {
    // With p=3/8, expected payoff is 3g/8 - 1. The rounded product is 1.
    let c = Dual2::<1>::from_value;
    let g = Dual2::variable((8. / 3_f64).next_up(), 0);
    let r = evaluate_foster_hart_operational_no_bankruptcy_riskiness(
        &FosterHartOperationalNoBankruptcyRiskinessConfig {
            upside_gain_amount: g,
            upside_probability: c(0.375),
            moderate_loss_amount: c(1.),
            moderate_loss_probability: c(0.25),
            maximum_loss_amount: c(2.),
        },
    );
    assert_eq!(r.expected_gamble_payoff.val, 2_f64.powi(-53));
    // Independent high-precision solution of E[log(1+g/R)] = 0.
    let w = r.foster_hart_critical_wealth_riskiness;
    close(w.val, 1.9890898354219692e16);
    close(w.d1[0], -6.718548181209616e31);
}

#[test]
fn deviations_and_signed_gaussian_risks_keep_the_cash_unit() {
    for s in [1e-200, 1e200] {
        let returns = [-s, -s, 2. * s];
        close(semi_deviation(&returns) / s, 2_f64.sqrt());
        close(downside_deviation(&returns) / s, 2_f64.sqrt());
    }
    let s = 1e308;
    let m = Dual2::<1>::variable(1.5 * s, 0);
    let v = Dual2::from_value(1.3 * s);
    for (risk, expected) in [
        (gaussian_var(m, v, 0.95), 0.6383097150369141),
        (gaussian_expected_shortfall(m, v, 0.95), 1.1815266497596535),
        (parametric_gaussian_evar(m, v, 0.95), 1.6820708798850612),
        (
            cornish_fisher_var(m, v, Dual2::default(), Dual2::default(), 0.95),
            0.6383097150369141,
        ),
    ] {
        close(risk.val / s, expected);
        close(risk.d1[0], -1.);
    }
}

fn diagnostic_risk<T: Real>(
    scenario_pnl: Vec<T>,
    baseline_probabilities: Vec<T>,
    tolerance: T,
    shock: f64,
) -> FollmerSchiedGennaioliDiagnosticRiskReport<T> {
    evaluate_follmer_schied_convex_risk_and_diagnostic_expectations(
        &FollmerSchiedGennaioliDiagnosticRiskSpec {
            scenario_pnl,
            baseline_probabilities,
            entropic_ambiguity_theta: tolerance,
            kl_divergence_budget_eta: T::zero(),
            diagnostic_overreaction_theta: T::one(),
            boom_news_drift_shock: T::from_f64(shock),
            bust_news_drift_shock: T::from_f64(shock),
        },
    )
}

#[test]
fn risk_inputs_normalize_relative_weights_before_their_sum_overflows() {
    let report = |weight| diagnostic_risk(vec![0., -1., -2.], vec![weight; 3], 0.5, 0.2);
    let reference = report(1.);
    let large = report(f64::MAX / 3.);
    close(large.rational_expected_loss, 1.);
    close(
        large.follmer_schied_entropic_risk_measure,
        reference.follmer_schied_entropic_risk_measure,
    );
    close(
        large.diagnostic_bust_perceived_risk,
        reference.diagnostic_bust_perceived_risk,
    );
}

#[test]
fn risk_inputs_preserve_rare_weighted_cash_on_a_zero_news_update() {
    // The normalized probability rounds to zero, but its cash contribution
    // is 1e-300 and it contributes 1e8 to the variance.
    let r = diagnostic_risk(vec![0., -1e308], vec![1e308, 1e-300], 1., 0.);
    for level in [
        r.rational_expected_loss,
        r.diagnostic_boom_perceived_risk,
        r.diagnostic_bust_perceived_risk,
    ] {
        close(level / 1e-300, 1.);
    }
}

#[test]
fn risk_inputs_cannot_drop_a_bad_path_observation_or_extra_asset() {
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let r = conditional_drawdown_at_risk(&[-1., -2., x, 1.], 0.75);
        assert!(r.cdar.is_nan() && r.max_drawdown.is_nan() && r.average_drawdown.is_nan());
    }
    let mut spec = MeanCdarPortfolioSpec {
        path_asset_returns: vec![vec![0.1], vec![f64::NAN]],
        expected_returns: vec![0.2],
        cdar_aversion: 5.,
        confidence: 0.75,
        smoothing_eps: 0.1,
    };
    let r = optimize_mean_cdar_portfolio(&spec);
    assert!(r.weights[0].is_nan() && r.cdar.is_nan());
    spec.path_asset_returns[1] = vec![0.1, 0.2];
    assert!(optimize_mean_cdar_portfolio(&spec).weights.is_empty());
}

#[test]
fn risk_inputs_cannot_drop_nonfinite_observations_or_use_negative_volatility() {
    let rows = [-4., -2., 1., 0., f64::NAN];
    assert!(empirical_var(&rows, 0.75).is_nan());
    assert!(empirical_expected_shortfall(&rows, 0.75).is_nan());
    assert!(downside_deviation(&rows).is_nan());
    assert!(regret(&rows[..4], f64::NAN).is_nan());
    assert!(gaussian_var(0., -1., 0.95).is_nan());
    assert!(gaussian_expected_shortfall(0., -1., 0.95).is_nan());
    assert!(parametric_gaussian_evar(0., -1., 0.95).is_nan());
    assert!(cornish_fisher_var(0., -1., 0., 0., 0.95).is_nan());
    assert_eq!(empirical_expected_shortfall(&[1., 1., 1.], 0.75), -1.);
}

#[test]
fn spectral_surcharge_does_not_change_with_cash() {
    let run = |mean| {
        evaluate_acerbi_tasche_exponential_spectral_risk_measure(
            &AcerbiTascheExponentialSpectralRiskSpec {
                portfolio_expected_return_mu: mean,
                portfolio_volatility_sigma: 1.,
                return_skewness_gamma1: 0.,
                return_excess_kurtosis_gamma2: 0.,
                cara_spectral_risk_aversion_k: 0.,
                reference_es_confidence_alpha: 0.95,
            },
        )
    };
    for mean in [0., 1e20, -1e20] {
        close(
            run(mean).spectral_tail_aversion_add_on,
            -gaussian_expected_shortfall(0., 1., 0.95),
        );
    }
}

#[test]
fn uniform_spectrum_is_the_signed_mean_even_under_large_cancellation() {
    let c = Dual2::<1>::from_value;
    for x in [1e20, 1e250] {
        let r = evaluate_follmer_schied_entropic_and_spectral_risk(
            &FollmerSchiedEntropicSpectralRiskSpec {
                ordered_losses: vec![c(-x), c(1.), c(x)],
                entropic_theta: c(0.),
                spectral_power_gamma: Dual2::variable(1., 0),
            },
        );
        close(r.expected_loss.val, 1. / 3.);
        close(r.entropic_convex_risk_measure.val, 1. / 3.);
        close(r.kusuoka_power_spectral_risk_measure.val, 1. / 3.);
        assert_eq!(r.spectral_weights_sum_error.val, 0.);
        // Differentiate the two internal CDF jumps p^gamma at gamma=1.
        close(
            r.kusuoka_power_spectral_risk_measure.d1[0] / x,
            0.6365141682948128,
        );
    }
    for x in [-2., 1e-24, f64::MAX] {
        let r = evaluate_follmer_schied_entropic_and_spectral_risk(
            &FollmerSchiedEntropicSpectralRiskSpec {
                ordered_losses: vec![x; 3],
                entropic_theta: 1.,
                spectral_power_gamma: 1.5,
            },
        );
        assert_eq!(r.kusuoka_power_spectral_risk_measure, x);
        close(r.spectral_risk_loading_over_mean, 1.);
    }
    let zero = evaluate_follmer_schied_entropic_and_spectral_risk(
        &FollmerSchiedEntropicSpectralRiskSpec {
            ordered_losses: vec![-1., 1.],
            entropic_theta: 0.,
            spectral_power_gamma: 2.,
        },
    );
    assert!(zero.spectral_risk_loading_over_mean.is_nan());
}

#[test]
fn diagnostic_risk_differences_are_invariant_to_common_cash() {
    let run = |shift, p| diagnostic_risk(vec![shift - 1., shift + 1.], p, 1., 1e-5);
    let expected = (1e-5 / (1. + 1e-8_f64).sqrt()).tanh();
    for shift in [0., 2_f64.powi(48)] {
        let r = run(shift, vec![1., 1.]);
        close(r.boom_tail_neglect_bias, expected);
        close(
            r.gennaioli_shleifer_crisis_belief_reversal_spike,
            2. * expected,
        );
    }
    for p in [
        vec![1.],
        vec![1., 0., 0.],
        vec![0., 0.],
        vec![-0.5, 1.5],
        vec![f64::NAN, 1.],
    ] {
        assert!(run(0., p).rational_expected_loss.is_nan());
    }
}

#[test]
fn esscher_risk_and_penalty_retain_the_zero_aversion_derivatives() {
    // At zero, rho = mean + theta * variance/2 + theta² * μ₃/6.
    // These losses have variance 2 and third central moment 2.
    let c = Dual2::<1>::from_value;
    let r = evaluate_follmer_schied_entropic_and_spectral_risk(
        &FollmerSchiedEntropicSpectralRiskSpec {
            ordered_losses: vec![c(-1.), c(-1.), c(2.)],
            entropic_theta: Dual2::variable(0., 0),
            spectral_power_gamma: c(2.),
        },
    );
    close(r.entropic_convex_risk_measure.val, 0.);
    close(r.entropic_convex_risk_measure.d1[0], 1.);
    close(r.entropic_convex_risk_measure.d2[0][0], 2. / 3.);
    close(r.worst_case_esscher_expected_loss.d1[0], 2.);
    close(r.relative_entropy_kl_penalty.d2[0][0], 2.);
    let tiny = evaluate_follmer_schied_entropic_and_spectral_risk(
        &FollmerSchiedEntropicSpectralRiskSpec {
            ordered_losses: vec![c(-1.), c(1.)],
            entropic_theta: Dual2::variable(1e-320, 0),
            spectral_power_gamma: c(2.),
        },
    );
    close(tiny.fenchel_duality_conservation_error.d2[0][0], 0.);
    let mut s = FollmerSchiedEntropicSpectralRiskSpec {
        ordered_losses: vec![-1., 1.],
        entropic_theta: 1e-12,
        spectral_power_gamma: 2.,
    };
    let small = evaluate_follmer_schied_entropic_and_spectral_risk(&s);
    close(small.entropic_convex_risk_measure / s.entropic_theta, 0.5);
    close(
        small.relative_entropy_kl_penalty / s.entropic_theta.powi(2),
        0.5,
    );
    s.ordered_losses = vec![-1e308, 1e308];
    s.entropic_theta = 1.;
    let large = evaluate_follmer_schied_entropic_and_spectral_risk(&s);
    close(large.relative_entropy_kl_penalty, std::f64::consts::LN_2);
    close(large.fenchel_duality_conservation_error, 0.);
    s.ordered_losses = vec![1e308; 3];
    let fixed = evaluate_follmer_schied_entropic_and_spectral_risk(&s);
    assert_eq!(fixed.entropic_convex_risk_measure, 1e308);
    assert_eq!(fixed.expected_loss, 1e308);
}

#[test]
fn ambiguity_and_diagnostic_tilts_preserve_the_support_of_the_baseline_law() {
    fn report<T: Real>(p: T, theta: T) -> FollmerSchiedGennaioliDiagnosticRiskReport<T> {
        diagnostic_risk(
            vec![T::zero(), -T::one(), T::from_f64(-1e6)],
            vec![T::one() - p, p, T::zero()],
            theta,
            1000.,
        )
    }
    let constant = report(0., 0.2);
    assert_eq!(constant.follmer_schied_entropic_risk_measure, 0.);
    assert_eq!(constant.worst_case_kl_divergence, 0.);
    assert_eq!(constant.diagnostic_bust_perceived_risk, 0.);
    for tolerance in [0., 1e-12] {
        let r = report(0.5, tolerance);
        close(
            r.follmer_schied_entropic_risk_measure,
            1. - tolerance * std::f64::consts::LN_2,
        );
        close(r.worst_case_kl_divergence, std::f64::consts::LN_2);
        close(r.diagnostic_boom_perceived_risk, 0.);
        close(r.diagnostic_bust_perceived_risk, 1.);
    }
    let rare = report(1e-100, 1.);
    close(rare.ambiguity_penalty_premium / 1e-100, 1_f64.exp_m1() - 1.);

    // Differentiating θ log(1+p(expm1(1/θ))) with respect to θ
    // gives −KL. Its p derivative is the normalized excess weight.
    let guard = TapeScope::guard_with_hessian();
    let (p, t) = TapeScope::with_active(|t| (t.input(0.2), t.input(0.5)));
    let out = report(p, t);
    let tape = guard.stop().unwrap();
    let (_, gradient, hessian) =
        tape.value_grad_and_hessian(&out.follmer_schied_entropic_risk_measure, &[p, t]);
    let e = 2_f64.exp_m1();
    let dp = e / (1. + 0.2 * e);
    close(gradient[0], 0.5 * dp);
    close(gradient[1], -out.worst_case_kl_divergence.val);
    close(hessian[0][0], -0.5 * dp * dp);
    close(
        hessian[0][1],
        dp - 2. * 2_f64.exp() / (1. + 0.2 * e).powi(2),
    );
}

#[test]
fn empirical_var_uses_the_supplied_confidence_near_a_rank() {
    let pnl = [-12., -11., -4., 0., 1., 2., 3.];
    // At binary64 p = 5/7 the exact tail count is 2 - 2^-53.
    let p = 5. / 7_f64;
    for (p, want) in [(p.next_down(), 4.), (p, 11.), (p.next_up(), 11.)] {
        assert_eq!(empirical_var(&pnl, p), want);
        let b = MarketRiskBacktester::new(p, 0.).unwrap();
        for kind in [
            BacktestBenchmarkKind::HistoricalSimulation,
            BacktestBenchmarkKind::HistoricalTaylorSensi,
        ] {
            assert_eq!(b.benchmark_var_and_es(&pnl, kind).unwrap().0, want);
        }
    }
}

#[test]
fn empirical_tail_keeps_the_fractional_cash_and_allocations() {
    // 20 * (1 - 0.6) = 8 + 2^-51 for binary64 confidence.
    let pnl: Vec<_> = (0..20).map(|i| if i < 8 { -1. } else { 1e17 }).collect();
    let rows: Vec<_> = pnl.iter().map(|&x| vec![x]).collect();
    let gap = 2f64.powi(-51);
    let expected = (8. - gap * 1e17) / (8. + gap);
    let a = euler_scenario_es_allocation(&rows, &[1.], 0.6);
    let b = MarketRiskBacktester::new(0.6, 0.).unwrap();
    let (_, es) = b
        .benchmark_var_and_es(&pnl, BacktestBenchmarkKind::HistoricalSimulation)
        .unwrap();
    for x in [
        a.es,
        a.marginal_es[0],
        a.component_es[0],
        es,
        empirical_expected_shortfall(&pnl, 0.6),
    ] {
        close(x, expected);
    }
}

#[test]
fn historical_tail_and_euler_components_share_the_tie_order() {
    let mut rows = vec![vec![-10., 0.], vec![-8., 2.], vec![-1., -5.]];
    rows.resize(8, vec![0.; 2]);
    // The worst date and half the first tied date form a 1.5-date tail.
    let p = 0.8125;
    let bt = MarketRiskBacktester::new(p, 0.).unwrap();
    for first in [28. / 3., 7.] {
        let pnl: Vec<_> = rows.iter().map(|r| r[0] + r[1]).collect();
        let aggregate = euler_scenario_es_allocation(&rows, &[1., 1.], p);
        let (var, es) = bt
            .benchmark_var_and_es(&pnl, BacktestBenchmarkKind::HistoricalSimulation)
            .unwrap();
        assert_eq!(var, 6.);
        close(es, 26. / 3.);
        close(aggregate.es, es);
        close(aggregate.component_es[0], first);
        close(aggregate.component_es.iter().sum(), es);
        rows.swap(1, 2);
    }
    let cash = 2f64.powi(990);
    let mut pnl = [cash; 8];
    pnl[0] = -cash * (3. / 64.);
    let p = 1. - (1. + 3. / 64.) / 8.;
    assert_eq!(empirical_expected_shortfall(&pnl, p), 0.);
}

#[test]
fn drawdown_derivative_includes_a_fractional_date() {
    let c = Dual2::<1>::from_value;
    let mut path = [c(0.); 20];
    path[..8].fill(c(-1.));
    path[8] = c(9.);
    path[9] = Dual2::variable(0., 0) * (-1e17) - 0.5;
    path[10] = c(1.);
    let r = conditional_drawdown_at_risk(&path, 0.6);
    close(r.cdar.val, 4.5);
    close(r.cdar.d1[0], 1e17 * 2f64.powi(-51) / 8.);
}

#[test]
fn offsetting_scenarios_retain_tail_cash_and_factor_exposure() {
    let returns = [-1e20, -1., 1e20, 1e21, 1e21, 1e21, 1e21, 1e21];
    close(empirical_expected_shortfall(&returns, 0.625), 1. / 3.);
    let scenarios = [
        vec![1e20, -2., -1e20],
        vec![0., -1., 0.],
        vec![1., 0., 0.],
        vec![1., 1., 0.],
    ];
    let alloc = euler_scenario_es_allocation(&scenarios, &[1., 1., 1.], 0.75);
    close(alloc.es, 2.);
    close(alloc.marginal_es[1], 2.);
    let r = factor_risk_attribution(
        &[1e20, 1., -1e20],
        &[vec![1.], vec![1.], vec![1.]],
        &[vec![1.]],
        &[0.; 3],
    );
    close(r.portfolio_betas[0], 1.);
    close(r.factor_risk_contributions[0], 1.);
    close(r.total_volatility, 1.);
    for scale in [3e-55, 1., 1e60] {
        let r = factor_risk_attribution(
            &[1e100 / scale],
            &[vec![scale]],
            &[vec![1e-200]],
            &[1e-200 * scale * scale],
        );
        close(r.total_volatility, 2f64.sqrt());
    }
}

#[test]
fn absolute_drawdowns_keep_small_losses_after_a_large_peak() {
    let r = conditional_drawdown_at_risk(&[1e18, -3., -2., 1.], 0.625);
    assert_eq!(r.drawdowns, [0., 3., 5., 4.]);
    close(r.average_drawdown, 3.);
    close(r.max_drawdown, 5.);
    close(r.cdar, 14. / 3.);
    let big = conditional_drawdown_at_risk(&[-1e308, 0., 0., 0., 0., 0., 0., 0.], 0.75);
    close(big.average_drawdown / 1e308, 1.);
    close(big.cdar / 1e308, 1.);
}

#[test]
fn smoothed_allocations_report_actual_scenario_risk_and_preserve_units() {
    for unit in [1., 1e-10, 1e6] {
        let path = |a: &[[f64; 2]]| a.iter().map(|r| r.map(|x| x * unit).to_vec()).collect();
        let mut s = MeanCdarPortfolioSpec {
            path_asset_returns: path(&[
                [0.03, 0.01],
                [-0.06, -0.01],
                [-0.04, -0.005],
                [0.04, 0.012],
            ]),
            expected_returns: vec![0.09 * unit, 0.04 * unit],
            cdar_aversion: 4.,
            confidence: 0.80,
            smoothing_eps: 1e-3 * unit,
        };
        let r = optimize_mean_cdar_portfolio(&s);
        assert_eq!(r.weights, [0., 1.]);
        close(r.cdar / unit, 0.015);
        close(r.dar_threshold / unit, 0.015);
        close(r.max_drawdown / unit, 0.015);
        for (x, y) in r.drawdown_path.iter().zip([0., 0.01, 0.015, 0.003]) {
            close(*x / unit, y);
        }
        s.cdar_aversion = 0.;
        let r = optimize_mean_cdar_portfolio(&s);
        assert_eq!(r.weights, [1., 0.]);
        close(r.expected_return / unit, 0.09);
        let mut e = ExpectileRiskAndPortfolioSpec {
            scenario_returns: path(&[
                [-0.07, -0.01],
                [-0.04, -0.005],
                [0.02, 0.008],
                [0.05, 0.012],
            ]),
            initial_weights: vec![0.5, 0.5],
            tau_confidence: 0.85,
            return_weight_lambda: 0.2,
            smoothing_eps: 1e-3 * unit,
        };
        let r = evaluate_and_optimize_expectile_portfolio(&e);
        assert_eq!(r.optimal_weights, [0., 1.]);
        let loss = r.optimal_expectile_exvar / unit;
        close(
            0.85 * (0.01 - loss + 0.005 - loss),
            0.15 * (loss + 0.008 + loss + 0.012),
        );
        close(
            r.initial_component_exvar.iter().sum::<f64>() / unit,
            r.initial_expectile_exvar / unit,
        );
        e.tau_confidence = 1.;
        let r = evaluate_and_optimize_expectile_portfolio(&e);
        close(r.initial_expectile_exvar / unit, 0.04);
        close(r.optimal_expectile_exvar / unit, 0.01);
    }
}

fn interior_weights<T: Real>(x: T) -> [T; 2] {
    let c = T::from_f64;
    let cd = optimize_mean_cdar_portfolio(&MeanCdarPortfolioSpec {
        path_asset_returns: [[-2., 0.], [4., 4.], [0., -1.], [4., 4.]]
            .map(|r| r.map(c).to_vec())
            .to_vec(),
        expected_returns: vec![x, c(0.)],
        cdar_aversion: c(1.),
        confidence: 0.8,
        smoothing_eps: 0.1,
    });
    let ex = evaluate_and_optimize_expectile_portfolio(&ExpectileRiskAndPortfolioSpec {
        scenario_returns: [[-2., 0.], [0., -1.], [0.5, 0.5], [0.3, 0.3]]
            .map(|r| r.map(c).to_vec())
            .to_vec(),
        initial_weights: vec![c(0.5); 2],
        tau_confidence: 0.85,
        return_weight_lambda: x,
        smoothing_eps: 0.1,
    });
    [cd.weights[0], ex.optimal_weights[0]]
}

#[test]
fn smooth_drawdown_and_expectile_weights_satisfy_interior_optimality_and_implicit_risk() {
    // Independent 55-digit stationary systems in weight and risk threshold.
    let values = interior_weights(Dual2::<1>::variable(0.1, 0));
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.1));
    let reverse = interior_weights(x);
    let tape = guard.stop().unwrap();
    let refs = [
        [0.3181084114341582, 0.0419864911996825, -0.01973750795542229],
        [
            0.186_126_663_234_706,
            -0.03044420645332363,
            -0.00412557763276613,
        ],
    ];
    for (i, [w, d, h]) in refs.into_iter().enumerate() {
        let (price, grad, hess) = tape.value_grad_and_hessian(&reverse[i], &[x]);
        for (value, reference) in [
            (values[i].val, w),
            (values[i].d1[0], d),
            (values[i].d2[0][0], h),
            (price, w),
            (grad[0], d),
            (hess[0][0], h),
        ] {
            assert!(
                (value - reference).abs() < 2e-10,
                "{i}: {value} vs {reference}"
            );
        }
    }
}

#[test]
fn exponential_spectra_match_independent_normal_quadrature_and_curvature() {
    type D = Dual2<1>;
    let c = D::from_value;
    for (k, g, mixed) in [
        (0., 0., 0.),
        (1., 0.2780640267594353, 0.26871292950927356),
        (25., 1.9549115886541488, 2.492051213677285),
        (1e3, 3.2412808134664823, 6.223545062488363),
        (1e10, 6.446676826599006, 30.854130149691386),
    ] {
        let risk = D::variable(k, 0);
        let s = AcerbiTascheExponentialSpectralRiskSpec {
            portfolio_expected_return_mu: c(0.),
            portfolio_volatility_sigma: c(1.),
            return_skewness_gamma1: c(0.),
            return_excess_kurtosis_gamma2: c(0.),
            cara_spectral_risk_aversion_k: risk,
            reference_es_confidence_alpha: c(0.975),
        };
        let base = evaluate_acerbi_tasche_exponential_spectral_risk_measure(&s);
        let value = base.exponential_spectral_risk_measure;
        close(value.val, g);
        let skew = evaluate_acerbi_tasche_exponential_spectral_risk_measure(
            &AcerbiTascheExponentialSpectralRiskSpec {
                return_skewness_gamma1: c(-0.55),
                return_excess_kurtosis_gamma2: c(2.4),
                ..s
            },
        );
        close(skew.exponential_spectral_risk_measure.val, mixed);
        let d =
            evaluate_dowd_blake_cairns_exponential_spectral_risk(&DowdBlakeCairnsSpectralSpec {
                portfolio_expected_return: c(0.),
                portfolio_volatility: c(1.),
                portfolio_excess_kurtosis: c(0.),
                exponential_risk_aversion_k: risk,
                horizon_years: c(1.),
            });
        close(d.gaussian_exponential_srm.val, g);
        close(d.total_exponential_spectral_risk.val, g);
        if k == 0. {
            close(base.terminal_spectral_weight_at_one.val, 1.);
            close(d.spectral_weight_at_99.val, 1.);
            close(value.d1[0], 0.5 / std::f64::consts::PI.sqrt());
            close(value.d2[0][0], 0.);
        }
        if k == 25. {
            close(value.d1[0] * k, 0.4436063540922912);
            close(value.d2[0][0] * k * k, -0.5276438518755049);
        }
    }
}

#[test]
fn nested_spectral_aversion_matches_direct_quantile_integration() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    // Differentiate the normalized exponential weight in the original
    // Cornish-Fisher quantile integral, integrated at 64 decimal digits.
    for (k, d3, d4) in [
        (1., -0.018361083521110287, 0.006670039455203818),
        (25., 0.00010213108817311368, -0.000012066459928520602),
    ] {
        let r = evaluate_acerbi_tasche_exponential_spectral_risk_measure(
            &AcerbiTascheExponentialSpectralRiskSpec {
                portfolio_expected_return_mu: c(0.),
                portfolio_volatility_sigma: c(1.),
                return_skewness_gamma1: c(-0.55),
                return_excess_kurtosis_gamma2: c(2.4),
                cara_spectral_risk_aversion_k: J::variable(Jet1::variable(Dual2::variable(k, 0))),
                reference_es_confidence_alpha: c(0.975),
            },
        );
        let v = r.exponential_spectral_risk_measure;
        close(v.v.dv.d2[0][0] / d3, 1.);
        close(v.dv.dv.d2[0][0] / d4, 1.);
    }
}

#[test]
fn kusuoka_endpoint_weights_recover_gaussian_es_and_first_order_skew() {
    for (w1, w2, alpha) in [(1., 0., 0.9), (0., 1., 0.975), (0., 0., 0.99)] {
        let r = evaluate_kusuoka_spectral_law_invariant_coherent_risk(&KusuokaSpectralRiskSpec {
            portfolio_expected_return: 0.02,
            portfolio_volatility: 0.2,
            portfolio_skewness: -0.4,
            weight_alpha_90: w1,
            weight_alpha_975: w2,
        });
        let es = gaussian_expected_shortfall(0., 1., alpha);
        close(
            r.baseline_avar_95,
            gaussian_expected_shortfall(0.02, 0.2, 0.95),
        );
        close(r.effective_spectral_vol_multiplier, es);
        close(
            r.skewness_spectral_penalty,
            0.2 * 0.4 * es * ql_math::inv_norm_cdf(alpha) / 6.,
        );
    }
}

#[test]
fn wang_and_power_survival_distortions_respect_their_own_identity_limits() {
    type D = Dual2<1>;
    let c = D::from_value;
    for (lambda, gamma) in [(0., 1.), (0., 1.5), (0.5, 1.), (0.5, 1.5)] {
        let r = evaluate_wang_proportional_hazard_distortion_risk(&WangDistortionRiskSpec {
            loss_mean_pct: c(2.),
            loss_volatility_pct: c(0.01),
            wang_distortion_lambda: c(lambda),
            proportional_hazard_gamma: c(gamma),
            tail_heaviness_xi: D::variable(0., 0),
        });
        let ph = r.proportional_hazard_risk_pct;
        close(r.wang_normal_distortion_risk_pct.val, 2. + 0.01 * lambda);
        close(ph.val, 2. + 0.01 * (gamma - 1.));
        close(ph.d1[0], 0.01 * (gamma - 1.).powi(2));
        close(
            ph.d2[0][0],
            0.01 * (gamma - 1.) * (2. * gamma * gamma - 2. * gamma - 1.),
        );
        close(
            r.distortion_safety_loading_pct.val,
            0.005 * (lambda + gamma - 1.),
        );
        let p = ql_math::norm_cdf(ql_math::inv_norm_cdf(0.01) + lambda);
        close(
            r.decile_tail_weight_multiplier.val,
            50. * (p + 0.01_f64.powf(1. / gamma)),
        );
    }
    let divergent = evaluate_wang_proportional_hazard_distortion_risk(&WangDistortionRiskSpec {
        loss_mean_pct: 1.,
        loss_volatility_pct: 2.,
        wang_distortion_lambda: 0.,
        proportional_hazard_gamma: 4.,
        tail_heaviness_xi: 0.25,
    });
    assert_eq!(divergent.proportional_hazard_risk_pct, f64::INFINITY);
}

#[test]
fn conditional_systemic_risk_preserves_independence_and_balance_sheet_units() {
    for unit in [1., 1e-10] {
        let c = evaluate_adrian_brunnermeier_systemic_delta_covar(
            &AdrianBrunnermeierSystemicCoVarSpec {
                institution_mean_loss_mu_i: 3. * unit,
                institution_volatility_sigma_i: 2. * unit,
                system_mean_loss_mu_s: 0.1 * unit,
                system_volatility_sigma_s: 0.5 * unit,
                normal_correlation_rho: 0.,
                distress_quantile_slope_delta_beta: 0.,
                leverage_maturity_mismatch_m: 0.,
                tail_quantile_z_q: 2.,
            },
        );
        close(c.system_covar_at_median / unit, 1.1);
        close(c.system_covar_in_distress / unit, 1.1);
        let s = BrownleesEngleSystemicSriskCapitalShortfallSpec {
            book_value_of_debt_d: 8. * unit,
            market_value_of_equity_w: 2. * unit,
            prudential_capital_ratio_k: 0.08,
            dynamic_conditional_beta_rho: 1.,
            systemic_crisis_market_decline_c: 0.02,
            idiosyncratic_tail_amplification_theta: 0.,
            funding_run_haircut_psi: 0.05,
        };
        let r = evaluate_brownlees_engle_srisk_capital_shortfall(&s);
        close(r.long_run_marginal_expected_shortfall_lrmes, 0.02);
        close(r.quasi_market_leverage_ratio, 5.);
        close(
            r.conditional_capital_shortfall_srisk / unit,
            0.08 * 8. * 1.05 - 0.92 * 1.96,
        );
        let tail = evaluate_brownlees_engle_srisk_capital_shortfall(
            &BrownleesEngleSystemicSriskCapitalShortfallSpec {
                dynamic_conditional_beta_rho: 100.,
                systemic_crisis_market_decline_c: 0.5,
                ..s
            },
        );
        close(tail.stressed_post_crisis_equity / unit * 2f64.powi(100), 2.);
        let s = AcharyaPedersenPhilipponRichardsonSesSpec {
            initial_equity_capital_w0: 2. * unit,
            quasi_market_leverage_ratio_l0: 5.,
            required_capital_ratio_z: 0.08,
            normal_tail_mes_5pct: 0.02,
            systemic_crisis_tail_multiplier_k: 1.,
            systemic_crisis_probability_pi: 0.,
            systemic_externality_weight_tau: 1.,
        };
        let ses = evaluate_acharya_pedersen_philippon_richardson_ses(&s);
        close(
            ses.dollar_systemic_expected_shortfall_ses / unit,
            0.08 * 10. - 1.96,
        );
        assert_eq!(ses.pigouvian_systemic_risk_tax, 0.);
        for (k, equity) in [(1., 1.96), (40., 0.4)] {
            let r = evaluate_acharya_pedersen_philippon_richardson_ses(
                &AcharyaPedersenPhilipponRichardsonSesSpec {
                    systemic_crisis_tail_multiplier_k: k,
                    systemic_crisis_probability_pi: 0.1,
                    systemic_externality_weight_tau: 1.5,
                    ..s
                },
            );
            close(
                r.dollar_systemic_expected_shortfall_ses / unit,
                0.8 - equity,
            );
            close(r.pigouvian_systemic_risk_tax / unit, 0.15 * (0.8 - equity));
        }
    }
}

#[test]
fn shortfall_backtest_keeps_the_observed_count_and_eliminates_loss_units() {
    for scale in [1., 1e-200] {
        let mut s = AcerbiSzekelyEsBacktestSpec {
            predicted_es_loss_pct: scale,
            realized_exceedance_mean_loss_pct: 1.5 * scale,
            realized_exceedance_rate: 0.001,
            nominal_tail_alpha: 0.001,
            sample_days: 1000.,
        };
        let r = evaluate_acerbi_szekely_expected_shortfall_backtest(&s);
        close(r.z1_conditional_severity_stat, -0.5);
        close(r.z2_unconditional_joint_stat, -0.5);
        s.realized_exceedance_rate = 0.003;
        let three = evaluate_acerbi_szekely_expected_shortfall_backtest(&s);
        close(three.z1_conditional_severity_stat, -0.5);
        close(three.z2_unconditional_joint_stat, -3.5);
        s.realized_exceedance_rate = 0.;
        s.realized_exceedance_mean_loss_pct = f64::NAN;
        let empty = evaluate_acerbi_szekely_expected_shortfall_backtest(&s);
        assert!(empty.z1_conditional_severity_stat.is_nan());
        assert_eq!(empty.z2_unconditional_joint_stat, 1.);
        assert!(empty.studentized_z2_t_score.is_nan());
        assert!(empty.implied_capital_multiplier_addon.is_nan());
    }
}

#[test]
fn nested_coverage_derivatives_follow_the_two_observation_counts() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = 0.75_f64;
    let s = McNeilEmbrechtsPotGpdBacktestSpec {
        historical_losses: (0..10)
            .map(|k| J::from_f64(if k < 2 { 1. } else { 0. }))
            .collect(),
        threshold_u: J::from_f64(0.5),
        confidence_alpha: J::variable(Dual2::variable(c, 0)),
        spectral_risk_aversion_k: J::zero(),
        backtest_var_threshold: J::from_f64(0.5),
    };
    let r = evaluate_mcneil_embrechts_pot_gpd_and_christoffersen_backtest(&s);
    // Two hits overall. The first is only a conditioning state for LR_cc.
    for (lr, x) in [(r.kupiec_lr_uc, 2.), (r.christoffersen_lr_cc, 1.)] {
        let p = 1. - c;
        close(lr.dv.val, 2. * (x / p - 8. / c));
        close(lr.dv.d1[0], 2. * (x / p.powi(2) + 8. / c.powi(2)));
        close(lr.dv.d2[0][0], 4. * (x / p.powi(3) - 8. / c.powi(3)));
    }
}

#[test]
fn aggregate_likelihoods_retain_independence_and_small_departures() {
    let check = |[a, b, c, d]: [f64; 4]| {
        evaluate_christoffersen_bouchaud_var_backtest_and_cumulant_es(
            &ChristoffersenBouchaudVarBacktestAndCumulantSpec {
                total_days_t: (a + b + c + d) as usize,
                count_n00: a,
                count_n01: b,
                count_n10: c,
                count_n11: d,
                var_tail_probability_p: 0.5,
                portfolio_mean_loss: 0.,
                portfolio_std_loss: 1.,
                loss_skewness_gamma1: 0.,
                loss_excess_kurtosis_gamma2: 0.,
            },
        )
    };
    let r = check([9., 6., 6., 4.]);
    assert_eq!(r.christoffersen_independence_lr_ind, 0.);
    // The likelihood gaps are much smaller than one ulp of either log likelihood.
    let a = 100_000_000.;
    let r = check([a, a, a, a + 1.]);
    close(r.christoffersen_independence_lr_ind * a, 0.249999998125);
    close(r.kupiec_unconditional_lr_uc * a, 0.249999999375);
}

#[test]
fn acerbi_summary_matches_daily_statistics_and_rejects_bad_inputs() {
    let es = 4.;
    let summary = AcerbiSzekelyEsBacktestSpec {
        predicted_es_loss_pct: es,
        realized_exceedance_mean_loss_pct: 6.,
        realized_exceedance_rate: 0.5,
        nominal_tail_alpha: 0.25,
        sample_days: 4.,
    };
    let daily =
        acerbi_szekely_es_backtest(&[-5., 0., -7., 2.], &[3.; 4], &[es; 4], 0.75, 0.).unwrap();
    let r = evaluate_acerbi_szekely_expected_shortfall_backtest(&summary);
    assert_eq!(r.z1_conditional_severity_stat, daily.z1.unwrap());
    assert_eq!(r.z2_unconditional_joint_stat, daily.z2);
    assert!(r.studentized_z2_t_score.is_nan());
    assert!(r.implied_capital_multiplier_addon.is_nan());
    for bad in [
        AcerbiSzekelyEsBacktestSpec {
            predicted_es_loss_pct: 0.,
            ..summary
        },
        AcerbiSzekelyEsBacktestSpec {
            realized_exceedance_rate: 1.1,
            ..summary
        },
        AcerbiSzekelyEsBacktestSpec {
            nominal_tail_alpha: f64::NAN,
            ..summary
        },
        AcerbiSzekelyEsBacktestSpec {
            sample_days: -1.,
            ..summary
        },
    ] {
        let r = evaluate_acerbi_szekely_expected_shortfall_backtest(&bad);
        assert!(r.z1_conditional_severity_stat.is_nan() && r.z2_unconditional_joint_stat.is_nan());
    }
    let tiny = 1e-310;
    let r = evaluate_acerbi_szekely_expected_shortfall_backtest(&AcerbiSzekelyEsBacktestSpec {
        predicted_es_loss_pct: tiny,
        realized_exceedance_mean_loss_pct: 1.,
        realized_exceedance_rate: tiny,
        ..summary
    });
    close(r.z2_unconditional_joint_stat, -3.);
}

#[test]
fn aggregate_independence_preserves_transition_curvature_at_the_null() {
    type D = Dual2<1>;
    // Perturb the four cells while fixing both margins.
    let t = D::variable(0., 0);
    let r = evaluate_christoffersen_bouchaud_var_backtest_and_cumulant_es(
        &ChristoffersenBouchaudVarBacktestAndCumulantSpec {
            total_days_t: 25,
            count_n00: t + 9.,
            count_n01: -t + 6.,
            count_n10: -t + 6.,
            count_n11: t + 4.,
            var_tail_probability_p: D::from_value(0.4),
            portfolio_mean_loss: D::zero(),
            portfolio_std_loss: D::one(),
            loss_skewness_gamma1: D::zero(),
            loss_excess_kurtosis_gamma2: D::zero(),
        },
    );
    let lr = r.christoffersen_independence_lr_ind;
    close(lr.val, 0.);
    close(lr.d1[0], 0.);
    close(lr.d2[0][0], 2. * (1. / 9. + 2. / 6. + 1. / 4.));
}

#[test]
fn matched_active_shortfall_forecasts_cancel_before_scaling() {
    type D = Dual2<2>;
    for size in [1., 1e-310] {
        let cash = D::variable(size, 0);
        let hit = D::variable(0.25, 1);
        let summary = AcerbiSzekelyEsBacktestSpec {
            predicted_es_loss_pct: cash,
            realized_exceedance_mean_loss_pct: cash,
            realized_exceedance_rate: hit,
            nominal_tail_alpha: hit,
            sample_days: D::from_value(250.),
        };
        let r = evaluate_acerbi_szekely_expected_shortfall_backtest(&summary);
        for z in [
            r.z1_conditional_severity_stat,
            r.z2_unconditional_joint_stat,
        ] {
            assert_eq!(z.val, 0.);
            assert_eq!(z.d1, [0.; 2]);
            assert_eq!(z.d2, [[0.; 2]; 2]);
        }
    }
}

#[test]
fn regret_and_gaussian_es_keep_representable_amounts() {
    close(downside_variance(&[-1e154; 3]) / 1e308, 1.5);
    for cash in [[1e20, 1., -1e20], [1e20, -1e20, 1.]] {
        let r = try_euler_gaussian_es_allocation_v16(&cash, &vec![vec![0.; 3]; 3], &[1.; 3], 0.975)
            .unwrap();
        assert!(r.non_differentiable);
        close(r.allocation.es, -1.);
        assert_eq!(r.allocation.marginal_es, cash.map(|x| -x));
    }
}

#[test]
fn gaussian_capital_allocations_match_one_holding_and_perfect_hedges() {
    let es = 2.337_802_792_201_415;
    for unit in [1., 1e-10] {
        for rho in [1., -1., 0.6] {
            let k = evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk(
                &KalkbrenerAxiomaticAllocationConfig {
                    subportfolio_loss_volatility: unit,
                    total_portfolio_loss_volatility: unit,
                    tail_loss_correlation: rho,
                    tail_probability_complement: 0.025,
                    tail_kurtosis_multiplier: 1.28,
                },
            );
            close(k.standalone_subportfolio_es / unit, 1.28 * es);
            close(k.kalkbrener_allocated_capital / unit, rho * 1.28 * es);
            close(
                k.axiomatic_diversification_benefit / unit,
                (1. - rho) * 1.28 * es,
            );
            close(k.marginal_es_beta, rho);
            let ch = evaluate_cherny_weighted_var_concave_distortion_capital_allocation(
                &ChernyWeightedVarAllocationSpec {
                    subportfolio_loss_volatility: unit,
                    aggregate_portfolio_volatility: unit,
                    tail_correlation_with_portfolio: rho,
                    distortion_concavity_gamma: 0.,
                    base_tail_probability: 0.025,
                },
            );
            close(ch.standalone_weighted_var / unit, es);
            close(ch.cherny_allocated_capital / unit, rho * es);
            close(
                ch.subadditivity_diversification_benefit / unit,
                (1. - rho) * es,
            );
            close(ch.distortion_tail_multiplier, 1.);
        }
    }
}

#[test]
fn minmaxvar_and_derivatives_match_independent_distorted_quantile_integration() {
    // For c=1+γ, E~Exp(1), the distorted normal loss is
    // −Φ⁻¹(α(1−exp(−E/c))^c). Integrate in log E, holding E fixed.
    let c = Dual2::<2>::from_value;
    let r = evaluate_cherny_weighted_var_concave_distortion_capital_allocation(
        &ChernyWeightedVarAllocationSpec {
            subportfolio_loss_volatility: c(1.),
            aggregate_portfolio_volatility: c(0.5),
            tail_correlation_with_portfolio: c(-0.2),
            distortion_concavity_gamma: Dual2::variable(1., 1) * 1.75 - 1.,
            base_tail_probability: Dual2::variable(1., 0) * 0.025,
        },
    );
    let x = r.standalone_weighted_var;
    close(x.val, 2.804940711356286);
    close(x.d1[0], -0.33000748724093887);
    close(x.d1[1], 1.141777264683122);
    close(x.d2[0][0], 0.2950169745929341);
    close(x.d2[0][1], 0.10363073880106442);
    close(x.d2[1][1], 0.13177456929253892);
    close(r.cherny_allocated_capital.val, -0.2 * x.val);
    close(
        r.distortion_tail_multiplier.val,
        x.val / 2.337_802_792_201_415,
    );
}

#[test]
fn fischer_risk_uses_the_gaussian_positive_part_moment_and_signed_allocation() {
    let c = Dual2::<1>::from_value;
    for (p, norm) in [
        (1., ql_math::norm_pdf(0.)),
        (1.5, 0.5697168953714022),
        (2., std::f64::consts::FRAC_1_SQRT_2),
        (4., 1.5_f64.sqrt().sqrt()),
    ] {
        let s = FischerOneSidedMomentRiskAllocationSpec {
            subportfolio_expected_loss: c(-0.1),
            subportfolio_loss_volatility: c(1.),
            aggregate_loss_volatility: c(2.),
            subportfolio_aggregate_correlation: c(-1.),
            semideviation_weight_a: c(1.),
            moment_exponent_p: Dual2::variable(p, 0),
        };
        let r = evaluate_fischer_one_sided_moment_coherent_risk_allocation(&s);
        close(r.aggregate_coherent_risk_capital.val, -0.25 + 2. * norm);
        close(r.standalone_subportfolio_risk_capital.val, -0.1 + norm);
        close(r.euler_allocated_subportfolio_capital.val, -0.1 - norm);
        close(r.subportfolio_diversification_benefit.val, 2. * norm);
        if p == 2. {
            close(
                r.standalone_subportfolio_risk_capital.d1[0] * p,
                0.5030302257570597,
            );
            close(
                r.standalone_subportfolio_risk_capital.d2[0][0] * p * p,
                -0.3177062013333995,
            );
        }
        let flat = evaluate_fischer_one_sided_moment_coherent_risk_allocation(
            &FischerOneSidedMomentRiskAllocationSpec {
                semideviation_weight_a: c(0.),
                ..s
            },
        );
        close(flat.standalone_subportfolio_risk_capital.val, -0.1);
        close(flat.subportfolio_diversification_benefit.val, 0.);
    }
}

#[test]
fn mixed_cvar_integrates_the_quantile_and_keeps_mixture_endpoints() {
    // Numerical tail integrals of [z+1.5(z³−3z)/24] φ(z).
    let low = 0.7630745883849254;
    let high = 2.2825907029151176;
    for (weight, sigma) in [(0., 1.), (1., 1.), (0.6, 1e-10), (0.5, 0.)] {
        let c = Dual2::<1>::from_value;
        let r = evaluate_rockafellar_uryasev_mixed_cvar_risk_quadrangle(
            &RockafellarUryasevMixedCvarSpec {
                mean_loss_mu: c(-0.2),
                loss_volatility_sigma: c(sigma),
                moderate_confidence_alpha1: c(0.51),
                extreme_confidence_alpha2: c(0.95),
                moderate_spectral_weight_lambda1: Dual2::variable(weight, 0),
                tail_kurtosis_amplification_kappa: c(1.5),
            },
        );
        close(r.moderate_tail_cvar_alpha1.val, -0.2 + sigma * low);
        close(r.extreme_tail_cvar_alpha2.val, -0.2 + sigma * high);
        let unit = sigma.max(1e-10);
        close(
            r.quadrangle_mixed_deviation.val / unit,
            sigma / unit * (weight * low + (1. - weight) * high),
        );
        close(
            r.quadrangle_mixed_cvar_risk.d1[0] / unit,
            sigma / unit * (low - high),
        );
    }
}

#[test]
fn entropic_ambiguity_box_and_zero_budget_hull_preserve_cash_units() {
    for unit in [1., 1e-200, 1e200] {
        for (theta, drift, variance) in [(0., 0., 0.), (0.2, 0., 0.), (0.2, 0.5, 0.75)] {
            let r = evaluate_follmer_knispel_coherent_entropic_ambiguity_risk(
                &FollmerKnispelCoherentEntropicRiskSpec {
                    baseline_expected_gain: 0.1 * unit,
                    baseline_volatility: 2. * unit,
                    entropic_theta: theta / unit,
                    drift_ambiguity_radius: drift * unit,
                    variance_ambiguity_spread: variance,
                },
            );
            close(r.single_prior_entropic_risk / unit, -0.1 + 2. * theta);
            close(
                r.ambiguity_adjusted_entropic_risk / unit,
                -0.1 + drift + 2. * theta * (1. + variance),
            );
            close(r.coherent_entropic_hull_capital / unit, -0.1 + drift);
            close(
                r.model_ambiguity_surcharge / unit,
                drift + 2. * theta * variance,
            );
        }
    }
}

#[test]
fn median_shortfall_uses_a_density_matched_excess_law_and_zero_shape_limit() {
    let c = Dual2::<1>::from_value;
    let run = |xi, t| {
        evaluate_kou_peng_heyde_external_risk_measure(&KouPengHeydeMedianShortfallSpec {
            expected_return: c(0.),
            portfolio_volatility: c(1.),
            heavy_tail_index_xi: Dual2::variable(xi, 0),
            confidence_level_alpha: c(0.975),
            horizon_years: c(t),
        })
    };
    let flat = run(0.25, 0.);
    assert_eq!(flat.gaussian_median_shortfall.val, 0.);
    assert_eq!(flat.heavy_tail_median_shortfall.val, 0.);
    for (xi, ms, es) in [
        (0., 2.2564591306970305, 2.387716061548372),
        (0.25, 2.2836989302487165, 2.530300087217812),
        (0.75, 2.348815050325298, 3.6709722925733264),
    ] {
        let r = run(xi, 1.);
        close(r.gaussian_median_shortfall.val, 2.241402727604947);
        close(r.heavy_tail_median_shortfall.val, ms);
        close(r.expected_shortfall_instability_surcharge.val, es - ms);
    }
    let z = run(0., 1.);
    let b = 1. / 2.337_802_792_201_415;
    close(
        z.heavy_tail_median_shortfall.d1[0],
        b * std::f64::consts::LN_2.powi(2) / 2.,
    );
    close(
        z.heavy_tail_median_shortfall.d2[0][0],
        b * std::f64::consts::LN_2.powi(3) / 3.,
    );
}

#[test]
fn common_cash_shifts_only_expectile_levels_and_preserves_a_nonunit_initial_budget() {
    let c = Dual2::<1>::from_value;
    let run = |cash: f64| {
        let y = Dual2::variable(cash, 0);
        evaluate_and_optimize_expectile_portfolio(&ExpectileRiskAndPortfolioSpec {
            scenario_returns: [[3., -4.], [-5., -1.], [-6., 1.], [4., -2.], [-2., 3.]]
                .iter()
                .map(|r| r.map(|u| y + u).to_vec())
                .collect(),
            initial_weights: vec![c(0.75), c(0.5)],
            tau_confidence: 0.87,
            return_weight_lambda: c(0.10),
            smoothing_eps: 0.1,
        })
    };
    let base = run(0.);
    for sign in [1., -1.] {
        let cash = sign * 2f64.powi(48);
        let r = run(cash);
        close(r.optimal_weights[0].val, base.optimal_weights[0].val);
        close(r.optimal_weights[0].d1[0], 0.);
        close(r.optimal_weights[0].d2[0][0], 0.);
        close(r.omega_gain_loss_ratio.val, base.omega_gain_loss_ratio.val);
        close(r.initial_expectile_exvar.d1[0], -1.25);
        close(r.optimal_expectile_exvar.d1[0], -1.);
        close(r.optimal_expectile_exvar.d2[0][0], 0.);
        close(r.optimal_expected_return.d1[0], 1.);
        assert!(
            (r.optimal_expectile_exvar.val + cash - base.optimal_expectile_exvar.val).abs() <= 0.04
        );
    }
}

#[test]
fn sharpe_uncertainty_and_multiple_testing_use_pearson_moments_and_the_full_family() {
    let c = Dual2::<1>::from_value;
    let mut s = HarveyLiuZhuMultipleTestingSharpeSpec {
        focal_sharpe_ratio: Dual2::variable(0.8, 0),
        benchmark_sharpe_sr0: c(0.1),
        sample_length_t: 21,
        return_skewness: c(0.),
        return_kurtosis_pearson: c(3.),
        num_independent_trials_m: 8,
        cross_sectional_sharpe_std: c(0.3),
        confidence_z_alpha: c(1.96),
        candidate_t_stats: [2., -3., 3., 1., 0., 10.].map(c).to_vec(),
    };
    let r = evaluate_harvey_liu_zhu_multiple_testing_and_mintrl(&s);
    let se = ((1. + 0.5 * 0.8_f64.powi(2)) / 20.).sqrt();
    close(r.sharpe_standard_error.val, se);
    close(r.sharpe_standard_error.d1[0], 0.8 / (40. * se));
    close(
        r.probabilistic_sharpe_ratio_psr.val,
        ql_math::norm_cdf(0.7 / se),
    );
    close(r.minimum_track_record_length_mintrl.val, 11.3488);
    close(r.expected_max_false_sharpe_sr0_star.val, 0.5377042232325429);
    close(r.deflated_sharpe_ratio_dsr.val, 0.846369209819706);
    // Compare with SciPy false_discovery_control(method="by"), padding
    // two unreported tests with p=1 before restoring caller order.
    let by = [
        0.24732643446520522,
        0.019567093372771443,
        0.019567093372771443,
        1.,
        1.,
        3.313547515077781e-22,
    ];
    for (x, y) in r.bhy_fdr_adjusted_p_values.iter().zip(by) {
        close(x.val / y, 1.);
    }
    close(r.raw_two_sided_p_values[5].val / 1.523970604832094e-23, 1.);
    close(r.holm_adjusted_p_values[0].val, 0.22750131948179195);
    close(r.holm_adjusted_p_values[1].val, 0.018898572442821306);
    assert_eq!(
        r.holm_adjusted_p_values[1].into_parts(),
        r.holm_adjusted_p_values[2].into_parts()
    );
    assert_eq!(r.bhy_haircut_sharpe_ratios[4].val, 0.);
    s.focal_sharpe_ratio = c(0.1);
    let tied = evaluate_harvey_liu_zhu_multiple_testing_and_mintrl(&s);
    assert_eq!(tied.minimum_track_record_length_mintrl.val, f64::INFINITY);
    close(tied.probabilistic_sharpe_ratio_psr.val, 0.5);
    s.num_independent_trials_m = usize::MAX;
    let large = evaluate_harvey_liu_zhu_multiple_testing_and_mintrl(&s);
    let m = usize::MAX as f64;
    let h = m.ln() + std::f64::consts::EULER_GAMMA + 0.5 / m;
    close(
        large.bhy_fdr_adjusted_p_values[5].val / (1.523970604832094e-23 * m * h),
        1.,
    );
    assert!(
        large.expected_max_false_sharpe_sr0_star.val > r.expected_max_false_sharpe_sr0_star.val
    );
}

#[test]
fn performance_linkers_use_continuous_factors_at_equal_and_nearly_ruined_returns() {
    let c = Dual2::<1>::from_value;
    let carino = |p, b| {
        evaluate_bacon_brinson_fachler_and_carino_linking(&BaconBrinsonFachlerCarinoSpec {
            portfolio_sector_weights: vec![],
            benchmark_sector_weights: vec![],
            portfolio_sector_returns: vec![],
            benchmark_sector_returns: vec![],
            multi_period_port_returns: vec![p],
            multi_period_bench_returns: vec![b],
        })
    };
    let r = carino(Dual2::variable(0., 0), c(0.)).carino_total_linking_factor;
    close(r.val, 1.);
    close(r.d1[0], -0.5);
    close(r.d2[0][0], 2. / 3.);
    let u = 2f64.powi(-39);
    let r = carino(c(2. * u - 1.), c(u - 1.));
    close(
        r.carino_total_linking_factor.val * u,
        std::f64::consts::LN_2,
    );
    close(r.carino_smoothed_active_return.val / u, 1.);
    let m = evaluate_karnosky_singer_multicurrency_and_menchero_attribution(
        &KarnoskySingerMencheroAttributionSpec {
            portfolio_asset_weights: vec![],
            benchmark_asset_weights: vec![],
            portfolio_currency_weights: vec![],
            benchmark_currency_weights: vec![],
            local_portfolio_returns: vec![],
            local_benchmark_returns: vec![],
            local_eurodollar_rates: vec![],
            base_eurodollar_rate: c(0.),
            spot_fx_returns: vec![],
            multi_period_port_returns: vec![Dual2::variable(0.1, 0), c(0.1)],
            multi_period_bench_returns: vec![c(0.1); 2],
        },
    );
    let z = m.menchero_natural_scaling_multiplier;
    close(z.val, 1.1);
    close(z.d1[0], 0.25);
    close(z.d2[0][0], -1. / 8.8);
    let rf = evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(
        &BaconCarinoMultiPeriodBrinsonSpec {
            portfolio_weights_by_period: vec![vec![1.]; 2],
            benchmark_weights_by_period: vec![vec![1.]; 2],
            portfolio_returns_by_period: vec![vec![1e-18], vec![2e-18]],
            benchmark_returns_by_period: vec![vec![-1e-18], vec![0.]],
            fx_spot_returns_by_sector: vec![],
            foreign_cash_rates_by_sector: vec![],
            domestic_cash_rate: 0.,
        },
    );
    close(rf.cumulative_portfolio_return / 1e-18, 3.);
    close(rf.total_geometric_active_return / 1e-18, 4.);
    close(rf.carino_linked_selection_total / 1e-18, 4.);
    close(rf.multi_period_linking_residual / 1e-18, 0.);
}

#[test]
fn euler_modified_var_agrees_with_a_single_holding_and_negative_capital_keeps_its_sign() {
    let g = evaluate_gourieroux_laurent_scaillet_tasche_cornish_fisher_euler_var_raroc(
        &GlsTascheCornishFisherRarocSpec {
            portfolio_expected_excess_return_mu_p: 0.08,
            portfolio_volatility_sigma_p: 0.15,
            portfolio_skewness_s_p: -0.65,
            portfolio_excess_kurtosis_k_p: 2.4,
            normal_tail_quantile_z_alpha: ql_math::inv_norm_cdf(0.99),
            subportfolio_expected_excess_return_mu_i: 0.08,
            subportfolio_volatility_sigma_i: 0.15,
            subportfolio_portfolio_correlation_rho: 1.,
        },
    );
    let v = cornish_fisher_var(0.08, 0.15, -0.65, 2.4, 0.99);
    close(g.portfolio_modified_var, v);
    close(g.subportfolio_marginal_modified_var, v);
    close(g.subportfolio_euler_raroc, 0.08 / v);
    for unit in [1., 1e-180, 1e180] {
        let t = evaluate_tasche_euler_expected_shortfall_capital_allocation(
            &TascheEulerCapitalAllocationSpec {
                subportfolio_weight: 0.25,
                subportfolio_volatility: 0.12 * unit,
                rest_of_portfolio_volatility: 0.2 * unit,
                portfolio_tail_correlation: -0.8,
                subportfolio_expected_return: 0.04 * unit,
            },
        );
        let capital = -2.665214220345805 * 0.03 / 2f64.sqrt();
        close(t.euler_allocated_es_capital / unit, capital);
        close(t.subportfolio_euler_rorac, 0.01 / capital);
        let h = evaluate_tasche_litterman_hot_spots_best_hedge_es_decomposition(
            &TascheLittermanHotSpotsBestHedgeSpec {
                focal_position_weight_w1: 0.5,
                core_portfolio_weight_w2: 0.5,
                focal_asset_volatility_sigma1: 0.2 * unit,
                core_portfolio_volatility_sigma2: 0.4 * unit,
                asset_core_correlation_rho12: -0.5,
                focal_expected_return_mu1: unit,
                core_expected_return_mu2: unit,
                gaussian_es_tail_multiplier_m_alpha: 2.,
            },
        );
        let es = 2. * 0.03_f64.sqrt() - 1.;
        close(h.total_portfolio_expected_shortfall / unit, es);
        close(h.focal_hot_spot_percentage_share, -50. / es);
        close(h.litterman_best_hedge_trade_delta_w1, 0.);
        close(h.best_hedge_es_reduction / unit, 0.);
    }
}

#[test]
fn cumulant_backtest_integrates_the_skewed_loss_quantile_for_shortfall() {
    for (skew, q, es) in [
        (0.4, 1.7252801694159448, 2.468342277054069),
        (-0.4, 1.4978743755365562, 2.01596085801569),
    ] {
        let r = evaluate_christoffersen_bouchaud_var_backtest_and_cumulant_es(
            &ChristoffersenBouchaudVarBacktestAndCumulantSpec {
                total_days_t: 100,
                count_n00: 91.,
                count_n01: 4.,
                count_n10: 4.,
                count_n11: 1.,
                var_tail_probability_p: 0.05,
                portfolio_mean_loss: 0.,
                portfolio_std_loss: 1.,
                loss_skewness_gamma1: skew,
                loss_excess_kurtosis_gamma2: 1.5,
            },
        );
        close(r.cornish_fisher_var, q);
        close(r.gram_charlier_expected_shortfall, es);
    }
}

#[test]
fn treynor_black_complete_holdings_match_unconstrained_tangency_through_neutral() {
    let betas = [0.6, 1.2, 0.9];
    let var = [0.25, 0.25, 0.5];
    let vm = 0.16;
    let mu = 0.2;
    let mut cov = vec![vec![0.; 4]; 4];
    cov[3][3] = vm;
    for i in 0..3 {
        for j in 0..3 {
            cov[i][j] = betas[i] * betas[j] * vm;
        }
        cov[i][i] += var[i];
        cov[i][3] = betas[i] * vm;
        cov[3][i] = cov[i][3];
    }
    for alpha in [
        [0.; 3],
        [-0.06, -0.01, 0.03],
        [0.125, -0.125, 0.],
        [0.125, -0.125, 1e-10],
        [0.125, -0.125, -1e-10],
    ] {
        let mut excess = vec![mu; 4];
        for i in 0..3 {
            excess[i] = betas[i] * mu + alpha[i];
        }
        let full = try_markowitz_tangency_weights(&cov, &excess).unwrap();
        let r = evaluate_treynor_black_appraisal_portfolio(&TreynorBlackAppraisalPortfolioSpec {
            security_alphas: alpha,
            security_market_betas: betas,
            security_residual_variances: var,
            market_excess_return_mu_m: mu,
            market_return_variance_sigma_m2: vm,
        });
        let active = r.active_portfolio_relative_weights;
        let actual = active.map(|x| r.beta_adjusted_active_allocation_wa * x);
        for (&x, &y) in actual.iter().zip(&full) {
            close(x, y);
        }
        close(1. - actual.iter().sum::<f64>(), full[3]);
        if alpha == [0.125, -0.125, 0.] {
            assert_eq!(active, [0.5, -0.5, 0.]);
        } else if alpha == [0.; 3] {
            assert_eq!(active, [0.; 3]);
        } else {
            close(active.iter().sum::<f64>(), 1.);
        }
        close(r.sharpe_squared_orthogonality_residual, 0.);
        let mean = full.iter().zip(&excess).map(|(x, y)| x * y).sum::<f64>();
        let variance = full
            .iter()
            .zip(&cov)
            .map(|(x, col)| x * col.iter().zip(&full).map(|(c, y)| c * y).sum::<f64>())
            .sum::<f64>();
        close(r.combined_tangency_sharpe_ratio, mean / variance.sqrt());
    }
}

fn copula_desks<T: Real>(nu: T, rho: T) -> McneilFreyCopulaEulerAllocationSpec<T> {
    let c = T::from_f64;
    McneilFreyCopulaEulerAllocationSpec {
        clayton_theta: c(2.),
        gumbel_theta: c(1.5),
        student_t_df_nu: nu,
        student_t_corr_rho: rho,
        desk_weights: [c(1.), c(-1.), c(0.), c(0.)],
        desk_expected_losses: [c(3.), c(1.), c(0.), c(0.)],
        loss_covariance_4x4: [[c(1.); 4]; 4],
        es_tail_multiplier: c(2.),
    }
}

#[test]
fn desk_es_uses_signed_mean_on_a_perfect_hedge_and_scales_to_the_book() {
    let mut s = copula_desks(5., 0.3);
    let r = evaluate_mcneil_frey_copula_tail_and_euler_allocation(&s);
    close(r.total_portfolio_es, 2.);
    close(r.standalone_es_sum, 6.);
    assert_eq!(r.euler_desk_allocations, [3., -1., 0., 0.]);
    close(r.euler_additivity_error, 0.);
    for size in [1., 1e180, 1e-180] {
        s.desk_weights = [size, 0., 0., 0.];
        let r = evaluate_mcneil_frey_copula_tail_and_euler_allocation(&s);
        close(r.total_portfolio_es / size, 5.);
        close(r.euler_desk_allocations[0] / size, 5.);
        close(r.euler_additivity_error / size, 0.);
    }
}

#[test]
fn gaussian_and_factor_es_attribution_are_homogeneous_in_extreme_book_units() {
    for size in [1e-180, 1e180] {
        let r = factor_risk_attribution(&[size], &[vec![1.]], &[vec![9.]], &[16.]);
        close(r.total_volatility / size, 5.);
        close(r.factor_risk_contributions[0] / size, 1.8);
        close(r.idiosyncratic_risk_contribution / size, 3.2);
        close(r.r_squared, 0.36);
        let es = try_euler_gaussian_es_allocation_v16(&[0.], &[vec![25.]], &[size], 0.975).unwrap();
        let k = 2.337_802_792_201_415;
        close(es.allocation.es / size, 5. * k);
        close(es.allocation.marginal_es[0], 5. * k);
        assert!(!es.non_differentiable);
    }
}

#[test]
fn t_copula_uses_student_tails_and_propagates_shape_and_correlation() {
    type D = Dual2<2>;
    let run =
        |nu, rho| evaluate_mcneil_frey_copula_tail_and_euler_allocation(&copula_desks(nu, rho));
    // I_{(1+ρ)/2}((ν+1)/2,1/2), differentiated at 75 decimal digits.
    let x = run(D::variable(5., 1), D::variable(0.3, 0)).student_t_tail_lambda;
    close(x.val, 0.12238653967581632);
    close(x.d1[0], 0.33476031808387335);
    close(x.d1[1], -0.03360434699536837);
    close(x.d2[0][0], 0.7541303868922422);
    close(x.d2[0][1], -0.041913767818924086);
    close(x.d2[1][1], 0.010187304901065864);
    for rho in [-1., 1.] {
        let c = D::from_value;
        let y = run(D::variable(1., 1), c(rho));
        close(y.student_t_tail_lambda.val, (1. + rho) * 0.5);
        let singular = run(c(1.), D::variable(rho, 0));
        assert!(singular.student_t_tail_lambda.val.is_nan());
        close(singular.total_portfolio_es.val, 2.);
    }
}

#[test]
fn bacon_partial_moments_use_all_periods_and_split_ties() {
    type D = Dual2<1>;
    for unit in [1e-180, 1e-10, 0.01, 1e180] {
        let r =
            evaluate_bacon_omega_sortino_and_burke_drawdown(&BaconOmegaSortinoBurkeDrawdownSpec {
                period_returns: [5., 0., 0., 1.].map(|x| D::from_value(x * unit)).to_vec(),
                mar_threshold: D::variable(1., 0) * unit,
                risk_free_rate: D::zero(),
            });
        close(r.mean_return.val / unit, 1.5);
        close(r.upside_potential_lpm1.val / unit, 1.);
        close(r.downside_shortfall_lpm1.val / unit, 0.5);
        close(r.downside_deviation.val / unit, 0.5_f64.sqrt());
        close(r.omega_put_call_parity_error.val / unit, 0.);
        let omega = r.keating_shadwick_omega_ratio;
        close(omega.val, 2.);
        close(omega.d1[0], -3.25);
        close(omega.d2[0][0], 8.125);
        close(r.sortino_ratio.val, 0.5_f64.sqrt());
        close(r.kappa_three_ratio.val, 0.5 / 0.5_f64.cbrt());
    }
    let target = 2_f64.powi(48);
    let r = evaluate_bacon_omega_sortino_and_burke_drawdown(&BaconOmegaSortinoBurkeDrawdownSpec {
        period_returns: vec![target + 0.125, target - 0.0625, target],
        mar_threshold: target,
        risk_free_rate: target,
    });
    close(r.keating_shadwick_omega_ratio, 2.);
    close(r.sortino_ratio, 1. / 3_f64.sqrt());
    close(r.kappa_three_ratio, 3_f64.cbrt() / 3.);
    close(r.omega_put_call_parity_error, 0.);
}

#[test]
fn bacon_burke_counts_troughs_and_martin_counts_underwater_periods() {
    let report = |period_returns| {
        evaluate_bacon_omega_sortino_and_burke_drawdown(&BaconOmegaSortinoBurkeDrawdownSpec {
            period_returns,
            mar_threshold: 0.,
            risk_free_rate: 0.005,
        })
    };
    let r = report(vec![-0.2, 0.1, -0.25, 1., -0.25]);
    let ui =
        ((0.2_f64.powi(2) + 0.12_f64.powi(2) + 0.34_f64.powi(2) + 0.25_f64.powi(2)) / 5.).sqrt();
    close(r.ulcer_drawdown_index, ui);
    close(r.martin_ulcer_ratio, 0.075 / ui);
    close(r.burke_drawdown_ratio, 0.075 / 0.34_f64.hypot(0.25));
    let mut huge = vec![1.; 1100];
    huge.push(-1e-180);
    close(
        report(huge).ulcer_drawdown_index / 1e-180,
        1. / 1101_f64.sqrt(),
    );
    close(
        report(vec![0.4, -1., 0.25]).ulcer_drawdown_index,
        (2_f64 / 3.).sqrt(),
    );
    let flat = report(vec![0.; 3]);
    close(flat.keating_shadwick_omega_ratio, 1.);
    close(flat.sortino_ratio, 0.);
    close(flat.kappa_three_ratio, 0.);
    let up = report(vec![0., 0.01, 0.02]);
    for ratio in [
        up.keating_shadwick_omega_ratio,
        up.sortino_ratio,
        up.kappa_three_ratio,
        up.martin_ulcer_ratio,
        up.burke_drawdown_ratio,
    ] {
        assert_eq!(ratio, f64::INFINITY);
    }
}

#[test]
fn directional_semideviations_bound_the_two_point_extremizers() {
    let eps = 0.05_f64;
    let bound = |b, f, rho| {
        evaluate_natarajan_pachamanova_sim_asymmetric_robust_var(
            &NatarajanPachamanovaSimAsymmetricVarConfig {
                expected_portfolio_return: 0.03,
                backward_downside_deviation: b,
                forward_upside_deviation: f,
                tail_probability_epsilon: eps,
                downside_correlation_concentration: rho,
            },
        )
    };
    for (b, f) in [(0.01, 0.12), (0.2, 0.01), (0., 0.4), (0.4, 0.), (0., 0.)] {
        let r = bound(b, f, 0.01);
        let x = r.asymmetric_robust_var + 0.03;
        close(
            r.asymmetric_robust_var,
            bound(b, f, 0.99).asymmetric_robust_var,
        );
        close(r.tail_tolerance_asymmetric_vars[1], r.asymmetric_robust_var);
        close(
            r.parametric_gaussian_var,
            -0.03 + b.hypot(f) * 1.6448536269514722,
        );
        close(
            r.symmetric_cantelli_worst_case_var,
            -0.03 + b.hypot(f) * 19_f64.sqrt(),
        );
        // At mass epsilon on x, -y offsets the mean. One bound binds.
        let y = eps * x / (1. - eps);
        let u = eps.sqrt() * x;
        let v = (1. - eps).sqrt() * y;
        assert!(u <= b + 1e-14 && v <= f + 1e-14);
        close((u - b).abs().min((v - f).abs()), 0.);
        // With slightly higher mass, x is also the left-continuous VaR.
        let p = eps + 1e-11;
        let smaller = (b / p.sqrt()).min(f * (1. - p).sqrt() / p);
        assert!(smaller <= x + 1e-14 && x - smaller < 1e-9);
        if b * f == 0. {
            close(x, 0.);
        }
    }
}

#[test]
fn one_sided_support_admits_rare_large_negative_offsets() {
    type D = Dual2<1>;
    let c = D::from_value;
    let eval = |theta, u, v| {
        evaluate_goh_sim_tractable_distributionally_robust_risk(
            &GohSimDistributionallyRobustRiskConfig {
                expected_portfolio_loss: c(-0.02),
                positive_deviation_bound: c(u),
                negative_deviation_bound: c(v),
                support_upper_bound: c(0.85),
                ambiguity_aversion_theta: theta,
            },
        )
    };
    let r = eval(D::variable(0.65, 0), 0.14, 0.09);
    close(r.directional_deviation_asymmetry.val, 0.14 / 0.09);
    close(r.worst_case_ambiguity_penalty.val, 0.11568971311013497);
    close(r.worst_case_ambiguity_penalty.d1[0], 0.04517700202370265);
    close(r.worst_case_ambiguity_penalty.d2[0][0], 0.0183102477411627);
    close(
        r.robust_capital_buffer.val,
        r.worst_case_ambiguity_penalty.val,
    );
    // At probabilities p and q, shocks b and -m/q balance. The rest is zero.
    let p = 0.09 / 0.85;
    let q = 1e-15;
    let risk = -0.02
        + ((1. - p - q) + p * (0.65_f64 * 0.85).exp() + q * (-0.65 * 0.09 / q).exp()).ln() / 0.65;
    close(r.tractable_ldr_robust_risk.val, risk);
    for (theta, u, v, expected) in [
        (0., 0.09, 0.09, 0.),
        (1e-80, 0.09, 0.14, 0.09),
        (1e80, 0.14, 0.09, 0.85),
        (0.65, 0., 0.09, 0.),
        (0.65, 0.09, 0., 0.),
    ] {
        close(
            eval(c(theta), u, v).worst_case_ambiguity_penalty.val,
            expected,
        );
    }
}

#[test]
fn delta_gamma_scalar_cantelli_matches_gaussian_moments() {
    let eval = |sigma, trace, f| {
        evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var(&ZymlerKuhnRustemWorstCaseVarSpec {
            expected_linear_loss: -0.008,
            linear_delta_volatility: sigma,
            gamma_concavity_loss_trace: trace,
            gamma_frobenius_dispersion: f,
            tail_probability_epsilon: 0.05,
        })
    };
    let k = 19_f64.sqrt();
    for (s, c) in [(0., 0.), (0., -0.002), (0.024, 0.0045), (0.024, 0.)] {
        // Loss = -.008 + s Z + c Z². E[Z³] = 0 and E[Z⁴] = 3.
        let r = eval(s, c, 2. * f64::abs(c));
        close(r.linear_worst_case_var, -0.008 + k * s);
        let target = -0.008 + c + k * (s * s + 2. * c * c).sqrt();
        close(r.total_semidefinite_worst_case_var, target);
        close(
            r.quadratic_gamma_wcvar_surcharge,
            target - r.linear_worst_case_var,
        );
    }
    close(
        eval(0.25, 0., 1e-100).quadratic_gamma_wcvar_surcharge / 1e-200,
        k,
    );
}

#[test]
fn homogeneous_extremal_var_matches_truncated_quantile_integral() {
    type D = Dual2<2>;
    let c = D::from_value;
    let eval = |d, xi, p| {
        evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound(
            &EmbrechtsPuccettiRuschendorfVarBoundSpec {
                marginal_standalone_var: c(0.032),
                marginal_expected_shortfall: c(0.048),
                portfolio_dimension_d: d,
                tail_pareto_shape_xi: xi,
                tail_probability_complement: c(p),
            },
        )
    };
    // Independent high-precision minimization of the average quantile on
    // [1−p+(d−1)c, 1−c], times d, over 0 ≤ c ≤ p/d.
    let r = eval(D::variable(12., 0), D::variable(0.35, 1), 0.01);
    let z = r.worst_case_rearrangement_var_upper;
    close(z.val, 0.571114804107874);
    close(z.d1[1], -0.04692149634725773);
    close(z.d2[1][1], -0.32225300561273693);
    close(z.d2[0][1], 0.000_295_926_894_454_604_6);
    close(r.best_case_rearrangement_var_lower.val, 0.032);
    for (xi, q) in [(0., 2_f64.ln()), (0.5, 2_f64.sqrt() - 1.)] {
        let v = eval(c(2.), c(xi), 0.03).worst_case_rearrangement_var_upper;
        close(v.val, 2. * (0.032 + 0.016 * q));
    }
    // At large d and near zero shape the omitted mass is exponentially small.
    // Even the first two shape derivatives of d·ES minus the bound vanish.
    let large = eval(c(1e6), D::variable(1e-14, 1), 0.01).worst_case_rearrangement_var_upper;
    close(large.val, 48000.);
    close(large.d1[1], 0.);
    close(large.d2[1][1], 0.);
    for xi in [0., 1e-14, 0.35, 0.99999999999] {
        let u = eval(c(4.), c(xi), 0.025).worst_case_rearrangement_var_upper;
        assert!((4. * 0.032..=4. * 0.048).contains(&u.val));
        close(
            u.val,
            eval(c(4.), c(xi), 0.01)
                .worst_case_rearrangement_var_upper
                .val,
        );
    }
}

#[test]
fn expectile_forecast_minimizes_the_asymmetric_score_of_the_moment_law() {
    type D = Dual2<1>;
    let c = D::from_value;
    let eval = |forecast, tau, skew, vol| {
        evaluate_bellini_bignozzi_elicitable_expectile_risk(&BelliniBignozziExpectileRiskSpec {
            portfolio_loss_mean_pct: c(5.),
            portfolio_loss_vol_pct: c(vol),
            loss_tail_skewness: c(skew),
            expectile_confidence_level: c(tau),
            candidate_risk_forecast_pct: D::variable(forecast, 0),
        })
    };
    // Losses 4 and 9 with probabilities .8 and .2 have σ=2, skew=1.5.
    let e = eval(6.5, 0.8, 1.5, 2.);
    close(e.coherent_expectile_risk_pct.val, 6.5);
    close(e.implied_omega_loss_gain_ratio.val, 4.);
    close(e.asymmetric_expectile_score_loss.val, 2.);
    close(e.asymmetric_expectile_score_loss.d1[0], 0.);
    close(e.asymmetric_expectile_score_loss.d2[0][0], 0.64);
    for f in [0., 4., 5., 7., 9., 10.] {
        let r = eval(f, 0.8, 1.5, 2.);
        let score = |x, p| p * if x > f { 0.8 } else { 0.2 } * (x - f) * (x - f);
        close(
            r.asymmetric_expectile_score_loss.val,
            score(4., 0.8) + score(9., 0.2),
        );
        close(r.forecast_calibration_gap_pct.val, f - 6.5);
    }
    close(eval(5., 0.5, -1.5, 2.).coherent_expectile_risk_pct.val, 5.);
    close(
        eval(5., 0.8, -1.5, 2.).coherent_expectile_risk_pct.val,
        5. + 12. / 17.,
    );
    close(
        eval(5., 0.8, 0., 0.).asymmetric_expectile_score_loss.val,
        0.,
    );
}

#[test]
fn spectral_envelope_moves_only_available_probability_and_preserves_hedges() {
    let risk = |w, radius, rho| {
        evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope(
            &ArtznerDelbaenKusuokaCoherentRiskSpec {
                moderate_tail_es_alpha1: 0.02,
                extreme_stress_tail_es_alpha2: 0.06,
                stress_kusuoka_weight_w: w,
                scenario_envelope_ambiguity_radius: radius,
                diversification_correlation_rho: rho,
            },
        )
    };
    for (w, radius, worst) in [(0., 0., 0.), (0.3, 0.2, 0.5), (0.7, 0.8, 1.), (1., 0.5, 1.)] {
        let standalone = 0.02 + 0.04 * worst;
        for rho in [-1., 0., 0.6, 1.] {
            let r = risk(w, radius, rho);
            close(r.kusuoka_spectral_mixture_es, 0.02 + 0.04 * w);
            close(r.dual_scenario_envelope_uplift, 0.04 * (worst - w));
            let diversified = standalone * ((1. + rho) * 0.5).sqrt();
            close(r.total_coherent_kusuoka_risk_capital, diversified);
            close(
                r.subadditivity_diversification_benefit,
                standalone - diversified,
            );
        }
    }
}

#[test]
fn two_period_risk_uses_the_same_transition_for_the_static_comparison() {
    let normal = evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk(
        &ArtznerMultiperiodCoherentRiskSpec {
            period_expected_return: 0.,
            baseline_period_volatility: 1.,
            stressed_period_volatility: 1e180,
            worst_case_stress_weight: 0.,
            tail_risk_multiplier: 2.,
        },
    );
    close(
        normal.dynamic_time_consistency_surcharge,
        4. - 2. * 2_f64.sqrt(),
    );
    for q in [0., 0.35, 1.] {
        for unit in [1e-180, 1., 1e180] {
            let r = evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk(
                &ArtznerMultiperiodCoherentRiskSpec {
                    period_expected_return: unit,
                    baseline_period_volatility: 2. * unit,
                    stressed_period_volatility: 4. * unit,
                    worst_case_stress_weight: q,
                    tail_risk_multiplier: 3.,
                },
            );
            close(r.normal_state_conditional_risk / unit, 5.);
            close(r.stressed_state_conditional_risk / unit, 11.);
            let dynamic = 5. + (1. - q) * 5. + q * 11.;
            close(r.bellman_time_consistent_risk / unit, dynamic);
            let one_shot = -2. + 3. * (4. + (1. - q) * 4. + q * 16.).sqrt();
            close(
                r.dynamic_time_consistency_surcharge / unit,
                dynamic - one_shot,
            );
        }
    }
}

#[test]
fn wasserstein_avar_uses_covariance_dual_norm_even_at_zero_or_perfect_hedge() {
    let risk = |w, rho, lambda, unit| {
        evaluate_pflug_romisch_wasserstein_robust_risk(&PflugRomischWassersteinRiskSpec {
            portfolio_weights: w,
            asset_expected_returns: [0.; 3],
            asset_volatilities: [unit; 3],
            equicorrelation: rho,
            tail_confidence_alpha: 0.975,
            normal_quantile_z: 1.959963984540054,
            wasserstein_radius: 0.2,
            dual_norm_regularization: lambda,
        })
    };
    for (w, rho) in [([1., -1., 0.], 1.), ([1.; 3], -0.5), ([0.; 3], 0.)] {
        let r = risk(w, rho, 0., 1.);
        close(r.nominal_avar_risk, 0.);
        close(r.distributionally_robust_avar, 0.);
        close(r.ambiguity_radius_sensitivity, 0.);
    }
    // A unit residual survives two opposite, perfectly correlated positions.
    let hedge = risk([1e180, 1., -1e180], 1., 0., 1.);
    close(hedge.ambiguity_radius_sensitivity, 40.);
    close(hedge.nominal_avar_risk, 2.337802792201413);
    for unit in [1e-180, 1., 1e180] {
        let r = risk([1., -2., 1.], 0.5, 0., unit);
        let sig = 3_f64.sqrt();
        close(r.nominal_avar_risk / unit, 2.337802792201413 * sig);
        close(r.ambiguity_radius_sensitivity / unit, 40. * sig);
        close(r.wasserstein_ambiguity_penalty / unit, 8. * sig);
    }
    close(
        risk([1., -1., 0.], 1., 0.5, 1.).ambiguity_radius_sensitivity,
        40.,
    );
}

#[test]
fn kelly_jiang_conditional_tail_loss_scales_with_the_threshold() {
    let report = |lambda, u| {
        evaluate_kelly_jiang_cross_sectional_tail_risk_factor(&KellyJiangTailRiskFactorSpec {
            mean_log_exceedance_ratio_hill: lambda,
            tail_threshold_magnitude_u: u,
            exceedance_count_k: 2.,
            asset_tail_beta_loading_beta_tail: -0.7,
            tail_factor_market_price_of_risk_gamma_kj: 0.2,
            tail_persistence_rho_lambda: 0.,
        })
    };
    for u in [1e-150, 0.05, 1e100] {
        let r = report(0.5, u);
        close(r.implied_pareto_tail_index, 2.);
        // At exponent 2 the upper 1% of the exceedances starts at 10u.
        close(r.conditional_expected_tail_loss / u, 20.);
        close(r.adjusted_dynamic_tail_risk_index, 0.625 * (1. + 0.5 * u));
        close(
            r.required_tail_risk_premium,
            -0.14 * r.adjusted_dynamic_tail_risk_index,
        );
    }
    assert_eq!(
        report(1., 0.02).conditional_expected_tail_loss,
        f64::INFINITY
    );
    close(report(0.01, 0.02).implied_pareto_tail_index, 100.);
}

#[test]
fn proportional_dynamic_var_cap_prices_the_lognormal_tail_and_wealth_floor() {
    let cap = |pi, limit, sig, t, cushion| {
        evaluate_cuoco_he_issaenko_dynamic_var_limit(&CuocoHeIssaenkoDynamicVarSpec {
            unconstrained_merton_weight: pi,
            dynamic_var_wealth_limit: limit,
            risky_asset_volatility: sig,
            var_evaluation_horizon: t,
            wealth_cushion_ratio: cushion,
        })
    };
    for (l, c, loss) in [
        (0.01, 0.5, 0.01),
        (0.08, 0.01, 0.01 / 1.01),
        (0.08, 0.5, 0.08),
        (0., 0.1, 0.),
    ] {
        for pi in [0.68, -0.68] {
            let r = cap(pi, l, 0.21, 0.04, c);
            let b = r.dynamic_var_permissible_weight_cap;
            let drift = 3. * pi.abs() * 0.21 * 0.21;
            let w = ((b * drift - 0.5 * (0.21 * b).powi(2)) * 0.04
                - 2.3263478740408408 * b * 0.21 * 0.2)
                .exp();
            close(1. - w, loss);
            let x = pi.abs().min(b);
            close(r.optimal_dynamically_constrained_weight, x.copysign(pi));
            close(r.dynamic_consistency_stabilization_wedge, pi.abs() - x);
            close(
                r.binding_var_limit_welfare_cost_bps,
                15000. * 0.21 * 0.21 * (pi.abs() - x).powi(2),
            );
        }
    }
    for (vol, t) in [(0., 0.04), (0.2, 0.)] {
        let r = cap(-0.2, 0.01, vol, t, 0.);
        assert_eq!(r.dynamic_var_permissible_weight_cap, f64::INFINITY);
        close(r.optimal_dynamically_constrained_weight, -0.2);
        close(r.binding_var_limit_welfare_cost_bps, 0.);
    }
}

#[test]
fn basak_shapiro_one_year_budget_replication_and_digital_jump() {
    type D = Dual2<1>;
    let c = D::from_value;
    let report = |pi, eta, sig, theta| {
        evaluate_basak_shapiro_var_risk_management_horizon(&BasakShapiroVarRiskManagementSpec {
            unconstrained_merton_weight: c(pi),
            var_constraint_tightness: c(eta),
            var_exception_probability_alpha: c(0.025),
            risky_asset_volatility: c(sig),
            limited_expected_loss_weight: D::variable(theta, 0),
        })
    };
    // 60-digit budget solve in the wealth multiplier. The initial risky
    // fraction is E_Q[(Z+h)W]/σ, including any jump at the cutoff.
    for (theta, allocation, damp, grad, hess) in [
        (
            0.002,
            0.6054905687960229,
            0.01725512467853775,
            -0.3194519453598473,
            0.009975175994711805,
        ),
        (
            0.42,
            0.5658886274816626,
            1.0133202297204747,
            -0.00016008460188290318,
            0.004181279952221552,
        ),
    ] {
        for sign in [1., -1.] {
            let r = report(sign * 0.62, 0.35, 0.19, theta);
            close(
                r.intermediate_state_weight_reduction.val,
                0.034_351_645_430_191_08,
            );
            close(r.var_tail_loss_amplification_ratio.val, 1.0133817326891006);
            close(r.lel_expected_shortfall_tail_dampening.val, damp);
            let weight = r.optimal_regulated_risky_weight;
            close(weight.val, sign * allocation);
            close(weight.d1[0], sign * grad);
            close(weight.d2[0][0], sign * hess);
        }
    }
    // At very high h the unscaled shortfalls both underflow.
    let extreme = report(1., 0.35, 100., 0.);
    close(extreme.var_tail_loss_amplification_ratio.val, 1.);
    close(extreme.lel_expected_shortfall_tail_dampening.val, 0.);
    let pure = report(0.62, 0.35, 0.19, 0.);
    close(pure.optimal_regulated_risky_weight.val, 0.6061294926389924);
    close(pure.lel_expected_shortfall_tail_dampening.val, 0.);
    for (pi, eta, sig, theta) in [
        (0.62, 0., 0.19, 0.),
        (-0.3, 0.35, 0., 0.5),
        (0., 0.35, 0.19, 0.5),
    ] {
        let r = report(pi, eta, sig, theta);
        close(r.intermediate_state_weight_reduction.val, 0.);
        close(r.var_tail_loss_amplification_ratio.val, 1.);
        close(r.lel_expected_shortfall_tail_dampening.val, 0.);
        close(r.optimal_regulated_risky_weight.val, pi);
    }
}

#[test]
fn minmaxvar_acceptability_is_the_stress_where_the_distorted_bid_vanishes() {
    type D = Dual2<1>;
    let c = D::from_value;
    let eval = |mu, sig, skew, excess, stress| {
        evaluate_cherny_madan_minmaxvar_acceptability_index(&ChernyMadanAcceptabilityIndexSpec {
            expected_excess_pnl: D::variable(mu, 0),
            pnl_volatility: c(sig),
            downside_skewness: c(skew),
            excess_kurtosis: c(excess),
            minmaxvar_stress_gamma: c(stress),
        })
    };
    // Symmetric ±1 and γ=1 give Ψ(.5)=1−(1−√.5)².
    let m = 2. * (2_f64.sqrt() - 1.);
    let fair = eval(m, 1., 0., -2., 1.);
    close(fair.conic_acceptability_floor.val, 0.);
    close(fair.cherny_madan_acceptability_index.val, 1.);
    close(fair.distortion_shift_multiplier.val, m);
    // Direct 70-digit three-point CDF sum and differentiation of its zero.
    let r = eval(13.5, 21., -0.6, 2.2, 0.45);
    let index = r.cherny_madan_acceptability_index;
    close(r.conic_acceptability_floor.val, 0.7117675764939231);
    close(index.val, 0.4763367883023776);
    close(index.d1[0], 0.0370864370579134);
    close(index.d2[0][0], 0.000240033144569395);
    let neutral = eval(13.5, 21., -0.6, 2.2, 0.);
    close(neutral.cherny_madan_acceptability_index.val, index.val);
    close(neutral.conic_bid_ask_spread.val, 0.);
    close(
        eval(-0.2, 1., 0., 0., 0.5)
            .cherny_madan_acceptability_index
            .val,
        0.,
    );
    for sig in [0., 1.] {
        assert_eq!(
            eval(1., sig, 0., -2., 0.5)
                .cherny_madan_acceptability_index
                .val,
            f64::INFINITY
        );
    }
    assert!(
        eval(1., 1., 2., 0., 0.5)
            .conic_acceptability_floor
            .val
            .is_nan()
    );
}

#[test]
fn entropic_sharing_minimizes_the_sum_and_keeps_a_small_gain_on_large_cash() {
    let report = |mu, sig, t1, t2| {
        evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk(
            &JouiniSchachermayerTouziInfConvolutionSpec {
                aggregate_loss_volatility: sig,
                agent1_risk_tolerance: t1,
                agent2_risk_tolerance: t2,
                tail_quantile_alpha: 0.75,
                expected_aggregate_loss: mu,
            },
        )
    };
    for unit in [1e-180, 1., 1e180] {
        let r = report(-unit, 3. * unit, unit, 2. * unit);
        let x = r.optimal_agent1_comonotone_share;
        close(x, (1. - x) / 2.);
        close(r.standalone_agent1_risk / unit, 8.);
        close(
            r.inf_convolution_shared_risk / unit,
            -1. + 9. * (x * x + (1. - x).powi(2) / 2.),
        );
        close(r.risk_sharing_welfare_gain / unit, 6.);
    }
    close(report(1e40, 3., 1., 2.).risk_sharing_welfare_gain, 6.);
    close(report(-0.1, 0., 1., 2.).inf_convolution_shared_risk, -0.1);
}

#[test]
fn generalized_deviation_beta_is_the_ratio_of_conditional_tail_means() {
    type D = Dual2<1>;
    let c = D::from_value;
    let z = 1.6448536269514722;
    let hazard = 2.062712807507426;
    for rho in [0.65, -0.4, 0.] {
        for skew in [0., 0.28] {
            let r = evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm(
                &RockafellarUryasevZabarankinDeviationSpec {
                    asset_volatility: c(0.22),
                    market_volatility: c(0.16),
                    market_correlation: c(rho),
                    downside_tail_asymmetry: D::variable(skew, 0),
                    market_risk_premium: c(-0.065),
                },
            );
            // E[M | M<−z]=−h and E[M² | M<−z]=1+zh.
            let beta = 0.22 * (rho * hazard + skew * 0.5 * z * hazard) / (0.16 * hazard);
            close(r.symmetric_capm_beta.val, 0.22 * rho / 0.16);
            close(r.generalized_deviation_beta.val, beta);
            close(r.required_deviation_excess_return.val, -0.065 * beta);
            close(r.generalized_deviation_beta.d1[0], 0.22 * z / 0.32);
            close(
                r.asset_cvar_deviation.d1[0],
                0.22 * hazard * rho * rho * z / 2.,
            );
            if skew == 0. {
                close(r.asset_cvar_deviation.val, 0.22 * hazard);
            }
        }
    }
}

#[test]
fn concentration_limit_bounds_signed_allocations_and_euler_credits_hedges() {
    let alloc = |mu, sig, rho, limit| {
        evaluate_kalkbrener_axiomatic_allocation(&KalkbrenerAxiomaticAllocationSpec {
            expected_return: mu,
            volatility: sig,
            correlation: rho,
            risk_aversion: 3.,
            capital: 100.,
            concentration_limit: limit,
        })
    };
    for (mu, sig, limit, weight) in [
        (0.075, 0.18, 0.25, 0.25),
        (-0.03, 0.5, 0.25, -0.04),
        (0., 0., 1., 0.),
        (-0.01, 0., 0.4, -0.4),
        (0.2, 0.4, 0., 0.),
    ] {
        let r = alloc(mu, sig, -0.5, limit);
        close(r.optimal_allocation, 100. * weight);
        close(r.return_contribution, 100. * weight * mu);
        close(r.risk_contribution, 100. * weight * sig * (-0.5));
        close(
            r.diversification_benefit + r.risk_contribution,
            100. * weight.abs() * sig,
        );
    }
}

#[test]
fn macro_quantiles_pool_a_crossing_and_caviar_preserves_zero_slopes() {
    let forecast = |x, sigma, beta| {
        evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside(
            &GiglioKellyPruittSystemicDownsideSpec {
                covar_mes_tail_indicator_s1: x,
                srisk_capital_shortfall_indicator_s2: x,
                credit_funding_illiquidity_indicator_s3: x,
                unconditional_macro_growth_mean_mu: 0.02,
                baseline_macro_volatility_sigma_y: sigma,
                pqr_downside_quantile_slope_beta: beta,
            },
        )
    };
    let flat = forecast(0., 0., 0.);
    close(flat.conditional_5pct_macro_growth_quantile, 0.02);
    close(flat.conditional_95pct_macro_growth_quantile, 0.02);
    let cross = forecast(-4., 0.01, 0.1);
    close(
        cross.conditional_5pct_macro_growth_quantile,
        cross.conditional_95pct_macro_growth_quantile,
    );
    let news = |r, u, d, p| {
        evaluate_engle_manganelli_asymmetric_slope_caviar_quantile(
            &EngleManganelliAsymmetricCaviarSpec {
                lagged_var_quantile_q_prev: 0.01,
                lagged_portfolio_return_r_prev: r,
                caviar_intercept_beta0: 0.,
                autoregressive_persistence_beta1: p,
                positive_return_slope_beta2: u,
                negative_return_slope_beta3: d,
            },
        )
    };
    let a = news(-0.02, 0., 0., 0.99);
    close(a.asymmetric_slope_caviar_var, 0.0099);
    close(a.stationary_unconditional_caviar_var, 0.);
    close(
        a.implied_caviar_expected_shortfall,
        0.0099 * 1.1456645199483242,
    );
    let b = news(-0.02, 0.1, 0.4, 0.);
    let rev = news(0.02, 0.1, 0.4, 0.);
    close(
        b.asymmetric_slope_caviar_var - rev.asymmetric_slope_caviar_var,
        0.006,
    );
    close(b.stationary_unconditional_caviar_var, 0.002);
}

#[test]
fn gaussian_covar_depends_on_system_volatility_and_signed_correlation() {
    type J = Dual2<3>;
    let c = J::from_value;
    for rho in [-1_f64, -0.6, 0., 0.6, 1.] {
        let s = AdrianBrunnermeierSystemicCoVarSpec {
            institution_mean_loss_mu_i: c(-0.02),
            institution_volatility_sigma_i: J::variable(0.032, 0),
            system_mean_loss_mu_s: c(-0.01),
            system_volatility_sigma_s: c(0.024),
            normal_correlation_rho: c(rho),
            distress_quantile_slope_delta_beta: J::variable(0., 1),
            leverage_maturity_mismatch_m: J::variable(1.45, 2),
            tail_quantile_z_q: c(2.),
        };
        let r = evaluate_adrian_brunnermeier_systemic_delta_covar(&s);
        let median = -0.01 + 2. * 0.024 * (1. - rho * rho).sqrt();
        close(r.institution_standalone_var_q.val, -0.02 + 2. * 0.032);
        close(r.system_covar_at_median.val, median);
        close(r.system_covar_in_distress.val, median + 2. * rho * 0.024);
        assert!(r.system_covar_in_distress.all_lanes_finite());
        let delta = r.systemic_delta_covar_contribution;
        close(delta.val, 2. * rho * 0.024);
        close(delta.d1[0], 0.);
        close(delta.d1[1], 1.45 * 2. * 0.032);
        close(delta.d1[2], 0.);
        close(delta.d2[0][1], 1.45 * 2.);
        close(delta.d2[1][2], 2. * 0.032);
        let bumped = evaluate_adrian_brunnermeier_systemic_delta_covar(
            &AdrianBrunnermeierSystemicCoVarSpec {
                distress_quantile_slope_delta_beta: c(0.22),
                ..s
            },
        );
        close(
            bumped.tail_quantile_spillover_beta_q.val,
            rho * 0.024 / 0.032 + 0.22 * 1.45,
        );
        close(
            bumped.systemic_delta_covar_contribution.val,
            2. * (rho * 0.024 + 0.22 * 1.45 * 0.032),
        );
        assert_eq!(
            bumped.institution_standalone_var_q,
            r.institution_standalone_var_q
        );
        assert_eq!(bumped.system_covar_at_median, r.system_covar_at_median);
    }
}

fn cumulant<T: Real>(n: f64, decay: T, sigma: f64) -> BouchaudPottersCumulantSmileReport<T> {
    let c = T::from_f64;
    evaluate_bouchaud_potters_power_law_cumulant_and_smile_scaling(
        &BouchaudPottersCumulantSmileSpec {
            single_period_vol: c(sigma),
            single_period_skewness: c(-0.2),
            single_period_excess_kurtosis: c(3.),
            vol_of_vol_kurtosis_component: c(0.25),
            vol_decorrelation_steps: decay,
            horizon_steps_n: c(n),
            log_moneyness: T::zero(),
            confidence_z: c(2.33),
        },
    )
}

#[test]
fn aggregate_kurtosis_counts_distinct_pairs_at_each_positive_lag() {
    for horizon in [1, 2, 7, 20, 252] {
        let n = f64::from(horizon);
        for decay in [0.2, 1., 10., 1e12] {
            let r = cumulant(n, Dual2::<1>::variable(decay, 0), 0.02);
            let mut k = 3. / n;
            let (mut d1, mut d2) = (0., 0.);
            // Each positive lag j has n-j pairs and covariance proportional to exp(−j/τ).
            for j in 1..horizon {
                let lag = f64::from(j);
                let term = 6. * 0.25 * (n - lag) * (-lag / decay).exp() / (n * n);
                k += term;
                d1 += term * lag / (decay * decay);
                d2 += term * lag * (lag - 2. * decay) / decay.powi(4);
            }
            let kurt = r.bouchaud_potters_persistent_kurtosis_k4;
            close(kurt.val, k);
            close(kurt.d1[0], d1);
            close(kurt.d2[0][0], d2);
            close(r.kurtosis_persistence_amplification.val, k * n / 3.);
        }
    }
}

#[test]
fn smile_at_the_money_matches_the_signed_shift_in_any_return_units() {
    for unit in [1., 1e-180, 1e180] {
        let r = cumulant(20., 10., unit);
        let k = r.bouchaud_potters_persistent_kurtosis_k4;
        close(r.atm_implied_vol_kurtosis_shift / unit, -k / 24.);
        close(r.cumulant_smile_implied_vol / unit, 1. - k / 24.);
        close(r.naive_sqrt_t_gaussian_var / unit, 2.33 * 20_f64.sqrt());
        close(
            r.sqrt_time_var_underestimation_ratio,
            (r.bouchaud_potters_non_gaussian_var / unit) / (2.33 * 20_f64.sqrt()),
        );
    }
}

#[test]
fn hill_aggregation_compares_var_with_the_sum_of_standalone_vars() {
    // Hill fit ξ=1/2. For four iid regularly varying losses the asymptotic
    // sum quantile doubles, giving half the sum of standalone quantiles.
    let r = try_evaluate_embrechts_hill_pickands_and_subexponential_tail(
        &EmbrechtsHillPickandsSubexponentialSpec {
            loss_samples: vec![0.5_f64.exp(), 1., 0.75, 0.5],
            tail_order_k: 1,
            extreme_tail_prob: 0.01,
            portfolio_positions_count: 4,
        },
    )
    .unwrap();
    close(r.hill_xi_tail_index, 0.5);
    close(r.subexponential_sum_to_single_tail_multiplier, 2.);
    close(r.superadditive_var_excess_ratio, 0.5);
}
