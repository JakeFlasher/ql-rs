use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_portfolio::*;

fn close(value: f64, expected: f64) {
    assert!(
        (value - expected).abs() <= 2e-13 * (1. + expected.abs()),
        "{value} vs {expected}"
    );
}

fn prior() -> BlackLittermanSpec<f64> {
    BlackLittermanSpec::new(
        vec![vec![0.04, 0.01], vec![0.01, 0.09]],
        vec![0.6, 0.4],
        2.5,
        0.05,
        vec![],
        vec![],
        vec![],
    )
}

#[test]
fn no_views_and_uninformative_views_have_the_same_predictive_covariance() {
    let mut s = prior();
    let mut i = IdzorekBlackLittermanSpec {
        covariance: s.covariance.clone(),
        market_weights: s.market_weights.clone(),
        risk_aversion: s.risk_aversion,
        tau: s.tau,
        view_matrix: vec![],
        view_returns: vec![],
        view_confidences: vec![],
    };
    let plain = try_black_litterman_posterior(&s).unwrap();
    let idzorek = try_idzorek_black_litterman_posterior(&i).unwrap();
    s.view_matrix = vec![vec![0., 0.]];
    s.view_returns = vec![1.];
    s.omega = vec![vec![0.04]];
    i.view_matrix = vec![vec![1., -1.]];
    i.view_returns = vec![1.];
    i.view_confidences = vec![0.];
    for p in [
        plain,
        idzorek,
        try_black_litterman_posterior(&s).unwrap(),
        try_idzorek_black_litterman_posterior(&i).unwrap(),
    ] {
        for a in 0..2 {
            close(p.expected_returns[a], [0.07, 0.105][a]);
            close(p.weights[a], s.market_weights[a]);
            for b in 0..2 {
                close(p.covariance[a][b], 1.05 * s.covariance[a][b]);
            }
        }
    }
}

#[test]
fn independent_precision_update_with_correlated_views_is_invariant_to_view_units() {
    use nalgebra::{Matrix2, Vector2};
    let mut s = prior();
    let sigma = Matrix2::new(0.04, 0.01, 0.01, 0.09);
    let omega = Matrix2::new(0.002, -0.0007, -0.0007, 0.003);
    let p = Matrix2::new(1., -1., 0., 1.);
    let q = Vector2::new(-0.02, 0.09);
    let pi = Vector2::new(0.07, 0.105);
    let prior_precision = (sigma * s.tau).try_inverse().unwrap();
    let loading = p.transpose() * omega.try_inverse().unwrap();
    let uncertainty = (prior_precision + loading * p).try_inverse().unwrap();
    let mu = uncertainty * (prior_precision * pi + loading * q);
    let weights = sigma.try_inverse().unwrap() * mu;
    for units in [[1., 1.], [1e-8, -1e6], [1e100, -1e-100]] {
        s.view_returns = (0..2).map(|i| q[i] * units[i]).collect();
        s.view_matrix = (0..2)
            .map(|i| vec![p[(i, 0)] * units[i], p[(i, 1)] * units[i]])
            .collect();
        s.omega = (0..2)
            .map(|i| {
                (0..2)
                    .map(|j| omega[(i, j)] * units[i] * units[j])
                    .collect()
            })
            .collect();
        let post = try_black_litterman_posterior(&s).unwrap();
        for a in 0..2 {
            close(post.expected_returns[a], mu[a]);
            close(post.weights[a], weights[a] / weights.sum());
            for b in 0..2 {
                close(post.covariance[a][b], sigma[(a, b)] + uncertainty[(a, b)]);
            }
        }
    }
}

#[test]
fn confidence_interpolates_the_prior_and_the_view_with_mixed_greeks() {
    type D = Dual2<2>;
    let c = D::variable(0.5, 0);
    for unit in [1., -1e-8, 1e100] {
        let q = D::variable(0.12, 1);
        let id = try_idzorek_black_litterman_posterior(&IdzorekBlackLittermanSpec {
            covariance: vec![vec![D::from_value(0.04)]],
            market_weights: vec![D::one()],
            risk_aversion: D::from_value(2.),
            tau: D::from_value(0.05),
            view_matrix: vec![vec![D::from_value(unit)]],
            view_returns: vec![q * unit],
            view_confidences: vec![c],
        })
        .unwrap();
        let mu = id.expected_returns[0];
        close(mu.val, 0.1);
        close(mu.d1[0], 0.04);
        close(mu.d1[1], 0.5);
        close(mu.d2[0][1], 1.);
        close(id.covariance[0][0].val, 0.041);
        close(id.covariance[0][0].d1[0], -0.002);
        close(id.weights[0].val, 1.25);
        close(id.weights[0].d2[0][1], 12.5);

        let details = solve_meucci_idzorek_black_litterman_and_plausibility(
            &MeucciIdzorekBlackLittermanSpec {
                covariance: vec![vec![0.04]],
                market_weights: vec![1.],
                risk_aversion_lambda: 2.,
                tau: 0.05,
                view_matrix_p: vec![vec![unit]],
                view_returns_q: vec![0.12 * unit],
                view_confidences: vec![0.5],
            },
        );
        close(details.optimal_posterior_weights[0], 1.25);
        close(details.calibrated_omega_diagonal[0] / unit / unit, 0.002);
        close(details.mahalanobis_plausibility_squared, 0.2);
        close(details.view_weight_sensitivities_l2[0] * unit.abs(), 6.25);
    }
}

#[test]
fn covariance_validation_and_failed_exact_views_preserve_the_callers_tape() {
    let mut s = prior();
    s.covariance[0][1] = 0.011;
    assert_eq!(
        try_black_litterman_posterior(&s),
        Err(AllocationError::InvalidDimensions)
    );
    let mut s = prior();
    s.view_matrix = vec![vec![1., 0.]];
    s.view_returns = vec![0.12];
    s.omega = vec![vec![-0.001]];
    assert_eq!(
        try_black_litterman_posterior(&s),
        Err(AllocationError::SingularCovariance)
    );

    let guard = TapeScope::guard();
    let q = TapeScope::with_active(|t| t.input(0.12));
    let s = BlackLittermanSpec::new(
        vec![vec![TapeVar::from_f64(0.04)]],
        vec![TapeVar::one()],
        TapeVar::from_f64(2.),
        TapeVar::from_f64(0.05),
        vec![vec![TapeVar::one()]; 2],
        vec![q, q],
        vec![vec![TapeVar::zero(); 2]; 2],
    );
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        try_black_litterman_posterior(&s),
        Err(AllocationError::SingularCovariance)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    close(TapeScope::gradient_from(q * q).gradient(q), 0.24);
    guard.stop().unwrap();
}

#[test]
fn he_litterman_tilt_prices_relative_views_under_the_original_covariance() {
    use ql_portfolio::{
        HeLittermanBlackLittermanTiltSpec,
        evaluate_litterman_he_institutional_equilibrium_posterior_black_litterman_tilt as evaluate,
    };
    let mut s = HeLittermanBlackLittermanTiltSpec {
        risk_aversion_delta: 2.5,
        market_cap_weight_asset1_w1: 0.60,
        asset1_volatility_sigma1: 0.16,
        asset2_volatility_sigma2: 0.22,
        asset_correlation_rho: 0.35,
        prior_uncertainty_scalar_tau: 0.05,
        relative_view_outperformance_q: 0.035,
        view_error_volatility_sigma_omega: 0.04,
    };
    for omega in [0.04, 0.0001] {
        s.view_error_volatility_sigma_omega = omega;
        let h = evaluate(&s);
        let w = h.posterior_optimal_weight_asset1;
        close(w, 0.60 + h.active_relative_view_tilt_intensity);
        close(
            h.posterior_expected_return_asset1,
            2.5 * (w * 0.16 * 0.16 + (1. - w) * 0.35 * 0.16 * 0.22),
        );
        let p = try_black_litterman_posterior(&BlackLittermanSpec::new(
            vec![vec![0.0256, 0.01232], vec![0.01232, 0.0484]],
            vec![0.60, 0.40],
            2.5,
            0.05,
            vec![vec![1., -1.]],
            vec![0.035],
            vec![vec![omega * omega]],
        ))
        .unwrap();
        close(w, p.weights[0]);
        close(h.posterior_expected_return_asset1, p.expected_returns[0]);
    }
}

#[test]
fn pooled_spread_includes_dispersion_between_the_prior_and_the_view() {
    type D = Dual2<1>;
    let c = D::from_value;
    for unit in [1., 1e-80, 1e80] {
        let r = evaluate_meucci_satchell_scowcroft_entropy_pooling_view_allocation(
            &MeucciEntropyPoolingAllocationSpec {
                prior_mean_asset1_mu1: c(0.),
                prior_mean_asset2_mu2: c(0.),
                prior_variance_asset1_v1: c(0.01 * unit * unit),
                prior_variance_asset2_v2: c(0.01 * unit * unit),
                prior_correlation_rho12: c(0.),
                spread_view_target_v: c(0.2 * unit),
                spread_view_variance_tau2: c(0.02 * unit * unit),
                view_confidence_c: D::variable(0.5, 0),
            },
        );
        // A 50:50 mixture of spread means 0 and .2 adds .01 to variance .02.
        close(r.posterior_mean_asset1.val / unit, 0.05);
        close(r.posterior_mean_asset2.val / unit, -0.05);
        close(r.relative_entropy_kl_divergence.val, 1.);
        let sr = r.posterior_squared_sharpe_ratio;
        close(sr.val, 1. / 3.);
        close(sr.d1[0], 4. / 3.);
        close(sr.d2[0][0], 32. / 9.);
    }
}

#[test]
fn robust_allocation_satisfies_stationarity_and_the_envelope_theorem() {
    type D = Dual2<1>;
    let c = D::from_value;
    for unit in [1., 1e-60, 1e60] {
        let r = evaluate_garlappi_uppal_wang_multi_prior_ambiguity_portfolio(
            &GarlappiUppalWangMultiPriorPortfolioSpec {
                sample_mean_asset1_mu1: D::variable(0.2, 0) * unit,
                sample_mean_asset2_mu2: c(0.05 * unit),
                variance_asset1_v1: c(0.048 * unit * unit),
                variance_asset2_v2: c(0.026 * unit * unit),
                correlation_rho12: c(0.25),
                risk_aversion_gamma: c(3. / unit),
                ambiguity_radius_epsilon: c(0.42),
                estimation_sample_size_t: c(60.),
            },
        );
        let x = r.ambiguity_robust_weight_asset1;
        let w = x.val;
        let cov = 0.25 * (0.048_f64 * 0.026).sqrt();
        let var = 0.048 * w * w + 0.026 * (1. - w).powi(2) + 2. * cov * w * (1. - w);
        let half_derivative = (0.074 - 2. * cov) * w + cov - 0.026;
        close((3. + (0.007 / var).sqrt()) * half_derivative, 0.15);
        let ce = r.max_min_certainty_equivalent;
        close(ce.d1[0] / unit, w);
        close(ce.d2[0][0] / unit, x.d1[0]);
    }
}

#[test]
fn bayes_stein_uses_the_supplied_mahalanobis_distance_once() {
    let r = evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio(
        &JorionBayesSteinPortfolioSpec {
            asset_count_n: 25.,
            sample_length_t: 120.,
            focal_asset_sample_mean_yi: 0.1,
            min_variance_grand_mean_y0: 0.05,
            mahalanobis_mean_dispersion_q: 0.25,
        },
    );
    close(r.bayes_stein_prior_precision_lambda, 108.);
    close(r.grand_mean_shrinkage_weight_w, 27. / 57.);
    close(
        r.bayes_stein_shrunk_expected_return_bps,
        1000. - 500. * 27. / 57.,
    );
    close(r.predictive_covariance_scale_factor, 1. + 1. / 228.);
}

#[test]
fn zero_ambiguity_gives_the_markowitz_allocation_even_at_small_scales() {
    let r = evaluate_maccheroni_marinacci_ruffino_alpha_ambiguity_portfolio(
        &MaccheroniMarinacciRuffinoAmbiguityPortfolioSpec {
            expected_excess_return: 1e-6,
            return_variance: 2e-6,
            prior_mean_ambiguity_variance: 0.,
            risk_aversion_lambda: 2.,
            ambiguity_aversion_lambda: 5.,
        },
    );
    close(r.markowitz_risky_weight, 0.25);
    close(r.optimal_ambiguity_weight, 0.25);
    close(r.ambiguity_penalty_bps, 0.);
}

#[test]
fn dogmatic_and_gaussian_mispricing_priors_obey_the_same_normal_update() {
    let run = |prior| {
        evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(
            &PastorStambaughModelMispricingSpec {
                sample_ols_alpha: 0.03,
                residual_volatility: 0.1,
                prior_mispricing_uncertainty: prior,
                sample_years: 2.,
                benchmark_squared_sharpe: 1.,
                risk_aversion_gamma: 2.,
            },
        )
    };
    let r = run(0.);
    close(r.posterior_mispricing_alpha, 0.);
    close(r.dogmatic_belief_ce_loss_bps, 0.);
    let r = run(0.1);
    // Precision of both normals is 100. Predictive residual variance is .01+.005.
    close(r.posterior_mispricing_alpha, 0.015);
    close(r.optimal_active_test_asset_weight, 0.5);
    close(r.dogmatic_belief_ce_loss_bps, 37.5);
    for sd in [0., 0.1] {
        let p = evaluate_pastor_dogmatic_prior_model_mispricing_allocation(
            &PastorAssetPricingPriorAllocationConfig {
                sample_alpha_estimate: 0.03,
                prior_mispricing_std_sigma_alpha: sd,
                sample_alpha_std_error: 0.1,
                benchmark_beta: 1.2,
                benchmark_expected_excess_return: 0.07,
            },
        );
        close(p.posterior_alpha, run(sd).posterior_mispricing_alpha);
        assert!(p.optimal_benchmark_weight.is_nan());
        if sd == 0. {
            close(p.optimal_active_weight, 0.);
        } else {
            assert!(p.optimal_active_weight.is_nan());
        }
    }
}

#[test]
fn regression_summaries_observe_the_limits_of_identification() {
    let r = evaluate_stambaugh_predictive_regression_bayesian_allocation(
        &StambaughPredictiveRegressionAllocationConfig::default(),
    );
    close(r.stambaugh_small_sample_bias, 2. * (1. + 3. * 0.94) / 240.);
    close(
        r.bias_corrected_predictive_slope,
        0.038 - r.stambaugh_small_sample_bias,
    );
    assert!(
        r.naive_plugin_ols_equity_weight.is_nan() && r.bayesian_posterior_equity_weight.is_nan()
    );
    assert!(r.horizon_bayesian_equity_weights.iter().all(|w| w.is_nan()));
    let ks = KandelStambaughPredictiveAllocationSpec {
        predictive_regression_r_squared: 0.25,
        standardized_predictor_deviation: -2.,
        unconditional_equity_premium: 0.064,
        no_predictability_prior_weight: 0.35,
        relative_risk_aversion: 4.,
    };
    // Reversing the fitted slope leaves R² unchanged.
    close(ks.fitted_signal_magnitude(), 1.);
    let p = evaluate_kandel_stambaugh_bayesian_predictive_allocation(&ks);
    assert!(
        p.posterior_conditional_expected_return.is_nan()
            && p.optimal_bayesian_equity_weight.is_nan()
    );
}

#[test]
fn a_hedged_missing_factor_tilt_is_zero_without_mispricing() {
    let run = |alpha| {
        evaluate_mackinlay_pastor_missing_factor_portfolio(&MacKinlayPastorMissingFactorSpec {
            benchmark_factor_excess_return: 0.068,
            asset_mispricing_alpha: alpha,
            missing_factor_squared_sharpe: 0.25,
            residual_idiosyncratic_variance: 0.04,
            sample_history_years: 15.,
        })
    };
    close(run(0.).optimal_active_portfolio_weight, 0.);
    let r = run(-0.05);
    close(r.optimal_active_portfolio_weight, -1.);
    assert!(r.out_of_sample_sharpe_gain_bps.is_nan());
}

#[test]
fn empirical_bayes_cannot_infer_gains_from_a_single_pair() {
    let run = |m| {
        evaluate_frost_savarino_empirical_bayes_portfolio(&FrostSavarinoEmpiricalBayesSpec {
            sample_asset_mean: m,
            grand_mean_prior: 0.05,
            sample_pairwise_correlation: 0.3,
            average_correlation_prior: 0.3,
            sample_months: 60.,
        })
    };
    let r = run(0.05);
    close(r.shrunken_expected_return, 0.05);
    close(r.shrunken_pairwise_correlation, 0.3);
    assert!(
        r.empirical_bayes_portfolio_weight.is_nan() && r.certainty_equivalent_gain_bps.is_nan()
    );
    assert!(run(0.09).shrunken_expected_return.is_nan());
}

#[test]
fn parameter_uncertainty_in_iid_returns_accumulates_across_all_pairs_of_years() {
    let run = |kappa, posterior_var| {
        evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation(
            &BarberisParameterUncertaintyAllocationSpec {
                point_estimate_excess_return: 0.06,
                point_estimate_return_variance: 0.04,
                predictability_mean_reversion_strength: kappa,
                posterior_parameter_uncertainty_variance: posterior_var,
                investment_horizon_years: 5.,
                relative_risk_aversion: 3.,
            },
        )
    };
    let r = run(0., 0.002);
    close(
        r.effective_predictive_variance_per_year,
        (5. * 0.04 + 25. * 0.002) / 5.,
    );
    close(r.plug_in_predictable_equity_weight, 0.5);
    close(r.bayesian_uncertainty_adjusted_weight, 0.4);
    close(run(0., 0.).parameter_uncertainty_haircut, 0.);
    assert!(
        run(0.25, 0.002)
            .bayesian_uncertainty_adjusted_weight
            .is_nan()
    );
}

fn binary_entropy<T: Real>(
    unit: f64,
    scale: f64,
    offset: f64,
    p: T,
) -> Result<EntropyPoolingResult<T>, AllocationError> {
    let c = T::from_f64;
    try_entropy_pooling_posterior(&EntropyPoolingSpec {
        scenario_returns: vec![vec![c(0.01 * unit)], vec![c(0.05 * unit)]],
        prior_probs: vec![c(0.5), c(0.5)],
        view_matrix: vec![vec![c(offset), c(offset + scale)]],
        view_targets: vec![p * scale + offset],
        risk_aversion: c(2.),
    })
}

#[test]
fn entropy_constraints_are_invariant_to_view_units_and_offsets() {
    for (scale, offset, p) in [(1e-14, 0., 0.99), (1., 1e12, 0.875), (-1e10, 0., 0.25)] {
        let r = binary_entropy(1., scale, offset, Dual2::<1>::variable(p, 0)).unwrap();
        let prob = r.posterior_probs[1];
        close(prob.val, p);
        close(prob.d1[0], 1.);
        assert!(prob.d2[0][0].abs() < 1e-10);
        close(
            r.kl_divergence.val,
            p * (2. * p).ln() + (1. - p) * (2. * (1. - p)).ln(),
        );
    }
}

#[test]
fn posterior_weights_solve_the_reported_covariance_system() {
    for unit in [1., 1e-60, 1e60] {
        let r = binary_entropy(unit, 1., 0., 0.7).unwrap();
        let mean = 0.3 * 0.01 + 0.7 * 0.05;
        let variance = 0.3 * 0.7 * 0.04 * 0.04;
        close(r.weights[0] * unit, mean / (2. * variance));
        close(
            2. * r.weights[0] * r.posterior_covariance[0][0] / r.posterior_mean[0],
            1.,
        );
    }
}

#[test]
fn impossible_scaled_views_and_singular_posterior_restore_the_tape() {
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(2.));
    let impossible = EntropyPoolingSpec {
        scenario_returns: vec![vec![TapeVar::zero()], vec![x]],
        prior_probs: vec![TapeVar::one(); 2],
        view_matrix: vec![vec![TapeVar::zero(), TapeVar::from_f64(1e-14)]],
        view_targets: vec![x * 1e-14],
        risk_aversion: TapeVar::one(),
    };
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        try_entropy_pooling_posterior(&impossible),
        Err(AllocationError::InfeasibleBounds)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let s = EntropyPoolingSpec {
        scenario_returns: vec![vec![x], vec![x]],
        prior_probs: vec![TapeVar::one(); 2],
        view_matrix: vec![],
        view_targets: vec![],
        risk_aversion: TapeVar::one(),
    };
    assert_eq!(
        try_entropy_pooling_posterior(&s),
        Err(AllocationError::SingularCovariance)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn entropy_pooling_accepts_interior_views_near_a_flat_dual_minimum() {
    for step in [38, 160, 346, 510, 650, 730, 1088] {
        let target = f64::from(step) / 10000. - 0.035;
        let s = EntropyPoolingSpec {
            scenario_returns: vec![vec![0.08, 0.02], vec![-0.04, 0.06], vec![0.02, -0.03]],
            prior_probs: vec![1. / 3.; 3],
            view_matrix: vec![vec![0.08, -0.04, 0.02]],
            view_targets: vec![target],
            risk_aversion: 2.5,
        };
        let r = try_entropy_pooling_posterior(&s).unwrap();
        close(r.posterior_mean[0], target);
        // Equal priors and equally spaced view scores give geometric weights.
        let p = r.posterior_probs;
        close(p[2] * p[2], p[0] * p[1]);
    }
}

#[test]
fn identical_returns_remain_singular_with_rounded_scenario_probabilities() {
    let s = EntropyPoolingSpec {
        scenario_returns: vec![vec![0.05]; 5],
        prior_probs: vec![1.; 5],
        view_matrix: vec![],
        view_targets: vec![],
        risk_aversion: 2.5,
    };
    assert_eq!(
        try_entropy_pooling_posterior(&s),
        Err(AllocationError::SingularCovariance)
    );
}

#[test]
fn transfer_keeps_small_relative_views_and_uses_the_declared_ellipsoid() {
    for (q, tau) in [(0.01, 0.05), (1e-10, 0.05), (1e-18, 0.05), (1e-5, 1e-10)] {
        let c = Dual2::<1>::from_value;
        let s = MeucciIdzorekBlackLittermanSpec {
            covariance: vec![vec![c(0.04), c(0.)], vec![c(0.), c(0.04)]],
            market_weights: vec![c(0.5); 2],
            risk_aversion_lambda: c(2.),
            tau: c(tau),
            view_matrix_p: vec![vec![c(1.), c(-1.)]],
            view_returns_q: vec![Dual2::variable(1., 0) * q],
            view_confidences: vec![c(0.5)],
        };
        let r = solve_meucci_idzorek_black_litterman_and_plausibility(&s);
        // Both holdings are positive and sum to one. The long-only overlay preserves the tilt.
        close(r.grinold_kahn_transfer_coefficient.val, 1.);
        let m = q * q / (0.32 * tau);
        close(r.mahalanobis_plausibility_squared.val / m, 1.);
        close(r.mahalanobis_plausibility_squared.d1[0] / m, 2.);
        close(r.mahalanobis_plausibility_squared.d2[0][0] / m, 2.);
        close(
            r.meucci_ellipsoidal_shrinkage_factor.val,
            (1. - 1. / m.sqrt()).max(0.),
        );
    }
}

#[test]
fn relative_tilt_resolves_the_equilibrium_spread_when_assets_almost_coincide() {
    let rho = 1_f64.next_down();
    let v = 0.18 * 0.18;
    let tau = 0.05;
    let omega = 1e-10;
    let s = HeLittermanBlackLittermanTiltSpec {
        risk_aversion_delta: 2.5,
        market_cap_weight_asset1_w1: 0.75,
        asset1_volatility_sigma1: 0.18,
        asset2_volatility_sigma2: 0.18,
        asset_correlation_rho: rho,
        prior_uncertainty_scalar_tau: tau,
        relative_view_outperformance_q: 0.,
        view_error_volatility_sigma_omega: omega,
    };
    let p = evaluate_litterman_he_institutional_equilibrium_posterior_black_litterman_tilt(&s);
    // Equal volatility makes the equilibrium spread δ(2w−1)σ²(1−ρ).
    let a = tau * v * (1. - rho);
    close(
        p.active_relative_view_tilt_intensity,
        -0.5 * a / (2. * a + omega * omega),
    );
}

#[test]
fn entropy_is_quadratic_near_an_uninformative_view() {
    let c = Dual2::<1>::from_value;
    for shift in [0., 1e-10, 1e-13] {
        let p = Dual2::variable(0.5 + shift, 0);
        let r = try_entropy_pooling_posterior(&EntropyPoolingSpec {
            scenario_returns: vec![vec![c(0.01)], vec![c(0.03)]],
            prior_probs: vec![c(0.5); 2],
            view_matrix: vec![vec![c(0.), c(1.)]],
            view_targets: vec![p],
            risk_aversion: c(2.),
        })
        .unwrap();
        let x = p.val - 0.5;
        if x == 0. {
            assert_eq!(r.kl_divergence.val, 0.);
        } else {
            close(r.kl_divergence.val / (2. * x * x), 1.);
            close(r.kl_divergence.d1[0] / (4. * x), 1.);
        }
        close(r.kl_divergence.d2[0][0], 4.);
    }
}

#[test]
fn alpha_precision_ratios_do_not_require_squaring_the_return_unit() {
    let c = Dual2::<1>::from_value;
    for scale in [1e-200, 1., 1e200] {
        let unit = Dual2::variable(1., 0) * scale;
        let a = evaluate_pastor_dogmatic_prior_model_mispricing_allocation(
            &PastorAssetPricingPriorAllocationConfig {
                sample_alpha_estimate: unit * 0.03,
                prior_mispricing_std_sigma_alpha: unit * 0.1,
                sample_alpha_std_error: unit * 0.1,
                benchmark_beta: c(1.2),
                benchmark_expected_excess_return: unit * 0.07,
            },
        );
        let b = evaluate_pastor_stambaugh_model_mispricing_bayesian_allocation(
            &PastorStambaughModelMispricingSpec {
                sample_ols_alpha: unit * 0.03,
                residual_volatility: unit * 0.1,
                prior_mispricing_uncertainty: unit * 0.1,
                sample_years: c(2.),
                benchmark_squared_sharpe: c(1.),
                risk_aversion_gamma: c(2.),
            },
        );
        for weight in [
            a.alpha_shrinkage_intensity,
            b.bayesian_alpha_shrinkage_weight,
        ] {
            assert!(weight.all_lanes_finite());
            close(weight.val, 0.5);
            close(weight.d1[0], 0.);
            close(weight.d2[0][0], 0.);
        }
        close(b.optimal_active_test_asset_weight.val * scale, 0.5);
        close(b.dogmatic_belief_ce_loss_bps.val, 37.5);
        close(b.dogmatic_belief_ce_loss_bps.d1[0], 0.);
    }
}
