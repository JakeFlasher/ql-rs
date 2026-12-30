use ql_ad::{Dual2, Real, TapeScope};
use ql_dml::*;

type D = Dual2<1>;

fn close(actual: f64, expected: f64, tol: f64) {
    assert!((actual - expected).abs() <= tol, "{actual} vs {expected}");
}

fn filter<T: Real>(y: T, m: f64, sigma: f64, prior: f64) -> HamiltonMarkovSwitchingAnalytics<T> {
    let c = T::from_f64;
    evaluate_hamilton_markov_switching_regime_filter_step(&HamiltonMarkovSwitchingSpec {
        observed_realization_yt: y,
        expansion_mean_mu1: c(m),
        recession_mean_mu2: c(-m),
        expansion_volatility_sigma1: c(sigma),
        recession_volatility_sigma2: c(sigma),
        stay_expansion_prob_p11: c(0.9),
        stay_recession_prob_p22: c(0.9),
        prior_expansion_prob_xi1: c(prior),
    })
}

#[test]
fn hamilton_equal_regimes_reduce_to_one_gaussian_even_in_the_tail() {
    for sigma in [0.01, 1e-5] {
        let y = 10. * sigma;
        let r = filter(D::variable(y, 0), 0., sigma, 0.25);
        let ll = r.marginal_log_likelihood_increment;
        close(r.filtered_recession_probability.val, 0.7, 1e-14);
        close(
            ll.val,
            -50. - sigma.ln() - std::f64::consts::TAU.ln() / 2.,
            2e-13,
        );
        close(ll.d1[0] * sigma, -10., 1e-12);
        close(ll.d2[0][0] * sigma * sigma, -1., 1e-11);
    }
    let sigma = 1e-10;
    let ll = filter(D::variable(0.1, 0), 0., sigma, 0.25).marginal_log_likelihood_increment;
    close(ll.d2[0][0] * sigma * sigma, -1., 1e-14);
    let guard = TapeScope::guard_with_hessian();
    let y = TapeScope::with_active(|t| t.input(0.1));
    let ll = filter(y, 0., 0.01, 0.25).marginal_log_likelihood_increment;
    let tape = guard.stop().unwrap();
    let (_, g, h) = tape.value_grad_and_hessian(&ll, &[y]);
    close(g[0], -1000., 1e-9);
    close(h[0][0], -1e4, 1e-7);
}

#[test]
fn hamilton_conditionals_normalize_even_if_both_densities_underflow() {
    let r = filter(0.5, 0.01, 0.01, 0.5);
    let p = 1. / (1. + 100_f64.exp());
    close(r.filtered_recession_probability / p, 1., 1e-12);
    close(
        r.next_step_conditional_forecast,
        0.008 * (1. - 2. * p),
        1e-14,
    );
    close(
        r.marginal_log_likelihood_increment,
        -1197.5069155277765,
        3e-12,
    );
}

#[test]
fn hamilton_endpoint_updates_preserve_the_one_sided_prior_derivatives() {
    let c = D::from_value;
    let step = |prior, stay, y, m1, m2| {
        evaluate_hamilton_markov_switching_regime_filter_step(&HamiltonMarkovSwitchingSpec {
            observed_realization_yt: c(y),
            expansion_mean_mu1: m1,
            recession_mean_mu2: m2,
            expansion_volatility_sigma1: c(1.),
            recession_volatility_sigma2: c(1.),
            stay_expansion_prob_p11: c(stay),
            stay_recession_prob_p22: c(stay),
            prior_expansion_prob_xi1: prior,
        })
    };
    for prior in [0., 1.] {
        for (stay, m) in [(0., 0.), (1., 0.), (1., -0.5), (1., 0.5)] {
            let mut p = D::variable(prior, 0);
            let mut ll = D::zero();
            for n in 1..=3 {
                let r = step(p, stay, 1., c(m), c(-m));
                let q = r.filtered_recession_probability;
                ll += r.marginal_log_likelihood_increment;
                // With a fixed state the cumulative likelihood ratio is exp(2mn).
                // Swapping states and equal emissions simply alternate the prior.
                let swapped = stay == 0. && n % 2 == 1;
                let (a, sign) = if swapped {
                    (1. - prior, -1.)
                } else {
                    (prior, 1.)
                };
                let ratio = (2. * m * n as f64).exp();
                let denom = 1. - a + a * ratio;
                let score = sign * (ratio - 1.) / denom;
                close(q.val, 1. - a, 1e-14);
                close(q.d1[0], -sign * ratio / denom.powi(2), 1e-12);
                close(q.d2[0][0], 2. * ratio * (ratio - 1.) / denom.powi(3), 1e-10);
                close(ll.d1[0], score, 1e-12);
                close(ll.d2[0][0], -score * score, 1e-10);
                p = D::one() - q;
            }
        }
        // The excluded emission can have an unrepresentably larger density.
        let excluded = D::variable(50., 0);
        let (m1, m2) = if prior == 0. {
            (excluded, c(-50.))
        } else {
            (c(-50.), excluded)
        };
        let r = step(c(prior), 1., 50., m1, m2);
        let ll = r.marginal_log_likelihood_increment;
        close(ll.val, -5000. - std::f64::consts::TAU.ln() / 2., 1e-12);
        assert_eq!(ll.d1[0], 0.);
        assert_eq!(ll.d2[0][0], 0.);
        assert_eq!(r.filtered_recession_probability.val, 1. - prior);
    }
}

#[test]
fn two_stage_least_squares_relevance_and_units() {
    let d = D::from_f64;
    for (a, b) in [
        (1., 1.),
        (1e-8, 1e-8),
        (1., -1e-16),
        (1e-170, 1e-170),
        (1e160, 1e160),
    ] {
        let x = [-1., 0., 1., 2.].map(|x| d(x * a));
        let r = evaluate_wooldridge_greene_2sls_iv_and_did(&WooldridgeGreene2slsDidSpec {
            endogenous_x: x.to_vec(),
            instrument_z: [-2., -1., 1., 2.].map(|z| d(z * b)).to_vec(),
            outcome_y: x.map(|x| x * D::variable(3., 0)).to_vec(),
            treated_pre_mean: d(1.),
            treated_post_mean: d(3.),
            control_pre_mean: d(0.),
            control_post_mean: d(1.),
        });
        close(r.ols_slope_beta.val, 3., 2e-14);
        close(r.two_stage_ls_iv_beta.val, 3., 2e-14);
        close(r.two_stage_ls_iv_beta.d1[0], 1., 2e-14);
        close(r.first_stage_instrument_pi1.val * b / a, 0.7, 1e-14);
        close(r.first_stage_f_statistic.val, 98., 1e-10);
    }
    let r = evaluate_wooldridge_greene_2sls_iv_and_did(&WooldridgeGreene2slsDidSpec {
        endogenous_x: vec![-1., 0., 1.],
        instrument_z: vec![1., -2., 1.],
        outcome_y: vec![1., -2., 1.],
        treated_pre_mean: 1.,
        treated_post_mean: 3.,
        control_pre_mean: 0.,
        control_post_mean: 1.,
    });
    assert!(r.two_stage_ls_iv_beta.is_nan());
    assert_eq!(r.first_stage_f_statistic, 0.);
    assert_eq!(r.did_treatment_effect_att, 1.);
}

#[test]
fn white_noise_hac_has_zero_bandwidth_and_uninflated_variance() {
    let d = D::from_f64;
    for unit in [1., 1e-4] {
        let r = evaluate_newey_west_andrews_hac_variance(&NeweyWestAndrewsHacVarianceSpec {
            sample_variance_gamma0: D::variable(1., 0) * unit * unit,
            autocovariance_lag1_gamma1: d(0.),
            autocovariance_lag2_gamma2: d(0.),
            autocovariance_lag3_gamma3: d(0.),
            sample_size_n: d(100.),
            ols_point_estimate_beta: d(unit),
        });
        for v in [
            r.bartlett_long_run_variance,
            r.quadratic_spectral_long_run_variance,
        ] {
            close(v.val / unit / unit, 1., 1e-14);
            close(v.d1[0] / unit / unit, 1., 1e-14);
        }
        close(r.hac_robust_t_statistic.val, 10., 1e-13);
        close(r.hac_robust_t_statistic.d1[0], -5., 1e-12);
        close(r.hac_robust_t_statistic.d2[0][0], 7.5, 1e-12);
    }
}

#[test]
fn bekk_preserves_the_correlation_of_a_scaled_cholesky_factor() {
    for unit in [1., 1e-4, 1e-6, 1e-80, 1e100] {
        let r = evaluate_engle_kroner_bekk_bivariate_garch_covariance(&EngleKronerBekkGarchSpec {
            cholesky_intercept_c: [unit, 0.6 * unit, 0.8 * unit],
            arch_spillover_matrix_a: [0.; 4],
            garch_persistence_diag_b: [0.; 2],
            lagged_innovations_eps: [0.; 2],
            lagged_covariance_h: [1., 0., 1.],
        });
        close(r.conditional_correlation_rho12, 0.6, 2e-15);
        close(r.conditional_beta_and_persistence_metric, 0.6, 2e-15);
    }
}

#[test]
fn hln_bartlett_lags_stop_at_horizon_minus_one() {
    for h in [1., 2., 3., 9.] {
        let r = evaluate_diebold_mariano_west_hln_forecast_comparison_test(
            &DieboldMarianoWestForecastSpec {
                mean_loss_differential_d_bar: 0.2,
                lag0_loss_diff_variance_gamma0: 1.,
                lag1_loss_diff_autocovariance_gamma1: 0.25,
                forecast_horizon_steps_h: h,
                out_of_sample_observations_p: 10.,
                in_sample_estimation_observations_r: 200.,
                parameter_estimation_variance_v_theta: 0.,
            },
        );
        close(
            r.dmw_long_run_loss_differential_variance,
            1. + 0.5 * (1. - 1. / h),
            1e-14,
        );
        close(
            r.harvey_leybourne_newbold_correction_factor,
            ((10. - h) * (11. - h)).sqrt() / 10.,
            1e-14,
        );
    }
    for unit in [1., 0.01, 1e-4] {
        let r = evaluate_diebold_mariano_hln_forecast_test(&DieboldMarianoHlnForecastTestSpec {
            model1_mse_loss_l1: unit * unit,
            model2_mse_loss_l2: 2. * unit * unit,
            forecast_error_correlation_rho12: 0.,
            loss_differential_autocov_lag1: 0.,
            forecast_horizon_steps_h: 1.,
            evaluation_sample_size_t: 100.,
        });
        close(r.raw_diebold_mariano_statistic, -10_f64.sqrt(), 1e-13);
        close(r.bates_granger_optimal_weight_model1, 2. / 3., 1e-14);
    }
}

#[test]
fn equilibrium_spread_predicts_zero_change_for_every_hedge_ratio() {
    for unit in [1., 1e-6] {
        let r = evaluate_engle_granger_cointegration_ecm_half_life(
            &EngleGrangerCointegrationEcmHalfLifeSpec {
                variance_asset_x: unit * unit,
                covariance_xy: 2. * unit * unit,
                spread_lag1_autocorrelation_phi: 0.8,
                spread_innovation_sigma_e: 0.1 * unit,
                current_disequilibrium_spread_z: 0.,
                sample_observations_t: 100.,
                time_step_years_dt: 1. / 252.,
            },
        );
        assert_eq!(r.expected_next_step_spread_change, 0.);
        close(r.cointegrating_hedge_ratio_beta, 2., 1e-14);
        close(
            r.stationary_spread_variance / unit / unit,
            0.01 / 0.36,
            1e-14,
        );
    }
}

#[test]
fn patton_normalized_loss_has_removable_singularities_and_scale_invariance() {
    let c = D::from_f64;
    let ratio = 1.25_f64;
    let u = ratio.ln();
    for scale in [100., 1e-6] {
        for b in [-2., -1., -1. + 1e-12, 0.] {
            let r = evaluate_patton_imperfect_proxy_robust_volatility_loss(
                &PattonRobustVolatilityLossSpec {
                    realized_variance_proxy: c(scale * ratio),
                    candidate_forecast_h1: c(scale),
                    benchmark_forecast_h2: c(scale * 1.5),
                    patton_b_shape_parameter: D::variable(b, 0),
                    proxy_noise_variance_ratio: c(0.5),
                },
            );
            let expected = if b == -2. {
                ratio - u - 1.
            } else if b == 0. {
                (ratio - 1.).powi(2) / 2.
            } else {
                ratio * u - ratio + 1.
            };
            close(r.qlike_robust_loss_h1.val, ratio - u - 1., 1e-14);
            let loss = r.patton_b_family_loss_h1;
            close(loss.val, expected, 1e-14);
            if b == -1. {
                close(loss.d1[0], ratio * u * u / 2. - expected, 1e-14);
                close(
                    loss.d2[0][0],
                    ratio * u * u * u / 3. - ratio * u * u + 2. * expected,
                    1e-14,
                );
            }
        }
    }
}

#[test]
fn heckman_tail_ratio_and_fitted_slopes_are_scale_invariant() {
    let c = D::from_f64;
    for unit in [1., 1e-12] {
        let x = [-2., -1., 0., 1., 2.].map(|x| c(x * unit));
        let h = evaluate_greene_wooldridge_heckman_survivorship_and_gmm(
            &GreeneWooldridgeHeckmanSelectionGmmSpec {
                selection_z_scores: vec![D::variable(-10., 0), c(-1.), c(0.), c(1.), c(2.)],
                factor_exposures_x: x.to_vec(),
                observed_returns_y: x.map(|x| 2. * x).to_vec(),
                gmm_moment_conditions_bar_g: [c(0.); 3],
                gmm_weighting_matrix_diag: [c(1.); 3],
                sample_size_n: c(5.),
            },
        );
        let imr = h.inverse_mills_ratios[0];
        let lambda = 10.098093233962512;
        close(imr.val, lambda, 2e-14);
        close(imr.d1[0], -lambda * (lambda - 10.), 2e-13);
        close(h.naive_factor_beta.val, 2., 2e-14);
        close(h.heckman_corrected_beta.val, 2., 2e-14);
    }
}

#[test]
fn kernel_leave_one_out_and_gcv_extend_to_exact_interpolation() {
    let base = HastieKernelRidgeLoocvSpec {
        feature_x: [0., 1., 2., 3.],
        target_y: [1., 2., -1., 3.],
        rbf_bandwidth_ell: 1.,
        ridge_penalty_lambda: 0.,
    };
    for ridge in [0., 1e-12, 1.] {
        let reference = evaluate_hastie_kernel_ridge_and_exact_loocv(&HastieKernelRidgeLoocvSpec {
            ridge_penalty_lambda: ridge,
            ..base
        });
        for unit in [1., 1e-180, 1e180] {
            let r = evaluate_hastie_kernel_ridge_and_exact_loocv(&HastieKernelRidgeLoocvSpec {
                feature_x: base.feature_x.map(|x| x * unit),
                rbf_bandwidth_ell: unit,
                ridge_penalty_lambda: ridge,
                ..base
            });
            close(r.loocv_shortcut_mse, reference.loocv_bruteforce_mse, 1e-12);
            close(r.loocv_shortcut_mse, r.loocv_bruteforce_mse, 1e-12);
            assert!(r.gcv_score.is_finite());
        }
    }
}

#[test]
fn generalized_cross_validation_uses_the_full_fitted_value_jacobian() {
    let spec = HastieTibshiraniElasticNetGcvSpec {
        design_matrix_x: vec![[1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.]],
        response_y: vec![1., 2., 3., 1.],
        l1_penalty_lambda1: 0.,
        l2_penalty_lambda2: 1.,
        smoothing_eps: 0.01,
    };
    let r = solve_hastie_tibshirani_elastic_net_and_gcv(&spec);
    // The Gram eigenvalues are 3, 1, 1.
    close(r.effective_degrees_of_freedom, 1.75, 1e-14);
    close(
        r.generalized_cross_validation_gcv,
        r.in_sample_mse / (1_f64 - 1.75 / 4.).powi(2),
        1e-13,
    );
}

#[test]
fn smoothed_elastic_net_satisfies_normal_equations_at_lasso_threshold() {
    let r = solve_hastie_tibshirani_elastic_net_and_gcv(&HastieTibshiraniElasticNetGcvSpec {
        design_matrix_x: vec![[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        response_y: vec![1.; 3],
        l1_penalty_lambda1: 1.,
        l2_penalty_lambda2: 0.,
        smoothing_eps: 0.01,
    });
    let b = r.elastic_net_weights[0];
    close(b + b / (b * b + 1e-4).sqrt(), 1., 1e-12);
    close(
        r.effective_degrees_of_freedom,
        3. / (1. + 1e-4 / (b * b + 1e-4).powf(1.5)),
        1e-12,
    );
}

#[test]
fn exact_lasso_uses_the_active_design_for_fit_and_derivatives() {
    let c = D::from_f64;
    let r = solve_hastie_tibshirani_elastic_net_and_gcv(&HastieTibshiraniElasticNetGcvSpec {
        design_matrix_x: vec![
            [1., 0., 0.].map(c),
            [0., 1., 0.].map(c),
            [0., 0., 1.].map(c),
        ],
        response_y: vec![c(0.5), c(1.5), c(-2.)],
        l1_penalty_lambda1: D::variable(1., 0),
        l2_penalty_lambda2: c(0.),
        smoothing_eps: c(0.),
    });
    for ((b, expected), d) in r
        .elastic_net_weights
        .into_iter()
        .zip([0., 0.5, -1.])
        .zip([0., -1., 1.])
    {
        close(b.val, expected, 1e-14);
        close(b.d1[0], d, 1e-14);
    }
    close(r.effective_degrees_of_freedom.val, 2., 1e-14);
}

#[test]
fn patton_qlike_is_unit_free_and_mse_keeps_its_documented_units() {
    for scale in [1., 1e-6] {
        let r = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(
            &PattonVolatilityForecastRobustLossSpec {
                true_conditional_variance: 2. * scale,
                candidate_variance_forecast: scale,
                proxy_multiplicative_noise_variance: 0.5,
                patton_family_parameter_b: -2.,
                tail_outlier_weight: 1.,
            },
        );
        close(r.qlike_robust_loss, 1. - 2_f64.ln(), 1e-14);
        close(r.mse_robust_loss_scaled / scale / scale, 1e4, 1e-10);
    }
}

#[test]
fn smoothed_net_on_correlated_design_preserves_stationarity_and_trace() {
    let x: Vec<_> = (0..8)
        .map(|i| {
            let v = i as f64 / 4. - 1.;
            [1., v, v + 0.1 * (i as f64).cos()]
        })
        .collect();
    let y = [1., -0.7, 0., 0.9, -1.2, 0.2, 0.5, 0.8];
    let fit = |values: [f64; 8], l1, eps| {
        solve_hastie_tibshirani_elastic_net_and_gcv(&HastieTibshiraniElasticNetGcvSpec {
            design_matrix_x: x.clone(),
            response_y: values.to_vec(),
            l1_penalty_lambda1: l1,
            l2_penalty_lambda2: 0.05,
            smoothing_eps: eps,
        })
    };
    let dot = |row: [f64; 3], b: [f64; 3]| row.into_iter().zip(b).map(|(x, b)| x * b).sum::<f64>();
    for (l1, eps) in [(1.5, 1e-7), (0.1, 0.01)] {
        let r = fit(y, l1, eps);
        let b = r.elastic_net_weights;
        for i in 0..3 {
            let g = x
                .iter()
                .zip(y)
                .map(|(&row, y)| row[i] * (dot(row, b) - y))
                .sum::<f64>();
            close(g + 0.05 * b[i] + l1 * b[i] / b[i].hypot(eps), 0., 1e-12);
        }
    }
    let h = 1e-5;
    let trace = x
        .iter()
        .enumerate()
        .map(|(i, &row)| {
            let mut yp = y;
            yp[i] += h;
            let mut ym = y;
            ym[i] -= h;
            (dot(row, fit(yp, 0.1, 0.01).elastic_net_weights)
                - dot(row, fit(ym, 0.1, 0.01).elastic_net_weights))
                / (2. * h)
        })
        .sum::<f64>();
    close(fit(y, 0.1, 0.01).effective_degrees_of_freedom, trace, 1e-7);
}

#[test]
fn purged_cv_counts_only_existing_training_neighbors() {
    let spec = LopezDePradoDsrPurgedCvSpec {
        observed_sharpe_ratio: 0.2,
        sample_length_t: 60.,
        return_skewness: 0.,
        return_kurtosis: 3.,
        num_independent_trials_k: 1.,
        trials_sharpe_std: 0.45,
        total_cv_samples_n: 1000.,
        cv_folds_k: 5.,
        label_overlap_horizon_h: 5.,
        embargo_fraction_pct: 0.01,
    };
    for overlap in [0_usize, 5, 220, 1000] {
        let r =
            evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv(&LopezDePradoDsrPurgedCvSpec {
                label_overlap_horizon_h: overlap as f64,
                ..spec
            });
        let retained: usize = (0..5)
            .map(|fold| {
                let start = fold * 200;
                let end = start + 200;
                (0..1000)
                    .filter(|&i| i + overlap < start || i >= end + overlap + 10)
                    .count()
            })
            .sum();
        close(
            r.purged_embargoed_train_fraction,
            retained as f64 / 5000.,
            2e-15,
        );
        assert_eq!(
            r.deflated_sharpe_ratio_dsr,
            r.probabilistic_sharpe_ratio_zero
        );
    }
    let hurdle = |trials| {
        evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv(&LopezDePradoDsrPurgedCvSpec {
            num_independent_trials_k: trials,
            ..spec
        })
        .expected_max_sharpe_hurdle_sr0
    };
    assert!(hurdle(1e6) > hurdle(1e5));
}

#[test]
fn garch_term_structure_matches_the_one_step_recurrence_and_moment_domain() {
    for (alpha, beta) in [(0., 0.), (0., 0.99999999999999), (0.1, 0.8), (0.2, 0.79)] {
        let r = evaluate_bollerslev_tsay_garch_term_structure_kurtosis(
            &BollerslevTsayGarchTermStructureSpec {
                garch_intercept_omega: 1e-10,
                arch_shock_alpha: alpha,
                garch_persistence_beta: beta,
                current_daily_variance_h1: 2e-8,
                innovation_kurtosis_kappa_z: 3.,
                forecast_horizon_days_k: 21.,
            },
        );
        let mut h = 2e-8;
        let mut sum = h;
        for _ in 1..21 {
            h = 1e-10 + (alpha + beta) * h;
            sum += h;
        }
        close(r.k_step_ahead_daily_variance / h, 1., 1e-12);
        close(
            r.annualized_term_structure_volatility.powi(2) / (12. * sum),
            1.,
            1e-12,
        );
        if alpha == 0. {
            close(r.unconditional_return_excess_kurtosis, 0., 1e-14);
        }
        if alpha == 0.2 {
            assert_eq!(r.unconditional_return_excess_kurtosis, f64::INFINITY);
        }
    }
}

#[test]
fn vecm_uses_actual_spread_persistence_and_largest_canonical_eigenvalue() {
    let r = evaluate_tsay_johansen_vecm_cointegration(&TsayJohansenVecmCointegrationSpec {
        cointegrating_hedge_ratio_beta: 1.,
        error_correction_speed_alpha1: -0.0001,
        error_correction_speed_alpha2: 0.,
        current_spread_deviation_zt: 1.,
        spread_innovation_vol_sigma_eps: 0.01,
        canonical_eigenvalues_lambda: [0., 0.4],
        sample_size_t: 200.,
    });
    close(r.expected_next_period_spread, 0.9999, 1e-15);
    close(r.johansen_max_eigen_statistic, -200. * 0.6_f64.ln(), 1e-12);
    close(
        r.johansen_trace_statistic,
        r.johansen_max_eigen_statistic,
        1e-12,
    );
}

#[test]
fn perfect_directional_forecast_has_unit_skill() {
    let r = evaluate_pesaran_timmermann_directional_timing_hit_ratio_test(
        &PesaranTimmermannDirectionalTimingSpec {
            true_positive_up_fraction_p11: 0.5,
            true_negative_down_fraction_p00: 0.5,
            false_positive_up_fraction_p01: 0.,
            sample_observations_t: 100.,
            mean_absolute_return_move_bps: 0.2,
        },
    );
    close(r.kuipers_henriksson_merton_skill_score, 1., 1e-14);
    close(r.directional_timing_expected_edge_bps, 0.2, 1e-14);
}

#[test]
fn corsi_har_preserves_zero_weights_and_the_daily_ar_limit() {
    for phi in [0., -0.5, 0.8, 0.9995, 1.] {
        let c = D::from_value(1e-8);
        let current = D::from_value(1.5e-8);
        let p = D::variable(phi, 0);
        let r = evaluate_corsi_har_realized_volatility_multi_horizon_forecast(
            &CorsiHarRealizedVolatilitySpec {
                har_intercept_c: c,
                daily_rv_weight_beta_d: p,
                weekly_rv_weight_beta_w: D::zero(),
                monthly_rv_weight_beta_m: D::zero(),
                current_daily_rv: current,
                current_weekly_rv: D::from_value(0.00031),
                current_monthly_rv: D::from_value(0.00026),
                realized_quarticity_rq: c * c * 39.,
                forecast_horizon_days_h: D::from_value(22.),
            },
        );
        let mut last = current;
        let mut sum = D::zero();
        for _ in 0..22 {
            last = c + p * last;
            sum += last;
        }
        let avg = r.cumulative_average_h_day_rv;
        close(r.har_total_persistence_phi.val, phi, 1e-15);
        close(
            r.one_day_ahead_har_rv_forecast.val,
            (c + p * current).val,
            1e-22,
        );
        close(r.h_day_ahead_har_rv_forecast.val, last.val, 1e-21);
        close(avg.val, sum.val / 22., 1e-21);
        close(avg.d1[0], sum.d1[0] / 22., 1e-18);
        close(avg.d2[0][0], sum.d2[0][0] / 22., 1e-17);
        close(r.bns_asymptotic_rv_standard_error.val, c.val, 1e-22);
    }
}

#[test]
fn hansen_lunde_combination_preserves_unbiasedness_and_minimum_variance() {
    for u in [1., 1e-80, 1e80] {
        for (v2, cross, phi) in [(999., 0., 0.001), (4., 1.5, -0.25)] {
            let r = evaluate_hansen_lunde_overnight_intraday_realized_variance_combination(
                &HansenLundeOvernightRvSpec {
                    realized_overnight_sq_return_rv1: u,
                    realized_intraday_variance_rv2: u,
                    unconditional_overnight_mean_mu1: u,
                    unconditional_intraday_mean_mu2: u,
                    unconditional_full_day_iv_mu0: 2. * u,
                    overnight_estimator_variance_eta1_sq: u * u,
                    intraday_estimator_variance_eta2_sq: v2 * u * u,
                    estimator_covariance_eta12: cross * u * u,
                },
            );
            let w1 = r.optimal_overnight_weight_w1;
            let w2 = r.optimal_intraday_weight_w2;
            close(r.optimal_relative_importance_phi, phi, 1e-15);
            close(w1 + w2, 2., 1e-14);
            close(w1 + cross * w2, cross * w1 + v2 * w2, 1e-14);
            close(
                r.hansen_lunde_combined_realized_volatility / (2. * u).sqrt(),
                1.,
                1e-14,
            );
        }
    }
}

#[test]
fn mancini_gobbi_decomposes_signed_covariation_on_the_observation_interval() {
    for u in [1e-4, 1e-180, 1e180] {
        for (raw, ic) in [(-3., -2.), (1., 2.), (2., 2.), (0., 2.)] {
            let r = evaluate_mancini_gobbi_threshold_cojump_covariation(
                &ManciniGobbiThresholdCovSpec {
                    raw_realized_covariation: raw * u,
                    truncated_continuous_covariation: ic * u,
                    truncated_variance_asset_1: 4. * u,
                    truncated_variance_asset_2: 4. * u,
                    threshold_power_exponent: 0.47,
                },
            );
            close(r.cojump_covariation_estimate / u, raw - ic, 1e-14);
            close(r.continuous_brownian_correlation, ic / 4., 1e-14);
            close(r.continuous_hedge_beta, ic / 4., 1e-14);
            if raw == 0. {
                assert!(r.cojump_covariation_share.is_nan());
            } else {
                close(r.cojump_covariation_share, (raw - ic) / raw, 1e-14);
            }
        }
    }
}

#[test]
fn gobbi_mancini_retains_negative_total_covariance_and_threshold_attenuation() {
    let c = D::from_value;
    let r = evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(
        &GobbiManciniJumpCovariationConfig {
            total_realized_quadratic_covariation: D::variable(-0.028, 0),
            asset_one_diffusive_volatility: c(0.18),
            asset_two_diffusive_volatility: c(0.22),
            diffusive_brownian_correlation: c(-0.52),
            truncation_threshold_multiplier: c(0.5),
        },
    );
    let ic = -0.52 * 0.18 * 0.22 * 0.382_924_922_548_026_2;
    close(r.continuous_brownian_covariation.val, ic, 1e-15);
    close(r.disentangled_co_jump_covariation.val, -0.028 - ic, 1e-15);
    close(r.disentangled_co_jump_covariation.d1[0], 1., 1e-14);
    close(r.co_jump_covariation_share.val, 1. + ic / 0.028, 1e-14);
}

#[test]
fn range_covariance_matches_daily_triangular_parity_with_annualized_variances() {
    for u in [0.0005, 1e-100, 1e100] {
        let r = evaluate_brandt_diebold_no_arbitrage_range_covariance(
            &BrandtDieboldRangeCovarianceSpec {
                asset_1_high_low_range: D::from_value(u),
                asset_2_high_low_range: D::from_value(u),
                cross_rate_high_low_range: D::variable(1., 0) * u,
                range_discretization_correction: D::from_value(1.08),
            },
        );
        let annual = 252. * 1.08 / (4. * std::f64::consts::LN_2);
        close(r.range_based_correlation.val, 0.5, 2e-15);
        close(r.range_based_correlation.d1[0], -1., 1e-14);
        close(r.range_based_correlation.d2[0][0], -1., 1e-14);
        close(r.range_variance_asset_1.val / u / u, annual, 1e-12);
        close(r.range_based_covariance.val / u / u, annual * 0.5, 1e-12);
    }
}

#[test]
fn exact_zero_lasso_penalty_has_the_right_derivative_of_signed_soft_thresholding() {
    let c = D::from_value;
    let r = solve_hastie_tibshirani_elastic_net_and_gcv(&HastieTibshiraniElasticNetGcvSpec {
        design_matrix_x: vec![
            [1., 0., 0.].map(c),
            [0., 1., 0.].map(c),
            [0., 0., 1.].map(c),
        ],
        response_y: [-1., 0., 3.].map(c).to_vec(),
        l1_penalty_lambda1: D::variable(0., 0),
        l2_penalty_lambda2: c(1.),
        smoothing_eps: c(0.),
    });
    for (b, d) in r.elastic_net_weights.into_iter().zip([0.5, 0., -0.5]) {
        close(b.d1[0], d, 1e-14);
    }
    close(r.effective_degrees_of_freedom.val, 1.5, 1e-14);
    // At zero penalty the second coefficient vanishes. For the larger
    // loading it enters as soon as the first coefficient shrinks.
    for (loading, slopes) in [(0.5, [-1., 0., 1.]), (2., [-3., 1., 1.])] {
        let r = solve_hastie_tibshirani_elastic_net_and_gcv(&HastieTibshiraniElasticNetGcvSpec {
            design_matrix_x: vec![
                [1., loading, 0.].map(c),
                [0., 1., 0.].map(c),
                [0., 0., 1.].map(c),
            ],
            response_y: [1., 0., -1.].map(c).to_vec(),
            l1_penalty_lambda1: D::variable(0., 0),
            l2_penalty_lambda2: c(0.),
            smoothing_eps: c(0.),
        });
        for (b, d) in r.elastic_net_weights.into_iter().zip(slopes) {
            close(b.d1[0], d, 1e-14);
        }
    }
}

#[test]
fn hasbrouck_reports_the_larger_share_across_the_two_cholesky_orderings() {
    for sigma in [1., 1e-9] {
        for rho in [-0.5_f64, 0., 0.5, 0.999] {
            let r = evaluate_hasbrouck_gonzalo_granger_price_discovery_information_share(
                &HasbrouckGonzaloGrangerSpec {
                    venue1_error_correction_speed_alpha1: 0.1,
                    venue2_error_correction_speed_alpha2: 0.1,
                    venue1_innovation_volatility_sigma1: sigma,
                    venue2_innovation_volatility_sigma2: sigma,
                    cross_venue_innovation_correlation_rho: rho,
                },
            );
            // With identical venues the two orderings yield (1 ± rho)/2.
            close(
                r.hasbrouck_information_share_upper_bound,
                0.5 * (1. + rho.abs()),
                1e-14,
            );
            close(r.hasbrouck_midpoint_information_share, 0.5, 1e-14);
            close(
                r.long_run_efficient_price_variance / sigma / sigma,
                0.5 * (1. + rho),
                1e-14,
            );
        }
    }
}

#[test]
fn johansen_pairs_half_life_respects_the_ecm_speed_in_its_full_domain() {
    for alpha in [1e-10, 0.99] {
        let r = evaluate_engle_granger_johansen_cointegration_error_correction_pairs_spread(
            &EngleGrangerJohansenCointegrationSpec {
                current_log_price_y: 1.,
                current_log_price_x: 0.,
                cointegration_hedge_ratio_beta: 1.,
                equilibrium_intercept_mu: 0.,
                error_correction_speed_alpha: alpha,
                innovation_volatility_sigma_eps: 1e-7,
                canonical_correlation_r_sq: 0.8,
            },
        );
        close(
            (r.mean_reversion_half_life_periods * (-alpha).ln_1p()).exp(),
            0.5,
            1e-14,
        );
        close(
            r.standardized_stationary_z_score * 1e-7,
            (alpha * (2. - alpha)).sqrt(),
            1e-14,
        );
    }
}

#[test]
fn andrews_ploberger_wald_statistics_preserve_both_large_and_tiny_breaks() {
    let c = D::from_value;
    for slope in [1., 1e-12] {
        let r = evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test(
            &AndrewsPlobergerStructuralBreakSpec {
                sample_size_t_obs: c(1000.),
                pre_break_slope_beta1: c(0.),
                post_break_slope_beta2: D::variable(slope, 0),
                break_profile_dispersion_delta: c(0.),
                residual_variance_sigma2: c(0.1),
                regressor_second_moment_q_xx: c(1.),
                trimming_fraction_pi0: c(0.15),
            },
        );
        let ave = 10000. * (0.25 - 0.49 / 12.);
        let sup = 2500.;
        close(
            r.average_wald_statistic_ave_w.val / slope / slope,
            ave,
            1e-10,
        );
        close(
            r.supremum_wald_statistic_sup_w.val / slope / slope,
            sup,
            1e-12,
        );
        close(
            r.supremum_wald_statistic_sup_w.d1[0] / slope,
            2. * sup,
            1e-11,
        );
        close(r.supremum_wald_statistic_sup_w.d2[0][0], 2. * sup, 1e-10);
        let exp_stat = r.exponential_wald_statistic_exp_w;
        if slope == 1. {
            // Exact integral: 1250*s^2 + ln(sqrt(pi) / (0.7 * sqrt(5000) * s)) since erf(24.75) == 1.
            let expected = 1250. + (std::f64::consts::PI.sqrt() / (0.7 * 5000_f64.sqrt())).ln();
            close(exp_stat.val, expected, 1e-11);
            close(exp_stat.d1[0], 2499., 1e-9);
            close(exp_stat.d2[0][0], 2501., 1e-8);
        } else {
            close(exp_stat.val / slope / slope, 0.5 * ave, 1e-10);
            close(exp_stat.d1[0] / slope, ave, 1e-10);
            close(exp_stat.d2[0][0], ave, 1e-9);
        }
        close(
            r.hansen_exp_wald_5pct_excess.val,
            exp_stat.val - 2.042_416_692_331_36,
            1e-12,
        );
    }
    // Opposite-sign drift dispersion attains an interior profile maximum at q* = -b / (3*delta) = 1/6.
    let interior = evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test(
        &AndrewsPlobergerStructuralBreakSpec {
            sample_size_t_obs: 1000.,
            pre_break_slope_beta1: 0.,
            post_break_slope_beta2: 1.,
            break_profile_dispersion_delta: -2.,
            residual_variance_sigma2: 0.1,
            regressor_second_moment_q_xx: 1.,
            trimming_fraction_pi0: 0.15,
        },
    );
    close(
        interior.supremum_wald_statistic_sup_w,
        10000. * 2. / 27.,
        1e-11,
    );
    assert!(
        interior.exponential_wald_statistic_exp_w < 0.5 * interior.supremum_wald_statistic_sup_w
    );
}

fn scalar_qp<T: Real>(q: T, h: T, tau: T, unit: f64) -> AgrawalBoydDifferentiableQpSpec<T> {
    AgrawalBoydDifferentiableQpSpec {
        q_matrix: vec![vec![T::from_f64(unit)]],
        q_linear: vec![q * unit],
        a_eq: vec![],
        b_eq: vec![],
        g_ineq: vec![vec![T::one()]],
        h_ineq: vec![h],
        barrier_tau: tau * unit,
    }
}

#[test]
fn qp_handles_infeasible_starts_and_preserves_objective_units() {
    for unit in [1., 1e-18, 1e18] {
        for (q, h, tau) in [
            (5., -1., 1e-4),
            (-2., 1., 1e-14),
            (0., -1., 0.),
            (5., -1., 0.),
        ] {
            let r = solve_agrawal_boyd_differentiable_qp_layer(&scalar_qp(q, h, tau, unit));
            let z = r.optimal_primal_z[0];
            let lambda = r.optimal_ineq_dual_lambda[0] / unit;
            // z + q + lambda = 0 and lambda * (h - z) = tau.
            let expected = 0.5 * (h - q - ((h + q).powi(2) + 4. * tau).sqrt());
            close(z, expected, 1e-12);
            assert!(lambda >= 0. && z <= h);
            close(lambda * (h - z), tau, 1e-12);
            close(r.kkt_stationarity_max_error / unit, 0., 1e-12);
            close(r.optimal_objective_value / unit, z * (0.5 * z + q), 1e-12);
        }
    }
}

#[test]
fn qp_reverse_gradients_are_for_the_reported_quadratic_objective() {
    let guard = TapeScope::guard_with_hessian();
    let (q, h) = TapeScope::with_active(|t| (t.input(0.), t.input(0.)));
    let r = solve_agrawal_boyd_differentiable_qp_layer(&scalar_qp(q, h, Real::from_f64(0.25), 1.));
    let tape = guard.stop().unwrap();
    let (_, grad, hess) = tape.value_grad_and_hessian(&r.optimal_objective_value, &[q, h]);
    // At q = h = 0, z = -sqrt(tau), dz/dq = -1/2, dz/dh = 1/2.
    for (i, reverse) in [r.reverse_kkt_grad_q_linear[0], r.reverse_kkt_grad_h_ineq[0]]
        .into_iter()
        .enumerate()
    {
        close(grad[i], -0.25, 1e-13);
        close(reverse.val(), grad[i], 1e-13);
        let (_, row, _) = tape.value_grad_and_hessian(&reverse, &[q, h]);
        for j in 0..2 {
            close(row[j], hess[i][j], 1e-13);
        }
    }
}

#[test]
fn qp_oblique_constraint_and_equality_match_elimination() {
    type J = Dual2<3>;
    let c = J::from_value;
    let q = J::variable(0.2, 0);
    let b = J::variable(1., 1);
    let h = J::variable(-0.3, 2);
    for tau in [0., 0.01] {
        let r = solve_agrawal_boyd_differentiable_qp_layer(&AgrawalBoydDifferentiableQpSpec {
            q_matrix: vec![vec![c(1.), c(0.)], vec![c(0.), c(1.)]],
            q_linear: vec![q, c(0.)],
            a_eq: vec![vec![c(1.), c(1.)]],
            b_eq: vec![b],
            g_ineq: vec![vec![c(1.), c(-1.)]],
            h_ineq: vec![h],
            barrier_tau: c(tau),
        });
        // Eliminate y = b - x and solve (2x + q - b)(h + b - 2x) + 2tau = 0.
        let x = (b * 2. + h - q - ((h + q) * (h + q) + 8. * tau).sqrt()) * 0.25;
        let expected = (x * x + (b - x) * (b - x)) * 0.5 + q * x;
        let actual = r.optimal_objective_value;
        close(actual.val, expected.val, 1e-13);
        for (i, rev) in [
            r.reverse_kkt_grad_q_linear[0],
            r.reverse_kkt_grad_b_eq[0],
            r.reverse_kkt_grad_h_ineq[0],
        ]
        .into_iter()
        .enumerate()
        {
            close(actual.d1[i], expected.d1[i], 1e-12);
            close(rev.val, expected.d1[i], 1e-12);
            for j in 0..3 {
                close(actual.d2[i][j], expected.d2[i][j], 1e-11);
                close(rev.d1[j], expected.d2[i][j], 1e-11);
            }
        }
    }
}

#[test]
fn qp_opposite_bounds_preserve_the_sensitivity_to_each_side() {
    type J = Dual2<2>;
    let tau = 1e-4;
    let mut spec = scalar_qp(
        J::from_value(1.),
        J::variable(1e-12, 0),
        J::from_value(tau),
        1.,
    );
    spec.g_ineq.push(vec![J::from_value(-1.)]);
    spec.h_ineq.push(J::variable(1e-12, 1));
    let r = solve_agrawal_boyd_differentiable_qp_layer(&spec);
    let z = r.optimal_primal_z[0];
    let u = (1e-12 - z.val).recip().powi(2) * tau;
    let l = (1e-12 + z.val).recip().powi(2) * tau;
    for (i, slope) in [u, -l].into_iter().enumerate() {
        let dz_dh = slope / (1. + u + l);
        close(z.d1[i], dz_dh, 2e-13);
        close(
            r.reverse_kkt_grad_h_ineq[i].val,
            (z.val + 1.) * dz_dh,
            2e-13,
        );
    }
}

#[test]
fn failed_qp_preserves_the_callers_tape() {
    use ql_ad::KktQpIftError;
    let _guard = TapeScope::guard();
    let q = TapeScope::with_active(|t| t.input(1.));
    let prior = q * q;
    let c = ql_ad::TapeVar::from_f64;
    let mut s = scalar_qp(q, c(0.), c(1e-4), 1.);
    // The singleton feasible set has no interior at positive tau.
    s.g_ineq.push(vec![c(-1.)]);
    s.h_ineq.push(c(0.));
    let mut nonconvex = scalar_qp(q, c(1.), c(0.1), 1.);
    nonconvex.q_matrix[0][0] = c(-1.);
    nonconvex.g_ineq[0][0] = c(0.);
    let before = TapeScope::with_active(|t| t.len());
    for spec in [s, nonconvex] {
        assert!(try_solve_agrawal_boyd_differentiable_qp_layer(&spec).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        assert!(
            std::panic::catch_unwind(|| solve_agrawal_boyd_differentiable_qp_layer(&spec)).is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        assert_eq!(TapeScope::gradient_from(prior).gradient(q), 2.);
    }
    let mut malformed = scalar_qp(0., 0., 0.1, 1.);
    malformed.g_ineq[0].clear();
    assert_eq!(
        try_solve_agrawal_boyd_differentiable_qp_layer(&malformed),
        Err(KktQpIftError::InvalidDimension)
    );
    assert_eq!(
        try_solve_agrawal_boyd_differentiable_qp_layer(&scalar_qp(1., f64::NAN, 0.1, 1.)),
        Err(KktQpIftError::NonFiniteInput)
    );
}

#[test]
fn hansen_lunde_accepts_unequal_scales_and_rejects_non_covariances() {
    let combination = |mean, cross| {
        evaluate_hansen_lunde_overnight_intraday_realized_variance_combination(
            &HansenLundeOvernightRvSpec {
                realized_overnight_sq_return_rv1: mean,
                realized_intraday_variance_rv2: 1.,
                unconditional_overnight_mean_mu1: mean,
                unconditional_intraday_mean_mu2: 1.,
                unconditional_full_day_iv_mu0: 1.,
                overnight_estimator_variance_eta1_sq: 1.,
                intraday_estimator_variance_eta2_sq: 1.,
                estimator_covariance_eta12: cross,
            },
        )
    };
    let r = combination(1e-200, 0.);
    assert_eq!(r.optimal_overnight_weight_w1, 1e-200);
    assert_eq!(r.optimal_intraday_weight_w2, 1.);
    assert_eq!(r.hansen_lunde_combined_realized_volatility, 1.);
    for cross in [1., 2., -2.] {
        assert!(
            combination(1., cross)
                .optimal_relative_importance_phi
                .is_nan()
        );
    }
}

#[test]
fn bns_har_cj_uses_signed_test_and_nonnegative_jump_without_a_floor() {
    for bv in [0., 0.0002, 0.0004, 0.0005] {
        let r = evaluate_barndorff_nielsen_shephard_bipower_jump_har_cj(
            &BarndorffNielsenShephardHarCjSpec {
                daily_realized_variance_rv: 0.0004,
                daily_bipower_variation_bv: bv,
                daily_tripower_quarticity_tq: 1.6e-7,
                weekly_continuous_bv_w: 0.,
                monthly_continuous_bv_m: 0.,
                intraday_sampling_frequency_m: 78.,
            },
        );
        let share = (0.0004 - bv) / 0.0004;
        let jump = (0.0004 - bv).max(0.);
        close(r.realized_jump_quadratic_variation, jump, 1e-18);
        close(r.continuous_integrated_variance_est + jump, 0.0004, 1e-18);
        close(r.relative_jump_contribution_rj, share, 1e-15);
        if bv > 0. {
            let theta = std::f64::consts::PI.powi(2) / 4. + std::f64::consts::PI - 5.;
            let z = share / (theta / 78. * (1.6e-7 / bv.powi(2)).max(1.)).sqrt();
            close(r.bns_asymptotic_jump_z_statistic, z, 1e-13);
        } else {
            assert!(r.bns_asymptotic_jump_z_statistic.is_nan());
        }
        let v = 0.000015 + 0.38 * (0.0004 - jump) + 0.08 * jump;
        close(
            r.har_cj_annualized_volatility_forecast.powi(2),
            252. * v,
            1e-16,
        );
    }
}

#[test]
fn har_variants_preserve_zero_jumps_signed_returns_and_small_loadings() {
    let sj = evaluate_patton_sheppard_good_bad_realized_semivariance(
        &PattonSheppardRealizedSemivarianceSpec {
            upside_realized_semivariance_rs_plus: 0.,
            downside_realized_semivariance_rs_minus: 1e-10,
            weekly_realized_variance_rv_w: 0.,
            monthly_realized_variance_rv_m: 0.,
            upside_semivariance_loading_beta_plus: 0.2,
            downside_semivariance_loading_beta_minus: 0.6,
        },
    );
    assert_eq!(sj.signed_jump_variation, -1e-10);
    close(sj.shar_realized_variance_forecast, 6e-11, 1e-24);
    close(sj.bad_volatility_persistence_wedge, 2e-11, 1e-24);

    let tc = evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast(
        &CorsiPirinoRenoThresholdBipowerHarSpec {
            daily_threshold_bipower_tc_d: 0.0001,
            weekly_threshold_bipower_tc_w: 0.,
            monthly_threshold_bipower_tc_m: 0.,
            threshold_jump_variation_tj: 0.,
            daily_continuous_persistence_beta_d: 0.01,
            threshold_jump_forecast_slope_beta_j: 0.4,
        },
    );
    assert_eq!(tc.threshold_jump_forecast_increment, 0.);
    close(tc.har_tc_tj_next_day_rv_forecast, 0.000013, 1e-18);

    for shock in [-0.01_f64, 0., 0.01] {
        let r = evaluate_corsi_reno_persistent_leverage_har_cj_forecast(
            &CorsiRenoPersistentLeverageHarConfig {
                daily_continuous_variation: 0.,
                multi_horizon_continuous_variation: 0.,
                negative_return_shock: shock,
                realized_jump_variation: 0.,
                leverage_persistence_gamma: 0.01,
            },
        );
        let wedge = 0.01 * 0.012 * (-shock).max(0.);
        close(r.persistent_leverage_variance_wedge, wedge, 1e-20);
        close(r.lhar_cj_variance_forecast, 0.000012 + wedge, 1e-19);
    }

    let r =
        evaluate_andersen_bollerslev_huang_continuous_jump_har(&AndersenBollerslevHuangHarCjSpec {
            daily_continuous_variation_ct: 0.,
            weekly_continuous_variation_cw: 0.,
            monthly_continuous_variation_cm: 0.,
            daily_realized_jump_variation_jt: 0.,
            jump_hazard_persistence_theta: 0.,
        });
    close(
        r.forecasted_annualized_vol_pct,
        100. * 0.003_f64.sqrt(),
        1e-13,
    );
    assert_eq!(r.jump_to_continuous_persistence_ratio, 0.);
}

#[test]
fn har_cascade_averages_all_forecasts_after_one_leverage_shock() {
    for rho in [0., 0.94, 0.994, 1.] {
        let m = evaluate_corsi_audrino_reno_har_realized_volatility_cascade(
            &CorsiAudrinoRenoHarCascadeSpec {
                daily_realized_vol: 0.16,
                weekly_realized_vol: 0.16,
                monthly_realized_vol: 0.16,
                negative_return_leverage_shock: 0.018,
                cascade_persistence_sum: rho,
            },
        );
        if rho >= 1. {
            assert!(m.monthly_cascade_vol_forecast.is_nan());
            continue;
        }
        let average = (0..22).map(|k| 0.16 + 0.0153 * rho.powi(k)).sum::<f64>() / 22.;
        close(m.unconditional_volatility_anchor, 0.16, 1e-15);
        close(m.one_day_har_vol_forecast, 0.1753, 1e-15);
        close(m.monthly_cascade_vol_forecast, average, 1e-15);
        close(m.cascade_half_life_days, 0.5_f64.ln() / rho.ln(), 1e-12);
    }
}

#[test]
fn tsrv_keeps_signed_estimate_and_sums_daily_conditional_variances() {
    let forecast = |slow, fast, ratio, h| {
        evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(
            &AitSahaliaManciniTsrvForecastConfig {
                subsampled_slow_scale_rv: slow,
                fast_all_tick_rv: fast,
                subgrid_scale_ratio: ratio,
                multi_horizon_tsrv_persistence: 0.0003,
                forecast_horizon_days: h,
            },
        )
    };
    let mut daily = 0.0003;
    let mut sum = 0.;
    for h in 1..=42 {
        daily = 0.000015 + 0.48 * daily + 0.42 * 0.0003;
        sum += daily;
        let r = forecast(0.0003, 0.0003, 0.05, h as f64);
        close(r.bias_corrected_daily_tsrv, 0.0003, 1e-18);
        close(r.out_of_sample_qv_forecast, sum, 1e-16);
        assert!(r.microstructure_noise_variance.is_nan());
        assert!(r.forecast_efficiency_gain_ratio.is_nan());
    }
    let r = forecast(0.0002, 0.0004, 0.75, 1.);
    close(r.bias_corrected_daily_tsrv, -0.0004, 1e-18);
    close(r.out_of_sample_qv_forecast, 0.000141, 1e-18);
    for ratio in [0., 1., f64::NAN] {
        assert!(
            forecast(0.1, 0.2, ratio, 1.)
                .out_of_sample_qv_forecast
                .is_nan()
        );
    }
    assert!(
        forecast(0.1, 0.2, 0.5, 0.)
            .out_of_sample_qv_forecast
            .is_nan()
    );
}

fn arfima<T: Real>(d: T, phi: T, h: T) -> AndersenBollerslevDieboldLabysArfimaRvAnalytics<T> {
    let c = T::from_f64;
    evaluate_andersen_bollerslev_diebold_labys_fractional_rv(
        &AndersenBollerslevDieboldLabysArfimaRvSpec {
            current_realized_variance_rv0: c((-8_f64).exp()),
            lag1_realized_variance_rv1: c((-7_f64).exp()),
            long_run_mean_log_rv_mu: c(-9.),
            fractional_differencing_d: d,
            short_run_ar1_phi: phi,
            log_rv_innovation_std_sigma_u: c(0.32),
            forecast_horizon_days_h: h,
        },
    )
}

#[test]
fn arfima_forecasts_follow_fractional_differencing_and_ma_error_weights() {
    let d = D::variable(0.4, 0);
    let r = arfima(d, D::from_value(0.18), D::one());
    // (1−0.18 L)(1−L)^d gives y_(t+1)=(d+0.18)y_t + (d(1−d)/2−0.18d)y_(t−1).
    close(r.conditional_log_rv_forecast.val, -8.324, 1e-14);
    close(r.conditional_log_rv_forecast.d1[0], 0.84, 1e-14);
    close(r.conditional_log_rv_forecast.d2[0][0], -2., 1e-14);
    close(r.horizon_log_rv_forecast_variance.val, 0.1024, 1e-15);
    close(r.horizon_log_rv_forecast_variance.d1[0], 0., 1e-15);
    let second = arfima(0.4, 0.18, 2.);
    close(
        second.horizon_log_rv_forecast_variance,
        0.1024 * (1. + 0.58_f64.powi(2)),
        1e-15,
    );
    close(
        second.conditional_log_rv_forecast,
        -9. + 0.58 * 0.676 + 0.048 + 2. * (0.064 - 0.18 * 0.12),
        1e-14,
    );
    for k in [1, 2, 5, 22] {
        let r = arfima(0., -0.98, k as f64);
        let mean = -9. + (-0.98_f64).powi(k);
        let var = 0.1024 * (0..k).map(|j| 0.98_f64.powi(2 * j)).sum::<f64>();
        close(r.conditional_log_rv_forecast, mean, 1e-14);
        close(r.horizon_log_rv_forecast_variance, var, 1e-14);
        close(
            r.annualized_arfima_volatility_forecast.powi(2),
            252. * (mean + 0.5 * var).exp(),
            1e-15,
        );
    }
    for (d, phi, h) in [
        (0.5, 0.1, 2.),
        (0.4, 1., 2.),
        (0.4, 0.1, 1.5),
        (0.4, 0.1, f64::INFINITY),
        (0.4, 0.1, f64::from(i32::MAX) + 1.),
    ] {
        assert!(arfima(d, phi, h).conditional_log_rv_forecast.is_nan());
    }
}

#[test]
fn long_arfima_preserves_nested_orders_and_bounded_reverse_records() {
    use ql_ad::{Dual, Jet1, TapeVar};
    let mut previous = None;
    for h in [300, 100_001] {
        // At d=φ=0 the fractional coefficients have c'_j=1/j and
        // c''_j=2 H_(j−1)/j. All nonconstant coefficients themselves vanish.
        let (mut harmonic, mut second, mut third) = (0., 0., 0.);
        for j in 1..h {
            let r = 1. / f64::from(j);
            second += 2. * r * r;
            third += 12. * harmonic * r * r;
            harmonic += r;
        }
        let guard = TapeScope::guard_with_hessian();
        let d = TapeScope::with_active(|t| t.input(0.));
        let p = TapeScope::with_active(|t| t.input(0.));
        let v = arfima(d, p, TapeVar::from_f64(f64::from(h))).horizon_log_rv_forecast_variance;
        let tape = guard.stop().unwrap();
        if let Some(len) = previous {
            assert_eq!(tape.len(), len);
        }
        previous = Some(tape.len());
        let (_, _, hess) = tape.value_grad_and_hessian(&v, &[d, p]);
        close(hess[0][0], 0.1024 * second, 1e-14);
        close(hess[0][1], 0.2048, 1e-14);
        if h == 300 {
            let x = Jet1::<Dual<1>>::variable(Dual::variable(0., 0));
            let v = arfima(x, Jet1::zero(), Jet1::from_f64(300.)).horizon_log_rv_forecast_variance;
            close(v.dv.d[0], 0.1024 * second, 1e-14);
            let x = Jet1::<D>::variable(D::variable(0., 0));
            let v = arfima(x, Jet1::zero(), Jet1::from_f64(300.)).horizon_log_rv_forecast_variance;
            close(v.dv.d2[0][0], 0.1024 * third, 1e-13);
        }
    }
    let limit = arfima(0., -0.8, f64::from(i32::MAX));
    close(limit.horizon_log_rv_forecast_variance, 0.1024 / 0.36, 1e-14);
}

#[test]
fn har_garch_nig_quantile_matches_independent_bessel_density_integration() {
    fn standardized<T: Real>(alpha: T) -> T {
        let c = T::from_f64;
        let r = evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(
            &CorsiMittnikPigorschVoVSpec {
                har_log_rv_forecast: c(0.),
                lagged_har_residual_sq: c(0.085),
                lagged_vov_variance: c(0.068),
                nig_tail_steepness_alpha: alpha,
            },
        );
        let h = 0.004 + 0.14 * 0.085 + 0.80 * 0.068;
        close(r.conditional_vov_variance.val(), h, 1e-15);
        let mean = (h / (1. + (1. - h / alpha.val().powi(2)).sqrt())).exp();
        close(r.bias_corrected_rv_level_forecast.val(), mean, 1e-14);
        r.nig_upper_95_rv_bound.ln() / r.conditional_vol_of_rv
    }
    // Integrate α²exp(α²) K₁(αr)/(πr), r²=α²+x². Differentiate F(q,α)=0.95.
    let target = [
        1.635582485203574,
        0.007222555038197295,
        -0.008599923438068782,
    ];
    let jet = standardized(D::variable(2.45, 0));
    let guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(2.45));
    let q = standardized(x);
    let (p, g, h) = guard.stop().unwrap().value_grad_and_hessian(&q, &[x]);
    for values in [[jet.val, jet.d1[0], jet.d2[0][0]], [p, g[0], h[0][0]]] {
        for (v, w) in values.into_iter().zip(target) {
            close(v, w, 2e-13);
        }
    }
    close(standardized(1.0001), 1.59138467447888, 2e-13);
    let limit = standardized(D::variable(1e16, 0));
    close(limit.val, 1.6448536269514726, 2e-13);
    close(limit.d1[0] * 1e48, 0.12108447937769, 1e-14);
    close(limit.d2[0][0] * 1e64, -0.36325343813307, 1e-14);
}

#[test]
fn block_variance_bias_and_logistic_har_use_exact_limits() {
    for rvv in [0., 4e-5, 0.0004] {
        let r = evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(
            &BarndorffNielsenVeraartVolOfVolSpec {
                local_spot_variance: 0.02,
                realized_variance_of_variance: rvv,
                local_window_block_size: 20.,
                vol_of_vol_leverage_correlation: 0.52,
            },
        );
        close(r.bias_corrected_integrated_vol_of_vol, rvv - 4e-5, 1e-19);
        if rvv < 4e-5 {
            assert!(r.relative_vol_of_vol_parameter.is_nan());
        } else {
            close(
                r.relative_vol_of_vol_parameter,
                ((rvv - 4e-5) / 0.02).sqrt(),
                1e-15,
            );
        }
        assert!(r.stochastic_vol_of_vol_tail_index.is_nan());
    }
    let c = D::from_value;
    for z in [-0.5, 1e5] {
        let r = evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(
            &McAleerMedeirosHarstSpec {
                daily_realized_vol: c(0.),
                weekly_realized_vol: c(0.),
                monthly_realized_vol: c(0.),
                return_transition_z: D::variable(z, 0),
                smooth_transition_slope: c(0.05),
            },
        );
        let weight = r.crash_regime_transition_weight;
        assert!(weight.all_lanes_finite());
        close(weight.d1[0], if z < 0. { -0.05 / 4. } else { 0. }, 1e-15);
        assert_eq!(r.harst_realized_vol_forecast.val, 0.015);
    }
}

#[test]
fn did_2sls_preserves_stable_large_controls_and_path_signature_l1_errors() {
    let h = 2_f64.powi(55);
    let did = evaluate_wooldridge_greene_2sls_iv_and_did(&WooldridgeGreene2slsDidSpec {
        endogenous_x: vec![0., 1., 2., 3.],
        instrument_z: vec![0., 1., 2., 3.],
        outcome_y: vec![1., 2., 3., 5.],
        treated_pre_mean: 1.,
        treated_post_mean: 3.,
        control_pre_mean: h,
        control_post_mean: h,
    });
    assert_eq!(did.did_parallel_trend_counterfactual, 1.);
    assert_eq!(did.did_treatment_effect_att, 2.);
    assert_eq!(did.first_stage_f_statistic, f64::INFINITY);

    let sig =
        evaluate_bayer_path_signature_chen_and_levy_area(&BayerPathSignatureChenLevyAreaSpec {
            time_grid: vec![0., 0.5, 1.],
            spot_path: vec![100., 104., 102.],
            linear_functional_weights: [0.1, 0.2, 0.3, 0.4, -0.2, 0.1],
        });
    assert_eq!(sig.chen_identity_l1_error, 0.);
    assert_eq!(sig.shuffle_product_identity_error, 0.);
    // The integral of spot minus 100 is the sum of two trapezoids,
    // 1 + 1.5. Integration by parts gives the other mixed integral.
    assert_eq!(sig.sig1_time_increment, 1.);
    assert_eq!(sig.sig1_spot_increment, 2.);
    assert_eq!(sig.sig2_time_spot_12, -0.5);
    assert_eq!(sig.sig2_spot_time_21, 2.5);
    assert_eq!(sig.sig2_spot_spot_22, 2.);
    assert_eq!(sig.signed_levy_area, -1.5);
    close(sig.signature_linear_payoff, 0.15, 2e-16);
}

#[test]
fn deflated_sharpe_vecm_estar_and_ecm_handle_boundaries_and_ad() {
    let bad_dsr =
        evaluate_lopez_de_prado_deflated_sharpe_and_purged_cv(&LopezDePradoDsrPurgedCvSpec {
            observed_sharpe_ratio: 3.,
            sample_length_t: 60.,
            return_skewness: 0.,
            return_kurtosis: 0.,
            num_independent_trials_k: 1.,
            trials_sharpe_std: 0.45,
            total_cv_samples_n: 1000.,
            cv_folds_k: 5.,
            label_overlap_horizon_h: 5.,
            embargo_fraction_pct: 0.01,
        });
    assert!(bad_dsr.non_gaussian_sharpe_std_error.is_nan());
    assert!(bad_dsr.deflated_sharpe_ratio_dsr.is_nan());

    // VECM at unit root change = 0 preserves dk/dchange|_0 = -1 and flags unstable stat_vol as NaN.
    let c = D::from_value;
    let unit_root = evaluate_tsay_johansen_vecm_cointegration(&TsayJohansenVecmCointegrationSpec {
        cointegrating_hedge_ratio_beta: c(1.),
        error_correction_speed_alpha1: D::variable(0., 0),
        error_correction_speed_alpha2: c(0.),
        current_spread_deviation_zt: c(1.),
        spread_innovation_vol_sigma_eps: c(0.01),
        canonical_eigenvalues_lambda: [c(0.2), c(0.1)],
        sample_size_t: c(200.),
    });
    assert_eq!(unit_root.ou_mean_reversion_speed_kappa.val, 0.);
    close(unit_root.ou_mean_reversion_speed_kappa.d1[0], -1., 1e-15);
    close(unit_root.ou_mean_reversion_speed_kappa.d2[0][0], 1., 1e-15);
    assert_eq!(
        unit_root.mean_reversion_half_life_periods.val,
        f64::INFINITY
    );
    assert!(unit_root.stationary_spread_volatility.val.is_nan());

    // Oscillatory stationary VECM root (phi = -0.5) has magnitude half-life 1 and finite stat_vol.
    let osc = evaluate_tsay_johansen_vecm_cointegration(&TsayJohansenVecmCointegrationSpec {
        cointegrating_hedge_ratio_beta: 1.,
        error_correction_speed_alpha1: -1.5,
        error_correction_speed_alpha2: 0.,
        current_spread_deviation_zt: 1.,
        spread_innovation_vol_sigma_eps: 0.03,
        canonical_eigenvalues_lambda: [0.2, 0.1],
        sample_size_t: 200.,
    });
    assert!(osc.ou_mean_reversion_speed_kappa.is_nan());
    close(osc.mean_reversion_half_life_periods, 1., 1e-14);
    close(
        osc.stationary_spread_volatility,
        0.03 / 0.75_f64.sqrt(),
        1e-15,
    );

    // Unstable oscillatory root (change = -2.5) yields NaN stationary volatility.
    let unstable = evaluate_tsay_johansen_vecm_cointegration(&TsayJohansenVecmCointegrationSpec {
        cointegrating_hedge_ratio_beta: 1.,
        error_correction_speed_alpha1: -2.5,
        error_correction_speed_alpha2: 0.,
        current_spread_deviation_zt: 1.,
        spread_innovation_vol_sigma_eps: 0.03,
        canonical_eigenvalues_lambda: [0.2, 0.1],
        sample_size_t: 200.,
    });
    assert!(unstable.stationary_spread_volatility.is_nan());

    // ESTAR at equilibrium with zero threshold follows the inner regime exactly.
    let estar =
        evaluate_tsay_star_threshold_autoregression_band(&TsayEstarThresholdAutoregressionSpec {
            current_mispricing_z: D::variable(0., 0),
            transaction_cost_threshold_c: c(0.),
            transition_smoothness_gamma: c(1.),
            inner_band_reversion_speed_kappa_in: c(0.001),
            outer_arbitrage_reversion_speed_kappa_out: c(0.04),
            innovation_volatility_sigma_eps: c(0.2),
        });
    assert_eq!(estar.transition_activation_weight_g.val, 0.);
    assert_eq!(estar.transition_activation_weight_g.d1[0], 0.);
    close(estar.transition_activation_weight_g.d2[0][0], 2., 1e-14);
    close(
        estar.effective_local_reversion_speed_kappa.val,
        0.001,
        1e-15,
    );
    close(
        estar.local_regime_half_life_periods.val,
        std::f64::consts::LN_2 / (-(-0.001_f64).ln_1p()),
        1e-12,
    );

    // Equilibrium Engle-Granger-Johansen pairs spread reports exact zero Sharpe.
    let eq_pairs = evaluate_engle_granger_johansen_cointegration_error_correction_pairs_spread(
        &EngleGrangerJohansenCointegrationSpec {
            current_log_price_y: 1.,
            current_log_price_x: 1.,
            cointegration_hedge_ratio_beta: 1.,
            equilibrium_intercept_mu: 0.,
            error_correction_speed_alpha: 0.28,
            innovation_volatility_sigma_eps: 0.032,
            canonical_correlation_r_sq: 0.24,
        },
    );
    assert_eq!(eq_pairs.cointegration_confidence_weighted_sharpe, 0.);
}

#[test]
fn hac_dm_dmw_and_pesaran_timmermann_handle_extreme_scales_and_zero_losses() {
    // HAC rejects non-stationary lag-1 autocorrelation and avoids overflow near |rho| = 1.
    let bad_hac = evaluate_newey_west_andrews_hac_variance(&NeweyWestAndrewsHacVarianceSpec {
        sample_variance_gamma0: 1.,
        autocovariance_lag1_gamma1: 1.,
        autocovariance_lag2_gamma2: 0.,
        autocovariance_lag3_gamma3: 0.,
        sample_size_n: 100.,
        ols_point_estimate_beta: 1.,
    });
    assert!(bad_hac.newey_west_optimal_bandwidth.is_nan());

    // DM: equal MSE immediately below rho = 1 gives w1 = 0.5; extreme scales stay finite.
    let tied = evaluate_diebold_mariano_hln_forecast_test(&DieboldMarianoHlnForecastTestSpec {
        model1_mse_loss_l1: 3.,
        model2_mse_loss_l2: 3.,
        forecast_error_correlation_rho12: 1. - 1e-16,
        loss_differential_autocov_lag1: 0.,
        forecast_horizon_steps_h: 1.,
        evaluation_sample_size_t: 100.,
    });
    assert_eq!(tied.raw_diebold_mariano_statistic, 0.);
    close(tied.bates_granger_optimal_weight_model1, 0.5, 1e-15);
    close(
        tied.combined_forecast_mse_reduction,
        1.5 * (1. - (1. - 1e-16_f64)),
        1e-30,
    );
    for v in [1e-180, 1e180] {
        let extreme =
            evaluate_diebold_mariano_hln_forecast_test(&DieboldMarianoHlnForecastTestSpec {
                model1_mse_loss_l1: v,
                model2_mse_loss_l2: 2. * v,
                forecast_error_correlation_rho12: 0.,
                loss_differential_autocov_lag1: 0.,
                forecast_horizon_steps_h: 1.,
                evaluation_sample_size_t: 100.,
            });
        close(extreme.raw_diebold_mariano_statistic, -10_f64.sqrt(), 1e-13);
        close(extreme.bates_granger_optimal_weight_model1, 2. / 3., 1e-14);
        close(extreme.combined_forecast_mse_reduction / v, 1. / 3., 1e-14);
    }

    // Zero losses on an active AD tape must not record 0/0 NaN ops onto the tape.
    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.0));
    let prior = (x + 2.0) * (x + 2.0);
    let tv = ql_ad::TapeVar::from_f64;
    let zero_dm = evaluate_diebold_mariano_hln_forecast_test(&DieboldMarianoHlnForecastTestSpec {
        model1_mse_loss_l1: x,
        model2_mse_loss_l2: x,
        forecast_error_correlation_rho12: tv(0.3),
        loss_differential_autocov_lag1: tv(0.),
        forecast_horizon_steps_h: tv(1.),
        evaluation_sample_size_t: tv(50.),
    });
    assert!(zero_dm.raw_diebold_mariano_statistic.val().is_nan());
    assert_eq!(zero_dm.bates_granger_optimal_weight_model1.val(), 0.5);
    assert_eq!(zero_dm.combined_forecast_mse_reduction.val(), 0.);
    let zero_dmw = evaluate_diebold_mariano_west_hln_forecast_comparison_test(
        &DieboldMarianoWestForecastSpec {
            mean_loss_differential_d_bar: x,
            lag0_loss_diff_variance_gamma0: tv(0.),
            lag1_loss_diff_autocovariance_gamma1: tv(0.),
            forecast_horizon_steps_h: tv(1.),
            out_of_sample_observations_p: tv(50.),
            in_sample_estimation_observations_r: tv(100.),
            parameter_estimation_variance_v_theta: tv(0.),
        },
    );
    assert!(zero_dmw.asymptotic_dmw_t_statistic.val().is_nan());
    close(TapeScope::gradient_from(prior).gradient(x), 4., 1e-14);
    drop(guard);

    // Sibling DMW handles tiny variance without underflowing omega / P, and rejects P <= h.
    let tiny_dmw = evaluate_diebold_mariano_west_hln_forecast_comparison_test(
        &DieboldMarianoWestForecastSpec {
            mean_loss_differential_d_bar: 1e-150,
            lag0_loss_diff_variance_gamma0: 1e-300,
            lag1_loss_diff_autocovariance_gamma1: 0.,
            forecast_horizon_steps_h: 1.,
            out_of_sample_observations_p: 1e20,
            in_sample_estimation_observations_r: 1e20,
            parameter_estimation_variance_v_theta: 0.,
        },
    );
    close(tiny_dmw.asymptotic_dmw_t_statistic, 1e10, 1e-4);
    let bad_dmw = evaluate_diebold_mariano_west_hln_forecast_comparison_test(
        &DieboldMarianoWestForecastSpec {
            mean_loss_differential_d_bar: 0.1,
            lag0_loss_diff_variance_gamma0: 1.,
            lag1_loss_diff_autocovariance_gamma1: 0.,
            forecast_horizon_steps_h: 5.,
            out_of_sample_observations_p: 2.,
            in_sample_estimation_observations_r: 100.,
            parameter_estimation_variance_v_theta: 0.,
        },
    );
    assert!(bad_dmw.harvey_leybourne_newbold_correction_factor.is_nan());

    // Pesaran-Timmermann retains exact 2*det(P) when small cell probabilities cancel in P_hat - P_star.
    let eps = 1e-12;
    let pt = evaluate_pesaran_timmermann_directional_timing_hit_ratio_test(
        &PesaranTimmermannDirectionalTimingSpec {
            true_positive_up_fraction_p11: 2. * eps,
            true_negative_down_fraction_p00: 1. - 4. * eps,
            false_positive_up_fraction_p01: eps,
            sample_observations_t: 1000.,
            mean_absolute_return_move_bps: 1.,
        },
    );
    let det = 2. * eps * (1. - 4. * eps) - eps * eps;
    close(
        pt.directional_timing_expected_edge_bps / (4. * det),
        1.,
        1e-14,
    );
}

#[test]
fn hansen_spa_uses_recentered_bivariate_gaussian_strict_upper_tail() {
    let run = |a: f64, b: f64, rho: f64| {
        evaluate_hansen_white_superior_predictive_ability_test(
            &HansenWhiteSuperiorPredictiveAbilitySpec {
                model_1_mean_loss_reduction_d1: a / 10.,
                model_2_mean_loss_reduction_d2: b / 10.,
                model_1_hac_variance_w1: 1.,
                model_2_hac_variance_w2: 1.,
                cross_model_correlation_rho12: rho,
                out_of_sample_observations_n: 100.,
            },
        )
    };
    let z0 = run(0., 0., 0.);
    assert_eq!(z0.hansen_spa_test_statistic, 0.);
    assert_eq!(z0.model_2_recentered_null_mean, 0.);
    assert_eq!(z0.hansen_spa_adjusted_p_value, 1.);

    let pos = run(1., -1., 0.5);
    let neg = run(1., -1., -0.5);
    assert_eq!(pos.hansen_spa_test_statistic, 1.);
    assert_eq!(pos.model_2_recentered_null_mean, 0.);
    // Independent integration of the maximum's density above 1:
    // 2 φ(x) Φ(x sqrt((1−ρ)/(1+ρ))).
    close(
        pos.hansen_spa_adjusted_p_value,
        0.254_796_413_153_250_27,
        1e-15,
    );
    close(
        neg.hansen_spa_adjusted_p_value,
        0.313_528_205_790_059_84,
        1e-15,
    );

    // Poor model 2 (t2 = -3 <= -sqrt(2 ln ln 100)) is hard-recentered.
    let rec = run(1., -3., 0.);
    assert_eq!(rec.hansen_spa_test_statistic, 1.);
    close(rec.model_2_recentered_null_mean, -0.3, 1e-15);
    close(
        rec.hansen_spa_adjusted_p_value,
        ql_math::norm_cdf(-1.) + ql_math::norm_cdf(1.) * ql_math::norm_cdf(-4.),
        1e-15,
    );

    // No improving model yields p = 1 (no evidence against null).
    let both_bad = run(-3., -4., 0.);
    assert_eq!(both_bad.hansen_spa_test_statistic, 0.);
    close(both_bad.model_2_recentered_null_mean, -0.4, 1e-15);
    assert_eq!(both_bad.hansen_spa_adjusted_p_value, 1.);

    // Extreme upper tail (z = 9) must not underflow to zero; t1 < -89 must not overflow.
    let tail9 = run(9., -1., 0.3);
    assert_eq!(tail9.hansen_spa_test_statistic, 9.);
    assert!(tail9.hansen_spa_adjusted_p_value > 2e-19);
    let extreme_neg = run(-100., -5., 0.);
    assert_eq!(extreme_neg.hansen_spa_test_statistic, 0.);
    assert_eq!(extreme_neg.hansen_spa_adjusted_p_value, 1.);
    let big_pos = run(-4., 100., 0.);
    assert_eq!(big_pos.hansen_spa_test_statistic, 100.);

    // Smooth AD across Bench #73 operating point (x0 = [0.2, -0.1, 0.3, -0.2]).
    let c = D::from_value;
    let eval_f64 = |d1, d2, w1, rho| {
        evaluate_hansen_white_superior_predictive_ability_test(
            &HansenWhiteSuperiorPredictiveAbilitySpec {
                model_1_mean_loss_reduction_d1: d1,
                model_2_mean_loss_reduction_d2: d2,
                model_1_hac_variance_w1: w1,
                model_2_hac_variance_w2: 0.080,
                cross_model_correlation_rho12: rho,
                out_of_sample_observations_n: 150.,
            },
        )
        .hansen_spa_adjusted_p_value
    };
    let h = 1e-6;
    let p_d1 = evaluate_hansen_white_superior_predictive_ability_test(
        &HansenWhiteSuperiorPredictiveAbilitySpec {
            model_1_mean_loss_reduction_d1: D::variable(0.047, 0),
            model_2_mean_loss_reduction_d2: c(-0.025),
            model_1_hac_variance_w1: c(0.068),
            model_2_hac_variance_w2: c(0.080),
            cross_model_correlation_rho12: c(0.348),
            out_of_sample_observations_n: c(150.),
        },
    )
    .hansen_spa_adjusted_p_value;
    let fd_d1 = (eval_f64(0.047 + h, -0.025, 0.068, 0.348)
        - eval_f64(0.047 - h, -0.025, 0.068, 0.348))
        / (2. * h);
    close(p_d1.d1[0], fd_d1, 1e-8);
    let p_rho = evaluate_hansen_white_superior_predictive_ability_test(
        &HansenWhiteSuperiorPredictiveAbilitySpec {
            model_1_mean_loss_reduction_d1: c(0.047),
            model_2_mean_loss_reduction_d2: c(-0.025),
            model_1_hac_variance_w1: c(0.068),
            model_2_hac_variance_w2: c(0.080),
            cross_model_correlation_rho12: D::variable(0.348, 0),
            out_of_sample_observations_n: c(150.),
        },
    )
    .hansen_spa_adjusted_p_value;
    let fd_rho = (eval_f64(0.047, -0.025, 0.068, 0.348 + h)
        - eval_f64(0.047, -0.025, 0.068, 0.348 - h))
        / (2. * h);
    close(p_rho.d1[0], fd_rho, 1e-8);
}

#[test]
fn patton_sjc_is_symmetric_and_finite_for_extreme_indices() {
    let run = |a_l: f64, a_u: f64| {
        evaluate_patton_symmetrized_joe_clayton_tail_dependence(
            &PattonSymmetrizedJoeClaytonCopulaSpec {
                lower_tail_intercept_omega_l: a_l,
                lower_tail_persistence_beta_l: 0.,
                lagged_lower_tail_tau_l: 0.5,
                upper_tail_intercept_omega_u: a_u,
                upper_tail_persistence_beta_u: 0.,
                lagged_upper_tail_tau_u: 0.5,
                pit_discrepancy_forcing_delta: 0.5,
                forcing_sensitivity_alpha: -1.,
            },
        )
    };
    let sym = run(-0.5, -0.5);
    assert_eq!(
        sym.dynamic_lower_tail_dependence_tau_l,
        sym.dynamic_upper_tail_dependence_tau_u
    );
    assert_eq!(sym.symmetrized_tail_asymmetry_wedge, 0.);
    close(
        sym.joe_clayton_lower_exponent_gamma,
        std::f64::consts::LN_2 / (1. + (-1_f64).exp().ln_1p()),
        1e-15,
    );

    // Large positive index avoids -inf gamma from ln(1.0) = 0.
    let hi = run(40., 40.);
    close(
        hi.joe_clayton_lower_exponent_gamma,
        std::f64::consts::LN_2 / (-39.5_f64).exp().ln_1p(),
        1e2,
    );
    assert!(
        hi.joe_clayton_lower_exponent_gamma.is_finite() && hi.joe_clayton_lower_exponent_gamma > 0.
    );

    // Large negative index avoids 0 gamma from ln(0.0) = -inf.
    let lo = run(-750., -750.);
    close(
        lo.joe_clayton_lower_exponent_gamma,
        std::f64::consts::LN_2 / 750.5,
        1e-16,
    );

    // Saturated tails preserve the exact exponential-difference asymmetry wedge.
    let diff = run(40.5, 41.5);
    let expected_wedge = -((-40_f64).exp() / (1. + (-40_f64).exp())) * (1. - (-1_f64).exp());
    close(
        diff.symmetrized_tail_asymmetry_wedge / expected_wedge,
        1.,
        1e-14,
    );
}

#[test]
fn quantilogram_gkx_and_bai_ng_enforce_exact_definitions() {
    // Quantilogram across (0, 1) including alpha = 0.001, 0.5, 0.9 and gamma in {0, 1}.
    for alpha in [0.001_f64, 0.5, 0.9] {
        let ind = evaluate_linton_whang_quantilogram_directional_predictability(
            &LintonWhangQuantilogramSpec {
                quantile_alpha: alpha,
                joint_tail_hit_rate: alpha * alpha,
                lag_decay_rate: 0.4,
                sample_size_t: 100.,
                portmanteau_lag_count: 10.,
            },
        );
        close(ind.first_lag_quantilogram, 0., 1e-15);
        close(ind.box_pierce_quantilogram_q_stat, 0., 1e-15);
    }
    for (gam, expected_q) in [(0., 100. / 81.), (1., 1000. / 81.)] {
        let r = evaluate_linton_whang_quantilogram_directional_predictability(
            &LintonWhangQuantilogramSpec {
                quantile_alpha: 0.1,
                joint_tail_hit_rate: 0.,
                lag_decay_rate: gam,
                sample_size_t: 100.,
                portmanteau_lag_count: 10.,
            },
        );
        close(r.first_lag_quantilogram, -1. / 9., 1e-15);
        close(r.box_pierce_quantilogram_q_stat, expected_q, 1e-13);
    }

    // Gu-Kelly-Xiu Eq. 19 pooled R^2_OOS against zero forecast.
    let gkx_null = evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(
        &GuKellyXiuPredictiveOosR2InteractionSpec {
            momentum_signal_z_mom: 0.,
            value_signal_z_val: 0.,
            macro_equity_premium_spread_x_m: 0.03,
            linear_feature_weight_w1: 0.42,
            nonlinear_interaction_weight_w12: 0.35,
            l2_ridge_penalization_lambda: 0.15,
            realized_excess_return_r_next: 0.02,
            cross_sectional_return_dispersion_s2: 0.0004,
        },
    );
    assert_eq!(gkx_null.out_of_sample_predictive_r2, 0.);
    assert_eq!(gkx_null.marginal_interaction_r2_gain, 0.);

    // Pooled contributions over two observations sum to exact 1 - sum(r - g)^2 / sum(r^2).
    let (r1, r2) = (0.02_f64, -0.01_f64);
    let s_tot = r1 * r1 + r2 * r2;
    let obs1 = evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(
        &GuKellyXiuPredictiveOosR2InteractionSpec {
            momentum_signal_z_mom: 0.75,
            value_signal_z_val: 0.55,
            macro_equity_premium_spread_x_m: 0.028,
            linear_feature_weight_w1: 0.42,
            nonlinear_interaction_weight_w12: 0.35,
            l2_ridge_penalization_lambda: 0.15,
            realized_excess_return_r_next: r1,
            cross_sectional_return_dispersion_s2: s_tot,
        },
    );
    let obs2 = evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(
        &GuKellyXiuPredictiveOosR2InteractionSpec {
            momentum_signal_z_mom: -0.40,
            value_signal_z_val: 0.20,
            macro_equity_premium_spread_x_m: 0.028,
            linear_feature_weight_w1: 0.42,
            nonlinear_interaction_weight_w12: 0.35,
            l2_ridge_penalization_lambda: 0.15,
            realized_excess_return_r_next: r2,
            cross_sectional_return_dispersion_s2: s_tot,
        },
    );
    let pooled_expected = 1.
        - ((r1 - obs1.nonlinear_interaction_return_forecast).powi(2)
            + (r2 - obs2.nonlinear_interaction_return_forecast).powi(2))
            / s_tot;
    close(
        obs1.out_of_sample_predictive_r2 + obs2.out_of_sample_predictive_r2,
        pooled_expected,
        1e-15,
    );

    // Bai-Ng (2002) exact min(N, T) penalty, k = 0 handling, and NaN PC_p2 for k > 0.
    let bn0 =
        evaluate_bai_ng_approximate_factor_icp2_diffusion_index(&BaiNgApproximateFactorIcp2Spec {
            cross_section_dimension_n: 100.,
            time_series_dimension_t: 100.,
            candidate_factor_count_k: 0.,
            total_panel_variance_sigma_x2: 1.5,
            explained_variance_fraction_r2_k: 0.,
            diffusion_forecast_beta_f: 0.35,
            factor_shock_signal_s_f: 1.4,
        });
    assert_eq!(bn0.bai_ng_complexity_penalty, 0.);
    close(bn0.bai_ng_ic_p2_criterion, 1.5_f64.ln(), 1e-15);
    assert_eq!(bn0.bai_ng_pc_p2_criterion, 1.5);
    assert_eq!(bn0.attenuated_diffusion_index_forecast, 0.);

    let bn4 =
        evaluate_bai_ng_approximate_factor_icp2_diffusion_index(&BaiNgApproximateFactorIcp2Spec {
            cross_section_dimension_n: 100.,
            time_series_dimension_t: 100.,
            candidate_factor_count_k: 4.,
            total_panel_variance_sigma_x2: 1.,
            explained_variance_fraction_r2_k: 0.58,
            diffusion_forecast_beta_f: 0.35,
            factor_shock_signal_s_f: 1.4,
        });
    let expected_pen = 4. * (1. / 100. + 1. / 100.) * 100_f64.ln();
    close(bn4.bai_ng_complexity_penalty, expected_pen, 1e-15);
    close(
        bn4.bai_ng_ic_p2_criterion,
        0.42_f64.ln() + expected_pen,
        1e-15,
    );
    assert!(bn4.bai_ng_pc_p2_criterion.is_nan());
    assert!(bn4.attenuated_diffusion_index_forecast.is_finite());
}

fn wald_at_fixed_peak(variance: f64, trim: f64) -> AndrewsPlobergerStructuralBreakAnalytics<D> {
    let c = D::from_value;
    evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test(
        &AndrewsPlobergerStructuralBreakSpec {
            sample_size_t_obs: c(1000.),
            pre_break_slope_beta1: c(0.),
            post_break_slope_beta2: c(0.5625),
            break_profile_dispersion_delta: c(-1.),
            residual_variance_sigma2: c(variance),
            regressor_second_moment_q_xx: c(1.),
            trimming_fraction_pi0: D::variable(trim, 0),
        },
    )
}

#[test]
fn wald_resolves_a_stationary_maximum_at_the_trim() {
    // q* = −b/(3δ) = 3/16 coincides with the left endpoint's q.
    // High-precision integration on [1/4,1/2], subtracting the peak before exponentiation.
    for (variance, expected, tolerance) in [
        (1e-5, 1_318_352.758_616_454_7, 1e-9),
        (1e-8, 1_318_359_364.928_729_8, 1e-6),
    ] {
        let r = wald_at_fixed_peak(variance, 0.25);
        let exp_w = r.exponential_wald_statistic_exp_w;
        let half_peak = r.supremum_wald_statistic_sup_w.val / 2.;
        close(exp_w.val, expected, tolerance);
        assert!(r.average_wald_statistic_ave_w.val * 0.5 <= exp_w.val && exp_w.val <= half_peak);
        // Differentiate the normalized integral by its lower limit.
        let derivative = (1. - (half_peak - expected).exp()) / 0.25;
        close(exp_w.d1[0] / derivative, 1., tolerance * 2.);
    }
}

#[test]
fn wald_interior_peak_keeps_the_trim_derivatives_of_the_normalization() {
    for variance in [1e-8, 1e-18] {
        let stat = wald_at_fixed_peak(variance, 0.15).exponential_wald_statistic_exp_w;
        assert!(stat.all_lanes_finite());
        // The peak is at p=1/4. The boundary contribution at p=0.15
        // is exponentially negligible, leaving only −log(1/2−trim).
        close(stat.d1[0], 1. / 0.35, 1e-12);
        close(stat.d2[0][0], 1. / 0.35_f64.powi(2), 1e-11);
    }
}

#[test]
fn wald_is_invariant_to_the_response_unit() {
    let c = D::from_value;
    let run = |unit| {
        evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test(
            &AndrewsPlobergerStructuralBreakSpec {
                sample_size_t_obs: c(120.),
                pre_break_slope_beta1: c(0.45 * unit),
                post_break_slope_beta2: D::variable(0.72, 0) * unit,
                break_profile_dispersion_delta: c(0.14 * unit),
                residual_variance_sigma2: c(0.55 * unit * unit),
                regressor_second_moment_q_xx: c(1.15),
                trimming_fraction_pi0: c(0.15),
            },
        )
    };
    let reference = run(1.);
    for unit in [1e-154, 1e154] {
        let r = run(unit);
        for (now, base) in [
            (
                r.exponential_wald_statistic_exp_w,
                reference.exponential_wald_statistic_exp_w,
            ),
            (
                r.average_wald_statistic_ave_w,
                reference.average_wald_statistic_ave_w,
            ),
            (
                r.supremum_wald_statistic_sup_w,
                reference.supremum_wald_statistic_sup_w,
            ),
        ] {
            close(now.val / base.val, 1., 2e-14);
            close(now.d1[0] / base.d1[0], 1., 2e-14);
            close(now.d2[0][0] / base.d2[0][0], 1., 2e-14);
        }
    }
}

#[test]
fn wald_only_reports_a_critical_value_for_the_calibrated_trim() {
    let run = |trim| {
        evaluate_andrews_ploberger_hansen_sup_exp_ave_wald_structural_break_test(
            &AndrewsPlobergerStructuralBreakSpec {
                sample_size_t_obs: 120.,
                pre_break_slope_beta1: 0.45,
                post_break_slope_beta2: 0.72,
                break_profile_dispersion_delta: 0.14,
                residual_variance_sigma2: 0.55,
                regressor_second_moment_q_xx: 1.15,
                trimming_fraction_pi0: trim,
            },
        )
    };
    let alt = run(0.25);
    assert!(alt.exponential_wald_statistic_exp_w.is_finite());
    assert!(alt.hansen_exp_wald_5pct_excess.is_nan());
    let bad = run(f64::NAN);
    assert!(bad.exponential_wald_statistic_exp_w.is_nan());
}

fn spa_at(mean: f64, variance: f64, rho: f64) -> f64 {
    evaluate_hansen_white_superior_predictive_ability_test(
        &HansenWhiteSuperiorPredictiveAbilitySpec {
            model_1_mean_loss_reduction_d1: mean,
            model_2_mean_loss_reduction_d2: 0.,
            model_1_hac_variance_w1: variance,
            model_2_hac_variance_w2: 1.,
            cross_model_correlation_rho12: rho,
            out_of_sample_observations_n: 100.,
        },
    )
    .hansen_spa_adjusted_p_value
}

#[test]
fn spa_distinguishes_a_positive_underflowed_statistic_from_no_improvement() {
    // P(max(Z1,Z2)>0) = 3/4 − asin(rho)/(2π) for the centered bivariate normal.
    for rho in [-1_f64, -0.5, 0., 0.5, 1.] {
        close(
            spa_at(1e-260, 1e160, rho),
            0.75 - rho.asin() / std::f64::consts::TAU,
            2e-15,
        );
        assert_eq!(spa_at(0., 1., rho), 1.);
    }
}

#[test]
fn spa_sums_both_extreme_tails_before_rounding() {
    // At z=38.5 two independent Gaussian upper tails total 2.81636e-324.
    assert_eq!(spa_at(3.85, 1., 0.), f64::from_bits(1));
    assert_eq!(spa_at(3.85, 1., -1.), f64::from_bits(1));
    assert_eq!(spa_at(3.85, 1., 1.), 0.);
}

#[test]
fn btz_observed_gap_does_not_identify_a_latent_state_or_a_slope() {
    for iv in [0.012, 0.024, 0.042] {
        let c = D::from_value;
        let r = evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability(
            &BollerslevTauchenZhouVarianceRiskPremiumSpec {
                model_free_implied_variance_iv: D::variable(iv, 0),
                high_frequency_realized_variance_rv: c(0.024),
                variance_persistence_rho_v: c(0.62),
                vol_of_vol_persistence_rho_q: c(0.82),
                vol_of_vol_shock_variance_varphi: c(0.18),
                consumption_volatility_sensitivity_a_q: c(2.40),
                recursive_risk_aversion_gamma: c(6.5),
                forecast_horizon_quarters_h: c(2.),
            },
        );
        assert_eq!(r.variance_risk_premium_vrp.val, iv - 0.024);
        assert_eq!(r.variance_risk_premium_vrp.d1[0], 1.);
        assert!(r.implied_vol_of_vol_state_q.val.is_nan());
        assert!(r.multi_horizon_predictability_beta_h.val.is_nan());
        assert!(r.predicted_annualized_excess_return.val.is_nan());
    }
}

#[test]
fn patton_losses_exclude_unidentified_power_and_proxy_distortion() {
    let run = |y, h1, h2| {
        evaluate_patton_imperfect_proxy_robust_volatility_loss(&PattonRobustVolatilityLossSpec {
            realized_variance_proxy: y,
            candidate_forecast_h1: h1,
            benchmark_forecast_h2: h2,
            patton_b_shape_parameter: -1.,
            proxy_noise_variance_ratio: 0.35,
        })
    };
    let tied = run(1., 1., 1.);
    assert_eq!(tied.qlike_loss_differential_advantage, 0.);
    assert!(tied.qlike_over_mse_power_efficiency_ratio.is_nan());
    for candidate in [0.028f64, 0.036] {
        let r = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(
            &PattonVolatilityForecastRobustLossSpec {
                true_conditional_variance: 0.036,
                candidate_variance_forecast: candidate,
                proxy_multiplicative_noise_variance: 0.14,
                patton_family_parameter_b: -1.2,
                tail_outlier_weight: 0.45,
            },
        );
        let ratio = 0.036 / candidate;
        let expected = ratio - 1. - ratio.ln() + (0.036 - candidate).powi(2) * 1e4;
        close(r.patton_bregman_composite_loss, expected, 2e-15);
        assert!(r.non_robust_proxy_ranking_bias.is_nan());
    }
}

#[test]
fn patton_qlike_differential_preserves_cancellation_and_the_zero_proxy_limit() {
    let c = D::from_value;
    let run = |y, h1, h2| {
        evaluate_patton_imperfect_proxy_robust_volatility_loss(&PattonRobustVolatilityLossSpec {
            realized_variance_proxy: D::variable(y, 0),
            candidate_forecast_h1: c(h1),
            benchmark_forecast_h2: c(h2),
            patton_b_shape_parameter: c(-1.),
            proxy_noise_variance_ratio: c(0.35),
        })
    };
    let zero = run(0., 1., 2.);
    assert_eq!(zero.qlike_robust_loss_h1.val, f64::INFINITY);
    assert_eq!(zero.patton_b_family_loss_h1.val, 1.);
    for (y, h1, h2) in [
        (0., 1., 2.),
        (142., 128., 165.),
        (1., 1e18, 1e18_f64.next_up()),
        (1., 1e-18, 1e-18_f64.next_up()),
    ] {
        let slope = ((h1 - h2) / h2) / h1;
        let expected = ((h2 - h1) / h1).ln_1p() + slope * y;
        let r = run(y, h1, h2).qlike_loss_differential_advantage;
        close(r.val / expected, 1., 2e-13);
        close(r.d1[0] / slope, 1., 2e-14);
        assert_eq!(r.d2[0][0], 0.);
        close(
            run(y, h2, h1).qlike_loss_differential_advantage.val / expected,
            -1.,
            2e-13,
        );
    }
    let tiny = run(1e-250, 1e180, 1e181);
    close(tiny.qlike_robust_loss_h1.val, 430. * 10f64.ln() - 1., 1e-12);
}

#[test]
fn patton_zero_proxy_keeps_mse_risk_and_invalid_variances_fail() {
    let c = D::from_value;
    let r =
        evaluate_patton_imperfect_proxy_robust_volatility_loss(&PattonRobustVolatilityLossSpec {
            realized_variance_proxy: D::variable(0., 0),
            candidate_forecast_h1: c(2.),
            benchmark_forecast_h2: c(1.),
            patton_b_shape_parameter: c(0.),
            proxy_noise_variance_ratio: c(0.1),
        });
    let loss = r.patton_b_family_loss_h1;
    assert_eq!((loss.val, loss.d1[0], loss.d2[0][0]), (0.5, -0.5, 0.25));
    for (h, f) in [(-0.2, 0.2), (0.2, 0.), (0.2, -0.2), (f64::INFINITY, 0.2)] {
        let r = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(
            &PattonVolatilityForecastRobustLossSpec {
                true_conditional_variance: h,
                candidate_variance_forecast: f,
                proxy_multiplicative_noise_variance: 0.2,
                patton_family_parameter_b: -1.2,
                tail_outlier_weight: 1.,
            },
        );
        assert!(r.qlike_robust_loss.is_nan() && r.mse_robust_loss_scaled.is_nan());
        assert!(r.patton_bregman_composite_loss.is_nan());
    }
}
