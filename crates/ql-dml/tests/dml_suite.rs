use ql_dml::*;
#[test]
fn pca_and_regression() {
    let states = (0..20)
        .map(|i| vec![i as f64, (i as f64) * 2.])
        .collect::<Vec<_>>();
    let p = fit_classical_pca(&states);
    assert!(p.eigenvalues[0] > p.eigenvalues[1]);
    let d = states.iter().map(|x| vec![-x[0], x[1]]).collect::<Vec<_>>();
    let q = fit_differential_pca_non_central(&d);
    assert!(q.explained_ratio(1) > 0.99);
    let y = states
        .iter()
        .map(|x| x[0] * x[0] + x[1])
        .collect::<Vec<_>>();
    let r = DiffPolynomialRegressor::fit(&states, &y, &d, 2, 0., 1e-8);
    assert!((r.predict_value(&[2., 4.]) - 8.).abs() < 1.);
}

#[test]
fn pca_covariance_is_translation_invariant_even_between_adjacent_floats() {
    let fit = |x: f64, center| try_fit_pca(&[vec![x], vec![x + 2.]], center).unwrap();
    assert_eq!(fit(1e16, true).eigenvalues, fit(0., true).eigenvalues);
    let second_moment = fit(1., false);
    assert_eq!(second_moment.mean, [0.]);
    assert!((second_moment.eigenvalues[0] - 5.).abs() < 1e-14);
}

#[test]
fn pca_mean_retains_small_offsets_between_opposite_observations() {
    for (large, small) in [(1e16, 1.), (1e12, 0.01), (1e150, 1e-200)] {
        let mut rows = [vec![large], vec![-large], vec![small]];
        for _ in 0..3 {
            let pca = try_fit_pca(&rows, true).unwrap();
            assert_eq!(pca.mean, [small / 3.]);
            assert!((pca.eigenvalues[0] / (large * large) - 2. / 3.).abs() < 1e-14);
            rows.rotate_left(1);
        }
    }
}

#[test]
fn pca_preserves_variation_across_extreme_feature_scales() {
    let pca = fit_classical_pca(&[vec![1e308, -1.0], vec![1e308, 1.0]]);
    assert_eq!(pca.mean, [1e308, 0.0]);
    assert_eq!(pca.eigenvalues, [1.0, 0.0]);
    assert_eq!(pca.eigenvectors[1][0].abs(), 1.0);

    // The feature levels cannot be squared, but their centered variations can.
    let x = 1e155;
    let y = 1.00001e155;
    let pca = fit_classical_pca(&[vec![x, -2.0 * x], vec![y, -2.0 * y]]);
    let expected = 5.0 * ((y - x) * 0.5).powi(2);
    assert!((pca.eigenvalues[0] / expected - 1.0).abs() < 1e-13);
    let alignment = (pca.eigenvectors[0][0] - 2.0 * pca.eigenvectors[1][0]) / 5.0_f64.sqrt();
    assert!((alignment.abs() - 1.0).abs() < 1e-14);

    let pca = fit_differential_pca_non_central(&[vec![1e154, 1e154], vec![1e154, -1e154]]);
    assert_eq!(pca.explained_ratio(1), 0.5);
    assert_eq!(pca.explained_ratio(2), 1.0);
}

#[test]
fn pca_reports_invalid_samples_and_unrepresentable_covariances() {
    for rows in [
        vec![],
        vec![vec![0.0], vec![]],
        vec![vec![f64::NAN]],
        vec![vec![-1e200], vec![1e200]],
        vec![vec![-1e-200], vec![1e-200]],
    ] {
        assert!(matches!(
            try_fit_pca(&rows, true),
            Err(DmlError::InvalidInput(_))
        ));
    }
}

#[test]
fn differential_pca_finds_spread_risk_axis() {
    let states = (0..512)
        .map(|i| {
            let z = (i as f64 - 255.5) / 50.0;
            vec![z + 0.01 * (i as f64).sin(), z + 0.01 * (i as f64).cos()]
        })
        .collect::<Vec<_>>();
    let classical = fit_classical_pca(&states);
    let differentials = (0..512)
        .map(|i| {
            let scale = 0.5 + 0.1 * (i as f64).sin().abs();
            vec![-scale, scale]
        })
        .collect::<Vec<_>>();
    let differential = fit_differential_pca_non_central(&differentials);
    let common = [1.0 / 2.0_f64.sqrt(), 1.0 / 2.0_f64.sqrt()];
    let spread = [-1.0 / 2.0_f64.sqrt(), 1.0 / 2.0_f64.sqrt()];
    let common_alignment = (0..2)
        .map(|i| classical.eigenvectors[i][0] * common[i])
        .sum::<f64>()
        .abs();
    let spread_alignment = (0..2)
        .map(|i| differential.eigenvectors[i][0] * spread[i])
        .sum::<f64>()
        .abs();
    assert!(common_alignment > 0.999);
    assert!(spread_alignment > 0.999);
}

#[test]
fn checked_differential_pca_rejects_nonfinite_pricing_metrics() {
    let spec = HugeSavineDifferentialPcaSpec {
        state_samples: vec![vec![2.]],
        payoff_samples: vec![1e300],
        aad_gradient_samples: vec![vec![1.]],
        twin_fd_gradient_samples: vec![vec![1.]],
        retained_rank: 1,
        ridge_regularization: 0.01,
    };
    assert!(try_evaluate_huge_savine_differential_pca_and_twin_dml(&spec).is_err());
}

#[test]
fn differential_pca_clamps_ragged_rows() {
    let spec = HugeSavineDifferentialPcaSpec {
        state_samples: vec![vec![1.0, 2.0], vec![2.0]],
        payoff_samples: vec![1.0, 2.0],
        aad_gradient_samples: vec![vec![0.5, 0.25], vec![0.75]],
        twin_fd_gradient_samples: vec![vec![0.4, 0.2], vec![0.6]],
        retained_rank: 1,
        ridge_regularization: 1e-8,
    };
    let report = evaluate_huge_savine_differential_pca_and_twin_dml(&spec);
    assert_eq!(report.diff_pca_eigenvalues.len(), 1);
    assert!(report.diff_pca_projected_pricing_rmse.is_finite());
}

#[test]
fn econometrics_2sls_clamps_ragged_observations() {
    let spec = WooldridgeGreene2slsDidSpec {
        endogenous_x: vec![1.0, 2.0, 99.0],
        instrument_z: vec![0.5, 1.0],
        outcome_y: vec![2.0, 4.0],
        treated_pre_mean: 1.0,
        treated_post_mean: 2.0,
        control_pre_mean: 1.0,
        control_post_mean: 1.5,
    };
    let report = evaluate_wooldridge_greene_2sls_iv_and_did(&spec);
    assert!(report.ols_slope_beta.is_finite());
    assert!(report.two_stage_ls_iv_beta.is_finite());
}

#[test]
fn cholesky_ad_matches_fd() {
    let c = vec![vec![1., 0.3], vec![0.3, 1.]];
    let l = cholesky_lower(&c).unwrap();
    let mut lb = vec![vec![0.; 2]; 2];
    lb[1][0] = 1.;
    lb[0][1] = f64::NAN; // The upper triangle carries no input adjoints.
    let a = cholesky_adjoint(&c, &lb).unwrap();
    let h = 1e-5;
    let mut up = c.clone();
    let mut dn = c.clone();
    up[1][0] += h;
    up[0][1] += h;
    dn[1][0] -= h;
    dn[0][1] -= h;
    let lp = cholesky_lower(&up).unwrap();
    let lm = cholesky_lower(&dn).unwrap();
    let fd = (lp[1][0] - lm[1][0]) / (2. * h);
    assert!((fd - a[1][0]).abs() < 1e-5);
    assert!(l[0][0] > 0.);
}
#[test]
fn cholesky_rejects_nonfinite_pullbacks_before_zeroing_the_diagonal() {
    for seed in [f64::NAN, f64::MAX] {
        let c = [vec![1., 0.99], vec![0.99, 1.]];
        let adj = [vec![0., 0.], vec![0., seed]];
        assert!(cholesky_adjoint_typed(&c, &adj).is_err());
        assert!(cholesky_corr_cega_adjoint_typed(&c, &adj).is_err());
    }
}

fn basket_report(
    rho: f64,
    paths: usize,
    bins: usize,
    unit: f64,
) -> Result<BasketCorrelationRiskReport, String> {
    price_correlated_basket_call_aad(
        &[100. * unit; 2],
        &[0.2, 0.2],
        &[0.5, 0.5],
        &[vec![1., rho], vec![rho, 1.]],
        0.02,
        1.,
        100. * unit,
        paths,
        bins,
        1e-6 * unit,
        3,
    )
}

#[test]
fn basket_corr_report() {
    let report = |rho| basket_report(rho, 2048, 8, 1.).unwrap();
    let r = report(0.2);
    assert!(r.price > 0. && r.spot_deltas.len() == 2);
    assert!(r.corr_stderr[0][1] > 0.0);
    let h = 1e-4;
    let pu = report(0.2 + h).price;
    let pd = report(0.2 - h).price;
    assert!((r.corr_sensitivities[0][1] - (pu - pd) / (2. * h)).abs() < 1e-5);
}

#[test]
fn basket_corr_error_uses_only_nonempty_bins() {
    assert!(basket_report(0.25, 0, 1, 1.).is_err());
    assert!(basket_report(0.25, 5, 0, 1.).is_err());
    let run = |paths, bins| basket_report(0.25, paths, bins, 1.).unwrap();
    assert_eq!(run(5, 1).corr_stderr[0][1], 0.);
    let r = run(5, 3);
    assert_eq!(r, run(5, 4));
    assert_eq!(run(5, 5), run(5, usize::MAX));

    // Reconstruct the three bin means from prefixes of the seeded path stream.
    let prefix = |n| run(n, 1).corr_sensitivities[0][1];
    let (a, m4, mean) = (prefix(2), prefix(4), prefix(5));
    let b = 2. * m4 - a;
    let c = 5. * mean - 4. * m4;
    let ssq = 2. * (a - mean).powi(2) + 2. * (b - mean).powi(2) + (c - mean).powi(2);
    assert!((r.corr_stderr[0][1] - (ssq / (5. * 2.)).sqrt()).abs() < 1e-13);
    assert!(basket_report(0.25, usize::MAX, usize::MAX, 1.).is_err());
}

#[test]
fn basket_corr_price_and_risk_scale_with_currency() {
    let run = |unit| basket_report(0.25, 5, 3, unit).unwrap();
    let base = run(1.);
    for unit in [2.0_f64.powi(-600), 2.0_f64.powi(600)] {
        let r = run(unit);
        assert!((r.price / unit - base.price).abs() < 1e-13);
        assert!((r.spot_deltas[0] - base.spot_deltas[0]).abs() < 1e-13);
        assert!((r.corr_sensitivities[0][1] / unit - base.corr_sensitivities[0][1]).abs() < 1e-13);
        assert!((r.corr_stderr[0][1] / unit - base.corr_stderr[0][1]).abs() < 1e-13);
    }
}

#[test]
fn kernel_ridge_full_report_and_ad_characterization() {
    use ql_ad::{Dual2, Real, TapeScope};
    fn fields<T: Real>(r: HastieKernelRidgeLoocvReport<T>) -> Vec<T> {
        r.dual_weights_alpha
            .into_iter()
            .chain(r.fitted_values)
            .chain(r.hat_matrix_leverages)
            .chain([
                r.effective_degrees_of_freedom,
                r.in_sample_mse,
                r.loocv_shortcut_mse,
                r.loocv_bruteforce_mse,
                r.loocv_shortcut_identity_error,
                r.gcv_score,
            ])
            .collect()
    }
    for x in [[-1.0, -0.2, 0.4, 1.5], [0.2; 4], [0.0, 1e-10, 2e-10, 0.5]] {
        for (ell, ridge) in [(0.7, 0.1), (0.02, 0.001), (10.0, 2.0)] {
            let spec = HastieKernelRidgeLoocvSpec {
                feature_x: x,
                target_y: [0.2, -0.1, 0.8, 1.0],
                rbf_bandwidth_ell: ell,
                ridge_penalty_lambda: ridge,
            };
            let report = evaluate_hastie_kernel_ridge_and_exact_loocv(&spec);
            assert!((report.loocv_shortcut_mse - report.loocv_bruteforce_mse).abs() < 1e-9);
            assert!(report.loocv_shortcut_identity_error < 1e-9);
            assert_eq!(
                report.effective_degrees_of_freedom,
                report.hat_matrix_leverages.iter().sum::<f64>()
            );
            let ad_spec = HastieKernelRidgeLoocvSpec {
                feature_x: x.map(Dual2::<1>::from_f64),
                target_y: spec.target_y.map(Dual2::from_f64),
                rbf_bandwidth_ell: Dual2::from_f64(ell),
                ridge_penalty_lambda: Dual2::variable(ridge, 0),
            };
            let ad = fields(evaluate_hastie_kernel_ridge_and_exact_loocv(&ad_spec));
            let h = 1e-6;
            let up = fields(evaluate_hastie_kernel_ridge_and_exact_loocv(
                &HastieKernelRidgeLoocvSpec {
                    ridge_penalty_lambda: ridge + h,
                    ..spec
                },
            ));
            let dn = fields(evaluate_hastie_kernel_ridge_and_exact_loocv(
                &HastieKernelRidgeLoocvSpec {
                    ridge_penalty_lambda: ridge - h,
                    ..spec
                },
            ));
            let _guard = TapeScope::guard();
            let variable = TapeScope::with_active(|t| t.variable(ridge));
            let reverse = fields(evaluate_hastie_kernel_ridge_and_exact_loocv(
                &HastieKernelRidgeLoocvSpec {
                    feature_x: x.map(ql_ad::TapeVar::from_f64),
                    target_y: spec.target_y.map(ql_ad::TapeVar::from_f64),
                    rbf_bandwidth_ell: ql_ad::TapeVar::from_f64(ell),
                    ridge_penalty_lambda: variable,
                },
            ));
            for (i, base) in fields(report).into_iter().enumerate() {
                assert!(base.is_finite());
                assert!((ad[i].val - base).abs() < 1e-10);
                // Identity residual is at roundoff and has no useful FD oracle.
                if i != 16 {
                    let fd = (up[i] - dn[i]) / (2.0 * h);
                    assert!(
                        (ad[i].d1[0] - fd).abs() < 2e-3 * (1.0 + fd.abs()),
                        "field {i}"
                    );
                    let gradient = TapeScope::gradient_from(reverse[i]).gradient(variable);
                    assert!(
                        (gradient - ad[i].d1[0]).abs() < 1e-7 * (1.0 + gradient.abs()),
                        "field {i}"
                    );
                }
            }
        }
    }
    for (ell, ridge) in [
        (1.0, 0.0),
        (0.0, 0.1),
        (f64::NAN, 0.1),
        (1.0, f64::INFINITY),
    ] {
        let r = evaluate_hastie_kernel_ridge_and_exact_loocv(&HastieKernelRidgeLoocvSpec {
            feature_x: [0.0; 4],
            target_y: [1.0; 4],
            rbf_bandwidth_ell: ell,
            ridge_penalty_lambda: ridge,
        });
        if ridge.is_infinite() {
            assert!(fields(r).iter().all(|v| v.is_finite()));
            assert_eq!(r.dual_weights_alpha, [0.0; 4]);
            assert_eq!(r.gcv_score, 1.0);
        } else {
            assert!(fields(r).iter().all(|v| v.is_nan()));
        }
    }
}

#[test]
fn cholesky_symmetrization_preserves_large_covariances() {
    let c = [vec![1.7e308, 1e308], vec![1e308, 1.7e308]];
    let l = cholesky_lower_generic_typed(&c).unwrap();
    assert!((l[0][0] * l[1][0] / c[1][0] - 1.).abs() < 1e-14);
}

#[test]
fn cholesky_symmetry_uses_pairwise_correlation_scale() {
    let tiny = [vec![1e-24, 1e-13], vec![-1e-13, 1e-24]];
    assert!(cholesky_lower_generic_typed(&tiny).is_err());
    let mixed = [vec![1e30, 0., 0.], vec![0., 1., 0.1], vec![0., -0.1, 1.]];
    assert!(cholesky_lower_generic_typed(&mixed).is_err());
}

#[test]
fn cholesky_symmetrization_preserves_extreme_tangents() {
    use ql_ad::Dual;

    let one = Dual::from_value(1.);
    for seed in [1e308, f64::from_bits(1)] {
        let x = Dual {
            val: 0.1,
            d: [seed],
        };
        let l = cholesky_lower_generic_typed(&[vec![one, x], vec![x, one]]).unwrap();
        assert_eq!(l[1][0].d, [seed]);
        let expected = -0.1 * seed / 0.99_f64.sqrt();
        assert!((l[1][1].d[0] - expected).abs() <= 1e-14 * expected.abs());
    }
}

#[test]
fn tiny_spd_cholesky_preserves_scale_and_poisoned_lane_errors() {
    use ql_ad::Dual2;
    use ql_dml::cholesky_lower_generic;
    let a = Dual2::<1> {
        val: 1e-200,
        d1: [1e-200],
        d2: [[0.0]],
    };
    let l = cholesky_lower_generic(&[vec![a]]).unwrap()[0][0];
    assert!((l.val / 1e-100 - 1.0).abs() < 1e-15);
    assert!((l.d1[0] / 1e-100 - 0.5).abs() < 1e-15);
    assert!((l.d2[0][0] / 1e-100 + 0.25).abs() < 1e-15);
    let bad = Dual2::<1> {
        d1: [f64::NAN],
        ..a
    };
    assert!(cholesky_lower_generic(&[vec![bad]]).is_err());
}

#[test]
fn mlmc_pathwise_vega_is_the_derivative_of_local_vol_paths() {
    use ql_ad::Dual2;
    use ql_dml::{GilesCapriottiMultilevelMcAadSpec, evaluate_giles_capriotti_multilevel_mc_aad};
    type D = Dual2<1>;
    let c = D::from_value;
    for skew in [0.0, 0.7] {
        let s = GilesCapriottiMultilevelMcAadSpec {
            spot: c(100.0),
            strike: c(98.0),
            rate: c(0.03),
            volatility: D::variable(0.2, 0),
            local_vol_skew: c(skew),
            maturity: c(1.0),
            base_steps_m0: 2,
            target_rmse_epsilon: c(0.01),
        };
        let r = evaluate_giles_capriotti_multilevel_mc_aad(&s);
        assert!((r.mlmc_telescoping_vega.val - r.mlmc_telescoping_price.d1[0]).abs() < 1e-11);
        assert!((r.mlmc_telescoping_vega.d1[0] - r.mlmc_telescoping_price.d2[0][0]).abs() < 1e-10);
        assert!(r.level_coupled_variances.iter().all(|x| x.val >= 0.0));
    }
}

#[test]
fn jacobi_zero_offdiagonal_distinct_eigenvalue_curvature() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    let x = D::variable(0.0, 0);
    let gradients = vec![vec![c(2.0), x], vec![c(0.0), c(1.0)]];
    let r = evaluate_huge_savine_differential_pca_and_twin_dml(&HugeSavineDifferentialPcaSpec {
        state_samples: vec![vec![c(1.0), c(0.0)], vec![c(0.0), c(1.0)]],
        payoff_samples: vec![c(2.0), c(1.0)],
        aad_gradient_samples: gradients.clone(),
        twin_fd_gradient_samples: gradients,
        retained_rank: 1,
        ridge_regularization: c(0.01),
    });
    // Eigenvalues of [[2, x], [x, (1+x^2)/2]].
    assert!((r.diff_pca_eigenvalues[0].val - (2.0 + 1e-8)).abs() < 1e-14);
    assert!(r.diff_pca_eigenvalues[0].d1[0].abs() < 1e-14);
    assert!((r.diff_pca_eigenvalues[0].d2[0][0] - 4.0 / 3.0).abs() < 1e-12);
}

#[test]
fn iv_2sls_preserves_negative_instrument_covariance_and_ad_derivatives() {
    use ql_ad::Dual;
    let rep = evaluate_wooldridge_greene_2sls_iv_and_did(&WooldridgeGreene2slsDidSpec {
        endogenous_x: vec![2.0, 1.0, -1.0, -2.0],
        instrument_z: vec![-2.0, -1.0, 1.0, 2.0],
        outcome_y: vec![6.0, 3.0, -3.0, -6.0],
        treated_pre_mean: 1.0,
        treated_post_mean: 2.5,
        control_pre_mean: 0.5,
        control_post_mean: 1.2,
    });
    assert!((rep.first_stage_instrument_pi1 + 1.0).abs() < 1e-12);
    assert!((rep.two_stage_ls_iv_beta - 3.0).abs() < 1e-12);
    assert!(rep.hausman_endogeneity_wedge.abs() < 1e-12);

    type D = Dual<1>;
    let c = D::from_value;
    let y0 = D::variable(6.0, 0);
    let rep_d = evaluate_wooldridge_greene_2sls_iv_and_did(&WooldridgeGreene2slsDidSpec {
        endogenous_x: vec![c(2.0), c(1.0), c(-1.0), c(-2.0)],
        instrument_z: vec![c(-2.0), c(-1.0), c(1.0), c(2.0)],
        outcome_y: vec![y0, c(3.0), c(-3.0), c(-6.0)],
        treated_pre_mean: c(1.0),
        treated_post_mean: c(2.5),
        control_pre_mean: c(0.5),
        control_post_mean: c(1.2),
    });
    // d(zy / xz)/d(y0) = (z0 - mz) / xz = (-2) / (-10) = +0.2.
    assert!((rep_d.two_stage_ls_iv_beta.val - 3.0).abs() < 1e-12);
    assert!((rep_d.two_stage_ls_iv_beta.d[0] - 0.2).abs() < 1e-12);
}

#[test]
fn harq_jump_day_and_abm_r2_noise_floor_regressions() {
    let harq = evaluate_corsi_bollerslev_patton_quaedvlieg_harq_volatility(
        &CorsiBollerslevPattonQuaedvliegHarqSpec {
            intercept_beta0: 1.8e-5,
            daily_persistence_beta_d: 0.42,
            weekly_persistence_beta_w: 0.34,
            monthly_persistence_beta_m: 0.20,
            quarticity_attenuation_beta_q: -0.25,
            daily_realized_variance_rv_d: 0.0012,
            weekly_realized_variance_rv_w: 1.8e-4,
            monthly_realized_variance_rv_m: 1.5e-4,
            realized_quarticity_excess_rq: 2.5,
        },
    );
    assert!(harq.harq_attenuated_rv_forecast >= 1e-8);
    assert!(harq.annualized_harq_volatility_forecast.is_finite());
    assert!(harq.annualized_harq_volatility_forecast > 0.0);
    assert!(
        (harq.annualized_harq_volatility_forecast.powi(2)
            - 252.0 * harq.harq_attenuated_rv_forecast)
            .abs()
            < 1e-14
    );

    for delta in [0.0125, 0.02] {
        let abm = evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction(
            &AndersenBollerslevMeddahiRvForecastConfig {
                raw_mincer_zarnowitz_r_squared: 0.35,
                realized_variance_sample_variance: 0.00012,
                mean_integrated_quarticity: 0.0048,
                sampling_interval_delta: delta,
                mincer_zarnowitz_slope: 1.0,
            },
        );
        assert!(abm.latent_integrated_variance_dispersion > 0.0);
        assert!(abm.attenuation_multiplier.is_finite() && abm.attenuation_multiplier > 0.0);
        assert!(
            abm.corrected_latent_iv_r_squared.is_finite()
                && abm.corrected_latent_iv_r_squared > 0.0
        );
        assert!(
            abm.sampling_frequency_raw_r_squared
                .iter()
                .all(|x| x.is_finite() && *x > 0.0)
        );
    }
}

#[test]
fn ql_dml_fallible_kernels_rollback_active_tape_on_late_errors() {
    use ql_ad::{Real, TapeScope, TapeVar};

    let guard = TapeScope::guard_with_capacity(2048);
    let v1 = TapeScope::with_active(|t| t.input(1.0));
    let v_bad = TapeScope::with_active(|t| t.input(0.9));

    // 1. cholesky_lower_generic: 3x3 matrix with positive 2x2 leading block but negative 3rd Schur
    // complement fails at i = 2 after recording rows 0 and 1 onto the tape.
    let non_spd = vec![
        vec![v1, v_bad, v_bad],
        vec![v_bad, v1, v_bad],
        vec![v_bad, v_bad, TapeVar::from_f64(0.5)],
    ];
    let snap_chol = TapeScope::with_active(|t| t.len());
    assert!(cholesky_lower_generic(&non_spd).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_chol);
    assert!(cholesky_lower_generic_typed(&non_spd).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_chol);

    // 2. try_evaluate_dcc_garch: alpha + beta >= 1 records TapeVar addition during validation.
    let dcc_bad = DccGarchSpec {
        returns: vec![
            vec![v1, TapeVar::from_f64(-0.01)],
            vec![TapeVar::from_f64(0.02), v_bad],
        ],
        omega: vec![TapeVar::from_f64(1e-5), TapeVar::from_f64(1e-5)],
        alpha: vec![TapeVar::from_f64(0.05), TapeVar::from_f64(0.05)],
        beta: vec![TapeVar::from_f64(0.90), TapeVar::from_f64(0.90)],
        dcc_alpha: v_bad,
        dcc_beta: TapeVar::from_f64(0.25), // 0.9 + 0.25 >= 1.0!
        portfolio_weights: vec![TapeVar::from_f64(0.5), TapeVar::from_f64(0.5)],
    };
    let snap_dcc = TapeScope::with_active(|t| t.len());
    assert!(try_evaluate_dcc_garch(&dcc_bad).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_dcc);

    // 3. try_evaluate_huge_savine_differential_pca_and_twin_dml: repeated eigenvalues (isotropic 2D)
    // fail AFTER running the entire differential PCA evaluation!
    let pca_deg = HugeSavineDifferentialPcaSpec {
        state_samples: vec![
            vec![v1, TapeVar::from_f64(0.0)],
            vec![TapeVar::from_f64(0.0), v1],
            vec![-v1, TapeVar::from_f64(0.0)],
            vec![TapeVar::from_f64(0.0), -v1],
        ],
        payoff_samples: vec![v1, v1, v1, v1],
        aad_gradient_samples: vec![
            vec![v1, TapeVar::from_f64(0.0)],
            vec![TapeVar::from_f64(0.0), v1],
            vec![v1, TapeVar::from_f64(0.0)],
            vec![TapeVar::from_f64(0.0), v1],
        ],
        twin_fd_gradient_samples: vec![
            vec![v1, TapeVar::from_f64(0.0)],
            vec![TapeVar::from_f64(0.0), v1],
            vec![v1, TapeVar::from_f64(0.0)],
            vec![TapeVar::from_f64(0.0), v1],
        ],
        retained_rank: 1,
        ridge_regularization: TapeVar::from_f64(1e-4),
    };
    let snap_pca = TapeScope::with_active(|t| t.len());
    assert!(try_evaluate_huge_savine_differential_pca_and_twin_dml(&pca_deg).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_pca);

    // 4. ChebyshevTensorTrain rolls back tape on late non-finite Clenshaw evaluation.
    let mut tt_bad = ChebyshevTensorTrain::<TapeVar<f64>>::from_function(
        &[0.0],
        &[1.0],
        &ChebyshevTtConfig {
            degree: 2,
            ..Default::default()
        },
        |x| x[0],
    )
    .unwrap();
    tt_bad.cores[0][0] = TapeVar::from_f64(f64::INFINITY);
    let snap_tt = TapeScope::with_active(|t| t.len());
    assert!(tt_bad.evaluate(&[v_bad]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_tt);
    assert!(tt_bad.eval_value_delta_gamma(&[v_bad]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_tt);

    // 5. SecondOrderTwinNet & GammaDiffPolynomialRegressor rollback on overflow / non-finite output.
    let states = vec![vec![0.0], vec![0.5], vec![1.0], vec![1.5]];
    let payoffs: Vec<f64> = states.iter().map(|s| s[0] * s[0]).collect();
    let deltas: Vec<Vec<f64>> = states.iter().map(|s| vec![2.0 * s[0]]).collect();
    let gammas: Vec<Vec<Vec<f64>>> = states.iter().map(|_| vec![vec![2.0]]).collect();
    let poly = GammaDiffPolynomialRegressor::fit(
        &states,
        &payoffs,
        &deltas,
        &gammas,
        &GammaDiffPolynomialConfig {
            degree: 2,
            ..Default::default()
        },
    )
    .unwrap();
    let huge_x = TapeScope::with_active(|t| t.input(1e200));
    let snap_poly = TapeScope::with_active(|t| t.len());
    assert!(poly.predict_value_delta_gamma(&[huge_x]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_poly);

    let mut net = SecondOrderTwinNet::new(1, vec![4], SmoothActivation::Tanh, 42).unwrap();
    net.out_weights[0] = f64::INFINITY;
    let snap_net = TapeScope::with_active(|t| t.len());
    assert!(net.predict_value_delta_gamma(&[v_bad]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_net);

    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}
