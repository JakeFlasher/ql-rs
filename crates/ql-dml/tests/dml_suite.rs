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
fn basket_corr_report() {
    let c = vec![vec![1., 0.2], vec![0.2, 1.]];
    let r = price_correlated_basket_call_aad(
        &[100., 100.],
        &[0.2, 0.2],
        &[0.5, 0.5],
        &c,
        0.02,
        1.,
        100.,
        2048,
        8,
        1e-6,
        3,
    )
    .unwrap();
    assert!(r.price > 0. && r.spot_deltas.len() == 2);
    assert!(r.corr_stderr[0][1] > 0.0);
    let h = 1e-4;
    let mut up = c.clone();
    let mut dn = c.clone();
    up[0][1] += h;
    up[1][0] += h;
    dn[0][1] -= h;
    dn[1][0] -= h;
    let pu = price_correlated_basket_call_aad(
        &[100., 100.],
        &[0.2, 0.2],
        &[0.5, 0.5],
        &up,
        0.02,
        1.,
        100.,
        2048,
        8,
        1e-6,
        3,
    )
    .unwrap()
    .price;
    let pd = price_correlated_basket_call_aad(
        &[100., 100.],
        &[0.2, 0.2],
        &[0.5, 0.5],
        &dn,
        0.02,
        1.,
        100.,
        2048,
        8,
        1e-6,
        3,
    )
    .unwrap()
    .price;
    assert!((r.corr_sensitivities[0][1] - (pu - pd) / (2. * h)).abs() < 1e-5);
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
fn w16_tiny_spd_cholesky_preserves_scale_and_poisoned_lane_errors() {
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
fn w16_mlmc_pathwise_vega_is_the_derivative_of_local_vol_paths() {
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
fn w16_jacobi_zero_offdiagonal_distinct_eigenvalue_curvature() {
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
