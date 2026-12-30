use ql_ad::{Dual2, Real, TapeScope};
use ql_portfolio::*;

fn close(x: f64, expected: f64) {
    assert!(
        (x - expected).abs() <= 2e-13 * expected.abs().max(1.),
        "{x} vs {expected}"
    );
}

fn cov(scale: f64) -> Vec<Vec<f64>> {
    vec![vec![scale, 0.2 * scale], vec![0.2 * scale, 4. * scale]]
}

fn nco<T: Real>(covariance: Vec<Vec<T>>) -> NestedClusteredOptimizationSpec<T> {
    NestedClusteredOptimizationSpec {
        num_clusters: covariance.len(),
        covariance,
        expected_returns: None,
        risk_aversion: T::one(),
    }
}

fn pca<T: Real>(covariance: Vec<Vec<T>>) -> FactorEigenRiskParitySpec<T> {
    FactorEigenRiskParitySpec {
        factor_risk_budgets: vec![T::one(); covariance.len()],
        covariance,
    }
}

#[test]
fn indefinite_covariances_and_invalid_lanes_are_rejected_without_recording() {
    fn reject<T: Real>(c: Vec<Vec<T>>) {
        assert!(try_hierarchical_risk_parity(&c).is_err());
        assert!(
            try_schur_complementary_hrp(&SchurHrpSpec {
                covariance: c.clone(),
                gamma: T::zero()
            })
            .is_err()
        );
        assert!(try_nested_clustered_optimization_weights(&nco(c.clone())).is_err());
        assert!(try_solve_principal_component_risk_parity(&pca(c.clone())).is_err());
        assert!(marchenko_pastur_denoise_covariance(&c, 20).is_err());
    }
    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(1.));
    TapeScope::set_mark();
    let y = x * 0.9;
    let z = -y;
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = state();
    reject(vec![vec![x, y, y], vec![y, x, z], vec![y, z, x]]);
    assert_eq!(before, state());
    drop(guard);

    let mut bad = Dual2::<1>::from_value(1.);
    bad.d2[0][0] = f64::NAN;
    reject(vec![vec![bad]]);
    let r = vec![vec![bad], vec![Dual2::zero()]];
    assert!(try_oas_and_nonlinear_shrinkage_covariance(&r).is_err());
    assert!(ledoit_wolf_shrinkage(&r, ShrinkageTarget::ScaledIdentity).is_err());
    assert!(gerber_covariance_matrix(&r, 0.5, 0.01).is_err());
}

#[test]
fn nested_forecasts_and_risk_aversion_share_units_at_both_levels() {
    for num_clusters in [1, 2] {
        for g in [1., 1e-25] {
            let w = try_nested_clustered_optimization_weights(&NestedClusteredOptimizationSpec {
                covariance: cov(1.),
                expected_returns: Some(vec![g, 2. * g]),
                risk_aversion: g,
                num_clusters,
            })
            .unwrap();
            // The direction for (2, 3) is proportional to (7.4, 2.6).
            close(w[0], 0.74);
        }
    }
}

#[test]
fn risk_parity_and_cluster_optimization_respect_changes_of_units() {
    for s in [1., 1e-20, 1e20, 1e-300, 1e300] {
        let c = cov(s);
        let schur = try_schur_complementary_hrp(&SchurHrpSpec {
            covariance: c.clone(),
            gamma: 0.,
        })
        .unwrap();
        close(schur.weights[0], 0.8);
        close(schur.portfolio_variance / s, 0.864);
        let nco = try_nested_clustered_optimization_weights(&nco(c.clone())).unwrap();
        close(nco[0], 3.8 / 4.6);
        let p = try_solve_principal_component_risk_parity(&FactorEigenRiskParitySpec {
            covariance: c,
            factor_risk_budgets: vec![s, 3. * s],
        })
        .unwrap();
        let delta = 9.16_f64.sqrt();
        close(p.eigenvalues[0] / s, (5. + delta) * 0.5);
        close(p.factor_variance_shares[0], 0.25);
        close(p.factor_variance_shares[1], 0.75);
        let [a, b] = [p.weights[0], p.weights[1]];
        close(
            p.portfolio_volatility / s.sqrt(),
            (a * a + 0.4 * a * b + 4. * b * b).sqrt(),
        );
    }
    let w = try_hierarchical_risk_parity(&[vec![1e-300, 0.], vec![0., 1e300]])
        .unwrap()
        .weights;
    assert_eq!(w, vec![1., 0.]);
    let c = vec![vec![1., 1.], vec![1., 1.]];
    assert_eq!(
        try_hierarchical_risk_parity(&c).unwrap().weights,
        vec![0.5, 0.5]
    );
    close(
        marchenko_pastur_denoise_covariance(&c, 100).unwrap()[0][1],
        1.,
    );
}

#[test]
fn shrinkage_is_dimensionless_and_zero_variance_is_exact() {
    for s in [1., 1e-20, 1e20, 1e-150, 1e150] {
        let r = vec![
            vec![s, 0.],
            vec![-s, 0.],
            vec![0., 3. * s],
            vec![0., -3. * s],
            vec![0., 0.],
            vec![0., 0.],
        ];
        let o = try_oas_and_nonlinear_shrinkage_covariance(&r).unwrap();
        // S = diag(2,18) / 5 in base units. For p=2, rho = tr(S)^2 / (n * ||S - tr(S) I / p||^2).
        close(o.oas_shrinkage_intensity, 25. / 48.);
        close(
            (o.nonlinear_shrunk_covariance[0][0] + o.nonlinear_shrunk_covariance[1][1]) / s / s,
            4.,
        );
        let w = ledoit_wolf_shrinkage(&r, ShrinkageTarget::ScaledIdentity).unwrap();
        close(w.shrinkage_intensity, 41. / 48.);
        let g = gerber_covariance_matrix(&r, 0.4, 0.01).unwrap();
        close(g[1][1] / s / s, 3.6);
    }
    let constant = vec![vec![0., 0.]; 6];
    let zeros = vec![vec![0.; 2]; 2];
    let report = try_oas_and_nonlinear_shrinkage_covariance(&constant).unwrap();
    assert_eq!(report.oas_covariance, zeros);
    assert_eq!(report.nonlinear_shrunk_covariance, zeros);
    assert_eq!(
        gerber_covariance_matrix(&constant, 0.4, 0.01).unwrap(),
        zeros
    );
    assert!(gerber_covariance_matrix(&constant, 0.4, f64::NAN).is_err());
}

#[test]
fn constant_correlation_shrinkage_includes_covariance_of_the_target() {
    let r = [
        [3., 2., -1.],
        [2., 5., -4.],
        [0., 3., -1.],
        [-4., -10., -4.],
        [1., 3., 4.],
        [0., 1., 1.],
        [4., 7., 4.],
        [0., 2., 0.],
        [0., -1., -4.],
        [-4., -7., -2.],
        [-4., -12., 1.],
        [-2., -1., 3.],
    ]
    .map(Vec::from);
    let w = ledoit_wolf_shrinkage(&r, ShrinkageTarget::ConstantCorrelation).unwrap();
    // Independently computed from E[x_i^3 x_j] - S_ii*S_ij and the fourth moments, using the MLE covariance.
    close(w.shrinkage_intensity, 0.5916730578632744);
}

fn denoised(c: Vec<Vec<f64>>, mu: Vec<f64>, k: usize, a: f64) -> LopezDePradoNcoDenoisedReport {
    solve_lopez_de_prado_denoised_nco_allocation(&LopezDePradoNcoDenoisedSpec {
        covariance: c,
        expected_returns: mu,
        num_clusters: k,
        sample_ratio_q: 30.,
        denoising_alpha: a,
    })
}

#[test]
fn detoning_preserves_psd_and_cluster_membership_survives_permutation() {
    let c = vec![
        vec![1., -0.6, -0.2],
        vec![-0.6, 1., -0.1],
        vec![-0.2, -0.1, 1.],
    ];
    let a = denoised(c.clone(), vec![0.1, 0.3, 0.2], 2, 0.3);
    ql_math::covariance_factors(&a.detoned_correlation_matrix, true).unwrap();
    close(a.denoised_condition_number, 2.7246674956529953);
    let perm = [2, 0, 1];
    let b = denoised(
        perm.map(|i| perm.map(|j| c[i][j]).to_vec()).to_vec(),
        vec![0.2, 0.1, 0.3],
        2,
        0.3,
    );
    for (i, j) in perm.into_iter().enumerate() {
        close(b.nco_optimal_weights[i], a.nco_optimal_weights[j]);
    }
}

#[test]
fn denoised_nco_uses_forecasts_at_both_levels_and_never_forces_a_zero_budget() {
    for s in [1., 1e-100, 1e100] {
        for k in [1, 2] {
            let a = denoised(cov(s), vec![s, 2. * s], k, 1.);
            close(a.nco_optimal_weights[0], 3.6 / 5.4);
            let z = denoised(cov(s), vec![0., 0.], k, 1.);
            close(z.nco_optimal_weights[0], 3.8 / 4.6);
            let fail = denoised(
                vec![vec![s, 1.5 * s], vec![1.5 * s, 4. * s]],
                vec![s, 5. * s],
                k,
                1.,
            );
            assert!(fail.nco_optimal_weights.is_empty());
        }
    }
}

#[test]
fn analytical_constant_correlation_uses_the_same_intensity_and_clamps() {
    // At unit vol, the off-diagonal deviations from the target are
    // (-.5, 0, .5), so the squared Frobenius distance is exactly one.
    for scale in [1., 1e-20, 1e20] {
        let gamma = scale * scale * scale * scale;
        for (pi, delta) in [(0., 0.), (1., 0.), (2., 0.5), (3., 1.), (4., 1.)] {
            let r = evaluate_ledoit_wolf_constant_correlation_shrinkage(
                &LedoitWolfConstantCorrelationSpec {
                    sample_volatilities: [scale; 3],
                    sample_correlations: [-0.5, 0., 0.5],
                    asymptotic_pi_hat: pi * gamma,
                    asymptotic_rho_hat: gamma,
                    sample_observations_t: 2.,
                },
            );
            close(r.misspecification_distance_gamma_hat / gamma, 1.);
            close(r.optimal_shrinkage_intensity_delta, delta);
            close(
                r.shrunk_off_diagonal_covariances[0] / scale / scale,
                -0.5 * (1. - delta),
            );
        }
    }
    let same =
        evaluate_ledoit_wolf_constant_correlation_shrinkage(&LedoitWolfConstantCorrelationSpec {
            sample_volatilities: [1.; 3],
            sample_correlations: [0.5; 3],
            asymptotic_pi_hat: 1.,
            asymptotic_rho_hat: 1.,
            sample_observations_t: 10.,
        });
    assert_eq!(same.misspecification_distance_gamma_hat, 0.);
    assert_eq!(same.shrunk_off_diagonal_covariances, [0.5; 3]);
}

#[test]
fn active_allocator_and_shrinkage_reports_match_finite_differences() {
    fn reports<T: Real>(x: T) -> [T; 8] {
        let f = T::from_f64;
        let c = vec![vec![f(0.04) + x * 0.002, f(0.01)], vec![f(0.01), f(0.09)]];
        let h = try_schur_complementary_hrp(&SchurHrpSpec {
            covariance: c.clone(),
            gamma: f(0.4) + x,
        })
        .unwrap();
        let p = try_solve_principal_component_risk_parity(&pca(c.clone())).unwrap();
        let n = solve_lopez_de_prado_denoised_nco_allocation(&LopezDePradoNcoDenoisedSpec {
            covariance: c,
            expected_returns: vec![f(0.05) + x, f(0.06)],
            sample_ratio_q: f(2.),
            denoising_alpha: f(0.5),
            num_clusters: 2,
        });
        let r = [
            [-1., 2.],
            [1., 0.],
            [0.2, 3.],
            [0., -3.],
            [0., 0.],
            [0., 0.],
        ]
        .map(|r| r.map(f).to_vec());
        let mut r = r;
        r[0][0] += x;
        let o = try_oas_and_nonlinear_shrinkage_covariance(&r).unwrap();
        let g = gerber_covariance_matrix(&r, 0.5, 0.2).unwrap();
        let w = ledoit_wolf_shrinkage(&r, ShrinkageTarget::ScaledIdentity).unwrap();
        let a = evaluate_ledoit_wolf_constant_correlation_shrinkage(
            &LedoitWolfConstantCorrelationSpec {
                sample_volatilities: [f(0.22) + x, f(0.18), f(0.14)],
                sample_correlations: [f(0.65), f(0.15), f(0.40)],
                asymptotic_pi_hat: f(0.045),
                asymptotic_rho_hat: f(0.012),
                sample_observations_t: f(60.),
            },
        );
        [
            h.weights[0],
            p.factor_exposures[0],
            n.nco_portfolio_volatility,
            o.oas_shrinkage_intensity,
            o.nonlinear_shrunk_covariance[0][0],
            g[0][1],
            w.shrunk_covariance[0][1],
            a.equal_weight_shrunk_variance,
        ]
    }
    let h = 1e-6;
    let at = reports(Dual2::<1>::variable(0., 0));
    let up = reports(Dual2::<1>::variable(h, 0));
    let down = reports(Dual2::<1>::variable(-h, 0));
    close(at[2].val, 0.17336608697089584);
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.));
    let tape = reports(x);
    for (i, y) in at.iter().enumerate() {
        let fd = (up[i].val - down[i].val) / (2. * h);
        let fd2 = (up[i].d1[0] - down[i].d1[0]) / (2. * h);
        close(TapeScope::gradient_from(tape[i]).gradient(x), y.d1[0]);
        assert!(
            (fd - y.d1[0]).abs() < 1e-8 * (1. + fd.abs()),
            "first {i}: {fd} vs {y:?}"
        );
        assert!(
            (fd2 - y.d2[0][0]).abs() < 1e-7 * (1. + fd2.abs()),
            "second {i}: {fd2} vs {y:?}"
        );
    }
}

#[test]
fn shrinkage_overflow_and_zero_budget_roll_back_the_callers_mark() {
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(1e250));
    TapeScope::set_mark();
    let r = vec![vec![x], vec![-x]];
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = state();
    assert!(try_oas_and_nonlinear_shrinkage_covariance(&r).is_err());
    assert_eq!(before, state());
    assert!(ledoit_wolf_shrinkage(&r, ShrinkageTarget::DiagonalVariance).is_err());
    assert_eq!(before, state());
    assert!(gerber_covariance_matrix(&r, 0.5, 0.01).is_err());
    assert_eq!(before, state());
    let a = x / 1e250;
    let spec = LopezDePradoNcoDenoisedSpec {
        covariance: vec![vec![a, a * 1.5], vec![a * 1.5, a * 4.]],
        expected_returns: vec![a, a * 5.],
        sample_ratio_q: a * 30.,
        denoising_alpha: a,
        num_clusters: 2,
    };
    let before = state();
    assert!(
        solve_lopez_de_prado_denoised_nco_allocation(&spec)
            .nco_optimal_weights
            .is_empty()
    );
    assert_eq!(before, state());
}

#[test]
fn rie_normalization_handles_extreme_units_ragged_rows_and_rank_one() {
    let report = |sample_covariance| {
        solve_potters_bouchaud_rie_nonlinear_shrinkage(&PottersBouchaudRieCovarianceSpec {
            sample_covariance,
            num_observations_t: 10,
        })
    };
    let r = report(vec![vec![1., 1.], vec![1., 1.]]);
    // The ridge gives the redundant pair a condition number near 2e8.
    let w = &r.raw_min_variance_weights;
    assert!((w[0] - 0.5).abs() < f64::EPSILON / 1e-8);
    close(w[0] + w[1], 1.);
    close(w[0] * w[0] + 2. * w[0] * w[1] + w[1] * w[1], 1.);
    for s in [1e-310, 1e308] {
        let r = report(vec![vec![s, 0.], vec![0., s]]);
        close(r.cleaned_covariance[0][0] / s, 1.);
        close(r.rie_min_variance_weights[0], 0.5);
        close(r.rie_portfolio_variance / s, 0.5);
    }
    assert!(
        report(vec![vec![1., 0.], vec![1.]])
            .cleaned_covariance
            .is_empty()
    );
}

#[test]
fn hmv_respects_separate_asset_volatility_units_and_large_symmetric_entries() {
    for gamma in [0., 0.35, 1.] {
        let c = vec![vec![1e-200, 0.], vec![0., 1e200]];
        let r = solve_hierarchical_minimum_variance(
            &HierarchicalMinimumVarianceSpec::min_variance(c, gamma),
        )
        .unwrap();
        close(r.unnormalized_root_vector[0] / 1e200, 1.);
        close(r.unnormalized_root_vector[1] / 1e-200, 1.);
        close(r.weights[0], 1.);
        close(r.portfolio_variance / 1e-200, 1.);
        let c = vec![vec![1.6e308, 1e308], vec![1e308, 1.6e308]];
        let r = solve_hierarchical_minimum_variance(
            &HierarchicalMinimumVarianceSpec::min_variance(c, gamma),
        )
        .unwrap();
        close(r.weights[0], 0.5);
        close(r.portfolio_variance / 1e308, 1.3);
    }
}

fn knot_spec<T: Real>(scale: T) -> VecchiaKnotNcoSpec<T> {
    let c = [[1., 0.2, 0.3], [0.2, 2., 0.4], [0.3, 0.4, 3.]]
        .map(|r| r.map(|x| scale * x).to_vec())
        .to_vec();
    let mut spec = VecchiaKnotNcoSpec::new(c, 2, 1);
    spec.clusters = Some(vec![vec![0, 1], vec![2]]);
    spec.knot_indices = Some(vec![2]);
    spec
}

#[test]
fn vecchia_nested_weights_and_knot_diagnostics_do_not_depend_on_units() {
    let base = solve_vecchia_knot_nco(&knot_spec(1.)).unwrap();
    close(base.intra_cluster_weights[0][0], 1.8 / 2.6);
    for s in [1e-200, 1e-30, 1e30, 1e200] {
        let r = solve_vecchia_knot_nco(&knot_spec(s)).unwrap();
        assert!(!r.used_rank_deficient_fallback);
        close(
            r.min_capacitance_determinant,
            base.min_capacitance_determinant,
        );
        close(r.portfolio_variance / s, base.portfolio_variance);
        for i in 0..3 {
            close(r.weights[i], base.weights[i]);
        }
    }
    for f in [1e-100, 1., 1e100] {
        let mut s = knot_spec(1.);
        s.expected_returns = Some(vec![f, 2. * f, 3. * f]);
        let r = solve_vecchia_knot_nco(&s).unwrap();
        close(r.intra_cluster_weights[0][0], 1.6 / 3.4);
    }
}

fn duplicate_knots<T: Real>(x: T) -> VecchiaKnotNcoSpec<T> {
    let c = vec![
        vec![x, x, T::zero()],
        vec![x, x, T::zero()],
        vec![T::zero(), T::zero(), x * 4.],
    ];
    let mut s = VecchiaKnotNcoSpec::new(c, 3, 2);
    s.knot_indices = Some(vec![0, 1]);
    s.clusters = Some(vec![vec![0], vec![1], vec![2]]);
    s.fallback_ridge = 0.05;
    s
}

#[test]
fn vecchia_fallback_optimizes_the_reported_covariance_with_one_live_ridge() {
    for x in [1., 1e-100, 1e100] {
        let r = solve_vecchia_knot_nco(&duplicate_knots(x)).unwrap();
        assert!(r.used_rank_deficient_fallback);
        close(r.vecchia_covariance[0][0] / x, 1.1);
        let reference = try_markowitz_minimum_variance_weights(&r.vecchia_covariance).unwrap();
        for (w, &v) in r.weights.iter().zip(&reference) {
            close(*w, v);
        }
    }
    let r = solve_vecchia_knot_nco(&duplicate_knots(Dual2::<1>::variable(1., 0))).unwrap();
    close(r.vecchia_covariance[0][0].d1[0], 1.1);
    close(r.weights[0].d1[0], 0.);
    close(r.weights[0].d2[0][0], 0.);
    close(r.portfolio_variance.d1[0], r.portfolio_variance.val);
}

#[test]
fn pca_report_and_direct_variance_agree_through_fourth_order() {
    type J = ql_ad::Jet1<Dual2<1>>;
    type Q = ql_ad::Jet1<J>;
    // Simple spectrum, all off-diagonal entries active at zero.
    let rho = Q::variable(J::variable(Dual2::variable(0., 0)));
    let mut covariance = vec![vec![rho; 4]; 4];
    for (i, row) in covariance.iter_mut().enumerate() {
        row[i] = Q::from_f64((i + 1) as f64);
    }
    let spec = pca(covariance);
    let r = try_solve_principal_component_risk_parity(&spec).unwrap();
    let mut residual = r.portfolio_volatility * r.portfolio_volatility;
    for (&x, row) in r.weights.iter().zip(&spec.covariance) {
        for (&y, &a) in r.weights.iter().zip(row) {
            residual -= x * y * a;
        }
    }
    close(residual.dv.dv.d2[0][0], 0.);
}
