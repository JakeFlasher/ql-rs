use ql_ad::Dual2;
use ql_dml::*;

type D = Dual2<1>;

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-13 * (1. + expected.abs()),
        "{actual} vs {expected}"
    );
}

#[test]
fn grouped_elastic_net_treats_exchangeable_features_symmetrically() {
    let c = D::from_value;
    for rho in [0.92, 0.99, 1.] {
        for ridge in [0.25, 0.001, 1e-14, 1e-18] {
            let b = D::variable(0.6, 0);
            let r =
                evaluate_hastie_zou_elastic_net_and_grouping(&HastieZouElasticNetGroupingSpec {
                    collinear_rho01: c(rho),
                    feature_target_corrs: [b, b, c(0.)],
                    lasso_penalty_lambda1: c(0.08),
                    ridge_penalty_lambda2: c(ridge),
                });
            let denom = 1. + rho + ridge;
            for j in 0..2 {
                close(r.elastic_net_betas[j].val, 0.52 / denom);
                close(r.elastic_net_betas[j].d1[0], 1. / denom);
                close(r.pure_ridge_betas[j].val, 0.6 / denom);
            }
            close(r.collinear_pair_beta_gap.val, 0.);
            close(
                r.zou_hastie_grouping_upper_bound.val,
                (2. * (1. - rho)).sqrt() / ridge,
            );
            close(r.coordinate_fixed_point_error.val, 0.);
        }
    }
}

#[test]
fn grouped_elastic_net_matches_the_full_signed_design_and_kkt_conditions() {
    for rho in [-0.8_f64, 0., 0.8] {
        let d = (1. - rho * rho).sqrt();
        for c in [[0.35, -0.15, 0.04], [-0.1, -0.4, 0.25], [0.3, 0.3, -0.1]] {
            let y1 = (c[1] - rho * c[0]) / d;
            for l1 in [0., 0.2, 0.5] {
                let r = evaluate_hastie_zou_elastic_net_and_grouping(
                    &HastieZouElasticNetGroupingSpec {
                        collinear_rho01: rho,
                        feature_target_corrs: c,
                        lasso_penalty_lambda1: l1,
                        ridge_penalty_lambda2: 0.1,
                    },
                );
                let reference = solve_hastie_tibshirani_elastic_net_and_gcv(
                    &HastieTibshiraniElasticNetGcvSpec {
                        design_matrix_x: vec![[1., rho, 0.], [0., d, 0.], [0., 0., 1.]],
                        response_y: vec![c[0], y1, c[2]],
                        l1_penalty_lambda1: l1,
                        l2_penalty_lambda2: 0.1,
                        smoothing_eps: 0.,
                    },
                );
                for i in 0..3 {
                    close(r.elastic_net_betas[i], reference.elastic_net_weights[i]);
                    close(r.pure_ridge_betas[i], reference.ridge_weights[i]);
                }
                close(r.coordinate_fixed_point_error, 0.);
            }
        }
    }
}

#[test]
fn zero_grouping_penalty_has_the_one_sided_derivative_for_an_inactive_predictor() {
    let c = D::from_value;
    let r = evaluate_hastie_zou_elastic_net_and_grouping(&HastieZouElasticNetGroupingSpec {
        collinear_rho01: c(0.5),
        feature_target_corrs: [c(0.125), c(0.5), c(0.)],
        lasso_penalty_lambda1: D::variable(0., 0),
        ridge_penalty_lambda2: c(1.),
    });
    // For all sufficiently small λ≥0 the first coefficient is zero,
    // the second is (0.5−λ)/2 and the last is zero.
    for (b, d) in r.elastic_net_betas.into_iter().zip([0., -0.5, 0.]) {
        close(b.d1[0], d);
    }
}

#[test]
fn positive_part_james_stein_sure_uses_the_actual_estimator_divergence() {
    let c = D::from_value;
    for unit in [1., 1e-6, 1e-100, 1e100] {
        for y in [0., 1., 3.] {
            let r = evaluate_hastie_james_stein_empirical_bayes_sure(&HastieJamesSteinSureSpec {
                sample_means_y: [D::variable(y, 0) * unit, c(0.), c(0.), c(0.)],
                grand_prior_target_mu0: c(0.),
                noise_variance_sigma2: c(unit * unit),
                singular_values_squared: [c(1.), c(0.), c(0.), c(0.)],
                ridge_penalty_lambda: c(0.),
            });
            let theta = r.shrunk_estimates_theta_js[0].val / unit;
            let (expected, divergence) = if y <= 1. {
                (0., 0.)
            } else {
                (7. / 3., 4. - 4. / 9.)
            };
            close(theta, expected);
            let risk = (theta - y).powi(2) + 2. * divergence - 4.;
            close(r.stein_unbiased_risk_estimate_sure.val / unit / unit, risk);
            close(
                r.stein_unbiased_risk_estimate_sure.d1[0] / unit / unit,
                if y <= 1. { 2. * y } else { 8. / 27. },
            );
            close(r.sure_risk_reduction_pct.val, 100. * (1. - risk / 4.));
            close(r.ridge_effective_degrees_of_freedom.val, 1.);
        }
    }
}

#[test]
fn one_step_pls_recovers_isotropic_design_in_any_units() {
    for (d, u) in [
        (1., 1.),
        (1., 1e-100),
        (1e-120, 1.),
        (1e120, 1.),
        (1., 1e100),
    ] {
        let r = evaluate_htf_pls_vs_pcr_krylov_shrinkage(&HtfPlsKrylovShrinkageSpec {
            pc_eigenvalues_d2: [d; 3],
            ols_pc_projections_u: [u, 2. * u, 0.],
            ridge_penalty_lambda: 0.,
            noise_variance_sigma2: 0.,
        });
        for (i, weight) in [0.2, 0.8, 0.].into_iter().enumerate() {
            close(r.pls1_direction_weights[i], weight);
            close(r.pls1_shrinkage_factors[i], 1.);
            close(r.ridge_shrinkage_factors[i], 1.);
        }
        close(r.pls1_fitted_norm_sq / d / u / u, 5.);
    }
}
