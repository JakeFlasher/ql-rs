use ql_ad::Dual2;
use ql_portfolio::{
    BrittenJonesTangencyRegressionSpec, ShankenErrorsInVariablesSpec,
    evaluate_britten_jones_ols_tangency_weight_t_statistic,
    evaluate_shanken_errors_in_variables_beta_pricing,
};

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-13 * (1. + expected.abs()),
        "{actual} vs {expected}"
    );
}

#[test]
fn tangency_one_asset_regression_has_t_squared_equal_to_f_in_any_return_units() {
    // Regress the eight ones on four observations of u followed by four zeros.
    for u in [-1., 1., 1e-100, 1e100] {
        let r = evaluate_britten_jones_ols_tangency_weight_t_statistic(
            &BrittenJonesTangencyRegressionSpec {
                sample_observations_t: 8.,
                risky_asset_count_n: 1.,
                uncentered_regression_ssr: 4.,
                focal_asset_ols_coefficient_bi: 1. / u,
                inverse_gram_diagonal_qii: 0.25 / u / u,
            },
        );
        close(r.uncentered_regression_r_squared, 0.5);
        close(r.implied_sample_squared_sharpe_ratio, 1.);
        close(r.exact_tangency_f_statistic, 7.);
        close(
            r.individual_tangency_weight_t_statistic,
            u.signum() * 7_f64.sqrt(),
        );
    }
}

#[test]
fn tangency_focal_t_is_odd_in_the_coefficient_and_uses_actual_residual_variance() {
    let c = Dual2::<1>::from_value;
    for ssr in [0.25, 152., 179.75] {
        for b in [-0.1, 0., 0.1] {
            let r = evaluate_britten_jones_ols_tangency_weight_t_statistic(
                &BrittenJonesTangencyRegressionSpec {
                    sample_observations_t: c(180.),
                    risky_asset_count_n: c(12.),
                    uncentered_regression_ssr: Dual2::variable(ssr, 0),
                    focal_asset_ols_coefficient_bi: c(b),
                    inverse_gram_diagonal_qii: c(0.72),
                },
            );
            let expected = b / (ssr / 168. * 0.72).sqrt();
            let t = r.individual_tangency_weight_t_statistic;
            close(t.val, expected);
            close(t.d1[0], -0.5 * expected / ssr);
            close(t.d2[0][0], 0.75 * expected / ssr / ssr);
            close(r.exact_tangency_f_statistic.val, 14. * (180. - ssr) / ssr);
        }
    }
}

#[test]
fn shanken_affects_the_residual_contribution_and_preserves_return_units() {
    let c = Dual2::<1>::from_value;
    let (a, b, rho) = (0.0065_f64, 0.0042_f64, 0.22_f64);
    let (v1, v2) = (0.002_f64, 0.0014_f64);
    let cov = rho * (v1 * v2).sqrt();
    let det = v1 * v2 - cov * cov;
    let theta2 = (a * a * v2 - 2. * a * b * cov + b * b * v1) / det;
    let expected_se = ((v1 + (1. + theta2) * 0.0035 * 0.18) / 240.).sqrt();
    for u in [1., 0.01, 1e-70, 1e70] {
        let r = evaluate_shanken_errors_in_variables_beta_pricing(&ShankenErrorsInVariablesSpec {
            estimated_factor_premia: [Dual2::variable(a, 0) * u, c(b * u)],
            factor_variances: [c(v1 * u * u), c(v2 * u * u)],
            factor_correlation: c(rho),
            cross_sectional_beta_dispersion: c(0.18),
            idiosyncratic_residual_variance: c(0.0035 * u * u),
            sample_size_t: c(240.),
        });
        let q = r.factor_tangency_sharpe_sq;
        close(q.val, theta2);
        close(q.d1[0], 2. * (v2 * a - cov * b) / det);
        close(q.d2[0][0], 2. * v2 / det);
        close(r.shanken_eiv_multiplier.val, 1. + theta2);
        close(r.corrected_factor1_standard_error.val / u, expected_se);
        close(r.shanken_adjusted_t_statistic.val, a / expected_se);
    }
}
