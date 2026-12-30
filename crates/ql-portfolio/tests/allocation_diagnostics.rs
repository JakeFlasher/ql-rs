use ql_ad::{Dual2, Real, TapeScope};
use ql_portfolio::*;

fn close(x: f64, expected: f64) {
    assert!(
        (x - expected).abs() <= 2e-11 * (1. + expected.abs()),
        "{x} vs {expected}"
    );
}

fn jagannathan<T: Real>(s: T, cap: T) -> JagannathanMaCovarianceShrinkageReport<T> {
    evaluate_jagannathan_ma_no_short_sale_shrinkage(&JagannathanMaCovarianceShrinkageSpec {
        asset_volatilities: [s * 0.1, s * 0.2, s * 0.3],
        correlation_12: T::zero(),
        correlation_13: T::zero(),
        correlation_23: T::zero(),
        weight_upper_cap_u: cap,
    })
}

#[test]
fn no_short_sale_rebalances_after_a_second_asset_hits_its_cap() {
    // At u <= 0.4 both cheapest assets saturate. The third sets the
    // common marginal and the two upper multipliers shift covariance 12.
    for scale in [1., 1e-100, 1e100] {
        for cap in [0.34, 0.4] {
            let p = jagannathan(scale, cap);
            for (w, x) in
                p.unconstrained_gmv_weights
                    .into_iter()
                    .zip([36. / 49., 9. / 49., 4. / 49.])
            {
                close(w, x);
            }
            let free = 1. - 2. * cap;
            for (w, x) in p
                .constrained_long_only_weights
                .into_iter()
                .zip([cap, cap, free])
            {
                close(w, x);
                assert!(w >= 0. && w <= cap + 1e-13);
            }
            close(
                p.shrunk_covariance_12_tilde / scale / scale,
                2. * 0.09 * free - 0.05 * cap,
            );
            close(
                p.constrained_gmv_portfolio_volatility / scale,
                (0.05 * cap * cap + 0.09 * free * free).sqrt(),
            );
            close(p.jagannathan_ma_equivalence_residual, 0.);
            for lambda in p.kkt_lower_bound_multipliers_lambda {
                close(lambda, 0.);
            }
        }
    }
}

#[test]
fn no_short_sale_satisfies_complementarity_at_zero_weight() {
    let v =
        evaluate_jagannathan_ma_no_short_sale_shrinkage(&JagannathanMaCovarianceShrinkageSpec {
            asset_volatilities: [0.6, 0.2, 0.3],
            correlation_12: 0.9,
            correlation_13: 0.,
            correlation_23: 0.,
            weight_upper_cap_u: 0.95,
        });
    let lambda = (0.9 * 0.6 * 0.2 - 0.04) * 9. / 13.;
    close(v.constrained_long_only_weights[0], 0.);
    close(v.constrained_long_only_weights[1], 9. / 13.);
    close(v.kkt_lower_bound_multipliers_lambda[0], lambda);
    close(v.shrunk_covariance_12_tilde, 0.108 - lambda);
    close(v.jagannathan_ma_equivalence_residual, 0.);
}

#[test]
fn cap_and_volatility_derivatives_use_the_selected_active_face() {
    let p = jagannathan(Dual2::<2>::variable(1., 0), Dual2::variable(0.39, 1));
    let w = p.constrained_long_only_weights;
    close(w[0].d1[1], 1.);
    close(w[1].d1[1], 1.);
    close(w[2].d1[1], -2.);
    close(
        p.shrunk_covariance_12_tilde.d2[0][1],
        -2. * (4. * 0.09 + 0.05),
    );
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.39));
    let p = jagannathan(ql_ad::TapeVar::one(), x);
    close(
        TapeScope::gradient_from(p.constrained_long_only_weights[2]).gradient(x),
        -2.,
    );
}

#[test]
fn unequal_risk_budgets_leave_the_naive_inverse_vol_portfolio_unchanged() {
    for s in [1., 1e-100, 1e100] {
        let v = evaluate_roncalli_spinu_erc_risk_parity(&RoncalliSpinuErcRiskParitySpec {
            covariance_3x3: [[s, 0., 0.], [0., 4. * s, 0.], [0., 0., 9. * s]],
            target_risk_budgets: [1., 4., 9.],
        });
        close(v.erc_portfolio_volatility / s.sqrt(), 14_f64.sqrt() / 3.);
        for i in 0..3 {
            close(v.erc_weights[i], 1. / 3.);
            close(v.inverse_vol_naive_weights[i], [6., 3., 2.][i] / 11.);
            close(v.relative_risk_contributions[i], [1., 4., 9.][i] / 14.);
        }
        close(v.spinu_convex_objective_val, 0.5 + 0.5 * (14. * s).ln());
    }
}

#[test]
fn risk_parity_converges_on_an_offsetting_pair() {
    let v = evaluate_roncalli_spinu_erc_risk_parity(&RoncalliSpinuErcRiskParitySpec {
        covariance_3x3: [[1., -0.999, 0.], [-0.999, 1., 0.], [0., 0., 1.]],
        target_risk_budgets: [1., 1., 1.],
    });
    close(v.erc_weights[0], 1. / (2. + 0.001_f64.sqrt()));
    close(v.erc_weights[1], v.erc_weights[0]);
    close(v.risk_budget_parity_l1_error, 0.);
    close(v.weights_sum_conservation_error, 0.);
}

#[test]
fn one_view_woodbury_and_precision_match_at_zero_and_small_view_uncertainty() {
    for s in [1., 1e-80, 1e80] {
        for omega in [0., 1e-18, 0.02] {
            let v = evaluate_meucci_black_litterman_woodbury_equivalence(
                &MeucciBlackLittermanWoodburySpec {
                    covariance_3x3: [[s, 0., 0.], [0., 4. * s, 0.], [0., 0., 9. * s]],
                    market_cap_weights: [0.5, 0.25, 0.25],
                    risk_aversion_delta: 2.,
                    tau_scalar: 0.1,
                    view_pick_vector: [1., -1., 0.],
                    view_target_q: 0.4 * s,
                    view_uncertainty_omega: omega * s,
                },
            );
            let g = 0.1 * (0.4 + 1.) / (0.5 + omega);
            let expected = [1. + g, 2. - 4. * g, 4.5];
            for (i, x) in expected.into_iter().enumerate() {
                close(v.posterior_returns_woodbury[i] / s, x);
                close(v.posterior_returns_precision[i] / s, x);
                close(v.posterior_optimal_weights[i], x / (2. * [1., 4., 9.][i]));
            }
            close(v.woodbury_precision_equivalence_error / s, 0.);
        }
    }
}

#[test]
fn lo_mackinlay_vr_uses_overlapping_drift_and_robust_variance_corrections() {
    // The centered one-step sum of squares is 10, the overlapping
    // two-step sum is 18, and adjacent squared products sum to 9.
    for scale in [1., 1e-100, 1e100] {
        let v = evaluate_campbell_lo_mackinlay_vr_and_campbell_shiller(
            &CampbellLoMackinlayVrPresentValueSpec {
                returns: [-2., -1., 1., 2.].map(|x| x * scale).to_vec(),
                steady_state_dividend_yield: 1e-16,
                expected_dividend_growth: 0.,
                expected_discount_rate: 0.,
                dividend_growth_ar1_phi: 0.4,
                discount_rate_ar1_phi: 0.2,
            },
        );
        close(v.one_period_variance / scale / scale, 10. / 3.);
        close(v.overlapping_two_period_variance / scale / scale, 18. / 3.);
        close(v.lo_mackinlay_variance_ratio_vr2, 1.8);
        close(v.homoskedastic_z_statistic, 1.6);
        close(v.heteroskedastic_theta_variance, 4. * 9. / 100.);
        close(v.heteroskedastic_z_star_statistic, 1.6 / 0.6);
        close(v.equilibrium_log_dividend_price_ratio, 1e-16_f64.ln() - 1.);
    }
}

#[test]
fn a_large_third_asset_preserves_both_low_risk_gmv_weights() {
    for vols in [[1e-5, 2e-5, 1e5], [1e5, 1e-5, 2e-5]] {
        let v = evaluate_jagannathan_ma_no_short_sale_shrinkage(
            &JagannathanMaCovarianceShrinkageSpec {
                asset_volatilities: vols,
                correlation_12: 0.,
                correlation_13: 0.,
                correlation_23: 0.,
                weight_upper_cap_u: 0.4,
            },
        );
        for (i, sigma) in vols.into_iter().enumerate() {
            close(v.unconstrained_gmv_weights[i], 8e-11 / (sigma * sigma));
            close(
                v.constrained_long_only_weights[i],
                if sigma > 1. { 0.2 } else { 0.4 },
            );
        }
        close(v.jagannathan_ma_equivalence_residual, 0.);
    }
}

fn boudt<T: Real>(w: T, rho: T, unit: T, skew: T) -> BoudtCornishFisherMvarAnalytics<T> {
    evaluate_boudt_cornish_fisher_modified_var_risk_budget_allocation(&BoudtCornishFisherMvarSpec {
        initial_weight_w1: w,
        target_risk_budget_b1: T::from_f64(0.5),
        volatility_sigma1: unit,
        volatility_sigma2: unit,
        return_correlation_rho: rho,
        loss_skewness_loading_s1: skew,
        loss_skewness_loading_s2: T::zero(),
        excess_kurtosis_loading_k1: T::zero(),
        excess_kurtosis_loading_k2: T::zero(),
        normal_tail_quantile_z: T::from_f64(2.),
    })
}

#[test]
fn modified_var_preserves_signed_euler_contributions_and_units() {
    let hedge = boudt(0.25, -0.75, 0.2, 0.);
    close(hedge.asset1_modified_var_contribution_share, -5. / 22.);
    assert!(hedge.tail_risk_parity_weight_w1.is_nan());
    for unit in [1., 1e-100, 1e100] {
        let r = boudt(0.01, 0., unit, 0.);
        close(r.portfolio_modified_var / unit, 2. * 0.9802_f64.sqrt());
        close(r.asset1_modified_var_contribution_share, 1. / 9802.);
        close(r.tail_risk_parity_weight_w1, 0.5);
    }
    // A degree-one risk R(w,1-w) gives component w(R+(1-w)R').
    type D = Dual2<1>;
    let c = D::from_value;
    let r = boudt(D::variable(0.6, 0), c(0.3), c(1e-7), c(0.4));
    let risk = r.portfolio_modified_var;
    let share = r.asset1_modified_var_contribution_share;
    close(share.val, 0.6 * (1. + 0.4 * risk.d1[0] / risk.val));
    let dlog = risk.d1[0] / risk.val;
    close(
        share.d1[0],
        1. - 0.2 * dlog + 0.24 * (risk.d2[0][0] / risk.val - dlog * dlog),
    );
}

#[test]
fn markowitz_estimation_loss_uses_the_second_inverse_wishart_moment() {
    let r = evaluate_tu_zhou_markowitz_talmud_combination(&TuZhouMarkowitzTalmudCombinationSpec {
        asset_count_n: 25.,
        sample_size_t: 120.,
        risk_aversion_gamma: 3.,
        true_tangency_squared_sharpe_theta2: 0.28,
        naive_equal_weight_squared_sharpe_theta_ew2: 0.11,
        cross_sectional_mean_dispersion_d2: 0.045,
    });
    let second_inverse = 120. * 120. * 118. / (94. * 93. * 91.);
    let variance = ((93. / 120.) * (93. / 120.) * second_inverse * (0.28 + 25. / 120.) - 0.28) / 9.;
    close(r.markowitz_estimation_variance_loss_pi2, variance);
    assert!(r.naive_talmud_bias_loss_pi1.is_nan());
    assert!(r.optimal_sophisticated_weight_delta.is_nan());
    assert!(r.combined_expected_out_of_sample_utility.is_nan());
}

#[test]
fn maxser_keeps_the_signed_estimate_and_only_forms_a_real_response() {
    let run = |sample| {
        evaluate_ao_li_zheng_maxser_sparse_portfolio(&AoLiZhengMaxserSparsePortfolioSpec {
            asset_count_n: 50.,
            sample_size_t: 240.,
            sample_squared_sharpe_theta_s2: sample,
            target_volatility_sigma_target: 0.12,
            lasso_sparsity_tuning_ratio_zeta: 0.45,
        })
    };
    let p = run(0.65);
    let s2 = 361_f64 / 1200.;
    close(p.bias_corrected_squared_sharpe, s2);
    close(p.maxser_synthetic_response_rc, 0.12 * (1. + s2) / s2.sqrt());
    assert!(
        p.expected_out_of_sample_sharpe_ratio.is_nan()
            && p.maxser_over_plug_in_sharpe_gain.is_nan()
    );
    let weak = run(0.15);
    close(weak.bias_corrected_squared_sharpe, -109. / 1200.);
    assert!(weak.maxser_synthetic_response_rc.is_nan());
}

#[test]
fn sample_markowitz_break_even_is_the_first_strictly_better_window() {
    let run = |t, theta| {
        evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(
            &DeMiguelGarlappiUppalNaiveDiversificationSpec {
                asset_count_n: 25.,
                sample_window_t: t,
                true_tangency_squared_sharpe_theta_star2: theta,
                naive_equal_weight_squared_sharpe_theta_ew2: 0.14,
                investor_risk_aversion_gamma: 3.,
            },
        )
    };
    // The sample covariance uses divisor T and T−1 Wishart degrees of freedom.
    let first = 120. / 93.;
    let second = 120. * 120. * 118. / (94. * 93. * 91.);
    let ce = (first * 0.22 - 0.5 * second * (0.22 + 25. / 120.)) / 3.;
    let r = run(120., 0.22);
    close(r.sample_mv_expected_oos_certainty_equivalent, ce);
    close(r.naive_over_sample_ce_advantage, 0.14 / 6. - ce);
    close(r.critical_sample_horizon_t_star, 464.);
    assert!(run(463., 0.22).naive_over_sample_ce_advantage > 0.);
    assert!(run(464., 0.22).naive_over_sample_ce_advantage < 0.);
    assert!(run(120., 0.14).critical_sample_horizon_t_star.is_infinite());
}

#[test]
fn sample_markowitz_tie_and_adjacent_values_obey_strict_utility_comparison() {
    // At N=3, T=20, the first two inverse Wishart moments are 4/3 and 30/13.
    // With θ²=21/16 the expected sample utility times 2γ is exactly 1/8.
    for equal in [0.125_f64.next_down(), 0.125, 0.125_f64.next_up()] {
        let r = evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(
            &DeMiguelGarlappiUppalNaiveDiversificationSpec {
                asset_count_n: 3.,
                sample_window_t: 20.,
                true_tangency_squared_sharpe_theta_star2: 1.3125,
                naive_equal_weight_squared_sharpe_theta_ew2: equal,
                investor_risk_aversion_gamma: 1.,
            },
        );
        assert_eq!(r.naive_over_sample_ce_advantage, (equal - 0.125) * 0.5);
        assert_eq!(
            r.critical_sample_horizon_t_star,
            if equal < 0.125 { 20. } else { 21. }
        );
    }
}

#[test]
fn sparse_projection_has_unit_budget_and_an_exact_no_short_region() {
    let run = |penalty| {
        evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(
            &BrodieDaubechiesDeMolSparseMarkowitzSpec {
                unconstrained_markowitz_weight: 1.45,
                unconstrained_short_leg_weight: -0.38,
                l1_sparsity_penalty_tau: penalty,
                asset_correlation_rho: 0.35,
                portfolio_volatility: 0.15,
            },
        )
    };
    for tau in [0., 0.16, 0.40] {
        let r = run(tau);
        let short = r.sparse_short_exposure;
        close(r.sparse_active_long_weight - short, 1.);
        close(r.regularized_gross_leverage_l1, 1. + 2. * short);
        // KKT equation in the long-short region for standardized legs.
        if tau == 0.40 {
            close(short, 0.);
        } else {
            close(0.65 * (short - 0.415) + tau, 0.);
        }
        assert!(r.stabilized_sparse_sharpe_ratio.is_nan());
    }
    for tau in [-0.1, f64::NAN] {
        assert!(run(tau).regularized_gross_leverage_l1.is_nan());
    }
}

#[test]
fn frahm_memmel_uses_relative_loss_and_the_positive_part_rule() {
    for unit in [1., 1e-10, 1e10] {
        let run = |v| {
            evaluate_frahm_memmel_dominating_shrinkage_min_variance(
                &FrahmMemmelDominatingMinVarSpec {
                    sample_gmv_variance: 0.018 * unit,
                    naive_reference_variance: v * unit,
                    asset_count_n: 30.,
                    sample_length_t: 120.,
                    sample_gmv_active_weight: 0.085,
                },
            )
        };
        let r = run(0.026);
        close(r.stein_shrinkage_intensity_kappa, 27. * 9. / (92. * 4.));
        close(
            r.dominating_shrunk_weight,
            0.085 + (1. / 30. - 0.085) * 27. * 9. / (92. * 4.),
        );
        close(run(0.0181).dominating_shrunk_weight, 1. / 30.);
        assert!(
            r.out_of_sample_variance_reduction_bps.is_nan()
                && r.expected_oos_portfolio_volatility.is_nan()
        );
    }
}

#[test]
fn oracle_utility_has_no_estimation_drag_without_errors() {
    let run = |e| {
        evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(
            &ChopraZiembaEstimationSensitivitySpec {
                mean_return_error_sigma: e,
                variance_error_sigma: e,
                covariance_error_sigma: e,
                investor_risk_aversion_gamma: 5.,
                oracle_portfolio_sharpe_ratio: 0.65,
            },
        )
    };
    let exact = run(0.);
    close(exact.mean_error_cash_equivalent_loss_bps, 0.);
    close(exact.second_moment_cash_equivalent_loss_bps, 0.);
    close(exact.net_certainty_equivalent_return_bps, 422.5);
    assert!(exact.mean_to_covariance_importance_ratio.is_nan());
    assert!(run(0.018).net_certainty_equivalent_return_bps.is_nan());
}

#[test]
fn fire_sale_discount_uses_capital_available_at_each_date() {
    let spec = |initial| BussetiBoydRiskConstrainedKellySpec {
        excess_return_means: vec![0.04],
        covariance: vec![vec![0.04]],
        risk_free_rate: 0.,
        drawdown_floor_alpha: 0.5,
        max_drawdown_prob_beta: 0.5,
        specialist_immediate_capital: initial,
        slow_moving_external_capital: 1.,
        capital_arrival_rate: 1.,
        dislocation_horizon_years: 1.,
        forced_liquidation_notional: 1.,
    };
    for initial in [0., 1e-310, 2.] {
        let r = solve_busseti_boyd_risk_constrained_kelly(&spec(initial));
        if initial == 0. {
            assert_eq!(r.initial_fire_sale_dislocation_bps, f64::INFINITY);
        }
        close(
            r.horizon_fire_sale_discount_bps,
            400. / (std::f64::consts::E * (1. + initial) - 1.),
        );
    }
    let mut invalid = spec(-1.);
    invalid.capital_arrival_rate = -1.;
    invalid.drawdown_floor_alpha = 1.;
    let p = solve_busseti_boyd_risk_constrained_kelly(&invalid);
    assert!(p.initial_fire_sale_dislocation_bps.is_nan());
    assert!(p.half_life_capital_recovery_days.is_nan());
    assert!(p.kelly_fraction_kappa.is_nan());
}

#[test]
fn signed_euler_volatility_scales_even_when_variance_is_out_of_range() {
    let c = Dual2::<1>::from_value;
    let cov = [vec![c(1.), c(-0.75)], vec![c(-0.75), c(1.)]];
    for scale in [1., 1e200, 1e-200] {
        let unit = Dual2::variable(1., 0) * scale;
        let (vol, r) = euler_risk_contributions(&cov, &[unit, unit * 3.]);
        let sigma = 5.5_f64.sqrt();
        for (x, y) in [(vol, sigma), (r[0], -1.25 / sigma), (r[1], 6.75 / sigma)] {
            assert!(x.all_lanes_finite(), "{scale} produced {x:?}");
            close(x.val / scale, y);
            close(x.d1[0] / scale, y);
            close(x.d2[0][0] / scale, 0.);
        }
    }
}

#[test]
fn scaled_hedges_keep_one_binary_unit_of_residual_exposure() {
    for scale in [2_f64.powi(750), 2_f64.powi(-750)] {
        let size = 2_f64.powi(42);
        let (sigma, rc) = euler_risk_contributions(
            &[vec![1., -1.], vec![-1., 1.]],
            &[scale * (size + 1.), scale * size],
        );
        assert_eq!(sigma, scale);
        assert_eq!(rc, [scale * (size + 1.), -scale * size]);
    }
}

#[test]
fn one_risky_holding_is_locally_linear_and_cash_does_not_change_its_risk() {
    for value in [1e-310, -1e-200, 1e-30, 1e200] {
        let w = Dual2::<1>::variable(value, 0);
        let (vol, rc) = euler_risk_contributions(&[vec![Dual2::from_value(25.)]], &[w]);
        for result in [vol, rc[0]] {
            close(result.val / value.abs(), 5.);
            close(result.d1[0], 5. * value.signum());
            assert_eq!(result.d2[0][0], 0.);
        }
    }
    let (vol, rc) = euler_risk_contributions(&[vec![1., 0.], vec![0., 0.]], &[1e-200, 1e300]);
    assert_eq!(vol, 1e-200);
    assert_eq!(rc, [1e-200, 0.]);
}
