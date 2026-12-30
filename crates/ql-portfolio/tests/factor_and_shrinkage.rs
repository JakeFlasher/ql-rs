use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_portfolio::{
    AhmadiJavidEntropicVarPortfolioSpec as Spec, MeucciEntropyPoolingViewSpec,
    QianSpinuRiskParityLogBarrierSpec, RockafellarUryasevCvarAuxiliarySpec,
    evaluate_ahmadi_javid_entropic_var_portfolio as evaluate,
    evaluate_meucci_relative_entropy_view_pooling, evaluate_qian_risk_parity_spinu_log_barrier,
    evaluate_rockafellar_uryasev_cvar_minimization,
};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} vs {b}")
}

fn binary<T: Real>(tail: T) -> Spec<T> {
    Spec {
        scenario_returns: vec![vec![-T::one()], vec![T::zero()], vec![T::from_f64(-100.)]],
        scenario_probabilities: vec![T::from_f64(0.2), T::from_f64(0.8), T::zero()],
        initial_weights: vec![T::one()],
        tail_alpha: tail,
        risk_aversion_lambda: T::one(),
    }
}

#[test]
fn entropy_temperature_and_fractional_cvar() {
    // At KL(Ber(.6)||Ber(.2)), q1=.6 and the log odds ratio is ln(6).
    let tail = (-(0.6 * 3_f64.ln() + 0.4 * 0.5_f64.ln())).exp();
    let r = evaluate(&binary(Dual::<1>::variable(tail, 0)));
    let z = 1. / 6_f64.ln();
    close(r.optimal_chernoff_temperature_z.val(), z);
    close(r.exact_chernoff_evar.val(), 0.6);
    close(r.exact_chernoff_evar.d[0], -z / tail);
    close(r.empirical_cvar.val(), 0.2 / tail);
    close(r.empirical_cvar.d[0], -0.2 / (tail * tail));
    close(r.expected_portfolio_loss.val(), 0.2);
    close(r.evar_over_cvar_tightness_cushion.val(), 0.6 - 0.2 / tail);
    let r = evaluate(&binary(0.05));
    close(r.optimal_chernoff_temperature_z, 0.);
    close(r.empirical_cvar, 1.);
    close(r.exact_chernoff_evar, 1.);
}

#[test]
fn rare_loss_at_nearly_full_tail_mass() {
    let mut s = binary(1. - f64::EPSILON / 2.);
    s.scenario_returns[0][0] = -1e16;
    s.scenario_probabilities = vec![3e-17, 1. - 3e-17, 0.];
    let r = ql_portfolio::try_evaluate_ahmadi_javid_entropic_var_portfolio(&s).unwrap();
    close(r.expected_portfolio_loss, 0.3);
    close(r.empirical_cvar, 0.3);
    assert!(r.optimal_chernoff_temperature_z > 0.);
    assert!(r.exact_chernoff_evar > r.empirical_cvar);
}

#[test]
fn common_return_shifts_are_linear_even_for_close_dominant_losses() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let shift = J::variable(Jet1::variable(Dual2::variable(0., 0)));
    for gap in [1e-6, 1e-20, 1e-200] {
        let r = ql_portfolio::try_evaluate_ahmadi_javid_entropic_var_portfolio(&Spec {
            scenario_returns: [0., gap, 1., 1.].map(|x| vec![shift + x]).into(),
            scenario_probabilities: vec![c(0.25); 4],
            initial_weights: vec![c(1.)],
            tail_alpha: c(0.3),
            risk_aversion_lambda: c(0.),
        })
        .unwrap();
        let value = r.exact_chernoff_evar;
        close(value.v.v.d1[0], -1.);
        close(value.v.v.d2[0][0], 0.);
        close(value.v.dv.d2[0][0], 0.);
        close(value.dv.dv.d2[0][0], 0.);
    }
}

#[test]
fn exponentiated_step_preserves_support_and_reverts_an_overshoot() {
    let mut s = Spec {
        scenario_returns: vec![vec![-1., 0., 1e6], vec![0., -1., 1e6]],
        scenario_probabilities: vec![0.4, 0.6],
        initial_weights: vec![0.6, 0.4, 0.],
        tail_alpha: 0.1,
        risk_aversion_lambda: 0.2,
    };
    let r = evaluate(&s);
    let x = 0.6 / (0.6 + 0.4 * 0.2_f64.exp());
    close(r.evar_optimized_weights[0], x);
    close(r.evar_optimized_weights[2], 0.);
    close(r.optimized_portfolio_evar, x);
    s.risk_aversion_lambda = 1e6;
    let r = evaluate(&s);
    assert_eq!(r.evar_optimized_weights, s.initial_weights);
    close(r.optimized_portfolio_evar, 0.6);
    s.initial_weights = vec![0.5, 0.5, 0.];
    let r = evaluate(&s);
    close(r.empirical_cvar, 0.5);
    close(r.gaussian_analytical_evar, 0.5);
    close(r.exact_chernoff_evar, 0.5);
}

#[test]
fn invalid_nonempty_data_is_not_priced_as_a_zero_loss() {
    let mut s = binary(0.05);
    s.scenario_probabilities[0] = f64::NAN;
    assert!(ql_portfolio::try_evaluate_ahmadi_javid_entropic_var_portfolio(&s).is_err());
    assert!(evaluate(&s).exact_chernoff_evar.is_nan());
    s.scenario_returns.clear();
    close(evaluate(&s).exact_chernoff_evar, 0.);
}

#[test]
fn skewed_entropy_prior_matches_the_view_and_its_implicit_sensitivity() {
    let c = Dual2::<1>::from_value;
    for scale in [1., 1e-10, 1e8] {
        let returns = [-0.04, 0., 0.04, 0.10].map(|x| c(x * scale));
        let prior = [0.97, 0.01, 0.01, 0.01].map(c);
        let spec = MeucciEntropyPoolingViewSpec {
            prior_probabilities: prior,
            scenario_returns: returns,
            target_view_return: Dual2::variable(0.05, 0) * scale,
            view_confidence: c(0.75),
        };
        let report = evaluate_meucci_relative_entropy_view_pooling(&spec);
        let q = report.tilted_probabilities_q;
        let mean = report.posterior_expected_return / scale;
        close(mean.val, 0.75 * 0.05 - 0.25 * 0.0374);
        close(mean.d1[0], 0.75);
        close(mean.d2[0][0], 0.);
        close(q.iter().map(|p| p.val).sum(), 1.);
        let variance = (0..4)
            .map(|j| q[j].val * (returns[j].val / scale - 0.05).powi(2))
            .sum::<f64>();
        let lambda = report.optimal_lagrange_lambda * scale;
        close(lambda.d1[0] * variance, 1.);
        for i in 1..4 {
            let odds = (q[i].val / prior[i].val) / (q[0].val / prior[0].val);
            close(
                odds.ln(),
                lambda.val * ((returns[i] - returns[0]).val / scale),
            );
        }
        assert!(report.kl_relative_entropy_divergence.val >= 0.);
    }
}

#[test]
fn common_correlation_risk_parity_has_inverse_volatility_weights() {
    let c = Dual2::<1>::from_value;
    for scale in [1., 1e-6, 1e-180, 1e180] {
        let rho = Dual2::variable(-0.49, 0);
        let spec = QianSpinuRiskParityLogBarrierSpec {
            asset_volatilities: [0.18, 0.12, 0.08].map(|v| c(v * scale)),
            risk_budgets_b: [c(1. / 3.); 3],
            corr_01: rho,
            corr_02: rho,
            corr_12: rho,
        };
        let r = evaluate_qian_risk_parity_spinu_log_barrier(&spec);
        for (i, ratio) in [4., 6., 9.].into_iter().enumerate() {
            close(r.optimal_erc_weights[i].val, ratio / 19.);
            close(r.optimal_erc_weights[i].d1[0], 0.);
            close(r.risk_contribution_shares[i].val, 1. / 3.);
        }
        close(
            r.portfolio_volatility.d1[0] / r.portfolio_volatility.val,
            50.,
        );
        assert!(r.max_risk_budget_parity_error.val < 1e-12);
    }
}

#[test]
fn cvar_auxiliary_is_permutation_invariant_and_has_unit_dual_mass() {
    let losses = [-0.016, 0.008, 0.032, 0.074];
    for alpha in [0.75, 0.95, 0.99] {
        for eps in [0., 0.002] {
            let solve = |losses| {
                evaluate_rockafellar_uryasev_cvar_minimization(
                    &RockafellarUryasevCvarAuxiliarySpec {
                        portfolio_weights: [1., 0.],
                        scenario_losses_asset0: losses,
                        scenario_losses_asset1: [0.; 4],
                        confidence_alpha: alpha,
                        smoothing_epsilon: eps,
                    },
                )
            };
            let r = solve(losses);
            let mut reverse = losses;
            reverse.reverse();
            let reordered = solve(reverse);
            close(r.dual_tail_weight_sum, 1.);
            close(
                r.minimized_auxiliary_cvar,
                reordered.minimized_auxiliary_cvar,
            );
            close(
                r.optimal_var_threshold_zeta,
                reordered.optimal_var_threshold_zeta,
            );
            if eps == 0. {
                close(r.minimized_auxiliary_cvar, 0.074);
            } else {
                let z = r.optimal_var_threshold_zeta;
                let excess: f64 = losses
                    .iter()
                    .map(|&x| ((x - z) + (x - z).hypot(eps)) / 8.)
                    .sum();
                close(r.tail_excess_loss_integral, excess);
                close(r.minimized_auxiliary_cvar, z + excess / (1. - alpha));
                assert!(r.minimized_auxiliary_cvar < 0.1);
            }
        }
    }
}

#[test]
fn cvar_auxiliary_constant_loss_has_exact_threshold_and_live_smoothing_risk() {
    fn solve<T: Real>(alpha: T, eps: T) -> T {
        evaluate_rockafellar_uryasev_cvar_minimization(&RockafellarUryasevCvarAuxiliarySpec {
            portfolio_weights: [T::one(), T::zero()],
            scenario_losses_asset0: [T::from_f64(0.04); 4],
            scenario_losses_asset1: [T::zero(); 4],
            confidence_alpha: alpha,
            smoothing_epsilon: eps,
        })
        .minimized_auxiliary_cvar
    }
    // At a constant loss L the smoothed minimum is L + eps sqrt(a/(1-a)).
    let a = Dual2::<2>::variable(0.99, 0);
    let eps = Dual2::<2>::variable(0.002, 1);
    let expected = eps * (a / (Dual2::one() - a)).sqrt() + 0.04;
    let got = solve(a, eps);
    close(got.val, expected.val);
    for i in 0..2 {
        close(got.d1[i], expected.d1[i]);
        for j in 0..2 {
            assert!((got.d2[i][j] - expected.d2[i][j]).abs() < 1e-8);
        }
    }
    let _guard = TapeScope::guard();
    let alpha = TapeScope::with_active(|t| t.input(0.99));
    let v = solve(alpha, ql_ad::TapeVar::from_f64(0.002));
    close(TapeScope::gradient_from(v).gradient(alpha), expected.d1[0]);
}

#[test]
fn cvar_narrow_width_resolves_both_an_atom_and_an_empirical_plateau() {
    for eps in [1e-10, 1e-20, 1e-40] {
        let mut s = RockafellarUryasevCvarAuxiliarySpec {
            portfolio_weights: [1., 0.],
            scenario_losses_asset0: [-0.016, 0.008, 0.032, 0.074],
            scenario_losses_asset1: [0.; 4],
            confidence_alpha: 0.95,
            smoothing_epsilon: eps,
        };
        let r = evaluate_rockafellar_uryasev_cvar_minimization(&s);
        // Only the largest atom contributes at leading order. Its slope is
        // four times the tail probability, hence z = max + 0.75 eps.
        close(r.optimal_var_threshold_zeta, 0.074 + 0.75 * eps);
        close(r.minimized_auxiliary_cvar, 0.074 + 2. * eps);
        close(r.dual_tail_weight_sum, 1.);
        s.confidence_alpha = 0.75;
        let r = evaluate_rockafellar_uryasev_cvar_minimization(&s);
        // Independent 100-digit root of sum of the four slopes = 1.
        close(r.optimal_var_threshold_zeta, 0.05451939872314889);
    }
}

#[test]
fn empirical_cvar_ties_take_only_the_required_tail_mass() {
    let c = Dual2::<1>::from_value;
    let r = evaluate_rockafellar_uryasev_cvar_minimization(&RockafellarUryasevCvarAuxiliarySpec {
        portfolio_weights: [c(1.), c(0.)],
        scenario_losses_asset0: [Dual2::variable(1., 0), c(1.), c(1.), c(1.)],
        scenario_losses_asset1: [c(0.); 4],
        confidence_alpha: c(0.875),
        smoothing_epsilon: c(0.),
    });
    close(r.minimized_auxiliary_cvar.val, 1.);
    close(r.minimized_auxiliary_cvar.d1[0], 1.);
}

#[test]
fn entropy_pooling_conditions_only_on_supported_endpoint_atoms() {
    let mut s = MeucciEntropyPoolingViewSpec {
        prior_probabilities: [0.5, 0.125, 0.375, 0.],
        scenario_returns: [-0.1, 0.1, 0.1, 0.2],
        target_view_return: 0.1,
        view_confidence: 1.,
    };
    let r = evaluate_meucci_relative_entropy_view_pooling(&s);
    assert_eq!(r.tilted_probabilities_q, [0., 0.25, 0.75, 0.]);
    close(r.kl_relative_entropy_divergence, 2.0_f64.ln());
    assert_eq!(r.optimal_lagrange_lambda, f64::INFINITY);
    s.target_view_return = 0.2;
    let r = evaluate_meucci_relative_entropy_view_pooling(&s);
    assert!(r.posterior_expected_return.is_nan());
    assert!(r.kl_relative_entropy_divergence.is_nan());
}

#[test]
fn invalid_factor_reports_leave_no_failed_solve_on_the_tape() {
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(0.2));
    let c = ql_ad::TapeVar::from_f64;
    let before = TapeScope::with_active(|t| t.ops.len());
    let view = evaluate_meucci_relative_entropy_view_pooling(&MeucciEntropyPoolingViewSpec {
        prior_probabilities: [0.5, 0.125, 0.375, 0.].map(c),
        scenario_returns: [-0.1, 0.1, 0.1, 0.2].map(c),
        target_view_return: x,
        view_confidence: c(1.),
    });
    let erc = evaluate_qian_risk_parity_spinu_log_barrier(&QianSpinuRiskParityLogBarrierSpec {
        asset_volatilities: [x, c(0.1), c(0.1)],
        risk_budgets_b: [c(1.); 3],
        corr_01: c(-0.9),
        corr_02: c(-0.9),
        corr_12: c(-0.9),
    });
    let cvar =
        evaluate_rockafellar_uryasev_cvar_minimization(&RockafellarUryasevCvarAuxiliarySpec {
            portfolio_weights: [x, c(0.8)],
            scenario_losses_asset0: [x, c(0.1), c(0.), c(0.2)],
            scenario_losses_asset1: [c(0.1); 4],
            confidence_alpha: c(1.1),
            smoothing_epsilon: c(0.),
        });
    assert!(view.posterior_expected_return.val.is_nan());
    assert!(erc.portfolio_volatility.val.is_nan());
    assert!(cvar.minimized_auxiliary_cvar.val.is_nan());
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
}

#[test]
fn cotton_four_asset_report_matches_block_risk_and_signed_minimum_variance() {
    use ql_portfolio::{CottonSchurHrpRmtNcoSpec, evaluate_cotton_schur_hrp_and_rmt_nco};
    for unit in [1., 1e-20, 1e80] {
        let v = evaluate_cotton_schur_hrp_and_rmt_nco(&CottonSchurHrpRmtNcoSpec {
            covariance_4x4: [
                [1., 1.5, 0., 0.],
                [1.5, 4., 0., 0.],
                [0., 0., 9., 3.],
                [0., 0., 3., 16.],
            ]
            .map(|row| row.map(|x| x * unit)),
            schur_gamma: 1.,
            sample_aspect_ratio_q: 0.5,
        });
        // The inverse-variance children have standalone variances 1.28 and 7.1424.
        let a = 7.1424 / (7.1424 + 1.28);
        close(v.classical_hrp_weights[0], a * 0.8);
        close(v.classical_hrp_weights[2], (1. - a) * 0.64);
        close(v.classical_hrp_variance / unit, a * 1.28);
        // Block inverses times the ones vector, including a short position.
        let raw = [2.5 / 1.75, -0.5 / 1.75, 13. / 135., 6. / 135.];
        let budget = raw.iter().sum::<f64>();
        for (x, y) in raw.into_iter().zip(v.schur_hrp_weights) {
            close(y, x / budget);
        }
        close(v.schur_hrp_portfolio_variance / unit, 1. / budget);
        // The largest correlation eigenvalue 1.75 is below the MP edge.
        // Pooling all four to one gives diagonal risk for both NCO solves.
        close(v.marchenko_pastur_upper_edge, (1. + 0.5_f64.sqrt()).powi(2));
        let inv = [1., 0.25, 1. / 9., 1. / 16.];
        for (x, y) in inv.into_iter().zip(v.rmt_nco_weights) {
            close(y, x / inv.iter().sum::<f64>());
        }
    }
}

#[test]
fn bekk_scores_before_the_shock_and_reports_the_next_forecast() {
    use ql_portfolio::{TsayBekkGarchSpilloverSpec, evaluate_tsay_bekk_garch_volatility_spillover};
    for u in [1., 1e-30, 1e30] {
        let z = Dual2::<1>::from_value;
        let v = evaluate_tsay_bekk_garch_volatility_spillover(&TsayBekkGarchSpilloverSpec {
            chol_c: [[z(2. * u), z(0.)], [z(0.), z(3. * u)]],
            arch_a: [[z(0.2), Dual2::variable(0.3, 0)], [z(0.), z(-0.1)]],
            garch_b: [[z(0.5), z(0.)], [z(0.), z(0.4)]],
            initial_cov: [
                [z(4. * u * u), z(2. * u * u)],
                [z(2. * u * u), z(5. * u * u)],
            ],
            return_innovations: vec![[z(2. * u), z(3. * u)]],
        });
        // H0 = LLᵀ with L = u [[2,0],[1,2]], so L⁻¹e = (1,1).
        close(
            v.bivariate_gaussian_log_likelihood.val,
            -(2. * std::f64::consts::PI).ln() - 4_f64.ln() - 2. * u.ln() - 1.,
        );
        close(v.bivariate_gaussian_log_likelihood.d1[0], 0.);
        close(v.terminal_var_asset1.val / u / u, 6.69);
        close(v.terminal_var_asset1.d1[0] / u / u, 7.8);
        close(v.terminal_var_asset1.d2[0][0] / u / u, 18.);
        close(v.terminal_var_asset2.val / u / u, 9.89);
        close(v.terminal_cov_12.val / u / u, 0.01);
        close(
            v.terminal_dynamic_correlation.val,
            0.01 / (6.69_f64 * 9.89).sqrt(),
        );
        close(v.spectral_persistence_trace.val, 0.1 * 0.1 + 0.9 * 0.9);
    }
}

#[test]
fn constrained_style_solves_the_active_face_and_allows_negative_r_squared() {
    use ql_portfolio::{
        SharpeReturnBasedStyleAnalysisSpec, evaluate_sharpe_return_based_style_analysis,
    };
    for u in [1., 1e-20, 1e20] {
        let c = Dual2::<1>::from_value;
        let v = evaluate_sharpe_return_based_style_analysis(&SharpeReturnBasedStyleAnalysisSpec {
            fund_mean_return_mu_p: c(0.),
            fund_return_variance_var_p: c(u),
            style_benchmark_means: [c(0.); 3],
            style_benchmark_variances: [c(u), c(4. * u), c(9. * u)],
            fund_style_covariances: [Dual2::variable(0.2, 0) * u, c(0.2 * u), c(-u)],
        });
        // Minimize w0² + 4*(1−w0)². The third asset is strictly inactive.
        let [a, b, d] = v.constrained_style_weights;
        close(a.val, 0.8);
        close(b.val, 0.2);
        close(d.val, 0.);
        close(a.d1[0], 0.2);
        close(v.tracking_error_variance.val / u, 1.4);
        close(v.tracking_error_variance.d2[0][0] / u, -0.4);
        close(v.sharpe_style_r_squared.val, -0.4);
    }
}

#[test]
fn exact_style_replication_has_no_tracking_error() {
    use ql_portfolio::{
        SharpeReturnBasedStyleAnalysisSpec, evaluate_sharpe_return_based_style_analysis,
    };
    let v = evaluate_sharpe_return_based_style_analysis(&SharpeReturnBasedStyleAnalysisSpec {
        fund_mean_return_mu_p: 0.1,
        fund_return_variance_var_p: 1.,
        style_benchmark_means: [0.1, 0.2, 0.3],
        style_benchmark_variances: [1., 4., 9.],
        fund_style_covariances: [1., 0., 0.],
    });
    close(v.constrained_style_weights[0], 1.);
    close(v.tracking_error_variance, 0.);
    close(v.annualized_tracking_error, 0.);
    close(v.sharpe_style_r_squared, 1.);
    close(v.active_information_ratio, 0.);
}

#[test]
fn signed_transfer_coefficients_use_risk_directions_at_every_scale() {
    use ql_portfolio::*;
    for unit in [1., 1e-95, 1e95] {
        let v = evaluate_grinold_qian_transfer_coefficient_and_flam(
            &GrinoldQianTransferCoefficientFlAmSpec {
                information_coefficient_ic: 0.1,
                breadth_br: 100.,
                target_active_risk: 0.5 * unit,
                residual_volatilities: [unit, 2. * unit, unit],
                alpha_forecasts: [3. * unit, 8. * unit, 0.],
                constrained_active_weights: [-0.3, -0.2, 0.],
            },
        );
        close(v.unconstrained_active_weights[0], 0.3);
        close(v.unconstrained_active_weights[1], 0.2);
        close(v.realized_constrained_active_risk / unit, 0.5);
        close(v.transfer_coefficient_tc, -1.);
        let u =
            evaluate_grinold_kahn_flam_with_transfer_coefficient(&GrinoldKahnFlamTransferSpec {
                information_coefficient_ic: 0.1,
                nominal_breadth_n: 100.,
                cross_sectional_signal_corr_rho: 0.,
                active_weights_std_adj: [-3. * unit, -4. * unit, 0.],
                unconstrained_optimal_weights_std: [3. * unit, 4. * unit, 0.],
                active_risk_aversion_lambda: 2.,
            });
        close(u.transfer_coefficient_tc, -1.);
        close(u.constrained_information_ratio, -1.);
        close(u.optimal_active_risk_sigma_a, 0.);
        close(u.expected_value_added_va, 0.);
    }
}

#[test]
fn qian_information_ratio_respects_the_optimal_speed_boundaries() {
    use ql_portfolio::*;
    let run = |ic, cost| {
        evaluate_qian_multi_period_alpha_decay_ir(&QianMultiPeriodAlphaDecayIrSpec {
            initial_ic0: ic,
            alpha_decay_rate_kappa: 2.,
            breadth_br: 100.,
            proportional_tcost_rate_ctc: cost,
            active_risk_budget_sigma_a: 0.04,
        })
    };
    for (ic, cost) in [(-0.2, 0.01), (0., 0.), (0.1, 0.5), (0.1, 1.)] {
        let r = run(ic, cost);
        close(r.optimal_rebalancing_speed_eta, 0.);
        close(r.net_information_ratio, 0.);
    }
    let r = run(0.1, 0.125);
    close(r.optimal_rebalancing_speed_eta, 2.);
    close(r.net_information_ratio, 0.25);
    let r = run(0.1, 0.);
    assert_eq!(r.optimal_rebalancing_speed_eta, f64::INFINITY);
    close(r.net_information_ratio, 1.);
    close(r.net_active_value_added, 0.04);
}

#[test]
fn diversification_reports_signed_euler_risk_and_entropy_of_absolute_shares() {
    use ql_portfolio::*;
    for unit in [1., 1e-95, 1e95] {
        let v = evaluate_roncalli_meucci_diversification_and_enb(
            &RoncalliMeucciDiversificationEnbSpec {
                weights: [2., -1., 0.],
                asset_volatilities: [unit; 3],
                corr_01: 0.75,
                corr_02: 0.,
                corr_12: 0.,
            },
        );
        close(v.portfolio_volatility / unit, 2_f64.sqrt());
        for (x, y) in v.risk_budget_shares_p.into_iter().zip([1.25, -0.25, 0.]) {
            close(x, y);
        }
        close(
            v.shannon_entropy_effective_bets_enb,
            6. / 5_f64.powf(5. / 6.),
        );
        close(v.risk_share_partition_error, 0.);
    }
    let v =
        evaluate_roncalli_meucci_diversification_and_enb(&RoncalliMeucciDiversificationEnbSpec {
            weights: [0.; 3],
            asset_volatilities: [1.; 3],
            corr_01: 0.,
            corr_02: 0.,
            corr_12: 0.,
        });
    close(v.shannon_entropy_effective_bets_enb, 0.);
    close(v.portfolio_volatility, 0.);
}

#[test]
fn expected_shortfall_euler_decomposition_retains_small_tails_and_risk_units() {
    use ql_portfolio::*;
    for unit in [1., 1e-95, 1e95] {
        let alpha = 0.99999;
        let z = ql_math::inv_norm_cdf(alpha);
        let v = evaluate_meucci_expected_shortfall_euler_decomposition(
            &MeucciExpectedShortfallEulerSpec {
                weights: [2., -1., 0.],
                expected_returns: [unit, unit, 0.],
                asset_volatilities: [unit; 3],
                pairwise_corr_rho: 0.75,
                confidence_alpha: alpha,
                normal_quantile_z_alpha: z,
                portfolio_skewness_gamma1: 0.,
                portfolio_excess_kurtosis_gamma2: 0.,
            },
        );
        let m = ql_math::norm_pdf(z) / (1. - alpha) / 2_f64.sqrt();
        close(v.gaussian_expected_shortfall / unit, 2. * m - 1.);
        close(v.marginal_es_contributions[1] / unit, 0.5 * m - 1.);
        close(v.euler_homogeneity_error / unit, 0.);
    }
}

#[test]
fn diagonal_impact_preserves_the_larger_mode_and_the_no_trade_limit() {
    use ql_portfolio::*;
    for unit in [1., 1e-45, 1e45] {
        let spec = BouchaudCrossImpactEigenmodeSpec {
            parent_order_q1: 2.,
            parent_order_q2: 1.,
            self_impact_lambda1: 4. * unit,
            self_impact_lambda2: unit,
            cross_impact_lambda12: 0.,
            resilience_decay_rho: 0.,
            risk_aversion_gamma: 0.,
            asset_volatility: 0.2,
        };
        let v = evaluate_bouchaud_cross_impact_eigenmode_execution(&spec);
        close(v.market_eigenmode_cost_share, 16. / 17.);
        close(v.total_cross_impact_execution_cost / unit, 8.5);
        let z =
            evaluate_bouchaud_cross_impact_eigenmode_execution(&BouchaudCrossImpactEigenmodeSpec {
                parent_order_q1: 0.,
                parent_order_q2: 0.,
                ..spec
            });
        close(z.total_cross_impact_execution_cost, 0.);
        close(z.market_eigenmode_cost_share, 0.);
    }
}

#[test]
fn shanken_factor_units_and_grs_zero_alpha_are_exact() {
    use ql_portfolio::*;
    for unit in [1., 1e-10, 1e10] {
        let v = evaluate_campbell_fama_macbeth_and_shanken_eiv(&CampbellFamaMacbethShankenSpec {
            asset_mean_excess_returns: [0., 0.125, 0.25, 0.375],
            estimated_factor_betas: [0., unit, 2. * unit, 3. * unit],
            idiosyncratic_var_sigma_eps2: 0.03125,
            factor_var_sigma_f2: 0.0625 / unit / unit,
            sample_periods_t: 64.,
        });
        close(v.factor_risk_premium_gamma1 * unit, 0.125);
        close(v.shanken_eiv_correction_c, 0.25);
        close(v.shanken_corrected_t_stat, 1. / 0.0703125_f64.sqrt());
    }
    let z = evaluate_gibbons_ross_shanken_multivariate_factor_ftest(
        &GibbonsRossShankenFactorFTestSpec {
            alpha_quadratic_form_sr_alpha2: 0.,
            benchmark_factor_sharpe_ratio_sr_f: 0.5,
            sample_observations_t: 10.,
            test_assets_count_n: 2.,
            factor_count_k: 1.,
        },
    );
    close(z.grs_f_statistic, 0.);
    close(z.benchmark_factor_efficiency_share, 1.);
    close(z.finite_sample_dof_scaling, 0.7);
}

#[test]
fn spike_and_slab_posterior_saturates_without_overflowing_the_probability() {
    use ql_portfolio::*;
    let run = |t, prior| {
        evaluate_harvey_liu_zhu_factor_tstat_fdr_haircut(&HarveyLiuZhuFactorFdrHaircutSpec {
            observed_factor_t_stat: t,
            sample_months_t: 120.,
            total_tested_factors_m: 1.,
            target_fdr_alpha: 0.05,
            prior_true_factor_prob_p0: prior,
            prior_true_sharpe_std_sigma0: 0.5,
        })
    };
    let r = run(100., 0.5);
    close(r.posterior_true_factor_probability, 1.);
    close(
        r.posterior_haircutted_sharpe_ratio / r.annualized_observed_sharpe_ratio,
        5. / 7.,
    );
    let r = run(0., 0.);
    close(r.single_test_two_sided_p_value, 1.);
    close(r.posterior_true_factor_probability, 0.);
    close(r.bhy_fdr_critical_t_hurdle, -ql_math::inv_norm_cdf(0.025));
}

#[test]
fn signed_sdf_uses_the_exact_elastic_net_active_set() {
    use ql_portfolio::*;
    let c = Dual2::<1>::from_value;
    let solve = |lambda| {
        evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage(&KozakNagelSantoshSdfEigenShrinkageSpec {
            pc1_eigenvalue_d1: c(4.),
            pc2_eigenvalue_d2: c(1.),
            pc1_mean_return_mu1: Dual2::variable(-0.75, 0),
            pc2_mean_return_mu2: c(0.125),
            ridge_l2_penalty_gamma2: c(1.),
            lasso_l1_penalty_gamma1: c(lambda),
        })
    };
    let r = solve(0.25);
    close(r.shrunk_pc1_sdf_weight.val, -0.1);
    close(r.shrunk_pc1_sdf_weight.d1[0], 0.2);
    close(r.shrunk_pc2_sdf_weight.val, 0.);
    close(r.unregularized_squared_sharpe.val, 0.15625);
    close(r.regularized_sdf_sharpe_ratio.val, 0.375);
    let z = solve(1.);
    close(z.regularized_sdf_sharpe_ratio.val, 0.);
    close(z.shrunk_pc1_sdf_weight.val, 0.);
}

#[test]
fn rp_pca_reduces_to_covariance_pca_and_respects_the_mean_penalty() {
    use ql_portfolio::*;
    for (g, m) in [(-1., 0.125), (-0.5, 0.125), (8., 0.)] {
        let v =
            evaluate_lettau_pelger_risk_premium_pca_eigenvalue(&LettauPelgerRiskPremiumPcaSpec {
                factor_timeseries_variance: 0.25,
                factor_mean_signal_norm_sq: m,
                rp_pca_penalty_gamma: g,
                noise_eigenvalue_threshold: 0.04,
                aspect_ratio_n_over_t: 0.25,
            });
        close(v.rp_pca_boosted_eigenvalue, 0.25 + (1. + g) * m);
        close(v.signal_to_noise_boost_ratio, 1. + 4. * (1. + g) * m);
        assert!(v.factor_recovery_correlation.is_nan());
    }
}

#[test]
fn factor_bound_and_mimicking_portfolios_respect_independent_residuals() {
    use ql_portfolio::*;
    let v = evaluate_chamberlain_rothschild_approximate_factor_eigenvalue_bound(
        &ChamberlainRothschildApproximateFactorSpec {
            cross_sectional_assets_n: 100.,
            factor_loading_second_moment: 0.25,
            idiosyncratic_variance_mean: 0.125,
            idiosyncratic_spillover_intensity: 0.,
            factor_risk_price_norm: 0.5,
        },
    );
    close(v.bounded_idiosyncratic_eigenvalue, 0.125);
    close(v.apt_pricing_error_l2_bound, 0.125 * 0.25);
    let w =
        evaluate_lehmann_modest_apt_factor_mimicking_portfolio(&LehmannModestAptMimickingSpec {
            cross_sectional_beta_dispersion: 0.25,
            average_idiosyncratic_variance: 0.125,
            residual_heteroskedasticity_dispersion: 0.,
            cross_section_asset_count: 100.,
            true_factor_risk_premium: -0.1,
        });
    close(w.gls_efficiency_gain_ratio, 1.);
    close(w.gls_mimicking_portfolio_variance, 0.005);
    assert!(w.gls_estimated_factor_risk_premium < 0.);
}

#[test]
fn spanning_portfolios_preserve_negative_factor_premia_and_units() {
    use ql_portfolio::*;
    for u in [1., 1e-100, 1e100] {
        let v = evaluate_novy_marx_fama_french_five_factor_spanning_alpha(
            &NovyMarxFamaFrenchSpanningSpec {
                gross_profitability_premium_rmw: -0.125 * u,
                value_premium_hml: -0.25 * u,
                investment_premium_cma: 0.,
                hml_on_rmw_loading_phi_rmw: 0.,
                hml_on_cma_loading_phi_cma: 0.,
                hml_spanning_residual_vol_sigma_e: u,
                rmw_factor_vol_sigma_rmw: u,
                hml_factor_vol_sigma_hml: 2. * u,
                rmw_hml_correlation_rho: 0.,
            },
        );
        close(v.optimal_profitability_tangency_weight, 2. / 3.);
        close(v.hmlo_information_ratio, -0.25);
        close(v.combined_value_profitability_sharpe, 2_f64.sqrt() / 8.);
        let w = evaluate_asness_moskowitz_pedersen_value_momentum_everywhere(
            &AsnessMoskowitzPedersenVmeSpec {
                value_expected_excess_return_mu_v: -0.125 * u,
                momentum_expected_excess_return_mu_m: -0.25 * u,
                value_volatility_sigma_v: u,
                momentum_volatility_sigma_m: 2. * u,
                value_momentum_correlation_rho_vm: 0.,
                tsmom_lookback_autocovariance_gamma: 0.,
            },
        );
        close(w.diversification_sharpe_gain_ratio, 2_f64.sqrt());
        close(w.combined_vme_sharpe_ratio, -2_f64.sqrt() / 8.);
    }
}

#[test]
fn gls_agrees_with_the_grs_test_at_the_spanning_null() {
    use ql_portfolio::*;
    let r = evaluate_lewellen_nagel_shanken_gls_cross_sectional_r2(
        &LewellenNagelShankenGlsCrossSectionalSpec {
            factor_tangency_sharpe_sq_theta_f2: 0.25,
            residual_alpha_quadratic_form_q_alpha: 0.,
            cross_sectional_ols_r2: -0.04,
            factor_risk_premium_lambda: 0.1,
            factor_variance_sigma_f2: 0.04,
            sample_length_t: 10.,
            test_asset_count_n: 2.,
            factor_count_k: 1.,
        },
    );
    close(r.finite_sample_grs_f_statistic, 0.);
    close(r.gls_cross_sectional_r2, 1.);
    close(r.ols_minus_gls_r2_inflation_wedge, -1.04);
    close(r.unexplained_sharpe_ratio_gap, 0.);
}

#[test]
fn scalar_stieltjes_and_factor_hedging_are_scale_equivariant() {
    use ql_portfolio::*;
    for u in [1., 1e-190, 1e190] {
        let r = evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage(
            &LedoitWolfNonlinearEigenvalueShrinkageSpec {
                sample_eigenvalue_lambda: u,
                concentration_ratio_c: 0.5,
                bulk_spectral_mean_bar_lambda: 2. * u,
                local_spectral_density_f: 1. / std::f64::consts::PI / u,
                hilbert_transform_stieltjes_h: 0.,
                tail_regularization_weight_xi: 0.,
            },
        );
        close(r.complex_stieltjes_denominator_modulus_sq, 0.5);
        close(r.nonlinear_shrunk_eigenvalue / u, 2.);
        close(r.effective_local_shrinkage_intensity, 1.);
        let v = evaluate_daniel_mota_rottke_santos_characteristic_hedged_factors(
            &DanielMotaRottkeSantosCharacteristicHedgedFactorsConfig {
                raw_characteristic_factor_return: 0.125 * u.sqrt(),
                raw_characteristic_factor_variance: 2. * u,
                unpriced_hedge_portfolio_variance: u,
                factor_hedge_covariance: -u,
                hedge_portfolio_expected_return: 0.,
            },
        );
        close(v.hedged_factor_variance / u, 1.);
        close(v.unpriced_variance_reduction_fraction, 0.5);
    }
}

#[test]
fn norm_penalty_prices_the_actual_signed_holdings_and_matches_the_first_order_condition() {
    use ql_portfolio::*;
    let c = Dual2::<1>::from_value;
    for u in [1., 1e-180, 1e180] {
        for penalty in [0., 0.05, 0.5] {
            let r = evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage(
                &DeMiguelBrodieNormConstrainedPortfolioSpec {
                    asset_1_variance_v1: c(4. * u),
                    asset_2_variance_v2: c(u),
                    asset_correlation_rho12: c(0.75),
                    ridge_norm_penalty_lambda2: c(0.1 * u),
                    gross_exposure_penalty_lambda1: Dual2::variable(penalty, 0) * u,
                    asset_1_expected_return_mu1: c(0.05),
                    asset_2_expected_return_mu2: c(0.08),
                },
            );
            close(r.unconstrained_gmv_weight_asset1.val, -0.25);
            let x = r.norm_constrained_weight_asset1;
            let f = |w: f64| w / w.hypot(0.1);
            let df = |w: f64| 0.01 / w.hypot(0.1).powi(3);
            let penalty_gradient = f(x.val) - f(1. - x.val);
            close(2.2 * x.val + 0.4 + penalty * penalty_gradient, 0.);
            let slope = 2.2 + penalty * (df(x.val) + df(1. - x.val));
            close(x.d1[0], -penalty_gradient / slope);
            if penalty == 0. {
                close(x.val, -0.4 / 2.2);
            }
            if penalty == 0.05 {
                assert!(x.val < 0.);
            }
            close(
                r.regularized_portfolio_variance.val / u,
                1. + x.val + 2. * x.val * x.val,
            );
        }
    }
}

#[test]
fn large_penalties_do_not_rescale_the_covariance_diagnostics() {
    use ql_portfolio::*;
    for gross in [0., 1e200] {
        let r = evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage(
            &DeMiguelBrodieNormConstrainedPortfolioSpec {
                asset_1_variance_v1: 4e-200,
                asset_2_variance_v2: 1e-200,
                asset_correlation_rho12: 0.,
                ridge_norm_penalty_lambda2: 1e200 - gross,
                gross_exposure_penalty_lambda1: gross,
                asset_1_expected_return_mu1: 1e-100,
                asset_2_expected_return_mu2: 1e-100,
            },
        );
        close(r.unconstrained_gmv_weight_asset1, 0.2);
        close(r.norm_constrained_weight_asset1, 0.5);
        close(r.regularized_portfolio_variance * 1e200, 1.25);
        close(r.regularized_portfolio_sharpe_ratio, 1. / 1.25f64.sqrt());
    }
}

#[test]
fn nested_signed_holdings_satisfy_the_norm_penalty_stationarity_condition() {
    use ql_ad::Jet1;
    use ql_portfolio::*;
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let v = J::variable(Jet1::variable(Dual2::variable(2., 0)));
    let r = evaluate_demiguel_brodie_norm_constrained_minimum_variance_shrinkage(
        &DeMiguelBrodieNormConstrainedPortfolioSpec {
            asset_1_variance_v1: v,
            asset_2_variance_v2: c(1.),
            asset_correlation_rho12: c(0.),
            ridge_norm_penalty_lambda2: c(0.2),
            gross_exposure_penalty_lambda1: c(0.3),
            asset_1_expected_return_mu1: c(0.05),
            asset_2_expected_return_mu2: c(0.08),
        },
    );
    let w = r.norm_constrained_weight_asset1;
    let g = |x: J| x / (x * x + 0.01).sqrt();
    let residual = v * w + (w - 1.) + (w - 0.5) * 0.4 + (g(w) - g(c(1.) - w)) * 0.3;
    close(residual.v.dv.d2[0][0], 0.);
    close(residual.dv.dv.d2[0][0], 0.);
}

#[test]
fn characteristic_netting_matches_joint_turnover_and_zero_cost_limits() {
    use ql_portfolio::*;
    let run = |k, rho, cost| {
        evaluate_demiguel_martin_utrera_nogales_uppal_characteristic_netting(
            &DeMiguelMartinUtreraNogalesUppalNettingConfig {
                active_characteristic_count: k,
                trade_turnover_correlation: rho,
                standalone_characteristic_turnover: 0.5,
                proportional_transaction_cost: cost,
                gross_characteristic_premium: 0.08,
                relative_risk_aversion: 2.,
            },
        )
    };
    for (k, rho, scale) in [(1., 0., 1.), (4., 0., 0.5), (2., -1., 0.), (10., 1., 1.)] {
        let v = run(k, rho, 0.02);
        close(v.netted_joint_transaction_cost, 0.01 * scale);
        close(v.transaction_cost_netting_savings_ratio, 1. - scale);
        close(
            v.netted_certainty_equivalent_utility - v.unnetted_certainty_equivalent_utility,
            0.01 * (1. - scale),
        );
        for (z, count) in v
            .characteristic_count_netted_costs
            .into_iter()
            .zip([2., 5., 10., 20.])
        {
            close(z, run(count, rho, 0.02).netted_joint_transaction_cost);
        }
    }
    let z = run(4., 0., 0.);
    close(z.transaction_cost_netting_savings_ratio, 0.);
    close(z.netted_joint_transaction_cost, 0.);
}

#[test]
fn turnover_cost_uses_two_sides_and_exact_no_banding_limit() {
    use ql_portfolio::*;
    for (turn, cost, drag) in [(0.3, 50., 30.), (0., 50., 0.), (0.3, 0., 0.)] {
        let v = evaluate_novy_marx_velikov_anomaly_turnover_shrinkage(
            &NovyMarxVelikovAnomalyTurnoverSpec {
                gross_anomaly_alpha_bps: -15.,
                monthly_one_way_turnover: turn,
                effective_trading_spread_bps: cost,
                banding_mitigation_width: 0.,
                signal_persistence_rho: 0.8,
            },
        );
        close(v.unbanded_transaction_cost_drag_bps, drag);
        close(v.banded_net_anomaly_alpha_bps, -15. - drag);
        close(v.banding_alpha_improvement_bps, 0.);
    }
}

#[test]
fn predictive_appraisal_ratio_only_rewards_posterior_alpha() {
    use ql_portfolio::*;
    for unit in [1., 1e-50, 1e50] {
        let alpha = 0.25 * unit;
        let v = evaluate_pastor_stambaugh_bayesian_mispricing_alpha_shrinkage(
            &PastorStambaughAlphaShrinkageSpec {
                ols_sample_alpha_hat: alpha,
                prior_mispricing_uncertainty_sigma_alpha: unit,
                residual_idiosyncratic_volatility_sigma_eps: unit,
                sample_history_years_t_obs: 2.,
                benchmark_factor_sharpe_ratio_sr_f: 1.,
                asset_factor_beta: 2.,
                benchmark_expected_excess_return_mu_f: unit,
            },
        );
        close(
            v.posterior_predictive_information_ratio,
            0.125 / 1.5_f64.sqrt(),
        );
        close(v.posterior_expected_excess_return / unit, 2.125);
        let b = evaluate_pastor_stambaugh_factor_prior_shrinkage(
            &PastorStambaughFactorPriorShrinkageSpec {
                sample_ols_alpha_hat: alpha,
                sample_factor_beta_hat: 2.,
                residual_return_variance_sigma_eps2: unit * unit,
                prior_mispricing_std_sigma_alpha: unit,
                benchmark_excess_mean_mu_m: unit,
                benchmark_return_variance_sigma_m2: unit * unit,
                sample_length_periods_t: 2.,
                risk_aversion_gamma: 1.,
            },
        );
        close(b.pastor_shrinkage_intensity_omega, 0.5);
        close(b.posterior_shrunk_alpha / unit, 0.125);
    }
}

#[test]
fn factor_risk_and_information_vanish_without_a_shock() {
    use ql_portfolio::*;
    let r = evaluate_ferson_harvey_conditional_beta_time_varying_risk(
        &FersonHarveyConditionalBetaSpec {
            baseline_factor_beta: 2.,
            beta_macro_sensitivity: 0.1,
            baseline_risk_premium: -0.1,
            premium_macro_sensitivity: 0.2,
            macro_instrument_deviation: 0.,
            macro_instrument_volatility: 0.,
        },
    );
    close(r.predictable_return_volatility_bps, 0.);
    close(
        r.unconditional_expected_return_bps,
        r.conditional_expected_return_bps,
    );
    let r = evaluate_jagannathan_wang_conditional_human_capital_capm(
        &JagannathanWangConditionalCapmSpec {
            unconditional_market_beta: 2.,
            beta_premium_sensitivity: 0.1,
            labor_income_beta: 0.,
            unconditional_market_premium: -0.1,
            market_premium_variance: 0.,
            labor_income_risk_premium: 0.2,
        },
    );
    close(r.beta_instability_premium_bps, 0.);
    close(
        r.total_conditional_capm_return_bps,
        r.static_capm_return_bps,
    );
    let r = evaluate_chordia_roll_subrahmanyam_liquidity_commonality(
        &ChordiaRollSubrahmanyamCommonalitySpec {
            market_spread_change_bps: 0.,
            industry_spread_change_bps: 0.,
            market_liquidity_beta: 1.,
            industry_liquidity_beta: 0.5,
            market_downturn_inventory_shock: 0.,
        },
    );
    close(r.total_forecasted_spread_shift_bps, 0.);
    close(r.systematic_liquidity_variance_share, 0.);
}

#[test]
fn signed_characteristics_and_premia_preserve_direction_and_bps() {
    use ql_portfolio::*;
    let v = evaluate_daniel_hirshleifer_sun_behavioral_pead_fin_factors(
        &DanielHirshleiferSunBehavioralSpec {
            market_beta: 0.,
            pead_inattention_beta: 1.,
            fin_overconfidence_beta: 2.,
            earnings_surprise_premia: -0.01,
            financing_mispricing_premia: 0.,
        },
    );
    close(v.total_dhs_expected_excess_return_bps, -100.);
    let r = evaluate_campbell_polk_vuolteenaho_growth_or_glamour_beta(
        &CampbellPolkVuolteenahoFundamentalBetaConfig {
            firm_cash_flow_news_beta: -1.,
            firm_discount_rate_news_beta: 0.,
            book_to_market_ratio: 1.,
            icapm_risk_aversion_gamma: 2.,
            aggregate_market_variance: 0.02,
        },
    );
    close(r.total_capm_beta, -1.1);
    close(r.two_beta_icapm_premium_bps, -440.);
    let q = evaluate_hou_xue_zhang_q_factor_expected_return(&HouXueZhangInvestmentQFactorConfig {
        market_beta: 0.,
        size_me_beta: 0.,
        investment_to_assets_rate: 0.,
        return_on_equity_roe: 0.1,
        adjustment_cost_slope: 4.,
    });
    close(q.implied_marginal_q, 1.);
    let gp = evaluate_novy_marx_gross_profitability_value_hedge(&NovyMarxGrossProfitabilitySpec {
        gross_profits_to_assets: -0.1,
        book_to_market_ratio: 0.5,
        profitability_value_correlation: 0.,
        standalone_factor_volatility: 0.2,
        asset_turnover_efficiency: 1.,
    });
    close(gp.gross_profitability_premium_bps, -115.);
}

#[test]
fn rp_pca_boost_keeps_mixed_risk_and_zero_variance() {
    use ql_portfolio::*;
    let c = Dual2::<2>::from_value;
    let mut s = LettauPelgerRiskPremiumPcaSpec {
        factor_timeseries_variance: c(0.25),
        factor_mean_signal_norm_sq: Dual2::variable(0.01, 0),
        rp_pca_penalty_gamma: Dual2::variable(3., 1),
        noise_eigenvalue_threshold: c(0.04),
        aspect_ratio_n_over_t: c(0.25),
    };
    let r = evaluate_lettau_pelger_risk_premium_pca_eigenvalue(&s);
    close(r.rp_pca_boosted_eigenvalue.val, 0.29);
    close(r.rp_pca_boosted_eigenvalue.d2[0][1], 1.);
    close(r.signal_to_noise_boost_ratio.d2[0][1], 4.);
    assert!(r.factor_recovery_correlation.val.is_nan());
    s.factor_timeseries_variance = c(0.);
    let r = evaluate_lettau_pelger_risk_premium_pca_eigenvalue(&s);
    close(r.standard_pca_eigenvalue.val, 0.);
    close(r.rp_pca_boosted_eigenvalue.val, 0.04);
    assert!(r.signal_to_noise_boost_ratio.val.is_nan());
    s.rp_pca_penalty_gamma = c((-1_f64).next_down());
    assert!(
        evaluate_lettau_pelger_risk_premium_pca_eigenvalue(&s)
            .rp_pca_boosted_eigenvalue
            .val
            .is_nan()
    );
}

#[test]
fn canonical_evidence_and_signed_premium_have_separate_limits() {
    use ql_portfolio::*;
    let c = Dual2::<3>::from_value;
    let run = |r2, t, eta| {
        evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol(
            &PukthuanthongRollSubrahmanyamCcaSpec {
                squared_canonical_correlation: Dual2::variable(r2, 0),
                canonical_variate_fmb_t_stat: Dual2::variable(t, 1),
                principal_component_count: c(3.),
                sample_observations: c(12.),
                weak_factor_noise_ratio: Dual2::variable(eta, 2),
            },
        )
    };
    let r = run(0.5, -3., 0.25);
    close(r.bartlett_cca_chi_square.val, 8.5 * 2_f64.ln());
    close(r.bartlett_cca_chi_square.d1[0], 17.);
    close(r.bartlett_cca_chi_square.d2[0][0], 34.);
    close(r.shrunk_canonical_sharpe_ratio.val, -2.4);
    close(r.shrunk_canonical_sharpe_ratio.d2[1][2], -0.64);
    assert!(r.genuine_factor_identification_prob.val.is_nan());
    assert!(r.spurious_variance_reduction_pct.val.is_nan());
    for (r2, eta, expected) in [(0., 0., 0.), (0., 0.1, 0.), (0.5, 0., -3.), (1., 0., -3.)] {
        close(
            run(r2, -3., eta).shrunk_canonical_sharpe_ratio.val,
            expected,
        );
    }
    assert_eq!(run(1., 0., 0.).bartlett_cca_chi_square.val, f64::INFINITY);
    assert!(
        run(1_f64.next_up(), 0., 0.)
            .bartlett_cca_chi_square
            .val
            .is_nan()
    );
    assert!(run(0.5, 0., -1.).shrunk_canonical_sharpe_ratio.val.is_nan());
}

#[test]
fn canonical_evidence_is_two_sided_and_the_premium_has_a_sign() {
    use ql_portfolio::*;
    let run = |t| {
        evaluate_pukthuanthong_roll_subrahmanyam_cca_factor_protocol(
            &PukthuanthongRollSubrahmanyamCcaSpec {
                squared_canonical_correlation: 0.25,
                canonical_variate_fmb_t_stat: t,
                principal_component_count: 3.,
                sample_observations: 120.,
                weak_factor_noise_ratio: 0.1,
            },
        )
    };
    let (a, b) = (run(-3.), run(3.));
    close(
        a.shrunk_canonical_sharpe_ratio,
        -b.shrunk_canonical_sharpe_ratio,
    );
    close(a.bartlett_cca_chi_square, b.bartlett_cca_chi_square);
    assert!(a.genuine_factor_identification_prob.is_nan());
    assert!(b.genuine_factor_identification_prob.is_nan());
    assert!(a.spurious_variance_reduction_pct.is_nan());
}

#[test]
fn one_stock_and_zero_spline_limits_are_exact() {
    use ql_portfolio::*;
    let v = evaluate_campbell_lettau_malkiel_xu_hierarchical_variance_decomposition(
        &CampbellLettauMalkielXuSpec {
            market_volatility_sigma_m: 0.1,
            industry_residual_volatility_sigma_ind: 0.2,
            firm_idiosyncratic_volatility_sigma_firm: 0.3,
            industry_herfindahl_index_h_ind: 1.,
            portfolio_stock_count_n: 1.,
        },
    );
    close(v.finite_n_portfolio_volatility, 0.14_f64.sqrt());
    close(v.implied_average_pairwise_correlation, 0.05 / 0.14);
    let v = evaluate_freyberger_neuhierl_weber_nonparametric_characteristics(
        &FreybergerNeuhierlWeberNonparametricSpec {
            characteristic_quantile_c: 0.4,
            linear_characteristic_slope_b1: 0.,
            extreme_tail_spline_curvature_b2: 0.,
            knot_threshold_tau_k: 0.6,
            group_lasso_penalty_lambda_g: 0.01,
            adaptive_weight_exponent_nu: 1.,
        },
    );
    close(v.spline_group_l2_norm, 0.);
    close(v.adaptive_group_lasso_shrinkage_factor, 0.);
}

#[test]
fn log_utility_and_no_omitted_debt_have_no_hedge_or_proxy_bias() {
    use ql_portfolio::*;
    let v =
        evaluate_campbell_viceira_intertemporal_hedging_saa(&CampbellViceiraIntertemporalSaaSpec {
            current_expected_excess_return_xt: -0.04,
            long_run_excess_return_xbar: 0.03,
            predictor_persistence_phi: 0.7,
            return_volatility_sigma_r: 0.1,
            predictor_volatility_sigma_x: 0.08,
            return_predictor_corr_rho: -0.4,
            relative_risk_aversion_gamma: 1.,
            wealth_consumption_rho_w: 0.95,
        });
    close(v.intertemporal_hedging_demand, 0.);
    close(v.certainty_equivalent_welfare_gain, 0.);
    let r = evaluate_ferguson_shockley_debt_proxy_beta_anomaly(&FergusonShockleyDebtProxySpec {
        firm_asset_beta: 0.5,
        firm_debt_to_equity_ratio: 0.4,
        omitted_market_debt_weight: 0.,
        omitted_debt_beta_loading: 0.6,
        true_market_risk_premium: 0.,
    });
    close(r.spurious_leverage_alpha_bps, 0.);
    close(r.true_levered_equity_beta, r.equity_proxy_measured_beta);
    close(r.equilibrium_equity_excess_return, 0.);
}

#[test]
fn entropic_portfolio_scales_gaussian_risk_and_nets_the_fractional_tail() {
    type D = Dual2<1>;
    let c = D::from_f64;
    let x = D::variable(1., 0);
    for h in [1e-180, 1., 1e180] {
        let s = Spec {
            scenario_returns: vec![vec![-x * h], vec![x * h]],
            scenario_probabilities: vec![c(0.5); 2],
            initial_weights: vec![c(1.)],
            tail_alpha: c(0.25),
            risk_aversion_lambda: c(0.),
        };
        let r = ql_portfolio::try_evaluate_ahmadi_javid_entropic_var_portfolio(&s).unwrap();
        let sigma = (2. * 4_f64.ln()).sqrt();
        close(r.gaussian_analytical_evar.val / h, sigma);
        close(r.gaussian_analytical_evar.d1[0] / h, sigma);
        close(r.empirical_cvar.val / h, 1.);
    }
    for h in [1e12, 1e20, 1e180] {
        let s = Spec {
            scenario_returns: vec![vec![c(-h)], vec![-x], vec![c(h)], vec![c(2. * h)]],
            scenario_probabilities: vec![c(0.25); 4],
            initial_weights: vec![c(1.)],
            tail_alpha: c(0.75),
            risk_aversion_lambda: c(0.),
        };
        let r = ql_portfolio::try_evaluate_ahmadi_javid_entropic_var_portfolio(&s).unwrap();
        close(r.empirical_cvar.val, 1. / 3.);
        close(r.empirical_cvar.d1[0], 1. / 3.);
    }
}

#[test]
fn rejected_entropic_update_does_not_leave_trial_risk_on_the_tape() {
    use ql_ad::TapeVar;
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let s = Spec {
        scenario_returns: vec![vec![c(-1.), c(0.)], vec![c(0.), c(-1.)]],
        scenario_probabilities: vec![c(0.4), c(0.6)],
        initial_weights: vec![c(0.6), c(0.4)],
        tail_alpha: c(0.1),
        risk_aversion_lambda: TapeScope::with_active(|t| t.input(1e6)),
    };
    let before = TapeScope::with_active(|t| t.len());
    let r = ql_portfolio::try_evaluate_ahmadi_javid_entropic_var_portfolio(&s).unwrap();
    close(r.evar_optimized_weights[0].val(), 0.6);
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
}

#[test]
fn bekk_keeps_intercept_and_mixed_risk_when_innovations_cancel() {
    use ql_portfolio::{TsayBekkGarchSpilloverSpec, evaluate_tsay_bekk_garch_volatility_spillover};
    type D = Dual2<2>;
    let c = D::from_f64;
    let a = D::variable(0.125, 0);
    let b = D::variable(-0.125, 1);
    let unit = [[c(1.), c(0.)], [c(0.), c(1.)]];
    for h in [1e12, 1e20, 1e120] {
        let s = TsayBekkGarchSpilloverSpec {
            chol_c: unit,
            arch_a: [[a, b], [c(0.); 2]],
            garch_b: [[c(0.); 2]; 2],
            initial_cov: unit,
            return_innovations: vec![[c(h); 2]],
        };
        let r = evaluate_tsay_bekk_garch_volatility_spillover(&s);
        // H₁ = diag(1+(a+b)² h², 1).
        close(r.terminal_var_asset1.val, 1.);
        close(r.terminal_dynamic_correlation.val, 0.);
        close(r.terminal_cov_determinant.val, 1.);
        close(r.terminal_cov_determinant.d1[0], 0.);
        close(r.terminal_cov_determinant.d2[0][1] / h / h, 2.);
    }
}

#[test]
fn bekk_gaussian_score_uses_the_positive_determinant_before_rounding() {
    use ql_portfolio::{TsayBekkGarchSpilloverSpec, evaluate_tsay_bekk_garch_volatility_spillover};
    for k in [10, 18, 24, 26] {
        let z = 2f64.powi(-k);
        let mut s = TsayBekkGarchSpilloverSpec {
            chol_c: [[1., 0.], [0., 1.]],
            arch_a: [[0.; 2]; 2],
            garch_b: [[0.; 2]; 2],
            initial_cov: [[1. + z, 1.], [1., 1. - z + z * z]],
            return_innovations: vec![],
        };
        // For this exact binary input, det(H₀)=z³ and eᵀ H₀⁻¹ e=z³ at e=(z²,z²).
        let initial = evaluate_tsay_bekk_garch_volatility_spillover(&s);
        assert_eq!(initial.terminal_cov_determinant, z * z * z);
        for unit in [2f64.powi(-450), 1., 2f64.powi(450)] {
            s.initial_cov =
                [[1. + z, 1.], [1., 1. - z + z * z]].map(|r| r.map(|v| v * unit * unit));
            s.return_innovations = vec![[z * z * unit; 2]];
            let r = evaluate_tsay_bekk_garch_volatility_spillover(&s);
            let ll = -(2. * std::f64::consts::PI).ln()
                - 0.5 * ((z * z * z).ln() + z * z * z)
                - 2. * unit.ln();
            close(r.bivariate_gaussian_log_likelihood, ll);
        }
    }
}
#[test]
fn cotton_comparison_rejects_bad_damping_and_aspect_ratio() {
    use ql_portfolio::{CottonSchurHrpRmtNcoSpec, evaluate_cotton_schur_hrp_and_rmt_nco};
    let covariance_4x4 =
        core::array::from_fn(|i| core::array::from_fn(|j| if i == j { 1. } else { 0. }));
    let run = |gamma, q| {
        evaluate_cotton_schur_hrp_and_rmt_nco(&CottonSchurHrpRmtNcoSpec {
            covariance_4x4,
            schur_gamma: gamma,
            sample_aspect_ratio_q: q,
        })
    };
    for (gamma, q) in [
        (0_f64.next_down(), 0.5),
        (1_f64.next_up(), 0.5),
        (f64::NAN, 0.5),
        (0.5, -1.),
        (0.5, f64::NAN),
    ] {
        let r = run(gamma, q);
        assert!(r.schur_hrp_portfolio_variance.is_nan());
        assert!(r.marchenko_pastur_upper_edge.is_nan());
    }
    close(run(0., 0.).marchenko_pastur_upper_edge, 1.);
}

#[test]
fn bekk_requires_positive_definite_symmetric_states_and_finite_risk() {
    use ql_portfolio::{
        TsayBekkGarchSpilloverSpec, evaluate_tsay_bekk_garch_volatility_spillover as forecast,
    };
    let c = Dual2::<1>::from_f64;
    let eye = [[c(1.), c(0.)], [c(0.), c(1.)]];
    let mut s = TsayBekkGarchSpilloverSpec {
        chol_c: eye,
        arch_a: [[c(0.); 2]; 2],
        garch_b: eye,
        initial_cov: eye,
        return_innovations: vec![[c(1.); 2]],
    };
    for (a, b) in [(2., 0.), (1., 1.), (2., 2.)] {
        s.initial_cov = [[c(1.), c(a)], [c(b), c(1.)]];
        let r = forecast(&s);
        assert!(r.bivariate_gaussian_log_likelihood.val.is_nan());
        assert!(r.terminal_var_asset1.val.is_nan());
    }
    s.initial_cov = eye;
    s.arch_a[0][0].d2[0][0] = f64::INFINITY;
    assert!(forecast(&s).bivariate_gaussian_log_likelihood.val.is_nan());
}

#[test]
fn singular_bekk_forecast_discards_the_earlier_score_on_tape() {
    use ql_portfolio::{TsayBekkGarchSpilloverSpec, evaluate_tsay_bekk_garch_volatility_spillover};
    let _guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(1.));
    let c = ql_ad::TapeVar::from_f64;
    let eye = [[c(1.), c(0.)], [c(0.), c(1.)]];
    let before = TapeScope::with_active(|t| t.len());
    // The first innovation has a valid score, then H₁=e eᵀ is singular.
    let r = evaluate_tsay_bekk_garch_volatility_spillover(&TsayBekkGarchSpilloverSpec {
        chol_c: [[c(0.); 2]; 2],
        arch_a: eye,
        garch_b: [[c(0.); 2]; 2],
        initial_cov: eye,
        return_innovations: vec![[x, x]],
    });
    assert!(r.bivariate_gaussian_log_likelihood.val.is_nan());
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
}

#[test]
fn spectral_density_cancels_variance_units_before_multiplication_by_pi() {
    use ql_portfolio::{
        LedoitWolfNonlinearEigenvalueShrinkageSpec,
        evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage,
    };
    type D = Dual2<1>;
    let x = D::variable(0., 0) * 0.25 + 1.;
    let expected = x / (x * x * 0.81 + 0.01);
    for unit in [1., 1e-300, 1e308] {
        let r = evaluate_ledoit_wolf_analytical_nonlinear_eigenvalue_shrinkage(
            &LedoitWolfNonlinearEigenvalueShrinkageSpec {
                sample_eigenvalue_lambda: x * unit,
                concentration_ratio_c: D::from_value(0.9),
                bulk_spectral_mean_bar_lambda: D::from_value(0.5 * unit),
                local_spectral_density_f: D::from_value(1. / std::f64::consts::PI / unit),
                hilbert_transform_stieltjes_h: D::zero(),
                tail_regularization_weight_xi: D::zero(),
            },
        );
        close(r.complex_stieltjes_denominator_modulus_sq.val, 0.82);
        let y = r.nonlinear_shrunk_eigenvalue;
        close(y.val / unit, expected.val);
        close(y.d1[0] / unit, expected.d1[0]);
        close(y.d2[0][0] / unit, expected.d2[0][0]);
        close(r.shrunk_precision_eigenvalue.val * unit, 0.82);
    }
}

#[test]
fn elastic_net_sharpe_is_invariant_to_return_units() {
    use ql_portfolio::{
        KozakNagelSantoshSdfEigenShrinkageSpec, evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage,
    };
    let c = Dual2::<1>::from_value;
    let x = Dual2::<1>::variable(2., 0);
    let b = (x - 0.1) * 0.5;
    let expected = (b * x + 0.6) / (b * b + 0.18).sqrt();
    for unit in [1., 1e-154, 1e154] {
        let v = c(unit * unit);
        let r = evaluate_kozak_nagel_santosh_sdf_eigen_shrinkage(
            &KozakNagelSantoshSdfEigenShrinkageSpec {
                pc1_eigenvalue_d1: v,
                pc2_eigenvalue_d2: v * 0.5,
                pc1_mean_return_mu1: x * unit,
                pc2_mean_return_mu2: c(-unit),
                ridge_l2_penalty_gamma2: v,
                lasso_l1_penalty_gamma1: c(0.1 * unit),
            },
        );
        close(r.shrunk_pc1_sdf_weight.val * unit, 0.95);
        close(r.shrunk_pc2_sdf_weight.val * unit, -0.6);
        close(r.unregularized_squared_sharpe.val, 6.);
        let y = r.regularized_sdf_sharpe_ratio;
        close(y.val, expected.val);
        close(y.d1[0], expected.d1[0]);
        close(y.d2[0][0], expected.d2[0][0]);
    }
}
#[test]
fn single_asset_spanning_matches_restricted_regression_residuals() {
    use ql_portfolio::*;
    // Two orthogonal zero-mean contrasts give an exact regression over
    // eight observations. Fit the zero-intercept model independently.
    let f = [0.375, -0.125].repeat(4);
    let r: Vec<_> = f
        .iter()
        .enumerate()
        .map(|(i, x)| 0.0625 + 1.5 * x + if i % 4 < 2 { 0.5 } else { -0.5 })
        .collect();
    let slope =
        f.iter().zip(&r).map(|(x, y)| x * y).sum::<f64>() / f.iter().map(|x| x * x).sum::<f64>();
    let rss = |a: f64, b: f64| {
        f.iter()
            .zip(&r)
            .map(|(x, y)| (y - a - b * x).powi(2))
            .sum::<f64>()
    };
    let unrestricted = rss(0.0625, 1.5);
    let variance = unrestricted / 8.;
    let spec = BarillasShankenFactorComparisonSpec {
        benchmark_factor_squared_sharpe_theta_a2: 0.25,
        candidate_factor_spanning_alpha: 0.0625,
        candidate_factor_residual_volatility_sigma_e: variance.sqrt(),
        sample_size_t: 8.,
        prior_variance_multiplier_c: 2.,
    };
    let bs = try_evaluate_barillas_shanken_nested_factor_model_squared_sharpe(&spec, 1).unwrap();
    let restricted = rss(0., slope);
    let ratio = restricted / unrestricted;
    close(bs.spanning_grs_f_statistic, 6. * (ratio - 1.));
    // Prior multiplier two gives one third of the restriction penalty.
    let marginal = unrestricted + (restricted - unrestricted) / 3.;
    close(
        bs.log_bayes_factor_augmented_vs_benchmark,
        3.5 * (restricted / marginal).ln() - 0.5 * 3_f64.ln(),
    );
    let legacy = evaluate_barillas_shanken_nested_factor_model_squared_sharpe(&spec);
    close(legacy.squared_sharpe_ratio_increment, 0.015625);
    assert!(legacy.log_bayes_factor_augmented_vs_benchmark.is_nan());
    assert!(legacy.spanning_grs_f_statistic.is_nan());

    // With one benchmark the joint null fixes the intercept and slope.
    let spec = HubermanKandelSpanningSpec {
        regression_alpha_intercept: 0.0625,
        beta_sum_deviation_from_unity: 0.5,
        residual_idiosyncratic_variance: variance,
        benchmark_squared_sharpe: 0.25,
        sample_size_t: 8.,
    };
    let hk = try_evaluate_huberman_kandel_mean_variance_spanning_test(&spec, 1, 2., 16.).unwrap();
    close(
        hk.huberman_kandel_spanning_f_stat,
        3. * (rss(0., 1.) / unrestricted - 1.),
    );
    close(
        hk.tangency_sharpe_expansion,
        bs.squared_sharpe_ratio_increment,
    );
    close(
        hk.augmented_max_sharpe_ratio.powi(2),
        bs.augmented_model_squared_sharpe,
    );
    let legacy = evaluate_huberman_kandel_mean_variance_spanning_test(&spec);
    close(legacy.gmv_frontier_shift_metric, 1.);
    assert!(legacy.huberman_kandel_spanning_f_stat.is_nan());
}

#[test]
fn spanning_statistics_preserve_return_units_and_mixed_risk() {
    use ql_portfolio::*;
    let c = Dual2::<2>::from_value;
    for unit in [1e-120, 1., 1e120] {
        let bs = try_evaluate_barillas_shanken_nested_factor_model_squared_sharpe(
            &BarillasShankenFactorComparisonSpec {
                benchmark_factor_squared_sharpe_theta_a2: c(0.25),
                candidate_factor_spanning_alpha: c(0.2 * unit),
                candidate_factor_residual_volatility_sigma_e: c(0.5 * unit),
                sample_size_t: c(100.),
                prior_variance_multiplier_c: Dual2::variable(2., 0),
            },
            3,
        )
        .unwrap();
        let log_bf = bs.log_bayes_factor_augmented_vs_benchmark;
        let x = 0.128;
        let d = 3. * (3. + x);
        close(bs.spanning_grs_f_statistic.val, 96. * x);
        close(log_bf.val, 3.265_927_880_120_188);
        close(log_bf.d1[0], 48.5 * x / d - 1. / 6.);
        close(log_bf.d2[0][0], 1. / 18. - 48.5 * x * (6. + x) / (d * d));

        let hk = try_evaluate_huberman_kandel_mean_variance_spanning_test(
            &HubermanKandelSpanningSpec {
                regression_alpha_intercept: Dual2::variable(0.2, 0) * unit,
                beta_sum_deviation_from_unity: Dual2::variable(0.1, 1),
                residual_idiosyncratic_variance: c(0.25 * unit * unit),
                benchmark_squared_sharpe: c(0.25),
                sample_size_t: c(100.),
            },
            3,
            c(0.25 / unit),
            c(1. / unit / unit),
        )
        .unwrap();
        // Direct inversion of G = [[1.25, .25], [.25, 1]] at unit scale.
        let f = hk.huberman_kandel_spanning_f_stat;
        let a = 48. / 0.25 / (1.25 - 0.25 * 0.25);
        close(f.val, a * (0.2 * 0.2 + 0.5 * 0.2 * 0.1 + 1.25 * 0.1 * 0.1));
        close(f.d1[0], a * (0.4 + 0.5 * 0.1));
        close(f.d2[0][1], a * 0.5);
        close(hk.gmv_frontier_shift_metric.val * unit * unit, 0.04);
    }
}

#[test]
fn checked_spanning_rejects_bad_counts_and_inconsistent_benchmark_moments() {
    use SpanningTestError::{InvalidMoments, InvalidSampleSize, NonFiniteInput, NonFiniteResult};
    use ql_portfolio::*;
    let mut spec = BarillasShankenFactorComparisonSpec {
        benchmark_factor_squared_sharpe_theta_a2: 0.,
        candidate_factor_spanning_alpha: 0.,
        candidate_factor_residual_volatility_sigma_e: 0.25,
        sample_size_t: 100.,
        prior_variance_multiplier_c: 0.,
    };
    let solve = try_evaluate_barillas_shanken_nested_factor_model_squared_sharpe;
    let r = solve(&spec, 1).unwrap();
    close(r.spanning_grs_f_statistic, 0.);
    close(r.log_bayes_factor_augmented_vs_benchmark, 0.);
    for k in [0, 99, usize::MAX] {
        assert_eq!(solve(&spec, k), Err(InvalidSampleSize));
    }
    spec.sample_size_t = 80.5;
    assert_eq!(solve(&spec, 3), Err(InvalidSampleSize));
    spec.sample_size_t = 80.;
    spec.prior_variance_multiplier_c = -0.1;
    assert_eq!(solve(&spec, 3), Err(InvalidMoments));
    spec.prior_variance_multiplier_c = 2.;
    spec.candidate_factor_spanning_alpha = f64::MAX;
    assert_eq!(solve(&spec, 3), Err(NonFiniteResult));

    let _guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.25));
    let c = ql_ad::TapeVar::from_f64;
    let s = HubermanKandelSpanningSpec {
        regression_alpha_intercept: c(0.),
        beta_sum_deviation_from_unity: c(0.),
        residual_idiosyncratic_variance: c(1.),
        benchmark_squared_sharpe: x,
        sample_size_t: c(100.),
    };
    let hk = try_evaluate_huberman_kandel_mean_variance_spanning_test;
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(hk(&s, 3, c(1.), c(1.)), Err(InvalidMoments));
    assert_eq!(hk(&s, 1, c(0.), c(1.)), Err(InvalidMoments));
    assert_eq!(hk(&s, 3, c(f64::NAN), c(1.)), Err(NonFiniteInput));
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
}

#[test]
fn three_fund_utility_matches_the_unoptimized_wishart_objective() {
    use ql_portfolio::{KanZhouThreeFundCombineSpec, evaluate_kan_zhou_three_fund_combine};
    let run = |t, theta, gmv, equal| {
        evaluate_kan_zhou_three_fund_combine(&KanZhouThreeFundCombineSpec {
            sample_sharpe_squared_theta2: theta,
            gmv_sharpe_squared_theta_g2: gmv,
            equal_weight_sharpe_squared_theta_ew2: equal,
            number_of_assets_n: 25.,
            sample_observations_t: t,
            risk_aversion_gamma: 3.,
        })
    };
    for gmv in [0., 0.12, 0.28] {
        let r = run(120., 0.28, gmv, 0.16);
        // Equation (58), with the GMV multiplier expressed per unit GMV mean.
        let first = 120. / 93.;
        let second = 120. * 120. * 118. / (94. * 93. * 91.);
        let objective = |c: f64, d: f64| {
            (first * (0.28 * c + gmv * d)
                - 0.5 * second * ((0.28 + 25. / 120.) * c * c + gmv * (2. * c * d + d * d)))
                / 3.
        };
        let c = r.kan_zhou_tangency_shrinkage_weight_c1;
        let d = r.kan_zhou_gmv_combine_weight_c2;
        close(r.plug_in_expected_out_of_sample_utility, objective(1., 0.));
        close(c + d, first / second);
        close(first * 0.28, second * ((0.28 + 25. / 120.) * c + gmv * d));
        close(r.three_fund_expected_out_of_sample_utility, objective(c, d));
        close(
            r.estimation_risk_utility_gain,
            objective(c, d) - objective(1., 0.),
        );
        close(
            run(120., 0.28, gmv, 0.05).three_fund_expected_out_of_sample_utility,
            objective(c, d),
        );
        assert!(r.demiguel_equal_weight_blend_c3.is_nan());
    }
    close(
        run(120., 0.22, 0.12, 0.14).critical_sample_length_for_plug_in,
        464.,
    );
}
