#![allow(dead_code, unused_imports)]
use super::*;

#[cfg(test)]
mod domain_suite_35_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn nco_weights_sum() {
        let s = LopezDePradoNcoDenoisedSpec {
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            expected_returns: vec![0.05, 0.06],
            sample_ratio_q: 2.0,
            denoising_alpha: 0.5,
            num_clusters: 2,
        };
        let r = solve_lopez_de_prado_denoised_nco_allocation(&s);
        assert!((r.nco_optimal_weights.iter().sum::<f64>() - 1.0).abs() < 1e-8);
        assert!((r.nco_optimal_weights[0] - r.nco_optimal_weights[1]).abs() > 1e-8);
        assert!(r.denoised_condition_number <= r.raw_condition_number + 1e-8);
    }

    #[test]
    fn dual_fd_parity() {
        fn mk<T: Real>(x: T) -> LopezDePradoNcoDenoisedSpec<T> {
            LopezDePradoNcoDenoisedSpec {
                covariance: vec![
                    vec![T::from_f64(0.04), T::from_f64(0.01)],
                    vec![T::from_f64(0.01), T::from_f64(0.09)],
                ],
                expected_returns: vec![x, T::from_f64(0.06)],
                sample_ratio_q: T::from_f64(2.0),
                denoising_alpha: T::from_f64(0.5),
                num_clusters: 2,
            }
        }
        let h = 1e-5;
        let fd = (solve_lopez_de_prado_denoised_nco_allocation(&mk(0.05 + h))
            .nco_portfolio_volatility
            .val()
            - solve_lopez_de_prado_denoised_nco_allocation(&mk(0.05 - h))
                .nco_portfolio_volatility
                .val())
            / (2.0 * h);
        let ad = solve_lopez_de_prado_denoised_nco_allocation(&mk(Dual::<1>::variable(0.05, 0)))
            .nco_portfolio_volatility;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_26_tests {
    use super::*;
    #[test]
    fn suite26_hrp_diagonal_inverse_variance() {
        let c = vec![vec![0.04, 0.0], vec![0.0, 0.09]];
        let w = hierarchical_risk_parity_weights(&c);
        assert!((w[0] - 0.09 / 0.13).abs() < 1e-12);
        assert!((w[1] - 0.04 / 0.13).abs() < 1e-12);
    }
}

#[cfg(test)]
mod domain_suite_25_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn robust_markowitz_dual_matches_fd_in_mu_and_kappa() {
        let eval_f64 = |mu0: f64, kappa: f64| {
            robust_markowitz_weights(&RobustMarkowitzSpec {
                covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                return_uncertainty_cov: vec![vec![0.02, 0.005], vec![0.005, 0.03]],
                expected_returns: vec![mu0, 0.04],
                risk_aversion: 2.5,
                uncertainty_radius: kappa,
                lower_bounds: vec![0.0, 0.0],
                upper_bounds: vec![1.0, 1.0],
            })[0]
        };
        let w_ad = robust_markowitz_weights(&RobustMarkowitzSpec {
            covariance: vec![
                vec![Dual::<2>::from_value(0.04), Dual::<2>::from_value(0.01)],
                vec![Dual::<2>::from_value(0.01), Dual::<2>::from_value(0.09)],
            ],
            return_uncertainty_cov: vec![
                vec![Dual::<2>::from_value(0.02), Dual::<2>::from_value(0.005)],
                vec![Dual::<2>::from_value(0.005), Dual::<2>::from_value(0.03)],
            ],
            expected_returns: vec![Dual::<2>::variable(0.07, 0), Dual::<2>::from_value(0.04)],
            risk_aversion: Dual::<2>::from_value(2.5),
            uncertainty_radius: Dual::<2>::variable(0.15, 1),
            lower_bounds: vec![Dual::<2>::from_value(0.0), Dual::<2>::from_value(0.0)],
            upper_bounds: vec![Dual::<2>::from_value(1.0), Dual::<2>::from_value(1.0)],
        })[0];
        let h = 1e-6;
        let fd_mu0 = (eval_f64(0.07 + h, 0.15) - eval_f64(0.07 - h, 0.15)) / (2.0 * h);
        let fd_kap = (eval_f64(0.07, 0.15 + h) - eval_f64(0.07, 0.15 - h)) / (2.0 * h);
        assert!((w_ad.d[0] - fd_mu0).abs() < 1e-6);
        assert!((w_ad.d[1] - fd_kap).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_27_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn gerber_rmt_nco() {
        let r = vec![
            vec![0.01, 0.02],
            vec![-0.02, -0.01],
            vec![0.03, 0.02],
            vec![-0.01, -0.02],
        ];
        let g = gerber_covariance_matrix(&r, 0.5, 1e-3).unwrap();
        assert!(g[0][0] > 0.0 && (g[0][1] - g[1][0]).abs() < 1e-12);
        let c = vec![
            vec![0.04, 0.01, 0., 0.],
            vec![0.01, 0.09, 0., 0.],
            vec![0., 0., 0.16, 0.02],
            vec![0., 0., 0.02, 0.25],
        ];
        let w = nested_clustered_optimization_weights(&NestedClusteredOptimizationSpec {
            covariance: c.clone(),
            expected_returns: None,
            risk_aversion: 1.0,
            num_clusters: 2,
        });
        let mv = markowitz_minimum_variance_weights(&c);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-10);
        for i in 0..4 {
            assert!((w[i] - mv[i]).abs() < 1e-10);
        }
        let h = 1e-5;
        let eval_rmt = |x01: f64| {
            let mut c2 = c.clone();
            c2[0][1] = x01;
            c2[1][0] = x01;
            marchenko_pastur_denoise_covariance(&c2, 12).unwrap()[0][1]
        };
        let fd_rmt = (eval_rmt(0.01 + h) - eval_rmt(0.01 - h)) / (2.0 * h);
        type D = Dual<1>;
        let mut cd: Vec<Vec<D>> = c
            .iter()
            .map(|row| row.iter().map(|&v| D::from_value(v)).collect())
            .collect();
        cd[0][1] = D::variable(0.01, 0);
        cd[1][0] = D::variable(0.01, 0);
        let rmt_d = marchenko_pastur_denoise_covariance(&cd, 12).unwrap();
        assert!((rmt_d[0][1].d[0] - fd_rmt).abs() < 1e-5);
        let eval_nco0 = |x01: f64| {
            let mut c2 = c.clone();
            c2[0][1] = x01;
            c2[1][0] = x01;
            nested_clustered_optimization_weights(&NestedClusteredOptimizationSpec {
                covariance: c2,
                expected_returns: None,
                risk_aversion: 1.0,
                num_clusters: 2,
            })[0]
        };
        let fd_nco = (eval_nco0(0.01 + h) - eval_nco0(0.01 - h)) / (2.0 * h);
        let nco_d = nested_clustered_optimization_weights(&NestedClusteredOptimizationSpec {
            covariance: cd,
            expected_returns: None,
            risk_aversion: D::one(),
            num_clusters: 2,
        });
        assert!((nco_d[0].d[0] - fd_nco).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_29_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn idzorek_boundary_limits_and_kelly_ad() {
        let cov = vec![vec![0.04, 0.01], vec![0.01, 0.09]];
        let w_mkt = vec![0.6, 0.4];
        let mut s = IdzorekBlackLittermanSpec {
            covariance: cov.clone(),
            market_weights: w_mkt.clone(),
            risk_aversion: 2.5,
            tau: 0.05,
            view_matrix: vec![vec![1.0, -1.0]],
            view_returns: vec![0.03],
            view_confidences: vec![0.0],
        };
        let p0 = idzorek_black_litterman_posterior(&s);
        assert!((p0.weights[0] - w_mkt[0]).abs() < 1e-12);
        assert!((p0.weights[1] - w_mkt[1]).abs() < 1e-12);

        s.view_confidences = vec![1.0];
        let p1 = idzorek_black_litterman_posterior(&s);
        let view_realized = p1.expected_returns[0] - p1.expected_returns[1];
        assert!((view_realized - 0.03).abs() < 1e-12);

        let h = 1e-5;
        let eval_c = |c_val: f64| {
            let mut sp = s.clone();
            sp.view_confidences = vec![c_val];
            idzorek_black_litterman_posterior(&sp).weights[0]
        };
        let fd = (eval_c(0.65 + h) - eval_c(0.65 - h)) / (2.0 * h);
        type D = Dual<1>;
        let sd = IdzorekBlackLittermanSpec {
            covariance: vec![
                vec![D::from_value(0.04), D::from_value(0.01)],
                vec![D::from_value(0.01), D::from_value(0.09)],
            ],
            market_weights: vec![D::from_value(0.6), D::from_value(0.4)],
            risk_aversion: D::from_value(2.5),
            tau: D::from_value(0.05),
            view_matrix: vec![vec![D::one(), -D::one()]],
            view_returns: vec![D::from_value(0.03)],
            view_confidences: vec![D::variable(0.65, 0)],
        };
        let ad = idzorek_black_litterman_posterior(&sd).weights[0];
        assert!((ad.d[0] - fd).abs() < 1e-6);

        let kelly = kelly_fractional_allocation(&KellyAllocationSpec {
            expected_returns: vec![0.08, 0.11],
            covariance: cov,
            risk_free_rate: 0.03,
            max_kelly_fraction: 0.5,
            max_drawdown_limit: 0.20,
            drawdown_tail_prob: 0.10,
        });
        let kelly_tighter = kelly_fractional_allocation(&KellyAllocationSpec {
            expected_returns: vec![0.08, 0.11],
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            risk_free_rate: 0.03,
            max_kelly_fraction: 0.5,
            max_drawdown_limit: 0.10,
            drawdown_tail_prob: 0.10,
        });
        assert!(kelly.effective_kelly_fraction > 0.0 && kelly.effective_kelly_fraction < 0.5);
        assert!(kelly_tighter.effective_kelly_fraction < kelly.effective_kelly_fraction);
        assert!(kelly.expected_log_growth_rate > 0.03);
    }
}

#[cfg(test)]
mod domain_suite_30_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn entropy_pooling_view_satisfaction_weights_and_ad() {
        let s_prior = EntropyPoolingSpec {
            scenario_returns: vec![vec![0.08, 0.02], vec![-0.04, 0.06], vec![0.02, -0.03]],
            prior_probs: vec![1.0 / 3.0; 3],
            view_matrix: vec![vec![0.08, -0.04, 0.02]],
            view_targets: vec![0.02],
            risk_aversion: 2.5,
        };
        let r0 = entropy_pooling_posterior(&s_prior);
        assert!(r0.kl_divergence.abs() < 1e-12);

        let mut s_view = s_prior.clone();
        s_view.view_targets = vec![0.04];
        let r1 = entropy_pooling_posterior(&s_view);
        assert!(r1.kl_divergence > 0.0);
        assert!((r1.posterior_mean[0] - 0.04).abs() < 1e-10);
        assert!(r1.weights[0].abs() > 0.0);

        let h = 1e-5;
        let eval_b = |b: f64| {
            let mut sp = s_view.clone();
            sp.view_targets = vec![b];
            entropy_pooling_posterior(&sp).weights[0]
        };
        let fd = (eval_b(0.04 + h) - eval_b(0.04 - h)) / (2.0 * h);
        type D = Dual<1>;
        let sd = EntropyPoolingSpec {
            scenario_returns: vec![
                vec![D::from_value(0.08), D::from_value(0.02)],
                vec![D::from_value(-0.04), D::from_value(0.06)],
                vec![D::from_value(0.02), D::from_value(-0.03)],
            ],
            prior_probs: vec![D::from_value(1.0 / 3.0); 3],
            view_matrix: vec![vec![
                D::from_value(0.08),
                D::from_value(-0.04),
                D::from_value(0.02),
            ]],
            view_targets: vec![D::variable(0.04, 0)],
            risk_aversion: D::from_value(2.5),
        };
        let ad = entropy_pooling_posterior(&sd).weights[0];
        assert!((ad.d[0] - fd).abs() < 5e-5);
    }
}

#[cfg(test)]
mod domain_suite_31_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cotton_schur_hrp_unifies_hrp_and_minimum_variance_and_oas_shrinkage_ad() {
        // Cotton (2024) Theorem: on a 3x3 equicorrelated unit-variance matrix,
        // standard HRP (gamma = 0) gives asymmetric weights, whereas Schur-HRP at gamma = 1
        // recovers the exact symmetric Minimum-Variance weights (1/3, 1/3, 1/3)!
        let rho = 0.5;
        let cov = vec![
            vec![1.0, rho, rho],
            vec![rho, 1.0, rho],
            vec![rho, rho, 1.0],
        ];
        let hrp0 = schur_complementary_hrp(&SchurHrpSpec {
            covariance: cov.clone(),
            gamma: 0.0,
        });
        let mv1 = schur_complementary_hrp(&SchurHrpSpec {
            covariance: cov.clone(),
            gamma: 1.0,
        });
        assert!((hrp0.weights[0] - 1.0 / 3.0).abs() > 1e-2);
        for &w in &mv1.weights {
            assert!((w - 1.0 / 3.0).abs() < 1e-12);
        }
        assert!(mv1.portfolio_variance < hrp0.portfolio_variance);

        let rets = vec![
            vec![0.02, -0.01, 0.015],
            vec![-0.01, 0.03, -0.005],
            vec![0.015, 0.005, 0.02],
            vec![-0.02, -0.015, 0.01],
            vec![0.01, 0.02, -0.01],
        ];
        let shrink = oas_and_nonlinear_shrinkage_covariance(&rets);
        assert!(shrink.oas_shrinkage_intensity > 0.0 && shrink.oas_shrinkage_intensity <= 1.0);
        let tr_oas =
            shrink.oas_covariance[0][0] + shrink.oas_covariance[1][1] + shrink.oas_covariance[2][2];
        let tr_nl = shrink.nonlinear_shrunk_covariance[0][0]
            + shrink.nonlinear_shrunk_covariance[1][1]
            + shrink.nonlinear_shrunk_covariance[2][2];
        assert!((tr_oas - tr_nl).abs() < 1e-12);

        let h = 1e-5;
        let eval_g = |g: f64| {
            schur_complementary_hrp(&SchurHrpSpec {
                covariance: cov.clone(),
                gamma: g,
            })
            .weights[0]
        };
        let fd = (eval_g(0.5 + h) - eval_g(0.5 - h)) / (2.0 * h);
        type D = Dual<1>;
        let cov_d: Vec<Vec<D>> = cov
            .iter()
            .map(|r| r.iter().map(|&x| D::from_value(x)).collect())
            .collect();
        let ad = schur_complementary_hrp(&SchurHrpSpec {
            covariance: cov_d,
            gamma: D::variable(0.5, 0),
        })
        .weights[0];
        assert!((ad.d[0] - fd).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_32_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn principal_component_risk_parity_exact_factor_shares_enb_and_ad() {
        let cov = vec![
            vec![0.04, 0.025, 0.010],
            vec![0.025, 0.05, 0.015],
            vec![0.010, 0.015, 0.03],
        ];
        let spec = FactorEigenRiskParitySpec {
            covariance: cov.clone(),
            factor_risk_budgets: vec![1.0 / 3.0; 3],
        };
        let rep = solve_principal_component_risk_parity(&spec);
        assert!((rep.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // Equal factor risk budgets => each principal component contributes 1/3 of variance and PCA ENB == 3.0!
        for &s in &rep.factor_variance_shares {
            assert!((s - 1.0 / 3.0).abs() < 1e-10);
        }
        assert!((rep.effective_number_of_pca_bets - 3.0).abs() < 1e-10);
        assert!(rep.effective_number_of_pca_bets > rep.equal_weight_pca_enb);

        let h = 1e-5;
        let eval_b0 = |b0: f64| {
            solve_principal_component_risk_parity(&FactorEigenRiskParitySpec {
                covariance: cov.clone(),
                factor_risk_budgets: vec![b0, 1.0 / 3.0, 1.0 / 3.0],
            })
            .weights[0]
        };
        let fd = (eval_b0(1.0 / 3.0 + h) - eval_b0(1.0 / 3.0 - h)) / (2.0 * h);
        type D = Dual<1>;
        let cov_d: Vec<Vec<D>> = cov
            .iter()
            .map(|r| r.iter().map(|&x| D::from_value(x)).collect())
            .collect();
        let ad = solve_principal_component_risk_parity(&FactorEigenRiskParitySpec {
            covariance: cov_d,
            factor_risk_budgets: vec![
                D::variable(1.0 / 3.0, 0),
                D::from_value(1.0 / 3.0),
                D::from_value(1.0 / 3.0),
            ],
        })
        .weights[0];
        assert!((ad.d[0] - fd).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_33_tests {
    use super::*;

    #[test]
    fn paleologo_factor_neutrality_and_crowding() {
        let s = PaleologoFactorNeutralAlphaSpec {
            raw_alphas: vec![1.0, 2.0, 1.5],
            factor_loadings_b: vec![vec![1.0], vec![1.0], vec![0.5]],
            factor_covariance_omega: vec![vec![1.0]],
            sample_idio_variances: vec![0.1, 0.2, 0.15],
            idio_shrinkage_xi: 0.5,
            idio_risk_aversion: 1.0,
            factor_risk_aversion: 2.0,
            factor_crowding_scores: vec![1.0],
            crowding_penalty_lambda: 1.0,
        };
        let r = solve_paleologo_factor_neutral_portfolio(&s);
        assert!(r.residual_factor_exposures[0].val().is_finite());
        assert!(
            r.crowding_penalized_weights
                .iter()
                .all(|x| x.val().is_finite())
        );
    }
}

#[cfg(test)]
mod domain_suite_34_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn meucci_solver_finite() {
        let s = MeucciIdzorekBlackLittermanSpec {
            covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            market_weights: vec![0.6, 0.4],
            risk_aversion_lambda: 2.5,
            tau: 0.05,
            view_matrix_p: vec![vec![1.0, -1.0]],
            view_returns_q: vec![0.03],
            view_confidences: vec![0.65],
        };
        let r = solve_meucci_idzorek_black_litterman_and_plausibility(&s);
        assert!(r.mahalanobis_plausibility_squared.val().is_finite());
        let h = 1e-5;
        let mut up = s.clone();
        up.view_returns_q[0] += h;
        let mut dn = s.clone();
        dn.view_returns_q[0] -= h;
        let fd = (solve_meucci_idzorek_black_litterman_and_plausibility(&up)
            .posterior_expected_returns[0]
            - solve_meucci_idzorek_black_litterman_and_plausibility(&dn)
                .posterior_expected_returns[0])
            / (2.0 * h);
        let ad = solve_meucci_idzorek_black_litterman_and_plausibility(
            &MeucciIdzorekBlackLittermanSpec {
                covariance: vec![
                    vec![Dual::<1>::from_value(0.04), Dual::<1>::from_value(0.01)],
                    vec![Dual::<1>::from_value(0.01), Dual::<1>::from_value(0.09)],
                ],
                market_weights: vec![Dual::<1>::from_value(0.6), Dual::<1>::from_value(0.4)],
                risk_aversion_lambda: Dual::<1>::from_value(2.5),
                tau: Dual::<1>::from_value(0.05),
                view_matrix_p: vec![vec![
                    Dual::<1>::from_value(1.0),
                    Dual::<1>::from_value(-1.0),
                ]],
                view_returns_q: vec![Dual::<1>::variable(0.03, 0)],
                view_confidences: vec![Dual::<1>::from_value(0.65)],
            },
        );
        assert!((ad.posterior_expected_returns[0].d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_36_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn rie_and_gp_suite36() {
        let r = solve_potters_bouchaud_rie_nonlinear_shrinkage(&PottersBouchaudRieCovarianceSpec {
            sample_covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
            num_observations_t: 100,
        });
        assert!(
            (r.rie_cleaned_eigenvalues
                .iter()
                .copied()
                .fold(0.0, |a, x| a + x)
                - r.raw_eigenvalues.iter().copied().fold(0.0, |a, x| a + x))
            .abs()
                < 1e-11
        );
        assert!(r.rie_condition_number < r.raw_condition_number);
        fn mk<T: Real>(x: T) -> PottersBouchaudRieCovarianceSpec<T> {
            PottersBouchaudRieCovarianceSpec {
                sample_covariance: vec![
                    vec![x, T::from_f64(0.01)],
                    vec![T::from_f64(0.01), T::from_f64(0.09)],
                ],
                num_observations_t: 100,
            }
        }
        let h = 1e-5;
        let fd = (solve_potters_bouchaud_rie_nonlinear_shrinkage(&mk(0.04 + h))
            .rie_portfolio_variance
            - solve_potters_bouchaud_rie_nonlinear_shrinkage(&mk(0.04 - h)).rie_portfolio_variance)
            / (2.0 * h);
        let ad = solve_potters_bouchaud_rie_nonlinear_shrinkage(&mk(Dual::<1>::variable(0.04, 0)))
            .rie_portfolio_variance;
        assert!((ad.d[0] - fd).abs() < 1e-5);
        let g = solve_garleanu_pedersen_dynamic_aim_portfolio(
            &GarleanuPedersenDynamicAimPortfolioSpec {
                covariance: vec![
                    vec![Dual::<1>::from_value(0.04), Dual::<1>::from_value(0.01)],
                    vec![Dual::<1>::from_value(0.01), Dual::<1>::from_value(0.09)],
                ],
                current_weights: vec![Dual::<1>::from_value(0.5), Dual::<1>::from_value(0.5)],
                slow_alpha_vector: vec![Dual::<1>::from_value(0.03), Dual::<1>::from_value(0.02)],
                fast_alpha_vector: vec![Dual::<1>::from_value(0.01), Dual::<1>::from_value(0.02)],
                slow_mean_reversion_phi: Dual::<1>::from_value(0.1),
                fast_mean_reversion_phi: Dual::<1>::from_value(0.5),
                risk_aversion_gamma: Dual::<1>::from_value(2.0),
                transaction_cost_kappa: Dual::<1>::variable(0.1, 0),
                discount_rate_r: Dual::<1>::from_value(0.02),
            },
        );
        assert!(g.optimal_trading_rate_a.val() > 0.0 && g.optimal_trading_rate_a.val() < 1.0);
        assert!(g.fast_alpha_aim_attenuation < g.slow_alpha_aim_attenuation);
        assert!(g.turnover_l1_saved_vs_markowitz >= Dual::<1>::zero());
        let fd_a = (solve_garleanu_pedersen_dynamic_aim_portfolio(
            &GarleanuPedersenDynamicAimPortfolioSpec {
                covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                current_weights: vec![0.5, 0.5],
                slow_alpha_vector: vec![0.03, 0.02],
                fast_alpha_vector: vec![0.01, 0.02],
                slow_mean_reversion_phi: 0.1,
                fast_mean_reversion_phi: 0.5,
                risk_aversion_gamma: 2.0,
                transaction_cost_kappa: 0.1 + 1e-5,
                discount_rate_r: 0.02,
            },
        )
        .optimal_trading_rate_a
            - solve_garleanu_pedersen_dynamic_aim_portfolio(
                &GarleanuPedersenDynamicAimPortfolioSpec {
                    covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                    current_weights: vec![0.5, 0.5],
                    slow_alpha_vector: vec![0.03, 0.02],
                    fast_alpha_vector: vec![0.01, 0.02],
                    slow_mean_reversion_phi: 0.1,
                    fast_mean_reversion_phi: 0.5,
                    risk_aversion_gamma: 2.0,
                    transaction_cost_kappa: 0.1 - 1e-5,
                    discount_rate_r: 0.02,
                },
            )
            .optimal_trading_rate_a)
            / (2e-5);
        assert!((g.optimal_trading_rate_a.d[0] - fd_a).abs() < 1e-5);
        let gp_f64 = |k: f64| {
            solve_garleanu_pedersen_dynamic_aim_portfolio(
                &GarleanuPedersenDynamicAimPortfolioSpec {
                    covariance: vec![vec![0.04, 0.01], vec![0.01, 0.09]],
                    current_weights: vec![0.5, 0.5],
                    slow_alpha_vector: vec![0.03, 0.02],
                    fast_alpha_vector: vec![0.01, 0.02],
                    slow_mean_reversion_phi: 0.1,
                    fast_mean_reversion_phi: 0.5,
                    risk_aversion_gamma: 2.0,
                    transaction_cost_kappa: k,
                    discount_rate_r: 0.02,
                },
            )
        };
        let fd_next = (gp_f64(0.1 + 1e-5).next_period_optimal_weights[0]
            - gp_f64(0.1 - 1e-5).next_period_optimal_weights[0])
            / (2e-5);
        let ad_next = solve_garleanu_pedersen_dynamic_aim_portfolio(
            &GarleanuPedersenDynamicAimPortfolioSpec {
                covariance: vec![
                    vec![Dual::<1>::from_value(0.04), Dual::<1>::from_value(0.01)],
                    vec![Dual::<1>::from_value(0.01), Dual::<1>::from_value(0.09)],
                ],
                current_weights: vec![Dual::<1>::from_value(0.5), Dual::<1>::from_value(0.5)],
                slow_alpha_vector: vec![Dual::<1>::from_value(0.03), Dual::<1>::from_value(0.02)],
                fast_alpha_vector: vec![Dual::<1>::from_value(0.01), Dual::<1>::from_value(0.02)],
                slow_mean_reversion_phi: Dual::<1>::from_value(0.1),
                fast_mean_reversion_phi: Dual::<1>::from_value(0.5),
                risk_aversion_gamma: Dual::<1>::from_value(2.0),
                transaction_cost_kappa: Dual::<1>::variable(0.1, 0),
                discount_rate_r: Dual::<1>::from_value(0.02),
            },
        )
        .next_period_optimal_weights[0];
        assert!((ad_next.d[0] - fd_next).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_37_tests {
    use super::*;
    use ql_ad::Dual;
    fn causal<T: Real>(x: T) -> LopezDePradoCausalFactorSpec<T> {
        LopezDePradoCausalFactorSpec {
            true_causal_beta_xy: x,
            confounder_to_factor_axz: T::from_f64(0.8),
            confounder_to_return_byz: T::from_f64(0.6),
            factor_to_collider_ccx: T::from_f64(0.4),
            return_to_collider_ccy: T::from_f64(0.5),
            confounder_var: T::one(),
            factor_idiosyncratic_var: T::from_f64(0.5),
            return_idiosyncratic_var: T::from_f64(0.7),
            collider_idiosyncratic_var: T::from_f64(0.4),
        }
    }
    #[test]
    fn causal_backdoor_dual_fd() {
        let r0 = evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(0.0));
        assert!(r0.backdoor_recovery_abs_error < 1e-12);
        assert!(r0.collider_stratification_bias < 0.0);
        let h = 1e-5;
        let fd = (evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(0.5 + h))
            .unadjusted_observational_beta
            .val()
            - evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(0.5 - h))
                .unadjusted_observational_beta
                .val())
            / (2.0 * h);
        let ad_naive = evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(
            Dual::<1>::variable(0.5, 0),
        ))
        .unadjusted_observational_beta;
        assert!((ad_naive.d[0] - fd).abs() < 1e-5);
        let ad = evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(
            Dual::<1>::variable(0.5, 0),
        ))
        .kitchen_sink_collider_conditioned_beta;
        let fd_collider =
            (evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(0.5 + h))
                .kitchen_sink_collider_conditioned_beta
                .val()
                - evaluate_lopez_de_prado_causal_backdoor_vs_collider_bias(&causal(0.5 - h))
                    .kitchen_sink_collider_conditioned_beta
                    .val())
                / (2.0 * h);
        assert!((ad.d[0] - fd_collider).abs() < 1e-5);
    }
    fn vecm<T: Real>(x: T) -> JohansenTsayVecmCointegrationSpec<T> {
        JohansenTsayVecmCointegrationSpec {
            price_series: vec![
                [T::from_f64(100.0), T::from_f64(100.5) + x],
                [T::from_f64(101.0), T::from_f64(100.8) + x],
                [T::from_f64(99.5), T::from_f64(100.2) + x],
                [T::from_f64(100.8), T::from_f64(100.4) + x],
                [T::from_f64(100.2), T::from_f64(100.6) + x],
                [T::from_f64(101.2), T::from_f64(100.9) + x],
            ],
        }
    }
    #[test]
    fn vecm_dual_fd_and_trace_partition() {
        let r = solve_johansen_tsay_vecm_cointegration_basket(&vecm(0.0));
        assert!(
            (r.johansen_trace_stat_r0 - (r.johansen_max_eigen_stat_r0 + r.johansen_trace_stat_r1))
                .abs()
                < 1e-12
        );
        assert!(r.ou_mean_reversion_kappa > 0.0);
        assert!(r.ou_half_life_periods > 0.0);
        let h = 1e-5;
        let fd = (solve_johansen_tsay_vecm_cointegration_basket(&vecm(h))
            .terminal_spread_z_score
            .val()
            - solve_johansen_tsay_vecm_cointegration_basket(&vecm(-h))
                .terminal_spread_z_score
                .val())
            / (2.0 * h);
        let ad = solve_johansen_tsay_vecm_cointegration_basket(&vecm(Dual::<1>::variable(0.0, 0)))
            .terminal_spread_z_score;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_38_tests {
    use super::*;
    use ql_ad::Dual;
    fn spec<T: Real>(ic: T) -> GrinoldKahnClarkeFundamentalLawSpec<T> {
        GrinoldKahnClarkeFundamentalLawSpec {
            standardized_scores_z: vec![T::one(), T::from_f64(-0.5), T::from_f64(0.7)],
            residual_volatilities: vec![T::from_f64(0.2), T::from_f64(0.25), T::from_f64(0.3)],
            benchmark_weights: vec![T::from_f64(0.3), T::from_f64(0.4), T::from_f64(0.3)],
            information_coefficient_ic: ic,
            rebalances_per_year: 12,
            signal_autocorrelation_rho: T::zero(),
            target_tracking_error: T::from_f64(0.05),
            max_active_weight_bound: T::from_f64(100.0),
        }
    }
    #[test]
    fn flam_invariants_and_dual_fd() {
        let r = evaluate_grinold_kahn_clarke_fundamental_law(&spec(0.1));
        assert!((r.autocorrelation_adjusted_breadth_br_eff - r.nominal_breadth_br).abs() < 1e-12);
        assert!((r.transfer_coefficient_tc - 1.0).abs() < 1e-12);
        assert!(
            (r.constrained_information_ratio
                - r.transfer_coefficient_tc * r.unconstrained_information_ratio)
                .abs()
                < 1e-12
        );
        let h = 1e-5;
        let fd = (evaluate_grinold_kahn_clarke_fundamental_law(&spec(0.1 + h))
            .expected_active_return
            - evaluate_grinold_kahn_clarke_fundamental_law(&spec(0.1 - h)).expected_active_return)
            / (2.0 * h);
        let ad = evaluate_grinold_kahn_clarke_fundamental_law(&spec(Dual::<1>::variable(0.1, 0)))
            .expected_active_return;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_39_tests {
    use super::*;
    use ql_ad::Dual;
    fn make<T: Real>(x: T) -> BussetiBoydRiskConstrainedKellySpec<T> {
        BussetiBoydRiskConstrainedKellySpec {
            excess_return_means: vec![x, T::from_f64(0.03)],
            covariance: vec![
                vec![T::from_f64(0.04), T::from_f64(0.01)],
                vec![T::from_f64(0.01), T::from_f64(0.03)],
            ],
            risk_free_rate: T::from_f64(0.02),
            drawdown_floor_alpha: T::from_f64(0.8),
            max_drawdown_prob_beta: T::from_f64(0.5),
            specialist_immediate_capital: T::from_f64(100.0),
            slow_moving_external_capital: T::from_f64(100.0),
            capital_arrival_rate: T::from_f64(0.1),
            dislocation_horizon_years: T::one(),
            forced_liquidation_notional: T::from_f64(10.0),
        }
    }
    #[test]
    fn dual_fd_parity() {
        let h = 1e-5;
        let fd = (solve_busseti_boyd_risk_constrained_kelly(&make(0.05 + h))
            .constrained_portfolio_volatility
            - solve_busseti_boyd_risk_constrained_kelly(&make(0.05 - h))
                .constrained_portfolio_volatility)
            / (2.0 * h);
        let d = solve_busseti_boyd_risk_constrained_kelly(&make(Dual::<1>::variable(0.05, 0)))
            .constrained_portfolio_volatility;
        assert!(d.d[0].abs() > 1e-6 && (d.d[0] - fd).abs() < 1e-5);
    }

    #[test]
    fn suite39_invariants() {
        let r = solve_busseti_boyd_risk_constrained_kelly(&make(0.05));
        assert!(r.kelly_fraction_kappa > 0.0 && r.kelly_fraction_kappa <= 1.0);
        assert!(r.horizon_fire_sale_discount_bps < r.initial_fire_sale_dislocation_bps);
    }
}

#[cfg(test)]
mod domain_suite_41_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn etf_and_ic_invariants_and_dual() {
        fn mk<T: Real>(x: T) -> MadhavanAbnerHillEtfApArbitrageSpec<T> {
            MadhavanAbnerHillEtfApArbitrageSpec {
                etf_market_price: x,
                reported_inav: T::from_f64(100.0),
                futures_beta_return: T::from_f64(0.01),
                stale_underlying_weight: T::from_f64(0.4),
                ap_creation_fee_bps: T::from_f64(5.0),
                basket_bid_ask_spread_bps: T::from_f64(8.0),
                creation_unit_volatility_bps: T::from_f64(10.0),
                ap_risk_aversion: T::from_f64(0.5),
                embedded_unrealized_gain_fraction: T::from_f64(0.3),
                annual_redemption_turnover: T::from_f64(0.2),
                capital_gains_tax_rate: T::from_f64(0.25),
            }
        }
        let r = evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha(&mk(101.0));
        assert!(r.annual_in_kind_heartbeat_tax_alpha_bps > 0.0);
        assert!(r.true_arbitrage_basis_bps.abs() < r.illusionary_inav_premium_bps.abs());
        let h = 1e-5;
        let fd = (evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha(&mk(101.0 + h))
            .true_arbitrage_basis_bps
            - evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha(&mk(101.0 - h))
                .true_arbitrage_basis_bps)
            / (2.0 * h);
        let ad = evaluate_madhavan_abner_hill_etf_ap_arbitrage_and_tax_alpha(&mk(
            Dual::<1>::variable(101.0, 0),
        ))
        .true_arbitrage_basis_bps;
        assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        let s = GrinoldQianChristophersonAlphaDecaySpec {
            fast_signal_ic0: 0.1,
            fast_signal_half_life_months: 3.0,
            slow_signal_ic0: 0.08,
            slow_signal_half_life_months: 12.0,
            signal_correlation: 0.2,
            rebalance_horizon_months: 1.0,
            transaction_cost_penalty: 0.01,
            factor_active_exposures: vec![0.1],
            factor_benchmark_returns: vec![0.02],
            normal_factor_exposures: vec![0.05],
        };
        let q = evaluate_grinold_qian_christopherson_ic_decay_and_timing(&s);
        assert!(
            (q.optimal_fast_signal_weight + q.optimal_slow_signal_weight - 1.0).abs() < 1e-12
                && (q.christopherson_policy_return + q.christopherson_factor_timing_return
                    - q.total_factor_contribution)
                    .abs()
                    < 1e-12
        );
        let sd = GrinoldQianChristophersonAlphaDecaySpec {
            fast_signal_ic0: Dual::<1>::variable(0.1, 0),
            fast_signal_half_life_months: Dual::from_value(3.0),
            slow_signal_ic0: Dual::from_value(0.08),
            slow_signal_half_life_months: Dual::from_value(12.0),
            signal_correlation: Dual::from_value(0.2),
            rebalance_horizon_months: Dual::from_value(1.0),
            transaction_cost_penalty: Dual::from_value(0.01),
            factor_active_exposures: vec![Dual::from_value(0.1)],
            factor_benchmark_returns: vec![Dual::from_value(0.02)],
            normal_factor_exposures: vec![Dual::from_value(0.05)],
        };
        let h = 1e-5;
        let fd_ic = (evaluate_grinold_qian_christopherson_ic_decay_and_timing(
            &GrinoldQianChristophersonAlphaDecaySpec {
                fast_signal_ic0: 0.1 + h,
                ..s.clone()
            },
        )
        .composite_blended_ic
            - evaluate_grinold_qian_christopherson_ic_decay_and_timing(
                &GrinoldQianChristophersonAlphaDecaySpec {
                    fast_signal_ic0: 0.1 - h,
                    ..s.clone()
                },
            )
            .composite_blended_ic)
            / (2.0 * h);
        let ad_ic =
            evaluate_grinold_qian_christopherson_ic_decay_and_timing(&sd).composite_blended_ic;
        assert!(ad_ic.d[0].abs() > 1e-6 && (ad_ic.d[0] - fd_ic).abs() < 1e-5);
    }
}

#[cfg(test)]
mod bsv_ppp_suite64_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bsv_parametric_portfolio_policy_invariants_and_ad_parity() {
        let base = BrandtSantaClaraValkanovPppSpec {
            value_characteristic_mean_return: 0.045_f64,
            momentum_characteristic_mean_return: 0.062,
            value_characteristic_variance: 0.018,
            momentum_characteristic_variance: 0.024,
            value_momentum_covariance: -0.008,
            benchmark_value_covariance: 0.002,
            benchmark_momentum_covariance: -0.001,
            relative_risk_aversion_gamma: 5.0,
        };
        let r0 = evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(&base);
        assert!(r0.optimal_value_characteristic_theta > 0.0);
        assert!(r0.optimal_momentum_characteristic_theta > 0.0);
        assert!(r0.certainty_equivalent_utility_gain_bps > 50.0);

        let inputs = [
            base.value_characteristic_mean_return,
            base.momentum_characteristic_mean_return,
            base.value_characteristic_variance,
            base.momentum_characteristic_variance,
            base.value_momentum_covariance,
            base.benchmark_value_covariance,
            base.benchmark_momentum_covariance,
            base.relative_risk_aversion_gamma,
        ];
        let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = BrandtSantaClaraValkanovPppSpec {
            value_characteristic_mean_return: dual_in[0],
            momentum_characteristic_mean_return: dual_in[1],
            value_characteristic_variance: dual_in[2],
            momentum_characteristic_variance: dual_in[3],
            value_momentum_covariance: dual_in[4],
            benchmark_value_covariance: dual_in[5],
            benchmark_momentum_covariance: dual_in[6],
            relative_risk_aversion_gamma: dual_in[7],
        };
        let r_ad = evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(&spec_ad);
        let eps = 1e-6;
        for i in 0..8 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 8]| BrandtSantaClaraValkanovPppSpec {
                value_characteristic_mean_return: v[0],
                momentum_characteristic_mean_return: v[1],
                value_characteristic_variance: v[2],
                momentum_characteristic_variance: v[3],
                value_momentum_covariance: v[4],
                benchmark_value_covariance: v[5],
                benchmark_momentum_covariance: v[6],
                relative_risk_aversion_gamma: v[7],
            };
            let rp = evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(&mk(p));
            let rm = evaluate_brandt_santa_clara_valkanov_parametric_portfolio_policy(&mk(m));
            let fd = (rp.certainty_equivalent_utility_gain_bps
                - rm.certainty_equivalent_utility_gain_bps)
                / (2.0 * eps);
            assert!(
                r_ad.certainty_equivalent_utility_gain_bps.d[i].abs() > 1e-5,
                "zero derivative at {i}"
            );
            assert!((r_ad.certainty_equivalent_utility_gain_bps.d[i] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod koijen_yogo_demand_system_asset_pricing_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn koijen_yogo_demand_system_asset_pricing_invariants_and_ad_parity() {
        let base = KoijenYogoDemandSystemAssetPricingSpec {
            log_market_to_book_me_be: 0.65_f64,
            beta_loading_beta_m: 1.05_f64,
            profitability_characteristic_prof: 0.32_f64,
            institutional_price_elasticity_coeff_beta0: -0.45_f64,
            characteristic_tilt_strength_beta_x: 1.20_f64,
            outside_asset_portfolio_weight_w0: 0.22_f64,
            active_institutional_aum_share_theta: 0.68_f64,
            inelastic_passive_flow_shock_f: 0.025_f64,
        };
        let r0 = evaluate_koijen_yogo_characteristic_demand_system_elasticity(&base);
        assert!(
            r0.institutional_logit_portfolio_weight > 0.0
                && r0.institutional_logit_portfolio_weight < 1.0
        );
        assert!(r0.aggregate_demand_price_elasticity > 0.0);
        assert!(r0.equilibrium_log_price_impact > 0.0);

        let x0 = [
            base.log_market_to_book_me_be,
            base.beta_loading_beta_m,
            base.profitability_characteristic_prof,
            base.institutional_price_elasticity_coeff_beta0,
            base.characteristic_tilt_strength_beta_x,
            base.outside_asset_portfolio_weight_w0,
            base.active_institutional_aum_share_theta,
            base.inelastic_passive_flow_shock_f,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_koijen_yogo_characteristic_demand_system_elasticity(
            &KoijenYogoDemandSystemAssetPricingSpec {
                log_market_to_book_me_be: xd[0],
                beta_loading_beta_m: xd[1],
                profitability_characteristic_prof: xd[2],
                institutional_price_elasticity_coeff_beta0: xd[3],
                characteristic_tilt_strength_beta_x: xd[4],
                outside_asset_portfolio_weight_w0: xd[5],
                active_institutional_aum_share_theta: xd[6],
                inelastic_passive_flow_shock_f: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_koijen_yogo_characteristic_demand_system_elasticity(
                &KoijenYogoDemandSystemAssetPricingSpec {
                    log_market_to_book_me_be: xp[0],
                    beta_loading_beta_m: xp[1],
                    profitability_characteristic_prof: xp[2],
                    institutional_price_elasticity_coeff_beta0: xp[3],
                    characteristic_tilt_strength_beta_x: xp[4],
                    outside_asset_portfolio_weight_w0: xp[5],
                    active_institutional_aum_share_theta: xp[6],
                    inelastic_passive_flow_shock_f: xp[7],
                },
            );
            let rm = evaluate_koijen_yogo_characteristic_demand_system_elasticity(
                &KoijenYogoDemandSystemAssetPricingSpec {
                    log_market_to_book_me_be: xm[0],
                    beta_loading_beta_m: xm[1],
                    profitability_characteristic_prof: xm[2],
                    institutional_price_elasticity_coeff_beta0: xm[3],
                    characteristic_tilt_strength_beta_x: xm[4],
                    outside_asset_portfolio_weight_w0: xm[5],
                    active_institutional_aum_share_theta: xm[6],
                    inelastic_passive_flow_shock_f: xm[7],
                },
            );
            let fd =
                (rp.equilibrium_log_price_impact - rm.equilibrium_log_price_impact) / (2.0 * h);
            assert!(rad.equilibrium_log_price_impact.d[i].abs() > 1e-9);
            assert!((rad.equilibrium_log_price_impact.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod moreira_muir_volatility_managed_portfolio_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn moreira_muir_volatility_managed_portfolio_invariants_and_ad_parity() {
        let base = MoreiraMuirVolatilityManagedPortfolioSpec {
            unconditional_factor_expected_return_mu: 0.075_f64,
            unconditional_factor_variance_bar_var: 0.032_f64,
            lagged_realized_variance_rv_prev: 0.022_f64,
            volatility_scaling_constant_c: 0.030_f64,
            return_variance_predictability_slope_phi: -0.05_f64,
            turnover_transaction_cost_kappa: 0.0020_f64,
            variance_persistence_rho: 0.72_f64,
        };
        let r0 = evaluate_moreira_muir_volatility_managed_portfolio_alpha(&base);
        assert!(r0.volatility_managed_weight > 1.0);
        assert!(r0.volatility_managed_spanning_alpha > 0.0);
        assert!(r0.net_appraisal_ratio_gain > 0.0);

        let x0 = [
            base.unconditional_factor_expected_return_mu,
            base.unconditional_factor_variance_bar_var,
            base.lagged_realized_variance_rv_prev,
            base.volatility_scaling_constant_c,
            base.return_variance_predictability_slope_phi,
            base.turnover_transaction_cost_kappa,
            base.variance_persistence_rho,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_moreira_muir_volatility_managed_portfolio_alpha(
            &MoreiraMuirVolatilityManagedPortfolioSpec {
                unconditional_factor_expected_return_mu: xd[0],
                unconditional_factor_variance_bar_var: xd[1],
                lagged_realized_variance_rv_prev: xd[2],
                volatility_scaling_constant_c: xd[3],
                return_variance_predictability_slope_phi: xd[4],
                turnover_transaction_cost_kappa: xd[5],
                variance_persistence_rho: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_moreira_muir_volatility_managed_portfolio_alpha(
                &MoreiraMuirVolatilityManagedPortfolioSpec {
                    unconditional_factor_expected_return_mu: xp[0],
                    unconditional_factor_variance_bar_var: xp[1],
                    lagged_realized_variance_rv_prev: xp[2],
                    volatility_scaling_constant_c: xp[3],
                    return_variance_predictability_slope_phi: xp[4],
                    turnover_transaction_cost_kappa: xp[5],
                    variance_persistence_rho: xp[6],
                },
            );
            let rm = evaluate_moreira_muir_volatility_managed_portfolio_alpha(
                &MoreiraMuirVolatilityManagedPortfolioSpec {
                    unconditional_factor_expected_return_mu: xm[0],
                    unconditional_factor_variance_bar_var: xm[1],
                    lagged_realized_variance_rv_prev: xm[2],
                    volatility_scaling_constant_c: xm[3],
                    return_variance_predictability_slope_phi: xm[4],
                    turnover_transaction_cost_kappa: xm[5],
                    variance_persistence_rho: xm[6],
                },
            );
            let fd = (rp.volatility_managed_spanning_alpha - rm.volatility_managed_spanning_alpha)
                / (2.0 * h);
            assert!(rad.volatility_managed_spanning_alpha.d[i].abs() > 1e-9);
            assert!((rad.volatility_managed_spanning_alpha.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod tu_zhou_markowitz_talmud_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn tu_zhou_markowitz_talmud_invariants_and_ad_parity() {
        let base = TuZhouMarkowitzTalmudCombinationSpec {
            asset_count_n: 25.0_f64,
            sample_size_t: 120.0_f64,
            risk_aversion_gamma: 3.0_f64,
            true_tangency_squared_sharpe_theta2: 0.28_f64,
            naive_equal_weight_squared_sharpe_theta_ew2: 0.11_f64,
            cross_sectional_mean_dispersion_d2: 0.045_f64,
        };
        let r0 = evaluate_tu_zhou_markowitz_talmud_combination(&base);
        assert!(r0.optimal_sophisticated_weight_delta > 0.0);
        assert!(r0.optimal_sophisticated_weight_delta < 1.0);
        assert!(r0.combined_expected_out_of_sample_utility > 0.0);

        let x0 = [
            base.asset_count_n,
            base.sample_size_t,
            base.risk_aversion_gamma,
            base.true_tangency_squared_sharpe_theta2,
            base.naive_equal_weight_squared_sharpe_theta_ew2,
            base.cross_sectional_mean_dispersion_d2,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad =
            evaluate_tu_zhou_markowitz_talmud_combination(&TuZhouMarkowitzTalmudCombinationSpec {
                asset_count_n: xd[0],
                sample_size_t: xd[1],
                risk_aversion_gamma: xd[2],
                true_tangency_squared_sharpe_theta2: xd[3],
                naive_equal_weight_squared_sharpe_theta_ew2: xd[4],
                cross_sectional_mean_dispersion_d2: xd[5],
            });
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_tu_zhou_markowitz_talmud_combination(
                &TuZhouMarkowitzTalmudCombinationSpec {
                    asset_count_n: xp[0],
                    sample_size_t: xp[1],
                    risk_aversion_gamma: xp[2],
                    true_tangency_squared_sharpe_theta2: xp[3],
                    naive_equal_weight_squared_sharpe_theta_ew2: xp[4],
                    cross_sectional_mean_dispersion_d2: xp[5],
                },
            );
            let rm = evaluate_tu_zhou_markowitz_talmud_combination(
                &TuZhouMarkowitzTalmudCombinationSpec {
                    asset_count_n: xm[0],
                    sample_size_t: xm[1],
                    risk_aversion_gamma: xm[2],
                    true_tangency_squared_sharpe_theta2: xm[3],
                    naive_equal_weight_squared_sharpe_theta_ew2: xm[4],
                    cross_sectional_mean_dispersion_d2: xm[5],
                },
            );
            let fd = (rp.combined_expected_out_of_sample_utility
                - rm.combined_expected_out_of_sample_utility)
                / (2.0 * h);
            assert!(rad.combined_expected_out_of_sample_utility.d[i].abs() > 1e-9);
            assert!((rad.combined_expected_out_of_sample_utility.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod ao_li_zheng_maxser_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ao_li_zheng_maxser_invariants_and_ad_parity() {
        let base = AoLiZhengMaxserSparsePortfolioSpec {
            asset_count_n: 50.0_f64,
            sample_size_t: 240.0_f64,
            sample_squared_sharpe_theta_s2: 0.65_f64,
            target_volatility_sigma_target: 0.12_f64,
            lasso_sparsity_tuning_ratio_zeta: 0.45_f64,
        };
        let r0 = evaluate_ao_li_zheng_maxser_sparse_portfolio(&base);
        assert!(r0.bias_corrected_squared_sharpe > 0.0);
        assert!(r0.bias_corrected_squared_sharpe < base.sample_squared_sharpe_theta_s2);
        assert!(r0.maxser_synthetic_response_rc > base.target_volatility_sigma_target);
        assert!(r0.maxser_over_plug_in_sharpe_gain > 0.0);

        let x0 = [
            base.asset_count_n,
            base.sample_size_t,
            base.sample_squared_sharpe_theta_s2,
            base.target_volatility_sigma_target,
            base.lasso_sparsity_tuning_ratio_zeta,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad =
            evaluate_ao_li_zheng_maxser_sparse_portfolio(&AoLiZhengMaxserSparsePortfolioSpec {
                asset_count_n: xd[0],
                sample_size_t: xd[1],
                sample_squared_sharpe_theta_s2: xd[2],
                target_volatility_sigma_target: xd[3],
                lasso_sparsity_tuning_ratio_zeta: xd[4],
            });
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp =
                evaluate_ao_li_zheng_maxser_sparse_portfolio(&AoLiZhengMaxserSparsePortfolioSpec {
                    asset_count_n: xp[0],
                    sample_size_t: xp[1],
                    sample_squared_sharpe_theta_s2: xp[2],
                    target_volatility_sigma_target: xp[3],
                    lasso_sparsity_tuning_ratio_zeta: xp[4],
                });
            let rm =
                evaluate_ao_li_zheng_maxser_sparse_portfolio(&AoLiZhengMaxserSparsePortfolioSpec {
                    asset_count_n: xm[0],
                    sample_size_t: xm[1],
                    sample_squared_sharpe_theta_s2: xm[2],
                    target_volatility_sigma_target: xm[3],
                    lasso_sparsity_tuning_ratio_zeta: xm[4],
                });
            let fd = (rp.expected_out_of_sample_sharpe_ratio
                - rm.expected_out_of_sample_sharpe_ratio)
                / (2.0 * h);
            assert!(rad.expected_out_of_sample_sharpe_ratio.d[i].abs() > 1e-9);
            assert!((rad.expected_out_of_sample_sharpe_ratio.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod demiguel_garlappi_uppal_naive_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn demiguel_garlappi_uppal_invariants_and_ad_parity() {
        let base = DeMiguelGarlappiUppalNaiveDiversificationSpec {
            asset_count_n: 25.0_f64,
            sample_window_t: 120.0_f64,
            true_tangency_squared_sharpe_theta_star2: 0.22_f64,
            naive_equal_weight_squared_sharpe_theta_ew2: 0.14_f64,
            investor_risk_aversion_gamma: 3.0_f64,
        };
        let r0 = evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(&base);
        assert!(r0.critical_sample_horizon_t_star > base.sample_window_t);
        assert!(r0.naive_over_sample_ce_advantage > 0.0);

        let x0 = [
            base.asset_count_n,
            base.sample_window_t,
            base.true_tangency_squared_sharpe_theta_star2,
            base.naive_equal_weight_squared_sharpe_theta_ew2,
            base.investor_risk_aversion_gamma,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(
            &DeMiguelGarlappiUppalNaiveDiversificationSpec {
                asset_count_n: xd[0],
                sample_window_t: xd[1],
                true_tangency_squared_sharpe_theta_star2: xd[2],
                naive_equal_weight_squared_sharpe_theta_ew2: xd[3],
                investor_risk_aversion_gamma: xd[4],
            },
        );
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(
                &DeMiguelGarlappiUppalNaiveDiversificationSpec {
                    asset_count_n: xp[0],
                    sample_window_t: xp[1],
                    true_tangency_squared_sharpe_theta_star2: xp[2],
                    naive_equal_weight_squared_sharpe_theta_ew2: xp[3],
                    investor_risk_aversion_gamma: xp[4],
                },
            );
            let rm = evaluate_demiguel_garlappi_uppal_naive_vs_sample_sharpe_loss(
                &DeMiguelGarlappiUppalNaiveDiversificationSpec {
                    asset_count_n: xm[0],
                    sample_window_t: xm[1],
                    true_tangency_squared_sharpe_theta_star2: xm[2],
                    naive_equal_weight_squared_sharpe_theta_ew2: xm[3],
                    investor_risk_aversion_gamma: xm[4],
                },
            );
            let fd =
                (rp.naive_over_sample_ce_advantage - rm.naive_over_sample_ce_advantage) / (2.0 * h);
            assert!(rad.naive_over_sample_ce_advantage.d[i].abs() > 1e-9);
            assert!((rad.naive_over_sample_ce_advantage.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod jorion_bayes_stein_shrinkage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jorion_bayes_stein_invariants_and_ad_parity() {
        let base = JorionBayesSteinPortfolioSpec {
            asset_count_n: 18.0_f64,
            sample_length_t: 120.0_f64,
            focal_asset_sample_mean_yi: 0.115_f64,
            min_variance_grand_mean_y0: 0.062_f64,
            mahalanobis_mean_dispersion_q: 0.24_f64,
        };
        let r0 = evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio(&base);
        assert!(r0.grand_mean_shrinkage_weight_w > 0.20 && r0.grand_mean_shrinkage_weight_w < 0.85);
        assert!(
            r0.bayes_stein_shrunk_expected_return_bps > 620.0
                && r0.bayes_stein_shrunk_expected_return_bps < 1150.0
        );
        assert!(r0.predictive_covariance_scale_factor > 1.0);

        let x0 = [
            base.asset_count_n,
            base.sample_length_t,
            base.focal_asset_sample_mean_yi,
            base.min_variance_grand_mean_y0,
            base.mahalanobis_mean_dispersion_q,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio(
            &JorionBayesSteinPortfolioSpec {
                asset_count_n: xd[0],
                sample_length_t: xd[1],
                focal_asset_sample_mean_yi: xd[2],
                min_variance_grand_mean_y0: xd[3],
                mahalanobis_mean_dispersion_q: xd[4],
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio(
                &JorionBayesSteinPortfolioSpec {
                    asset_count_n: xp[0],
                    sample_length_t: xp[1],
                    focal_asset_sample_mean_yi: xp[2],
                    min_variance_grand_mean_y0: xp[3],
                    mahalanobis_mean_dispersion_q: xp[4],
                },
            );
            let rm = evaluate_jorion_bayes_stein_grand_mean_shrinkage_portfolio(
                &JorionBayesSteinPortfolioSpec {
                    asset_count_n: xm[0],
                    sample_length_t: xm[1],
                    focal_asset_sample_mean_yi: xm[2],
                    min_variance_grand_mean_y0: xm[3],
                    mahalanobis_mean_dispersion_q: xm[4],
                },
            );
            let fd = (rp.bayes_stein_shrunk_expected_return_bps
                - rm.bayes_stein_shrunk_expected_return_bps)
                / (2.0 * h);
            assert!(rad.bayes_stein_shrunk_expected_return_bps.d[i].abs() > 1e-9);
            assert!((rad.bayes_stein_shrunk_expected_return_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod balduzzi_lynch_predictability_tc_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn balduzzi_lynch_invariants_and_ad_parity() {
        let base = BalduzziLynchPredictabilityTransactionCostAllocationConfig {
            unconditional_excess_return: 0.060,
            dividend_yield_predictor_state: 0.75,
            predictor_return_loading: 0.024,
            return_volatility: 0.16,
            proportional_transaction_cost: 0.005,
            relative_risk_aversion: 4.0,
        };
        let r0 = evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(&base);
        assert!(r0.ignoring_predictability_utility_cost_bps > 10.0);
        assert!(r0.ignoring_transaction_costs_utility_loss_bps > 0.0);
        assert!(r0.state_dependent_no_trade_width > 0.0);

        let inputs = [
            base.unconditional_excess_return,
            base.dividend_yield_predictor_state,
            base.predictor_return_loading,
            base.return_volatility,
            base.proportional_transaction_cost,
            base.relative_risk_aversion,
        ];
        let rad = evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(
            &BalduzziLynchPredictabilityTransactionCostAllocationConfig {
                unconditional_excess_return: Dual::<6>::variable(inputs[0], 0),
                dividend_yield_predictor_state: Dual::<6>::variable(inputs[1], 1),
                predictor_return_loading: Dual::<6>::variable(inputs[2], 2),
                return_volatility: Dual::<6>::variable(inputs[3], 3),
                proportional_transaction_cost: Dual::<6>::variable(inputs[4], 4),
                relative_risk_aversion: Dual::<6>::variable(inputs[5], 5),
            },
        );
        let ad_obj = rad.ignoring_predictability_utility_cost_bps
            + rad.ignoring_transaction_costs_utility_loss_bps;
        let eps = 1e-6;
        for j in 0..6 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(
                &BalduzziLynchPredictabilityTransactionCostAllocationConfig {
                    unconditional_excess_return: p[0],
                    dividend_yield_predictor_state: p[1],
                    predictor_return_loading: p[2],
                    return_volatility: p[3],
                    proportional_transaction_cost: p[4],
                    relative_risk_aversion: p[5],
                },
            );
            let rm = evaluate_balduzzi_lynch_predictability_transaction_cost_allocation(
                &BalduzziLynchPredictabilityTransactionCostAllocationConfig {
                    unconditional_excess_return: m[0],
                    dividend_yield_predictor_state: m[1],
                    predictor_return_loading: m[2],
                    return_volatility: m[3],
                    proportional_transaction_cost: m[4],
                    relative_risk_aversion: m[5],
                },
            );
            let obj_p = rp.ignoring_predictability_utility_cost_bps
                + rp.ignoring_transaction_costs_utility_loss_bps;
            let obj_m = rm.ignoring_predictability_utility_cost_bps
                + rm.ignoring_transaction_costs_utility_loss_bps;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod stambaugh_predictive_regression_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn stambaugh_predictive_invariants_and_ad_parity() {
        let cfg = StambaughPredictiveRegressionAllocationConfig::default();
        let rep = evaluate_stambaugh_predictive_regression_bayesian_allocation(&cfg);
        assert!(rep.stambaugh_small_sample_bias > 0.0);
        assert!(rep.bias_corrected_predictive_slope < cfg.ols_predictive_slope);
        assert!(rep.bayesian_posterior_equity_weight < rep.naive_plugin_ols_equity_weight);
        assert!(rep.bayesian_shrinkage_utility_gain_bps > 0.0);

        let inputs = [
            cfg.ols_predictive_slope,
            cfg.predictor_persistence_rho,
            cfg.return_predictor_innovation_cov,
            cfg.predictor_innovation_variance,
            cfg.sample_size_observations,
            cfg.relative_risk_aversion,
        ];
        let dual_cfg = StambaughPredictiveRegressionAllocationConfig {
            ols_predictive_slope: Dual::<6>::variable(inputs[0], 0),
            predictor_persistence_rho: Dual::<6>::variable(inputs[1], 1),
            return_predictor_innovation_cov: Dual::<6>::variable(inputs[2], 2),
            predictor_innovation_variance: Dual::<6>::variable(inputs[3], 3),
            sample_size_observations: Dual::<6>::variable(inputs[4], 4),
            relative_risk_aversion: Dual::<6>::variable(inputs[5], 5),
        };
        let ad_rep = evaluate_stambaugh_predictive_regression_bayesian_allocation(&dual_cfg);
        let ad_obj = ad_rep.bayesian_posterior_equity_weight
            + ad_rep.naive_plugin_ols_equity_weight
            + ad_rep.stambaugh_small_sample_bias;

        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_stambaugh_predictive_regression_bayesian_allocation(
                &StambaughPredictiveRegressionAllocationConfig {
                    ols_predictive_slope: p[0],
                    predictor_persistence_rho: p[1],
                    return_predictor_innovation_cov: p[2],
                    predictor_innovation_variance: p[3],
                    sample_size_observations: p[4],
                    relative_risk_aversion: p[5],
                },
            );
            let rm = evaluate_stambaugh_predictive_regression_bayesian_allocation(
                &StambaughPredictiveRegressionAllocationConfig {
                    ols_predictive_slope: m[0],
                    predictor_persistence_rho: m[1],
                    return_predictor_innovation_cov: m[2],
                    predictor_innovation_variance: m[3],
                    sample_size_observations: m[4],
                    relative_risk_aversion: m[5],
                },
            );
            let fp = rp.bayesian_posterior_equity_weight
                + rp.naive_plugin_ols_equity_weight
                + rp.stambaugh_small_sample_bias;
            let fm = rm.bayesian_posterior_equity_weight
                + rm.naive_plugin_ols_equity_weight
                + rm.stambaugh_small_sample_bias;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod stambaugh_yuan_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn stambaugh_yuan_invariants_and_ad_parity() {
        let cfg = StambaughYuanMispricingFactorConfig {
            management_cluster_score: 1.15,
            performance_cluster_score: 1.25,
            investor_sentiment_index: 0.65,
            short_leg_arbitrage_friction: 0.42,
            risk_aversion: 3.5,
        };
        let rep = evaluate_stambaugh_yuan_cluster_mispricing_allocation(&cfg);
        assert!(rep.mgmt_factor_premium_bps > 400.0);
        assert!(rep.perf_factor_premium_bps > 500.0);
        assert!(
            rep.short_leg_overpricing_alpha_share > 0.55
                && rep.short_leg_overpricing_alpha_share < 0.85
        );
        assert!(rep.optimal_mispricing_portfolio_weight > 0.5);
        assert!(rep.sentiment_regime_alpha_bps[3] > rep.sentiment_regime_alpha_bps[2]);
        assert!(rep.sentiment_regime_alpha_bps[2] > rep.sentiment_regime_alpha_bps[1]);
        assert!(rep.sentiment_regime_alpha_bps[1] > rep.sentiment_regime_alpha_bps[0]);

        let base = [
            cfg.management_cluster_score,
            cfg.performance_cluster_score,
            cfg.investor_sentiment_index,
            cfg.short_leg_arbitrage_friction,
            cfg.risk_aversion,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_stambaugh_yuan_cluster_mispricing_allocation(
            &StambaughYuanMispricingFactorConfig {
                management_cluster_score: dual_in[0],
                performance_cluster_score: dual_in[1],
                investor_sentiment_index: dual_in[2],
                short_leg_arbitrage_friction: dual_in[3],
                risk_aversion: dual_in[4],
            },
        );
        let ad_obj = d_rep.mgmt_factor_premium_bps * Dual::from_f64(0.01)
            + d_rep.perf_factor_premium_bps * Dual::from_f64(0.01)
            + d_rep.short_leg_overpricing_alpha_share * Dual::from_f64(4.0)
            + d_rep.optimal_mispricing_portfolio_weight * Dual::from_f64(2.0);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_stambaugh_yuan_cluster_mispricing_allocation(
                &StambaughYuanMispricingFactorConfig {
                    management_cluster_score: p[0],
                    performance_cluster_score: p[1],
                    investor_sentiment_index: p[2],
                    short_leg_arbitrage_friction: p[3],
                    risk_aversion: p[4],
                },
            );
            let rm = evaluate_stambaugh_yuan_cluster_mispricing_allocation(
                &StambaughYuanMispricingFactorConfig {
                    management_cluster_score: m[0],
                    performance_cluster_score: m[1],
                    investor_sentiment_index: m[2],
                    short_leg_arbitrage_friction: m[3],
                    risk_aversion: m[4],
                },
            );
            let fp = rp.mgmt_factor_premium_bps * 0.01
                + rp.perf_factor_premium_bps * 0.01
                + rp.short_leg_overpricing_alpha_share * 4.0
                + rp.optimal_mispricing_portfolio_weight * 2.0;
            let fm = rm.mgmt_factor_premium_bps * 0.01
                + rm.perf_factor_premium_bps * 0.01
                + rm.short_leg_overpricing_alpha_share * 4.0
                + rm.optimal_mispricing_portfolio_weight * 2.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

#[cfg(test)]
mod pastor_dogmatic_prior_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pastor_dogmatic_prior_allocation_invariants_and_ad() {
        let base = [0.035_f64, 0.015, 0.018, 1.12, 0.065];
        let cfg = PastorAssetPricingPriorAllocationConfig {
            sample_alpha_estimate: base[0],
            prior_mispricing_std_sigma_alpha: base[1],
            sample_alpha_std_error: base[2],
            benchmark_beta: base[3],
            benchmark_expected_excess_return: base[4],
        };
        let r0 = evaluate_pastor_dogmatic_prior_model_mispricing_allocation(&cfg);
        assert!(r0.alpha_shrinkage_intensity > 0.0 && r0.alpha_shrinkage_intensity < 1.0);
        assert!(r0.posterior_alpha > 0.0 && r0.posterior_alpha < base[0]);
        assert!(r0.optimal_active_weight > 0.0);

        let tighter_prior = evaluate_pastor_dogmatic_prior_model_mispricing_allocation(
            &PastorAssetPricingPriorAllocationConfig {
                prior_mispricing_std_sigma_alpha: 0.004,
                ..cfg
            },
        );
        assert!(tighter_prior.optimal_active_weight < r0.optimal_active_weight);

        let dual_cfg = PastorAssetPricingPriorAllocationConfig {
            sample_alpha_estimate: Dual::<5>::variable(base[0], 0),
            prior_mispricing_std_sigma_alpha: Dual::<5>::variable(base[1], 1),
            sample_alpha_std_error: Dual::<5>::variable(base[2], 2),
            benchmark_beta: Dual::<5>::variable(base[3], 3),
            benchmark_expected_excess_return: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_pastor_dogmatic_prior_model_mispricing_allocation(&dual_cfg);
        let y = rd.alpha_shrinkage_intensity
            + rd.posterior_alpha
            + rd.optimal_active_weight
            + rd.optimal_benchmark_weight * Dual::<5>::from_f64(0.5);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_pastor_dogmatic_prior_model_mispricing_allocation(
                &PastorAssetPricingPriorAllocationConfig {
                    sample_alpha_estimate: bp[0],
                    prior_mispricing_std_sigma_alpha: bp[1],
                    sample_alpha_std_error: bp[2],
                    benchmark_beta: bp[3],
                    benchmark_expected_excess_return: bp[4],
                },
            );
            let rm = evaluate_pastor_dogmatic_prior_model_mispricing_allocation(
                &PastorAssetPricingPriorAllocationConfig {
                    sample_alpha_estimate: bm[0],
                    prior_mispricing_std_sigma_alpha: bm[1],
                    sample_alpha_std_error: bm[2],
                    benchmark_beta: bm[3],
                    benchmark_expected_excess_return: bm[4],
                },
            );
            let fp = rp.alpha_shrinkage_intensity
                + rp.posterior_alpha
                + rp.optimal_active_weight
                + rp.optimal_benchmark_weight * 0.5;
            let fm = rm.alpha_shrinkage_intensity
                + rm.posterior_alpha
                + rm.optimal_active_weight
                + rm.optimal_benchmark_weight * 0.5;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod brodie_daubechies_de_mol_sparse_markowitz_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brodie_daubechies_de_mol_sparse_markowitz_invariants_and_ad() {
        let base = [1.45_f64, -0.38, 0.16, 0.35, 0.15];
        let mk = |v: [f64; 5]| BrodieDaubechiesDeMolSparseMarkowitzSpec {
            unconstrained_markowitz_weight: v[0],
            unconstrained_short_leg_weight: v[1],
            l1_sparsity_penalty_tau: v[2],
            asset_correlation_rho: v[3],
            portfolio_volatility: v[4],
        };
        let r0 = evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(&mk(base));
        assert!(r0.sparse_active_long_weight > 1.0);
        assert!(r0.sparse_short_exposure > 0.0 && r0.sparse_short_exposure < 0.38);
        assert!(r0.regularized_gross_leverage_l1 > 1.0);
        assert!(r0.stabilized_sparse_sharpe_ratio > 0.0);

        // Higher L1 penalty tau shrinks short exposure and reduces gross L1 norm
        let mut hi_tau = base;
        hi_tau[2] += 0.12;
        let r_tau = evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(&mk(hi_tau));
        assert!(r_tau.sparse_short_exposure < r0.sparse_short_exposure);
        assert!(r_tau.regularized_gross_leverage_l1 < r0.regularized_gross_leverage_l1);

        let d_cfg = BrodieDaubechiesDeMolSparseMarkowitzSpec {
            unconstrained_markowitz_weight: Dual::<5>::variable(base[0], 0),
            unconstrained_short_leg_weight: Dual::<5>::variable(base[1], 1),
            l1_sparsity_penalty_tau: Dual::<5>::variable(base[2], 2),
            asset_correlation_rho: Dual::<5>::variable(base[3], 3),
            portfolio_volatility: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(&d_cfg)
            .regularized_gross_leverage_l1;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(&mk(vp))
                .regularized_gross_leverage_l1;
            let fm = evaluate_brodie_daubechies_de_mol_sparse_markowitz_allocation(&mk(vm))
                .regularized_gross_leverage_l1;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod frahm_memmel_dominating_min_variance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn frahm_memmel_dominating_min_variance_invariants_and_ad() {
        let base = [0.018_f64, 0.026, 30.0, 120.0, 0.085];
        let mk = |v: [f64; 5]| FrahmMemmelDominatingMinVarSpec {
            sample_gmv_variance: v[0],
            naive_reference_variance: v[1],
            asset_count_n: v[2],
            sample_length_t: v[3],
            sample_gmv_active_weight: v[4],
        };
        let r0 = evaluate_frahm_memmel_dominating_shrinkage_min_variance(&mk(base));
        assert!(
            r0.stein_shrinkage_intensity_kappa > 0.0 && r0.stein_shrinkage_intensity_kappa < 1.0
        );
        assert!(r0.dominating_shrunk_weight > 1.0 / 30.0 && r0.dominating_shrunk_weight < 0.085);
        assert!(r0.out_of_sample_variance_reduction_bps > 0.0);
        assert!(r0.expected_oos_portfolio_volatility > base[0].sqrt());

        // Larger sample length T reduces estimation error and lowers shrinkage intensity kappa
        let mut hi_t = base;
        hi_t[3] += 60.0;
        let r_hi = evaluate_frahm_memmel_dominating_shrinkage_min_variance(&mk(hi_t));
        assert!(r_hi.stein_shrinkage_intensity_kappa < r0.stein_shrinkage_intensity_kappa);

        let d_cfg = FrahmMemmelDominatingMinVarSpec {
            sample_gmv_variance: Dual::<5>::variable(base[0], 0),
            naive_reference_variance: Dual::<5>::variable(base[1], 1),
            asset_count_n: Dual::<5>::variable(base[2], 2),
            sample_length_t: Dual::<5>::variable(base[3], 3),
            sample_gmv_active_weight: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_frahm_memmel_dominating_shrinkage_min_variance(&d_cfg)
            .dominating_shrunk_weight;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_frahm_memmel_dominating_shrinkage_min_variance(&mk(vp))
                .dominating_shrunk_weight;
            let fm = evaluate_frahm_memmel_dominating_shrinkage_min_variance(&mk(vm))
                .dominating_shrunk_weight;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-7);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod chopra_ziemba_estimation_sensitivity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn chopra_ziemba_estimation_sensitivity_invariants_and_ad() {
        let base = [0.024_f64, 0.018, 0.015, 5.0, 0.65];
        let mk = |v: [f64; 5]| ChopraZiembaEstimationSensitivitySpec {
            mean_return_error_sigma: v[0],
            variance_error_sigma: v[1],
            covariance_error_sigma: v[2],
            investor_risk_aversion_gamma: v[3],
            oracle_portfolio_sharpe_ratio: v[4],
        };
        let r0 = evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(&mk(base));
        // Famous Chopra & Ziemba (1993) hierarchy: mean errors dominate variance/covariance errors
        assert!(r0.mean_error_cash_equivalent_loss_bps > r0.second_moment_cash_equivalent_loss_bps);
        assert!(r0.mean_to_covariance_importance_ratio > 3.0);
        assert!(r0.net_certainty_equivalent_return_bps > 0.0);

        // Higher mean estimation error reduces net certainty-equivalent return
        let mut hi_m = base;
        hi_m[0] += 0.010;
        let r_hi = evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(&mk(hi_m));
        assert!(r_hi.net_certainty_equivalent_return_bps < r0.net_certainty_equivalent_return_bps);

        let d_cfg = ChopraZiembaEstimationSensitivitySpec {
            mean_return_error_sigma: Dual::<5>::variable(base[0], 0),
            variance_error_sigma: Dual::<5>::variable(base[1], 1),
            covariance_error_sigma: Dual::<5>::variable(base[2], 2),
            investor_risk_aversion_gamma: Dual::<5>::variable(base[3], 3),
            oracle_portfolio_sharpe_ratio: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(&d_cfg)
            .net_certainty_equivalent_return_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(&mk(vp))
                .net_certainty_equivalent_return_bps;
            let fm = evaluate_chopra_ziemba_mean_variance_estimation_sensitivity(&mk(vm))
                .net_certainty_equivalent_return_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod mackinlay_pastor_missing_factor_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mackinlay_pastor_missing_factor_invariants_and_ad() {
        let base = [0.068_f64, 0.022, 0.14, 0.036, 15.0];
        let mk = |v: [f64; 5]| MacKinlayPastorMissingFactorSpec {
            benchmark_factor_excess_return: v[0],
            asset_mispricing_alpha: v[1],
            missing_factor_squared_sharpe: v[2],
            residual_idiosyncratic_variance: v[3],
            sample_history_years: v[4],
        };
        let r0 = evaluate_mackinlay_pastor_missing_factor_portfolio(&mk(base));
        assert!(
            r0.missing_factor_shrinkage_weight > 0.0 && r0.missing_factor_shrinkage_weight < 1.0
        );
        assert!(r0.filtered_expected_excess_return > base[0]);
        assert!(r0.optimal_active_portfolio_weight > 0.0);
        assert!(r0.out_of_sample_sharpe_gain_bps > 0.0);

        // Longer sample history T_obs increases weight on the missing-factor restriction
        let mut hi_t = base;
        hi_t[4] += 10.0;
        let r_hi = evaluate_mackinlay_pastor_missing_factor_portfolio(&mk(hi_t));
        assert!(r_hi.missing_factor_shrinkage_weight > r0.missing_factor_shrinkage_weight);

        let d_cfg = MacKinlayPastorMissingFactorSpec {
            benchmark_factor_excess_return: Dual::<5>::variable(base[0], 0),
            asset_mispricing_alpha: Dual::<5>::variable(base[1], 1),
            missing_factor_squared_sharpe: Dual::<5>::variable(base[2], 2),
            residual_idiosyncratic_variance: Dual::<5>::variable(base[3], 3),
            sample_history_years: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_mackinlay_pastor_missing_factor_portfolio(&d_cfg)
            .optimal_active_portfolio_weight;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_mackinlay_pastor_missing_factor_portfolio(&mk(vp))
                .optimal_active_portfolio_weight;
            let fm = evaluate_mackinlay_pastor_missing_factor_portfolio(&mk(vm))
                .optimal_active_portfolio_weight;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod frost_savarino_empirical_bayes_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn frost_savarino_empirical_bayes_invariants_and_ad() {
        let mk = |v: [f64; 5]| FrostSavarinoEmpiricalBayesSpec {
            sample_asset_mean: v[0],
            grand_mean_prior: v[1],
            sample_pairwise_correlation: v[2],
            average_correlation_prior: v[3],
            sample_months: v[4],
        };
        let base = [0.095, 0.062, 0.58, 0.36, 60.0];
        let r0 = evaluate_frost_savarino_empirical_bayes_portfolio(&mk(base));
        assert!(r0.shrunken_expected_return > base[1] && r0.shrunken_expected_return < base[0]);
        assert!(
            r0.shrunken_pairwise_correlation > base[3]
                && r0.shrunken_pairwise_correlation < base[2]
        );

        let mut longer_t = base;
        longer_t[4] = 180.0; // longer history -> less shrinkage toward grand mean
        let r_long = evaluate_frost_savarino_empirical_bayes_portfolio(&mk(longer_t));
        assert!(r_long.shrunken_expected_return > r0.shrunken_expected_return);

        let d_spec = FrostSavarinoEmpiricalBayesSpec {
            sample_asset_mean: Dual::<5>::variable(base[0], 0),
            grand_mean_prior: Dual::<5>::variable(base[1], 1),
            sample_pairwise_correlation: Dual::<5>::variable(base[2], 2),
            average_correlation_prior: Dual::<5>::variable(base[3], 3),
            sample_months: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_frost_savarino_empirical_bayes_portfolio(&d_spec);
        let y = dr.shrunken_expected_return
            + dr.shrunken_pairwise_correlation
            + dr.empirical_bayes_portfolio_weight;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_frost_savarino_empirical_bayes_portfolio(&mk(vp));
            let rm = evaluate_frost_savarino_empirical_bayes_portfolio(&mk(vm));
            let fp = rp.shrunken_expected_return
                + rp.shrunken_pairwise_correlation
                + rp.empirical_bayes_portfolio_weight;
            let fm = rm.shrunken_expected_return
                + rm.shrunken_pairwise_correlation
                + rm.empirical_bayes_portfolio_weight;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod kandel_stambaugh_predictive_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kandel_stambaugh_predictive_allocation_invariants_and_ad() {
        let mk = |v: [f64; 5]| KandelStambaughPredictiveAllocationSpec {
            predictive_regression_r_squared: v[0],
            standardized_predictor_deviation: v[1],
            unconditional_equity_premium: v[2],
            no_predictability_prior_weight: v[3],
            relative_risk_aversion: v[4],
        };
        let base = [0.024, 1.35, 0.064, 0.35, 4.0];
        let r0 = evaluate_kandel_stambaugh_bayesian_predictive_allocation(&mk(base));
        assert!(r0.predictor_induced_allocation_shift > 0.10);
        assert!(r0.certainty_equivalent_predictability_bps > 15.0);

        let mut hi_r2 = base;
        hi_r2[0] = 0.048;
        let r_hi = evaluate_kandel_stambaugh_bayesian_predictive_allocation(&mk(hi_r2));
        assert!(
            r_hi.certainty_equivalent_predictability_bps
                > r0.certainty_equivalent_predictability_bps
        );

        let d_spec = KandelStambaughPredictiveAllocationSpec {
            predictive_regression_r_squared: Dual::<5>::variable(base[0], 0),
            standardized_predictor_deviation: Dual::<5>::variable(base[1], 1),
            unconditional_equity_premium: Dual::<5>::variable(base[2], 2),
            no_predictability_prior_weight: Dual::<5>::variable(base[3], 3),
            relative_risk_aversion: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_kandel_stambaugh_bayesian_predictive_allocation(&d_spec);
        let y = dr.optimal_bayesian_equity_weight
            + dr.predictor_induced_allocation_shift
            + dr.certainty_equivalent_predictability_bps * Dual::from_f64(0.01);
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_kandel_stambaugh_bayesian_predictive_allocation(&mk(vp));
            let rm = evaluate_kandel_stambaugh_bayesian_predictive_allocation(&mk(vm));
            let fp = rp.optimal_bayesian_equity_weight
                + rp.predictor_induced_allocation_shift
                + rp.certainty_equivalent_predictability_bps * 0.01;
            let fm = rm.optimal_bayesian_equity_weight
                + rm.predictor_induced_allocation_shift
                + rm.certainty_equivalent_predictability_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod koijen_rodriguez_sbuelz_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn koijen_rodriguez_sbuelz_allocation_invariants_and_ad() {
        let base = [0.032, 0.048, 0.16, 5.0, 10.0];
        let mk = |v: [f64; 5]| KoijenRodriguezSbuelzAllocationSpec {
            momentum_state_signal: v[0],
            mean_reversion_valuation_signal: v[1],
            equity_volatility: v[2],
            relative_risk_aversion: v[3],
            investment_horizon_years: v[4],
        };
        let m0 = evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(&mk(base));
        assert!(m0.myopic_equity_weight > 0.50);
        assert!(m0.momentum_intertemporal_hedge_weight < 0.0);
        assert!(m0.mean_reversion_intertemporal_hedge_weight > 0.0);
        assert!(m0.total_strategic_equity_weight > m0.myopic_equity_weight);

        let dual_spec = KoijenRodriguezSbuelzAllocationSpec {
            momentum_state_signal: Dual::<5>::variable(base[0], 0),
            mean_reversion_valuation_signal: Dual::<5>::variable(base[1], 1),
            equity_volatility: Dual::<5>::variable(base[2], 2),
            relative_risk_aversion: Dual::<5>::variable(base[3], 3),
            investment_horizon_years: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(&dual_spec);
        let target = |m: &KoijenRodriguezSbuelzAllocationMetrics<f64>| {
            100.0 * m.myopic_equity_weight
                + 100.0 * m.momentum_intertemporal_hedge_weight
                + 100.0 * m.mean_reversion_intertemporal_hedge_weight
                + 100.0 * m.total_strategic_equity_weight
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.myopic_equity_weight
            + Dual::<5>::from_f64(100.0) * md.momentum_intertemporal_hedge_weight
            + Dual::<5>::from_f64(100.0) * md.mean_reversion_intertemporal_hedge_weight
            + Dual::<5>::from_f64(100.0) * md.total_strategic_equity_weight;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(
                &evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(&mk(vp)),
            ) - target(
                &evaluate_koijen_rodriguez_sbuelz_momentum_mean_reversion_allocation(&mk(vm)),
            )) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod evaluate_detemple_zapatero_habit_formation_portfolio_hedging_tests {
    use super::*;

    #[test]
    fn test_detemple_zapatero_habit_formation_portfolio_hedging_ad_and_invariants() {
        let spec = DetempleZapateroHabitPortfolioSpec {
            current_consumption: 100.0,
            habit_stock_level: 72.0,
            utility_curvature_gamma: 2.0,
            habit_decay_rate: 0.35,
            habit_consumption_sensitivity: 0.15,
            market_sharpe_ratio: 0.42,
            market_volatility: 0.16,
        };
        let m = evaluate_detemple_zapatero_habit_formation_portfolio_hedging(&spec);
        assert!((m.surplus_consumption_ratio - 0.28).abs() < 1e-12);
        assert!(m.effective_relative_risk_aversion > 5.0);
        assert!(m.myopic_habit_equity_weight > 0.2);
        assert!(m.total_optimal_equity_weight < m.myopic_habit_equity_weight);

        use ql_ad::Dual;
        let spec_d = DetempleZapateroHabitPortfolioSpec {
            current_consumption: Dual::<5>::variable(100.0, 0),
            habit_stock_level: Dual::<5>::variable(72.0, 1),
            utility_curvature_gamma: Dual::<5>::variable(2.0, 2),
            habit_decay_rate: Dual::<5>::variable(0.35, 3),
            habit_consumption_sensitivity: Dual::<5>::from_value(0.15),
            market_sharpe_ratio: Dual::<5>::variable(0.42, 4),
            market_volatility: Dual::<5>::from_value(0.16),
        };
        let md = evaluate_detemple_zapatero_habit_formation_portfolio_hedging(&spec_d);
        assert!((md.total_optimal_equity_weight.val - m.total_optimal_equity_weight).abs() < 1e-12);
        assert!(
            md.total_optimal_equity_weight
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_balduzzi_lynch_transaction_cost_predictability_allocation_tests {
    use super::*;

    #[test]
    fn test_balduzzi_lynch_transaction_cost_predictability_allocation_ad_and_invariants() {
        let spec = BalduzziLynchTransactionAllocationSpec {
            baseline_excess_return: 0.06,
            predictor_return_slope: 0.025,
            current_predictor_z: 0.80,
            return_volatility: 0.16,
            proportional_transaction_cost: 0.005,
            risk_aversion_gamma: 4.0,
        };
        let m = evaluate_balduzzi_lynch_transaction_cost_predictability_allocation(&spec);
        assert!(m.frictionless_target_weight > 0.70);
        assert!(m.no_trade_band_half_width > 0.01 && m.no_trade_band_half_width < 0.20);
        assert!(m.transaction_adjusted_weight < m.frictionless_target_weight);
        assert!(m.predictability_utility_gain_bps > 10.0);

        use ql_ad::Dual;
        let spec_d = BalduzziLynchTransactionAllocationSpec {
            baseline_excess_return: Dual::<5>::variable(0.06, 0),
            predictor_return_slope: Dual::<5>::variable(0.025, 1),
            current_predictor_z: Dual::<5>::variable(0.80, 2),
            return_volatility: Dual::<5>::variable(0.16, 3),
            proportional_transaction_cost: Dual::<5>::variable(0.005, 4),
            risk_aversion_gamma: Dual::<5>::from_value(4.0),
        };
        let md = evaluate_balduzzi_lynch_transaction_cost_predictability_allocation(&spec_d);
        assert!((md.transaction_adjusted_weight.val - m.transaction_adjusted_weight).abs() < 1e-12);
        assert!(
            md.transaction_adjusted_weight
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod campbell_chan_viceira_strategic_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn campbell_chan_viceira_strategic_invariants_and_ad_parity() {
        let x0 = [0.068_f64, 0.165, 5.0, 0.42, 0.92];
        let mk = |v: [f64; 5]| CampbellChanViceiraStrategicSpec {
            expected_excess_return: v[0],
            return_volatility: v[1],
            relative_risk_aversion: v[2],
            discount_rate_mean_reversion_cov: v[3],
            predictor_persistence_phi: v[4],
        };
        let base = evaluate_campbell_chan_viceira_multivariate_strategic_allocation(&mk(x0));
        assert!(base.myopic_equity_weight > 0.0);
        assert!(base.intertemporal_hedging_demand > 0.0);
        assert!(base.total_strategic_equity_weight > base.myopic_equity_weight);

        let mut log_util = x0;
        log_util[2] = 1.05;
        let r_log = evaluate_campbell_chan_viceira_multivariate_strategic_allocation(&mk(log_util));
        assert!(r_log.hedging_share_of_total_demand < base.hedging_share_of_total_demand);

        let dual_spec = CampbellChanViceiraStrategicSpec {
            expected_excess_return: Dual::<5>::variable(x0[0], 0),
            return_volatility: Dual::<5>::variable(x0[1], 1),
            relative_risk_aversion: Dual::<5>::variable(x0[2], 2),
            discount_rate_mean_reversion_cov: Dual::<5>::variable(x0[3], 3),
            predictor_persistence_phi: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_campbell_chan_viceira_multivariate_strategic_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_campbell_chan_viceira_multivariate_strategic_allocation(&mk(xp))
                .total_strategic_equity_weight;
            let ym = evaluate_campbell_chan_viceira_multivariate_strategic_allocation(&mk(xm))
                .total_strategic_equity_weight;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_strategic_equity_weight.d[i].abs() > 1e-9);
            assert!((ad.total_strategic_equity_weight.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod ang_bekaert_international_regime_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ang_bekaert_international_regime_invariants_and_ad_parity() {
        let x0 = [0.075_f64, 0.42, 0.82, 0.25, 5.0];
        let mk = |v: [f64; 5]| AngBekaertInternationalRegimeSpec {
            normal_regime_excess_return: v[0],
            normal_regime_correlation: v[1],
            bear_regime_correlation: v[2],
            bear_regime_probability: v[3],
            relative_risk_aversion: v[4],
        };
        let base = evaluate_ang_bekaert_international_regime_switching_allocation(&mk(x0));
        assert!(base.effective_regime_correlation > x0[1]);
        assert!(base.asymmetric_correlation_weight_reduction > 0.0);
        assert!(base.ignoring_regime_shift_cost_bps > 10.0);

        let mut hi_bear = x0;
        hi_bear[3] = 0.50;
        let r_bear = evaluate_ang_bekaert_international_regime_switching_allocation(&mk(hi_bear));
        assert!(
            r_bear.regime_switching_international_weight
                < base.regime_switching_international_weight
        );

        let dual_spec = AngBekaertInternationalRegimeSpec {
            normal_regime_excess_return: Dual::<5>::variable(x0[0], 0),
            normal_regime_correlation: Dual::<5>::variable(x0[1], 1),
            bear_regime_correlation: Dual::<5>::variable(x0[2], 2),
            bear_regime_probability: Dual::<5>::variable(x0[3], 3),
            relative_risk_aversion: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ang_bekaert_international_regime_switching_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ang_bekaert_international_regime_switching_allocation(&mk(xp))
                .ignoring_regime_shift_cost_bps;
            let ym = evaluate_ang_bekaert_international_regime_switching_allocation(&mk(xm))
                .ignoring_regime_shift_cost_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.ignoring_regime_shift_cost_bps.d[i].abs() > 1e-9);
            assert!((ad.ignoring_regime_shift_cost_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod bodie_merton_samuelson_labor_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bodie_merton_samuelson_labor_invariants_and_ad_parity() {
        let x0 = [1.20_f64, 1.85, 0.062, 0.18, 0.22, 0.45];
        let mk = |v: [f64; 6]| BodieMertonSamuelsonLaborSpec {
            financial_wealth: v[0],
            human_capital_pv: v[1],
            equity_risk_premium: v[2],
            equity_volatility: v[3],
            human_capital_equity_beta: v[4],
            labor_flexibility_elasticity: v[5],
        };
        let base = evaluate_bodie_merton_samuelson_labor_flexibility_allocation(&mk(x0));
        assert!(base.fixed_labor_equity_share > base.financial_only_merton_share);
        assert!(base.optimal_bms_equity_share > base.fixed_labor_equity_share);

        let mut hi_flex = x0;
        hi_flex[5] = 0.75;
        let r_flex = evaluate_bodie_merton_samuelson_labor_flexibility_allocation(&mk(hi_flex));
        assert!(r_flex.optimal_bms_equity_share > base.optimal_bms_equity_share);

        let dual_spec = BodieMertonSamuelsonLaborSpec {
            financial_wealth: Dual::<6>::variable(x0[0], 0),
            human_capital_pv: Dual::<6>::variable(x0[1], 1),
            equity_risk_premium: Dual::<6>::variable(x0[2], 2),
            equity_volatility: Dual::<6>::variable(x0[3], 3),
            human_capital_equity_beta: Dual::<6>::variable(x0[4], 4),
            labor_flexibility_elasticity: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_bodie_merton_samuelson_labor_flexibility_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bodie_merton_samuelson_labor_flexibility_allocation(&mk(xp))
                .optimal_bms_equity_share;
            let ym = evaluate_bodie_merton_samuelson_labor_flexibility_allocation(&mk(xm))
                .optimal_bms_equity_share;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.optimal_bms_equity_share.d[i].abs() > 1e-9);
            assert!((ad.optimal_bms_equity_share.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod cvitanic_karatzas_constrained_portfolio_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cvitanic_karatzas_constrained_portfolio_invariants_and_ad_parity() {
        let x0 = [0.078_f64, 0.19, 2.20, 0.65];
        let mk = |v: [f64; 4]| CvitanicKaratzasConstrainedPortfolioSpec {
            risky_excess_return: v[0],
            risky_volatility: v[1],
            risk_aversion_gamma: v[2],
            upper_weight_constraint_cap: v[3],
        };
        let base = evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(&mk(x0));
        assert!(base.unconstrained_merton_weight > x0[3]);
        assert!(base.dual_auxiliary_drift_adjustment < 0.0);
        assert!(base.constraint_welfare_loss_bps > 0.0);

        let mut tighter_cap = x0;
        tighter_cap[3] = 0.50;
        let r_tc =
            evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(&mk(tighter_cap));
        assert!(r_tc.constraint_welfare_loss_bps > base.constraint_welfare_loss_bps);

        let dual_spec = CvitanicKaratzasConstrainedPortfolioSpec {
            risky_excess_return: Dual::<4>::variable(x0[0], 0),
            risky_volatility: Dual::<4>::variable(x0[1], 1),
            risk_aversion_gamma: Dual::<4>::variable(x0[2], 2),
            upper_weight_constraint_cap: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(&mk(xp))
                .constraint_welfare_loss_bps;
            let ym = evaluate_cvitanic_karatzas_convex_duality_constrained_portfolio(&mk(xm))
                .constraint_welfare_loss_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.constraint_welfare_loss_bps.d[i].abs() > 1e-9);
            assert!((ad.constraint_welfare_loss_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod heaton_lucas_background_risk_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn heaton_lucas_background_risk_invariants_and_ad_parity() {
        let x0 = [0.065_f64, 0.18, 0.24, 0.35, 0.45];
        let mk = |v: [f64; 5]| HeatonLucasBackgroundRiskConfig {
            equity_excess_return: v[0],
            equity_volatility: v[1],
            background_income_volatility: v[2],
            income_equity_correlation: v[3],
            background_income_wealth_share: v[4],
        };
        let base = evaluate_heaton_lucas_background_income_risk_portfolio_choice(&mk(x0));
        assert!(base.correlation_hedging_crowd_out > 0.0);
        assert!(base.background_variance_temperance_crowd_out > 0.0);
        assert!(base.optimal_heaton_lucas_equity_weight < base.frictionless_merton_equity_weight);

        let mut hi_rho = x0;
        hi_rho[3] = 0.55;
        let r_rho = evaluate_heaton_lucas_background_income_risk_portfolio_choice(&mk(hi_rho));
        assert!(r_rho.optimal_heaton_lucas_equity_weight < base.optimal_heaton_lucas_equity_weight);

        let dual_cfg = HeatonLucasBackgroundRiskConfig {
            equity_excess_return: Dual::<5>::variable(x0[0], 0),
            equity_volatility: Dual::<5>::variable(x0[1], 1),
            background_income_volatility: Dual::<5>::variable(x0[2], 2),
            income_equity_correlation: Dual::<5>::variable(x0[3], 3),
            background_income_wealth_share: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_heaton_lucas_background_income_risk_portfolio_choice(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_heaton_lucas_background_income_risk_portfolio_choice(&mk(xp))
                .optimal_heaton_lucas_equity_weight;
            let ym = evaluate_heaton_lucas_background_income_risk_portfolio_choice(&mk(xm))
                .optimal_heaton_lucas_equity_weight;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.optimal_heaton_lucas_equity_weight.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod viceira_labor_income_retirement_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn viceira_labor_income_retirement_invariants_and_ad_parity() {
        let x0 = [0.062_f64, 0.18, 0.10, 0.25, 0.04];
        let mk = |v: [f64; 5]| ViceiraLaborIncomeRetirementConfig {
            equity_risk_premium: v[0],
            equity_volatility: v[1],
            labor_income_shock_volatility: v[2],
            labor_stock_correlation: v[3],
            retirement_hazard_probability: v[4],
        };
        let base = evaluate_viceira_labor_income_retirement_portfolio_choice(&mk(x0));
        assert!(base.retired_investor_equity_weight > 0.0);
        assert!(base.human_capital_wealth_multiplier > 1.0);
        assert!(base.employed_investor_optimal_equity_weight > base.retired_investor_equity_weight);

        let mut near_ret = x0;
        near_ret[4] = 0.20;
        let r_ret = evaluate_viceira_labor_income_retirement_portfolio_choice(&mk(near_ret));
        assert!(
            r_ret.employed_investor_optimal_equity_weight
                < base.employed_investor_optimal_equity_weight
        );

        let dual_cfg = ViceiraLaborIncomeRetirementConfig {
            equity_risk_premium: Dual::<5>::variable(x0[0], 0),
            equity_volatility: Dual::<5>::variable(x0[1], 1),
            labor_income_shock_volatility: Dual::<5>::variable(x0[2], 2),
            labor_stock_correlation: Dual::<5>::variable(x0[3], 3),
            retirement_hazard_probability: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_viceira_labor_income_retirement_portfolio_choice(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_viceira_labor_income_retirement_portfolio_choice(&mk(xp))
                .employed_investor_optimal_equity_weight;
            let ym = evaluate_viceira_labor_income_retirement_portfolio_choice(&mk(xm))
                .employed_investor_optimal_equity_weight;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.employed_investor_optimal_equity_weight.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod benzoni_collin_dufresne_goldstein_labor_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn benzoni_collin_dufresne_goldstein_labor_invariants_and_ad_parity() {
        let x0 = [28.0_f64, 0.16, 0.060, 0.17, 5.0];
        let mk = |v: [f64; 5]| BenzoniCollinDufresneGoldsteinLaborConfig {
            remaining_career_horizon_years: v[0],
            labor_dividend_cointegration_kappa: v[1],
            equity_risk_premium: v[2],
            equity_volatility: v[3],
            relative_risk_aversion_gamma: v[4],
        };
        let base =
            evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(&mk(x0));
        assert!(base.human_capital_equity_beta > 0.5 && base.human_capital_equity_beta < 1.0);
        assert!(base.cointegration_equity_crowd_out > 0.0);

        let mut hi_kap = x0;
        hi_kap[1] = 0.32;
        let r_kap = evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
            &mk(hi_kap),
        );
        assert!(r_kap.human_capital_equity_beta > base.human_capital_equity_beta);
        assert!(r_kap.optimal_financial_equity_weight < base.optimal_financial_equity_weight);

        let dual_cfg = BenzoniCollinDufresneGoldsteinLaborConfig {
            remaining_career_horizon_years: Dual::<5>::variable(x0[0], 0),
            labor_dividend_cointegration_kappa: Dual::<5>::variable(x0[1], 1),
            equity_risk_premium: Dual::<5>::variable(x0[2], 2),
            equity_volatility: Dual::<5>::variable(x0[3], 3),
            relative_risk_aversion_gamma: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
            &dual_cfg,
        );
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
                    &mk(xp),
                )
                .optimal_financial_equity_weight;
            let ym =
                evaluate_benzoni_collin_dufresne_goldstein_cointegrated_labor_income_portfolio(
                    &mk(xm),
                )
                .optimal_financial_equity_weight;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.optimal_financial_equity_weight.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod wachter_exact_mean_reverting_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn wachter_exact_mean_reverting_allocation_invariants_and_ad_parity() {
        let base = [0.36_f64, 0.34, 0.25, 0.16, 4.5, 10.0];
        let mk = |v: [f64; 6]| WachterMeanRevertingAllocationSpec {
            current_sharpe_ratio_state: v[0],
            long_run_sharpe_ratio: v[1],
            sharpe_mean_reversion_speed: v[2],
            return_volatility: v[3],
            risk_aversion_gamma: v[4],
            remaining_horizon_years: v[5],
        };
        let r0 = evaluate_wachter_exact_complete_market_mean_reverting_allocation(&mk(base));
        assert!(r0.intertemporal_hedging_demand_weight > 0.0);
        assert!(r0.total_optimal_equity_weight > r0.myopic_merton_weight);
        assert!(r0.horizon_allocation_slope > 0.0);

        let mut long_tau = base;
        long_tau[5] = 20.0;
        let r_long =
            evaluate_wachter_exact_complete_market_mean_reverting_allocation(&mk(long_tau));
        assert!(r_long.total_optimal_equity_weight > r0.total_optimal_equity_weight);

        let dual_spec = WachterMeanRevertingAllocationSpec {
            current_sharpe_ratio_state: Dual::<6>::variable(base[0], 0),
            long_run_sharpe_ratio: Dual::<6>::variable(base[1], 1),
            sharpe_mean_reversion_speed: Dual::<6>::variable(base[2], 2),
            return_volatility: Dual::<6>::variable(base[3], 3),
            risk_aversion_gamma: Dual::<6>::variable(base[4], 4),
            remaining_horizon_years: Dual::<6>::variable(base[5], 5),
        };
        let rd = evaluate_wachter_exact_complete_market_mean_reverting_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_wachter_exact_complete_market_mean_reverting_allocation(&mk(vp))
                .total_optimal_equity_weight;
            let fm = evaluate_wachter_exact_complete_market_mean_reverting_allocation(&mk(vm))
                .total_optimal_equity_weight;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_optimal_equity_weight.d[i].abs() > 1e-9);
            assert!((rd.total_optimal_equity_weight.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod barberis_parameter_uncertainty_long_run_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barberis_parameter_uncertainty_long_run_invariants_and_ad_parity() {
        let base = [0.062_f64, 0.025, 0.24, 0.0008, 5.0, 10.0];
        let mk = |v: [f64; 6]| BarberisParameterUncertaintyAllocationSpec {
            point_estimate_excess_return: v[0],
            point_estimate_return_variance: v[1],
            predictability_mean_reversion_strength: v[2],
            posterior_parameter_uncertainty_variance: v[3],
            relative_risk_aversion: v[4],
            investment_horizon_years: v[5],
        };
        let r0 = evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation(&mk(base));
        // Barberis (2000): Bayesian parameter uncertainty reduces long-horizon equity allocation relative to plug-in
        assert!(r0.bayesian_uncertainty_adjusted_weight < r0.plug_in_predictable_equity_weight);
        assert!(r0.parameter_uncertainty_haircut > 0.0);

        let dual_spec = BarberisParameterUncertaintyAllocationSpec {
            point_estimate_excess_return: Dual::<6>::variable(base[0], 0),
            point_estimate_return_variance: Dual::<6>::variable(base[1], 1),
            predictability_mean_reversion_strength: Dual::<6>::variable(base[2], 2),
            posterior_parameter_uncertainty_variance: Dual::<6>::variable(base[3], 3),
            relative_risk_aversion: Dual::<6>::variable(base[4], 4),
            investment_horizon_years: Dual::<6>::variable(base[5], 5),
        };
        let rd =
            evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp =
                evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation(&mk(vp))
                    .bayesian_uncertainty_adjusted_weight;
            let fm =
                evaluate_barberis_parameter_uncertainty_predictable_long_run_allocation(&mk(vm))
                    .bayesian_uncertainty_adjusted_weight;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.bayesian_uncertainty_adjusted_weight.d[i].abs() > 1e-9);
            assert!((rd.bayesian_uncertainty_adjusted_weight.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod kim_omberg_nonmyopic_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kim_omberg_nonmyopic_allocation_invariants_and_ad_parity() {
        let x0 = [0.35, 0.32, 0.28, 0.14, 0.16, 4.0];
        let mk = |x: [f64; 6]| KimOmbergNonmyopicAllocationSpec {
            current_sharpe_ratio: x[0],
            long_run_sharpe_ratio: x[1],
            sharpe_mean_reversion_speed: x[2],
            sharpe_volatility: x[3],
            asset_return_volatility: x[4],
            relative_risk_aversion: x[5],
        };
        let base = evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation(&mk(x0));
        assert!(base.intertemporal_hedging_demand > 0.0);
        assert!(base.total_nonmyopic_weight > base.myopic_portfolio_weight);

        let dual_spec = KimOmbergNonmyopicAllocationSpec {
            current_sharpe_ratio: Dual::<6>::variable(x0[0], 0),
            long_run_sharpe_ratio: Dual::<6>::variable(x0[1], 1),
            sharpe_mean_reversion_speed: Dual::<6>::variable(x0[2], 2),
            sharpe_volatility: Dual::<6>::variable(x0[3], 3),
            asset_return_volatility: Dual::<6>::variable(x0[4], 4),
            relative_risk_aversion: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation(&mk(xp))
                .total_nonmyopic_weight;
            let ym = evaluate_kim_omberg_dynamic_nonmyopic_mean_reverting_allocation(&mk(xm))
                .total_nonmyopic_weight;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_nonmyopic_weight.d[i].abs() > 1e-9);
            assert!((ad.total_nonmyopic_weight.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod brennan_schwartz_lagnado_strategic_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brennan_schwartz_lagnado_strategic_allocation_invariants_and_ad_parity() {
        let x0 = [0.065, 0.16, 0.25, 0.35, 3.5, 10.0];
        let mk = |x: [f64; 6]| BrennanSchwartzLagnadoStrategicAllocationSpec {
            equity_risk_premium: x[0],
            equity_volatility: x[1],
            dividend_yield_mean_reversion: x[2],
            short_rate_mean_reversion: x[3],
            relative_risk_aversion: x[4],
            horizon_years: x[5],
        };
        let base = evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(&mk(x0));
        assert!(base.intertemporal_state_hedging_weight > 0.0);
        assert!(base.strategic_equity_weight > base.myopic_equity_weight);

        let dual_spec = BrennanSchwartzLagnadoStrategicAllocationSpec {
            equity_risk_premium: Dual::<6>::variable(x0[0], 0),
            equity_volatility: Dual::<6>::variable(x0[1], 1),
            dividend_yield_mean_reversion: Dual::<6>::variable(x0[2], 2),
            short_rate_mean_reversion: Dual::<6>::variable(x0[3], 3),
            relative_risk_aversion: Dual::<6>::variable(x0[4], 4),
            horizon_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(&mk(xp))
                .strategic_equity_weight;
            let ym = evaluate_brennan_schwartz_lagnado_strategic_asset_allocation(&mk(xm))
                .strategic_equity_weight;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.strategic_equity_weight.d[i].abs() > 1e-9);
            assert!((ad.strategic_equity_weight.d[i] - fd).abs() < 1e-4);
        }
    }
}
