#![allow(dead_code, unused_imports)]
use super::*;

#[cfg(test)]
mod domain_suite_28_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn evar_cdar_and_factor_euler_invariants() {
        let rets = vec![
            -0.05, -0.035, -0.025, -0.02, -0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02,
            0.025, 0.03, 0.035, 0.04,
        ];
        let var90 = empirical_var(&rets, 0.90);
        let es90 = empirical_expected_shortfall(&rets, 0.90);
        let evar90 = entropic_value_at_risk(&rets, 0.90);
        assert!(var90 <= es90 + 1e-12 && es90 <= evar90 + 1e-12 && evar90 <= 0.05 + 1e-12);
        let dd = conditional_drawdown_at_risk(&rets, 0.75);
        assert!(dd.average_drawdown <= dd.cdar + 1e-12 && dd.cdar <= dd.max_drawdown + 1e-12);
        let w = vec![0.4, 0.6];
        let b = vec![vec![1.1, 0.3], vec![0.8, 0.9]];
        let fc = vec![vec![0.04, 0.005], vec![0.005, 0.02]];
        let idio = vec![0.01, 0.015];
        let attr = factor_risk_attribution(&w, &b, &fc, &idio);
        let sum_rc = attr.factor_risk_contributions.iter().sum::<f64>()
            + attr.idiosyncratic_risk_contribution;
        assert!((sum_rc - attr.total_volatility).abs() < 1e-12);
        let h = 1e-5;
        let eval_r0 = |r0: f64| {
            let mut r = rets.clone();
            r[0] = r0;
            entropic_value_at_risk(&r, 0.90)
        };
        let fd = (eval_r0(-0.05 + h) - eval_r0(-0.05 - h)) / (2.0 * h);
        type D = Dual<1>;
        let mut rd: Vec<D> = rets.iter().map(|&x| D::from_value(x)).collect();
        rd[0] = D::variable(-0.05, 0);
        let ad = entropic_value_at_risk(&rd, 0.90);
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_30_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn enb_riccati_root_identity_concentration_and_ad() {
        let c_id = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
        assert!(
            (effective_number_of_bets_minimum_torsion(&[0.5, 0.5], &c_id).enb - 2.0).abs() < 1e-12
        );
        assert!(
            (effective_number_of_bets_minimum_torsion(&[1.0, 0.0], &c_id).enb - 1.0).abs() < 1e-12
        );

        let c_corr = vec![vec![0.04, 0.015], vec![0.015, 0.09]];
        let rep = effective_number_of_bets_minimum_torsion(&[0.6, 0.4], &c_corr);
        assert!(rep.enb > 1.0 && rep.enb <= 2.0);
        assert!((rep.probabilities[0] + rep.probabilities[1] - 1.0).abs() < 1e-12);

        let h = 1e-5;
        let eval_w =
            |w0: f64| effective_number_of_bets_minimum_torsion(&[w0, 1.0 - w0], &c_corr).enb;
        let fd = (eval_w(0.6 + h) - eval_w(0.6 - h)) / (2.0 * h);
        type D = Dual<1>;
        let w_d = [
            D::variable(0.6, 0),
            D::from_value(1.0) - D::variable(0.6, 0),
        ];
        let c_d = vec![
            vec![D::from_value(0.04), D::from_value(0.015)],
            vec![D::from_value(0.015), D::from_value(0.09)],
        ];
        let ad = effective_number_of_bets_minimum_torsion(&w_d, &c_d).enb;
        assert!((ad.d[0] - fd).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_31_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mean_cdar_optimization_simplex_aversion_monotonicity_and_ad() {
        let path = vec![
            vec![0.04, 0.01],
            vec![-0.08, -0.01],
            vec![-0.06, -0.005],
            vec![0.05, 0.012],
            vec![-0.05, -0.008],
            vec![0.03, 0.010],
        ];
        let low_av = MeanCdarPortfolioSpec {
            path_asset_returns: path.clone(),
            expected_returns: vec![0.10, 0.04],
            cdar_aversion: 0.2,
            confidence: 0.80,
            smoothing_eps: 1e-3,
        };
        let high_av = MeanCdarPortfolioSpec {
            cdar_aversion: 8.0,
            ..low_av.clone()
        };
        let r_low = optimize_mean_cdar_portfolio(&low_av);
        let r_high = optimize_mean_cdar_portfolio(&high_av);
        assert!((r_high.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(r_high.weights.iter().all(|&w| w >= 0.0));
        // Higher CDaR aversion shifts weight toward the low-drawdown asset 1 and lowers portfolio CDaR
        assert!(r_high.cdar <= r_low.cdar);
        assert!(r_high.weights[1] > r_low.weights[1]);
        assert!(r_high.dar_threshold <= r_high.cdar + 1e-6);
        assert!(r_high.cdar <= r_high.max_drawdown + 1e-6);

        let h = 1e-5;
        let eval_mu0 = |mu0: f64| {
            let mut s = high_av.clone();
            s.expected_returns[0] = mu0;
            optimize_mean_cdar_portfolio(&s).weights[0]
        };
        let fd = (eval_mu0(0.10 + h) - eval_mu0(0.10 - h)) / (2.0 * h);
        type D = Dual<1>;
        let path_d: Vec<Vec<D>> = path
            .iter()
            .map(|r| r.iter().map(|&x| D::from_value(x)).collect())
            .collect();
        let spec_d = MeanCdarPortfolioSpec {
            path_asset_returns: path_d,
            expected_returns: vec![D::variable(0.10, 0), D::from_value(0.04)],
            cdar_aversion: D::from_value(8.0),
            confidence: 0.80,
            smoothing_eps: 1e-3,
        };
        let ad = optimize_mean_cdar_portfolio(&spec_d).weights[0];
        assert!(ad.d[0] > 0.0);
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_32_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn expectile_exvar_euler_additivity_tau_monotonicity_and_ad() {
        let scen = vec![
            vec![-0.07, -0.01],
            vec![-0.05, -0.008],
            vec![-0.02, 0.005],
            vec![0.01, 0.009],
            vec![0.04, 0.012],
            vec![0.06, 0.015],
        ];
        let spec50 = ExpectileRiskAndPortfolioSpec {
            scenario_returns: scen.clone(),
            initial_weights: vec![0.5, 0.5],
            tau_confidence: 0.50,
            return_weight_lambda: 0.2,
            smoothing_eps: 1e-4,
        };
        let spec90 = ExpectileRiskAndPortfolioSpec {
            tau_confidence: 0.90,
            ..spec50.clone()
        };
        let r50 = evaluate_and_optimize_expectile_portfolio(&spec50);
        let r90 = evaluate_and_optimize_expectile_portfolio(&spec90);
        // Higher confidence tau_confidence = 0.90 increases Expectile EXVaR
        assert!(r90.initial_expectile_exvar > r50.initial_expectile_exvar);
        // Exact Euler homogeneity: sum of component EXVaR == total EXVaR
        let sum_init: f64 = r90.initial_component_exvar.iter().sum();
        let sum_opt: f64 = r90.optimal_component_exvar.iter().sum();
        assert!((sum_init - r90.initial_expectile_exvar).abs() < 1e-12);
        assert!((sum_opt - r90.optimal_expectile_exvar).abs() < 1e-12);

        let h = 1e-5;
        let eval_w0 = |w0: f64| {
            let mut s = spec90.clone();
            s.initial_weights = vec![w0, 1.0 - w0];
            evaluate_and_optimize_expectile_portfolio(&s).initial_expectile_exvar
        };
        let fd = (eval_w0(0.5 + h) - eval_w0(0.5 - h)) / (2.0 * h);
        type D = Dual<1>;
        let scen_d: Vec<Vec<D>> = scen
            .iter()
            .map(|r| r.iter().map(|&x| D::from_value(x)).collect())
            .collect();
        let w0_d = D::variable(0.5, 0);
        let spec_d = ExpectileRiskAndPortfolioSpec {
            scenario_returns: scen_d,
            initial_weights: vec![w0_d, D::one() - w0_d],
            tau_confidence: 0.90,
            return_weight_lambda: D::from_value(0.2),
            smoothing_eps: 1e-4,
        };
        let ad = evaluate_and_optimize_expectile_portfolio(&spec_d).initial_expectile_exvar;
        assert!(ad.d[0] > 0.0);
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_36_tests {
    use super::*;
    use ql_ad::Dual;
    fn mk<T: Real>(a: T) -> McNeilEmbrechtsPotGpdBacktestSpec<T> {
        McNeilEmbrechtsPotGpdBacktestSpec {
            historical_losses: vec![
                T::from_f64(1.0),
                T::from_f64(2.0),
                T::from_f64(3.0) + a,
                T::from_f64(4.0),
                T::from_f64(5.0),
            ],
            threshold_u: T::from_f64(1.0),
            confidence_alpha: T::from_f64(0.95),
            spectral_risk_aversion_k: T::from_f64(2.0),
            backtest_var_threshold: T::from_f64(3.0),
        }
    }
    #[test]
    fn pot_gpd_suite36() {
        let r = evaluate_mcneil_embrechts_pot_gpd_and_christoffersen_backtest(&mk(0.0));
        assert!(r.pot_gpd_expected_shortfall > r.pot_gpd_var && r.pot_gpd_var > 1.0);
        assert!(
            (r.christoffersen_lr_cc - (r.kupiec_lr_uc + r.christoffersen_lr_ind)).abs() < 1e-12
        );
        let h = 1e-5;
        let fd = (evaluate_mcneil_embrechts_pot_gpd_and_christoffersen_backtest(
            &McNeilEmbrechtsPotGpdBacktestSpec {
                confidence_alpha: 0.95 + h,
                ..mk(0.0)
            },
        )
        .pot_gpd_expected_shortfall
            - evaluate_mcneil_embrechts_pot_gpd_and_christoffersen_backtest(
                &McNeilEmbrechtsPotGpdBacktestSpec {
                    confidence_alpha: 0.95 - h,
                    ..mk(0.0)
                },
            )
            .pot_gpd_expected_shortfall)
            / (2.0 * h);
        let ad = evaluate_mcneil_embrechts_pot_gpd_and_christoffersen_backtest(
            &McNeilEmbrechtsPotGpdBacktestSpec {
                confidence_alpha: Dual::<1>::variable(0.95, 0),
                ..mk(Dual::zero())
            },
        )
        .pot_gpd_expected_shortfall;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
    fn br_spec<T: Real>(x: T) -> BaconCarinoMultiPeriodBrinsonSpec<T> {
        BaconCarinoMultiPeriodBrinsonSpec {
            portfolio_weights_by_period: vec![vec![T::from_f64(0.6), T::from_f64(0.4)]; 2],
            benchmark_weights_by_period: vec![vec![T::from_f64(0.5), T::from_f64(0.5)]; 2],
            portfolio_returns_by_period: vec![
                vec![T::from_f64(0.10) + x, T::from_f64(0.02)],
                vec![T::from_f64(0.04), T::from_f64(0.01)],
            ],
            benchmark_returns_by_period: vec![
                vec![T::from_f64(0.08), T::from_f64(0.01)],
                vec![T::from_f64(0.03), T::from_f64(0.015)],
            ],
            fx_spot_returns_by_sector: vec![T::from_f64(0.01), T::from_f64(-0.005)],
            foreign_cash_rates_by_sector: vec![T::from_f64(0.02), T::from_f64(0.01)],
            domestic_cash_rate: T::from_f64(0.03),
        }
    }
    #[test]
    fn brinson_carino_suite36() {
        let r = evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(&br_spec(0.0));
        assert!(r.multi_period_linking_residual.abs() < 1e-12);
        let h = 1e-5;
        let fd = (evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(&br_spec(h))
            .carino_linked_selection_total
            - evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(&br_spec(-h))
                .carino_linked_selection_total)
            / (2.0 * h);
        let ad = evaluate_bacon_carino_brinson_and_karnosky_singer_attribution(&br_spec(
            Dual::<1>::variable(0.0, 0),
        ))
        .carino_linked_selection_total;
        assert!((ad.d[0] - fd).abs() < 1e-9);
    }
}

#[cfg(test)]
mod domain_suite_37_tests {
    use super::*;
    use ql_ad::Dual;
    fn hj<T: Real>(x: T) -> CochraneHansenJagannathanSdfSpec<T> {
        CochraneHansenJagannathanSdfSpec {
            mean_excess_returns: [x, T::from_f64(0.05)],
            excess_return_cov: [
                [T::from_f64(0.04), T::from_f64(0.01)],
                [T::from_f64(0.01), T::from_f64(0.06)],
            ],
            risk_free_rate: T::from_f64(0.02),
            candidate_sdf_pricing_errors: [T::from_f64(0.01), T::from_f64(-0.01)],
            steady_state_log_dp_ratio: T::from_f64(1.0),
            var1_companion_matrix: [[T::from_f64(0.9), T::zero()], [T::zero(), T::from_f64(0.8)]],
            state_innovation_cov: [
                [T::from_f64(0.02), T::zero()],
                [T::zero(), T::from_f64(0.03)],
            ],
        }
    }
    #[test]
    fn hj_dual_fd_and_share_partition() {
        let r = evaluate_cochrane_hansen_jagannathan_sdf_and_campbell_shiller(&hj(0.04));
        assert!(
            (r.discount_rate_news_variance_share + r.cash_flow_news_variance_share - 1.0).abs()
                < 1e-12
        );
        let h = 1e-5;
        let fd = (evaluate_cochrane_hansen_jagannathan_sdf_and_campbell_shiller(&hj(0.04 + h))
            .max_sharpe_ratio
            .val()
            - evaluate_cochrane_hansen_jagannathan_sdf_and_campbell_shiller(&hj(0.04 - h))
                .max_sharpe_ratio
                .val())
            / (2.0 * h);
        let ad = evaluate_cochrane_hansen_jagannathan_sdf_and_campbell_shiller(&hj(
            Dual::<1>::variable(0.04, 0),
        ))
        .max_sharpe_ratio;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
    fn cpt_spec<T: Real>(l: T, mid: T) -> WakkerTverskyKahnemanCptSpec<T> {
        WakkerTverskyKahnemanCptSpec {
            scenario_returns: [
                T::from_f64(-0.2),
                T::from_f64(-0.05),
                mid,
                T::from_f64(0.15),
            ],
            scenario_probabilities: [
                T::from_f64(0.1),
                T::from_f64(0.4),
                T::from_f64(0.4),
                T::from_f64(0.1),
            ],
            reference_return: T::zero(),
            alpha_gain: T::from_f64(0.88),
            beta_loss: T::from_f64(0.88),
            loss_aversion_lambda: l,
            prelec_gamma_gain: T::from_f64(0.7),
            prelec_gamma_loss: T::from_f64(0.7),
            prelec_delta: T::one(),
        }
    }
    #[test]
    fn cpt_lambda_dual_fd() {
        let r = evaluate_wakker_tversky_kahneman_cumulative_prospect_utility(&cpt_spec(2.25, 0.03));
        assert!(r.loss_tail_overweighting_ratio > 1.0);
        assert!(r.gain_tail_overweighting_ratio > 1.0);
        let h = 1e-5;
        let fd = (evaluate_wakker_tversky_kahneman_cumulative_prospect_utility(&cpt_spec(
            2.25,
            0.03 + h,
        ))
        .cumulative_prospect_utility
            - evaluate_wakker_tversky_kahneman_cumulative_prospect_utility(&cpt_spec(
                2.25,
                0.03 - h,
            ))
            .cumulative_prospect_utility)
            / (2.0 * h);
        let ad = evaluate_wakker_tversky_kahneman_cumulative_prospect_utility(&cpt_spec(
            Dual::<1>::from_value(2.25),
            Dual::<1>::variable(0.03, 0),
        ))
        .cumulative_prospect_utility;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
    fn lppl_noiseless<T: Real>(tc: T) -> SornetteLpplBubbleCrashSpec<T> {
        let times = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let log_prices = times
            .iter()
            .map(|&t| {
                let dt = T::from_f64(10.0 - t);
                let x = dt.pow(T::from_f64(0.5));
                let th = T::from_f64(6.0) * dt.ln();
                T::from_f64(5.0) - T::from_f64(0.4) * x + T::from_f64(0.02) * x * th.cos()
                    - T::from_f64(0.01) * x * th.sin()
            })
            .collect();
        SornetteLpplBubbleCrashSpec {
            observation_times: times.iter().map(|&t| T::from_f64(t)).collect(),
            log_prices,
            critical_time_tc: tc,
            power_law_exponent_m: T::from_f64(0.5),
            log_periodic_omega: T::from_f64(6.0),
            expected_crash_drop_kappa: T::from_f64(0.2),
            ridge_penalty: T::zero(),
        }
    }
    #[test]
    fn lppl_dual_fd() {
        let h = 1e-5;
        let fd = (calibrate_sornette_lppl_bubble_and_crash_hazard(&lppl_noiseless(10.0 + h))
            .terminal_crash_hazard_rate
            - calibrate_sornette_lppl_bubble_and_crash_hazard(&lppl_noiseless(10.0 - h))
                .terminal_crash_hazard_rate)
            / (2.0 * h);
        let r = calibrate_sornette_lppl_bubble_and_crash_hazard(&lppl_noiseless(10.0));
        assert!(r.fitted_rmse < 1e-10);
        assert!(r.linear_params_a_b_c1_c2[1] < 0.0);
        assert!(r.sornette_damping_parameter >= 1.0);
        let ad = calibrate_sornette_lppl_bubble_and_crash_hazard(&lppl_noiseless(
            Dual::<1>::variable(10.0, 0),
        ))
        .terminal_crash_hazard_rate;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_38_tests {
    use super::*;
    use ql_ad::Dual;
    fn spec(sr: f64) -> HarveyLiuZhuMultipleTestingSharpeSpec<f64> {
        HarveyLiuZhuMultipleTestingSharpeSpec {
            focal_sharpe_ratio: sr,
            benchmark_sharpe_sr0: 0.0,
            sample_length_t: 252,
            return_skewness: -0.5,
            return_kurtosis_pearson: 4.0,
            num_independent_trials_m: 1,
            cross_sectional_sharpe_std: 0.3,
            confidence_z_alpha: 1.96,
            candidate_t_stats: vec![1.5],
        }
    }
    #[test]
    fn hlz_invariants_and_dual_fd() {
        let r = evaluate_harvey_liu_zhu_multiple_testing_and_mintrl(&spec(0.8));
        assert!(r.raw_two_sided_p_values[0] <= r.bhy_fdr_adjusted_p_values[0]);
        assert!((r.bhy_haircut_sharpe_ratios[0] - 0.8).abs() < 1e-12);
        let h = 1e-5;
        let fd = (evaluate_harvey_liu_zhu_multiple_testing_and_mintrl(&spec(0.8 + h))
            .probabilistic_sharpe_ratio_psr
            - evaluate_harvey_liu_zhu_multiple_testing_and_mintrl(&spec(0.8 - h))
                .probabilistic_sharpe_ratio_psr)
            / (2.0 * h);
        let sd = spec(0.8);
        let ad = evaluate_harvey_liu_zhu_multiple_testing_and_mintrl(
            &HarveyLiuZhuMultipleTestingSharpeSpec {
                focal_sharpe_ratio: Dual::<1>::variable(0.8, 0),
                benchmark_sharpe_sr0: Dual::from_value(0.0),
                sample_length_t: sd.sample_length_t,
                return_skewness: Dual::from_value(sd.return_skewness),
                return_kurtosis_pearson: Dual::from_value(sd.return_kurtosis_pearson),
                num_independent_trials_m: sd.num_independent_trials_m,
                cross_sectional_sharpe_std: Dual::from_value(sd.cross_sectional_sharpe_std),
                confidence_z_alpha: Dual::from_value(sd.confidence_z_alpha),
                candidate_t_stats: vec![Dual::from_value(1.5)],
            },
        )
        .probabilistic_sharpe_ratio_psr;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_40_tests {
    use super::*;
    use ql_ad::Dual;
    fn mk<T: Real>(x: T) -> FollmerSchiedGennaioliDiagnosticRiskSpec<T> {
        FollmerSchiedGennaioliDiagnosticRiskSpec {
            scenario_pnl: vec![T::from_f64(1.0) + x, T::from_f64(-2.0), T::from_f64(-5.0)],
            baseline_probabilities: vec![T::from_f64(0.5), T::from_f64(0.3), T::from_f64(0.2)],
            entropic_ambiguity_theta: T::from_f64(2.0),
            kl_divergence_budget_eta: T::from_f64(0.1),
            diagnostic_overreaction_theta: T::from_f64(1.5),
            boom_news_drift_shock: T::from_f64(0.2),
            bust_news_drift_shock: T::from_f64(1.0),
        }
    }
    #[test]
    fn risk_invariants_and_dual() {
        let r = evaluate_follmer_schied_convex_risk_and_diagnostic_expectations(&mk(0.0));
        assert!(r.follmer_schied_entropic_risk_measure >= r.rational_expected_loss);
        assert!(r.diagnostic_bust_perceived_risk > r.diagnostic_boom_perceived_risk);
        assert!(r.gennaioli_shleifer_crisis_belief_reversal_spike > 0.0);
        let h = 1e-5;
        let fd = (evaluate_follmer_schied_convex_risk_and_diagnostic_expectations(&mk(h))
            .follmer_schied_entropic_risk_measure
            - evaluate_follmer_schied_convex_risk_and_diagnostic_expectations(&mk(-h))
                .follmer_schied_entropic_risk_measure)
            / (2.0 * h);
        let ad = evaluate_follmer_schied_convex_risk_and_diagnostic_expectations(&mk(
            Dual::<1>::variable(0.0, 0),
        ))
        .follmer_schied_entropic_risk_measure;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod ahmadi_javid_evar_suite64_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ahmadi_javid_entropic_var_invariants_and_ad_parity() {
        let base = AhmadiJavidEntropicVarSpec {
            mean_diffusive_loss_mu: 0.25_f64,
            diffusive_loss_volatility_sigma: 1.50,
            jump_loss_intensity_lambda: 0.15,
            mean_jump_loss_mu_j: 2.20,
            jump_loss_volatility_delta_j: 0.85,
            tail_significance_alpha: 0.025,
        };
        let r0 = evaluate_ahmadi_javid_follmer_schied_entropic_var_evar(&base);
        assert!(r0.gaussian_benchmark_evar > base.mean_diffusive_loss_mu);
        assert!(r0.jump_diffusion_entropic_var > r0.gaussian_benchmark_evar);
        assert!(r0.optimal_chernoff_saddlepoint_z > 0.0);
        assert!(r0.worst_case_tilted_jump_intensity > base.jump_loss_intensity_lambda);

        let inputs = [
            base.mean_diffusive_loss_mu,
            base.diffusive_loss_volatility_sigma,
            base.jump_loss_intensity_lambda,
            base.mean_jump_loss_mu_j,
            base.jump_loss_volatility_delta_j,
            base.tail_significance_alpha,
        ];
        let mut dual_in = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = AhmadiJavidEntropicVarSpec {
            mean_diffusive_loss_mu: dual_in[0],
            diffusive_loss_volatility_sigma: dual_in[1],
            jump_loss_intensity_lambda: dual_in[2],
            mean_jump_loss_mu_j: dual_in[3],
            jump_loss_volatility_delta_j: dual_in[4],
            tail_significance_alpha: dual_in[5],
        };
        let r_ad = evaluate_ahmadi_javid_follmer_schied_entropic_var_evar(&spec_ad);
        let eps = 1e-6;
        for i in 0..6 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 6]| AhmadiJavidEntropicVarSpec {
                mean_diffusive_loss_mu: v[0],
                diffusive_loss_volatility_sigma: v[1],
                jump_loss_intensity_lambda: v[2],
                mean_jump_loss_mu_j: v[3],
                jump_loss_volatility_delta_j: v[4],
                tail_significance_alpha: v[5],
            };
            let rp = evaluate_ahmadi_javid_follmer_schied_entropic_var_evar(&mk(p));
            let rm = evaluate_ahmadi_javid_follmer_schied_entropic_var_evar(&mk(m));
            let fd =
                (rp.jump_diffusion_entropic_var - rm.jump_diffusion_entropic_var) / (2.0 * eps);
            assert!(
                r_ad.jump_diffusion_entropic_var.d[i].abs() > 1e-6,
                "zero derivative at {i}"
            );
            assert!((r_ad.jump_diffusion_entropic_var.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod adrian_brunnermeier_systemic_covar_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn adrian_brunnermeier_systemic_covar_invariants_and_ad_parity() {
        let base = AdrianBrunnermeierSystemicCoVarSpec {
            institution_mean_loss_mu_i: 0.004_f64,
            institution_volatility_sigma_i: 0.032_f64,
            system_mean_loss_mu_s: 0.003_f64,
            system_volatility_sigma_s: 0.024_f64,
            normal_correlation_rho: 0.58_f64,
            distress_quantile_slope_delta_beta: 0.22_f64,
            leverage_maturity_mismatch_m: 1.45_f64,
            tail_quantile_z_q: 2.3263_f64,
        };
        let r0 = evaluate_adrian_brunnermeier_systemic_delta_covar(&base);
        assert!(r0.systemic_delta_covar_contribution > 0.0);
        assert!(r0.system_covar_in_distress > r0.system_covar_at_median);

        let x0 = [
            base.institution_mean_loss_mu_i,
            base.institution_volatility_sigma_i,
            base.system_mean_loss_mu_s,
            base.system_volatility_sigma_s,
            base.normal_correlation_rho,
            base.distress_quantile_slope_delta_beta,
            base.leverage_maturity_mismatch_m,
            base.tail_quantile_z_q,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_adrian_brunnermeier_systemic_delta_covar(
            &AdrianBrunnermeierSystemicCoVarSpec {
                institution_mean_loss_mu_i: xd[0],
                institution_volatility_sigma_i: xd[1],
                system_mean_loss_mu_s: xd[2],
                system_volatility_sigma_s: xd[3],
                normal_correlation_rho: xd[4],
                distress_quantile_slope_delta_beta: xd[5],
                leverage_maturity_mismatch_m: xd[6],
                tail_quantile_z_q: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_adrian_brunnermeier_systemic_delta_covar(
                &AdrianBrunnermeierSystemicCoVarSpec {
                    institution_mean_loss_mu_i: xp[0],
                    institution_volatility_sigma_i: xp[1],
                    system_mean_loss_mu_s: xp[2],
                    system_volatility_sigma_s: xp[3],
                    normal_correlation_rho: xp[4],
                    distress_quantile_slope_delta_beta: xp[5],
                    leverage_maturity_mismatch_m: xp[6],
                    tail_quantile_z_q: xp[7],
                },
            );
            let rm = evaluate_adrian_brunnermeier_systemic_delta_covar(
                &AdrianBrunnermeierSystemicCoVarSpec {
                    institution_mean_loss_mu_i: xm[0],
                    institution_volatility_sigma_i: xm[1],
                    system_mean_loss_mu_s: xm[2],
                    system_volatility_sigma_s: xm[3],
                    normal_correlation_rho: xm[4],
                    distress_quantile_slope_delta_beta: xm[5],
                    leverage_maturity_mismatch_m: xm[6],
                    tail_quantile_z_q: xm[7],
                },
            );
            let fd = (rp.system_covar_in_distress - rm.system_covar_in_distress) / (2.0 * h);
            assert!(rad.system_covar_in_distress.d[i].abs() > 1e-9);
            assert!((rad.system_covar_in_distress.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod brownlees_engle_srisk_capital_shortfall_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brownlees_engle_srisk_capital_shortfall_invariants_and_ad_parity() {
        let base = BrownleesEngleSystemicSriskCapitalShortfallSpec {
            book_value_of_debt_d: 950.0_f64,
            market_value_of_equity_w: 85.0_f64,
            prudential_capital_ratio_k: 0.08_f64,
            dynamic_conditional_beta_rho: 1.35_f64,
            systemic_crisis_market_decline_c: 0.40_f64,
            idiosyncratic_tail_amplification_theta: 0.18_f64,
            funding_run_haircut_psi: 0.05_f64,
        };
        let r0 = evaluate_brownlees_engle_srisk_capital_shortfall(&base);
        assert!(
            r0.long_run_marginal_expected_shortfall_lrmes > 0.0
                && r0.long_run_marginal_expected_shortfall_lrmes < 1.0
        );
        assert!(r0.conditional_capital_shortfall_srisk > 0.0);

        let x0 = [
            base.book_value_of_debt_d,
            base.market_value_of_equity_w,
            base.prudential_capital_ratio_k,
            base.dynamic_conditional_beta_rho,
            base.systemic_crisis_market_decline_c,
            base.idiosyncratic_tail_amplification_theta,
            base.funding_run_haircut_psi,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_brownlees_engle_srisk_capital_shortfall(
            &BrownleesEngleSystemicSriskCapitalShortfallSpec {
                book_value_of_debt_d: xd[0],
                market_value_of_equity_w: xd[1],
                prudential_capital_ratio_k: xd[2],
                dynamic_conditional_beta_rho: xd[3],
                systemic_crisis_market_decline_c: xd[4],
                idiosyncratic_tail_amplification_theta: xd[5],
                funding_run_haircut_psi: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_brownlees_engle_srisk_capital_shortfall(
                &BrownleesEngleSystemicSriskCapitalShortfallSpec {
                    book_value_of_debt_d: xp[0],
                    market_value_of_equity_w: xp[1],
                    prudential_capital_ratio_k: xp[2],
                    dynamic_conditional_beta_rho: xp[3],
                    systemic_crisis_market_decline_c: xp[4],
                    idiosyncratic_tail_amplification_theta: xp[5],
                    funding_run_haircut_psi: xp[6],
                },
            );
            let rm = evaluate_brownlees_engle_srisk_capital_shortfall(
                &BrownleesEngleSystemicSriskCapitalShortfallSpec {
                    book_value_of_debt_d: xm[0],
                    market_value_of_equity_w: xm[1],
                    prudential_capital_ratio_k: xm[2],
                    dynamic_conditional_beta_rho: xm[3],
                    systemic_crisis_market_decline_c: xm[4],
                    idiosyncratic_tail_amplification_theta: xm[5],
                    funding_run_haircut_psi: xm[6],
                },
            );
            let fd = (rp.conditional_capital_shortfall_srisk
                - rm.conditional_capital_shortfall_srisk)
                / (2.0 * h);
            assert!(rad.conditional_capital_shortfall_srisk.d[i].abs() > 1e-9);
            assert!((rad.conditional_capital_shortfall_srisk.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod acharya_pedersen_philippon_richardson_ses_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn acharya_pedersen_philippon_richardson_ses_invariants_and_ad_parity() {
        let base = AcharyaPedersenPhilipponRichardsonSesSpec {
            initial_equity_capital_w0: 90.0_f64,
            quasi_market_leverage_ratio_l0: 14.5_f64,
            required_capital_ratio_z: 0.08_f64,
            normal_tail_mes_5pct: 0.038_f64,
            systemic_crisis_tail_multiplier_k: 12.5_f64,
            systemic_crisis_probability_pi: 0.035_f64,
            systemic_externality_weight_tau: 0.45_f64,
        };
        let r0 = evaluate_acharya_pedersen_philippon_richardson_ses(&base);
        assert!(r0.normalized_ses_per_equity > 0.0);
        assert!(r0.dollar_systemic_expected_shortfall_ses > 0.0);
        assert!(r0.pigouvian_systemic_risk_tax > 0.0);

        let x0 = [
            base.initial_equity_capital_w0,
            base.quasi_market_leverage_ratio_l0,
            base.required_capital_ratio_z,
            base.normal_tail_mes_5pct,
            base.systemic_crisis_tail_multiplier_k,
            base.systemic_crisis_probability_pi,
            base.systemic_externality_weight_tau,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_acharya_pedersen_philippon_richardson_ses(
            &AcharyaPedersenPhilipponRichardsonSesSpec {
                initial_equity_capital_w0: xd[0],
                quasi_market_leverage_ratio_l0: xd[1],
                required_capital_ratio_z: xd[2],
                normal_tail_mes_5pct: xd[3],
                systemic_crisis_tail_multiplier_k: xd[4],
                systemic_crisis_probability_pi: xd[5],
                systemic_externality_weight_tau: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_acharya_pedersen_philippon_richardson_ses(
                &AcharyaPedersenPhilipponRichardsonSesSpec {
                    initial_equity_capital_w0: xp[0],
                    quasi_market_leverage_ratio_l0: xp[1],
                    required_capital_ratio_z: xp[2],
                    normal_tail_mes_5pct: xp[3],
                    systemic_crisis_tail_multiplier_k: xp[4],
                    systemic_crisis_probability_pi: xp[5],
                    systemic_externality_weight_tau: xp[6],
                },
            );
            let rm = evaluate_acharya_pedersen_philippon_richardson_ses(
                &AcharyaPedersenPhilipponRichardsonSesSpec {
                    initial_equity_capital_w0: xm[0],
                    quasi_market_leverage_ratio_l0: xm[1],
                    required_capital_ratio_z: xm[2],
                    normal_tail_mes_5pct: xm[3],
                    systemic_crisis_tail_multiplier_k: xm[4],
                    systemic_crisis_probability_pi: xm[5],
                    systemic_externality_weight_tau: xm[6],
                },
            );
            let fd = (rp.pigouvian_systemic_risk_tax - rm.pigouvian_systemic_risk_tax) / (2.0 * h);
            assert!(rad.pigouvian_systemic_risk_tax.d[i].abs() > 1e-9);
            assert!((rad.pigouvian_systemic_risk_tax.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod kelly_jiang_tail_risk_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kelly_jiang_tail_risk_invariants_and_ad_parity() {
        let base = KellyJiangTailRiskFactorSpec {
            mean_log_exceedance_ratio_hill: 0.42_f64,
            tail_threshold_magnitude_u: 0.048_f64,
            exceedance_count_k: 180.0_f64,
            asset_tail_beta_loading_beta_tail: 1.35_f64,
            tail_factor_market_price_of_risk_gamma_kj: 0.14_f64,
            tail_persistence_rho_lambda: 0.88_f64,
        };
        let r0 = evaluate_kelly_jiang_cross_sectional_tail_risk_factor(&base);
        assert!(r0.implied_pareto_tail_index > 2.0);
        assert!(r0.adjusted_dynamic_tail_risk_index > base.mean_log_exceedance_ratio_hill);
        assert!(r0.conditional_expected_tail_loss > base.tail_threshold_magnitude_u);
        assert!(r0.required_tail_risk_premium > 0.0);

        let x0 = [
            base.mean_log_exceedance_ratio_hill,
            base.tail_threshold_magnitude_u,
            base.exceedance_count_k,
            base.asset_tail_beta_loading_beta_tail,
            base.tail_factor_market_price_of_risk_gamma_kj,
            base.tail_persistence_rho_lambda,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad =
            evaluate_kelly_jiang_cross_sectional_tail_risk_factor(&KellyJiangTailRiskFactorSpec {
                mean_log_exceedance_ratio_hill: xd[0],
                tail_threshold_magnitude_u: xd[1],
                exceedance_count_k: xd[2],
                asset_tail_beta_loading_beta_tail: xd[3],
                tail_factor_market_price_of_risk_gamma_kj: xd[4],
                tail_persistence_rho_lambda: xd[5],
            });
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_kelly_jiang_cross_sectional_tail_risk_factor(
                &KellyJiangTailRiskFactorSpec {
                    mean_log_exceedance_ratio_hill: xp[0],
                    tail_threshold_magnitude_u: xp[1],
                    exceedance_count_k: xp[2],
                    asset_tail_beta_loading_beta_tail: xp[3],
                    tail_factor_market_price_of_risk_gamma_kj: xp[4],
                    tail_persistence_rho_lambda: xp[5],
                },
            );
            let rm = evaluate_kelly_jiang_cross_sectional_tail_risk_factor(
                &KellyJiangTailRiskFactorSpec {
                    mean_log_exceedance_ratio_hill: xm[0],
                    tail_threshold_magnitude_u: xm[1],
                    exceedance_count_k: xm[2],
                    asset_tail_beta_loading_beta_tail: xm[3],
                    tail_factor_market_price_of_risk_gamma_kj: xm[4],
                    tail_persistence_rho_lambda: xm[5],
                },
            );
            let fd = (rp.required_tail_risk_premium - rm.required_tail_risk_premium) / (2.0 * h);
            assert!(rad.required_tail_risk_premium.d[i].abs() > 1e-9);
            assert!((rad.required_tail_risk_premium.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod giglio_kelly_pruitt_pqr_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn giglio_kelly_pruitt_pqr_invariants_and_ad_parity() {
        let base = GiglioKellyPruittSystemicDownsideSpec {
            covar_mes_tail_indicator_s1: 1.45_f64,
            srisk_capital_shortfall_indicator_s2: 1.20_f64,
            credit_funding_illiquidity_indicator_s3: 1.60_f64,
            unconditional_macro_growth_mean_mu: 0.022_f64,
            baseline_macro_volatility_sigma_y: 0.015_f64,
            pqr_downside_quantile_slope_beta: 0.018_f64,
        };
        let r0 = evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside(&base);
        assert!(r0.pqr_composite_systemic_risk_index > 1.0);
        assert!(r0.conditional_5pct_macro_growth_quantile < 0.0);
        assert!(r0.downside_asymmetry_entropy_wedge > 0.0);

        let x0 = [
            base.covar_mes_tail_indicator_s1,
            base.srisk_capital_shortfall_indicator_s2,
            base.credit_funding_illiquidity_indicator_s3,
            base.unconditional_macro_growth_mean_mu,
            base.baseline_macro_volatility_sigma_y,
            base.pqr_downside_quantile_slope_beta,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside(
            &GiglioKellyPruittSystemicDownsideSpec {
                covar_mes_tail_indicator_s1: xd[0],
                srisk_capital_shortfall_indicator_s2: xd[1],
                credit_funding_illiquidity_indicator_s3: xd[2],
                unconditional_macro_growth_mean_mu: xd[3],
                baseline_macro_volatility_sigma_y: xd[4],
                pqr_downside_quantile_slope_beta: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside(
                &GiglioKellyPruittSystemicDownsideSpec {
                    covar_mes_tail_indicator_s1: xp[0],
                    srisk_capital_shortfall_indicator_s2: xp[1],
                    credit_funding_illiquidity_indicator_s3: xp[2],
                    unconditional_macro_growth_mean_mu: xp[3],
                    baseline_macro_volatility_sigma_y: xp[4],
                    pqr_downside_quantile_slope_beta: xp[5],
                },
            );
            let rm = evaluate_giglio_kelly_pruitt_partial_quantile_macro_downside(
                &GiglioKellyPruittSystemicDownsideSpec {
                    covar_mes_tail_indicator_s1: xm[0],
                    srisk_capital_shortfall_indicator_s2: xm[1],
                    credit_funding_illiquidity_indicator_s3: xm[2],
                    unconditional_macro_growth_mean_mu: xm[3],
                    baseline_macro_volatility_sigma_y: xm[4],
                    pqr_downside_quantile_slope_beta: xm[5],
                },
            );
            let fd = (rp.conditional_5pct_macro_growth_quantile
                - rm.conditional_5pct_macro_growth_quantile)
                / (2.0 * h);
            assert!(rad.conditional_5pct_macro_growth_quantile.d[i].abs() > 1e-9);
            assert!((rad.conditional_5pct_macro_growth_quantile.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod engle_manganelli_caviar_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn engle_manganelli_caviar_invariants_and_ad_parity() {
        let base = EngleManganelliAsymmetricCaviarSpec {
            lagged_var_quantile_q_prev: 0.024_f64,
            lagged_portfolio_return_r_prev: -0.018_f64,
            caviar_intercept_beta0: 0.0012_f64,
            autoregressive_persistence_beta1: 0.86_f64,
            positive_return_slope_beta2: 0.08_f64,
            negative_return_slope_beta3: 0.34_f64,
        };
        let r0 = evaluate_engle_manganelli_asymmetric_slope_caviar_quantile(&base);
        assert!(r0.asymmetric_slope_caviar_var > base.lagged_var_quantile_q_prev);
        assert!(r0.downside_asymmetry_leverage_ratio > 1.0);
        assert!(r0.implied_caviar_expected_shortfall > r0.asymmetric_slope_caviar_var);

        let x0 = [
            base.lagged_var_quantile_q_prev,
            base.lagged_portfolio_return_r_prev,
            base.caviar_intercept_beta0,
            base.autoregressive_persistence_beta1,
            base.positive_return_slope_beta2,
            base.negative_return_slope_beta3,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_engle_manganelli_asymmetric_slope_caviar_quantile(
            &EngleManganelliAsymmetricCaviarSpec {
                lagged_var_quantile_q_prev: xd[0],
                lagged_portfolio_return_r_prev: xd[1],
                caviar_intercept_beta0: xd[2],
                autoregressive_persistence_beta1: xd[3],
                positive_return_slope_beta2: xd[4],
                negative_return_slope_beta3: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_engle_manganelli_asymmetric_slope_caviar_quantile(
                &EngleManganelliAsymmetricCaviarSpec {
                    lagged_var_quantile_q_prev: xp[0],
                    lagged_portfolio_return_r_prev: xp[1],
                    caviar_intercept_beta0: xp[2],
                    autoregressive_persistence_beta1: xp[3],
                    positive_return_slope_beta2: xp[4],
                    negative_return_slope_beta3: xp[5],
                },
            );
            let rm = evaluate_engle_manganelli_asymmetric_slope_caviar_quantile(
                &EngleManganelliAsymmetricCaviarSpec {
                    lagged_var_quantile_q_prev: xm[0],
                    lagged_portfolio_return_r_prev: xm[1],
                    caviar_intercept_beta0: xm[2],
                    autoregressive_persistence_beta1: xm[3],
                    positive_return_slope_beta2: xm[4],
                    negative_return_slope_beta3: xm[5],
                },
            );
            let fd = (rp.implied_caviar_expected_shortfall - rm.implied_caviar_expected_shortfall)
                / (2.0 * h);
            assert!(rad.implied_caviar_expected_shortfall.d[i].abs() > 1e-9);
            assert!((rad.implied_caviar_expected_shortfall.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod artzner_delbaen_kusuoka_coherent_risk_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn adk_coherent_risk_invariants_and_ad_parity() {
        let base = ArtznerDelbaenKusuokaCoherentRiskSpec {
            moderate_tail_es_alpha1: 18.5_f64,
            extreme_stress_tail_es_alpha2: 31.0_f64,
            stress_kusuoka_weight_w: 0.42_f64,
            scenario_envelope_ambiguity_radius: 0.14_f64,
            diversification_correlation_rho: 0.36_f64,
        };
        let r0 = evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope(&base);
        assert!(r0.kusuoka_spectral_mixture_es > base.moderate_tail_es_alpha1);
        assert!(r0.dual_scenario_envelope_uplift > 3.0);
        assert!(r0.subadditivity_diversification_benefit > 3.0);
        assert!(r0.total_coherent_kusuoka_risk_capital > 20.0);

        let x0 = [
            base.moderate_tail_es_alpha1,
            base.extreme_stress_tail_es_alpha2,
            base.stress_kusuoka_weight_w,
            base.scenario_envelope_ambiguity_radius,
            base.diversification_correlation_rho,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope(
            &ArtznerDelbaenKusuokaCoherentRiskSpec {
                moderate_tail_es_alpha1: xd[0],
                extreme_stress_tail_es_alpha2: xd[1],
                stress_kusuoka_weight_w: xd[2],
                scenario_envelope_ambiguity_radius: xd[3],
                diversification_correlation_rho: xd[4],
            },
        );
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope(
                &ArtznerDelbaenKusuokaCoherentRiskSpec {
                    moderate_tail_es_alpha1: xp[0],
                    extreme_stress_tail_es_alpha2: xp[1],
                    stress_kusuoka_weight_w: xp[2],
                    scenario_envelope_ambiguity_radius: xp[3],
                    diversification_correlation_rho: xp[4],
                },
            );
            let rm = evaluate_artzner_delbaen_kusuoka_coherent_spectral_scenario_envelope(
                &ArtznerDelbaenKusuokaCoherentRiskSpec {
                    moderate_tail_es_alpha1: xm[0],
                    extreme_stress_tail_es_alpha2: xm[1],
                    stress_kusuoka_weight_w: xm[2],
                    scenario_envelope_ambiguity_radius: xm[3],
                    diversification_correlation_rho: xm[4],
                },
            );
            let fd = (rp.total_coherent_kusuoka_risk_capital
                - rm.total_coherent_kusuoka_risk_capital)
                / (2.0 * h);
            assert!(rad.total_coherent_kusuoka_risk_capital.d[i].abs() > 1e-9);
            assert!((rad.total_coherent_kusuoka_risk_capital.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod foster_hart_operational_riskiness_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn foster_hart_riskiness_invariants_and_ad_parity() {
        let base = FosterHartOperationalNoBankruptcyRiskinessConfig {
            upside_gain_amount: 140.0,
            upside_probability: 0.60,
            moderate_loss_amount: 45.0,
            moderate_loss_probability: 0.25,
            maximum_loss_amount: 100.0,
        };
        let r0 = evaluate_foster_hart_operational_no_bankruptcy_riskiness(&base);
        assert!(r0.expected_gamble_payoff > 0.0);
        // Foster & Hart (2009) fundamental theorem: R(g) > L_max and E[ln(1 + g / R(g))] == 0
        assert!(r0.foster_hart_critical_wealth_riskiness > base.maximum_loss_amount);
        let p_tail = 1.0 - base.upside_probability - base.moderate_loss_probability;
        let eq_check = base.upside_probability
            * (1.0 + base.upside_gain_amount / r0.foster_hart_critical_wealth_riskiness).ln()
            + base.moderate_loss_probability
                * (1.0 - base.moderate_loss_amount / r0.foster_hart_critical_wealth_riskiness).ln()
            + p_tail
                * (1.0 - base.maximum_loss_amount / r0.foster_hart_critical_wealth_riskiness).ln();
        assert!(eq_check.abs() < 1e-8);

        let inputs = [
            base.upside_gain_amount,
            base.upside_probability,
            base.moderate_loss_amount,
            base.moderate_loss_probability,
            base.maximum_loss_amount,
        ];
        let rad = evaluate_foster_hart_operational_no_bankruptcy_riskiness(
            &FosterHartOperationalNoBankruptcyRiskinessConfig {
                upside_gain_amount: Dual::<5>::variable(inputs[0], 0),
                upside_probability: Dual::<5>::variable(inputs[1], 1),
                moderate_loss_amount: Dual::<5>::variable(inputs[2], 2),
                moderate_loss_probability: Dual::<5>::variable(inputs[3], 3),
                maximum_loss_amount: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let ad_obj = rad.foster_hart_critical_wealth_riskiness;
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_foster_hart_operational_no_bankruptcy_riskiness(
                &FosterHartOperationalNoBankruptcyRiskinessConfig {
                    upside_gain_amount: p[0],
                    upside_probability: p[1],
                    moderate_loss_amount: p[2],
                    moderate_loss_probability: p[3],
                    maximum_loss_amount: p[4],
                },
            );
            let rm = evaluate_foster_hart_operational_no_bankruptcy_riskiness(
                &FosterHartOperationalNoBankruptcyRiskinessConfig {
                    upside_gain_amount: m[0],
                    upside_probability: m[1],
                    moderate_loss_amount: m[2],
                    moderate_loss_probability: m[3],
                    maximum_loss_amount: m[4],
                },
            );
            let fd = (rp.foster_hart_critical_wealth_riskiness
                - rm.foster_hart_critical_wealth_riskiness)
                / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod natarajan_pachamanova_sim_asymmetric_var_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn natarajan_pachamanova_sim_invariants_and_ad_parity() {
        let cfg = NatarajanPachamanovaSimAsymmetricVarConfig::default();
        let rep = evaluate_natarajan_pachamanova_sim_asymmetric_robust_var(&cfg);
        assert!(rep.asymmetric_robust_var > rep.parametric_gaussian_var);
        assert!(rep.symmetric_cantelli_worst_case_var > rep.asymmetric_robust_var);
        assert!(rep.directional_asymmetry_ratio > 1.0);
        assert!(rep.cantelli_conservatism_reduction > 0.0);
        assert!(rep.tail_tolerance_asymmetric_vars[3] > rep.tail_tolerance_asymmetric_vars[0]);

        let inputs = [
            cfg.expected_portfolio_return,
            cfg.backward_downside_deviation,
            cfg.forward_upside_deviation,
            cfg.tail_probability_epsilon,
            cfg.downside_correlation_concentration,
        ];
        let dual_cfg = NatarajanPachamanovaSimAsymmetricVarConfig {
            expected_portfolio_return: Dual::<5>::variable(inputs[0], 0),
            backward_downside_deviation: Dual::<5>::variable(inputs[1], 1),
            forward_upside_deviation: Dual::<5>::variable(inputs[2], 2),
            tail_probability_epsilon: Dual::<5>::variable(inputs[3], 3),
            downside_correlation_concentration: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_natarajan_pachamanova_sim_asymmetric_robust_var(&dual_cfg);
        let ad_obj = ad_rep.asymmetric_robust_var
            + ad_rep.symmetric_cantelli_worst_case_var
            + ad_rep.directional_asymmetry_ratio;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_natarajan_pachamanova_sim_asymmetric_robust_var(
                &NatarajanPachamanovaSimAsymmetricVarConfig {
                    expected_portfolio_return: p[0],
                    backward_downside_deviation: p[1],
                    forward_upside_deviation: p[2],
                    tail_probability_epsilon: p[3],
                    downside_correlation_concentration: p[4],
                },
            );
            let rm = evaluate_natarajan_pachamanova_sim_asymmetric_robust_var(
                &NatarajanPachamanovaSimAsymmetricVarConfig {
                    expected_portfolio_return: m[0],
                    backward_downside_deviation: m[1],
                    forward_upside_deviation: m[2],
                    tail_probability_epsilon: m[3],
                    downside_correlation_concentration: m[4],
                },
            );
            let fp = rp.asymmetric_robust_var
                + rp.symmetric_cantelli_worst_case_var
                + rp.directional_asymmetry_ratio;
            let fm = rm.asymmetric_robust_var
                + rm.symmetric_cantelli_worst_case_var
                + rm.directional_asymmetry_ratio;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod goh_sim_distributionally_robust_risk_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn goh_sim_distributionally_robust_risk_invariants_and_ad() {
        let base = [0.045_f64, 0.14, 0.09, 0.85, 0.65];
        let cfg = GohSimDistributionallyRobustRiskConfig {
            expected_portfolio_loss: base[0],
            positive_deviation_bound: base[1],
            negative_deviation_bound: base[2],
            support_upper_bound: base[3],
            ambiguity_aversion_theta: base[4],
        };
        let r0 = evaluate_goh_sim_tractable_distributionally_robust_risk(&cfg);
        assert!(r0.worst_case_ambiguity_penalty > 0.0);
        assert!(r0.tractable_ldr_robust_risk > base[0]);
        assert!(r0.robust_capital_buffer > 0.0);

        let wider_pos = evaluate_goh_sim_tractable_distributionally_robust_risk(
            &GohSimDistributionallyRobustRiskConfig {
                positive_deviation_bound: 0.22,
                ..cfg
            },
        );
        assert!(wider_pos.tractable_ldr_robust_risk > r0.tractable_ldr_robust_risk);

        let dual_cfg = GohSimDistributionallyRobustRiskConfig {
            expected_portfolio_loss: Dual::<5>::variable(base[0], 0),
            positive_deviation_bound: Dual::<5>::variable(base[1], 1),
            negative_deviation_bound: Dual::<5>::variable(base[2], 2),
            support_upper_bound: Dual::<5>::variable(base[3], 3),
            ambiguity_aversion_theta: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_goh_sim_tractable_distributionally_robust_risk(&dual_cfg);
        let y = rd.directional_deviation_asymmetry
            + rd.worst_case_ambiguity_penalty
            + rd.tractable_ldr_robust_risk
            + rd.robust_capital_buffer * Dual::<5>::from_f64(0.5);
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_goh_sim_tractable_distributionally_robust_risk(
                &GohSimDistributionallyRobustRiskConfig {
                    expected_portfolio_loss: bp[0],
                    positive_deviation_bound: bp[1],
                    negative_deviation_bound: bp[2],
                    support_upper_bound: bp[3],
                    ambiguity_aversion_theta: bp[4],
                },
            );
            let rm = evaluate_goh_sim_tractable_distributionally_robust_risk(
                &GohSimDistributionallyRobustRiskConfig {
                    expected_portfolio_loss: bm[0],
                    positive_deviation_bound: bm[1],
                    negative_deviation_bound: bm[2],
                    support_upper_bound: bm[3],
                    ambiguity_aversion_theta: bm[4],
                },
            );
            let fp = rp.directional_deviation_asymmetry
                + rp.worst_case_ambiguity_penalty
                + rp.tractable_ldr_robust_risk
                + rp.robust_capital_buffer * 0.5;
            let fm = rm.directional_deviation_asymmetry
                + rm.worst_case_ambiguity_penalty
                + rm.tractable_ldr_robust_risk
                + rm.robust_capital_buffer * 0.5;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod zymler_kuhn_rustem_worst_case_var_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn zymler_kuhn_rustem_worst_case_var_invariants_and_ad() {
        let base = [-0.008_f64, 0.024, 0.0045, 0.009, 0.05];
        let mk = |v: [f64; 5]| ZymlerKuhnRustemWorstCaseVarSpec {
            expected_linear_loss: v[0],
            linear_delta_volatility: v[1],
            gamma_concavity_loss_trace: v[2],
            gamma_frobenius_dispersion: v[3],
            tail_probability_epsilon: v[4],
        };
        let r0 = evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var(&mk(base));
        assert!((r0.cantelli_quantile_multiplier - 19.0_f64.sqrt()).abs() < 1e-10);
        assert!(r0.linear_worst_case_var > 0.0);
        assert!(r0.quadratic_gamma_wcvar_surcharge > 0.0);
        assert!(r0.total_semidefinite_worst_case_var > r0.linear_worst_case_var);

        // Tighter tail tolerance epsilon increases worst-case VaR
        let mut lo_eps = base;
        lo_eps[4] = 0.025;
        let r_lo = evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var(&mk(lo_eps));
        assert!(r_lo.total_semidefinite_worst_case_var > r0.total_semidefinite_worst_case_var);

        let d_cfg = ZymlerKuhnRustemWorstCaseVarSpec {
            expected_linear_loss: Dual::<5>::variable(base[0], 0),
            linear_delta_volatility: Dual::<5>::variable(base[1], 1),
            gamma_concavity_loss_trace: Dual::<5>::variable(base[2], 2),
            gamma_frobenius_dispersion: Dual::<5>::variable(base[3], 3),
            tail_probability_epsilon: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var(&d_cfg)
            .total_semidefinite_worst_case_var;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var(&mk(vp))
                .total_semidefinite_worst_case_var;
            let fm = evaluate_zymler_kuhn_rustem_semidefinite_worst_case_var(&mk(vm))
                .total_semidefinite_worst_case_var;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod embrechts_puccetti_ruschendorf_var_bound_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn embrechts_puccetti_ruschendorf_var_bound_invariants_and_ad() {
        let base = [0.032_f64, 0.048, 12.0, 0.35, 0.01];
        let mk = |v: [f64; 5]| EmbrechtsPuccettiRuschendorfVarBoundSpec {
            marginal_standalone_var: v[0],
            marginal_expected_shortfall: v[1],
            portfolio_dimension_d: v[2],
            tail_pareto_shape_xi: v[3],
            tail_probability_complement: v[4],
        };
        let r0 = evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound(&mk(base));
        assert!(r0.worst_case_rearrangement_var_upper > r0.comonotonic_additive_var);
        assert!(r0.best_case_rearrangement_var_lower < r0.comonotonic_additive_var);
        assert!(r0.dependence_uncertainty_superadditivity_ratio > 1.0);

        // Heavier Pareto tail shape xi increases the superadditivity ratio
        let mut hi_xi = base;
        hi_xi[3] += 0.15;
        let r_hi = evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound(&mk(hi_xi));
        assert!(
            r_hi.dependence_uncertainty_superadditivity_ratio
                > r0.dependence_uncertainty_superadditivity_ratio
        );

        let d_cfg = EmbrechtsPuccettiRuschendorfVarBoundSpec {
            marginal_standalone_var: Dual::<5>::variable(base[0], 0),
            marginal_expected_shortfall: Dual::<5>::variable(base[1], 1),
            portfolio_dimension_d: Dual::<5>::variable(base[2], 2),
            tail_pareto_shape_xi: Dual::<5>::variable(base[3], 3),
            tail_probability_complement: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound(&d_cfg)
            .worst_case_rearrangement_var_upper;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound(&mk(vp))
                .worst_case_rearrangement_var_upper;
            let fm = evaluate_embrechts_puccetti_ruschendorf_rearrangement_var_bound(&mk(vm))
                .worst_case_rearrangement_var_upper;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod basak_shapiro_var_risk_management_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn basak_shapiro_var_risk_management_invariants_and_ad() {
        let base = [0.62_f64, 0.35, 0.025, 0.19, 0.42];
        let mk = |v: [f64; 5]| BasakShapiroVarRiskManagementSpec {
            unconstrained_merton_weight: v[0],
            var_constraint_tightness: v[1],
            var_exception_probability_alpha: v[2],
            risky_asset_volatility: v[3],
            limited_expected_loss_weight: v[4],
        };
        let r0 = evaluate_basak_shapiro_var_risk_management_horizon(&mk(base));
        assert!(r0.intermediate_state_weight_reduction > 0.0);
        // Famous Basak-Shapiro (2001) result: pure VaR amplifies worst-tail loss > 1
        assert!(r0.var_tail_loss_amplification_ratio > 1.0);
        assert!(r0.lel_expected_shortfall_tail_dampening > 0.0);
        assert!(
            r0.optimal_regulated_risky_weight < base[0] && r0.optimal_regulated_risky_weight > 0.0
        );

        // Higher Limited-Expected-Loss (ES) weight increases tail dampening and lowers risky weight
        let mut hi_lel = base;
        hi_lel[4] += 0.30;
        let r_hi = evaluate_basak_shapiro_var_risk_management_horizon(&mk(hi_lel));
        assert!(
            r_hi.lel_expected_shortfall_tail_dampening > r0.lel_expected_shortfall_tail_dampening
        );
        assert!(r_hi.optimal_regulated_risky_weight < r0.optimal_regulated_risky_weight);

        let d_cfg = BasakShapiroVarRiskManagementSpec {
            unconstrained_merton_weight: Dual::<5>::variable(base[0], 0),
            var_constraint_tightness: Dual::<5>::variable(base[1], 1),
            var_exception_probability_alpha: Dual::<5>::variable(base[2], 2),
            risky_asset_volatility: Dual::<5>::variable(base[3], 3),
            limited_expected_loss_weight: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_basak_shapiro_var_risk_management_horizon(&d_cfg)
            .optimal_regulated_risky_weight;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_basak_shapiro_var_risk_management_horizon(&mk(vp))
                .optimal_regulated_risky_weight;
            let fm = evaluate_basak_shapiro_var_risk_management_horizon(&mk(vm))
                .optimal_regulated_risky_weight;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod cuoco_he_issaenko_dynamic_var_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cuoco_he_issaenko_dynamic_var_invariants_and_ad() {
        let base = [0.68_f64, 0.085, 0.21, 0.04, 0.28];
        let mk = |v: [f64; 5]| CuocoHeIssaenkoDynamicVarSpec {
            unconstrained_merton_weight: v[0],
            dynamic_var_wealth_limit: v[1],
            risky_asset_volatility: v[2],
            var_evaluation_horizon: v[3],
            wealth_cushion_ratio: v[4],
        };
        let r0 = evaluate_cuoco_he_issaenko_dynamic_var_limit(&mk(base));
        assert!(r0.dynamic_var_permissible_weight_cap > 0.0);
        assert!(r0.optimal_dynamically_constrained_weight < base[0]);
        assert!(r0.dynamic_consistency_stabilization_wedge > 0.0);
        assert!(r0.binding_var_limit_welfare_cost_bps > 0.0);

        // Higher risky asset volatility tightens the dynamic VaR cap and lowers the optimal risky weight
        let mut hi_s = base;
        hi_s[2] += 0.06;
        let r_hi = evaluate_cuoco_he_issaenko_dynamic_var_limit(&mk(hi_s));
        assert!(
            r_hi.optimal_dynamically_constrained_weight < r0.optimal_dynamically_constrained_weight
        );

        let d_cfg = CuocoHeIssaenkoDynamicVarSpec {
            unconstrained_merton_weight: Dual::<5>::variable(base[0], 0),
            dynamic_var_wealth_limit: Dual::<5>::variable(base[1], 1),
            risky_asset_volatility: Dual::<5>::variable(base[2], 2),
            var_evaluation_horizon: Dual::<5>::variable(base[3], 3),
            wealth_cushion_ratio: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_cuoco_he_issaenko_dynamic_var_limit(&d_cfg)
            .optimal_dynamically_constrained_weight;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_cuoco_he_issaenko_dynamic_var_limit(&mk(vp))
                .optimal_dynamically_constrained_weight;
            let fm = evaluate_cuoco_he_issaenko_dynamic_var_limit(&mk(vm))
                .optimal_dynamically_constrained_weight;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod acerbi_szekely_es_backtest_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn acerbi_szekely_es_backtest_invariants_and_ad() {
        let mk = |v: [f64; 5]| AcerbiSzekelyEsBacktestSpec {
            predicted_es_loss_pct: v[0],
            realized_exceedance_mean_loss_pct: v[1],
            realized_exceedance_rate: v[2],
            nominal_tail_alpha: v[3],
            sample_days: v[4],
        };
        let base = [3.45, 3.92, 0.029, 0.025, 250.0];
        let r0 = evaluate_acerbi_szekely_expected_shortfall_backtest(&mk(base));
        assert!(r0.z1_conditional_severity_stat < 0.0);
        assert!(r0.z2_unconditional_joint_stat < r0.z1_conditional_severity_stat);
        assert!(
            r0.implied_capital_multiplier_addon > 0.0 && r0.implied_capital_multiplier_addon < 1.0
        );

        let mut worse_tail = base;
        worse_tail[1] = 4.60;
        let r_worse = evaluate_acerbi_szekely_expected_shortfall_backtest(&mk(worse_tail));
        assert!(r_worse.z2_unconditional_joint_stat < r0.z2_unconditional_joint_stat);
        assert!(r_worse.implied_capital_multiplier_addon > r0.implied_capital_multiplier_addon);

        let d_spec = AcerbiSzekelyEsBacktestSpec {
            predicted_es_loss_pct: Dual::<5>::variable(base[0], 0),
            realized_exceedance_mean_loss_pct: Dual::<5>::variable(base[1], 1),
            realized_exceedance_rate: Dual::<5>::variable(base[2], 2),
            nominal_tail_alpha: Dual::<5>::variable(base[3], 3),
            sample_days: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_acerbi_szekely_expected_shortfall_backtest(&d_spec);
        let y = dr.z1_conditional_severity_stat
            + dr.z2_unconditional_joint_stat
            + dr.implied_capital_multiplier_addon;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_acerbi_szekely_expected_shortfall_backtest(&mk(vp));
            let rm = evaluate_acerbi_szekely_expected_shortfall_backtest(&mk(vm));
            let fp = rp.z1_conditional_severity_stat
                + rp.z2_unconditional_joint_stat
                + rp.implied_capital_multiplier_addon;
            let fm = rm.z1_conditional_severity_stat
                + rm.z2_unconditional_joint_stat
                + rm.implied_capital_multiplier_addon;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod bellini_bignozzi_expectile_risk_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bellini_bignozzi_expectile_risk_invariants_and_ad() {
        let base = [0.45, 2.15, 0.62, 0.96, 4.10];
        let mk = |v: [f64; 5]| BelliniBignozziExpectileRiskSpec {
            portfolio_loss_mean_pct: v[0],
            portfolio_loss_vol_pct: v[1],
            loss_tail_skewness: v[2],
            expectile_confidence_level: v[3],
            candidate_risk_forecast_pct: v[4],
        };
        let m0 = evaluate_bellini_bignozzi_elicitable_expectile_risk(&mk(base));
        assert!(m0.coherent_expectile_risk_pct > base[0]);
        assert!((m0.implied_omega_loss_gain_ratio - 24.0).abs() < 1e-9);
        assert!(m0.asymmetric_expectile_score_loss > 0.0);

        // Expectile score loss is uniquely minimized when forecast equals true expectile e_tau(L)
        let mut exact_forecast = base;
        exact_forecast[4] = m0.coherent_expectile_risk_pct;
        let m_opt = evaluate_bellini_bignozzi_elicitable_expectile_risk(&mk(exact_forecast));
        assert!(m_opt.asymmetric_expectile_score_loss < m0.asymmetric_expectile_score_loss);

        let dual_spec = BelliniBignozziExpectileRiskSpec {
            portfolio_loss_mean_pct: Dual::<5>::variable(base[0], 0),
            portfolio_loss_vol_pct: Dual::<5>::variable(base[1], 1),
            loss_tail_skewness: Dual::<5>::variable(base[2], 2),
            expectile_confidence_level: Dual::<5>::variable(base[3], 3),
            candidate_risk_forecast_pct: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_bellini_bignozzi_elicitable_expectile_risk(&dual_spec);
        let target = |m: &BelliniBignozziExpectileRiskMetrics<f64>| {
            m.coherent_expectile_risk_pct
                + m.implied_omega_loss_gain_ratio
                + m.asymmetric_expectile_score_loss
                + m.forecast_calibration_gap_pct
        };
        let ad_val = md.coherent_expectile_risk_pct
            + md.implied_omega_loss_gain_ratio
            + md.asymmetric_expectile_score_loss
            + md.forecast_calibration_gap_pct;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_bellini_bignozzi_elicitable_expectile_risk(&mk(
                vp,
            ))) - target(&evaluate_bellini_bignozzi_elicitable_expectile_risk(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod wang_distortion_risk_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn wang_distortion_risk_invariants_and_ad() {
        let base = [0.85, 2.40, 0.45, 1.38, 0.16];
        let mk = |v: [f64; 5]| WangDistortionRiskSpec {
            loss_mean_pct: v[0],
            loss_volatility_pct: v[1],
            wang_distortion_lambda: v[2],
            proportional_hazard_gamma: v[3],
            tail_heaviness_xi: v[4],
        };
        let m0 = evaluate_wang_proportional_hazard_distortion_risk(&mk(base));
        assert!(m0.wang_normal_distortion_risk_pct > base[0]);
        assert!(m0.proportional_hazard_risk_pct > base[0]);
        assert!(m0.distortion_safety_loading_pct > 0.0);
        assert!(m0.decile_tail_weight_multiplier > 3.0);

        let dual_spec = WangDistortionRiskSpec {
            loss_mean_pct: Dual::<5>::variable(base[0], 0),
            loss_volatility_pct: Dual::<5>::variable(base[1], 1),
            wang_distortion_lambda: Dual::<5>::variable(base[2], 2),
            proportional_hazard_gamma: Dual::<5>::variable(base[3], 3),
            tail_heaviness_xi: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_wang_proportional_hazard_distortion_risk(&dual_spec);
        let target = |m: &WangDistortionRiskMetrics<f64>| {
            m.wang_normal_distortion_risk_pct
                + m.proportional_hazard_risk_pct
                + m.distortion_safety_loading_pct
                + m.decile_tail_weight_multiplier
        };
        let ad_val = md.wang_normal_distortion_risk_pct
            + md.proportional_hazard_risk_pct
            + md.distortion_safety_loading_pct
            + md.decile_tail_weight_multiplier;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_wang_proportional_hazard_distortion_risk(&mk(vp)))
                - target(&evaluate_wang_proportional_hazard_distortion_risk(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_pflug_romisch_wasserstein_robust_risk_ad_and_invariants() {
        let spec = PflugRomischWassersteinRiskSpec {
            portfolio_weights: [0.45, 0.35, 0.20],
            asset_expected_returns: [0.08, 0.06, 0.04],
            asset_volatilities: [0.18, 0.14, 0.09],
            equicorrelation: 0.35,
            tail_confidence_alpha: 0.95,
            normal_quantile_z: 1.6448536,
            wasserstein_radius: 0.012,
            dual_norm_regularization: 0.015,
        };
        let m = evaluate_pflug_romisch_wasserstein_robust_risk(&spec);
        assert!(m.nominal_avar_risk > 0.10);
        assert!(m.wasserstein_ambiguity_penalty > 0.01);
        assert!(m.distributionally_robust_avar > m.nominal_avar_risk);
        assert!(m.ambiguity_radius_sensitivity > 1.0);

        use ql_ad::Dual;
        let spec_d = PflugRomischWassersteinRiskSpec {
            portfolio_weights: [
                Dual::<5>::variable(0.45, 0),
                Dual::<5>::variable(0.35, 1),
                Dual::<5>::from_value(0.20),
            ],
            asset_expected_returns: [
                Dual::<5>::from_value(0.08),
                Dual::<5>::from_value(0.06),
                Dual::<5>::from_value(0.04),
            ],
            asset_volatilities: [
                Dual::<5>::variable(0.18, 2),
                Dual::<5>::from_value(0.14),
                Dual::<5>::from_value(0.09),
            ],
            equicorrelation: Dual::<5>::variable(0.35, 3),
            tail_confidence_alpha: Dual::<5>::from_value(0.95),
            normal_quantile_z: Dual::<5>::from_value(1.6448536),
            wasserstein_radius: Dual::<5>::variable(0.012, 4),
            dual_norm_regularization: Dual::<5>::from_value(0.015),
        };
        let md = evaluate_pflug_romisch_wasserstein_robust_risk(&spec_d);
        assert!(
            (md.distributionally_robust_avar.val - m.distributionally_robust_avar).abs() < 1e-12
        );
        assert!(
            md.distributionally_robust_avar
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_kusuoka_spectral_law_invariant_coherent_risk_tests {
    use super::*;

    #[test]
    fn test_kusuoka_spectral_law_invariant_coherent_risk_ad_and_invariants() {
        let spec = KusuokaSpectralRiskSpec {
            portfolio_expected_return: 0.065,
            portfolio_volatility: 0.16,
            portfolio_skewness: -0.45,
            weight_alpha_90: 0.25,
            weight_alpha_975: 0.45,
        };
        let m = evaluate_kusuoka_spectral_law_invariant_coherent_risk(&spec);
        assert!(m.baseline_avar_95 > 0.20);
        assert!(m.skewness_spectral_penalty > 0.01);
        assert!(m.kusuoka_spectral_risk > m.baseline_avar_95);
        assert!(m.effective_spectral_vol_multiplier > 2.1);

        use ql_ad::Dual;
        let spec_d = KusuokaSpectralRiskSpec {
            portfolio_expected_return: Dual::<5>::variable(0.065, 0),
            portfolio_volatility: Dual::<5>::variable(0.16, 1),
            portfolio_skewness: Dual::<5>::variable(-0.45, 2),
            weight_alpha_90: Dual::<5>::variable(0.25, 3),
            weight_alpha_975: Dual::<5>::variable(0.45, 4),
        };
        let md = evaluate_kusuoka_spectral_law_invariant_coherent_risk(&spec_d);
        assert!((md.kusuoka_spectral_risk.val - m.kusuoka_spectral_risk).abs() < 1e-12);
        assert!(md.kusuoka_spectral_risk.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_dowd_blake_cairns_exponential_spectral_risk_tests {
    use super::*;

    #[test]
    fn test_dowd_blake_cairns_exponential_spectral_risk_ad_and_invariants() {
        let spec = DowdBlakeCairnsSpectralSpec {
            portfolio_expected_return: 0.06,
            portfolio_volatility: 0.16,
            portfolio_excess_kurtosis: 1.8,
            exponential_risk_aversion_k: 12.0,
            horizon_years: 1.0,
        };
        let m = evaluate_dowd_blake_cairns_exponential_spectral_risk(&spec);
        assert!(m.spectral_weight_at_99 > 5.0);
        assert!(m.gaussian_exponential_srm > 0.20);
        assert!(m.kurtosis_spectral_surcharge > 0.01);
        assert!(m.total_exponential_spectral_risk > m.gaussian_exponential_srm);

        use ql_ad::Dual;
        let spec_d = DowdBlakeCairnsSpectralSpec {
            portfolio_expected_return: Dual::<5>::variable(0.06, 0),
            portfolio_volatility: Dual::<5>::variable(0.16, 1),
            portfolio_excess_kurtosis: Dual::<5>::variable(1.8, 2),
            exponential_risk_aversion_k: Dual::<5>::variable(12.0, 3),
            horizon_years: Dual::<5>::variable(1.0, 4),
        };
        let md = evaluate_dowd_blake_cairns_exponential_spectral_risk(&spec_d);
        assert!(
            (md.total_exponential_spectral_risk.val - m.total_exponential_spectral_risk).abs()
                < 1e-12
        );
        assert!(
            md.total_exponential_spectral_risk
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_kou_peng_heyde_external_risk_measure_tests {
    use super::*;

    #[test]
    fn test_kou_peng_heyde_external_risk_measure_ad_and_invariants() {
        let spec = KouPengHeydeMedianShortfallSpec {
            expected_return: 0.06,
            portfolio_volatility: 0.16,
            heavy_tail_index_xi: 0.25,
            confidence_level_alpha: 0.975,
            horizon_years: 1.0,
        };
        let m = evaluate_kou_peng_heyde_external_risk_measure(&spec);
        assert!((m.median_shortfall_quantile_level - 0.9875).abs() < 1e-12);
        assert!(m.gaussian_median_shortfall > 0.25);
        assert!(m.heavy_tail_median_shortfall > m.gaussian_median_shortfall);
        assert!(m.expected_shortfall_instability_surcharge > 0.05);

        use ql_ad::Dual;
        let spec_d = KouPengHeydeMedianShortfallSpec {
            expected_return: Dual::<5>::variable(0.06, 0),
            portfolio_volatility: Dual::<5>::variable(0.16, 1),
            heavy_tail_index_xi: Dual::<5>::variable(0.25, 2),
            confidence_level_alpha: Dual::<5>::variable(0.975, 3),
            horizon_years: Dual::<5>::variable(1.0, 4),
        };
        let md = evaluate_kou_peng_heyde_external_risk_measure(&spec_d);
        assert!((md.heavy_tail_median_shortfall.val - m.heavy_tail_median_shortfall).abs() < 1e-12);
        assert!(
            md.heavy_tail_median_shortfall
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk_tests {
    use super::*;

    #[test]
    fn test_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk_ad_and_invariants() {
        let spec = ArtznerMultiperiodCoherentRiskSpec {
            period_expected_return: 0.03,
            baseline_period_volatility: 0.12,
            stressed_period_volatility: 0.28,
            worst_case_stress_weight: 0.35,
            tail_risk_multiplier: 2.33,
        };
        let m = evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk(&spec);
        assert!(m.stressed_state_conditional_risk > m.normal_state_conditional_risk);
        assert!(m.bellman_time_consistent_risk > m.normal_state_conditional_risk);
        assert!(m.dynamic_time_consistency_surcharge > 0.0);

        use ql_ad::Dual;
        let spec_d = ArtznerMultiperiodCoherentRiskSpec {
            period_expected_return: Dual::<5>::variable(0.03, 0),
            baseline_period_volatility: Dual::<5>::variable(0.12, 1),
            stressed_period_volatility: Dual::<5>::variable(0.28, 2),
            worst_case_stress_weight: Dual::<5>::variable(0.35, 3),
            tail_risk_multiplier: Dual::<5>::variable(2.33, 4),
        };
        let md = evaluate_artzner_delbaen_eber_heath_ku_multiperiod_coherent_risk(&spec_d);
        assert!(
            (md.bellman_time_consistent_risk.val - m.bellman_time_consistent_risk).abs() < 1e-12
        );
        assert!(
            md.bellman_time_consistent_risk
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod rockafellar_uryasev_zabarankin_deviation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn rockafellar_uryasev_zabarankin_deviation_invariants_and_ad_parity() {
        let x0 = [0.22_f64, 0.16, 0.65, 0.28, 0.065];
        let mk = |v: [f64; 5]| RockafellarUryasevZabarankinDeviationSpec {
            asset_volatility: v[0],
            market_volatility: v[1],
            market_correlation: v[2],
            downside_tail_asymmetry: v[3],
            market_risk_premium: v[4],
        };
        let base = evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm(&mk(x0));
        assert!(base.asset_cvar_deviation > x0[0]);
        assert!(base.generalized_deviation_beta > base.symmetric_capm_beta);
        assert!(base.required_deviation_excess_return > base.symmetric_capm_beta * x0[4]);

        let mut zero_tail = x0;
        zero_tail[3] = 0.0;
        let r_sym =
            evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm(&mk(zero_tail));
        assert!((r_sym.generalized_deviation_beta - r_sym.symmetric_capm_beta).abs() < 1e-12);

        let dual_spec = RockafellarUryasevZabarankinDeviationSpec {
            asset_volatility: Dual::<5>::variable(x0[0], 0),
            market_volatility: Dual::<5>::variable(x0[1], 1),
            market_correlation: Dual::<5>::variable(x0[2], 2),
            downside_tail_asymmetry: Dual::<5>::variable(x0[3], 3),
            market_risk_premium: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm(&mk(xp))
                .required_deviation_excess_return;
            let ym = evaluate_rockafellar_uryasev_zabarankin_generalized_deviation_capm(&mk(xm))
                .required_deviation_excess_return;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.required_deviation_excess_return.d[i].abs() > 1e-9);
            assert!((ad.required_deviation_excess_return.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod tasche_euler_capital_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn tasche_euler_capital_allocation_invariants_and_ad_parity() {
        let x0 = [0.25_f64, 0.22, 0.15, 0.58, 0.038];
        let mk = |v: [f64; 5]| TascheEulerCapitalAllocationSpec {
            subportfolio_weight: v[0],
            subportfolio_volatility: v[1],
            rest_of_portfolio_volatility: v[2],
            portfolio_tail_correlation: v[3],
            subportfolio_expected_return: v[4],
        };
        let base = evaluate_tasche_euler_expected_shortfall_capital_allocation(&mk(x0));
        assert!(base.euler_allocated_es_capital > 0.0);
        assert!(base.standalone_es_diversification_benefit > 0.0);
        assert!(base.subportfolio_euler_rorac > 0.05);

        let mut hi_rho = x0;
        hi_rho[3] = 0.85;
        let r_rho = evaluate_tasche_euler_expected_shortfall_capital_allocation(&mk(hi_rho));
        assert!(r_rho.euler_allocated_es_capital > base.euler_allocated_es_capital);

        let dual_spec = TascheEulerCapitalAllocationSpec {
            subportfolio_weight: Dual::<5>::variable(x0[0], 0),
            subportfolio_volatility: Dual::<5>::variable(x0[1], 1),
            rest_of_portfolio_volatility: Dual::<5>::variable(x0[2], 2),
            portfolio_tail_correlation: Dual::<5>::variable(x0[3], 3),
            subportfolio_expected_return: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_tasche_euler_expected_shortfall_capital_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_tasche_euler_expected_shortfall_capital_allocation(&mk(xp))
                .subportfolio_euler_rorac;
            let ym = evaluate_tasche_euler_expected_shortfall_capital_allocation(&mk(xm))
                .subportfolio_euler_rorac;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.subportfolio_euler_rorac.d[i].abs() > 1e-9);
            assert!((ad.subportfolio_euler_rorac.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod gordy_juneja_nested_risk_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gordy_juneja_nested_risk_invariants_and_ad_parity() {
        let x0 = [500.0_f64, 1.85, 0.042, 0.68];
        let mk = |v: [f64; 4]| GordyJunejaNestedRiskSpec {
            total_compute_budget_k: v[0],
            inner_repricing_noise_std: v[1],
            quantile_loss_density: v[2],
            tail_density_steepness: v[3],
        };
        let base = evaluate_gordy_juneja_nested_simulation_portfolio_risk_allocation(&mk(x0));
        assert!(base.optimal_inner_sample_size > 5.0);
        assert!(base.asymptotic_nested_var_bias > 0.0);
        assert!(base.optimal_nested_rmse > base.asymptotic_nested_var_bias);

        let mut larger_budget = x0;
        larger_budget[0] = 1500.0;
        let r_b =
            evaluate_gordy_juneja_nested_simulation_portfolio_risk_allocation(&mk(larger_budget));
        assert!(r_b.optimal_nested_rmse < base.optimal_nested_rmse);

        let dual_spec = GordyJunejaNestedRiskSpec {
            total_compute_budget_k: Dual::<4>::variable(x0[0], 0),
            inner_repricing_noise_std: Dual::<4>::variable(x0[1], 1),
            quantile_loss_density: Dual::<4>::variable(x0[2], 2),
            tail_density_steepness: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_gordy_juneja_nested_simulation_portfolio_risk_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_gordy_juneja_nested_simulation_portfolio_risk_allocation(&mk(xp))
                .optimal_nested_rmse;
            let ym = evaluate_gordy_juneja_nested_simulation_portfolio_risk_allocation(&mk(xm))
                .optimal_nested_rmse;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.optimal_nested_rmse.d[i].abs() > 1e-9);
            assert!((ad.optimal_nested_rmse.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod kalkbrener_axiomatic_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kalkbrener_axiomatic_allocation_invariants_and_ad_parity() {
        let x0 = [18.0_f64, 95.0, 0.64, 0.025, 1.28];
        let mk = |v: [f64; 5]| KalkbrenerAxiomaticAllocationConfig {
            subportfolio_loss_volatility: v[0],
            total_portfolio_loss_volatility: v[1],
            tail_loss_correlation: v[2],
            tail_probability_complement: v[3],
            tail_kurtosis_multiplier: v[4],
        };
        let base = evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk(&mk(x0));
        assert!(base.kalkbrener_allocated_capital < base.standalone_subportfolio_es);
        assert!(base.axiomatic_diversification_benefit > 0.0);
        assert!(base.marginal_es_beta > 0.0);

        let mut hi_rho = x0;
        hi_rho[2] = 0.88;
        let r_rho = evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk(&mk(hi_rho));
        assert!(r_rho.kalkbrener_allocated_capital > base.kalkbrener_allocated_capital);
        assert!(r_rho.axiomatic_diversification_benefit < base.axiomatic_diversification_benefit);

        let dual_cfg = KalkbrenerAxiomaticAllocationConfig {
            subportfolio_loss_volatility: Dual::<5>::variable(x0[0], 0),
            total_portfolio_loss_volatility: Dual::<5>::variable(x0[1], 1),
            tail_loss_correlation: Dual::<5>::variable(x0[2], 2),
            tail_probability_complement: Dual::<5>::variable(x0[3], 3),
            tail_kurtosis_multiplier: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk(&mk(xp))
                .kalkbrener_allocated_capital
                + evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk(&mk(xp))
                    .marginal_es_beta;
            let ym = evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk(&mk(xm))
                .kalkbrener_allocated_capital
                + evaluate_kalkbrener_axiomatic_capital_allocation_coherent_risk(&mk(xm))
                    .marginal_es_beta;
            let fd = (yp - ym) / (2.0 * h);
            let ad_d = ad.kalkbrener_allocated_capital.d[i] + ad.marginal_es_beta.d[i];
            assert!((ad_d - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod cherny_weighted_var_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cherny_weighted_var_allocation_invariants_and_ad_parity() {
        let base = [22.0_f64, 110.0, 0.58, 0.75, 0.025];
        let mk = |v: [f64; 5]| ChernyWeightedVarAllocationSpec {
            subportfolio_loss_volatility: v[0],
            aggregate_portfolio_volatility: v[1],
            tail_correlation_with_portfolio: v[2],
            distortion_concavity_gamma: v[3],
            base_tail_probability: v[4],
        };
        let r0 = evaluate_cherny_weighted_var_concave_distortion_capital_allocation(&mk(base));
        assert!(r0.distortion_tail_multiplier > 1.0);
        assert!(r0.subadditivity_diversification_benefit > 0.0);

        let mut hi_gam = base;
        hi_gam[3] = 1.45;
        let r_gam = evaluate_cherny_weighted_var_concave_distortion_capital_allocation(&mk(hi_gam));
        assert!(r_gam.standalone_weighted_var > r0.standalone_weighted_var);

        let dual_spec = ChernyWeightedVarAllocationSpec {
            subportfolio_loss_volatility: Dual::<5>::variable(base[0], 0),
            aggregate_portfolio_volatility: Dual::<5>::variable(base[1], 1),
            tail_correlation_with_portfolio: Dual::<5>::variable(base[2], 2),
            distortion_concavity_gamma: Dual::<5>::variable(base[3], 3),
            base_tail_probability: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_cherny_weighted_var_concave_distortion_capital_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_cherny_weighted_var_concave_distortion_capital_allocation(&mk(vp))
                .cherny_allocated_capital;
            let fm = evaluate_cherny_weighted_var_concave_distortion_capital_allocation(&mk(vm))
                .cherny_allocated_capital;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.cherny_allocated_capital.d[i].abs() > 1e-9);
            assert!((rd.cherny_allocated_capital.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod jouini_schachermayer_touzi_inf_convolution_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jouini_schachermayer_touzi_inf_convolution_invariants_and_ad_parity() {
        let x0 = [1.8, 1.2, 2.4, 0.95, 0.35];
        let mk = |x: [f64; 5]| JouiniSchachermayerTouziInfConvolutionSpec {
            aggregate_loss_volatility: x[0],
            agent1_risk_tolerance: x[1],
            agent2_risk_tolerance: x[2],
            tail_quantile_alpha: x[3],
            expected_aggregate_loss: x[4],
        };
        let base = evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk(&mk(x0));
        assert!(base.risk_sharing_welfare_gain > 0.0);
        assert!(base.inf_convolution_shared_risk < base.standalone_agent1_risk);
        assert!((base.optimal_agent1_comonotone_share - 1.2 / 3.6).abs() < 1e-12);

        let dual_spec = JouiniSchachermayerTouziInfConvolutionSpec {
            aggregate_loss_volatility: Dual::<5>::variable(x0[0], 0),
            agent1_risk_tolerance: Dual::<5>::variable(x0[1], 1),
            agent2_risk_tolerance: Dual::<5>::variable(x0[2], 2),
            tail_quantile_alpha: Dual::<5>::variable(x0[3], 3),
            expected_aggregate_loss: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk(&mk(xp))
                    .inf_convolution_shared_risk;
            let ym =
                evaluate_jouini_schachermayer_touzi_law_invariant_inf_convolution_risk(&mk(xm))
                    .inf_convolution_shared_risk;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.inf_convolution_shared_risk.d[i].abs() > 1e-9);
            assert!((ad.inf_convolution_shared_risk.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod fischer_one_sided_moment_risk_allocation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fischer_one_sided_moment_risk_allocation_invariants_and_ad_parity() {
        let x0 = [0.25, 1.4, 3.8, 0.55, 0.85, 2.0];
        let mk = |x: [f64; 6]| FischerOneSidedMomentRiskAllocationSpec {
            subportfolio_expected_loss: x[0],
            subportfolio_loss_volatility: x[1],
            aggregate_loss_volatility: x[2],
            subportfolio_aggregate_correlation: x[3],
            semideviation_weight_a: x[4],
            moment_exponent_p: x[5],
        };
        let base = evaluate_fischer_one_sided_moment_coherent_risk_allocation(&mk(x0));
        assert!(base.subportfolio_diversification_benefit > 0.0);
        assert!(
            base.euler_allocated_subportfolio_capital < base.standalone_subportfolio_risk_capital
        );

        let dual_spec = FischerOneSidedMomentRiskAllocationSpec {
            subportfolio_expected_loss: Dual::<6>::variable(x0[0], 0),
            subportfolio_loss_volatility: Dual::<6>::variable(x0[1], 1),
            aggregate_loss_volatility: Dual::<6>::variable(x0[2], 2),
            subportfolio_aggregate_correlation: Dual::<6>::variable(x0[3], 3),
            semideviation_weight_a: Dual::<6>::variable(x0[4], 4),
            moment_exponent_p: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_fischer_one_sided_moment_coherent_risk_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_fischer_one_sided_moment_coherent_risk_allocation(&mk(xp))
                .euler_allocated_subportfolio_capital;
            let ym = evaluate_fischer_one_sided_moment_coherent_risk_allocation(&mk(xm))
                .euler_allocated_subportfolio_capital;
            let fd = (yp - ym) / (2.0 * h);
            if i != 2 {
                assert!(ad.euler_allocated_subportfolio_capital.d[i].abs() > 1e-9);
            }
            assert!((ad.euler_allocated_subportfolio_capital.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod kalkbrener_suite150_axiomatic_allocation_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn kalkbrener_axiomatic_allocation_invariants_and_ad_parity() {
        let x0 = [0.075, 0.18, 0.35, 3.0, 100.0, 0.25];
        let mk = |x: [f64; 6]| KalkbrenerAxiomaticAllocationSpec {
            expected_return: x[0],
            volatility: x[1],
            correlation: x[2],
            risk_aversion: x[3],
            capital: x[4],
            concentration_limit: x[5],
        };
        let base = evaluate_kalkbrener_axiomatic_allocation(&mk(x0));
        assert!(base.optimal_allocation.to_f64().is_finite());
        assert!(base.risk_contribution.to_f64().is_finite());
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.expected_return = f64::NAN;
        assert!(bad.validate().is_err());
        let dual_spec = KalkbrenerAxiomaticAllocationSpec {
            expected_return: Dual::<6>::variable(x0[0], 0),
            volatility: Dual::<6>::variable(x0[1], 1),
            correlation: Dual::<6>::variable(x0[2], 2),
            risk_aversion: Dual::<6>::variable(x0[3], 3),
            capital: Dual::<6>::variable(x0[4], 4),
            concentration_limit: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_kalkbrener_axiomatic_allocation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_kalkbrener_axiomatic_allocation(&mk(xp))
                .optimal_allocation
                .to_f64();
            let ym = evaluate_kalkbrener_axiomatic_allocation(&mk(xm))
                .optimal_allocation
                .to_f64();
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.optimal_allocation.d[i].abs() > 1e-9);
            assert!((ad.optimal_allocation.d[i] - fd).abs() < 1e-4);
        }
    }
}
