#![allow(dead_code, unused_imports)]
use super::*;

#[cfg(test)]
mod engle_kroner_bekk_suite64_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn engle_kroner_bekk_invariants_and_ad_parity() {
        let base = EngleKronerBekkGarchSpec {
            cholesky_intercept_c: [0.04_f64, 0.015, 0.035],
            arch_spillover_matrix_a: [0.28, 0.08, 0.06, 0.25],
            garch_persistence_diag_b: [0.92, 0.90],
            lagged_innovations_eps: [-0.025, -0.018],
            lagged_covariance_h: [0.032, 0.018, 0.028],
        };
        let r0 = evaluate_engle_kroner_bekk_bivariate_garch_covariance(&base);
        assert!(r0.conditional_variance_h11 > 0.0);
        assert!(r0.conditional_correlation_rho12 > -1.0 && r0.conditional_correlation_rho12 < 1.0);
        assert!(r0.conditional_beta_and_persistence_metric > 0.0);

        let inputs = [
            base.cholesky_intercept_c[0],
            base.cholesky_intercept_c[1],
            base.cholesky_intercept_c[2],
            base.arch_spillover_matrix_a[0],
            base.arch_spillover_matrix_a[1],
            base.garch_persistence_diag_b[0],
            base.lagged_innovations_eps[0],
            base.lagged_covariance_h[1],
        ];
        let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            dual_in[i] = Dual::variable(inputs[i], i);
        }
        let spec_ad = EngleKronerBekkGarchSpec {
            cholesky_intercept_c: [dual_in[0], dual_in[1], dual_in[2]],
            arch_spillover_matrix_a: [
                dual_in[3],
                dual_in[4],
                Dual::from_f64(base.arch_spillover_matrix_a[2]),
                Dual::from_f64(base.arch_spillover_matrix_a[3]),
            ],
            garch_persistence_diag_b: [
                dual_in[5],
                Dual::from_f64(base.garch_persistence_diag_b[1]),
            ],
            lagged_innovations_eps: [dual_in[6], Dual::from_f64(base.lagged_innovations_eps[1])],
            lagged_covariance_h: [
                Dual::from_f64(base.lagged_covariance_h[0]),
                dual_in[7],
                Dual::from_f64(base.lagged_covariance_h[2]),
            ],
        };
        let r_ad = evaluate_engle_kroner_bekk_bivariate_garch_covariance(&spec_ad);
        let eps = 1e-6;
        for i in 0..8 {
            let mut p = inputs;
            let mut m = inputs;
            p[i] += eps;
            m[i] -= eps;
            let mk = |v: [f64; 8]| EngleKronerBekkGarchSpec {
                cholesky_intercept_c: [v[0], v[1], v[2]],
                arch_spillover_matrix_a: [
                    v[3],
                    v[4],
                    base.arch_spillover_matrix_a[2],
                    base.arch_spillover_matrix_a[3],
                ],
                garch_persistence_diag_b: [v[5], base.garch_persistence_diag_b[1]],
                lagged_innovations_eps: [v[6], base.lagged_innovations_eps[1]],
                lagged_covariance_h: [
                    base.lagged_covariance_h[0],
                    v[7],
                    base.lagged_covariance_h[2],
                ],
            };
            let rp = evaluate_engle_kroner_bekk_bivariate_garch_covariance(&mk(p));
            let rm = evaluate_engle_kroner_bekk_bivariate_garch_covariance(&mk(m));
            let fd =
                (rp.conditional_correlation_rho12 - rm.conditional_correlation_rho12) / (2.0 * eps);
            assert!(
                r_ad.conditional_correlation_rho12.d[i].abs() > 1e-5,
                "zero derivative at {i}"
            );
            assert!((r_ad.conditional_correlation_rho12.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod bollerslev_tauchen_zhou_variance_risk_premium_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bollerslev_tauchen_zhou_variance_risk_premium_invariants_and_ad_parity() {
        let base = BollerslevTauchenZhouVarianceRiskPremiumSpec {
            model_free_implied_variance_iv: 0.042_f64,
            high_frequency_realized_variance_rv: 0.024_f64,
            variance_persistence_rho_v: 0.62_f64,
            vol_of_vol_persistence_rho_q: 0.82_f64,
            vol_of_vol_shock_variance_varphi: 0.18_f64,
            consumption_volatility_sensitivity_a_q: 2.40_f64,
            recursive_risk_aversion_gamma: 6.5_f64,
            forecast_horizon_quarters_h: 2.0_f64,
        };
        let r0 = evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability(&base);
        assert!(r0.variance_risk_premium_vrp > 0.0);
        assert!(r0.predicted_annualized_excess_return > 0.0);

        let x0 = [
            base.model_free_implied_variance_iv,
            base.high_frequency_realized_variance_rv,
            base.variance_persistence_rho_v,
            base.vol_of_vol_persistence_rho_q,
            base.vol_of_vol_shock_variance_varphi,
            base.consumption_volatility_sensitivity_a_q,
            base.recursive_risk_aversion_gamma,
            base.forecast_horizon_quarters_h,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability(
            &BollerslevTauchenZhouVarianceRiskPremiumSpec {
                model_free_implied_variance_iv: xd[0],
                high_frequency_realized_variance_rv: xd[1],
                variance_persistence_rho_v: xd[2],
                vol_of_vol_persistence_rho_q: xd[3],
                vol_of_vol_shock_variance_varphi: xd[4],
                consumption_volatility_sensitivity_a_q: xd[5],
                recursive_risk_aversion_gamma: xd[6],
                forecast_horizon_quarters_h: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability(
                &BollerslevTauchenZhouVarianceRiskPremiumSpec {
                    model_free_implied_variance_iv: xp[0],
                    high_frequency_realized_variance_rv: xp[1],
                    variance_persistence_rho_v: xp[2],
                    vol_of_vol_persistence_rho_q: xp[3],
                    vol_of_vol_shock_variance_varphi: xp[4],
                    consumption_volatility_sensitivity_a_q: xp[5],
                    recursive_risk_aversion_gamma: xp[6],
                    forecast_horizon_quarters_h: xp[7],
                },
            );
            let rm = evaluate_bollerslev_tauchen_zhou_variance_risk_premium_predictability(
                &BollerslevTauchenZhouVarianceRiskPremiumSpec {
                    model_free_implied_variance_iv: xm[0],
                    high_frequency_realized_variance_rv: xm[1],
                    variance_persistence_rho_v: xm[2],
                    vol_of_vol_persistence_rho_q: xm[3],
                    vol_of_vol_shock_variance_varphi: xm[4],
                    consumption_volatility_sensitivity_a_q: xm[5],
                    recursive_risk_aversion_gamma: xm[6],
                    forecast_horizon_quarters_h: xm[7],
                },
            );
            let fd = (rp.predicted_annualized_excess_return
                - rm.predicted_annualized_excess_return)
                / (2.0 * h);
            assert!(rad.predicted_annualized_excess_return.d[i].abs() > 1e-9);
            assert!((rad.predicted_annualized_excess_return.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod gu_kelly_xiu_predictive_oos_r2_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gu_kelly_xiu_predictive_oos_r2_invariants_and_ad_parity() {
        let base = GuKellyXiuPredictiveOosR2InteractionSpec {
            momentum_signal_z_mom: 0.75_f64,
            value_signal_z_val: 0.55_f64,
            macro_equity_premium_spread_x_m: 0.028_f64,
            linear_feature_weight_w1: 0.42_f64,
            nonlinear_interaction_weight_w12: 0.35_f64,
            l2_ridge_penalization_lambda: 0.15_f64,
            realized_excess_return_r_next: 0.019_f64,
            cross_sectional_return_dispersion_s2: 0.0085_f64,
        };
        let r0 = evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(&base);
        assert!(r0.out_of_sample_predictive_r2 > 0.0);
        assert!(r0.marginal_interaction_r2_gain > 0.0);

        let x0 = [
            base.momentum_signal_z_mom,
            base.value_signal_z_val,
            base.macro_equity_premium_spread_x_m,
            base.linear_feature_weight_w1,
            base.nonlinear_interaction_weight_w12,
            base.l2_ridge_penalization_lambda,
            base.realized_excess_return_r_next,
            base.cross_sectional_return_dispersion_s2,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(
            &GuKellyXiuPredictiveOosR2InteractionSpec {
                momentum_signal_z_mom: xd[0],
                value_signal_z_val: xd[1],
                macro_equity_premium_spread_x_m: xd[2],
                linear_feature_weight_w1: xd[3],
                nonlinear_interaction_weight_w12: xd[4],
                l2_ridge_penalization_lambda: xd[5],
                realized_excess_return_r_next: xd[6],
                cross_sectional_return_dispersion_s2: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(
                &GuKellyXiuPredictiveOosR2InteractionSpec {
                    momentum_signal_z_mom: xp[0],
                    value_signal_z_val: xp[1],
                    macro_equity_premium_spread_x_m: xp[2],
                    linear_feature_weight_w1: xp[3],
                    nonlinear_interaction_weight_w12: xp[4],
                    l2_ridge_penalization_lambda: xp[5],
                    realized_excess_return_r_next: xp[6],
                    cross_sectional_return_dispersion_s2: xp[7],
                },
            );
            let rm = evaluate_gu_kelly_xiu_nonlinear_characteristic_oos_r2(
                &GuKellyXiuPredictiveOosR2InteractionSpec {
                    momentum_signal_z_mom: xm[0],
                    value_signal_z_val: xm[1],
                    macro_equity_premium_spread_x_m: xm[2],
                    linear_feature_weight_w1: xm[3],
                    nonlinear_interaction_weight_w12: xm[4],
                    l2_ridge_penalization_lambda: xm[5],
                    realized_excess_return_r_next: xm[6],
                    cross_sectional_return_dispersion_s2: xm[7],
                },
            );
            let fd = (rp.out_of_sample_predictive_r2 - rm.out_of_sample_predictive_r2) / (2.0 * h);
            assert!(rad.out_of_sample_predictive_r2.d[i].abs() > 1e-9);
            assert!((rad.out_of_sample_predictive_r2.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod andersen_bollerslev_diebold_labys_arfima_rv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_bollerslev_diebold_labys_arfima_rv_invariants_and_ad_parity() {
        let base = AndersenBollerslevDieboldLabysArfimaRvSpec {
            current_realized_variance_rv0: 0.00022_f64,
            lag1_realized_variance_rv1: 0.00018_f64,
            long_run_mean_log_rv_mu: -8.85_f64,
            fractional_differencing_d: 0.40_f64,
            short_run_ar1_phi: 0.18_f64,
            log_rv_innovation_std_sigma_u: 0.32_f64,
            forecast_horizon_days_h: 5.0_f64,
        };
        let r0 = evaluate_andersen_bollerslev_diebold_labys_fractional_rv(&base);
        assert!(r0.convexity_adjusted_rv_level_forecast > 0.0);
        assert!(r0.annualized_arfima_volatility_forecast > 0.0);

        let x0 = [
            base.current_realized_variance_rv0,
            base.lag1_realized_variance_rv1,
            base.long_run_mean_log_rv_mu,
            base.fractional_differencing_d,
            base.short_run_ar1_phi,
            base.log_rv_innovation_std_sigma_u,
            base.forecast_horizon_days_h,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_andersen_bollerslev_diebold_labys_fractional_rv(
            &AndersenBollerslevDieboldLabysArfimaRvSpec {
                current_realized_variance_rv0: xd[0],
                lag1_realized_variance_rv1: xd[1],
                long_run_mean_log_rv_mu: xd[2],
                fractional_differencing_d: xd[3],
                short_run_ar1_phi: xd[4],
                log_rv_innovation_std_sigma_u: xd[5],
                forecast_horizon_days_h: xd[6],
            },
        );
        let h = 1e-7;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_andersen_bollerslev_diebold_labys_fractional_rv(
                &AndersenBollerslevDieboldLabysArfimaRvSpec {
                    current_realized_variance_rv0: xp[0],
                    lag1_realized_variance_rv1: xp[1],
                    long_run_mean_log_rv_mu: xp[2],
                    fractional_differencing_d: xp[3],
                    short_run_ar1_phi: xp[4],
                    log_rv_innovation_std_sigma_u: xp[5],
                    forecast_horizon_days_h: xp[6],
                },
            );
            let rm = evaluate_andersen_bollerslev_diebold_labys_fractional_rv(
                &AndersenBollerslevDieboldLabysArfimaRvSpec {
                    current_realized_variance_rv0: xm[0],
                    lag1_realized_variance_rv1: xm[1],
                    long_run_mean_log_rv_mu: xm[2],
                    fractional_differencing_d: xm[3],
                    short_run_ar1_phi: xm[4],
                    log_rv_innovation_std_sigma_u: xm[5],
                    forecast_horizon_days_h: xm[6],
                },
            );
            let fd = (rp.annualized_arfima_volatility_forecast
                - rm.annualized_arfima_volatility_forecast)
                / (2.0 * h);
            assert!(rad.annualized_arfima_volatility_forecast.d[i].abs() > 1e-9);
            assert!((rad.annualized_arfima_volatility_forecast.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod ait_sahalia_mykland_zhang_tsrv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ait_sahalia_mykland_zhang_tsrv_invariants_and_ad_parity() {
        let base = AitSahaliaMyklandZhangTwoScalesRvSpec {
            full_grid_realized_variance_rv_all: 0.00052_f64,
            subsampled_average_rv_avg: 0.00021_f64,
            total_intraday_ticks_n: 4_800.0_f64,
            subsampling_grids_k: 30.0_f64,
            integrated_quarticity_iq: 1.5e-7_f64,
        };
        let r0 = evaluate_ait_sahalia_mykland_zhang_two_scales_rv(&base);
        // TSRV removes positive microstructure noise bias from full-grid RV
        assert!(r0.microstructure_noise_variance > 0.0);
        assert!(r0.bias_adjusted_two_scales_rv < base.full_grid_realized_variance_rv_all);
        assert!(r0.annualized_tsrv_volatility > 0.0);

        let x0 = [
            base.full_grid_realized_variance_rv_all,
            base.subsampled_average_rv_avg,
            base.total_intraday_ticks_n,
            base.subsampling_grids_k,
            base.integrated_quarticity_iq,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_ait_sahalia_mykland_zhang_two_scales_rv(
            &AitSahaliaMyklandZhangTwoScalesRvSpec {
                full_grid_realized_variance_rv_all: xd[0],
                subsampled_average_rv_avg: xd[1],
                total_intraday_ticks_n: xd[2],
                subsampling_grids_k: xd[3],
                integrated_quarticity_iq: xd[4],
            },
        );
        let h = 1e-10;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_ait_sahalia_mykland_zhang_two_scales_rv(
                &AitSahaliaMyklandZhangTwoScalesRvSpec {
                    full_grid_realized_variance_rv_all: xp[0],
                    subsampled_average_rv_avg: xp[1],
                    total_intraday_ticks_n: xp[2],
                    subsampling_grids_k: xp[3],
                    integrated_quarticity_iq: xp[4],
                },
            );
            let rm = evaluate_ait_sahalia_mykland_zhang_two_scales_rv(
                &AitSahaliaMyklandZhangTwoScalesRvSpec {
                    full_grid_realized_variance_rv_all: xm[0],
                    subsampled_average_rv_avg: xm[1],
                    total_intraday_ticks_n: xm[2],
                    subsampling_grids_k: xm[3],
                    integrated_quarticity_iq: xm[4],
                },
            );
            let fd = (rp.annualized_tsrv_volatility - rm.annualized_tsrv_volatility) / (2.0 * h);
            assert!(rad.annualized_tsrv_volatility.d[i].abs() > 1e-9);
            assert!(
                (rad.annualized_tsrv_volatility.d[i] - fd).abs()
                    / rad.annualized_tsrv_volatility.d[i].abs().max(1.0)
                    < 1e-4
            );
        }
    }
}

#[cfg(test)]
mod bnhls_realized_kernel_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bnhls_realized_kernel_invariants_and_ad_parity() {
        let base = BarndorffNielsenHansenLundeShephardRealizedKernelSpec {
            lag0_realized_variance_gamma0: 0.00048_f64,
            lag1_realized_autocovariance_gamma1: -0.00014_f64,
            lag2_realized_autocovariance_gamma2: -0.00002_f64,
            parzen_kernel_bandwidth_h: 18.0_f64,
            intraday_sample_size_n: 4680.0_f64,
            integrated_quarticity_iq: 1.4e-7_f64,
        };
        let r0 = evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel(&base);
        // Negative lag-1 autocovariance from bid-ask bounce reduces RK below raw lag-0 RV
        assert!(r0.parzen_realized_kernel_variance > 0.0);
        assert!(r0.parzen_realized_kernel_variance < base.lag0_realized_variance_gamma0);
        assert!(r0.optimal_parzen_bandwidth_h_star > 0.0);

        let x0 = [
            base.lag0_realized_variance_gamma0,
            base.lag1_realized_autocovariance_gamma1,
            base.lag2_realized_autocovariance_gamma2,
            base.parzen_kernel_bandwidth_h,
            base.intraday_sample_size_n,
            base.integrated_quarticity_iq,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel(
            &BarndorffNielsenHansenLundeShephardRealizedKernelSpec {
                lag0_realized_variance_gamma0: xd[0],
                lag1_realized_autocovariance_gamma1: xd[1],
                lag2_realized_autocovariance_gamma2: xd[2],
                parzen_kernel_bandwidth_h: xd[3],
                intraday_sample_size_n: xd[4],
                integrated_quarticity_iq: xd[5],
            },
        );
        let h = 1e-10;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel(
                &BarndorffNielsenHansenLundeShephardRealizedKernelSpec {
                    lag0_realized_variance_gamma0: xp[0],
                    lag1_realized_autocovariance_gamma1: xp[1],
                    lag2_realized_autocovariance_gamma2: xp[2],
                    parzen_kernel_bandwidth_h: xp[3],
                    intraday_sample_size_n: xp[4],
                    integrated_quarticity_iq: xp[5],
                },
            );
            let rm = evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel(
                &BarndorffNielsenHansenLundeShephardRealizedKernelSpec {
                    lag0_realized_variance_gamma0: xm[0],
                    lag1_realized_autocovariance_gamma1: xm[1],
                    lag2_realized_autocovariance_gamma2: xm[2],
                    parzen_kernel_bandwidth_h: xm[3],
                    intraday_sample_size_n: xm[4],
                    integrated_quarticity_iq: xm[5],
                },
            );
            let gp = rp.annualized_realized_kernel_volatility
                + 0.01 * rp.optimal_parzen_bandwidth_h_star;
            let gm = rm.annualized_realized_kernel_volatility
                + 0.01 * rm.optimal_parzen_bandwidth_h_star;
            let gad = rad.annualized_realized_kernel_volatility
                + Dual::from_f64(0.01) * rad.optimal_parzen_bandwidth_h_star;
            let fd = (gp - gm) / (2.0 * h);
            assert!(gad.d[i].abs() > 1e-9);
            assert!((gad.d[i] - fd).abs() / gad.d[i].abs().max(1.0) < 1e-4);
        }
    }
}

#[cfg(test)]
mod christensen_oomen_podolskij_uhf_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn christensen_oomen_podolskij_uhf_jump_invariants_and_ad_parity() {
        let base = ChristensenOomenPodolskijUhfJumpSpec {
            coarse_5min_realized_variance_rv5m: 0.000240_f64,
            coarse_5min_bipower_variation_bv5m: 0.000212_f64,
            uhf_preaveraged_quadratic_variation_pqv: 0.000232_f64,
            uhf_preaveraged_bipower_variation_pbv: 0.000224_f64,
            microstructure_noise_adjustment_omega2: 0.0000012_f64,
            preaveraging_horizon_theta: 1.0_f64,
        };
        let r0 = evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test(&base);
        // COP (2014): 5-min apparent jump share (~11.6%) is much larger than true UHF jump share (~1.9%)
        assert!(r0.coarse_5min_apparent_jump_share > 0.08);
        assert!(r0.uhf_true_jump_variation_share < 0.04);
        assert!(r0.spurious_coarse_jump_illusion_wedge > 0.05);

        let x0 = [
            base.coarse_5min_realized_variance_rv5m,
            base.coarse_5min_bipower_variation_bv5m,
            base.uhf_preaveraged_quadratic_variation_pqv,
            base.uhf_preaveraged_bipower_variation_pbv,
            base.microstructure_noise_adjustment_omega2,
            base.preaveraging_horizon_theta,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test(
            &ChristensenOomenPodolskijUhfJumpSpec {
                coarse_5min_realized_variance_rv5m: xd[0],
                coarse_5min_bipower_variation_bv5m: xd[1],
                uhf_preaveraged_quadratic_variation_pqv: xd[2],
                uhf_preaveraged_bipower_variation_pbv: xd[3],
                microstructure_noise_adjustment_omega2: xd[4],
                preaveraging_horizon_theta: xd[5],
            },
        );
        let h = 1e-8;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test(
                &ChristensenOomenPodolskijUhfJumpSpec {
                    coarse_5min_realized_variance_rv5m: xp[0],
                    coarse_5min_bipower_variation_bv5m: xp[1],
                    uhf_preaveraged_quadratic_variation_pqv: xp[2],
                    uhf_preaveraged_bipower_variation_pbv: xp[3],
                    microstructure_noise_adjustment_omega2: xp[4],
                    preaveraging_horizon_theta: xp[5],
                },
            );
            let rm = evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test(
                &ChristensenOomenPodolskijUhfJumpSpec {
                    coarse_5min_realized_variance_rv5m: xm[0],
                    coarse_5min_bipower_variation_bv5m: xm[1],
                    uhf_preaveraged_quadratic_variation_pqv: xm[2],
                    uhf_preaveraged_bipower_variation_pbv: xm[3],
                    microstructure_noise_adjustment_omega2: xm[4],
                    preaveraging_horizon_theta: xm[5],
                },
            );
            let fd = (rp.spurious_coarse_jump_illusion_wedge
                - rm.spurious_coarse_jump_illusion_wedge)
                / (2.0 * h);
            assert!(rad.spurious_coarse_jump_illusion_wedge.d[i].abs() > 1e-9);
            assert!(
                (rad.spurious_coarse_jump_illusion_wedge.d[i] - fd).abs()
                    / rad.spurious_coarse_jump_illusion_wedge.d[i].abs().max(1.0)
                    < 1e-4
            );
        }
    }
}

#[cfg(test)]
mod jacod_li_mykland_podolskij_vetter_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jlmpv_preaveraging_invariants_and_ad_parity() {
        let base = JacodLiMyklandPodolskijVetterPreaveragingSpec {
            observation_count_n: 23_400.0_f64,
            preaveraging_window_theta: 0.80_f64,
            sum_squared_preaveraged_returns_sbar: 0.00245_f64,
            microstructure_noise_variance_omega2: 0.0000015_f64,
            integrated_quarticity_iq: 0.00000012_f64,
        };
        let r0 = evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv(&base);
        assert!(r0.preaveraged_realized_variance > 0.0);
        assert!(r0.noise_bias_correction_term > 0.0);
        assert!(r0.asymptotic_quarticity_variance > 0.0);
        assert!(r0.preaveraging_standard_error > 0.0);

        let x0 = [
            base.observation_count_n,
            base.preaveraging_window_theta,
            base.sum_squared_preaveraged_returns_sbar,
            base.microstructure_noise_variance_omega2,
            base.integrated_quarticity_iq,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv(
            &JacodLiMyklandPodolskijVetterPreaveragingSpec {
                observation_count_n: xd[0],
                preaveraging_window_theta: xd[1],
                sum_squared_preaveraged_returns_sbar: xd[2],
                microstructure_noise_variance_omega2: xd[3],
                integrated_quarticity_iq: xd[4],
            },
        );
        let h = 1e-10;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv(
                &JacodLiMyklandPodolskijVetterPreaveragingSpec {
                    observation_count_n: xp[0],
                    preaveraging_window_theta: xp[1],
                    sum_squared_preaveraged_returns_sbar: xp[2],
                    microstructure_noise_variance_omega2: xp[3],
                    integrated_quarticity_iq: xp[4],
                },
            );
            let rm = evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv(
                &JacodLiMyklandPodolskijVetterPreaveragingSpec {
                    observation_count_n: xm[0],
                    preaveraging_window_theta: xm[1],
                    sum_squared_preaveraged_returns_sbar: xm[2],
                    microstructure_noise_variance_omega2: xm[3],
                    integrated_quarticity_iq: xm[4],
                },
            );
            let fd = (rp.preaveraging_standard_error - rm.preaveraging_standard_error) / (2.0 * h);
            assert!(rad.preaveraging_standard_error.d[i].abs() > 1e-11);
            let tolerance = 1e-6 * (1.0 + fd.abs());
            assert!((rad.preaveraging_standard_error.d[i] - fd).abs() < tolerance);
        }
    }
}

#[cfg(test)]
mod patton_sheppard_semivariance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn patton_sheppard_semivariance_invariants_and_ad_parity() {
        let base = PattonSheppardRealizedSemivarianceSpec {
            upside_realized_semivariance_rs_plus: 0.000085_f64,
            downside_realized_semivariance_rs_minus: 0.000165_f64,
            weekly_realized_variance_rv_w: 0.000210_f64,
            monthly_realized_variance_rv_m: 0.000190_f64,
            upside_semivariance_loading_beta_plus: 0.12_f64,
            downside_semivariance_loading_beta_minus: 0.58_f64,
        };
        let r0 = evaluate_patton_sheppard_good_bad_realized_semivariance(&base);
        assert!(r0.signed_jump_variation < 0.0);
        assert!(r0.bad_volatility_persistence_wedge > 0.0);
        assert!(r0.shar_realized_variance_forecast > 0.0);

        let x0 = [
            base.upside_realized_semivariance_rs_plus,
            base.downside_realized_semivariance_rs_minus,
            base.weekly_realized_variance_rv_w,
            base.monthly_realized_variance_rv_m,
            base.upside_semivariance_loading_beta_plus,
            base.downside_semivariance_loading_beta_minus,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_patton_sheppard_good_bad_realized_semivariance(
            &PattonSheppardRealizedSemivarianceSpec {
                upside_realized_semivariance_rs_plus: xd[0],
                downside_realized_semivariance_rs_minus: xd[1],
                weekly_realized_variance_rv_w: xd[2],
                monthly_realized_variance_rv_m: xd[3],
                upside_semivariance_loading_beta_plus: xd[4],
                downside_semivariance_loading_beta_minus: xd[5],
            },
        );
        let h = 1e-7;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_patton_sheppard_good_bad_realized_semivariance(
                &PattonSheppardRealizedSemivarianceSpec {
                    upside_realized_semivariance_rs_plus: xp[0],
                    downside_realized_semivariance_rs_minus: xp[1],
                    weekly_realized_variance_rv_w: xp[2],
                    monthly_realized_variance_rv_m: xp[3],
                    upside_semivariance_loading_beta_plus: xp[4],
                    downside_semivariance_loading_beta_minus: xp[5],
                },
            );
            let rm = evaluate_patton_sheppard_good_bad_realized_semivariance(
                &PattonSheppardRealizedSemivarianceSpec {
                    upside_realized_semivariance_rs_plus: xm[0],
                    downside_realized_semivariance_rs_minus: xm[1],
                    weekly_realized_variance_rv_w: xm[2],
                    monthly_realized_variance_rv_m: xm[3],
                    upside_semivariance_loading_beta_plus: xm[4],
                    downside_semivariance_loading_beta_minus: xm[5],
                },
            );
            let fd = (rp.shar_realized_variance_forecast - rm.shar_realized_variance_forecast)
                / (2.0 * h);
            assert!(rad.shar_realized_variance_forecast.d[i].abs() > 1e-11);
            assert!((rad.shar_realized_variance_forecast.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod mancini_threshold_rv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mancini_threshold_rv_invariants_and_ad_parity() {
        let base = ManciniThresholdRealizedVarianceSpec {
            total_realized_variance_rv: 0.000285_f64,
            bipower_variation_proxy_bv: 0.000210_f64,
            jump_candidate_squared_sum_jcand: 0.000072_f64,
            threshold_multiplier_c_theta: 3.50_f64,
            sampling_interval_delta_n: 0.0128_f64,
            integrated_quarticity_iq: 0.00000014_f64,
        };
        let r0 = evaluate_mancini_threshold_realized_bipower_jump_separation(&base);
        assert!(r0.adaptive_truncation_threshold_rn > 0.0);
        assert!(r0.threshold_realized_variance_trv < base.total_realized_variance_rv);
        assert!(r0.separated_jump_variation_jv > 0.0);
        assert!(r0.trv_vs_bipower_se_reduction > 0.0);

        let x0 = [
            base.total_realized_variance_rv,
            base.bipower_variation_proxy_bv,
            base.jump_candidate_squared_sum_jcand,
            base.threshold_multiplier_c_theta,
            base.sampling_interval_delta_n,
            base.integrated_quarticity_iq,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_mancini_threshold_realized_bipower_jump_separation(
            &ManciniThresholdRealizedVarianceSpec {
                total_realized_variance_rv: xd[0],
                bipower_variation_proxy_bv: xd[1],
                jump_candidate_squared_sum_jcand: xd[2],
                threshold_multiplier_c_theta: xd[3],
                sampling_interval_delta_n: xd[4],
                integrated_quarticity_iq: xd[5],
            },
        );
        let h = 1e-7;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_mancini_threshold_realized_bipower_jump_separation(
                &ManciniThresholdRealizedVarianceSpec {
                    total_realized_variance_rv: xp[0],
                    bipower_variation_proxy_bv: xp[1],
                    jump_candidate_squared_sum_jcand: xp[2],
                    threshold_multiplier_c_theta: xp[3],
                    sampling_interval_delta_n: xp[4],
                    integrated_quarticity_iq: xp[5],
                },
            );
            let rm = evaluate_mancini_threshold_realized_bipower_jump_separation(
                &ManciniThresholdRealizedVarianceSpec {
                    total_realized_variance_rv: xm[0],
                    bipower_variation_proxy_bv: xm[1],
                    jump_candidate_squared_sum_jcand: xm[2],
                    threshold_multiplier_c_theta: xm[3],
                    sampling_interval_delta_n: xm[4],
                    integrated_quarticity_iq: xm[5],
                },
            );
            let fd = (rp.threshold_realized_variance_trv - rm.threshold_realized_variance_trv)
                / (2.0 * h);
            assert!(rad.threshold_realized_variance_trv.d[i].abs() > 1e-11);
            assert!((rad.threshold_realized_variance_trv.d[i] - fd).abs() < 1e-6);
        }
    }
}

#[cfg(test)]
mod barndorff_nielsen_multipower_clt_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bngjps_multipower_clt_invariants_and_ad_parity() {
        let base = BarndorffNielsenMultipowerVariationCltSpec {
            raw_tripower_quarticity_sum: 0.000000048_f64,
            raw_quadpower_quarticity_sum: 0.000000037_f64,
            realized_bipower_variation_bv: 0.000185_f64,
            total_realized_variance_rv: 0.000245_f64,
            intraday_sample_count_n: 78.0_f64,
        };
        let r0 = evaluate_barndorff_nielsen_multipower_variation_clt(&base);
        assert!(r0.normalized_tripower_quarticity_tpq > 0.0);
        assert!(r0.normalized_quadpower_quarticity_qpq > 0.0);
        assert!(r0.optimal_multipower_quarticity_iq > 0.0);
        assert!(r0.multipower_clt_jump_z_statistic > 1.5);

        let x0 = [
            base.raw_tripower_quarticity_sum,
            base.raw_quadpower_quarticity_sum,
            base.realized_bipower_variation_bv,
            base.total_realized_variance_rv,
            base.intraday_sample_count_n,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_barndorff_nielsen_multipower_variation_clt(
            &BarndorffNielsenMultipowerVariationCltSpec {
                raw_tripower_quarticity_sum: xd[0],
                raw_quadpower_quarticity_sum: xd[1],
                realized_bipower_variation_bv: xd[2],
                total_realized_variance_rv: xd[3],
                intraday_sample_count_n: xd[4],
            },
        );
        let h = 1e-10;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_barndorff_nielsen_multipower_variation_clt(
                &BarndorffNielsenMultipowerVariationCltSpec {
                    raw_tripower_quarticity_sum: xp[0],
                    raw_quadpower_quarticity_sum: xp[1],
                    realized_bipower_variation_bv: xp[2],
                    total_realized_variance_rv: xp[3],
                    intraday_sample_count_n: xp[4],
                },
            );
            let rm = evaluate_barndorff_nielsen_multipower_variation_clt(
                &BarndorffNielsenMultipowerVariationCltSpec {
                    raw_tripower_quarticity_sum: xm[0],
                    raw_quadpower_quarticity_sum: xm[1],
                    realized_bipower_variation_bv: xm[2],
                    total_realized_variance_rv: xm[3],
                    intraday_sample_count_n: xm[4],
                },
            );
            let fd = (rp.multipower_clt_jump_z_statistic - rm.multipower_clt_jump_z_statistic)
                / (2.0 * h);
            assert!(rad.multipower_clt_jump_z_statistic.d[i].abs() > 1e-9);
            assert!((rad.multipower_clt_jump_z_statistic.d[i] - fd).abs() / fd.abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod andersen_dobrev_schaumburg_medrv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ads_medrv_minrv_invariants_and_ad_parity() {
        let base = AndersenDobrevSchaumburgMedRvSpec {
            unscaled_median_squared_return_sum: 0.000125_f64,
            unscaled_minimum_squared_return_sum: 0.000066_f64,
            unscaled_median_quarticity_sum: 0.000000052_f64,
            total_realized_variance_rv: 0.000248_f64,
            intraday_return_count_n: 78.0_f64,
        };
        let r0 = evaluate_andersen_dobrev_schaumburg_medrv_minrv(&base);
        assert!(r0.scaled_median_realized_variance_medrv > 0.00015);
        assert!(r0.scaled_minimum_realized_variance_minrv > 0.00015);
        assert!(r0.scaled_median_realized_variance_medrv < base.total_realized_variance_rv);
        assert!(r0.nearest_neighbor_jump_test_z_statistic > 1.5);

        let x0 = [
            base.unscaled_median_squared_return_sum,
            base.unscaled_minimum_squared_return_sum,
            base.unscaled_median_quarticity_sum,
            base.total_realized_variance_rv,
            base.intraday_return_count_n,
        ];
        let mut xd = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad =
            evaluate_andersen_dobrev_schaumburg_medrv_minrv(&AndersenDobrevSchaumburgMedRvSpec {
                unscaled_median_squared_return_sum: xd[0],
                unscaled_minimum_squared_return_sum: xd[1],
                unscaled_median_quarticity_sum: xd[2],
                total_realized_variance_rv: xd[3],
                intraday_return_count_n: xd[4],
            });
        for i in 0..5 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_andersen_dobrev_schaumburg_medrv_minrv(
                &AndersenDobrevSchaumburgMedRvSpec {
                    unscaled_median_squared_return_sum: xp[0],
                    unscaled_minimum_squared_return_sum: xp[1],
                    unscaled_median_quarticity_sum: xp[2],
                    total_realized_variance_rv: xp[3],
                    intraday_return_count_n: xp[4],
                },
            );
            let rm = evaluate_andersen_dobrev_schaumburg_medrv_minrv(
                &AndersenDobrevSchaumburgMedRvSpec {
                    unscaled_median_squared_return_sum: xm[0],
                    unscaled_minimum_squared_return_sum: xm[1],
                    unscaled_median_quarticity_sum: xm[2],
                    total_realized_variance_rv: xm[3],
                    intraday_return_count_n: xm[4],
                },
            );
            let fd = (rp.nearest_neighbor_jump_test_z_statistic
                - rm.nearest_neighbor_jump_test_z_statistic)
                / (2.0 * h);
            assert!(rad.nearest_neighbor_jump_test_z_statistic.d[i].abs() > 1e-9);
            assert!(
                (rad.nearest_neighbor_jump_test_z_statistic.d[i] - fd).abs() / fd.abs().max(1.0)
                    < 1e-4
            );
        }
    }
}

#[cfg(test)]
mod corsi_pirino_reno_threshold_bipower_har_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cpr_threshold_bipower_har_invariants_and_ad_parity() {
        let base = CorsiPirinoRenoThresholdBipowerHarSpec {
            daily_threshold_bipower_tc_d: 0.000165_f64,
            weekly_threshold_bipower_tc_w: 0.000148_f64,
            monthly_threshold_bipower_tc_m: 0.000135_f64,
            threshold_jump_variation_tj: 0.000058_f64,
            daily_continuous_persistence_beta_d: 0.38_f64,
            threshold_jump_forecast_slope_beta_j: 0.19_f64,
        };
        let r0 = evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast(&base);
        assert!(r0.threshold_jump_forecast_increment > 0.0);
        assert!(r0.har_tc_tj_next_day_rv_forecast > r0.continuous_har_cascade_forecast);
        assert!(r0.annualized_har_tc_tj_volatility > 0.15);

        let x0 = [
            base.daily_threshold_bipower_tc_d,
            base.weekly_threshold_bipower_tc_w,
            base.monthly_threshold_bipower_tc_m,
            base.threshold_jump_variation_tj,
            base.daily_continuous_persistence_beta_d,
            base.threshold_jump_forecast_slope_beta_j,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast(
            &CorsiPirinoRenoThresholdBipowerHarSpec {
                daily_threshold_bipower_tc_d: xd[0],
                weekly_threshold_bipower_tc_w: xd[1],
                monthly_threshold_bipower_tc_m: xd[2],
                threshold_jump_variation_tj: xd[3],
                daily_continuous_persistence_beta_d: xd[4],
                threshold_jump_forecast_slope_beta_j: xd[5],
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast(
                &CorsiPirinoRenoThresholdBipowerHarSpec {
                    daily_threshold_bipower_tc_d: xp[0],
                    weekly_threshold_bipower_tc_w: xp[1],
                    monthly_threshold_bipower_tc_m: xp[2],
                    threshold_jump_variation_tj: xp[3],
                    daily_continuous_persistence_beta_d: xp[4],
                    threshold_jump_forecast_slope_beta_j: xp[5],
                },
            );
            let rm = evaluate_corsi_pirino_reno_threshold_bipower_har_jump_forecast(
                &CorsiPirinoRenoThresholdBipowerHarSpec {
                    daily_threshold_bipower_tc_d: xm[0],
                    weekly_threshold_bipower_tc_w: xm[1],
                    monthly_threshold_bipower_tc_m: xm[2],
                    threshold_jump_variation_tj: xm[3],
                    daily_continuous_persistence_beta_d: xm[4],
                    threshold_jump_forecast_slope_beta_j: xm[5],
                },
            );
            let fd = (rp.annualized_har_tc_tj_volatility - rm.annualized_har_tc_tj_volatility)
                / (2.0 * h);
            assert!(rad.annualized_har_tc_tj_volatility.d[i].abs() > 1e-9);
            assert!((rad.annualized_har_tc_tj_volatility.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod bollerslev_li_todorov_beta_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bollerslev_li_todorov_beta_invariants_and_ad_parity() {
        let base = BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
            truncated_continuous_covariation: 0.018,
            truncated_continuous_market_variation: 0.020,
            intraday_jump_covariation: 0.011,
            intraday_market_jump_variation: 0.0075,
            continuous_beta_risk_price: 0.035,
            discontinuous_jump_beta_risk_price: 0.082,
        };
        let r0 = evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(&base);
        assert!(r0.discontinuous_jump_beta > r0.continuous_diffusive_beta);
        assert!(
            r0.blended_standard_capm_beta > r0.continuous_diffusive_beta
                && r0.blended_standard_capm_beta < r0.discontinuous_jump_beta
        );
        assert!(r0.rough_jump_beta_return_premium > 0.0);

        let inputs = [
            base.truncated_continuous_covariation,
            base.truncated_continuous_market_variation,
            base.intraday_jump_covariation,
            base.intraday_market_jump_variation,
            base.continuous_beta_risk_price,
            base.discontinuous_jump_beta_risk_price,
        ];
        let rad = evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(
            &BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
                truncated_continuous_covariation: Dual::<6>::variable(inputs[0], 0),
                truncated_continuous_market_variation: Dual::<6>::variable(inputs[1], 1),
                intraday_jump_covariation: Dual::<6>::variable(inputs[2], 2),
                intraday_market_jump_variation: Dual::<6>::variable(inputs[3], 3),
                continuous_beta_risk_price: Dual::<6>::variable(inputs[4], 4),
                discontinuous_jump_beta_risk_price: Dual::<6>::variable(inputs[5], 5),
            },
        );
        let eps = 1e-6;
        for j in 0..6 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(
                &BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
                    truncated_continuous_covariation: p[0],
                    truncated_continuous_market_variation: p[1],
                    intraday_jump_covariation: p[2],
                    intraday_market_jump_variation: p[3],
                    continuous_beta_risk_price: p[4],
                    discontinuous_jump_beta_risk_price: p[5],
                },
            );
            let rm = evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(
                &BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
                    truncated_continuous_covariation: m[0],
                    truncated_continuous_market_variation: m[1],
                    intraday_jump_covariation: m[2],
                    intraday_market_jump_variation: m[3],
                    continuous_beta_risk_price: m[4],
                    discontinuous_jump_beta_risk_price: m[5],
                },
            );
            let fd = (rp.total_two_beta_expected_return - rm.total_two_beta_expected_return)
                / (2.0 * eps);
            assert!((rad.total_two_beta_expected_return.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod kalnina_linton_endogenous_tsrv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kalnina_linton_tsrv_invariants_and_ad_parity() {
        let base = KalninaLintonEndogenousDiurnalNoiseTsrvConfig {
            subsampled_slow_grid_rv: 0.00028,
            full_fast_grid_rv: 0.00145,
            endogenous_noise_correlation: -0.22,
            diurnal_noise_variance: 0.000018,
            sample_size_n: 4680.0,
            subgrid_exponent_delta: 0.72,
        };
        let r0 = evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv(&base);
        assert!(r0.optimal_subgrid_count_k > 100.0);
        assert!(r0.kalnina_linton_robust_tsrv > 0.0);
        assert!(r0.endogenous_diurnal_bias_correction < 0.0);

        let inputs = [
            base.subsampled_slow_grid_rv,
            base.full_fast_grid_rv,
            base.endogenous_noise_correlation,
            base.diurnal_noise_variance,
            base.sample_size_n,
            base.subgrid_exponent_delta,
        ];
        let rad = evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv(
            &KalninaLintonEndogenousDiurnalNoiseTsrvConfig {
                subsampled_slow_grid_rv: Dual::<6>::variable(inputs[0], 0),
                full_fast_grid_rv: Dual::<6>::variable(inputs[1], 1),
                endogenous_noise_correlation: Dual::<6>::variable(inputs[2], 2),
                diurnal_noise_variance: Dual::<6>::variable(inputs[3], 3),
                sample_size_n: Dual::<6>::variable(inputs[4], 4),
                subgrid_exponent_delta: Dual::<6>::variable(inputs[5], 5),
            },
        );
        let ad_obj = Dual::<6>::from_f64(10000.0) * rad.kalnina_linton_robust_tsrv
            + rad.optimal_subgrid_count_k;
        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv(
                &KalninaLintonEndogenousDiurnalNoiseTsrvConfig {
                    subsampled_slow_grid_rv: p[0],
                    full_fast_grid_rv: p[1],
                    endogenous_noise_correlation: p[2],
                    diurnal_noise_variance: p[3],
                    sample_size_n: p[4],
                    subgrid_exponent_delta: p[5],
                },
            );
            let rm = evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv(
                &KalninaLintonEndogenousDiurnalNoiseTsrvConfig {
                    subsampled_slow_grid_rv: m[0],
                    full_fast_grid_rv: m[1],
                    endogenous_noise_correlation: m[2],
                    diurnal_noise_variance: m[3],
                    sample_size_n: m[4],
                    subgrid_exponent_delta: m[5],
                },
            );
            let obj_p = 10000.0 * rp.kalnina_linton_robust_tsrv + rp.optimal_subgrid_count_k;
            let obj_m = 10000.0 * rm.kalnina_linton_robust_tsrv + rm.optimal_subgrid_count_k;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod andersen_bollerslev_meddahi_rv_forecast_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_bollerslev_meddahi_invariants_and_ad_parity() {
        let cfg = AndersenBollerslevMeddahiRvForecastConfig::default();
        let rep = evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction(&cfg);
        assert!(rep.measurement_error_variance > 0.0);
        assert!(rep.latent_integrated_variance_dispersion > 0.0);
        assert!(rep.attenuation_multiplier > 1.0);
        assert!(rep.corrected_latent_iv_r_squared > cfg.raw_mincer_zarnowitz_r_squared);
        assert!(rep.corrected_latent_iv_r_squared < 1.0);
        assert!(rep.sampling_frequency_raw_r_squared[0] > rep.sampling_frequency_raw_r_squared[3]);

        let inputs = [
            cfg.raw_mincer_zarnowitz_r_squared,
            cfg.realized_variance_sample_variance,
            cfg.mean_integrated_quarticity,
            cfg.sampling_interval_delta,
            cfg.mincer_zarnowitz_slope,
        ];
        let dual_cfg = AndersenBollerslevMeddahiRvForecastConfig {
            raw_mincer_zarnowitz_r_squared: Dual::<5>::variable(inputs[0], 0),
            realized_variance_sample_variance: Dual::<5>::variable(inputs[1], 1),
            mean_integrated_quarticity: Dual::<5>::variable(inputs[2], 2),
            sampling_interval_delta: Dual::<5>::variable(inputs[3], 3),
            mincer_zarnowitz_slope: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction(&dual_cfg);
        let ad_obj = Dual::from_f64(2.0) * ad_rep.corrected_latent_iv_r_squared
            + ad_rep.attenuation_multiplier
            + ad_rep.forecast_efficiency_gap
            + ad_rep.measurement_error_variance;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction(
                &AndersenBollerslevMeddahiRvForecastConfig {
                    raw_mincer_zarnowitz_r_squared: p[0],
                    realized_variance_sample_variance: p[1],
                    mean_integrated_quarticity: p[2],
                    sampling_interval_delta: p[3],
                    mincer_zarnowitz_slope: p[4],
                },
            );
            let rm = evaluate_andersen_bollerslev_meddahi_rv_forecast_error_correction(
                &AndersenBollerslevMeddahiRvForecastConfig {
                    raw_mincer_zarnowitz_r_squared: m[0],
                    realized_variance_sample_variance: m[1],
                    mean_integrated_quarticity: m[2],
                    sampling_interval_delta: m[3],
                    mincer_zarnowitz_slope: m[4],
                },
            );
            let fp = 2.0 * rp.corrected_latent_iv_r_squared
                + rp.attenuation_multiplier
                + rp.forecast_efficiency_gap
                + rp.measurement_error_variance;
            let fm = 2.0 * rm.corrected_latent_iv_r_squared
                + rm.attenuation_multiplier
                + rm.forecast_efficiency_gap
                + rm.measurement_error_variance;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod ait_sahalia_fan_xiu_qmle_covariance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ait_sahalia_fan_xiu_invariants_and_ad_parity() {
        let cfg = AitSahaliaFanXiuSynchronizedQmleCovConfig::default();
        let rep = evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(&cfg);
        assert!(rep.qmle_integrated_covariance > 0.0);
        assert!(rep.qmle_synchronized_correlation > rep.epps_attenuated_naive_correlation);
        assert!(rep.recovered_epps_noise_correlation_bias > 0.0);
        assert!(rep.epps_sampling_correlation_curve[3] > rep.epps_sampling_correlation_curve[0]);

        let inputs = [
            cfg.polarized_plus_portfolio_qmle_iv,
            cfg.polarized_minus_portfolio_qmle_iv,
            cfg.asset_one_qmle_variance,
            cfg.asset_two_qmle_variance,
            cfg.asynchronous_interarrival_seconds,
            cfg.microstructure_noise_variance,
        ];
        let dual_cfg = AitSahaliaFanXiuSynchronizedQmleCovConfig {
            polarized_plus_portfolio_qmle_iv: Dual::<6>::variable(inputs[0], 0),
            polarized_minus_portfolio_qmle_iv: Dual::<6>::variable(inputs[1], 1),
            asset_one_qmle_variance: Dual::<6>::variable(inputs[2], 2),
            asset_two_qmle_variance: Dual::<6>::variable(inputs[3], 3),
            asynchronous_interarrival_seconds: Dual::<6>::variable(inputs[4], 4),
            microstructure_noise_variance: Dual::<6>::variable(inputs[5], 5),
        };
        let ad_rep = evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(&dual_cfg);
        let ad_obj = ad_rep.qmle_synchronized_correlation
            + ad_rep.epps_attenuated_naive_correlation
            + ad_rep.asymptotic_qmle_std_error;

        for j in 0..6 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(
                &AitSahaliaFanXiuSynchronizedQmleCovConfig {
                    polarized_plus_portfolio_qmle_iv: p[0],
                    polarized_minus_portfolio_qmle_iv: p[1],
                    asset_one_qmle_variance: p[2],
                    asset_two_qmle_variance: p[3],
                    asynchronous_interarrival_seconds: p[4],
                    microstructure_noise_variance: p[5],
                },
            );
            let rm = evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(
                &AitSahaliaFanXiuSynchronizedQmleCovConfig {
                    polarized_plus_portfolio_qmle_iv: m[0],
                    polarized_minus_portfolio_qmle_iv: m[1],
                    asset_one_qmle_variance: m[2],
                    asset_two_qmle_variance: m[3],
                    asynchronous_interarrival_seconds: m[4],
                    microstructure_noise_variance: m[5],
                },
            );
            let fp = rp.qmle_synchronized_correlation
                + rp.epps_attenuated_naive_correlation
                + rp.asymptotic_qmle_std_error;
            let fm = rm.qmle_synchronized_correlation
                + rm.epps_attenuated_naive_correlation
                + rm.asymptotic_qmle_std_error;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

#[cfg(test)]
mod todorov_tauchen_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn todorov_tauchen_invariants_and_ad_parity() {
        let cfg = TodorovTauchenActivitySignatureConfig {
            diffusive_volatility: 0.18,
            jump_activity_scale: 0.045,
            true_blumenthal_getoor_index: 1.45,
            two_scale_mesh_ratio: 2.0,
            evaluation_power_p: 1.5,
        };
        let rep = evaluate_todorov_tauchen_activity_signature_jump_diffusion(&cfg);
        assert!(rep.activity_signature_at_p > 1.0 && rep.activity_signature_at_p < 2.0);
        assert!(rep.small_power_jump_activity_index > rep.large_power_jump_indicator);
        assert!(rep.diffusive_jump_signature_wedge > 0.0);

        let base = [
            cfg.diffusive_volatility,
            cfg.jump_activity_scale,
            cfg.true_blumenthal_getoor_index,
            cfg.two_scale_mesh_ratio,
            cfg.evaluation_power_p,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_todorov_tauchen_activity_signature_jump_diffusion(
            &TodorovTauchenActivitySignatureConfig {
                diffusive_volatility: dual_in[0],
                jump_activity_scale: dual_in[1],
                true_blumenthal_getoor_index: dual_in[2],
                two_scale_mesh_ratio: dual_in[3],
                evaluation_power_p: dual_in[4],
            },
        );
        let ad_obj = d_rep.activity_signature_at_p * Dual::from_f64(2.0)
            + d_rep.small_power_jump_activity_index * Dual::from_f64(1.5)
            + d_rep.large_power_jump_indicator
            + d_rep.diffusive_jump_signature_wedge;

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_todorov_tauchen_activity_signature_jump_diffusion(
                &TodorovTauchenActivitySignatureConfig {
                    diffusive_volatility: p[0],
                    jump_activity_scale: p[1],
                    true_blumenthal_getoor_index: p[2],
                    two_scale_mesh_ratio: p[3],
                    evaluation_power_p: p[4],
                },
            );
            let rm = evaluate_todorov_tauchen_activity_signature_jump_diffusion(
                &TodorovTauchenActivitySignatureConfig {
                    diffusive_volatility: m[0],
                    jump_activity_scale: m[1],
                    true_blumenthal_getoor_index: m[2],
                    two_scale_mesh_ratio: m[3],
                    evaluation_power_p: m[4],
                },
            );
            let fp = rp.activity_signature_at_p * 2.0
                + rp.small_power_jump_activity_index * 1.5
                + rp.large_power_jump_indicator
                + rp.diffusive_jump_signature_wedge;
            let fm = rm.activity_signature_at_p * 2.0
                + rm.small_power_jump_activity_index * 1.5
                + rm.large_power_jump_indicator
                + rm.diffusive_jump_signature_wedge;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

#[cfg(test)]
mod jacod_todorov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jacod_todorov_invariants_and_ad_parity() {
        let cfg = JacodTodorovCojumpTestConfig {
            fine_scale_cross_power_variation: 0.00048,
            coarse_scale_cross_power_variation: 0.00055,
            continuous_diffusive_cross_quarticity: 0.00009,
            sampling_scale_ratio_k: 2.0,
            systemic_cojump_intensity: 0.72,
        };
        let rep = evaluate_jacod_todorov_bivariate_cojump_test(&cfg);
        assert!(
            rep.cojump_scale_ratio_statistic > 1.0
                && rep.cojump_scale_ratio_statistic < cfg.sampling_scale_ratio_k
        );
        assert!(rep.disjoint_jump_null_ratio > 0.5);
        assert!(rep.cojump_covariation_share > 0.50 && rep.cojump_covariation_share < 1.0);
        assert!(rep.multi_scale_cojump_ratios[3] > rep.multi_scale_cojump_ratios[2]);
        assert!(rep.multi_scale_cojump_ratios[2] > rep.multi_scale_cojump_ratios[1]);
        assert!(rep.multi_scale_cojump_ratios[1] > rep.multi_scale_cojump_ratios[0]);

        let base = [
            cfg.fine_scale_cross_power_variation,
            cfg.coarse_scale_cross_power_variation,
            cfg.continuous_diffusive_cross_quarticity,
            cfg.sampling_scale_ratio_k,
            cfg.systemic_cojump_intensity,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_jacod_todorov_bivariate_cojump_test(&JacodTodorovCojumpTestConfig {
            fine_scale_cross_power_variation: dual_in[0],
            coarse_scale_cross_power_variation: dual_in[1],
            continuous_diffusive_cross_quarticity: dual_in[2],
            sampling_scale_ratio_k: dual_in[3],
            systemic_cojump_intensity: dual_in[4],
        });
        let ad_obj = d_rep.cojump_scale_ratio_statistic * Dual::from_f64(2.0)
            + d_rep.disjoint_jump_null_ratio * Dual::from_f64(1.5)
            + d_rep.cojump_covariation_share * Dual::from_f64(3.0)
            + d_rep.common_jump_test_z_score * Dual::from_f64(0.2);

        let h = 1e-7;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_jacod_todorov_bivariate_cojump_test(&JacodTodorovCojumpTestConfig {
                fine_scale_cross_power_variation: p[0],
                coarse_scale_cross_power_variation: p[1],
                continuous_diffusive_cross_quarticity: p[2],
                sampling_scale_ratio_k: p[3],
                systemic_cojump_intensity: p[4],
            });
            let rm = evaluate_jacod_todorov_bivariate_cojump_test(&JacodTodorovCojumpTestConfig {
                fine_scale_cross_power_variation: m[0],
                coarse_scale_cross_power_variation: m[1],
                continuous_diffusive_cross_quarticity: m[2],
                sampling_scale_ratio_k: m[3],
                systemic_cojump_intensity: m[4],
            });
            let fp = rp.cojump_scale_ratio_statistic * 2.0
                + rp.disjoint_jump_null_ratio * 1.5
                + rp.cojump_covariation_share * 3.0
                + rp.common_jump_test_z_score * 0.2;
            let fm = rm.cojump_scale_ratio_statistic * 2.0
                + rm.disjoint_jump_null_ratio * 1.5
                + rm.cojump_covariation_share * 3.0
                + rm.common_jump_test_z_score * 0.2;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-4 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

#[cfg(test)]
mod christensen_podolskij_vetter_preaveraged_cov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn christensen_podolskij_vetter_preaveraged_cov_invariants_and_ad() {
        let base = [0.00042_f64, 0.000035, 0.85, 0.64, 0.00068];
        let cfg = ChristensenPodolskijVetterModulatedPreaverageConfig {
            raw_preaveraged_hayashi_yoshida_cov: base[0],
            microstructure_noise_cross_cov: base[1],
            preaveraging_bandwidth_theta: base[2],
            refresh_time_sample_fraction: base[3],
            asset_volatilities_product: base[4],
        };
        let r0 = evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(&cfg);
        assert!(r0.noise_bias_correction_term > 0.0);
        assert!(r0.epps_corrected_correlation > 0.0 && r0.epps_corrected_correlation < 1.0);

        let higher_noise = evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(
            &ChristensenPodolskijVetterModulatedPreaverageConfig {
                microstructure_noise_cross_cov: 0.000065,
                ..cfg
            },
        );
        assert!(higher_noise.noise_bias_correction_term > r0.noise_bias_correction_term);
        assert!(higher_noise.asymptotic_estimation_std_error > r0.asymptotic_estimation_std_error);

        let dual_cfg = ChristensenPodolskijVetterModulatedPreaverageConfig {
            raw_preaveraged_hayashi_yoshida_cov: Dual::<5>::variable(base[0], 0),
            microstructure_noise_cross_cov: Dual::<5>::variable(base[1], 1),
            preaveraging_bandwidth_theta: Dual::<5>::variable(base[2], 2),
            refresh_time_sample_fraction: Dual::<5>::variable(base[3], 3),
            asset_volatilities_product: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(&dual_cfg);
        let y = rd.noise_bias_correction_term * Dual::from_f64(2500.0)
            + rd.bias_corrected_integrated_cov * Dual::from_f64(1000.0)
            + rd.asymptotic_estimation_std_error * Dual::from_f64(1500.0)
            + rd.epps_corrected_correlation;
        let h = 1e-7;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(
                &ChristensenPodolskijVetterModulatedPreaverageConfig {
                    raw_preaveraged_hayashi_yoshida_cov: bp[0],
                    microstructure_noise_cross_cov: bp[1],
                    preaveraging_bandwidth_theta: bp[2],
                    refresh_time_sample_fraction: bp[3],
                    asset_volatilities_product: bp[4],
                },
            );
            let rm = evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(
                &ChristensenPodolskijVetterModulatedPreaverageConfig {
                    raw_preaveraged_hayashi_yoshida_cov: bm[0],
                    microstructure_noise_cross_cov: bm[1],
                    preaveraging_bandwidth_theta: bm[2],
                    refresh_time_sample_fraction: bm[3],
                    asset_volatilities_product: bm[4],
                },
            );
            let fp = rp.noise_bias_correction_term * 2500.0
                + rp.bias_corrected_integrated_cov * 1000.0
                + rp.asymptotic_estimation_std_error * 1500.0
                + rp.epps_corrected_correlation;
            let fm = rm.noise_bias_correction_term * 2500.0
                + rm.bias_corrected_integrated_cov * 1000.0
                + rm.asymptotic_estimation_std_error * 1500.0
                + rm.epps_corrected_correlation;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-4);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod ait_sahalia_mancini_tsrv_forecast_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ait_sahalia_mancini_tsrv_forecast_invariants_and_ad() {
        let base = [0.00024_f64, 0.00068, 0.08, 0.00018, 5.0];
        let cfg = AitSahaliaManciniTsrvForecastConfig {
            subsampled_slow_scale_rv: base[0],
            fast_all_tick_rv: base[1],
            subgrid_scale_ratio: base[2],
            multi_horizon_tsrv_persistence: base[3],
            forecast_horizon_days: base[4],
        };
        let r0 = evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(&cfg);
        assert!(r0.bias_corrected_daily_tsrv > 0.0 && r0.bias_corrected_daily_tsrv < base[0]);
        assert!(r0.microstructure_noise_variance > 0.0);
        assert!(r0.out_of_sample_qv_forecast > r0.bias_corrected_daily_tsrv);

        let higher_noise = evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(
            &AitSahaliaManciniTsrvForecastConfig {
                fast_all_tick_rv: 0.00110,
                ..cfg
            },
        );
        assert!(higher_noise.microstructure_noise_variance > r0.microstructure_noise_variance);
        assert!(higher_noise.forecast_efficiency_gain_ratio > r0.forecast_efficiency_gain_ratio);

        let dual_cfg = AitSahaliaManciniTsrvForecastConfig {
            subsampled_slow_scale_rv: Dual::<5>::variable(base[0], 0),
            fast_all_tick_rv: Dual::<5>::variable(base[1], 1),
            subgrid_scale_ratio: Dual::<5>::variable(base[2], 2),
            multi_horizon_tsrv_persistence: Dual::<5>::variable(base[3], 3),
            forecast_horizon_days: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(&dual_cfg);
        let y = rd.bias_corrected_daily_tsrv * Dual::<5>::from_f64(1500.0)
            + rd.microstructure_noise_variance * Dual::<5>::from_f64(2500.0)
            + rd.out_of_sample_qv_forecast * Dual::<5>::from_f64(500.0)
            + rd.forecast_efficiency_gain_ratio;
        let h = 1e-7;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(
                &AitSahaliaManciniTsrvForecastConfig {
                    subsampled_slow_scale_rv: bp[0],
                    fast_all_tick_rv: bp[1],
                    subgrid_scale_ratio: bp[2],
                    multi_horizon_tsrv_persistence: bp[3],
                    forecast_horizon_days: bp[4],
                },
            );
            let rm = evaluate_ait_sahalia_mancini_tsrv_quadratic_variation_forecast(
                &AitSahaliaManciniTsrvForecastConfig {
                    subsampled_slow_scale_rv: bm[0],
                    fast_all_tick_rv: bm[1],
                    subgrid_scale_ratio: bm[2],
                    multi_horizon_tsrv_persistence: bm[3],
                    forecast_horizon_days: bm[4],
                },
            );
            let fp = rp.bias_corrected_daily_tsrv * 1500.0
                + rp.microstructure_noise_variance * 2500.0
                + rp.out_of_sample_qv_forecast * 500.0
                + rp.forecast_efficiency_gain_ratio;
            let fm = rm.bias_corrected_daily_tsrv * 1500.0
                + rm.microstructure_noise_variance * 2500.0
                + rm.out_of_sample_qv_forecast * 500.0
                + rm.forecast_efficiency_gain_ratio;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-4);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod corsi_reno_persistent_leverage_har_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn corsi_reno_persistent_leverage_har_invariants_and_ad() {
        let base = [0.00016_f64, 0.00014, -0.018, 0.000045, 0.85];
        let cfg = CorsiRenoPersistentLeverageHarConfig {
            daily_continuous_variation: base[0],
            multi_horizon_continuous_variation: base[1],
            negative_return_shock: base[2],
            realized_jump_variation: base[3],
            leverage_persistence_gamma: base[4],
        };
        let r0 = evaluate_corsi_reno_persistent_leverage_har_cj_forecast(&cfg);
        assert!(r0.persistent_leverage_variance_wedge > 0.0);
        assert!(r0.annualized_forecasted_volatility > 0.15);
        assert!(
            r0.jump_and_leverage_variance_share > 0.0 && r0.jump_and_leverage_variance_share < 1.0
        );

        let deeper_drop = evaluate_corsi_reno_persistent_leverage_har_cj_forecast(
            &CorsiRenoPersistentLeverageHarConfig {
                negative_return_shock: -0.038,
                ..cfg
            },
        );
        assert!(deeper_drop.lhar_cj_variance_forecast > r0.lhar_cj_variance_forecast);

        let dual_cfg = CorsiRenoPersistentLeverageHarConfig {
            daily_continuous_variation: Dual::<5>::variable(base[0], 0),
            multi_horizon_continuous_variation: Dual::<5>::variable(base[1], 1),
            negative_return_shock: Dual::<5>::variable(base[2], 2),
            realized_jump_variation: Dual::<5>::variable(base[3], 3),
            leverage_persistence_gamma: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_corsi_reno_persistent_leverage_har_cj_forecast(&dual_cfg);
        let y = rd.persistent_leverage_variance_wedge * Dual::<5>::from_f64(1000.0)
            + rd.lhar_cj_variance_forecast * Dual::<5>::from_f64(1500.0)
            + rd.annualized_forecasted_volatility
            + rd.jump_and_leverage_variance_share;
        let h = 1e-7;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_corsi_reno_persistent_leverage_har_cj_forecast(
                &CorsiRenoPersistentLeverageHarConfig {
                    daily_continuous_variation: bp[0],
                    multi_horizon_continuous_variation: bp[1],
                    negative_return_shock: bp[2],
                    realized_jump_variation: bp[3],
                    leverage_persistence_gamma: bp[4],
                },
            );
            let rm = evaluate_corsi_reno_persistent_leverage_har_cj_forecast(
                &CorsiRenoPersistentLeverageHarConfig {
                    daily_continuous_variation: bm[0],
                    multi_horizon_continuous_variation: bm[1],
                    negative_return_shock: bm[2],
                    realized_jump_variation: bm[3],
                    leverage_persistence_gamma: bm[4],
                },
            );
            let fp = rp.persistent_leverage_variance_wedge * 1000.0
                + rp.lhar_cj_variance_forecast * 1500.0
                + rp.annualized_forecasted_volatility
                + rp.jump_and_leverage_variance_share;
            let fm = rm.persistent_leverage_variance_wedge * 1000.0
                + rm.lhar_cj_variance_forecast * 1500.0
                + rm.annualized_forecasted_volatility
                + rm.jump_and_leverage_variance_share;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-4);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod boudt_croux_laurent_outlyingness_cov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boudt_croux_laurent_outlyingness_cov_invariants_and_ad() {
        let base = [0.00018_f64, 0.00009, 7.8, 5.991, 1.094];
        let mk = |v: [f64; 5]| BoudtCrouxLaurentOwCovSpec {
            core_diffusive_realized_cov: v[0],
            outlier_cojump_cross_product: v[1],
            mahalanobis_outlyingness_d: v[2],
            chi_square_threshold_c: v[3],
            gaussian_consistency_factor: v[4],
        };
        let r0 = evaluate_boudt_croux_laurent_outlyingness_weighted_cov(&mk(base));
        assert!(r0.smooth_outlyingness_weight > 0.0 && r0.smooth_outlyingness_weight < 0.5);
        assert!(r0.outlyingness_weighted_covariance > 0.0);
        assert!(r0.filtered_cojump_covariation_wedge > 0.0);

        // Larger Mahalanobis outlyingness d_i downweights the co-jump more aggressively
        let mut hi_d = base;
        hi_d[2] += 3.0;
        let r_hi = evaluate_boudt_croux_laurent_outlyingness_weighted_cov(&mk(hi_d));
        assert!(r_hi.smooth_outlyingness_weight < r0.smooth_outlyingness_weight);
        assert!(r_hi.outlyingness_weighted_covariance < r0.outlyingness_weighted_covariance);

        let d_cfg = BoudtCrouxLaurentOwCovSpec {
            core_diffusive_realized_cov: Dual::<5>::variable(base[0], 0),
            outlier_cojump_cross_product: Dual::<5>::variable(base[1], 1),
            mahalanobis_outlyingness_d: Dual::<5>::variable(base[2], 2),
            chi_square_threshold_c: Dual::<5>::variable(base[3], 3),
            gaussian_consistency_factor: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_boudt_croux_laurent_outlyingness_weighted_cov(&d_cfg)
            .outlyingness_weighted_covariance;
        let h = 1e-7;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_boudt_croux_laurent_outlyingness_weighted_cov(&mk(vp))
                .outlyingness_weighted_covariance;
            let fm = evaluate_boudt_croux_laurent_outlyingness_weighted_cov(&mk(vm))
                .outlyingness_weighted_covariance;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-8);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod mancini_reno_threshold_jump_drift_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mancini_reno_threshold_jump_drift_invariants_and_ad() {
        let base = [0.068_f64, 0.042, 0.00028, 0.00011, 0.000075];
        let mk = |v: [f64; 5]| ManciniRenoThresholdJumpDriftSpec {
            state_rate_level_x: v[0],
            stationary_mean_level: v[1],
            raw_quadratic_variation: v[2],
            extreme_increment_squared: v[3],
            jump_truncation_threshold: v[4],
        };
        let r0 = evaluate_mancini_reno_threshold_jump_drift(&mk(base));
        assert!(
            r0.smooth_threshold_survival_weight > 0.0 && r0.smooth_threshold_survival_weight < 0.5
        );
        assert!(
            r0.threshold_local_diffusion_variance > 0.0
                && r0.threshold_local_diffusion_variance < base[2]
        );
        assert!(r0.detected_jump_variation > 0.0);
        assert!(r0.nonlinear_mean_reversion_drift_bps < 0.0);

        // Tighter jump truncation threshold increases detected jump variation
        let mut lo_th = base;
        lo_th[4] = 0.000045;
        let r_lo = evaluate_mancini_reno_threshold_jump_drift(&mk(lo_th));
        assert!(r_lo.detected_jump_variation > r0.detected_jump_variation);

        let d_cfg = ManciniRenoThresholdJumpDriftSpec {
            state_rate_level_x: Dual::<5>::variable(base[0], 0),
            stationary_mean_level: Dual::<5>::variable(base[1], 1),
            raw_quadratic_variation: Dual::<5>::variable(base[2], 2),
            extreme_increment_squared: Dual::<5>::variable(base[3], 3),
            jump_truncation_threshold: Dual::<5>::variable(base[4], 4),
        };
        let y =
            evaluate_mancini_reno_threshold_jump_drift(&d_cfg).threshold_local_diffusion_variance;
        let h = 1e-7;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_mancini_reno_threshold_jump_drift(&mk(vp))
                .threshold_local_diffusion_variance;
            let fm = evaluate_mancini_reno_threshold_jump_drift(&mk(vm))
                .threshold_local_diffusion_variance;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-8);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
        let y_drift =
            evaluate_mancini_reno_threshold_jump_drift(&d_cfg).nonlinear_mean_reversion_drift_bps;
        // Use a smaller step for the bps-scaled drift: the central difference
        // otherwise loses precision in the large (roughly 3,000--5,000) slopes.
        let h_drift = 5e-8;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h_drift;
            vm[j] -= h_drift;
            let fp = evaluate_mancini_reno_threshold_jump_drift(&mk(vp))
                .nonlinear_mean_reversion_drift_bps;
            let fm = evaluate_mancini_reno_threshold_jump_drift(&mk(vm))
                .nonlinear_mean_reversion_drift_bps;
            let fd = (fp - fm) / (2.0 * h_drift);
            assert!(y_drift.d[j].abs() > 1e-5);
            assert!((y_drift.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod hautsch_kyj_oomen_regularized_cov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hautsch_kyj_oomen_regularized_cov_invariants_and_ad() {
        let base = [0.000035_f64, 0.00014, 0.45, 0.24, 0.0032];
        let mk = |v: [f64; 5]| HautschKyjOomenRegularizedCovSpec {
            raw_smallest_eigenvalue: v[0],
            factor_target_eigenvalue: v[1],
            dimension_to_refresh_sample_ratio: v[2],
            asynchronous_epps_attenuation: v[3],
            dominant_market_eigenvalue: v[4],
        };
        let r0 = evaluate_hautsch_kyj_oomen_regularized_realized_cov(&mk(base));
        assert!(
            r0.optimal_spectral_shrinkage_alpha > 0.0 && r0.optimal_spectral_shrinkage_alpha < 1.0
        );
        assert!(r0.regularized_smallest_eigenvalue > base[0]);
        assert!(r0.regularized_condition_number < base[4] / base[0]);
        assert!(r0.regularized_portfolio_volatility > 0.0);

        // Higher dimension-to-sample ratio increases spectral shrinkage alpha and lifts smallest eigenvalue
        let mut hi_p = base;
        hi_p[2] += 0.25;
        let r_hi = evaluate_hautsch_kyj_oomen_regularized_realized_cov(&mk(hi_p));
        assert!(r_hi.optimal_spectral_shrinkage_alpha > r0.optimal_spectral_shrinkage_alpha);
        assert!(r_hi.regularized_smallest_eigenvalue > r0.regularized_smallest_eigenvalue);

        let d_cfg = HautschKyjOomenRegularizedCovSpec {
            raw_smallest_eigenvalue: Dual::<5>::variable(base[0], 0),
            factor_target_eigenvalue: Dual::<5>::variable(base[1], 1),
            dimension_to_refresh_sample_ratio: Dual::<5>::variable(base[2], 2),
            asynchronous_epps_attenuation: Dual::<5>::variable(base[3], 3),
            dominant_market_eigenvalue: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_hautsch_kyj_oomen_regularized_realized_cov(&d_cfg)
            .regularized_portfolio_volatility;
        let h = 1e-7;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_hautsch_kyj_oomen_regularized_realized_cov(&mk(vp))
                .regularized_portfolio_volatility;
            let fm = evaluate_hautsch_kyj_oomen_regularized_realized_cov(&mk(vm))
                .regularized_portfolio_volatility;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod fan_liao_mincheva_poet_cov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fan_liao_mincheva_poet_cov_invariants_and_ad() {
        let base = [0.42_f64, 0.028, 0.0085, 0.095, 0.55];
        let mk = |v: [f64; 5]| FanLiaoMinchevaPoetCovSpec {
            spiked_factor_eigenvalue: v[0],
            idiosyncratic_diagonal_variance: v[1],
            off_diagonal_residual_cov: v[2],
            poet_convergence_rate_omega: v[3],
            adaptive_threshold_constant: v[4],
        };
        let r0 = evaluate_fan_liao_mincheva_poet_threshold_factor_cov(&mk(base));
        assert!(r0.adaptive_entrywise_threshold > 0.0);
        assert!(
            r0.thresholded_idiosyncratic_cov < base[2] && r0.thresholded_idiosyncratic_cov > 0.0
        );
        assert!(r0.precision_matrix_regularization_gain > 1.0);
        assert!(r0.relative_covariance_loss_bound > 0.0);

        // Higher threshold constant shrinks residual off-diagonal covariance more strongly
        let mut hi_c = base;
        hi_c[4] += 0.35;
        let r_hi = evaluate_fan_liao_mincheva_poet_threshold_factor_cov(&mk(hi_c));
        assert!(r_hi.thresholded_idiosyncratic_cov < r0.thresholded_idiosyncratic_cov);

        let d_cfg = FanLiaoMinchevaPoetCovSpec {
            spiked_factor_eigenvalue: Dual::<5>::variable(base[0], 0),
            idiosyncratic_diagonal_variance: Dual::<5>::variable(base[1], 1),
            off_diagonal_residual_cov: Dual::<5>::variable(base[2], 2),
            poet_convergence_rate_omega: Dual::<5>::variable(base[3], 3),
            adaptive_threshold_constant: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_fan_liao_mincheva_poet_threshold_factor_cov(&d_cfg)
            .relative_covariance_loss_bound;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_fan_liao_mincheva_poet_threshold_factor_cov(&mk(vp))
                .relative_covariance_loss_bound;
            let fm = evaluate_fan_liao_mincheva_poet_threshold_factor_cov(&mk(vm))
                .relative_covariance_loss_bound;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod christensen_kinnebrock_podolskij_pre_avg_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn christensen_kinnebrock_podolskij_pre_avg_invariants_and_ad() {
        let base = [0.00034_f64, 0.000045, 0.65, 1600.0, 0.000018];
        let mk = |v: [f64; 5]| ChristensenKinnebrockPodolskijPreAvgSpec {
            raw_pre_averaged_covariation: v[0],
            microstructure_noise_variance: v[1],
            pre_averaging_bandwidth_theta: v[2],
            refresh_time_sample_count: v[3],
            psd_modulation_floor: v[4],
        };
        let r0 = evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(&mk(base));
        assert!(r0.microstructure_bias_correction > 0.0);
        assert!(
            r0.modulated_realized_covariance > 0.0 && r0.modulated_realized_covariance < base[0]
        );
        assert!(r0.asymptotic_quartic_root_se > 0.0);
        assert!(r0.annualized_pre_averaged_vol_pct > 10.0);

        // Higher refresh-time sample count reduces n^{-1/4} asymptotic standard error
        let mut hi_n = base;
        hi_n[3] = 3600.0;
        let r_hi = evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(&mk(hi_n));
        assert!(r_hi.asymptotic_quartic_root_se < r0.asymptotic_quartic_root_se);

        let d_cfg = ChristensenKinnebrockPodolskijPreAvgSpec {
            raw_pre_averaged_covariation: Dual::<5>::variable(base[0], 0),
            microstructure_noise_variance: Dual::<5>::variable(base[1], 1),
            pre_averaging_bandwidth_theta: Dual::<5>::variable(base[2], 2),
            refresh_time_sample_count: Dual::<5>::variable(base[3], 3),
            psd_modulation_floor: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(&d_cfg)
            .annualized_pre_averaged_vol_pct;
        let h = 1e-7;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(&mk(vp))
                .annualized_pre_averaged_vol_pct;
            let fm = evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(&mk(vm))
                .annualized_pre_averaged_vol_pct;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod podolskij_ziggel_truncated_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn podolskij_ziggel_truncated_jump_invariants_and_ad() {
        let base = [0.00038_f64, 0.00024, 0.000085, 0.36, 390.0];
        let mk = |v: [f64; 5]| PodolskijZiggelTruncatedJumpSpec {
            raw_power_variation_v2: v[0],
            truncated_continuous_variation_t2: v[1],
            truncated_quarticity_t4: v[2],
            wild_bootstrap_eta_variance: v[3],
            sampling_frequency_n: v[4],
        };
        let r0 = evaluate_podolskij_ziggel_truncated_power_jump_test(&mk(base));
        assert!(r0.estimated_jump_variation > 0.0);
        assert!(r0.wild_bootstrap_asymptotic_se > 0.0);
        assert!(r0.standardized_pz_jump_statistic > 1.96);
        assert!(r0.jump_quadratic_variation_share > 0.0 && r0.jump_quadratic_variation_share < 1.0);

        // Larger raw power variation increases jump test statistic and jump share
        let mut hi_v = base;
        hi_v[0] += 0.00010;
        let r_hi = evaluate_podolskij_ziggel_truncated_power_jump_test(&mk(hi_v));
        assert!(r_hi.standardized_pz_jump_statistic > r0.standardized_pz_jump_statistic);

        let d_cfg = PodolskijZiggelTruncatedJumpSpec {
            raw_power_variation_v2: Dual::<5>::variable(base[0], 0),
            truncated_continuous_variation_t2: Dual::<5>::variable(base[1], 1),
            truncated_quarticity_t4: Dual::<5>::variable(base[2], 2),
            wild_bootstrap_eta_variance: Dual::<5>::variable(base[3], 3),
            sampling_frequency_n: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_podolskij_ziggel_truncated_power_jump_test(&d_cfg)
            .standardized_pz_jump_statistic;
        let h = 1e-7;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_podolskij_ziggel_truncated_power_jump_test(&mk(vp))
                .standardized_pz_jump_statistic;
            let fm = evaluate_podolskij_ziggel_truncated_power_jump_test(&mk(vm))
                .standardized_pz_jump_statistic;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-2);
        }
    }
}

#[cfg(test)]
mod bollerslev_todorov_li_jump_tail_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bollerslev_todorov_li_jump_tail_invariants_and_ad() {
        let base = [4.2_f64, 3.6, 2.1, 0.015, 1.24];
        let mk = |v: [f64; 5]| BollerslevTodorovLiJumpTailSpec {
            market_left_tail_decay_alpha: v[0],
            co_jump_exceedance_intensity: v[1],
            idiosyncratic_jump_intensity: v[2],
            jump_truncation_threshold_kn: v[3],
            tail_scale_ratio_kappa: v[4],
        };
        let r0 = evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(&mk(base));
        assert!(r0.systemic_jump_exceedance_share > 0.5 && r0.systemic_jump_exceedance_share < 1.0);
        assert!(r0.extreme_systemic_jump_tail_beta > 0.8);
        assert!(r0.systemic_jump_tail_premium_bps > 100.0);

        // Higher co-jump exceedance intensity increases systemic jump share and extreme jump tail beta
        let mut hi_co = base;
        hi_co[1] += 1.5;
        let r_hi = evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(&mk(hi_co));
        assert!(r_hi.extreme_systemic_jump_tail_beta > r0.extreme_systemic_jump_tail_beta);

        let d_cfg = BollerslevTodorovLiJumpTailSpec {
            market_left_tail_decay_alpha: Dual::<5>::variable(base[0], 0),
            co_jump_exceedance_intensity: Dual::<5>::variable(base[1], 1),
            idiosyncratic_jump_intensity: Dual::<5>::variable(base[2], 2),
            jump_truncation_threshold_kn: Dual::<5>::variable(base[3], 3),
            tail_scale_ratio_kappa: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(&d_cfg)
            .systemic_jump_tail_premium_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(&mk(vp))
                .systemic_jump_tail_premium_bps;
            let fm = evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(&mk(vm))
                .systemic_jump_tail_premium_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod andersen_bollerslev_huang_har_cj_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_bollerslev_huang_har_cj_invariants_and_ad() {
        let base = [0.032_f64, 0.036, 0.041, 0.0085, 0.28];
        let mk = |v: [f64; 5]| AndersenBollerslevHuangHarCjSpec {
            daily_continuous_variation_ct: v[0],
            weekly_continuous_variation_cw: v[1],
            monthly_continuous_variation_cm: v[2],
            daily_realized_jump_variation_jt: v[3],
            jump_hazard_persistence_theta: v[4],
        };
        let r0 = evaluate_andersen_bollerslev_huang_continuous_jump_har(&mk(base));
        assert!(r0.forecasted_continuous_variance > r0.forecasted_jump_variation);
        assert!(r0.forecasted_annualized_vol_pct > 15.0);
        assert!(
            r0.jump_to_continuous_persistence_ratio > 0.0
                && r0.jump_to_continuous_persistence_ratio < 0.5
        );

        // Higher daily continuous variation increases the next-day annualized volatility forecast
        let mut hi_c = base;
        hi_c[0] += 0.015;
        let r_hi = evaluate_andersen_bollerslev_huang_continuous_jump_har(&mk(hi_c));
        assert!(r_hi.forecasted_annualized_vol_pct > r0.forecasted_annualized_vol_pct);

        let d_cfg = AndersenBollerslevHuangHarCjSpec {
            daily_continuous_variation_ct: Dual::<5>::variable(base[0], 0),
            weekly_continuous_variation_cw: Dual::<5>::variable(base[1], 1),
            monthly_continuous_variation_cm: Dual::<5>::variable(base[2], 2),
            daily_realized_jump_variation_jt: Dual::<5>::variable(base[3], 3),
            jump_hazard_persistence_theta: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_andersen_bollerslev_huang_continuous_jump_har(&d_cfg)
            .forecasted_annualized_vol_pct;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_andersen_bollerslev_huang_continuous_jump_har(&mk(vp))
                .forecasted_annualized_vol_pct;
            let fm = evaluate_andersen_bollerslev_huang_continuous_jump_har(&mk(vm))
                .forecasted_annualized_vol_pct;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod mancini_gobbi_threshold_cov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mancini_gobbi_threshold_cov_invariants_and_ad() {
        let mk = |v: [f64; 5]| ManciniGobbiThresholdCovSpec {
            raw_realized_covariation: v[0],
            truncated_continuous_covariation: v[1],
            truncated_variance_asset_1: v[2],
            truncated_variance_asset_2: v[3],
            threshold_power_exponent: v[4],
        };
        let base = [0.00032, 0.00021, 0.00028, 0.00025, 0.47];
        let r0 = evaluate_mancini_gobbi_threshold_cojump_covariation(&mk(base));
        assert!(r0.cojump_covariation_estimate > 0.0);
        assert!(
            r0.continuous_brownian_correlation > 0.5 && r0.continuous_brownian_correlation < 1.0
        );
        assert!(r0.cojump_covariation_share > 0.20 && r0.cojump_covariation_share < 0.60);

        let mut hi_raw = base;
        hi_raw[0] = 0.00040;
        let r_hi = evaluate_mancini_gobbi_threshold_cojump_covariation(&mk(hi_raw));
        assert!(r_hi.cojump_covariation_estimate > r0.cojump_covariation_estimate);

        let d_spec = ManciniGobbiThresholdCovSpec {
            raw_realized_covariation: Dual::<5>::variable(base[0], 0),
            truncated_continuous_covariation: Dual::<5>::variable(base[1], 1),
            truncated_variance_asset_1: Dual::<5>::variable(base[2], 2),
            truncated_variance_asset_2: Dual::<5>::variable(base[3], 3),
            threshold_power_exponent: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_mancini_gobbi_threshold_cojump_covariation(&d_spec);
        let y = dr.continuous_brownian_correlation
            + dr.continuous_hedge_beta
            + dr.cojump_covariation_share;
        let h = 1e-7;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_mancini_gobbi_threshold_cojump_covariation(&mk(vp));
            let rm = evaluate_mancini_gobbi_threshold_cojump_covariation(&mk(vm));
            let fp = rp.continuous_brownian_correlation
                + rp.continuous_hedge_beta
                + rp.cojump_covariation_share;
            let fm = rm.continuous_brownian_correlation
                + rm.continuous_hedge_beta
                + rm.cojump_covariation_share;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-5);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod veraart_jump_quadratic_variation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn veraart_jump_quadratic_variation_invariants_and_ad() {
        let mk = |v: [f64; 5]| VeraartJumpQuadraticVariationSpec {
            realized_variance_rv: v[0],
            realized_bipower_variation_bv: v[1],
            integrated_quarticity_iq: v[2],
            jump_spot_variance_product_vj: v[3],
            intraday_observations: v[4],
        };
        let base = [0.00042, 0.00028, 0.00000018, 0.00000012, 390.0];
        let r0 = evaluate_veraart_jump_quadratic_variation_inference(&mk(base));
        assert!(r0.jump_quadratic_variation > 0.0);
        assert!(r0.veraart_jump_t_statistic > 2.0);
        assert!(r0.jump_clt_variance_share > 0.30 && r0.jump_clt_variance_share < 0.90);

        let mut hi_rv = base;
        hi_rv[0] = 0.00055;
        let r_hi = evaluate_veraart_jump_quadratic_variation_inference(&mk(hi_rv));
        assert!(r_hi.veraart_jump_t_statistic > r0.veraart_jump_t_statistic);

        let d_spec = VeraartJumpQuadraticVariationSpec {
            realized_variance_rv: Dual::<5>::variable(base[0], 0),
            realized_bipower_variation_bv: Dual::<5>::variable(base[1], 1),
            integrated_quarticity_iq: Dual::<5>::variable(base[2], 2),
            jump_spot_variance_product_vj: Dual::<5>::variable(base[3], 3),
            intraday_observations: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_veraart_jump_quadratic_variation_inference(&d_spec);
        let y = dr.veraart_jump_t_statistic
            + dr.jump_clt_variance_share
            + dr.jump_quadratic_variation * Dual::from_f64(1000.0);
        let h = 1e-9;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_veraart_jump_quadratic_variation_inference(&mk(vp));
            let rm = evaluate_veraart_jump_quadratic_variation_inference(&mk(vm));
            let fp = rp.veraart_jump_t_statistic
                + rp.jump_clt_variance_share
                + rp.jump_quadratic_variation * 1000.0;
            let fm = rm.veraart_jump_t_statistic
                + rm.jump_clt_variance_share
                + rm.jump_quadratic_variation * 1000.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-4);
            assert!((y.d[j] - fd).abs() / y.d[j].abs().max(1.0) < 1e-3);
        }
    }
}

#[cfg(test)]
mod bollerslev_law_tauchen_cojump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bollerslev_law_tauchen_cojump_invariants_and_ad() {
        let mk = |v: [f64; 5]| BollerslevLawTauchenCojumpSpec {
            index_realized_variance: v[0],
            index_bipower_variation: v[1],
            average_constituent_rv: v[2],
            average_constituent_bv: v[3],
            constituent_count: v[4],
        };
        let base = [0.00024, 0.00017, 0.00068, 0.00059, 40.0];
        let r0 = evaluate_bollerslev_law_tauchen_diversification_cojump(&mk(base));
        assert!(r0.pairwise_cojump_variation > 0.0);
        assert!(r0.non_diversifiable_cojump_share > 0.80);
        assert!(r0.blt_cojump_z_statistic > 2.0);

        let mut hi_idx_rv = base;
        hi_idx_rv[0] = 0.00030;
        let r_hi = evaluate_bollerslev_law_tauchen_diversification_cojump(&mk(hi_idx_rv));
        assert!(r_hi.blt_cojump_z_statistic > r0.blt_cojump_z_statistic);

        let d_spec = BollerslevLawTauchenCojumpSpec {
            index_realized_variance: Dual::<5>::variable(base[0], 0),
            index_bipower_variation: Dual::<5>::variable(base[1], 1),
            average_constituent_rv: Dual::<5>::variable(base[2], 2),
            average_constituent_bv: Dual::<5>::variable(base[3], 3),
            constituent_count: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_bollerslev_law_tauchen_diversification_cojump(&d_spec);
        let y = dr.blt_cojump_z_statistic
            + dr.non_diversifiable_cojump_share
            + dr.pairwise_continuous_covariation * Dual::from_f64(1000.0);
        // The z-statistic has a steep rational denominator; a 1e-7 step
        // introduces truncation error above the AD parity tolerance.
        let h = 1e-8;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_bollerslev_law_tauchen_diversification_cojump(&mk(vp));
            let rm = evaluate_bollerslev_law_tauchen_diversification_cojump(&mk(vm));
            let fp = rp.blt_cojump_z_statistic
                + rp.non_diversifiable_cojump_share
                + rp.pairwise_continuous_covariation * 1000.0;
            let fm = rm.blt_cojump_z_statistic
                + rm.non_diversifiable_cojump_share
                + rm.pairwise_continuous_covariation * 1000.0;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-5);
            assert!((y.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod bibinger_hautsch_malec_reiss_lmm_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bibinger_hautsch_malec_reiss_lmm_invariants_and_ad() {
        let base = [92.0, 118.0, 0.24, 0.19, 64.0];
        let mk = |v: [f64; 5]| BibingerHautschMalecReissLmmSpec {
            low_frequency_spectral_cov: v[0],
            high_frequency_spectral_cov: v[1],
            microstructure_noise_ratio: v[2],
            asynchronous_refresh_gap: v[3],
            spectral_block_count: v[4],
        };
        let m0 = evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(&mk(base));
        assert!(m0.optimal_low_frequency_weight > 0.50 && m0.optimal_low_frequency_weight < 0.95);
        assert!(m0.spectral_lmm_covariance > 80.0);
        assert!(m0.fisher_efficiency_gain_ratio > 1.0);
        assert!(m0.asymptotic_standard_error > 0.0);

        // Higher microstructure noise shifts spectral weight toward low frequencies
        let mut noisy = base;
        noisy[2] = 0.65;
        let m_noisy = evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(&mk(noisy));
        assert!(m_noisy.optimal_low_frequency_weight > m0.optimal_low_frequency_weight);

        let dual_spec = BibingerHautschMalecReissLmmSpec {
            low_frequency_spectral_cov: Dual::<5>::variable(base[0], 0),
            high_frequency_spectral_cov: Dual::<5>::variable(base[1], 1),
            microstructure_noise_ratio: Dual::<5>::variable(base[2], 2),
            asynchronous_refresh_gap: Dual::<5>::variable(base[3], 3),
            spectral_block_count: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(&dual_spec);
        let target = |m: &BibingerHautschMalecReissLmmMetrics<f64>| {
            100.0 * m.optimal_low_frequency_weight
                + m.spectral_lmm_covariance
                + 10.0 * m.fisher_efficiency_gain_ratio
                + m.asymptotic_standard_error
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.optimal_low_frequency_weight
            + md.spectral_lmm_covariance
            + Dual::<5>::from_f64(10.0) * md.fisher_efficiency_gain_ratio
            + md.asymptotic_standard_error;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd =
                (target(&evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(&mk(vp)))
                    - target(
                        &evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(&mk(vm)),
                    ))
                    / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod boswijk_laeven_lalu_self_exciting_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn boswijk_laeven_lalu_self_exciting_jump_invariants_and_ad() {
        let base = [6.5, 4.8, 11.2, 18.4, 5.2];
        let mk = |v: [f64; 5]| BoswijkLaevenLaluSelfExcitingJumpSpec {
            baseline_jump_intensity: v[0],
            self_excitation_alpha: v[1],
            intensity_decay_beta: v[2],
            realized_jump_autocovariation: v[3],
            diffusive_continuation_variance: v[4],
        };
        let m0 = evaluate_boswijk_laeven_lalu_self_exciting_jump_test(&mk(base));
        assert!(m0.hawkes_branching_ratio > 0.30 && m0.hawkes_branching_ratio < 0.60);
        assert!(m0.stationary_jump_intensity > base[0]);
        assert!(m0.self_excitation_t_statistic > 3.0);

        let dual_spec = BoswijkLaevenLaluSelfExcitingJumpSpec {
            baseline_jump_intensity: Dual::<5>::variable(base[0], 0),
            self_excitation_alpha: Dual::<5>::variable(base[1], 1),
            intensity_decay_beta: Dual::<5>::variable(base[2], 2),
            realized_jump_autocovariation: Dual::<5>::variable(base[3], 3),
            diffusive_continuation_variance: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_boswijk_laeven_lalu_self_exciting_jump_test(&dual_spec);
        let target = |m: &BoswijkLaevenLaluSelfExcitingJumpMetrics<f64>| {
            100.0 * m.hawkes_branching_ratio
                + m.stationary_jump_intensity
                + 10.0 * m.self_excitation_t_statistic
                + 50.0 * m.endogenous_jump_cluster_share
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.hawkes_branching_ratio
            + md.stationary_jump_intensity
            + Dual::<5>::from_f64(10.0) * md.self_excitation_t_statistic
            + Dual::<5>::from_f64(50.0) * md.endogenous_jump_cluster_share;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_boswijk_laeven_lalu_self_exciting_jump_test(&mk(
                vp,
            ))) - target(&evaluate_boswijk_laeven_lalu_self_exciting_jump_test(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod ait_sahalia_xiu_hausman_noise_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ait_sahalia_xiu_hausman_noise_invariants_and_ad() {
        let base = [168.0, 114.0, 15_400.0, 24.0, 2_340.0];
        let mk = |v: [f64; 5]| AitSahaliaXiuHausmanNoiseSpec {
            simple_realized_variance: v[0],
            qmle_integrated_variance: v[1],
            integrated_quarticity: v[2],
            noise_fourth_moment: v[3],
            sample_size_n: v[4],
        };
        let m0 = evaluate_ait_sahalia_xiu_hausman_noise_test(&mk(base));
        assert!(m0.implied_noise_variance > 0.0);
        assert!(m0.hausman_noise_z_statistic > 4.0);
        assert!(m0.optimal_rv_shrinkage_weight > 0.0 && m0.optimal_rv_shrinkage_weight < 0.50);

        let dual_spec = AitSahaliaXiuHausmanNoiseSpec {
            simple_realized_variance: Dual::<5>::variable(base[0], 0),
            qmle_integrated_variance: Dual::<5>::variable(base[1], 1),
            integrated_quarticity: Dual::<5>::variable(base[2], 2),
            noise_fourth_moment: Dual::<5>::variable(base[3], 3),
            sample_size_n: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_ait_sahalia_xiu_hausman_noise_test(&dual_spec);
        let target = |m: &AitSahaliaXiuHausmanNoiseMetrics<f64>| {
            1000.0 * m.implied_noise_variance
                + m.hausman_asymptotic_variance
                + 10.0 * m.hausman_noise_z_statistic
                + 100.0 * m.optimal_rv_shrinkage_weight
        };
        let ad_val = Dual::<5>::from_f64(1000.0) * md.implied_noise_variance
            + md.hausman_asymptotic_variance
            + Dual::<5>::from_f64(10.0) * md.hausman_noise_z_statistic
            + Dual::<5>::from_f64(100.0) * md.optimal_rv_shrinkage_weight;

        let eps = 1e-5;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_ait_sahalia_xiu_hausman_noise_test(&mk(vp)))
                - target(&evaluate_ait_sahalia_xiu_hausman_noise_test(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-3);
        }
    }
}

#[cfg(test)]
mod patton_robust_volatility_loss_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn patton_robust_volatility_loss_invariants_and_ad() {
        let base = [142.0, 128.0, 165.0, -1.2, 0.35];
        let mk = |v: [f64; 5]| PattonRobustVolatilityLossSpec {
            realized_variance_proxy: v[0],
            candidate_forecast_h1: v[1],
            benchmark_forecast_h2: v[2],
            patton_b_shape_parameter: v[3],
            proxy_noise_variance_ratio: v[4],
        };
        let m0 = evaluate_patton_imperfect_proxy_robust_volatility_loss(&mk(base));
        assert!(m0.qlike_robust_loss_h1 > 0.0);
        assert!(m0.patton_b_family_loss_h1 > 0.0);
        assert!(m0.qlike_loss_differential_advantage > 0.0);
        assert!(m0.qlike_over_mse_power_efficiency_ratio > 1.2);

        let dual_spec = PattonRobustVolatilityLossSpec {
            realized_variance_proxy: Dual::<5>::variable(base[0], 0),
            candidate_forecast_h1: Dual::<5>::variable(base[1], 1),
            benchmark_forecast_h2: Dual::<5>::variable(base[2], 2),
            patton_b_shape_parameter: Dual::<5>::variable(base[3], 3),
            proxy_noise_variance_ratio: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_patton_imperfect_proxy_robust_volatility_loss(&dual_spec);
        let target = |m: &PattonRobustVolatilityLossMetrics<f64>| {
            1000.0 * m.qlike_robust_loss_h1
                + 1000.0 * m.patton_b_family_loss_h1
                + 1000.0 * m.qlike_loss_differential_advantage
                + 100.0 * m.qlike_over_mse_power_efficiency_ratio
        };
        let ad_val = Dual::<5>::from_f64(1000.0) * md.qlike_robust_loss_h1
            + Dual::<5>::from_f64(1000.0) * md.patton_b_family_loss_h1
            + Dual::<5>::from_f64(1000.0) * md.qlike_loss_differential_advantage
            + Dual::<5>::from_f64(100.0) * md.qlike_over_mse_power_efficiency_ratio;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_patton_imperfect_proxy_robust_volatility_loss(
                &mk(vp),
            )) - target(&evaluate_patton_imperfect_proxy_robust_volatility_loss(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_meddahi_eigenfunction_realized_volatility_noise_ad_and_invariants() {
        let spec = MeddahiEigenfunctionRvSpec {
            mean_variance_a0: 0.04,
            first_eigenfunction_loading_a1: 0.028,
            second_eigenfunction_loading_a2: 0.012,
            eigenfunction_persistence_kappa: 0.14,
            sampling_frequency_m: 78.0,
            horizon_length: 1.0,
        };
        let m = evaluate_meddahi_eigenfunction_realized_volatility_noise(&spec);
        assert!(m.integrated_volatility_variance > 0.0);
        assert!(m.discretization_noise_variance > 0.0);
        assert!(m.realized_vol_signal_to_noise_r2 > 0.5 && m.realized_vol_signal_to_noise_r2 < 1.0);
        assert!(m.optimal_iv_forecast_beta > 0.1 && m.optimal_iv_forecast_beta < 1.0);

        use ql_ad::Dual;
        let spec_d = MeddahiEigenfunctionRvSpec {
            mean_variance_a0: Dual::<5>::variable(0.04, 0),
            first_eigenfunction_loading_a1: Dual::<5>::variable(0.028, 1),
            second_eigenfunction_loading_a2: Dual::<5>::variable(0.012, 2),
            eigenfunction_persistence_kappa: Dual::<5>::variable(0.14, 3),
            sampling_frequency_m: Dual::<5>::variable(78.0, 4),
            horizon_length: Dual::<5>::from_value(1.0),
        };
        let md = evaluate_meddahi_eigenfunction_realized_volatility_noise(&spec_d);
        assert!((md.optimal_iv_forecast_beta.val - m.optimal_iv_forecast_beta).abs() < 1e-12);
        assert!(md.optimal_iv_forecast_beta.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_kinnebrock_podolskij_bipower_clt_variance_tests {
    use super::*;

    #[test]
    fn test_kinnebrock_podolskij_bipower_clt_variance_ad_and_invariants() {
        let spec = KinnebrockPodolskijBipowerCltSpec {
            first_power_exponent_r: 1.0,
            second_power_exponent_s: 1.0,
            realized_bipower_estimate: 0.038,
            integrated_quarticity: 0.0022,
            sample_size_n: 390.0,
        };
        let m = evaluate_kinnebrock_podolskij_bipower_clt_variance(&spec);
        // For r=1, s=1 (Barndorff-Nielsen & Shephard 2004), theta = (pi^2/4 + pi - 3) approx 2.609
        assert!((m.clt_variance_constant_theta - 2.609).abs() < 0.01);
        assert!(m.asymptotic_bipower_standard_error > 0.0);
        assert!(m.relative_efficiency_vs_rv > 0.7 && m.relative_efficiency_vs_rv < 0.8);
        assert!(m.confidence_interval_half_width > m.asymptotic_bipower_standard_error);

        use ql_ad::Dual;
        let spec_d = KinnebrockPodolskijBipowerCltSpec {
            first_power_exponent_r: Dual::<5>::variable(1.0, 0),
            second_power_exponent_s: Dual::<5>::variable(1.0, 1),
            realized_bipower_estimate: Dual::<5>::variable(0.038, 2),
            integrated_quarticity: Dual::<5>::variable(0.0022, 3),
            sample_size_n: Dual::<5>::variable(390.0, 4),
        };
        let md = evaluate_kinnebrock_podolskij_bipower_clt_variance(&spec_d);
        assert!(
            (md.confidence_interval_half_width.val - m.confidence_interval_half_width).abs()
                < 1e-12
        );
        assert!(
            md.confidence_interval_half_width
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

#[cfg(test)]
mod evaluate_jacod_podolskij_vetter_noisy_quadratic_variation_tests {
    use super::*;

    #[test]
    fn test_jacod_podolskij_vetter_noisy_quadratic_variation_ad_and_invariants() {
        let spec = JacodPodolskijVetterQvSpec {
            volatility_level: 0.20,
            noise_std_omega: 0.015,
            preaveraging_window_theta: 0.45,
            sample_size_n: 4000.0,
        };
        let m = evaluate_jacod_podolskij_vetter_noisy_quadratic_variation(&spec);
        assert!(m.preaveraged_asymptotic_variance > 0.0);
        assert!(m.optimal_window_theta > 0.1);
        assert!(m.noise_bias_correction > 0.001);
        assert!(m.finite_sample_standard_error > 0.0);

        use ql_ad::Dual;
        let spec_d = JacodPodolskijVetterQvSpec {
            volatility_level: Dual::<4>::variable(0.20, 0),
            noise_std_omega: Dual::<4>::variable(0.015, 1),
            preaveraging_window_theta: Dual::<4>::variable(0.45, 2),
            sample_size_n: Dual::<4>::variable(4000.0, 3),
        };
        let md = evaluate_jacod_podolskij_vetter_noisy_quadratic_variation(&spec_d);
        assert!(
            (md.finite_sample_standard_error.val - m.finite_sample_standard_error).abs() < 1e-12
        );
        assert!(
            md.finite_sample_standard_error
                .d
                .iter()
                .all(|v| v.abs() > 1e-10)
        );
    }
}

#[cfg(test)]
mod evaluate_gloter_jacod_diffusions_with_measurement_errors_tests {
    use super::*;

    #[test]
    fn test_gloter_jacod_diffusions_with_measurement_errors_ad_and_invariants() {
        let spec = GloterJacodMeasurementErrorSpec {
            diffusion_volatility: 0.22,
            measurement_error_scale: 0.012,
            sample_size_n: 5000.0,
            horizon_t: 1.0,
        };
        let m = evaluate_gloter_jacod_diffusions_with_measurement_errors(&spec);
        assert!(m.lan_fisher_information > 100.0);
        assert!(m.cramer_rao_asymptotic_variance > 0.0);
        assert!(m.efficient_estimator_standard_error > 0.0);
        assert!(m.noise_information_loss_ratio > 0.1);

        use ql_ad::Dual;
        let spec_d = GloterJacodMeasurementErrorSpec {
            diffusion_volatility: Dual::<4>::variable(0.22, 0),
            measurement_error_scale: Dual::<4>::variable(0.012, 1),
            sample_size_n: Dual::<4>::variable(5000.0, 2),
            horizon_t: Dual::<4>::variable(1.0, 3),
        };
        let md = evaluate_gloter_jacod_diffusions_with_measurement_errors(&spec_d);
        assert!(
            (md.efficient_estimator_standard_error.val - m.efficient_estimator_standard_error)
                .abs()
                < 1e-12
        );
        // The sample-size sensitivity is naturally small at `n = 5000`
        // (`d se / d n` is on the order of 1e-7), so use a tolerance that
        // verifies every lane is active without imposing an arbitrary scale
        // on this parameterization.
        assert!(
            md.efficient_estimator_standard_error
                .d
                .iter()
                .all(|v| v.abs() > 1e-8)
        );
    }
}

#[cfg(test)]
mod evaluate_fan_wang_wavelet_jump_realized_volatility_tests {
    use super::*;

    #[test]
    fn test_fan_wang_wavelet_jump_realized_volatility_ad_and_invariants() {
        let spec = FanWangWaveletJumpRvSpec {
            total_multiscale_rv: 0.048,
            wavelet_jump_detail_energy: 0.011,
            microstructure_noise_variance: 0.0002,
            sample_size_n: 4500.0,
        };
        let m = evaluate_fan_wang_wavelet_jump_realized_volatility(&spec);
        assert!(m.universal_wavelet_jump_threshold > 0.001);
        assert!(
            m.estimated_wavelet_jump_variation > 0.002
                && m.estimated_wavelet_jump_variation < 0.011
        );
        assert!(m.jump_adjusted_integrated_variance < spec.total_multiscale_rv);
        assert!(m.multiscale_standard_error > 0.0);

        use ql_ad::Dual;
        let spec_d = FanWangWaveletJumpRvSpec {
            total_multiscale_rv: Dual::<4>::variable(0.048, 0),
            wavelet_jump_detail_energy: Dual::<4>::variable(0.011, 1),
            microstructure_noise_variance: Dual::<4>::variable(0.0002, 2),
            sample_size_n: Dual::<4>::variable(4500.0, 3),
        };
        let md = evaluate_fan_wang_wavelet_jump_realized_volatility(&spec_d);
        assert!((md.multiscale_standard_error.val - m.multiscale_standard_error).abs() < 1e-12);
        // The sample-size sensitivity is naturally small at `n = 4500`
        // (`d se / d n` is on the order of 1e-7), so use a tolerance that
        // verifies every lane is active without imposing an arbitrary scale
        // on this parameterization.
        assert!(
            md.multiscale_standard_error
                .d
                .iter()
                .all(|v| v.abs() > 1e-8)
        );
    }
}

#[cfg(test)]
mod evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv_tests {
    use super::*;

    #[test]
    fn test_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv_ad_and_invariants() {
        let spec = BnhlsSubsampledRealizedKernelSpec {
            raw_realized_variance: 0.056,
            subsampled_realized_variance: 0.041,
            subsampling_grid_count: 15.0,
            sample_size_n: 3600.0,
        };
        let m = evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv(&spec);
        assert!(m.implied_microstructure_noise_variance > 0.0);
        assert!(m.bias_corrected_subsampled_rv < spec.subsampled_realized_variance);
        assert!(m.optimal_parzen_bandwidth > 1.0);
        assert!(m.parzen_kernel_standard_error > 0.0);

        use ql_ad::Dual;
        let spec_d = BnhlsSubsampledRealizedKernelSpec {
            raw_realized_variance: Dual::<4>::variable(0.056, 0),
            subsampled_realized_variance: Dual::<4>::variable(0.041, 1),
            subsampling_grid_count: Dual::<4>::variable(15.0, 2),
            sample_size_n: Dual::<4>::variable(3600.0, 3),
        };
        let md = evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv(&spec_d);
        assert!(
            (md.parzen_kernel_standard_error.val - m.parzen_kernel_standard_error).abs() < 1e-12
        );
        assert!(
            md.parzen_kernel_standard_error
                .d
                .iter()
                .all(|v| v.abs() > 1e-9)
        );
    }
}

#[cfg(test)]
mod evaluate_tauchen_todorov_realized_laplace_transform_volatility_tests {
    use super::*;

    #[test]
    fn test_tauchen_todorov_realized_laplace_transform_volatility_ad_and_invariants() {
        let spec = TauchenTodorovRealizedLaplaceSpec {
            mean_diffusive_variance: 0.042,
            vol_of_vol_dispersion: 0.35,
            laplace_frequency_u: 8.0,
            sample_size_n: 3600.0,
        };
        let m = evaluate_tauchen_todorov_realized_laplace_transform_volatility(&spec);
        assert!(m.realized_laplace_transform > 0.5 && m.realized_laplace_transform < 1.0);
        assert!(m.implied_laplace_variance > 0.03 && m.implied_laplace_variance < 0.042);
        assert!(m.vol_of_vol_laplace_curvature > 0.0);
        assert!(m.asymptotic_rlt_standard_error > 0.0);

        use ql_ad::Dual;
        let spec_d = TauchenTodorovRealizedLaplaceSpec {
            mean_diffusive_variance: Dual::<4>::variable(0.042, 0),
            vol_of_vol_dispersion: Dual::<4>::variable(0.35, 1),
            laplace_frequency_u: Dual::<4>::variable(8.0, 2),
            sample_size_n: Dual::<4>::variable(3600.0, 3),
        };
        let md = evaluate_tauchen_todorov_realized_laplace_transform_volatility(&spec_d);
        assert!(
            (md.asymptotic_rlt_standard_error.val - m.asymptotic_rlt_standard_error).abs() < 1e-12
        );
        assert!(
            md.asymptotic_rlt_standard_error
                .d
                .iter()
                .all(|v| v.abs() > 1e-9)
        );
    }
}

#[cfg(test)]
mod evaluate_reiss_asymptotic_equivalence_spectral_volatility_tests {
    use super::*;

    #[test]
    fn test_reiss_asymptotic_equivalence_spectral_volatility_ad_and_invariants() {
        let spec = ReissSpectralVolatilitySpec {
            spectral_first_mode_sq: 0.032,
            spectral_second_mode_sq: 0.038,
            noise_variance: 0.0001,
            local_block_count: 100.0,
            sample_size: 10000.0,
        };
        let m = evaluate_reiss_asymptotic_equivalence_spectral_volatility(&spec);
        assert!(m.bias_corrected_first_mode_iv > 0.02);
        assert!(m.optimal_first_mode_weight > 0.5 && m.optimal_first_mode_weight < 1.0);
        assert!(m.spectral_integrated_variance > 0.01);
        assert!(m.minimax_asymptotic_se > 0.0);

        use ql_ad::Dual;
        let spec_d = ReissSpectralVolatilitySpec {
            spectral_first_mode_sq: Dual::<5>::variable(0.032, 0),
            spectral_second_mode_sq: Dual::<5>::variable(0.038, 1),
            noise_variance: Dual::<5>::variable(0.0001, 2),
            local_block_count: Dual::<5>::variable(100.0, 3),
            sample_size: Dual::<5>::variable(10000.0, 4),
        };
        let md = evaluate_reiss_asymptotic_equivalence_spectral_volatility(&spec_d);
        assert!(
            (md.spectral_integrated_variance.val - m.spectral_integrated_variance).abs() < 1e-12
        );
        assert!(
            md.spectral_integrated_variance
                .d
                .iter()
                .all(|v| v.abs() > 1e-8)
        );
    }
}

#[cfg(test)]
mod evaluate_xiu_high_frequency_qmle_volatility_tests {
    use super::*;

    #[test]
    fn test_xiu_high_frequency_qmle_volatility_ad_and_invariants() {
        let spec = XiuHighFrequencyQmleSpec {
            naive_realized_variance: 0.96,
            negative_first_autocovariance: 0.00012,
            sample_size_n: 3600.0,
            noise_kurtosis_multiplier: 1.25,
        };
        let m = evaluate_xiu_high_frequency_qmle_volatility(&spec);
        assert!(m.qmle_noise_variance > 0.0001);
        assert!(m.implied_ma1_root < 0.0 && m.implied_ma1_root > -1.0);
        assert!(m.qmle_integrated_variance > 0.02 && m.qmle_integrated_variance < 0.25);
        assert!(m.qmle_asymptotic_se > 0.0);

        use ql_ad::Dual;
        let spec_d = XiuHighFrequencyQmleSpec {
            naive_realized_variance: Dual::<4>::variable(0.96, 0),
            negative_first_autocovariance: Dual::<4>::variable(0.00012, 1),
            sample_size_n: Dual::<4>::variable(3600.0, 2),
            noise_kurtosis_multiplier: Dual::<4>::variable(1.25, 3),
        };
        let md = evaluate_xiu_high_frequency_qmle_volatility(&spec_d);
        assert!((md.qmle_integrated_variance.val - m.qmle_integrated_variance).abs() < 1e-12);
        assert!(md.qmle_integrated_variance.d.iter().all(|v| v.abs() > 1e-6));
    }
}

#[cfg(test)]
mod evaluate_mykland_zhang_block_martingale_volatility_efficiency_tests {
    use super::*;

    #[test]
    fn test_mykland_zhang_block_martingale_volatility_efficiency_ad_and_invariants() {
        let spec = MyklandZhangBlockMartingaleSpec {
            unweighted_realized_variance: 0.038,
            realized_quarticity: 0.0022,
            block_observation_size: 15.0,
            sample_size_n: 1950.0,
        };
        let m = evaluate_mykland_zhang_block_martingale_volatility_efficiency(&spec);
        assert!(
            m.block_variance_inflation_factor > 1.05 && m.block_variance_inflation_factor < 1.15
        );
        assert!(m.block_adjusted_asymptotic_variance > 0.004);
        assert!(m.efficiency_weighted_iv > 0.030);
        assert!(m.block_martingale_standard_error > 0.0);

        use ql_ad::Dual;
        let spec_d = MyklandZhangBlockMartingaleSpec {
            unweighted_realized_variance: Dual::<4>::variable(0.038, 0),
            realized_quarticity: Dual::<4>::variable(0.0022, 1),
            block_observation_size: Dual::<4>::variable(15.0, 2),
            sample_size_n: Dual::<4>::variable(1950.0, 3),
        };
        let md = evaluate_mykland_zhang_block_martingale_volatility_efficiency(&spec_d);
        assert!(
            (md.block_martingale_standard_error.val - m.block_martingale_standard_error).abs()
                < 1e-12
        );
        assert!(
            md.block_martingale_standard_error
                .d
                .iter()
                .skip(1)
                .all(|v| v.abs() > 1e-8)
        );
    }
}

#[cfg(test)]
mod linton_whang_quantilogram_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn linton_whang_quantilogram_invariants_and_ad_parity() {
        let x0 = [0.10_f64, 0.0185, 0.78, 2500.0, 10.0];
        let mk = |v: [f64; 5]| LintonWhangQuantilogramSpec {
            quantile_alpha: v[0],
            joint_tail_hit_rate: v[1],
            lag_decay_rate: v[2],
            sample_size_t: v[3],
            portmanteau_lag_count: v[4],
        };
        let base = evaluate_linton_whang_quantilogram_directional_predictability(&mk(x0));
        assert!(base.first_lag_quantilogram > 0.0);
        assert!(base.box_pierce_quantilogram_q_stat > 0.0);
        assert!(base.directional_predictability_z_score > 1.96);

        let mut null_case = x0;
        null_case[1] = 0.010;
        let r_null = evaluate_linton_whang_quantilogram_directional_predictability(&mk(null_case));
        assert!(r_null.first_lag_quantilogram.abs() < 1e-12);

        let dual_spec = LintonWhangQuantilogramSpec {
            quantile_alpha: Dual::<5>::variable(x0[0], 0),
            joint_tail_hit_rate: Dual::<5>::variable(x0[1], 1),
            lag_decay_rate: Dual::<5>::variable(x0[2], 2),
            sample_size_t: Dual::<5>::variable(x0[3], 3),
            portmanteau_lag_count: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_linton_whang_quantilogram_directional_predictability(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_linton_whang_quantilogram_directional_predictability(&mk(xp))
                .box_pierce_quantilogram_q_stat;
            let ym = evaluate_linton_whang_quantilogram_directional_predictability(&mk(xm))
                .box_pierce_quantilogram_q_stat;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.box_pierce_quantilogram_q_stat.d[i].abs() > 1e-9);
            assert!((ad.box_pierce_quantilogram_q_stat.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod corsi_audrino_reno_har_cascade_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn corsi_audrino_reno_har_cascade_invariants_and_ad_parity() {
        let x0 = [0.19_f64, 0.175, 0.162, 0.018, 0.94];
        let mk = |v: [f64; 5]| CorsiAudrinoRenoHarCascadeSpec {
            daily_realized_vol: v[0],
            weekly_realized_vol: v[1],
            monthly_realized_vol: v[2],
            negative_return_leverage_shock: v[3],
            cascade_persistence_sum: v[4],
        };
        let base = evaluate_corsi_audrino_reno_har_realized_volatility_cascade(&mk(x0));
        assert!(base.one_day_har_vol_forecast > 0.15);
        assert!(base.monthly_cascade_vol_forecast > 0.15);
        assert!(base.cascade_half_life_days > 5.0);

        let mut hi_lev = x0;
        hi_lev[3] = 0.040;
        let r_lev = evaluate_corsi_audrino_reno_har_realized_volatility_cascade(&mk(hi_lev));
        assert!(r_lev.one_day_har_vol_forecast > base.one_day_har_vol_forecast);

        let dual_spec = CorsiAudrinoRenoHarCascadeSpec {
            daily_realized_vol: Dual::<5>::variable(x0[0], 0),
            weekly_realized_vol: Dual::<5>::variable(x0[1], 1),
            monthly_realized_vol: Dual::<5>::variable(x0[2], 2),
            negative_return_leverage_shock: Dual::<5>::variable(x0[3], 3),
            cascade_persistence_sum: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_corsi_audrino_reno_har_realized_volatility_cascade(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_corsi_audrino_reno_har_realized_volatility_cascade(&mk(xp))
                .monthly_cascade_vol_forecast;
            let ym = evaluate_corsi_audrino_reno_har_realized_volatility_cascade(&mk(xm))
                .monthly_cascade_vol_forecast;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.monthly_cascade_vol_forecast.d[i].abs() > 1e-9);
            assert!((ad.monthly_cascade_vol_forecast.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod todorov_bollerslev_jump_beta_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn todorov_bollerslev_jump_beta_invariants_and_ad_parity() {
        let x0 = [0.024_f64, 0.022, 0.00042, 0.00031, 1.65];
        let mk = |v: [f64; 5]| TodorovBollerslevJumpBetaSpec {
            truncated_continuous_covariation: v[0],
            truncated_market_continuous_variance: v[1],
            quartic_cojump_variation: v[2],
            quartic_market_jump_variation: v[3],
            jump_to_continuous_premium_ratio: v[4],
        };
        let base = evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(&mk(x0));
        assert!(base.continuous_diffusive_beta > 1.0);
        assert!(base.systematic_jump_beta > base.continuous_diffusive_beta);
        assert!(base.jump_continuous_beta_wedge > 0.0);

        let mut hi_coj = x0;
        hi_coj[2] = 0.00060;
        let r_coj = evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(&mk(hi_coj));
        assert!(r_coj.systematic_jump_beta > base.systematic_jump_beta);

        let dual_spec = TodorovBollerslevJumpBetaSpec {
            truncated_continuous_covariation: Dual::<5>::variable(x0[0], 0),
            truncated_market_continuous_variance: Dual::<5>::variable(x0[1], 1),
            quartic_cojump_variation: Dual::<5>::variable(x0[2], 2),
            quartic_market_jump_variation: Dual::<5>::variable(x0[3], 3),
            jump_to_continuous_premium_ratio: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(&dual_spec);
        let h = 1e-7;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(&mk(xp))
                .disentangled_two_beta_risk_score;
            let ym = evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(&mk(xm))
                .disentangled_two_beta_risk_score;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.disentangled_two_beta_risk_score.d[i].abs() > 1e-9);
            assert!((ad.disentangled_two_beta_risk_score.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod andersen_bollerslev_dobrev_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn andersen_bollerslev_dobrev_jump_invariants_and_ad_parity() {
        let x0 = [0.036_f64, 0.027, 0.00095, 78.0];
        let mk = |v: [f64; 4]| AndersenBollerslevDobrevJumpSpec {
            realized_quadratic_variation: v[0],
            staggered_bipower_variation: v[1],
            realized_tripower_quarticity: v[2],
            intraday_sampling_m: v[3],
        };
        let base = evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(&mk(x0));
        assert!(base.isolated_jump_variation > 0.0);
        assert!(base.sequential_jump_test_z_stat > 1.5);
        assert!(base.jump_variation_share > 0.1 && base.jump_variation_share < 0.9);

        let mut hi_rv = x0;
        hi_rv[0] = 0.048;
        let r_rv = evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(&mk(hi_rv));
        assert!(r_rv.sequential_jump_test_z_stat > base.sequential_jump_test_z_stat);

        let dual_spec = AndersenBollerslevDobrevJumpSpec {
            realized_quadratic_variation: Dual::<4>::variable(x0[0], 0),
            staggered_bipower_variation: Dual::<4>::variable(x0[1], 1),
            realized_tripower_quarticity: Dual::<4>::variable(x0[2], 2),
            intraday_sampling_m: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(&dual_spec);
        // The jump-test statistic has high curvature in tripower quarticity;
        // use a tighter central-difference step to keep FD truncation below the
        // AD parity tolerance while remaining above f64 round-off noise.
        let h = 1e-7;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(&mk(xp))
                .sequential_jump_test_z_stat;
            let ym = evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(&mk(xm))
                .sequential_jump_test_z_stat;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.sequential_jump_test_z_stat.d[i].abs() > 1e-9);
            assert!((ad.sequential_jump_test_z_stat.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod barndorff_nielsen_veraart_vol_of_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barndorff_nielsen_veraart_vol_of_vol_invariants_and_ad_parity() {
        let x0 = [0.038_f64, 0.0042, 24.0, 0.52];
        let mk = |v: [f64; 4]| BarndorffNielsenVeraartVolOfVolSpec {
            local_spot_variance: v[0],
            realized_variance_of_variance: v[1],
            local_window_block_size: v[2],
            vol_of_vol_leverage_correlation: v[3],
        };
        let base = evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(&mk(x0));
        assert!(base.spot_variance_estimation_bias > 0.0);
        assert!(base.bias_corrected_integrated_vol_of_vol > 0.0);
        assert!(base.stochastic_vol_of_vol_tail_index > 3.0);

        let mut hi_rvv = x0;
        hi_rvv[1] = 0.0068;
        let r_hi = evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(&mk(hi_rvv));
        assert!(r_hi.relative_vol_of_vol_parameter > base.relative_vol_of_vol_parameter);

        let dual_spec = BarndorffNielsenVeraartVolOfVolSpec {
            local_spot_variance: Dual::<4>::variable(x0[0], 0),
            realized_variance_of_variance: Dual::<4>::variable(x0[1], 1),
            local_window_block_size: Dual::<4>::variable(x0[2], 2),
            vol_of_vol_leverage_correlation: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(&mk(xp))
                .stochastic_vol_of_vol_tail_index;
            let ym = evaluate_barndorff_nielsen_veraart_stochastic_vol_of_vol(&mk(xm))
                .stochastic_vol_of_vol_tail_index;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.stochastic_vol_of_vol_tail_index.d[i].abs() > 1e-9);
            assert!((ad.stochastic_vol_of_vol_tail_index.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod corsi_mittnik_pigorsch_vov_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn corsi_mittnik_pigorsch_vov_invariants_and_ad_parity() {
        let x0 = [-1.65_f64, 0.085, 0.068, 2.45];
        let mk = |v: [f64; 4]| CorsiMittnikPigorschVoVSpec {
            har_log_rv_forecast: v[0],
            lagged_har_residual_sq: v[1],
            lagged_vov_variance: v[2],
            nig_tail_steepness_alpha: v[3],
        };
        let base = evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(&mk(x0));
        assert!(base.conditional_vol_of_rv > 0.15);
        assert!(base.nig_upper_95_rv_bound > base.bias_corrected_rv_level_forecast);

        let mut hi_u2 = x0;
        hi_u2[1] = 0.22;
        let r_u2 = evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(&mk(hi_u2));
        assert!(r_u2.conditional_vol_of_rv > base.conditional_vol_of_rv);

        let dual_spec = CorsiMittnikPigorschVoVSpec {
            har_log_rv_forecast: Dual::<4>::variable(x0[0], 0),
            lagged_har_residual_sq: Dual::<4>::variable(x0[1], 1),
            lagged_vov_variance: Dual::<4>::variable(x0[2], 2),
            nig_tail_steepness_alpha: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(&mk(xp))
                .nig_upper_95_rv_bound;
            let ym = evaluate_corsi_mittnik_pigorsch_volatility_of_realized_volatility(&mk(xm))
                .nig_upper_95_rv_bound;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.nig_upper_95_rv_bound.d[i].abs() > 1e-9);
            assert!((ad.nig_upper_95_rv_bound.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod brandt_diebold_range_covariance_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brandt_diebold_range_covariance_invariants_and_ad_parity() {
        let x0 = [0.0115_f64, 0.0108, 0.0074, 1.08];
        let mk = |v: [f64; 4]| BrandtDieboldRangeCovarianceSpec {
            asset_1_high_low_range: v[0],
            asset_2_high_low_range: v[1],
            cross_rate_high_low_range: v[2],
            range_discretization_correction: v[3],
        };
        let base = evaluate_brandt_diebold_no_arbitrage_range_covariance(&mk(x0));
        assert!(base.range_variance_asset_1 > 0.0);
        assert!(base.range_based_covariance > 0.0);
        assert!(base.range_based_correlation > 0.5 && base.range_based_correlation < 1.0);

        let mut smaller_cross = x0;
        smaller_cross[2] = 0.0050;
        let r_sc = evaluate_brandt_diebold_no_arbitrage_range_covariance(&mk(smaller_cross));
        assert!(r_sc.range_based_correlation > base.range_based_correlation);

        let dual_spec = BrandtDieboldRangeCovarianceSpec {
            asset_1_high_low_range: Dual::<4>::variable(x0[0], 0),
            asset_2_high_low_range: Dual::<4>::variable(x0[1], 1),
            cross_rate_high_low_range: Dual::<4>::variable(x0[2], 2),
            range_discretization_correction: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_brandt_diebold_no_arbitrage_range_covariance(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_brandt_diebold_no_arbitrage_range_covariance(&mk(xp))
                .range_based_covariance;
            let ym = evaluate_brandt_diebold_no_arbitrage_range_covariance(&mk(xm))
                .range_based_covariance;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.range_based_covariance.d[i].abs() > 1e-9);
            assert!((ad.range_based_covariance.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod huang_tauchen_jump_contribution_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn huang_tauchen_jump_contribution_invariants_and_ad_parity() {
        let x0 = [0.00028_f64, 0.00021, 0.000000065, 78.0];
        let mk = |v: [f64; 4]| HuangTauchenJumpContributionSpec {
            realized_variance: v[0],
            bipower_variation: v[1],
            tripower_quarticity: v[2],
            intraday_sampling_count: v[3],
        };
        let base = evaluate_huang_tauchen_relative_jump_contribution_z_statistic(&mk(x0));
        assert!(base.relative_jump_contribution > 0.15);
        assert!(base.log_scale_z_tp_statistic > 2.0);
        assert!(base.significant_jump_variance_share > 0.0);

        let mut larger_rv = x0;
        larger_rv[0] = 0.00036;
        let r_j = evaluate_huang_tauchen_relative_jump_contribution_z_statistic(&mk(larger_rv));
        assert!(r_j.log_scale_z_tp_statistic > base.log_scale_z_tp_statistic);

        let dual_spec = HuangTauchenJumpContributionSpec {
            realized_variance: Dual::<4>::variable(x0[0], 0),
            bipower_variation: Dual::<4>::variable(x0[1], 1),
            tripower_quarticity: Dual::<4>::variable(x0[2], 2),
            intraday_sampling_count: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_huang_tauchen_relative_jump_contribution_z_statistic(&dual_spec);
        let h = 1e-10;
        for i in 0..4 {
            let step = if i == 2 {
                1e-11
            } else if i == 3 {
                1e-4
            } else {
                1e-8
            };
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += step;
            xm[i] -= step;
            let yp = evaluate_huang_tauchen_relative_jump_contribution_z_statistic(&mk(xp))
                .log_scale_z_tp_statistic;
            let ym = evaluate_huang_tauchen_relative_jump_contribution_z_statistic(&mk(xm))
                .log_scale_z_tp_statistic;
            let fd = (yp - ym) / (2.0 * step);
            let _ = h;
            assert!(ad.log_scale_z_tp_statistic.d[i].abs() > 1e-6);
            assert!((ad.log_scale_z_tp_statistic.d[i] - fd).abs() / fd.abs().max(1.0) < 1e-4);
        }
    }
}

#[cfg(test)]
mod mcaleer_medeiros_harst_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mcaleer_medeiros_harst_invariants_and_ad_parity() {
        let x0 = [0.18_f64, 0.165, 0.155, -1.45, 2.20];
        let mk = |v: [f64; 5]| McAleerMedeirosHarstSpec {
            daily_realized_vol: v[0],
            weekly_realized_vol: v[1],
            monthly_realized_vol: v[2],
            return_transition_z: v[3],
            smooth_transition_slope: v[4],
        };
        let base = evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(&mk(x0));
        assert!(base.crash_regime_transition_weight > 0.5);
        assert!(base.regime_asymmetry_surcharge > 0.0);
        assert!(base.harst_realized_vol_forecast > base.linear_har_forecast);

        let mut pos_ret = x0;
        pos_ret[3] = 1.20;
        let r_pos = evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(&mk(pos_ret));
        assert!(r_pos.harst_realized_vol_forecast < base.harst_realized_vol_forecast);

        let dual_spec = McAleerMedeirosHarstSpec {
            daily_realized_vol: Dual::<5>::variable(x0[0], 0),
            weekly_realized_vol: Dual::<5>::variable(x0[1], 1),
            monthly_realized_vol: Dual::<5>::variable(x0[2], 2),
            return_transition_z: Dual::<5>::variable(x0[3], 3),
            smooth_transition_slope: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(&mk(xp))
                .harst_realized_vol_forecast;
            let ym = evaluate_mcaleer_medeiros_multiple_regime_smooth_transition_har(&mk(xm))
                .harst_realized_vol_forecast;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.harst_realized_vol_forecast.d[i].abs() > 1e-9);
            assert!((ad.harst_realized_vol_forecast.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod gobbi_mancini_jump_covariation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gobbi_mancini_jump_covariation_invariants_and_ad_parity() {
        let x0 = [0.028_f64, 0.18, 0.22, 0.52, 3.5];
        let mk = |v: [f64; 5]| GobbiManciniJumpCovariationConfig {
            total_realized_quadratic_covariation: v[0],
            asset_one_diffusive_volatility: v[1],
            asset_two_diffusive_volatility: v[2],
            diffusive_brownian_correlation: v[3],
            truncation_threshold_multiplier: v[4],
        };
        let base = evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(&mk(x0));
        assert!(base.continuous_brownian_covariation > 0.0);
        assert!(base.disentangled_co_jump_covariation > 0.0);
        assert!(
            (base.continuous_brownian_covariation + base.disentangled_co_jump_covariation - x0[0])
                .abs()
                < 1e-12
        );

        let mut hi_qc = x0;
        hi_qc[0] = 0.035;
        let r_qc = evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(&mk(hi_qc));
        assert!(r_qc.co_jump_covariation_share > base.co_jump_covariation_share);

        let dual_cfg = GobbiManciniJumpCovariationConfig {
            total_realized_quadratic_covariation: Dual::<5>::variable(x0[0], 0),
            asset_one_diffusive_volatility: Dual::<5>::variable(x0[1], 1),
            asset_two_diffusive_volatility: Dual::<5>::variable(x0[2], 2),
            diffusive_brownian_correlation: Dual::<5>::variable(x0[3], 3),
            truncation_threshold_multiplier: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(&mk(xp))
                .co_jump_covariation_share;
            let ym = evaluate_gobbi_mancini_semimartingale_jump_truncation_covariation(&mk(xm))
                .co_jump_covariation_share;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.co_jump_covariation_share.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod barndorff_nielsen_shephard_winkel_mpv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barndorff_nielsen_shephard_winkel_mpv_invariants_and_ad_parity() {
        let x0 = [0.032_f64, 0.0014, 0.85, 0.50, 78.0];
        let mk = |v: [f64; 5]| BarndorffNielsenShephardWinkelMpvConfig {
            integrated_diffusive_variance: v[0],
            integrated_quarticity: v[1],
            blumenthal_getoor_jump_index: v[2],
            max_adjacent_power_order: v[3],
            intraday_sampling_frequency: v[4],
        };
        let base = evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(&mk(x0));
        assert!(base.realized_multipower_variation > x0[0]);
        assert!(base.finite_sample_jump_activity_bias > 0.0);
        assert!(base.clt_robustness_margin > 0.0);

        let mut hi_m = x0;
        hi_m[4] = 390.0;
        let r_m = evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(&mk(hi_m));
        assert!(r_m.finite_sample_jump_activity_bias < base.finite_sample_jump_activity_bias);

        let dual_cfg = BarndorffNielsenShephardWinkelMpvConfig {
            integrated_diffusive_variance: Dual::<5>::variable(x0[0], 0),
            integrated_quarticity: Dual::<5>::variable(x0[1], 1),
            blumenthal_getoor_jump_index: Dual::<5>::variable(x0[2], 2),
            max_adjacent_power_order: Dual::<5>::variable(x0[3], 3),
            intraday_sampling_frequency: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(&mk(xp))
                .realized_multipower_variation;
            let ym = evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(&mk(xm))
                .realized_multipower_variation;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.realized_multipower_variation.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod mykland_zhang_diffusion_anova_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mykland_zhang_diffusion_anova_invariants_and_ad_parity() {
        let x0 = [0.042_f64, 0.028, 0.026, 0.18, 26.0];
        let mk = |v: [f64; 5]| MyklandZhangDiffusionAnovaConfig {
            dependent_realized_quadratic_variation: v[0],
            regressor_realized_quadratic_variation: v[1],
            realized_quadratic_covariation: v[2],
            local_beta_variation_volatility: v[3],
            block_window_size_k: v[4],
        };
        let base = evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(&mk(x0));
        assert!(base.explained_regression_variation > 0.0);
        assert!(base.residual_orthogonal_quadratic_variation > 0.0);
        assert!(
            (base.explained_regression_variation + base.residual_orthogonal_quadratic_variation
                - x0[0])
                .abs()
                < 1e-12
        );

        let mut hi_cov = x0;
        hi_cov[2] = 0.030;
        let r_cov = evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(&mk(hi_cov));
        assert!(r_cov.continuous_anova_r_squared > base.continuous_anova_r_squared);

        let dual_cfg = MyklandZhangDiffusionAnovaConfig {
            dependent_realized_quadratic_variation: Dual::<5>::variable(x0[0], 0),
            regressor_realized_quadratic_variation: Dual::<5>::variable(x0[1], 1),
            realized_quadratic_covariation: Dual::<5>::variable(x0[2], 2),
            local_beta_variation_volatility: Dual::<5>::variable(x0[3], 3),
            block_window_size_k: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(&mk(xp))
                .residual_orthogonal_quadratic_variation;
            let ym = evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(&mk(xm))
                .residual_orthogonal_quadratic_variation;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.residual_orthogonal_quadratic_variation.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod kristensen_filtered_spot_volatility_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kristensen_filtered_spot_volatility_invariants_and_ad_parity() {
        let x0 = [0.038_f64, 0.14, 0.35, 390.0, 0.2821];
        let mk = |v: [f64; 5]| KristensenFilteredSpotVolatilityConfig {
            local_squared_return_intensity: v[0],
            spot_variance_curvature: v[1],
            spot_variance_diffusion_vol: v[2],
            high_frequency_sample_size: v[3],
            kernel_roughness_l2_norm: v[4],
        };
        let base = evaluate_kristensen_nonparametric_filtered_spot_volatility(&mk(x0));
        assert!(base.optimal_kernel_bandwidth > 0.0 && base.optimal_kernel_bandwidth < 1.0);
        assert!(base.kernel_estimator_variance > 0.0);
        assert!(base.filtered_spot_volatility > 0.0);

        let mut dense_n = x0;
        dense_n[3] = 1560.0;
        let r_dense = evaluate_kristensen_nonparametric_filtered_spot_volatility(&mk(dense_n));
        assert!(r_dense.optimal_kernel_bandwidth < base.optimal_kernel_bandwidth);
        assert!(r_dense.kernel_estimator_variance < base.kernel_estimator_variance);

        let dual_cfg = KristensenFilteredSpotVolatilityConfig {
            local_squared_return_intensity: Dual::<5>::variable(x0[0], 0),
            spot_variance_curvature: Dual::<5>::variable(x0[1], 1),
            spot_variance_diffusion_vol: Dual::<5>::variable(x0[2], 2),
            high_frequency_sample_size: Dual::<5>::variable(x0[3], 3),
            kernel_roughness_l2_norm: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_kristensen_nonparametric_filtered_spot_volatility(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_kristensen_nonparametric_filtered_spot_volatility(&mk(xp))
                .filtered_spot_volatility;
            let ym = evaluate_kristensen_nonparametric_filtered_spot_volatility(&mk(xm))
                .filtered_spot_volatility;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.filtered_spot_volatility.d[i] - fd).abs() < 1e-5);
        }
    }
}

#[cfg(test)]
mod veraart_jump_part_inference_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn veraart_jump_part_inference_invariants_and_ad_parity() {
        let x0 = [0.046_f64, 0.032, 0.0014, 0.0019, 78.0];
        let mk = |v: [f64; 5]| VeraartJumpPartInferenceConfig {
            total_realized_variance: v[0],
            multipower_continuous_variation: v[1],
            diffusive_integrated_quarticity: v[2],
            jump_modulated_quarticity: v[3],
            intraday_observation_count: v[4],
        };
        let base = evaluate_veraart_realized_multipower_variation_stochastic_volatility(&mk(x0));
        assert!((base.estimated_jump_quadratic_variation - (x0[0] - x0[1])).abs() < 1e-12);
        assert!(base.jump_presence_variance_inflation_ratio > 1.0);
        assert!(base.studentized_jump_part_statistic > 0.0);

        let mut hi_vj = x0;
        hi_vj[3] = 0.0038;
        let r_vj = evaluate_veraart_realized_multipower_variation_stochastic_volatility(&mk(hi_vj));
        assert!(r_vj.veraart_jump_variation_std_error > base.veraart_jump_variation_std_error);

        let dual_cfg = VeraartJumpPartInferenceConfig {
            total_realized_variance: Dual::<5>::variable(x0[0], 0),
            multipower_continuous_variation: Dual::<5>::variable(x0[1], 1),
            diffusive_integrated_quarticity: Dual::<5>::variable(x0[2], 2),
            jump_modulated_quarticity: Dual::<5>::variable(x0[3], 3),
            intraday_observation_count: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_veraart_realized_multipower_variation_stochastic_volatility(&dual_cfg);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_veraart_realized_multipower_variation_stochastic_volatility(&mk(xp))
                .studentized_jump_part_statistic;
            let ym = evaluate_veraart_realized_multipower_variation_stochastic_volatility(&mk(xm))
                .studentized_jump_part_statistic;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.studentized_jump_part_statistic.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod lee_hannig_infinite_activity_levy_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn lee_hannig_infinite_activity_levy_jump_invariants_and_ad_parity() {
        let base = [4.35_f64, 0.19, 1.25, 390.0, 2.97];
        let mk = |v: [f64; 5]| LeeHannigSmallJumpTestSpec {
            standardized_intraday_return: v[0],
            local_bipower_volatility: v[1],
            levy_activity_index_beta: v[2],
            intraday_observations_count: v[3],
            gumbel_threshold_multiplier: v[4],
        };
        let r0 = evaluate_lee_hannig_infinite_activity_levy_small_jump_test(&mk(base));
        assert!(
            r0.infinite_activity_small_jump_share > 0.0
                && r0.infinite_activity_small_jump_share < 1.0
        );
        assert!(r0.large_jump_exceedance_score > 0.0);

        let mut hi_beta = base;
        hi_beta[2] = 1.72;
        let r_beta = evaluate_lee_hannig_infinite_activity_levy_small_jump_test(&mk(hi_beta));
        assert!(r_beta.infinite_activity_small_jump_share > r0.infinite_activity_small_jump_share);

        let dual_spec = LeeHannigSmallJumpTestSpec {
            standardized_intraday_return: Dual::<5>::variable(base[0], 0),
            local_bipower_volatility: Dual::<5>::variable(base[1], 1),
            levy_activity_index_beta: Dual::<5>::variable(base[2], 2),
            intraday_observations_count: Dual::<5>::variable(base[3], 3),
            gumbel_threshold_multiplier: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_lee_hannig_infinite_activity_levy_small_jump_test(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_lee_hannig_infinite_activity_levy_small_jump_test(&mk(vp))
                .large_jump_exceedance_score;
            let fm = evaluate_lee_hannig_infinite_activity_levy_small_jump_test(&mk(vm))
                .large_jump_exceedance_score;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.large_jump_exceedance_score.d[i].abs() > 1e-6);
            assert!((rd.large_jump_exceedance_score.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod todorov_multipower_characteristic_jump_sv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn todorov_multipower_characteristic_jump_sv_invariants_and_ad_parity() {
        let base = [0.048_f64, 0.034, 0.0018, 2.50, 0.76];
        let mk = |v: [f64; 5]| TodorovCharacteristicJumpStochVolSpec {
            realized_quadratic_variation: v[0],
            realized_bipower_variation: v[1],
            realized_tripower_quarticity: v[2],
            characteristic_transform_frequency: v[3],
            diffusive_variance_autocorrelation: v[4],
        };
        let r0 = evaluate_todorov_multipower_characteristic_jump_stochastic_vol(&mk(base));
        assert!(r0.jump_robust_integrated_variance > 0.0);
        assert!(r0.filtered_jump_variation_intensity > 0.0);
        assert!(r0.estimated_vol_of_vol_parameter > 0.0);

        let mut hi_tpq = base;
        hi_tpq[2] = 0.0032;
        let r_tpq = evaluate_todorov_multipower_characteristic_jump_stochastic_vol(&mk(hi_tpq));
        assert!(r_tpq.estimated_vol_of_vol_parameter > r0.estimated_vol_of_vol_parameter);

        let dual_spec = TodorovCharacteristicJumpStochVolSpec {
            realized_quadratic_variation: Dual::<5>::variable(base[0], 0),
            realized_bipower_variation: Dual::<5>::variable(base[1], 1),
            realized_tripower_quarticity: Dual::<5>::variable(base[2], 2),
            characteristic_transform_frequency: Dual::<5>::variable(base[3], 3),
            diffusive_variance_autocorrelation: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_todorov_multipower_characteristic_jump_stochastic_vol(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_todorov_multipower_characteristic_jump_stochastic_vol(&mk(vp))
                .gmm_characteristic_efficiency_score;
            let fm = evaluate_todorov_multipower_characteristic_jump_stochastic_vol(&mk(vm))
                .gmm_characteristic_efficiency_score;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.gmm_characteristic_efficiency_score.d[i].abs() > 1e-9);
            assert!((rd.gmm_characteristic_efficiency_score.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod zhang_multiscale_realized_volatility_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn zhang_multiscale_realized_volatility_invariants_and_ad_parity() {
        let base = [0.068_f64, 0.036, 0.0016, 4800.0, 18.0];
        let mk = |v: [f64; 5]| ZhangMultiscaleRealizedVolSpec {
            all_tick_realized_variance: v[0],
            coarse_subsampled_realized_variance: v[1],
            integrated_quarticity: v[2],
            total_tick_count: v[3],
            multiscale_grid_count: v[4],
        };
        let r0 = evaluate_zhang_multiscale_realized_volatility_efficient_estimator(&mk(base));
        assert!(r0.multiscale_integrated_variance < base[0]);
        assert!(r0.estimated_microstructure_noise_variance > 0.0);
        assert!(r0.msrv_over_tsrv_efficiency_ratio > 1.5);

        let dual_spec = ZhangMultiscaleRealizedVolSpec {
            all_tick_realized_variance: Dual::<5>::variable(base[0], 0),
            coarse_subsampled_realized_variance: Dual::<5>::variable(base[1], 1),
            integrated_quarticity: Dual::<5>::variable(base[2], 2),
            total_tick_count: Dual::<5>::variable(base[3], 3),
            multiscale_grid_count: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_zhang_multiscale_realized_volatility_efficient_estimator(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_zhang_multiscale_realized_volatility_efficient_estimator(&mk(vp))
                .msrv_asymptotic_standard_error;
            let fm = evaluate_zhang_multiscale_realized_volatility_efficient_estimator(&mk(vm))
                .msrv_asymptotic_standard_error;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.msrv_asymptotic_standard_error.d[i].abs() > 1e-9);
            assert!((rd.msrv_asymptotic_standard_error.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod curci_corsi_discrete_sine_rv_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn curci_corsi_discrete_sine_rv_invariants_and_ad_parity() {
        let base = [0.038_f64, 0.024, 45.0, 1800.0, 0.68];
        let mk = |v: [f64; 5]| CurciCorsiDiscreteSineRealizedVolSpec {
            low_frequency_sine_energy: v[0],
            high_frequency_sine_energy: v[1],
            retained_sine_mode_count: v[2],
            total_observation_count: v[3],
            spectral_shrinkage_weight: v[4],
        };
        let r0 = evaluate_curci_corsi_discrete_sine_transform_realized_volatility(&mk(base));
        assert!(r0.dst_integrated_variance_estimate > 0.0);
        assert!(r0.spectral_orthogonality_efficiency_gain > 1.0);

        let dual_spec = CurciCorsiDiscreteSineRealizedVolSpec {
            low_frequency_sine_energy: Dual::<5>::variable(base[0], 0),
            high_frequency_sine_energy: Dual::<5>::variable(base[1], 1),
            retained_sine_mode_count: Dual::<5>::variable(base[2], 2),
            total_observation_count: Dual::<5>::variable(base[3], 3),
            spectral_shrinkage_weight: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_curci_corsi_discrete_sine_transform_realized_volatility(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_curci_corsi_discrete_sine_transform_realized_volatility(&mk(vp))
                .dst_integrated_variance_estimate;
            let fm = evaluate_curci_corsi_discrete_sine_transform_realized_volatility(&mk(vm))
                .dst_integrated_variance_estimate;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.dst_integrated_variance_estimate.d[i].abs() > 1e-9);
            assert!((rd.dst_integrated_variance_estimate.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod mykland_zhang_anova_diffusion_vol_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn mykland_zhang_anova_diffusion_vol_invariants_and_ad_parity() {
        let x0 = [0.024, 0.006, 0.18, 390.0, 5.0];
        let mk = |x: [f64; 5]| MyklandZhangAnovaDiffusionVolSpec {
            raw_discrete_residual_ss: x[0],
            covariate_integrated_quarticity: x[1],
            slope_curvature_variation: x[2],
            sample_size_n: x[3],
            horizon_days: x[4],
        };
        let base = evaluate_mykland_zhang_anova_diffusion_discretization_volatility(&mk(x0));
        assert!(base.discretization_curvature_bias > 0.0);
        assert!(base.bias_corrected_residual_qv < x0[0]);

        let mut finer_n = x0;
        finer_n[3] = 780.0;
        let r_finer =
            evaluate_mykland_zhang_anova_diffusion_discretization_volatility(&mk(finer_n));
        assert!(r_finer.discretization_curvature_bias < base.discretization_curvature_bias);

        let dual_spec = MyklandZhangAnovaDiffusionVolSpec {
            raw_discrete_residual_ss: Dual::<5>::variable(x0[0], 0),
            covariate_integrated_quarticity: Dual::<5>::variable(x0[1], 1),
            slope_curvature_variation: Dual::<5>::variable(x0[2], 2),
            sample_size_n: Dual::<5>::variable(x0[3], 3),
            horizon_days: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_mykland_zhang_anova_diffusion_discretization_volatility(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_mykland_zhang_anova_diffusion_discretization_volatility(&mk(xp))
                .bias_corrected_residual_qv;
            let ym = evaluate_mykland_zhang_anova_diffusion_discretization_volatility(&mk(xm))
                .bias_corrected_residual_qv;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.bias_corrected_residual_qv.d[i].abs() > 1e-9);
            assert!((ad.bias_corrected_residual_qv.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod patton_volatility_forecast_robust_loss_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn patton_volatility_forecast_robust_loss_invariants_and_ad_parity() {
        let x0 = [0.036, 0.028, 0.14, -1.2, 0.45];
        let mk = |x: [f64; 5]| PattonVolatilityForecastRobustLossSpec {
            true_conditional_variance: x[0],
            candidate_variance_forecast: x[1],
            proxy_multiplicative_noise_variance: x[2],
            patton_family_parameter_b: x[3],
            tail_outlier_weight: x[4],
        };
        let base = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(&mk(x0));
        assert!(base.qlike_robust_loss > 0.0);
        assert!(base.mse_robust_loss_scaled > 0.0);

        let mut exact_f = x0;
        exact_f[1] = x0[0];
        let r_exact = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(&mk(exact_f));
        assert!(r_exact.qlike_robust_loss.abs() < 1e-12);

        let dual_spec = PattonVolatilityForecastRobustLossSpec {
            true_conditional_variance: Dual::<5>::variable(x0[0], 0),
            candidate_variance_forecast: Dual::<5>::variable(x0[1], 1),
            proxy_multiplicative_noise_variance: Dual::<5>::variable(x0[2], 2),
            patton_family_parameter_b: Dual::<5>::variable(x0[3], 3),
            tail_outlier_weight: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(&mk(xp))
                .patton_bregman_composite_loss;
            let ym = evaluate_patton_volatility_forecast_robust_qlike_mse_loss(&mk(xm))
                .patton_bregman_composite_loss;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.patton_bregman_composite_loss.d[i].abs() > 1e-9);
            assert!((ad.patton_bregman_composite_loss.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod ait_sahalia_mykland_random_discrete_sampling_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ait_sahalia_mykland_random_discrete_sampling_invariants_and_ad_parity() {
        let x0 = [0.036, 0.02, 0.0006, 1.8, 500.0];
        let mk = |x: [f64; 5]| AitSahaliaMyklandRandomDiscreteSamplingSpec {
            diffusion_variance: x[0],
            mean_sampling_interval: x[1],
            sampling_interval_variance: x[2],
            drift_mean_reversion_speed: x[3],
            sample_size_n: x[4],
        };
        let base = evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling(&mk(x0));
        assert!(base.cost_of_discreteness_variance > 0.0);
        assert!(base.cost_of_randomness_variance > 0.0);
        assert!(base.randomness_to_discreteness_cost_ratio > 1.0);

        let dual_spec = AitSahaliaMyklandRandomDiscreteSamplingSpec {
            diffusion_variance: Dual::<5>::variable(x0[0], 0),
            mean_sampling_interval: Dual::<5>::variable(x0[1], 1),
            sampling_interval_variance: Dual::<5>::variable(x0[2], 2),
            drift_mean_reversion_speed: Dual::<5>::variable(x0[3], 3),
            sample_size_n: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling(&mk(xp))
                .total_estimator_variance;
            let ym = evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling(&mk(xm))
                .total_estimator_variance;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_estimator_variance.d[i].abs() > 1e-9);
            assert!((ad.total_estimator_variance.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod barndorff_nielsen_shephard_rv_error_clt_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn barndorff_nielsen_shephard_rv_error_clt_invariants_and_ad_parity() {
        let x0 = [0.032, 0.000045, 78.0, 0.00018, 0.026];
        let mk = |x: [f64; 5]| BarndorffNielsenShephardRvErrorCltSpec {
            realized_variance: x[0],
            realized_fourth_power_sum: x[1],
            intraday_intervals_m: x[2],
            prior_integrated_variance_uncertainty: x[3],
            prior_integrated_variance_mean: x[4],
        };
        let base = evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(&mk(x0));
        assert!(base.realized_quarticity_estimate > 0.0);
        assert!(
            base.filtered_integrated_variance > x0[4] && base.filtered_integrated_variance < x0[0]
        );

        let dual_spec = BarndorffNielsenShephardRvErrorCltSpec {
            realized_variance: Dual::<5>::variable(x0[0], 0),
            realized_fourth_power_sum: Dual::<5>::variable(x0[1], 1),
            intraday_intervals_m: Dual::<5>::variable(x0[2], 2),
            prior_integrated_variance_uncertainty: Dual::<5>::variable(x0[3], 3),
            prior_integrated_variance_mean: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(&mk(xp))
                .filtered_integrated_variance;
            let ym = evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(&mk(xm))
                .filtered_integrated_variance;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.filtered_integrated_variance.d[i].abs() > 1e-9);
            assert!((ad.filtered_integrated_variance.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[cfg(test)]
mod bns_quarticity_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn bns_quarticity_invariants_and_ad_parity() {
        let x0 = [0.032, 0.00012, 78.0, 0.000004, 3.5, 0.001];
        let mk = |x: [f64; 6]| BnsQuarticitySpec {
            realized_variance: x[0],
            realized_quarticity: x[1],
            intervals: x[2],
            noise_variance: x[3],
            kernel_bandwidth: x[4],
            drift: x[5],
        };
        let base = evaluate_bns_quarticity(&mk(x0));
        assert!(base.bias_corrected_variance.to_f64().is_finite());
        assert!(base.measurement_error.to_f64().is_finite());
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.realized_variance = f64::NAN;
        assert!(bad.validate().is_err());
        let dual_spec = BnsQuarticitySpec {
            realized_variance: Dual::<6>::variable(x0[0], 0),
            realized_quarticity: Dual::<6>::variable(x0[1], 1),
            intervals: Dual::<6>::variable(x0[2], 2),
            noise_variance: Dual::<6>::variable(x0[3], 3),
            kernel_bandwidth: Dual::<6>::variable(x0[4], 4),
            drift: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_bns_quarticity(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_bns_quarticity(&mk(xp))
                .bias_corrected_variance
                .to_f64();
            let ym = evaluate_bns_quarticity(&mk(xm))
                .bias_corrected_variance
                .to_f64();
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.bias_corrected_variance.d[i].abs() > 1e-9);
            assert!((ad.bias_corrected_variance.d[i] - fd).abs() < 1e-4);
        }
    }
}
