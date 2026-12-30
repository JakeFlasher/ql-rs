use ql_ad::{Dual2, Real};
use ql_dml::*;

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-12 * expected.abs(),
        "got {actual:e}, expected {expected:e}"
    );
}

#[test]
fn xiu_recovers_the_signed_ma1_covariance_and_boundary_limits() {
    // At unit horizon, level noise a² gives diagonal IV/n + 2a²
    // and off-diagonal -a² in the observed return covariance.
    for (iv, n, noise) in [
        (0.096_f64, 3600., 0.00012),
        (0.04, 1000., 1e-7),
        (3e-8, 1200., 1e-10),
        (0.04, 1000., 0.),
        (0., 3600., 0.00012),
    ] {
        let rv = iv + 2. * n * noise;
        for kurtosis in [1., 1.25, 4.] {
            let m = evaluate_xiu_high_frequency_qmle_volatility(&XiuHighFrequencyQmleSpec {
                naive_realized_variance: rv,
                negative_first_autocovariance: -noise,
                sample_size_n: n,
                noise_kurtosis_multiplier: kurtosis,
            });
            near(m.qmle_noise_variance, noise);
            near(m.qmle_integrated_variance, iv);
            let theta = m.implied_ma1_root;
            if iv == 0. {
                assert_eq!(theta, -1.);
            } else {
                assert!(theta > -1. && theta <= 0.);
            }
            near(theta / (1. + theta * theta), -n * noise / rv);
            near(
                m.qmle_asymptotic_se,
                (8. * noise.sqrt() * iv.powf(1.5) / n.sqrt()).sqrt(),
            );
        }
    }
}

#[test]
fn xiu_autocovariance_risk_matches_the_ma1_identity() {
    type D = Dual2<1>;
    let m = evaluate_xiu_high_frequency_qmle_volatility(&XiuHighFrequencyQmleSpec {
        naive_realized_variance: D::from_value(0.96),
        negative_first_autocovariance: D::variable(-0.00012, 0),
        sample_size_n: D::from_value(3600.),
        noise_kurtosis_multiplier: D::from_value(1.25),
    });
    near(m.qmle_integrated_variance.d1[0], 7200.);
    let theta = m.implied_ma1_root;
    let rho = theta / (D::one() + theta * theta);
    near(rho.d1[0], 3600. / 0.96);
    assert!(rho.d2[0][0].abs() < 1e-6);
}

#[test]
fn two_scale_reports_recover_a_common_signal_across_units_and_grids() {
    for (n, k, iv, noise) in [
        (600_f64, 20., 4e-4, 2e-7),
        (150., 30., 4e-4, 2e-7),
        (5200., 58., 3e-8, 1e-12),
        (4800., 30., 2e-4, 0.),
    ] {
        let nbar = (n - k + 1.) / k;
        let fast = iv + 2. * n * noise;
        let slow = iv + 2. * nbar * noise;
        for iq in [iv * iv, 16. * iv * iv] {
            let a = evaluate_ait_sahalia_mykland_zhang_two_scales_rv(
                &AitSahaliaMyklandZhangTwoScalesRvSpec {
                    full_grid_realized_variance_rv_all: fast,
                    subsampled_average_rv_avg: slow,
                    total_intraday_ticks_n: n,
                    subsampling_grids_k: k,
                    integrated_quarticity_iq: iq,
                },
            );
            let z = evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(
                &ZhangMyklandAitSahaliaTwoScalesRvSpec {
                    subsampled_average_rv: slow,
                    all_tick_fast_rv: fast,
                    total_tick_count: n,
                    subsampling_grid_count: k,
                    integrated_quarticity: iq,
                },
            );
            near(a.microstructure_noise_variance, noise);
            near(
                a.optimal_subsampling_grids_k_star,
                (12. * noise * noise * n * n / iq).cbrt(),
            );
            near(z.average_grid_sample_size, nbar);
            near(z.adjusted_tsrv_variance, iv);
            assert_eq!(a.bias_adjusted_two_scales_rv, z.adjusted_tsrv_variance);
            near(z.annualized_tsrv_volatility, (252. * iv).sqrt());
            assert_eq!(a.annualized_tsrv_volatility, z.annualized_tsrv_volatility);
            let leading_noise = fast / (2. * n);
            let variance = 8. * n * (leading_noise / k).powi(2) + 4. * k * iq / (3. * n);
            near(z.asymptotic_standard_error, variance.sqrt());
        }
    }
}

#[test]
fn quarticity_changes_tsrv_uncertainty_without_moving_the_estimate() {
    type D = Dual2<1>;
    for slow in [0.00021, 0.000001] {
        let z = evaluate_zhang_mykland_ait_sahalia_two_scales_realized_variance(
            &ZhangMyklandAitSahaliaTwoScalesRvSpec {
                subsampled_average_rv: D::from_value(slow),
                all_tick_fast_rv: D::from_value(0.00054),
                total_tick_count: D::from_value(5400.),
                subsampling_grid_count: D::from_value(60.),
                integrated_quarticity: D::variable(2.8e-8, 0),
            },
        );
        if slow == 0.000001 {
            assert_eq!(
                z.annualized_tsrv_volatility.into_parts(),
                D::zero().into_parts()
            );
            assert_eq!(
                z.adjusted_tsrv_variance.into_parts(),
                D::zero().into_parts()
            );
        }
        assert_eq!(z.adjusted_tsrv_variance.d1[0], 0.);
        let se = z.asymptotic_standard_error;
        near(se.d1[0], 2. * 60. / (3. * 5400. * se.val));
        near(se.d2[0][0], -se.d1[0].powi(2) / se.val);
    }
}

#[test]
fn bns_measurement_and_filter_are_consistent_under_a_change_of_return_units() {
    for scale in [1e-4_f64, 1., 100.] {
        let rv = 0.032 * scale.powi(2);
        let iq = 0.00012 * scale.powi(4);
        let n = 78.;
        let error_var = 2. * iq / n;
        let prior = 0.026 * scale.powi(2);
        let filter = evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(
            &BarndorffNielsenShephardRvErrorCltSpec {
                realized_variance: rv,
                realized_fourth_power_sum: 3. * iq / n,
                intraday_intervals_m: n,
                prior_integrated_variance_uncertainty: error_var,
                prior_integrated_variance_mean: prior,
            },
        );
        let ci = evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci(
            &BarndorffNielsenShephardRealizedQuarticitySpec {
                realized_variance_rv: rv,
                realized_quarticity_rq: iq,
                intraday_sampling_frequency_m: n,
                first_order_autocovariance_gamma1: 0.,
                normal_critical_z_alpha: 1.96,
            },
        );
        near(filter.realized_quarticity_estimate, iq);
        near(filter.rv_measurement_std_error, error_var.sqrt());
        near(filter.log_rv_asymptotic_std_error, error_var.sqrt() / rv);
        near(ci.asymptotic_variance_of_rv, error_var);
        near(
            ci.log_rv_asymptotic_standard_error,
            filter.log_rv_asymptotic_std_error,
        );
        near(ci.newey_west_microstructure_corrected_rv, rv);
        // Equal prior and measurement variances give the midpoint.
        near(filter.filtered_integrated_variance, 0.5 * (rv + prior));
    }
}

#[test]
fn bns_quarticity_contributes_only_to_the_standard_error() {
    type D = Dual2<2>;
    let iq = 0.00012;
    let n = 78.;
    let spec = BnsQuarticitySpec {
        realized_variance: D::from_value(0.032),
        realized_quarticity: D::variable(iq, 0),
        intervals: D::variable(n, 1),
        noise_variance: D::from_value(0.000004),
        kernel_bandwidth: D::from_value(3.5),
        drift: D::from_value(0.001),
    };
    let report = evaluate_bns_quarticity(&spec);
    assert!(spec.validate().is_ok());
    let mut invalid = spec;
    invalid.realized_quarticity.d2[1][1] = f64::NAN;
    assert!(invalid.validate().is_err());
    for (m, iq) in [(0., iq), (n, -iq)] {
        assert!(
            BnsQuarticitySpec {
                intervals: D::from_value(m),
                realized_quarticity: D::from_value(iq),
                ..spec
            }
            .validate()
            .is_err()
        );
    }
    near(report.measurement_error.val, 0.000014);
    near(report.drift_adjustment.val, 0.00001);
    near(report.bias_corrected_variance.val, 0.031996);
    assert_eq!(report.bias_corrected_variance.d1, [0.; 2]);
    let se = report.asymptotic_se;
    near(se.val, (2. * iq / n).sqrt());
    near(se.d1[0], 1. / (n * se.val));
    near(se.d1[1], -se.val / (2. * n));
    let noiseless = evaluate_bns_quarticity(&BnsQuarticitySpec {
        noise_variance: D::zero(),
        drift: D::zero(),
        ..spec
    });
    assert_eq!(
        noiseless.bias_corrected_variance.into_parts(),
        spec.realized_variance.into_parts()
    );
    assert_eq!(noiseless.asymptotic_se.into_parts(), se.into_parts());
}

fn noisy_qv<T: Real>(n: T, theta: T, sigma: T, omega: T) -> JacodPodolskijVetterQvMetrics<T> {
    evaluate_jacod_podolskij_vetter_noisy_quadratic_variation(&JacodPodolskijVetterQvSpec {
        volatility_level: sigma,
        noise_std_omega: omega,
        preaveraging_window_theta: theta,
        sample_size_n: n,
    })
}

#[test]
fn triangular_preaveraging_reports_share_one_variance_and_rate() {
    // Tent weight g(u)=min(u,1-u). Integrals of the products of the
    // autocorrelations of g and g' are 151/80640, 1/96 and 1/6.
    for scale in [1., 1e-4, 100.] {
        let n = 10000_f64;
        let (theta, sigma, omega) = (0.45, 0.2 * scale, 0.015 * scale);
        let (iv, noise) = (sigma * sigma, omega * omega);
        let iq = iv * iv;
        let expected = 4.
            * 12.
            * 12.
            * (theta * iq * 151. / 80640.
                + 2. * iv * noise / (96. * theta)
                + noise * noise / (6. * theta * theta * theta));
        let jpv = noisy_qv(n, theta, sigma, omega);
        near(jpv.preaveraged_asymptotic_variance, expected);
        near(jpv.finite_sample_standard_error, expected.sqrt() / 10.);
        let window = theta * n.sqrt();
        let sum = (iv + 12. * noise / (theta * theta)) * window / 12. * ((n - window + 2.) / n);
        let jl = evaluate_jacod_li_mykland_podolskij_vetter_preaveraging_rv(
            &JacodLiMyklandPodolskijVetterPreaveragingSpec {
                observation_count_n: n,
                preaveraging_window_theta: theta,
                sum_squared_preaveraged_returns_sbar: sum,
                microstructure_noise_variance_omega2: noise,
                integrated_quarticity_iq: iq,
            },
        );
        near(jl.preaveraged_realized_variance, iv);
        near(jl.noise_bias_correction_term, jpv.noise_bias_correction);
        near(jl.asymptotic_quarticity_variance, expected);
        near(jl.preaveraging_standard_error, expected.sqrt() / 10.);
    }
}

#[test]
fn optimal_preaveraging_window_is_stationary_and_error_scales_as_n_to_minus_one_quarter() {
    type D = Dual2<1>;
    let c = D::from_value;
    let base = noisy_qv(4000., 0.45, 0.2, 0.015);
    let at_opt = noisy_qv(
        c(4000.),
        D::variable(base.optimal_window_theta, 0),
        c(0.2),
        c(0.015),
    )
    .preaveraged_asymptotic_variance;
    assert!(at_opt.d1[0].abs() < 1e-16 && at_opt.d2[0][0] > 0.);
    let se =
        noisy_qv(D::variable(4000., 0), c(0.45), c(0.2), c(0.015)).finite_sample_standard_error;
    near(se.d1[0] * 4000., -se.val / 4.);
    near(se.d2[0][0] * 4000. * 4000., 5. * se.val / 16.);
    near(
        noisy_qv(64000., 0.45, 0.2, 0.015).finite_sample_standard_error,
        se.val / 2.,
    );
}

#[test]
fn diffusion_information_uses_total_count_and_physical_horizon() {
    let run = |n, t| {
        evaluate_gloter_jacod_diffusions_with_measurement_errors(&GloterJacodMeasurementErrorSpec {
            diffusion_volatility: 0.22,
            measurement_error_scale: 0.012,
            sample_size_n: n,
            horizon_t: t,
        })
    };
    let xiu = evaluate_xiu_high_frequency_qmle_volatility(&XiuHighFrequencyQmleSpec {
        naive_realized_variance: 0.22 * 0.22 + 2. * 5000. * 0.012 * 0.012,
        negative_first_autocovariance: -0.012 * 0.012,
        sample_size_n: 5000.,
        noise_kurtosis_multiplier: 3.,
    });
    let unit = run(5000., 1.);
    near(
        unit.efficient_estimator_standard_error,
        xiu.qmle_asymptotic_se,
    );
    near(
        unit.lan_fisher_information * unit.cramer_rao_asymptotic_variance,
        1.,
    );
    near(
        run(80000., 1.).efficient_estimator_standard_error,
        unit.efficient_estimator_standard_error / 2.,
    );
    // Quadrupling both T and n gives four equal independent blocks.
    let longer = run(20000., 4.);
    near(
        longer.efficient_estimator_standard_error,
        unit.efficient_estimator_standard_error / 2.,
    );
    near(
        longer.cramer_rao_asymptotic_variance,
        unit.cramer_rao_asymptotic_variance / 2.,
    );
}

#[test]
fn hausman_matches_the_continuous_null_and_a_signed_observed_difference() {
    for scale in [1., 1e-8] {
        let run = |rv, fourth| {
            evaluate_ait_sahalia_xiu_hausman_noise_test(&AitSahaliaXiuHausmanNoiseSpec {
                simple_realized_variance: rv * scale,
                qmle_integrated_variance: 114. * scale,
                integrated_quarticity: 15400. * scale * scale,
                noise_fourth_moment: fourth * scale * scale,
                sample_size_n: 2340.,
            })
        };
        for (rv, fourth) in [(168., 24.), (114., 0.), (100., 50.)] {
            let report = run(rv, fourth);
            // The asymptotic covariance entries for (QMLE,RV) are IQ times (6,2,2).
            let variance = (6. + 2. - 2. * 2.) * 15400. / 2340.;
            near(
                report.implied_noise_variance,
                (rv - 114.) * scale / (2. * 2340.),
            );
            near(report.hausman_asymptotic_variance, variance * scale * scale);
            near(
                report.hausman_noise_z_statistic,
                (rv - 114.) / variance.sqrt(),
            );
            assert!(report.optimal_rv_shrinkage_weight.is_nan());
        }
    }
}

#[test]
fn parzen_uses_both_kernel_pieces_and_the_signed_lag_sum() {
    let run = |h, g1| {
        evaluate_barndorff_nielsen_hansen_lunde_shephard_realized_kernel(
            &BarndorffNielsenHansenLundeShephardRealizedKernelSpec {
                lag0_realized_variance_gamma0: 0.0004,
                lag1_realized_autocovariance_gamma1: g1,
                lag2_realized_autocovariance_gamma2: 1e-5,
                parzen_kernel_bandwidth_h: h,
                intraday_sample_size_n: 1001.,
                integrated_quarticity_iq: 1.6e-7,
            },
        )
    };
    let g1 = -2e-5;
    let r = run(2.5, g1);
    // h=2.5 gives u=2/7 and 4/7 at lags one and two.
    let k1 = 1. - 6. * 4. / 49. + 6. * 8. / 343.;
    let k2 = 2. * 27. / 343.;
    let rk = 0.0004 + 2. * (g1 * k1 + 1e-5 * k2);
    near(r.parzen_realized_kernel_variance, rk);
    near(r.annualized_realized_kernel_volatility, (252. * rk).sqrt());
    near(r.microstructure_noise_to_signal_xi2, 2e-8 / 0.0004);
    let zero = run(3., 0.);
    assert_eq!(zero.microstructure_noise_to_signal_xi2, 0.);
    assert_eq!(zero.optimal_parzen_bandwidth_h_star, 0.);
}

#[test]
fn optimal_sampling_balances_squared_bias_and_variance_in_day_units() {
    let run = |hours| {
        evaluate_bandi_russell_microstructure_noise_optimal_sampling(
            &BandiRussellMicrostructureNoiseSamplingSpec {
                tick_realized_variance: 0.00048,
                tick_sample_count: 4800.,
                integrated_quarticity: 2.4e-8,
                sparse_realized_variance: 0.00018,
                trading_session_hours: hours,
            },
        )
    };
    let r = run(6.5);
    let m = r.optimal_intraday_sample_count;
    let bias = 2. * m * r.microstructure_noise_variance;
    // At the minimum of (2 m ω²)² + 2 IQ/m, bias² = IQ/m.
    near(bias * bias, 2.4e-8 / m);
    near(
        r.bias_corrected_annualized_vol,
        (252. * (0.00018 - bias)).sqrt(),
    );
    near(
        run(3.25).optimal_sampling_interval_seconds,
        r.optimal_sampling_interval_seconds / 2.,
    );
    near(
        run(3.25).bias_corrected_annualized_vol,
        r.bias_corrected_annualized_vol,
    );
}

#[test]
fn spectral_weights_are_scale_invariant_and_agree_with_the_information_bound() {
    for unit in [1., 1e-5] {
        let noise = 0.0001 * unit;
        let v1 = 0.032 * unit;
        let v2 = 0.038 * unit;
        let r = evaluate_reiss_asymptotic_equivalence_spectral_volatility(
            &ReissSpectralVolatilitySpec {
                spectral_first_mode_sq: v1,
                spectral_second_mode_sq: v2,
                noise_variance: noise,
                local_block_count: 100.,
                sample_size: 10000.,
            },
        );
        let p = std::f64::consts::PI.powi(2) * noise;
        let w = v2 * v2 / (v1 * v1 + v2 * v2);
        let iv = w * (v1 - p) + (1. - w) * (v2 - 4. * p);
        near(r.optimal_first_mode_weight, w);
        near(r.spectral_integrated_variance, iv);
        near(
            r.minimax_asymptotic_se,
            (8. * noise.sqrt() * iv.powf(1.5)).sqrt() / 10.,
        );
    }
}

#[test]
fn eigenfunction_measurement_error_is_the_sum_over_return_intervals() {
    let run = |loading, h| {
        evaluate_meddahi_eigenfunction_realized_volatility_noise(&MeddahiEigenfunctionRvSpec {
            mean_variance_a0: 0.04,
            first_eigenfunction_loading_a1: loading,
            second_eigenfunction_loading_a2: 0.,
            eigenfunction_persistence_kappa: 0.5,
            sampling_frequency_m: 2.,
            horizon_length: h,
        })
    };
    let constant = run(0., 2.);
    assert_eq!(constant.integrated_volatility_variance, 0.);
    assert_eq!(constant.realized_vol_signal_to_noise_r2, 0.);
    near(
        constant.discretization_noise_variance,
        2. * 4. * (0.04_f64 / 2.).powi(2),
    );
    // With no drift or leverage, each Gaussian return contributes twice
    // the second moment of its integrated variance to measurement noise.
    let single = run(0.02, 0.5);
    let two_days = run(0.02, 2.);
    near(
        two_days.discretization_noise_variance,
        8. * (single.integrated_volatility_variance + 0.02 * 0.02),
    );
    near(
        two_days.discretization_noise_variance,
        2. * run(0.02, 1.).discretization_noise_variance,
    );
}

#[test]
fn laplace_transform_keeps_small_frequencies_and_the_constant_variance_limit() {
    let run = |v, disp, u| {
        evaluate_tauchen_todorov_realized_laplace_transform_volatility(
            &TauchenTodorovRealizedLaplaceSpec {
                mean_diffusive_variance: v,
                vol_of_vol_dispersion: disp,
                laplace_frequency_u: u,
                sample_size_n: 400.,
            },
        )
    };
    let constant = run(0.04, 0., 1e-10);
    near(constant.implied_laplace_variance, 0.04);
    assert_eq!(constant.vol_of_vol_laplace_curvature, 0.);
    near(
        constant.asymptotic_rlt_standard_error,
        -(-8e-12_f64).exp_m1() / 800_f64.sqrt(),
    );
    let small = run(0.04, 0.35, 1e-14);
    near(small.vol_of_vol_laplace_curvature, 0.35 * 0.04 * 0.04);
    near(
        small.asymptotic_rlt_standard_error,
        4e-16 * (2. * 1.35 / 400_f64).sqrt(),
    );
    let remote = run(1., 1e-4, 1000.);
    near(remote.implied_laplace_variance, 10. * 0.1_f64.ln_1p());
    assert_eq!(remote.realized_laplace_transform, 0.);
}

fn block_power<T: Real>(variance: T, m: T, p: T) -> MyklandZhangBlockLocalVolAnalytics<T> {
    evaluate_mykland_zhang_block_local_spot_volatility_inference(&MyklandZhangBlockLocalVolSpec {
        block_spot_variance_mean: variance,
        volatility_of_volatility: T::from_f64(0.42),
        block_tick_count_m: m,
        total_sample_size_n: T::from_f64(1200.),
        volatility_power_p: p,
    })
}

#[test]
fn demeaned_block_moments_have_the_chi_squared_normalization() {
    // At M=3 the normalized sample variance has a unit exponential law.
    let v = 0.04_f64;
    let r = block_power(v, 3., 3.);
    let c = 3. * std::f64::consts::PI.sqrt() / 4.;
    let power = v * v.sqrt() / c;
    near(r.bias_corrected_volatility_power, power);
    near(r.girsanov_edge_effect_correction, 0.);
    near(
        r.asymptotic_block_standard_error,
        power * (3. * (6. / (c * c) - 1.) / 1200.).sqrt(),
    );
    for m in [2., 5., 24., 1000.] {
        let p4 = block_power(v, m, 4.);
        let df = m - 1.;
        near(p4.bias_corrected_volatility_power, v * v / (1. + 2. / df));
        let relative_variance = (1. + 4. / df) * (1. + 6. / df) / (1. + 2. / df) - 1.;
        near(p4.block_efficiency_loss_factor, m * relative_variance / 8.);
    }
    // Gamma recurrence remains valid when p is active.
    type D = Dual2<1>;
    let p = D::variable(2.8, 0);
    let at =
        |q| block_power(D::from_value(v), D::from_value(24.), q).bias_corrected_volatility_power;
    let ratio = at(p + 2.) / at(p) * (p / 23. + 1.);
    near(ratio.val, v);
    assert!(ratio.d1[0].abs() < 1e-14 && ratio.d2[0][0].abs() < 1e-14);
}

#[test]
fn quadratic_block_power_and_martingale_reports_agree() {
    for v in [0.04_f64, 2e-8] {
        let r = evaluate_mykland_zhang_block_martingale_volatility_efficiency(
            &MyklandZhangBlockMartingaleSpec {
                unweighted_realized_variance: v,
                realized_quarticity: v * v,
                block_observation_size: 5.,
                sample_size_n: 1200.,
            },
        );
        let p = block_power(v, 5., 2.);
        let error = v * (2.5 / 1200_f64).sqrt();
        near(p.bias_corrected_volatility_power, v);
        near(p.block_efficiency_loss_factor, 1.25);
        near(p.asymptotic_block_standard_error, error);
        near(r.block_martingale_standard_error, error);
        assert!(r.efficiency_weighted_iv.is_nan());
    }
}

#[test]
fn continuous_anova_uses_variation_weighted_slopes() {
    let run = |scale, beta_sd| {
        evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(
            &MyklandZhangDiffusionAnovaConfig {
                dependent_realized_quadratic_variation: scale,
                regressor_realized_quadratic_variation: scale,
                realized_quadratic_covariation: 0.5 * scale,
                local_beta_variation_volatility: beta_sd,
                block_window_size_k: 24.,
            },
        )
    };
    for unit in [1., 1e-8] {
        // Equal X variation in two intervals with slopes 0 and 1.
        let r = run(unit, 0.5);
        near(r.explained_regression_variation, 0.5 * unit);
        near(r.residual_orthogonal_quadratic_variation, 0.5 * unit);
        near(r.continuous_anova_r_squared, 0.5);
        assert!(r.finite_block_discretization_bias.is_nan());
        assert!(run(unit, 1.).continuous_anova_r_squared.is_nan());
    }
    let perfect = run(1., 0.75_f64.sqrt());
    near(perfect.continuous_anova_r_squared, 1.);
    assert!(perfect.residual_orthogonal_quadratic_variation.abs() < 2e-16);
}

#[test]
fn anova_left_endpoint_error_vanishes_for_constant_slope() {
    let run = |curv| {
        evaluate_mykland_zhang_anova_diffusion_discretization_volatility(
            &MyklandZhangAnovaDiffusionVolSpec {
                raw_discrete_residual_ss: 0.025,
                covariate_integrated_quarticity: 2.,
                slope_curvature_variation: curv,
                sample_size_n: 200.,
                horizon_days: 2.,
            },
        )
    };
    near(run(0.).discretization_curvature_bias, 0.);
    // X is Brownian, beta(X) = X. Each omitted integral is
    // ((delta X)^2 - dt)/2 and its variance is dt²/2.
    let r = run(2.);
    near(r.discretization_curvature_bias, 200. * 0.01 * 0.01 / 2.);
    near(r.bias_corrected_residual_qv, 0.015);
    near(r.curvature_bias_share, 0.4);
    assert!(r.anova_estimator_std_error.is_nan());
}

#[test]
fn subsampled_parzen_recovers_the_two_scale_pilot_and_stationary_bandwidth() {
    let (n, k) = (3600., 15.);
    let nbar = (n - k + 1.) / k;
    for (iv, noise) in [(0.04, 2e-6), (4e-9, 2e-13), (0.04, 0.)] {
        let r = evaluate_barndorff_nielsen_hansen_lunde_shephard_subsampled_rv(
            &BnhlsSubsampledRealizedKernelSpec {
                raw_realized_variance: iv + 2. * n * noise,
                subsampled_realized_variance: iv + 2. * nbar * noise,
                subsampling_grid_count: k,
                sample_size_n: n,
            },
        );
        near(r.implied_microstructure_noise_variance, noise);
        near(r.bias_corrected_subsampled_rv, iv);
        let h = r.optimal_parzen_bandwidth;
        let se = r.parzen_kernel_standard_error;
        if noise == 0. {
            near(h, 0.);
            near(se, iv * (2. / n).sqrt());
        } else {
            // At the minimum of a H + b/H⁴, variance is four times bias².
            let bias = 12. * n * noise / (h * h);
            near(se, 2. * bias);
            near(se * se, 4. * (151. / 560.) * h / n * iv * iv);
        }
    }
}

#[test]
fn multiscale_error_uses_all_four_gaussian_noise_terms() {
    let (n, m, c) = (10000., 20., 0.2_f64);
    let nbar = (n - m + 1.) / m;
    for (iv, w) in [(0.03, 1e-6), (3e-8, 1e-12), (0.03, 0.)] {
        let iq = 2. * iv * iv;
        let r = evaluate_zhang_multiscale_realized_volatility_efficient_estimator(
            &ZhangMultiscaleRealizedVolSpec {
                all_tick_realized_variance: iv + 2. * n * w,
                coarse_subsampled_realized_variance: iv + 2. * nbar * w,
                integrated_quarticity: iq,
                total_tick_count: n,
                multiscale_grid_count: m,
            },
        );
        near(r.estimated_microstructure_noise_variance, w);
        let noise_square_variance = 2. * w * w;
        let avar = 48. * w * w / c.powi(3)
            + 52. * c * iq / 35.
            + 12. * noise_square_variance / (5. * c)
            + 48. * w * iv / (5. * c);
        near(r.msrv_asymptotic_standard_error, avar.sqrt() / 10.);
        assert!(r.multiscale_integrated_variance.is_nan());
    }
}

#[test]
fn laplace_error_has_a_smooth_right_limit_at_zero_frequency() {
    type D = Dual2<1>;
    let run = |u| {
        evaluate_tauchen_todorov_realized_laplace_transform_volatility(
            &TauchenTodorovRealizedLaplaceSpec {
                mean_diffusive_variance: D::from_value(1.),
                vol_of_vol_dispersion: D::from_value(0.5),
                laplace_frequency_u: u,
                sample_size_n: D::from_value(300.),
            },
        )
        .asymptotic_rlt_standard_error
    };
    let zero = run(D::variable(0., 0));
    // E[V²]=1.5 and E[V³]=3 under the supplied Gamma law.
    near(zero.d1[0], 0.1);
    near(zero.d2[0][0], -0.4);
    near(run(D::from_value(1e-200)).val, 1e-201);
}

#[test]
fn kernel_spot_variance_respects_curvature_sign_and_scale() {
    let run = |scale, c| {
        evaluate_kristensen_nonparametric_filtered_spot_volatility(
            &KristensenFilteredSpotVolatilityConfig {
                local_squared_return_intensity: 0.038 * scale,
                spot_variance_curvature: c * scale,
                spot_variance_diffusion_vol: 0.35 * scale,
                high_frequency_sample_size: 390.,
                kernel_roughness_l2_norm: 0.2821,
            },
        )
    };
    let base = run(1., 0.14);
    for unit in [1., 1e-8] {
        let v = 0.038 * unit;
        for c in [-0.14, 0.14] {
            let r = run(unit, c);
            let h = r.optimal_kernel_bandwidth;
            near(h, base.optimal_kernel_bandwidth);
            near(
                r.kernel_estimator_variance,
                2. * 0.2821 * v * v / (390. * h),
            );
            near(
                r.kernel_smoothing_squared_bias * 4.,
                r.kernel_estimator_variance,
            );
            near(
                r.filtered_spot_volatility.powi(2),
                v - 0.5 * c * unit * h * h,
            );
        }
        let flat = run(unit, 0.);
        near(flat.filtered_spot_volatility, v.sqrt());
        assert!(flat.optimal_kernel_bandwidth.is_infinite());
    }
}

#[test]
fn only_the_supplied_slow_grid_has_a_two_scale_estimate() {
    let kl = evaluate_kalnina_linton_endogenous_diurnal_noise_tsrv(
        &KalninaLintonEndogenousDiurnalNoiseTsrvConfig {
            subsampled_slow_grid_rv: 0.00026,
            full_fast_grid_rv: 0.0014,
            endogenous_noise_correlation: -0.21,
            diurnal_noise_variance: 0.000016,
            sample_size_n: 4600.,
            subgrid_exponent_delta: 0.71,
        },
    );
    assert!(kl.kalnina_linton_robust_tsrv.is_nan());
    assert!(kl.endogenous_diurnal_bias_correction.is_nan());
    assert!(kl.optimal_subgrid_count_k.is_nan());
    let k = 0.85 * 4600_f64.powf(0.71);
    let expected = 0.00026 - 0.0014 * (4600. - k + 1.) / (4600. * k);
    near(kl.standard_tsrv_estimate, expected);
    for (i, p) in kl.scale_profile.iter().enumerate() {
        assert!(p.endogenous_bias_wedge.is_nan());
        if i == 2 {
            near(p.subgrid_count_k, k);
            near(p.tsrv_estimate, expected);
        } else {
            assert!(p.tsrv_estimate.is_nan());
        }
    }
}

#[test]
fn wavelet_threshold_is_in_return_units_and_detail_energy_cannot_size_jumps() {
    let run = |unit, detail| {
        evaluate_fan_wang_wavelet_jump_realized_volatility(&FanWangWaveletJumpRvSpec {
            total_multiscale_rv: 0.048 * unit,
            wavelet_jump_detail_energy: detail * unit,
            microstructure_noise_variance: 0.0002 * unit,
            sample_size_n: 4500.,
        })
    };
    for unit in [1., 1e-8] {
        let r = run(unit, 0.011);
        near(
            r.universal_wavelet_jump_threshold.powi(2),
            0.0002 * unit / 4500. * 2. * 4500_f64.ln(),
        );
        assert!(r.estimated_wavelet_jump_variation.is_nan());
        assert!(r.jump_adjusted_integrated_variance.is_nan());
        assert!(r.multiscale_standard_error.is_nan());
        let none = run(unit, 0.);
        near(none.estimated_wavelet_jump_variation, 0.);
        near(none.jump_adjusted_integrated_variance, 0.048 * unit);
    }
}

#[test]
fn diffusion_information_distinguishes_observed_and_hidden_durations() {
    let run = |var| {
        evaluate_ait_sahalia_mykland_effects_of_random_discrete_sampling(
            &AitSahaliaMyklandRandomDiscreteSamplingSpec {
                diffusion_variance: 0.036,
                mean_sampling_interval: 0.02,
                sampling_interval_variance: var,
                drift_mean_reversion_speed: 1.8,
                sample_size_n: 500.,
            },
        )
    };
    // Conditional on durations, standardized Gaussian squares have variance 2.
    let known = run(0.);
    let variance = 2. * 0.036 * 0.036 / 500.;
    near(known.cost_of_discreteness_variance, variance);
    near(known.total_estimator_variance, variance);
    near(known.cost_of_randomness_variance, 0.);
    near(known.randomness_to_discreteness_cost_ratio, 0.);
    let hidden = run(0.0004);
    near(hidden.cost_of_discreteness_variance, variance);
    assert!(hidden.cost_of_randomness_variance.is_nan());
    assert!(hidden.total_estimator_variance.is_nan());
    assert!(hidden.randomness_to_discreteness_cost_ratio.is_nan());
}

#[test]
fn sine_band_moments_recover_the_ma1_eigenvalues() {
    for (n, k) in [(200, 10), (3600, 45), (500, 490)] {
        let (iv, w) = (0.038, 1.5e-5);
        let mode = |j: i32| {
            let angle = std::f64::consts::PI * f64::from(j) / (2. * f64::from(n + 1));
            iv + 4. * f64::from(n) * w * angle.sin().powi(2)
        };
        let low = (1..=k).map(mode).sum::<f64>() / f64::from(k);
        let high = (k + 1..=n).map(mode).sum::<f64>() / f64::from(n - k);
        for weight in [0., 0.68, 1.] {
            let r = evaluate_curci_corsi_discrete_sine_transform_realized_volatility(
                &CurciCorsiDiscreteSineRealizedVolSpec {
                    low_frequency_sine_energy: low,
                    high_frequency_sine_energy: high,
                    retained_sine_mode_count: f64::from(k),
                    total_observation_count: f64::from(n),
                    spectral_shrinkage_weight: weight,
                },
            );
            near(r.spectral_noise_variance_estimate, w);
            near(
                r.dst_integrated_variance_estimate,
                weight * iv + (1. - weight) * low,
            );
            assert!(r.spectral_orthogonality_efficiency_gain.is_nan());
            assert!(r.dst_asymptotic_rmse.is_nan());
        }
    }
}

#[test]
fn gamma_curvature_derivatives_are_regular_at_small_positive_frequency() {
    type D = Dual2<1>;
    let r = evaluate_tauchen_todorov_realized_laplace_transform_volatility(
        &TauchenTodorovRealizedLaplaceSpec {
            mean_diffusive_variance: D::one(),
            vol_of_vol_dispersion: D::one(),
            laplace_frequency_u: D::variable(0.01, 0),
            sample_size_n: D::from_value(400.),
        },
    )
    .vol_of_vol_laplace_curvature;
    // 72-digit evaluation of 2(u−ln(1+u))/u² and its first two derivatives.
    near(r.val, 0.993382936638343);
    near(r.d1[0], -0.6567853474705874);
    near(r.d2[0][0], 0.9763943597920229);
}

#[test]
fn anova_perfect_fit_survives_roundoff_in_the_input_moments() {
    // Y = 7X. Dividing the separately rounded moments gives a residual
    // of minus two ulps in f64 arithmetic.
    let r = evaluate_mykland_zhang_econometrics_of_high_frequency_data_anova(
        &MyklandZhangDiffusionAnovaConfig {
            dependent_realized_quadratic_variation: 0.49,
            regressor_realized_quadratic_variation: 0.01,
            realized_quadratic_covariation: 0.07,
            local_beta_variation_volatility: 0.,
            block_window_size_k: 24.,
        },
    );
    near(r.continuous_anova_r_squared, 1.);
    near(r.residual_orthogonal_quadratic_variation, 0.);
}

#[test]
fn noiseless_diffusion_recovers_the_ordinary_gaussian_information() {
    let r = evaluate_gloter_jacod_diffusions_with_measurement_errors(
        &GloterJacodMeasurementErrorSpec {
            diffusion_volatility: 0.12,
            measurement_error_scale: 0.,
            sample_size_n: 2000.,
            horizon_t: 3.,
        },
    );
    let var = 2. * 0.12_f64.powi(4);
    near(r.cramer_rao_asymptotic_variance, var);
    near(r.efficient_estimator_standard_error, (var / 2000.).sqrt());
    near(r.lan_fisher_information, 1. / var);
    near(r.noise_information_loss_ratio, 1.);
}
