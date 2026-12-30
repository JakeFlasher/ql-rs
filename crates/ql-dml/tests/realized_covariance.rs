use ql_ad::Dual2;
use ql_dml::*;

type D = Dual2<2>;

fn near(x: f64, expected: f64) {
    assert!(
        (x - expected).abs() <= 2e-13 * expected.abs(),
        "{x:e} vs {expected:e}"
    );
}

#[test]
fn outlyingness_preserves_signed_cross_products_and_the_corrected_wedge() {
    let c = D::from_value;
    for unit in [1., 2_f64.powi(-320), 2_f64.powi(320)] {
        for (core, outlier) in [(-2., -0.5), (0., 0.), (2., -0.5)] {
            let r = evaluate_boudt_croux_laurent_outlyingness_weighted_cov(
                &BoudtCrouxLaurentOwCovSpec {
                    core_diffusive_realized_cov: D::variable(core, 0) * unit,
                    outlier_cojump_cross_product: D::variable(outlier, 1) * unit,
                    mahalanobis_outlyingness_d: c(2.),
                    chi_square_threshold_c: c(1.),
                    gaussian_consistency_factor: c(1.25),
                },
            );
            let raw = core + outlier;
            let filtered = 1.25 * (core + 0.2 * outlier);
            near(r.smooth_outlyingness_weight.val, 0.2);
            near(r.unweighted_realized_covariance.val / unit, raw);
            near(r.outlyingness_weighted_covariance.val / unit, filtered);
            near(
                r.filtered_cojump_covariation_wedge.val / unit,
                raw - filtered,
            );
            near(r.outlyingness_weighted_covariance.d1[0] / unit, 1.25);
            near(r.outlyingness_weighted_covariance.d1[1] / unit, 0.25);
        }
    }
    let r = evaluate_boudt_croux_laurent_outlyingness_weighted_cov(&BoudtCrouxLaurentOwCovSpec {
        core_diffusive_realized_cov: 0.,
        outlier_cojump_cross_product: -0.125,
        mahalanobis_outlyingness_d: 0.,
        chi_square_threshold_c: 0.25,
        gaussian_consistency_factor: 1.,
    });
    assert_eq!(r.smooth_outlyingness_weight, 1.);
    assert_eq!(r.filtered_cojump_covariation_wedge, 0.);
}

#[test]
fn poet_soft_threshold_keeps_sign_and_sets_the_closed_interval_to_zero() {
    let c = D::from_value;
    for unit in [1., 2_f64.powi(-320), 2_f64.powi(320)] {
        for residual in [-0.75_f64, -0.125, 0., 0.125, 0.75] {
            let r =
                evaluate_fan_liao_mincheva_poet_threshold_factor_cov(&FanLiaoMinchevaPoetCovSpec {
                    spiked_factor_eigenvalue: c(6. * unit),
                    idiosyncratic_diagonal_variance: c(unit),
                    off_diagonal_residual_cov: D::variable(residual, 0) * unit,
                    poet_convergence_rate_omega: c(0.25),
                    adaptive_threshold_constant: D::variable(0.5, 1),
                });
            near(r.adaptive_entrywise_threshold.val / unit, 0.125);
            let u = r.thresholded_idiosyncratic_cov;
            if residual.abs() <= 0.125 {
                assert_eq!(u.val, 0.);
                assert_eq!(u.d1, [0.; 2]);
            } else {
                near(u.val / unit, 0.625 * residual.signum());
                near(u.d1[0] / unit, 1.);
                near(u.d1[1] / unit, -0.25 * residual.signum());
            }
            assert!(r.relative_covariance_loss_bound.val.is_nan());
            assert!(r.precision_matrix_regularization_gain.val.is_nan());
        }
    }
}

#[test]
fn jacod_todorov_reports_only_the_observed_scale_and_never_raises_the_ratio() {
    let c = D::from_value;
    for unit in [1., 2_f64.powi(-320), 2_f64.powi(320)] {
        for coarse in [0., 0.5, 1., 2.] {
            let r = evaluate_jacod_todorov_bivariate_cojump_test(&JacodTodorovCojumpTestConfig {
                fine_scale_cross_power_variation: D::variable(1., 0) * unit,
                coarse_scale_cross_power_variation: D::variable(coarse, 1) * unit,
                continuous_diffusive_cross_quarticity: c(0.25 * unit),
                sampling_scale_ratio_k: c(3.),
                systemic_cojump_intensity: c(0.),
            });
            let ratio = r.cojump_scale_ratio_statistic;
            near(ratio.val, coarse);
            near(ratio.d1[0], -coarse);
            near(ratio.d1[1], 1.);
            near(ratio.d2[0][1], -1.);
            near(r.multi_scale_cojump_ratios[1].val, coarse);
            for k in [0, 2, 3] {
                assert!(r.multi_scale_cojump_ratios[k].val.is_nan());
            }
            assert_eq!(r.cojump_covariation_share.val, 0.);
            assert!(r.disjoint_jump_null_ratio.val.is_nan());
            assert!(r.common_jump_test_z_score.val.is_nan());
        }
    }
    let zero = evaluate_jacod_todorov_bivariate_cojump_test(&JacodTodorovCojumpTestConfig {
        fine_scale_cross_power_variation: 0.,
        coarse_scale_cross_power_variation: 1.,
        continuous_diffusive_cross_quarticity: 0.,
        sampling_scale_ratio_k: 2.,
        systemic_cojump_intensity: 0.5,
    });
    assert!(zero.cojump_scale_ratio_statistic.is_nan());
    assert!(zero.cojump_covariation_share.is_nan());
}

#[test]
fn blt_exact_mean_cross_product_retains_zero_and_offsetting_jumps() {
    let c = D::from_value;
    for unit in [1., 2_f64.powi(-320), 2_f64.powi(320)] {
        // Two equally weighted names jump by x and y. With identical continuous
        // returns the continuous mean product is the common variance.
        for (x, y) in [(0., 0.), (1., 0.), (1., -1.), (1., 1.)] {
            let j = (x + y) * (x + y) * 0.25;
            let avg = (x * x + y * y) * 0.5;
            let r = evaluate_bollerslev_law_tauchen_diversification_cojump(
                &BollerslevLawTauchenCojumpSpec {
                    index_realized_variance: D::variable(1. + j, 0) * unit,
                    index_bipower_variation: c(unit),
                    average_constituent_rv: D::variable(1. + avg, 1) * unit,
                    average_constituent_bv: c(unit),
                    constituent_count: c(2.),
                },
            );
            let jump = r.pairwise_cojump_variation;
            near(jump.val / unit, x * y);
            near(jump.d1[0] / unit, 2.);
            near(jump.d1[1] / unit, -1.);
            near(r.pairwise_continuous_covariation.val / unit, 1.);
            near(r.non_diversifiable_cojump_share.val, x * y / (1. + j));
            assert!(r.blt_cojump_z_statistic.val.is_nan());
        }
    }
    let zero =
        evaluate_bollerslev_law_tauchen_diversification_cojump(&BollerslevLawTauchenCojumpSpec {
            index_realized_variance: 0.,
            index_bipower_variation: 0.,
            average_constituent_rv: 0.,
            average_constituent_bv: 0.,
            constituent_count: 10.,
        });
    assert!(zero.non_diversifiable_cojump_share.is_nan());
}

#[test]
fn pca_observed_spectral_gap_does_not_invent_cojumps() {
    for unit in [1., 2_f64.powi(-320), 2_f64.powi(320)] {
        for gap in [0., 1.] {
            let r = evaluate_ait_sahalia_xiu_high_frequency_pca_factor_variation(
                &AitSahaliaXiuHighFrequencyPcaSpec {
                    total_realized_dominant_eigenvalue: (2. + gap) * unit,
                    truncated_continuous_eigenvalue: 2. * unit,
                    asset_dimension_p: 5.,
                    intraday_sample_size_n: 260.,
                    idiosyncratic_continuous_trace: unit,
                },
            );
            near(r.systematic_cojump_eigenvalue / unit, gap);
            near(r.continuous_factor_explained_share, 2. / 3.);
            near(r.jump_factor_variation_share, gap / (2. + gap));
            assert!(r.bias_corrected_continuous_eigenvalue.is_nan());
        }
    }
}

#[test]
fn rough_beta_prices_both_exposures_even_when_their_spread_is_zero() {
    let c = D::from_value;
    for beta in [1., 0., -2.] {
        let r = evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(
            &BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
                truncated_continuous_covariation: c(2.),
                truncated_continuous_market_variation: c(2.),
                intraday_jump_covariation: c(beta),
                intraday_market_jump_variation: c(1.),
                continuous_beta_risk_price: D::variable(0.03, 0),
                discontinuous_jump_beta_risk_price: D::variable(0.08, 1),
            },
        );
        let total = r.total_two_beta_expected_return;
        near(total.val, 0.03 + beta * 0.08);
        assert_eq!(total.d1, [1., beta]);
        near(r.rough_jump_beta_return_premium.val, (beta - 1.) * 0.08);
        near(r.blended_standard_capm_beta.val, (2. + beta) / 3.);
        for point in r.block_profile {
            assert!(point.continuous_beta_estimate.val.is_nan());
            assert!(point.discontinuous_beta_estimate.val.is_nan());
        }
    }
}

#[test]
fn polarization_and_previous_tick_noise_use_the_same_interval() {
    for unit in [1., 2_f64.powi(-1000), 2_f64.powi(1000)] {
        let cfg = AitSahaliaFanXiuSynchronizedQmleCovConfig {
            polarized_plus_portfolio_qmle_iv: 3. * unit,
            polarized_minus_portfolio_qmle_iv: 7. * unit,
            asset_one_qmle_variance: unit,
            asset_two_qmle_variance: 4. * unit,
            asynchronous_interarrival_seconds: 0.,
            microstructure_noise_variance: unit / 23400.,
        };
        let r = evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(&cfg);
        near(r.qmle_integrated_covariance / unit, -1.);
        near(r.qmle_synchronized_correlation, -0.5);
        for (dt, rho) in [1., 5., 30., 300.]
            .into_iter()
            .zip(r.epps_sampling_correlation_curve)
        {
            let extra: f64 = 2. / dt;
            near(rho, -1. / ((1. + extra) * (4. + extra)).sqrt());
        }
        assert_eq!(
            r.epps_attenuated_naive_correlation,
            r.epps_sampling_correlation_curve[1]
        );
        assert!(r.asymptotic_qmle_std_error.is_nan());
        let stale = evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(
            &AitSahaliaFanXiuSynchronizedQmleCovConfig {
                asynchronous_interarrival_seconds: 1e30,
                microstructure_noise_variance: 0.,
                ..cfg
            },
        );
        near(stale.epps_sampling_correlation_curve[0], -2.5e-31);
    }
}

#[test]
fn preaveraged_hy_needs_no_mrc_subtraction_or_refresh_adjustment() {
    for (noise, retention) in [(-0.2, 0.3), (0., 1.), (0.2, 0.95)] {
        let r = evaluate_christensen_podolskij_vetter_hy_preaveraged_cov(
            &ChristensenPodolskijVetterModulatedPreaverageConfig {
                raw_preaveraged_hayashi_yoshida_cov: -1e-10,
                microstructure_noise_cross_cov: noise * 1e-10,
                preaveraging_bandwidth_theta: 0.7,
                refresh_time_sample_fraction: retention,
                asset_volatilities_product: 1e-10,
            },
        );
        assert_eq!(r.noise_bias_correction_term, 0.);
        near(r.bias_corrected_integrated_cov, -1e-10);
        near(r.epps_corrected_correlation, -1.);
        assert!(r.asymptotic_estimation_std_error.is_nan());
    }
}

#[test]
fn spectral_floor_applies_only_to_eigenvalues_below_it() {
    let c = D::from_value;
    for floor in [0., 1., 3., 12.] {
        let r = evaluate_hautsch_kyj_oomen_regularized_realized_cov(
            &HautschKyjOomenRegularizedCovSpec {
                raw_smallest_eigenvalue: D::variable(2., 0),
                factor_target_eigenvalue: D::variable(floor, 1),
                dimension_to_refresh_sample_ratio: c(0.4),
                asynchronous_epps_attenuation: c(0.2),
                dominant_market_eigenvalue: c(8.),
            },
        );
        let min = r.regularized_smallest_eigenvalue;
        near(min.val, floor.max(2.));
        assert_eq!(min.d1, if floor < 2. { [1., 0.] } else { [0., 1.] });
        near(
            r.regularized_condition_number.val,
            floor.max(8.) / floor.max(2.),
        );
        assert!(r.optimal_spectral_shrinkage_alpha.val.is_nan());
        assert!(r.regularized_portfolio_volatility.val.is_nan());
    }
}

#[test]
fn triangular_mrc_bias_uses_noise_per_price_and_preserves_noiseless_days() {
    let c = D::from_value;
    for samples in [1600., 6400.] {
        for noise in [0., 1e-6, 1e-4] {
            let r = evaluate_christensen_kinnebrock_podolskij_pre_averaging_cov(
                &ChristensenKinnebrockPodolskijPreAvgSpec {
                    raw_pre_averaged_covariation: D::variable(0.0004, 0),
                    microstructure_noise_variance: D::variable(noise, 1),
                    pre_averaging_bandwidth_theta: c(0.5),
                    refresh_time_sample_count: c(samples),
                    psd_modulation_floor: c(1e-5),
                },
            );
            let bias = 48. * noise;
            let daily = (0.0004 - bias).max(1e-5);
            near(r.microstructure_bias_correction.val, bias);
            near(r.modulated_realized_covariance.val, daily);
            assert_eq!(
                r.modulated_realized_covariance.d1,
                if daily > 1e-5 { [1., -48.] } else { [0.; 2] }
            );
            near(
                r.annualized_pre_averaged_vol_pct.val,
                100. * (252. * daily).sqrt(),
            );
            assert!(r.asymptotic_quartic_root_se.val.is_nan());
        }
    }
}

#[test]
fn tail_exceedance_rates_are_additive_at_the_observed_threshold() {
    for (co, idio) in [(0., 1.), (1., 0.), (1., 3.), (0., 0.)] {
        let r = evaluate_bollerslev_todorov_li_systemic_jump_tail_beta(
            &BollerslevTodorovLiJumpTailSpec {
                market_left_tail_decay_alpha: 2.,
                co_jump_exceedance_intensity: co,
                idiosyncratic_jump_intensity: idio,
                jump_truncation_threshold_kn: 0.015,
                tail_scale_ratio_kappa: 1.5,
            },
        );
        near(r.tail_exceedance_intensity_rate, co + idio);
        if co + idio == 0. {
            assert!(r.systemic_jump_exceedance_share.is_nan());
            assert!(r.extreme_systemic_jump_tail_beta.is_nan());
        } else {
            near(r.systemic_jump_exceedance_share, co / (co + idio));
            near(
                r.extreme_systemic_jump_tail_beta,
                1.5 * (co / (co + idio)).sqrt(),
            );
        }
        assert!(r.systemic_jump_tail_premium_bps.is_nan());
    }
}

#[test]
fn spectral_pilot_averages_corrected_signed_moments_without_a_second_adjustment() {
    for (low, high) in [(-4., -4.), (3., -3.), (-3., 1.)] {
        let r = evaluate_bibinger_hautsch_malec_reiss_spectral_lmm_covariance(
            &BibingerHautschMalecReissLmmSpec {
                low_frequency_spectral_cov: low,
                high_frequency_spectral_cov: high,
                microstructure_noise_ratio: 0.24,
                asynchronous_refresh_gap: 0.19,
                spectral_block_count: 64.,
            },
        );
        near(r.spectral_lmm_covariance, (low + high) / 2.);
        assert!(r.optimal_low_frequency_weight.is_nan());
        assert!(r.fisher_efficiency_gain_ratio.is_nan());
        assert!(r.asymptotic_standard_error.is_nan());
    }
}

#[test]
fn signed_jump_power_identifies_beta_independently_of_the_diffusive_sign() {
    let c = D::from_value;
    // The market jumps by 1 and -2. The asset jumps by beta times each.
    for beta in [-2_f64, 0., 1.5] {
        let q = beta * beta.abs() * 17.;
        let r = evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(
            &TodorovBollerslevJumpBetaSpec {
                truncated_continuous_covariation: c(-0.5),
                truncated_market_continuous_variance: c(1.),
                quartic_cojump_variation: D::variable(q, 0),
                quartic_market_jump_variation: D::variable(17., 1),
                jump_to_continuous_premium_ratio: c(2.),
            },
        );
        near(r.continuous_diffusive_beta.val, -0.5);
        near(r.systematic_jump_beta.val, beta);
        near(r.jump_continuous_beta_wedge.val, beta + 0.5);
        near(r.disentangled_two_beta_risk_score.val, -0.5 + 2. * beta);
        if beta != 0. {
            near(r.systematic_jump_beta.d1[0], 1. / (34. * beta.abs()));
            near(r.systematic_jump_beta.d1[1], -beta / 34.);
        }
    }
}

#[test]
fn previous_tick_curve_counts_noise_only_for_fresh_ticks() {
    let c = D::from_value;
    let r = evaluate_ait_sahalia_fan_xiu_hayashi_yoshida_qmle_covariance(
        &AitSahaliaFanXiuSynchronizedQmleCovConfig {
            polarized_plus_portfolio_qmle_iv: c(3.),
            polarized_minus_portfolio_qmle_iv: c(7.),
            asset_one_qmle_variance: c(1.),
            asset_two_qmle_variance: c(4.),
            asynchronous_interarrival_seconds: D::variable(5., 0),
            microstructure_noise_variance: D::variable(1., 1) / (2. * 4680.),
        },
    );
    // At one duration per bin, expected overlap is exp(-1) of the bin.
    let overlap = (-1_f64).exp();
    let fresh = 1. - overlap;
    let rho = -overlap / ((1. + fresh) * (4. + fresh)).sqrt();
    let sensitivity = -0.5 * rho * ((1. + fresh).recip() + (4. + fresh).recip());
    let five = r.epps_attenuated_naive_correlation;
    near(five.val, rho);
    near(
        five.d1[0],
        (rho * (2. - overlap.recip()) - sensitivity * overlap) / 5.,
    );
    near(five.d1[1], sensitivity * fresh);
}

#[test]
fn absent_market_jumps_leave_continuous_and_blended_exposures_observable() {
    let r = evaluate_bollerslev_li_todorov_continuous_discontinuous_beta(
        &BollerslevLiTodorovContinuousDiscontinuousBetaConfig {
            truncated_continuous_covariation: -1.,
            truncated_continuous_market_variation: 2.,
            intraday_jump_covariation: 0.,
            intraday_market_jump_variation: 0.,
            continuous_beta_risk_price: 0.03,
            discontinuous_jump_beta_risk_price: 0.08,
        },
    );
    near(r.continuous_diffusive_beta, -0.5);
    near(r.blended_standard_capm_beta, -0.5);
    assert!(r.discontinuous_jump_beta.is_nan());
    assert!(r.total_two_beta_expected_return.is_nan());
    let t = evaluate_todorov_bollerslev_disentangled_continuous_jump_beta(
        &TodorovBollerslevJumpBetaSpec {
            truncated_continuous_covariation: -1.,
            truncated_market_continuous_variance: 2.,
            quartic_cojump_variation: 0.,
            quartic_market_jump_variation: 0.,
            jump_to_continuous_premium_ratio: 2.,
        },
    );
    near(t.continuous_diffusive_beta, -0.5);
    assert!(t.systematic_jump_beta.is_nan());
    assert!(t.jump_continuous_beta_wedge.is_nan());
}

#[test]
fn pairwise_estimates_require_nonnegative_variations_and_a_population() {
    let eval = |n, rv| {
        evaluate_bollerslev_law_tauchen_diversification_cojump(&BollerslevLawTauchenCojumpSpec {
            index_realized_variance: rv,
            index_bipower_variation: 0.5,
            average_constituent_rv: 2.,
            average_constituent_bv: 2.,
            constituent_count: n,
        })
    };
    for n in [1., 1.5, 2.5] {
        let r = eval(n, 1.);
        assert!(r.pairwise_cojump_variation.is_nan());
        assert!(r.pairwise_continuous_covariation.is_nan());
    }
    let missing = eval(2., -1.);
    assert!(missing.pairwise_cojump_variation.is_nan());
    assert!(missing.non_diversifiable_cojump_share.is_nan());
    near(missing.pairwise_continuous_covariation, -1.);
}
