use ql_ad::{Dual2, Jet1, Real, TapeScope};
use ql_dml::*;

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2e-12 * expected.abs(),
        "actual {actual:e}, expected {expected:e}"
    );
}

fn ht<T: Real>(rv: T, bv: T, tp: T) -> HuangTauchenJumpContributionMetrics<T> {
    evaluate_huang_tauchen_relative_jump_contribution_z_statistic(
        &HuangTauchenJumpContributionSpec {
            realized_variance: rv,
            bipower_variation: bv,
            tripower_quarticity: tp,
            intraday_sampling_count: T::from_f64(78.),
        },
    )
}

fn abd<T: Real>(rv: T, bv: T, tp: T) -> AndersenBollerslevDobrevJumpMetrics<T> {
    evaluate_andersen_bollerslev_dobrev_sequential_jump_variation(
        &AndersenBollerslevDobrevJumpSpec {
            realized_quadratic_variation: rv,
            staggered_bipower_variation: bv,
            realized_tripower_quarticity: tp,
            intraday_sampling_m: T::from_f64(78.),
        },
    )
}

#[test]
fn positive_jump_variation_is_zero_at_or_below_bipower() {
    for bv in [0.0002, 0.00022] {
        let v = abd(0.0002, bv, 1e-7);
        assert_eq!(v.isolated_jump_variation, 0., "{v:?}");
        assert_eq!(v.jump_variation_share, 0.);
        near(
            v.sequential_jump_test_z_stat,
            if bv == 0.0002 {
                0.
            } else {
                -0.7873422609293449
            },
        );
    }
}

#[test]
fn huang_tauchen_keeps_the_sign_of_finite_sample_discrepancies() {
    let equal = ht(0.0002, 0.0002, 1e-7);
    assert_eq!(equal.relative_jump_contribution, 0., "{equal:?}");
    assert_eq!(equal.log_scale_z_tp_statistic, 0.);
    assert_eq!(equal.significant_jump_variance_share, 0.);
    near(equal.jump_significance_probability, 0.01);
    let above = ht(0.0002, 0.00022, 1e-7);
    near(above.relative_jump_contribution, -0.1);
    near(above.log_scale_z_tp_statistic, -0.7504173245671952);
    assert_eq!(above.significant_jump_variance_share, 0.);
}

#[test]
fn bipower_tests_are_invariant_to_return_units() {
    for a in [1e-154, 1e-10, 1., 1e150] {
        let r = ht(2. * a, 1.8 * a, 10. * a * a);
        near(r.relative_jump_contribution, 0.1);
        near(r.log_scale_z_tp_statistic, 0.6787209813603922);
        let b = abd(2. * a, 1.8 * a, 10. * a * a);
        near(b.isolated_jump_variation, 0.2 * a);
        near(b.jump_variation_share, 0.1);
        near(b.sequential_jump_test_z_stat, 0.6441891225785549);
        near(b.diffusive_standardization_vol, (1.8 * a).sqrt());
    }
}

#[test]
fn huang_tauchen_log_ratio_varies_smoothly_at_equal_variations() {
    type D = Dual2<1>;
    // TP/BV² < 1 is the smooth max-adjusted branch in HT eq. (7).
    let theta = std::f64::consts::FRAC_PI_2.powi(2) + std::f64::consts::PI - 5.;
    let s = (78. / theta).sqrt();
    let z = ht(D::variable(2., 0), D::from_value(2.), D::from_value(1.)).log_scale_z_tp_statistic;
    near(z.val, 0.);
    near(z.d1[0], s / 2.);
    near(z.d2[0][0], -s / 4.);
}

fn lm<T: Real>(r: T, bp: T, alpha: T) -> LeeMyklandIntradayJumpTestAnalytics<T> {
    evaluate_lee_mykland_nonparametric_intraday_jump_test(&LeeMyklandIntradayJumpTestSpec {
        observed_abs_log_return: r,
        local_bipower_mean_product: bp,
        sample_size_n: T::from_f64(78.),
        significance_alpha: alpha,
    })
}

#[test]
fn a_smaller_lee_mykland_significance_level_needs_a_larger_jump() {
    let c = |alpha| lm(0.01, 1e-5, alpha).gumbel_critical_threshold;
    assert!(c(0.01) > c(0.1), "{} vs {}", c(0.01), c(0.1));
    near(c(0.01), 4.067057611007813);
    near(c(0.1), 3.271020548430086);
    near(c(1e-30), 25.910107362420813);
    near(c(0.9), 2.2261165361367245);
    let alpha = Dual2::<1>::variable(0.01, 0);
    let r = lm(Dual2::from_value(0.01), Dual2::from_value(1e-5), alpha);
    near(r.gumbel_critical_threshold.d1[0], -34.04787131943994);
}

#[test]
fn zero_and_rescaled_returns_retain_the_lee_mykland_statistic() {
    assert_eq!(lm(0., 1.4e-5, 0.01).lee_mykland_l_statistic, 0.);
    for a in [1e-140, 1e-7, 1., 1e140] {
        let v = lm(2. * a, std::f64::consts::FRAC_2_PI * a * a, 0.01);
        near(v.lee_mykland_l_statistic, 2.);
    }
}

#[test]
fn lee_mykland_threshold_has_the_requested_gumbel_percentile() {
    for alpha in [0.01, 0.10, 0.90] {
        let q = lm(0., std::f64::consts::FRAC_2_PI, alpha).gumbel_critical_threshold;
        let v = lm(q, std::f64::consts::FRAC_2_PI, alpha);
        near(v.smooth_jump_detection_probability, 1. - alpha);
    }
}

fn aj<T: Real>(p: T, k: T, fine: f64, coarse: f64, a2p: f64, n: f64) -> T {
    evaluate_ait_sahalia_jacod_power_variation_jump_activity_test(&AitSahaliaJacodJumpTestSpec {
        fine_grid_power_variation_b_fine: T::from_f64(fine),
        coarse_grid_power_variation_b_coarse: T::from_f64(coarse),
        power_exponent_p: p,
        subsampling_multiplier_k: k,
        multipower_quarticity_scale_a2p: T::from_f64(a2p),
        high_frequency_sample_size_n: T::from_f64(n),
    })
    .standardized_asj_jump_z_statistic
}

#[test]
fn aj_no_jump_quartic_standardization_respects_observation_frequency() {
    // AJ eq. (41) at k=2, with A(4) = n B(4)/3 under continuity.
    for n in [390., 1560.] {
        for k in [2., 3., 4.] {
            let m = 16. * k * (2. * k * k - k - 1.) / 3.;
            let a4 = 0.01;
            let a8 = 0.00016;
            let f = 3. * a4 / n;
            let z = aj(4., k, f, 1.5 * f, a8, n);
            near(z, (k - 1.5) * a4 * (n / (m * a8)).sqrt());
        }
    }
}

#[test]
fn aj_mixed_absolute_moment_curvature_survives_even_p() {
    type D = Dual2<2>;
    // Independent 65-digit integration in polar coordinates, holding raw inputs fixed.
    for (p, value, dp, dpp) in [
        (4., 2.0437823391936823, 4.585635590091941, 9.456576468654953),
        (
            3.5,
            0.6261863922319842,
            1.5740556372387087,
            3.5039385346644055,
        ),
    ] {
        let z = aj(
            D::variable(p, 0),
            D::variable(2., 1),
            0.000085,
            0.000092,
            0.00018,
            390.,
        );
        near(z.val, value);
        near(z.d1[0], dp);
        near(z.d2[0][0], dpp);
        let (_, g) = TapeScope::value_and_gradient(&[p, 2.], |x| {
            aj(x[0], x[1], 0.000085, 0.000092, 0.00018, 390.)
        });
        near(g[0], dp);
        near(g[1], z.d1[1]);
    }
}

#[test]
fn raw_multipower_sums_use_gaussian_absolute_moments() {
    // Direct half-normal integrals give μ(4/3)^3 and μ(1)^4.
    for scale in [1., 1e-10, 1e130] {
        let z = evaluate_barndorff_nielsen_multipower_variation_clt(
            &BarndorffNielsenMultipowerVariationCltSpec {
                raw_tripower_quarticity_sum: 0.5735681199645477 * scale * scale,
                raw_quadpower_quarticity_sum: 0.4052847345693511 * scale * scale,
                realized_bipower_variation_bv: scale,
                total_realized_variance_rv: scale * 1.25,
                intraday_sample_count_n: 78.,
            },
        );
        near(z.normalized_tripower_quarticity_tpq, scale * scale);
        near(z.normalized_quadpower_quarticity_qpq, scale * scale);
        near(z.optimal_multipower_quarticity_iq, scale * scale);
        near(
            z.multipower_clt_jump_z_statistic,
            0.2 * (78. / 0.608_993_753_862_133_f64).sqrt(),
        );
    }
}

#[test]
fn nearest_neighbor_estimators_recover_iid_gaussian_population_moments() {
    // Integrate x^q against 6F(1−F)f for the median and 2(1−F)f for the
    // minimum, with F,f the half-normal cdf and density.
    for n in [78., 390.] {
        for scale in [1., 1e-10, 1e100] {
            let v = evaluate_andersen_dobrev_schaumburg_medrv_minrv(
                &AndersenDobrevSchaumburgMedRvSpec {
                    unscaled_median_squared_return_sum: scale * 0.7045437354155758 * (n - 2.) / n,
                    unscaled_minimum_squared_return_sum: scale * 0.3633802276324187 * (n - 1.) / n,
                    unscaled_median_quarticity_sum: scale * scale * 1.0830697477665806 * (n - 2.)
                        / n,
                    total_realized_variance_rv: scale * 1.25,
                    intraday_return_count_n: n,
                },
            );
            near(v.scaled_median_realized_variance_medrv, scale);
            near(v.scaled_minimum_realized_variance_minrv, scale);
            near(v.scaled_median_realized_quarticity_medrq, scale * scale);
            near(
                v.nearest_neighbor_jump_test_z_statistic,
                0.2 * (n / 0.96).sqrt(),
            );
        }
    }
}

#[test]
fn medrv_test_is_independent_of_minrv() {
    type D = Dual2<1>;
    let u = evaluate_andersen_dobrev_schaumburg_medrv_minrv(&AndersenDobrevSchaumburgMedRvSpec {
        unscaled_median_squared_return_sum: D::from_value(0.000125),
        unscaled_minimum_squared_return_sum: D::variable(0.000066, 0),
        unscaled_median_quarticity_sum: D::from_value(5.2e-8),
        total_realized_variance_rv: D::from_value(0.000248),
        intraday_return_count_n: D::from_value(78.),
    });
    assert!(u.scaled_minimum_realized_variance_minrv.d1[0] > 0.);
    assert_eq!(u.nearest_neighbor_jump_test_z_statistic.d1[0], 0.);
}

#[test]
fn aj_scale_and_power_curvature_survive_at_the_quartic_order() {
    type J = Jet1<Jet1<Dual2<1>>>;
    let p: J = Jet1::variable(Jet1::variable(Dual2::variable(4., 0)));
    for scale in [1e-150, 1., 1e150] {
        let v = aj(
            p,
            J::from_f64(2.),
            0.000085 * scale,
            0.000092 * scale,
            0.00018 * scale * scale,
            390.,
        );
        near(v.dv.v.d2[0][0], 18.27301883758182);
        near(v.dv.dv.d2[0][0], 33.47983556535836);
    }
}

#[test]
fn missing_scales_only_disable_the_affected_scores() {
    let h = ht(1., 0., 1.);
    assert_eq!(h.relative_jump_contribution, 1.);
    assert!(h.log_scale_z_tp_statistic.is_nan());
    let a = abd(0., 0., 0.);
    assert_eq!(a.isolated_jump_variation, 0.);
    assert!(a.jump_variation_share.is_nan());
    assert!(a.sequential_jump_test_z_stat.is_nan());
    let q = lm(1., std::f64::consts::FRAC_2_PI, 0.);
    near(q.lee_mykland_l_statistic, 1.);
    assert!(q.gumbel_critical_threshold.is_nan());
    assert!(aj(4., 2., 0.01, 0.015, 0., 390.).is_nan());
}

fn kp<T: Real>(r: T, s: T, bv: T, iq: T) -> KinnebrockPodolskijBipowerCltMetrics<T> {
    evaluate_kinnebrock_podolskij_bipower_clt_variance(&KinnebrockPodolskijBipowerCltSpec {
        first_power_exponent_r: r,
        second_power_exponent_s: s,
        realized_bipower_estimate: bv,
        integrated_quarticity: iq,
        sample_size_n: T::from_f64(390.),
    })
}

#[test]
fn bipower_variance_uses_exact_unequal_power_moments() {
    // Integrate the Gaussian moments in Kinnebrock–Podolskij Example 4.
    for (r, theta) in [
        (0.1, 2.0314527212569224),
        (0.5, 2.3749062142165154),
        (1., 2.608993753862133),
    ] {
        for (r, s) in [(r, 2. - r), (2. - r, r)] {
            let v = kp(r, s, 0.038, 0.0022);
            near(v.clt_variance_constant_theta, theta);
            near(v.relative_efficiency_vs_rv, 2. / theta);
        }
    }
}

#[test]
fn bipower_standard_error_uses_quarticity_and_is_independent_of_interval_center() {
    for scale in [1e-150, 1., 1e150] {
        for center in [0.038, 0.045] {
            let v = kp(1., 1., center * scale, 0.0022 * scale * scale);
            let se = 0.00383632645415012 * scale;
            near(v.asymptotic_bipower_standard_error, se);
            near(v.confidence_interval_half_width, 1.959963984540054 * se);
        }
    }
}

#[test]
fn bipower_shape_derivatives_follow_the_integrated_variance_constraint() {
    type D = Dual2<1>;
    let r = D::variable(0.5, 0);
    let z = kp(
        r,
        D::from_value(2.) - r,
        D::from_value(0.038),
        D::from_value(0.0022),
    )
    .clt_variance_constant_theta;
    near(z.d1[0], 0.8534085797449901);
    near(z.d2[0][0], -1.0017331132048358);
    let (_, g) = TapeScope::value_and_gradient(&[0.5], |x| {
        kp(
            x[0],
            2. - x[0],
            ql_ad::TapeVar::from_f64(0.038),
            ql_ad::TapeVar::from_f64(0.0022),
        )
        .clt_variance_constant_theta
    });
    near(g[0], z.d1[0]);
}

#[test]
fn bipower_quarticity_scale_requires_positive_powers_summing_to_two() {
    for (r, s) in [(1., 1.5), (-0.2, 2.2), (0., 2.)] {
        let v = kp(r, s, 0.038, 0.0022);
        assert!(v.asymptotic_bipower_standard_error.is_nan());
        assert!(v.relative_efficiency_vs_rv.is_nan());
    }
}

#[test]
fn preaveraged_variations_remove_the_same_noise_bias_from_both_sums() {
    // Triangle weight g(x)=min(x,1−x) has ∫g²=1/12 and ∫g'²=1.
    for scale in [1e-150, 1., 1e150] {
        let q = |raw| {
            evaluate_christensen_oomen_podolskij_uhf_preaveraged_jump_test(
                &ChristensenOomenPodolskijUhfJumpSpec {
                    coarse_5min_realized_variance_rv5m: scale,
                    coarse_5min_bipower_variation_bv5m: scale,
                    uhf_preaveraged_quadratic_variation_pqv: raw * scale,
                    uhf_preaveraged_bipower_variation_pbv: 2. * scale,
                    microstructure_noise_adjustment_omega2: scale / 12.,
                    preaveraging_horizon_theta: 1.,
                },
            )
        };
        let same = q(2.);
        near(same.coarse_5min_apparent_jump_share, 0.);
        near(same.uhf_true_jump_variation_share, 0.);
        near(same.uhf_continuous_integrated_variance, scale);
        near(q(3.).spurious_coarse_jump_illusion_wedge, -0.5);
        near(q(1.5).uhf_true_jump_variation_share, -1.);
    }
}

#[test]
fn threshold_variance_conserves_qv_and_only_discards_strict_exceedances() {
    for scale in [1e-150, 1., 1e150] {
        let r = |candidate| {
            evaluate_mancini_threshold_realized_bipower_jump_separation(
                &ManciniThresholdRealizedVarianceSpec {
                    total_realized_variance_rv: scale,
                    bipower_variation_proxy_bv: scale,
                    jump_candidate_squared_sum_jcand: candidate,
                    threshold_multiplier_c_theta: 3.,
                    sampling_interval_delta_n: 0.01,
                    integrated_quarticity_iq: scale * scale,
                },
            )
        };
        let threshold = r(0.).adaptive_truncation_threshold_rn;
        near(threshold, 9. * scale * 0.01_f64.powf(0.98));
        for (x, expected) in [(0., 0.), (threshold, 0.), (scale * 0.25, scale * 0.25)] {
            let v = r(x);
            near(v.separated_jump_variation_jv, expected);
            near(v.threshold_realized_variance_trv, scale - expected);
            near(
                v.trv_vs_bipower_se_reduction,
                (2.608_993_753_862_133_f64.sqrt() - 2_f64.sqrt()) * 0.1 * scale,
            );
        }
    }
}

#[test]
fn modulated_bipower_recovers_constant_variance_under_iid_noise() {
    // Two equal halves per block. Eq. (3.3) gives ν1 = 2θ/3, ν2 = 2/θ.
    let m1sq = std::f64::consts::FRAC_2_PI;
    for theta in [0.5, 1.25] {
        let v1 = 2. * theta / 3.;
        let v2 = 2. / theta;
        for iv in [1e-140, 0.00022, 1e140] {
            for omega in [0., 0.0002 * iv] {
                let raw = m1sq * (v1 * iv + v2 * omega) / (2. * theta);
                let r = evaluate_podolskij_vetter_modulated_bipower_variation(
                    &PodolskijVetterModulatedBipowerSpec {
                        raw_preaveraged_bipower: raw,
                        microstructure_noise_variance: omega,
                        sample_size_n: 10_000.,
                        block_tuning_theta: theta,
                        integrated_quarticity: iv * iv,
                    },
                );
                near(r.noise_bias_correction, v2 * omega / v1);
                near(r.bias_corrected_mbv_variance, iv);
                near(r.annualized_mbv_volatility, (252. * iv).sqrt());
                let norm = (2. * theta * 2.608993753862133).sqrt() / 10.;
                near(
                    r.asymptotic_standard_error,
                    norm * (v1 * iv + v2 * omega) / v1,
                );
            }
        }
    }
}

#[test]
fn activity_signature_limits_distinguish_diffusions_and_jumps() {
    let curve = |vol, jump| {
        evaluate_todorov_tauchen_activity_signature_jump_diffusion(
            &TodorovTauchenActivitySignatureConfig {
                diffusive_volatility: vol,
                jump_activity_scale: jump,
                true_blumenthal_getoor_index: 1.4,
                two_scale_mesh_ratio: 2.,
                evaluation_power_p: 1.8,
            },
        )
    };
    assert_eq!(curve(0.1, 0.).power_exponent_signature_curve, [2.; 4]);
    assert_eq!(
        curve(0.1, 0.2).power_exponent_signature_curve,
        [2., 2., 2., 3.]
    );
    assert_eq!(
        curve(0., 0.2).power_exponent_signature_curve,
        [1.4, 1.4, 2., 3.]
    );
    assert_eq!(curve(0., 0.2).activity_signature_at_p, 1.8);
    assert!(curve(0., 0.).activity_signature_at_p.is_nan());
}

#[test]
fn smoothed_threshold_allocates_one_increment_without_manufacturing_drift() {
    for scale in [1e-140, 1., 1e140] {
        let calc = |increment| {
            evaluate_mancini_reno_threshold_jump_drift(&ManciniRenoThresholdJumpDriftSpec {
                state_rate_level_x: 0.068,
                stationary_mean_level: 0.042,
                raw_quadratic_variation: 3. * scale,
                extreme_increment_squared: increment,
                jump_truncation_threshold: scale,
            })
        };
        near(calc(0.).detected_jump_variation, 0.);
        let v = calc(scale);
        near(v.smooth_threshold_survival_weight, 0.5);
        near(v.detected_jump_variation, 0.5 * scale);
        near(v.threshold_local_diffusion_variance, 2.5 * scale);
        assert!(v.nonlinear_mean_reversion_drift_bps.is_nan());
    }
}

#[test]
fn truncated_power_conditional_score_matches_all_wild_sign_draws() {
    // Retain two squared increments a,b on a 12-observation grid. Drop one jump.
    for scale in [1e-140, 1., 1e140] {
        let (a, b) = (scale, 2. * scale);
        let calc = |rv| {
            evaluate_podolskij_ziggel_truncated_power_jump_test(&PodolskijZiggelTruncatedJumpSpec {
                raw_power_variation_v2: rv,
                truncated_continuous_variation_t2: a + b,
                truncated_quarticity_t4: 12. * (a * a + b * b),
                wild_bootstrap_eta_variance: 0.36,
                sampling_frequency_n: 12.,
            })
        };
        near(calc(a + b).estimated_jump_variation, 0.);
        let rv = a + b + 5. * scale;
        let mut draws = Vec::new();
        for x in [0.4, 1.6] {
            for y in [0.4, 1.6] {
                draws.push(rv - a * x - b * y);
            }
        }
        let mean = draws.iter().sum::<f64>() / 4.;
        let se = (draws.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 4.).sqrt();
        let v = calc(rv);
        near(v.estimated_jump_variation, mean);
        near(v.wild_bootstrap_asymptotic_se, se);
        near(v.standardized_pz_jump_statistic, mean / se);
        near(v.jump_quadratic_variation_share, 5. / 8.);
    }
}

#[test]
fn raw_bipower_jump_contrast_includes_the_neighbors_of_separated_jumps() {
    // Var(|Z|)/E|Z|^4 from the adjacent increments plus the RV jump term.
    for scale in [1e-140, 1., 1e140] {
        let report = |bv, vj| {
            evaluate_veraart_jump_quadratic_variation_inference(
                &VeraartJumpQuadraticVariationSpec {
                    realized_variance_rv: scale,
                    realized_bipower_variation_bv: bv * scale,
                    integrated_quarticity_iq: scale * scale,
                    jump_spot_variance_product_vj: vj * scale * scale,
                    intraday_observations: 390.,
                },
            )
        };
        let null = report(1., 0.);
        near(null.jump_quadratic_variation, 0.);
        near(null.jump_clt_variance_share, 0.);
        near(null.veraart_jump_t_statistic, 0.);
        let v = report(1.125, 0.25);
        let jump = 2.896604773477443 * 0.25;
        let var = (0.608993753862133 + jump) / 390.;
        near(v.veraart_asymptotic_variance, var * scale * scale);
        near(v.veraart_jump_t_statistic, -0.125 / var.sqrt());
        near(v.jump_clt_variance_share, jump / (390. * var));
    }
}

#[test]
fn hawkes_stationarity_is_not_imposed_by_perturbing_excitation() {
    let r = |a, b| {
        evaluate_boswijk_laeven_lalu_self_exciting_jump_test(
            &BoswijkLaevenLaluSelfExcitingJumpSpec {
                baseline_jump_intensity: 0.012,
                self_excitation_alpha: a,
                intensity_decay_beta: b,
                realized_jump_autocovariation: 0.,
                diffusive_continuation_variance: 1.,
            },
        )
    };
    let poisson = r(0., 0.2);
    near(poisson.stationary_jump_intensity, 0.012);
    near(poisson.endogenous_jump_cluster_share, 0.);
    let subcritical = r(0.19, 0.2);
    near(subcritical.hawkes_branching_ratio, 0.95);
    near(subcritical.stationary_jump_intensity, 0.24);
    assert!(subcritical.self_excitation_t_statistic.is_nan());
    assert!(r(0.2, 0.2).stationary_jump_intensity.is_nan());
}

#[test]
fn multipower_limit_separates_consistency_from_the_clt_condition() {
    let v = evaluate_barndorff_nielsen_shephard_winkel_levy_multipower_variation(
        &BarndorffNielsenShephardWinkelMpvConfig {
            integrated_diffusive_variance: 0.032,
            integrated_quarticity: 0.0014,
            blumenthal_getoor_jump_index: 0.85,
            max_adjacent_power_order: 0.50,
            intraday_sampling_frequency: 78.,
        },
    );
    near(v.realized_multipower_variation, 0.032);
    near(v.clt_robustness_margin, 0.5 - 0.85 / 1.15);
    assert!(v.finite_sample_jump_activity_bias.is_nan());
    assert!(v.asymptotic_mpv_clt_variance.is_nan());
}

#[test]
fn tripower_contrast_adds_jump_variance_only_when_present() {
    // Sum the lag-0,1,2 covariances of three 2/3-power Gaussian increments.
    let theta = 1.0613103328347295;
    for scale in [1e-140, 1., 1e140] {
        for vj in [0., 0.25] {
            let v = evaluate_veraart_realized_multipower_variation_stochastic_volatility(
                &VeraartJumpPartInferenceConfig {
                    total_realized_variance: 1.2 * scale,
                    multipower_continuous_variation: scale,
                    diffusive_integrated_quarticity: scale * scale,
                    jump_modulated_quarticity: vj * scale * scale,
                    intraday_observation_count: 78.,
                },
            );
            let se = ((theta + 2. * vj) / 78.).sqrt();
            near(v.veraart_jump_variation_std_error, se * scale);
            near(v.studentized_jump_part_statistic, 0.2 / se);
            near(
                v.jump_presence_variance_inflation_ratio,
                1. + 2. * vj / theta,
            );
        }
    }
}

#[test]
fn lee_hannig_uses_the_absolute_maximum_gumbel_law() {
    let r = |ratio| {
        evaluate_lee_hannig_infinite_activity_levy_small_jump_test(&LeeHannigSmallJumpTestSpec {
            standardized_intraday_return: ratio,
            local_bipower_volatility: 0.19,
            levy_activity_index_beta: 1.25,
            intraday_observations_count: 390.,
            gumbel_threshold_multiplier: 2.97,
        })
    };
    near(r(0.).large_jump_exceedance_score, 0.);
    let v = r(4.35);
    near(v.gumbel_centered_jump_statistic, 4.559393211225747);
    near(v.large_jump_exceedance_score, 4.559393211225747 - 2.97);
    assert!(v.infinite_activity_small_jump_share.is_nan());
    assert!(v.jump_decomposed_spot_variance.is_nan());
}

#[test]
fn one_day_of_realized_moments_cannot_identify_a_volatility_model() {
    let r = |bv| {
        evaluate_todorov_multipower_characteristic_jump_stochastic_vol(
            &TodorovCharacteristicJumpStochVolSpec {
                realized_quadratic_variation: 0.032,
                realized_bipower_variation: bv,
                realized_tripower_quarticity: 0.0014,
                characteristic_transform_frequency: 2.5,
                diffusive_variance_autocorrelation: 0.76,
            },
        )
    };
    for bv in [0.032, 0.035] {
        let equal = r(bv);
        near(equal.filtered_jump_variation_intensity, 0.);
        near(equal.jump_robust_integrated_variance, bv);
        assert!(equal.estimated_vol_of_vol_parameter.is_nan());
        assert!(equal.gmm_characteristic_efficiency_score.is_nan());
    }
    near(r(0.025).filtered_jump_variation_intensity, 0.007);
}

#[test]
fn hawkes_stationary_intensity_retains_near_critical_sensitivities() {
    type D = Dual2<1>;
    let z = evaluate_boswijk_laeven_lalu_self_exciting_jump_test(
        &BoswijkLaevenLaluSelfExcitingJumpSpec {
            baseline_jump_intensity: D::from_value(1.),
            self_excitation_alpha: D::variable(0.99, 0),
            intensity_decay_beta: D::from_value(1.),
            realized_jump_autocovariation: D::from_value(0.),
            diffusive_continuation_variance: D::from_value(0.),
        },
    )
    .stationary_jump_intensity;
    near(z.val, 100.);
    near(z.d1[0], 10_000.);
    near(z.d2[0][0], 2e6);
}

#[test]
fn noisy_bipower_reports_signed_variance_and_rejects_an_undefined_volatility() {
    let v = evaluate_podolskij_vetter_modulated_bipower_variation(
        &PodolskijVetterModulatedBipowerSpec {
            raw_preaveraged_bipower: 0.,
            microstructure_noise_variance: 0.1,
            sample_size_n: 10_000.,
            block_tuning_theta: 1.,
            integrated_quarticity: 0.01,
        },
    );
    near(v.bias_corrected_mbv_variance, -0.3);
    assert!(v.annualized_mbv_volatility.is_nan());
    assert!(v.asymptotic_standard_error.is_nan());
}

#[test]
fn log_interval_uses_the_supplied_narrow_critical_value() {
    type D = Dual2<1>;
    let v = evaluate_barndorff_nielsen_shephard_realized_quarticity_iv_ci(
        &BarndorffNielsenShephardRealizedQuarticitySpec {
            realized_variance_rv: D::one(),
            realized_quarticity_rq: D::one(),
            intraday_sampling_frequency_m: D::from_value(50.),
            first_order_autocovariance_gamma1: D::zero(),
            normal_critical_z_alpha: D::variable(0.25, 0),
        },
    );
    near(v.log_transformed_iv_upper_bound.val, 0.05_f64.exp());
    near(v.log_transformed_iv_lower_bound.val, (-0.05_f64).exp());
    near(v.log_transformed_iv_upper_bound.d1[0], 0.2 * 0.05_f64.exp());
}

#[test]
fn state_space_filter_accepts_a_measurement_much_more_precise_than_the_prior() {
    for rv in [1e-10, 1e-20, 1e-100] {
        let v = evaluate_barndorff_nielsen_shephard_realized_volatility_error_clt(
            &BarndorffNielsenShephardRvErrorCltSpec {
                realized_variance: rv,
                realized_fourth_power_sum: 3. * rv * rv / 78.,
                intraday_intervals_m: 78.,
                prior_integrated_variance_uncertainty: 1.,
                prior_integrated_variance_mean: 1.,
            },
        );
        let error = 2. * rv * rv / 78.;
        near(v.filtered_integrated_variance, (rv + error) / (1. + error));
    }
}
