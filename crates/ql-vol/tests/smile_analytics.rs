use ql_ad::{Dual2, Real};
use ql_vol::*;

#[test]
fn the_three_right_wing_reports_obey_lees_moment_identity() {
    for p in [0., 0.125, 1., 1e12, 1e100, f64::INFINITY] {
        let a = evaluate_benaim_friz_regular_variation_smile_wing(
            &BenaimFrizRegularVariationSmileSpec {
                extreme_log_moneyness_k: 1.,
                tail_regular_variation_index_p: p,
                regular_variation_prefactor_alpha: 0.,
                maturity_years: 2.,
                baseline_atm_total_variance: 0.04,
            },
        );
        let b = evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile(
            &FrizGerholdGulisashviliSturmWingSpec {
                wing_log_moneyness: 1.,
                critical_moment_exponent: 1. + p,
                vol_of_vol: 0.5,
                spot_vol_correlation: -0.6,
                maturity_years: 2.,
            },
        );
        for slope in [a.lee_asymptotic_wing_slope, b.leading_lee_wing_slope * 2.] {
            if p == 0. {
                assert_eq!(slope, 2.);
            } else if p == f64::INFINITY {
                assert_eq!(slope, 0.);
            } else {
                let recovered = 0.5 / slope + slope / 8. - 0.5;
                assert!((recovered / p - 1.).abs() < 2e-14, "p={p}, slope={slope}");
            }
        }
        if p > 0. && p.is_finite() {
            let g =
                evaluate_gulisashvili_asymptotic_wing_tail_smile(&GulisashviliWingTailSmileSpec {
                    extreme_log_moneyness: 1.,
                    tail_critical_moment_p: p,
                    tail_log_exponent_alpha: 0.,
                    tail_scale_constant: 0.,
                    maturity_years: 2.,
                });
            let root = g.leading_lee_wing_slope;
            assert!((root * root / a.lee_asymptotic_wing_slope - 1.).abs() < 1e-14);
            assert!(
                (2. * g.subleading_tail_coefficient * p.sqrt() * (1. + p).sqrt() / root - 1.).abs()
                    < 1e-14
            );
        }
    }
}

#[test]
fn heston_small_time_expansion_keeps_the_deterministic_and_uncorrelated_limits() {
    let v = 0.04;
    let vol = 0.2;
    for xi in [0., 0.3] {
        let r = evaluate_forde_jacquier_lee_small_time_heston_smile(
            &FordeJacquierLeeSmallTimeSmileSpec {
                spot_variance_v0: v,
                long_run_variance_theta: v,
                mean_reversion_kappa: 2.,
                vol_of_var_sigma: xi,
                spot_vol_correlation_rho: 0.,
            },
        );
        // Forde, Jacquier & Lee, Corollary 4.3. Keep quadratic strike
        // terms in the leading smile and linear terms in the time slope.
        let leading = vol + xi * xi * 0.01 / (24. * v * vol);
        let slope = -xi * xi / (24. * vol);
        assert!((r.otm_3m_implied_vol - (leading + 0.25 * slope)).abs() < 1e-14);
    }
}

fn atom<T: Real>(p: T, k: f64) -> DeMarcoHillairetJacquierAtomSmileMetrics<T> {
    let c = T::from_f64;
    evaluate_de_marco_hillairet_jacquier_atom_zero_smile(&DeMarcoHillairetJacquierAtomSmileSpec {
        atom_at_zero_probability: p,
        negative_log_moneyness_depth: c(k),
        continuous_tail_density_exponent: c(2.4),
        maturity_years: c(2.),
        diffusive_atm_volatility: c(0.22),
    })
}

#[test]
fn atom_at_zero_sets_the_quantile_and_maximal_left_slope() {
    let p = 0.025;
    let q = -1.959_963_984_540_054;
    let k = 1e8;
    let r = atom(p, k);
    assert!((r.atom_second_order_variance_correction / (2. * k).sqrt() - q).abs() < 2e-14);
    assert!((r.atom_adjusted_otm_put_vol * 2_f64.sqrt() - (2. * k).sqrt() - q).abs() < 3e-4);
    let half = atom(0.5, k);
    assert_eq!(half.atom_second_order_variance_correction, 0.);
}

#[test]
fn atom_smile_reprices_the_martingale_mixture_and_differentiates_it() {
    let (p, k) = (0.025, 0.55_f64);
    let r = atom(p, k);
    let strike = (-k).exp();
    let base = r.atom_adjusted_otm_put_vol - r.default_atom_vol_uplift;
    let expected =
        p * strike + (1. - p) * black76_undiscounted(1. / (1. - p), strike, base, 2., false);
    let actual = black76_undiscounted(1., strike, r.atom_adjusted_otm_put_vol, 2., false);
    assert!((expected - actual).abs() < 1e-14);
    let d = atom(Dual2::<1>::variable(p, 0), k).atom_adjusted_otm_put_vol;
    let h = 1e-5;
    let (up, dn) = (
        atom(p + h, k).atom_adjusted_otm_put_vol,
        atom(p - h, k).atom_adjusted_otm_put_vol,
    );
    assert!((d.d1[0] - (up - dn) / (2. * h)).abs() < 1e-6);
    assert!((d.d2[0][0] - (up - 2. * d.val() + dn) / (h * h)).abs() < 1e-4);
}

#[test]
fn short_mean_reversion_keeps_variance_and_the_time_weighted_skew() {
    let c = Dual2::<1>::from_f64;
    let r = evaluate_gobet_miri_asymptotic_time_dependent_heston_smile(
        &GobetMiriTimeDependentHestonSpec {
            initial_variance: c(0.04),
            long_run_variance: c(0.1),
            mean_reversion_speed: Dual2::variable(1e-10, 0),
            initial_vol_of_vol: c(0.3),
            vol_of_vol_time_slope: c(0.06),
            spot_vol_correlation: c(-0.5),
            log_moneyness: c(0.),
            maturity_years: c(1.),
        },
    );
    let v = r.integrated_average_variance;
    assert!((v.val() - 0.04 - 3e-12).abs() < 1e-15);
    assert!((v.d1[0] - 0.03).abs() < 3e-12);
    assert!((v.d2[0][0] + 0.02).abs() < 3e-12);
    // As kappa vanishes, the normalized kernel tends to 2(1-s).
    assert!((r.effective_time_weighted_vol_of_vol.val() - 0.32).abs() < 1e-11);
    assert!((r.asymptotic_skew_slope.val() + 0.2).abs() < 1e-10);
}

#[test]
fn forward_variance_uses_the_actual_short_horizon_and_integrated_variance_increment() {
    let near = 0.02;
    let far = near + 1e-7;
    let dt = 1. / 365.;
    let r = evaluate_britten_jones_neuberger_option_implied_stochastic_vol(
        &BrittenJonesNeubergerImpliedVolSpec {
            near_maturity_implied_variance: near,
            far_maturity_implied_variance: far,
            forward_horizon_years: dt,
            vol_of_variance: 0.,
            log_moneyness: 0.,
        },
    );
    assert_eq!(r.model_free_forward_variance, (far - near) / dt);
    assert_eq!(
        r.bjn_stochastic_forward_implied_vol,
        r.model_free_forward_variance.sqrt()
    );
}

#[test]
fn vanna_volga_preserves_all_three_pillars_and_a_flat_smile() {
    for (rr, bf) in [(0., 0.), (-0.018, 0.0085)] {
        for (x, expected) in [
            (-0.08, 0.115 + bf - rr * 0.5),
            (0., 0.115),
            (0.08, 0.115 + bf + rr * 0.5),
        ] {
            let r = evaluate_castagna_mercurio_consistent_vanna_volga_fx_smile(
                &CastagnaMercurioVannaVolgaSpec {
                    log_moneyness: x,
                    atm_implied_volatility: 0.115,
                    risk_reversal_25d: rr,
                    butterfly_25d: bf,
                    pillar_log_moneyness_width: 0.08,
                },
            );
            assert!(
                (r.consistent_vanna_volga_vol - expected).abs() < 1e-14,
                "{r:?}"
            );
        }
    }
}

#[test]
fn free_boundary_report_prices_a_positive_normal_smile_at_high_correlation() {
    let r = evaluate_antonov_konikov_spector_free_boundary_sabr_smile(
        &AntonovKonikovSpectorFreeSabrSpec {
            forward_rate: 0.008,
            strike_rate: -0.002,
            initial_sabr_alpha: 0.001,
            cev_backbone_beta: 0.25,
            vol_of_vol_nu: 1.,
            rate_vol_correlation_rho: 0.95,
        },
    );
    assert!(r.bachelier_normal_implied_vol_bps > 0.);
    let c = bachelier_price(
        0.008,
        -0.002,
        r.bachelier_normal_implied_vol_bps / 1e4,
        1.,
        1.,
        true,
    );
    assert!((c * 1e4 - r.bachelier_payer_option_price_bps).abs() < 1e-11);
    assert!(c >= 0.01);
}

#[test]
fn reported_derivatives_match_the_active_smile_branch() {
    let c = Dual2::<1>::from_f64;
    let f = evaluate_fukasawa_normalizing_transformation_smile(&FukasawaNormalizingSmileSpec {
        log_moneyness: Dual2::variable(1., 0),
        atm_implied_volatility: c(0.15),
        atm_smile_skew: c(-0.2),
        atm_smile_curvature: c(0.01),
        maturity_years: c(1.),
    });
    assert_eq!(
        f.normalizing_jacobian.val(),
        f.normalizing_coordinate_d2.d1[0]
    );
    let t = evaluate_tehranchi_long_maturity_asymptotic_smile(&TehranchiLongMaturitySmileSpec {
        asymptotic_infinite_variance: c(0.04),
        log_moneyness_k: Dual2::variable(0.5, 0),
        cumulant_skewness_rate: c(-0.05),
        finite_maturity_offset_c1: c(0.01),
        maturity_years: c(5.),
    });
    assert_eq!(
        t.long_horizon_decaying_skew.val(),
        t.long_maturity_implied_volatility.d1[0]
    );
}

#[test]
fn atm_density_margin_can_expose_negative_curvature_in_call_prices() {
    let r = evaluate_durrleman_spot_dynamics_local_implied_vol_surface(
        &DurrlemanImpliedToSpotVolSpec {
            short_atm_implied_vol: 0.2,
            atm_implied_skew: -50.,
            atm_implied_convexity: 0.4,
            atm_term_structure_slope: 0.,
            spot_vol_correlation: -0.5,
        },
    );
    let price = |k: f64| {
        let x = k.ln();
        black76_undiscounted(1., k, 0.2 - 50. * x + 0.2 * x * x, 0.25, true)
    };
    let h = 1e-5;
    let density = (price(1. + h) + price(1. - h) - 2. * price(1.)) / (h * h);
    let g = density * 0.1 / ql_math::norm_pdf(-0.05);
    assert!(g < 0. && (r.durrleman_butterfly_positivity_margin - g).abs() < 1e-4);
}

#[test]
fn gram_charlier_skew_is_odd_and_vanishes_at_the_center() {
    let r = evaluate_backus_foresi_wu_gram_charlier_yield_option_smile(
        &BackusForesiWuGramCharlierSpec {
            horizon_volatility_std: 0.15,
            standardized_skewness_gamma1: -0.5,
            excess_kurtosis_gamma2: 0.,
            standardized_moneyness_d: 0.,
            maturity_years: 0.25,
        },
    );
    assert_eq!(r.gram_charlier_skew_adjustment, 0.);
    assert_eq!(r.gram_charlier_implied_volatility, 0.3);
}

#[test]
fn short_tenors_do_not_silently_change_report_units() {
    let t = 1. / 365.;
    let right = evaluate_friz_gerhold_gulisashvili_sturm_refined_wing_smile(
        &FrizGerholdGulisashviliSturmWingSpec {
            wing_log_moneyness: 2.,
            critical_moment_exponent: 2.,
            vol_of_vol: 0.1,
            spot_vol_correlation: -0.5,
            maturity_years: t,
        },
    );
    let slope = right.leading_lee_wing_slope * t;
    assert!((0.5 / slope + slope / 8. - 0.5 - 1.).abs() < 1e-14);

    let tail = evaluate_deuschel_friz_jacquier_violante_tail_smile(
        &DeuschelFrizJacquierViolanteTailSmileSpec {
            extreme_log_moneyness_k: 0.35,
            leading_rate_function_ik: 0.42,
            van_vleck_prefactor_ak: 1.,
            laplace_curvature_correction_c2: 0.,
            option_maturity_years: t,
        },
    );
    assert!((tail.leading_geodesic_variance * t - 0.35 * 0.35 / (2. * 0.42)).abs() < 1e-14);
    let gram = evaluate_backus_foresi_wu_gram_charlier_yield_option_smile(
        &BackusForesiWuGramCharlierSpec {
            horizon_volatility_std: 0.1 * t.sqrt(),
            standardized_skewness_gamma1: 0.,
            excess_kurtosis_gamma2: 0.,
            standardized_moneyness_d: 0.,
            maturity_years: t,
        },
    );
    assert!((gram.annualized_gaussian_volatility - 0.1).abs() < 1e-14);
}

#[test]
fn fukasawa_variance_curvature_at_a_flat_smile_keeps_the_normal_mean_shift() {
    // At a flat smile k(Z) = -s sqrt(T) Z - s² T / 2. A perturbation
    // dσ = k² dγ / 2 gives the variance response s E[k(Z)²].
    let (s, t) = (0.4, 2.);
    let rate = |g| {
        evaluate_fukasawa_normalizing_transformation_smile(&FukasawaNormalizingSmileSpec {
            log_moneyness: 0.,
            atm_implied_volatility: s,
            atm_smile_skew: 0.,
            atm_smile_curvature: g,
            maturity_years: t,
        })
        .normalized_variance_swap_rate
    };
    let h = 1e-6;
    let var = s * s * t;
    assert!(((rate(h) - rate(0.)) / h - s * (var + var * var / 4.)).abs() < 1e-8);
}
