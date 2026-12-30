use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_dml::*;

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 5e-12 * (1. + expected.abs()),
        "{actual} vs {expected}"
    );
}

fn checkpointed<T: Real>(
    spot: T,
    vol: T,
    strike: f64,
    skew: f64,
    steps: usize,
    checkpoints: usize,
) -> GlassermanMalliavinCheckpointedMcReport<T> {
    let c = T::from_f64;
    evaluate_glasserman_malliavin_checkpointed_aad(&GlassermanMalliavinCheckpointedMcSpec {
        spot,
        strike: c(strike),
        rate: c(0.02),
        div_yield: c(0.),
        base_vol: vol,
        local_vol_skew: c(skew),
        expiry: c(1.),
        num_steps: steps,
        num_checkpoints: checkpoints,
    })
}

#[test]
fn constant_volatility_checkpoint_and_digital_greeks_match_black() {
    // At the money with zero log drift, d2 = 0 and d1 = sigma.
    let df = (-0.02_f64).exp();
    let delta = ql_math::norm_cdf(0.2);
    let density = df / std::f64::consts::TAU.sqrt();
    for (steps, checkpoints) in [(1, 1), (8, 2), (11, 3), (32, 13)] {
        let r = checkpointed(100., 0.2, 100., 0., steps, checkpoints);
        close(r.call_price, 100. * (delta - 0.5 * df));
        close(r.digital_call_price, 0.5 * df);
        close(r.checkpointed_delta, delta);
        close(r.checkpointed_vega, 100. * density);
        close(r.vibrato_digital_delta, density / 20.);
        close(r.vibrato_digital_vega, -density);
        assert_eq!(r.checkpoint_vs_full_tape_max_error, 0.);
    }
    close(checkpointed(100., 0.2, 1., 0., 8, 2).digital_call_price, df);
}

#[test]
fn independent_reverse_sweeps_match_both_price_jets_with_local_skew() {
    for checkpoints in [1, 3, 7] {
        let r = checkpointed(
            Dual2::<2>::variable(100., 0),
            Dual2::variable(0.2, 1),
            104.,
            0.6,
            8,
            checkpoints,
        );
        for (price, delta, vega) in [
            (r.call_price, r.checkpointed_delta, r.checkpointed_vega),
            (
                r.digital_call_price,
                r.vibrato_digital_delta,
                r.vibrato_digital_vega,
            ),
        ] {
            for (i, slope) in [delta, vega].into_iter().enumerate() {
                close(slope.val, price.d1[i]);
                for j in 0..2 {
                    close(slope.d1[j], price.d2[i][j]);
                }
            }
        }
        assert_eq!(
            r.checkpointed_delta.into_parts(),
            r.full_tape_delta.into_parts()
        );
        assert_eq!(
            r.checkpointed_vega.into_parts(),
            r.full_tape_vega.into_parts()
        );
    }
    let _guard = TapeScope::guard();
    let vol = TapeScope::with_active(|t| t.input(0.2));
    let r = checkpointed(TapeVar::from_f64(100.), vol, 104., 0.6, 8, 3);
    close(
        TapeScope::gradient_from(r.digital_call_price).gradient(vol),
        r.vibrato_digital_vega.val(),
    );
}

#[test]
fn smoothed_digital_estimators_agree_with_integrated_logistic_payoff_and_variances() {
    let c = Dual2::<1>::from_value;
    let solve = |width, unit, gamma| {
        evaluate_glasserman_savine_hybrid_pw_lrm_and_dml(&GlassermanSavineHybridPwLrmSpec {
            spot: Dual2::variable(100. * unit, 0),
            strike: c(100. * unit),
            rate: c(0.02),
            div_yield: c(0.),
            volatility: c(0.2),
            expiry: c(1.),
            digital_smoothing_eps: c(width * unit),
            dml_differential_weight_gamma: c(gamma),
        })
    };
    // Independent midpoint integration on 40,000 equal Gaussian-coordinate intervals.
    for unit in [1., 1e-80, 1e80] {
        let r = solve(0.5, unit, 1.);
        close(r.exact_bs_digital_delta.val * unit, 0.0195521346987728);
        close(r.pathwise_digital_delta.val * unit, 0.019532070449401875);
        close(r.lrm_score_digital_delta.val * unit, 0.019532070449401875);
        close(
            r.hybrid_pw_lrm_digital_delta.val * unit,
            0.019532070449401875,
        );
        close(r.optimal_hybrid_mixing_lambda.val, 0.08452681290277059);
        close(
            r.pathwise_estimator_variance.val * unit * unit,
            0.006004250579355523,
        );
        close(
            r.lrm_estimator_variance.val * unit * unit,
            0.0002189425441101682,
        );
        close(
            r.hybrid_optimal_variance.val * unit * unit,
            0.0001691983409052557,
        );
    }
    for width in [1e-8, 0.1, 0.5, 4., 25.] {
        let r = solve(width, 1., 0.);
        let pw = r.pathwise_digital_delta;
        let lr = r.lrm_score_digital_delta;
        close(pw.val, lr.val);
        close(pw.d1[0], lr.d1[0]);
        close(pw.d2[0][0], lr.d2[0][0]);
        assert!(r.differential_ml_surrogate_delta_error.all_lanes_finite());
        assert_eq!(
            r.standard_regression_delta_error.into_parts(),
            r.differential_ml_surrogate_delta_error.into_parts()
        );
    }
}

#[test]
fn localized_bel_integrates_the_normal_body_even_for_deep_itm_calls() {
    for strike in [0.25, 10., 50., 100., 200.] {
        let r =
            evaluate_fournie_lasry_lions_malliavin_bel_greeks(&FournieLasryLionsMalliavinBelSpec {
                spot: 100.,
                strike,
                rate: 0.02,
                div_yield: 0.,
                vol: 0.2,
                expiry: 1.,
                localization_bandwidth: 0.5,
            });
        close(r.call_malliavin_delta, r.call_analytic_delta);
        close(r.call_malliavin_gamma, r.call_analytic_gamma);
        close(r.call_malliavin_vega, r.call_analytic_vega);
        close(r.digital_malliavin_delta, r.digital_analytic_delta);
        let d2 = (100. / strike).ln() / 0.2;
        close(
            r.digital_malliavin_gamma,
            -r.digital_analytic_delta * (1. + d2 / 0.2) / 100.,
        );
        if strike == 100. {
            assert!((r.localization_variance_reduction_ratio - 4.525736).abs() < 2e-6);
        }
    }
}

#[test]
fn importance_strata_use_conditional_moments_of_the_shifted_normal() {
    // Independent truncated-lognormal formulas for each equal-mass stratum.
    for (m, gain) in [
        (1, 1.),
        (2, 1.2060009411577648),
        (8, 11.403955218026123),
        (16, 54.892644594270834),
    ] {
        let c = Dual2::<2>::from_value;
        let r = evaluate_glasserman_saddlepoint_is_and_stratified_lhs_aad(
            &GlassermanSaddlepointIsStratifiedLhsSpec {
                spot: Dual2::variable(100., 0),
                deep_otm_strike: c(130.),
                risk_free_rate: c(0.03),
                volatility: Dual2::variable(0.2, 1),
                maturity: c(1.),
                num_strata: m,
            },
        );
        let price = r.importance_sampled_call_price;
        close(r.optimal_drift_shift_theta_star.val, 1.8378735266531612);
        close(price.val, 1.3576701803001356);
        close(price.val, r.analytical_bs_call_price.val);
        close(price.d1[0], r.is_pathwise_delta.val);
        close(price.d1[1], r.is_likelihood_ratio_vega.val);
        close(price.d2[0][1], r.is_likelihood_ratio_vega.d1[0]);
        close(r.is_second_moment.val, 3.0313607101563567);
        close(r.naive_mc_second_moment.val, 33.30922930241037);
        close(r.is_variance_reduction_factor.val, 26.484439429358044);
        assert!((r.stratified_lhs_variance_reduction_factor.val / gain - 1.).abs() < 1e-10);
    }
}

#[test]
fn mlmc_pilot_retains_the_smoothed_payoff_below_the_strike() {
    let c = Dual2::<1>::from_value;
    let r = evaluate_giles_capriotti_multilevel_mc_aad(&GilesCapriottiMultilevelMcAadSpec {
        spot: Dual2::variable(100., 0),
        strike: c(1e8),
        rate: c(0.03),
        volatility: c(0.2),
        local_vol_skew: c(-0.2),
        maturity: c(1.),
        base_steps_m0: 8,
        target_rmse_epsilon: c(0.01),
    });
    let x = r.mlmc_telescoping_price;
    assert!((x.val / (2.5e-17 * (-0.03_f64).exp()) - 1.).abs() < 2e-6);
    assert!(r.mlmc_telescoping_delta.val > 0.);
    assert!((r.mlmc_telescoping_delta.val / x.d1[0] - 1.).abs() < 1e-12);
    close(
        r.mlmc_cost_speedup_factor.val,
        r.standard_mc_computational_cost.val / r.total_mlmc_computational_cost.val,
    );
}

#[test]
fn mlmc_pilot_tracks_the_input_spot_and_signed_volatility_derivatives() {
    let c = Dual2::<2>::from_value;
    for (spot, vol) in [(1e-12, 0.2), (100., -0.2)] {
        let r = evaluate_giles_capriotti_multilevel_mc_aad(&GilesCapriottiMultilevelMcAadSpec {
            spot: Dual2::variable(spot, 0),
            strike: c(spot),
            rate: c(0.03),
            volatility: Dual2::variable(vol, 1),
            local_vol_skew: c(-0.2),
            maturity: c(1.),
            base_steps_m0: 8,
            target_rmse_epsilon: c(0.01),
        });
        let price = r.mlmc_telescoping_price;
        close(r.mlmc_telescoping_delta.val, price.d1[0]);
        close(r.mlmc_telescoping_vega.val, price.d1[1]);
        close(r.mlmc_telescoping_vega.d1[0], price.d2[1][0]);
    }
}

#[test]
fn power_quote_hedges_differentiate_the_actual_smile_and_power_payoff() {
    let c = Dual2::<3>::from_value;
    for (power, strike, vols, expiry) in [
        (1.2, 105., [0.22, 0.2, 0.21], 1.),
        (1., 100., [2e-8; 3], 1.),
        (2., 10000., [0.2, 0.21, 0.2], 1.),
        (-1., 0.01, [0.2; 3], 1.),
        (0., 1., [0.2; 3], 1.),
        (1., 100., [0.2; 3], 0.),
    ] {
        let r = evaluate_ift_calibrated_exotic_quote_hedge(&IftCalibratedExoticHedgeSpec {
            spot: c(100.),
            risk_free_rate: c(0.),
            expiry: c(expiry),
            calibration_strikes: [90., 100., 110.].map(c),
            market_implied_vols: std::array::from_fn(|i| Dual2::variable(vols[i], i)),
            exotic_strike: c(strike),
            exotic_power_p: c(power),
        });
        let price = r.exotic_option_price;
        if power == 0. || expiry == 0. {
            assert_eq!(price.val, 0.);
        }
        if power == -1. {
            // E[1/S_T] = exp(sigma²)/S, with log standard deviation sigma.
            close(
                price.val,
                0.01 * (0.04_f64.exp() * ql_math::norm_cdf(0.3) - ql_math::norm_cdf(0.1)),
            );
        }
        for (i, hedge) in r.market_quote_vega_hedges.iter().enumerate() {
            close(hedge.val, price.d1[i]);
        }
    }
}

#[test]
fn unrepresentable_pilot_dimensions_do_not_wrap_or_allocate() {
    let r = evaluate_giles_capriotti_multilevel_mc_aad(&GilesCapriottiMultilevelMcAadSpec {
        spot: 100.,
        strike: 100.,
        rate: 0.03,
        volatility: 0.2,
        local_vol_skew: 0.,
        maturity: 1.,
        base_steps_m0: usize::MAX,
        target_rmse_epsilon: 0.01,
    });
    assert!(r.mlmc_telescoping_price.is_nan());
    if usize::BITS > 53 {
        let is = evaluate_glasserman_saddlepoint_is_and_stratified_lhs_aad(
            &GlassermanSaddlepointIsStratifiedLhsSpec {
                spot: 100.,
                deep_otm_strike: 130.,
                risk_free_rate: 0.03,
                volatility: 0.2,
                maturity: 1.,
                num_strata: usize::MAX,
            },
        );
        close(is.importance_sampled_call_price, 1.3576701803001356);
        assert!(is.stratified_lhs_variance_reduction_factor.is_nan());
    }
}

fn bel<T: Real>(
    spot: T,
    strike: T,
    vol: f64,
    expiry: f64,
) -> FournieLasryLionsMalliavinBelReport<T> {
    evaluate_fournie_lasry_lions_malliavin_bel_greeks(&FournieLasryLionsMalliavinBelSpec {
        spot,
        strike,
        rate: T::zero(),
        div_yield: T::zero(),
        vol: T::from_f64(vol),
        expiry: T::from_f64(expiry),
        localization_bandwidth: T::from_f64(0.5),
    })
}

#[test]
fn bel_respects_cash_units_and_vanishing_log_widths() {
    for (vol, t) in [(0.2_f64, 1_f64), (1e-8, 1e-12), (1e-10, 1e-14)] {
        let w = vol * t.sqrt();
        let phi = ql_math::norm_pdf(0.5 * w);
        for spot in [1e-100, 1e-16, 100., 1e90] {
            let r = bel(spot, spot, vol, t);
            close(r.call_malliavin_delta, ql_math::norm_cdf(0.5 * w));
            close(r.call_analytic_delta, r.call_malliavin_delta);
            close(r.call_malliavin_vega / spot / t.sqrt(), phi);
            close(r.call_malliavin_gamma * spot * w, phi);
            close(r.call_analytic_gamma * spot * w, phi);
            close(r.digital_malliavin_delta * spot * w, phi);
            close(r.digital_malliavin_gamma * spot * w * spot, -0.5 * phi);
            assert!(r.localization_variance_reduction_ratio.is_finite());
        }
    }
}

#[test]
fn bel_low_volatility_has_no_spurious_intrinsic_curvature() {
    for (strike, expected_delta) in [(1., 1.), (200., 0.)] {
        let r = bel(100., strike, 1e-8, 1.);
        close(r.call_malliavin_delta, expected_delta);
        close(r.call_malliavin_gamma, 0.);
        close(r.call_malliavin_vega, 0.);
        close(r.digital_malliavin_delta, 0.);
        close(r.digital_malliavin_gamma, 0.);
        if strike < 100. {
            // The localized delta tends to the stock's growth. Var ≈ σ².
            let expected = 0.99_f64.powi(2);
            assert!((r.localization_variance_reduction_ratio * 1e-32 - expected).abs() < 1e-10);
        }
    }
}

#[test]
fn bel_zero_time_and_zero_volatility_respect_the_forward_kink() {
    for (vol, t) in [(0., 1.), (0.2, 0.)] {
        for (strike, delta) in [(95., 1.), (100., 0.5), (105., 0.)] {
            let r = bel(100., strike, vol, t);
            close(r.call_malliavin_delta, delta);
            close(r.call_analytic_delta, delta);
            let vega = if t > 0. && strike == 100. {
                100. * ql_math::norm_pdf(0.)
            } else {
                0.
            };
            close(r.call_malliavin_vega, vega);
            close(r.call_analytic_vega, vega);
            if strike == 100. {
                assert!(r.digital_malliavin_delta.is_nan());
                assert!(r.digital_malliavin_gamma.is_nan());
            } else {
                close(r.digital_malliavin_delta, 0.);
                close(r.digital_malliavin_gamma, 0.);
            }
            if strike == 100. && t > 0. {
                assert!(r.call_malliavin_gamma.is_nan());
                assert!(r.call_analytic_gamma.is_nan());
            } else {
                close(r.call_malliavin_gamma, 0.);
            }
            assert!(r.localization_variance_reduction_ratio.is_nan());
        }
    }
}

#[test]
fn bel_localization_matches_direct_score_variances_at_small_bandwidth_and_in_the_tail() {
    // Independent high-precision quadrature in the original normal coordinate.
    for (threshold, band, expected) in [
        (0., 1e-4, 5.574107492694897),
        (1., 0.01, 3.0214093319742795),
        (8., 0.5, 1.7859331871113283),
        (40., 0.5, 2.0078967901316363),
    ] {
        let r =
            evaluate_fournie_lasry_lions_malliavin_bel_greeks(&FournieLasryLionsMalliavinBelSpec {
                spot: 1.,
                strike: (threshold * 0.2_f64 - 0.02).exp(),
                rate: 0.,
                div_yield: 0.,
                vol: 0.2,
                expiry: 1.,
                localization_bandwidth: band,
            });
        close(r.localization_variance_reduction_ratio, expected);
    }
}

#[test]
fn bel_delta_pullbacks_match_gamma_and_its_slope() {
    for (s, k, vol, t) in [
        (100., 104., 0.2, 1.),
        (1e-60, 1e-60, 1e-8, 1e-12),
        (1e55, 1e55, 0.2, 0.5),
    ] {
        let r = bel(
            Dual2::<1>::variable(1., 0) * s,
            Dual2::from_value(k),
            vol,
            t,
        );
        for (delta, gamma) in [
            (r.call_malliavin_delta, r.call_malliavin_gamma),
            (r.digital_malliavin_delta, r.digital_malliavin_gamma),
        ] {
            close(delta.d1[0], gamma.val * s);
            close(delta.d2[0][0], gamma.d1[0] * s);
        }
        assert!(r.localization_variance_reduction_ratio.all_lanes_finite());
    }
}
