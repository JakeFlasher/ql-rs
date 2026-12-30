use ql_ad::{Dual2, Real};
use ql_curves::*;

#[test]
fn csa_option_has_no_artificial_switch_gain_in_deterministic_limits() {
    let c = Dual2::<1>::from_value;
    for vol in [0., 1e-18, 0.01] {
        let phi = 1. / std::f64::consts::TAU.sqrt();
        let r =
            evaluate_brigo_gregory_multicurrency_csa_ctd(&BrigoGregoryMultiCurrencyCsaCtdSpec {
                domestic_ois_rate: c(0.03),
                foreign_ois_rate: c(0.01),
                xccy_basis_spread: c(0.),
                csa_spread_volatility: Dual2::variable(vol, 0),
                spot_fx: c(1.2),
                maturity_years: c(1.),
                promised_cashflow: c(1e16),
            });
        assert_eq!(r.intrinsic_ctd_collateral_rate.val, 0.03);
        assert!((r.csa_switch_option_rate_pickup_bps.val - vol * phi * 1e4).abs() <= 1e-11 * vol);
        assert!((r.csa_switch_option_rate_pickup_bps.d1[0] - phi * 1e4).abs() < 1e-11);
        let discount = -r.ois_discounted_pv.val * (-vol * phi).exp_m1();
        assert!((r.ctd_valuation_discount.val - discount).abs() <= 1e-14 * discount);

        let strip = evaluate_piterbarg_multi_currency_ctd_collateral_choice_discount(
            &PiterbargMultiCurrencyCtdCollateralSpec {
                domestic_ois_rate_rd: 0.03,
                domestic_collateral_spread_s1: 0.002,
                foreign_synthetic_collateral_spread_s2: 0.002,
                collateral_spread_diff_volatility_sigma_x: vol,
                spread_reversion_speed_kappa_x: 0.,
                maturity_years_t: 1.,
            },
        );
        let mean_width = [0.125_f64, 0.375, 0.625, 0.875]
            .map(f64::sqrt)
            .iter()
            .sum::<f64>()
            / 4.;
        let pickup = vol * mean_width * phi;
        assert!((strip.ctd_collateral_switch_yield_pickup - pickup).abs() <= 1e-15 * pickup);
        assert!((strip.ctd_collateral_discount_factor - (-(0.028 + pickup)).exp()).abs() < 2e-16);
    }
}

#[test]
fn equal_cms_legs_price_the_difference_of_their_normal_shocks() {
    let c = Dual2::<1>::from_value;
    for rho in [1., 1_f64.next_down(), 0.999, -1.] {
        let r =
            evaluate_andersen_piterbarg_lsrm_cms_spread_option(&AndersenPiterbargCmsSpreadSpec {
                cms1_forward_swap_rate_s1: c(0.03),
                cms1_tenor_years_tau1: c(5.),
                cms1_normal_volatility_sigma1: c(0.007),
                cms2_forward_swap_rate_s2: c(0.03),
                cms2_tenor_years_tau2: c(5.),
                cms2_normal_volatility_sigma2: c(0.007),
                swap_rate_correlation_rho12: c(rho),
                leg1_gearing_w1: c(1.),
                leg2_gearing_w2: c(1.),
                spread_strike_k: Dual2::variable(0., 0),
                mean_reversion_kappa: c(0.),
                ois_discount_rate_r: c(0.),
                fixing_horizon_years_t0: c(0.5),
            });
        let width = 0.007 * (1. - rho).sqrt();
        let expected = width / std::f64::consts::TAU.sqrt();
        let pv = r.cms_spread_call_present_value;
        assert!((pv.val - expected).abs() <= expected * 2e-15);
        assert!(pv.all_lanes_finite());
        if width > 0. {
            assert!((pv.d1[0] + 0.5).abs() < 1e-15);
            assert!((pv.d2[0][0] * width * std::f64::consts::TAU.sqrt() - 1.).abs() < 1e-14);
        }
    }
}

#[test]
fn shadow_rate_absorbs_at_the_current_rate_with_no_reversion_or_noise() {
    let r =
        evaluate_kim_wright_shadow_rate_survey_term_premium(&KimWrightShadowRateTermPremiumSpec {
            current_shadow_short_rate_s0: -0.003,
            effective_lower_bound_r_min: 0.,
            mean_reversion_speed_kappa: 0.,
            risk_neutral_long_run_mean_theta_q: 0.05,
            physical_long_run_mean_theta_p: 0.08,
            shadow_rate_volatility_sigma_s: 0.,
            survey_long_run_short_rate_r_surv: 0.03,
            survey_kalman_shrinkage_weight_w: 0.,
            horizon_years_tau: 0.05,
        });
    assert_eq!(r.unconstrained_q_shadow_forward_mean, -0.003);
    assert_eq!(r.survey_anchored_p_shadow_mean, -0.003);
    assert_eq!(r.expected_elb_constrained_short_rate_p, 0.);
    assert_eq!(r.instantaneous_elb_forward_rate_q, 0.);
    assert_eq!(r.zlb_call_option_wedge_bps, 30.);
}

#[test]
fn fx_forward_and_independent_mtm_basis_must_agree_for_zero_residual() {
    let t = 1. / 365.;
    let c = Dual2::<1>::from_value;
    for spot in [1.12, 1.12e-8] {
        let market = spot * (0.012_f64 * t).exp();
        let spec = BrigoXccyMtmBasisCurveSpec {
            spot_fx_s0: c(spot),
            domestic_csa_rate_rd: c(0.04),
            foreign_local_ois_rate_rf: c(0.03),
            fx_forward_quote_f0t: Dual2::variable(market, 0),
            mtm_xccy_par_basis_spread_bm: c(-0.002),
            fx_vol_sigma_s: c(0.1),
            foreign_rate_vol_sigma_rf: c(0.01),
            fx_rate_corr_rho: c(0.5),
            maturity_years_t: c(t),
        };
        let r = evaluate_brigo_xccy_mtm_collateralized_basis_curve(&spec);
        assert!((r.fx_implied_ccy_basis_spread.val - 0.002).abs() < 1e-13);
        assert!((r.fx_implied_foreign_csa_df_pf.val - (-0.028 * t).exp()).abs() < 5e-16);
        let residual = r.covered_interest_parity_residual;
        assert!((residual.val - (market - spot * (0.008 * t).exp())).abs() < 5e-16 * spot);
        assert_eq!(residual.d1[0], 1.);
        assert_eq!(residual.d2[0][0], 0.);
    }
}

#[test]
fn meeting_steps_are_effective_only_from_their_actual_dates() {
    let curve = MeetingDateJumpOisCurve {
        reference_date: ql_time::Date::EPOCH,
        initial_rate: 0.04,
        meeting_times: vec![0.01, 0.07],
        meeting_jumps: vec![0.0025, -0.005],
    };
    for t in [0., 0.005, 0.01, 0.03, 0.07, 0.25] {
        let report = evaluate_darbyshire_central_bank_step_ois_and_turn(
            &DarbyshireCentralBankStepOisTurnSpec {
                current_overnight_ois_r0: 0.04,
                meeting_1_time_years_t1: 0.01,
                meeting_1_expected_step_bps: 25.,
                meeting_2_time_years_t2: 0.07,
                meeting_2_expected_step_bps: -50.,
                turn_of_year_spike_bps: 200.,
                turn_effective_day_weight_tau: 0.,
                horizon_years_t: t,
            },
        );
        assert_eq!(report.turn_of_year_zero_rate_addon_bps, 0.);
        assert!((report.terminal_policy_ois_rate - curve.instantaneous_forward(t)).abs() < 1e-16);
        assert!((report.integrated_step_ois_zero_rate - curve.zero_rate(t)).abs() < 1e-16);
        assert!((report.all_in_discount_factor_p0t - curve.discount_factor(t)).abs() < 1e-15);
        assert_eq!(
            report.meeting_2_mp01_per_bp,
            (t - 0.07).max(0.) * report.all_in_discount_factor_p0t
        );
    }
}

#[test]
fn tiny_ois_growth_survives_seasoning_and_quote_rescaling() {
    let spec = BrigoOisInArrearsFallbackSpec {
        ois_df_start_p0t1: 0.75_f64.next_up(),
        ois_df_end_p0t2: 0.75,
        accrual_year_fraction_delta: 0.25,
        short_rate_vol_sigma_r: 0.,
        mean_reversion_a: 0.,
        isda_historical_fallback_spread: 0.002,
        realized_accrued_rfr_rate: -0.5e-15,
        elapsed_accrual_fraction_w: 0.5,
    };
    let f = (0.75_f64.next_up() - 0.75) / (0.75 * 0.25);
    for scale in [1., 2_f64.powi(-40)] {
        let result =
            evaluate_brigo_ois_compounded_in_arrears_and_fallback(&BrigoOisInArrearsFallbackSpec {
                ois_df_start_p0t1: spec.ois_df_start_p0t1 * scale,
                ois_df_end_p0t2: spec.ois_df_end_p0t2 * scale,
                ..spec
            });
        assert_eq!(result.forward_compounded_in_arrears_rate, f);
        assert_eq!(result.convexity_adjusted_in_advance_rate, f);
        assert!((result.seasoned_period_blended_rfr_rate - (f - 0.5e-15) * 0.5).abs() < 2e-31);
    }
}

#[test]
fn zero_volatility_tenor_and_quanto_spreads_keep_negative_forwards() {
    let report = evaluate_henrard_tenor_basis_multiplicative_spread(
        &HenrardTenorBasisMultiplicativeSpreadSpec {
            ois_discount_rate_r: -0.002,
            forward_3m_period1_f1: -0.01,
            forward_3m_period2_f2: 0.006,
            quoted_forward_6m_f6: -0.002,
            vol_3m_period1_sigma1: 0.,
            vol_3m_period2_sigma2: 0.2,
            subperiod_correlation_rho12: 1.,
            start_time_years_t0: 2.,
        },
    );
    assert_eq!(report.subperiod_fra_convexity_bps, 0.);
    assert!((report.deterministic_compounded_3m_rate + 0.0020075).abs() < 1e-17);
    assert!((report.additive_tenor_basis_bps - 0.075).abs() < 1e-14);
    let report = evaluate_brigo_differential_swap_quanto_fra(&BrigoDifferentialSwapQuantoFraSpec {
        domestic_ois_rate_rd: -0.005,
        domestic_forward_rate_ld: -0.002,
        foreign_forward_rate_lf: -0.004,
        foreign_rate_vol_sigma_lf: 0.,
        fx_spot_vol_sigma_fx: 0.2,
        rate_fx_correlation_rho: -1.,
        reset_time_years_t1: 0.01,
        accrual_fraction_tau: 0.02,
    });
    assert_eq!(report.quanto_adjusted_foreign_rate, -0.004);
    assert_eq!(report.fair_differential_swap_spread_bps, -20.);
    assert!((report.domestic_discounted_diff_swaplet_pv + 0.4 * 0.00015f64.exp()).abs() < 1e-15);
}

fn sofr<T: Real>(start: T, span: T, speed: T, sigma: T) -> AndersenSofrFuturesFraConvexitySpec<T> {
    AndersenSofrFuturesFraConvexitySpec {
        unadjusted_fra_forward_rate_f0: T::from_f64(-0.002),
        short_rate_volatility_sigma_r: sigma,
        hull_white_mean_reversion_kappa: speed,
        accrual_start_years_t1: start,
        accrual_fraction_tau: span,
        contract_notional_mm: T::from_f64(0.01),
    }
}

#[test]
fn compounded_sofr_matches_the_integrated_short_rate_covariance() {
    for (start, delta, speed, sigma) in [
        (0., 0.25, 0., 0.01),
        (0.01, 1. / 52., 0., 0.01),
        (0.5, 0.25, 0.12, 0.),
        (3., 0.25, 0.06, 0.0115),
        (5., 0.5, 1., 0.02),
    ] {
        let report =
            evaluate_andersen_sofr_futures_fra_convexity(&sofr(start, delta, speed, sigma));
        // Gamma = Cov(I(end), I(end) - I(start)), I(t) = integral of r to t.
        // Integrate the Brownian kernels on either side of the accrual start.
        let b = |t: f64| {
            if speed == 0. {
                t
            } else {
                -(-speed * t).exp_m1() / speed
            }
        };
        let integral = |left: f64, right: f64| {
            let n = 1000;
            let h = (right - left) / n as f64;
            let integrand = |u: f64| {
                let end = b(start + delta - u);
                end * (end - b((start - u).max(0.)))
            };
            (0..n)
                .map(|i| {
                    let u = left + h * i as f64;
                    h * (integrand(u) + 4. * integrand(u + 0.5 * h) + integrand(u + h)) / 6.
                })
                .sum::<f64>()
        };
        let gamma = sigma * sigma * (integral(0., start) + integral(start, start + delta));
        let ho_lee =
            sigma * sigma * delta * (0.5 * start * start + delta * start + delta * delta / 3.);
        let adjustment = |g: f64| (1. - 0.002 * delta) * g.exp_m1() / delta;
        assert_eq!(report.unadjusted_fra_rate, -0.002);
        assert!((report.hull_white_convexity_exponent_gamma - gamma).abs() < 5e-16);
        assert!(
            (report.hull_white_futures_fra_convexity_bps - adjustment(gamma) * 1e4).abs() < 1e-11
        );
        assert!(
            (report.ho_lee_zero_mean_reversion_convexity_bps - adjustment(ho_lee) * 1e4).abs()
                < 1e-14
        );
        assert!((report.implied_sofr_futures_rate + 0.002 - adjustment(gamma)).abs() < 1e-15);
        assert!(
            (report.convexity_bias_pv_dollars - 10_000. * delta * adjustment(gamma)).abs() < 1e-11
        );
    }
}

#[test]
fn spot_sofr_ho_lee_limit_keeps_mean_reversion_and_time_sensitivities() {
    type D = Dual2<3>;
    let delta = 0.25_f64;
    let sigma = 0.01;
    let spec = sofr(
        D::variable(0., 0),
        D::variable(delta, 1),
        D::variable(0., 2),
        D::from_value(sigma),
    );
    let g = evaluate_andersen_sofr_futures_fra_convexity(&spec).hull_white_convexity_exponent_gamma;
    let var = sigma * sigma;
    assert!((g.d1[0] - var * delta.powi(2)).abs() < 1e-18);
    assert!((g.d1[1] - var * delta.powi(2)).abs() < 1e-18);
    assert!((g.d1[2] + var * delta.powi(4) / 4.).abs() < 1e-18);
    assert!((g.d2[1][2] + var * delta.powi(3)).abs() < 1e-18);
    assert!((g.d2[2][2] - 7. * var * delta.powi(5) / 30.).abs() < 1e-18);
}

#[test]
fn cms_annuity_price_duration_and_curvature_match_discounted_payments() {
    type D = Dual2<1>;
    let c = D::from_value;
    for (periods, accrual) in [(1, 0.25), (5, 1.), (20, 0.25)] {
        for rate in [-0.06, -0.003, 0., 1e-14, 0.04, 0.05, 0.12] {
            let r = D::variable(rate, 0);
            let report = evaluate_andersen_piterbarg_cms_replication_convexity(
                &AndersenPiterbargCmsReplicationSpec {
                    forward_swap_rate_s0: r,
                    swap_tenor_years_n: c(periods as f64 * accrual),
                    payment_frequency_m: c(1. / accrual),
                    fixing_expiry_te: c(0.01),
                    normal_swaption_vol_sigma_n: c(0.012),
                    ois_spread_delta_r: c(0.),
                    mean_reversion_speed_a: c(0.),
                },
            );
            let df = c(1.) / (c(1.) + r * accrual);
            let (mut value, mut duration, mut curvature) = (c(0.), c(0.), c(0.));
            for i in 1..=periods {
                let t = i as f64 * accrual;
                let pv = df.powf(i as f64) * accrual;
                value += pv;
                duration += pv * df * t;
                curvature += pv * df * df * (t * (t + accrual));
            }
            let check = |x: D, expected: D| {
                for (got, want) in [
                    (x.val, expected.val),
                    (x.d1[0], expected.d1[0]),
                    (x.d2[0][0], expected.d2[0][0]),
                ] {
                    assert!(
                        (got - want).abs() <= 2e-10 * want.abs().max(1.),
                        "{periods}×{accrual} at {rate}: {got} vs {want}"
                    );
                }
            };
            check(report.cash_settled_annuity_gc, value);
            check(report.physical_ois_annuity_ap, value);
            check(report.annuity_derivative_ratio_g1, duration / value);
            check(report.annuity_second_deriv_ratio_g2, curvature / value);
            check(
                report.convexity_adjusted_cms_rate,
                r + duration / value * (0.012 * 0.012 * 0.01),
            );
        }
    }
}

#[test]
fn rebonato_at_zero_noise_and_near_zero_rate_has_the_cash_annuity_limit() {
    for rate in [0., 1e-16, 0.04] {
        let s = BrigoMercurioRebonatoCmsSpec {
            fixing_tenors: vec![1., 1.5],
            accrual_taus: vec![0.5; 2],
            forward_rates: vec![rate; 2],
            discount_factors: vec![0.8; 2],
            forward_vols: vec![0.; 2],
            corr_decay_beta: 0.1,
            option_expiry: 1.,
            swaption_strike: rate,
        };
        let report = evaluate_brigo_mercurio_rebonato_swaption_and_cms(&s);
        assert_eq!(report.black76_payer_swaption_pv, 0.);
        assert_eq!(report.cms_convexity_adjustment_bps, 0.);
        assert!((report.convexity_adjusted_cms_rate - rate).abs() <= rate * 1e-15);
        let df = 1. / (1. + rate * 0.5);
        let ratio = df * (1. + 3. * df) / (1. + 2. * df);
        assert!((report.hagan_annuity_convexity_ratio - ratio).abs() < 2e-14);
    }
}

#[test]
fn pca_butterfly_is_invariant_to_eigenvector_sign_and_units() {
    for scale in [1., -1., 1e-4, -1e-4] {
        let r = evaluate_litterman_scheinkman_butterfly_pca_carry_rolldown(
            &LittermanScheinkmanButterflyPcaSpec {
                short_wing_duration_d1: 0.25,
                belly_duration_d2: 0.5,
                long_wing_duration_d3: 1.,
                short_wing_slope_loading_s1: -scale,
                belly_slope_loading_s2: scale * 0.5,
                long_wing_slope_loading_s3: scale,
                short_wing_convexity_c1: 0.0625,
                belly_convexity_c2: 0.25,
                long_wing_convexity_c3: 1.,
                parallel_yield_shift_bps: 100.,
            },
        );
        let (short, long) = (
            r.optimal_short_wing_weight_w1,
            r.optimal_long_wing_weight_w3,
        );
        assert!((0.25 * short + long - 0.5).abs() < 1e-15);
        assert!((-0.25 * short + long - 0.25).abs() < 1e-15);
        assert!(r.residual_duration_exposure.abs() < 1e-15);
    }
}

#[test]
fn key_rate_duration_is_independent_of_cash_units_and_zero_decay_is_level() {
    for amount in [100., 1e-18] {
        let r = evaluate_fabozzi_tuckman_key_rate_and_lsc_immunization(
            &FabozziKeyRateLscImmunizationSpec {
                cashflow_tenors: vec![2., 4.],
                cashflows: vec![amount, amount],
                zero_rates: vec![0.; 2],
                key_rate_tenors: vec![1., 3., 5.],
                ns_decay_lambda: 0.,
                liability_horizon_years: 3.,
                barbell_short_tenor: 1.,
                barbell_long_tenor: 5.,
                twist_slope_shock_bps: 1.,
                butterfly_curvature_shock_bps: 1.,
            },
        );
        assert!((r.fisher_weil_duration - 3.).abs() < 1e-15);
        assert_eq!(r.lsc_slope_duration, r.fisher_weil_duration);
        assert_eq!(r.lsc_curvature_duration, 0.);
        for (k, expected) in r.key_rate_durations.iter().zip([0.5, 1.5, 1.]) {
            assert!((*k - expected).abs() < 1e-15);
        }
    }
}

#[test]
fn no_funding_or_basis_risk_preserves_the_deterministic_payoff() {
    for t in [0., 1. / 365., 1.] {
        let r = evaluate_piterbarg_collateral_choice_option_funding_wedge(
            &PiterbargCollateralOptionFundingWedgeSpec {
                spot_price_s0: 0.25,
                strike_price_k: 0.125,
                csa_collateral_rate_r_c: 0.03,
                equity_repo_financing_rate_r_r: 0.01,
                unsecured_funding_spread_s_f: 0.,
                dividend_yield_q: 0.01,
                equity_volatility_sigma_s: 0.,
                funding_spread_volatility_sigma_f: 0.3,
                equity_funding_correlation_rho_sf: -1.,
                maturity_years_t: t,
            },
        );
        assert_eq!(r.csa_collateralized_call_price, 0.125 * (-0.03 * t).exp());
        assert_eq!(r.implied_funding_value_adjustment_fva, 0.);
        assert_eq!(
            r.total_piterbarg_funding_adjusted_call_price,
            r.csa_collateralized_call_price
        );
        let c = evaluate_bianchetti_two_curve_forward_measure_quanto_convexity(
            &BianchettiTwoCurveForwardQuantoSpec {
                notional_n: 1024.,
                projection_forward_rate_f0: 0.02,
                tenor_basis_spread_s0: 0.01,
                caplet_strike_k: 0.02,
                fixing_expiry_years_t1: t,
                accrual_fraction_tau: 0.25,
                forward_rate_vol_sigma_f: 0.,
                basis_spread_vol_sigma_s: 0.1,
                forward_basis_correlation_rho: 0.5,
                ois_discount_rate_r: -0.01,
            },
        );
        assert_eq!(c.two_curve_quanto_convexity_bps, 0.);
        assert_eq!(c.unadjusted_two_curve_caplet_pv, 0.);
        assert_eq!(c.bianchetti_quanto_adjusted_caplet_pv, 0.);
    }
}

#[test]
fn at_the_money_tiny_black_width_and_spread_produce_positive_time_value_and_fva() {
    let mut spec = PiterbargCollateralOptionFundingWedgeSpec {
        spot_price_s0: 1e18,
        strike_price_k: 1e18,
        csa_collateral_rate_r_c: 0.,
        equity_repo_financing_rate_r_r: 0.,
        unsecured_funding_spread_s_f: 1e-18,
        dividend_yield_q: 0.,
        equity_volatility_sigma_s: 1e-18,
        funding_spread_volatility_sigma_f: 0.,
        equity_funding_correlation_rho_sf: 0.,
        maturity_years_t: 1.,
    };
    let r = evaluate_piterbarg_collateral_choice_option_funding_wedge(&spec);
    let unit = 1. / std::f64::consts::TAU.sqrt();
    assert!((r.csa_collateralized_call_price - unit).abs() < 2e-16);
    assert!((r.implied_funding_value_adjustment_fva * 1e18 - unit).abs() < 2e-16);

    spec.equity_repo_financing_rate_r_r = 1e-18;
    let carried = evaluate_piterbarg_collateral_choice_option_funding_wedge(&spec);
    // The rounded forward is unchanged, but the carry is one cash standard deviation.
    let expected = 0.8413447460685429 + unit * (-0.5_f64).exp();
    assert!((carried.csa_collateralized_call_price - expected).abs() < 5e-16);
}

#[test]
fn caplet_retains_adjacent_strike_time_value_and_risk() {
    let c = Dual2::<1>::from_value;
    let eps = f64::EPSILON;
    let report = evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity(
        &LyashenkoMercurioFmmInArrearsCapletSpec {
            notional_n: c(1.),
            forward_rfr_rate_f0: Dual2::variable(1., 0),
            caplet_strike_k: c(1. + eps),
            fixing_start_years_t0: c(1.),
            accrual_fraction_tau: c(1.),
            forward_vol_sigma_f: c(eps),
            ois_discount_rate_r: c(0.),
        },
    );
    let p = report.forward_looking_ibor_caplet_npv;
    // In one-tick units the limiting call is E[(Z-1)⁺].
    let phi = (-0.5_f64).exp() / std::f64::consts::TAU.sqrt();
    let tail = 0.15865525393145705;
    assert!((p.val / eps - (phi - tail)).abs() < 1e-15, "{p:?}");
    assert!((p.d1[0] - tail).abs() < 1e-15);
    assert!((p.d2[0][0] * eps - phi).abs() < 1e-15);
}

#[test]
fn arrears_premium_preserves_small_differences_in_cash_units() {
    let caplet = |notional_n, caplet_strike_k| {
        evaluate_lyashenko_mercurio_fmm_in_arrears_caplet_convexity(
            &LyashenkoMercurioFmmInArrearsCapletSpec {
                notional_n,
                forward_rfr_rate_f0: 1.,
                caplet_strike_k,
                fixing_start_years_t0: 1.,
                accrual_fraction_tau: 1.,
                forward_vol_sigma_f: 0.1,
                ois_discount_rate_r: 0.,
            },
        )
    };
    // High-precision Black integrals for the rounded strikes, T=1 and 4/3.
    let p = caplet(1., (-1.3_f64).exp()).in_arrears_accrual_volatility_premium;
    assert!((p / 5.546323762000192e-32 - 1.).abs() < 1e-12, "{p:e}");
    let tail = caplet(1e100, 4_f64.exp()).forward_looking_ibor_caplet_npv;
    assert!(
        (tail / 6.73656964083839e-252 - 1.).abs() < 1e-12,
        "{tail:e}"
    );
}

#[test]
fn linear_rational_yield_volatility_matches_the_live_discount_curve_gradient() {
    type D = Dual2<2>;
    let c = D::from_value;
    let x = D::variable(0.35, 0);
    let z = D::variable(0.25, 1);
    let vol = 0.14;
    for (a, b) in [(0.45, 0.18), (0., 0.)] {
        for t in [5., 1e-17, 0., 1e5] {
            let r = evaluate_filipovic_larsson_trolle_linear_rational_zlb_curve(
                &FilipovicLarssonTrolleLinearRationalCurveSpec {
                    asymptotic_rate_alpha: c(0.042),
                    factor_1_state_x1: x,
                    factor_2_state_x2: z,
                    factor_1_mean_theta1: c(0.30),
                    factor_2_mean_theta2: c(0.20),
                    factor_1_speed_kappa1: c(a),
                    factor_2_speed_kappa2: c(b),
                    factor_1_volatility_sigma1: c(vol),
                    maturity_years_t: c(t),
                },
            );
            let y = r.linear_rational_zero_yield;
            let sigma = r.state_dependent_yield_volatility;
            assert!(
                y.all_lanes_finite() && sigma.all_lanes_finite(),
                "t={t}, {r:?}"
            );
            let expected =
                vol * (y.d1[0] * x.val.sqrt()).hypot(0.5 * y.d1[1] * z.val.sqrt()) / y.val;
            assert!(
                (sigma.val - expected).abs() <= 2e-14 * expected,
                "t={t}, {sigma:?}, {expected}"
            );
            if t < 1e-15 {
                let short = r.instantaneous_short_rate_r0;
                assert!((short.val - y.val).abs() < 1e-15);
                for i in 0..2 {
                    assert!((short.d1[i] - y.d1[i]).abs() < 1e-14);
                }
            }
            if t == 5. {
                let p = r.linear_rational_discount_factor;
                for i in 0..2 {
                    assert!((y.d1[i] + p.d1[i] / (p.val * t)).abs() < 1e-15);
                }
            }
            if a == 0. {
                assert_eq!(sigma.val, 0.);
            }
        }
    }
}

#[test]
fn tenor_basis_bootstrap_has_the_zero_noise_identity_for_every_maturity() {
    for t in [2., 0.125, 1e-16] {
        let c = Dual2::<1>::from_value;
        for r in [-0.025, 0., 1e-20, 0.025] {
            for b in [-1e-20, 0., 1e-20] {
                let rep = evaluate_ametrano_bianchetti_dual_curve_tenor_basis_swap_bootstrap(
                    &AmetranoBianchettiTenorBasisSpec {
                        ois_discount_rate_r_ois: c(r),
                        ois_slope_theta_ois: c(0.),
                        ibor_3m_spread_over_ois_s3: c(0.),
                        tenor_basis_3m_vs_6m_spread_b36: Dual2::variable(b, 0),
                        tenor_basis_term_steepening_gamma: c(0.),
                        compounding_convexity_vol_sigma3: c(0.),
                        swap_maturity_years_t: c(t),
                    },
                );
                let basis = rep.implied_6m_over_3m_swap_spread;
                assert!(
                    (basis.val - b).abs() <= b.abs() * 1e-14
                        && (basis.d1[0] - 1.).abs() < 1e-14
                        && basis.d2 == [[0.]],
                    "{rep:?}"
                );
                let tau = t / 4.;
                let s3 = (r * tau).exp_m1() / tau;
                assert!((rep.ois_discounted_3m_par_swap_rate.val - s3).abs() <= 2e-14 * s3.abs());
                let gross = (r * tau).exp() + b * tau;
                let d = rep.terminal_6m_pseudo_discount_factor;
                assert!((d.val - gross.powi(-4)).abs() < 2e-15);
                assert!((d.d1[0] + t * gross.powi(-5)).abs() < 2e-14 * t);
                assert!((d.d2[0][0] - 20. * tau.powi(2) * gross.powi(-6)).abs() < 2e-14 * t * t);
            }
        }
    }
}

#[test]
fn interbank_additive_basis_survives_rounding_of_the_multiplicative_factor() {
    let c = Dual2::<1>::from_value;
    for r in [1e-19, 0.05] {
        let rep = evaluate_mercurio_russo_ibor_ois_credit_liquidity_basis(
            &MercurioRussoIborOisCreditLiquiditySpec {
                ois_rate_r: c(r),
                interbank_credit_hazard_lambda: c(2e-20),
                interbank_loss_given_default: c(0.5),
                term_liquidity_spread_l: Dual2::variable(-3e-20, 0),
                credit_liquidity_covariance_gamma: c(0.),
                accrual_tenor_tau: c(0.5),
            },
        );
        let gross = (r * 0.5).exp();
        assert_eq!(rep.multiplicative_basis_factor.val, 1.);
        assert!((rep.ois_simple_forward_rate.val - (r * 0.5).exp_m1() * 2.).abs() < 1e-14 * r);
        assert!((rep.credit_default_spread_component.val / gross - 1e-20).abs() < 2e-35);
        let b = rep.total_ibor_ois_additive_basis;
        assert!((b.val / gross + 2e-20).abs() < 2e-35);
        assert!((b.d1[0] / gross - 1.).abs() < 1e-14 && (b.d2[0][0] / gross - 0.5).abs() < 1e-14);
    }
}

#[test]
fn hagan_west_fixed_tenor_reports_respect_short_clocks_and_cell_endpoints() {
    let curve = |u: f64| {
        evaluate_hagan_west_monotone_convex_forward_curve(&HaganWestMonotoneConvexCurveSpec {
            knot_tenors: [0., u, 2. * u, 3. * u],
            discrete_forwards: [0.02, 0.04, 0.05],
            eval_tenor: 1.75 * u,
        })
    };
    let second = |u: f64| {
        evaluate_hagan_west_monotone_convex_forward_interpolation(&HaganWestMonotoneConvexSpec {
            interval_start_years_t0: u,
            interval_end_years_t1: 2. * u,
            target_maturity_years_t: 1.75 * u,
            start_zero_rate_r0: 0.02,
            previous_discrete_forward_f_prev: 0.02,
            current_discrete_forward_f_curr: 0.04,
            next_discrete_forward_f_next: 0.05,
            node_blending_weight_w: 0.5,
        })
    };
    let base = curve(1.);
    for u in [1., 1e-10, 1e-16] {
        let v = curve(u);
        let z = second(u);
        assert!(
            (v.eval_zero_rate - base.eval_zero_rate).abs() < 2e-15,
            "{v:?}"
        );
        assert!((v.eval_instantaneous_forward - base.eval_instantaneous_forward).abs() < 2e-15);
        assert!(
            (z.interpolated_zero_rate - base.eval_zero_rate).abs() < 2e-15,
            "{z:?}"
        );
    }
}

#[test]
fn tension_curve_integrates_the_forward_to_both_endpoints() {
    for t in [1., 1e-8] {
        for x in [0., 1.] {
            let r = evaluate_hagan_west_tension_convex_forward_curve(&HaganWestTensionCurveSpec {
                pillar_intervals: [t; 4],
                discrete_forwards: [0.02, 0.04, 0.05, 0.07],
                tension_lambda: 1.5,
                eval_coord_x: x,
            });
            assert_eq!(r.tension_cubic_adjustment, 0.);
            assert_eq!(r.tension_cell_conservation_error, 0.);
            assert_eq!(r.integrated_cell_forward, 0.04);
            assert!((r.zero_coupon_bond_price - (-(0.02 + 0.04 * x) * t).exp()).abs() < 1e-15);
        }
    }
}

#[test]
fn near_linear_zero_crossing_survives_the_interpolation_weight() {
    let z = ZeroCurve::new(ql_time::Date::EPOCH, vec![1., 3.], vec![-1e200, 1e200]);
    let t = 2f64.next_up();
    assert_eq!(z.zero_rate(t), (t - 2.) * 1e200);
}

#[test]
fn tension_roughness_equals_the_integrated_squared_forward_slope() {
    type D = Dual2<1>;
    let c = D::from_value;
    let h = 0.75;
    let evaluate = |x| {
        evaluate_hagan_west_tension_convex_forward_curve(&HaganWestTensionCurveSpec {
            pillar_intervals: [c(1.), c(h), c(2.), c(3.)],
            discrete_forwards: [c(0.02), c(0.04), c(0.06), c(0.08)],
            tension_lambda: c(5.),
            eval_coord_x: D::variable(x, 0),
        })
    };
    let x = 0.5 * (0.6f64).sqrt();
    // Three Gauss points integrate the square of a quadratic exactly.
    let mut energy = 0.;
    for (z, w) in [(0.5 - x, 5.), (0.5, 8.), (0.5 + x, 5.)] {
        let q = evaluate(z);
        let price = q.zero_coupon_bond_price;
        let f = q.instantaneous_forward_rate;
        assert!((price.d1[0] + h * f.val * price.val).abs() < 1e-15);
        energy += w * f.d1[0].powi(2) / (18. * h);
    }
    let report = evaluate(0.5).curve_roughness_energy.val;
    assert!((report - energy).abs() < 2e-15, "{report} vs {energy}");
}

#[test]
fn smith_wilson_recovers_the_discount_and_forward_on_remote_or_close_clocks() {
    // Direct 112-decimal solves of the 2x2 Wilson matrix on these binary inputs.
    for ([u1, u2, t, r1, r2, omega, alpha], expected) in [
        (
            [10.0, 20.0, 50.0, 0.028, 0.031, 0.0345, 1e-14],
            [
                0.18569164297378948,
                0.033673356289395884,
                0.03546942304370632,
                -0.0009694230437063184,
            ],
        ),
        (
            [10.0, 20.0, 50.0, 0.028, 0.031, 0.0345, 0.12],
            [
                0.19010458003088018,
                0.03320361874065372,
                0.034517510018828954,
                -1.7510018828952137e-05,
            ],
        ),
        (
            [10.0, 10.000000000000002, 50.0, 0.028, 0.028, 0.0345, 0.12],
            [
                0.20035341508937318,
                0.03215344792856444,
                0.03444923384703463,
                5.076615296537349e-05,
            ],
        ),
        (
            [10.0, 20.0, 40000.0, 0.028, 0.031, 0.0345, 0.12],
            [0.0, 0.03449838317161258, 0.0345, -0.0],
        ),
        (
            [10.0, 20.0, 50.0, 1e-19, 2e-19, 3e-19, 0.12],
            [
                1.0,
                2.6570214346645787e-19,
                3.009610830799173e-19,
                -9.610830799172708e-22,
            ],
        ),
        (
            [10.0, 20.0, 50.0, 0.028, 0.031, 0.0345, 50.0],
            [0.19109299869007548, 0.033099901305966836, 0.0345, 0.0],
        ),
        (
            [10.0, 20.0, 50.0, 0.0345, 0.0345, 0.0345, 50.0],
            [0.1781730517728984, 0.0345, 0.0345, 0.0],
        ),
    ] {
        let c = Dual2::<1>::from_value;
        let rep = evaluate_smith_wilson_eiopa_ultimate_forward_rate_extrapolation(
            &SmithWilsonUfrExtrapolationSpec {
                intermediate_pillar_years_u1: c(u1),
                last_liquid_point_years_u2: c(u2),
                extrapolated_maturity_years_t_ext: Dual2::variable(t, 0),
                intermediate_zero_rate_r1: c(r1),
                last_liquid_point_zero_rate_r2: c(r2),
                ultimate_forward_rate_omega: c(omega),
                convergence_speed_alpha: c(alpha),
            },
        );
        let p = rep.extrapolated_discount_factor;
        let y = rep.extrapolated_zero_yield;
        let f = rep.extrapolated_instantaneous_forward_rate;
        let gap = rep.ufr_forward_convergence_gap;
        for (v, w) in [p, y, f, gap].into_iter().zip(expected) {
            assert!(
                v.all_lanes_finite() && (v.val - w).abs() <= 2e-13 * w.abs(),
                "t={t}, alpha={alpha}: {v:?} vs {w}"
            );
        }
        assert!((p.d1[0] + f.val * p.val).abs() <= 1e-13 * (p.val * f.val).abs());
        assert!((y.val + t * y.d1[0] - f.val).abs() <= 1e-13 * f.val.abs());
        assert!(
            (p.d2[0][0] + p.d1[0] * f.val + p.val * f.d1[0]).abs()
                <= 1e-12 * p.val * (f.val * f.val + f.d1[0].abs())
        );
    }
}

#[test]
fn smith_wilson_adjacent_pillars_keep_both_common_and_independent_quote_risk() {
    fn quote<T: Real>(q1: T, q2: T) -> T {
        let v = 10f64.next_up();
        evaluate_smith_wilson_eiopa_ultimate_forward_rate_extrapolation(
            &SmithWilsonUfrExtrapolationSpec {
                intermediate_pillar_years_u1: T::from_f64(10.),
                last_liquid_point_years_u2: T::from_f64(v),
                extrapolated_maturity_years_t_ext: T::from_f64(3. * v),
                intermediate_zero_rate_r1: q1,
                last_liquid_point_zero_rate_r2: q2,
                ultimate_forward_rate_omega: T::from_f64(0.035),
                convergence_speed_alpha: T::from_f64(0.15),
            },
        )
        .extrapolated_discount_factor
    }
    let q = Dual2::<2>::variable(0.02, 0);
    let common = quote(q, q);
    let split = quote(q, Dual2::variable(0.02, 1));
    // The fitted discount is affine in the two original discounts.
    assert_eq!(split.d2[0][1], 0.);
    for (i, u) in [10., 10f64.next_up()].into_iter().enumerate() {
        assert!((split.d2[i][i] / split.d1[i] + u).abs() < 2e-14);
    }
    let check = |v: f64, d1: f64, d2: f64| {
        assert!((v - 0.44520243457007846).abs() < 1e-14);
        assert!((d1 + 7.027542667666084).abs() < 1e-12, "{d1}");
        assert!((d2 - 96.03060989631382).abs() < 2e-11, "{d2}");
    };
    check(common.val, common.d1[0], common.d2[0][0]);
    let guard = ql_ad::TapeScope::guard_with_hessian();
    let x = ql_ad::TapeScope::with_active(|t| t.input(0.02));
    let p = quote(x, x);
    let (v, d1, d2) = guard.stop().unwrap().value_grad_and_hessian(&p, &[x]);
    check(v, d1[0], d2[0][0]);
}

#[test]
fn kalman_filter_and_smoother_keep_their_solution_in_other_observation_units() {
    type D = Dual2<1>;
    let c = D::from_value;
    let eye = |k| [[c(k), c(0.)], [c(0.), c(k)]];
    let x = D::variable(2., 0);
    for a in [1., 1e-120, 1e120, 1e-155] {
        let v = a * a;
        let s = TsayKalmanRtsStateSpaceCurveSpec {
            transition_f: eye(1.),
            state_drift_c: [c(0.); 2],
            process_noise_q: eye(0.),
            measurement_h: eye(1.),
            measurement_noise_r: [c(v); 2],
            initial_state_mean: [c(0.); 2],
            initial_state_cov: eye(v),
            observations: vec![[x * a, c(-a)], [c(0.), c(a)]],
        };
        let report = evaluate_tsay_kalman_rts_state_space_curve(&s);
        let ll = report.innovation_log_likelihood;
        let target = -2. * std::f64::consts::TAU.ln() - 3f64.ln() - 2. * v.ln() - 7. / 3.;
        assert!((ll.val - target).abs() < 2e-11, "{a:e}: {ll:?} vs {target}");
        assert!((ll.d1[0] + 4. / 3.).abs() < 1e-12 && (ll.d2[0][0] + 2. / 3.).abs() < 1e-12);
        for z in [
            report.filtered_states[1],
            report.smoothed_states[0],
            report.smoothed_states[1],
        ] {
            assert!((z[0].val / a - 2. / 3.).abs() < 1e-12);
            assert!((z[0].d1[0] / a - 1. / 3.).abs() < 1e-12);
            assert!((z[1].val / a).abs() < 1e-12);
        }
        assert!((report.max_smoother_variance_reduction.val / v - 1. / 3.).abs() < 1e-12);
    }
}

#[test]
fn zero_funding_spread_leaves_the_four_period_ois_par_rate_unchanged() {
    let c = Dual2::<1>::from_value;
    for t in [1e-16, 2.] {
        for r in [-0.03, 0., 1e-19, 0.03] {
            let s = MercurioFvaMultiCurveSwapSpec {
                ois_short_rate_r0: Dual2::variable(r, 0),
                ois_curve_slope_theta: c(0.),
                initial_multiplicative_ibor_basis_b0: c(0.),
                basis_term_decay_kappa_b: c(0.),
                funding_borrowing_spread_s_f: c(0.),
                swap_rate_volatility_sigma_s: c(0.01),
                swap_maturity_years_t: c(t),
            };
            let v = evaluate_mercurio_post_crisis_fva_adjusted_multi_curve_swap_rate(&s);
            assert_eq!(v.uncollateralized_fva_charge.val, 0.);
            let dt = t / 4.;
            let expected = (dt * r).exp_m1() / dt;
            let gross = (dt * r).exp();
            for f in [
                v.collateralized_multi_curve_swap_rate,
                v.fva_adjusted_uncollateralized_swap_rate,
            ] {
                assert!(
                    (f.val - expected).abs() <= 2e-14 * expected.abs(),
                    "{f:?} vs {expected}"
                );
                assert!((f.d1[0] - gross).abs() < 2e-14);
                assert!((f.d2[0][0] / dt - gross).abs() < 2e-14);
            }
        }
    }
}

#[test]
fn cross_currency_wedge_retains_the_zero_annuity_rate_limit() {
    let c = Dual2::<1>::from_value;
    let mut s = BoenkostSchmidtCrossCurrencyBasisConfig {
        domestic_ois_rate: c(-0.02),
        foreign_ois_rate: Dual2::variable(0., 0),
        domestic_ibor_ois_spread: c(0.),
        foreign_ibor_ois_spread: c(0.),
        cross_currency_basis_spread: c(-0.001),
        fx_rate_covariance_adjustment: c(0.),
    };
    let v = evaluate_boenkost_schmidt_cross_currency_basis_discounting(&s);
    let wedge = v.single_vs_dual_curve_npv_wedge_bps;
    assert!((wedge.val - 50.).abs() < 1e-13, "{wedge:?}");
    assert!((wedge.d1[0] + 125.).abs() < 1e-12);
    assert!((wedge.d2[0][0] - 1250. / 3.).abs() < 1e-11);
    assert!((v.foreign_csa_discount_rate_5y.val - 0.001).abs() < 1e-15);
    s.foreign_ois_rate = c(-0.03);
    let negative = evaluate_boenkost_schmidt_cross_currency_basis_discounting(&s);
    assert!((negative.foreign_csa_discount_rate_5y.val + 0.029).abs() < 1e-15);
    s.cross_currency_basis_spread = c(0.);
    let neutral = evaluate_boenkost_schmidt_cross_currency_basis_discounting(&s);
    assert_eq!(neutral.single_vs_dual_curve_npv_wedge_bps.val, 0.);
}

#[test]
fn the_foreign_basis_premium_is_retained_when_both_yields_round_to_the_same_level() {
    let v = evaluate_boenkost_schmidt_cross_currency_basis_discounting(
        &BoenkostSchmidtCrossCurrencyBasisConfig {
            domestic_ois_rate: 0.03,
            foreign_ois_rate: 0.03,
            domestic_ibor_ois_spread: 0.001,
            foreign_ibor_ois_spread: 0.001,
            cross_currency_basis_spread: 1e-20,
            fx_rate_covariance_adjustment: 0.,
        },
    );
    // Even a tiny discount shift changes the PV of the common IBOR
    // margin. Differentiate the foreign leg at the unshifted rate.
    let duration = 1. / 0.03 - 5. / 0.15_f64.exp_m1();
    let expected = 5e-20 / (1. + 0.001 * duration);
    assert!((v.implied_cip_forward_fx_log_premium / expected - 1.).abs() < 2e-15);
}

#[test]
fn linear_gaussian_basis_handles_zero_speed_and_no_rate_uncertainty() {
    let c = Dual2::<1>::from_value;
    let s = KijimaTanakaMultiCurveSpec {
        initial_ibor_ois_spread: c(0.001),
        long_run_ibor_ois_spread: c(0.002),
        spread_mean_reversion: Dual2::variable(0., 0),
        ois_volatility: c(0.),
        spread_volatility: c(0.),
        rate_spread_correlation: c(0.9),
        swap_maturity_years: c(3.),
    };
    let r = evaluate_kijima_tanaka_linear_basis_multi_curve_swap(&s);
    assert_eq!(r.cross_curve_convexity_bps.val, 0.);
    assert_eq!(r.spread_variance_convexity_bps.val, 0.);
    let b = r.multi_curve_basis_swap_spread_bps;
    assert!((b.val - 10.).abs() < 1e-14);
    assert!((b.d1[0] - 15.).abs() < 1e-13);
    assert!((b.d2[0][0] + 30.).abs() < 1e-12);
}

fn close_basis(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 3e-13 * (1. + expected.abs()),
        "got {actual}, expected {expected}"
    );
}

#[test]
fn differential_swap_has_only_quanto_drift_when_payment_matches_the_index_end() {
    let c = Dual2::<1>::from_value;
    for rho in [0., 1e-18, 0.35, -0.6] {
        let r = evaluate_brigo_differential_swap_quanto_fra(&BrigoDifferentialSwapQuantoFraSpec {
            domestic_ois_rate_rd: c(0.04),
            domestic_forward_rate_ld: c(0.05),
            foreign_forward_rate_lf: c(0.05),
            foreign_rate_vol_sigma_lf: c(0.3),
            fx_spot_vol_sigma_fx: c(0.2),
            rate_fx_correlation_rho: Dual2::variable(rho, 0),
            reset_time_years_t1: c(5.),
            accrual_fraction_tau: c(0.5),
        });
        // Under the domestic payment measure E[FX * L] / E[FX] recovers the foreign forward.
        let drift = -rho * 0.3;
        let amount = 0.05 * 5000. * (-0.22_f64).exp();
        let pv = r.domestic_discounted_diff_swaplet_pv;
        close_basis(r.quanto_adjusted_foreign_rate.val * (-drift).exp(), 0.05);
        assert_eq!(r.timing_in_arrears_convexity_bps.val, 0.);
        let expected = amount * drift.exp_m1();
        assert!(
            (pv.val - expected).abs() <= 1e-14 * expected.abs(),
            "{pv:?} vs {expected}"
        );
        close_basis(pv.d1[0], -0.3 * amount * drift.exp());
        close_basis(pv.d2[0][0], 0.09 * amount * drift.exp());
    }
}

#[test]
fn an_overnight_turn_cannot_extend_beyond_the_discount_horizon() {
    for horizon in [0., 0.5 / 365., 3. / 365.] {
        let r = evaluate_darbyshire_central_bank_step_ois_and_turn(
            &DarbyshireCentralBankStepOisTurnSpec {
                current_overnight_ois_r0: 0.03,
                meeting_1_time_years_t1: 0.1,
                meeting_1_expected_step_bps: 25.,
                meeting_2_time_years_t2: 0.2,
                meeting_2_expected_step_bps: 25.,
                turn_of_year_spike_bps: 200.,
                turn_effective_day_weight_tau: 1. / 365.,
                horizon_years_t: horizon,
            },
        );
        let span = horizon.min(1. / 365.);
        close_basis(
            r.all_in_discount_factor_p0t,
            (-0.03 * horizon - 0.02 * span).exp(),
        );
        close_basis(
            r.turn_of_year_zero_rate_addon_bps,
            if horizon == 0. {
                0.
            } else {
                200. * span / horizon
            },
        );
    }
}

#[test]
fn a_coupon_pair_recovers_its_tax_bracket_and_after_tax_discount() {
    let c = Dual2::<1>::from_value;
    for (tax, gains) in [(0., 0.), (0.28, 0.15), (0.36, 0.)] {
        for d in [0.96, 1.015] {
            let bracket = Dual2::variable(tax, 0);
            // One-year cash equals net coupon plus principal minus tax on 1−P.
            let price =
                |coupon| (c(1. - gains) + (c(1.) - bracket) * coupon) * (d / (1. - d * gains));
            let r = evaluate_mcculloch_litzenberger_tax_clientele_discount_curve(
                &McCullochTaxClienteleCurveSpec {
                    low_coupon_rate_c_low: c(0.025),
                    high_coupon_rate_c_high: c(0.060),
                    low_coupon_bond_price_p_low: price(0.025),
                    high_coupon_bond_price_p_high: price(0.060),
                    marginal_income_tax_rate_tau_inc: bracket,
                    capital_gains_tax_rate_tau_cg: c(gains),
                    municipal_credit_liquidity_spread: c(0.),
                },
            );
            close_basis(r.after_tax_discount_factor.val, d);
            close_basis(r.after_tax_discount_factor.d1[0], 0.);
            close_basis(r.implied_marginal_tax_bracket.val, tax);
            close_basis(r.implied_marginal_tax_bracket.d1[0], 1.);
            close_basis(r.implied_marginal_tax_bracket.d2[0][0], 0.);
            close_basis(r.after_tax_zero_yield.val, -d.ln());
            // A taxable par Treasury and its exempt equivalent have identical net cash.
            let treasury_coupon = (1. / d - 1.) / (1. - tax);
            close_basis(
                r.municipal_to_treasury_yield_ratio.val,
                -d.ln() / treasury_coupon.ln_1p(),
            );
        }
    }
}

#[test]
fn tax_curve_distinguishes_zero_rates_from_missing_equivalents() {
    let evaluate = evaluate_mcculloch_litzenberger_tax_clientele_discount_curve;
    let mut s = McCullochTaxClienteleCurveSpec {
        low_coupon_rate_c_low: 0.,
        high_coupon_rate_c_high: 0.125,
        low_coupon_bond_price_p_low: 2.,
        high_coupon_bond_price_p_high: 2.125,
        marginal_income_tax_rate_tau_inc: 0.5,
        capital_gains_tax_rate_tau_cg: 0.,
        municipal_credit_liquidity_spread: 0.,
    };
    // At D = 2 the equivalent pretax par coupon is −1.
    let r = evaluate(&s);
    close_basis(r.after_tax_discount_factor, 2.);
    assert!(r.municipal_to_treasury_yield_ratio.is_nan());
    s.low_coupon_bond_price_p_low = 1.;
    s.high_coupon_bond_price_p_high = 1.;
    for gap in [0.05, 1e-310] {
        s.high_coupon_rate_c_high = gap;
        let r = evaluate(&s);
        close_basis(r.after_tax_discount_factor, 1.);
        close_basis(r.implied_marginal_tax_bracket, 1.);
        close_basis(r.municipal_to_treasury_yield_ratio, 0.5);
    }
    s.high_coupon_rate_c_high = 0.;
    let r = evaluate(&s);
    assert!(r.implied_marginal_tax_bracket.is_nan() && r.after_tax_discount_factor.is_nan());
}

fn shadow_scenario<T: Real>(
    t: T,
    k: T,
    sigma: T,
    s0: T,
) -> KimWrightShadowRateTermPremiumReport<T> {
    let c = T::from_f64;
    evaluate_kim_wright_shadow_rate_survey_term_premium(&KimWrightShadowRateTermPremiumSpec {
        current_shadow_short_rate_s0: s0,
        effective_lower_bound_r_min: c(0.),
        mean_reversion_speed_kappa: k,
        risk_neutral_long_run_mean_theta_q: c(0.044),
        physical_long_run_mean_theta_p: c(0.026),
        shadow_rate_volatility_sigma_s: sigma,
        survey_long_run_short_rate_r_surv: c(0.03),
        survey_kalman_shrinkage_weight_w: c(0.75),
        horizon_years_tau: t,
    })
}

#[test]
fn long_run_survey_cannot_move_a_known_spot_or_an_absorbed_shadow_rate() {
    for (t, k, sigma) in [(0., 0.22, 0.01), (2., 0., 0.)] {
        let r = shadow_scenario(t, k, sigma, 0.015);
        close_basis(r.survey_anchored_p_shadow_mean, 0.015);
        close_basis(r.survey_anchored_forward_term_premium, 0.);
    }
}

#[test]
fn shadow_floor_prices_the_forward_distribution_after_the_measure_change() {
    let c = Dual2::<1>::from_value;
    for (time, k, sigma, s0) in [(20., 0., 0.1, 0.), (10., 0.22, 0.018, 0.012)] {
        let r = shadow_scenario(c(time), c(k), c(sigma), Dual2::variable(s0, 0));
        let decay = (-k * time).exp();
        let b = if k == 0. { time } else { (1. - decay) / k };
        let v = if k == 0. {
            time
        } else {
            (1. - decay * decay) / (2. * k)
        };
        let sd = sigma * v.sqrt();
        // For a Gaussian OU rate, cov(r(T),∫r) = sigma² B(T)²/2.
        let forward = 0.044 + (s0 - 0.044) * decay - 0.5 * sigma * sigma * b * b;
        let z = forward / sd;
        let q = r.instantaneous_elb_forward_rate_q;
        assert!(q.val >= 0.);
        close_basis(q.val, forward * z.norm_cdf() + sd * z.norm_pdf());
        close_basis(q.d1[0], decay * z.norm_cdf());
        close_basis(q.d2[0][0], decay * decay * z.norm_pdf() / sd);
        close_basis(r.zlb_call_option_wedge_bps.val * 1e-4, q.val - forward);
        close_basis(
            r.survey_anchored_p_shadow_mean.val,
            0.029 + (s0 - 0.029) * decay,
        );
    }
}

#[test]
fn cross_currency_par_quote_and_fx_forward_share_one_discount_curve() {
    let c = Dual2::<1>::from_value;
    for (sd, sf, b, adj) in [
        (0., 0., 0., 0.),
        (0.0017, 0.0025, -0.003, 0.0006),
        (0.001, 0.001, 0., 0.),
    ] {
        let quote = Dual2::variable(b, 0);
        let r = evaluate_boenkost_schmidt_cross_currency_basis_discounting(
            &BoenkostSchmidtCrossCurrencyBasisConfig {
                domestic_ois_rate: c(0.044),
                foreign_ois_rate: c(0.027),
                domestic_ibor_ois_spread: c(sd),
                foreign_ibor_ois_spread: c(sf),
                cross_currency_basis_spread: quote,
                fx_rate_covariance_adjustment: c(adj),
            },
        );
        let zero = |x: Dual2<1>| {
            close_basis(x.val, 0.);
            close_basis(x.d1[0], 0.);
            close_basis(x.d2[0][0], 0.);
        };
        zero(r.par_xccy_basis_swap_spread_bps * 1e-4 - quote);
        zero(
            r.implied_cip_forward_fx_log_premium.exp() * (-0.22_f64).exp()
                - r.foreign_csa_discount_factor_5y,
        );
        // Independently integrate the coupons and add each principal exchange.
        for (years, spread) in [1., 2., 5., 10.]
            .into_iter()
            .zip(r.tenor_par_basis_curve_bps)
        {
            let leg = |rate: Dual2<1>, coupon: Dual2<1>, slope: f64| {
                let mut pv = (-rate * years).exp();
                for (u, w) in ql_math::quadrature::gauss_legendre(12).unit_interval() {
                    let t = u * years;
                    pv += (coupon + slope * t) * (-rate * t).exp() * (years * w);
                }
                pv
            };
            let foreign = leg(
                r.foreign_csa_discount_rate_5y,
                c(0.027 + sf) - spread * 1e-4,
                adj,
            );
            let domestic = leg(c(0.044), c(0.044 + sd), 0.);
            zero(foreign - domestic);
            if years == 5. {
                let single = leg(c(0.027 + sf), c(0.027 + sf) - quote, adj) - 1.;
                zero(r.single_vs_dual_curve_npv_wedge_bps * 1e-4 - single);
            }
        }
    }
}

#[test]
fn failed_fx_calibration_does_not_record_an_unavailable_curve() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let quote = TapeScope::with_active(|t| t.input(0.002));
    let c = TapeVar::from_f64;
    let mut s = BoenkostSchmidtCrossCurrencyBasisConfig {
        domestic_ois_rate: c(f64::NAN),
        foreign_ois_rate: c(0.027),
        domestic_ibor_ois_spread: c(0.),
        foreign_ibor_ois_spread: c(0.),
        cross_currency_basis_spread: quote,
        fx_rate_covariance_adjustment: c(0.),
    };
    let before = TapeScope::with_active(|t| t.len());
    let r = evaluate_boenkost_schmidt_cross_currency_basis_discounting(&s);
    assert!(r.foreign_csa_discount_rate_5y.val().is_nan());
    assert!(r.single_vs_dual_curve_npv_wedge_bps.val().is_nan());
    assert!(r.implied_cip_forward_fx_log_premium.val().is_nan());
    assert!(r.tenor_par_basis_curve_bps.iter().all(|q| q.val().is_nan()));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    s.domestic_ois_rate = c(0.04);
    let r = evaluate_boenkost_schmidt_cross_currency_basis_discounting(&s);
    let risk = TapeScope::gradient_from(r.implied_cip_forward_fx_log_premium);
    close_basis(risk.gradient(quote), 5.);
}

fn ois_example<T: Real>(sigma: T) -> BrigoOisInArrearsFallbackSpec<T> {
    let c = T::from_f64;
    BrigoOisInArrearsFallbackSpec {
        ois_df_start_p0t1: c(0.98),
        ois_df_end_p0t2: c(0.97),
        accrual_year_fraction_delta: c(0.5),
        short_rate_vol_sigma_r: sigma,
        mean_reversion_a: c(0.15),
        isda_historical_fallback_spread: c(0.002),
        realized_accrued_rfr_rate: c(-0.02),
        elapsed_accrual_fraction_w: c(0.5),
    }
}

#[test]
fn advance_rate_uses_the_second_moment_of_gross_forward_growth() {
    let c = Dual2::<1>::from_value;
    for (start, a, sig) in [
        (0., 0., 0.03),
        (4., 0., 0.),
        (1., 0., 0.03),
        (4., 0.15, 0.03),
        (2., 3., 0.03),
        (2., 100., 0.03),
    ] {
        let mut spec = ois_example(Dual2::variable(sig, 0));
        spec.mean_reversion_a = c(a);
        let r = try_evaluate_brigo_ois_compounded_in_arrears_and_fallback(&spec, c(start)).unwrap();
        // Under the payment measure, gross growth G is lognormal. Paying
        // early replaces E[G] with E[G²]/E[G].
        let integral = |speed: f64, t: f64| {
            if speed == 0. {
                t
            } else {
                -(-speed * t).exp_m1() / speed
            }
        };
        let loading = integral(a, 0.5).powi(2) * integral(2. * a, start);
        let variance = loading * sig * sig;
        let ratio = 98. / 97.;
        let bias = r.in_advance_timing_convexity_adj_bps;
        let d = ratio * 2e4 * variance.exp() * 2. * loading;
        close_basis(bias.val, ratio * variance.exp_m1() * 2e4);
        close_basis(bias.d1[0], d * sig);
        close_basis(bias.d2[0][0], d * (1. + 2. * variance));
        close_basis(
            r.convexity_adjusted_in_advance_rate.val,
            2. * (ratio * variance.exp() - 1.),
        );
        close_basis(
            r.seasoned_period_blended_rfr_rate.val,
            2. * (0.995 * (1. + 0.5 / 97.) - 1.),
        );
    }
}

#[test]
fn advance_rate_has_a_finite_short_accrual_limit() {
    let mut s = ois_example(0.1);
    s.ois_df_start_p0t1 = 1.;
    s.ois_df_end_p0t2 = 1.;
    s.mean_reversion_a = 0.;
    s.accrual_year_fraction_delta = 1e-200;
    let r = try_evaluate_brigo_ois_compounded_in_arrears_and_fallback(&s, 2.).unwrap();
    close_basis(r.in_advance_timing_convexity_adj_bps / 1e-200, 200.);
}

#[test]
fn invalid_early_payment_dates_or_accruals_restore_the_callers_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let sigma = TapeScope::with_active(|t| t.input(0.01));
    let base = ois_example(sigma);
    let c = TapeVar::from_f64;
    let before = TapeScope::with_active(|t| t.len());
    for (spec, time) in [
        (base, -0.01),
        (
            BrigoOisInArrearsFallbackSpec {
                mean_reversion_a: c(-0.01),
                ..base
            },
            1.,
        ),
        (
            BrigoOisInArrearsFallbackSpec {
                short_rate_vol_sigma_r: c(-0.01),
                ..base
            },
            1.,
        ),
        (
            BrigoOisInArrearsFallbackSpec {
                ois_df_end_p0t2: c(0.),
                ..base
            },
            1.,
        ),
        (
            BrigoOisInArrearsFallbackSpec {
                elapsed_accrual_fraction_w: c(1.1),
                ..base
            },
            1.,
        ),
        (
            BrigoOisInArrearsFallbackSpec {
                realized_accrued_rfr_rate: c(-4.),
                ..base
            },
            1.,
        ),
    ] {
        assert_eq!(
            try_evaluate_brigo_ois_compounded_in_arrears_and_fallback(&spec, c(time)),
            Err(OisFallbackError::InvalidInput)
        );
    }
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let huge = BrigoOisInArrearsFallbackSpec {
        short_rate_vol_sigma_r: sigma * 1e5,
        ..base
    };
    let checkpoint = TapeScope::with_active(|t| t.len());
    assert_eq!(
        try_evaluate_brigo_ois_compounded_in_arrears_and_fallback(&huge, c(1.)),
        Err(OisFallbackError::NonFiniteResult)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), checkpoint);

    let r = try_evaluate_brigo_ois_compounded_in_arrears_and_fallback(&base, c(1.)).unwrap();
    let risk = TapeScope::gradient_from(r.convexity_adjusted_in_advance_rate).gradient(sigma);
    let b = -(-0.075_f64).exp_m1() / 0.15;
    let v = -(-0.3_f64).exp_m1() / 0.3;
    close_basis(
        risk,
        4. * 98. / 97. * 0.01 * b * b * v * (0.01 * 0.01 * b * b * v).exp(),
    );
}

#[test]
fn an_undated_ois_report_cannot_price_the_early_payment_under_stochastic_rates() {
    let mut spec = ois_example(0.03);
    spec.elapsed_accrual_fraction_w = 0.;
    let r = evaluate_brigo_ois_compounded_in_arrears_and_fallback(&spec);
    assert!(r.in_advance_timing_convexity_adj_bps.is_nan());
    assert!(r.convexity_adjusted_in_advance_rate.is_nan());
    close_basis(r.forward_compounded_in_arrears_rate, 2. / 97.);
    close_basis(r.isda_fallback_ibor_all_in_rate, 2. / 97. + 0.002);
    close_basis(r.seasoned_period_blended_rfr_rate, 2. / 97.);
}

#[test]
fn one_bond_predictor_snapshot_cannot_identify_a_bootstrap_distribution() {
    let r = evaluate_bauer_hamilton_robust_spanning_bond_risk_premia(
        &BauerHamiltonRobustSpanningBondRiskPremiaConfig {
            yield_pc1_level: 0.04,
            yield_pc2_slope: 0.016,
            yield_pc3_curvature: -0.003,
            macro_predictor_z: 0.6,
            pc1_persistence_rho: 0.95,
            sample_months: 220.,
        },
    );
    close_basis(r.ten_year_spanning_null_return, 0.02013);
    assert!(r.small_sample_stambaugh_bias_wedge.is_nan());
    assert!(r.ten_year_robust_bias_corrected_return.is_nan());
    assert!(r.bootstrap_adjusted_macro_delta_r2.is_nan());
    for p in r.tenor_profile {
        close_basis(p.spanning_null_excess_return, p.maturity_years * 0.002013);
        assert!(p.naive_macro_augmented_return.is_nan() && p.robust_bias_corrected_return.is_nan());
    }
}

fn funding<T: Real>(rho: T) -> PiterbargCollateralOptionFundingWedgeReport<T> {
    let c = T::from_f64;
    evaluate_piterbarg_collateral_choice_option_funding_wedge(
        &PiterbargCollateralOptionFundingWedgeSpec {
            spot_price_s0: c(100.),
            strike_price_k: c(120.),
            csa_collateral_rate_r_c: c(0.03),
            equity_repo_financing_rate_r_r: c(0.),
            unsecured_funding_spread_s_f: c(0.015),
            dividend_yield_q: c(0.),
            equity_volatility_sigma_s: c(0.2),
            funding_spread_volatility_sigma_f: c(0.05),
            equity_funding_correlation_rho_sf: rho,
            maturity_years_t: c(10.),
        },
    )
}

#[test]
fn funded_call_prices_the_positive_payoff_with_a_normalized_discount_shock() {
    // Integrate exp(−.45) (100 exp(v z−v²/2)−120)+ against φ(z + rho b).
    // v=.2√10 and b=.05×10√10/2. Differentiate the density twice.
    let r = funding(Dual2::<1>::variable(0.8, 0));
    let price = r.total_piterbarg_funding_adjusted_call_price;
    close_basis(price.val, 3.3903590696536866);
    close_basis(price.d1[0], -5.828966984277503);
    close_basis(price.d2[0][0], 8.529084018322514);
    close_basis(
        r.csa_collateralized_call_price.val - price.val,
        r.implied_funding_value_adjustment_fva.val,
    );
    // A sub-ulp shift of the forward still changes the funding adjustment.
    let derivative = funding(Dual2::<1>::variable(0., 0))
        .total_piterbarg_funding_adjusted_call_price
        .d1[0];
    close_basis(
        funding(1e-18).funding_equity_correlation_convexity_adj / 1e-18,
        derivative,
    );
}
