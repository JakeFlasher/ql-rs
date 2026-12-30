mod fx_suite {
    use ql_ad::Dual;
    use ql_fx::*;

    #[test]
    fn predicted_return_keeps_a_sub_ulp_carry_and_its_risk() {
        let c = Dual::<1>::from_value;
        let mut spec = BekaertHodrickFxPredictabilitySpec {
            spot_fx: c(1.1),
            domestic_rate: c(0.02),
            foreign_rate: c(0.02),
            carry: Dual::variable(-1e-20, 0),
            risk_premium: c(0.),
            horizon: c(1.5),
        };
        assert!(spec.validate().is_ok());
        let r = evaluate_bekaert_hodrick_fx_predictability(&spec);
        assert_eq!(r.predicted_forward.val, 1.1);
        assert_eq!(r.excess_return.val, spec.carry.val * 1.5);
        assert_eq!(r.excess_return.d, [1.5]);
        spec.spot_fx.d[0] = f64::NAN;
        assert!(spec.validate().is_err());
        spec.spot_fx = c(0.);
        assert!(spec.validate().is_err());
    }

    #[test]
    fn fx_excess_is_relative_to_the_covered_forward_in_either_quote() {
        let c = ql_ad::Dual2::<2>::from_value;
        let mut s = BekaertHodrickFxPredictabilitySpec {
            spot_fx: c(1.1),
            domestic_rate: ql_ad::Dual2::variable(0.045, 0),
            foreign_rate: c(0.025),
            carry: c(0.),
            risk_premium: c(0.),
            horizon: c(1.5),
        };
        let covered = evaluate_bekaert_hodrick_fx_predictability(&s);
        assert_eq!(covered.excess_return.val, 0.);
        assert_eq!(covered.excess_return.d1, [0.; 2]);
        s.carry = ql_ad::Dual2::variable(0.012, 1);
        s.risk_premium = c(0.008);
        let r = evaluate_bekaert_hodrick_fx_predictability(&s);
        let forward = 1.1 * (0.045_f64 * 1.5).exp() / (0.025_f64 * 1.5).exp();
        let gross = 1. + r.excess_return.val;
        assert!((r.predicted_forward.val / forward - gross).abs() < 5e-16);
        assert!((gross - 0.03_f64.exp()).abs() < 5e-16);
        assert_eq!(r.excess_return.d1[0], 0.);
        assert!((r.excess_return.d1[1] - gross * 1.5).abs() < 1e-15);
        assert!((r.predicted_forward.d2[0][1] - r.predicted_forward.val * 2.25).abs() < 1e-15);
        let inverse =
            evaluate_bekaert_hodrick_fx_predictability(&BekaertHodrickFxPredictabilitySpec {
                spot_fx: c(1.) / s.spot_fx,
                domestic_rate: s.foreign_rate,
                foreign_rate: s.domestic_rate,
                carry: -s.carry,
                risk_premium: -s.risk_premium,
                ..s
            });
        assert!((inverse.predicted_forward.val * r.predicted_forward.val - 1.).abs() < 5e-16);
        assert!(((1. + inverse.excess_return.val) * gross - 1.).abs() < 5e-16);
    }

    #[test]
    fn fx_forecast_keeps_representable_levels_when_the_growth_factor_underflows() {
        let r = evaluate_bekaert_hodrick_fx_predictability(&BekaertHodrickFxPredictabilitySpec {
            spot_fx: 1e200,
            domestic_rate: -0.8,
            foreign_rate: 0.,
            carry: 0.,
            risk_premium: 0.,
            horizon: 1000.,
        });
        let expected = 1e200 * (-400_f64).exp() * (-400_f64).exp();
        assert!((r.predicted_forward / expected - 1.).abs() < 5e-14);
    }

    #[test]
    fn us_japan_var_projects_then_sums_monthly_log_returns() {
        let forecast = |rate, months| {
            evaluate_bekaert_hodrick_predictable_fx_forward_excess_return(
                &BekaertHodrickPredictableFxSpec {
                    forward_interest_differential: rate,
                    dividend_yield_differential: Dual::from_value(0.015),
                    lagged_fx_excess_return: Dual::from_value(0.008),
                    cross_market_covariance_beta: Dual::variable(0.65, 1),
                    var_forecast_horizon_months: Dual::from_value(months),
                },
            )
        };
        let rate = Dual::<2>::variable(0.024, 0);
        let one = forecast(rate, 1.);
        let fx = one.one_step_expected_fx_excess_return;
        let total = one.multi_step_cumulative_fx_excess_return;
        assert_eq!((fx.val, fx.d), (total.val, total.d));
        assert_eq!(
            forecast(rate, 0.)
                .multi_step_cumulative_fx_excess_return
                .val,
            0.
        );
        assert!(
            forecast(rate, 1.5)
                .multi_step_cumulative_fx_excess_return
                .val
                .is_nan()
        );
        let six = forecast(rate, 6.);
        // Independent monthly iteration of Tables III A and V A. Table V B
        // gives a univariate forward-bias slope of −6.634 before rounding.
        assert!((six.one_step_expected_fx_excess_return.val - 0.014753934749819).abs() < 1e-14);
        assert!((six.multi_step_cumulative_fx_excess_return.val - 0.060856485399613).abs() < 1e-14);
        assert!((six.implied_fama_forward_bias_slope.val - 1. + 6.634).abs() < 0.01);
        assert!((six.conditional_sharpe_ratio_bound.val - 1.379136614174345).abs() < 1e-13);
        let outputs = |r: BekaertHodrickPredictableFxMetrics<_>| {
            [
                r.multi_step_cumulative_fx_excess_return,
                r.conditional_sharpe_ratio_bound,
            ]
        };
        let h = 1e-6;
        let up = outputs(forecast(rate + h, 6.));
        let dn = outputs(forecast(rate - h, 6.));
        for (i, y) in outputs(six).iter().enumerate() {
            assert_eq!(y.d[1], 0.);
            let fd = (up[i].val - dn[i].val) / (2. * h);
            assert!((y.d[0] - fd).abs() < 1e-7);
        }
    }

    #[test]
    fn fx_vrp_uses_the_supplied_swap_rate_once_and_honors_short_horizons() {
        let c = Dual::<2>::from_value;
        let mut s = DellaCorteRamadoraiSarnoFxVolatilityPremiumSpec {
            realized_fx_volatility_rv: c(0.11),
            model_free_implied_fx_vol_iv: Dual::variable(0.11, 0),
            butterfly_25d_smile_convexity_bf: Dual::variable(0.01, 1),
            forward_discount_carry_idiff: c(-0.02),
            vrp_spot_predictability_beta: c(0.65),
            volatility_insurance_hedging_gamma: c(0.40),
            horizon_years_tau: c(1. / 252.),
        };
        let r = evaluate_della_corte_ramadorai_sarno_fx_volatility_premium(&s);
        assert_eq!(r.fx_volatility_risk_premium_vrp.val, 0.);
        let rx = r.vrp_strategy_expected_excess_return;
        assert!((rx.val + 0.02 / 252.).abs() < 1e-18);
        assert!((rx.d[0] + 0.65 / 252.).abs() < 1e-18);
        assert_eq!(rx.d[1], 0.);
        s.horizon_years_tau = c(0.);
        assert_eq!(
            evaluate_della_corte_ramadorai_sarno_fx_volatility_premium(&s)
                .vrp_strategy_expected_excess_return
                .val,
            0.
        );
    }

    #[test]
    fn dollar_carry_uses_the_discount_for_direction_and_log_sdf_risk_for_size() {
        let c = Dual::<1>::from_value;
        for (rate, w) in [(0.04, 1.), (0.03, 0.), (0.02, -1.)] {
            let r = evaluate_lustig_roussanov_verdelhan_countercyclical_dollar_carry(
                &LustigRoussanovVerdelhanDollarCarrySpec {
                    us_short_rate_r_usd: c(0.03),
                    basket_foreign_short_rate_r_star: c(rate),
                    us_sdf_volatility_sigma_us: Dual::variable(0.42, 0),
                    foreign_sdf_volatility_sigma_star: c(0.34),
                    us_recession_macro_slowdown_z: c(0.65),
                    afd_predictability_slope_beta: c(1.85),
                },
            );
            assert_eq!(r.dollar_carry_position_weight.val, w);
            let rx = r.conditional_dollar_carry_expected_return;
            assert!((rx.val - w * 0.0304).abs() < 1e-16);
            assert_eq!(rx.d, [w * 0.42]);
        }
    }

    #[test]
    fn peso_carry_prices_unhedged_cashflows_and_uses_total_hedged_variance() {
        let c = Dual::<2>::from_value;
        let mut s = BurnsideEichenbaumRebeloPesoCarrySpec {
            interest_rate_differential_carry: c(0.04),
            peso_disaster_probability_p: c(0.02),
            disaster_currency_depreciation_d: c(0.30),
            otm_put_option_premium_cost: Dual::variable(0.01, 0),
            otm_put_moneyness_floor_loss: Dual::variable(0.10, 1),
            normal_fx_volatility_sigma: c(0.10),
        };
        let r = evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf(&s);
        let sdf = r.implied_peso_state_sdf_jump_ratio;
        assert!((0.98 * 0.04 + 0.02 * sdf.val * (0.04 - 0.30)).abs() < 1e-16);
        assert_eq!(sdf.d, [0., 0.]);
        let mean = 0.98 * 0.03 - 0.02 * 0.07;
        let variance = 0.98 * (0.1_f64.powi(2) + (0.03_f64 - mean).powi(2))
            + 0.02 * (-0.07_f64 - mean).powi(2);
        let sr = r.peso_adjusted_carry_sharpe_ratio;
        assert!((sr.val - mean / variance.sqrt()).abs() < 1e-15);
        assert!((sr.d[0] + 1. / variance.sqrt()).abs() < 1e-14);
        assert_eq!(r.put_protected_hedged_carry_return_bps.d, [-10_000., -200.]);
        s.otm_put_moneyness_floor_loss = c(0.4);
        let no_exercise = evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf(&s);
        assert!((no_exercise.put_protected_hedged_carry_return_bps.val - 240.).abs() < 1e-12);
        s.otm_put_moneyness_floor_loss = c(0.10);
        s.peso_disaster_probability_p = Dual::variable(0., 1);
        let no_crash = evaluate_burnside_eichenbaum_rebelo_hedged_carry_peso_sdf(&s);
        assert!(no_crash.implied_peso_state_sdf_jump_ratio.val.is_nan());
        assert_eq!(no_crash.unhedged_carry_expected_return_bps.val, 400.);
        // Sharpe(p) = (0.3 - p) / sqrt(1 - p²).
        assert!((no_crash.peso_adjusted_carry_sharpe_ratio.d[1] + 1.).abs() <= 2. * f64::EPSILON);
    }

    #[test]
    fn feer_positions_change_direction_without_additional_returns() {
        let c = Dual::<1>::from_value;
        let trade = |gap| {
            evaluate_jorda_taylor_feer_conditioned_fx_carry(
                &JordaTaylorFeerConditionedFxCarryConfig {
                    nominal_interest_carry_spread: c(0.02),
                    feer_real_overvaluation_gap: Dual::variable(gap, 0),
                    feer_error_correction_speed: c(0.25),
                    fundamental_equilibrium_drift: c(0.005),
                    fx_return_volatility: c(0.10),
                },
            )
        };
        assert_eq!(trade(0.10).feer_conditioned_expected_return.val, 0.);
        let r = trade(0.12);
        assert!(r.crash_skewness_shield_improvement.val.is_nan());
        assert_eq!(r.pair_profile[3].naive_carry_signal.val, 1.);
        assert_eq!(r.pair_profile[3].feer_conditioned_signal.val, -1.);
        assert_eq!(
            r.naive_carry_expected_return.val,
            -r.feer_conditioned_expected_return.val
        );
        assert!((r.feer_conditioned_sharpe_ratio.val - 0.05).abs() < 1e-14);
        assert_eq!(r.feer_conditioned_sharpe_ratio.d, [2.5]);
    }

    #[test]
    fn downside_beta_prices_risk_without_changing_observed_carry() {
        let c = Dual::<1>::from_value;
        let r = evaluate_lettau_maggiori_weber_downside_risk_fx_carry(
            &LettauMaggioriWeberDownsideFxSpec {
                interest_rate_differential: c(0.052),
                expected_spot_change: c(-0.052),
                unconditional_market_beta: c(0.24),
                conditional_downside_beta: Dual::variable(0.68, 0),
                market_risk_price: c(0.045),
                downside_beta_risk_price: c(0.072),
                downside_fx_volatility: c(0.115),
            },
        );
        assert_eq!(r.carry_to_downside_vol_ratio.val, 0.);
        assert_eq!(r.carry_to_downside_vol_ratio.d, [0.]);
        assert!((r.dr_capm_pricing_alpha_bps.val + 424.8).abs() < 1e-12);
        assert!((r.dr_capm_pricing_alpha_bps.d[0] + 720.).abs() < 1e-12);
    }

    #[test]
    fn fomc_uncertainty_loadings_keep_the_zero_level_and_its_slope() {
        let c = Dual::<1>::from_value;
        let r = evaluate_mueller_tahbaz_salehi_vedolin_fomc_fx_uncertainty(
            &MuellerTahbazSalehiVedolinFomcFxSpec {
                monetary_policy_uncertainty_sigma_mpu: Dual::variable(0., 0),
                foreign_minus_us_rate_differential_di: c(0.02),
                baseline_fomc_drift_alpha: c(0.),
                mpu_return_loading_beta_mpu: c(0.1),
                carry_mpu_interaction_slope_beta_c: c(0.065),
                dealer_intermediary_risk_aversion_gamma: c(1.35),
            },
        );
        let y = r.total_fomc_announcement_fx_premium_bps;
        assert_eq!(y.val, 0.);
        assert!((y.d[0] - 13500. * (0.1 + 0.02 * 0.065)).abs() < 1e-11);
    }

    #[test]
    fn fundamental_forecast_rmse_matches_the_innovation_recurrence() {
        let c = Dual::<1>::from_value;
        let forecast = |speed| {
            evaluate_mark_exchange_rate_fundamentals_long_horizon_predictability(
                &MarkLongHorizonFxPredictabilitySpec {
                    log_monetary_fundamental: c(0.14),
                    log_spot_exchange_rate: c(0.05),
                    quarterly_mean_reversion_speed: Dual::variable(speed, 0),
                    forecast_horizon_quarters: c(16.),
                    quarterly_exchange_rate_volatility: c(0.048),
                },
            )
        };
        let rw = forecast(0.);
        assert_eq!(rw.expected_cumulative_fx_return.val, 0.);
        assert_eq!(rw.long_horizon_slope_beta_k.d, [16.]);
        assert_eq!(rw.random_walk_rmse_reduction_share.val, 0.);
        let r = forecast(0.075);
        let mut variance = 0.;
        let mut gap = 0.09;
        for _ in 0..16 {
            gap *= (-0.075_f64).exp();
            variance = variance * (-0.15_f64).exp() + 0.048_f64.powi(2);
        }
        let rmse = variance.sqrt();
        assert!((r.expected_cumulative_fx_return.val - (0.09 - gap)).abs() < 1e-15);
        assert!(
            (r.random_walk_rmse_reduction_share.val + rmse / rmse.hypot(0.09 - gap) - 1.).abs()
                < 1e-15
        );
    }

    #[test]
    fn svensson_drift_and_exact_credibility_ceiling() {
        let c = Dual::<1>::from_value;
        for (rate, breach) in [(0.01, 0.), (0.02, 0.), (0.03, 0.01)] {
            let r = evaluate_svensson_target_zone_realignment_expected_depreciation_drift(
                &SvenssonTargetZoneRealignmentDriftSpec {
                    interest_rate_differential: c(rate),
                    band_deviation_from_parity: c(0.01),
                    within_band_mean_reversion: Dual::variable(0., 0),
                    band_half_width: c(0.02),
                    forecast_horizon_years: c(0.5),
                },
            );
            assert_eq!(r.expected_realignment_devaluation_rate.val, rate);
            assert_eq!(r.expected_realignment_devaluation_rate.d, [0.01]);
            assert!((r.realignment_credibility_breach.val - breach).abs() < 1e-16);
        }
    }

    #[test]
    fn target_zone_satisfies_the_drifted_ode_and_smooth_pasting() {
        let c = ql_ad::Dual2::<1>::from_value;
        for (b, sigma, alpha, mu) in [
            (0.08, 0.06, 2.5, 0.005),
            (0.08, 0.06, 2.5, -0.005),
            (0.08, 0.00001, 0.1, 0.),
            (0.001, 0.50, 5., 0.),
            (0.08, 0.06, 2.5, 20.),
        ] {
            for f in [-b, b * 0.25, b] {
                let r = evaluate_krugman_target_zone_honeymoon_smooth_pasting_fx_band(
                    &KrugmanTargetZoneHoneymoonFxSpec {
                        current_fundamental: ql_ad::Dual2::variable(f, 0),
                        upper_fundamental_boundary: c(b),
                        fundamental_volatility: c(sigma),
                        interest_rate_semi_elasticity: c(alpha),
                        fundamental_drift: c(mu),
                    },
                );
                let y = r.target_zone_exchange_rate;
                let drift = mu * y.d1[0] + 0.5 * sigma * sigma * y.d2[0][0];
                assert!((y.val - f - alpha * drift).abs() < b * 1e-13);
                assert!((r.conditional_fx_volatility.val - sigma * y.d1[0]).abs() < sigma * 1e-14);
                assert!(r.honeymoon_stabilization_wedge.val >= 0.);
                if f.abs() == b {
                    assert_eq!(r.conditional_fx_volatility.val, 0.);
                }
            }
        }
    }

    #[test]
    fn implied_sdf_triangle_and_premium_are_consistent_under_quote_inversion() {
        let eval = |d, f, s| {
            evaluate_brennan_xia_international_stochastic_discount_factor_fx(
                &BrennanXiaInternationalSdfSpec {
                    domestic_sdf_volatility: d,
                    foreign_sdf_volatility: f,
                    exchange_rate_volatility: s,
                    corr_domestic_sdf_fx: -0.35,
                    interest_rate_differential: 0.015,
                },
            )
        };
        let r = eval(0.45, 0.38, 0.11);
        let inv = eval(0.38, 0.45, 0.11);
        assert!(
            r.market_incompleteness_volatility.is_nan() && r.implied_fama_forward_beta.is_nan()
        );
        assert!((r.currency_risk_premium_bps - 290.5).abs() < 1e-12);
        assert_eq!(inv.currency_risk_premium_bps, -r.currency_risk_premium_bps);
        assert_eq!(
            inv.implied_international_sdf_correlation,
            r.implied_international_sdf_correlation
        );
        assert_eq!(eval(0.1, 0.1, 0.).currency_risk_premium_bps, 0.);
        for scale in [1e-180, 1., 1e150] {
            let corr =
                |s| eval(3. * scale, 4. * scale, s * scale).implied_international_sdf_correlation;
            assert!(corr(5.).abs() < 1e-15);
        }
        let corr = |s| eval(0.1, 0.1, s).implied_international_sdf_correlation;
        assert_eq!(corr(0.), 1.);
        assert_eq!(corr(0.2), -1.);
        assert!(corr(0.21).is_nan() && corr(f64::NAN).is_nan());
        let (a, b) = (1e-6, 32.13);
        assert_eq!(eval(a, b, a + b).implied_international_sdf_correlation, -1.);
        assert_eq!(eval(a, b, b - a).implied_international_sdf_correlation, 1.);
        assert!(
            eval(0., 0.1, 0.1)
                .implied_international_sdf_correlation
                .is_nan()
        );
        assert!(
            eval(0.2, 0.1, 0.09)
                .implied_international_sdf_correlation
                .is_nan()
        );
    }

    #[test]
    fn short_correlation_payoff_retains_the_nearly_flat_cross_and_its_risk() {
        let c = Dual::<1>::from_value;
        let s = MuellerStathopoulosVedolinFxCorrSpec {
            pair1_implied_vol: c(0.1),
            pair2_implied_vol: c(0.1),
            cross_pair_implied_vol: Dual::variable(1e-12, 0),
            physical_realized_correlation: c(1.),
            global_sdf_crash_price: c(0.45),
        };
        let r = evaluate_mueller_stathopoulos_vedolin_fx_correlation_risk(&s);
        assert_eq!(r.triangle_implied_correlation_q.val, 1.);
        let y = r.fx_dispersion_strategy_return_pct;
        assert!((y.val + 5e-21).abs() < 1e-35);
        assert!((y.d[0] + 1e-8).abs() < 1e-22);
        let r = evaluate_mueller_stathopoulos_vedolin_fx_correlation_risk(
            &MuellerStathopoulosVedolinFxCorrSpec {
                cross_pair_implied_vol: c(0.1),
                physical_realized_correlation: c(0.25),
                ..s
            },
        );
        assert_eq!(r.fx_dispersion_strategy_return_pct.val, 25.);
        assert!((r.cross_country_sdf_dispersion.val - 0.1 / 3_f64.sqrt()).abs() < 1e-16);
    }

    #[test]
    fn outside_band_call_bounds_realignment_without_a_probability_floor() {
        let c = Dual::<1>::from_value;
        let s = CampaChangTargetZoneSpec {
            forward_exchange_rate: c(1.),
            upper_band_ceiling: c(1.1),
            observed_outside_band_call: Dual::variable(0., 0),
            outside_band_strike: c(1.1),
            conditional_realignment_jump: c(0.2),
            domestic_rate: c(0.04),
            maturity_years: c(0.5),
        };
        let free = evaluate_campa_chang_target_zone_credibility_option(&s);
        assert_eq!(free.minimal_realignment_probability.val, 0.);
        assert_eq!(free.target_zone_credibility_index.val, 1.);
        assert!((free.minimal_realignment_probability.d[0] - 0.02_f64.exp() / 0.2).abs() < 1e-14);
        // Terminal spot 1.30 with probability 0.25 and 0.90 otherwise.
        let quote = |price| {
            evaluate_campa_chang_target_zone_credibility_option(&CampaChangTargetZoneSpec {
                observed_outside_band_call: c(price * (-0.02_f64).exp()),
                ..s
            })
        };
        assert!((quote(0.05).minimal_realignment_probability.val - 0.25).abs() < 1e-15);
        assert!((quote(0.05).realignment_forward_premium_bps.val - 500.).abs() < 1e-12);
        assert!(quote(0.19).minimal_realignment_probability.val.is_nan());
    }

    #[test]
    fn home_liquidity_raises_the_foreign_deposit_premium_and_lowers_its_level() {
        let c = Dual::<1>::from_value;
        let s = EngelFxInterestRateRiskPremiumSpec {
            real_interest_differential: c(0.),
            interest_differential_persistence: c(0.25),
            home_liquidity_yield: Dual::variable(0.01, 0),
            liquidity_persistence: c(0.5),
            short_horizon_carry_loading: c(1.4),
        };
        let r = evaluate_engel_exchange_rate_interest_rate_risk_premium(&s);
        assert_eq!(r.short_run_fx_risk_premium_bps.val, 100.);
        assert_eq!(r.equilibrium_real_exchange_rate_deviation.val, -0.02);
        assert_eq!(r.equilibrium_real_exchange_rate_deviation.d, [-2.]);
        let flat = evaluate_engel_exchange_rate_interest_rate_risk_premium(
            &EngelFxInterestRateRiskPremiumSpec {
                real_interest_differential: c(0.02),
                interest_differential_persistence: c(0.),
                liquidity_persistence: c(0.),
                ..s
            },
        );
        assert!(
            (flat.cumulative_risk_premium_level.val + flat.short_run_fx_risk_premium_bps.val / 1e4)
                .abs()
                < 1e-16
        );
    }

    #[test]
    fn zero_crash_hazard_or_zero_intensity_tilt_has_no_premium() {
        let c = Dual::<1>::from_value;
        let r = |carry, gamma| {
            evaluate_chernov_graveline_zviadadze_fx_crash_jump_intensity(
                &ChernovGravelineZviadadzeFxCrashSpec {
                    interest_rate_differential: c(carry),
                    diffusive_fx_volatility: c(0.1),
                    baseline_jump_intensity: c(0.),
                    carry_jump_intensity_slope: c(4.5),
                    mean_crash_jump_size: c(0.14),
                    jump_risk_aversion: Dual::variable(gamma, 0),
                },
            )
        };
        for carry in [-0.01, 0.] {
            assert_eq!(r(carry, 5.5).crash_jump_risk_premium_bps.val, 0.);
        }
        let y = r(0.04, 0.);
        assert!(y.implied_risk_reversal_skew.val.is_nan());
        assert_eq!(
            y.risk_neutral_crash_intensity.val,
            y.physical_crash_intensity.val
        );
        assert_eq!(y.crash_jump_risk_premium_bps.val, 0.);
        let sensitivity = 10_000. * 0.18 * 0.14 * (1. - (-0.14_f64).exp());
        assert!((y.crash_jump_risk_premium_bps.d[0] - sensitivity).abs() < 1e-13);
        assert!(
            (r(0.04, 1e-18).crash_jump_risk_premium_bps.val / 1e-18 - sensitivity).abs() < 1e-13
        );
    }

    #[test]
    fn bond_carry_adds_the_local_spread_and_rolls_each_bond_one_month() {
        let c = Dual::<1>::from_value;
        for speed in [0., 0.28] {
            let r = evaluate_lustig_stathopoulos_verdelhan_term_structure_fx_carry(
                &LustigStathopoulosVerdelhanTermCarryConfig {
                    short_horizon_fx_carry_premium: c(0.048),
                    funding_currency_bond_term_premium: c(0.024),
                    investment_currency_bond_term_premium: c(-0.012),
                    country_factor_mean_reversion: Dual::variable(speed, 0),
                    permanent_sdf_component_share: c(0.78),
                },
            );
            let ten = r.ten_year_bond_carry_excess_return;
            assert!((ten.val - 0.012).abs() < 1e-16);
            assert_eq!(ten.d, [0.]);
            assert!((r.long_horizon_urp_convergence_ratio.val - 0.75).abs() < 1e-15);
            // Monthly loading recurrence in Appendix D.1.
            let rho = (-speed / 12.).exp();
            let b = |n| (1..n).fold(0., |acc, _| 1. + rho * acc);
            for (months, y) in [12, 24, 60, 120]
                .into_iter()
                .zip(r.maturity_carry_excess_returns)
            {
                let expected = 0.048 - 0.036 * b(months) / b(120);
                assert!((y.val - expected).abs() < 1e-15);
            }
            if speed == 0. {
                let expected = -0.036 * 11. / 119. * 4.5;
                assert!((r.short_minus_long_carry_slope.d[0] - expected).abs() < 1e-15);
            }
        }
    }

    #[test]
    fn regime_carry_uses_signed_rate_differentials_and_blends_only_at_the_threshold() {
        let c = Dual::<1>::from_value;
        let eval = |carry, vol| {
            evaluate_clarida_davis_pedersen_fx_carry_vol_regime(
                &ClaridaDavisPedersenCarryRegimeConfig {
                    interest_rate_differential: Dual::variable(carry, 0),
                    fx_volatility_level: c(vol),
                    regime_threshold_volatility: c(0.135),
                    low_vol_fama_beta: c(-0.62),
                    high_vol_unwind_beta: c(1.52),
                },
            )
        };
        assert_eq!(eval(0., 0.10).expected_carry_excess_return_bps.val, 0.);
        for (vol, weight, db) in [(0.10, 0., 16200.), (0.135, 0.5, 5500.), (0.18, 1., -5200.)] {
            let r = eval(0.044, vol);
            let y = r.expected_carry_excess_return_bps;
            assert!(r.implied_risk_reversal_skew_vol_pts.val.is_nan());
            assert_eq!(r.high_volatility_regime_prob.val, weight);
            assert_eq!(
                eval(-0.044, vol).expected_carry_excess_return_bps.val,
                -y.val
            );
            assert!((y.d[0] - db).abs() < 1e-11);
        }
    }

    fn quote() -> FxSmileQuote<f64> {
        FxSmileQuote {
            atm_vol: 0.10,
            rr_25d: 0.01,
            bf_25d: 0.005,
        }
    }

    fn convertible<T: ql_ad::Real>(corr: T) -> CrossCurrencyConvertibleWarrantSpec<T> {
        let c = T::from_f64;
        CrossCurrencyConvertibleWarrantSpec {
            domestic_stock_spot: c(100.),
            domestic_conversion_strike: c(100.),
            spot_fx_for_per_dom: c(1.1),
            fixed_contractual_fx_for_per_dom: c(1.1),
            foreign_bond_par: c(100.),
            foreign_coupon_rate: c(0.),
            r_domestic: c(0.03),
            r_foreign: c(0.02),
            stock_dividend_yield: c(0.01),
            credit_spread: c(0.),
            stock_vol: c(0.2),
            fx_vol: c(0.1),
            corr_stock_fx: corr,
            maturity: c(1.),
        }
    }

    #[test]
    fn convertible_quanto_and_composite_have_opposite_correlation_risk() {
        let spec = convertible(Dual::<1>::variable(0.5, 0));
        let r = price_cross_currency_convertible_and_warrant_bond(&spec);
        // The translated stock must earn the bond rate less dividends. Its
        // covariance with FX therefore enters the local stock drift negatively.
        let carry = 0.03_f64 - 0.01 - 0.5 * 0.2 * 0.1;
        let forward = 100. * carry.exp();
        let df = (-0.02_f64).exp();
        let call = ql_vol::black76_price(forward, 100., 0.2, 1., df, true);
        let d1 = (carry + 0.5 * 0.2 * 0.2) / 0.2;
        let rho = -0.2 * 0.1 * df * forward * ql_math::norm_cdf(d1);
        let quanto = r.quanto_detachable_warrant_bond_price;
        assert!((r.quanto_adjusted_dividend_yield.val - (0.02 - carry)).abs() < 1e-14);
        assert!((quanto.val - 100. * df - call).abs() < 1e-12);
        assert!((quanto.d[0] - rho).abs() < 1e-12);
        assert!(r.composite_detachable_warrant_bond_price.d[0] > 0.);
    }

    #[test]
    fn convertible_books_each_coupon_once_and_honors_conversion_parity() {
        let mut s = CrossCurrencyConvertibleWarrantSpec {
            domestic_stock_spot: 80.,
            r_foreign: 0.,
            stock_dividend_yield: 0.,
            fx_vol: 0.,
            ..convertible(0.)
        };
        let price = |s: &CrossCurrencyConvertibleWarrantSpec| {
            price_cross_currency_convertible_and_warrant_bond(s).embedded_cross_currency_cb_price
        };
        let zero = price(&s);
        s.foreign_coupon_rate = 0.001;
        let gain = price(&s) - zero;
        assert!(gain > 0. && gain <= 0.1 + 1e-12, "coupon gain {gain}");

        s.domestic_stock_spot = 100.;
        s.stock_dividend_yield = 0.04;
        s.r_foreign = 0.02;
        s.credit_spread = 0.03;
        s.maturity = 5.;
        assert!(price(&s) >= 100. - 1e-12);
    }

    #[test]
    fn convertible_early_conversion_respects_units_and_an_intermediate_election() {
        let s = CrossCurrencyConvertibleWarrantSpec {
            domestic_stock_spot: 95.,
            r_foreign: 0.,
            stock_dividend_yield: 0.1,
            fx_vol: 0.,
            maturity: 5.,
            ..convertible(0.)
        };
        let price = price_cross_currency_convertible_and_warrant_bond(&s);
        // Convert after five steps if ITM, otherwise keep the face amount.
        // With zero rates this policy alone beats waiting until year five.
        let policy =
            100. + ql_vol::black_scholes_price(95., 100., 0.2, 5. * 5. / 16., 0., 0.1, true);
        assert!(policy > price.composite_detachable_warrant_bond_price);
        assert!(price.embedded_cross_currency_cb_price >= policy);
        let scaled = price_cross_currency_convertible_and_warrant_bond(
            &CrossCurrencyConvertibleWarrantSpec {
                spot_fx_for_per_dom: 1.1e-12,
                fixed_contractual_fx_for_per_dom: 1.1e-12,
                foreign_bond_par: 1e-10,
                ..s
            },
        );
        for (original, tiny) in [
            (
                price.composite_detachable_warrant_bond_price,
                scaled.composite_detachable_warrant_bond_price,
            ),
            (
                price.quanto_detachable_warrant_bond_price,
                scaled.quanto_detachable_warrant_bond_price,
            ),
            (
                price.embedded_cross_currency_cb_price,
                scaled.embedded_cross_currency_cb_price,
            ),
        ] {
            assert!((original - tiny * 1e12).abs() < 1e-11);
        }
    }

    #[test]
    fn convertible_single_risk_factor_retains_atm_vega_at_zero() {
        type D = Dual<1>;
        let c = D::from_value;
        for sigma in [0., 1e-200, 1e-12] {
            let v = D::variable(sigma, 0);
            for (stock_vol, fx_vol) in [(v, c(0.)), (c(0.), v)] {
                let spec = CrossCurrencyConvertibleWarrantSpec {
                    spot_fx_for_per_dom: c(1.),
                    fixed_contractual_fx_for_per_dom: c(1.),
                    stock_vol,
                    fx_vol,
                    r_domestic: c(0.),
                    r_foreign: c(0.),
                    stock_dividend_yield: c(0.),
                    ..convertible(c(0.))
                };
                let report = price_cross_currency_convertible_and_warrant_bond(&spec);
                assert_eq!(report.composite_fx_equity_vol.into_parts(), v.into_parts());
                let vega = 100. / std::f64::consts::TAU.sqrt();
                assert!((report.composite_detachable_warrant_bond_price.d[0] - vega).abs() < 1e-12);
                if fx_vol.d[0] == 0. {
                    assert_eq!(
                        report.composite_vs_quanto_warrant_spread.into_parts(),
                        c(0.).into_parts()
                    );
                }
            }
        }
    }

    #[test]
    fn convertible_composite_vol_preserves_joint_scale_and_offsetting_risk() {
        type D = ql_ad::Dual2<2>;
        for scale in [1., 1e-200] {
            let spec = CrossCurrencyConvertibleWarrantSpec {
                stock_vol: D::variable(3. * scale, 0),
                fx_vol: D::variable(4. * scale, 1),
                ..convertible(D::from_value(0.))
            };
            let out = price_cross_currency_convertible_and_warrant_bond(&spec);
            let v = out.composite_fx_equity_vol;
            assert!((v.val / scale - 5.).abs() < 1e-14);
            assert!((v.d1[0] - 0.6).abs() < 1e-14);
            assert!((v.d1[1] - 0.8).abs() < 1e-14);
            assert!((v.d2[0][1] * scale + 12. / 125.).abs() < 1e-14);
        }
        let spec = CrossCurrencyConvertibleWarrantSpec {
            stock_vol: 0.1,
            fx_vol: 0.1_f64.next_down(),
            ..convertible(-1.)
        };
        let out = price_cross_currency_convertible_and_warrant_bond(&spec);
        assert_eq!(out.composite_fx_equity_vol, spec.stock_vol - spec.fx_vol);

        // A change of stock volatility in relative units has finite
        // curvature even if the square of its absolute seed underflows.
        let stock = D::variable(3., 0) * 1e-200;
        let spec = CrossCurrencyConvertibleWarrantSpec {
            stock_vol: stock,
            fx_vol: D::from_value(4e-200),
            ..convertible(D::from_value(0.))
        };
        let out = price_cross_currency_convertible_and_warrant_bond(&spec);
        assert!((out.composite_fx_equity_vol.d2[0][0] / 1e-200 - 16. / 125.).abs() < 1e-14);
    }

    #[test]
    fn convertible_low_volatility_rolls_at_the_forward_with_valid_probabilities() {
        let s = CrossCurrencyConvertibleWarrantSpec {
            domestic_stock_spot: 95.,
            r_foreign: 0.08,
            stock_dividend_yield: 0.,
            foreign_coupon_rate: 0.02,
            stock_vol: 0.001,
            fx_vol: 0.,
            ..convertible(0.)
        };
        // Conversion at maturity wins at every terminal node. The holder
        // receives the preceding 15 coupons and the converted stock.
        let coupons: f64 = (1..16)
            .map(|i| 2. / 16. * (-0.08 * i as f64 / 16.).exp())
            .sum();
        let r = price_cross_currency_convertible_and_warrant_bond(&s);
        assert!((r.embedded_cross_currency_cb_price - 95. - coupons).abs() < 1e-7);
        for (t, vol) in [(0., 0.2), (1., 0.)] {
            let s = CrossCurrencyConvertibleWarrantSpec {
                domestic_stock_spot: 100.,
                r_foreign: 0.,
                foreign_coupon_rate: 0.,
                maturity: t,
                stock_vol: vol,
                ..s
            };
            let r = price_cross_currency_convertible_and_warrant_bond(&s);
            assert_eq!(r.composite_fx_equity_vol, vol);
            assert_eq!(r.composite_detachable_warrant_bond_price, 100.);
            assert_eq!(r.embedded_cross_currency_cb_price, 100.);
        }
    }

    #[test]
    fn sticky_delta_strikes_and_vanna_volga_pillar_interpolation() {
        let sm = FxVannaVolgaSmile::new(100.0, 0.03, 0.01, 1.0, quote());
        let dp = garman_kohlhagen_spot_delta(100.0, sm.k1, sm.sigma1, 1.0, 0.03, 0.01, false);
        let dc = garman_kohlhagen_spot_delta(100.0, sm.k3, sm.sigma3, 1.0, 0.03, 0.01, true);
        assert!((dp + 0.25).abs() < 1e-12);
        assert!((dc - 0.25).abs() < 1e-12);
        let atm_call = garman_kohlhagen_spot_delta(100.0, sm.k2, sm.sigma2, 1.0, 0.03, 0.01, true);
        let atm_put = garman_kohlhagen_spot_delta(100.0, sm.k2, sm.sigma2, 1.0, 0.03, 0.01, false);
        assert!((atm_call + atm_put - (-0.0)).abs() < 1e-12);
        assert!((sm.implied_vol(sm.k1) - sm.sigma1).abs() < 1e-12);
        assert!((sm.implied_vol(sm.k2) - sm.sigma2).abs() < 1e-12);
        assert!((sm.implied_vol(sm.k3) - sm.sigma3).abs() < 1e-12);
    }

    #[test]
    fn digital_and_barrier_cash_follow_deterministic_carry() {
        let flat = FxSmileQuote {
            atm_vol: 0.,
            rr_25d: 0.,
            bf_25d: 0.,
        };
        for (rd, rf) in [(0.05_f64, 0.), (0., 0.05)] {
            let sm = FxVannaVolgaSmile::new(1., rd, rf, 1., flat);
            let f = (rd - rf).exp();
            for k in [1.0_f64.midpoint(f), f] {
                let call = sm.price_digital_cash_dom(k, true);
                let put = sm.price_digital_cash_dom(k, false);
                assert_eq!(call, if f > k { (-rd).exp() } else { 0. });
                assert_eq!(call + put, (-rd).exp());
            }
            for atm_vol in [0., 1e-6] {
                let sm = FxVannaVolgaSmile::new(1., rd, rf, 1., FxSmileQuote { atm_vol, ..flat });
                let up = rd > rf;
                let hit = f.sqrt();
                let miss = f * f;
                assert!((sm.price_one_touch(hit, up, false) - (-0.5 * rd).exp()).abs() < 1e-10);
                assert!((sm.price_one_touch(hit, up, true) - (-rd).exp()).abs() < 1e-12);
                assert_eq!(sm.price_one_touch(miss, up, true), 0.);
                assert_eq!(sm.price_knock_out_barrier(1., hit, up, up), 0.);
                let untouched = sm.price_knock_out_barrier(1., miss, up, up);
                assert!((untouched - (-rd).exp() * (f - 1.).abs()).abs() < 1e-14);
            }
        }
        let tiny = FxVannaVolgaSmile::new(
            1.,
            0.,
            0.,
            1.,
            FxSmileQuote {
                atm_vol: 1e-15,
                ..flat
            },
        );
        assert!((tiny.price_digital_cash_dom(1., true) - 0.5).abs() < 1e-14);
    }

    #[test]
    fn touch_cash_with_negative_rates_and_tight_corridors() {
        let flat = FxSmileQuote {
            atm_vol: 0.2,
            rr_25d: 0.,
            bf_25d: 0.,
        };
        let sm = FxVannaVolgaSmile::new(1., -0.02, -0.04, 1., flat);
        // Integrate exp(.02*t) * a * phi(a/sqrt(t)) / t^(3/2), a = ln(1.2)/.2.
        assert!((sm.price_one_touch(1.2, true, false) - 0.3655822970765651).abs() < 1e-12);
        // Symmetric log barriers and zero drift. The second nonzero term is below 1e-120.
        let h = 0.04_f64;
        let sm = FxVannaVolgaSmile::new(1., 0.03, 0.01, 1., flat);
        let lambda = std::f64::consts::PI * 0.2 / (2. * h);
        let expected = 4. / std::f64::consts::PI * (-0.03 - 0.5 * lambda * lambda).exp();
        let value = sm.price_double_no_touch((-h).exp(), h.exp());
        assert!((value / expected - 1.).abs() < 1e-11);
    }

    #[test]
    fn smile_digitals_are_bounded_and_independent_of_quote_scale() {
        let q = FxSmileQuote {
            rr_25d: 0.03,
            ..quote()
        };
        let digital = |s, k, call| {
            FxVannaVolgaSmile::new(s, 0.03, 0.01, 1., q).price_digital_cash_dom(k, call)
        };
        for k in [0.8, 1.] {
            let call = digital(1., k, true);
            let put = digital(1., k, false);
            assert!(call >= 0. && put >= 0.);
            assert!((call + put - (-0.03_f64).exp()).abs() < 1e-14);
            assert!((digital(1e-12, k * 1e-12, true) - call).abs() < 1e-9);
        }
    }

    #[test]
    fn narrow_barrier_prices_agree_with_active_wing_quotes() {
        fn prices<T: ql_ad::Real>(sigma: f64, bf: T) -> [T; 3] {
            let d = T::from_f64;
            let smile = FxVannaVolgaSmile::new(
                d(1.),
                d(0.),
                d(0.),
                d(1.),
                FxSmileQuote {
                    atm_vol: d(sigma),
                    rr_25d: d(0.),
                    bf_25d: bf,
                },
            );
            let upper = d(1. + 1e-10);
            [
                smile.price_one_touch(upper, true, true),
                smile.price_double_no_touch(d(1. - 1e-10), upper),
                smile.price_knock_out_barrier(d(1.), upper, true, true),
            ]
        }
        let cash = prices(1e-10, 0.);
        let risk = prices(1e-10, Dual::<1>::variable(0., 0));
        for (price, jet) in cash.into_iter().zip(risk) {
            assert!(price.is_finite() && jet.d[0].is_finite());
            assert!((price - jet.val).abs() < 1e-14);
        }
        assert!((cash[1] - 0.37077750548465926).abs() < 1e-12);
        // With strike at spot the leading cubic term gains another factor of h.
        let sigma = 1e-8;
        let z = (1_f64 + 1e-10).ln() / sigma;
        let limit = sigma * z.powi(4) / (3. * std::f64::consts::TAU.sqrt());
        assert!((prices(sigma, 0.)[2] / limit - 1.).abs() < 1e-4);
    }

    #[test]
    fn knockout_cash_vanishes_cubically_as_strike_approaches_the_wall() {
        let sigma = 0.2;
        let smile = FxVannaVolgaSmile::new(
            1.,
            0.03,
            0.01,
            1.,
            FxSmileQuote {
                atm_vol: sigma,
                rr_25d: 0.,
                bf_25d: 0.,
            },
        );
        for (up, wall) in [(true, 1.2_f64), (false, 0.8)] {
            let h = wall.ln().abs();
            let density = (-0.5 * (h / sigma).powi(2)).exp() / std::f64::consts::TAU.sqrt();
            for gap in [1e-7, 1e-8, 1e-9] {
                let k = if up { wall - gap } else { wall + gap };
                let width = ((wall - k) / k).ln_1p().abs();
                // The payoff and the killed density vanish linearly at opposite edges.
                let limit = (-0.03_f64).exp() * wall * density * h * (width / sigma).powi(3) / 3.;
                let pv = smile.price_knock_out_barrier(k, wall, up, up);
                assert!(
                    (pv / limit - 1.).abs() < 1e-6,
                    "wall={wall}, gap={gap}, pv={pv}"
                );
            }
        }
    }

    #[test]
    fn simultaneous_kiko_and_double_out_recover_the_single_out() {
        fn kiko<T: ql_ad::Real>(expiry: T, is_call: bool, lower_ko: bool) -> T {
            let d = T::from_f64;
            price_fx_kiko_option(&FxKikoOptionSpec {
                spot: d(1.),
                strike: d(1.),
                lower_barrier: d(0.8),
                upper_barrier: d(1.2),
                vol: d(0.2),
                expiry,
                r_dom: d(0.03),
                r_for: d(0.01),
                is_call,
                lower_is_ko_upper_is_ki: lower_ko,
            })
        }
        let flat = FxVannaVolgaSmile::new(
            1.,
            0.03,
            0.01,
            1.,
            FxSmileQuote {
                atm_vol: 0.2,
                rr_25d: 0.,
                bf_25d: 0.,
            },
        );
        for is_call in [true, false] {
            let double = FxDoubleBarrier {
                side: if is_call {
                    FxOptionSide::Call
                } else {
                    FxOptionSide::Put
                },
                spot: 1.,
                strike: 1.,
                lower: 0.8,
                upper: 1.2,
                time: 1.,
                domestic_df: (-0.03_f64).exp(),
                foreign_df: (-0.01_f64).exp(),
                volatility: 0.2,
                previously_touched: false,
            }
            .price()
            .unwrap()
            .knock_out;
            for (lower_ko, wall) in [(true, 0.8), (false, 1.2)] {
                let single = flat.price_knock_out_barrier(1., wall, !lower_ko, is_call);
                let x = kiko(Dual::<1>::variable(1., 0), is_call, lower_ko);
                assert!((x.val + double - single).abs() < 1e-13);
                let h = 1e-5;
                let fd =
                    (kiko(1. + h, is_call, lower_ko) - kiko(1. - h, is_call, lower_ko)) / (2. * h);
                assert!((x.d[0] - fd).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn window_recognizes_known_touches_on_the_monitored_path() {
        for (rd, rf) in [(0.1_f64, 0.), (0., 0.1)] {
            let up = rd > rf;
            let price = |start, end, vol, barrier| {
                price_fx_window_barrier_option(&FxWindowBarrierSpec {
                    spot: 1.,
                    strike: 1.,
                    barrier,
                    vol,
                    expiry: 1.,
                    r_dom: rd,
                    r_for: rf,
                    window_start: start,
                    window_end: end,
                    is_up_and_out: up,
                    is_call: up,
                })
            };
            let vanilla = ((-rf).exp() - (-rd).exp()).abs();
            let wall = ((rd - rf) * 0.8).exp();
            assert!((price(-1., 0.5, 0., wall) - vanilla).abs() < 1e-14);
            assert_eq!(price(0.5, 0.8, 0., wall), 0.);
            assert_eq!(price(0.9, 2., 0., wall), 0.);
            assert_eq!(price(0., 0.5, 0.2, 1.), 0.);
        }
    }

    #[test]
    fn a_window_including_expiry_excludes_payoffs_beyond_the_wall() {
        for up in [false, true] {
            for start in [0., 0.4, 1.] {
                let wall = if up { 1.1 } else { 0.9 };
                let s = FxWindowBarrierSpec {
                    spot: 1.,
                    strike: wall,
                    barrier: wall,
                    vol: 0.2,
                    expiry: 1.,
                    r_dom: 0.03,
                    r_for: 0.01,
                    window_start: start,
                    window_end: 1.,
                    is_up_and_out: up,
                    is_call: up,
                };
                assert_eq!(price_fx_window_barrier_option(&s), 0.);
            }
        }
    }

    #[test]
    fn window_price_respects_the_observation_times_and_moving_boundary() {
        fn value<T: ql_ad::Real>(start: T, end: T, call: bool) -> T {
            let d = T::from_f64;
            price_fx_window_barrier_option(&FxWindowBarrierSpec {
                spot: d(100.),
                strike: d(100.),
                barrier: d(125.),
                vol: d(0.2),
                expiry: d(1.),
                r_dom: d(0.03),
                r_for: d(0.01),
                window_start: start,
                window_end: end,
                is_up_and_out: true,
                is_call: call,
            })
        }
        // Independent integration over both endpoint normals with conditional
        // bridge survival 1 - exp(-2 log(H/S1) log(H/S2) / (vol² dt)).
        for (start, end, call, expected) in [
            (0., 0.5, true, 5.794503557397833),
            (0.5, 0.5, true, 6.910530757150592),
            (0.1, 0.8, true, 3.326533647456419),
            (0.1, 0.8, false, 6.785657503803097),
        ] {
            assert!((value(start, end, call) - expected).abs() < 1e-11);
        }
        let ad = value(Dual::<2>::variable(0.1, 0), Dual::variable(0.8, 1), true);
        let h = 1e-5;
        for (i, a, b) in [(0, h, 0.), (1, 0., h)] {
            let up = value(0.1 + a, 0.8 + b, true);
            let down = value(0.1 - a, 0.8 - b, true);
            assert!((ad.d[i] - (up - down) / (2. * h)).abs() < 1e-8);
        }
        let s = FxWindowBarrierSpec {
            spot: 100.,
            strike: 100.,
            barrier: 85.,
            vol: 40.,
            expiry: 1.,
            r_dom: 0.03,
            r_for: 0.01,
            window_start: 1.,
            window_end: 1.,
            is_up_and_out: false,
            is_call: true,
        };
        // Every in-the-money path survives this terminal observation.
        let vanilla = garman_kohlhagen_price(100., 100., 40., 1., 0.03, 0.01, true);
        assert!((price_fx_window_barrier_option(&s) - vanilla).abs() < 1e-10);
    }

    #[test]
    fn flat_barrier_expiry_and_butterfly_risk_match_repricing() {
        fn prices<T: ql_ad::Real>(t: T, bf: T) -> [T; 4] {
            let d = T::from_f64;
            let sm = FxVannaVolgaSmile::new(
                d(1.1),
                d(0.03),
                d(0.01),
                t,
                FxSmileQuote {
                    atm_vol: d(0.2),
                    rr_25d: d(0.),
                    bf_25d: bf,
                },
            );
            [
                sm.price_knock_out_barrier(d(1.15), d(1.4), true, true),
                sm.price_one_touch(d(1.4), true, true),
                sm.price_one_touch(d(1.4), true, false),
                sm.price_double_no_touch(d(0.9), d(1.4)),
            ]
        }
        let ad = prices(Dual::<2>::variable(1., 0), Dual::variable(0., 1));
        let h = 1e-6;
        for (i, dt, db) in [(0, h, 0.), (1, 0., h)] {
            let up = prices(1. + dt, db);
            let dn = prices(1. - dt, -db);
            for j in 0..ad.len() {
                let fd = (up[j] - dn[j]) / (2. * h);
                assert!((ad[j].d[i] - fd).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn vanna_volga_dual3_quote_sensitivities_match_fd() {
        let base = quote();
        let strikes = [85.0, 95.0, 100.0, 110.0, 125.0];
        let h = 1e-6;
        for &k in &strikes {
            let q = FxSmileQuote {
                atm_vol: Dual::<3>::variable(base.atm_vol, 0),
                rr_25d: Dual::<3>::variable(base.rr_25d, 1),
                bf_25d: Dual::<3>::variable(base.bf_25d, 2),
            };
            let sm = FxVannaVolgaSmile::new(
                Dual::from_value(100.0),
                Dual::from_value(0.03),
                Dual::from_value(0.01),
                Dual::from_value(1.0),
                q,
            );
            let iv = sm.implied_vol(Dual::from_value(k));
            let pv = sm.price_vanna_volga(Dual::from_value(k), true);
            for j in 0..3 {
                let mut up = base;
                let mut dn = base;
                match j {
                    0 => {
                        up.atm_vol += h;
                        dn.atm_vol -= h;
                    }
                    1 => {
                        up.rr_25d += h;
                        dn.rr_25d -= h;
                    }
                    _ => {
                        up.bf_25d += h;
                        dn.bf_25d -= h;
                    }
                }
                let sup = FxVannaVolgaSmile::new(100.0, 0.03, 0.01, 1.0, up);
                let sdn = FxVannaVolgaSmile::new(100.0, 0.03, 0.01, 1.0, dn);
                let fd_iv = (sup.implied_vol(k) - sdn.implied_vol(k)) / (2.0 * h);
                let fd_pv =
                    (sup.price_vanna_volga(k, true) - sdn.price_vanna_volga(k, true)) / (2.0 * h);
                assert!((iv.d[j] - fd_iv).abs() < 1e-6, "iv k={k} j={j}");
                assert!((pv.d[j] - fd_pv).abs() < 1e-6, "pv k={k} j={j}");
            }
        }
    }
}

mod xccs_suite {
    use ql_ad::{Dual2, Real, TapeVar};
    use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
    use ql_fx::*;
    use ql_time::Date;

    fn curves() -> (Date, DiscountCurve<f64>, DiscountCurve<f64>) {
        let reference = Date::from_ymd(2024, 1, 2).unwrap();
        let times: Vec<f64> = (1..=5).map(|i| i as f64).collect();
        let domestic = DiscountCurve::new(
            reference,
            times.clone(),
            times.iter().map(|t| (-0.025 * t).exp()).collect(),
        );
        let foreign = DiscountCurve::new(
            reference,
            times.clone(),
            times.iter().map(|t| (-0.015 * t).exp()).collect(),
        );
        (reference, domestic, foreign)
    }

    fn quotes() -> Vec<XccsQuote> {
        (1..=5)
            .map(|year| XccsQuote {
                maturity_years: year as f64,
                basis_spread: 0.0005 + year as f64 * 0.0001,
            })
            .collect()
    }

    fn calibration_instrument(quote: &XccsQuote, spot: f64) -> ConstNotionalXccs {
        let n = quote.maturity_years.round() as usize;
        ConstNotionalXccs {
            dom_notional: spot,
            for_notional: 1.0,
            spot_fx: spot,
            payment_times: (1..=n).map(|i| i as f64).collect(),
            accrual_fractions: vec![1.0; n],
            for_basis_spread: quote.basis_spread,
            dom_spread: 0.0,
            receive_foreign: true,
        }
    }

    fn near(actual: f64, expected: f64, tol: f64) {
        assert!(
            (actual - expected).abs() <= tol,
            "{actual:.16e} vs {expected:.16e} (tol {tol:.2e})"
        );
    }
    fn report<T: Real>(n: f64, corr: T, spread: T) -> BaranBianchettiMtmXccyBasisSpec<T> {
        let c = T::from_f64;
        BaranBianchettiMtmXccyBasisSpec {
            spot_fx_dom_per_for: c(1.25),
            foreign_notional: c(n),
            payment_times: vec![c(0.5), c(1.)],
            dom_ois_discount_factors: vec![c(0.98), c(0.95)],
            for_xccy_discount_factors: vec![c(0.99), c(0.975)],
            dom_forward_rates: vec![c(0.04 / 0.98), c(0.06 / 0.95)],
            for_forward_rates: vec![c(0.02 / 0.99), c(0.03 / 0.975)],
            quoted_dom_basis_spread: spread,
            dom_rate_vol: c(0.2),
            fx_spot_vol: c(0.1),
            corr_dom_rate_fx: corr,
        }
    }
    #[test]
    fn reset_exchange_signs_and_par_legs_are_independent_of_face() {
        for n in [1., 1e-200, 1e200] {
            let q = report(n, 0., 0.);
            let r = evaluate_baran_bianchetti_mtm_xccy_basis_swap(&q);
            near(r.foreign_leg_pv_in_dom / n, 0., 2e-15);
            near(r.mtm_domestic_leg_pv / n, 0., 2e-15);
            near(r.interim_notional_reset_pv / n, 1.25 * (0.98 - 0.99), 2e-15);
            near(r.par_mtm_basis_spread_bps, 0., 1e-11);
            near(r.par_constant_notional_basis_spread_bps, 0., 1e-11);
            let mut first = report(n, 0.6, 0.003);
            first.payment_times.truncate(1);
            first.dom_ois_discount_factors.truncate(1);
            first.for_xccy_discount_factors.truncate(1);
            first.dom_forward_rates.truncate(1);
            first.for_forward_rates.truncate(1);
            let r = evaluate_baran_bianchetti_mtm_xccy_basis_swap(&first);
            near(r.interim_notional_reset_pv, 0., 0.);
            near(r.fx_reset_convexity_adjustment_pv, 0., 0.);
            near(r.mtm_swap_npv_in_dom / n, 1.25 * 0.003 * 0.5 * 0.98, 2e-15);
        }
    }
    #[test]
    fn reset_convexity_and_quote_risk_match_the_frozen_funding_drift() {
        type D = Dual2<2>;
        let mut q = report(100., D::variable(0.6, 0), D::variable(0.003, 1));
        let r = evaluate_baran_bianchetti_mtm_xccy_basis_swap(&q);
        // Reset at t=1/2, paid at t=1. The first reset is already known.
        let x = 0.1 * 0.2 * 0.5;
        let a = 0.03 / 0.98;
        let g = (-0.6_f64 * x * a).exp();
        let h = (0.6_f64 * x * (1. - a)).exp();
        let n = 125. * 0.99 / 0.98;
        let adjustment = n * ((g - 1.) * 0.95 * (1. + 0.5 * 0.003) + 0.03 * (h - 1.));
        let annuity = 0.5 * (125. * 0.98 + n * g * 0.95);
        let price = adjustment + 0.003 * 0.5 * (125. * 0.98 + n * 0.95);
        near(r.fx_reset_convexity_adjustment_pv.val, adjustment, 2e-14);
        near(r.mtm_swap_npv_in_dom.val, price, 3e-14);
        near(r.mtm_swap_npv_in_dom.d1[1], annuity, 2e-13);
        near(
            r.mtm_swap_npv_in_dom.d2[0][1],
            -0.5 * n * g * 0.95 * x * a,
            1e-14,
        );
        q.quoted_dom_basis_spread = r.par_mtm_basis_spread_bps / 10000.;
        let par = evaluate_baran_bianchetti_mtm_xccy_basis_swap(&q).mtm_swap_npv_in_dom;
        near(par.val, 0., 1e-13);
        near(par.d1[0], 0., 1e-13);
        near(par.d2[0][0], 0., 1e-13);
    }
    #[test]
    fn resetting_swap_small_forwards_and_fair_basis_keep_their_currency_units() {
        let f = FlatForwardCurve::new(Date::EPOCH, 0.03);
        let d = FlatForwardCurve::new(Date::EPOCH, 0.05);
        for n in [1., 1e-200, 1e200] {
            for t in [1., 1e-10] {
                let swap = MtmResettingXccs {
                    for_notional: n,
                    spot_fx: 1.2,
                    payment_times: vec![t],
                    accrual_fractions: vec![t],
                    for_basis_spread: 0.,
                    dom_spread: 1e-20,
                    receive_foreign: true,
                };
                let v = price_mtm_resetting_xccs(&swap, &d, &f, &f);
                let dd = d.discount_factor(t);
                let df = f.discount_factor(t);
                near(v.npv / n / t / 1e-20, -1.2 * dd, 5e-14);
                near(v.fair_foreign_basis_spread / 1e-20, dd / df, 5e-14);
                let ordinary = ConstNotionalXccs {
                    dom_notional: n * 1.2,
                    for_notional: n,
                    spot_fx: 1.2,
                    payment_times: vec![t],
                    accrual_fractions: vec![t],
                    for_basis_spread: 0.,
                    dom_spread: 1e-20,
                    receive_foreign: true,
                };
                near(ordinary.npv(&d, &f, &f) / n / t / 1e-20, -1.2 * dd, 5e-14);
                near(
                    ordinary.fair_foreign_basis_spread(&d, &f, &f) / 1e-20,
                    dd / df,
                    5e-14,
                );
            }
        }
    }
    #[test]
    fn flat_basis_keeps_stub_carry_and_distinct_projection_and_collateral_risk() {
        type D = Dual2<2>;
        let domestic = FlatForwardCurve::new(Date::EPOCH, D::from_f64(0.05));
        for (rp, rc, t) in [
            (0.03, 0.045, 1e-15),
            (0.045, 0.03, 1e-10),
            (0.035, 0.035_f64.next_up(), 1.),
            (0.035, 0.035, 1.),
        ] {
            let p = FlatForwardCurve::new(Date::EPOCH, D::variable(rp, 0));
            let c = FlatForwardCurve::new(Date::EPOCH, D::variable(rc, 1));
            // Coupon accrual and discount time need not use the same clock.
            let tau = t * 365. / 360.;
            let s = MtmResettingXccs {
                for_notional: D::from_f64(1.),
                spot_fx: D::from_f64(1.2),
                payment_times: vec![t],
                accrual_fractions: vec![tau],
                for_basis_spread: D::zero(),
                dom_spread: D::zero(),
                receive_foreign: true,
            };
            let q = ConstNotionalXccs {
                dom_notional: 1.2,
                for_notional: 1.,
                spot_fx: 1.2,
                payment_times: vec![t],
                accrual_fractions: vec![tau],
                for_basis_spread: 0.,
                dom_spread: 0.,
                receive_foreign: true,
            };
            let v = price_mtm_resetting_xccs(&s, &domestic, &p, &c);
            let carry = (rp - rc) * t;
            let expected = 1.2 * carry.exp_m1();
            let fair = -carry.exp_m1() * (rc * t).exp() / tau;
            for (pv, basis) in [
                (v.npv, v.fair_foreign_basis_spread),
                (
                    q.npv(&domestic, &p, &c),
                    q.fair_foreign_basis_spread(&domestic, &p, &c),
                ),
            ] {
                near(pv.val, expected, 3e-15 * expected.abs());
                near(basis.val, fair, 3e-15 * fair.abs());
                for (i, sign, r) in [(0, 1., rp), (1, -1., rc)] {
                    near(pv.d1[i] / t, sign * 1.2 * carry.exp(), 3e-15);
                    near(pv.d2[i][i] / (t * t), 1.2 * carry.exp(), 3e-15);
                    near(basis.d1[i] * tau / t, -sign * (r * t).exp(), 3e-15);
                    near(basis.d2[i][i] * tau / (t * t), -sign * (r * t).exp(), 3e-15);
                }
                near(pv.d2[0][1] / (t * t), -1.2 * carry.exp(), 3e-15);
                near(basis.d2[0][1] * tau / (t * t), 0., 3e-15);
            }
            // Reverse the direction and extend by a short final stub.
            let mut s = s;
            s.receive_foreign = false;
            s.payment_times.push(1.5 * t);
            s.accrual_fractions.push(0.5 * tau);
            let q = ConstNotionalXccs {
                receive_foreign: false,
                payment_times: s.payment_times.clone(),
                accrual_fractions: s.accrual_fractions.clone(),
                ..q
            };
            let reverse = -expected - 1.2 * (-rc * t).exp() * (0.5 * carry).exp_m1();
            let v = price_mtm_resetting_xccs(&s, &domestic, &p, &c);
            for pv in [v.npv, q.npv(&domestic, &p, &c)] {
                near(pv.val, reverse, 3e-15 * reverse.abs());
            }
        }
    }

    #[test]
    fn resetting_swap_covers_stubs_and_preserves_explicit_accruals() {
        let d = FlatForwardCurve::new(Date::EPOCH, 0.03);
        let f = FlatForwardCurve::new(Date::EPOCH, 0.01);
        let c = FlatForwardCurve::new(Date::EPOCH, 0.02);
        let swap = MtmResettingXccs {
            for_notional: 100.,
            spot_fx: 1.2,
            payment_times: vec![0.5, 0.75],
            accrual_fractions: vec![0.51],
            for_basis_spread: 0.001,
            dom_spread: 0.002,
            receive_foreign: true,
        };
        let r = price_mtm_resetting_xccs(&swap, &d, &f, &c);
        let n1 = 120. * c.discount_factor(0.5) / d.discount_factor(0.5);
        assert_eq!(r.reset_notional_profile.len(), 2);
        near(r.reset_notional_profile[1], n1, 3e-14);
        let dom_ann = 120. * 0.51 * d.discount_factor(0.5) + n1 * 0.25 * d.discount_factor(0.75);
        let for_ann = 120. * (0.51 * c.discount_factor(0.5) + 0.25 * c.discount_factor(0.75));
        let floating =
            120. * ((-0.005_f64).exp_m1() + c.discount_factor(0.5) * (-0.0025_f64).exp_m1());
        near(r.npv, floating + 0.001 * for_ann - 0.002 * dom_ann, 5e-15);
        near(
            r.fair_foreign_basis_spread,
            (0.002 * dom_ann - floating) / for_ann,
            1e-16,
        );
        let pay = MtmResettingXccs {
            receive_foreign: false,
            accrual_fractions: vec![0.51, 0.25],
            ..swap
        };
        near(price_mtm_resetting_xccs(&pay, &d, &f, &c).npv, -r.npv, 0.);
    }

    #[test]
    fn matching_spread_coupons_leave_the_projection_basis_and_its_risk() {
        type D = Dual2<2>;
        let c = D::from_value;
        let rate = 0.03_f64.next_up();
        let d = FlatForwardCurve::new(Date::EPOCH, c(0.03));
        let f = FlatForwardCurve::new(Date::EPOCH, D::variable(rate, 0));
        let spread = D::variable(0.05, 1);
        let swap = MtmResettingXccs {
            for_notional: c(1e18),
            spot_fx: c(1.),
            payment_times: vec![1.],
            accrual_fractions: vec![1.],
            for_basis_spread: spread,
            dom_spread: spread,
            receive_foreign: true,
        };
        let npv = price_mtm_resetting_xccs(&swap, &d, &f, &d).npv;
        near(npv.val, 1e18 * (rate - 0.03).exp_m1(), 1e-14);
        near(npv.d1[0] / 1e18, (rate - 0.03).exp(), 1e-15);
        near(npv.d1[1], 0., 0.);
        near(npv.d2[0][1], 0., 0.);
    }

    #[test]
    fn invalid_xccs_inputs_do_not_allocate_impossible_schedules_or_panic() {
        let t = Date::EPOCH;
        let flat = DiscountCurve::new(t, vec![1.], vec![1.]);
        let quote = |maturity_years| XccsQuote {
            maturity_years,
            basis_spread: 0.,
        };
        let bootstrap = |s, foreign, m| {
            CalibratedXccsCurve::bootstrap(t, s, flat.clone(), foreign, &[quote(m)])
        };
        let max = ql_time::MAX_SCHEDULE_PERIODS;
        let excessive = (max as f64).sqrt() as usize + 1;
        let grid: Vec<_> = (1..=excessive).map(|i| quote(i as f64 / 4.)).collect();
        assert!(matches!(
            CalibratedXccsCurve::bootstrap(t, 1., flat.clone(), flat.clone(), &grid),
            Err(FxError::InvalidQuote)
        ));
        for m in [max as f64 + 1., max as f64 * 0.25 + 0.125, 1e300, f64::MAX] {
            assert!(matches!(
                bootstrap(1., flat.clone(), m),
                Err(FxError::InvalidQuote)
            ));
        }
        for s in [-1., 0., f64::NAN, f64::INFINITY] {
            assert!(matches!(
                bootstrap(s, flat.clone(), 1.),
                Err(FxError::InvalidQuote)
            ));
        }
        let mut foreign = flat.clone();
        foreign.discounts.clear();
        assert!(matches!(
            bootstrap(1., foreign, 1.),
            Err(FxError::InvalidQuote)
        ));
        let underflow = DiscountCurve::new(t, vec![1.], vec![1e-300]);
        assert!(matches!(
            bootstrap(1., underflow, 2.),
            Err(FxError::InvalidQuote)
        ));
    }

    #[test]
    fn xccs_quote_jacobian_is_independent_of_spot_scale() {
        let t = Date::EPOCH;
        let flat = DiscountCurve::new(t, vec![1.], vec![1.]);
        let b = 0.001;
        for s in [1e-320, 1., 1e308] {
            let c = CalibratedXccsCurve::bootstrap(
                t,
                s,
                flat.clone(),
                flat.clone(),
                &[XccsQuote {
                    maturity_years: 1.,
                    basis_spread: b,
                }],
            )
            .unwrap();
            let df = 1. / (1. + b);
            near(c.for_csa_curve.discounts[0], df, 1e-14);
            near(c.basis_jacobian[(0, 0)], -df * df, 1e-14);
        }
    }

    #[test]
    fn fx_forward_points_and_csa_df_round_trip() {
        let spot = 1.10;
        let dom = 0.96;
        let foreign = 0.98;
        let forward = fx_forward_rate(spot, dom, foreign);
        assert!((fx_swap_points(spot, dom, foreign) - (forward - spot)).abs() < 1e-14);
        assert!(
            (implied_foreign_csa_df_from_fx_forward(spot, forward, dom) - foreign).abs() < 1e-14
        );
    }

    #[test]
    fn xccs_bootstrap_reprices_and_zero_basis_degenerates_to_ois() {
        let (reference, domestic, foreign) = curves();
        let spot = 1.10;
        let quotes = quotes();
        let calibrated = CalibratedXccsCurve::bootstrap(
            reference,
            spot,
            domestic.clone(),
            foreign.clone(),
            &quotes,
        )
        .unwrap();
        for quote in &quotes {
            let instrument = calibration_instrument(quote, spot);
            let npv = instrument.npv(&domestic, &foreign, &calibrated.for_csa_curve);
            assert!(npv.abs() < 1e-12, "{}Y NPV={npv}", quote.maturity_years);
            let fair = instrument.fair_foreign_basis_spread(
                &domestic,
                &foreign,
                &calibrated.for_csa_curve,
            );
            assert!((fair - quote.basis_spread).abs() < 1e-12);
        }

        let zero_quotes: Vec<XccsQuote> = quotes
            .iter()
            .map(|q| XccsQuote {
                maturity_years: q.maturity_years,
                basis_spread: 0.0,
            })
            .collect();
        let zero = CalibratedXccsCurve::bootstrap(
            reference,
            spot,
            domestic.clone(),
            foreign.clone(),
            &zero_quotes,
        )
        .unwrap();
        for &t in &zero.for_csa_curve.times {
            assert!(
                (zero.for_csa_curve.discount_factor(t) - foreign.discount_factor(t)).abs() < 1e-12
            );
        }
    }

    #[test]
    fn xccs_ift_basis_dv01_matches_bump_and_rebootstrap() {
        let (reference, domestic, foreign) = curves();
        let spot = 1.10;
        let quotes = quotes();
        let calibrated = CalibratedXccsCurve::bootstrap(
            reference,
            spot,
            domestic.clone(),
            foreign.clone(),
            &quotes,
        )
        .unwrap();
        let portfolio = ConstNotionalXccs {
            dom_notional: 1_000.0,
            for_notional: 900.0,
            spot_fx: spot,
            payment_times: (1..=5).map(|i| i as f64).collect(),
            accrual_fractions: vec![1.0; 5],
            for_basis_spread: 0.0021,
            dom_spread: 0.0003,
            receive_foreign: true,
        };
        let (value, sensitivities) = calibrated.value_and_par_basis_dv01(|foreign_csa| {
            let domestic_ad = domestic.to_ad_curve(
                &domestic
                    .discounts
                    .iter()
                    .map(|&x| TapeVar::from_f64(x))
                    .collect::<Vec<_>>(),
            );
            let foreign_ad = foreign.to_ad_curve(
                &foreign
                    .discounts
                    .iter()
                    .map(|&x| TapeVar::from_f64(x))
                    .collect::<Vec<_>>(),
            );
            portfolio.npv(&domestic_ad, &foreign_ad, foreign_csa)
        });
        assert!(value.is_finite());
        assert_eq!(sensitivities.len(), quotes.len());

        let h = 1e-6;
        for (j, sensitivity) in sensitivities.iter().enumerate() {
            let mut up = quotes.clone();
            let mut down = quotes.clone();
            up[j].basis_spread += h;
            down[j].basis_spread -= h;
            let cup = CalibratedXccsCurve::bootstrap(
                reference,
                spot,
                domestic.clone(),
                foreign.clone(),
                &up,
            )
            .unwrap();
            let cdown = CalibratedXccsCurve::bootstrap(
                reference,
                spot,
                domestic.clone(),
                foreign.clone(),
                &down,
            )
            .unwrap();
            let vp = portfolio.npv(&domestic, &foreign, &cup.for_csa_curve);
            let vm = portfolio.npv(&domestic, &foreign, &cdown.for_csa_curve);
            let fd = (vp - vm) / (2.0 * h);
            assert!(
                (sensitivity - fd).abs() < 1e-6,
                "pillar {j}: {sensitivity} vs {fd}"
            );
        }
    }
}

mod deterministic_delta {
    use ql_ad::{Dual, Dual2};
    use ql_fx::{garman_kohlhagen_price, garman_kohlhagen_spot_delta, garman_kohlhagen_vega};

    #[test]
    fn carried_atm_kink_and_small_positive_volatility_share_the_same_forward() {
        let (rd, rf) = (0.03_f64, 0.01_f64);
        let f = (rd - rf).exp();
        for is_call in [true, false] {
            let delta = garman_kohlhagen_spot_delta(1., f, 0., 1., rd, rf, is_call);
            assert!(delta.is_nan());
            let sigma = 1e-16;
            let price = garman_kohlhagen_price(1., f, sigma, 1., rd, rf, is_call);
            let limit = (-rf).exp() * sigma / std::f64::consts::TAU.sqrt();
            assert!((price / limit - 1.).abs() < 1e-14);
        }
    }

    #[test]
    fn near_atm_greeks_keep_the_full_strike_gap() {
        let spot = 1.5_f64;
        let k = spot.next_up();
        let sigma = (k - spot) / k;
        let vega = garman_kohlhagen_vega(spot, k, sigma, 1., 0., 0.);
        let expected = spot * (-0.5_f64).exp() / std::f64::consts::TAU.sqrt();
        assert!((vega - expected).abs() < 1e-14);
        let delta = garman_kohlhagen_spot_delta(spot, k, sigma, 1., 0., 0., true);
        let smile = ql_fx::FxVannaVolgaSmile::new(
            spot,
            0.,
            0.,
            1.,
            ql_fx::FxSmileQuote {
                atm_vol: sigma,
                rr_25d: 0.,
                bf_25d: 0.,
            },
        );
        // d1 and d2 both tend to -1 along this sequence.
        for value in [delta, smile.price_digital_cash_dom(k, true)] {
            assert!((value - 0.15865525393145705).abs() < 1e-14);
        }
    }

    #[test]
    fn fx_deterministic_delta_matches_price_and_parity() {
        let mut residual = 0.0_f64;
        for (rd, rf) in [(0.03_f64, 0.01_f64), (-0.03, -0.01)] {
            for t in [-1.0_f64, 0.0, 2.0] {
                for vol in [-0.1, 0.0] {
                    for s in [80.0, 120.0] {
                        let carry = if t <= 0.0 { 1.0 } else { (-rf * t).exp() };
                        let m = if t <= 0.0 {
                            s - 100.0
                        } else {
                            s * carry - 100.0 * (-rd * t).exp()
                        };
                        let call = garman_kohlhagen_spot_delta(s, 100.0, vol, t, rd, rf, true);
                        let put = garman_kohlhagen_spot_delta(s, 100.0, vol, t, rd, rf, false);
                        assert_eq!(call, if m > 0.0 { carry } else { 0.0 });
                        assert_eq!(put, if m < 0.0 { -carry } else { 0.0 });
                        assert_eq!(call - put, carry);
                        for is_call in [true, false] {
                            let c = Dual::<1>::from_value;
                            let price = garman_kohlhagen_price(
                                Dual::variable(s, 0),
                                c(100.0),
                                c(vol),
                                c(t),
                                c(rd),
                                c(rf),
                                is_call,
                            );
                            let delta = garman_kohlhagen_spot_delta(
                                Dual::variable(s, 0),
                                c(100.0),
                                c(vol),
                                c(t),
                                c(rd),
                                c(rf),
                                is_call,
                            );
                            residual = residual.max((price.d[0] - delta.val).abs());
                            assert_eq!(delta.d, [0.0]);
                        }
                    }
                }
            }
        }
        for t in [-1.0, 0.0, 1.0] {
            for call in [true, false] {
                assert!(garman_kohlhagen_spot_delta(100.0, 100.0, 0.0, t, 0.0, 0.0, call).is_nan());
            }
        }
        assert!(residual < 5e-16);
        println!("price/delta residual={residual:.17e}; parity residual=0");
    }

    #[test]
    fn fx_discount_first_second_and_mixed_jets() {
        type D = Dual2<2>;
        let c = D::from_value;
        let mut residual = 0.0_f64;
        for rf in [-0.01_f64, 0.01] {
            let t = 2.0_f64;
            let carry = (-rf * t).exp();
            for spot in [80.0, 120.0] {
                let delta = |call| {
                    garman_kohlhagen_spot_delta(
                        c(spot),
                        c(100.0),
                        c(0.0),
                        D::variable(t, 1),
                        c(0.03),
                        D::variable(rf, 0),
                        call,
                    )
                };
                let parity = delta(true) - delta(false);
                assert!(
                    parity
                        .d1
                        .iter()
                        .chain(parity.d2.iter().flatten())
                        .all(|v| v.is_finite())
                );
                let expected = D {
                    val: carry,
                    d1: [-t * carry, -rf * carry],
                    d2: [
                        [t * t * carry, (rf * t - 1.0) * carry],
                        [(rf * t - 1.0) * carry, rf * rf * carry],
                    ],
                };
                residual = residual.max((parity.val - expected.val).abs());
                for i in 0..2 {
                    residual = residual.max((parity.d1[i] - expected.d1[i]).abs());
                    for j in 0..2 {
                        residual = residual.max((parity.d2[i][j] - expected.d2[i][j]).abs());
                    }
                }
                for call in [true, false] {
                    let expired = garman_kohlhagen_spot_delta(
                        c(spot),
                        c(100.0),
                        c(0.0),
                        D::variable(0.0, 1),
                        c(0.03),
                        D::variable(rf, 0),
                        call,
                    );
                    assert_eq!(expired.d1, [0.0; 2]);
                    assert_eq!(expired.d2, [[0.0; 2]; 2]);
                    assert!(
                        garman_kohlhagen_spot_delta(
                            c(100.0),
                            c(100.0),
                            c(0.0),
                            c(1.0),
                            c(0.0),
                            c(0.0),
                            call
                        )
                        .val
                        .is_nan()
                    );
                }
            }
        }
        assert!(residual < 5e-16);
        println!("carried Dual2 maximum residual={residual:.17e}");
    }
}

#[test]
fn zero_volatility_gk_fixed_atm_right_jets_do_not_extend_to_moving_moneyness() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_fx::{garman_kohlhagen_price, garman_kohlhagen_vega};
    let expected = 39.89422804014327;
    let c = Dual2::<2>::from_value;
    for call in [true, false] {
        let price = garman_kohlhagen_price(
            c(100.0),
            c(100.0),
            Dual2::variable(0.0, 0),
            Dual2::variable(1.0, 1),
            c(0.0),
            c(0.0),
            call,
        );
        assert_eq!(price.val, 0.0);
        assert!((price.d1[0] - expected).abs() < 1e-13);
        assert_eq!(price.d2[0][0], 0.0);
        assert!((price.d2[0][1] - 0.5 * expected).abs() < 1e-13);
        let first = garman_kohlhagen_price(
            Dual::from_value(100.0),
            Dual::from_value(100.0),
            Dual::<1>::variable(0.0, 0),
            Dual::one(),
            Dual::zero(),
            Dual::zero(),
            call,
        );
        assert!((first.d[0] - expected).abs() < 1e-13);
        for curvature_only in [false, true] {
            let mut spot = c(100.0);
            if curvature_only {
                spot.d2[1][1] = 1.0;
            } else {
                spot.d1[1] = 1.0;
            }
            let moving = garman_kohlhagen_price(
                spot,
                c(100.0),
                Dual2::variable(0.0, 0),
                c(1.0),
                c(0.0),
                c(0.0),
                call,
            );
            assert_eq!((moving.d1[0], moving.d2[0][1]), (0.0, 0.0));
        }
    }
    assert!((garman_kohlhagen_vega(100.0, 100.0, 0.0, 1.0, 0.0, 0.0) - expected).abs() < 1e-13);
    for (spot, strike, time) in [(99.0, 100.0, 1.0), (101.0, 100.0, 1.0), (100.0, 100.0, 0.0)] {
        assert_eq!(
            garman_kohlhagen_vega(spot, strike, 0.0, time, 0.0, 0.0),
            0.0
        );
    }
    let f = 100.0 * (0.02_f64).exp();
    let carry_vega = garman_kohlhagen_vega(100.0, f, 0.0, 1.0, 0.03, 0.01);
    assert!((carry_vega - expected * (-0.01_f64).exp()).abs() < 1e-13);
    let guard = TapeScope::guard_with_hessian();
    let [v, s, k, r, other] =
        TapeScope::with_active(|t| [0., 100., 100., 0.03, 0.03].map(|x| t.input(x)));
    let price = garman_kohlhagen_price(
        TapeVar::from_f64(100.0),
        TapeVar::from_f64(100.0),
        v,
        TapeVar::one(),
        TapeVar::zero(),
        TapeVar::zero(),
        true,
    );
    let mark = |strike, dom| garman_kohlhagen_price(s, strike, v, TapeVar::one(), dom, r, true);
    let fixed = mark(s, r);
    let moving = [mark(k, r), mark(s, other)];
    let tape = guard.stop().unwrap();
    assert!((tape.gradient_from(price).gradient(v) - expected).abs() < 1e-13);
    for pv in moving {
        assert_eq!(tape.gradient_from(pv).gradient(v), 0.);
    }
    let (_, g, h) = tape.value_grad_and_hessian(&fixed, &[s, r, v]);
    let discounted = expected * (-0.03_f64).exp();
    assert!((g[2] - discounted).abs() < 1e-13);
    assert!((h[0][2] - discounted / 100.).abs() < 1e-13);
    assert!((h[1][2] + discounted).abs() < 1e-13);
}

#[test]
fn inverse_normal_extreme_composed_jets_and_endpoints() {
    use ql_ad::{Dual2, Real};
    use ql_fx::{inv_norm_cdf_real, try_inv_norm_cdf_real};
    let p0 = 1e-300;
    let p = Dual2::<1> {
        val: p0,
        d1: [p0],
        d2: [[p0]],
    };
    let q = try_inv_norm_cdf_real(p).unwrap();
    let slope = p0 / q.val.norm_pdf();
    assert!((q.val + 37.047_096_299_361_2).abs() < 1e-13);
    assert!((q.d1[0] - slope).abs() < 2e-14);
    assert!((q.d2[0][0] - (slope + q.val * slope * slope)).abs() < 2e-14);
    assert!(try_inv_norm_cdf_real(0.0).is_err());
    assert!(try_inv_norm_cdf_real(1.0).is_err());
    assert_eq!(inv_norm_cdf_real(0.0), f64::NEG_INFINITY);
    assert_eq!(inv_norm_cdf_real(1.0), f64::INFINITY);
}

#[test]
fn checked_accumulator_rejects_an_overflowing_barrier_and_restores_the_tape() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_fx::{
        FxError, WystupFxStructuredProductSpec, try_evaluate_wystup_fx_accumulator_and_dcd,
    };

    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let spec = WystupFxStructuredProductSpec {
        spot: TapeScope::with_active(|t| t.input(1.1)),
        accumulator_strike: c(1.05),
        knockout_barrier: c(f64::MAX),
        downside_gearing: c(2.0),
        domestic_rate: c(0.04),
        foreign_rate: c(0.02),
        volatility: c(0.18),
        fixing_times: vec![c(0.5), c(1.0)],
        guaranteed_fixings: 2,
        dcd_conversion_strike: c(1.0),
        dcd_tenor: c(1.0),
    };
    TapeScope::set_mark();
    assert!(matches!(
        try_evaluate_wystup_fx_accumulator_and_dcd(&spec),
        Err(FxError::InvalidQuote)
    ));
    assert_eq!(TapeScope::with_active(|t| (t.len(), t.mark())), (1, 1));
}

#[test]
fn accumulator_nonlinear_root_annuls_all_mixed_residual_jets() {
    use ql_ad::{Dual2, Jet1, Real};
    use ql_fx::{
        WystupFxStructuredProductSpec, garman_kohlhagen_price,
        try_evaluate_wystup_fx_accumulator_and_dcd,
    };
    fn repriced<T: Real>(spot: T, volatility: T) -> T {
        let c = T::from_f64;
        let s = WystupFxStructuredProductSpec {
            spot,
            accumulator_strike: c(1.05),
            knockout_barrier: c(1.5),
            downside_gearing: c(2.0),
            domestic_rate: c(0.04),
            foreign_rate: c(0.02),
            volatility,
            fixing_times: vec![c(0.5), c(1.0)],
            guaranteed_fixings: 2,
            dcd_conversion_strike: c(1.0),
            dcd_tenor: c(1.0),
        };
        let r = try_evaluate_wystup_fx_accumulator_and_dcd(&s).unwrap();
        let mut residual = T::zero();
        for &t in &s.fixing_times {
            residual += garman_kohlhagen_price(
                s.spot,
                r.fair_zero_cost_accumulator_strike,
                s.volatility,
                t,
                s.domestic_rate,
                s.foreign_rate,
                true,
            ) - s.downside_gearing
                * garman_kohlhagen_price(
                    s.spot,
                    r.fair_zero_cost_accumulator_strike,
                    s.volatility,
                    t,
                    s.domestic_rate,
                    s.foreign_rate,
                    false,
                );
        }
        residual
    }
    let spot = Dual2::<2>::variable(1.1, 0);
    let vol = Dual2::variable(0.18, 1);
    let nested = repriced(Jet1::<Dual2<2>>::variable(spot), Jet1::constant(vol));
    for residual in [repriced(spot, vol), nested.v, nested.dv] {
        assert!(residual.val.abs() < 1e-12);
        for i in 0..2 {
            assert!(residual.d1[i].abs() < 1e-11);
            for j in 0..2 {
                assert!(residual.d2[i][j].abs() < 1e-10, "{residual:?}");
            }
        }
    }
}

fn castagna_spec() -> ql_fx::CastagnaFullVannaVolgaHedgeSpec {
    ql_fx::CastagnaFullVannaVolgaHedgeSpec {
        spot: 1.1,
        r_dom: 0.03,
        r_for: 0.0,
        expiry: 1.0,
        atm_vol: 0.2,
        rr_25d: -0.01,
        bf_25d: 0.005,
        target_strike: 1.15,
        knockout_barrier: 1.4,
        unwind_attenuation_factor: 0.5,
        is_up_and_out: true,
        is_call: true,
    }
}

#[test]
fn castagna_knock_out_respects_support_and_undiscounted_survival() {
    use ql_fx::try_evaluate_castagna_full_vanna_volga_hedge_and_barrier as price;
    let mut s = castagna_spec();
    s.r_for = 0.01;
    s.rr_25d = 0.;
    // Zero log drift gives the reflection-principle probability in either direction.
    for (up, strike, live, unreachable, touched) in
        [(true, 1.25, 1.4, 1.2, 1.09), (false, 0.95, 0.8, 1.0, 1.11)]
    {
        s.is_up_and_out = up;
        s.is_call = up;
        s.target_strike = strike;
        s.knockout_barrier = live;
        let h = (live / s.spot).ln().abs();
        let expected = 2. * ql_math::norm_cdf(h / s.atm_vol) - 1.;
        assert!((price(&s).unwrap().barrier_survival_probability - expected).abs() < 1e-14);
        for b in [unreachable, strike, touched, s.spot] {
            s.knockout_barrier = b;
            let v = price(&s).unwrap();
            assert_eq!(v.castagna_vv_knockout_price, 0.);
            if b == touched || b == s.spot {
                assert_eq!(v.barrier_survival_probability, 0.);
                assert_eq!(v.expected_conditional_hit_time_ratio, 0.);
            }
        }
    }
}

#[test]
fn castagna_preserves_a_small_positive_total_volatility() {
    let sd = 1e-10;
    let wall = 1_f64 + sd;
    let z = wall.ln() / sd;
    let survival = ql_math::norm_cdf(z + 0.5 * sd) - ql_math::norm_cdf(-z + 0.5 * sd) / wall;
    for (atm_vol, expiry) in [(sd, 1.), (0.1, 1e-18)] {
        let spec = ql_fx::CastagnaFullVannaVolgaHedgeSpec {
            spot: 1.,
            target_strike: 1.,
            knockout_barrier: wall,
            r_dom: 0.,
            r_for: 0.,
            atm_vol,
            expiry,
            rr_25d: 0.,
            bf_25d: 0.,
            ..castagna_spec()
        };
        let v = ql_fx::try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&spec).unwrap();
        assert!((v.barrier_survival_probability - survival).abs() < 1e-13);
        assert!((v.exact_vv_vanilla_price / sd - 1. / std::f64::consts::TAU.sqrt()).abs() < 1e-14);
    }
}

#[test]
fn checked_vanna_volga_hedge_rejects_singular_and_zero_spot() {
    use ql_fx::{
        evaluate_castagna_full_vanna_volga_hedge_and_barrier,
        try_evaluate_castagna_full_vanna_volga_hedge_and_barrier,
    };
    use ql_math::inv_norm_cdf;

    let mut s = castagna_spec();
    let alpha = -inv_norm_cdf(0.25_f64);
    let v3 = 0.5;
    let v1 = v3 + 2.0 * alpha;
    s.rr_25d = v3 - v1;
    s.bf_25d = 0.5 * (v1 + v3) - s.atm_vol;
    assert_eq!(
        try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&s).unwrap_err(),
        "singular or ill-conditioned FX vanna-volga hedge",
    );
    s = castagna_spec();
    s.spot = 0.0;
    assert!(try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&s).is_err());
    let checked =
        try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&castagna_spec()).unwrap();
    assert!(checked.greek_matching_max_residual < 1e-12);
    assert_eq!(
        checked.castagna_vv_knockout_price,
        evaluate_castagna_full_vanna_volga_hedge_and_barrier(&castagna_spec())
            .castagna_vv_knockout_price,
    );
}

#[test]
fn xccs_fractional_pillars_match_rebootstrap_and_unit_par_basis_dv01() {
    use ql_ad::{Real, TapeVar};
    use ql_curves::{DiscountCurve, YieldTermStructure};
    use ql_fx::{CalibratedXccsCurve, ConstNotionalXccs, XccsQuote};
    use ql_time::Date;

    let reference = Date::from_ymd(2024, 1, 2).unwrap();
    let spot = 1.10;
    let maturities = [0.25, 0.5, 0.6, 1.0, 2.0];
    let flat_curve = |rate: f64| {
        DiscountCurve::new(
            reference,
            maturities.to_vec(),
            maturities.iter().map(|&t| (-rate * t).exp()).collect(),
        )
    };
    let domestic = flat_curve(0.025);
    let foreign = flat_curve(0.015);
    let quotes = maturities.map(|maturity_years| XccsQuote {
        maturity_years,
        basis_spread: 0.0005 + maturity_years * 0.0001,
    });
    let bootstrap = |quotes: &[XccsQuote]| {
        CalibratedXccsCurve::bootstrap(reference, spot, domestic.clone(), foreign.clone(), quotes)
            .unwrap()
    };
    let calibrated = bootstrap(&quotes);
    let bump = 1e-6;
    let bumped_curves: Vec<_> = (0..quotes.len())
        .map(|j| {
            let mut up = quotes;
            let mut down = quotes;
            up[j].basis_spread += bump;
            down[j].basis_spread -= bump;
            (bootstrap(&up).for_csa_curve, bootstrap(&down).for_csa_curve)
        })
        .collect();
    let constant_curve = |curve: &DiscountCurve| {
        curve.to_ad_curve(
            &curve
                .discounts
                .iter()
                .map(|&df| TapeVar::from_f64(df))
                .collect::<Vec<_>>(),
        )
    };

    for (i, quote) in quotes.iter().enumerate() {
        let step = if (quote.maturity_years - quote.maturity_years.round()).abs() < 1e-12 {
            1.0
        } else {
            0.25
        };
        let n = (quote.maturity_years / step).ceil().max(1.0) as usize;
        let (mut payment_times, mut accrual_fractions) =
            (Vec::with_capacity(n), Vec::with_capacity(n));
        let mut prev = 0.0;
        for k in 1..=n {
            let t = (k as f64 * step).min(quote.maturity_years);
            payment_times.push(t);
            accrual_fractions.push(t - prev);
            prev = t;
        }
        let swap = ConstNotionalXccs {
            dom_notional: spot,
            for_notional: 1.0,
            spot_fx: spot,
            payment_times,
            accrual_fractions,
            for_basis_spread: quote.basis_spread,
            dom_spread: 0.0,
            receive_foreign: true,
        };
        let (npv, npv_sensitivities) = calibrated.value_and_par_basis_dv01(|curve| {
            swap.npv(&constant_curve(&domestic), &constant_curve(&foreign), curve)
        });
        let (par_basis, par_sensitivities) = calibrated.value_and_par_basis_dv01(|curve| {
            swap.fair_foreign_basis_spread(
                &constant_curve(&domestic),
                &constant_curve(&foreign),
                curve,
            )
        });
        assert!(npv.abs() < 1e-12);
        assert!((par_basis - quote.basis_spread).abs() < 1e-12);
        let annuity = spot
            * swap
                .payment_times
                .iter()
                .zip(&swap.accrual_fractions)
                .map(|(&t, &accrual)| accrual * calibrated.for_csa_curve.discount_factor(t))
                .sum::<f64>();

        for (j, (up, down)) in bumped_curves.iter().enumerate() {
            let npv_fd = (swap.npv(&domestic, &foreign, up) - swap.npv(&domestic, &foreign, down))
                / (2.0 * bump);
            let par_fd = (swap.fair_foreign_basis_spread(&domestic, &foreign, up)
                - swap.fair_foreign_basis_spread(&domestic, &foreign, down))
                / (2.0 * bump);
            assert!(
                (npv_sensitivities[j] - npv_fd).abs() < 1e-8,
                "NPV pillar {i}, quote {j}: {} vs {npv_fd}",
                npv_sensitivities[j],
            );
            assert!(
                (par_sensitivities[j] - par_fd).abs() < 1e-8,
                "par basis pillar {i}, quote {j}: {} vs {par_fd}",
                par_sensitivities[j],
            );
            let unit = if i == j { 1.0 } else { 0.0 };
            assert!(
                (par_sensitivities[j] - unit).abs() < 1e-12,
                "unit par basis sensitivity at pillar {i}, quote {j}",
            );
            assert!(
                (npv_sensitivities[j] + unit * annuity).abs() < 1e-12,
                "par swap annuity sensitivity at pillar {i}, quote {j}",
            );
        }
    }
}

#[test]
fn vanna_volga_smile_degenerate_and_long_dated_em_regimes_are_finite() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_fx::{
        CastagnaFullVannaVolgaHedgeSpec, FxSmileQuote, FxVannaVolgaSmile,
        try_evaluate_castagna_full_vanna_volga_hedge_and_barrier,
    };

    // Zero ATM vol and zero expiry produce finite implied vol and option prices.
    let zero_vol = FxVannaVolgaSmile::new(
        1.10,
        0.03,
        0.02,
        1.0,
        FxSmileQuote {
            atm_vol: 0.0,
            rr_25d: 0.0,
            bf_25d: 0.0,
        },
    );
    assert_eq!(zero_vol.implied_vol(1.10), 0.0);
    assert!(zero_vol.price_vanna_volga(1.10, true).is_finite());
    assert!(zero_vol.implied_vol_and_strike_slope(1.10).0.is_finite());

    let zero_exp = FxVannaVolgaSmile::new(
        1.10,
        0.03,
        0.02,
        0.0,
        FxSmileQuote {
            atm_vol: 0.12,
            rr_25d: -0.01,
            bf_25d: 0.005,
        },
    );
    assert_eq!(zero_exp.implied_vol(1.10), 0.12);
    assert!(zero_exp.price_vanna_volga(1.05, true).is_finite());

    // r_for * T = ln(2) does not collapse pillars into 0/0 NaN.
    let ln2_smile = FxVannaVolgaSmile::new(
        1.10,
        0.05,
        2.0_f64.ln() / 5.0,
        5.0,
        FxSmileQuote {
            atm_vol: 0.12,
            rr_25d: 0.0,
            bf_25d: 0.0,
        },
    );
    assert!((ln2_smile.implied_vol(1.12) - 0.12).abs() < 1e-12);
    assert!(ln2_smile.price_vanna_volga(1.12, true).is_finite());

    // Long-dated high-rate EM FX (r_for * T >= ln(4)) stays finite and well-ordered.
    let em_smile = FxVannaVolgaSmile::new(
        1.10,
        0.05,
        0.15,
        10.0,
        FxSmileQuote {
            atm_vol: 0.12,
            rr_25d: -0.01,
            bf_25d: 0.005,
        },
    );
    assert!(em_smile.k1.is_finite() && em_smile.k1 > 0.0);
    assert!(em_smile.k3.is_finite() && em_smile.k3 > em_smile.k2 && em_smile.k2 > em_smile.k1);
    assert!(em_smile.implied_vol(1.10).is_finite());
    assert!(em_smile.price_vanna_volga(1.10, true).is_finite());
    assert!(em_smile.price_digital_cash_dom(1.10, true).is_finite());

    // try_evaluate_castagna_full_vanna_volga_hedge_and_barrier rolls back tape on Err.
    let guard = TapeScope::guard();
    let spot = TapeScope::with_active(|t| t.input(1.10));
    let before = TapeScope::with_active(|t| t.len());
    let singular = CastagnaFullVannaVolgaHedgeSpec {
        spot,
        target_strike: TapeVar::from_f64(1.10),
        knockout_barrier: TapeVar::from_f64(1.25),
        r_dom: TapeVar::from_f64(0.03),
        r_for: TapeVar::from_f64(100.0),
        expiry: TapeVar::from_f64(10.0),
        atm_vol: TapeVar::from_f64(0.15),
        rr_25d: TapeVar::zero(),
        bf_25d: TapeVar::zero(),
        unwind_attenuation_factor: TapeVar::from_f64(0.5),
        is_up_and_out: true,
        is_call: true,
    };
    assert!(try_evaluate_castagna_full_vanna_volga_hedge_and_barrier(&singular).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

fn two_fixing_tarf() -> ql_fx::FxTarfSpec<f64> {
    ql_fx::FxTarfSpec {
        notional: 1.,
        spot: 1.5,
        strike: 1.,
        r_dom: 0.,
        r_for: 0.,
        vol: 0.,
        fixing_times: vec![1., 2.],
        target_profit: 0.5,
        downside_leverage: 2.,
        is_exporter_call: true,
        cap_convention: ql_fx::FxTarfCapConvention::ExactCap,
        smoothing_eps: 0.,
    }
}

#[test]
fn tarf_zero_smoothing_redeems_on_a_tie_without_an_extra_coupon() {
    use ql_fx::{FxTarfCapConvention, try_price_fx_tarf_mc_ad};
    let mut s = two_fixing_tarf();
    for mode in [
        FxTarfCapConvention::FullCouponAtKnockOut,
        FxTarfCapConvention::ExactCap,
    ] {
        s.cap_convention = mode;
        let out = try_price_fx_tarf_mc_ad(&s, 3, 42).unwrap();
        assert_eq!(out.npv, 0.5);
        assert_eq!(out.expected_accumulated_profit, 0.5);
        assert_eq!(out.expected_knockout_time, 1.);
    }
    s.spot = s.strike;
    assert_eq!(try_price_fx_tarf_mc_ad(&s, 3, 42).unwrap().npv, 0.);
}

#[test]
fn tarf_decimal_gains_redeem_on_the_correct_fixing() {
    use ql_fx::{FxTarfCapConvention, FxTarfSpec, try_price_fx_tarf_mc_ad};
    for (cap_convention, final_gain) in [
        (FxTarfCapConvention::ExactCap, 1_f64.next_up()),
        (FxTarfCapConvention::FullCouponAtKnockOut, 1.1),
    ] {
        let three = 3. * 0.1_f64;
        let four = if cap_convention == FxTarfCapConvention::ExactCap {
            three.next_up()
        } else {
            0.4
        };
        for (target_profit, time, cash) in [
            (1., 10., 1.),
            (1_f64.next_up(), 11., final_gain),
            (three.next_down(), 3., 0.3),
            (three, 3., 0.3),
            (three.next_up(), 4., four),
        ] {
            let s = FxTarfSpec {
                spot: 0.2,
                strike: 0.1,
                target_profit,
                cap_convention,
                fixing_times: (1..=11).map(f64::from).collect(),
                ..two_fixing_tarf()
            };
            let out = try_price_fx_tarf_mc_ad(&s, 1, 42).unwrap();
            assert_eq!(out.expected_knockout_time, time);
            assert!((out.npv - cash).abs() < 1e-15);
            assert!((out.expected_accumulated_profit - cash).abs() < 1e-15);
        }
    }
}

#[test]
fn tarf_unreachable_cap_preserves_small_positive_cashflows() {
    use ql_fx::{FxTarfSpec, try_price_fx_tarf_mc_ad};
    let s = FxTarfSpec {
        target_profit: 1e20,
        smoothing_eps: 1e-4,
        ..two_fixing_tarf()
    };
    let out = try_price_fx_tarf_mc_ad(&s, 3, 42).unwrap();
    assert_eq!(out.npv, 1.);
    assert_eq!(out.expected_accumulated_profit, 1.);
    assert_eq!(out.expected_knockout_time, 2.);
    let narrow = FxTarfSpec {
        spot: 1.,
        smoothing_eps: 1e-10,
        ..s
    };
    let out = try_price_fx_tarf_mc_ad(&narrow, 3, 42).unwrap();
    assert!((out.npv + 2. * 1e-10 * std::f64::consts::LN_2).abs() < 1e-23);
}

#[test]
fn tarf_smooth_cap_keeps_tiny_tail_gains() {
    // At this scale the second order term in the gain is below rounding.
    for (strike, notional) in [(40., 1.), (42., 1e18), (92., 1e40)] {
        let s = ql_fx::FxTarfSpec {
            spot: 1.,
            strike,
            notional,
            smoothing_eps: 1.,
            target_profit: 1.,
            downside_leverage: 0.,
            fixing_times: vec![1.],
            ..two_fixing_tarf()
        };
        let out = ql_fx::try_price_fx_tarf_mc_ad(&s, 1, 42).unwrap();
        let expected = notional * (1. - strike).exp().ln_1p() / (1. + (-1_f64).exp());
        assert!((out.npv / expected - 1.).abs() < 1e-14);
    }
}

#[test]
fn tarf_exact_cap_knocks_out_before_crash_ad_parity_and_checked_rollback() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_fx::{
        FxTarfCapConvention, FxTarfError, FxTarfSpec, price_fx_tarf_mc_ad, try_price_fx_tarf_mc_ad,
    };

    // (a) Low-vol 2-fixing path: fixing-1 gain (~0.2592) > target_profit (0.10),
    // fixing-2 crashes deeply (~0.370 vs strike 1.0, leveraged loss ~1.26).
    let eps = 1e-4;
    let two_fix = FxTarfSpec {
        notional: 1.0,
        spot: 1.50,
        strike: 1.0,
        r_dom: 0.0,
        r_for: 0.35,
        vol: 1e-6,
        fixing_times: vec![0.5, 4.0],
        target_profit: 0.10,
        downside_leverage: 2.0,
        is_exporter_call: true,
        cap_convention: FxTarfCapConvention::ExactCap,
        smoothing_eps: eps,
    };
    let v_exact = try_price_fx_tarf_mc_ad(&two_fix, 64, 17).unwrap();
    assert!(
        (v_exact.npv - 0.10).abs() < eps,
        "ExactCap failed to knock out before fixing-2 crash: npv={}",
        v_exact.npv
    );
    assert!(
        (v_exact.expected_accumulated_profit - 0.10).abs() < eps,
        "accumulated profit={}",
        v_exact.expected_accumulated_profit
    );
    assert!(
        (v_exact.expected_knockout_time - 0.5).abs() < eps,
        "expected knockout time={}",
        v_exact.expected_knockout_time
    );

    // FullCouponAtKnockOut pays full fixing-1 gain (~0.25918) and knocks out before fixing-2 crash.
    let two_fix_full = FxTarfSpec {
        cap_convention: FxTarfCapConvention::FullCouponAtKnockOut,
        ..two_fix.clone()
    };
    let v_full = try_price_fx_tarf_mc_ad(&two_fix_full, 64, 17).unwrap();
    let expected_gain1 = 1.50 * (-0.35_f64 * 0.5).exp() - 1.0;
    assert!((v_full.npv - expected_gain1).abs() < eps);
    assert!((v_full.expected_accumulated_profit - expected_gain1).abs() < eps);
    assert!((v_full.expected_knockout_time - 0.5).abs() < eps);

    // 3-fixing partial accumulation: fixing 1 accumulates ~0.1424 (< 0.16),
    // fixing 2 crosses 0.16 (raw ~0.1865), fixing 3 crashes deeply and incurs < O(eps) loss.
    let three_fix = FxTarfSpec {
        notional: 1.0,
        spot: 1.25,
        strike: 1.0,
        r_dom: 0.0,
        r_for: 0.18,
        vol: 1e-6,
        fixing_times: vec![0.5, 1.0, 5.0],
        target_profit: 0.16,
        downside_leverage: 2.0,
        is_exporter_call: true,
        cap_convention: FxTarfCapConvention::ExactCap,
        smoothing_eps: eps,
    };
    let v3 = try_price_fx_tarf_mc_ad(&three_fix, 64, 17).unwrap();
    assert!((v3.npv - 0.16).abs() < eps, "3-fix npv={}", v3.npv);
    assert!((v3.expected_accumulated_profit - 0.16).abs() < eps);
    assert!((v3.expected_knockout_time - 1.0).abs() < eps);

    // (b) Dual<4> and ArenaTape AD match CRN central FD for both cap conventions.
    for conv in [
        FxTarfCapConvention::ExactCap,
        FxTarfCapConvention::FullCouponAtKnockOut,
    ] {
        let mk_f64 = |x: [f64; 4]| FxTarfSpec {
            notional: 10.0,
            spot: x[0],
            strike: 1.0,
            r_dom: x[1],
            r_for: 0.01,
            vol: x[2],
            fixing_times: vec![0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
            target_profit: x[3],
            downside_leverage: 1.5,
            is_exporter_call: true,
            cap_convention: conv,
            smoothing_eps: 1e-3,
        };
        let x0 = [1.05, 0.02, 0.12, 0.15];
        let spec_d = FxTarfSpec {
            notional: Dual::<4>::from_value(10.0),
            spot: Dual::variable(x0[0], 0),
            strike: Dual::from_value(1.0),
            r_dom: Dual::variable(x0[1], 1),
            r_for: Dual::from_value(0.01),
            vol: Dual::variable(x0[2], 2),
            fixing_times: vec![0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
            target_profit: Dual::variable(x0[3], 3),
            downside_leverage: Dual::from_value(1.5),
            is_exporter_call: true,
            cap_convention: conv,
            smoothing_eps: 1e-3,
        };
        let d_val = try_price_fx_tarf_mc_ad(&spec_d, 256, 7).unwrap();

        let guard = TapeScope::guard();
        let vars = TapeScope::with_active(|t| {
            [
                t.input(x0[0]),
                t.input(x0[1]),
                t.input(x0[2]),
                t.input(x0[3]),
            ]
        });
        let spec_tv = FxTarfSpec {
            notional: TapeVar::from_f64(10.0),
            spot: vars[0],
            strike: TapeVar::from_f64(1.0),
            r_dom: vars[1],
            r_for: TapeVar::from_f64(0.01),
            vol: vars[2],
            fixing_times: vec![0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
            target_profit: vars[3],
            downside_leverage: TapeVar::from_f64(1.5),
            is_exporter_call: true,
            cap_convention: conv,
            smoothing_eps: 1e-3,
        };
        let tv_val = try_price_fx_tarf_mc_ad(&spec_tv, 256, 7).unwrap();
        let tape = guard.stop().expect("active tape");
        let grad = tape.gradient_from(tv_val.npv);

        let h = 1e-6;
        for i in 0..4 {
            let mut up = x0;
            let mut dn = x0;
            up[i] += h;
            dn[i] -= h;
            let fd = (price_fx_tarf_mc_ad(&mk_f64(up), 256, 7).npv
                - price_fx_tarf_mc_ad(&mk_f64(dn), 256, 7).npv)
                / (2.0 * h);
            assert!(
                (d_val.npv.d[i] - fd).abs() < 1e-5 * (1.0 + fd.abs()),
                "conv={conv:?} lane {i}: dual={} fd={fd}",
                d_val.npv.d[i]
            );
            assert!(
                (grad.gradient(vars[i]) - d_val.npv.d[i]).abs() < 1e-11,
                "conv={conv:?} lane {i}: tape={} dual={}",
                grad.gradient(vars[i]),
                d_val.npv.d[i]
            );
        }
    }

    // (c) Checked boundary rejects invalid inputs and rolls back ArenaTape cleanly.
    assert!(matches!(
        try_price_fx_tarf_mc_ad(&two_fix, 0, 7),
        Err(FxTarfError::InvalidInput(_))
    ));
    let mut bad_spot = two_fix.clone();
    bad_spot.spot = 0.0;
    assert!(try_price_fx_tarf_mc_ad(&bad_spot, 16, 7).is_err());
    let mut bad_strike = two_fix.clone();
    bad_strike.strike = -1.0;
    assert!(try_price_fx_tarf_mc_ad(&bad_strike, 16, 7).is_err());
    let mut bad_tp = two_fix.clone();
    bad_tp.target_profit = 0.0;
    assert!(try_price_fx_tarf_mc_ad(&bad_tp, 16, 7).is_err());
    let mut bad_vol = two_fix.clone();
    bad_vol.vol = -0.05;
    assert!(try_price_fx_tarf_mc_ad(&bad_vol, 16, 7).is_err());
    let mut bad_lev = two_fix.clone();
    bad_lev.downside_leverage = -0.1;
    assert!(try_price_fx_tarf_mc_ad(&bad_lev, 16, 7).is_err());
    let mut bad_eps = two_fix.clone();
    bad_eps.smoothing_eps = -1e-4;
    assert!(try_price_fx_tarf_mc_ad(&bad_eps, 16, 7).is_err());
    for bad_times in [
        vec![],
        vec![0.0, 1.0],
        vec![-0.5, 1.0],
        vec![1.0, 0.5],
        vec![0.5, 0.5],
    ] {
        let mut s = two_fix.clone();
        s.fixing_times = bad_times;
        assert!(try_price_fx_tarf_mc_ad(&s, 16, 7).is_err());
    }
    let bad_nan_lane = FxTarfSpec {
        notional: Dual::<1>::from_value(1.0),
        spot: Dual {
            val: 1.1,
            d: [f64::NAN],
        },
        strike: Dual::from_value(1.0),
        r_dom: Dual::from_value(0.02),
        r_for: Dual::from_value(0.01),
        vol: Dual::from_value(0.1),
        fixing_times: vec![0.5, 1.0],
        target_profit: Dual::from_value(0.1),
        downside_leverage: Dual::from_value(2.0),
        is_exporter_call: true,
        cap_convention: FxTarfCapConvention::ExactCap,
        smoothing_eps: 1e-4,
    };
    assert!(try_price_fx_tarf_mc_ad(&bad_nan_lane, 16, 7).is_err());

    let guard = TapeScope::guard();
    let spot_tv = TapeScope::with_active(|t| t.input(1.1));
    let before = TapeScope::with_active(|t| t.len());
    let overflow_spec = FxTarfSpec {
        notional: TapeVar::from_f64(1e308),
        spot: spot_tv,
        strike: TapeVar::from_f64(1.0),
        r_dom: TapeVar::from_f64(-1000.0),
        r_for: TapeVar::from_f64(0.0),
        vol: TapeVar::from_f64(0.2),
        fixing_times: vec![1.0, 2.0],
        target_profit: TapeVar::from_f64(0.5),
        downside_leverage: TapeVar::from_f64(1.0),
        is_exporter_call: true,
        cap_convention: FxTarfCapConvention::ExactCap,
        smoothing_eps: 1e-4,
    };
    assert!(matches!(
        try_price_fx_tarf_mc_ad(&overflow_spec, 16, 7),
        Err(FxTarfError::NonFiniteOutput)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn vanna_volga_analytic_strike_slope_exact_for_dual_dual2_and_tape() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_fx::{FxSmileQuote, FxVannaVolgaSmile};

    let quote_f64 = FxSmileQuote {
        atm_vol: 0.14,
        rr_25d: -0.025,
        bf_25d: 0.008,
    };
    let smile_f64 = FxVannaVolgaSmile::new(1.10, 0.03, 0.01, 1.0, quote_f64);
    for &k in &[0.92, 1.05, 1.12, 1.28] {
        let (vol, slope) = smile_f64.implied_vol_and_strike_slope(k);
        assert!((vol - smile_f64.implied_vol(k)).abs() < 1e-15);

        // Exact d(implied_vol)/dk via Dual<1> agrees with analytic slope to machine precision.
        let smile_d = FxVannaVolgaSmile::new(
            Dual::<1>::from_value(1.10),
            Dual::from_value(0.03),
            Dual::from_value(0.01),
            Dual::from_value(1.0),
            FxSmileQuote {
                atm_vol: Dual::from_value(quote_f64.atm_vol),
                rr_25d: Dual::from_value(quote_f64.rr_25d),
                bf_25d: Dual::from_value(quote_f64.bf_25d),
            },
        );
        let iv_d = smile_d.implied_vol(Dual::variable(k, 0));
        assert!(
            (slope - iv_d.d[0]).abs() < 1e-13,
            "k={k}: analytic slope={slope} vs exact Dual={}",
            iv_d.d[0]
        );
    }

    // Dual2<2> second derivatives of (vol, slope) wrt (strike, rr_25d) and TapeVar match exact values.
    let k0 = 1.04;
    let smile_d2 = FxVannaVolgaSmile::new(
        Dual2::<2>::from_value(1.10),
        Dual2::from_value(0.03),
        Dual2::from_value(0.01),
        Dual2::from_value(1.0),
        FxSmileQuote {
            atm_vol: Dual2::from_value(quote_f64.atm_vol),
            rr_25d: Dual2::variable(quote_f64.rr_25d, 1),
            bf_25d: Dual2::from_value(quote_f64.bf_25d),
        },
    );
    let (v_d2, s_d2) = smile_d2.implied_vol_and_strike_slope(Dual2::variable(k0, 0));
    // d(vol)/dk == slope, d^2(vol)/dk^2 == d(slope)/dk, d^2(vol)/(dk drr) == d(slope)/drr!
    assert!((v_d2.d1[0] - s_d2.val).abs() < 1e-14);
    assert!((v_d2.d2[0][0] - s_d2.d1[0]).abs() < 1e-13);
    assert!((v_d2.d2[0][1] - s_d2.d1[1]).abs() < 1e-13);

    // Check d^2(slope)/dk^2 and d^2(slope)/(dk drr) via central FD of analytic slope.
    let hk = 1e-5;
    let hr = 1e-5;
    let slope_at = |k: f64, rr: f64| {
        FxVannaVolgaSmile::new(
            1.10,
            0.03,
            0.01,
            1.0,
            FxSmileQuote {
                rr_25d: rr,
                ..quote_f64
            },
        )
        .implied_vol_and_strike_slope(k)
        .1
    };
    let s0 = slope_at(k0, quote_f64.rr_25d);
    let fd_kk = (slope_at(k0 + hk, quote_f64.rr_25d) - 2.0 * s0
        + slope_at(k0 - hk, quote_f64.rr_25d))
        / (hk * hk);
    let fd_kr = (slope_at(k0 + hk, quote_f64.rr_25d + hr)
        - slope_at(k0 + hk, quote_f64.rr_25d - hr)
        - slope_at(k0 - hk, quote_f64.rr_25d + hr)
        + slope_at(k0 - hk, quote_f64.rr_25d - hr))
        / (4.0 * hk * hr);
    assert!((s_d2.d2[0][0] - fd_kk).abs() < 1e-5);
    assert!((s_d2.d2[0][1] - fd_kr).abs() < 1e-5);

    // ArenaTape matches Dual2 first derivatives to machine precision.
    let guard = TapeScope::guard();
    let (k_tv, rr_tv) = TapeScope::with_active(|t| (t.input(k0), t.input(quote_f64.rr_25d)));
    let smile_tv = FxVannaVolgaSmile::new(
        TapeVar::from_f64(1.10),
        TapeVar::from_f64(0.03),
        TapeVar::from_f64(0.01),
        TapeVar::from_f64(1.0),
        FxSmileQuote {
            atm_vol: TapeVar::from_f64(quote_f64.atm_vol),
            rr_25d: rr_tv,
            bf_25d: TapeVar::from_f64(quote_f64.bf_25d),
        },
    );
    let (_, s_tv) = smile_tv.implied_vol_and_strike_slope(k_tv);
    let tape = guard.stop().expect("active tape");
    let grad = tape.gradient_from(s_tv);
    assert!((grad.gradient(k_tv) - s_d2.d1[0]).abs() < 1e-13);
    assert!((grad.gradient(rr_tv) - s_d2.d1[1]).abs() < 1e-13);
}

#[test]
fn prdc_checked_ko_gating_principal_ad_and_tape_rollback() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_fx::{PrdcError, PrdcNoteSpec, price_prdc_note_hybrid, try_price_prdc_note_hybrid};

    let base = PrdcNoteSpec {
        notional: 100.0,
        spot_fx: 150.0,
        r_dom: 0.02,
        r_for: 0.04,
        a_dom: 0.05,
        sigma_dom: 0.008,
        a_for: 0.08,
        sigma_for: 0.01,
        sigma_fx: 0.12,
        rho_fx_dom: 0.3,
        rho_fx_for: -0.2,
        rho_dom_for: 0.25,
        coupon_times: vec![1.0, 2.0, 3.0],
        foreign_gearing: 0.15,
        domestic_gearing: 0.10,
        coupon_cap: 0.08,
        fx_knockout_barrier: Some(180.0),
    };

    // 1. Pre-coupon KO gating when h_ko <= spot_fx: coupon 1 is NOT paid.
    for h_ko in [150.0, 140.0] {
        let knocked = PrdcNoteSpec {
            fx_knockout_barrier: Some(h_ko),
            ..base.clone()
        };
        let legacy = price_prdc_note_hybrid(&knocked);
        assert_eq!(legacy.npv, 0.0);
        assert_eq!(legacy.expected_coupon_pv, 0.0);
        assert_eq!(legacy.survival_probability, 0.0);

        let checked_no_p = try_price_prdc_note_hybrid(&knocked, false).unwrap();
        assert_eq!(checked_no_p.npv, 0.0);
        assert_eq!(checked_no_p.expected_coupon_pv, 0.0);
        assert_eq!(checked_no_p.survival_probability, 0.0);

        let checked_with_p = try_price_prdc_note_hybrid(&knocked, true).unwrap();
        assert_eq!(checked_with_p.npv, 100.0);
        assert_eq!(checked_with_p.expected_coupon_pv, 0.0);
        assert_eq!(checked_with_p.survival_probability, 0.0);
    }

    // 2. Principal PV without KO equals notional * exp(-r_dom * t_last),
    //    and with live KO is strictly between terminal and first-date discounted par.
    let no_ko = PrdcNoteSpec {
        fx_knockout_barrier: None,
        ..base.clone()
    };
    let v_no_ko = try_price_prdc_note_hybrid(&no_ko, true).unwrap();
    let expected_par = 100.0 * (-0.02_f64 * 3.0).exp();
    assert!((v_no_ko.npv - v_no_ko.expected_coupon_pv - expected_par).abs() < 1e-12);
    assert_eq!(v_no_ko.survival_probability, 1.0);

    let v_live = try_price_prdc_note_hybrid(&base, true).unwrap();
    let v_live_no_p = try_price_prdc_note_hybrid(&base, false).unwrap();
    let prin_live = v_live.npv - v_live.expected_coupon_pv;
    assert!((v_live.expected_coupon_pv - v_live_no_p.npv).abs() < 1e-13);
    assert!(prin_live > expected_par && prin_live < 100.0 * (-0.02_f64).exp());
    assert!(v_live.expected_coupon_pv < v_no_ko.expected_coupon_pv);

    // 3. Dual<3> and ArenaTape AD match central FD.
    let eval_f64 = |s: f64, sig_fx: f64, rd: f64, incl: bool| {
        try_price_prdc_note_hybrid(
            &PrdcNoteSpec {
                spot_fx: s,
                sigma_fx: sig_fx,
                r_dom: rd,
                ..base.clone()
            },
            incl,
        )
        .unwrap()
        .npv
    };
    for incl in [false, true] {
        let d_spec = PrdcNoteSpec {
            notional: Dual::<3>::from_value(100.0),
            spot_fx: Dual::variable(150.0, 0),
            r_dom: Dual::variable(0.02, 2),
            r_for: Dual::from_value(0.04),
            a_dom: Dual::from_value(0.05),
            sigma_dom: Dual::from_value(0.008),
            a_for: Dual::from_value(0.08),
            sigma_for: Dual::from_value(0.01),
            sigma_fx: Dual::variable(0.12, 1),
            rho_fx_dom: Dual::from_value(0.3),
            rho_fx_for: Dual::from_value(-0.2),
            rho_dom_for: Dual::from_value(0.25),
            coupon_times: vec![1.0, 2.0, 3.0],
            foreign_gearing: Dual::from_value(0.15),
            domestic_gearing: Dual::from_value(0.10),
            coupon_cap: Dual::from_value(0.08),
            fx_knockout_barrier: Some(Dual::from_value(180.0)),
        };
        let d_val = try_price_prdc_note_hybrid(&d_spec, incl).unwrap();

        let guard = TapeScope::guard();
        let (s_tv, sf_tv, rd_tv) =
            TapeScope::with_active(|t| (t.input(150.0), t.input(0.12), t.input(0.02)));
        let tv_spec = PrdcNoteSpec {
            notional: TapeVar::from_f64(100.0),
            spot_fx: s_tv,
            r_dom: rd_tv,
            r_for: TapeVar::from_f64(0.04),
            a_dom: TapeVar::from_f64(0.05),
            sigma_dom: TapeVar::from_f64(0.008),
            a_for: TapeVar::from_f64(0.08),
            sigma_for: TapeVar::from_f64(0.01),
            sigma_fx: sf_tv,
            rho_fx_dom: TapeVar::from_f64(0.3),
            rho_fx_for: TapeVar::from_f64(-0.2),
            rho_dom_for: TapeVar::from_f64(0.25),
            coupon_times: vec![1.0, 2.0, 3.0],
            foreign_gearing: TapeVar::from_f64(0.15),
            domestic_gearing: TapeVar::from_f64(0.10),
            coupon_cap: TapeVar::from_f64(0.08),
            fx_knockout_barrier: Some(TapeVar::from_f64(180.0)),
        };
        let tv_val = try_price_prdc_note_hybrid(&tv_spec, incl).unwrap();
        let tape = guard.stop().expect("active tape");
        let grad = tape.gradient_from(tv_val.npv);

        let hs = 1e-4;
        let hv = 1e-5;
        let hr = 1e-5;
        let fd_s = (eval_f64(150.0 + hs, 0.12, 0.02, incl)
            - eval_f64(150.0 - hs, 0.12, 0.02, incl))
            / (2.0 * hs);
        let fd_v = (eval_f64(150.0, 0.12 + hv, 0.02, incl)
            - eval_f64(150.0, 0.12 - hv, 0.02, incl))
            / (2.0 * hv);
        let fd_r = (eval_f64(150.0, 0.12, 0.02 + hr, incl)
            - eval_f64(150.0, 0.12, 0.02 - hr, incl))
            / (2.0 * hr);
        assert!((d_val.npv.d[0] - fd_s).abs() < 1e-6);
        assert!((d_val.npv.d[1] - fd_v).abs() < 1e-5);
        assert!((d_val.npv.d[2] - fd_r).abs() < 1e-5);
        assert!((grad.gradient(s_tv) - d_val.npv.d[0]).abs() < 1e-11);
        assert!((grad.gradient(sf_tv) - d_val.npv.d[1]).abs() < 1e-10);
        assert!((grad.gradient(rd_tv) - d_val.npv.d[2]).abs() < 1e-9);
    }

    // 4. Input validation and ArenaTape rollback on Err.
    let mut bad = base.clone();
    bad.spot_fx = 0.0;
    assert!(matches!(
        try_price_prdc_note_hybrid(&bad, false),
        Err(PrdcError::InvalidInput(_))
    ));
    let mut bad_corr = base.clone();
    bad_corr.rho_fx_dom = 0.9;
    bad_corr.rho_fx_for = 0.9;
    bad_corr.rho_dom_for = -0.9;
    assert!(try_price_prdc_note_hybrid(&bad_corr, false).is_err());
    let mut bad_times = base.clone();
    bad_times.coupon_times = vec![2.0, 1.0];
    assert!(try_price_prdc_note_hybrid(&bad_times, false).is_err());
    let mut bad_ko = base.clone();
    bad_ko.fx_knockout_barrier = Some(-10.0);
    assert!(try_price_prdc_note_hybrid(&bad_ko, false).is_err());

    let guard = TapeScope::guard();
    let s_tv = TapeScope::with_active(|t| t.input(150.0));
    let before = TapeScope::with_active(|t| t.len());
    let overflow_spec = PrdcNoteSpec {
        notional: TapeVar::from_f64(1e308),
        spot_fx: s_tv,
        r_dom: TapeVar::from_f64(-1000.0),
        r_for: TapeVar::from_f64(0.04),
        a_dom: TapeVar::from_f64(0.05),
        sigma_dom: TapeVar::from_f64(0.008),
        a_for: TapeVar::from_f64(0.08),
        sigma_for: TapeVar::from_f64(0.01),
        sigma_fx: TapeVar::from_f64(0.12),
        rho_fx_dom: TapeVar::from_f64(0.3),
        rho_fx_for: TapeVar::from_f64(-0.2),
        rho_dom_for: TapeVar::from_f64(0.25),
        coupon_times: vec![1.0, 2.0],
        foreign_gearing: TapeVar::from_f64(0.15),
        domestic_gearing: TapeVar::from_f64(0.10),
        coupon_cap: TapeVar::from_f64(0.08),
        fx_knockout_barrier: None,
    };
    assert!(matches!(
        try_price_prdc_note_hybrid(&overflow_spec, true),
        Err(PrdcError::NonFiniteOutput)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn prdc_ko_truncates_coupon_upside_at_barrier_and_zeroes_unreachable_strikes() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_fx::{PrdcNoteSpec, try_price_prdc_note_hybrid};

    // Base parameters where K1 = spot * (g_d / g_f) and K2 = spot * ((g_d + cap) / g_f).
    // With spot = 100, g_f = 0.10, g_d = 0.12, cap = 0.08 => K1 = 120, K2 = 200.
    let base = PrdcNoteSpec {
        notional: 100.0,
        spot_fx: 100.0,
        r_dom: 0.02,
        r_for: 0.04,
        a_dom: 0.05,
        sigma_dom: 0.006,
        a_for: 0.08,
        sigma_for: 0.008,
        sigma_fx: 0.18,
        rho_fx_dom: 0.25,
        rho_fx_for: -0.20,
        rho_dom_for: 0.30,
        coupon_times: vec![1.0, 2.0, 3.0],
        foreign_gearing: 0.10,
        domestic_gearing: 0.12,
        coupon_cap: 0.08,
        fx_knockout_barrier: Some(115.0),
    };

    // 1. K1 = 120 >= H_KO = 115 (and K1 == H_KO = 120):
    //    Any surviving path has S_t < H_KO <= K1, so coupon payoff is identically 0!
    //    Survival probability remains strictly positive (H_KO > spot = 100), so principal is live.
    for h_ko in [115.0, 120.0] {
        let spec = PrdcNoteSpec {
            fx_knockout_barrier: Some(h_ko),
            ..base.clone()
        };
        let no_p = try_price_prdc_note_hybrid(&spec, false).unwrap();
        let with_p = try_price_prdc_note_hybrid(&spec, true).unwrap();
        assert_eq!(no_p.expected_coupon_pv, 0.0);
        assert_eq!(no_p.npv, 0.0);
        assert_eq!(with_p.expected_coupon_pv, 0.0);
        assert!(no_p.survival_probability > 0.0 && no_p.survival_probability < 1.0);
        assert!(with_p.npv > 100.0 * (-0.02_f64 * 3.0).exp());
    }

    // 2. K1 = 120 < H_KO = 150 < K2 = 200:
    //    Payoff is strictly truncated at H_KO = 150 (never exceeding g_f * (H_KO - K1) / S0 = 0.03),
    //    whereas the old unconditional_call_spread * surv leaked upside up to K2 = 200 (0.08).
    let mid_spec = PrdcNoteSpec {
        fx_knockout_barrier: Some(150.0),
        ..base.clone()
    };
    let mid_rep = try_price_prdc_note_hybrid(&mid_spec, false).unwrap();
    // Increasing coupon_cap above (H_KO - K1) * g_f / S0 = 0.03 CANNOT change the KO coupon PV
    // because any path with S_t >= H_KO is already knocked out!
    let higher_cap_spec = PrdcNoteSpec {
        coupon_cap: 0.50,
        ..mid_spec.clone()
    };
    let higher_cap_rep = try_price_prdc_note_hybrid(&higher_cap_spec, false).unwrap();
    assert!(
        (mid_rep.expected_coupon_pv - higher_cap_rep.expected_coupon_pv).abs() < 1e-13,
        "K2 above H_KO must not affect KO coupon PV: {} vs {}",
        mid_rep.expected_coupon_pv,
        higher_cap_rep.expected_coupon_pv
    );
    // Strict upper bound: each coupon cannot exceed notional * g_f * (H_KO - K1) / S0 * dt * df * surv_i.
    assert!(mid_rep.expected_coupon_pv > 0.0);
    let max_per_coupon_sum: f64 = mid_spec
        .coupon_times
        .iter()
        .map(|&t| 100.0 * 0.10 * (150.0 - 120.0) / 100.0 * (-0.02 * t).exp())
        .sum();
    assert!(mid_rep.expected_coupon_pv < max_per_coupon_sum);

    // 3. Monotonicity in H_KO and convergence to no-KO price as H_KO -> infinity.
    let no_ko = try_price_prdc_note_hybrid(
        &PrdcNoteSpec {
            fx_knockout_barrier: None,
            ..base.clone()
        },
        false,
    )
    .unwrap();
    let far_ko = try_price_prdc_note_hybrid(
        &PrdcNoteSpec {
            fx_knockout_barrier: Some(1e4),
            ..base.clone()
        },
        false,
    )
    .unwrap();
    assert!(mid_rep.expected_coupon_pv < far_ko.expected_coupon_pv);
    assert!((far_ko.expected_coupon_pv - no_ko.expected_coupon_pv).abs() < 1e-10);

    // 4. Dual<2>, Dual2<2>, and TapeVar AD parity in (spot_fx, fx_knockout_barrier) for K1 < H_KO < K2.
    let eval_sh = |s: f64, h: f64| {
        try_price_prdc_note_hybrid(
            &PrdcNoteSpec {
                spot_fx: s,
                fx_knockout_barrier: Some(h),
                ..mid_spec.clone()
            },
            true,
        )
        .unwrap()
        .npv
    };
    let d1 = try_price_prdc_note_hybrid(
        &PrdcNoteSpec {
            notional: Dual::<2>::from_value(100.0),
            spot_fx: Dual::variable(100.0, 0),
            r_dom: Dual::from_value(0.02),
            r_for: Dual::from_value(0.04),
            a_dom: Dual::from_value(0.05),
            sigma_dom: Dual::from_value(0.006),
            a_for: Dual::from_value(0.08),
            sigma_for: Dual::from_value(0.008),
            sigma_fx: Dual::from_value(0.18),
            rho_fx_dom: Dual::from_value(0.25),
            rho_fx_for: Dual::from_value(-0.20),
            rho_dom_for: Dual::from_value(0.30),
            coupon_times: vec![1.0, 2.0, 3.0],
            foreign_gearing: Dual::from_value(0.10),
            domestic_gearing: Dual::from_value(0.12),
            coupon_cap: Dual::from_value(0.08),
            fx_knockout_barrier: Some(Dual::variable(150.0, 1)),
        },
        true,
    )
    .unwrap();
    let d2 = try_price_prdc_note_hybrid(
        &PrdcNoteSpec {
            notional: Dual2::<2>::from_value(100.0),
            spot_fx: Dual2::variable(100.0, 0),
            r_dom: Dual2::from_value(0.02),
            r_for: Dual2::from_value(0.04),
            a_dom: Dual2::from_value(0.05),
            sigma_dom: Dual2::from_value(0.006),
            a_for: Dual2::from_value(0.08),
            sigma_for: Dual2::from_value(0.008),
            sigma_fx: Dual2::from_value(0.18),
            rho_fx_dom: Dual2::from_value(0.25),
            rho_fx_for: Dual2::from_value(-0.20),
            rho_dom_for: Dual2::from_value(0.30),
            coupon_times: vec![1.0, 2.0, 3.0],
            foreign_gearing: Dual2::from_value(0.10),
            domestic_gearing: Dual2::from_value(0.12),
            coupon_cap: Dual2::from_value(0.08),
            fx_knockout_barrier: Some(Dual2::variable(150.0, 1)),
        },
        true,
    )
    .unwrap();
    let hs = 1e-4;
    let hh = 1e-4;
    let p0 = eval_sh(100.0, 150.0);
    let fd_s = (eval_sh(100.0 + hs, 150.0) - eval_sh(100.0 - hs, 150.0)) / (2.0 * hs);
    let fd_h = (eval_sh(100.0, 150.0 + hh) - eval_sh(100.0, 150.0 - hh)) / (2.0 * hh);
    let fd_ss = (eval_sh(100.0 + hs, 150.0) - 2.0 * p0 + eval_sh(100.0 - hs, 150.0)) / (hs * hs);
    let fd_hh = (eval_sh(100.0, 150.0 + hh) - 2.0 * p0 + eval_sh(100.0, 150.0 - hh)) / (hh * hh);
    assert!((d1.npv.d[0] - fd_s).abs() < 1e-6);
    assert!((d1.npv.d[1] - fd_h).abs() < 1e-6);
    assert!((d2.npv.d1[0] - d1.npv.d[0]).abs() < 1e-12);
    assert!((d2.npv.d2[0][0] - fd_ss).abs() < 1e-4);
    assert!((d2.npv.d2[1][1] - fd_hh).abs() < 1e-4);

    let guard = TapeScope::guard();
    let (s_tv, h_tv) = TapeScope::with_active(|t| (t.input(100.0), t.input(150.0)));
    let tv = try_price_prdc_note_hybrid(
        &PrdcNoteSpec {
            notional: TapeVar::from_f64(100.0),
            spot_fx: s_tv,
            r_dom: TapeVar::from_f64(0.02),
            r_for: TapeVar::from_f64(0.04),
            a_dom: TapeVar::from_f64(0.05),
            sigma_dom: TapeVar::from_f64(0.006),
            a_for: TapeVar::from_f64(0.08),
            sigma_for: TapeVar::from_f64(0.008),
            sigma_fx: TapeVar::from_f64(0.18),
            rho_fx_dom: TapeVar::from_f64(0.25),
            rho_fx_for: TapeVar::from_f64(-0.20),
            rho_dom_for: TapeVar::from_f64(0.30),
            coupon_times: vec![1.0, 2.0, 3.0],
            foreign_gearing: TapeVar::from_f64(0.10),
            domestic_gearing: TapeVar::from_f64(0.12),
            coupon_cap: TapeVar::from_f64(0.08),
            fx_knockout_barrier: Some(h_tv),
        },
        true,
    )
    .unwrap();
    let tape = guard.stop().expect("active tape");
    let grad = tape.gradient_from(tv.npv);
    assert!((grad.gradient(s_tv) - d1.npv.d[0]).abs() < 1e-11);
    assert!((grad.gradient(h_tv) - d1.npv.d[1]).abs() < 1e-11);
}

#[test]
fn clark_fx_forward_volatility_agreement_uses_foreign_df_and_pct_of_spot_convention() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_fx::{
        ClarkFxForwardVolAgreementSpec, evaluate_clark_fx_forward_volatility_agreement,
        garman_kohlhagen_price,
    };

    let spec = ClarkFxForwardVolAgreementSpec {
        spot_fx: 1.15,
        domestic_rate_rd: 0.05,
        foreign_rate_rf: 0.02,
        front_expiry_t1: 0.5,
        back_expiry_t2: 1.5,
        atm_vol_t1: 0.14,
        atm_vol_t2: 0.18,
        smile_convexity_adj_bps: 25.0,
    };
    let rep = evaluate_clark_fx_forward_volatility_agreement(&spec);
    let tau = spec.back_expiry_t2 - spec.front_expiry_t1;
    let fwd_var = (spec.atm_vol_t2 * spec.atm_vol_t2 * spec.back_expiry_t2
        - spec.atm_vol_t1 * spec.atm_vol_t1 * spec.front_expiry_t1)
        / tau;
    let fwd_vol = fwd_var.sqrt();
    let fva_strike = fwd_vol + spec.smile_convexity_adj_bps * 1e-4;
    let df_f_t2 = (-spec.foreign_rate_rf * spec.back_expiry_t2).exp();
    let s = fva_strike * tau.sqrt();
    let expected_straddle_pct =
        2.0 * df_f_t2 * (ql_math::norm_cdf(0.5 * s) - ql_math::norm_cdf(-0.5 * s));
    assert!((rep.forward_atm_implied_vol - fwd_vol).abs() < 1e-14);
    assert!((rep.fva_fair_vol_strike - fva_strike).abs() < 1e-14);
    assert!((rep.forward_start_atm_straddle_pct - expected_straddle_pct).abs() < 1e-14);

    // Convention check: `% of S0` value is invariant to S0 and r_d, and depends on e^{-r_f T2}.
    let rep_diff_s_rd =
        evaluate_clark_fx_forward_volatility_agreement(&ClarkFxForwardVolAgreementSpec {
            spot_fx: 150.0,
            domestic_rate_rd: 0.11,
            ..spec
        });
    assert!(
        (rep.forward_start_atm_straddle_pct - rep_diff_s_rd.forward_start_atm_straddle_pct).abs()
            < 1e-15
    );

    // Exact Garman-Kohlhagen forward-start identity:
    // At T1 with strike set to F(T1, T2) = S_{T1} e^{(r_d - r_f)(T2 - T1)}, the T1 straddle
    // value is linear in S_{T1}, so its t=0 PV / S0 equals e^{-r_f T1} * GK_straddle(1, e^{(r_d-r_f)tau}, sigma, tau)
    // = 2 e^{-r_f T2} (Phi(d1) - Phi(d2)).
    let k_rel = ((spec.domestic_rate_rd - spec.foreign_rate_rf) * tau).exp();
    let gk_rel_straddle = garman_kohlhagen_price(
        1.0,
        k_rel,
        fva_strike,
        tau,
        spec.domestic_rate_rd,
        spec.foreign_rate_rf,
        true,
    ) + garman_kohlhagen_price(
        1.0,
        k_rel,
        fva_strike,
        tau,
        spec.domestic_rate_rd,
        spec.foreign_rate_rf,
        false,
    );
    let expected_from_gk = (-spec.foreign_rate_rf * spec.front_expiry_t1).exp() * gk_rel_straddle;
    assert!((rep.forward_start_atm_straddle_pct - expected_from_gk).abs() < 1e-13);

    // Dual, Dual2, and TapeVar AD wrt foreign_rate_rf and atm_vol_t2 match analytic derivatives.
    let d1 = evaluate_clark_fx_forward_volatility_agreement(&ClarkFxForwardVolAgreementSpec {
        spot_fx: Dual::<2>::from_value(1.15),
        domestic_rate_rd: Dual::from_value(0.05),
        foreign_rate_rf: Dual::variable(0.02, 0),
        front_expiry_t1: Dual::from_value(0.5),
        back_expiry_t2: Dual::from_value(1.5),
        atm_vol_t1: Dual::from_value(0.14),
        atm_vol_t2: Dual::variable(0.18, 1),
        smile_convexity_adj_bps: Dual::from_value(25.0),
    });
    let d2 = evaluate_clark_fx_forward_volatility_agreement(&ClarkFxForwardVolAgreementSpec {
        spot_fx: Dual2::<2>::from_value(1.15),
        domestic_rate_rd: Dual2::from_value(0.05),
        foreign_rate_rf: Dual2::variable(0.02, 0),
        front_expiry_t1: Dual2::from_value(0.5),
        back_expiry_t2: Dual2::from_value(1.5),
        atm_vol_t1: Dual2::from_value(0.14),
        atm_vol_t2: Dual2::variable(0.18, 1),
        smile_convexity_adj_bps: Dual2::from_value(25.0),
    });
    // d/d(r_f) [straddle_pct] == -T2 * straddle_pct, d^2/d(r_f)^2 == T2^2 * straddle_pct.
    assert!(
        (d1.forward_start_atm_straddle_pct.d[0]
            + spec.back_expiry_t2 * rep.forward_start_atm_straddle_pct)
            .abs()
            < 1e-14
    );
    assert!(
        (d2.forward_start_atm_straddle_pct.d2[0][0]
            - spec.back_expiry_t2 * spec.back_expiry_t2 * rep.forward_start_atm_straddle_pct)
            .abs()
            < 1e-14
    );
    let guard = TapeScope::guard();
    let (rf_tv, v2_tv) = TapeScope::with_active(|t| (t.input(0.02), t.input(0.18)));
    let tv = evaluate_clark_fx_forward_volatility_agreement(&ClarkFxForwardVolAgreementSpec {
        spot_fx: TapeVar::from_f64(1.15),
        domestic_rate_rd: TapeVar::from_f64(0.05),
        foreign_rate_rf: rf_tv,
        front_expiry_t1: TapeVar::from_f64(0.5),
        back_expiry_t2: TapeVar::from_f64(1.5),
        atm_vol_t1: TapeVar::from_f64(0.14),
        atm_vol_t2: v2_tv,
        smile_convexity_adj_bps: TapeVar::from_f64(25.0),
    });
    let tape = guard.stop().expect("active tape");
    let grad = tape.gradient_from(tv.forward_start_atm_straddle_pct);
    assert!((grad.gradient(rf_tv) - d1.forward_start_atm_straddle_pct.d[0]).abs() < 1e-14);
    assert!((grad.gradient(v2_tv) - d1.forward_start_atm_straddle_pct.d[1]).abs() < 1e-14);
}

mod vanilla_smile_reports {
    use ql_ad::{Dual2, Real};
    use ql_fx::{
        ClarkWystupFxVannaVolgaSmileSpec, FxSmileQuote, FxVannaVolgaSmile,
        evaluate_clark_wystup_fx_vanna_volga_smile, garman_kohlhagen_price,
        garman_kohlhagen_spot_delta,
    };
    fn near(a: f64, b: f64, e: f64) {
        assert!((a - b).abs() <= e, "{a:.17e} vs {b:.17e}");
    }
    fn smile<T: Real>(spot: T, t: T, rr: T) -> FxVannaVolgaSmile<T> {
        let c = T::from_f64;
        FxVannaVolgaSmile::new(
            spot,
            c(0.053),
            c(0.012),
            t,
            FxSmileQuote {
                atm_vol: c(0.17),
                rr_25d: rr,
                bf_25d: c(0.009),
            },
        )
    }

    #[test]
    fn flat_quote_reuses_atm_but_an_independent_wing_keeps_its_sensitivity() {
        use ql_ad::{TapeScope, TapeVar};
        let guard = TapeScope::guard();
        let [atm, wing] = TapeScope::with_active(|g| [g.input(0.2), g.input(0.2)]);
        let c = TapeVar::from_f64;
        let mut s = FxVannaVolgaSmile::new(
            c(1.),
            c(0.),
            c(0.),
            c(1.),
            FxSmileQuote {
                atm_vol: atm,
                rr_25d: c(0.),
                bf_25d: c(0.),
            },
        );
        // Hold the three strike coordinates fixed and quote one shared volatility.
        s.sigma1 = atm;
        s.sigma3 = atm;
        let before = TapeScope::with_active(|t| t.len());
        let flat = s.implied_vol_first_order(c(0.98));
        assert_eq!(before, TapeScope::with_active(|t| t.len()));
        s.sigma3 = wing;
        let high = s.implied_vol_first_order(s.k3);
        let tape = guard.stop().unwrap();
        assert_eq!(tape.gradient_from(flat).gradient(atm), 1.);
        assert_eq!(tape.gradient_from(high).gradient(wing), 1.);
    }

    #[test]
    fn vv_wings_use_total_width_even_when_annual_variance_overflows() {
        type D = Dual2<1>;
        let c = D::from_value;
        let priced = |t: f64| {
            let root = t.sqrt();
            let m = FxVannaVolgaSmile::new(
                c(1.),
                c(0.),
                c(0.),
                c(t),
                FxSmileQuote {
                    atm_vol: c(0.2 / root),
                    rr_25d: D::variable(0.01, 0) / root,
                    bf_25d: c(0.003 / root),
                },
            );
            let (vol, slope) = m.implied_vol_and_strike_slope(c(1.05));
            [
                m.k1,
                m.k2,
                m.k3,
                vol * root,
                slope * root,
                m.price_vanna_volga(c(1.05), true),
            ]
        };
        for t in [1e-320, 1e300] {
            for (x, y) in priced(t).into_iter().zip(priced(1.)) {
                near(x.val, y.val, 5e-14);
                near(x.d1[0], y.d1[0], 5e-12);
                near(x.d2[0][0], y.d2[0][0], 5e-10);
            }
        }
    }

    #[test]
    fn vv_wings_combine_offsetting_spot_and_carry_exponents() {
        let spot = 1e-200;
        let f = (spot * 380f64.exp()) * 380f64.exp();
        let m = FxVannaVolgaSmile::new(
            spot,
            380.,
            -380.,
            1.,
            FxSmileQuote {
                atm_vol: 0.2,
                rr_25d: 0.01,
                bf_25d: 0.003,
            },
        );
        near(m.k2 / f, 0.02_f64.exp(), 2e-13);
        for (k, v) in [(m.k1, m.sigma1), (m.k2, m.sigma2), (m.k3, m.sigma3)] {
            assert!(k > 0. && k.is_finite());
            near(m.implied_vol_first_order(k), v, 2e-15);
            assert!(m.price_vanna_volga(k, true).is_finite());
        }
    }

    #[test]
    fn vv_cash_digital_uses_the_log_strike_slope_before_restoring_currency_units() {
        type D = Dual2<1>;
        let c = D::from_value;
        let quote = |spot, t: f64| {
            let root = t.sqrt();
            FxVannaVolgaSmile::new(
                c(spot),
                c(0.),
                c(0.),
                c(t),
                FxSmileQuote {
                    atm_vol: c(0.2 / root),
                    rr_25d: D::variable(-0.025, 0) / root,
                    bf_25d: c(0.005 / root),
                },
            )
        };
        let m = quote(1., 1.);
        let put =
            |k: f64| garman_kohlhagen_price(1., k, m.implied_vol(c(k)).val, 1., 0., 0., false);
        let h = 1e-5;
        let digital = (put(1. + h) - put(1. - h)) / (2. * h);
        let baseline = m.price_digital_cash_dom(c(1.), false);
        near(baseline.val, digital, 1e-9);
        for (s, t) in [(1e-200, 1e-320), (1e200, 1e300)] {
            let q = quote(s, t);
            let p = q.price_digital_cash_dom(c(s), false);
            near(p.val, baseline.val, 2e-13);
            near(p.d1[0], baseline.d1[0], 2e-12);
            near(p.d2[0][0], baseline.d2[0][0], 2e-10);
            near(q.price_digital_cash_dom(c(s), true).val + p.val, 1., 2e-15);
        }
    }

    #[test]
    fn vv_cash_digital_retains_the_remote_put_probability() {
        let m = FxVannaVolgaSmile::new(
            1.,
            0.,
            0.,
            1.,
            FxSmileQuote {
                atm_vol: 0.2,
                rr_25d: 0.,
                bf_25d: 0.,
            },
        );
        for z in [8., 11., 25.] {
            let k = (0.2_f64 * (-z - 0.1)).exp();
            let p = m.price_digital_cash_dom(k, false);
            near(p / (-z).norm_cdf(), 1., 5e-13);
        }
    }

    #[test]
    fn price_space_vv_reprices_pillars_regardless_of_currency_unit() {
        let base = smile(1., 1.4, -0.047);
        for s in [1e-180, 1e-60, 1., 1e160] {
            let m = smile(s, 1.4, -0.047);
            for (k, v, call) in [(m.k1, m.sigma1, false), (m.k3, m.sigma3, true)] {
                let expected = garman_kohlhagen_price(1., k / s, v, 1.4, 0.053, 0.012, call);
                near(m.price_vanna_volga(k, call) / s, expected, 1e-14);
            }
            let k = 1.07;
            near(
                m.price_vanna_volga(k * s, true) / s,
                base.price_vanna_volga(k, true),
                3e-14,
            );
        }
    }
    #[test]
    fn negative_foreign_carry_does_not_clip_attainable_spot_deltas() {
        let m = FxVannaVolgaSmile::new(
            1.,
            -4.05,
            -4.,
            1.,
            FxSmileQuote {
                atm_vol: 0.2,
                rr_25d: 0.01,
                bf_25d: 0.005,
            },
        );
        near(
            garman_kohlhagen_spot_delta(1., m.k1, m.sigma1, 1., -4.05, -4., false),
            -0.25,
            2e-14,
        );
        near(
            garman_kohlhagen_spot_delta(1., m.k3, m.sigma3, 1., -4.05, -4., true),
            0.25,
            2e-14,
        );
    }
    #[test]
    fn first_order_smile_report_preserves_short_and_flat_limits() {
        let report = |t, rr, bf, k| {
            evaluate_clark_wystup_fx_vanna_volga_smile(&ClarkWystupFxVannaVolgaSmileSpec {
                spot_fx: 1.,
                domestic_rate: 0.,
                foreign_rate: 0.,
                expiry_years: t,
                atm_vol: 0.125,
                risk_reversal_25d: rr,
                butterfly_25d: bf,
                target_strike: k,
            })
        };
        let flat = report(1e-9, 0., 0., 1.);
        let fair = garman_kohlhagen_price(1., 1., 0.125, 1e-9, 0., 0., true);
        near(flat.vanna_volga_call_price / fair, 1., 2e-14);
        near(flat.pillar_reconstruction_error, 0., 0.);
        near(flat.smile_overhedge_adjustment, 0., 0.);
        let expiry = report(0., 0., 0., 1.);
        near(expiry.flat_atm_bs_call_price, 0., 0.);
        near(expiry.vanna_volga_implied_vol, 0.125, 0.);
        assert_eq!(expiry.vanna_volga_weights, [0., 1., 0.]);
        let knot = report(1., 0.01, 0.005, 1.);
        for (k, v) in [
            (knot.strike_25d_put, knot.vol_25d_put),
            (knot.strike_atm_dns, 0.125),
            (knot.strike_25d_call, knot.vol_25d_call),
        ] {
            let x = report(1., 0.01, 0.005, k);
            near(x.vanna_volga_implied_vol, v, 1e-15);
            near(x.weights_partition_of_unity_error, 0., 0.);
        }
    }
}

mod fx_funding_reports {
    use ql_ad::{Dual2, Real};
    use ql_fx::*;
    fn near(x: f64, y: f64, tol: f64) {
        assert!((x - y).abs() <= tol, "{x:.16e} vs {y:.16e}");
    }
    fn cip(s: f64, f: f64, t: f64, fee: f64) -> BabaPackerCipCrossCurrencyBasisWedgeReport {
        evaluate_baba_packer_cip_cross_currency_basis_wedge(
            &BabaPackerCipCrossCurrencyBasisWedgeSpec {
                spot_fx_s0: s,
                market_outright_forward_fx_f: f,
                domestic_usd_ois_rate_rd: 0.03,
                foreign_ois_rate_rf: 0.03,
                gsib_leverage_ratio_capital_charge_bps: fee,
                fx_swap_bid_ask_and_funding_haircut_bps: 0.,
                maturity_years_t: t,
            },
        )
    }
    fn dtv<T: Real>(s: T, f: T, t: T, ust: T) -> DuTepperVerdelhanCipBasisAnalytics<T> {
        let c = T::from_f64;
        evaluate_du_tepper_verdelhan_cip_treasury_basis_arb(&DuTepperVerdelhanCipBasisSpec {
            spot_fx_s0: s,
            outright_forward_fx_f0: f,
            domestic_usd_ois_rate_rd: c(0.03),
            foreign_ois_rate_rf: c(0.03),
            domestic_ust_yield: ust,
            foreign_gov_yield: c(0.04),
            dealer_slr_balance_sheet_cost: c(0.0007),
            dealer_funding_spread_delta_s: c(0.),
            maturity_years_tau: t,
        })
    }
    #[test]
    fn short_tenor_cip_uses_the_same_annual_log_premium_at_all_fx_scales() {
        let t = 1. / 365.;
        for s in [1e-50, 0.008, 1., 1e150] {
            let f = s * (0.002_f64 * t).exp();
            let bp = cip(s, f, t, 7.);
            let du = dtv(s, f, t, 0.01);
            let funding = evaluate_baba_packer_nagano_fx_swap_implied_dollar_funding_basis(
                &BabaPackerFxSwapDollarBasisSpec {
                    spot_fx_s0: s,
                    outright_forward_fx_f: f,
                    usd_ois_rate_r_usd: 0.03,
                    foreign_ois_rate_r_for: 0.03,
                    dealer_balance_sheet_leverage_cost_lambda_bs: 0.,
                    foreign_dollar_funding_demand_pressure_d_usd: 0.,
                    swap_tenor_years_t: t,
                },
            );
            near(bp.theoretical_cip_forward_fx / s, 1., 2e-15);
            for b in [
                bp.covered_interest_parity_basis_bps,
                du.implied_cip_cross_currency_basis_bps,
                1e4 * funding.market_cip_cross_currency_basis,
            ] {
                near(b, -20., 2e-9);
            }
            near(bp.net_executable_cip_arbitrage_bps, 13., 2e-9);
            near(du.net_actionable_cip_arbitrage_alpha_bps, 13., 2e-9);
            near(du.swapped_treasury_convenience_premium_bps, 320., 2e-9);
            let inverse = evaluate_du_im_schreger_us_treasury_cip_convenience(
                &DuImSchregerTreasuryPremiumSpec {
                    foreign_sovereign_yield_bps: 400.,
                    us_treasury_yield_bps: 100.,
                    fx_swap_implied_rate_diff_bps: (s / f).ln() * 1e4 / t,
                    sovereign_cds_differential_bps: 0.,
                    cip_intermediary_friction_bps: 0.,
                },
            );
            near(
                inverse.raw_us_treasury_premium_bps,
                du.swapped_treasury_convenience_premium_bps,
                2e-9,
            );
            near(
                funding.balance_sheet_adjusted_dollar_funding_pv / t,
                0.002 * (-0.03 * t).exp(),
                2e-13,
            );
        }
    }
    #[test]
    fn no_cip_execution_inside_the_band_or_at_parity() {
        for fee in [0., 1., 100.] {
            let r = cip(1., 1., 1., fee);
            near(r.net_executable_cip_arbitrage_bps, 0., 0.);
        }
        let r = cip(1., 0.9999, 1., 2.);
        near(r.net_executable_cip_arbitrage_bps, 0., 0.);
        type D = Dual2<2>;
        let c = D::from_value;
        let v = dtv(c(1.), D::variable(1.002, 0), c(1.), D::variable(0.02, 1));
        near(v.net_actionable_cip_arbitrage_alpha_bps.d1[1], 0., 0.);
        near(v.swapped_treasury_convenience_premium_bps.d1[1], -1e4, 0.);
        near(
            v.net_actionable_cip_arbitrage_alpha_bps.d1[0],
            1e4 / 1.002,
            1e-10,
        );
        near(
            v.net_actionable_cip_arbitrage_alpha_bps.d2[0][0],
            -1e4 / 1.002_f64.powi(2),
            1e-10,
        );
    }
    #[test]
    fn log_funding_basis_reverses_under_currency_inversion() {
        type D = Dual2<1>;
        let c = D::from_value;
        let report = |s, f, rd, rf| {
            evaluate_baba_packer_cip_cross_currency_basis_wedge(
                &BabaPackerCipCrossCurrencyBasisWedgeSpec {
                    spot_fx_s0: s,
                    market_outright_forward_fx_f: f,
                    domestic_usd_ois_rate_rd: c(rd),
                    foreign_ois_rate_rf: c(rf),
                    gsib_leverage_ratio_capital_charge_bps: c(1.),
                    fx_swap_bid_ask_and_funding_haircut_bps: c(2.),
                    maturity_years_t: c(2.),
                },
            )
        };
        let f = D::variable(1.51, 0);
        let a = report(c(1.5), f, 0.03, 0.01);
        let b = report(c(1. / 1.5), c(1.) / f, 0.01, 0.03);
        let sum = a.covered_interest_parity_basis_bps + b.covered_interest_parity_basis_bps;
        near(sum.val, 0., 1e-12);
        near(sum.d1[0], 0., 1e-11);
        near(sum.d2[0][0], 0., 1e-11);
        near(
            a.theoretical_cip_forward_fx.val * b.theoretical_cip_forward_fx.val,
            1.,
            2e-15,
        );
        near(
            a.net_executable_cip_arbitrage_bps.val,
            b.net_executable_cip_arbitrage_bps.val,
            1e-12,
        );
    }

    #[test]
    fn dollar_funding_reconciles_in_inverse_quotes_and_under_redenomination() {
        type D = Dual2<2>;
        let c = D::from_value;
        for (s, t) in [
            (1.08, 0.5),
            (108., 0.5),
            (1.08e-5, 0.5),
            (1.08, 1. / 87600.),
        ] {
            let spot = D::variable(s, 0);
            let shock = D::variable(1e-6, 1);
            let r = evaluate_ivashina_scharfstein_stein_dollar_funding_cip_basis(
                &IvashinaScharfsteinSteinDollarFundingCipSpec {
                    direct_usd_commercial_paper_rate_r_usd: c(0.05),
                    foreign_domestic_deposit_rate_r_for: c(0.03),
                    wholesale_usd_deposit_outflow_shock_delta: shock,
                    dollar_loan_book_rigidity_theta: c(0.55),
                    fx_swap_dealer_balance_sheet_cost_eta: c(0.018),
                    spot_fx_s0: spot,
                    credit_worthiness_haircut_alpha: c(0.012),
                    tenor_years_t: c(t),
                },
            );
            let f = r.segmented_fx_forward_rate;
            let implied = 0.03 + (s / f.val).ln() / t;
            near(implied, r.synthetic_usd_funding_rate.val, 2e-11);
            near(f.d1[0], f.val / s, 2e-15);
            near(r.dollar_lending_contraction_rate.d1[0], 0., 0.);
            near(
                r.dollar_lending_contraction_rate.val,
                0.55 * r.equilibrium_cip_basis_wedge.val,
                1e-23,
            );
            near(
                r.synthetic_fx_swap_dollar_demand.d1[1],
                0.55 * (1. + 2. * 0.012e-6),
                1e-15,
            );
            near(
                r.synthetic_fx_swap_dollar_demand.d2[1][1],
                1.1 * 0.012,
                1e-16,
            );
        }
    }

    #[test]
    fn capital_cost_and_swap_relief_use_the_same_smoothed_funding_gap() {
        type D = Dual2<2>;
        let c = D::from_value;
        let quote = |gap, draw, cost, cds| {
            evaluate_coffey_hrung_sarkar_capital_constraint_cip(&CoffeyHrungSarkarCipBasisSpec {
                dealer_shadow_capital_cost_bps: c(cost),
                counterparty_cds_differential_bps: c(cds),
                foreign_dollar_funding_gap: D::variable(gap, 0),
                central_bank_swap_allotment: D::variable(draw, 1),
                arbitrageur_balance_sheet_elasticity: c(0.48),
            })
        };
        let free = quote(2.4, 1.1, 0., 0.);
        near(free.equilibrium_cip_deviation_bps.val, 0., 0.);
        near(free.capital_constraint_basis_share.val, 0., 0.);
        for (gap, draw) in [
            (0.001, 0.12),
            (0.65, 1.),
            (2.4, 1.1),
            (2.4, 1e9),
            (2.4, 1e-18),
        ] {
            let r = quote(gap, draw, 68., 42.);
            let no = quote(gap, 0., 68., 42.);
            let g = gap - 0.65 * draw;
            let radius = g.hypot(0.3);
            let p = r.residual_dollar_funding_pressure;
            near(4. * p.val * (p.val - g), 0.09, 1e-14);
            near(p.d1[0], p.val / radius, 1e-13 * p.val / radius);
            let cross = -0.65 * 0.045 / radius.powi(3);
            near(p.d2[0][1], cross, 1e-13 * cross.abs());
            let relief = r.swap_line_compression_bps;
            near(
                relief.val + r.equilibrium_cip_deviation_bps.val,
                no.equilibrium_cip_deviation_bps.val,
                1e-12,
            );
            if draw < 1e-10 {
                near(
                    relief.val / draw,
                    -no.equilibrium_cip_deviation_bps.d1[1],
                    1e-13,
                );
            }
        }
    }

    #[test]
    fn swap_line_caps_only_the_excess_including_at_zero_stress() {
        type D = Dual2<2>;
        let c = D::from_value;
        for x in [-2., 0., 40., 43., 85., 1e30] {
            let r =
                evaluate_bahaj_reis_central_bank_swap_line_cip_ceiling(&BahajReisSwapLineCipSpec {
                    unconstrained_cip_deviation_bps: D::variable(x, 0),
                    swap_line_penalty_spread_bps: D::variable(25., 1),
                    collateral_stigma_cost_bps: c(12.),
                    auction_settlement_friction_bps: c(6.),
                    dealer_arbitrage_elasticity: c(1.8),
                });
            let cap = r.capped_equilibrium_cip_bps;
            near(cap.val, x.min(43.), 0.);
            near(r.swap_line_tail_relief_bps.val, x - cap.val, 0.);
            near(
                r.swap_line_utilization_intensity.val,
                1.8 * ((x - 43.).max(0.) / 1e4),
                0.,
            );
            if x != 43. {
                assert_eq!(cap.d1, if x < 43. { [1., 0.] } else { [0., 1.] });
            }
        }
    }

    #[test]
    fn usd_funded_ibor_trade_earns_foreign_spread_and_pays_usd_spread() {
        type D = Dual2<2>;
        let c = D::from_value;
        for (usd, foreign, repo) in [
            (45., 28., 32.),
            (28., 45., 32.),
            (33.372, 0., 32.), // Credit offsets the entire OIS gain.
            (28., 28., 32.),
            (0.5, 0.2, 0.),
            (0., 0., 0.),
        ] {
            let r = evaluate_mancini_griffoli_ranaldo_excess_liquidity_fx_swap_cip(
                &ManciniGriffoliRanaldoCipSpec {
                    usd_libor_ois_spread_bps: D::variable(usd, 0),
                    foreign_ibor_ois_spread_bps: D::variable(foreign, 1),
                    repo_funding_scarcity_bps: c(repo),
                    central_bank_swap_line_relief: c(0.35),
                    fx_spot_volatility: c(0.14),
                },
            );
            let ois = r.ois_funding_liquidity_cip_wedge_bps.val;
            if repo == 0. {
                near(ois, 0., 0.);
            }
            let net = r.total_libor_cip_deviation_bps;
            near(net.val, ois + (foreign - usd), 1e-13);
            assert_eq!(net.d1, [-1., 1.]);
            near(r.unsecured_credit_differential_bps.val, foreign - usd, 0.);
            let gross = ois + (foreign - usd).abs();
            let share = if gross == 0. { 0. } else { ois / gross };
            near(r.funding_liquidity_explanation_share.val, share, 1e-15);
        }
    }

    #[test]
    fn small_hedges_and_weekly_dealer_quotes_use_their_own_demand_and_tenor() {
        type D = Dual2<1>;
        let c = D::from_value;
        for demand in [0.01, 0.02, 1.85] {
            let r = evaluate_borio_iqbal_mccauley_fx_hedging_demand_cip_basis(
                &BorioIqbalMcCauleyCipBasisSpec {
                    net_usd_hedging_demand: D::variable(demand, 0),
                    dealer_balance_sheet_shadow_cost_bps: c(18.),
                    fx_volatility: c(0.105),
                    interest_rate_differential: c(0.026),
                },
            );
            let width = r.cip_basis_widening_bps;
            near(width.d1[0] * demand, width.val, 1e-14);
            near(width.d1[0], r.intermediary_supply_inelasticity.val, 1e-14);
            near(
                r.synthetic_usd_funding_rate.val,
                0.056 - r.signed_cross_currency_basis_bps.val / 1e4,
                1e-16,
            );
        }
        let spike = |t, demand| {
            evaluate_cenedese_della_corte_wang_dealer_leverage_cip(
                &CenedeseDellaCorteWangDealerCipSpec {
                    dealer_leverage_buffer_pct: c(1.15),
                    client_dollar_demand_imbalance: c(demand),
                    quarter_end_window_dressing_intensity: c(0.85),
                    forward_maturity_years: D::variable(t, 0),
                    dealer_funding_spread_bps: c(38.),
                },
            )
            .quarter_end_cip_spike_bps
        };
        let week = spike(1. / 52., 1.65);
        near(week.val, 2. * spike(4. / 52., 1.65).val, 1e-12);
        near(week.val, spike(1. / 52., -1.65).val, 0.);
        near(spike(1. / 52., 0.).val, 0., 0.);
        near(week.d1[0] / 52., -0.5 * week.val, 1e-12);
    }

    #[test]
    fn dornbusch_reversion_starts_at_impact_and_uses_elapsed_time() {
        type D = Dual2<1>;
        let c = D::from_value;
        for t in [0., 1. / 365., 1.] {
            let r = evaluate_dornbusch_sticky_price_exchange_rate_overshooting(
                &DornbuschExchangeRateOvershootingSpec {
                    permanent_monetary_expansion: c(0.05),
                    money_demand_interest_semi_elasticity: c(1.8),
                    goods_price_adjustment_speed: c(0.45),
                    real_exchange_rate_demand_sensitivity: c(0.60),
                    elapsed_horizon_years: D::variable(t, 0),
                },
            );
            let theta = r.saddle_path_convergence_rate.val;
            let y = r.horizon_exchange_rate_response;
            let delta = (r.impact_exchange_rate_jump.val - 0.05) * (-theta * t).exp();
            near(y.val, 0.05 + delta, 1e-16);
            near(y.d1[0], -theta * delta, 1e-16);
            near(y.d2[0][0], theta * theta * delta, 1e-16);
        }
    }

    #[test]
    fn real_fx_shipping_band_preserves_symmetry_and_boundary_risk() {
        type D = Dual2<1>;
        let c = D::from_value;
        for (state, band) in [
            (1.5, 0.015),
            (0.05, 0.005),
            (1e-12, 0.12),
            (1., 0.12),
            (0., 0.12),
        ] {
            let report = |x| {
                evaluate_dumas_spatially_separated_shipping_cost_real_fx(
                    &DumasSpatiallySeparatedRealFxSpec {
                        log_capital_stock_imbalance: D::variable(x, 0),
                        iceberg_shipping_cost_rate: c(band),
                        relative_risk_aversion: c(4.5),
                        productivity_shock_volatility: c(0.085),
                        capital_productivity_drift: c(0.075),
                    },
                )
            };
            let (a, b) = (report(state), report(-state));
            let (q, m) = (
                a.equilibrium_log_real_exchange_rate,
                b.equilibrium_log_real_exchange_rate,
            );
            assert!(q.all_lanes_finite() && q.val.abs() <= band);
            near(q.val, -m.val, 1e-15);
            near(q.d1[0], m.d1[0], 1e-14);
            near(q.d2[0][0], -m.d2[0][0], 1e-12);
            let v = a.conditional_real_fx_volatility;
            assert!(v.all_lanes_finite());
            near(v.val, b.conditional_real_fx_volatility.val, 1e-15);
            let response = (1. + 0.2 * 0.085 + 0.15 * 0.075) / 0.085;
            near(q.d1[0], response * v.val, 1e-13 * v.val);
            if state == 1. {
                assert!(v.val > 0.);
            }
            let activity = a.boundary_trade_reflection_intensity.val;
            let expected = 0.085_f64.powi(2) * (q.val / band).powi(2) / band;
            near(activity, expected, 2e-14 * expected);
        }
    }

    #[test]
    fn frictionless_and_small_costs_in_the_neutral_band_use_the_actual_horizon() {
        type D = Dual2<1>;
        let c = D::from_value;
        let report = |fee, t| {
            evaluate_frenkel_levich_covered_interest_arbitrage_neutral_band(
                &FrenkelLevichNeutralBandSpec {
                    observed_cip_deviation_bps: c(0.),
                    spot_fx_transaction_cost: D::variable(fee, 0),
                    forward_fx_transaction_cost: c(0.),
                    domestic_security_transaction_cost: c(0.),
                    foreign_security_transaction_cost: c(0.),
                    horizon_years: c(t),
                },
            )
        };
        let frictionless = report(0., 1.);
        near(frictionless.round_trip_retention_factor.val, 1., 0.);
        near(frictionless.neutral_band_half_width_bps.val, 0., 0.);
        // The existing smooth positive-part metric has epsilon = 0.25 bp.
        near(frictionless.exploitable_arbitrage_profit_bps.val, 0.125, 0.);
        for (fee, t) in [(1e-20_f64, 1e-8), (0.1, 1e-15), (0.75, 0.25)] {
            let r = report(fee, t);
            let b = r.neutral_band_half_width_bps;
            near(b.val / (-(-fee).ln_1p() * 1e4 / t), 1., 1e-14);
            near(b.d1[0] * (1. - fee) * t, 1e4, 1e-10);
            near(b.d2[0][0] * (1. - fee).powi(2) * t, 1e4, 1e-10);
            let p = r.exploitable_arbitrage_profit_bps.val;
            near(4. * p * (p + b.val), 0.25f64.powi(2), 1e-15);
        }
    }

    #[test]
    fn segmented_cip_share_resolves_the_funding_spread_and_dispersion_in_rate_units() {
        type D = Dual2<1>;
        let c = D::from_value;
        let report = |basis, sd| {
            evaluate_rime_schrimpf_syrstad_segmented_funding_cip_arbitrage(
                &RimeSchrimpfSyrstadCipSpec {
                    ois_cip_basis_magnitude: D::variable(basis, 0),
                    marginal_usd_cp_funding_spread: c(1e-6),
                    foreign_cb_deposit_spread: c(0.),
                    balance_sheet_leverage_charge: c(0.),
                    bank_funding_dispersion: c(sd),
                },
            )
        };
        let r = report(0., 0.);
        near(r.net_actionable_arbitrage_bps.val, -0.01, 0.);
        near(r.active_arbitrageur_bank_share.val, 0., 0.);
        near(report(2e-6, 0.).active_arbitrageur_bank_share.val, 1., 0.);
        near(report(1e-6, 0.).active_arbitrageur_bank_share.val, 0.5, 0.);
        let p = report(2e-6, 1e-6).active_arbitrageur_bank_share;
        near(p.val, 1f64.norm_cdf(), 1e-15);
        near(p.d1[0] * 1e-6, 1f64.norm_pdf(), 1e-15);
        near(p.d2[0][0] * 1e-12, -1f64.norm_pdf(), 1e-15);
    }

    #[test]
    fn high_frequency_cip_gain_requires_covering_the_spread() {
        type D = Dual2<1>;
        let c = D::from_value;
        let report = |mid, cost| {
            evaluate_akram_rime_sarno_high_frequency_cip_arbitrage(
                &AkramRimeSarnoHighFrequencyCipSpec {
                    midpoint_cip_deviation_bps: D::variable(mid, 0),
                    round_trip_bid_ask_cost_bps: c(cost),
                    quote_update_frequency_hz: c(4.5),
                    arbitrageur_arrival_intensity: c(1.8),
                    intraday_fx_volatility: c(0.095),
                },
            )
        };
        for (mid, cost) in [(0., 0.), (0.1, 0.5), (2., 2.)] {
            let r = report(mid, cost);
            near(r.executable_net_cip_gain_bps.val, 0., 0.);
            near(r.expected_realized_arbitrage_bps.val, 0., 0.);
        }
        let r = report(0.01, 0.);
        near(r.executable_net_cip_gain_bps.val, 0.01, 0.);
        near(
            r.expected_realized_arbitrage_bps.d1[0],
            r.execution_fill_capture_probability.val,
            1e-15,
        );
        near(r.expected_realized_arbitrage_bps.d2[0][0], 0., 0.);
    }

    #[test]
    fn deposit_percentage_and_vega_are_invariant_to_the_currency_unit() {
        type D = Dual2<1>;
        let c = D::from_value;
        let report = |s, k, r| {
            evaluate_wystup_dual_currency_deposit_yield_enhancement(
                &WystupDualCurrencyDepositYieldSpec {
                    spot_fx_s0: c(s),
                    conversion_strike_fx_k: c(k),
                    domestic_deposit_rate_rd: c(r),
                    foreign_deposit_rate_rf: c(r),
                    fx_volatility_sigma: D::variable(0.2, 0),
                    deposit_tenor_years_t: c(1.),
                    bank_structuring_margin_pct: c(0.),
                },
            )
        };
        for (s, k, r) in [(1e-320, 1e-320, 0.04), (1e307, 1e308, -1.)] {
            let v = report(s, k, r);
            let unit = report(s / k, 1., r);
            let a = v.embedded_foreign_put_pv_pct;
            let b = unit.embedded_foreign_put_pv_pct;
            near(a.val, b.val, 1e-12);
            near(a.d1[0], b.d1[0], 1e-12);
            near(a.d2[0][0], b.d2[0][0], 1e-12);
            near(
                v.risk_neutral_conversion_prob.val,
                unit.risk_neutral_conversion_prob.val,
                1e-15,
            );
        }
    }

    #[test]
    fn deposit_redemption_converts_principal_only_and_reconciles_with_collected_margin() {
        for scale in [1e-8, 1., 1e100] {
            let r = |strike: f64, vol, fee| {
                evaluate_wystup_dual_currency_deposit_yield_enhancement(
                    &WystupDualCurrencyDepositYieldSpec {
                        spot_fx_s0: scale,
                        conversion_strike_fx_k: scale * strike,
                        domestic_deposit_rate_rd: 0.04,
                        foreign_deposit_rate_rf: 0.04,
                        fx_volatility_sigma: vol,
                        deposit_tenor_years_t: 0.25,
                        bank_structuring_margin_pct: fee,
                    },
                )
            };
            let df = (-0.01_f64).exp();
            let safe = r(0.9, 0., 0.);
            near(safe.risk_neutral_conversion_prob, 0., 0.);
            near(safe.net_investor_option_premium_pct, 0., 0.);
            near(safe.annualized_yield_enhancement_bps, 0., 0.);
            near(1. + safe.enhanced_dcd_coupon_rate * 0.25, 1. / df, 2e-15);
            let converted = r(1.25, 0., 0.);
            near(converted.risk_neutral_conversion_prob, 1., 0.);
            near(converted.embedded_foreign_put_pv_pct, 20. * df, 2e-13);
            near(converted.expected_redemption_value_pct * df, 100., 2e-13);
            let paid = r(1., 0.2, 0.15);
            near(paid.expected_redemption_value_pct * df, 99.85, 2e-13);
            let fee = r(1., 0.2, 10.);
            near(fee.net_investor_option_premium_pct, 0., 0.);
            near(
                fee.expected_redemption_value_pct * df,
                100. - fee.embedded_foreign_put_pv_pct,
                2e-13,
            );
        }
    }
    fn extra(s: f64, b: f64, sig: f64, xi: f64) -> WystupFxForwardExtraCollarReport {
        evaluate_wystup_fx_forward_extra_participating_collar(&WystupFxForwardExtraCollarSpec {
            spot_fx_s0: s,
            worst_case_strike_k: 1.1,
            downside_trigger_barrier_b: b,
            domestic_rate_rd: 0.03,
            foreign_rate_rf: 0.03,
            strike_vol_sigma_k: sig,
            put_wing_skew_slope_xi: xi,
            expiry_years_t: 0.75,
        })
    }
    #[test]
    fn forward_extra_prices_the_european_downside_trigger_from_the_put_slope() {
        let b = 1.;
        let df = (-0.03_f64 * 0.75).exp();
        for xi in [-0.08, 0., 0.04] {
            let v = extra(1.05, b, 0.15, xi);
            let put = |k: f64| {
                garman_kohlhagen_price(1.05, k, 0.15 + xi * (k / 1.1).ln(), 0.75, 0.03, 0.03, false)
            };
            let h = 1e-5;
            let digital = (put(b + h) - put(b - h)) / (2. * h);
            near(
                v.knock_in_short_put_value,
                put(b) + (1.1 - b) * digital,
                5e-11,
            );
            near(
                v.forward_extra_client_npv,
                df * (1.05 - 1.1) + v.participation_pickup_over_outright_fwd,
                2e-14,
            );
        }
        for (s, pay) in [(0.9, -0.2), (1., -0.1), (1.05, 0.), (1.25, 0.15)] {
            near(
                extra(s, 1., 0., 0.).forward_extra_client_npv,
                pay * df,
                1e-15,
            );
        }
        near(
            extra(1.05, 1.1, 0.15, 0.).participation_pickup_over_outright_fwd,
            0.,
            0.,
        );
    }
    #[test]
    fn collateralized_foreign_fixed_leg_balances_the_par_domestic_floater() {
        type D = Dual2<2>;
        let c = D::from_value;
        let price = |b: D, coupon| {
            evaluate_fujii_shimada_takahashi_collateralized_xccs_curve_discount(
                &FujiiShimadaTakahashiXccsSpec {
                    spot_fx_s0: c(0.008),
                    domestic_ois_rate_rd: D::variable(0.055, 0),
                    foreign_ois_rate_rf: c(0.02),
                    xccy_collateral_basis_spread_b: b,
                    foreign_swap_coupon_cf: D::variable(coupon, 1),
                    foreign_rate_volatility_sigma_f: c(0.),
                    fx_volatility_sigma_fx: c(0.11),
                    foreign_fx_correlation_rho: c(0.35),
                    maturity_years_t: c(4.),
                },
            )
        };
        let r = price(c(0.), 0.02_f64.exp_m1());
        let v = r.collateralized_xccs_present_value;
        near(v.val, 0., 2e-18);
        near(v.d1[0], 0., 0.);
        near(v.d2[0][1], 0., 0.);
        near(
            v.d1[1],
            (1..=4).map(|i| 0.008 * (-0.02_f64 * i as f64).exp()).sum(),
            1e-15,
        );
        near(
            r.csa_implied_fx_forward.d1[0],
            4. * r.csa_implied_fx_forward.val,
            1e-15,
        );
        let tiny = price(c(1e-20), 0.);
        near(
            tiny.collateral_basis_discount_wedge.val / 1e-20,
            -4. * (-0.08_f64).exp(),
            1e-14,
        );
    }
}

mod target_cashflows {
    use ql_ad::{Dual2, Real};
    use ql_fx::{
        FxAccumulatorSpec, FxTarfCapConvention, FxTarfSpec, WystupFxStructuredProductSpec,
        WystupPivotTarfCorridorSpec, evaluate_wystup_pivot_tarf_and_corridor_strip as pivot,
        price_fx_accumulator_mc_ad, try_evaluate_wystup_fx_accumulator_and_dcd,
        try_price_fx_tarf_mc_ad,
    };

    fn close(x: f64, want: f64, tol: f64) {
        assert!((x - want).abs() <= tol, "{x} vs {want} (tol {tol})");
    }

    fn accumulator() -> FxAccumulatorSpec {
        FxAccumulatorSpec {
            base_notional_per_fixing: 1.,
            spot: 1.125,
            strike: 1.,
            knockout_barrier: 1.125,
            r_dom: 0.,
            r_for: 0.,
            vol: 0.,
            fixing_times: vec![0., 1.],
            guaranteed_fixings: 0,
            downside_gearing: 2.,
            is_accumulator: true,
            smoothing_eps: 0.,
        }
    }

    #[test]
    fn inclusive_touch_stops_only_unguaranteed_fixings_on_both_sides() {
        let mut s = accumulator();
        for (buy, k, cash) in [
            (true, 1., 0.125),
            (true, 1.25, -0.25),
            (false, 1., -0.25),
            (false, 1.25, 0.125),
        ] {
            s.is_accumulator = buy;
            s.strike = k;
            for n in 0..=2 {
                s.guaranteed_fixings = n;
                let r = price_fx_accumulator_mc_ad(&s, 1, 7);
                assert_eq!(r.expected_active_fixings, n as f64);
                close(r.npv, n as f64 * cash, 1e-14);
                close(r.no_knockout_strip_npv, 2. * cash, 1e-14);
            }
        }
        // The second spot is back below the upper barrier after a touch today.
        let mut s = accumulator();
        s.r_dom = -0.2;
        s.guaranteed_fixings = 1;
        let r = price_fx_accumulator_mc_ad(&s, 3, 7);
        close(r.npv, 0.125, 1e-14);
        assert_eq!(r.expected_active_fixings, 1.);
    }

    #[test]
    fn accumulator_respects_path_count_time_and_smoothing_width() {
        let mut s = accumulator();
        s.guaranteed_fixings = 1;
        s.strike = s.spot;
        s.vol = 0.15;
        let rng = ql_mc::PhiloxRng::new(7);
        for t in [1., 1e-14] {
            s.fixing_times = vec![t];
            for paths in [1, 3, 7] {
                let exact = (0..paths)
                    .map(|p| {
                        let sign = if p % 2 == 0 { 1. } else { -1. };
                        let z = sign * rng.normal4((p / 2) as u64, 0)[0];
                        let w = s.vol * t.sqrt();
                        let gap = s.spot * (w * (z - w * 0.5)).exp_m1();
                        gap.max(0.) + 2. * gap.min(0.)
                    })
                    .sum::<f64>()
                    / paths as f64;
                close(price_fx_accumulator_mc_ad(&s, paths, 7).npv, exact, 5e-16);
            }
        }
        s.vol = 0.;
        s.guaranteed_fixings = 0;
        s.knockout_barrier = s.spot + 1e-8;
        s.smoothing_eps = 1e-9;
        let gap = s.knockout_barrier - s.spot;
        let p = 0.5 * (1. + gap / gap.hypot(s.smoothing_eps));
        let r = price_fx_accumulator_mc_ad(&s, 1, 7);
        close(r.expected_active_fixings, p, 1e-15);
        close(r.npv, -0.5 * s.smoothing_eps * p, 1e-24);
    }

    #[test]
    fn tarf_path_mean_and_tiny_carry_remain_in_scale() {
        let mut s = FxTarfSpec {
            notional: 1e308,
            spot: 2.,
            strike: 1.,
            r_dom: 0.,
            r_for: 0.,
            vol: 0.,
            fixing_times: vec![1.],
            target_profit: 2.,
            downside_leverage: 1.,
            is_exporter_call: true,
            cap_convention: FxTarfCapConvention::ExactCap,
            smoothing_eps: 0.,
        };
        let r = try_price_fx_tarf_mc_ad(&s, 7, 7).unwrap();
        close(r.npv / 1e308, 1., 1e-15);
        s.notional = 1.;
        s.spot = s.strike;
        s.r_dom = 1e-19;
        s.fixing_times = vec![1., 2., 3.];
        let r = try_price_fx_tarf_mc_ad(&s, 3, 7).unwrap();
        close(r.npv, 6e-19, 2e-33);
        let mut a = accumulator();
        a.r_dom = -1e-19;
        a.fixing_times = vec![1., 2., 3.];
        assert_eq!(
            price_fx_accumulator_mc_ad(&a, 1, 7).expected_active_fixings,
            3.
        );
    }

    #[test]
    fn fair_strike_reprices_after_a_change_of_quote_units() {
        let mut s = WystupFxStructuredProductSpec {
            spot: 1.1,
            accumulator_strike: 1.05,
            knockout_barrier: 1.5,
            downside_gearing: 2.,
            domestic_rate: 0.04,
            foreign_rate: 0.02,
            volatility: 0.18,
            fixing_times: vec![0.5, 1.],
            guaranteed_fixings: 1,
            dcd_conversion_strike: 1.1,
            dcd_tenor: 1e-18,
        };
        let eval = |s: &_| try_evaluate_wystup_fx_accumulator_and_dcd(s).unwrap();
        let k = eval(&s).fair_zero_cost_accumulator_strike;
        for scale in [1e-170, 1e170] {
            s.spot = 1.1 * scale;
            s.accumulator_strike = k * scale;
            s.knockout_barrier = 1.5 * scale;
            s.dcd_conversion_strike = s.spot;
            let r = eval(&s);
            close(r.fair_zero_cost_accumulator_strike / scale, k, 1e-12);
            close(r.total_accumulator_npv / scale, 0., 1e-12);
            let prem = r.dcd_yield_pickup_bps
                * 1e-4
                * s.dcd_tenor
                * (-s.domestic_rate * s.dcd_tenor).exp();
            close(prem, r.dcd_embedded_put_premium_pct, 1e-24);
        }
    }

    fn contract<T: Real>(spot: T, times: &[f64]) -> WystupPivotTarfCorridorSpec<T> {
        let c = T::from_f64;
        WystupPivotTarfCorridorSpec {
            spot,
            strike_low: c(1.),
            strike_pivot: c(1.1),
            strike_high: c(1.2),
            downside_gearing: c(1.2),
            upside_gearing: c(1.1),
            target_redemption_cap: c(0.09),
            domestic_rate: c(0.),
            foreign_rate: c(0.),
            volatility: c(0.125),
            fixing_times: times.iter().copied().map(c).collect(),
        }
    }

    #[test]
    fn pivot_pays_both_corridor_branches_and_both_loss_tails() {
        let mut s = contract(1., &[0., 0.5, 1., 1.5]);
        s.volatility = 0.;
        s.strike_pivot = 1.125;
        s.strike_high = 1.375;
        s.upside_gearing = 2.;
        s.downside_gearing = 1.5;
        s.target_redemption_cap = 0.25;
        for (spot, cash, n) in [
            (0.875, -0.1875, 4),
            (1., 0., 4),
            (1.0625, 0.125, 2),
            (1.125f64.next_down(), 0.25 - 2. * f64::EPSILON, 2),
            (1.125, 0.5, 1),
            (1.125f64.next_up(), 0.5 - 2. * f64::EPSILON, 1),
            (1.3125, 0.125, 2),
            (1.375, 0., 4),
            (1.5, -0.1875, 4),
        ] {
            s.spot = spot;
            let r = pivot(&s);
            let client = (4. * cash).min(s.target_redemption_cap);
            assert_eq!(r.pivot_tarf_client_npv, client);
            assert_eq!(r.unbarriered_pivot_strip_npv, 4. * cash);
            assert_eq!(r.target_knockout_giveup_value, 4. * cash - client);
            assert_eq!(r.single_fixing_expected_pivot_gain, cash.max(0.));
            assert_eq!(r.single_fixing_expected_tail_loss, (-cash).max(0.));
            assert_eq!(
                r.corridor_in_range_probabilities,
                vec![f64::from(cash > 0.); 4]
            );
            assert_eq!(r.fixing_survival_probabilities.len(), 4);
            for (i, &p) in r.fixing_survival_probabilities.iter().enumerate() {
                assert_eq!(p, f64::from(i < n));
            }
        }
        // The target can protect the client from subsequent losses.
        s.spot = 1.0625;
        s.fixing_times = vec![0., 1.];
        s.foreign_rate = std::f64::consts::LN_2;
        s.target_redemption_cap = 0.125;
        let r = pivot(&s);
        close(
            r.target_knockout_giveup_value,
            1.5 * (s.spot * 0.5 - 1.),
            1e-14,
        );

        s.target_redemption_cap = 0.;
        let r = pivot(&s);
        assert_eq!(r.expected_active_fixings, 0.);
        assert_eq!(r.pivot_tarf_client_npv, 0.);
    }

    #[test]
    fn repeated_pivot_dates_share_a_single_lognormal_draw() {
        // Integrate min(4*gain,cap) - 4*loss in spot, with survival at
        // fixing j+1 equal to the probability of j*gain < cap.
        let r = pivot(&contract(1.123, &[1.; 4]));
        close(r.pivot_tarf_client_npv, -0.14826834254013627, 3e-15);
        close(r.unbarriered_pivot_strip_npv, -0.07008437117804903, 3e-15);
        close(r.expected_active_fixings, 3.163463010688127, 3e-15);
        for p in r.corridor_in_range_probabilities {
            close(p, 0.5300496868707902, 1e-15);
        }
    }

    #[test]
    fn almost_deterministic_pivot_redeems_only_on_the_fourth_gain() {
        let mut s = contract(1.1056, &[0.25, 0.5, 0.75, 1., 1.25]);
        s.volatility = 1e-10;
        s.strike_pivot = 1.55;
        s.strike_high = 1.66;
        s.upside_gearing = 1.;
        s.target_redemption_cap = 0.33;
        let r = pivot(&s);
        close(r.pivot_tarf_client_npv, 0.33, 1e-14);
        close(r.expected_active_fixings, 4., 1e-14);
        close(r.fixing_survival_probabilities[3], 1., 1e-14);

        s.fixing_times.truncate(3);
        let r = pivot(&s);
        close(r.pivot_tarf_client_npv, 3. * 0.1056, 1e-14);
    }

    #[test]
    fn pivot_two_fixings_match_conditional_price_and_spot_score_derivatives() {
        // Integrate the second capped gain and both tails conditionally
        // on S1. Weight by 1, z/(S*w) and ((z*z-1)/w²-z/w)/S² where
        // z is the first shock and w its log standard deviation.
        let x = Dual2::<1>::variable(1.123, 0);
        let r = pivot(&contract(x, &[0.5, 1.]));
        let p = r.pivot_tarf_client_npv;
        close(p.val, -0.012059513658435864, 1e-8);
        close(p.d1[0], -0.4465832334907416, 2e-7);
        close(p.d2[0][0], -14.34109513288146, 1e-5);
        close(
            r.fixing_survival_probabilities[1].val,
            0.854308275632702,
            1e-8,
        );
    }
}
