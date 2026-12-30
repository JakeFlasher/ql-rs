use ql_ad::{Dual2, Jet1, Real};
use ql_commodities::*;
use ql_instruments::OptionType::{Call, Put};

#[test]
fn lognormal_lower_bound_matches_caldana_fusai_table_one() {
    // The paper quotes spots with 5% yields at a 10% rate. The report
    // accepts forwards and returns undiscounted values for a one-year call.
    let f = 100. * 0.05_f64.exp();
    let g = 96. * 0.05_f64.exp();
    for (k, expected) in [
        (0., 8.513225),
        (0.4, 8.312461),
        (2., 7.542322),
        (4., 6.653058),
    ] {
        let r = evaluate_caldana_fusai_characteristic_function_spread_option(
            &CaldanaFusaiSpreadOptionSpec {
                forward_price_leg_one: f,
                forward_price_leg_two: g,
                spread_strike_price: k,
                volatility_leg_one: 0.2,
                volatility_leg_two: 0.1,
                cross_leg_correlation: 0.5,
            },
        );
        assert!(
            (r.caldana_fusai_lower_bound_call * (-0.1_f64).exp() - expected).abs() <= 5.1e-7,
            "{r:?}"
        );
        assert_eq!(r.characteristic_function_convexity_correction, 0.);
        assert_eq!(
            r.kirk_approximation_call,
            kirk_spread_option(f, g, k, 0.2, 0.1, 0.5, 0., 1., Call)
        );
    }
}

#[test]
fn spread_prices_respect_forward_parity_and_feasible_exercise_rules() {
    // Independent integration conditions on the first log return and
    // prices a put on the second leg at the remaining strike.
    for (f, g, k, v, w, rho, exact) in [
        (95., 84., 8., 0.29, 0.26, 0.5, 11.524_107_147_794_522),
        (1., 1., 1., 0.5, 3., 0., 0.165_547_194_759_497_13),
        (100., 100., -35., 0.3, 0.2, 0.8, 35.060_961_492_956_545),
        (1., 1., 0.25, 2., 0.3, -0.98, 0.704_026_335_206_305_3),
        (100., 100., 1., 0.3, 0.3, 1., 0.),
        (100., 100., 0., 0.3, 0.3, 1., 0.),
        (100., 100., -1., 0.3, 0.3, 1., 1.),
        (105., 95., 10., 0., 0., 0., 0.),
        (0.5, 0.25, 0.125, 0.001, 0.001, 0.1, 0.125),
    ] {
        let price = |f, g, k, v, w| {
            evaluate_alexander_venkatramanan_compound_exchange_spread(
                &AlexanderVenkatramananSpreadSpec {
                    forward_asset1: f,
                    forward_asset2: g,
                    spread_strike: k,
                    volatility_asset1: v,
                    volatility_asset2: w,
                    correlation: rho,
                    risk_free_rate: 0.,
                    maturity_years: 1.,
                },
            )
        };
        let report = price(f, g, k, v, w);
        let call = report.spread_call_price;
        let put = price(g, f, -k, w, v).spread_call_price;
        let lower = evaluate_caldana_fusai_characteristic_function_spread_option(
            &CaldanaFusaiSpreadOptionSpec {
                forward_price_leg_one: f,
                forward_price_leg_two: g,
                spread_strike_price: k,
                volatility_leg_one: v,
                volatility_leg_two: w,
                cross_leg_correlation: rho,
            },
        )
        .caldana_fusai_lower_bound_call;
        let gap: f64 = f - g - k;
        assert!(
            lower >= gap.max(0.) && lower <= exact + 1e-11,
            "{lower} vs {exact}"
        );
        assert!((call - exact).abs() < 2e-11, "{report:?} vs {exact}");
        assert!((call - put - gap).abs() < 2e-11, "{call} {put} {gap}");
        if v == w && rho == 1. {
            assert_eq!(report.margrabe_exchange_volatility, 0.);
        }
    }
}

#[test]
fn active_expiry_prices_the_two_asset_law_in_option_time() {
    let c = Dual2::<1>::from_value;
    let r = evaluate_alexander_venkatramanan_compound_exchange_spread(
        &AlexanderVenkatramananSpreadSpec {
            forward_asset1: c(100.),
            forward_asset2: c(100.),
            spread_strike: c(0.),
            volatility_asset1: c(0.2),
            volatility_asset2: c(0.3),
            correlation: c(0.75),
            risk_free_rate: c(0.),
            maturity_years: Dual2::variable(1., 0),
        },
    );
    let pv = r.spread_call_price;
    // Margrabe at the money. The spread deviation is 20%.
    let vega_t = 10. * 0.1_f64.norm_pdf();
    assert!((pv.d1[0] - vega_t).abs() < 1e-13, "{pv:?}");
    assert!((pv.d2[0][0] + 0.505 * vega_t).abs() < 1e-13);
}

#[test]
fn lognormal_benchmark_prices_the_quoted_scale_and_signed_strike() {
    let df = (-0.04_f64).exp();
    for (f, g, k, v, w, rho, exact) in [
        (105., 95., 8., 0.28, 0.22, 0.65, 9.890_194_925_880_446),
        (100., 100., -35., 0.3, 0.2, 0.8, 35.060_961_492_956_545),
        (0.5, 0.25, 0.125, 0.001, 0.001, 0.1, 0.125),
        (100., 100., 0., 0.3, 0.3, 1., 0.),
        (105., 95., 10., 0., 0., 0., 0.),
    ] {
        let report = evaluate_dempster_hong_spread_option_fast_fourier_transform(
            &DempsterHongSpreadOptionFftSpec {
                forward_price_leg1: f,
                forward_price_leg2: g,
                spread_strike: k,
                volatility_leg1: v,
                volatility_leg2: w,
                leg_correlation: rho,
            },
        );
        let kirk = kirk_spread_option(f, g, k, v, w, rho, 0.04, 1., Call);
        assert_eq!(report.kirk_baseline_price, kirk);
        assert!(
            (report.dempster_hong_fft_spread_price - df * exact).abs() < 2e-11,
            "{report:?}"
        );
        assert_eq!(
            report.fourier_contour_curvature_correction,
            report.dempster_hong_fft_spread_price - kirk
        );
    }
}

#[test]
fn spread_quotes_scale_the_benchmark_and_kirk_with_their_forward_risk() {
    let c = Dual2::<1>::from_value;
    for sign in [1., -1.] {
        let report = |unit| {
            evaluate_dempster_hong_spread_option_fast_fourier_transform(
                &DempsterHongSpreadOptionFftSpec {
                    forward_price_leg1: Dual2::variable(1., 0) * unit,
                    forward_price_leg2: c(unit),
                    spread_strike: c(unit * sign),
                    volatility_leg1: c(2.),
                    volatility_leg2: c(2.),
                    leg_correlation: c(0.),
                },
            )
        };
        let unit = 1e308;
        let p = report(unit);
        let r = report(1.);
        assert_eq!(
            p.effective_strip_volatility.into_parts(),
            r.effective_strip_volatility.into_parts()
        );
        for (x, y) in [
            (
                p.dempster_hong_fft_spread_price,
                r.dempster_hong_fft_spread_price,
            ),
            (p.kirk_baseline_price, r.kirk_baseline_price),
        ] {
            assert!((x.val / unit - y.val).abs() < 1e-13, "{x:?} vs {y:?}");
            assert!((x.d1[0] / unit - y.d1[0]).abs() < 1e-13);
            assert!((x.d2[0][0] / unit - y.d2[0][0]).abs() < 1e-13);
        }
    }
    // At rank loss the tiny cash strike is the whole premium.
    let p = evaluate_dempster_hong_spread_option_fast_fourier_transform(
        &DempsterHongSpreadOptionFftSpec {
            forward_price_leg1: 1e308,
            forward_price_leg2: 1e308,
            spread_strike: -1e-280,
            volatility_leg1: 0.3,
            volatility_leg2: 0.3,
            leg_correlation: 1.,
        },
    );
    assert!((p.dempster_hong_fft_spread_price / 1e-280 - (-0.04_f64).exp()).abs() < 1e-13);
}

#[test]
fn one_active_zero_volatility_has_a_finite_joint_lognormal_limit() {
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let zero = Jet1::variable(Jet1::variable(Dual2::variable(0., 0)));
    let price = evaluate_dempster_hong_spread_option_fast_fourier_transform(
        &DempsterHongSpreadOptionFftSpec {
            forward_price_leg1: c(100.),
            forward_price_leg2: c(90.),
            spread_strike: c(5.),
            volatility_leg1: zero,
            volatility_leg2: c(0.25),
            leg_correlation: c(0.35),
        },
    )
    .dempster_hong_fft_spread_price
        * 0.04_f64.exp();
    // Conditional Black put integrated over the first Gaussian shock.
    let actual = [
        price.v.v.val,
        price.v.v.d1[0],
        price.v.v.d2[0][0],
        price.dv.v.d2[0][0],
        price.dv.dv.d2[0][0],
    ];
    let expected = [
        11.914_746_788_189_86,
        -13.173_105_675_215_23,
        139.747_928_167_676_6,
        595.002_194_290_737_6,
        -2_986.518_615_471_505,
    ];
    for (value, reference) in actual.into_iter().zip(expected) {
        assert!(
            (value / reference - 1.).abs() < 1e-12,
            "{value} vs {reference}"
        );
    }
}

#[test]
fn common_shock_preserves_the_projected_exercise_interval() {
    let c = Dual2::<1>::from_value;
    for g in [100_f64, 1e20] {
        let f = g.next_up();
        let k = f - g;
        // At f = g + K with equal loadings, the two tilted probabilities
        // coincide and the projected exercise threshold is sigma K / (2f).
        let v = Dual2::variable(1., 0);
        let d = v * (0.5 * k / f);
        let expected = d.norm_cdf() - (d - v).norm_cdf();
        for side in [Call, Put] {
            let p = bjerksund_stensland_spread_option(
                c(f),
                c(g),
                c(k),
                v,
                v,
                c(1.),
                c(1.),
                1.,
                1.,
                side,
            )
            .unwrap()
                / k;
            assert!((p.val - expected.val).abs() < 1e-14);
            assert!((p.d1[0] - expected.d1[0]).abs() < 1e-14);
            assert!((p.d2[0][0] - expected.d2[0][0]).abs() < 1e-14);
        }
    }
}

#[test]
fn infeasible_bjerksund_prices_use_the_better_unconditional_rule() {
    let c = Dual2::<1>::from_value;
    for (f, g, k, v, w, rho) in [
        (100., 100., 1., 0.3, 0.3, 1.),
        (100., 100., -1., 0.3, 0.3, 1.),
        (1e20, 1e20, 1., 1., 1., 1.),
        (1e20, 1e20, -1., 1., 1., 1.),
        (1., 1., 1., 0.5, 3., 0.99999),
    ] {
        let f = Dual2::variable(f, 0);
        let price = |side| {
            bjerksund_stensland_spread_option(
                f,
                c(g),
                c(k),
                c(v),
                c(w),
                c(rho),
                c(0.97),
                1.,
                1.,
                side,
            )
            .unwrap()
        };
        let gap = (f - g - k) * 0.97;
        assert_eq!(price(Call).into_parts(), gap.max_val(c(0.)).into_parts());
        assert_eq!(price(Put).into_parts(), (-gap).max_val(c(0.)).into_parts());
    }
    // On the regular branch the signed strike and both derivatives retain parity.
    for k in [-8., 8.] {
        let value = |x, side| {
            bjerksund_stensland_spread_option(
                x,
                c(95.),
                c(k),
                c(0.28),
                c(0.22),
                c(0.65),
                c(0.97),
                1.,
                1.,
                side,
            )
            .unwrap()
        };
        let f = Dual2::variable(105., 0);
        let call = value(f, Call);
        let parity = call - value(f, Put) - (f - 95. - k) * 0.97;
        assert!(parity.val.abs() < 5e-14);
        assert!(parity.d1[0].abs() < 1e-14);
        assert!(parity.d2[0][0].abs() < 1e-14);
        let h = 1e-3;
        let up = value(f + h, Call);
        let down = value(f - h, Call);
        assert!(((up.val - down.val) / (2. * h) - call.d1[0]).abs() < 1e-9);
        assert!(((up.d1[0] - down.d1[0]) / (2. * h) - call.d2[0][0]).abs() < 1e-10);
    }
}

#[test]
fn shimko_integrates_both_loadings_to_the_option_expiry() {
    let c = Dual2::<1>::from_value;
    let mut spec = ShimkoConvenienceSpreadSpec {
        futures_leg1: c(80.),
        futures_leg2: c(90.),
        spread_strike: c(10.),
        spot_vol1: c(0.),
        spot_vol2: c(0.2),
        convenience_vol1: c(0.3),
        convenience_vol2: c(0.),
        convenience_mean_reversion: Dual2::variable(0., 0),
        cross_correlation: c(0.5),
        spot_convenience_correlation: c(-0.2),
        risk_free_rate: c(-0.01),
        option_expiry: c(2.),
        remaining_futures_tenor: c(1.),
    };
    let r = evaluate_shimko_convenience_yield_spread_option(&spec);
    // For kappa=0 the loading is u. Average B(u)^2 and its kappa
    // derivative -u^3 over residual tenors 1..3.
    let v = r.effective_leg1_volatility;
    assert!((v.val.powi(2) - 0.09 * 13. / 3.).abs() < 1e-14, "{v:?}");
    assert!((2. * v.val * v.d1[0] + 0.9).abs() < 1e-13, "{v:?}");
    assert!((r.effective_leg2_volatility.val - 0.2).abs() < 1e-14);
    spec.option_expiry = c(0.);
    assert_eq!(
        evaluate_shimko_convenience_yield_spread_option(&spec)
            .spread_call_option_price
            .val,
        0.
    );
    spec.option_expiry = c(2.);
    spec.spot_vol2 = c(0.);
    spec.convenience_vol1 = c(0.);
    let r = evaluate_shimko_convenience_yield_spread_option(&spec);
    assert_eq!(r.composite_spread_volatility.val, 0.);
    assert_eq!(r.spread_call_option_price.val, 0.);
}

#[test]
fn optimized_projection_satisfies_the_envelope_identity_through_fourth_order() {
    type J = Jet1<Jet1<Dual2<1>>>;
    let c = J::from_f64;
    let var = |x| Jet1::variable(Jet1::variable(Dual2::variable(x, 0)));
    for (f, k, spot) in [
        (var(75.), c(15.), true),
        (c(75.), var(15.), false),
        (c(75.), var(-1.), false),
    ] {
        let r =
            evaluate_carmona_durrleman_spark_spread_lower_bound(&CarmonaDurrlemanSparkSpreadSpec {
                electricity_forward_f_e: f,
                natural_gas_forward_f_g: c(60.),
                heat_rate_mmbtu_per_mwh_h: c(1.),
                variable_om_strike_k_om: k,
                electricity_volatility_sigma_e: c(0.37),
                gas_volatility_sigma_g: c(0.5),
                power_gas_correlation_rho: c(0.35),
                risk_free_rate_r: c(0.),
                maturity_years_t: c(1.),
            });
        let p = r.carmona_durrleman_spark_call_value;
        let slope = if spot {
            r.power_forward_delta
        } else {
            -r.implied_plant_dispatch_probability
        };
        assert!((p.dv.v.d2[0][0] - slope.v.v.d2[0][0]).abs() < 1e-13);
        assert!((p.dv.dv.d2[0][0] - slope.dv.v.d2[0][0]).abs() < 1e-13);
    }
}

#[test]
fn normal_spread_reports_keep_the_zero_reversion_limit_and_its_sensitivity() {
    let c = Dual2::<1>::from_value;
    let k = Dual2::variable(0., 0);
    let mut soy = GirmaPaulsonCrushSpreadSpec {
        meal_futures_price: c(500.),
        oil_futures_price: c(50.),
        soybean_futures_price: c(15.),
        equilibrium_crush_margin: c(2.5),
        crush_mean_reversion_speed: k,
        crush_spread_volatility: c(0.5),
        crush_option_strike: c(1.5),
        maturity_years: c(2.),
    };
    let r = evaluate_girma_paulson_soybean_crush_cointegrated_spread(&soy);
    assert_eq!(r.current_board_crush_margin.val, 1.5);
    assert_eq!(r.expected_terminal_crush_margin.d1, [2.]);
    let sd = r.terminal_crush_std_dev;
    assert!((sd.val - 0.5_f64.sqrt()).abs() < 1e-14);
    assert!((sd.d1[0] + sd.val).abs() < 1e-14);
    assert!((sd.d2[0][0] / sd.val - 5. / 3.).abs() < 1e-14);
    soy.maturity_years = c(0.);
    assert_eq!(
        evaluate_girma_paulson_soybean_crush_cointegrated_spread(&soy)
            .crush_spread_call_value
            .val,
        0.
    );

    let r = evaluate_emery_liu_cointegrated_spark_spread_mean_reversion(
        &EmeryLiuCointegratedSparkSpec {
            electricity_futures_price: c(12.),
            natural_gas_futures_price: c(1.),
            cointegrating_heat_rate: c(2.),
            error_correction_speed: k,
            spark_spread_volatility: c(0.),
        },
    );
    assert_eq!(r.expected_spark_spread_6m.val, 10.);
    assert_eq!(r.expected_spark_spread_6m.d1, [1.]);
    assert_eq!(r.cointegration_variance_dampening.val, 1.);
    assert_eq!(r.cointegration_variance_dampening.d1, [-0.5]);
    assert_eq!(r.cointegrated_spark_call_value.val, 0.);
}

#[test]
fn scarcity_spread_converges_to_zero_for_identical_legs() {
    let quote = |rho| {
        evaluate_pirrong_structural_inventory_skew_spread_option(
            &PirrongStructuralInventorySkewSpreadSpec {
                prompt_futures_f1: 0.5,
                deferred_futures_f2: 0.5,
                spread_strike_k: 0.,
                normalized_inventory_scarcity_z_inv: 1.,
                baseline_prompt_vol_sigma1: 0.2,
                deferred_vol_sigma2: 0.27,
                baseline_correlation_rho0: rho,
                scarcity_decorrelation_sensitivity_psi: 0.,
            },
        )
    };
    let r = quote(1.);
    assert_eq!(r.effective_calendar_spread_volatility, 0.);
    assert_eq!(r.stockout_skewness_spread_premium, 0.);
    assert_eq!(r.pirrong_calendar_spread_call_value, 0.);
    let rho = 1_f64.next_down();
    let expected = 0.135 * ((1. - rho) / std::f64::consts::PI).sqrt();
    assert!((quote(rho).pirrong_calendar_spread_call_value / expected - 1.).abs() < 1e-13);
}

#[test]
fn multi_fuel_dispatch_prices_joint_exercise_in_both_fuel_orders() {
    let solve = |p, g, c, s, t| {
        evaluate_swindle_generation_stack_multi_fuel_spread(&SwindleGenerationStackSpreadSpec {
            power_forward_price: p,
            gas_generation_cost_mwh: g,
            coal_carbon_cost_mwh: c,
            stack_switching_volatility: s,
            maturity_years: t,
        })
    };
    // Conditional on the spark-minus-dark difference, the larger margin
    // has residual width sqrt(3)/2 times its standalone deviation.
    let a = solve(62., 46., 49.5, 18.5, 0.5);
    let b = solve(62., 49.5, 46., 18.5, 0.5);
    for report in [a, b] {
        assert!((report.total_multi_fuel_dispatch_value - 19.901_270_488_844_855).abs() < 1e-12);
        assert!(report.fuel_switching_flexibility_premium >= 0.);
    }
    assert!((a.gas_over_coal_dispatch_probability - 0.605_478_646_640_360_6).abs() < 1e-13);
    assert!(
        (a.gas_over_coal_dispatch_probability + b.gas_over_coal_dispatch_probability - 1.).abs()
            < 1e-14
    );
    // For equal zero-mean margins the expected range is half the sum
    // of the three expected pairwise absolute differences.
    let atm = solve(1., 1., 1., 0.1, 1.);
    assert!((atm.total_multi_fuel_dispatch_value - 0.15 * 0_f64.norm_pdf()).abs() < 1e-14);
    let c = Dual2::<1>::from_value;
    let dispatch =
        evaluate_swindle_generation_stack_multi_fuel_spread(&SwindleGenerationStackSpreadSpec {
            power_forward_price: Dual2::variable(1., 0),
            gas_generation_cost_mwh: c(1.),
            coal_carbon_cost_mwh: c(1.),
            stack_switching_volatility: c(0.1),
            maturity_years: c(1.),
        })
        .total_multi_fuel_dispatch_value;
    // At equal means shutdown and both dispatch choices are equiprobable.
    assert!((dispatch.d1[0] - 2. / 3.).abs() < 1e-14);
    assert!((dispatch.d2[0][0] - 10. * 0_f64.norm_pdf()).abs() < 1e-13);
    assert_eq!(
        solve(0.5, 1., 0.25, 10., 0.).total_multi_fuel_dispatch_value,
        0.25
    );
    assert_eq!(
        solve(0.5, 0.5, 0.5, 0., 1.).total_multi_fuel_dispatch_value,
        0.
    );
    assert!(
        (solve(1e20, 1., 1., 1., 1.).fuel_switching_flexibility_premium - 0_f64.norm_pdf()).abs()
            < 1e-14
    );
}
