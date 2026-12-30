use ql_ad::{Dual, Real};
use ql_curves::{DiscountCurve, FlatForwardCurve};
use ql_inflation::*;
use ql_time::Date;

mod cochrane_zero_yield_regressions {
    use ql_ad::{Dual, Dual2, Real};
    use ql_inflation::{
        CochraneFiscalTheoryPriceLevelSpec, evaluate_cochrane_ftpl_and_maturity_inflation_smoothing,
    };

    fn spec<T: Real>(
        real_zero_yields: Vec<T>,
        primary_real_surpluses: Vec<T>,
        growth: T,
    ) -> CochraneFiscalTheoryPriceLevelSpec<T> {
        CochraneFiscalTheoryPriceLevelSpec {
            debt_maturities_years: vec![T::one()],
            nominal_debt_face_values: vec![T::from_f64(1000.0)],
            nominal_zero_yields: vec![T::from_f64(0.03)],
            real_zero_yields,
            primary_real_surpluses,
            terminal_surplus_growth_rate: growth,
            fiscal_surplus_shock_fraction: T::from_f64(-0.1),
            expected_future_inflation_rise: T::from_f64(0.01),
            inflation_risk_beta: T::zero(),
            inflation_volatility: T::zero(),
            tips_liquidity_spread: T::zero(),
        }
    }

    #[test]
    fn price_level_and_duration_do_not_depend_on_the_unit_of_account() {
        for scale in [1.0, 1e-200] {
            let mut s = spec(vec![0.02], vec![scale], 0.);
            s.nominal_debt_face_values = vec![50. * scale];
            s.nominal_zero_yields = vec![-0.03];
            let got = evaluate_cochrane_ftpl_and_maturity_inflation_smoothing(&s);
            // Real surplus is a level perpetuity worth 50, debt is a one-year zero.
            assert!(
                (got.equilibrium_price_level_p0 - 0.03_f64.exp()).abs() < 1e-15,
                "{got:?}"
            );
            assert_eq!(got.debt_portfolio_duration_years, 1.);
        }
    }

    #[test]
    fn small_fiscal_shocks_preserve_long_and_short_responses_and_risk() {
        type J = Dual2<1>;
        for (shock, rise, absorbed) in [(-2e-18, 1e-18, 0.5), (-0.1, 1e-19, 1e-18)] {
            let mut s = spec(vec![J::from_value(0.02)], vec![J::one()], J::zero());
            s.fiscal_surplus_shock_fraction = J::from_value(shock);
            s.expected_future_inflation_rise = J::variable(rise, 0);
            let got = evaluate_cochrane_ftpl_and_maturity_inflation_smoothing(&s);
            let short = got.short_debt_immediate_inflation_jump;
            let long = got.long_debt_smoothed_inflation_jump;
            let ratio = got.maturity_structure_shock_absorption_ratio;
            assert!(
                (short.val / (-shock) * (1. + shock) - 1.).abs() < 1e-15,
                "{short:?}"
            );
            assert!(
                (long.val / (-rise - shock) * (1. + shock) - 1.).abs() < 1e-15,
                "{long:?}"
            );
            assert!((ratio.val / absorbed - 1.).abs() < 1e-15, "{ratio:?}");
            assert!((ratio.d1[0] * shock + 1.).abs() < 1e-15);
            assert!((ratio.d2[0][0] * shock - 1.).abs() < 1e-15);
        }
    }

    #[test]
    fn nonflat_zero_yield_pv_and_analytic_pillar_derivatives() {
        let r0: f64 = 0.01;
        let r1: f64 = 0.02;
        let scalar = evaluate_cochrane_ftpl_and_maturity_inflation_smoothing(&spec(
            vec![r0, r1],
            vec![100.0; 2],
            0.0,
        ))
        .real_surplus_present_value;
        let first = evaluate_cochrane_ftpl_and_maturity_inflation_smoothing(&spec(
            vec![Dual::<2>::variable(r0, 0), Dual::variable(r1, 1)],
            vec![Dual::from_value(100.0); 2],
            Dual::from_value(0.0),
        ))
        .real_surplus_present_value;
        let second = evaluate_cochrane_ftpl_and_maturity_inflation_smoothing(&spec(
            vec![Dual2::<2>::variable(r0, 0), Dual2::variable(r1, 1)],
            vec![Dual2::from_value(100.0); 2],
            Dual2::from_value(0.0),
        ))
        .real_surplus_present_value;
        let expected = 100.0 / 1.01 + 100.0 / 1.02_f64.powi(2) + 100.0 / (0.02 * 1.02_f64.powi(2));
        for pv in [scalar, first.val, second.val] {
            assert!((pv - expected).abs() < 1e-11, "{pv:.17} vs {expected:.17}");
            assert!((pv - 5000.970685303824).abs() < 1e-11);
        }

        // The last surplus plus terminal value simplifies to 100 * (1/r1 - 1/(1+r1)).
        let gradient = [
            -100.0 / (1.0 + r0).powi(2),
            -100.0 / r1.powi(2) + 100.0 / (1.0 + r1).powi(2),
        ];
        let diagonal = [
            200.0 / (1.0 + r0).powi(3),
            200.0 / r1.powi(3) - 200.0 / (1.0 + r1).powi(3),
        ];
        for i in 0..2 {
            assert!((first.d[i] - gradient[i]).abs() < 2e-14 * gradient[i].abs());
            assert!((second.d1[i] - gradient[i]).abs() < 2e-14 * gradient[i].abs());
            assert!((second.d2[i][i] - diagonal[i]).abs() < 2e-14 * diagonal[i].abs());
        }
        assert_eq!(second.d2[0][1], 0.0);
        assert_eq!(second.d2[1][0], 0.0);
    }

    #[test]
    fn integer_discount_powers_cover_horizons_negative_bases_and_missing_yields() {
        for h in [0, 1, 2, 3, 7, 8, 9, 16, 31] {
            for (initial_rate, growth, quoted) in
                [(0.03, 0.01, h), (-2.25, -3.0, h), (0.03, 0.0, 1)]
            {
                let rates: Vec<f64> = (0..quoted)
                    .map(|i| initial_rate + 0.002 * i as f64)
                    .collect();
                let surpluses: Vec<_> = (0..h).map(|i| 100.0 + i as f64).collect();
                let mut expected = 0.0;
                for (i, &surplus) in surpluses.iter().enumerate() {
                    let rate = rates.get(i).copied().unwrap_or(0.0);
                    expected += surplus / (1.0 + rate).powi((i + 1) as i32);
                }
                if h > 0 {
                    let rate = rates.get(h - 1).copied().unwrap_or(0.0);
                    expected += surpluses[h - 1] * (1.0 + growth)
                        / ((rate - growth).max(1e-4) * (1.0 + rate).powi(h as i32));
                }
                let got = evaluate_cochrane_ftpl_and_maturity_inflation_smoothing(&spec(
                    rates, surpluses, growth,
                ))
                .real_surplus_present_value;
                assert!(
                    (got - expected).abs() < 1e-13 * expected.abs().max(1.0),
                    "h={h}, initial_rate={initial_rate}, quoted={quoted}: {got} vs {expected}"
                );
            }
        }
    }
}

fn setup() -> (
    Date,
    DiscountCurve<f64>,
    MultiplicativeSeasonality,
    Vec<(f64, f64)>,
) {
    let base = Date::from_ymd(2024, 1, 1).unwrap();
    let times = vec![1.0, 2.0, 5.0, 10.0];
    let discount = DiscountCurve::new(
        base,
        times.clone(),
        times.iter().map(|t| (-0.02 * t).exp()).collect(),
    );
    let mut factors = [1.0; 12];
    for (i, f) in factors.iter_mut().enumerate().take(11) {
        *f = 1.0 + 0.005 * ((i as f64) - 5.0) / 5.0;
    }
    factors[11] = 1.0 / factors[..11].iter().product::<f64>();
    let seasonality = MultiplicativeSeasonality::new(factors).unwrap();
    let quotes = vec![(1.0, 0.02), (2.0, 0.022), (5.0, 0.025), (10.0, 0.027)];
    (base, discount, seasonality, quotes)
}

#[test]
fn zciis_bootstrap_seasonality_and_daily_cpi_interpolation() {
    let (base, discount, seasonality, quotes) = setup();
    let calibrated = CalibratedInflationCurve::bootstrap_with_seasonality(
        base,
        100.0,
        discount.clone(),
        &quotes,
        Some(seasonality),
    )
    .unwrap();
    for &(t, k) in &quotes {
        let swap = ZeroCouponInflationSwap {
            notional: 1.0,
            fixed_rate: k,
            maturity_years: t,
            target_month: None,
            pay_fixed: true,
        };
        assert!(swap.npv(&discount, &calibrated.curve).abs() < 1e-12);
        assert!((swap.fair_rate(&calibrated.curve) - k).abs() < 1e-12);
    }
    let jan = calibrated.curve.forward_cpi(5.0, Some(1));
    let jul = calibrated.curve.forward_cpi(5.0, Some(7));
    let ratio = jul / jan;
    assert!(
        (ratio.val() - seasonality.factor_for_month(7) / seasonality.factor_for_month(1)).abs()
            < 1e-12
    );
    let x = ZeroInflationCurve::<f64>::interpolated_cpi(100.0, 102.0, 16, 30);
    assert!((x - 101.0).abs() < 1e-12);
}

#[test]
fn ift_inflation_delta_matches_rebootstrap_fd() {
    let (base, discount, seasonality, quotes) = setup();
    let calibrated = CalibratedInflationCurve::bootstrap_with_seasonality(
        base,
        100.0,
        discount.clone(),
        &quotes,
        Some(seasonality),
    )
    .unwrap();
    let (value, delta) = calibrated.value_and_par_inflation_delta(|curve| {
        let d = discount.to_ad_curve(
            &discount
                .discounts
                .iter()
                .map(|&x| ql_ad::TapeVar::from_f64(x))
                .collect::<Vec<_>>(),
        );
        let z = ZeroCouponInflationSwap {
            notional: 1_000_000.0,
            fixed_rate: 0.021,
            maturity_years: 4.0,
            target_month: Some(9),
            pay_fixed: true,
        };
        let y = YearOnYearInflationSwap {
            notional: 1_000_000.0,
            fixed_rate: 0.024,
            maturity_years: 5,
            pay_fixed: true,
        };
        z.npv(&d, curve) + y.npv(&d, curve)
    });
    assert_eq!(delta.len(), quotes.len());
    assert!(value.abs() < 1e9);
    let h = 1e-6;
    for j in 0..quotes.len() {
        let mut up = quotes.clone();
        let mut dn = quotes.clone();
        up[j].1 += h;
        dn[j].1 -= h;
        let cp = CalibratedInflationCurve::bootstrap_with_seasonality(
            base,
            100.0,
            discount.clone(),
            &up,
            Some(seasonality),
        )
        .unwrap();
        let cm = CalibratedInflationCurve::bootstrap_with_seasonality(
            base,
            100.0,
            discount.clone(),
            &dn,
            Some(seasonality),
        )
        .unwrap();
        let z = ZeroCouponInflationSwap {
            notional: 1_000_000.0,
            fixed_rate: 0.021,
            maturity_years: 4.0,
            target_month: Some(9),
            pay_fixed: true,
        };
        let y = YearOnYearInflationSwap {
            notional: 1_000_000.0,
            fixed_rate: 0.024,
            maturity_years: 5,
            pay_fixed: true,
        };
        let vp = z.npv(&discount, &cp.curve) + y.npv(&discount, &cp.curve);
        let vm = z.npv(&discount, &cm.curve) + y.npv(&discount, &cm.curve);
        let fd = (vp - vm) / (2.0 * h);
        assert!((delta[j] - fd).abs() < 1e-6 * fd.abs().max(1.0), "j={j}");
    }
}

#[test]
fn legacy_flat_curve_constructor_remains_valid() {
    let d = Date::from_ymd(2024, 1, 1).unwrap();
    let c = ZeroInflationCurve::new(d, 100.0, vec![1.0, 5.0], vec![0.02, 0.025], None);
    let dc = FlatForwardCurve::new(d, 0.02);
    let z = ZeroCouponInflationSwap {
        notional: 1e6,
        fixed_rate: 0.02,
        maturity_years: 1.,
        target_month: None,
        pay_fixed: true,
    };
    let _ = z.npv(&dc, &c);
}

#[test]
fn yoy_inflation_cap_floor_collar_parity_and_dual_greeks() {
    let base = Date::from_ymd(2024, 1, 1).unwrap();
    let discount = FlatForwardCurve::new(base, 0.02);
    let inflation = ZeroInflationCurve::new(
        base,
        100.0,
        vec![1.0, 2.0, 3.0],
        vec![0.025, 0.027, 0.029],
        None,
    );
    let maturity = 3;
    let strike = 0.02;
    let common = |kind| YoYInflationCapFloor {
        notional: 1_000_000.0,
        maturity_years: maturity,
        cap_rate: Some(strike),
        floor_rate: Some(strike),
        gearing: 1.0,
        spread: 0.0,
        cap_floor_type: kind,
    };
    let yoy = YearOnYearInflationSwap {
        notional: 1_000_000.0,
        fixed_rate: strike,
        maturity_years: maturity,
        pay_fixed: true,
    };
    for model in [
        YoYOptionletModel::Black,
        YoYOptionletModel::UnitDisplacedBlack,
        YoYOptionletModel::Bachelier,
    ] {
        let cap = price_yoy_inflation_capfloor(
            &common(YoYInflationCapFloorType::Cap),
            &discount,
            &inflation,
            0.10,
            model,
        );
        let floor = price_yoy_inflation_capfloor(
            &common(YoYInflationCapFloorType::Floor),
            &discount,
            &inflation,
            0.10,
            model,
        );
        let swap = yoy.npv(&discount, &inflation);
        assert!((cap - floor - swap).abs() < 1e-10, "model {model:?}");

        let collar = YoYInflationCapFloor {
            cap_rate: Some(0.035),
            floor_rate: Some(0.015),
            cap_floor_type: YoYInflationCapFloorType::Collar,
            ..common(YoYInflationCapFloorType::Collar)
        };
        let cap_hi = YoYInflationCapFloor {
            cap_rate: Some(0.035),
            cap_floor_type: YoYInflationCapFloorType::Cap,
            ..common(YoYInflationCapFloorType::Cap)
        };
        let floor_lo = YoYInflationCapFloor {
            floor_rate: Some(0.015),
            cap_floor_type: YoYInflationCapFloorType::Floor,
            ..common(YoYInflationCapFloorType::Floor)
        };
        let collar_value =
            price_yoy_inflation_capfloor(&collar, &discount, &inflation, 0.10, model);
        let decomposition =
            price_yoy_inflation_capfloor(&cap_hi, &discount, &inflation, 0.10, model)
                - price_yoy_inflation_capfloor(&floor_lo, &discount, &inflation, 0.10, model);
        assert!((collar_value - decomposition).abs() < 1e-10);
    }

    let ad_inflation = ZeroInflationCurve::new(
        base,
        100.0,
        vec![1.0, 2.0, 3.0],
        vec![
            Dual::<3>::variable(0.025, 1),
            Dual::<3>::variable(0.027, 2),
            Dual::from_value(0.029),
        ],
        None,
    );
    let ad_discount = FlatForwardCurve::new(base, Dual::<3>::from_value(0.02));
    let ad_instrument = YoYInflationCapFloor {
        notional: Dual::from_value(1.0),
        maturity_years: maturity,
        cap_rate: Some(Dual::from_value(strike)),
        floor_rate: Some(Dual::from_value(strike)),
        gearing: Dual::from_value(1.0),
        spread: Dual::from_value(0.0),
        cap_floor_type: YoYInflationCapFloorType::Cap,
    };
    let ad_value = price_yoy_inflation_capfloor(
        &ad_instrument,
        &ad_discount,
        &ad_inflation,
        Dual::<3>::variable(0.10, 0),
        YoYOptionletModel::Bachelier,
    );
    let h = 1e-6;
    let unit = |kind| YoYInflationCapFloor {
        notional: 1.0,
        maturity_years: maturity,
        cap_rate: Some(strike),
        floor_rate: Some(strike),
        gearing: 1.0,
        spread: 0.0,
        cap_floor_type: kind,
    };
    for lane in 0..3 {
        let mut up = inflation.clone();
        let mut down = inflation.clone();
        let mut vol_up = 0.10;
        let mut vol_down = 0.10;
        if lane == 0 {
            vol_up += h;
            vol_down -= h;
        } else {
            up.zero_rates[lane - 1] += h;
            down.zero_rates[lane - 1] -= h;
        }
        let up_value = price_yoy_inflation_capfloor(
            &unit(YoYInflationCapFloorType::Cap),
            &discount,
            &up,
            vol_up,
            YoYOptionletModel::Bachelier,
        );
        let down_value = price_yoy_inflation_capfloor(
            &unit(YoYInflationCapFloorType::Cap),
            &discount,
            &down,
            vol_down,
            YoYOptionletModel::Bachelier,
        );
        let fd = (up_value - down_value) / (2.0 * h);
        assert!(
            (ad_value.d[lane] - fd).abs() < 1e-8,
            "lane {lane}: {} vs {fd}",
            ad_value.d[lane]
        );
    }
}

#[test]
fn jy_cap_floor_limits_preserve_cash_and_spread_risk() {
    let d = Dual::<1>::from_value;
    let discount = FlatForwardCurve::new(Date::EPOCH, d(0.));
    let inflation = ZeroInflationCurve::new(Date::EPOCH, 100., vec![1.], vec![d(0.)], None);
    let mut params = JarrowYildirimParams {
        a_nom: d(0.1),
        a_real: d(0.1),
        sigma_nom: d(0.),
        sigma_real: d(0.),
        sigma_cpi: d(0.),
        rho_nom_real: d(0.),
        rho_nom_cpi: d(0.),
        rho_real_cpi: d(0.),
    };
    for sigma in [0., 1e-10] {
        params.sigma_cpi = d(sigma);
        let prices = [true, false].map(|is_cap| {
            let option = ZciisCapFloorSpec {
                notional: d(1e9),
                maturity_years: 1.,
                strike_annual_rate: Dual::variable(0., 0),
                target_month: None,
                is_cap,
            };
            let v = price_zciis_capfloor_jarrow_yildirim(&option, &discount, &inflation, &params);
            // ATM unit-forward Black prices start at sigma / sqrt(2 pi).
            assert!((v.npv.val - 1e9 * sigma / std::f64::consts::TAU.sqrt()).abs() < 1e-14);
            assert!(v.npv.all_lanes_finite());
            v.npv
        });
        assert!(((prices[0] - prices[1]).d[0] / 1e9 + 1.).abs() < 1e-14);
    }
    // The coupon exceeds the strike for every positive CPI ratio.
    for sigma in [0., 0.25] {
        params.sigma_cpi = d(sigma);
        let price = |kind, gearing, spread| {
            let option = YoYInflationCapFloor {
                notional: d(100.),
                maturity_years: 1,
                cap_rate: Some(d(0.01)),
                floor_rate: Some(d(0.01)),
                gearing: d(gearing),
                spread: Dual::variable(spread, 0),
                cap_floor_type: kind,
            };
            price_yoy_capfloor_jarrow_yildirim(&option, &discount, &inflation, &params).0
        };
        let cap = price(YoYInflationCapFloorType::Cap, 0.01, 0.03);
        let floor = price(YoYInflationCapFloorType::Floor, 0.01, 0.03);
        assert_eq!(floor.val, 0.);
        assert!((cap.val - floor.val - 2.).abs() < 1e-14);
        assert_eq!((cap - floor).d, [100.]);
        for gearing in [0., 1.] {
            let collar = price(YoYInflationCapFloorType::Collar, gearing, 0.01);
            assert_eq!(collar.val, 0.);
            assert!((collar.d[0] - 100.).abs() < 1e-12);
        }
    }
    // At a fixed zero net strike the cap scales linearly with gearing.
    // With unit gross forward its right slope is 2 Phi(sigma / 2) - 1.
    params.sigma_cpi = d(0.2);
    let at_zero = YoYInflationCapFloor {
        notional: d(1.),
        maturity_years: 1,
        cap_rate: Some(d(0.)),
        floor_rate: None,
        gearing: Dual::variable(0., 0),
        spread: d(0.),
        cap_floor_type: YoYInflationCapFloorType::Cap,
    };
    let pv = price_yoy_capfloor_jarrow_yildirim(&at_zero, &discount, &inflation, &params).0;
    assert!((pv.d[0] - 0.07965567455405796).abs() < 2e-15);
}

#[test]
fn jy_zero_reversion_moments_and_observation_domains() {
    use ql_inflation::{JarrowYildirimParams, ZeroInflationCurve, jarrow_yildirim_yoy_moments};
    let p = JarrowYildirimParams {
        a_nom: 0.0,
        sigma_nom: 0.01,
        a_real: 0.0,
        sigma_real: 0.02,
        sigma_cpi: 0.03,
        rho_nom_real: 0.2,
        rho_nom_cpi: -0.1,
        rho_real_cpi: 0.3,
    };
    let (conv, var) = jarrow_yildirim_yoy_moments(&p, 0.7, 1.9);
    let dt: f64 = 1.2;
    let t0: f64 = 0.7;
    let nr = 0.2 * 0.01 * 0.02;
    let rc = 0.3 * 0.02 * 0.03;
    let expected_var = (0.01_f64.powi(2) + 0.02_f64.powi(2) - 2.0 * nr)
        * (dt * dt * t0 + dt.powi(3) / 3.0)
        + 0.03_f64.powi(2) * dt
        + (-0.1 * 0.01 * 0.03 - rc) * dt * dt;
    let expected_conv = dt * (-0.02_f64.powi(2) * t0 * t0 / 2.0 + rc * t0 + nr * t0 * t0 / 2.0);
    assert!((var - expected_var).abs() < 1e-17);
    assert!((conv - expected_conv).abs() < 1e-17);
    assert!(ZeroInflationCurve::try_interpolated_cpi(100.0, 101.0, 0, 30).is_err());
    assert!(ZeroInflationCurve::try_interpolated_cpi(100.0, 101.0, 31, 30).is_err());
    assert_eq!(
        ZeroInflationCurve::try_interpolated_cpi(100.0, 101.0, 16, 30).unwrap(),
        100.5
    );

    // Nonzero-reversion JY convexity matches direct Q_n^{T1} numerical quadrature
    let p_full = JarrowYildirimParams {
        a_nom: 0.08,
        sigma_nom: 0.012,
        a_real: 0.05,
        sigma_real: 0.015,
        sigma_cpi: 0.025,
        rho_nom_real: 0.35,
        rho_nom_cpi: -0.20,
        rho_real_cpi: 0.40,
    };
    let (t0_q, t1_q) = (2.0_f64, 3.0_f64);
    let dt_q = t1_q - t0_q;
    let (conv_q, _) = jarrow_yildirim_yoy_moments(&p_full, t0_q, t1_q);
    let b_fn = |a: f64, tau: f64| (1.0 - (-a * tau).exp()) / a;
    let br_dt = b_fn(p_full.a_real, dt_q);
    // Composite Simpson integration on [0, t0] of exact Q_n^{T1} convexity integrand
    let n_steps = 2000usize;
    let h = t0_q / n_steps as f64;
    let integrand = |s: f64| {
        (-p_full.a_real * s).exp()
            * (-p_full.sigma_real * p_full.sigma_real * b_fn(p_full.a_real, s)
                + p_full.rho_real_cpi * p_full.sigma_real * p_full.sigma_cpi
                + p_full.rho_nom_real
                    * p_full.sigma_nom
                    * p_full.sigma_real
                    * b_fn(p_full.a_nom, s))
    };
    let mut quad = integrand(0.0) + integrand(t0_q);
    for k in 1..n_steps {
        let w = if k % 2 == 0 { 2.0 } else { 4.0 };
        quad += w * integrand(k as f64 * h);
    }
    let expected_quad = br_dt * quad * (h / 3.0);
    assert!(
        (conv_q - expected_quad).abs() < 1e-15,
        "JY conv={conv_q} vs quad={expected_quad}"
    );

    // Pure real-rate vol produces strictly negative convexity adjustment
    let p_real_only = JarrowYildirimParams {
        a_nom: 0.0,
        sigma_nom: 0.0,
        a_real: 0.0,
        sigma_real: 0.02,
        sigma_cpi: 0.0,
        rho_nom_real: 0.0,
        rho_nom_cpi: 0.0,
        rho_real_cpi: 0.0,
    };
    let (conv_r, _) = jarrow_yildirim_yoy_moments(&p_real_only, 0.7, 1.9);
    assert!(
        (conv_r - (-1.176e-4)).abs() < 1e-17,
        "pure real vol conv={conv_r}"
    );
}

mod checked_bootstrap_tests {
    use ql_ad::{Dual, Dual2, Real};
    use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
    use ql_inflation::{
        CalibratedInflationCurve, InflationError, MultiplicativeSeasonality, ZeroInflationCurve,
    };
    use ql_time::Date;

    fn seasonality() -> MultiplicativeSeasonality {
        let mut factors = [1.0; 12];
        factors[3] = 1.02;
        factors[6] = 1.01;
        factors[11] = 1.0 / (1.02 * 1.01);
        MultiplicativeSeasonality::new(factors).unwrap()
    }

    fn exact_curve<T: Real>(base: Date, quotes: &[(f64, T)]) -> ZeroInflationCurve<T> {
        let seasonality = seasonality();
        let rates = quotes
            .iter()
            .map(|&(t, k)| {
                let month = base.add_months((t * 12.0).round() as i32, false).month();
                let factor = seasonality.factor_for_month(month)
                    / seasonality.factor_for_month(base.month());
                (T::one() + k) * factor.powf(-1.0 / t) - T::one()
            })
            .collect();
        ZeroInflationCurve::new(
            base,
            100.0,
            quotes.iter().map(|(t, _)| *t).collect(),
            rates,
            Some(seasonality),
        )
    }

    #[test]
    fn sequential_dual_and_dual2_lifts_match_exact_seasonal_curve() {
        let base = Date::from_ymd(2024, 1, 1).unwrap();
        let quotes = [(1.5, 0.021), (3.25, 0.026)];
        let q1: Vec<_> = quotes
            .iter()
            .enumerate()
            .map(|(i, &(t, k))| (t, Dual::<3>::variable(k, i)))
            .collect();
        let d1 = FlatForwardCurve::new(base, Dual::variable(0.02, 2));
        let curve1 = ZeroInflationCurve::bootstrap_with_seasonality(
            base,
            100.0,
            &d1,
            &q1,
            Some(seasonality()),
        )
        .unwrap();
        let exact1 = exact_curve(base, &q1);
        let q2: Vec<_> = quotes
            .iter()
            .enumerate()
            .map(|(i, &(t, k))| (t, Dual2::<3>::variable(k, i)))
            .collect();
        let d2 = FlatForwardCurve::new(base, Dual2::variable(0.02, 2));
        let curve2 = ZeroInflationCurve::bootstrap_with_seasonality(
            base,
            100.0,
            &d2,
            &q2,
            Some(seasonality()),
        )
        .unwrap();
        let exact2 = exact_curve(base, &q2);
        for t in [0.5, 1.5, 2.25, 3.25, 5.0] {
            let actual1 = curve1.forward_cpi(t, None);
            let expected1 = exact1.forward_cpi(t, None);
            let actual2 = curve2.forward_cpi(t, None);
            let expected2 = exact2.forward_cpi(t, None);
            assert!((actual1.val - expected1.val).abs() < 1e-12);
            assert!((actual2.val - expected2.val).abs() < 1e-12);
            for i in 0..3 {
                assert!((actual1.d[i] - expected1.d[i]).abs() < 1e-10);
                assert!((actual2.d1[i] - expected2.d1[i]).abs() < 1e-10);
                for j in 0..3 {
                    assert!((actual2.d2[i][j] - expected2.d2[i][j]).abs() < 1e-10);
                }
            }
        }
        for &(t, k) in &q2 {
            let residual = d2.discount_factor(t)
                * (curve2.forward_cpi(t, None) / curve2.base_cpi - (Dual2::one() + k).powf(t));
            assert!(residual.val.abs() < 1e-12);
            assert!(residual.d1.iter().all(|x| x.abs() < 1e-11));
            assert!(residual.d2.iter().flatten().all(|x| x.abs() < 1e-11));
        }
        let discount = DiscountCurve::new(
            base,
            vec![1.5, 3.25],
            vec![(-0.03_f64).exp(), (-0.065_f64).exp()],
        );
        let calibrated = CalibratedInflationCurve::bootstrap_with_seasonality(
            base,
            100.0,
            discount,
            &quotes,
            Some(seasonality()),
        )
        .unwrap();
        for i in 0..2 {
            for j in 0..2 {
                assert!(
                    (calibrated.sensitivities[(i, j)] - curve1.zero_rates[i].d[j]).abs() < 1e-12
                );
            }
        }
    }

    #[test]
    fn checked_bootstrap_rejects_invalid_and_unidentifiable_pillars() {
        let base = Date::from_ymd(2024, 1, 1).unwrap();
        let discount = FlatForwardCurve::new(base, 0.02);
        for quotes in [
            vec![],
            vec![(f64::NAN, 0.02)],
            vec![(f64::INFINITY, 0.02)],
            vec![(1.0, f64::NAN)],
            vec![(1.0, -1.0)],
            vec![(1.0, 0.02), (1.0, 0.03)],
            vec![(1e-14, 0.02)],
            vec![(1.0, 3.0)],
        ] {
            assert!(matches!(
                ZeroInflationCurve::bootstrap_with_seasonality(
                    base, 100.0, &discount, &quotes, None
                ),
                Err(InflationError::InvalidCurve)
            ));
        }
        for base_cpi in [0.0, f64::NAN] {
            assert!(matches!(
                ZeroInflationCurve::bootstrap_with_seasonality(
                    base,
                    base_cpi,
                    &discount,
                    &[(1.0, 0.02)],
                    None
                ),
                Err(InflationError::InvalidCurve)
            ));
        }
        let tiny_discount = FlatForwardCurve::new(base, 50.0);
        assert!(matches!(
            ZeroInflationCurve::bootstrap_with_seasonality(
                base,
                100.0,
                &tiny_discount,
                &[(1.0, 0.02)],
                None
            ),
            Err(InflationError::InvalidCurve)
        ));
        let mut invalid_quote = Dual2::<1>::variable(0.02, 0);
        invalid_quote.d2[0][0] = f64::NAN;
        let ad_discount = FlatForwardCurve::new(base, Dual2::from_value(0.02));
        assert!(matches!(
            ZeroInflationCurve::bootstrap_with_seasonality(
                base,
                100.0,
                &ad_discount,
                &[(1.0, invalid_quote)],
                None
            ),
            Err(InflationError::InvalidCurve)
        ));
        // Failed later pillar rolls back all ArenaTape nodes cleanly.
        let guard = ql_ad::TapeScope::guard();
        let disc_tv = FlatForwardCurve::new(base, ql_ad::TapeScope::with_active(|t| t.input(0.02)));
        let q1 = ql_ad::TapeScope::with_active(|t| t.input(0.02));
        let q2 = ql_ad::TapeScope::with_active(|t| t.input(5.0));
        let len_before = ql_ad::TapeScope::with_active(|t| t.len());
        assert!(matches!(
            ZeroInflationCurve::bootstrap_with_seasonality(
                base,
                100.0,
                &disc_tv,
                &[(1.0, q1), (2.0, q2)],
                None
            ),
            Err(InflationError::InvalidCurve)
        ));
        assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), len_before);
        if let Some(mut tape) = guard.stop() {
            tape.clear();
        }
    }

    #[test]
    fn zero_inflation_curve_nonfinite_time_returns_nan_without_panicking() {
        let base = Date::from_ymd(2025, 1, 15).unwrap();
        let seasonality = MultiplicativeSeasonality::new([
            1.01,
            1.0 / 1.01,
            1.02,
            1.0 / 1.02,
            1.005,
            1.0 / 1.005,
            0.995,
            1.0 / 0.995,
            1.015,
            1.0 / 1.015,
            0.99,
            1.0 / 0.99,
        ])
        .unwrap();
        for seas in [None, Some(seasonality)] {
            let curve = ZeroInflationCurve::new(
                base,
                100.0,
                vec![1.0, 2.0, 5.0, 10.0],
                vec![0.02, 0.022, 0.025, 0.026],
                seas,
            );
            for t in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(curve.forward_cpi(t, None).is_nan());
                assert!(curve.forward_cpi(t, Some(6)).is_nan());
            }
        }
        let ad_curve = ZeroInflationCurve::new(
            base,
            100.0,
            vec![1.0, 5.0],
            vec![Dual::<1>::variable(0.02, 0), Dual::<1>::from_value(0.025)],
            None,
        );
        assert!(ad_curve.forward_cpi(f64::NAN, None).val.is_nan());
    }

    #[test]
    fn zciis_swaption_dual2_atm_gamma_continuous_across_branch_threshold() {
        use ql_inflation::{YoYOptionletModel, ZciisSwaptionSpec, price_zciis_swaption};

        let base = Date::from_ymd(2025, 1, 15).unwrap();
        let z0 = 0.025_f64;
        let te = 2.0_f64;
        let vol = 0.008_f64;

        for tm in [5.0_f64, 5.5_f64] {
            let eval_d2 =
                |z_rate: f64, strike: f64, vol: f64, model: YoYOptionletModel, is_payer: bool| {
                    let disc = FlatForwardCurve::new(base, Dual2::<2>::from_value(0.03));
                    let infl = ZeroInflationCurve::new(
                        base,
                        100.0,
                        vec![1.0, tm],
                        vec![Dual2::<2>::from_value(z0), Dual2::<2>::variable(z_rate, 0)],
                        None,
                    );
                    let spec = ZciisSwaptionSpec {
                        option_expiry_years: te,
                        swap_maturity_years: tm,
                        strike_rate: Dual2::<2>::variable(strike, 1),
                        notional: Dual2::<2>::from_value(1_000_000.0),
                        is_payer,
                        target_month: None,
                    };
                    price_zciis_swaption(&spec, &disc, &infl, Dual2::<2>::from_value(vol), model).0
                };

            let eval_f64 =
                |z_rate: f64, strike: f64, vol: f64, model: YoYOptionletModel, is_payer: bool| {
                    let disc = FlatForwardCurve::new(base, 0.03);
                    let infl =
                        ZeroInflationCurve::new(base, 100.0, vec![1.0, tm], vec![z0, z_rate], None);
                    let spec = ZciisSwaptionSpec {
                        option_expiry_years: te,
                        swap_maturity_years: tm,
                        strike_rate: strike,
                        notional: 1_000_000.0,
                        is_payer,
                        target_month: None,
                    };
                    price_zciis_swaption(&spec, &disc, &infl, vol, model).0
                };

            for (model, model_vol) in [
                (YoYOptionletModel::Bachelier, vol),
                (YoYOptionletModel::UnitDisplacedBlack, 0.01),
                (YoYOptionletModel::Black, 0.20),
            ] {
                for is_payer in [true, false] {
                    let atm = eval_d2(z0, z0, model_vol, model, is_payer);
                    let out_pos = eval_d2(z0, z0 + 2e-7, model_vol, model, is_payer);
                    let out_neg = eval_d2(z0, z0 - 2e-7, model_vol, model, is_payer);

                    // Smooth continuity across dz = 0 and |dz| = 2e-7 for gradient and full 2x2 Hessian.
                    for i in 0..2 {
                        let mid_d1 = 0.5 * (out_pos.d1[i] + out_neg.d1[i]);
                        assert!(
                            (atm.d1[i] - mid_d1).abs() < 1e-6 * (1.0 + mid_d1.abs()),
                            "tm={tm} d1[{i}] jump ({model:?}, payer={is_payer}): atm={} vs mid={mid_d1}",
                            atm.d1[i]
                        );
                        for j in 0..2 {
                            let mid_d2 = 0.5 * (out_pos.d2[i][j] + out_neg.d2[i][j]);
                            assert!(
                                (atm.d2[i][j] - mid_d2).abs() < 1e-5 * (1.0 + mid_d2.abs()),
                                "tm={tm} d2[{i}][{j}] jump ({model:?}, payer={is_payer}): atm={} vs pos={} neg={}",
                                atm.d2[i][j],
                                out_pos.d2[i][j],
                                out_neg.d2[i][j]
                            );
                        }
                    }

                    // Smooth continuity across the series/quotient branch boundary (|dz/(1+z)|*tm = 0.05).
                    let boundary_dz = 0.05 * (1.0 + z0) / tm;
                    let inside = eval_d2(z0, z0 + boundary_dz * 0.9999, model_vol, model, is_payer);
                    let outside =
                        eval_d2(z0, z0 + boundary_dz * 1.0001, model_vol, model, is_payer);
                    for i in 0..2 {
                        for j in 0..2 {
                            assert!(
                                (inside.d2[i][j] - outside.d2[i][j]).abs()
                                    < 1e-2 * (1.0 + inside.d2[i][j].abs()),
                                "tm={tm} boundary d2[{i}][{j}] jump ({model:?}, payer={is_payer}): in={} out={}",
                                inside.d2[i][j],
                                outside.d2[i][j]
                            );
                        }
                    }

                    // Independent central FD verification of ATM second derivatives (h = 1e-4).
                    let h = 1e-4;
                    let f0 = eval_f64(z0, z0, model_vol, model, is_payer);
                    let fd_zz = (eval_f64(z0 + h, z0, model_vol, model, is_payer) - 2.0 * f0
                        + eval_f64(z0 - h, z0, model_vol, model, is_payer))
                        / (h * h);
                    let fd_kk = (eval_f64(z0, z0 + h, model_vol, model, is_payer) - 2.0 * f0
                        + eval_f64(z0, z0 - h, model_vol, model, is_payer))
                        / (h * h);
                    let fd_zk = (eval_f64(z0 + h, z0 + h, model_vol, model, is_payer)
                        - eval_f64(z0 + h, z0 - h, model_vol, model, is_payer)
                        - eval_f64(z0 - h, z0 + h, model_vol, model, is_payer)
                        + eval_f64(z0 - h, z0 - h, model_vol, model, is_payer))
                        / (4.0 * h * h);
                    for (name, got, fd) in [
                        ("zz", atm.d2[0][0], fd_zz),
                        ("kk", atm.d2[1][1], fd_kk),
                        ("zk", atm.d2[0][1], fd_zk),
                    ] {
                        assert!(
                            (got - fd).abs() < 1e-3 * (1.0 + fd.abs()),
                            "tm={tm} ATM Hessian {name} ({model:?}, payer={is_payer}): got={got} vs fd={fd}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn yoy_black_zero_deflation_floor_is_continuous_and_exact() {
    let base = Date::from_ymd(2025, 1, 1).unwrap();
    let discount = FlatForwardCurve::new(base, 0.03);
    let inflation = ZeroInflationCurve::new(
        base,
        100.0,
        vec![1.0, 2.0, 3.0, 5.0],
        vec![0.022, 0.024, 0.025, 0.026],
        None,
    );
    let make = |k: f64, kind: YoYInflationCapFloorType| YoYInflationCapFloor {
        notional: 1_000_000.0,
        maturity_years: 5,
        cap_rate: Some(k),
        floor_rate: Some(k),
        gearing: 1.0,
        spread: 0.0,
        cap_floor_type: kind,
    };

    // Exact 0% deflation floor under Black lognormal model with F > 0 is identically zero.
    let vol = 0.25;
    let floor_0 = price_yoy_inflation_capfloor(
        &make(0.0, YoYInflationCapFloorType::Floor),
        &discount,
        &inflation,
        vol,
        YoYOptionletModel::Black,
    );
    assert_eq!(floor_0, 0.0);

    // Continuity as K -> 0+: no discontinuity jump at K = 0.
    let floor_tiny = price_yoy_inflation_capfloor(
        &make(1e-6, YoYInflationCapFloorType::Floor),
        &discount,
        &inflation,
        vol,
        YoYOptionletModel::Black,
    );
    assert!(
        (0.0..1e-10).contains(&floor_tiny),
        "floor_tiny={floor_tiny}"
    );

    // Cap at K = 0% and K = -1% satisfies exact lognormal limit DF * (F - K) and put-call parity.
    for k in [0.0, -0.01] {
        let cap = price_yoy_inflation_capfloor(
            &make(k, YoYInflationCapFloorType::Cap),
            &discount,
            &inflation,
            vol,
            YoYOptionletModel::Black,
        );
        let floor = price_yoy_inflation_capfloor(
            &make(k, YoYInflationCapFloorType::Floor),
            &discount,
            &inflation,
            vol,
            YoYOptionletModel::Black,
        );
        let swap = YearOnYearInflationSwap {
            notional: 1_000_000.0,
            fixed_rate: k,
            maturity_years: 5,
            pay_fixed: true,
        }
        .npv(&discount, &inflation);
        assert_eq!(floor, 0.0);
        assert!((cap - swap).abs() < 1e-9, "k={k}: cap={cap} swap={swap}");
    }

    // AD Dual sensitivities at K = 0%: zero vega for both floor and cap.
    let ad_disc = FlatForwardCurve::new(base, Dual::<1>::from_value(0.03));
    let ad_infl = ZeroInflationCurve::new(
        base,
        100.0,
        vec![1.0, 2.0],
        vec![Dual::from_value(0.025), Dual::from_value(0.026)],
        None,
    );
    let ad_floor = price_yoy_inflation_capfloor(
        &YoYInflationCapFloor {
            notional: Dual::from_value(1.0),
            maturity_years: 2,
            cap_rate: Some(Dual::from_value(0.0)),
            floor_rate: Some(Dual::from_value(0.0)),
            gearing: Dual::from_value(1.0),
            spread: Dual::from_value(0.0),
            cap_floor_type: YoYInflationCapFloorType::Floor,
        },
        &ad_disc,
        &ad_infl,
        Dual::<1>::variable(0.25, 0),
        YoYOptionletModel::Black,
    );
    assert_eq!(ad_floor.val, 0.0);
    assert_eq!(ad_floor.d[0], 0.0);
}

#[test]
fn legacy_zero_pillars_are_direct_even_for_tiny_quotes_and_long_tenors() {
    use ql_ad::Dual2;
    type D = Dual2<3>;
    let today = Date::EPOCH;
    let discount = FlatForwardCurve::new(today, D::variable(-0.002, 2));
    let quotes = [(1., D::variable(-1e-18, 0)), (1000., D::variable(0.01, 1))];
    let curve =
        ZeroInflationCurve::bootstrap_with_seasonality(today, 100., &discount, &quotes, None)
            .unwrap();
    // With no seasonality, each zero-swap quote is itself the annualized node.
    for (node, (_, quote)) in curve.zero_rates.iter().zip(quotes) {
        assert_eq!(
            (node.val, node.d1, node.d2),
            (quote.val, quote.d1, quote.d2)
        );
    }
}

#[test]
fn small_inflation_cash_is_preserved_in_swaps_caps_and_compounded_lpi() {
    let today = Date::EPOCH;
    let d = FlatForwardCurve::new(today, 0.);
    let jy = JarrowYildirimParams {
        a_nom: 0.1,
        a_real: 0.2,
        sigma_nom: 0.,
        sigma_real: 0.,
        sigma_cpi: 0.,
        rho_nom_real: 0.,
        rho_nom_cpi: 0.,
        rho_real_cpi: 0.,
    };
    for base in [1e-20, 100., 1e200] {
        for rate in [-1e-18, 1e-18, 0.02] {
            let curve = ZeroInflationCurve::new(today, base, vec![1.], vec![rate], None);
            let n = 1e18;
            let zc = ZeroCouponInflationSwap {
                notional: n,
                fixed_rate: 0.,
                maturity_years: 1.,
                target_month: None,
                pay_fixed: true,
            };
            let yoy = YearOnYearInflationSwap {
                notional: n,
                fixed_rate: 0.,
                maturity_years: 1,
                pay_fixed: true,
            };
            let options = [true, false].map(|is_cap| {
                price_zciis_capfloor_jarrow_yildirim(
                    &ZciisCapFloorSpec {
                        notional: n,
                        maturity_years: 1.,
                        strike_annual_rate: 0.,
                        target_month: None,
                        is_cap,
                    },
                    &d,
                    &curve,
                    &jy,
                )
            });
            for pv in [
                zc.npv(&d, &curve),
                yoy.npv(&d, &curve),
                options[0].npv - options[1].npv,
            ] {
                assert!((pv / (n * rate) - 1.).abs() < 1e-13, "{pv} vs {}", n * rate);
            }
            for fair in [
                zc.fair_rate(&curve),
                options[0].implied_annual_inflation_forward,
            ] {
                assert!((fair / rate - 1.).abs() < 1e-13);
            }
            for compound in [true, false] {
                let (pv, fair) = lpi_inflation_swap_npv(
                    &LpiInflationSwapSpec {
                        notional: n,
                        fixed_rate: 0.,
                        floor_rate: -0.05,
                        cap_rate: 0.05,
                        maturity_years: 1,
                        pay_fixed: true,
                        is_compounded_zero_coupon: compound,
                    },
                    &d,
                    &curve,
                    0.,
                    YoYOptionletModel::Bachelier,
                );
                assert!((pv / (n * rate) - 1.).abs() < 1e-13 && (fair / rate - 1.).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn yoy_positive_gearing_limit_retains_value_and_right_risk() {
    let c = Dual::<1>::from_value;
    let d = FlatForwardCurve::new(Date::EPOCH, c(0.));
    let curve = ZeroInflationCurve::new(Date::EPOCH, 100., vec![1.], vec![c(0.02)], None);
    for (gearing, spread, sigma) in [
        (0., 0., 0.),
        (1e-18, 0., 0.),
        (0.5, 0., 0.),
        (1e-315, 0.02, 0.2),
    ] {
        for model in [
            YoYOptionletModel::Black,
            YoYOptionletModel::UnitDisplacedBlack,
            YoYOptionletModel::Bachelier,
        ] {
            let option = YoYInflationCapFloor {
                notional: c(1e18),
                maturity_years: 1,
                cap_rate: Some(c(0.)),
                floor_rate: None,
                gearing: Dual::variable(gearing, 0),
                spread: c(spread),
                cap_floor_type: YoYInflationCapFloorType::Cap,
            };
            let pv = price_yoy_inflation_capfloor(&option, &d, &curve, c(sigma), model);
            assert!((pv.d[0] / 2e16 - 1.).abs() < 1e-13);
            if gearing > 0. {
                assert!((pv.val / (2e16 * gearing + 1e18 * spread) - 1.).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn lpi_market_model_has_no_artificial_floorlet_at_zero_volatility() {
    let c = Dual::<1>::from_value;
    for vol in [0., 1e-13] {
        let v =
            price_brigo_mercurio_yoy_and_lpi_market_model(&BrigoMercurioInflationMarketModelSpec {
                notional: c(100.),
                base_cpi: c(100.),
                payment_times: vec![c(1.)],
                forward_cpis: vec![c(100.)],
                nominal_forward_rates: vec![c(0.)],
                nominal_discount_factors: vec![c(1.)],
                forward_cpi_vols: vec![Dual::variable(vol, 0)],
                nominal_forward_vols: vec![c(0.)],
                inter_maturity_cpi_corr: c(0.5),
                nominal_cpi_corr: c(0.),
                lpi_floor: c(0.),
                lpi_cap: c(0.05),
                fixed_swap_rate: c(0.),
            });
        let unit = v.fimm_lpi_expected_rates[0];
        let right = 1. / std::f64::consts::TAU.sqrt();
        assert_eq!(v.yoy_effective_total_vols[0].val, vol);
        assert!((unit.val - right * vol).abs() <= 1e-14 * vol);
        assert!((unit.d[0] - right).abs() < 2e-14);
    }
}

#[test]
fn brigo_zero_width_clamp_and_convexity_bps_remain_visible() {
    let mut s = BrigoMercurioInflationMarketModelSpec {
        notional: 1e18,
        base_cpi: 100.,
        payment_times: vec![1., 2.],
        forward_cpis: vec![100., 102.],
        nominal_forward_rates: vec![0.; 2],
        nominal_discount_factors: vec![1.; 2],
        forward_cpi_vols: vec![0.1, 0.2],
        nominal_forward_vols: vec![0.; 2],
        inter_maturity_cpi_corr: 0.,
        nominal_cpi_corr: 0.,
        lpi_floor: 1e-18,
        lpi_cap: 1e-18,
        fixed_swap_rate: 0.,
    };
    let v = price_brigo_mercurio_yoy_and_lpi_market_model(&s);
    assert_eq!(v.fimm_lpi_expected_rates, [1e-18; 2]);
    assert_eq!(v.fimm_convexity_adjusted_lpi_swap_npv, 2.);
    s.forward_cpi_vols = vec![1e-9, 0.];
    let bps = price_brigo_mercurio_yoy_and_lpi_market_model(&s).total_yoy_convexity_adjustment_bps;
    assert!((bps / 1.02e-14 - 1.).abs() < 1e-14, "{bps}");
}
