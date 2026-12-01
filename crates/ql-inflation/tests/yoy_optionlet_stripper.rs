use ql_ad::{Dual2, Real};
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates};
use ql_inflation::*;
use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

fn near(actual: f64, expected: f64, tol: f64) {
    assert!(
        actual.is_finite() && (actual - expected).abs() <= tol,
        "actual={actual} vs expected={expected} (diff={}, tol={tol})",
        (actual - expected).abs()
    );
}

#[test]
fn yoy_term_price_surface_strike_union_parity_arbitrage_checks_and_queries() {
    let start = d(2025, 3, 15);
    let idx = MonthlyCpiIndex::eu_hicp();
    let basis = YoyTermPriceBasis {
        reference_date: start,
        index: idx.clone(),
        lag_months: 3,
        interpolation: CpiInterpolation::Flat,
        clock: DayCounter::Act365Fixed,
    };

    // Build arbitrage-free slices from a displaced-Black smile, including an interior cap quote
    // (1.8%) inside the floor range (-0.5% .. 2.5%) and overlapping quotes at 2.5% to verify
    // full strike union and ATM inference from overlap parity!
    let disc = FlatForwardCurve::new(start, 0.032);
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::Following,
        lag_business_days: 0,
    };
    let dc = DayCounter::Act365Fixed;
    let hist = MonthlyYoyHistory::empty(&idx);
    let v_base = yoy_vol_base_date(start, 3, CpiInterpolation::Flat).unwrap();

    let smile_vol = |obs: Date, k: f64| {
        let t = dc.year_fraction(v_base, obs, None, None);
        0.0085 + 0.0012 * (-0.3 * t).exp() + 0.14 * (k - 0.024).powi(2)
    };

    let mats = [d(2026, 3, 15), d(2028, 3, 15), d(2030, 3, 15)];
    let mut slices = Vec::new();
    let mut exact_atms = Vec::new();

    for &mat in &mats {
        let sched = ScheduleBuilder::new(start, mat, Period::Years(1), cal.clone())
            .convention(B::Unadjusted)
            .try_build()
            .unwrap();
        let price_side = |k: f64, is_cap: bool| {
            DatedYoyCapFloor::from_schedule(
                &sched,
                DatedYoyCapFloorTerms {
                    index: YoySwapIndex::Quoted(idx.clone()),
                    notional: 1.0,
                    yoy_tenor: Period::Years(1),
                    yoy_clock: dc.clone(),
                    yoy_payment: pay,
                    observation_lag_months: 3,
                    interpolation: CpiInterpolation::Flat,
                    gearing: 1.0,
                    spread: 0.0,
                    strikes: if is_cap {
                        DatedYoyStrike::Cap(k)
                    } else {
                        DatedYoyStrike::Floor(k)
                    },
                },
            )
            .unwrap()
            .price(
                start,
                YoyHistory::Quoted(&hist),
                &disc,
                &dc,
                SwapValuationDates::at(start),
                YoyVolModel::unit_displaced_black(),
                v_base,
                &dc,
                |obs| Ok(0.022 + 0.0008 * dc.year_fraction(v_base, obs, None, None)),
                None,
                |obs, k_eff| Ok(smile_vol(obs, k_eff)),
            )
            .unwrap()
        };

        let sample = price_side(0.025, true);
        let ann = sample.yoy_annuity;
        let atm = sample.atm_yoy_swap_rate.unwrap();
        exact_atms.push(atm);

        let quotes = vec![
            YoyTermPriceQuote {
                annual_strike: -0.005,
                is_cap: false,
                unit_price: price_side(-0.005, false).npv,
            },
            YoyTermPriceQuote {
                annual_strike: 0.010,
                is_cap: false,
                unit_price: price_side(0.010, false).npv,
            },
            // Interior cap quote inside floor strike range: must be retained in strike union!
            YoyTermPriceQuote {
                annual_strike: 0.018,
                is_cap: true,
                unit_price: price_side(0.018, true).npv,
            },
            // Overlap at 2.5%: both cap and floor supplied, allowing ATM inference when atm_swap_rate = None!
            YoyTermPriceQuote {
                annual_strike: 0.025,
                is_cap: false,
                unit_price: price_side(0.025, false).npv,
            },
            YoyTermPriceQuote {
                annual_strike: 0.025,
                is_cap: true,
                unit_price: price_side(0.025, true).npv,
            },
            YoyTermPriceQuote {
                annual_strike: 0.035,
                is_cap: true,
                unit_price: price_side(0.035, true).npv,
            },
            YoyTermPriceQuote {
                annual_strike: 0.050,
                is_cap: true,
                unit_price: price_side(0.050, true).npv,
            },
        ];

        slices.push(YoyTermPriceSlice {
            maturity: mat,
            annuity: ann,
            atm_swap_rate: None, // Inferred from overlapping 2.5% parity!
            quotes,
        });
    }

    for interp in [
        YoyPriceInterpolation::Bilinear,
        YoyPriceInterpolation::Spline,
    ] {
        let surf = YoyCapFloorTermPriceSurface::new(
            basis.clone(),
            slices.clone(),
            interp,
            YoyPriceWings::LinearToIntrinsic,
        )
        .unwrap();

        assert_eq!(surf.strikes(), &[-0.005, 0.010, 0.018, 0.025, 0.035, 0.050]);
        for (i, &mat) in mats.iter().enumerate() {
            near(surf.atm_yoy_swap_rate(mat).unwrap(), exact_atms[i], 1e-14);
        }

        // Off-grid maturity & strike queries satisfy exact YoY swap parity C - P = A * (S - K).
        for q_mat in [d(2026, 3, 15), d(2027, 6, 15), d(2029, 9, 15)] {
            for q_k in [-0.02, 0.005, 0.018, 0.023, 0.041, 0.08] {
                let u = surf.unit_prices(q_mat, q_k).unwrap();
                assert!(u.cap >= 0.0 && u.floor >= 0.0);
                near(u.cap - u.floor, u.annuity * (u.atm_swap_rate - q_k), 1e-14);
            }
        }
    }

    // Static arbitrage & input rejections.
    let single_mat = d(2026, 3, 15);
    let make_single = |atm: Option<f64>, qs: Vec<YoyTermPriceQuote<f64>>| {
        YoyCapFloorTermPriceSurface::new(
            basis.clone(),
            vec![YoyTermPriceSlice {
                maturity: single_mat,
                annuity: 1.0,
                atm_swap_rate: atm,
                quotes: qs,
            }],
            YoyPriceInterpolation::Bilinear,
            YoyPriceWings::Bounded,
        )
    };
    // 1. Overlapping cap/floor parity violation.
    assert_eq!(
        make_single(
            Some(0.02),
            vec![
                YoyTermPriceQuote {
                    annual_strike: 0.02,
                    is_cap: true,
                    unit_price: 0.010
                },
                YoyTermPriceQuote {
                    annual_strike: 0.02,
                    is_cap: false,
                    unit_price: 0.011
                },
            ]
        )
        .unwrap_err(),
        YoyTermPriceError::Parity
    );
    // 2. Duplicate quote.
    assert_eq!(
        make_single(
            Some(0.02),
            vec![
                YoyTermPriceQuote {
                    annual_strike: 0.03,
                    is_cap: true,
                    unit_price: 0.005
                };
                2
            ]
        )
        .unwrap_err(),
        YoyTermPriceError::Duplicate
    );
    // 3. Intrinsic violation (cap at K = 1% with S = 2% must be >= 0.01).
    assert_eq!(
        make_single(
            Some(0.02),
            vec![YoyTermPriceQuote {
                annual_strike: 0.01,
                is_cap: true,
                unit_price: 0.008
            }]
        )
        .unwrap_err(),
        YoyTermPriceError::StaticArbitrage
    );
    // 4. Gross-strike floor upper bound violation: floor > A * (1 + K).
    assert_eq!(
        make_single(
            Some(-0.50),
            vec![YoyTermPriceQuote {
                annual_strike: 0.02,
                is_cap: false,
                unit_price: 1.03
            }]
        )
        .unwrap_err(),
        YoyTermPriceError::StaticArbitrage
    );
    // 5. Butterfly convexity violation (concave cap prices in strike).
    assert_eq!(
        make_single(
            Some(0.02),
            vec![
                YoyTermPriceQuote {
                    annual_strike: 0.02,
                    is_cap: true,
                    unit_price: 0.020
                },
                YoyTermPriceQuote {
                    annual_strike: 0.03,
                    is_cap: true,
                    unit_price: 0.016
                },
                YoyTermPriceQuote {
                    annual_strike: 0.04,
                    is_cap: true,
                    unit_price: 0.008
                },
            ]
        )
        .unwrap_err(),
        YoyTermPriceError::StaticArbitrage
    );
}

#[test]
fn yoy_optionlet_stripper_round_trips_dense_and_sparse_surfaces_across_all_models() {
    let start = d(2025, 6, 15);
    let idx = MonthlyCpiIndex::uk_rpi();
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::new(start, 0.036);
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::Following,
        lag_business_days: 0,
    };
    let hist = MonthlyYoyHistory::empty(&idx);
    let val_dates = SwapValuationDates::at(start);
    let v_base = yoy_vol_base_date(start, 2, CpiInterpolation::Flat).unwrap();

    let fwd_fn = |obs: Date| 0.025 + 0.0012 * dc.year_fraction(v_base, obs, None, None);

    // Test both dense annual maturities (1Y..5Y) and sparse maturities (2Y, 4Y, 7Y with slope = -0.3)!
    let maturity_sets: [(&[i32], f64); 2] = [(&[1, 2, 3, 4, 5], 0.0), (&[2, 4, 7], -0.3)];
    let models = [
        (YoyVolModel::Black, &[0.010, 0.020, 0.025, 0.032, 0.045][..]),
        (
            YoyVolModel::unit_displaced_black(),
            &[-0.005, 0.010, 0.025, 0.035, 0.050][..],
        ),
        (
            YoyVolModel::Bachelier,
            &[-0.010, 0.005, 0.025, 0.035, 0.050][..],
        ),
    ];

    for (years_list, slope) in maturity_sets {
        let mats: Vec<Date> = years_list.iter().map(|&y| d(2025 + y, 6, 15)).collect();
        let schedules: Vec<_> = mats
            .iter()
            .map(|&m| {
                ScheduleBuilder::new(start, m, Period::Years(1), cal.clone())
                    .convention(B::Unadjusted)
                    .try_build()
                    .unwrap()
            })
            .collect();

        for (model, strikes) in models {
            let base_vol = match model {
                YoyVolModel::Black => 0.18,
                YoyVolModel::ShiftedBlack { .. } => 0.009,
                YoyVolModel::Bachelier => 0.0085,
            };
            let true_vol = |obs: Date, k: f64| {
                let t = dc.year_fraction(v_base, obs, None, None);
                base_vol * (1.0 + 0.06 * t.min(4.0) + 12.0 * (k - 0.025).powi(2))
            };

            let mut slices = Vec::with_capacity(mats.len());
            for (j, &mat) in mats.iter().enumerate() {
                let mut quotes = Vec::with_capacity(strikes.len());
                let mut ann = 0.0;
                let mut atm = 0.0;
                for &k in strikes {
                    // Mix floor quotes below 2.5% and cap quotes >= 2.5%.
                    let is_cap = k >= 0.025;
                    let cf = DatedYoyCapFloor::from_schedule(
                        &schedules[j],
                        DatedYoyCapFloorTerms {
                            index: YoySwapIndex::Quoted(idx.clone()),
                            notional: 1.0,
                            yoy_tenor: Period::Years(1),
                            yoy_clock: dc.clone(),
                            yoy_payment: pay,
                            observation_lag_months: 2,
                            interpolation: CpiInterpolation::Flat,
                            gearing: 1.0,
                            spread: 0.0,
                            strikes: if is_cap {
                                DatedYoyStrike::Cap(k)
                            } else {
                                DatedYoyStrike::Floor(k)
                            },
                        },
                    )
                    .unwrap();
                    let val = cf
                        .price(
                            start,
                            YoyHistory::Quoted(&hist),
                            &disc,
                            &dc,
                            val_dates,
                            model,
                            v_base,
                            &dc,
                            |obs| Ok(fwd_fn(obs)),
                            None,
                            |obs, k_eff| Ok(true_vol(obs, k_eff)),
                        )
                        .unwrap();
                    ann = val.yoy_annuity;
                    atm = val.atm_yoy_swap_rate.unwrap();
                    quotes.push(YoyTermPriceQuote {
                        annual_strike: k,
                        is_cap,
                        unit_price: val.npv,
                    });
                }
                slices.push(YoyTermPriceSlice {
                    maturity: mat,
                    annuity: ann,
                    atm_swap_rate: Some(atm),
                    quotes,
                });
            }

            let surf = YoyCapFloorTermPriceSurface::new(
                YoyTermPriceBasis {
                    reference_date: start,
                    index: idx.clone(),
                    lag_months: 2,
                    interpolation: CpiInterpolation::Flat,
                    clock: dc.clone(),
                },
                slices,
                YoyPriceInterpolation::Bilinear,
                YoyPriceWings::Bounded,
            )
            .unwrap();

            let spec = YoyStripLegSpec {
                index: YoySwapIndex::Quoted(idx.clone()),
                yoy_tenor: Period::Years(1),
                yoy_clock: dc.clone(),
                yoy_payment: pay,
                observation_lag_months: 2,
                interpolation: CpiInterpolation::Flat,
            };
            let cfg = YoyOptionletStripperConfig {
                initial_slope: slope,
                ..Default::default()
            };
            let stripped = YoyOptionletStripper::strip_surface(
                &surf,
                &schedules,
                &spec,
                start,
                YoyHistory::Quoted(&hist),
                &disc,
                &dc,
                val_dates,
                model,
                v_base,
                &dc,
                |obs| Ok(fwd_fn(obs)),
                None,
                cfg,
            )
            .unwrap();

            assert_eq!(stripped.strikes(), strikes);
            assert_eq!(stripped.pillar_dates().len(), mats.len() + 1);

            // Round-trip BOTH cap AND floor at EVERY (maturity, strike) node!
            for (j, &mat) in mats.iter().enumerate() {
                for &k in strikes {
                    let expected = surf.unit_prices(mat, k).unwrap();
                    for (is_cap, target_pv) in [(true, expected.cap), (false, expected.floor)] {
                        let cf = DatedYoyCapFloor::from_schedule(
                            &schedules[j],
                            DatedYoyCapFloorTerms {
                                index: YoySwapIndex::Quoted(idx.clone()),
                                notional: 1.0,
                                yoy_tenor: Period::Years(1),
                                yoy_clock: dc.clone(),
                                yoy_payment: pay,
                                observation_lag_months: 2,
                                interpolation: CpiInterpolation::Flat,
                                gearing: 1.0,
                                spread: 0.0,
                                strikes: if is_cap {
                                    DatedYoyStrike::Cap(k)
                                } else {
                                    DatedYoyStrike::Floor(k)
                                },
                            },
                        )
                        .unwrap();
                        let repriced = price_yoy_capfloor_with_stripped_surface(
                            &cf,
                            &stripped,
                            start,
                            YoyHistory::Quoted(&hist),
                            &disc,
                            &dc,
                            val_dates,
                            |obs| Ok(fwd_fn(obs)),
                            None,
                        )
                        .unwrap();
                        near(repriced.npv, target_pv, 1e-12);
                    }
                }
            }
        }
    }

    // Calendar arbitrage rejection: 2Y cap price smaller than 1Y cap price at the same strike.
    let s1 = ScheduleBuilder::new(start, d(2026, 6, 15), Period::Years(1), cal.clone())
        .convention(B::Unadjusted)
        .try_build()
        .unwrap();
    let s2 = ScheduleBuilder::new(start, d(2027, 6, 15), Period::Years(1), cal.clone())
        .convention(B::Unadjusted)
        .try_build()
        .unwrap();
    let bad_err = YoyOptionletStripper::strip_term_quotes(
        &[d(2026, 6, 15), d(2027, 6, 15)],
        &[s1, s2],
        &YoyStripLegSpec {
            index: YoySwapIndex::Quoted(idx.clone()),
            yoy_tenor: Period::Years(1),
            yoy_clock: dc.clone(),
            yoy_payment: pay,
            observation_lag_months: 2,
            interpolation: CpiInterpolation::Flat,
        },
        &[(0.03, vec![(true, 0.008), (true, 0.005)])],
        start,
        YoyHistory::Quoted(&hist),
        &disc,
        &dc,
        val_dates,
        YoyVolModel::Bachelier,
        v_base,
        &dc,
        |obs| Ok(fwd_fn(obs)),
        None,
        YoyOptionletStripperConfig::default(),
    )
    .unwrap_err();
    assert!(matches!(
        bad_err,
        YoyOptionletStripError::NegativeTimeValue { maturity, .. } if maturity == d(2027, 6, 15)
    ));
}

#[test]
fn yoy_optionlet_stripper_lifts_exact_dual2_ift_sensitivities_end_to_end() {
    let start = d(2025, 5, 15);
    let idx = MonthlyCpiIndex::fr_hicp();
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::Following,
        lag_business_days: 0,
    };
    let hist = MonthlyYoyHistory::empty(&idx);
    let val_dates = SwapValuationDates::at(start);
    let v_base = yoy_vol_base_date(start, 3, CpiInterpolation::Flat).unwrap();
    let mats = [d(2026, 5, 15), d(2028, 5, 15)];
    let schedules: Vec<_> = mats
        .iter()
        .map(|&m| {
            ScheduleBuilder::new(start, m, Period::Years(1), cal.clone())
                .convention(B::Unadjusted)
                .try_build()
                .unwrap()
        })
        .collect();
    let query_sched = ScheduleBuilder::new(start, d(2027, 5, 15), Period::Years(1), cal.clone())
        .convention(B::Unadjusted)
        .try_build()
        .unwrap();

    // End-to-end pipeline generic over T: Real (Dual2<3>):
    //   lane 0: market 1Y 3% cap premium bump
    //   lane 1: YoY forward curve level shift
    //   lane 2: nominal discount rate shift
    #[allow(clippy::too_many_arguments)]
    fn pipeline<T: Real>(
        start: Date,
        idx: &MonthlyCpiIndex,
        dc: &DayCounter,
        pay: SwapPayment<'_>,
        hist: &MonthlyYoyHistory,
        val_dates: SwapValuationDates,
        v_base: Date,
        mats: &[Date; 2],
        schedules: &[ql_time::Schedule],
        query_sched: &ql_time::Schedule,
        p: [T; 3],
    ) -> T {
        let disc = FlatForwardCurve::new(start, p[2]);
        let fwd = |obs: Date| -> T {
            p[1] + T::from_f64(0.001 * dc.year_fraction(v_base, obs, None, None))
        };
        let strikes = [0.015, 0.030];
        let base_vols = [[0.0090, 0.0082], [0.0105, 0.0096]];
        let mut slices = Vec::with_capacity(2);
        for j in 0..2 {
            let mut quotes = Vec::with_capacity(2);
            let mut ann = T::zero();
            let mut atm = T::zero();
            for (si, &k) in strikes.iter().enumerate() {
                let is_cap = k >= 0.025;
                let cf = DatedYoyCapFloor::from_schedule(
                    &schedules[j],
                    DatedYoyCapFloorTerms {
                        index: YoySwapIndex::Quoted(idx.clone()),
                        notional: 1.0,
                        yoy_tenor: Period::Years(1),
                        yoy_clock: dc.clone(),
                        yoy_payment: pay,
                        observation_lag_months: 3,
                        interpolation: CpiInterpolation::Flat,
                        gearing: T::one(),
                        spread: T::zero(),
                        strikes: if is_cap {
                            DatedYoyStrike::Cap(T::from_f64(k))
                        } else {
                            DatedYoyStrike::Floor(T::from_f64(k))
                        },
                    },
                )
                .unwrap();
                let v = cf
                    .price(
                        start,
                        YoyHistory::Quoted(hist),
                        &disc,
                        dc,
                        val_dates,
                        YoyVolModel::unit_displaced_black(),
                        v_base,
                        dc,
                        |obs| Ok(fwd(obs)),
                        None,
                        |_, _| Ok(T::from_f64(base_vols[si][j])),
                    )
                    .unwrap();
                ann = v.yoy_annuity;
                atm = v.atm_yoy_swap_rate.unwrap();
                let bump = if j == 0 && si == 1 { p[0] } else { T::zero() };
                quotes.push(YoyTermPriceQuote {
                    annual_strike: k,
                    is_cap,
                    unit_price: v.npv + bump,
                });
            }
            slices.push(YoyTermPriceSlice {
                maturity: mats[j],
                annuity: ann,
                atm_swap_rate: Some(atm),
                quotes,
            });
        }
        let surf = YoyCapFloorTermPriceSurface::new(
            YoyTermPriceBasis {
                reference_date: start,
                index: idx.clone(),
                lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                clock: dc.clone(),
            },
            slices,
            YoyPriceInterpolation::Bilinear,
            YoyPriceWings::Bounded,
        )
        .unwrap();
        let stripped = YoyOptionletStripper::strip_surface(
            &surf,
            schedules,
            &YoyStripLegSpec {
                index: YoySwapIndex::Quoted(idx.clone()),
                yoy_tenor: Period::Years(1),
                yoy_clock: dc.clone(),
                yoy_payment: pay,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Flat,
            },
            start,
            YoyHistory::Quoted(hist),
            &disc,
            dc,
            val_dates,
            YoyVolModel::unit_displaced_black(),
            v_base,
            dc,
            |obs| Ok(fwd(obs)),
            None,
            YoyOptionletStripperConfig::default(),
        )
        .unwrap();

        // Price an off-pillar, off-strike 2Y collar (1.8% .. 2.7%) using the stripped surface!
        let collar = DatedYoyCapFloor::from_schedule(
            query_sched,
            DatedYoyCapFloorTerms {
                index: YoySwapIndex::Quoted(idx.clone()),
                notional: 1_000_000.0,
                yoy_tenor: Period::Years(1),
                yoy_clock: dc.clone(),
                yoy_payment: pay,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Flat,
                gearing: T::one(),
                spread: T::zero(),
                strikes: DatedYoyStrike::Collar {
                    cap: T::from_f64(0.027),
                    floor: T::from_f64(0.018),
                },
            },
        )
        .unwrap();
        price_yoy_capfloor_with_stripped_surface(
            &collar,
            &stripped,
            start,
            YoyHistory::Quoted(hist),
            &disc,
            dc,
            val_dates,
            |obs| Ok(fwd(obs)),
            None,
        )
        .unwrap()
        .npv
    }

    let base_p = [0.0, 0.023, 0.034];
    let eval_f64 = |q: [f64; 3]| {
        pipeline(
            start,
            &idx,
            &dc,
            pay,
            &hist,
            val_dates,
            v_base,
            &mats,
            &schedules,
            &query_sched,
            q,
        )
    };
    type J = Dual2<3>;
    let jet = pipeline(
        start,
        &idx,
        &dc,
        pay,
        &hist,
        val_dates,
        v_base,
        &mats,
        &schedules,
        &query_sched,
        [
            J::variable(base_p[0], 0),
            J::variable(base_p[1], 1),
            J::variable(base_p[2], 2),
        ],
    );

    let f0 = eval_f64(base_p);
    near(jet.val, f0, 1e-9);
    assert!(jet.d1[0].abs() > 1.0); // Nonzero sensitivity to 1Y 3% cap quote!

    let steps1 = [1e-6, 2e-6, 2e-6];
    let steps2 = [5e-6, 3e-5, 3e-5];
    for a in 0..3 {
        let h1 = steps1[a];
        let mut up = base_p;
        let mut dn = base_p;
        up[a] += h1;
        dn[a] -= h1;
        near(jet.d1[a], (eval_f64(up) - eval_f64(dn)) / (2.0 * h1), 2e-2);
        let h = steps2[a];
        for b in a..3 {
            let hb = steps2[b];
            let (mut pp, mut pm, mut mp, mut mm) = (base_p, base_p, base_p, base_p);
            pp[a] += h;
            pp[b] += hb;
            pm[a] += h;
            pm[b] -= hb;
            mp[a] -= h;
            mp[b] += hb;
            mm[a] -= h;
            mm[b] -= hb;
            let fd2 = (eval_f64(pp) - eval_f64(pm) - eval_f64(mp) + eval_f64(mm)) / (4.0 * h * hb);
            let tol = 1e-2 * fd2.abs().max(1000.0);
            near(jet.d2[a][b], fd2, tol);
        }
    }
}

#[test]
fn eu_hicp_thirty_year_cap_floor_grids_spline_surface_and_sloped_stripper_reprice_all_154_legs() {
    // 7 maturities (3Y..30Y) x 11 strikes (-1%..5%) matching QuantLib inflationvolatility.cpp dimensions.
    let eval = d(2007, 11, 23);
    let idx = MonthlyCpiIndex::eu_hicp();
    let dc = DayCounter::Act365Fixed;
    let cal = Arc::new(BitsetCalendar::target());
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::ModifiedFollowing,
        lag_business_days: 0,
    };
    let disc = FlatForwardCurve::new(eval, 0.043);
    let hist = MonthlyYoyHistory::empty(&idx);
    let val_dates = SwapValuationDates::at(eval);
    let v_base = yoy_vol_base_date(eval, 3, CpiInterpolation::Flat).unwrap();

    let tenors_y = [3, 5, 7, 10, 15, 20, 30];
    let mats: Vec<Date> = tenors_y.iter().map(|&y| d(2007 + y, 11, 23)).collect();
    let schedules: Vec<_> = mats
        .iter()
        .map(|&m| {
            ScheduleBuilder::new(eval, m, Period::Years(1), cal.clone())
                .convention(B::Unadjusted)
                .try_build()
                .unwrap()
        })
        .collect();

    let f_strikes = [-0.01, 0.00, 0.005, 0.01, 0.015, 0.02];
    let c_strikes = [0.02, 0.025, 0.03, 0.035, 0.04, 0.05];
    let fwd_fn = |obs: Date| {
        let t = dc.year_fraction(v_base, obs, None, None);
        0.0238 + 0.00014 * t.min(25.0)
    };
    let smile_vol = |obs: Date, k: f64| {
        let t = dc.year_fraction(v_base, obs, None, None);
        (0.0042 + 0.0035 * (-0.12 * t).exp()) * (1.0 + 18.0 * (k - 0.024).powi(2))
    };

    let mut annuities = Vec::with_capacity(mats.len());
    let mut cap_grid = vec![vec![0.0; mats.len()]; c_strikes.len()];
    let mut floor_grid = vec![vec![0.0; mats.len()]; f_strikes.len()];

    for (j, sched) in schedules.iter().enumerate() {
        for (i, &k) in c_strikes.iter().enumerate() {
            let v = DatedYoyCapFloor::from_schedule(
                sched,
                DatedYoyCapFloorTerms {
                    index: YoySwapIndex::Quoted(idx.clone()),
                    notional: 1.0,
                    yoy_tenor: Period::Years(1),
                    yoy_clock: dc.clone(),
                    yoy_payment: pay,
                    observation_lag_months: 3,
                    interpolation: CpiInterpolation::Flat,
                    gearing: 1.0,
                    spread: 0.0,
                    strikes: DatedYoyStrike::Cap(k),
                },
            )
            .unwrap()
            .price(
                eval,
                YoyHistory::Quoted(&hist),
                &disc,
                &dc,
                val_dates,
                YoyVolModel::unit_displaced_black(),
                v_base,
                &dc,
                |obs| Ok(fwd_fn(obs)),
                None,
                |obs, k_eff| Ok(smile_vol(obs, k_eff)),
            )
            .unwrap();
            if i == 0 {
                annuities.push(v.yoy_annuity);
            }
            cap_grid[i][j] = v.npv;
        }
        for (i, &k) in f_strikes.iter().enumerate() {
            let v = DatedYoyCapFloor::from_schedule(
                sched,
                DatedYoyCapFloorTerms {
                    index: YoySwapIndex::Quoted(idx.clone()),
                    notional: 1.0,
                    yoy_tenor: Period::Years(1),
                    yoy_clock: dc.clone(),
                    yoy_payment: pay,
                    observation_lag_months: 3,
                    interpolation: CpiInterpolation::Flat,
                    gearing: 1.0,
                    spread: 0.0,
                    strikes: DatedYoyStrike::Floor(k),
                },
            )
            .unwrap()
            .price(
                eval,
                YoyHistory::Quoted(&hist),
                &disc,
                &dc,
                val_dates,
                YoyVolModel::unit_displaced_black(),
                v_base,
                &dc,
                |obs| Ok(fwd_fn(obs)),
                None,
                |obs, k_eff| Ok(smile_vol(obs, k_eff)),
            )
            .unwrap();
            floor_grid[i][j] = v.npv;
        }
    }

    let surf = YoyCapFloorTermPriceSurface::from_cap_floor_grids(
        YoyTermPriceBasis {
            reference_date: eval,
            index: idx.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            clock: dc.clone(),
        },
        &mats,
        &annuities,
        None, // ATM swap rates inferred from the 2.0% cap/floor overlap!
        &c_strikes,
        &f_strikes,
        &cap_grid,
        &floor_grid,
        YoyPriceInterpolation::Spline,
        YoyPriceWings::LinearToIntrinsic,
    )
    .unwrap();

    assert_eq!(surf.strikes().len(), 11);
    let stripped = YoyOptionletStripper::strip_surface(
        &surf,
        &schedules,
        &YoyStripLegSpec {
            index: YoySwapIndex::Quoted(idx.clone()),
            yoy_tenor: Period::Years(1),
            yoy_clock: dc.clone(),
            yoy_payment: pay,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
        },
        eval,
        YoyHistory::Quoted(&hist),
        &disc,
        &dc,
        val_dates,
        YoyVolModel::unit_displaced_black(),
        v_base,
        &dc,
        |obs| Ok(fwd_fn(obs)),
        None,
        YoyOptionletStripperConfig {
            initial_slope: -0.5,
            strike_interpolation: YoyStrikeInterpolation::CubicSpline,
            flat_extrapolate_time: true,
            flat_extrapolate_strike: false,
        },
    )
    .unwrap();

    // Check Dslice at 1Y and 3Y after vol_base_date.
    for obs_y in [1, 3] {
        let sl = stripped.slice(d(2007 + obs_y, 8, 1)).unwrap();
        assert_eq!(sl.len(), 11);
        assert!(sl.iter().all(|(_, v)| v.is_finite() && *v > 0.0));
    }
    for si in 0..11 {
        let nodes = stripped.nodes_for_strike(si).unwrap();
        assert_eq!(nodes.len(), 8);
    }

    // Reprice all 7 maturities x 11 strikes x 2 sides = 154 YoY caps and floors!
    for (j, &mat) in mats.iter().enumerate() {
        for &k in surf.strikes() {
            let expected = surf.unit_prices(mat, k).unwrap();
            for (is_cap, target) in [(true, expected.cap), (false, expected.floor)] {
                let cf = DatedYoyCapFloor::from_schedule(
                    &schedules[j],
                    DatedYoyCapFloorTerms {
                        index: YoySwapIndex::Quoted(idx.clone()),
                        notional: 1.0,
                        yoy_tenor: Period::Years(1),
                        yoy_clock: dc.clone(),
                        yoy_payment: pay,
                        observation_lag_months: 3,
                        interpolation: CpiInterpolation::Flat,
                        gearing: 1.0,
                        spread: 0.0,
                        strikes: if is_cap {
                            DatedYoyStrike::Cap(k)
                        } else {
                            DatedYoyStrike::Floor(k)
                        },
                    },
                )
                .unwrap();
                let pv = price_yoy_capfloor_with_stripped_surface(
                    &cf,
                    &stripped,
                    eval,
                    YoyHistory::Quoted(&hist),
                    &disc,
                    &dc,
                    val_dates,
                    |obs| Ok(fwd_fn(obs)),
                    None,
                )
                .unwrap()
                .npv;
                near(pv, target, 1e-12);
            }
        }
    }
}
