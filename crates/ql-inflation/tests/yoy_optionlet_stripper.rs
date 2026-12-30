mod common;
use common::{d, near};
use ql_ad::{Dual2, Real};
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates};
use ql_inflation::*;
use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DayCounter, Period, ScheduleBuilder,
};
use std::sync::Arc;

fn build_quoted_yoy_cf<T: Real>(
    sched: &ql_time::Schedule,
    idx: &MonthlyCpiIndex,
    dc: &DayCounter,
    pay: SwapPayment<'_>,
    lag_months: u32,
    notional: f64,
    strikes: DatedYoyStrike<T>,
) -> DatedYoyCapFloor<T> {
    DatedYoyCapFloor::from_schedule(
        sched,
        DatedYoyCapFloorTerms {
            index: YoySwapIndex::Quoted(idx.clone()),
            notional,
            yoy_tenor: Period::Years(1),
            yoy_clock: dc.clone(),
            yoy_payment: pay,
            observation_lag_months: lag_months,
            interpolation: CpiInterpolation::Flat,
            gearing: T::one(),
            spread: T::zero(),
            strikes,
        },
    )
    .unwrap()
}

fn side_strike<T: Real>(k: f64, is_cap: bool) -> DatedYoyStrike<T> {
    if is_cap {
        DatedYoyStrike::Cap(T::from_f64(k))
    } else {
        DatedYoyStrike::Floor(T::from_f64(k))
    }
}

#[allow(clippy::too_many_arguments)]
fn assert_reprices_grid(
    surf: &YoyCapFloorTermPriceSurface<f64>,
    stripped: &StrippedYoyOptionletSurface<f64>,
    mats: &[Date],
    schedules: &[ql_time::Schedule],
    strikes: &[f64],
    idx: &MonthlyCpiIndex,
    dc: &DayCounter,
    pay: SwapPayment<'_>,
    lag_months: u32,
    as_of: Date,
    hist: &MonthlyYoyHistory,
    disc: &FlatForwardCurve<f64>,
    val_dates: SwapValuationDates,
    fwd_fn: impl Fn(Date) -> f64,
) {
    for (j, &mat) in mats.iter().enumerate() {
        for &k in strikes {
            let expected = surf.unit_prices(mat, k).unwrap();
            for (is_cap, target_pv) in [(true, expected.cap), (false, expected.floor)] {
                let cf = build_quoted_yoy_cf(
                    &schedules[j],
                    idx,
                    dc,
                    pay,
                    lag_months,
                    1.0,
                    side_strike(k, is_cap),
                );
                let repriced = price_yoy_capfloor_with_stripped_surface(
                    &cf,
                    stripped,
                    as_of,
                    YoyHistory::Quoted(hist),
                    disc,
                    dc,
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
            build_quoted_yoy_cf(&sched, &idx, &dc, pay, 3, 1.0, side_strike(k, is_cap))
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
                    let cf = build_quoted_yoy_cf(
                        &schedules[j],
                        &idx,
                        &dc,
                        pay,
                        2,
                        1.0,
                        side_strike(k, is_cap),
                    );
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
            assert_reprices_grid(
                &surf, &stripped, &mats, &schedules, strikes, &idx, &dc, pay, 2, start, &hist,
                &disc, val_dates, fwd_fn,
            );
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
                let cf = build_quoted_yoy_cf(
                    &schedules[j],
                    idx,
                    dc,
                    pay,
                    3,
                    1.0,
                    side_strike(k, is_cap),
                );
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
        let collar = build_quoted_yoy_cf(
            query_sched,
            idx,
            dc,
            pay,
            3,
            1_000_000.0,
            DatedYoyStrike::Collar {
                cap: T::from_f64(0.027),
                floor: T::from_f64(0.018),
            },
        );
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
        let price_node = |k: f64, is_cap: bool| {
            build_quoted_yoy_cf(sched, &idx, &dc, pay, 3, 1.0, side_strike(k, is_cap))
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
                .unwrap()
        };
        for (i, &k) in c_strikes.iter().enumerate() {
            let v = price_node(k, true);
            if i == 0 {
                annuities.push(v.yoy_annuity);
            }
            cap_grid[i][j] = v.npv;
        }
        for (i, &k) in f_strikes.iter().enumerate() {
            floor_grid[i][j] = price_node(k, false).npv;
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
    assert_reprices_grid(
        &surf,
        &stripped,
        &mats,
        &schedules,
        surf.strikes(),
        &idx,
        &dc,
        pay,
        3,
        eval,
        &hist,
        &disc,
        val_dates,
        fwd_fn,
    );
}
#[test]
fn yoy_stripper_retains_zero_atm_right_risk_and_base_clock() {
    type D = Dual2<1>;
    let c = D::from_value;
    let start = d(2025, 6, 15);
    let maturity = d(2026, 6, 15);
    let idx = MonthlyCpiIndex::uk_rpi();
    let hist = MonthlyYoyHistory::empty(&idx);
    let dc = DayCounter::Act365Fixed;
    let vol_dc = DayCounter::Act360IncludeLast;
    let disc = FlatForwardCurve::new(start, c(-0.02));
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let sched = ScheduleBuilder::new(start, maturity, Period::Years(1), cal.clone())
        .convention(B::Unadjusted)
        .try_build()
        .unwrap();
    let leg = YoyStripLegSpec {
        index: YoySwapIndex::Quoted(idx.clone()),
        yoy_tenor: Period::Years(1),
        yoy_clock: dc.clone(),
        yoy_payment: SwapPayment {
            calendar: &cal,
            convention: B::Unadjusted,
            lag_business_days: 0,
        },
        observation_lag_months: 2,
        interpolation: CpiInterpolation::Flat,
    };
    let base = yoy_vol_base_date(start, 2, CpiInterpolation::Flat).unwrap();
    let t: f64 = 366. / 360.;
    let alpha = 1. - 0.1 * t;
    let k = 0.02;
    let discounted_vega = 0.02_f64.exp() * (t / std::f64::consts::TAU).sqrt();
    let other_lag = YoyCapFloorTermPriceSurface::new(
        YoyTermPriceBasis {
            reference_date: start,
            index: idx.clone(),
            lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            clock: dc.clone(),
        },
        vec![YoyTermPriceSlice {
            maturity,
            annuity: c(0.02_f64.exp()),
            atm_swap_rate: Some(c(k)),
            quotes: vec![YoyTermPriceQuote {
                annual_strike: k,
                is_cap: true,
                unit_price: c(0.01),
            }],
        }],
        YoyPriceInterpolation::Bilinear,
        YoyPriceWings::Bounded,
    )
    .unwrap();
    assert!(matches!(
        YoyOptionletStripper::strip_surface(
            &other_lag,
            std::slice::from_ref(&sched),
            &leg,
            start,
            YoyHistory::Quoted(&hist),
            &disc,
            &dc,
            SwapValuationDates::at(start),
            YoyVolModel::Bachelier,
            base,
            &vol_dc,
            |_| Ok(c(k)),
            None,
            YoyOptionletStripperConfig::default(),
        ),
        Err(YoyOptionletStripError::InvalidConfig)
    ));
    for sigma in [0., 1e-24, 0.015] {
        let quote = D::variable(sigma * discounted_vega, 0);
        let surface = YoyOptionletStripper::strip_term_quotes(
            &[maturity],
            std::slice::from_ref(&sched),
            &leg,
            &[(k, vec![(true, quote)])],
            start,
            YoyHistory::Quoted(&hist),
            &disc,
            &dc,
            SwapValuationDates::at(start),
            YoyVolModel::Bachelier,
            base,
            &vol_dc,
            |_| Ok(c(k)),
            None,
            YoyOptionletStripperConfig {
                initial_slope: 0.1,
                ..Default::default()
            },
        )
        .unwrap();
        let value = surface.nodes_for_strike(0).unwrap()[1].volatility;
        near(value.val, sigma, 1e-12 * sigma);
        near(value.d1[0], 1. / discounted_vega, 1e-12);
        near(value.d2[0][0], 0., 1e-10);
        let at_base = surface.volatility(base, c(k)).unwrap();
        near(at_base.val, alpha * sigma, 1e-12 * sigma);
        near(at_base.d1[0], alpha / discounted_vega, 1e-12);
    }
}

#[test]
fn yoy_term_surface_arbitrage_checks_are_relative_to_annuity() {
    let today = d(2025, 1, 1);
    let basis = YoyTermPriceBasis {
        reference_date: today,
        index: MonthlyCpiIndex::uk_rpi(),
        lag_months: 3,
        interpolation: CpiInterpolation::Flat,
        clock: DayCounter::Act365Fixed,
    };
    let almost_minus_one = (-1_f64).next_up();
    for (annuity, forward, annual_strike, is_cap, unit_price) in [
        (1., 0.03, 0.02, true, 0.),
        (1e-18, 0.03, 0.02, true, 0.),
        (1., 0.03, almost_minus_one, false, 1e-14),
        (1., almost_minus_one, 0.03, true, 1e-14),
    ] {
        let result = YoyCapFloorTermPriceSurface::new(
            basis.clone(),
            vec![YoyTermPriceSlice {
                maturity: d(2026, 1, 1),
                annuity,
                atm_swap_rate: Some(forward),
                quotes: vec![YoyTermPriceQuote {
                    annual_strike,
                    is_cap,
                    unit_price,
                }],
            }],
            YoyPriceInterpolation::Bilinear,
            YoyPriceWings::Bounded,
        );
        assert!(matches!(result, Err(YoyTermPriceError::StaticArbitrage)));
    }
}
fn yoy_basis() -> YoyTermPriceBasis {
    YoyTermPriceBasis {
        reference_date: d(2025, 1, 1),
        index: MonthlyCpiIndex::uk_rpi(),
        lag_months: 2,
        interpolation: CpiInterpolation::Flat,
        clock: DayCounter::Act365Fixed,
    }
}

fn disjoint_yoy_atm<T: Real>(q: T) -> Result<T, YoyTermPriceError> {
    let c = T::from_f64;
    let maturity = d(2026, 1, 1);
    let quotes = [
        (false, 0., c(0.001)),
        (false, 0.01, c(0.003)),
        (true, 0.03, c(0.003)),
        (true, 0.04, q),
    ]
    .map(|(is_cap, annual_strike, unit_price)| YoyTermPriceQuote {
        is_cap,
        annual_strike,
        unit_price,
    });
    let surface = YoyCapFloorTermPriceSurface::new(
        yoy_basis(),
        vec![YoyTermPriceSlice {
            maturity,
            annuity: c(1.),
            atm_swap_rate: None,
            quotes: quotes.to_vec(),
        }],
        YoyPriceInterpolation::Bilinear,
        YoyPriceWings::Bounded,
    )?;
    surface.atm_yoy_swap_rate(maturity)
}

#[test]
fn nested_yoy_atm_risk_matches_the_end_secant_intersection() {
    use ql_ad::{Jet1, TapeScope};

    // S(q) = 0.03 - 0.004 / (0.2 - (q - 0.003)/0.01).
    let s = disjoint_yoy_atm(Jet1::<Dual2<1>>::variable(Dual2::variable(0.001, 0))).unwrap();
    near(s.val(), 0.02, 1e-14);
    near(s.dv.val, -2.5, 1e-12);
    near(s.dv.d1[0], -1250., 1e-10);
    near(s.dv.d2[0][0], -937500., 1e-8);

    let _guard = TapeScope::guard();
    let (price, parallel) = TapeScope::with_active(|t| (t.input(0.001), t.input(0.005)));
    let atm = disjoint_yoy_atm(price).unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        disjoint_yoy_atm(parallel),
        Err(YoyTermPriceError::Parity)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    near(TapeScope::gradient_from(atm).gradient(price), -2.5, 1e-12);
}

#[test]
fn off_grid_yoy_swap_rate_and_cap_floor_parity_use_the_same_annuity() {
    type D = Dual2<1>;
    let c = D::from_value;
    let quote = |y, a, r: D| YoyTermPriceSlice {
        maturity: d(y, 1, 1),
        annuity: c(a),
        atm_swap_rate: Some(r),
        quotes: vec![YoyTermPriceQuote {
            annual_strike: 0.02,
            is_cap: true,
            unit_price: (r - 0.02).max_val(D::zero()) * a,
        }],
    };
    let mid = d(2027, 1, 1);
    for mode in [
        YoyPriceInterpolation::Bilinear,
        YoyPriceInterpolation::Spline,
    ] {
        let q = vec![
            quote(2026, 1., c(0.01)),
            quote(2028, 3., D::variable(0.03, 0)),
        ];
        let s =
            YoyCapFloorTermPriceSurface::new(yoy_basis(), q, mode, YoyPriceWings::Bounded).unwrap();
        let pv = s.unit_prices(mid, c(0.02)).unwrap();
        let r = s.atm_yoy_swap_rate(mid).unwrap();
        near(r.val, 0.025, 1e-15);
        near(r.d1[0], 0.75, 1e-15);
        near(pv.atm_swap_rate.val, r.val, 1e-15);
        near(pv.atm_swap_rate.d1[0], r.d1[0], 1e-15);
        near((pv.cap - pv.floor).val, 2. * (r.val - 0.02), 1e-15);
    }
}
#[test]
fn distinct_yoy_strikes_are_preserved_and_bounded_queries_are_exact() {
    let maturity = d(2026, 1, 1);
    let k = 0.02_f64;
    let make = |ks: Vec<f64>| {
        YoyCapFloorTermPriceSurface::new(
            yoy_basis(),
            vec![YoyTermPriceSlice {
                maturity,
                annuity: 1.,
                atm_swap_rate: Some(0.019),
                quotes: ks
                    .into_iter()
                    .map(|annual_strike| YoyTermPriceQuote {
                        annual_strike,
                        is_cap: true,
                        unit_price: 0.,
                    })
                    .collect(),
            }],
            YoyPriceInterpolation::Bilinear,
            YoyPriceWings::Bounded,
        )
        .unwrap()
    };
    let two = make(vec![k, k.next_up()]);
    assert_eq!(two.strikes(), &[k, k.next_up()]);
    assert!(matches!(
        make(vec![k]).unit_prices(maturity, k.next_up()),
        Err(YoyTermPriceError::OutsideDomain)
    ));
}
#[test]
fn large_yoy_annuity_cancels_before_pricing_or_returns_a_typed_error() {
    for mode in [
        YoyPriceInterpolation::Bilinear,
        YoyPriceInterpolation::Spline,
    ] {
        let q = [2026, 2028, 2030].map(|y| YoyTermPriceSlice {
            maturity: d(y, 1, 1),
            annuity: 1e308,
            atm_swap_rate: Some(3.),
            quotes: [3., 3.01]
                .map(|annual_strike| YoyTermPriceQuote {
                    annual_strike,
                    is_cap: true,
                    unit_price: 0.,
                })
                .to_vec(),
        });
        let s = YoyCapFloorTermPriceSurface::new(
            yoy_basis(),
            q.to_vec(),
            mode,
            YoyPriceWings::LinearToIntrinsic,
        )
        .unwrap();
        let p = s.unit_prices(d(2027, 1, 1), 3.).unwrap();
        near(p.atm_swap_rate, 3., 1e-14);
        assert_eq!((p.cap, p.floor), (0., 0.));
        assert!(s.unit_prices(d(2026, 1, 1), 1e308).is_err());
    }
}
#[test]
fn yoy_strip_accepts_a_zero_business_time_coupon_before_a_live_pillar() {
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let today = d(2025, 8, 30);
    let mat = d(2026, 11, 15);
    let vol_dc = DayCounter::Business252(cal.clone());
    let dc = DayCounter::Act365Fixed;
    let idx = MonthlyCpiIndex::uk_rpi();
    let history = MonthlyYoyHistory::empty(&idx);
    let disc = FlatForwardCurve::new(today, 0.);
    let sched = ScheduleBuilder::new(d(2024, 11, 15), mat, Period::Years(1), cal.clone())
        .convention(B::Unadjusted)
        .termination_convention(B::Unadjusted)
        .try_build()
        .unwrap();
    let spec = YoyStripLegSpec {
        index: YoySwapIndex::Quoted(idx.clone()),
        yoy_tenor: Period::Years(1),
        yoy_clock: dc.clone(),
        yoy_payment: SwapPayment {
            calendar: &cal,
            convention: B::Unadjusted,
            lag_business_days: 0,
        },
        observation_lag_months: 2,
        interpolation: CpiInterpolation::Flat,
    };
    let expiry = vol_dc.year_fraction(today, d(2026, 9, 1), None, None);
    assert_eq!(vol_dc.year_fraction(today, d(2025, 9, 1), None, None), 0.);
    let k = 0.02;
    let q = 0.1 * (expiry / std::f64::consts::TAU).sqrt();
    let surface = YoyOptionletStripper::strip_term_quotes(
        &[mat],
        std::slice::from_ref(&sched),
        &spec,
        &[(k, vec![(true, q)])],
        today,
        YoyHistory::Quoted(&history),
        &disc,
        &dc,
        SwapValuationDates::at(today),
        YoyVolModel::Bachelier,
        today,
        &vol_dc,
        |_| Ok(k),
        None,
        YoyOptionletStripperConfig::default(),
    )
    .unwrap();
    near(
        surface.nodes_for_strike(0).unwrap()[1].volatility,
        0.1,
        1e-14,
    );
    assert!(surface.volatility(d(2026, 9, 1), k.next_up()).is_err());
}
#[test]
fn out_of_range_lags_fail_consistently_for_linear_and_flat_terms() {
    for mode in [CpiInterpolation::Flat, CpiInterpolation::Linear] {
        assert!(yoy_vol_base_date(d(2025, 1, 1), i32::MAX as u32, mode).is_err());
        assert!(cpi_vol_observation_date(d(2025, 1, 1), i32::MAX as u32, mode).is_err());
    }
    assert_eq!(
        yoy_vol_base_date(d(2024, 3, 31), 1, CpiInterpolation::Linear).unwrap(),
        d(2024, 2, 29)
    );
}
fn strip_one_year_normal_caplet<T: Real>(k: f64, premium: T) -> T {
    strip_flat_term(
        d(2026, 1, 1),
        T::zero(),
        k,
        true,
        premium,
        YoyVolModel::Bachelier,
        T::zero(),
    )
    .unwrap()
}

fn strip_flat_term<T: Real>(
    mat: Date,
    forward: T,
    k: f64,
    cap: bool,
    premium: T,
    model: YoyVolModel<T>,
    rate: T,
) -> Result<T, YoyOptionletStripError> {
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let today = d(2025, 1, 1);

    let dc = DayCounter::Act365Fixed;
    let idx = MonthlyCpiIndex::uk_rpi();
    let history = MonthlyYoyHistory::empty(&idx);
    let disc = FlatForwardCurve::new(today, rate);
    let sched = ScheduleBuilder::new(today, mat, Period::Years(1), cal.clone())
        .convention(B::Unadjusted)
        .termination_convention(B::Following)
        .try_build()
        .unwrap();
    let spec = YoyStripLegSpec {
        index: YoySwapIndex::Quoted(idx.clone()),
        yoy_tenor: Period::Years(1),
        yoy_clock: dc.clone(),
        yoy_payment: SwapPayment {
            calendar: &cal,
            convention: B::Unadjusted,
            lag_business_days: 0,
        },
        observation_lag_months: 2,
        interpolation: CpiInterpolation::Flat,
    };
    let s = YoyOptionletStripper::strip_term_quotes(
        &[mat],
        std::slice::from_ref(&sched),
        &spec,
        &[(k, vec![(cap, premium)])],
        today,
        YoyHistory::Quoted(&history),
        &disc,
        &dc,
        SwapValuationDates::at(today),
        model,
        d(2024, 11, 1),
        &dc,
        |_| Ok(forward),
        None,
        YoyOptionletStripperConfig::default(),
    )?;
    Ok(s.nodes_for_strike(0).unwrap()[1].volatility)
}

#[test]
fn tiny_yoy_otm_premium_identifies_the_whole_optionlet_volatility() {
    for k in [1e-14, 1e-20, 1e-100, 1e-260] {
        let q = k * 0.004245351308414819;
        near(strip_one_year_normal_caplet(k, q) / k, 0.5, 1e-13);
    }
}

#[test]
fn nested_yoy_stripped_volatility_matches_inverse_bachelier_risk() {
    let q = ql_ad::Jet1::<Dual2<1>>::variable(Dual2::variable(0.02 * 0.004245351308414819, 0));
    let v = strip_one_year_normal_caplet(0.02, q);
    // At K = 2σ the premium derivatives are φ(2) times 1, 4/σ and 4/σ².
    let vega = Real::norm_pdf(2.);
    near(v.val(), 0.01, 1e-14);
    near(v.dv.val * vega, 1., 1e-12);
    near(v.dv.d1[0] * 0.01 * vega.powi(2), -4., 1e-12);
    near(v.dv.d2[0][0] * 0.01_f64.powi(2) * vega.powi(3), 44., 1e-11);
}

#[test]
fn positive_flat_wing_quotes_require_an_impossible_yoy_distribution() {
    // A positive put (call) implies positive probability below (above)
    // that strike, so the adjacent outside-tail secant cannot be flat.
    for cap in [false, true] {
        let ks = if cap { [0.05, 0.10] } else { [-0.10, -0.05] };
        let q = YoyTermPriceSlice {
            maturity: d(2026, 1, 1),
            annuity: 1.,
            atm_swap_rate: Some(0.),
            quotes: ks
                .map(|annual_strike| YoyTermPriceQuote {
                    annual_strike,
                    is_cap: cap,
                    unit_price: 0.01,
                })
                .to_vec(),
        };
        let res = YoyCapFloorTermPriceSurface::new(
            yoy_basis(),
            vec![q],
            YoyPriceInterpolation::Bilinear,
            YoyPriceWings::Bounded,
        );
        assert!(matches!(res, Err(YoyTermPriceError::StaticArbitrage)));
    }
}

#[test]
fn yoy_strip_requires_matching_maturity_annuity_and_forward_and_restores_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let t = TapeVar::<f64>::from_f64;
    let basis = yoy_basis();
    let start = basis.reference_date;
    let mat = d(2026, 1, 1);
    let idx = basis.index.clone();
    let hist = MonthlyYoyHistory::empty(&idx);
    let dc = &basis.clock;
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let sched = ScheduleBuilder::new(start, mat, Period::Years(1), cal.clone())
        .convention(B::Unadjusted)
        .termination_convention(B::Unadjusted)
        .try_build()
        .unwrap();
    let spec = YoyStripLegSpec {
        index: YoySwapIndex::Quoted(idx.clone()),
        yoy_tenor: Period::Years(1),
        yoy_clock: dc.clone(),
        yoy_payment: SwapPayment {
            calendar: &cal,
            convention: B::Unadjusted,
            lag_business_days: 0,
        },
        observation_lag_months: 2,
        interpolation: CpiInterpolation::Flat,
    };
    let input = |v| TapeScope::with_active(|t| t.input(v));
    let rate = input(0.);
    let disc = FlatForwardCurve::new(start, rate);
    let active = input(0.005);
    let redundant_floor = input(0.005);
    for (maturity, annuity, forward, strike, side) in [
        (d(2027, 1, 1), 1., 0.02, 0.02, None),
        (mat, 2., 0.02, 0.02, None),
        (mat, 1., 0.01, 0.02, None),
        (mat, 1., 0.02, 0.02, None),
        (mat, 1., 0.02, 0.018, Some(true)),
        (mat, 1., 0.02, 0.022, Some(false)),
        (mat, 1., 0.02, 0.02, Some(false)),
    ] {
        let f = input(forward);
        let surface = YoyCapFloorTermPriceSurface::new(
            basis.clone(),
            vec![YoyTermPriceSlice {
                maturity,
                annuity: t(annuity),
                atm_swap_rate: Some(t(0.02)),
                quotes: [true, false]
                    .into_iter()
                    .filter(|&call| side.is_none_or(|s| s == call))
                    .map(|is_cap| YoyTermPriceQuote {
                        annual_strike: strike,
                        is_cap,
                        unit_price: if side.is_none() && !is_cap {
                            redundant_floor
                        } else {
                            active
                        },
                    })
                    .collect(),
            }],
            YoyPriceInterpolation::Bilinear,
            YoyPriceWings::Bounded,
        )
        .unwrap();
        let size = TapeScope::with_active(|t| t.len());
        let stripped = YoyOptionletStripper::strip_surface(
            &surface,
            std::slice::from_ref(&sched),
            &spec,
            start,
            YoyHistory::Quoted(&hist),
            &disc,
            dc,
            SwapValuationDates::at(start),
            YoyVolModel::Bachelier,
            d(2024, 11, 1),
            dc,
            |_| Ok(f),
            None,
            YoyOptionletStripperConfig::default(),
        );
        if (maturity, annuity, forward) == (mat, 1., 0.02) {
            let v = stripped.unwrap().nodes_for_strike(0).unwrap()[1].volatility;
            if side.is_none() {
                near(v.val(), 0.005 * std::f64::consts::TAU.sqrt(), 1e-14);
                near(
                    TapeScope::gradient_from(v).gradient(active),
                    std::f64::consts::TAU.sqrt(),
                    1e-13,
                );
            }
            // Reprice exactly the supplied side, with the par level held
            // in a separate market coordinate from the forecast.
            let mark = (-rate).exp()
                * YoyVolModel::Bachelier
                    .unit_price(f, t(strike), 1., v, side.unwrap_or(true))
                    .unwrap();
            near(mark.val(), active.val(), 1e-14);
            let grad = TapeScope::gradient_from(mark);
            near(grad.gradient(active), 1., 1e-13);
            for axis in [rate, f, redundant_floor] {
                near(grad.gradient(axis), 0., 1e-13);
            }
        } else {
            assert!(matches!(
                stripped,
                Err(YoyOptionletStripError::InvalidConfig)
            ));
            assert_eq!(size, TapeScope::with_active(|t| t.len()));
        }
    }
}

#[test]
fn finite_yoy_time_values_are_not_replaced_by_zero_or_an_artificial_volatility_cap() {
    let q = 0.1_f64 + 1e-15;
    let sigma = strip_one_year_normal_caplet(-0.1, q);
    let actual = YoyVolModel::Bachelier
        .unit_price(0., -0.1, 1., sigma, false)
        .unwrap();
    near(actual / (q - 0.1), 1., 1e-13);
    for cash in [20., 1e80] {
        let vol = strip_one_year_normal_caplet(0., Dual2::<1>::variable(cash, 0));
        near(vol.val / cash, std::f64::consts::TAU.sqrt(), 1e-13);
        near(vol.d1[0], std::f64::consts::TAU.sqrt(), 1e-13);
        assert_eq!(vol.d2[0][0], 0.);
    }
}

#[test]
fn yoy_strike_spline_preserves_positive_digital_and_butterfly_values() {
    let maturity = d(2026, 1, 1);
    let knots = [(0., 0.03), (0.02, 0.015), (0.04, 0.013), (0.06, 0.012)];
    let build = |knots: &[(f64, f64)]| {
        let quotes = knots
            .iter()
            .copied()
            .map(|(annual_strike, unit_price)| YoyTermPriceQuote {
                annual_strike,
                is_cap: true,
                unit_price,
            })
            .collect();
        YoyCapFloorTermPriceSurface::new(
            yoy_basis(),
            vec![YoyTermPriceSlice {
                maturity,
                annuity: 1.,
                atm_swap_rate: Some(0.02),
                quotes,
            }],
            YoyPriceInterpolation::Spline,
            YoyPriceWings::LinearToIntrinsic,
        )
        .unwrap()
    };
    // At a zero wing premium the outer derivative is intrinsic. An
    // admissible natural segment can stay cubic up to that boundary.
    let smooth = build(&[(0., 0.02), (0.02, 0.005), (0.04, 0.)]);
    near(smooth.cap_price(maturity, 0.01).unwrap(), 0.0115625, 1e-16);
    let s = build(&knots);
    for (k, c) in knots {
        near(s.cap_price(maturity, k).unwrap(), c, 1e-16);
    }
    let mut prev = -1.;
    for i in -39..=360 {
        let k = f64::from(i) * 0.001;
        let price = s.unit_prices(maturity, k).unwrap();
        let a = s.cap_price(maturity, k - 0.001).unwrap();
        near(price.cap - price.floor, 0.02 - k, 1e-16);
        let slope = (price.cap - a) / 0.001;
        assert!(
            slope >= prev - 1e-12 && slope <= 1e-12,
            "{k}: {prev} to {slope}"
        );
        prev = slope;
    }
}

#[test]
fn spline_time_weights_preserve_butterflies_and_leave_admissible_cells_cubic() {
    type D = Dual2<1>;
    let c = D::from_f64;
    let slices = [1, 2, 3].map(|i| {
        let a = f64::from(i);
        let mid = if i < 3 {
            c(0.02 * a)
        } else {
            D::variable(0.045, 0)
        };
        YoyTermPriceSlice {
            maturity: d(2025 + i, 1, 1),
            annuity: c(a),
            atm_swap_rate: Some(c(0.02)),
            quotes: [(0., c(0.03 * a)), (0.02, mid), (0.04, c(0.01 * a))]
                .map(|(annual_strike, unit_price)| YoyTermPriceQuote {
                    annual_strike,
                    is_cap: true,
                    unit_price,
                })
                .to_vec(),
        }
    });
    for wings in [YoyPriceWings::Bounded, YoyPriceWings::LinearToIntrinsic] {
        let surface = YoyCapFloorTermPriceSurface::new(
            yoy_basis(),
            slices.to_vec(),
            YoyPriceInterpolation::Spline,
            wings,
        )
        .unwrap();
        let cap = |m, k| surface.cap_price(m, c(k)).unwrap();
        let early = d(2026, 7, 1);
        let [a, b, e] = [0., 0.02, 0.04].map(|k| cap(early, k));
        // The first two slices have zero curvature. A negative weight on
        // the third would yield a negative butterfly here.
        near((a + e - 2. * b).val, 0., 1e-16);
        near(b.d1[0], 0., 1e-16);
        // The next interval has a positive butterfly. Natural cubic
        // second derivative on the shared maturity knot is -0.0225.
        let w = 181_f64 / 365.;
        let mid = cap(d(2027, 7, 1), 0.02);
        let z = 1. - w;
        near(
            mid.val,
            0.04 + 0.005 * w + (z - z.powi(3)) * 0.0225 / 6.,
            1e-15,
        );
        near(mid.d1[0], w - (z - z.powi(3)) / 4., 1e-14);
        if wings == YoyPriceWings::Bounded {
            let quarter = cap(d(2028, 1, 1), 0.01);
            near(quarter.val, 0.0675 - 0.045 / 16., 1e-15);
            near(quarter.d1[0], 0.5 + 3. / 16., 1e-14);
        }
    }
}

#[test]
fn discounted_normal_and_black_quotes_retain_their_units_and_derivatives() {
    type D = Dual2<1>;
    let c = D::from_f64;
    let sigma = 0.1_f64;
    for model in [
        YoyVolModel::Bachelier,
        YoyVolModel::Black,
        YoyVolModel::unit_displaced_black(),
    ] {
        let (price, vega, curve) = if model == YoyVolModel::Bachelier {
            (sigma * 0_f64.norm_pdf(), 0_f64.norm_pdf(), 0.)
        } else {
            let f = if model == YoyVolModel::Black {
                0.02
            } else {
                1.02
            };
            (
                f * (2. * (sigma / 2.).norm_cdf() - 1.),
                f * (sigma / 2.).norm_pdf(),
                sigma / 4.,
            )
        };
        for r in [-180_f64, 0., 180.] {
            for cap in [true, false] {
                let target = D::variable(price, 0) * (-r).exp();
                let iv = strip_flat_term(d(2026, 1, 1), c(0.02), 0.02, cap, target, model, c(r))
                    .unwrap();
                near(iv.val, sigma, 1e-13);
                near(iv.d1[0] * vega, 1., 1e-12);
                near(iv.d2[0][0] * vega * vega, curve, 1e-12);
            }
        }
    }
}

#[test]
fn shifted_yoy_cash_reprices_each_side_at_the_displayed_price_limit() {
    type D = Dual2<1>;
    let c = D::from_value;
    let mat = d(2026, 1, 1);
    // 130-digit inversions using the unrounded shifted inputs at expiry.
    for (a, b, shift, sigma, dq) in [
        (
            0.02_f64,
            0.02,
            1.,
            16.443346064980105,
            1.1715331054401265e15,
        ),
        (1.3, 0.2, 0.5, 16.446416357687507, 1.079860170216516e15),
        (0.2, 1.3, 0.5, 16.515255813976417, 1.4339756938753045e15),
    ] {
        for (f, k, call) in [(a, b, true), (b, a, false)] {
            let solve = |cash| {
                strip_flat_term(
                    mat,
                    c(f),
                    k,
                    call,
                    cash,
                    YoyVolModel::ShiftedBlack { shift: c(shift) },
                    c(0.),
                )
            };
            let bound = a + shift;
            let v = solve(D::variable(bound.next_down(), 0)).unwrap();
            near(v.val, sigma, 1e-12);
            near(v.d1[0] / dq, 1., 1e-11);
            assert!(matches!(
                solve(c(bound)),
                Err(YoyOptionletStripError::PriceAboveBound { .. })
            ));
        }
    }
}

#[test]
fn sparse_black_tail_and_singular_optionlets_are_checked() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let input = |x| TapeScope::with_active(|t| t.input(x));
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let mat = d(2027, 1, 1);
    // For one- and two-year ATM caplets the shortfall from 2F equals
    // F [erfc(sigma / sqrt(8)) + erfc(sigma / 2)]. The displaced
    // level in the cash equation is 1 + binary64(0.02) at 130 digits.
    // The displayed limit still uses the rounded sum.
    for (model, f, sigma) in [
        (YoyVolModel::Black, 0.02_f64, 16.311552180011383),
        (YoyVolModel::unit_displaced_black(), 1.02, 16.27629758965659),
    ] {
        let q = input((2. * f).next_down());
        let iv = strip_flat_term(mat, c(0.02), 0.02, true, q, model, c(0.)).unwrap();
        near(iv.val(), sigma, 1e-13);
        let rt = 2_f64.sqrt();
        let vega = f * ((sigma / 2.).norm_pdf() + rt * (sigma / rt).norm_pdf());
        near(TapeScope::gradient_from(iv).gradient(q) * vega, 1., 1e-12);
        let bound = input(2. * f);
        TapeScope::set_mark();
        let before = state();
        assert!(matches!(
            strip_flat_term(mat, c(0.02), 0.02, true, bound, model, c(0.)),
            Err(YoyOptionletStripError::PriceAboveBound { .. })
        ));
        assert_eq!(state(), before);
    }
    // A one-year ITM quote needs the same check in its original units.
    let bound = 1.1_f64;
    for (f, k, call) in [(bound, 0.2, true), (0.2, bound, false)] {
        let solve = |p| strip_flat_term(d(2026, 1, 1), f, k, call, p, YoyVolModel::Black, 0.);
        near(solve(bound.next_down()).unwrap(), 16.234970031338264, 1e-13);
        assert!(matches!(
            solve(bound),
            Err(YoyOptionletStripError::PriceAboveBound { .. })
        ));
    }
    let zero = input(0.);
    let before = state();
    for model in [YoyVolModel::Bachelier, YoyVolModel::unit_displaced_black()] {
        assert!(matches!(
            strip_flat_term(mat, c(0.), 0.02, true, zero, model, c(0.)),
            Err(YoyOptionletStripError::NoConvergence { .. })
        ));
        assert_eq!(state(), before);
    }
    assert!(matches!(
        strip_flat_term(mat, c(0.02), 0., true, c(0.04), YoyVolModel::Black, c(0.)),
        Err(YoyOptionletStripError::Optionlet(
            ql_vol::OptionletError::NotIdentified
        ))
    ));
    assert_eq!(state(), before);
}

#[test]
fn raw_maturity_can_roll_differently_from_regular_coupon_dates() {
    let sigma = 0.1;
    // Saturday December 27 rolls to Monday. The coupon accrues 362
    // days from Jan 1, but the lagged October observation has 334 days.
    let price = sigma * (334. / 365. / std::f64::consts::TAU).sqrt() * (362. / 365.);
    let got = strip_flat_term(
        d(2025, 12, 27),
        0.,
        0.,
        true,
        price,
        YoyVolModel::Bachelier,
        0.,
    )
    .unwrap();
    near(got, sigma, 1e-14);
}
