use ql_ad::{Dual, Dual2, Real};
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates, YieldTermStructure};
use ql_inflation::*;
use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder, Thirty360Convention,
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

struct QlUkYoyFixture {
    eval_date: Date,
    cal: Arc<BitsetCalendar>,
    dc: DayCounter,
    idx: MonthlyCpiIndex,
    history: MonthlyCpiHistory,
    discount: FlatForwardCurve<f64>,
    discount_dc: DayCounter,
    yoy_curve: MonthlyYoyCurve<f64>,
}

fn build_ql_uk_fixture() -> QlUkYoyFixture {
    let cal = Arc::new(BitsetCalendar::uk_settlement());
    let eval_date = cal.adjust(d(2007, 8, 13), B::ModifiedFollowing);
    assert_eq!(eval_date, d(2007, 8, 13));
    let dc = DayCounter::Thirty360(Thirty360Convention::BondBasis);
    let discount_dc = DayCounter::ActActIsda;
    let discount = FlatForwardCurve::new(eval_date, 0.05);

    // Historical UK RPI fixings Jan 2005 .. Jun 2007 (30 months).
    let fix_data = [
        189.9, 189.6, 190.5, 191.6, 192.0, 192.2, 192.2, 192.6, 193.1, 193.3, 193.6, 194.1, 193.4,
        194.2, 195.0, 196.5, 197.7, 198.5, 198.5, 199.2, 200.1, 200.4, 201.1, 202.7, 201.6, 203.1,
        204.4, 205.4, 206.2, 207.3,
    ];
    let idx = MonthlyCpiIndex::uk_rpi();
    let levels: Vec<(Date, f64)> = fix_data
        .iter()
        .enumerate()
        .map(|(i, &v)| (cpi_month_offset(d(2005, 1, 1), i as i32).unwrap(), v))
        .collect();
    let history = MonthlyCpiHistory::try_new(&idx, levels).unwrap();

    let yy_data = [
        (d(2008, 8, 13), 0.0295),
        (d(2009, 8, 13), 0.0295),
        (d(2010, 8, 13), 0.0293),
        (d(2011, 8, 15), 0.02955),
        (d(2012, 8, 13), 0.02945),
        (d(2013, 8, 13), 0.02985),
        (d(2014, 8, 13), 0.0301),
        (d(2015, 8, 13), 0.03035),
        (d(2016, 8, 13), 0.03055),
        (d(2017, 8, 13), 0.03075),
        (d(2019, 8, 13), 0.03105),
        (d(2022, 8, 15), 0.03135),
        (d(2027, 8, 13), 0.03155),
        (d(2032, 8, 13), 0.03145),
        (d(2037, 8, 13), 0.03145),
    ];

    let pay = SwapPayment {
        calendar: &cal,
        convention: B::ModifiedFollowing,
        lag_business_days: 0,
    };
    let mut helpers = Vec::with_capacity(yy_data.len());
    for &(mat, quote) in &yy_data {
        let sched = ScheduleBuilder::new(eval_date, mat, Period::Years(1), cal.clone())
            .convention(B::Unadjusted)
            .termination_convention(B::Unadjusted)
            .rule(DateGenerationRule::Backward)
            .try_build()
            .unwrap();
        let swap = DatedYoySwap::from_schedules(
            &sched,
            &sched,
            DatedYoySwapTerms {
                index: YoySwapIndex::Ratio(idx.clone()),
                side: InflationSwapSide::PayFixed,
                notional: 1.0,
                fixed_tenor: Period::Years(1),
                yoy_tenor: Period::Years(1),
                fixed_clock: dc.clone(),
                yoy_clock: dc.clone(),
                fixed_payment: pay,
                yoy_payment: pay,
                observation_lag_months: 2,
                interpolation: CpiInterpolation::Flat,
            },
        )
        .unwrap();
        helpers.push(DatedYoyRateHelper::new(swap, quote, MonthlyYoyPillar::LastUsed).unwrap());
    }

    let mkt = MonthlyYoyMarket {
        as_of: eval_date,
        history: YoyHistory::Ratio(&history),
        discount: &discount,
        discount_clock: &discount_dc,
        dates: SwapValuationDates::at(eval_date),
        forecast_cpi: None,
    };
    let terms = MonthlyYoyTerms {
        reference_date: eval_date,
        base_month: d(2007, 6, 1), // lastFixingDate() for Jan 2005 .. Jun 2007 UK RPI
        base_rate: yy_data[0].1,
        clock: dc.clone(),
        extrapolation: MonthlyYoyExtrapolation::Linear,
    };
    let cal_yoy = MonthlyYoyCalibration::fit(terms, &mkt, &helpers).unwrap();

    QlUkYoyFixture {
        eval_date,
        cal,
        dc,
        idx,
        history,
        discount,
        discount_dc,
        yoy_curve: cal_yoy.curve,
    }
}

#[test]
fn quantlib_cached_yoy_cap_floor_values_parity_and_collar_consistency() {
    let f = build_ql_uk_fixture();
    let sched_5y =
        ScheduleBuilder::new(f.eval_date, d(2012, 8, 13), Period::Years(1), f.cal.clone())
            .convention(B::Unadjusted)
            .termination_convention(B::Unadjusted)
            .rule(DateGenerationRule::Forward)
            .try_build()
            .unwrap();
    let pay = SwapPayment {
        calendar: &f.cal,
        convention: B::ModifiedFollowing,
        lag_business_days: 0,
    };
    let val_dates = SwapValuationDates::at(f.eval_date);
    let vol_base = yoy_vol_base_date(f.eval_date, 2, CpiInterpolation::Flat).unwrap();
    assert_eq!(vol_base, d(2007, 6, 1));

    // Exact compiled C++ QuantLib 2bcbddf 5Y UK RPI YoY CapFloor values
    // (Monthly, lag = 2M, Flat, 30/360 BondBasis, K = 2.95%, vol = 1%, N = 1e6).
    let cached = [
        (
            YoyVolModel::Black,
            1029.414966982561,
            1245.114505925285,
            1e-8,
        ),
        (
            YoyVolModel::unit_displaced_black(),
            29061.13903689628,
            29276.8385758395,
            1e-7,
        ),
        (
            YoyVolModel::Bachelier,
            28226.95868503684,
            28442.65822397956,
            1e-7,
        ),
    ];

    for (model, exp_cap, exp_floor, tol) in cached {
        let build = |strikes| {
            DatedYoyCapFloor::from_schedule(
                &sched_5y,
                DatedYoyCapFloorTerms {
                    index: YoySwapIndex::Ratio(f.idx.clone()),
                    notional: 1_000_000.0,
                    yoy_tenor: Period::Years(1),
                    yoy_clock: f.dc.clone(),
                    yoy_payment: pay,
                    observation_lag_months: 2,
                    interpolation: CpiInterpolation::Flat,
                    gearing: 1.0,
                    spread: 0.0,
                    strikes,
                },
            )
            .unwrap()
        };
        let cap = build(DatedYoyStrike::Cap(0.0295));
        let floor = build(DatedYoyStrike::Floor(0.0295));
        let collar = build(DatedYoyStrike::Collar {
            cap: 0.0295,
            floor: 0.0295,
        });

        let p_cap = cap
            .price(
                f.eval_date,
                YoyHistory::Ratio(&f.history),
                &f.discount,
                &f.discount_dc,
                val_dates,
                model,
                vol_base,
                &f.dc,
                |m| Ok(f.yoy_curve.monthly_rate(m)?),
                None,
                |_, _| Ok(0.01),
            )
            .unwrap();
        let p_floor = floor
            .price(
                f.eval_date,
                YoyHistory::Ratio(&f.history),
                &f.discount,
                &f.discount_dc,
                val_dates,
                model,
                vol_base,
                &f.dc,
                |m| Ok(f.yoy_curve.monthly_rate(m)?),
                None,
                |_, _| Ok(0.01),
            )
            .unwrap();
        let p_collar = collar
            .price(
                f.eval_date,
                YoyHistory::Ratio(&f.history),
                &f.discount,
                &f.discount_dc,
                val_dates,
                model,
                vol_base,
                &f.dc,
                |m| Ok(f.yoy_curve.monthly_rate(m)?),
                None,
                |_, _| Ok(0.01),
            )
            .unwrap();

        near(p_cap.npv, exp_cap, tol);
        near(p_floor.npv, exp_floor, tol);
        near(p_cap.npv - p_floor.npv, p_collar.npv, 1e-10);

        // Sum of individual optionlet(m) slices equals full cap NPV.
        let mut sum_lets = 0.0;
        for m in 0..cap.optionlets().len() {
            sum_lets += cap
                .optionlet(m)
                .unwrap()
                .price(
                    f.eval_date,
                    YoyHistory::Ratio(&f.history),
                    &f.discount,
                    &f.discount_dc,
                    val_dates,
                    model,
                    vol_base,
                    &f.dc,
                    |dt| Ok(f.yoy_curve.monthly_rate(dt)?),
                    None,
                    |_, _| Ok(0.01),
                )
                .unwrap()
                .npv;
        }
        near(sum_lets, p_cap.npv, 1e-11);
    }

    // Put-call-swap parity across 1Y, 5Y, 10Y, 20Y and strikes including 0.0%.
    for len_y in [1, 5, 10, 20] {
        let end = d(2007 + len_y, 8, 13);
        let sched = ScheduleBuilder::new(f.eval_date, end, Period::Years(1), f.cal.clone())
            .convention(B::Unadjusted)
            .termination_convention(B::Unadjusted)
            .rule(DateGenerationRule::Backward)
            .try_build()
            .unwrap();
        let swap = DatedYoySwap::from_schedules(
            &sched,
            &sched,
            DatedYoySwapTerms {
                index: YoySwapIndex::Ratio(f.idx.clone()),
                side: InflationSwapSide::PayFixed,
                notional: 1_000_000.0,
                fixed_tenor: Period::Years(1),
                yoy_tenor: Period::Years(1),
                fixed_clock: f.dc.clone(),
                yoy_clock: f.dc.clone(),
                fixed_payment: pay,
                yoy_payment: pay,
                observation_lag_months: 2,
                interpolation: CpiInterpolation::Flat,
            },
        )
        .unwrap();

        for strike in [0.0, 0.025, 0.03, 0.05] {
            let sw_val = swap
                .price(
                    f.eval_date,
                    YoyHistory::Ratio(&f.history),
                    &f.discount,
                    &f.discount_dc,
                    val_dates,
                    strike,
                    0.0,
                    |m| Ok::<_, DatedYoyCapFloorError>(f.yoy_curve.monthly_rate(m)?),
                    None,
                )
                .unwrap();

            for model in [
                YoyVolModel::Black,
                YoyVolModel::unit_displaced_black(),
                YoyVolModel::Bachelier,
            ] {
                let make_cf = |s| {
                    DatedYoyCapFloor::from_schedule(
                        &sched,
                        DatedYoyCapFloorTerms {
                            index: YoySwapIndex::Ratio(f.idx.clone()),
                            notional: 1_000_000.0,
                            yoy_tenor: Period::Years(1),
                            yoy_clock: f.dc.clone(),
                            yoy_payment: pay,
                            observation_lag_months: 2,
                            interpolation: CpiInterpolation::Flat,
                            gearing: 1.0,
                            spread: 0.0,
                            strikes: s,
                        },
                    )
                    .unwrap()
                    .price(
                        f.eval_date,
                        YoyHistory::Ratio(&f.history),
                        &f.discount,
                        &f.discount_dc,
                        val_dates,
                        model,
                        vol_base,
                        &f.dc,
                        |m| Ok(f.yoy_curve.monthly_rate(m)?),
                        None,
                        |_, _| Ok(0.015),
                    )
                    .unwrap()
                };
                let c = make_cf(DatedYoyStrike::Cap(strike));
                let fl = make_cf(DatedYoyStrike::Floor(strike));
                near(c.npv - fl.npv, sw_val.npv, 1e-8);
                near(
                    c.atm_yoy_swap_rate.unwrap(),
                    sw_val.fair_fixed_rate.unwrap(),
                    1e-14,
                );
            }
        }
    }
}

#[test]
fn capped_floored_yoy_coupons_decompose_for_positive_and_negative_gearing() {
    // Reproduces QuantLib test-suite/inflationcapflooredcoupon.cpp testDecomposition (7Y).
    let f = build_ql_uk_fixture();
    let sched = ScheduleBuilder::new(f.eval_date, d(2014, 8, 13), Period::Years(1), f.cal.clone())
        .convention(B::Unadjusted)
        .termination_convention(B::Unadjusted)
        .rule(DateGenerationRule::Forward)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &f.cal,
        convention: B::ModifiedFollowing,
        lag_business_days: 0,
    };
    let val_dates = SwapValuationDates::at(f.eval_date);
    let vol_base = yoy_vol_base_date(f.eval_date, 2, CpiInterpolation::Flat).unwrap();
    let floor_k = 0.05;
    let cap_k = 0.10;

    for model in [
        YoyVolModel::Black,
        YoyVolModel::unit_displaced_black(),
        YoyVolModel::Bachelier,
    ] {
        for (gearing, spread) in [(1.0, 0.0), (0.5, 0.002), (-1.5, 0.12)] {
            let cf_leg = |cap, floor| {
                DatedCappedFlooredYoyLeg::from_schedule(
                    &sched,
                    DatedCappedFlooredYoyLegTerms {
                        index: YoySwapIndex::Ratio(f.idx.clone()),
                        notional: 1_000_000.0,
                        yoy_tenor: Period::Years(1),
                        yoy_clock: f.dc.clone(),
                        yoy_payment: pay,
                        observation_lag_months: 2,
                        interpolation: CpiInterpolation::Flat,
                        gearing,
                        spread,
                        cap,
                        floor,
                    },
                )
                .unwrap()
                .price(
                    f.eval_date,
                    YoyHistory::Ratio(&f.history),
                    &f.discount,
                    &f.discount_dc,
                    val_dates,
                    model,
                    vol_base,
                    &f.dc,
                    |m| Ok(f.yoy_curve.monthly_rate(m)?),
                    None,
                    |_, _| Ok(0.01),
                )
                .unwrap()
            };

            let opt_leg = |strikes| {
                DatedYoyCapFloor::from_schedule(
                    &sched,
                    DatedYoyCapFloorTerms {
                        index: YoySwapIndex::Ratio(f.idx.clone()),
                        notional: 1_000_000.0,
                        yoy_tenor: Period::Years(1),
                        yoy_clock: f.dc.clone(),
                        yoy_payment: pay,
                        observation_lag_months: 2,
                        interpolation: CpiInterpolation::Flat,
                        gearing,
                        spread,
                        strikes,
                    },
                )
                .unwrap()
                .price(
                    f.eval_date,
                    YoyHistory::Ratio(&f.history),
                    &f.discount,
                    &f.discount_dc,
                    val_dates,
                    model,
                    vol_base,
                    &f.dc,
                    |m| Ok(f.yoy_curve.monthly_rate(m)?),
                    None,
                    |_, _| Ok(0.01),
                )
                .unwrap()
                .npv
            };

            let capped = cf_leg(Some(cap_k), None);
            let floored = cf_leg(None, Some(floor_k));
            let collared = cf_leg(Some(cap_k), Some(floor_k));
            let vanilla = capped.vanilla_npv;

            let cap_pv = opt_leg(DatedYoyStrike::Cap(cap_k));
            let floor_pv = opt_leg(DatedYoyStrike::Floor(floor_k));
            let collar_pv = opt_leg(DatedYoyStrike::Collar {
                cap: cap_k,
                floor: floor_k,
            });

            near(capped.npv, vanilla - cap_pv, 1e-8);
            near(floored.npv, vanilla + floor_pv, 1e-8);
            near(collared.npv, vanilla - collar_pv, 1e-8);
        }
    }
}

#[test]
fn seasoned_historical_cpi_prints_use_intrinsic_reject_missing_and_near_base_has_time_value() {
    // 1. QuantLib testTimeValueNearVolatilityBaseDate (2026-09-21, lag 3M, coupon 2026-11-15).
    let today = d(2026, 9, 21);
    let dc = DayCounter::Act365Fixed;
    let disc = FlatForwardCurve::new(today, 0.03);
    let idx = MonthlyCpiIndex::eu_hicp();
    let empty_quoted = MonthlyYoyHistory::empty(&idx);
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let sched = ScheduleBuilder::new(
        d(2025, 11, 15),
        d(2026, 11, 15),
        Period::Years(1),
        cal.clone(),
    )
    .convention(B::Unadjusted)
    .try_build()
    .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::Unadjusted,
        lag_business_days: 0,
    };
    let forward = 0.024;
    let strike = 0.0225;
    let vol = 0.40;
    let tau = dc.year_fraction(d(2025, 11, 15), d(2026, 11, 15), None, None);
    let df = disc.discount_factor(dc.year_fraction(today, d(2026, 11, 15), None, None));

    for style in [CpiInterpolation::Flat, CpiInterpolation::Linear] {
        let v_base = yoy_vol_base_date(today, 3, style).unwrap();
        let obs_d = yoy_vol_observation_date(d(2026, 11, 15), 3, style).unwrap();
        let expected_t = dc.year_fraction(v_base, obs_d, None, None);
        assert!(expected_t > 0.0);

        for model in [
            YoyVolModel::Black,
            YoyVolModel::unit_displaced_black(),
            YoyVolModel::Bachelier,
        ] {
            for is_cap in [true, false] {
                let cf = DatedYoyCapFloor::from_schedule(
                    &sched,
                    DatedYoyCapFloorTerms {
                        index: YoySwapIndex::Quoted(idx.clone()),
                        notional: 1_000_000.0,
                        yoy_tenor: Period::Years(1),
                        yoy_clock: dc.clone(),
                        yoy_payment: pay,
                        observation_lag_months: 3,
                        interpolation: style,
                        gearing: 1.0,
                        spread: 0.0,
                        strikes: if is_cap {
                            DatedYoyStrike::Cap(strike)
                        } else {
                            DatedYoyStrike::Floor(strike)
                        },
                    },
                )
                .unwrap();
                let res = cf
                    .price(
                        today,
                        YoyHistory::Quoted(&empty_quoted),
                        &disc,
                        &dc,
                        SwapValuationDates::at(today),
                        model,
                        v_base,
                        &dc,
                        |_| Ok(forward),
                        None,
                        |_, _| Ok(vol),
                    )
                    .unwrap();
                let expected_unit = model
                    .unit_price(forward, strike, expected_t, vol, is_cap)
                    .unwrap();
                let expected = 1_000_000.0 * tau * df * expected_unit;
                let intrinsic = 1_000_000.0
                    * tau
                    * df
                    * (if is_cap {
                        forward - strike
                    } else {
                        strike - forward
                    })
                    .max(0.0);
                assert!(res.npv > intrinsic);
                near(res.npv, expected, 1e-10);
                near(res.optionlets[0].expiry, expected_t, 1e-15);
            }
        }
    }

    // 2. Historical MonthlyCpiHistory resolution: coupon paying 2026-02-16 with 3M lag on
    //    as_of = 2026-01-15 fixes on Nov 2025 / Nov 2024 CPI prints -> exact intrinsic,
    //    volatility callback never invoked; missing Nov 2024 denominator print is rejected!
    let as_of = d(2026, 1, 15);
    let sched_hist = ScheduleBuilder::new(
        d(2025, 2, 16),
        d(2026, 2, 16),
        Period::Years(1),
        cal.clone(),
    )
    .convention(B::Unadjusted)
    .try_build()
    .unwrap();
    let cap_hist = DatedYoyCapFloor::from_schedule(
        &sched_hist,
        DatedYoyCapFloorTerms {
            index: YoySwapIndex::Ratio(idx.clone()),
            notional: 1_000_000.0,
            yoy_tenor: Period::Years(1),
            yoy_clock: dc.clone(),
            yoy_payment: pay,
            observation_lag_months: 3,
            interpolation: CpiInterpolation::Flat,
            gearing: 1.0,
            spread: 0.0,
            strikes: DatedYoyStrike::Cap(0.018),
        },
    )
    .unwrap();
    let full_cpi =
        MonthlyCpiHistory::try_new(&idx, vec![(d(2024, 11, 1), 100.0), (d(2025, 11, 1), 102.1)])
            .unwrap();
    let disc_hist = FlatForwardCurve::new(as_of, 0.03);
    let v_base_hist = yoy_vol_base_date(as_of, 3, CpiInterpolation::Flat).unwrap();
    let val = cap_hist
        .price(
            as_of,
            YoyHistory::Ratio(&full_cpi),
            &disc_hist,
            &dc,
            SwapValuationDates::at(as_of),
            YoyVolModel::Black,
            v_base_hist,
            &dc,
            |_| panic!("historical print must not call forecast_yoy"),
            None,
            |_, _| panic!("historical print must not call vol"),
        )
        .unwrap();
    let tau_h = dc.year_fraction(d(2025, 2, 16), d(2026, 2, 16), None, None);
    let df_h = disc_hist.discount_factor(dc.year_fraction(as_of, d(2026, 2, 16), None, None));
    near(val.npv, 1_000_000.0 * tau_h * df_h * (0.021 - 0.018), 1e-10);
    assert!(val.optionlets[0].is_fixed);

    // Missing denominator print (Nov 2024) must error!
    let missing_denom = MonthlyCpiHistory::try_new(&idx, vec![(d(2025, 11, 1), 102.1)]).unwrap();
    let err = cap_hist
        .price(
            as_of,
            YoyHistory::Ratio(&missing_denom),
            &disc_hist,
            &dc,
            SwapValuationDates::at(as_of),
            YoyVolModel::Black,
            v_base_hist,
            &dc,
            |_| Ok(0.025),
            None,
            |_, _| Ok(0.20),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        DatedYoyCapFloorError::Observation(DatedYoyError::Cpi(DatedCpiError::MissingFixing(m)))
            if m == d(2024, 11, 1)
    ));
}

#[test]
fn dual2_greeks_match_finite_differences_across_yoy_vol_models() {
    let as_of = d(2025, 4, 15);
    let dc = DayCounter::Act365Fixed;
    let idx = MonthlyCpiIndex::us_cpi();
    let hist = MonthlyYoyHistory::empty(&idx);
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let sched = ScheduleBuilder::new(as_of, d(2028, 4, 15), Period::Years(1), cal.clone())
        .convention(B::Unadjusted)
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::Following,
        lag_business_days: 0,
    };
    let v_base = yoy_vol_base_date(as_of, 3, CpiInterpolation::Linear).unwrap();

    for (which, shift) in [(0, 0.0), (1, 1.0), (2, 0.0)] {
        let price_with = |r_disc: f64, fwd: f64, sig: f64| -> f64 {
            let model = match which {
                0 => YoyVolModel::Black,
                1 => YoyVolModel::ShiftedBlack { shift },
                _ => YoyVolModel::Bachelier,
            };
            let cf = DatedYoyCapFloor::from_schedule(
                &sched,
                DatedYoyCapFloorTerms {
                    index: YoySwapIndex::Quoted(idx.clone()),
                    notional: 1e6,
                    yoy_tenor: Period::Years(1),
                    yoy_clock: dc.clone(),
                    yoy_payment: pay,
                    observation_lag_months: 3,
                    interpolation: CpiInterpolation::Linear,
                    gearing: 1.25,
                    spread: 0.002,
                    strikes: DatedYoyStrike::Collar {
                        cap: 0.042,
                        floor: 0.018,
                    },
                },
            )
            .unwrap();
            cf.price(
                as_of,
                YoyHistory::Quoted(&hist),
                &FlatForwardCurve::new(as_of, r_disc),
                &dc,
                SwapValuationDates::at(as_of),
                model,
                v_base,
                &dc,
                |_| Ok(fwd),
                None,
                |_, _| Ok(sig),
            )
            .unwrap()
            .npv
        };

        type J = Dual2<3>;
        let p0 = [0.035, 0.026, 0.014];
        let model_j: YoyVolModel<J> = match which {
            0 => YoyVolModel::Black,
            1 => YoyVolModel::ShiftedBlack {
                shift: J::from_f64(shift),
            },
            _ => YoyVolModel::Bachelier,
        };
        let cf_j = DatedYoyCapFloor::from_schedule(
            &sched,
            DatedYoyCapFloorTerms {
                index: YoySwapIndex::Quoted(idx.clone()),
                notional: 1e6,
                yoy_tenor: Period::Years(1),
                yoy_clock: dc.clone(),
                yoy_payment: pay,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Linear,
                gearing: J::from_f64(1.25),
                spread: J::from_f64(0.002),
                strikes: DatedYoyStrike::Collar {
                    cap: J::from_f64(0.042),
                    floor: J::from_f64(0.018),
                },
            },
        )
        .unwrap();
        let jet = cf_j
            .price(
                as_of,
                YoyHistory::Quoted(&hist),
                &FlatForwardCurve::new(as_of, J::variable(p0[0], 0)),
                &dc,
                SwapValuationDates::at(as_of),
                model_j,
                v_base,
                &dc,
                |_| Ok(J::variable(p0[1], 1)),
                None,
                |_, _| Ok(J::variable(p0[2], 2)),
            )
            .unwrap()
            .npv;

        let base_val = price_with(p0[0], p0[1], p0[2]);
        near(jet.val, base_val, 1e-9);
        let h1 = 2e-6;
        let h2 = 3e-5;
        for a in 0..3 {
            let mut up1 = p0;
            let mut dn1 = p0;
            up1[a] += h1;
            dn1[a] -= h1;
            near(
                jet.d1[a],
                (price_with(up1[0], up1[1], up1[2]) - price_with(dn1[0], dn1[1], dn1[2]))
                    / (2.0 * h1),
                1e-2,
            );
            let mut up2 = p0;
            let mut dn2 = p0;
            up2[a] += h2;
            dn2[a] -= h2;
            let fd2 = (price_with(up2[0], up2[1], up2[2]) - 2.0 * base_val
                + price_with(dn2[0], dn2[1], dn2[2]))
                / (h2 * h2);
            near(jet.d2[a][a], fd2, 1e-3 * fd2.abs().max(1000.0));
        }

        // Also check Dual<3> exact agreement with Dual2<3>.d1!
        type D1 = Dual<3>;
        let model_d1: YoyVolModel<D1> = match which {
            0 => YoyVolModel::Black,
            1 => YoyVolModel::ShiftedBlack {
                shift: D1::from_f64(shift),
            },
            _ => YoyVolModel::Bachelier,
        };
        let cf_d1 = DatedYoyCapFloor::from_schedule(
            &sched,
            DatedYoyCapFloorTerms {
                index: YoySwapIndex::Quoted(idx.clone()),
                notional: 1e6,
                yoy_tenor: Period::Years(1),
                yoy_clock: dc.clone(),
                yoy_payment: pay,
                observation_lag_months: 3,
                interpolation: CpiInterpolation::Linear,
                gearing: D1::from_f64(1.25),
                spread: D1::from_f64(0.002),
                strikes: DatedYoyStrike::Collar {
                    cap: D1::from_f64(0.042),
                    floor: D1::from_f64(0.018),
                },
            },
        )
        .unwrap();
        let d1_val = cf_d1
            .price(
                as_of,
                YoyHistory::Quoted(&hist),
                &FlatForwardCurve::new(as_of, D1::variable(p0[0], 0)),
                &dc,
                SwapValuationDates::at(as_of),
                model_d1,
                v_base,
                &dc,
                |_| Ok(D1::variable(p0[1], 1)),
                None,
                |_, _| Ok(D1::variable(p0[2], 2)),
            )
            .unwrap()
            .npv;
        assert_eq!(d1_val.val.to_bits(), jet.val.to_bits());
        for a in 0..3 {
            near(d1_val.d[a], jet.d1[a], 1e-13 * jet.d1[a].abs().max(1.0));
        }
    }
}
