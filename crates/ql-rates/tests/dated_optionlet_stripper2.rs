//! Integration tests for `OptionletStripper2` 1D ATM cap/floor reconciliation.

use ql_curves::{IndexFixings, RateIndex, YieldTermStructure};
use ql_instruments::{IborCouponForecast, IndexMarket};
use ql_rates::{
    AtmCapFloorBenchmark, CapTermVolSurface, OptionletModel, OptionletStripper2,
    OptionletStripper2Error, OptionletStripper2Mode, OvernightCapLadder, SpotIborCapLadder,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period,
    ScheduleBuilder,
};
use std::sync::Arc;

#[derive(Clone, Copy)]
struct LinearZeroCurve {
    ref_date: Date,
    r0: f64,
    slope: f64,
}

impl YieldTermStructure<f64> for LinearZeroCurve {
    fn reference_date(&self) -> Date {
        self.ref_date
    }
    fn discount_factor(&self, t: f64) -> f64 {
        (-t * self.zero_rate(t)).exp()
    }
    fn zero_rate(&self, t: f64) -> f64 {
        self.r0 + self.slope * t
    }
    fn instantaneous_forward(&self, t: f64) -> f64 {
        self.r0 + 2. * self.slope * t
    }
}

fn build_ibor_ladder_and_surface(
    as_of: Date,
    curve: &LinearZeroCurve,
    flat_vol: Option<f64>,
    payment_lag: u32,
    model: OptionletModel<f64>,
) -> (Arc<RateIndex>, ql_rates::StrippedOptionletSurface) {
    let cal = Arc::new(BitsetCalendar::target());
    let index = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let bdc = index.business_day_convention();
    let spot = index
        .value_date(
            cal.try_adjust(as_of, BusinessDayConvention::Following)
                .unwrap(),
        )
        .unwrap();

    // 1Y through 5Y semiannual benchmarks (9 optionlets: 1Y, 18M, 2Y, ..., 5Y).
    let months_list: Vec<i32> = (2..=10).map(|k| 6 * k).collect();
    let mut benchmarks = Vec::with_capacity(months_list.len());
    let mut term_tenors = Vec::with_capacity(months_list.len());
    for &m in &months_list {
        let p = Period::Months(m);
        term_tenors.push(p);
        let q_date = cal
            .try_advance(as_of, p, BusinessDayConvention::Following, false)
            .unwrap();
        let end = spot.add_period(p, false);
        let sched = ScheduleBuilder::new(spot, end, Period::Months(6), cal.clone())
            .convention(bdc)
            .termination_convention(bdc)
            .rule(DateGenerationRule::Backward)
            .end_of_month(false)
            .try_build()
            .unwrap();
        benchmarks.push((q_date, sched));
    }

    let strikes = vec![0.015, 0.025, 0.035, 0.040, 0.050, 0.065];
    let rows: Vec<Vec<f64>> = months_list
        .iter()
        .enumerate()
        .map(|(i, _)| {
            strikes
                .iter()
                .map(|&k| {
                    flat_vol.unwrap_or_else(|| {
                        let base = match model {
                            OptionletModel::Normal => 0.0065 + 0.0002 * (i as f64),
                            OptionletModel::ShiftedLognormal { .. } => 0.16 + 0.004 * (i as f64),
                        };
                        let smile = (k - 0.04) * (k - 0.04) * 12.0;
                        base + smile
                    })
                })
                .collect()
        })
        .collect();

    let term_surface = CapTermVolSurface::from_tenors(
        as_of,
        DayCounter::Act365Fixed,
        &cal,
        BusinessDayConvention::Following,
        &term_tenors,
        strikes,
        rows,
    )
    .unwrap();

    let ladder = SpotIborCapLadder::from_schedules(
        as_of,
        index.clone(),
        &benchmarks,
        payment_lag,
        IborCouponForecast::AtPar,
    )
    .unwrap();

    let fixings = IndexFixings::empty(&index);
    let market = IndexMarket {
        as_of,
        history: &fixings,
        policy: Default::default(),
        forward: curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let base_surface = ladder
        .calibrate(
            &market,
            curve,
            &DayCounter::Act365Fixed,
            &term_surface,
            model,
        )
        .unwrap();
    (index, base_surface)
}

#[test]
fn flat_surface_and_flat_atm_curve_give_zero_spread_and_exact_repricing_with_lag() {
    let as_of = Date::from_ymd(2013, 10, 28).unwrap();
    let curve = LinearZeroCurve {
        ref_date: as_of,
        r0: 0.04,
        slope: 0.0,
    };
    let model = OptionletModel::ShiftedLognormal { shift: 0.0 };
    for lag in [0, 2] {
        let (index, base_surface) =
            build_ibor_ladder_and_surface(as_of, &curve, Some(0.18), lag, model);
        let fixings = IndexFixings::empty(&index);
        let market = IndexMarket {
            as_of,
            history: &fixings,
            policy: Default::default(),
            forward: &curve,
            curve_clock: &DayCounter::Act365Fixed,
        };

        let atm_tenors = [
            Period::Years(1),
            Period::Years(2),
            Period::Years(3),
            Period::Years(5),
        ];
        let atm_benchmarks: Vec<AtmCapFloorBenchmark> = atm_tenors
            .iter()
            .map(|&t| {
                AtmCapFloorBenchmark::from_ibor_tenor(
                    as_of,
                    as_of,
                    &DayCounter::Act365Fixed,
                    index.clone(),
                    t,
                    0.18,
                    lag,
                    IborCouponForecast::AtPar,
                    &market,
                    &curve,
                    &DayCounter::Act365Fixed,
                )
                .unwrap()
            })
            .collect();

        for mode in [
            OptionletStripper2Mode::PiecewiseGroupSpread,
            OptionletStripper2Mode::QuantLibKnotInsert,
        ] {
            let stripper2 =
                OptionletStripper2::reconcile(&base_surface, model, &atm_benchmarks, mode, false)
                    .unwrap();
            for &s in stripper2.spreads_vol() {
                assert!(s.abs() < 1e-12, "lag={lag} mode={mode:?} spread={s}");
            }
            for (j, b) in atm_benchmarks.iter().enumerate() {
                let k_atm = stripper2.atm_cap_floor_strikes()[j];
                let repriced = stripper2.reprice_cap(b, k_atm, true).unwrap();
                assert!((repriced - stripper2.atm_cap_floor_prices()[j]).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn nonflat_ibor_atm_reconciliation_reprices_exact_atm_caps_on_flat_and_sloped_curves() {
    let as_of = Date::from_ymd(2015, 4, 30).unwrap();

    // Test both a flat curve (where ATM strikes nearly/identically coincide across tenors)
    // and an upward-sloping curve under both Normal and ShiftedLognormal!
    for (slope, model, atm_quotes) in [
        (
            0.0,
            OptionletModel::ShiftedLognormal { shift: 0.02 },
            [0.185, 0.198, 0.212, 0.225],
        ),
        (
            0.0025,
            OptionletModel::Normal,
            [0.0072, 0.0081, 0.0089, 0.0096],
        ),
    ] {
        let curve = LinearZeroCurve {
            ref_date: as_of,
            r0: 0.025,
            slope,
        };
        let (index, base_surface) = build_ibor_ladder_and_surface(as_of, &curve, None, 0, model);
        let fixings = IndexFixings::empty(&index);
        let market = IndexMarket {
            as_of,
            history: &fixings,
            policy: Default::default(),
            forward: &curve,
            curve_clock: &DayCounter::Act365Fixed,
        };

        let atm_tenors = [
            Period::Years(1),
            Period::Years(2),
            Period::Years(3),
            Period::Years(4),
        ];
        let atm_benchmarks: Vec<AtmCapFloorBenchmark> = atm_tenors
            .iter()
            .zip(atm_quotes)
            .map(|(&t, vol)| {
                AtmCapFloorBenchmark::from_ibor_tenor(
                    as_of,
                    as_of,
                    &DayCounter::Act365Fixed,
                    index.clone(),
                    t,
                    vol,
                    0,
                    IborCouponForecast::AtPar,
                    &market,
                    &curve,
                    &DayCounter::Act365Fixed,
                )
                .unwrap()
            })
            .collect();

        let stripper2 = OptionletStripper2::reconcile(
            &base_surface,
            model,
            &atm_benchmarks,
            OptionletStripper2Mode::PiecewiseGroupSpread,
            false,
        )
        .unwrap();

        for (j, b) in atm_benchmarks.iter().enumerate() {
            let k_atm = stripper2.atm_cap_floor_strikes()[j];
            let target = stripper2.atm_cap_floor_prices()[j];
            let repriced = stripper2.reprice_cap(b, k_atm, true).unwrap();
            assert!(
                (repriced - target).abs() < 1e-12,
                "benchmark {j}: got {repriced}, target {target}"
            );
        }

        // Uncovered tail optionlets beyond 4Y (4.5Y and 5Y: indices 7 and 8) remain untouched!
        let last_covered = stripper2.group_ranges().last().unwrap().end;
        assert_eq!(last_covered, 7);
        for &d_tail in &base_surface.dates()[last_covered..] {
            for &k in base_surface.strikes() {
                let v_base = base_surface.volatility(d_tail, k, false).unwrap();
                let v_adj = stripper2.volatility(d_tail, k, false).unwrap();
                assert!((v_adj - v_base).abs() < 1e-15);
            }
        }

        if slope > 0.0 {
            // On a sloped curve, ATM strikes are strictly distinct, so QuantLibKnotInsert also reprices!
            let ql_mode = OptionletStripper2::reconcile(
                &base_surface,
                model,
                &atm_benchmarks,
                OptionletStripper2Mode::QuantLibKnotInsert,
                false,
            )
            .unwrap();
            for (j, b) in atm_benchmarks.iter().enumerate() {
                let k_atm = ql_mode.atm_cap_floor_strikes()[j];
                let repriced = ql_mode.reprice_cap(b, k_atm, true).unwrap();
                assert!((repriced - ql_mode.atm_cap_floor_prices()[j]).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn overnight_sofr_zero_base_adjustment_front_stub_and_error_guards() {
    let as_of = Date::from_ymd(2025, 4, 16).unwrap();
    let cal = Arc::new(BitsetCalendar::us_sofr());
    let sofr = Arc::new(RateIndex::sofr());
    let curve = LinearZeroCurve {
        ref_date: as_of,
        r0: 0.032,
        slope: 0.001,
    };
    let fixings = IndexFixings::empty(&sofr);
    let market = IndexMarket {
        as_of,
        history: &fixings,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };

    // Build 8 quarterly SOFR optionlets (2Y total) with ZERO base volatility (`0.0`).
    let on_ladder = OvernightCapLadder::new(
        as_of,
        sofr.clone(),
        cal.clone(),
        BusinessDayConvention::ModifiedFollowing,
        Period::Months(3),
        8,
        2,
    )
    .unwrap();
    let on_tenors: Vec<Period> = (1..=8).map(|k| Period::Months(3 * k)).collect();
    let zero_term = CapTermVolSurface::from_tenors(
        as_of,
        DayCounter::Act365Fixed,
        &cal,
        BusinessDayConvention::ModifiedFollowing,
        &on_tenors,
        vec![0.01, 0.03, 0.05],
        vec![vec![0.0; 3]; 8],
    )
    .unwrap();
    let zero_base = on_ladder
        .calibrate(
            &market,
            &curve,
            &DayCounter::Act365Fixed,
            &zero_term,
            OptionletModel::Normal,
        )
        .unwrap();

    // Reconcile positive 1Y and 18M SOFR ATM caps (`0.0065`, `0.0075`) onto zero base surface!
    let b_1y = AtmCapFloorBenchmark::from_overnight_tenor(
        as_of,
        &DayCounter::Act365Fixed,
        sofr.clone(),
        cal.clone(),
        BusinessDayConvention::ModifiedFollowing,
        Period::Months(3),
        Period::Years(1),
        0.0065,
        2,
        &market,
        &curve,
        &DayCounter::Act365Fixed,
    )
    .unwrap();
    let b_18m = AtmCapFloorBenchmark::from_overnight_tenor(
        as_of,
        &DayCounter::Act365Fixed,
        sofr,
        cal,
        BusinessDayConvention::ModifiedFollowing,
        Period::Months(3),
        Period::Months(18),
        0.0075,
        2,
        &market,
        &curve,
        &DayCounter::Act365Fixed,
    )
    .unwrap();

    let on_s2 = OptionletStripper2::reconcile(
        &zero_base,
        OptionletModel::Normal,
        &[b_1y.clone(), b_18m.clone()],
        OptionletStripper2Mode::PiecewiseGroupSpread,
        false,
    )
    .unwrap();
    assert!(on_s2.spreads_vol().iter().all(|&s| s > 0.0));
    assert!(
        (on_s2
            .reprice_cap(&b_1y, on_s2.atm_cap_floor_strikes()[0], false)
            .unwrap()
            - on_s2.atm_cap_floor_prices()[0])
            .abs()
            < 1e-12
    );
    assert!(
        (on_s2
            .reprice_cap(&b_18m, on_s2.atm_cap_floor_strikes()[1], false)
            .unwrap()
            - on_s2.atm_cap_floor_prices()[1])
            .abs()
            < 1e-12
    );
    // Uncovered 7th and 8th SOFR optionlets remain 0.0!
    assert_eq!(
        on_s2.volatility(zero_base.dates()[6], 0.03, false).unwrap(),
        0.0
    );

    // Front-stub 9M IBOR cap + empty 6M IBOR cap rejection + BelowMinimumPrice guard.
    let d_ibor = Date::from_ymd(2013, 10, 28).unwrap();
    let c_ibor = LinearZeroCurve {
        ref_date: d_ibor,
        r0: 0.04,
        slope: 0.0,
    };
    let model = OptionletModel::ShiftedLognormal { shift: 0.0 };
    let (eur6m, surf_ibor) = build_ibor_ladder_and_surface(d_ibor, &c_ibor, Some(0.18), 0, model);
    let h_eur = IndexFixings::empty(&eur6m);
    let m_eur = IndexMarket {
        as_of: d_ibor,
        history: &h_eur,
        policy: Default::default(),
        forward: &c_ibor,
        curve_clock: &DayCounter::Act365Fixed,
    };

    // 6M spot Euribor6M cap has 0 live optionlets -> rejected!
    assert!(matches!(
        AtmCapFloorBenchmark::from_ibor_tenor(
            d_ibor,
            d_ibor,
            &DayCounter::Act365Fixed,
            eur6m.clone(),
            Period::Months(6),
            0.18,
            0,
            IborCouponForecast::AtPar,
            &m_eur,
            &c_ibor,
            &DayCounter::Act365Fixed,
        ),
        Err(OptionletStripper2Error::EmptyCapLeg(0))
    ));

    // 9M front-stub IBOR cap fixes before the first 6M optionlet node -> extrapolated cleanly!
    let b_9m = AtmCapFloorBenchmark::from_ibor_tenor(
        d_ibor,
        d_ibor,
        &DayCounter::Act365Fixed,
        eur6m.clone(),
        Period::Months(9),
        0.19,
        0,
        IborCouponForecast::AtPar,
        &m_eur,
        &c_ibor,
        &DayCounter::Act365Fixed,
    )
    .unwrap();
    let stub_s2 = OptionletStripper2::reconcile(
        &surf_ibor,
        model,
        std::slice::from_ref(&b_9m),
        OptionletStripper2Mode::PiecewiseGroupSpread,
        false,
    )
    .unwrap();
    let k_9m = stub_s2.atm_cap_floor_strikes()[0];
    assert!(
        (stub_s2.reprice_cap(&b_9m, k_9m, true).unwrap() - stub_s2.atm_cap_floor_prices()[0]).abs()
            < 1e-12
    );

    // Impossible second benchmark (1Y ATM vol = 0.25, 2Y ATM vol = 0.01 -> negative forward variance)
    // must be rejected as `BelowMinimumPrice(1)`!
    let b_1y_hi = AtmCapFloorBenchmark::from_ibor_tenor(
        d_ibor,
        d_ibor,
        &DayCounter::Act365Fixed,
        eur6m.clone(),
        Period::Years(1),
        0.25,
        0,
        IborCouponForecast::AtPar,
        &m_eur,
        &c_ibor,
        &DayCounter::Act365Fixed,
    )
    .unwrap();
    let b_2y_lo = AtmCapFloorBenchmark::from_ibor_tenor(
        d_ibor,
        d_ibor,
        &DayCounter::Act365Fixed,
        eur6m,
        Period::Years(2),
        0.01,
        0,
        IborCouponForecast::AtPar,
        &m_eur,
        &c_ibor,
        &DayCounter::Act365Fixed,
    )
    .unwrap();
    assert!(matches!(
        OptionletStripper2::reconcile(
            &surf_ibor,
            model,
            &[b_1y_hi, b_2y_lo],
            OptionletStripper2Mode::PiecewiseGroupSpread,
            false,
        ),
        Err(OptionletStripper2Error::BelowMinimumPrice(1))
    ));
}
