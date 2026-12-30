//! Integration tests for `OptionletStripper2` 1D ATM cap/floor reconciliation.

mod common;

use common::Curve;
use ql_curves::{IndexFixings, RateIndex};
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

fn build_ibor_ladder_and_surface(
    as_of: Date,
    curve: &Curve,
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
    let curve = Curve::flat(as_of, 0.04);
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
        let curve = Curve::new(as_of, 0.025, 2.0 * slope);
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
    let curve = Curve::new(as_of, 0.032, 0.002);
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
    let c_ibor = Curve::flat(d_ibor, 0.04);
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

fn base_rows(rows: [[f64; 2]; 3]) -> ql_rates::StrippedOptionletSurface {
    let date = Date::from_ymd(2023, 1, 1).unwrap();
    ql_rates::StrippedOptionletSurface::new(
        date,
        DayCounter::Act365Fixed,
        (1..=3).map(|i| date.add_days(365 * i)).collect(),
        vec![-1., 3.],
        rows.map(Vec::from).to_vec(),
    )
    .unwrap()
}

fn period(days: i32, forward: f64) -> ql_rates::DatedStripPeriod {
    let fixing = Date::from_ymd(2023, 1, 1).unwrap().add_days(days);
    ql_rates::DatedStripPeriod {
        fixing,
        payment: fixing.add_days(90),
        expiry: f64::from(days) / 365.,
        accrual: 0.25,
        forward,
        discount: 1.,
    }
}

const MODES: [OptionletStripper2Mode; 2] = [
    OptionletStripper2Mode::PiecewiseGroupSpread,
    OptionletStripper2Mode::QuantLibKnotInsert,
];

#[test]
fn off_grid_last_fixing_uses_both_supporting_rows() {
    let base = base_rows([[0.01; 2]; 3]);
    let b = AtmCapFloorBenchmark::new(vec![period(547, 1.)], 0.017).unwrap();
    for mode in MODES {
        let fit = OptionletStripper2::reconcile(
            &base,
            OptionletModel::Normal,
            std::slice::from_ref(&b),
            mode,
            false,
        )
        .unwrap();
        assert_eq!(fit.group_ranges()[0], 0..2, "{mode:?}");
        assert!((fit.spreads_vol()[0] - 0.007).abs() < 2e-15);
        for (i, d) in fit.dates().iter().enumerate() {
            let v = fit.volatility(*d, 1., false).unwrap();
            assert!(
                (v - if i == 2 { 0.01 } else { 0.017 }).abs() < 1e-14,
                "{mode:?} {d:?} {v}"
            );
        }
        let pv = fit.reprice_cap(&b, 1., false).unwrap();
        assert!((pv / fit.atm_cap_floor_prices()[0] - 1.).abs() < 1e-12);
    }
}

#[test]
fn group_trials_shift_and_floor_the_actual_wing_knots() {
    let base = base_rows([[0.01, 0.05]; 3]);
    for target in [0.014, 0.001, 0.] {
        let b = AtmCapFloorBenchmark::new(vec![period(365, 1.)], target).unwrap();
        let fit = OptionletStripper2::reconcile(
            &base,
            OptionletModel::Normal,
            std::slice::from_ref(&b),
            MODES[0],
            false,
        )
        .unwrap();
        // When the lower wing hits zero, the midpoint vol is half the other wing.
        assert!(
            (fit.spreads_vol()[0] - (2. * target - 0.05)).abs() < 1e-14,
            "{:?}",
            fit.spreads_vol()
        );
        let row = fit.optionlet_volatilities(0).unwrap();
        assert_eq!(row[0], 0.);
        assert!((row[1] - 2. * target).abs() < 1e-14);
        assert_eq!(fit.optionlet_volatilities(1), Some([0.01, 0.05].as_slice()));
        let value = fit.reprice_cap(&b, 1., false).unwrap();
        assert!((value - fit.atm_cap_floor_prices()[0]).abs() < 1e-15);
    }
}

#[test]
fn reconciliation_uses_time_value_independent_of_discount_and_intrinsic_scale() {
    let base = base_rows([[0.; 2]; 3]);
    for mode in MODES {
        for (discount, target) in [(1e-210, 0.02), (1., 1e-20)] {
            let mut ps = vec![period(365, 0.), period(730, 1.), period(1095, 2.)];
            for p in &mut ps {
                p.discount = discount;
            }
            let b = AtmCapFloorBenchmark::new(ps, target).unwrap();
            let fit =
                OptionletStripper2::reconcile(&base, OptionletModel::Normal, &[b], mode, false)
                    .unwrap();
            assert!(
                (fit.spreads_vol()[0] / target - 1.).abs() < 2e-13,
                "{mode:?} {target} {:?}",
                fit.spreads_vol()
            );
        }
    }
}

#[test]
fn group_fit_preserves_last_payment_changes_beneath_the_prefix_rounding_unit() {
    let base = base_rows([[0.; 2]; 3]);
    let v = 0.01_f64;
    let make = |weight, next| {
        let mut p = period(365, 0.);
        p.discount = weight;
        [
            AtmCapFloorBenchmark::new(vec![p], v).unwrap(),
            AtmCapFloorBenchmark::new(vec![p, period(730, 0.)], next).unwrap(),
        ]
    };
    let fit =
        |quotes: &[_], model| OptionletStripper2::reconcile(&base, model, quotes, MODES[0], false);
    for model in [
        OptionletModel::Normal,
        OptionletModel::ShiftedLognormal { shift: 1. },
    ] {
        for r in [v.next_up(), v.next_down()] {
            let caps = make(1e15, r);
            let fitted = fit(&caps, model).unwrap();
            let rows = ql_rates::strip_dated_optionlets(model, &caps[1].periods, &[v, r], 0., true)
                .unwrap();
            for p in rows {
                let value = fitted.volatility(p.period.fixing, 0., false).unwrap();
                assert!((value / p.volatility - 1.).abs() < 5e-14);
            }
        }
        assert!(matches!(
            fit(&make(1e20, v.next_down()), model),
            Err(OptionletStripper2Error::BelowMinimumPrice(1))
        ));
    }
    // At ATM the normal premium is linear, with unbounded positive support.
    let r = 0.01001;
    let caps = make(1e15, r);
    let normal = fit(&caps, OptionletModel::Normal).unwrap();
    let expected = r + 1e15 * (r - v) / 2_f64.sqrt();
    assert!((normal.spreads_vol()[1] / expected - 1.).abs() < 5e-14);
    assert!(matches!(
        fit(&caps, OptionletModel::ShiftedLognormal { shift: 1. }),
        Err(OptionletStripper2Error::NoConvergence(1))
    ));
}

#[test]
fn atm_solver_recovers_underflowed_unit_quotes_and_checks_published_volatilities() {
    let model = OptionletModel::Normal;
    let base = base_rows([[0.; 2]; 3]);
    let mut p = period(365, 1.);
    p.discount = 1e300;
    let v = f64::from_bits(1);
    let cap = AtmCapFloorBenchmark::new(vec![p], v).unwrap();
    let expected = (p.discount * v) * p.accrual / std::f64::consts::TAU.sqrt();
    assert!((cap.target_price(model, 1.).unwrap() / expected - 1.).abs() < 1e-14);
    let tail = AtmCapFloorBenchmark::new(vec![period(365, -60.), period(730, 60.)], 1.).unwrap();
    for mode in MODES {
        for b in [&cap, &tail] {
            let fit =
                OptionletStripper2::reconcile(&base, model, std::slice::from_ref(b), mode, false)
                    .unwrap();
            assert_eq!(fit.spreads_vol(), [b.atm_term_vol]);
            let strike = b.atm_strike().unwrap();
            assert_eq!(
                fit.reprice_cap(b, strike, false).unwrap(),
                fit.atm_cap_floor_prices()[0]
            );
        }
    }
    // On the extrapolated wing the rounded knots cannot resolve this target.
    let base = base_rows([[0.2, 0.1]; 3]);
    let cap = AtmCapFloorBenchmark::new(vec![period(365, 4.)], 1e-16).unwrap();
    assert!(matches!(
        OptionletStripper2::reconcile(&base, model, &[cap], MODES[0], true),
        Err(OptionletStripper2Error::NoConvergence(0))
    ));
}

#[test]
fn independent_knot_inserts_keep_one_tick_distinct_quotes() {
    let base = base_rows([[0.01; 2]; 3]);
    let cap = |forward, q| AtmCapFloorBenchmark::new(vec![period(365, forward)], q).unwrap();
    let insert = |quote| {
        OptionletStripper2::reconcile(
            &base,
            OptionletModel::Normal,
            &[cap(-1., quote)],
            MODES[1],
            false,
        )
    };
    assert_eq!(
        insert(0.01).unwrap().optionlet_strikes(0).unwrap(),
        &[-1., 3.]
    );
    assert!(matches!(
        insert(0.02),
        Err(OptionletStripper2Error::ConflictingAtmStrike(0))
    ));
    let a = cap(1., 0.015);
    let b = cap(1_f64.next_down(), 0.022);
    for caps in [[a.clone(), b.clone()], [b, a.clone()]] {
        let fit =
            OptionletStripper2::reconcile(&base, OptionletModel::Normal, &caps, MODES[1], false)
                .unwrap();
        assert_eq!(
            fit.optionlet_strikes(0).unwrap(),
            &[-1., 1_f64.next_down(), 1., 3.]
        );
        for cap in &caps {
            let v = fit
                .volatility(cap.periods[0].fixing, cap.atm_strike().unwrap(), false)
                .unwrap();
            assert!((v - cap.atm_term_vol).abs() < 1e-14, "{v}");
        }
    }
    assert!(matches!(
        OptionletStripper2::reconcile(
            &base,
            OptionletModel::Normal,
            &[a, cap(1., 0.022)],
            MODES[1],
            false
        ),
        Err(OptionletStripper2Error::ConflictingAtmStrike(1))
    ));
}

#[test]
fn mutated_benchmarks_are_revalidated_at_all_checked_boundaries() {
    let base = base_rows([[0.01; 2]; 3]);
    let good = AtmCapFloorBenchmark::new(vec![period(365, 1.)], 0.01).unwrap();
    let fit = OptionletStripper2::reconcile(
        &base,
        OptionletModel::Normal,
        std::slice::from_ref(&good),
        MODES[0],
        false,
    )
    .unwrap();
    let p = period(730, 1.);
    for invalid in [
        ql_rates::DatedStripPeriod {
            payment: p.fixing.add_days(-1),
            ..p
        },
        ql_rates::DatedStripPeriod {
            accrual: -1.,
            discount: -1.,
            ..p
        },
        ql_rates::DatedStripPeriod {
            expiry: f64::INFINITY,
            ..p
        },
        ql_rates::DatedStripPeriod { discount: 0., ..p },
    ] {
        let mut bad = good.clone();
        bad.periods[0] = invalid;
        for mode in MODES {
            assert!(matches!(
                OptionletStripper2::reconcile(
                    &base,
                    OptionletModel::Normal,
                    &[good.clone(), bad.clone()],
                    mode,
                    false
                ),
                Err(OptionletStripper2Error::InvalidQuote(1))
            ));
        }
        assert!(bad.atm_strike().is_err());
        assert!(bad.target_price(OptionletModel::Normal, 1.).is_err());
        assert!(fit.reprice_cap(&bad, 1., false).is_err());
    }
}

#[test]
fn nearly_cancelling_spreads_keep_the_nonzero_fitted_volatility() {
    for mode in MODES {
        for row in [[0.2; 2], [0.01, 0.2]] {
            let base = base_rows([row; 3]);
            for target in [1e-10, 1e-20, 1e-200] {
                let b = AtmCapFloorBenchmark::new(vec![period(415, 1.)], target).unwrap();
                let fit = OptionletStripper2::reconcile(
                    &base,
                    OptionletModel::Normal,
                    std::slice::from_ref(&b),
                    mode,
                    false,
                )
                .unwrap();
                let fitted = fit.volatility(b.periods[0].fixing, 1., false).unwrap();
                assert!(
                    (fitted / target - 1.).abs() < 1e-13,
                    "{mode:?} target={target:e} got={fitted:e}"
                );
                let pv = fit.reprice_cap(&b, 1., false).unwrap();
                assert!((pv / fit.atm_cap_floor_prices()[0] - 1.).abs() < 1e-13);
            }
        }
    }
}
