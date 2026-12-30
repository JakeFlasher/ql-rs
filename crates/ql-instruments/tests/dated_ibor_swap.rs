use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::*;
use ql_time::{BitsetCalendar, BusinessDayConvention as B, Date, DayCounter, Period};
use std::sync::Arc;

fn d(m: u8, k: u8) -> Date {
    Date::from_ymd(2024, m, k).unwrap()
}
fn spec(side: SwapType) -> VanillaSwapSpec {
    VanillaSwapSpec {
        effective_date: d(5, 17),
        termination_date: Date::from_ymd(2025, 5, 19).unwrap(),
        notional: 1e6,
        fixed_rate_or_coupon: 0.036,
        fixed_tenor: Period::Months(6),
        float_tenor: Period::Months(3),
        calendar: Arc::new(BitsetCalendar::target()),
        bdc: B::ModifiedFollowing,
        fixed_dc: DayCounter::Act365Fixed,
        float_dc: DayCounter::Act360,
        swap_type: side,
    }
}
fn swap(side: SwapType, forecast: IborCouponForecast, idx: Arc<RateIndex>) -> DatedIborSwap {
    spec(side)
        .try_resolve_dated(
            idx,
            IborCouponConvention {
                forecast,
                ..Default::default()
            },
        )
        .unwrap()
}
fn history(i: &RateIndex, swap: &DatedIborSwap, as_of: Date, include_today: bool) -> IndexFixings {
    let rows = swap
        .floating_leg()
        .iter()
        .map(|c| c.fixing_date())
        .filter(|&f| f < as_of || (f == as_of && include_today))
        .map(|f| (f, 0.0125 + 0.001 * f64::from((f.days() + 25569) % 7)))
        .collect();
    IndexFixings::try_new(i, rows).unwrap()
}
fn close(x: f64, y: f64, t: f64) {
    assert!((x - y).abs() < t, "{x} vs {y}");
}

#[test]
fn inclusive_coupon_clock_keeps_the_projection_origin_at_zero() {
    let mut terms = spec(SwapType::Payer);
    let start = terms.effective_date;
    terms.float_dc = DayCounter::Act360IncludeLast;
    let leg = terms.resolve(start).floating_leg;
    assert_eq!(leg.accrual_start_times[0], 0.);
    assert_eq!(leg.year_fractions[0], 95. / 360.);
    assert_eq!(leg.payment_times[0], leg.year_fractions[0]);
}

#[test]
fn seasoned_market_swap_matches_cpp_and_both_par_quotes_reprice() {
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    for side in [SwapType::Payer, SwapType::Receiver] {
        let s = swap(side, IborCouponForecast::AtPar, idx.clone());
        for (as_of, known, rate, expected, fpv, par, margin) in [
            (
                d(5, 15),
                false,
                0.047,
                13084.50084005353,
                -35543.97962640297,
                0.0492523717150688,
                -0.0112314068415253,
            ),
            (
                d(5, 15),
                true,
                0.047,
                5264.690724981949,
                -35543.97962640297,
                0.04133223539095668,
                -0.003443327779232567,
            ),
            (
                d(6, 10),
                true,
                0.047,
                5273.698880478085,
                -35604.79719616199,
                0.04133223539095667,
                -0.003443327779232565,
            ),
            (
                d(6, 10),
                true,
                0.0471,
                5348.133189095388,
                -35604.79719616199,
                0.04140749589856355,
                -0.003517333422509962,
            ),
            (
                d(11, 18),
                true,
                0.047,
                -791.5348628763277,
                -17737.14713681694,
                0.03439347022135256,
                0.003379781991458021,
            ),
        ] {
            let h = history(&idx, &s, as_of, known);
            let dc = FlatForwardCurve::new(as_of, 0.024);
            let fc = FlatForwardCurve::new(as_of, rate);
            let m = IndexMarket {
                as_of,
                history: &h,
                policy: FixingPolicy::default(),
                forward: &fc,
                curve_clock: &DayCounter::Act365Fixed,
            };
            let price = |r, b| {
                s.price(
                    &m,
                    &dc,
                    &DayCounter::Act365Fixed,
                    SwapValuationDates::at(as_of),
                    r,
                    1.,
                    b,
                )
                .unwrap()
            };
            let v = price(0.036, 0.0018);
            let sign = if side == SwapType::Payer { 1. } else { -1. };
            close(sign * v.npv, expected, 2e-7);
            close(sign * v.fixed_leg_npv, fpv, 1e-7);
            close(v.fair_fixed_rate.unwrap(), par, 1e-12);
            close(v.fair_spread.unwrap(), margin, 1e-12);
            close(price(v.fair_fixed_rate.unwrap(), 0.0018).npv, 0., 1e-9);
            close(price(0.036, v.fair_spread.unwrap()).npv, 0., 1e-9);
        }
    }
}

#[test]
fn historical_coupons_skip_settled_fixings_and_keep_projection_pv01() {
    use ql_ad::Dual;
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let s = swap(SwapType::Payer, IborCouponForecast::Indexed, idx.clone());
    let dt = d(11, 18);
    let dc = DayCounter::Act365Fixed;
    let h = IndexFixings::try_new(
        &idx,
        s.floating_leg()
            .iter()
            .filter(|c| c.payment_date() > dt && c.fixing_date() <= dt)
            .map(|c| (c.fixing_date(), 0.02))
            .collect(),
    )
    .unwrap();
    let f = FlatForwardCurve::new(dt, Dual::<1>::variable(0.047, 0));
    let dis = FlatForwardCurve::new(dt, Dual::<1>::from_value(0.024));
    let v = s
        .price(
            &IndexMarket {
                as_of: dt,
                history: &h,
                policy: FixingPolicy::default(),
                forward: &f,
                curve_clock: &dc,
            },
            &dis,
            &dc,
            SwapValuationDates::at(dt),
            Dual::from_value(0.036),
            Dual::from_value(1.),
            Dual::from_value(0.0018),
        )
        .unwrap();
    let pv = |r| {
        let ff = FlatForwardCurve::new(dt, r);
        s.price(
            &IndexMarket {
                as_of: dt,
                history: &h,
                policy: FixingPolicy::default(),
                forward: &ff,
                curve_clock: &dc,
            },
            &FlatForwardCurve::new(dt, 0.024),
            &dc,
            SwapValuationDates::at(dt),
            0.036,
            1.,
            0.0018,
        )
        .unwrap()
        .npv
    };
    let step = 1e-6;
    close(
        v.npv.d[0],
        (pv(0.047 + step) - pv(0.047 - step)) / (2. * step),
        2e-4,
    );
}

#[test]
fn legacy_fair_spread_prices_float_over_fixed_and_excludes_settled_cash() {
    let dt = d(11, 18);
    let discount = FlatForwardCurve::new(dt, 0.025);
    let f = FlatForwardCurve::new(dt, 0.041);
    let mut s = spec(SwapType::Payer).resolve(dt);
    s.floating_leg.rates_or_spreads.fill(0.0018);
    let par = s.fair_spread(&discount, &f);
    assert!((par - s.fair_rate(&discount, &f)).abs() > 0.01);
    s.floating_leg.rates_or_spreads.fill(par);
    close(s.npv(&discount, &f), 0., 5e-10);
    let k = s
        .fixed_leg
        .payment_dates
        .iter()
        .position(|&p| p == dt)
        .unwrap();
    s.fixed_leg.rates_or_spreads[k] = 123.;
    close(s.npv(&discount, &f), 0., 5e-10);
}

#[test]
fn single_stub_rolls_both_references_and_zero_gearing_is_fixed_cash() {
    use ql_ad::Dual;
    let mut s = spec(SwapType::Payer);
    s.termination_date = d(7, 2);
    s.fixed_tenor = Period::Months(3);
    s.float_dc = DayCounter::ActActIsma;
    let idx = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let swap = s
        .try_resolve_dated(idx.clone(), Default::default())
        .unwrap();
    let tau = swap.floating_leg()[0].accrual_fraction();
    close(tau, 0.13788968824940048, 1e-15);
    let dt = d(5, 15);
    let dc = DayCounter::Act365Fixed;
    let f = FlatForwardCurve::new(s.effective_date, 0.047);
    let h = IndexFixings::empty(&idx);
    let m = IndexMarket {
        as_of: dt,
        history: &h,
        policy: Default::default(),
        forward: &f,
        curve_clock: &dc,
    };
    let dates = SwapValuationDates {
        npv_date: s.termination_date,
        ..SwapValuationDates::at(s.effective_date)
    };
    for (g, expected) in [(0., 137.88968824934855), (1., 6_548.895_113_889_606)] {
        close(
            swap.price(&m, &f, &dc, dates, 0., g, 0.001).unwrap().npv,
            expected,
            2e-8,
        );
    }
    let f = FlatForwardCurve::new(s.effective_date, Dual::<1>::from_value(0.047));
    let m = IndexMarket {
        as_of: dt,
        history: &h,
        policy: Default::default(),
        forward: &f,
        curve_clock: &dc,
    };
    let zero = Dual::from_value(0.);
    let a = swap
        .price(&m, &f, &dc, dates, zero, Dual::variable(0., 0), zero)
        .unwrap();
    close(a.npv.d[0], 6_548.895_113_889_606 - 137.88968824934855, 2e-8);
    // After the fixing date a constant-zero leg needs neither a fixing nor volatility.
    let m = IndexMarket {
        as_of: d(5, 16),
        ..m
    };
    close(
        swap.price_with_timing(
            &m,
            &f,
            &dc,
            dates,
            zero,
            zero,
            Dual::from_value(0.001),
            |_| panic!("unused timing"),
        )
        .unwrap()
        .npv
        .val,
        137.88968824934855,
        1e-8,
    );
    assert!(
        swap.price(&m, &f, &dc, dates, zero, Dual::variable(0., 0), zero)
            .is_err()
    );
}

#[test]
fn standalone_ibor_leg_distinguishes_principal_only_from_missing_schedule() {
    let cal = Arc::new(BitsetCalendar::target());
    let mut schedule = ql_time::Schedule {
        dates: std::iter::once(d(5, 17)).collect(),
        is_regular: Default::default(),
        convention: B::ModifiedFollowing,
        calendar: cal.clone(),
        end_of_month: false,
    };
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::Following,
        lag_business_days: 2,
    };
    let resolve = |s: &ql_time::Schedule| {
        resolve_ibor_leg(
            s,
            Period::Months(3),
            &DayCounter::Act360,
            pay,
            Arc::new(RateIndex::euribor(Period::Months(3)).unwrap()),
            IborCouponConvention::default(),
        )
    };
    assert!(resolve(&schedule).unwrap().is_empty());
    schedule.dates.clear();
    assert!(resolve(&schedule).is_err());
}

#[test]
fn legacy_swap_accruals_agree_with_dated_references_on_short_last_coupons() {
    let dc = DayCounter::ActActIcma {
        frequency: ql_time::Frequency::Semiannual,
    };
    let terms = VanillaSwapSpec {
        effective_date: d(1, 2),
        termination_date: d(9, 2),
        fixed_tenor: Period::Months(6),
        float_tenor: Period::Months(6),
        bdc: B::Unadjusted,
        fixed_dc: dc.clone(),
        float_dc: dc,
        ..spec(SwapType::Payer)
    };
    let idx = Arc::new(RateIndex::euribor(terms.float_tenor).unwrap());
    let dated = terms.try_resolve_dated(idx, Default::default()).unwrap();
    let relative = terms.resolve(d(1, 2));
    // 62 of 184 days in the July 2 to January 2 semiannual reference period.
    let fraction = 62. / 368.;
    assert_eq!(dated.fixed_leg()[1].fraction, fraction);
    assert_eq!(dated.floating_leg()[1].accrual_fraction(), fraction);
    assert_eq!(relative.fixed_leg.year_fractions, [0.5, fraction]);
    assert_eq!(relative.floating_leg.year_fractions, [0.5, fraction]);
}

#[test]
fn fixed_leg_batch_rechecks_the_spacing_after_a_payment_edit() {
    let mut leg = FixedRateLeg {
        cashflows: vec![1., 1., 101.],
        payment_times: vec![0.5, 1., 1.5],
        regular_dt: Some(0.5),
    };
    let rates = [-0.01, 0., 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07];
    let check = |leg: &FixedRateLeg| {
        for (rate, price) in rates.iter().zip(leg.npv_simd_flat_batch(&rates)) {
            close(price, leg.npv_simd_flat(*rate), 1e-12);
        }
    };
    check(&leg);
    leg.payment_times[2] = 7.;
    check(&leg);
    leg.payment_times = vec![1., 2., 3.];
    check(&leg);
    leg.regular_dt = Some(f64::NAN);
    check(&leg);
}

#[test]
fn legacy_swap_checked_resolution_rejects_an_undefined_curve_clock() {
    // The contractual Canadian day counter needs coupon references. Its
    // use as an independent projection clock cannot be inferred.
    let mut terms = spec(SwapType::Payer);
    terms.fixed_dc = DayCounter::Act365FixedCanadian;
    let as_of = terms.effective_date;
    assert!(matches!(
        terms.try_resolve(as_of),
        Err(ql_time::TimeError::InvalidDayCount(_))
    ));
}

#[test]
fn basis_payer_pays_the_first_leg_and_its_spread_in_both_apis() {
    let start = d(1, 2);
    let end = d(7, 2);
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let tenor = Period::Months(6);
    let schedule = ql_time::ScheduleBuilder::new(start, end, tenor, cal.clone())
        .convention(B::Unadjusted)
        .try_build()
        .unwrap();
    let clock = DayCounter::Act360;
    let index = Arc::new(
        RateIndex::ibor(
            "TERM",
            tenor,
            cal.clone(),
            0,
            B::Unadjusted,
            false,
            clock.clone(),
        )
        .unwrap(),
    );
    let payment = SwapPayment {
        calendar: &cal,
        convention: B::Unadjusted,
        lag_business_days: 0,
    };
    let fixings = IndexFixings::empty(&index);
    let curve = FlatForwardCurve::new(start, 0.);
    let market = IndexMarket {
        as_of: start,
        history: &fixings,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &clock,
    };
    for (side, expected) in [(SwapType::Payer, -182.), (SwapType::Receiver, 182.)] {
        let terms = BasisSwapSpec {
            effective_date: start,
            termination_date: end,
            notional: 360.,
            tenor1: tenor,
            tenor2: tenor,
            spread: 1.,
            calendar: cal.clone(),
            bdc: B::Unadjusted,
            day_counter: clock.clone(),
            swap_type: side,
        };
        let dated = DatedIborBasisSwap::from_schedules(
            &schedule,
            &schedule,
            DatedIborBasisSwapTerms {
                side,
                notional: terms.notional,
                base_index: index.clone(),
                other_index: index.clone(),
                base_tenor: tenor,
                other_tenor: tenor,
                base_clock: clock.clone(),
                other_clock: clock.clone(),
                base_payment: payment,
                other_payment: payment,
                base_convention: Default::default(),
                other_convention: Default::default(),
            },
        )
        .unwrap();
        let mark = dated
            .price(
                &market,
                &market,
                &curve,
                &clock,
                SwapValuationDates::at(start),
                terms.spread,
                0.,
            )
            .unwrap();
        assert_eq!(mark.npv, expected);
        assert_eq!(mark.base_leg_npv, expected);
        let projected = terms.resolve(start);
        assert_eq!(projected.npv(&curve, &curve, &curve), mark.npv);
        let high = FlatForwardCurve::new(start, 0.04);
        let high_market = IndexMarket {
            forward: &high,
            ..market
        };
        let second = dated
            .price(
                &market,
                &high_market,
                &curve,
                &clock,
                SwapValuationDates::at(start),
                0.,
                0.,
            )
            .unwrap();
        let mut unspread = projected;
        unspread.leg1.rates_or_spreads[0] = 0.;
        close(unspread.npv(&curve, &curve, &high), second.npv, 2e-13);
        assert_eq!(second.npv.is_sign_positive(), side == SwapType::Payer);
    }
}

#[test]
fn legacy_projection_retains_yields_below_discount_rounding() {
    use ql_ad::Dual2;
    let leg = ResolvedCouponLeg::single(d(7, 2), 0.5, 2., 0., 0.5);
    for rate in [-1e-20, 1e-20] {
        let v = leg.npv_floating_leg(
            &FlatForwardCurve::new(d(1, 2), Dual2::<1>::from_value(0.)),
            &FlatForwardCurve::new(d(1, 2), Dual2::variable(rate, 0)),
        );
        assert_eq!(v.val, rate);
        assert_eq!(v.d1[0], 1.);
        assert_eq!(v.d2[0][0], 0.5);
    }
}

#[test]
fn the_same_margin_on_both_legs_retains_the_forward_cash() {
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let tenor = Period::Months(3);
    let clock = DayCounter::Act365Fixed;
    let index = Arc::new(
        RateIndex::ibor(
            "TERM",
            tenor,
            cal.clone(),
            0,
            B::Unadjusted,
            false,
            clock.clone(),
        )
        .unwrap(),
    );
    let today = d(1, 2);
    let start = d(1, 3);
    let end = d(7, 3);
    let schedule = ql_time::ScheduleBuilder::new(start, end, tenor, cal.clone())
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::Unadjusted,
        lag_business_days: 0,
    };
    let history = IndexFixings::empty(&index);
    let flat = FlatForwardCurve::new(today, 0.);
    let discount = FlatForwardCurve::new(today, 0.03);
    let m0 = IndexMarket {
        as_of: today,
        history: &history,
        policy: Default::default(),
        forward: &flat,
        curve_clock: &clock,
    };
    let dates = SwapValuationDates::at(today);
    for side in [SwapType::Payer, SwapType::Receiver] {
        let vanilla = DatedIborSwap::from_schedules(
            &schedule,
            &schedule,
            DatedIborSwapTerms {
                side,
                notional: 1e18,
                index: index.clone(),
                fixed_tenor: tenor,
                float_tenor: tenor,
                fixed_clock: clock.clone(),
                float_clock: clock.clone(),
                fixed_payment: pay,
                float_payment: pay,
                coupon_convention: Default::default(),
            },
        )
        .unwrap();
        let basis = DatedIborBasisSwap::from_schedules(
            &schedule,
            &schedule,
            DatedIborBasisSwapTerms {
                side,
                notional: 1e18,
                base_index: index.clone(),
                other_index: index.clone(),
                base_tenor: tenor,
                other_tenor: tenor,
                base_clock: clock.clone(),
                other_clock: clock.clone(),
                base_payment: pay,
                other_payment: pay,
                base_convention: Default::default(),
                other_convention: Default::default(),
            },
        )
        .unwrap();
        for f in [-1e-18, 1e-18] {
            let curve = FlatForwardCurve::new(today, f);
            let market = IndexMarket {
                forward: &curve,
                ..m0
            };
            let expected = vanilla
                .price(&market, &discount, &clock, dates, 0., 1., 0.)
                .unwrap()
                .npv;
            for spread in [0.125, -0.125] {
                let plain = vanilla
                    .price(&market, &discount, &clock, dates, spread, 1., spread)
                    .unwrap();
                let pair = basis
                    .price(&m0, &market, &discount, &clock, dates, spread, spread)
                    .unwrap();
                close(plain.npv / expected, 1., 2e-14);
                close(pair.npv / expected, 1., 2e-14);
            }
        }
    }
}

fn matched_basis_swaps(
    notional: f64,
    spread: f64,
) -> (BasisSwapSpec, DatedIborBasisSwap, IndexFixings) {
    let a = d(1, 2);
    let b = d(7, 2);
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let tenor = Period::Months(6);
    let clock = DayCounter::Act360;
    let index = Arc::new(
        RateIndex::ibor(
            "term",
            tenor,
            cal.clone(),
            0,
            B::Unadjusted,
            false,
            clock.clone(),
        )
        .unwrap(),
    );
    let schedule = ql_time::ScheduleBuilder::new(a, b, tenor, cal.clone())
        .try_build()
        .unwrap();
    let pay = SwapPayment {
        calendar: &cal,
        convention: B::Unadjusted,
        lag_business_days: 0,
    };
    let history = IndexFixings::empty(&index);
    let spec = BasisSwapSpec {
        effective_date: a,
        termination_date: b,
        notional,
        tenor1: tenor,
        tenor2: tenor,
        spread,
        calendar: cal.clone(),
        bdc: B::Unadjusted,
        day_counter: clock.clone(),
        swap_type: SwapType::Payer,
    };
    let pair = DatedIborBasisSwap::from_schedules(
        &schedule,
        &schedule,
        DatedIborBasisSwapTerms {
            side: SwapType::Payer,
            notional,
            base_index: index.clone(),
            other_index: index,
            base_tenor: tenor,
            other_tenor: tenor,
            base_clock: clock.clone(),
            other_clock: clock.clone(),
            base_payment: pay,
            other_payment: pay,
            base_convention: Default::default(),
            other_convention: Default::default(),
        },
    )
    .unwrap();
    (spec, pair, history)
}

#[test]
fn matching_projection_legs_do_not_consume_the_adjustable_spread() {
    let (spec, pair, history) = matched_basis_swaps(3.6e20, 1e-18);
    let a = spec.effective_date;
    let clock = &spec.day_counter;
    let curve = FlatForwardCurve::new(a, 0.04);
    let discount = FlatForwardCurve::new(a, 0.);
    let market = IndexMarket {
        as_of: a,
        history: &history,
        forward: &curve,
        curve_clock: clock,
        policy: Default::default(),
    };
    let mark = pair
        .price(
            &market,
            &market,
            &discount,
            clock,
            SwapValuationDates::at(a),
            spec.spread,
            -spec.spread,
        )
        .unwrap();
    close(mark.npv, -364., 2e-12);
    close(mark.fair_base_spread.unwrap() / spec.spread, -1., 2e-15);
    close(mark.fair_other_spread.unwrap() / spec.spread, 1., 2e-15);
    close(spec.resolve(a).npv(&discount, &curve, &curve), -182., 2e-12);
}

#[test]
fn spread_risk_at_zero_and_unshifted_leg_parity_are_preserved() {
    use ql_ad::Dual2;
    let (spec, pair, history) = matched_basis_swaps(360., 0.);
    let a = spec.effective_date;
    let clock = &spec.day_counter;
    let j = Dual2::<2>::from_value;
    let curve = FlatForwardCurve::new(a, j(0.04));
    let discount = FlatForwardCurve::new(a, j(0.));
    let market = IndexMarket {
        as_of: a,
        history: &history,
        forward: &curve,
        curve_clock: clock,
        policy: Default::default(),
    };
    let mark = pair
        .price(
            &market,
            &market,
            &discount,
            clock,
            SwapValuationDates::at(a),
            Dual2::variable(0., 0),
            Dual2::variable(0., 1),
        )
        .unwrap();
    assert_eq!(mark.npv.val, 0.);
    assert_eq!(mark.npv.d1, [-182., 182.]);
    assert_eq!(mark.fair_base_spread.unwrap().d1, [0., 1.]);
    assert_eq!(mark.fair_other_spread.unwrap().d1, [1., 0.]);
    let legacy = spec.resolve(a);
    let active = FlatForwardCurve::new(a, Dual2::variable(0.04, 0));
    let partials = legacy.leg2.npv_floating_leg(&discount, &active)
        - legacy.leg1.npv_floating_leg(&discount, &curve);
    assert_eq!(
        legacy.npv(&discount, &curve, &active).into_parts(),
        partials.into_parts()
    );
    // Each projection route quotes its own rounded discount ratio.
    let gross = spec.notional * (0.04_f64 * 182. / 360.).exp_m1();
    let tick = f64::EPSILON * spec.notional;
    close(mark.base_leg_npv.val, -gross, tick);
    close(
        legacy.leg1.npv_floating_leg(&discount, &curve).val,
        gross,
        tick,
    );
}
