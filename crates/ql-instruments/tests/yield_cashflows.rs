use ql_ad::{Dual2, Real};
use ql_curves::{Compounding::*, InterestRate};
use ql_instruments::{
    CashflowAnalyticsError, YieldCashflow, YieldCashflowError, YieldCouponDates, basis_point_value,
    try_cashflows_npv_at_yield as price, yield_value_basis_point,
};
use ql_time::{Date, DayCounter, Frequency::Semiannual, Thirty360Convention};

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}
fn sample<T: Real>(delayed: bool) -> Vec<YieldCashflow<T>> {
    let a = d(2023, 2, 28);
    let b = d(2023, 5, 31);
    let c = d(2023, 11, 30);
    let maturity = d(2024, 5, 31);
    let coupon = |pay, amount, accrual_start, reference_start, ex_coupon_date| YieldCashflow {
        payment_date: pay,
        amount: T::from_f64(amount),
        coupon: Some(YieldCouponDates {
            accrual_start,
            reference_start,
            reference_end: pay,
            ex_coupon_date,
        }),
    };
    vec![
        coupon(b, 3., a, d(2022, 11, 30), Some(b.add_days(-2))),
        coupon(c, -1.5, b, b, None),
        coupon(maturity, 2.7, c, c, None),
        YieldCashflow {
            payment_date: maturity.add_days(if delayed { 3 } else { 0 }),
            amount: T::from_f64(100.),
            coupon: None,
        },
    ]
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-12, "{a} != {b}");
}

#[test]
fn npv_and_two_yield_derivatives_match_quantlib() {
    let flows = sample(true);
    let npv = d(2023, 4, 29);
    // QuantLib deb55dc: CashFlows::npv, -modifiedDuration * npv, convexity * npv.
    // Irregular first coupon, negative second cash amount, principal paid 3 days late.
    for (conv, [pv, dy, d2y]) in [
        (
            Simple,
            [91.29963491862948, -92.21799239950668, 135.47151264141903],
        ),
        (
            Compounded(Semiannual),
            [91.32740712373636, -91.81890423549132, 137.779649349404],
        ),
        (
            Continuous,
            [90.95037328934447, -97.2362347131246, 106.55556656776088],
        ),
        (
            SimpleThenCompounded(Semiannual),
            [91.30240310119343, -92.17815175869956, 135.70325228612583],
        ),
        (
            CompoundedThenSimple(Semiannual),
            [91.32463818307956, -91.8587674443639, 137.5474253224633],
        ),
    ] {
        let y = InterestRate::try_new(
            Dual2::<1>::variable(0.127, 0),
            DayCounter::Thirty360(Thirty360Convention::Us),
            conv,
        )
        .unwrap();
        let result = price(&flows, &y, npv, npv, false).unwrap();
        close(result.val, pv);
        close(result.d1[0], dy);
        close(result.d2[0][0], d2y);
        close(
            basis_point_value(&flows, &y, npv, npv, false).unwrap().val,
            dy * 1e-4 + d2y * 0.5e-8,
        );
        close(
            yield_value_basis_point(&flows, &y, npv, npv, false)
                .unwrap()
                .val,
            0.01 / dy,
        );
    }
}

#[test]
fn ex_coupon_and_settlement_ties_keep_positional_discount_steps() {
    let npv = d(2023, 4, 29);
    let flows = sample(false);
    let first = flows[0].payment_date;
    assert!(!flows[0].is_ex_coupon(first.add_days(-3)));
    assert!(flows[0].is_ex_coupon(first.add_days(-2)));
    assert!(!flows[3].is_ex_coupon(first));
    for flow in &flows {
        assert_eq!(
            flow.step_time(&DayCounter::Act360IncludeLast, flow.payment_date, npv),
            0.
        );
    }
    let y = InterestRate::try_new(
        0.127,
        DayCounter::Thirty360(Thirty360Convention::Us),
        SimpleThenCompounded(Semiannual),
    )
    .unwrap();
    for (settle, incl, expected) in [
        (npv, false, 91.39209715450674),
        (first.add_days(-2), false, 88.42455057364248),
        (first, true, 88.42455057364248),
        (first, false, 88.48170224087653),
    ] {
        close(price(&flows, &y, settle, npv, incl).unwrap(), expected);
    }
    // Already-resolved coupons use explicit ICMA reference dates; the first stub
    // spans less than half of its semiannual notional reference period.
    let y = InterestRate::try_new(
        0.127,
        DayCounter::ActActIcma {
            frequency: Semiannual,
        },
        CompoundedThenSimple(Semiannual),
    )
    .unwrap();
    close(
        price(&flows, &y, npv, npv, false).unwrap(),
        91.39685573277127,
    );
}
#[test]
fn invalid_leg_and_financial_domains() {
    let npv = d(2023, 4, 29);
    let mut flows = sample(false);
    let y = InterestRate::try_new(0.05, DayCounter::Act365Fixed, Continuous).unwrap();
    assert_eq!(price(&[], &y, npv, npv, false), Ok(0.));
    assert_eq!(price(&flows, &y, d(2025, 1, 1), npv, false), Ok(0.));
    flows.swap(0, 1);
    assert_eq!(
        price(&flows, &y, npv, npv, false),
        Err(YieldCashflowError::InvalidDates)
    );
    flows.swap(0, 1);
    let pay = flows[0].payment_date;
    assert_eq!(
        price(&flows, &y, npv, pay.add_days(1), false),
        Err(YieldCashflowError::InvalidDates)
    );
    flows[0].coupon.as_mut().unwrap().reference_start = pay;
    assert_eq!(
        price(&flows, &y, npv, npv, false),
        Err(YieldCashflowError::InvalidDates)
    );
    flows[0].coupon = None;
    flows[0].amount = f64::INFINITY;
    assert_eq!(
        price(&flows, &y, npv, npv, false),
        Err(YieldCashflowError::NonFinite)
    );
    flows[0].amount = 1.0;
    let bad = InterestRate::try_new(-1e3, DayCounter::Act365Fixed, Simple).unwrap();
    assert!(matches!(
        price(&flows, &bad, npv, npv, false),
        Err(YieldCashflowError::Rate(_))
    ));
}

#[test]
fn including_a_payment_today_consumes_the_first_hybrid_interval() {
    let settle = d(2024, 1, 1);
    let flows = [
        YieldCashflow {
            payment_date: settle,
            amount: 2.,
            coupon: None,
        },
        YieldCashflow {
            payment_date: settle.add_days(90),
            amount: 100.,
            coupon: None,
        },
    ];
    let y =
        InterestRate::try_new(0.1, DayCounter::Act360, SimpleThenCompounded(Semiannual)).unwrap();
    // Including the immediate payment consumes the (zero-length) first interval.
    close(
        price(&flows, &y, settle, settle, true).unwrap(),
        2. + 100. / 1.05_f64.sqrt(),
    );
    close(
        price(&flows, &y, settle, settle, false).unwrap(),
        100. / 1.025,
    );
}

#[test]
fn hybrid_yield_checks_periodic_compounding_only_on_periodic_steps() {
    let settle = d(2024, 1, 1);
    let flow = |days| YieldCashflow {
        payment_date: settle.add_days(days),
        amount: 100.,
        coupon: None,
    };
    for comp in [
        SimpleThenCompounded(Semiannual),
        CompoundedThenSimple(Semiannual),
    ] {
        let y = InterestRate::try_new(-3., DayCounter::Act360, comp).unwrap();
        // A single simple quarter has a positive base of 0.25, despite a negative periodic base.
        let flows = [flow(90)];
        close(price(&flows, &y, settle, settle, false).unwrap(), 400.);
        close(
            basis_point_value(&flows, &y, settle, settle, false).unwrap(),
            -400. * 1e-4 + 400. * 1e-8,
        );
        close(
            yield_value_basis_point(&flows, &y, settle, settle, false).unwrap(),
            -0.01 / 400.,
        );
        assert!(matches!(
            basis_point_value(&[flow(90), flow(180)], &y, settle, settle, false),
            Err(CashflowAnalyticsError::Rate(
                ql_curves::InterestRateError::InvalidFactor
            ))
        ));
    }
}

#[test]
fn z_spread_price_risk_uses_the_discount_curves_origin() {
    use ql_curves::{FlatForwardCurve, SwapValuationDates};
    let a = Date::EPOCH;
    let curve = FlatForwardCurve::new(a, Dual2::<1>::from_value(0.));
    let flows = [YieldCashflow {
        payment_date: a.add_days(29),
        amount: Dual2::from_value(100.),
        coupon: None,
    }];
    let z = ql_instruments::solve_z_spread(
        &flows,
        Dual2::variable(100., 0),
        &curve,
        &DayCounter::Act360IncludeLast,
        Continuous,
        SwapValuationDates::at(a),
    )
    .unwrap();
    // z(P) = -ln(P/100) / (30/360)
    close(z.val, 0.);
    close(z.d1[0], -0.12);
    close(z.d2[0][0], 0.0012);
}

#[test]
fn z_spread_requires_a_unique_root_at_the_reporting_date() {
    use ql_curves::{DiscountCurve, FlatForwardCurve, SwapValuationDates};
    use ql_instruments::{cashflows_npv_with_z_spread, solve_z_spread};

    let curve = FlatForwardCurve::new(Date::EPOCH, 0.0);
    let dates = SwapValuationDates {
        npv_date: Date::from_days(360),
        ..SwapValuationDates::at(Date::EPOCH)
    };
    let flows = [180, 540].map(|day| YieldCashflow {
        payment_date: Date::from_days(day),
        amount: 100.0,
        coupon: None,
    });
    let dc = &DayCounter::Act360;
    for (comp, z1, z2) in [
        (Continuous, -0.5, 0.5),
        (Simple, 0.1, -0.1 / 1.2),
        (Compounded(Semiannual), 0.1, -0.1 / 1.05),
    ] {
        let pv = |leg: &[YieldCashflow], z| {
            cashflows_npv_with_z_spread(leg, &curve, dc, z, comp, dates).unwrap()
        };
        close(pv(&flows, z1), pv(&flows, z2));
        for z in [z1, z2] {
            let solve =
                |leg: &[YieldCashflow]| solve_z_spread(leg, pv(leg, z), &curve, dc, comp, dates);
            assert_eq!(solve(&flows), Err(CashflowAnalyticsError::NoZSpread));
            for leg in [&flows[..1], &flows[1..]] {
                assert!((solve(leg).unwrap() - z).abs() < 1e-14);
            }
        }
    }

    // At -60% the simple PV exceeds the limit at positive infinity.
    let target = cashflows_npv_with_z_spread(&flows, &curve, dc, -0.6, Simple, dates).unwrap();
    close(
        solve_z_spread(&flows, target, &curve, dc, Simple, dates).unwrap(),
        -0.6,
    );

    // The second roots, -4/9 and -4/3, fall below the later knot's
    // respective bounds of -1/32 and -1.
    let bounded = DiscountCurve::new(Date::EPOCH, vec![1.5, 2.], vec![1., 16.]);
    for comp in [Simple, Compounded(Semiannual)] {
        let pv = cashflows_npv_with_z_spread(&flows, &bounded, dc, 4., comp, dates).unwrap();
        close(
            solve_z_spread(&flows, pv, &bounded, dc, comp, dates).unwrap(),
            4.,
        );
    }

    // With x = 1 + z/2, PV is 100 (x + x²/(x+0.01)³). The sum peaks
    // slightly after x = 0.02 where the late cashflow alone peaks.
    let rising = DiscountCurve::new(Date::EPOCH, vec![1., 1.5], vec![1., 1.01_f64.powi(-3)]);
    let comp = Compounded(Semiannual);
    let pv = |z| cashflows_npv_with_z_spread(&flows, &rising, dc, z, comp, dates).unwrap();
    assert!(pv(-1.96) < 1483.482 && pv(-1.95996) > 1483.482);
    let mut split = vec![flows[0]];
    split.extend(
        [YieldCashflow {
            amount: 20.,
            ..flows[1]
        }; 5],
    );
    for leg in [&flows[..], &split] {
        let solve = |quote| solve_z_spread(leg, quote, &rising, dc, comp, dates);
        for quote in [300., 1482., 1483.482] {
            assert!(
                pv(-1.99998) < quote && pv(-1.95996) > quote && pv(0.) < quote && pv(30.) > quote
            );
            assert_eq!(solve(quote), Err(CashflowAnalyticsError::NoZSpread));
        }
        // Just above the local maximum at x = 0.0200406373182153,
        // only the increasing branch can attain this price.
        let quote = pv(2. * (0.0200406373182153 - 1.)) + 1e-8;
        let rate = solve(quote).unwrap();
        assert!(rate > 0.);
        close(pv(rate), quote);
        close(solve(pv(30.)).unwrap(), 30.);
    }
}

#[test]
fn simple_spread_can_have_two_roots_for_two_late_payments() {
    use ql_curves::{FlatForwardCurve, SwapValuationDates};
    use ql_instruments::{cashflows_npv_with_z_spread, solve_z_spread};
    let dc = &DayCounter::Act360;
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.06);
    let dates = SwapValuationDates {
        npv_date: Date::from_days(3600),
        ..SwapValuationDates::at(Date::EPOCH)
    };
    let flows = [(15, 100.), (40, 150.)].map(|(years, amount)| YieldCashflow {
        payment_date: Date::from_days(360 * years),
        amount,
        coupon: None,
    });
    // t D(t) at 15y and 40y lies on opposite sides of its 10y value.
    let pv = |z| cashflows_npv_with_z_spread(&flows, &curve, dc, z, Simple, dates).unwrap();
    let other = -0.007532504321564682;
    close(pv(other), pv(0.));
    assert!(pv(0.5 * other) < pv(0.));
    assert_eq!(
        solve_z_spread(&flows, pv(0.), &curve, dc, Simple, dates),
        Err(CashflowAnalyticsError::NoZSpread)
    );
    // The later cashflow alone increases with spread and remains invertible.
    let single = &flows[1..];
    let quote = cashflows_npv_with_z_spread(single, &curve, dc, 0.1, Simple, dates).unwrap();
    close(
        solve_z_spread(single, quote, &curve, dc, Simple, dates).unwrap(),
        0.1,
    );
}

#[test]
fn periodic_spread_can_have_two_roots_even_for_one_payment() {
    use ql_curves::{DiscountCurve, SwapValuationDates};
    use ql_instruments::{cashflows_npv_with_z_spread, solve_z_spread};
    let curve = DiscountCurve::new(Date::EPOCH, vec![1., 2.], vec![1., 1.03_f64.powi(-2)]);
    let dc = &DayCounter::Act360;
    let comp = Compounded(ql_time::Frequency::Annual);
    for (pay, report) in [(720, 360), (360, 720)] {
        let dates = SwapValuationDates {
            npv_date: Date::from_days(report),
            ..SwapValuationDates::at(Date::EPOCH)
        };
        let flows = [YieldCashflow {
            payment_date: Date::from_days(pay),
            amount: 100.,
            coupon: None,
        }];
        // The shifted discount ratio (1+z)/(1.03+z)^2 or its reciprocal
        // has the same value at z=0 and z=0.03^2-1.
        let pv = |z| cashflows_npv_with_z_spread(&flows, &curve, dc, z, comp, dates).unwrap();
        close(pv(0.03_f64.powi(2) - 1.), pv(0.));
        assert_eq!(
            solve_z_spread(&flows, pv(0.), &curve, dc, comp, dates),
            Err(CashflowAnalyticsError::NoZSpread)
        );
    }

    // The third knot excludes the second solution z=-0.75 exactly.
    // The remaining payment ratio is (1+z)/(1.5+z)^2.
    let bounded = DiscountCurve::new(
        Date::EPOCH,
        vec![1., 2., 3.],
        vec![1., 1.5_f64.powi(-2), 0.75_f64.powi(-3)],
    );
    let flow = [YieldCashflow {
        payment_date: Date::from_days(720),
        amount: 1.,
        coupon: None,
    }];
    let dates = SwapValuationDates {
        npv_date: Date::from_days(360),
        ..SwapValuationDates::at(Date::EPOCH)
    };
    assert!(cashflows_npv_with_z_spread(&flow, &bounded, dc, -0.75, comp, dates).is_err());
    close(
        solve_z_spread(&flow, 4. / 9., &bounded, dc, comp, dates).unwrap(),
        0.,
    );
}

#[test]
fn z_spread_and_yield_round_trip_adjacent_to_simple_and_periodic_poles() {
    use ql_curves::{FlatForwardCurve, SwapValuationDates};
    use ql_instruments::{
        DatedBondPrice::Dirty, DatedFixedBond, DatedPrincipal, cashflows_npv_with_z_spread,
        solve_z_spread,
    };
    let curve = FlatForwardCurve::new(Date::EPOCH, 0.0);
    let dates = SwapValuationDates::at(Date::EPOCH);
    let flows = [YieldCashflow {
        payment_date: Date::from_days(360),
        amount: 100.0,
        coupon: None,
    }];
    let bond = DatedFixedBond::try_new(
        Date::EPOCH,
        vec![],
        vec![DatedPrincipal {
            payment_date: flows[0].payment_date,
            face_repaid: 100.,
            amount: 100.,
        }],
    )
    .unwrap();
    for (comp, pole) in [(Simple, -1.0_f64), (Compounded(Semiannual), -2.0)] {
        let sixth = f64::from_bits(pole.to_bits() - 6);
        for z in [pole.next_up(), sixth, pole + 1e-14, pole + 1e-10] {
            let pv =
                cashflows_npv_with_z_spread(&flows, &curve, &DayCounter::Act360, z, comp, dates)
                    .unwrap();
            assert_eq!(
                solve_z_spread(&flows, pv, &curve, &DayCounter::Act360, comp, dates),
                Ok(z)
            );
            let rate = InterestRate::try_new(z, DayCounter::Act360, comp).unwrap();
            let price = bond
                .price_at_yield(Date::EPOCH, &rate)
                .unwrap()
                .dirty_per_100;
            assert_eq!(
                bond.yield_from_price(Date::EPOCH, Dirty(price), DayCounter::Act360, comp),
                Ok(z)
            );
        }
    }
}

#[test]
fn failed_z_spread_solve_discards_curve_validation_tape_nodes() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_curves::{DiscountCurve, SwapValuationDates};
    let guard = TapeScope::guard();
    let pillar = TapeScope::with_active(|t| t.input(0.94));
    let curve = DiscountCurve::new(Date::EPOCH, vec![1.], vec![pillar]);
    let before = TapeScope::with_active(|t| t.len());
    for comp in [Simple, Compounded(Semiannual)] {
        let result = ql_instruments::solve_z_spread(
            &[],
            TapeVar::from_f64(100.),
            &curve,
            &DayCounter::Act365Fixed,
            comp,
            SwapValuationDates::at(Date::EPOCH),
        );
        assert!(matches!(result, Err(CashflowAnalyticsError::NoZSpread)));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
    let _ = guard.stop();
}

#[test]
fn clean_quote_reprices_with_same_day_or_delayed_principal() {
    // QuantLib bonds.cpp: two published yields coincide in the final period
    // but diverge when the redemption is three days after the coupon.
    let start = d(2025, 12, 1);
    let maturity = d(2026, 6, 1);
    let settle = d(2026, 3, 5);
    let coupon = YieldCashflow {
        payment_date: maturity,
        amount: 1.0625,
        coupon: Some(YieldCouponDates {
            accrual_start: start,
            reference_start: start,
            reference_end: maturity,
            ex_coupon_date: None,
        }),
    };
    let accrued = coupon.amount * f64::from(settle - start) / f64::from(maturity - start);
    for (lag, comp, r) in [
        (0, SimpleThenCompounded(Semiannual), 0.013498678862),
        (0, CompoundedThenSimple(Semiannual), 0.013498678862),
        (3, SimpleThenCompounded(Semiannual), 0.013059382713),
        (3, CompoundedThenSimple(Semiannual), 0.013079316928),
    ] {
        let flows = [
            coupon,
            YieldCashflow {
                payment_date: maturity.add_days(lag),
                amount: 100.,
                coupon: None,
            },
        ];
        let y = InterestRate::try_new(r, DayCounter::ActActIsma, comp).unwrap();
        assert!(
            (price(&flows, &y, settle, settle, false).unwrap() - accrued - 100.185).abs() < 3e-8
        );
        if lag != 0 {
            let after = maturity.add_days(1);
            let y = InterestRate::try_new(0.018251825183, DayCounter::ActActIsma, comp).unwrap();
            assert!((price(&flows, &y, after, after, false).unwrap() - 99.99).abs() < 1e-10);
        }
    }
}

#[test]
fn tape_rolls_back_on_out_of_order_yield_cashflow_error() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard();
    let r = TapeScope::with_active(|t| t.input(0.05));
    let before = TapeScope::with_active(|t| t.len());
    let y = InterestRate::try_new(r, DayCounter::Act365Fixed, Continuous).unwrap();
    let npv = d(2023, 4, 29);
    let mut flows = sample::<TapeVar>(false);
    flows.swap(1, 2); // flow 0 succeeds (allocates tape nodes), flow 2 fails out-of-order.
    assert_eq!(
        price(&flows, &y, npv, npv, false),
        Err(YieldCashflowError::InvalidDates)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn tiny_cash_still_requires_an_attainable_z_spread_price_near_a_pole() {
    use ql_curves::{FlatForwardCurve, SwapValuationDates};
    use ql_instruments::solve_z_spread;
    let a = Date::EPOCH;
    let curve = FlatForwardCurve::new(a, 0.);
    let dates = SwapValuationDates::at(a);
    for cash in [1e-200, 1., 1e200] {
        let leg = [YieldCashflow {
            payment_date: a.add_days(365),
            amount: cash,
            coupon: None,
        }];
        let solve = |units| {
            solve_z_spread(
                &leg,
                cash * 2_f64.powi(53) / units,
                &curve,
                &DayCounter::Act365Fixed,
                Simple,
                dates,
            )
        };
        // 1 + z is exactly six ULPs above the pole. Halfway between
        // adjacent floating-point rates no quoted z can reprice the cash.
        assert_eq!(solve(6.), Ok(-1. + 6. * 2_f64.powi(-53)));
        assert_eq!(solve(1.5), Err(CashflowAnalyticsError::NoZSpread));
    }
}

#[test]
fn yield_risk_uses_the_same_periodic_base_as_the_quoted_price() {
    use ql_time::Frequency::*;
    let a = Date::EPOCH;
    let leg = [YieldCashflow {
        payment_date: a.add_days(1),
        amount: 100.,
        coupon: None,
    }];
    for freq in [EveryFourthMonth, Bimonthly, Monthly, Weekly, Daily] {
        let m = freq.periods_per_year() as f64;
        let y = (-m).next_up();
        let rate = InterestRate::try_new(y, DayCounter::Act360, Compounded(freq)).unwrap();
        let pv = price(&leg, &rate, a, a, false).unwrap();
        let slope = -pv * (m / 360.) / (m + y);
        let curvature = -slope * (1. + m / 360.) / (m + y);
        let bpv = basis_point_value(&leg, &rate, a, a, false).unwrap();
        let unit = yield_value_basis_point(&leg, &rate, a, a, false).unwrap();
        close(bpv / (1e-4 * slope + 0.5e-8 * curvature), 1.);
        close(unit * slope, 0.01);
    }
}

#[test]
fn a_large_payment_on_the_npv_date_cannot_erase_the_future_yield_slope() {
    let a = Date::EPOCH;
    let leg = [
        YieldCashflow {
            payment_date: a,
            amount: 1e308,
            coupon: None,
        },
        YieldCashflow {
            payment_date: a.add_days(365),
            amount: 1e-18,
            coupon: None,
        },
    ];
    let rate = InterestRate::try_new(0., DayCounter::Act365Fixed, Continuous).unwrap();
    close(
        basis_point_value(&leg, &rate, a, a, true).unwrap() / 1e-18,
        -1e-4 + 0.5e-8,
    );
    close(
        yield_value_basis_point(&leg, &rate, a, a, true).unwrap() / 1e16,
        -1.,
    );
}

#[test]
fn tiny_entitled_cash_keeps_its_unit_bump_sensitivity() {
    let a = Date::EPOCH;
    let leg = [YieldCashflow {
        payment_date: a.add_days(365),
        amount: Dual2::<1>::variable(1e-310, 0),
        coupon: None,
    }];
    let rate = InterestRate::try_new(Dual2::from_value(0.03), DayCounter::Act365Fixed, Continuous)
        .unwrap();
    let bpv = basis_point_value(&leg, &rate, a, a, false).unwrap();
    let unit = (-1e-4 + 0.5e-8) * (-0.03_f64).exp();
    close(bpv.val / 1e-310, unit);
    close(bpv.d1[0], unit);
    close(bpv.d2[0][0], 0.);
}
