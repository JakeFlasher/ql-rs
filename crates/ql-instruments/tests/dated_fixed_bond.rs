use ql_ad::Dual2;
use ql_curves::{Compounding, InterestRate};
use ql_instruments::{
    DatedBondPrice::{Clean, Dirty},
    DatedFixedBond, DatedFixedBondError, DatedFixedCoupon, DatedPrincipal,
};
use ql_time::{BitsetCalendar, Date, DayCounter, Frequency::Semiannual};

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x} != {y}");
}
fn coupon(from: Date, to: Date, face: f64, rate: f64, dc: DayCounter) -> DatedFixedCoupon {
    DatedFixedCoupon {
        accrual_start: from,
        accrual_end: to,
        reference_start: from,
        reference_end: to,
        payment_date: to,
        ex_coupon_date: None,
        notional: face,
        rate: InterestRate::try_new(rate, dc, Compounding::Simple).unwrap(),
    }
}
fn principal(pay: Date, face: f64) -> DatedPrincipal {
    DatedPrincipal {
        payment_date: pay,
        face_repaid: face,
        amount: face,
    }
}

#[test]
fn seasoned_coupon_dates_price_inverse_and_yield_risk() {
    let (issue, maturity, settle) = (d(2023, 1, 1), d(2025, 1, 1), d(2024, 4, 1));
    let cf = (1..=4)
        .map(|i| {
            coupon(
                issue.add_months(6 * (i - 1), false),
                issue.add_months(6 * i, false),
                100.,
                0.06,
                DayCounter::Act365Fixed,
            )
        })
        .collect();
    let b = DatedFixedBond::try_new(issue, cf, vec![principal(maturity, 100.)]).unwrap();
    let comp = Compounding::Compounded(Semiannual);
    let val = b
        .price_at_yield(
            settle,
            &InterestRate::try_new(0.04, DayCounter::Act365Fixed, comp).unwrap(),
        )
        .unwrap();
    // QuantLib deb55dc FixedRateBond, excluding coupons already settled.
    close(val.dirty_per_100, 102.95824404986958, 4e-13);
    close(val.accrued_per_100, 1.4958904109589, 2e-13);
    close(val.clean_per_100, 101.46235363891068, 4e-13);
    let y = b
        .yield_from_price(
            settle,
            Clean(Dual2::<1>::variable(val.clean_per_100, 0)),
            DayCounter::Act365Fixed,
            comp,
        )
        .unwrap();
    close(y.val, 0.04, 1e-14);
    let dp = -val.dirty_per_100 * val.modified_duration;
    close(y.d1[0], 1. / dp, 1e-14);
    close(
        y.d2[0][0],
        -val.dirty_per_100 * val.convexity / dp.powi(3),
        1e-14,
    );
    // Re-solve neighboring price quotes rather than comparing only the analytic jet.
    let bump = |v| {
        b.yield_from_price(settle, Dirty(v), DayCounter::Act365Fixed, comp)
            .unwrap()
    };
    let h = 1e-2;
    let (up, dn) = (bump(val.dirty_per_100 + h), bump(val.dirty_per_100 - h));
    close((up - dn) / (2. * h), y.d1[0], 2e-10);
    close((up + dn - 2. * y.val) / (h * h), y.d2[0][0], 4e-10);
}

#[test]
fn ex_gilt_normalized_quotes_face_invariance_and_entitlement() {
    // QuantLib deb55dc, UK 8% gilt; ex six UK business days before payment.
    let issue = d(1996, 2, 29);
    let maturity = d(2021, 6, 7);
    let cal = BitsetCalendar::uk_settlement();
    for face in [100., 1234.] {
        let mut from = issue;
        let mut to = d(1996, 6, 7);
        let mut cs = Vec::new();
        while to <= maturity {
            let mut c = coupon(from, to, face, 0.08, DayCounter::ActActIsma);
            c.reference_start = to.add_months(-6, false);
            let mut ex = to;
            for _ in 0..6 {
                loop {
                    ex = ex.add_days(-1);
                    if cal.is_business_day(ex) {
                        break;
                    }
                }
            }
            c.ex_coupon_date = Some(ex);
            cs.push(c);
            from = to;
            to = from.add_months(6, false);
        }
        let b = DatedFixedBond::try_new(issue, cs, vec![principal(maturity, face)]).unwrap();
        for (settle, accrued, ytm, duration, convexity) in [
            (
                d(2013, 5, 29),
                3.802197802197793,
                0.07495180587686172,
                5.676044458777135,
                42.15314859854555,
            ),
            (
                d(2013, 5, 30),
                -0.17582417582417964,
                0.07496183543315692,
                5.892816328120784,
                43.7562186170272,
            ),
            (
                d(2013, 5, 31),
                -0.15384615384614886,
                0.07495987498912193,
                5.890186027095851,
                43.72394380734649,
            ),
            (
                d(2013, 6, 7),
                0.,
                0.07494632011628181,
                5.87177226190041,
                43.498388462417665,
            ),
        ] {
            let comp = Compounding::Compounded(Semiannual);
            let y = b
                .yield_from_price(settle, Clean(103.), DayCounter::ActActIsma, comp)
                .unwrap();
            close(y, ytm, 2e-14);
            let v = b
                .price_at_yield(
                    settle,
                    &InterestRate::try_new(y, DayCounter::ActActIsma, comp).unwrap(),
                )
                .unwrap();
            close(v.clean_per_100, 103., 2e-12);
            close(v.accrued_per_100, accrued, 2e-13);
            close(v.currency_npv, (103. + accrued) * face / 100., 2e-11);
            close(v.modified_duration, duration, 2e-12);
            close(v.convexity, convexity, 2e-11);
        }
    }
}

#[test]
fn final_period_redemption_delay_and_amortization() {
    let issue = d(2025, 12, 1);
    let pay = d(2026, 6, 1);
    let settle = d(2026, 3, 5);
    let c = coupon(issue, pay, 100., 0.02125, DayCounter::ActActIsma);
    for (delay, comp, expected) in [
        (
            0,
            Compounding::SimpleThenCompounded(Semiannual),
            0.013498678862,
        ),
        (
            3,
            Compounding::SimpleThenCompounded(Semiannual),
            0.013059382713,
        ),
        (
            3,
            Compounding::CompoundedThenSimple(Semiannual),
            0.013079316928,
        ),
    ] {
        let b = DatedFixedBond::try_new(
            issue,
            vec![c.clone()],
            vec![principal(pay.add_days(delay), 100.)],
        )
        .unwrap();
        close(
            b.yield_from_price(settle, Clean(100.185), DayCounter::ActActIsma, comp)
                .unwrap(),
            expected,
            8e-10,
        );
        if delay > 0 {
            let s = pay.add_days(1);
            close(b.accrued_per_100(s).unwrap(), 0., 0.);
            close(
                b.yield_from_price(s, Clean(99.99), DayCounter::ActActIsma, comp)
                    .unwrap(),
                0.018251825183,
                1e-9,
            );
        }
    }
    let b = DatedFixedBond::try_new(
        issue,
        vec![],
        vec![principal(issue.add_days(15), 40.), principal(pay, 60.)],
    )
    .unwrap();
    assert_eq!(b.outstanding_face(issue.add_days(15)).unwrap(), 60.);
    let y = b
        .yield_from_price(
            issue.add_days(15),
            Clean(102.),
            DayCounter::Act365Fixed,
            Compounding::Simple,
        )
        .unwrap();
    close(
        y,
        (100. / 102. - 1.) * 365. / f64::from(pay - issue.add_days(15)),
        3e-15,
    );
    assert_eq!(
        b.outstanding_face(pay),
        Err(DatedFixedBondError::NotTradable)
    );
}

#[test]
fn validates_signed_flows_and_coupon_inputs() {
    let issue = d(2025, 1, 1);
    let maturity = d(2026, 1, 1);
    let c = coupon(issue, maturity, 100., -0.1, DayCounter::Act365Fixed);
    let principal = principal(maturity, 100.);
    let b = DatedFixedBond::try_new(issue, vec![c.clone()], vec![principal]).unwrap();
    assert_eq!(
        b.yield_from_price(
            issue,
            Dirty(100.),
            DayCounter::Act365Fixed,
            Compounding::Continuous
        ),
        Err(DatedFixedBondError::InvalidYieldTarget)
    );
    assert!(
        b.price_at_yield(
            issue,
            &InterestRate::try_new(0., DayCounter::Act365Fixed, Compounding::Continuous).unwrap()
        )
        .is_ok()
    );
    assert!(
        DatedFixedBond::try_new(
            issue,
            vec![DatedFixedCoupon {
                ex_coupon_date: Some(maturity.add_days(1)),
                ..c
            }],
            vec![principal]
        )
        .is_err()
    );
    assert!(
        DatedFixedBond::try_new(
            issue,
            vec![],
            vec![DatedPrincipal {
                face_repaid: f64::NAN,
                ..principal
            }]
        )
        .is_err()
    );
    let zero = DatedFixedBond::try_new(
        issue,
        vec![],
        vec![DatedPrincipal {
            amount: 0.,
            ..principal
        }],
    )
    .unwrap();
    assert!(
        zero.yield_from_price(
            issue,
            Dirty(0.),
            DayCounter::Act365Fixed,
            Compounding::Simple
        )
        .is_err()
    );
}

#[test]
fn negative_ex_accrued_uses_the_remaining_coupon_convention() {
    use ql_time::Thirty360Convention;
    let (a, b, s) = (d(2025, 1, 31), d(2025, 3, 31), d(2025, 2, 28));
    let dc = DayCounter::Thirty360(Thirty360Convention::Us);
    let mut c = coupon(a, b, 1000., 0.12, dc.clone());
    c.ex_coupon_date = Some(s);
    c.rate = InterestRate::try_new(0.12, dc, Compounding::Compounded(Semiannual)).unwrap();
    let bond = DatedFixedBond::try_new(a, vec![c], vec![principal(b, 1000.)]).unwrap();
    // Feb EOM -> Mar 31 counts 30, NOT the full 60 less the elapsed 28.
    let accrued = -100. * ((0.06_f64.ln_1p() * 2. * 30. / 360.).exp_m1());
    close(bond.accrued_per_100(s).unwrap(), accrued, 2e-15);
    // Ex-coupon excludes only interest; redemption shares its pay date.
    close(
        bond.price_at_yield(
            s,
            &InterestRate::try_new(0., DayCounter::Act360, Compounding::Continuous).unwrap(),
        )
        .unwrap()
        .dirty_per_100,
        100.,
        0.,
    );
}

#[test]
fn inverse_does_not_certify_a_flat_price_or_cross_compounding_poles() {
    let (issue, mat) = (d(2024, 2, 28), d(2024, 2, 29));
    let b = DatedFixedBond::try_new(issue, vec![], vec![principal(mat, 100.)]).unwrap();
    assert_eq!(
        b.yield_from_price(
            issue,
            Dirty(100.),
            DayCounter::Act365NoLeap,
            Compounding::Continuous
        ),
        Err(DatedFixedBondError::NoYield)
    );
    let b =
        DatedFixedBond::try_new(issue, vec![], vec![principal(issue.add_days(245), 100.)]).unwrap();
    for (conv, negative) in [
        (Compounding::Compounded(Semiannual), -1.99),
        (Compounding::Simple, -1.45),
    ] {
        let y = InterestRate::try_new(negative, DayCounter::Act365Fixed, conv).unwrap();
        let dirty = b.price_at_yield(issue, &y).unwrap().dirty_per_100;
        close(
            b.yield_from_price(issue, Dirty(dirty), DayCounter::Act365Fixed, conv)
                .unwrap(),
            negative,
            1e-14,
        );
    }

    use ql_ad::TapeScope;
    let guard = TapeScope::guard();
    let bad_clean = TapeScope::with_active(|t| t.input(-5.0));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        b.yield_from_price(
            issue,
            Clean(bad_clean),
            DayCounter::Act365Fixed,
            Compounding::Continuous
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}
