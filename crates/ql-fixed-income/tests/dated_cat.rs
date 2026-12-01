use ql_ad::{Dual, Real};
use ql_curves::{
    Compounding, FixingPolicy, FlatForwardCurve, IndexFixings, InterestRate, RateIndex,
    SwapValuationDates, YieldTermStructure,
};
use ql_fixed_income::*;
use ql_instruments::{
    DatedFixedBond, DatedFixedCoupon, DatedPrincipal, IborCoupon, IborCouponConvention,
    OvernightMarket,
};
use ql_time::{BitsetCalendar, BusinessDayConvention as Bdc, Date, DayCounter, Period};
use std::sync::Arc;
fn d(i: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(i)
}
fn dc() -> DayCounter {
    DayCounter::Act365Fixed
}
fn near(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() <= t, "{a} vs {b} (tol {t})")
}
fn ev(t: i32, r: i32, x: f64) -> CatEvent {
    CatEvent {
        occurred: d(t),
        recognized: d(r),
        severity: x,
    }
}
fn path(w: f64, events: Vec<CatEvent>) -> WeightedCatPath {
    WeightedCatPath { weight: w, events }
}
fn cover(rule: CatLossRule) -> CatCover {
    CatCover {
        start: d(0),
        end: d(365),
        rule,
    }
}
fn principal() -> Vec<DatedPrincipal> {
    vec![DatedPrincipal {
        payment_date: d(365),
        face_repaid: 1e6,
        amount: 1e6,
    }]
}
fn fixed(rate: f64, vest: CatCouponVesting, rule: CatLossRule, x: Option<Date>) -> DatedCatBond {
    let c = DatedFixedCoupon {
        accrual_start: d(0),
        accrual_end: d(365),
        payment_date: d(365),
        ex_coupon_date: x,
        reference_start: d(0),
        reference_end: d(365),
        notional: 1e6,
        rate: InterestRate::try_new(rate, dc(), Compounding::Simple).unwrap(),
    };
    DatedCatBond::from_fixed(
        &DatedFixedBond::try_new(d(0), vec![c], principal()).unwrap(),
        cover(rule),
        vest,
    )
    .unwrap()
}
fn digital() -> CatLossRule {
    CatLossRule::OccurrenceDigital { threshold: 100. }
}
fn agg() -> CatLossRule {
    CatLossRule::AggregateLayer {
        attachment: 50.,
        exhaustion: 150.,
    }
}
fn book(a: i32, known: Vec<CatEvent>, future: Vec<WeightedCatPath>) -> CatScenarioBook {
    CatScenarioBook::new(
        d(a),
        CatAsOf::ThroughToday,
        CatMeasure::Pricing,
        known,
        future,
    )
    .unwrap()
}
fn index() -> Arc<RateIndex> {
    let cal = BitsetCalendar::from_business_day_mask("all", d(-20), d(600), &[true; 621]).unwrap();
    Arc::new(
        RateIndex::ibor(
            "CAT-3M",
            Period::Months(3),
            Arc::new(cal),
            0,
            Bdc::Unadjusted,
            false,
            dc(),
        )
        .unwrap(),
    )
}
const NODES: [i32; 5] = [0, 90, 181, 273, 365];
fn floating(
    ix: Arc<RateIndex>,
    rule: CatLossRule,
    vest: CatCouponVesting,
    spread: f64,
) -> DatedCatBond {
    let leg = NODES
        .windows(2)
        .map(|w| CatIborCoupon {
            coupon: IborCoupon::resolve(
                ix.clone(),
                d(w[0]),
                d(w[1]),
                d(w[1]),
                dc(),
                None,
                IborCouponConvention::default(),
            )
            .unwrap(),
            notional: 1e6,
            gearing: 1.,
            spread,
        })
        .collect();
    DatedCatBond::from_ibor(d(0), leg, principal(), cover(rule), vest).unwrap()
}
fn rate_value<T: Real>(
    a: i32,
    s: i32,
    tr: &DatedCatBond,
    b: &CatScenarioBook,
    fixings: &IndexFixings,
    discount: T,
    forward: T,
) -> DatedCatValue<T> {
    let f = FlatForwardCurve::new(d(a), forward);
    let disc = FlatForwardCurve::new(d(a), discount);
    let market = OvernightMarket {
        as_of: d(a),
        history: fixings,
        policy: FixingPolicy::default(),
        forward: &f as &dyn YieldTermStructure<T>,
        curve_clock: &dc(),
    };
    tr.value(
        b,
        SwapValuationDates {
            settlement: d(s),
            npv_date: d(a),
            include_settlement_payments: false,
        },
        CatEntitlement::Buyer,
        &disc,
        &dc(),
        Some(&market),
    )
    .unwrap()
}
// Native Markov severity engine and dated terminal paths can agree in law for digital
// triggers, not for all cashflow models. Independently partition each Poisson count
// by its max and sum (conditional maximum and Gamma tails); representative profiles preserve
// the two threshold indicators only, not the original severity process.
#[test]
fn dated_terminal_law_matches_six_real_parametric_aggregate_controls_and_thinning() {
    let flat = FlatForwardCurve::new(d(0), 0.);
    for lam in [0.2_f64, 1.2, 3.] {
        for h in [0.7_f64, 2.] {
            let mut ps = vec![path((-lam).exp(), vec![])];
            let mut count = (-lam).exp();
            let mut series = 0.;
            let mut term = 1.;
            for n in 1..=42 {
                count *= lam / f64::from(n);
                series += term;
                term *= h / f64::from(n);
                let agg = ((-h).exp() * series).min(1.);
                let occ = -((n as f64) * (-(-h).exp()).ln_1p()).exp_m1();
                for (frac, severity) in [
                    (1. - agg, 0.25 * h / n as f64),
                    (agg - occ, 1.05 * h / n as f64),
                    (occ, 1.1 * h),
                ] {
                    if frac > 2e-15 {
                        ps.push(path(
                            frac * count,
                            (0..n).map(|_| ev(100, 100, severity)).collect(),
                        ));
                    }
                }
            }
            let scenarios = book(0, vec![], ps);
            let val = |rule| {
                fixed(0., CatCouponVesting::AtPayment, rule, None)
                    .value(
                        &scenarios,
                        SwapValuationDates::at(d(0)),
                        CatEntitlement::Buyer,
                        &flat,
                        &dc(),
                        None,
                    )
                    .unwrap()
                    .principal_pv
            };
            let old = CatBondSpec {
                face_amount: 1e6,
                coupon_rate: 0.,
                payment_times: vec![1.],
                accrual_fractions: vec![1.],
                discount_rate: 0.,
                risk: NotionalRisk::Digital { threshold: h },
                peril: CatPerilSpec::PoissonExponential {
                    lambda: lam,
                    mean_severity: 1.,
                },
            }
            .try_price_analytical()
            .unwrap();
            near(
                val(CatLossRule::AggregateDigital { threshold: h }),
                old.price,
                3e-8,
            );
            near(
                val(CatLossRule::OccurrenceDigital { threshold: h }),
                1e6 * (-lam * (-h).exp()).exp(),
                3e-8,
            );
        }
    }
}
#[test]
fn payment_vesting_detached_cash_and_recognition_order_do_not_move_with_settlement() {
    let c = FlatForwardCurve::new(d(0), 0.04);
    // Both events known before settlement; the second occurrence recognizes first.
    let known = vec![ev(40, 190, 60.), ev(80, 110, 60.)];
    let b = book(100, known, vec![path(1., vec![ev(250, 400, 200.)])]);
    let dates = |s| SwapValuationDates {
        settlement: d(s),
        npv_date: d(100),
        include_settlement_payments: false,
    };
    let calc = |v, s, owner| {
        fixed(0.1, v, agg(), Some(d(160)))
            .value(&b, dates(s), owner, &c, &dc(), None)
            .unwrap()
    };
    let at = calc(CatCouponVesting::AtPayment, 105, CatEntitlement::Buyer);
    let df = (-0.04_f64 * 265. / 365.).exp();
    near(at.coupon_pv, 30000. * df, 2e-10);
    near(at.principal_pv, 300000. * df, 2e-9);
    near(at.impaired_principal_pv, 700000. * df, 3e-9);
    near(at.loss.loss_fraction_at_final_redemption, 0.7, 1e-15);
    near(at.loss.eventual_loss_fraction, 1., 1e-15);
    near(
        calc(CatCouponVesting::AtExOrPayment, 105, CatEntitlement::Buyer).coupon_pv,
        90000. * df,
        1e-9,
    );
    let accrued = (110. + 80. * 0.9 + 175. * 0.3) / 365.;
    near(
        calc(
            CatCouponVesting::CalendarDayAccrual,
            105,
            CatEntitlement::Buyer,
        )
        .coupon_pv,
        1e5 * accrued * df,
        1e-9,
    );
    let skip = calc(CatCouponVesting::AtExOrPayment, 161, CatEntitlement::Buyer);
    assert_eq!(skip.payments.len(), 1);
    let held = calc(
        CatCouponVesting::AtExOrPayment,
        161,
        CatEntitlement::HeldSince(d(0)),
    );
    near(held.coupon_pv, 90000. * df, 1e-9);
    near(skip.principal_pv, at.principal_pv, 1e-12);
    near(
        skip.settlement_value,
        300000. * (-0.04_f64 * 204. / 365.).exp(),
        1e-9,
    );
}
fn fixture_paths(lag: i32) -> Vec<Vec<CatEvent>> {
    vec![
        vec![],
        vec![ev(120, 120 + lag, 60.), ev(235, 235 + lag, 60.)],
        vec![ev(181, 181 + lag, 100.)],
    ]
}
#[test]
fn actual_floating_coupon_and_weights_carry_through_the_cash_window() {
    let ix = index();
    let fix = IndexFixings::try_new(
        &ix,
        NODES
            .iter()
            .filter(|n| **n <= 181)
            .map(|n| (d(*n), 0.))
            .collect(),
    )
    .unwrap();
    let tr = floating(ix.clone(), digital(), CatCouponVesting::AtPayment, 0.06);
    let ps = fixture_paths(0);
    let mut value = 0.;
    for scenario in ps {
        // These worlds have different histories. Price each conditionally; only the
        // external validation mixture (not a known holder's law) averages over worlds.
        let (k, f) = scenario.into_iter().partition(|e| e.occurred <= d(181));
        let b = book(181, k, vec![path(1., f)]);
        let row = rate_value(181, 191, &tr, &b, &fix, 0.04, 0.);
        value += row.settlement_value / 3.;
    }
    near(value, 673958.5306497234, 2e-8); // source restarting at 191: 1010937.795974585
    let b = book(181, vec![ev(181, 181, 100.)], vec![path(1., vec![])]);
    let c = FlatForwardCurve::new(d(181), 0.04);
    let zero = tr
        .value(
            &b,
            SwapValuationDates::at(d(181)),
            CatEntitlement::Buyer,
            &c,
            &dc(),
            None,
        )
        .unwrap();
    near(zero.settlement_value, 0., 1e-15);
    near(zero.ibor_spread_annuity, 0., 1e-15);
    assert!(
        zero.payments
            .iter()
            .filter(|x| x.kind == CatCashKind::Coupon)
            .all(|x| x.unimpaired_cash.is_none())
    );
    let term = floating(
        ix.clone(),
        digital(),
        CatCouponVesting::CalendarDayAccrual,
        0.06,
    );
    let b = book(0, vec![], vec![path(1., vec![ev(181, 181, 100.)])]);
    let fix = IndexFixings::try_new(&ix, vec![(d(0), 0.02)]).unwrap();
    let base = rate_value(0, 0, &term, &b, &fix, 0.04, 0.03);
    // Loss on second coupon payment day does not cancel the elapsed days.
    let ann =
        1e6 * (90. * (-0.04_f64 * 90. / 365.).exp() + 91. * (-0.04_f64 * 181. / 365.).exp()) / 365.;
    near(base.ibor_spread_annuity, ann, 1e-8);
    near(base.principal_pv, 0., 1e-15);
    assert!(base.coupon_pv > 0.);
    let higher = IndexFixings::try_new(&ix, vec![(d(0), 0.023)]).unwrap();
    near(
        rate_value(0, 0, &term, &b, &higher, 0.04, 0.03).coupon_pv - base.coupon_pv,
        1e6 * 0.003 * 90. / 365. * (-0.04_f64 * 90. / 365.).exp(),
        1e-9,
    );
    let bumped = floating(ix, digital(), CatCouponVesting::CalendarDayAccrual, 0.0601);
    near(
        rate_value(0, 0, &bumped, &b, &fix, 0.04, 0.03).coupon_pv - base.coupon_pv,
        ann * 0.0001,
        1e-9,
    );
    let bars = rate_value(
        0,
        0,
        &term,
        &b,
        &fix,
        Dual::<2>::variable(0.04, 0),
        Dual::<2>::variable(0.03, 1),
    );
    let f = |r, l| rate_value(0, 0, &term, &b, &fix, r, l).coupon_pv;
    near(
        bars.coupon_pv.d[0],
        (f(0.04001, 0.03) - f(0.03999, 0.03)) / 0.00002,
        3e-5,
    );
    near(
        bars.coupon_pv.d[1],
        (f(0.04, 0.03001) - f(0.04, 0.02999)) / 0.00002,
        3e-5,
    );
}
#[test]
fn original_insured_event_vs_principal_haircut_and_out_of_order_recognition() {
    let flat = FlatForwardCurve::new(d(0), 0.);
    let v = |rule, b: &CatScenarioBook| {
        fixed(0., CatCouponVesting::AtPayment, rule, None)
            .value(
                b,
                SwapValuationDates::at(d(0)),
                CatEntitlement::Buyer,
                &flat,
                &dc(),
                None,
            )
            .unwrap()
    };
    let b = book(
        0,
        vec![],
        vec![
            path(1., vec![ev(120, 520, 60.), ev(200, 600, 60.)]),
            path(1., vec![ev(181, 581, 100.)]),
            path(1., vec![]),
        ],
    );
    let o = v(digital(), &b);
    near(o.loss.insured_event_probability, 2. / 3., 1e-12);
    near(o.loss.eventual_loss_fraction, 1. / 3., 1e-12);
    near(o.loss.loss_fraction_at_final_redemption, 0., 1e-15);
    near(o.impaired_principal_pv, 0., 1e-15);
    near(o.principal_pv, 1e6, 1e-8);
    let b = book(
        0,
        vec![],
        vec![path(1., vec![ev(50, 220, 60.), ev(100, 170, 60.)])],
    );
    let ol = v(
        CatLossRule::OccurrenceLayer {
            attachment: 50.,
            exhaustion: 150.,
        },
        &b,
    );
    near(ol.impaired_principal_pv, 200000., 1e-8);
    near(v(agg(), &b).impaired_principal_pv, 700000., 1e-8);
    let bad = ev(8, 7, 100.);
    assert!(
        CatScenarioBook::new(
            d(10),
            CatAsOf::ThroughToday,
            CatMeasure::Physical,
            vec![bad],
            vec![path(1., vec![])]
        )
        .is_err()
    );
    for (cut, known) in [(CatAsOf::BeforeToday, false), (CatAsOf::ThroughToday, true)] {
        let e = ev(10, 11, 100.);
        assert_eq!(
            CatScenarioBook::new(
                d(10),
                cut,
                CatMeasure::Physical,
                vec![e],
                vec![path(1., vec![])]
            )
            .is_ok(),
            known
        );
        assert_eq!(
            CatScenarioBook::new(
                d(10),
                cut,
                CatMeasure::Pricing,
                vec![],
                vec![path(1., vec![e])]
            )
            .is_ok(),
            !known
        );
    }
}
#[test]
fn seasonal_eventset_matches_complete_ql_blocks_shared_anniversaries_and_leap_dates() {
    let y = |year, month, day| Date::from_ymd(year, month, day).unwrap();
    let ev = [
        (y(2019, 1, 1), 1.),
        (y(2019, 6, 20), 2.),
        (y(2020, 1, 1), 3.),
        (y(2020, 2, 29), 4.),
        (y(2020, 12, 31), 5.),
        (y(2021, 1, 1), 6.),
        (y(2021, 6, 21), 7.),
        (y(2022, 1, 1), 8.),
        (y(2022, 6, 20), 9.),
    ];
    let map = |a, b| seasonal_cat_paths((y(2019, 1, 1), y(2022, 12, 31)), &ev, (a, b), 5);
    let xs = map(y(2025, 1, 1), y(2026, 1, 1)).unwrap();
    assert_eq!(xs.len(), 3);
    assert_eq!(
        xs.iter()
            .map(|p| p
                .events
                .iter()
                .map(|e| e.severity as u8)
                .collect::<Vec<_>>())
            .collect::<Vec<_>>(),
        [vec![1, 2, 3], vec![4, 5, 6], vec![7, 8]]
    );
    assert_eq!(xs[1].events[0].occurred, y(2025, 2, 28));
    assert_eq!(xs[1].events[0].recognized, y(2025, 3, 5));
    assert_eq!(
        map(y(2024, 6, 20), y(2024, 6, 21))
            .unwrap()
            .iter()
            .map(|p| p.events.len())
            .collect::<Vec<_>>(),
        [1, 0, 1, 1]
    );
    assert_eq!(
        map(y(2025, 6, 20), y(2027, 6, 21)).unwrap()[0].events.len(),
        6
    );
    assert!(map(y(2024, 2, 29), y(2024, 8, 29)).is_err());
    assert!(map(y(2025, 1, 1), y(2030, 1, 1)).is_err());
}
#[test]
fn amortizing_principal_at_risk_is_not_terminal_face_or_eventual_gross_loss() {
    let bond = DatedFixedBond::try_new(
        d(0),
        vec![],
        vec![
            DatedPrincipal {
                payment_date: d(90),
                face_repaid: 250000.,
                amount: 245000.,
            },
            DatedPrincipal {
                payment_date: d(365),
                face_repaid: 750000.,
                amount: 825000.,
            },
        ],
    )
    .unwrap();
    let tr =
        DatedCatBond::from_fixed(&bond, cover(digital()), CatCouponVesting::AtPayment).unwrap();
    let b = CatScenarioBook::new(
        d(0),
        CatAsOf::ThroughToday,
        CatMeasure::Physical,
        vec![ev(-1, 40, 1e6)],
        vec![
            path(2., vec![ev(366, 366, 100.)]),
            path(1., vec![ev(110, 181, 100.)]),
        ],
    )
    .unwrap();
    let c = FlatForwardCurve::new(d(0), 0.035);
    let dates = SwapValuationDates {
        settlement: d(90),
        npv_date: d(45),
        include_settlement_payments: true,
    };
    let v = tr
        .value(&b, dates, CatEntitlement::Buyer, &c, &dc(), None)
        .unwrap();
    assert_eq!(v.measure, CatMeasure::Physical);
    near(v.loss.loss_fraction_at_final_redemption, 1. / 3., 1e-15);
    near(
        v.impaired_principal_pv,
        275000. * (-0.035_f64 * 320. / 365.).exp(),
        1e-8,
    );
    near(
        v.settlement_value,
        245000. + 550000. * (-0.035_f64 * 275. / 365.).exp(),
        1e-8,
    );
    near(v.dirty_per_100.unwrap(), v.settlement_value / 1e4, 1e-12);
    let v = tr
        .value(
            &b,
            SwapValuationDates {
                include_settlement_payments: false,
                ..dates
            },
            CatEntitlement::Buyer,
            &c,
            &dc(),
            None,
        )
        .unwrap();
    near(v.dirty_per_100.unwrap(), v.settlement_value / 7500., 1e-12);
    near(v.payments[0].expected_cash, 550000., 1e-8);
    let paid = book(365, vec![ev(115, 180, 105.)], vec![path(1., vec![])]);
    let v = tr
        .value(
            &paid,
            SwapValuationDates::at(d(365)),
            CatEntitlement::Buyer,
            &c,
            &dc(),
            None,
        )
        .unwrap();
    assert_eq!(v.dirty_per_100, None);
    assert!(v.payments.is_empty());
    near(v.loss.eventual_loss_fraction, 1., 1e-12);
}
