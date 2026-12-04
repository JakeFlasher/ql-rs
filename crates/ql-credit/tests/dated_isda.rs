use ql_ad::{Dual2, Real};
use ql_credit::{
    DatedCds, IsdaDiscount,
    ProtectionSide::{Buyer, Seller},
    SurvivalProbabilityCurve, price_dated_isda_cds as price,
    price_dated_isda_cds_with_settlement_flows as price_inc,
};
use ql_curves::{DiscountCurve, FlatForwardCurve};
use ql_time::*;
use std::sync::Arc;

fn contract(start: Date, rebates: bool) -> DatedCds {
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let bdc = BusinessDayConvention::Following;
    let rule = DateGenerationRule::Cds2015;
    let end = cds_maturity(start, Period::Years(2), rule)
        .unwrap()
        .unwrap();
    let s = ScheduleBuilder::new(start, end, Period::Months(3), cal.clone())
        .rule(rule)
        .convention(bdc)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .try_build()
        .unwrap();
    DatedCds::try_new(
        &s,
        &cal,
        bdc,
        start,
        start,
        cal.try_advance(start, Period::Days(3), bdc, false).unwrap(),
        true,
        rebates,
    )
    .unwrap()
}
fn close(got: f64, want: f64, tol: f64) {
    assert!((got - want).abs() <= tol, "{got} != {want}");
}

#[test]
fn spot_seasoned_and_forward_legs_match_quantlib_isda() {
    let trade = Date::from_ymd(2026, 8, 17).unwrap();
    // QuantLib deb55dc: Taylor / HalfDayBias / Piecewise, dollars per million face.
    for (start, eval, uf, rebate, legs, fair) in [
        (
            trade,
            trade,
            0.02,
            true,
            [
                26301.37366958332,
                -19233.86485135519,
                -57.73060181640903,
                1582.942970503268,
                -19995.06910109471,
                -11402.34791417972,
            ],
            0.01485227274933809,
        ),
        (
            trade,
            trade.add_days(7),
            0.02,
            true,
            [
                26041.30784764645,
                -19254.16333008944,
                -56.97870258296098,
                0.,
                0.,
                6730.165814974051,
            ],
            0.01348512056075571,
        ),
        (
            trade.add_days(184),
            trade,
            0.,
            false,
            [
                25586.01277360332,
                -18737.62239195595,
                -56.21861597302996,
                0.,
                0.,
                6792.171765674342,
            ],
            0.01361404130364239,
        ),
    ] {
        let c = contract(start, rebate);
        let yc = IsdaDiscount::Flat(FlatForwardCurve::new(eval, 0.03));
        let hc = SurvivalProbabilityCurve::new(eval, vec![7.], vec![0.025]);
        for (side, sign) in [(Buyer, 1.), (Seller, -1.)] {
            let v = price(&c, side, 1e6, 0.01, uf, 0.4, &yc, &hc).unwrap();
            for (got, want) in [
                v.protection,
                v.scheduled_premium,
                v.accrual_on_default,
                v.rebate,
                v.upfront,
                v.npv,
            ]
            .into_iter()
            .zip(legs)
            {
                close(got, sign * want, 2e-8);
            }
            close(v.fair_spread.unwrap(), fair, 2e-14);
            if let Some(u) = v.fair_upfront {
                close(
                    price(&c, side, 1e6, 0.01, u, 0.4, &yc, &hc).unwrap().npv,
                    0.,
                    1e-10,
                );
            } else {
                assert!(eval > c.cash_settlement());
            }
        }
    }
}

#[test]
fn survival_tail_and_zero_hazard_jets_span_all_knots() {
    let start = Date::from_ymd(2026, 8, 17).unwrap();
    let c = contract(start, true);
    let t = f64::from(c.maturity() - start) / 365.;
    let rate = Dual2::<2>::variable(-0.02, 0);
    let hazard = Dual2::<2>::variable(0., 1);
    let zero = Dual2::from_value(0.);
    let d = |x: f64| (-rate * x).exp();
    // Last curve pillars precede protection maturity: still integrate the full tail.
    let yc = IsdaDiscount::LogLinear(DiscountCurve::new(
        start,
        vec![0.3, 0.9],
        vec![d(0.3), d(0.9)],
    ));
    let hc = SurvivalProbabilityCurve::new(start, vec![0.6, 1.1], vec![hazard; 2]);
    let y = price(&c, Buyer, 1., zero, zero, Dual2::from_value(0.4), &yc, &hc).unwrap();
    let r = rate.val;
    let integral = -(-r * t).exp_m1() / r;
    let first_moment = (1.0 - (1. + r * t) * (-r * t).exp()) / (r * r);
    assert_eq!(y.protection.val, 0.0);
    close(y.protection.d1[1], 0.6 * integral, 1e-12);
    close(y.protection.d2[1][1], -1.2 * first_moment, 3e-12);
    close(y.protection.d2[0][1], -0.6 * first_moment, 1e-12);
    assert!(y.clean_annuity.val > 0.);
    assert_eq!(y.fair_spread.unwrap().val, 0.);
}

#[test]
fn cash_on_valuation_date_and_recovery_limit() {
    let start = Date::from_ymd(2026, 8, 17).unwrap();
    let c = contract(start, true);
    let eval = c.cash_settlement();
    let yc = IsdaDiscount::Flat(FlatForwardCurve::new(eval, 0.));
    let hc = SurvivalProbabilityCurve::new(eval, vec![5.], vec![0.02]);
    let v = price_inc(&c, Buyer, 100., 0.01, 0.02, 1., &yc, &hc, true).unwrap();
    assert_eq!((v.upfront, v.protection), (-2., 0.));
    assert!(v.rebate > 0.);
    let h = price(&c, Buyer, 100., 0.01, 0.02, 1., &yc, &hc).unwrap();
    assert_eq!((h.rebate, h.upfront, h.fair_upfront), (0., 0., None));
    close(v.fair_upfront.unwrap(), -0.01 * v.clean_annuity, 1e-16);
}

#[test]
fn invalid_market_shapes_and_clocks_are_not_silently_repaired() {
    let d = Date::from_ymd(2025, 6, 19).unwrap();
    let c = contract(d, true);
    let yc = IsdaDiscount::Flat(FlatForwardCurve::with_day_counter(
        d,
        0.04,
        DayCounter::Act360,
    ));
    let mut hc = SurvivalProbabilityCurve::new(d, vec![1., 5.], vec![0.025, 0.04]);
    assert!(price(&c, Buyer, 1., 0.01, 0., 0.4, &yc, &hc).is_err());
    let yc = IsdaDiscount::Flat(FlatForwardCurve::new(d, 0.04));
    hc.pillar_times[1] = 1.0;
    assert!(price(&c, Buyer, 1., 0.01, 0., 0.4, &yc, &hc).is_err());
    hc.pillar_times[1] = 5.;
    hc.reference_date = d.add_days(1);
    assert!(price(&c, Buyer, 1., 0.01, 0., 0.4, &yc, &hc).is_err());
}

#[test]
fn inclusive_final_coupon_applies_to_single_period() {
    let start = Date::from_ymd(2024, 3, 20).unwrap();
    let end = Date::from_ymd(2024, 6, 20).unwrap();
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let b = BusinessDayConvention::Following;
    let s = ScheduleBuilder::new(start, end, Period::Months(3), cal.clone())
        .rule(DateGenerationRule::Cds)
        .convention(b)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .try_build()
        .unwrap();
    let y = IsdaDiscount::Flat(FlatForwardCurve::new(start, 0.));
    let h = SurvivalProbabilityCurve::new(start, vec![1.], vec![0.]);
    for (last, expected_days) in [(false, 92.), (true, 93.)] {
        let c = DatedCds::try_new(&s, &cal, b, start, start, start, last, false).unwrap();
        let p = price(&c, Buyer, 1e6, 0.01, 0., 0.4, &y, &h).unwrap();
        close(p.scheduled_premium, -1e4 * expected_days / 360., 1e-12);
    }
}

#[test]
fn near_par_upfront_prices_original_cash_not_two_rounded_legs() {
    let a = Date::from_ymd(2025, 1, 2).unwrap();
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let b = BusinessDayConvention::Unadjusted;
    let dates = ScheduleBuilder::new(a, a.add_days(405), Period::Years(2), cal.clone())
        .convention(b)
        .try_build()
        .unwrap();
    let cds = DatedCds::try_new(&dates, &cal, b, a, a, a.add_days(3), false, false).unwrap();
    type A = Dual2<1>;
    let discount = IsdaDiscount::Flat(FlatForwardCurve::new(a, A::zero()));
    let hazard = SurvivalProbabilityCurve::new(a, vec![2.], vec![A::zero()]);
    // At 405/360 = 9/8 the exact premium differs from its rounded fee by 2^-61.
    let s = (1. + f64::EPSILON) / 64.;
    let fee = -(s * 1.125);
    let live = |x| A {
        val: x,
        d1: [x],
        d2: [[0.]],
    };
    for (side, sign) in [(Buyer, -1.), (Seller, 1.)] {
        let value = price(
            &cds,
            side,
            2_f64.powi(30),
            live(s),
            live(fee),
            A::from_f64(0.4),
            &discount,
            &hazard,
        )
        .unwrap();
        assert_eq!(value.upfront.val + value.scheduled_premium.val, 0.);
        assert_eq!(value.npv.val, sign * 2_f64.powi(-31));
        assert_eq!(value.npv.d1, [value.npv.val]);
    }
}

#[test]
fn subnormal_discount_does_not_erase_the_protection_integral() {
    let e = Date::from_ymd(2026, 1, 1).unwrap();
    let mat = e.add_days(365);
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let b = BusinessDayConvention::Unadjusted;
    let s = ScheduleBuilder::new(e, mat, Period::Years(1), cal.clone())
        .convention(b)
        .try_build()
        .unwrap();
    let cds = DatedCds::try_new(&s, &cal, b, e, e, e, false, false).unwrap();
    let h = 0.02;
    let r = 710.;
    let v = ql_credit::price_dated_isda_cds(
        &cds,
        ql_credit::ProtectionSide::Buyer,
        1e6,
        0.01,
        0.,
        0.4,
        &IsdaDiscount::Flat(FlatForwardCurve::new(e, r)),
        &SurvivalProbabilityCurve::new(e, vec![1.], vec![h]),
    )
    .unwrap();
    close(v.protection, 600_000. * h / (r + h), 1e-12);
}
