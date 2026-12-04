use ql_ad::{Dual2, Real};
use ql_credit::{
    AffineCdsConvention::{self, Contract, IsdaHalfDay},
    AffineCdsError, AffineCondition, AffineTail,
    CdsDefaultPayment::{self, AtCouponPayment, AtDefault},
    CdsDefaultPremium::{self, FullCoupon, ProRata},
    CdsPremiumEntitlement::{self, AccrualEnd, PaymentDate},
    CirIntensity, DatedAffineSurvival, DatedCds, IsdaDiscount,
    ProtectionSide::{Buyer, Seller},
    SurvivalProbabilityCurve, price_dated_affine_cds, price_dated_isda_cds,
};
use ql_curves::FlatForwardCurve;
use ql_time::*;
use std::sync::Arc;
fn origin() -> Date {
    Date::from_ymd(2024, 1, 2).unwrap()
}
fn cds(
    a: Date,
    z: Date,
    tenor: i32,
    begin: Date,
    cash: Date,
    basis: DayCounter,
    bdc: BusinessDayConvention,
) -> DatedCds {
    let b = BusinessDayConvention::Unadjusted;
    let s = ScheduleBuilder::new(
        a,
        z,
        Period::Days(tenor),
        Arc::new(BitsetCalendar::null_calendar()),
    )
    .rule(DateGenerationRule::Forward)
    .convention(b)
    .try_build()
    .unwrap();
    DatedCds::try_new_with_day_count(
        &s,
        &BitsetCalendar::weekend_only(),
        bdc,
        a,
        begin,
        cash,
        false,
        false,
        basis,
    )
    .unwrap()
}
fn contract(
    entitlement: CdsPremiumEntitlement,
    accrual: CdsDefaultPremium,
    payment: CdsDefaultPayment,
) -> AffineCdsConvention {
    Contract {
        premium_entitlement: entitlement,
        default_premium: accrual,
        default_payment: payment,
    }
}
fn zero<T: Real>() -> CirIntensity<T> {
    CirIntensity {
        x0: T::zero(),
        kappa: T::zero(),
        theta: T::zero(),
        sigma: T::zero(),
    }
}
fn close(a: f64, b: f64, e: f64) {
    assert!((a - b).abs() <= e, "{a:e} vs {b:e}");
}

#[test]
fn issued_coupon_conventions_are_not_the_four_period_summary() {
    let a = origin();
    let law = DatedAffineSurvival::from_shift(
        a,
        DayCounter::Act365Fixed,
        CirIntensity {
            x0: 0.022,
            kappa: 0.45,
            theta: 0.028,
            sigma: 0.14,
        },
        vec![(a, 0.004)],
        AffineTail::Flat,
    )
    .unwrap();
    let dd = IsdaDiscount::Flat(FlatForwardCurve::new(a, 0.04));
    for (basis, conv, bps) in [
        (
            DayCounter::Act365Fixed,
            contract(AccrualEnd, ProRata, AtDefault),
            177.5618506104348,
        ),
        (DayCounter::Act360, IsdaHalfDay, 175.1082078143905),
    ] {
        let trade = cds(
            a,
            a.add_days(1825),
            365,
            a,
            a.add_days(3),
            basis,
            BusinessDayConvention::Unadjusted,
        );
        let price = |side, s, u| {
            price_dated_affine_cds(
                &trade,
                side,
                1e6,
                s,
                u,
                0.4,
                &dd,
                &law,
                AffineCondition::State(0.022),
                conv,
                false,
            )
            .unwrap()
        };
        let v = price(Buyer, 0.013, 0.02);
        close(v.protection, 73701.12659490626, 2e-8);
        close(v.fair_spread.unwrap() * 10000., bps, 5e-10);
        close(v.npv, -price(Seller, 0.013, 0.02).npv, 0.);
        close(price(Buyer, v.fair_spread.unwrap(), 0.).npv, 0., 2e-10);
        close(price(Buyer, 0.013, v.fair_upfront.unwrap()).npv, 0., 2e-10);
    }
}

#[test]
fn default_timing_and_accrual_are_separate_contracts() {
    type A = Dual2<1>;
    let a = origin();
    let h = 0.07;
    let r = 0.04;
    let law = DatedAffineSurvival::from_shift(
        a,
        DayCounter::Act365Fixed,
        zero(),
        vec![(a, A::from_f64(h))],
        AffineTail::Flat,
    )
    .unwrap();
    let dd = IsdaDiscount::Flat(FlatForwardCurve::new(a, A::from_f64(r)));
    let t = cds(
        a,
        a.add_days(365),
        365,
        a,
        a.add_days(3),
        DayCounter::Act365Fixed,
        BusinessDayConvention::Unadjusted,
    );
    for timing in [AtDefault, AtCouponPayment] {
        let u = if timing == AtDefault { r + h } else { h };
        let d = if timing == AtDefault { 1. } else { (-r).exp() };
        let mass = d * h * (-(-u).exp_m1()) / u;
        let moment = d * h * (1. - (1. + u) * (-u).exp()) / (u * u);
        for (ac, owed) in [
            (CdsDefaultPremium::None, 0.),
            (ProRata, moment),
            (FullCoupon, mass),
        ] {
            let z = price_dated_affine_cds(
                &t,
                Buyer,
                100.,
                A::one(),
                A::zero(),
                A::variable(1., 0),
                &dd,
                &law,
                AffineCondition::Alive,
                contract(AccrualEnd, ac, timing),
                false,
            )
            .unwrap();
            close(z.protection.val, 0., 0.);
            close(z.protection.d1[0], -100. * mass, 5e-12);
            close(z.scheduled_premium.val, -100. * (-(r + h)).exp(), 2e-12);
            close(z.accrual_on_default.val, -100. * owed, 5e-11);
        }
    }
}

#[test]
fn delayed_premium_condition_and_maturity_support_are_dated() {
    let a = origin();
    let end = a.add_days(368); // Saturday, payment the following Monday
    let trade = cds(
        a,
        end,
        370,
        a,
        a.add_days(2),
        DayCounter::Act365Fixed,
        BusinessDayConvention::Following,
    );
    assert_eq!(trade.latest_payment_date(), end.add_days(2));
    let s = end.add_days(1);
    let dd = IsdaDiscount::Flat(FlatForwardCurve::new(s, 0.));
    let law = DatedAffineSurvival::from_shift(
        a,
        DayCounter::Act365Fixed,
        zero(),
        vec![(a, 0.05), (end, 0.05)],
        AffineTail::Reject,
    )
    .unwrap();
    let price = |e, l| {
        price_dated_affine_cds(
            &trade,
            Buyer,
            100.,
            0.01,
            0.02,
            0.4,
            &dd,
            l,
            AffineCondition::State(0.12),
            contract(e, ProRata, AtDefault),
            false,
        )
    };
    let known = price(AccrualEnd, &law).unwrap();
    close(known.npv, -368. / 365., 1e-14);
    assert!(known.fair_upfront.is_none());
    assert_eq!(known.protection, 0.);
    assert!(matches!(
        price(PaymentDate, &law),
        Err(AffineCdsError::Survival(_))
    ));
    let flat = DatedAffineSurvival::from_shift(
        a,
        DayCounter::Act365Fixed,
        zero(),
        vec![(a, 0.05)],
        AffineTail::Flat,
    )
    .unwrap();
    close(
        price(PaymentDate, &flat).unwrap().npv,
        known.npv * (-0.17_f64 / 365.).exp(),
        1e-14,
    );

    // Day 1 + two model days can be one binary ulp beyond the day-3 knot.
    let z = a.add_days(3);
    let s = a.add_days(1);
    let law = DatedAffineSurvival::from_shift(
        a,
        DayCounter::Act365Fixed,
        zero(),
        vec![(a, 0.05), (z, 0.05)],
        AffineTail::Reject,
    )
    .unwrap();
    let trade = cds(
        a,
        z,
        30,
        a,
        s,
        DayCounter::Act360,
        BusinessDayConvention::Unadjusted,
    );
    let v = price_dated_affine_cds(
        &trade,
        Buyer,
        1.,
        0.,
        0.,
        0.,
        &IsdaDiscount::Flat(FlatForwardCurve::new(s, 0.)),
        &law,
        AffineCondition::Alive,
        IsdaHalfDay,
        false,
    )
    .unwrap();
    close(v.protection, -(-0.05_f64 * 2. / 365.).exp_m1(), 2e-18);
}

#[test]
fn original_fitted_market_and_cash_after_survival_underflow() {
    let a = origin();
    let dd = IsdaDiscount::Flat(FlatForwardCurve::new(a, 0.023));
    let trade = cds(
        a,
        a.add_days(730),
        91,
        a,
        a.add_days(3),
        DayCounter::Act360,
        BusinessDayConvention::Following,
    );
    let market = SurvivalProbabilityCurve::new(a, vec![0.4, 1., 2.5], vec![0.03, 0.7, 0.09]);
    let law = DatedAffineSurvival::fit_market(
        DayCounter::Act365Fixed,
        zero(),
        market.clone(),
        AffineTail::Flat,
    )
    .unwrap();
    let old = price_dated_isda_cds(&trade, Buyer, 1e5, 0.013, 0.02, 0.4, &dd, &market).unwrap();
    let new = price_dated_affine_cds(
        &trade,
        Buyer,
        1e5,
        0.013,
        0.02,
        0.4,
        &dd,
        &law,
        AffineCondition::Alive,
        IsdaHalfDay,
        false,
    )
    .unwrap();
    close(new.protection, old.protection, 1e-8);
    close(new.accrual_on_default, old.accrual_on_default, 1e-8);
    close(new.npv, old.npv, 1e-8);
    close(new.rebate, old.rebate, 1e-13);
    let market = SurvivalProbabilityCurve::new(a, vec![1., 2.], vec![800., 0.1]);
    let law =
        DatedAffineSurvival::fit_market(DayCounter::Act365Fixed, zero(), market, AffineTail::Flat)
            .unwrap();
    let trade = cds(
        a,
        a.add_days(730),
        365,
        a.add_days(365),
        a.add_days(367),
        DayCounter::Act365Fixed,
        BusinessDayConvention::Unadjusted,
    );
    let z = price_dated_affine_cds(
        &trade,
        Buyer,
        1e300,
        0.,
        0.,
        0.,
        &IsdaDiscount::Flat(FlatForwardCurve::new(a, 0.)),
        &law,
        AffineCondition::Alive,
        contract(AccrualEnd, CdsDefaultPremium::None, AtDefault),
        false,
    )
    .unwrap();
    let target = (1e300_f64.ln() - 800.).exp() * -(-0.1_f64).exp_m1();
    assert!(z.protection > 0.);
    close(z.protection / target, 1., 6e-14);
    // Standalone per-unit annuity rounds to zero; its relative fair rate does not.
    assert_eq!(z.risky_annuity, 0.);
    close(z.fair_spread.unwrap(), 0.1_f64.exp_m1(), 2e-14);
}

#[test]
fn forward_protection_and_coupon_entitlement_have_distinct_cutoffs() {
    let a = origin();
    let law = DatedAffineSurvival::from_shift(
        a,
        DayCounter::Act365Fixed,
        zero(),
        vec![(a, 0.)],
        AffineTail::Flat,
    )
    .unwrap();
    let disc = IsdaDiscount::Flat(FlatForwardCurve::new(a, 0.));
    // The first accrual ends on Saturday (day 4) and pays on Monday (day 6).
    for (begin, ent, include, owed_days) in [
        (5, AccrualEnd, false, 8.),
        (5, PaymentDate, false, 12.),
        (6, PaymentDate, false, 8.),
        (6, PaymentDate, true, 12.),
        (4, AccrualEnd, false, 8.),
        (4, AccrualEnd, true, 12.),
    ] {
        let c = cds(
            a,
            a.add_days(12),
            4,
            a.add_days(begin),
            a.add_days(8),
            DayCounter::Act360,
            BusinessDayConvention::Following,
        );
        let v = price_dated_affine_cds(
            &c,
            Buyer,
            360.,
            1.,
            0.,
            0.4,
            &disc,
            &law,
            AffineCondition::Alive,
            contract(ent, FullCoupon, AtCouponPayment),
            include,
        )
        .unwrap();
        close(v.scheduled_premium, -owed_days, 3e-15);
        assert_eq!((v.protection, v.accrual_on_default), (0., 0.));
    }
    // A later start can be several coupons inside a 5Y CDS2015 schedule.
    let a = Date::from_ymd(2026, 10, 30).unwrap();
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let rule = DateGenerationRule::Cds2015;
    let end = cds_maturity(a, Period::Years(5), rule).unwrap().unwrap();
    let dates = ScheduleBuilder::new(a, end, Period::Months(3), cal.clone())
        .rule(rule)
        .convention(BusinessDayConvention::Following)
        .termination_convention(BusinessDayConvention::Unadjusted)
        .try_build()
        .unwrap();
    let h = 0.02;
    let r = 0.03;
    let law = DatedAffineSurvival::from_shift(
        a,
        DayCounter::Act365Fixed,
        zero(),
        vec![(a, h)],
        AffineTail::Flat,
    )
    .unwrap();
    let disc = IsdaDiscount::Flat(FlatForwardCurve::new(a, r));
    let years = |d: Date| f64::from(d.days() - a.days()) / 365.;
    for begin in [
        Date::from_ymd(2027, 10, 30).unwrap(),
        Date::from_ymd(2028, 10, 30).unwrap(),
    ] {
        let c = DatedCds::try_new(
            &dates,
            &cal,
            BusinessDayConvention::Following,
            a,
            begin,
            begin.add_days(3),
            false,
            false,
        )
        .unwrap();
        let v = price_dated_affine_cds(
            &c,
            Buyer,
            1e4,
            0.01,
            0.,
            0.4,
            &disc,
            &law,
            AffineCondition::Alive,
            contract(PaymentDate, ProRata, AtDefault),
            false,
        )
        .unwrap();
        close(
            v.protection,
            6000. * h / (h + r) * ((-(h + r) * years(begin)).exp() - (-(h + r) * years(end)).exp()),
            3e-10,
        );
    }
}
