use ql_ad::{Dual, Real};
use ql_credit::*;
use ql_curves::{FlatForwardCurve, SwapPayment, SwapValuationDates};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DateGenerationRule, DayCounter as Dc, Period,
    ScheduleBuilder,
};
use std::sync::Arc;

fn e() -> Date {
    Date::from_ymd(2026, 5, 15).unwrap()
}
fn pay(c: &BitsetCalendar) -> SwapPayment<'_> {
    SwapPayment {
        calendar: c,
        convention: B::Unadjusted,
        lag_business_days: 0,
    }
}
fn trade<T: Real>(
    c: &BitsetCalendar,
    start: Date,
    end: Date,
    terms: RankCreditTerms<T>,
) -> DatedNthDefault<T> {
    let tenor = Period::Months(3);
    let s = ScheduleBuilder::new(start, end, tenor, Arc::new(c.clone()))
        .rule(DateGenerationRule::Forward)
        .convention(B::Unadjusted)
        .termination_convention(B::Unadjusted)
        .try_build()
        .unwrap();
    DatedNthDefault::new(&s, tenor, Dc::Act365Fixed, pay(c), terms).unwrap()
}
fn terms<T: Real>(rank: usize, start: Date, ac: bool, rate: T, up: T) -> RankCreditTerms<T> {
    RankCreditTerms {
        rank,
        side: ProtectionSide::Buyer,
        notional: T::from_f64(1e6),
        running_spread: rate,
        upfront_fraction: up,
        upfront_date: start,
        accrual_on_default: ac,
    }
}
fn market<'a, T: Real>(
    c: &'a BitsetCalendar,
    today: Date,
    law: &'a FactorCopulaFamily<T>,
    days: u32,
) -> RankCreditMarket<'a, T> {
    RankCreditMarket {
        as_of: today,
        dates: SwapValuationDates {
            npv_date: today,
            settlement: today,
            include_settlement_payments: true,
        },
        discount_clock: &Dc::Act365Fixed,
        surviving_copula: law,
        max_step_days: days,
        default_payment: pay(c),
    }
}
#[derive(Clone, Copy)]
struct Book {
    sc: usize,
    k: usize,
    days: u32,
    ac: bool,
}
fn value<T: Real>(b: Book, rate: T, up: T, shock: [T; 4]) -> DatedNthValue<T> {
    let (h, r, beta, recovery) = (shock[0], shock[1], shock[2], shock[3]);
    let c = BitsetCalendar::weekend_only();
    let start = e().add_days(if b.sc == 4 { 60 } else { 0 });
    let bond = trade(
        &c,
        start,
        start.add_days(365),
        terms(b.k, start, b.ac, rate, up),
    );
    let curves = [h + if b.sc == 2 { 0.26 } else { 0.22 }, T::from_f64(0.41)]
        .map(|v| SurvivalProbabilityCurve::new(e(), vec![5.], vec![v]));
    let names = [0, 1].map(|i| RankName {
        status: RankNameStatus::Alive {
            curve: &curves[i],
            clock: &Dc::Act365Fixed,
        },
        recovery: if i == 1 {
            recovery + if b.sc == 3 { 0.8 } else { 0.4 }
        } else {
            T::from_f64(0.4)
        },
        claim_multiplier: T::one(),
    });
    let law = FactorCopulaFamily::Gaussian {
        loadings: vec![beta, if b.sc == 6 { -beta } else { beta }],
    };
    let yc = FlatForwardCurve::new(e(), r + if b.sc == 1 { 0.061 } else { 0.034 });
    bond.price(&names, market(&c, e(), &law, b.days), &yc)
        .unwrap()
}
fn near(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() < t, "{a} vs {b} tol {t}")
}
#[test]
fn discounted_source_cash_and_executable_fair_quotes() {
    let b = Book {
        sc: 0,
        k: 1,
        days: 1,
        ac: true,
    };
    let shocks = [0., 0., 0., 0.];
    let x = value(b, 0.021, -0.018, shocks);
    near(x.protection, 276_207.182_590_657_8, 0.001);
    near(x.upfront + x.scheduled_premium, 3895.40816733780, 0.001);
    near(x.npv, 278911.9756947493, 0.001);
    near(
        x.npv,
        x.protection + x.scheduled_premium + x.default_accrual + x.upfront,
        2e-10,
    );
    near(
        value(b, x.fair_running_spread.unwrap(), -0.018, shocks).npv,
        0.,
        2e-9,
    );
    near(
        value(b, 0.021, x.fair_upfront.unwrap(), shocks).npv,
        0.,
        2e-9,
    );
    // C++'s fairPremium omits nonzero upfront. It is not a break-even running quote.
    near(
        value(b, 0.3792266998333601, -0.018, shocks).npv,
        18000.,
        0.001,
    );
}
#[test]
fn risk_and_signals_are_per_name_not_first_name_recovery() {
    let b = Book {
        sc: 3,
        k: 2,
        days: 7,
        ac: true,
    };
    let raw = [0., 0., 0.69, 0.];
    let ad = value(
        b,
        Dual::<4>::from_value(0.021),
        Dual::from_value(-0.018),
        std::array::from_fn(|j| Dual::variable(raw[j], j)),
    )
    .npv;
    for j in 0..4 {
        let mut l = raw;
        let mut h = raw;
        let eps = 1e-5;
        l[j] -= eps;
        h[j] += eps;
        let delta = (value(b, 0.021, -0.018, h).npv - value(b, 0.021, -0.018, l).npv) / (2. * eps);
        near(ad.d[j], delta, 0.001 + 1e-6 * delta.abs());
        assert!(delta.abs() > 10.);
    }
}
#[test]
fn historical_rank_cash_settlement_and_before_protection_trigger() {
    let c = BitsetCalendar::weekend_only();
    let start = e().add_days(-200);
    let stop = e().add_days(-2);
    let set = e().add_days(6);
    let law = FactorCopulaFamily::Gaussian { loadings: vec![] };
    let t = terms(2, start, true, 0.05, 0.02);
    let trade = trade(&c, start, e().add_days(165), t);
    let name = |event, order, r| RankName {
        status: RankNameStatus::Defaulted {
            event,
            order,
            settlement: set,
        },
        recovery: r,
        claim_multiplier: 1.,
    };
    let n = [name(stop, 2, 0.7), name(stop, 1, 0.1)];
    let yc = FlatForwardCurve::new(e(), 0.04);
    let m = market(&c, e(), &law, 0);
    let v = trade.price(&n, m, &yc).unwrap();
    let df = (-0.04_f64 * 6. / 365.).exp();
    near(v.protection, 300000. * df, 1e-9);
    near(v.upfront, 0., 1e-15);
    assert_eq!(v.fair_upfront, None);
    let p = trade
        .periods()
        .iter()
        .find(|p| p.accrual_end >= stop && p.accrual_start <= stop)
        .unwrap();
    near(
        v.default_accrual,
        -50000. * df * f64::from(stop.days() - p.accrual_start.days()) / 365.,
        1e-9,
    );
    assert_eq!(v.trigger_probability, 1.);
    assert_eq!(v.scheduled_premium, 0.);
    let before = [
        name(start.add_days(-3), 0, 0.7),
        name(start.add_days(-1), 0, 0.1),
    ];
    let killed = trade.price(&before, m, &yc).unwrap();
    assert_eq!(killed.protection, 0.);
    assert_eq!(killed.fair_running_spread, None);
    assert!(trade.price(&[n[0], n[0]], m, &yc).is_err());
    let mut paid = m;
    paid.dates.settlement = set;
    paid.dates.include_settlement_payments = false;
    assert_eq!(trade.price(&n, paid, &yc).unwrap().npv, 0.);
}
#[test]
fn observed_first_default_removes_its_risk_and_survivor_curves_use_own_clocks() {
    let c = BitsetCalendar::weekend_only();
    let s = e();
    let yc = FlatForwardCurve::new(e(), 0.);
    let curve = SurvivalProbabilityCurve::new(s.add_days(-360), vec![1., 3.], vec![0.9, 0.04]);
    let t = trade(&c, s, s.add_days(365), terms(2, s, false, 0., 0.));
    let dead = RankName {
        status: RankNameStatus::Defaulted {
            event: s.add_days(-1),
            order: 0,
            settlement: s,
        },
        recovery: 0.12,
        claim_multiplier: 1.,
    };
    let live = RankName {
        status: RankNameStatus::Alive {
            curve: &curve,
            clock: &Dc::Act360,
        },
        recovery: 0.75,
        claim_multiplier: 1.4,
    };
    let law = FactorCopulaFamily::Clayton { theta: 0. };
    let p = t
        .price(&[dead, live], market(&c, e(), &law, 10), &yc)
        .unwrap();
    let d = -(-0.04_f64 * 365. / 360.).exp_m1();
    near(p.trigger_probability, d, 1e-14);
    near(p.protection, 350000. * d, 1e-8);
}

#[test]
fn heterogeneous_protection_follows_interior_hazard_knots_not_the_payment_frequency() {
    let c = BitsetCalendar::weekend_only();
    let start = e();
    let z = FlatForwardCurve::new(e(), 0.);
    let mark = |k| {
        trade(
            &c,
            start,
            start.add_days(365),
            terms(k, start, false, 0., 0.),
        )
    };
    let curves = [
        SurvivalProbabilityCurve::new(start, vec![0.17, 3.], vec![0.8, 0.06]),
        SurvivalProbabilityCurve::new(start, vec![0.27, 3.], vec![0.02, 0.55]),
    ];
    let lgds = [0.88, 0.25];
    let names = [0, 1].map(|i| RankName {
        status: RankNameStatus::Alive {
            curve: &curves[i],
            clock: &Dc::Act365Fixed,
        },
        recovery: 1. - lgds[i],
        claim_multiplier: 1.,
    });
    let law = FactorCopulaFamily::Gaussian {
        loadings: vec![0.83, 0.67],
    };
    let mut sum = 0.;
    for k in 1..=2 {
        let b = mark(k);
        let coarse = b
            .price(&names, market(&c, e(), &law, 180), &z)
            .unwrap()
            .protection;
        let daily = b
            .price(&names, market(&c, e(), &law, 1), &z)
            .unwrap()
            .protection;
        near(coarse, daily, 3e-6);
        sum += coarse;
    }
    let unconditional = 1e6
        * (lgds[0] * curves[0].default_probability(0., 1.)
            + lgds[1] * curves[1].default_probability(0., 1.));
    near(sum, unconditional, 2e-6);

    // TapeScope rollback on error in DatedNthDefault::price_with_model.
    let guard = ql_ad::TapeScope::guard_with_capacity(8_192);
    let h_tv = ql_ad::TapeScope::with_active(|t| t.input(0.05));
    let r_tv = ql_ad::TapeScope::with_active(|t| t.input(0.40));
    let n_tv = ql_ad::TapeScope::with_active(|t| t.input(1e6));
    let trade_tv = DatedNthDefault::new(
        &ScheduleBuilder::new(
            start,
            start.add_days(365),
            Period::Months(3),
            Arc::new(c.clone()),
        )
        .convention(B::Following)
        .termination_convention(B::Following)
        .try_build()
        .unwrap(),
        Period::Months(3),
        Dc::Act365Fixed,
        pay(&c),
        RankCreditTerms {
            rank: 1,
            side: ProtectionSide::Buyer,
            notional: n_tv,
            running_spread: ql_ad::TapeVar::from_f64(0.01),
            upfront_fraction: ql_ad::TapeVar::from_f64(0.0),
            upfront_date: start,
            accrual_on_default: false,
        },
    )
    .unwrap();
    let surv_tv = SurvivalProbabilityCurve::new(start, vec![2.0], vec![h_tv]);
    let disc_tv = FlatForwardCurve::new(start, ql_ad::TapeVar::from_f64(0.02));
    let bad_law = FactorCopulaFamily::Clayton {
        theta: ql_ad::TapeVar::from_f64(-1.0),
    };
    let name_tv = [RankName {
        status: RankNameStatus::Alive {
            curve: &surv_tv,
            clock: &Dc::Act365Fixed,
        },
        recovery: r_tv,
        claim_multiplier: ql_ad::TapeVar::from_f64(1.0),
    }];
    let before = ql_ad::TapeScope::with_active(|t| t.len());
    assert!(
        trade_tv
            .price(
                &name_tv,
                RankCreditMarket {
                    as_of: start,
                    dates: SwapValuationDates::at(start),
                    discount_clock: &Dc::Act365Fixed,
                    surviving_copula: &bad_law,
                    max_step_days: 30,
                    default_payment: pay(&c),
                },
                &disc_tv,
            )
            .is_err()
    );
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn tiny_realized_rank_marks_are_scaled_before_cash_and_quotes() {
    type J = Dual<1>;
    let c = BitsetCalendar::null_calendar();
    let law = FactorCopulaFamily::Gaussian { loadings: vec![] };
    let d = FlatForwardCurve::new(e(), J::zero());
    let mut t = terms(1, e().add_days(1), true, J::zero(), J::zero());
    t.notional = J::from_value(1e300);
    let tr = trade(&c, e().add_days(-2), e().add_days(90), t);
    let amount = f64::from_bits(1);
    let name = RankName {
        status: RankNameStatus::Defaulted {
            event: e(),
            order: 0,
            settlement: e().add_days(3),
        },
        recovery: J::variable(0.5, 0),
        claim_multiplier: J::from_value(amount),
    };
    let v = tr.price(&[name], market(&c, e(), &law, 0), &d).unwrap();
    let pv = t.notional.val * amount;
    assert_eq!(v.protection.val, pv * 0.5);
    assert_eq!(v.protection.d[0], -pv);
    assert_eq!(v.protection.into_parts(), v.npv.into_parts());
    assert_eq!(
        v.fair_running_spread.unwrap().val,
        (0.5 * 365. / 2.) * amount
    );
}

#[test]
fn tiny_future_rank_claims_and_coupons_scale_before_rounding() {
    type J = Dual<1>;
    let c = BitsetCalendar::null_calendar();
    let law = FactorCopulaFamily::Gaussian {
        loadings: vec![J::zero()],
    };
    let d = FlatForwardCurve::new(e(), J::zero());
    let amount = f64::from_bits(1);
    let price = |days, hazard, rate| {
        let mut t = terms(1, e(), false, J::from_value(rate), J::zero());
        t.notional = J::from_value(1e300);
        let tr = trade(&c, e(), e().add_days(days), t);
        let curve = SurvivalProbabilityCurve::new(e(), vec![1.], vec![J::from_value(hazard)]);
        let name = RankName {
            status: RankNameStatus::Alive {
                curve: &curve,
                clock: &Dc::Act365Fixed,
            },
            recovery: J::variable(0.5, 0),
            claim_multiplier: J::from_value(amount),
        };
        tr.price(&[name], market(&c, e(), &law, 365), &d).unwrap()
    };
    let paid = price(365, std::f64::consts::LN_2, 0.);
    let base = 1e300 * amount;
    near(paid.protection.val / base, 0.25, 2e-15);
    near(paid.protection.d[0] / base, -0.5, 4e-15);
    assert_eq!(paid.protection.into_parts(), paid.npv.into_parts());
    let fee = price(90, 0., amount);
    near(fee.scheduled_premium.val / base, -90. / 365., 2e-15);
    assert_eq!(fee.scheduled_premium.into_parts(), fee.npv.into_parts());
}
