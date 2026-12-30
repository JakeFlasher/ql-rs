use ql_ad::{Dual2, Real};
use ql_credit::{
    AffineCdsConvention,
    AffineClockSide::{Left, Right},
    AffineCondition::{Alive, State},
    AffineSurvivalError as E, AffineTail, CdsDefaultPayment, CdsDefaultPremium,
    CdsPremiumEntitlement, CirIntensity, DatedAffineSurvival, DatedCds,
    DefaultProbabilityTermStructure, IsdaDiscount, ProtectionSide, SurvivalProbabilityCurve,
    price_conditional_affine_frp_bond, price_dated_affine_cds,
};
use ql_curves::{Compounding, DiscountCurve, FlatForwardCurve, InterestRate};
use ql_instruments::{DatedFixedBond, DatedFixedCoupon, DatedPrincipal};
use ql_time::{
    BitsetCalendar, BusinessDayConvention::Unadjusted, Date, DateGenerationRule, DayCounter,
    Period, ScheduleBuilder,
};
use std::sync::Arc;
fn origin() -> Date {
    Date::from_ymd(2025, 1, 2).unwrap()
}
fn prior<T: Real>() -> CirIntensity<T> {
    CirIntensity {
        x0: T::from_f64(0.035),
        kappa: T::from_f64(0.2),
        theta: T::from_f64(0.045),
        sigma: T::from_f64(0.275),
    }
}
fn law<T: Real>(
    p: CirIntensity<T>,
    t: Vec<f64>,
    h: Vec<T>,
    tail: AffineTail,
) -> Result<DatedAffineSurvival<T>, E> {
    DatedAffineSurvival::time_changed_market(
        DayCounter::Act365Fixed,
        p,
        SurvivalProbabilityCurve::new(origin(), t, h),
        tail,
    )
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:.17e} vs {y:.17e} ({tol:.2e})");
}
#[test]
fn nested_clock_and_speed_invert_constant_and_decaying_base_hazards() {
    use ql_ad::Jet1;
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let active = |v| J::variable(Dual2::variable(v, 0));
    for (x0, k, h) in [(active(0.05), 0., c(0.02)), (c(0.05), 0.1, active(0.02))] {
        let model = law(
            CirIntensity {
                x0,
                kappa: c(k),
                theta: c(0.),
                sigma: c(0.),
            },
            vec![5.],
            vec![h],
            AffineTail::Reject,
        )
        .unwrap();
        let u = |t: f64| {
            if k == 0. {
                h / x0 * t
            } else {
                -(-h * (t * k) / x0).ln_1p() / k
            }
        };
        for (got, exact) in [
            (model.operational_time(3.).unwrap(), u(3.)),
            (model.operational_span(1., 3.).unwrap(), u(3.) - u(1.)),
            (
                model.clock_speed(3., Left).unwrap(),
                h / (x0 - h * (3. * k)),
            ),
        ] {
            close(got.val(), exact.val(), 1e-14);
            close(got.dv.d2[0][0] / exact.dv.d2[0][0], 1., 2e-13);
        }
    }
}

#[test]
fn positive_clock_is_a_distinct_model_and_retains_the_original_state() {
    let a = origin();
    let curve = SurvivalProbabilityCurve::new(a, vec![5.], vec![0.0354]);
    assert!(matches!(
        DatedAffineSurvival::fit_market(DayCounter::Act365Fixed, prior(), curve, AffineTail::Flat),
        Err(E::NegativeShift)
    ));
    let m = law(prior(), vec![5.], vec![0.0354], AffineTail::Flat).unwrap();
    close(m.operational_time(3.5).unwrap(), 3.5703397060819555, 4e-15);
    close(m.clock_speed(3.5, Right).unwrap(), 1.085908304943819, 3e-15);
    let at = m.at_times(1.5, 3.5, State(0.12)).unwrap();
    close(at.survival, 0.8089171448001558, 4e-15);
    close(at.hazard_rate, 0.09071105053579035, 3e-15);
    close(
        m.at_times(1.5, 3.5, Alive).unwrap().log_survival,
        -2. * 0.0354,
        2e-17,
    );
    close(
        m.interval_dates(
            a.add_days(548),
            a.add_days(870),
            a.add_days(1460),
            State(0.12),
        )
        .unwrap()
        .mass()
        .unwrap(),
        0.12946059463570828,
        4e-15,
    );
    // 40 face redeems at 42, remaining 60 at 63; the next coupon is already ex.
    let days = [0, 183, 365, 605, 870, 1095, 1460];
    let rate = InterestRate::try_new(0.0575, DayCounter::Act365Fixed, Compounding::Simple).unwrap();
    let coupons = days
        .windows(2)
        .map(|d| DatedFixedCoupon {
            accrual_start: a.add_days(d[0]),
            accrual_end: a.add_days(d[1]),
            reference_start: a.add_days(d[0]),
            reference_end: a.add_days(d[1]),
            payment_date: a.add_days(d[1]),
            ex_coupon_date: Some(a.add_days(d[1] - 60)),
            notional: if d[1] <= 870 { 100. } else { 60. },
            rate: rate.clone(),
        })
        .collect();
    let b = DatedFixedBond::try_new(
        a,
        coupons,
        vec![
            DatedPrincipal {
                payment_date: a.add_days(870),
                face_repaid: 40.,
                amount: 42.,
            },
            DatedPrincipal {
                payment_date: a.add_days(1460),
                face_repaid: 60.,
                amount: 63.,
            },
        ],
    )
    .unwrap();
    let s = a.add_days(548);
    let disc = IsdaDiscount::LogLinear(DiscountCurve::new(
        s,
        vec![200. / 365., 3300. / 365.],
        vec![
            (0.015_f64 * 200. / 365.).exp(),
            ((0.015_f64 * 200. - 0.045 * 3100.) / 365.).exp(),
        ],
    ));
    let pv = price_conditional_affine_frp_bond(&b, s, State(0.12), &disc, &m, 0.4).unwrap();
    close(pv.promised_pv, 90.74563974289899, 2e-12);
    close(pv.recovery_pv, 6.830214656936733, 3e-11);
    close(pv.dirty_cash, 97.57585439983572, 3e-11);
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let schedule = ql_time::Schedule {
        dates: days.into_iter().map(|n| a.add_days(n)).collect(),
        is_regular: [false; 6].into_iter().collect(),
        calendar: cal.clone(),
        convention: Unadjusted,
        end_of_month: false,
    };
    let cds = DatedCds::try_new_with_day_count(
        &schedule,
        &cal,
        Unadjusted,
        a,
        a,
        a,
        false,
        false,
        DayCounter::Act365Fixed,
    )
    .unwrap();
    let v = price_dated_affine_cds(
        &cds,
        ProtectionSide::Buyer,
        100.,
        0.019,
        0.,
        0.4,
        &disc,
        &m,
        State(0.12),
        AffineCdsConvention::Contract {
            premium_entitlement: CdsPremiumEntitlement::AccrualEnd,
            default_payment: CdsDefaultPayment::AtDefault,
            default_premium: CdsDefaultPremium::ProRata,
        },
        false,
    )
    .unwrap();
    close(v.protection, 13.2292747608858, 3e-11);
    close(v.accrual_on_default, -0.16606930283127, 3e-12);
    close(v.npv, 8.27627036552498, 3e-11);
}

#[test]
fn inverse_market_model_and_state_greeks_are_live() {
    type J = Dual2<4>;
    let c = J::from_value;
    let m = law(
        CirIntensity {
            x0: c(0.035),
            kappa: J::variable(0.2, 1),
            theta: c(0.045),
            sigma: J::variable(0.275, 2),
        },
        vec![5.],
        vec![J::variable(0.0354, 0)],
        AffineTail::Flat,
    )
    .unwrap();
    let u = m.operational_time(3.5).unwrap();
    close(u.d1[0], 107.36381546054707, 3e-12);
    close(u.d2[0][0], 491.4281172598342, 2e-11);
    let q = m
        .at_times(1.5, 3.5, State(J::variable(0.12, 3)))
        .unwrap()
        .survival;
    for (x, y) in q.d1.into_iter().zip([
        -4.39311310760821,
        0.1957722579189058,
        -0.08411879827924196,
        -1.3174375709853314,
    ]) {
        close(x, y, 3e-13);
    }
    close(q.d2[0][0], 52.23708212752274, 4e-12);
    close(q.d2[0][3], -23.0306523483229, 2e-12);
    let fitted = m.at_times(1.5, 3.5, Alive).unwrap().survival;
    assert_eq!(fitted.d1[1..], [0.; 3]);
}

#[test]
fn frozen_market_clock_singular_start_and_finite_base_range() {
    let m = law(
        prior(),
        vec![1., 2., 3.],
        vec![0.02, 0., 0.06],
        AffineTail::Flat,
    )
    .unwrap();
    assert_eq!(
        m.operational_time(1.).unwrap(),
        m.operational_time(2.).unwrap()
    );
    assert_eq!(m.clock_speed(1., Right).unwrap(), 0.);
    assert!(m.clock_speed(1., Left).unwrap() > 0.);
    assert_eq!(
        m.at_times(1.1, 1.9, State(0.34))
            .unwrap()
            .default_probability,
        0.
    );
    type J = Dual2<1>;
    let z = law(
        prior(),
        vec![1., 2., 3.],
        vec![J::from_value(0.02), J::variable(0., 0), J::from_value(0.06)],
        AffineTail::Flat,
    )
    .unwrap();
    let span = z.operational_span(1., 2.).unwrap();
    assert_eq!(span.val, 0.);
    assert!(span.d1[0] > 0.);
    let p = CirIntensity {
        x0: 0.,
        kappa: 0.5,
        theta: 0.04,
        sigma: 0.25,
    };
    let entrance = law(p, vec![1.], vec![0.05], AffineTail::Flat).unwrap();
    assert_eq!(entrance.clock_speed(0., Right), Err(E::SingularClock));
    close(
        entrance.operational_time(1e-20).unwrap(),
        2.2360679775414563e-10,
        2e-24,
    );
    close(
        entrance.clock_speed(1e-20, Right).unwrap(),
        11180339887.915615,
        5e-5,
    );
    assert_eq!(
        entrance.at_times(0., 0., State(0.)).unwrap().hazard_rate,
        0.05
    );
    assert_eq!(entrance.at_times(0., 0., State(0.2)), Err(E::SingularClock));
    assert_eq!(
        entrance
            .interval_times(0., 0., 0., State(0.2))
            .unwrap()
            .mass()
            .unwrap(),
        0.
    );
    let onset = law(
        CirIntensity {
            x0: J::from_value(0.),
            kappa: J::from_value(0.5),
            theta: J::from_value(0.04),
            sigma: J::from_value(0.25),
        },
        vec![1., 2.],
        vec![J::variable(0., 0), J::from_value(0.05)],
        AffineTail::Reject,
    )
    .unwrap();
    assert_eq!(onset.operational_time(0.5), Err(E::SingularClock));
    assert_eq!(
        onset.operational_span(0.5, 0.5).unwrap().into_parts(),
        J::from_value(0.).into_parts()
    );
    assert_eq!(
        onset.at_times(0., 0.5, Alive).unwrap().log_survival.d1[0],
        -0.5
    );
    let p = CirIntensity {
        x0: 0.0625,
        kappa: 0.5,
        theta: 0.,
        sigma: 0.,
    };
    let near = 4f64.next_down();
    let capped = law(p, vec![near], vec![0.03125], AffineTail::Reject).unwrap();
    close(
        capped.operational_time(near).unwrap(),
        73.4736011393542,
        2e-13,
    );
    close(
        capped.clock_speed(near, Left).unwrap(),
        4503599627370496.0,
        22.,
    );
    assert_eq!(capped.clock_speed(near, Right), Err(E::Range));
    let cc = J::from_value;
    let active = law(
        CirIntensity {
            x0: cc(p.x0),
            kappa: cc(p.kappa),
            theta: cc(0.),
            sigma: cc(0.),
        },
        vec![near],
        vec![J::variable(0.03125, 0)],
        AffineTail::Reject,
    )
    .unwrap();
    let den = p.x0 - p.kappa * 0.03125 * near;
    let u = active.operational_time(near).unwrap();
    let speed = active.clock_speed(near, Left).unwrap();
    close(u.d1[0] / (near / den), 1., 2e-13);
    close(u.d2[0][0] / (p.kappa * (near / den).powi(2)), 1., 2e-13);
    close(speed.d1[0] / (p.x0 / den.powi(2)), 1., 2e-13);
    close(
        speed.d2[0][0] / (2. * p.kappa * near * p.x0 / den.powi(3)),
        1.,
        2e-13,
    );

    for (end, tail) in [(4., AffineTail::Reject), (near, AffineTail::Flat)] {
        assert!(matches!(
            law(p, vec![end], vec![0.03125], tail),
            Err(E::ClockRange)
        ));
    }
    assert!(matches!(
        law(
            CirIntensity { x0: 0., ..p },
            vec![1.],
            vec![0.],
            AffineTail::Reject
        ),
        Err(E::UnidentifiedClock)
    ));
}

#[test]
fn elapsed_clock_is_not_a_quotient_or_difference_of_deep_levels() {
    let p = CirIntensity {
        x0: 0.035,
        kappa: 0.65,
        theta: 0.06,
        sigma: 0.24,
    };
    let m = law(p, vec![20., 21.], vec![40., 1e-14], AffineTail::Flat).unwrap();
    let s = 20.;
    let t = s + 1. / 365.;
    assert_eq!(m.survival_probability(s), 0.);
    assert_eq!(
        m.operational_time(s).unwrap(),
        m.operational_time(t).unwrap()
    );
    close(
        m.operational_span(s, t).unwrap(),
        4.858729543775014e-16,
        5e-28,
    );
    close(
        m.at_times(s, t, State(0.12)).unwrap().default_probability,
        5.830475452530015e-17,
        6e-29,
    );
    let a = origin().add_days(20 * 365);
    close(
        m.interval_dates(a, a, a.add_days(1), Alive)
            .unwrap()
            .mass()
            .unwrap(),
        1e-14 / 365.,
        1e-31,
    );
}

#[test]
fn published_ford_spread_book_uses_actual_dated_cds_cash() {
    // Mbaye–Vrins Table 1 and rounded first Table 2 prior. Explicit zero-rate,
    // pro-rata on default and ACT/365 scenario, not an unpublished vendor schedule.
    let a = Date::from_ymd(2018, 11, 12).unwrap();
    let cal = Arc::new(BitsetCalendar::null_calendar());
    let p = CirIntensity {
        x0: 0.00305,
        kappa: 0.0555,
        theta: 0.3018,
        sigma: 0.2939,
    };
    let ts = vec![1., 3., 5., 7., 10.];
    let h = vec![
        0.00305,
        0.03296914329919614,
        0.047132726245384025,
        0.08254386788825793,
        0.053579785305847824,
    ];
    let curve = SurvivalProbabilityCurve::new(a, ts.clone(), h);
    assert!(
        DatedAffineSurvival::fit_market(
            DayCounter::Act365Fixed,
            p,
            curve.clone(),
            AffineTail::Reject
        )
        .is_err()
    );
    let m = DatedAffineSurvival::time_changed_market(
        DayCounter::Act365Fixed,
        p,
        curve,
        AffineTail::Reject,
    )
    .unwrap();
    let dis = IsdaDiscount::Flat(FlatForwardCurve::new(a, 0.));
    for (t, coupon) in ts
        .into_iter()
        .zip([0.00183, 0.01366, 0.01919, 0.02676, 0.02806])
    {
        let end = a.add_days((t * 365.) as i32);
        let sched = ScheduleBuilder::new(a, end, Period::Months(3), cal.clone())
            .rule(DateGenerationRule::Forward)
            .convention(Unadjusted)
            .try_build()
            .unwrap();
        let cds = DatedCds::try_new_with_day_count(
            &sched,
            &cal,
            Unadjusted,
            a,
            a,
            a,
            false,
            false,
            DayCounter::Act365Fixed,
        )
        .unwrap();
        let mark = price_dated_affine_cds(
            &cds,
            ProtectionSide::Buyer,
            100.,
            coupon,
            0.,
            0.4,
            &dis,
            &m,
            Alive,
            AffineCdsConvention::Contract {
                premium_entitlement: CdsPremiumEntitlement::AccrualEnd,
                default_payment: CdsDefaultPayment::AtDefault,
                default_premium: CdsDefaultPremium::ProRata,
            },
            false,
        )
        .unwrap();
        close(mark.npv, 0., 3e-12);
        close(mark.fair_spread.unwrap(), coupon, 5e-14);
    }
}

#[test]
fn finite_cash_risk_at_a_singular_clock_onset_after_a_frozen_year() {
    type J = Dual2<1>;
    let c = J::from_value;
    let a = origin();
    let m = law(
        CirIntensity {
            x0: c(0.),
            kappa: c(0.5),
            theta: c(0.04),
            sigma: c(0.25),
        },
        vec![1., 2.],
        vec![c(0.), c(0.001)],
        AffineTail::Reject,
    )
    .unwrap();
    let start = a.add_days(365);
    let x = State(J::variable(0., 0));
    // Calendar speed (and the instantaneous hazard response to the
    // hypothetical independent raw state) has no finite right derivative.
    assert_eq!(m.clock_speed(1., Right), Err(E::SingularClock));
    assert_eq!(m.at_dates(start, start, x), Err(E::SingularClock));
    let zero = DatedFixedBond::try_new(
        a,
        vec![],
        vec![DatedPrincipal {
            payment_date: a.add_days(730),
            face_repaid: 100.,
            amount: 100.,
        }],
    )
    .unwrap();
    let v = price_conditional_affine_frp_bond(
        &zero,
        start,
        x,
        &IsdaDiscount::Flat(FlatForwardCurve::new(start, c(0.02))),
        &m,
        c(0.4),
    )
    .unwrap()
    .recovery_pv;
    // Independent continuous cash integral with t=z² removes the sqrt(t)
    // clock singularity. A calendar-linear risk monitor gives 11.89232893.
    close(v.val, 0.03958292462960079, 2e-13);
    close(v.d1[0], 11.893126241421923, 4e-11);
    close(v.d2[0][0], -3.550907125533224, 3e-11);
}

#[test]
fn failed_operational_queries_preserve_the_callers_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(0.));
    let c = TapeVar::from_f64;
    let p = CirIntensity {
        x0: c(0.),
        kappa: c(0.5),
        theta: c(0.04),
        sigma: c(0.25),
    };
    let m = law(p, vec![1., 2.], vec![c(0.), c(0.001)], AffineTail::Reject).unwrap();
    TapeScope::set_mark();
    let state = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = state();
    assert!(matches!(
        m.at_times(1., 1., State(x)),
        Err(E::SingularClock)
    ));
    assert_eq!(state(), before);
    let live = law(p, vec![1., 2.], vec![x, c(0.001)], AffineTail::Reject).unwrap();
    let before = state();
    for err in [
        live.operational_time(0.5),
        live.operational_span(0., 1.),
        live.clock_speed(0.5, Right),
    ] {
        assert!(matches!(err, Err(E::SingularClock)));
    }
    assert_eq!(state(), before);
    let mark = live.at_times(0., 1., Alive).unwrap().default_probability;
    assert_eq!(TapeScope::gradient_from(mark).gradient(x), 1.);
}
