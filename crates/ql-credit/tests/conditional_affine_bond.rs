use ql_ad::{Dual2, Real};
use ql_credit::{
    AffineCondition::{Alive, State},
    AffineTail, CirIntensity, ConditionalFrpError, DatedAffineSurvival,
    DefaultProbabilityTermStructure, IsdaDiscount, SurvivalProbabilityCurve,
    price_conditional_affine_frp_bond as price,
};
use ql_curves::{Compounding, DiscountCurve, FlatForwardCurve, InterestRate};
use ql_instruments::{DatedFixedBond, DatedFixedCoupon, DatedPrincipal};
use ql_time::{Date, DayCounter};

fn date(n: i32) -> Date {
    Date::from_ymd(2025, 1, 2).unwrap().add_days(n)
}
fn model<T: Real>() -> DatedAffineSurvival<T> {
    DatedAffineSurvival::from_shift(
        date(0),
        DayCounter::Act365Fixed,
        CirIntensity {
            x0: T::from_f64(0.035),
            kappa: T::from_f64(0.65),
            theta: T::from_f64(0.06),
            sigma: T::from_f64(0.24),
        },
        [0, 365, 913, 1825]
            .into_iter()
            .zip([0.008, 0.022, 0.012, 0.03])
            .map(|(i, r)| (date(i), T::from_f64(r)))
            .collect(),
        AffineTail::Flat,
    )
    .unwrap()
}
fn market<T: Real>(d: Date, ts: Vec<f64>, hz: Vec<T>) -> DatedAffineSurvival<T> {
    DatedAffineSurvival::fit_market(
        DayCounter::Act365Fixed,
        CirIntensity {
            x0: T::zero(),
            kappa: T::zero(),
            theta: T::zero(),
            sigma: T::zero(),
        },
        SurvivalProbabilityCurve::new(d, ts, hz),
        AffineTail::Flat,
    )
    .unwrap()
}
fn discount<T: Real>(a: Date, bump: T) -> IsdaDiscount<T> {
    let d0 = ((T::from_f64(0.015) - bump) * (200. / 365.)).exp();
    let d1 = ((T::from_f64(0.015) - bump) * (200. / 365.)
        - (T::from_f64(0.045) + bump) * (3100. / 365.))
        .exp();
    IsdaDiscount::LogLinear(DiscountCurve::new(
        a,
        vec![200. / 365., 3300. / 365.],
        vec![d0, d1],
    ))
}
fn amortizing() -> DatedFixedBond {
    let days = [0, 183, 365, 605, 870, 1095, 1460];
    let rate = InterestRate::try_new(0.0575, DayCounter::Act365Fixed, Compounding::Simple).unwrap();
    let cp = days
        .windows(2)
        .map(|w| DatedFixedCoupon {
            accrual_start: date(w[0]),
            accrual_end: date(w[1]),
            reference_start: date(w[0]),
            reference_end: date(w[1]),
            payment_date: date(w[1]),
            ex_coupon_date: Some(date(w[1] - 60)),
            notional: if w[1] <= 870 { 100. } else { 60. },
            rate: rate.clone(),
        })
        .collect();
    DatedFixedBond::try_new(
        date(0),
        cp,
        vec![
            DatedPrincipal {
                payment_date: date(870),
                face_repaid: 40.,
                amount: 42.,
            },
            DatedPrincipal {
                payment_date: date(1460),
                face_repaid: 60.,
                amount: 63.,
            },
        ],
    )
    .unwrap()
}
fn zero(face: f64, maturity: Date) -> DatedFixedBond {
    DatedFixedBond::try_new(
        date(0),
        vec![],
        vec![DatedPrincipal {
            payment_date: maturity,
            face_repaid: face,
            amount: face,
        }],
    )
    .unwrap()
}
fn close(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:.17e} vs {y:.17e} ({tol:.2e})");
}

#[test]
fn conditional_mass_retains_the_original_state_and_market_fit() {
    let law = model();
    let (s, a, b) = (date(548), date(870), date(1460));
    for (condition, exact) in [
        (Alive, 0.10263800266474686),
        (State(0.12), 0.12818380461660142),
        (State(0.), 0.08349277426077988),
    ] {
        let q = law.interval_dates(s, a, b, condition).unwrap();
        close(q.mass().unwrap(), exact, 3e-15);
        close(
            law.interval_dates(s, s, a, condition)
                .unwrap()
                .mass()
                .unwrap()
                + q.mass().unwrap(),
            law.at_dates(s, b, condition).unwrap().default_probability,
            3e-15,
        );
        close(q.weighted_mass(-100.).unwrap(), -100. * exact, 3e-13);
    }
    let wrong = law.at_dates(s, a, State(0.12)).unwrap().survival
        * law.at_dates(a, b, State(0.12)).unwrap().default_probability;
    close(wrong, 0.14994654615802955, 3e-15);
    let fitted = DatedAffineSurvival::fit_market(
        DayCounter::Act365Fixed,
        CirIntensity {
            x0: 0.035,
            kappa: 0.65,
            theta: 0.06,
            sigma: 0.24,
        },
        SurvivalProbabilityCurve::new(date(0), vec![1., 913. / 365., 5.], vec![0.07, 0.085, 0.078]),
        AffineTail::Flat,
    )
    .unwrap();
    let from = 548. / 365.;
    let middle = 870. / 365.;
    let end = 4.;
    for c in [Alive, State(0.12)] {
        let z = fitted.interval_times(from, middle, end, c).unwrap();
        close(
            z.log_survival_over_interval + z.log_survival_to_left,
            fitted.at_times(from, end, c).unwrap().log_survival,
            4e-15,
        );
    }
    assert!(law.interval_dates(s, s.add_days(-1), b, Alive).is_err());
    assert!(law.interval_times(0., 2., 1., State(0.)).is_err());
}

#[test]
fn actual_issued_bond_owns_only_live_cash_and_recovers_outstanding_face() {
    let b = amortizing();
    let law = model();
    // Independently integrated continuous recovery, not the midpoint/non-detached
    // coupon approximation. At 548 the 605 coupon has detached; at 870 the
    // 40 face repayment (42 redemption) has left only 60 for recovery.
    for (s, c, promised, rec, dirty, clean) in [
        (
            548,
            Alive,
            96.63050469443276,
            4.662166909831426,
            101.29267160426419,
            102.19061680974364,
        ),
        (
            548,
            State(0.12),
            90.25696046777438,
            7.008554042637587,
            97.26551451041196,
            98.1634597158914,
        ),
        (
            545,
            State(0.12),
            90.15089845881117,
            7.033789773253023,
            97.18468823206419,
            98.12989371151625,
        ),
        (
            870,
            State(0.12),
            55.183606087806766,
            3.9743075040531175,
            59.157913591859895,
            98.59652265309983,
        ),
    ] {
        let v = price(&b, date(s), c, &discount(date(s), 0.), &law, 0.4).unwrap();
        close(v.promised_pv, promised, 2e-12);
        close(v.recovery_pv, rec, 2e-11);
        close(v.dirty_cash, dirty, 3e-11);
        close(v.clean_per_100, clean, 4e-11);
        close(
            v.dirty_per_100,
            dirty * 100. / b.outstanding_face(date(s)).unwrap(),
            4e-11,
        );
    }
    assert!(matches!(
        price(&b, date(548), Alive, &discount(date(0), 0.), &law, 0.4),
        Err(ConditionalFrpError::Input)
    ));
}

#[test]
fn seasoned_risk_uses_the_same_curve_state_and_immediate_payment_times() {
    type J = Dual2<3>;
    let s = date(548);
    let pv = price(
        &amortizing(),
        s,
        State(J::variable(0.12, 0)),
        &discount(s, J::variable(0., 1)),
        &model(),
        J::variable(0.4, 2),
    )
    .unwrap()
    .dirty_cash;
    // 48-digit pointwise differentiation and separate integration of
    // exp(−Bx)·[ψ+κθB+xB′], with independent parallel funding and recovery.
    for (x, y) in
        pv.d1
            .into_iter()
            .zip([-54.376725329485545, -163.6678506863158, 17.521385106593968])
    {
        close(x, y, 5e-9);
    }
    for (x, y) in [
        pv.d2[0][1],
        pv.d2[0][2],
        pv.d2[1][1],
        pv.d2[1][2],
        pv.d2[2][2],
    ]
    .into_iter()
    .zip([
        148.8222041023432,
        79.19233618267717,
        340.8179985175228,
        -16.303544848992676,
        0.,
    ]) {
        close(x, y, 2e-8);
    }
    // A zero printed recovery is still a live input.
    let z = price(
        &amortizing(),
        s,
        State(J::variable(0.12, 0)),
        &discount(s, J::variable(0., 1)),
        &model(),
        J::variable(0., 2),
    )
    .unwrap();
    assert_eq!(z.recovery_pv.val, 0.);
    close(z.recovery_pv.d1[2], 17.521385106593968, 5e-9);
}

#[test]
fn an_old_survivor_and_stiff_or_tiny_claims_do_not_lose_remaining_value() {
    let s = date(7300);
    let e = date(8030);
    let bond = zero(100., e);
    let law = market(date(0), vec![20., 22.], vec![40., 0.05]);
    assert_eq!(law.survival_probability(20.), 0.);
    for (r, expected) in [(0.02, 90.66844538562898), (-0.05, 104.)] {
        let d = IsdaDiscount::Flat(FlatForwardCurve::new(s, r));
        close(
            price(&bond, s, State(0.), &d, &law, 0.4)
                .unwrap()
                .dirty_cash,
            expected,
            2e-11,
        );
    }
    for r in [-0.02, 0.02] {
        let h = 1e7;
        let d = IsdaDiscount::Flat(FlatForwardCurve::new(date(0), r));
        let v = price(
            &zero(100., date(730)),
            date(0),
            Alive,
            &d,
            &market(date(0), vec![2.], vec![h]),
            0.4,
        )
        .unwrap();
        close(v.recovery_pv, 40. * h / (h + r), 1e-10);
    }
    let cutoff = DatedAffineSurvival::from_shift(
        date(0),
        DayCounter::Act365Fixed,
        CirIntensity {
            x0: 0.,
            kappa: 0.,
            theta: 0.,
            sigma: 0.,
        },
        vec![(date(0), 0.05), (date(3), 0.05)],
        AffineTail::Reject,
    )
    .unwrap();
    // 1/365 + 2/365 rounds just beyond the genuine finite maturity 3/365.
    let at_one = IsdaDiscount::Flat(FlatForwardCurve::new(date(1), 0.02));
    assert!(price(&zero(100., date(3)), date(1), Alive, &at_one, &cutoff, 0.4).is_ok());
    assert!(price(&zero(100., date(4)), date(1), Alive, &at_one, &cutoff, 0.).is_err());
    let flat = IsdaDiscount::Flat(FlatForwardCurve::new(date(0), 0.));
    let large = price(
        &zero(1e300, date(365)),
        date(0),
        Alive,
        &flat,
        &market(date(0), vec![1.], vec![800.]),
        0.,
    )
    .unwrap();
    close(large.promised_pv, 3.667874584177687e-48, 2e-61);
    assert_eq!(large.dirty_per_100, 0.);
    let small = price(
        &zero(1e-300, date(365)),
        date(0),
        Alive,
        &flat,
        &market(date(0), vec![1.], vec![100.]),
        0.,
    )
    .unwrap();
    assert_eq!(small.promised_pv, 0.);
    close(small.dirty_per_100, 100. * (-100f64).exp(), 2e-55);

    // TapeScope rollback on error in price_conditional_affine_frp_bond.
    let guard = ql_ad::TapeScope::guard_with_capacity(8_192);
    let rec_tv = ql_ad::TapeScope::with_active(|t| t.input(0.4));
    let rate_tv = ql_ad::TapeScope::with_active(|t| t.input(0.02));
    let disc_tv = IsdaDiscount::Flat(FlatForwardCurve::new(date(1), rate_tv));
    let cutoff_tv = DatedAffineSurvival::from_shift(
        date(0),
        DayCounter::Act365Fixed,
        CirIntensity {
            x0: ql_ad::TapeVar::from_f64(0.0),
            kappa: ql_ad::TapeVar::from_f64(0.0),
            theta: ql_ad::TapeVar::from_f64(0.0),
            sigma: ql_ad::TapeVar::from_f64(0.0),
        },
        vec![
            (date(0), ql_ad::TapeVar::from_f64(0.05)),
            (date(3), ql_ad::TapeVar::from_f64(0.05)),
        ],
        AffineTail::Reject,
    )
    .unwrap();
    let before = ql_ad::TapeScope::with_active(|t| t.len());
    assert!(
        price(
            &zero(100., date(4)),
            date(1),
            Alive,
            &disc_tv,
            &cutoff_tv,
            rec_tv
        )
        .is_err()
    );
    assert_eq!(ql_ad::TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn zero_printed_default_has_risk_on_the_cir_relaxation_clock() {
    type J = Dual2<1>;
    let k = 1e5;
    let m = DatedAffineSurvival::from_shift(
        date(0),
        DayCounter::Act365Fixed,
        CirIntensity {
            x0: J::from_value(0.),
            kappa: J::from_value(k),
            theta: J::from_value(0.),
            sigma: J::from_value(0.),
        },
        vec![(date(0), J::from_value(0.))],
        AffineTail::Flat,
    )
    .unwrap();
    for r in [-0.1, 0.1] {
        let d = IsdaDiscount::Flat(FlatForwardCurve::new(date(0), J::from_value(r)));
        let v = price(
            &zero(1., date(365)),
            date(0),
            State(J::variable(0., 0)),
            &d,
            &m,
            J::from_value(1.),
        )
        .unwrap();
        let an = |x: f64| -(-x).exp_m1() / x;
        assert_eq!(v.recovery_pv.val, 0.);
        close(v.recovery_pv.d1[0], an(k + r), 1e-16);
        close(
            v.recovery_pv.d2[0][0],
            -2. / k * (an(k + r) - an(2. * k + r)),
            2e-21,
        );
    }
}

#[test]
fn seasoned_one_day_bond_uses_the_same_default_clock_for_repayment_and_recovery() {
    type J = Dual2<2>;
    for n in [548, 7300, 36500] {
        let start = date(n);
        let b = zero(100., date(n + 1));
        let h = J::variable(1., 0) * 365.;
        let law = market(date(0), vec![(n + 1) as f64 / 365.], vec![h]);
        let disc = IsdaDiscount::Flat(FlatForwardCurve::new(start, J::variable(0., 1)));
        let v = price(&b, start, Alive, &disc, &law, J::one()).unwrap();
        let survival = (-1_f64).exp();
        close(v.promised_pv.val, 100. * survival, 2e-14);
        close(v.recovery_pv.val, 100. * (1. - survival), 2e-14);
        assert_eq!(
            (v.dirty_cash.val, v.dirty_cash.d1[0], v.dirty_cash.d2[0][0]),
            (100., 0., 0.)
        );
        close(v.dirty_cash.d1[1], -100. * (1. - survival) / 365., 3e-15);
        close(
            v.dirty_cash.d2[0][1],
            100. * (1. - 2. * survival) / 365.,
            3e-15,
        );
    }
}

#[test]
fn almost_immediate_recovery_has_a_short_funding_duration() {
    type J = Dual2<2>;
    for n in [0, 7300] {
        let start = date(n);
        let b = zero(100., date(n + 365));
        let (h, r) = (1e16, 0.03);
        let g = h + r;
        let law = market(date(0), vec![n as f64 / 365. + 1.], vec![J::variable(h, 0)]);
        let disc = IsdaDiscount::Flat(FlatForwardCurve::new(start, J::variable(r, 1)));
        let v = price(&b, start, Alive, &disc, &law, J::one())
            .unwrap()
            .dirty_cash;
        // The surviving cash and all of its derivatives are negligible.
        // Price and funding risk reduce to those of 100 h/(h+r).
        close(v.val / (100. * h / g), 1., 1e-14);
        close(v.d1[1] / (-100. * h / g / g), 1., 2e-12);
        close(v.d2[1][1] / (200. * h / g / g / g), 1., 2e-12);
        close(v.d2[0][1] / (100. * (h - r) / g / g / g), 1., 2e-12);
    }
}

#[test]
fn discounted_recovery_can_fit_even_when_its_undiscounted_reference_overflows() {
    let b = zero(f64::MAX, date(730));
    let disc = IsdaDiscount::LogLinear(DiscountCurve::new(
        date(0),
        vec![1., 2.],
        vec![2., 2. * (-1f64).exp()],
    ));
    let law = market(date(0), vec![1., 2.], vec![0., 2.]);
    let v = price(&b, date(0), Alive, &disc, &law, 0.65).unwrap();
    let expected = 2. * ((-3f64).exp() + 0.65 * 2. / 3. * -(-3f64).exp_m1());
    close(v.dirty_cash / f64::MAX, expected, 8e-15);
    assert!(matches!(
        price(&b, date(0), Alive, &disc, &law, 1.),
        Err(ConditionalFrpError::Numerical)
    ));
}
