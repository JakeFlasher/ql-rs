use ql_ad::{Dual2, Real};
use ql_exotics::{
    DatedDecisionRights as Rights, DatedDecisionVanilla as Vanilla, DatedEquityDecision,
    DatedEquityDecisionError, DecisionCash, EquityElection as Pick,
};
use ql_instruments::{
    DatedEquityMarket, EquityDiscountCurve, EquityVarianceCurve, OptionType as Side,
};
use ql_time::{Date, DayCounter as Dc};
fn today() -> Date {
    Date::from_ymd(2026, 5, 15).unwrap()
}
fn leg<T: Real>(call: bool, k: f64, expiry: i32, pay: i32) -> Vanilla<T> {
    Vanilla {
        side: if call { Side::Call } else { Side::Put },
        strike: T::from_f64(k),
        expiry: today().add_days(expiry),
        payment: today().add_days(pay),
    }
}
fn cash<T: Real>(amount: f64, pay: i32) -> DecisionCash<T> {
    DecisionCash {
        amount: T::from_f64(amount),
        payment: today().add_days(pay),
    }
}
fn market<T: Real>(sc: usize, shock: [T; 4]) -> DatedEquityMarket<T> {
    let ts = [120., 365., 515.];
    let e = today();
    let curve = |div| {
        EquityDiscountCurve::new(
            e,
            Dc::Act365Fixed,
            ts.iter()
                .enumerate()
                .map(|(i, &t)| {
                    let r = if div {
                        if sc == 2 && i == 0 {
                            0.11
                        } else if sc == 7 {
                            -0.065
                        } else {
                            0.015
                        }
                    } else if sc == 1 && i == 0 {
                        0.085
                    } else if sc == 7 {
                        -0.025
                    } else {
                        0.035
                    };
                    let v = T::from_f64(r)
                        + if i == 0 {
                            shock[usize::from(div)]
                        } else {
                            T::zero()
                        };
                    (e.add_days(t as i32), (-v * (t / 365.)).exp())
                })
                .collect(),
        )
        .unwrap()
    };
    let vs = ts
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let sig = match (sc, i) {
                (3, 0) => 0.14,
                (3, _) => 0.34,
                (5, 1) => 0.17,
                (6, 0) => 0.002,
                (8, 0) => 0.22,
                (8, _) => 0.22001 * (120.0_f64 / t).sqrt(),
                _ => 0.29,
            };
            let v = shock[if i == 0 { 2 } else { 3 }] + sig;
            (e.add_days(t as i32), v * v * (t / 365.))
        })
        .collect();
    DatedEquityMarket {
        risk_free: curve(false),
        carry: curve(true),
        variance: EquityVarianceCurve::new(e, Dc::Act365Fixed, vs).unwrap(),
    }
}
fn contract<T: Real>(kind: char, p: [f64; 4]) -> DatedEquityDecision<T> {
    let e = today();
    let [a, b, c, d] = p;
    let right = match kind {
        'C' => Rights::Compound {
            mother: if a == 1. { Side::Call } else { Side::Put },
            daughter: leg(b == 1., d, 365, 365),
            premium: cash(c, 120),
        },
        'K' | 'S' => Rights::Chooser {
            call: leg(true, a, 365, 365),
            put: leg(
                false,
                b,
                if kind == 'S' { 365 } else { 515 },
                if kind == 'S' { 365 } else { 515 },
            ),
        },
        'H' => Rights::HolderExtendible {
            initial: leg(a == 1., b, 120, 120),
            extended: leg(a == 1., c, 365, 365),
            fee: cash(d, 120),
        },
        'W' => Rights::WriterExtendible {
            initial: leg(a == 1., b, 120, 120),
            extended: leg(a == 1., c, 365, 365),
        },
        _ => unreachable!(),
    };
    DatedEquityDecision::new(e.add_days(120), T::one(), right).unwrap()
}
fn near(x: f64, y: f64, eps: f64) {
    assert!((x - y).abs() < eps, "{x} vs {y} tol {eps}")
}
#[test]
fn dated_compound_chooser_and_extensions_follow_actual_variance_increments() {
    for (k, sc, p, refp) in [
        ('C', 3, [1., 0., 3., 82.], 1.797719135892472),
        ('C', 1, [0., 0., 13., 106.], 2.832600555672002),
        ('C', 8, [1., 1., 3., 106.], 2.42280306590343),
        ('K', 2, [110., 85., 0., 0.], 11.315161542372673),
        ('S', 3, [90., 90., 0., 0.], 19.33841941309461),
        ('H', 2, [1., 102., 88., 2.5], 16.2351407130968),
        ('W', 7, [0., 89., 107., 0.], 9.588223182912932),
    ] {
        let v = contract(k, p)
            .price(today(), 100., &market(sc, [0.; 4]))
            .unwrap();
        near(v.npv, refp, 2e-8);
        near(
            v.first_probability + v.second_probability + v.lapse_probability,
            1.,
            2e-13,
        );
    }
}
#[test]
fn delta_gamma_and_two_volatility_pillars_move_with_the_election_frontier() {
    type J = Dual2<5>;
    let t = today();
    let s = 100.;
    for (k, p) in [
        ('C', [1., 0., 3., 82.]),
        ('K', [90., 105., 0., 0.]),
        ('W', [1., 102., 88., 0.]),
        ('H', [0., 89., 107., 2.5]),
    ] {
        let a = contract(k, p)
            .price(
                t,
                J::variable(s, 0),
                &market(3, std::array::from_fn(|i| J::variable(0., i + 1))),
            )
            .unwrap()
            .npv;
        let v = |x: [f64; 5]| {
            contract(k, p)
                .price(t, s + x[0], &market(3, [x[1], x[2], x[3], x[4]]))
                .unwrap()
                .npv
        };
        let zero = [0.; 5];
        for i in 0..5 {
            let h = if i == 0 { 0.001 } else { 1e-5 };
            let mut l = zero;
            let mut r = zero;
            l[i] = -h;
            r[i] = h;
            near(
                a.d1[i],
                (v(r) - v(l)) / (2. * h),
                1e-6 + 5e-7 * a.d1[i].abs(),
            );
        }
        let mut l = zero;
        let mut r = zero;
        l[0] = -0.005;
        r[0] = 0.005;
        let base = v(zero);
        near(
            a.d2[0][0],
            ((v(l) - base) + (v(r) - base)) / 0.005f64.powi(2),
            2e-6,
        );
    }
}
#[test]
fn subsequent_delivery_reprices_the_selected_leg_and_only_unpaid_cash() {
    let e = today();
    let d = e.add_days(120);
    let m = market(2, [0.; 4]);
    let tr = DatedEquityDecision::new(
        d,
        2.,
        Rights::Compound {
            mother: Side::Put,
            daughter: leg(false, 104., 365, 380),
            premium: cash(17., 140),
        },
    )
    .unwrap();
    assert!(matches!(
        tr.price(e.add_days(150), 100., &m),
        Err(DatedEquityDecisionError::MissingObservation)
    ));
    let live = e.add_days(128);
    let f = 110. * m.carry.relative_discount(live, e.add_days(365)).unwrap()
        / m.risk_free
            .relative_discount(live, e.add_days(365))
            .unwrap();
    let put = ql_vol::black76_undiscounted(
        f,
        104.,
        m.variance
            .variance_increment(live, e.add_days(365))
            .unwrap()
            .sqrt(),
        1.,
        false,
    ) * m
        .risk_free
        .relative_discount(live, e.add_days(380))
        .unwrap();
    near(
        tr.price_elected(live, 110., &m, Pick::First, None, false)
            .unwrap(),
        2. * (17.
            * m.risk_free
                .relative_discount(live, e.add_days(140))
                .unwrap()
            - put),
        1e-11,
    );
    let past = e.add_days(370);
    assert!(
        tr.price_elected(past, 100., &m, Pick::First, None, false)
            .is_err()
    );
    near(
        tr.price_elected(past, f64::NAN, &m, Pick::First, Some(92.), false)
            .unwrap(),
        -24. * m
            .risk_free
            .relative_discount(past, e.add_days(380))
            .unwrap(),
        1e-13,
    );
    assert_eq!(
        tr.price_elected(e.add_days(380), f64::NAN, &m, Pick::First, None, false)
            .unwrap(),
        0.
    );
}

#[test]
fn matching_fixings_and_same_expiry_forwards_share_their_recorded_risk() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(100.));
    let c = TapeVar::from_f64;
    let m = market(0, [c(0.); 4]);
    let expiry = today().add_days(120);
    let flat = EquityDiscountCurve::new(today(), Dc::Act365Fixed, vec![(expiry, c(1.))]).unwrap();
    let deterministic = DatedEquityMarket {
        risk_free: flat.clone(),
        carry: flat,
        variance: EquityVarianceCurve::new(today(), Dc::Act365Fixed, vec![(expiry, c(0.))])
            .unwrap(),
    };
    for (days, market) in [(0, &m), (120, &deterministic)] {
        let tr = DatedEquityDecision::new(
            today(),
            c(1.),
            Rights::Compound {
                mother: Side::Put,
                daughter: Vanilla {
                    strike: x,
                    ..leg(true, 100., days, days)
                },
                premium: cash(5., 0),
            },
        )
        .unwrap();
        let live = tr.price(today(), x, market).unwrap().npv;
        let paid = tr
            .price_elected(today(), x, market, Pick::First, None, true)
            .unwrap();
        for v in [live, paid] {
            assert_eq!(v.val(), 5.);
            assert_eq!(TapeScope::gradient_from(v).gradient(x), 0.);
        }
    }
    let chooser = DatedEquityDecision::new(
        expiry,
        c(1.),
        Rights::Chooser {
            call: leg(true, 100., 120, 120),
            put: leg(false, 100., 120, 120),
        },
    )
    .unwrap();
    let pv = chooser.price(today(), x, &m).unwrap().npv;
    let t = 120. / 365_f64;
    let d1 = (0.02 + 0.5 * 0.29 * 0.29) * t.sqrt() / 0.29;
    let tape = guard.stop().unwrap();
    near(
        tape.gradient_from(pv).gradient(x),
        (-0.015 * t).exp() * (2. * ql_math::norm_cdf(d1) - 1.),
        1e-13,
    );
}

#[test]
fn failed_dated_marks_restore_the_callers_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(100.));
    let c = TapeVar::from_f64;
    let m = market(0, [c(0.); 4]);
    let tr = DatedEquityDecision::new(
        today(),
        c(1.),
        Rights::Compound {
            mother: Side::Put,
            daughter: leg(true, 100., 0, 0),
            premium: cash(5., 0),
        },
    )
    .unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        tr.price(today(), x, &m),
        Err(DatedEquityDecisionError::Law(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(matches!(
        tr.price_elected(today(), x, &m, Pick::First, None, true),
        Err(DatedEquityDecisionError::InvalidTerms)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}
