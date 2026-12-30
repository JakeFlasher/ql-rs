use ql_curves::{Compounding, InterestRate};
use ql_fixed_income::*;
use ql_instruments::{
    DatedBondPrice::{Clean, Dirty},
    DatedEquityMarket, DatedFixedBond, DatedFixedCoupon, DatedPrincipal, EquityDiscountCurve,
    EquitySpotSide, EquityVarianceCurve,
};
use ql_time::{Date, DayCounter};
fn d(i: i32) -> Date {
    Date::from_ymd(2024, 1, 8).unwrap().add_days(i)
}
fn near(x: f64, y: f64, tol: f64) {
    assert!((x - y).abs() <= tol, "{x:.15} vs {y:.15} (tol {tol})");
}
fn days() -> DayCounter {
    DayCounter::Act365Fixed
}
fn bond(face: f64, red_pct: f64, c: f64, ex: i32) -> DatedFixedBond {
    let coupons = if c == 0. {
        vec![]
    } else {
        [(0, 365), (365, 730)]
            .map(|(a, b)| DatedFixedCoupon {
                accrual_start: d(a),
                accrual_end: d(b),
                reference_start: d(a),
                reference_end: d(b),
                payment_date: d(b),
                ex_coupon_date: (ex > 0).then(|| d(b - ex)),
                notional: face,
                rate: InterestRate::try_new(c, days(), Compounding::Simple).unwrap(),
            })
            .to_vec()
    };
    DatedFixedBond::try_new(
        d(-1),
        coupons,
        vec![DatedPrincipal {
            payment_date: d(730),
            face_repaid: face,
            amount: face * red_pct / 100.,
        }],
    )
    .unwrap()
}
fn curve(r: f64) -> EquityDiscountCurve {
    EquityDiscountCurve::new(d(0), days(), vec![(d(730), (-2. * r).exp())]).unwrap()
}
fn eq(r: f64, q: f64, sig: f64) -> DatedEquityMarket {
    DatedEquityMarket {
        risk_free: curve(r),
        carry: curve(q),
        variance: EquityVarianceCurve::new(d(0), days(), vec![(d(730), 2. * sig * sig)]).unwrap(),
    }
}
fn dates(a: i32, s: i32) -> ConvertibleDates {
    ConvertibleDates {
        valuation: d(a),
        settlement: d(s),
        reporting: d(a),
        ownership: ConvertibleOwnership::Buyer,
        called_notice: None,
    }
}
fn european() -> ConvertibleExercise {
    ConvertibleExercise::European(d(730))
}
fn market<'a>(
    eq: &'a DatedEquityMarket,
    spread: &'a EquityDiscountCurve,
    spot: f64,
    div: &'a [(Date, f64)],
) -> ConvertibleMarket<'a> {
    ConvertibleMarket {
        equity: eq,
        spread_discount: spread,
        spot,
        spot_side: EquitySpotSide::Ex,
        cash_dividends: div,
    }
}
fn call(n: i32, p: i32, price: f64) -> ConvertibleCall {
    ConvertibleCall {
        notice: d(n),
        redemption: d(p),
        price: Dirty(price),
        trigger_multiple: None,
        conversion_on_call: false,
    }
}
#[test]
fn cash_put_replaces_terminal_equity_and_retains_issuer_spread_and_face_units() {
    let eq = eq(0.03, 0.02, 0.035);
    for face in [100., 1000.] {
        let tr = DatedConvertible::new(
            bond(face, 100., 0., 0),
            1.4,
            european(),
            vec![],
            vec![ConvertiblePut {
                date: d(365),
                price: Dirty(125.),
            }],
        )
        .unwrap();
        for s in [0., 0.08, 0.0801] {
            let spread = curve(s);
            let v = tr
                .price(dates(0, 0), &market(&eq, &spread, 80., &[]), 2)
                .unwrap();
            let cash = 125. * (-0.03 - s).exp();
            near(v.dirty_per_100, cash, 2e-12);
            near(v.cash_pv, cash * face / 100., 2e-11);
            near(v.equity_pv, 0., 1e-14);
            // Identical inputs: QL 506c7b5 gives 121.35922330097087 at both 0 and 8%;
            // pure issuer cash must instead respond to its own discount.
            if s == 0.08 {
                near(v.dirty_per_100, 111.97926691206602, 2e-12);
            }
        }
    }
}
#[test]
fn eligible_detached_cash_and_issuer_notice_ownership() {
    let eq = eq(0.035, 0., 0.);
    let cs = curve(0.025);
    let mk = market(&eq, &cs, 0.01, &[]);
    let tr =
        DatedConvertible::new(bond(100., 100., 0.07, 10), 1.1, european(), vec![], vec![]).unwrap();
    let buyer = tr.price(dates(360, 360), &mk, 80).unwrap();
    let dff = |n: f64| (-0.06 * n / 365.).exp();
    near(buyer.currency_pv, 107. * dff(370.), 3e-12);
    near(buyer.accrued_per_100, -7. * 5. / 365., 1e-12);
    near(
        buyer.clean_per_100,
        buyer.dirty_per_100 - buyer.accrued_per_100,
        1e-12,
    );
    let old = tr
        .price(
            ConvertibleDates {
                ownership: ConvertibleOwnership::HeldSince(d(10)),
                ..dates(360, 360)
            },
            &mk,
            80,
        )
        .unwrap();
    near(old.retained_coupon_pv, 7. * dff(5.), 1e-12);
    near(old.cash_pv, buyer.cash_pv + old.retained_coupon_pv, 3e-12);
    near(old.dirty_per_100, buyer.dirty_per_100, 1e-14);
    let late = tr
        .price(
            ConvertibleDates {
                ownership: ConvertibleOwnership::HeldSince(d(355)),
                ..dates(360, 360)
            },
            &mk,
            80,
        )
        .unwrap();
    near(late.cash_pv, buyer.cash_pv, 2e-12);
    // Issuer notice is irrevocable, coupon detaches before cash redemption on day 360.
    let stage = call(351, 360, 80.);
    let tr = DatedConvertible::new(
        bond(100., 100., 0.07, 10),
        1.1,
        european(),
        vec![stage],
        vec![],
    )
    .unwrap();
    let known = tr
        .price(
            ConvertibleDates {
                called_notice: Some(d(351)),
                ..dates(352, 352)
            },
            &mk,
            20,
        )
        .unwrap();
    near(known.cash_pv, 80. * dff(8.) + 7. * dff(13.), 3e-12);
    near(known.equity_pv, 0., 1e-14);
    // Moving a put into the notice interval changes the value of an already called bond.
    let tr = DatedConvertible::new(
        bond(100., 100., 0., 0),
        1.1,
        european(),
        vec![call(60, 365, 80.)],
        vec![ConvertiblePut {
            date: d(180),
            price: Dirty(111.),
        }],
    )
    .unwrap();
    let known = tr
        .price(
            ConvertibleDates {
                called_notice: Some(d(60)),
                ..dates(90, 90)
            },
            &mk,
            24,
        )
        .unwrap();
    near(known.cash_pv, 111. * dff(90.), 3e-12);
}
#[test]
fn called_redemption_retains_cash_at_a_deterministic_escrow_tie() {
    let equity = eq(0., 0., 0.);
    let spread = curve(0.10);
    let dates = ConvertibleDates {
        called_notice: Some(d(0)),
        ..dates(0, 0)
    };
    let tr = DatedConvertible::new(
        bond(100., 100., 0., 0),
        0.8,
        european(),
        vec![ConvertibleCall {
            conversion_on_call: true,
            ..call(0, 365, 80.)
        }],
        vec![],
    )
    .unwrap();
    // The later dividend only splits the year-one equity into free and
    // reserved amounts. The stock still equals 100 at called redemption.
    for dividend in [0., 3., 5.] {
        let value = tr
            .price(
                dates,
                &market(&equity, &spread, 100., &[(d(500), dividend)]),
                16,
            )
            .unwrap();
        near(value.cash_pv, 80. * (-0.1_f64).exp(), 1e-12);
        assert_eq!(value.equity_pv, 0.);
    }
}

#[test]
fn soft_vs_hard_call_term_strike_and_holder_priority() {
    // Exact deterministic stock levels: 150 shares-vs-cash on called redemption,
    // continuation 150 at maturity. With positive carry, waiting can be better than converting now.
    let eq = eq(0.04, 0.01, 0.);
    let cs = curve(0.02);
    let mk = market(&eq, &cs, 150., &[]);
    let tr = |c| {
        DatedConvertible::new(bond(100., 100., 0., 0), 1., european(), vec![c], vec![]).unwrap()
    };
    let hard = tr(call(365, 365, 99.)).price(dates(0, 0), &mk, 32).unwrap();
    near(hard.cash_pv, 99. * (-0.06_f64).exp(), 2e-12);
    let soft = tr(ConvertibleCall {
        conversion_on_call: true,
        trigger_multiple: Some(1.20),
        ..call(365, 365, 99.)
    })
    .price(dates(0, 0), &mk, 32)
    .unwrap();
    // Holder would elect shares at call. The issuer prefers *not* to call because q>0.
    near(soft.equity_pv, 150. * (-0.02_f64).exp(), 4e-12);
    let high = tr(ConvertibleCall {
        trigger_multiple: Some(2.),
        ..call(365, 365, 99.)
    })
    .price(dates(0, 0), &mk, 32)
    .unwrap();
    near(high.currency_pv, soft.currency_pv, 4e-12);
    let tr = DatedConvertible::new(
        bond(100., 100., 0.07, 0),
        1.,
        european(),
        vec![call(180, 180, 90.)],
        vec![ConvertiblePut {
            date: d(180),
            price: Clean(102.),
        }],
    )
    .unwrap();
    let v = tr.price(dates(0, 0), &mk, 32).unwrap();
    near(
        v.cash_pv,
        (102. + 7. * 180. / 365.) * (-0.06_f64 * 180. / 365.).exp(),
        5e-12,
    );
    near(v.equity_pv, 0., 1e-12);
}
#[test]
fn dated_curve_cash_forward_settlement_and_past_end_dividends() {
    let mut eq = eq(0.035, 0.16, 0.23);
    let cs = curve(0.);
    let tr =
        DatedConvertible::new(bond(100., 100., 0.07, 0), 1., european(), vec![], vec![]).unwrap();
    let low = |eq: &DatedEquityMarket| {
        tr.price(dates(0, 0), &market(eq, &cs, 0.00001, &[]), 80)
            .unwrap()
            .currency_pv
    };
    near(low(&eq), 106.52537664373943, 6e-12);
    eq.risk_free = EquityDiscountCurve::new(
        d(0),
        days(),
        vec![(d(365), (-0.135_f64).exp()), (d(730), (-0.07_f64).exp())],
    )
    .unwrap();
    near(low(&eq), 105.88215011175271, 6e-12);
    // Stock limit tests pre-settlement carry/cash-dividend orientation and actual reporting numeraire.
    let eq = self::eq(0.035, 0.16, 0.);
    let t =
        DatedConvertible::new(bond(100., 100., 0., 0), 1.1, european(), vec![], vec![]).unwrap();
    let e = ConvertibleDates {
        reporting: d(60),
        ..dates(0, 30)
    };
    let f = |div: &[(Date, f64)]| t.price(e, &market(&eq, &cs, 10000., div), 33).unwrap();
    let no = f(&[]);
    near(no.equity_pv, 11000. * (-0.32_f64).exp(), 2e-10);
    near(no.dirty_per_100, 8010.650631038512, 2e-10);
    near(
        no.reporting_value,
        no.currency_pv * (0.035_f64 * 60. / 365.).exp(),
        2e-10,
    );
    near(f(&[(d(825), 5.)]).currency_pv, no.currency_pv, 1e-12);
    let y = f(&[(d(10), 5.), (d(30), 7.), (d(365), 2.)]);
    let prepaid = 10000.
        - [(10., 5.), (30., 7.), (365., 2.)]
            .iter()
            .map(|(t, x)| x * (0.125_f64 * t / 365.).exp())
            .sum::<f64>();
    near(y.equity_pv, 1.1 * prepaid * (-0.32_f64).exp(), 1e-10);
    let div = [(d(0), 5.)];
    let cum = ConvertibleMarket {
        spot_side: EquitySpotSide::Cum,
        ..market(&eq, &cs, 10005., &div)
    };
    near(t.price(e, &cum, 33).unwrap().equity_pv, no.equity_pv, 2e-10);
}
#[test]
fn conditional_notice_and_two_distinct_terminal_states_reprice_actual_market_bumps() {
    // External Simpson integral of two conditional cash-or-shares choices. At 1Y the
    // issuer may announce redemption at day511 (104 vs conversion); otherwise maturity 2Y.
    let tr = |called| {
        DatedConvertible::new(
            bond(100., 100., 0., 0),
            1.1,
            european(),
            if called {
                vec![ConvertibleCall {
                    conversion_on_call: true,
                    trigger_multiple: Some(1.10),
                    ..call(365, 511, 104.)
                }]
            } else {
                vec![]
            },
            vec![],
        )
        .unwrap()
    };
    for (called, components, slopes) in [
        (
            false,
            [43.36401357735738, 63.283708856677755],
            [
                0.7484622211559326,
                -75.57813244275735,
                -137.7178876741567,
                -86.72808497330209,
                49.80095391589856,
            ],
        ),
        (
            true,
            [43.02340546107437, 63.60220125109945],
            [
                0.7479762603726954,
                -73.91120537000262,
                -128.6109856645936,
                -84.07116686215943,
                48.363597870341835,
            ],
        ),
    ] {
        let tr = tr(called);
        for n in [80, 320] {
            let f = |x: [f64; 5]| {
                tr.price(
                    dates(0, 0),
                    &market(&eq(x[1], x[2], x[4]), &curve(x[3]), x[0], &[]),
                    n,
                )
                .unwrap()
            };
            let x = [92., 0.035, 0.01, 0.025, 0.23];
            let base = f(x);
            let tol = if called { 0.08 } else { 1e-9 };
            near(base.cash_pv, components[0], tol);
            near(base.equity_pv, components[1], tol);
            near(
                base.currency_pv,
                components.iter().sum(),
                if called { 0.006 } else { 1e-9 },
            );
            for (j, h) in [0.25, 0.001, 0.001, 0.001, 0.001].into_iter().enumerate() {
                let mut up = x;
                let mut dn = x;
                up[j] += h;
                dn[j] -= h;
                let slope = (f(up).currency_pv - f(dn).currency_pv) / (2. * h);
                near(
                    slope,
                    slopes[j],
                    if !called {
                        3e-8
                    } else if j == 0 {
                        0.006
                    } else {
                        1.6
                    },
                );
            }
        }
    }
}
#[test]
fn dated_american_convergence_to_credit_free_controls_and_event_domains() {
    let exercise = ConvertibleExercise::American {
        from: d(0),
        to: d(730),
    };
    let eq = eq(0.035, 0.01, 0.23);
    let c = curve(0.);
    let mk = market(&eq, &c, 92., &[]);
    let b = bond(100., 100., 0., 0);
    let tr = DatedConvertible::new(b.clone(), 1.1, exercise.clone(), vec![], vec![]).unwrap();
    let coarse = tr.price(dates(0, 0), &mk, 12).unwrap();
    let fine = tr.price(dates(0, 0), &mk, 500).unwrap();
    // Actual QL 506c7b5 CRR N1000=109.132332595, original Rust split N1000=109.132147242.
    near(fine.currency_pv, 109.13233259504347, 0.02);
    assert_ne!(coarse.steps, fine.steps);
    assert!((fine.currency_pv - coarse.currency_pv).abs() > 1e-4);
    assert!(
        DatedConvertible::new(
            b.clone(),
            1.,
            exercise.clone(),
            vec![call(30, 100, 102.), call(90, 120, 99.)],
            vec![]
        )
        .is_err()
    );
    assert!(
        DatedConvertible::new(
            b.clone(),
            1.,
            ConvertibleExercise::Bermudan(vec![d(731)]),
            vec![],
            vec![]
        )
        .is_err()
    );
    assert!(
        tr.price(
            ConvertibleDates {
                called_notice: Some(d(0)),
                ..dates(0, 0)
            },
            &mk,
            80
        )
        .is_err()
    );
    assert!(
        tr.price(dates(0, 0), &market(&eq, &c, 92., &[(d(300), 200.)]), 32)
            .is_err()
    );
    let inc = curve(-0.02);
    assert!(
        tr.price(dates(0, 0), &market(&eq, &inc, 92., &[]), 32)
            .is_err()
    );
    // A new buyer cannot silently inherit a not-yet-decided call in the settlement lag.
    let pre = DatedConvertible::new(b, 1., exercise, vec![call(7, 60, 101.)], vec![]).unwrap();
    assert!(pre.price(dates(0, 10), &mk, 80).is_err());
}
#[test]
fn reachable_cash_put_replaces_equity_and_shares_reprice_the_forward() {
    let eq = eq(0.03, 0.0, 0.06324555320336758); // var = 0.004 over 1Y
    let spread = curve(0.08);
    let tr_put = DatedConvertible::new(
        bond(100., 100., 0., 0),
        1.,
        ConvertibleExercise::Bermudan(vec![d(365), d(730)]),
        vec![],
        vec![ConvertiblePut {
            date: d(365),
            price: Dirty(125.),
        }],
    )
    .unwrap();
    let put_val = tr_put
        .price(dates(0, 0), &market(&eq, &spread, 80., &[]), 2)
        .unwrap();
    assert_eq!(put_val.equity_pv, 0.);
    near(put_val.cash_pv, 111.97926691206602, 1e-12);

    // Deep-ITM 1-step Bermudan roll verifies the discrete transition preserves E[M] = 1
    // and discounts pure equity at the risk-free curve independent of issuer spread.
    let eq_fwd = self::eq(0.03, 0.015, 0.25);
    let tr_shares = DatedConvertible::new(
        bond(100., 100., 0., 0),
        1.,
        ConvertibleExercise::Bermudan(vec![d(365), d(730)]),
        vec![],
        vec![],
    )
    .unwrap();
    let fwd_val = tr_shares
        .price(dates(0, 0), &market(&eq_fwd, &spread, 1e5, &[]), 2)
        .unwrap();
    near(fwd_val.cash_pv, 0., 1e-12);
    near(fwd_val.equity_pv, 1e5 * (-0.015_f64).exp(), 1e-9);
}

#[test]
fn cash_before_first_decision_preserves_the_european_cash_and_stock_split() {
    let equity = eq(0.03, 0.01, 0.25);
    let spread = curve(0.08);
    let m = market(&equity, &spread, 98., &[]);
    let european_claim = |b| DatedConvertible::new(b, 1., european(), vec![], vec![]).unwrap();
    let vanilla = european_claim(bond(100., 100., 0., 0));
    let coupon_bond = bond(100., 100., 0.07, 0);
    let early = european_claim(
        DatedFixedBond::try_new(
            d(-1),
            coupon_bond.fixed_coupons()[..1].to_vec(),
            coupon_bond.principal_payments().to_vec(),
        )
        .unwrap(),
    );
    let detached = european_claim(bond(100., 100., 0.07, 1));
    let pv1 = 7.0 * (-0.11_f64).exp();
    let pv2 = 7.0 * (-0.22_f64).exp();
    for steps in [1, 50, 100] {
        let terminal = vanilla.price(dates(0, 0), &m, steps).unwrap();
        for (bond, extra) in [(&early, pv1), (&detached, pv1 + pv2)] {
            let v = bond.price(dates(0, 0), &m, steps).unwrap();
            near(v.cash_pv, terminal.cash_pv + extra, 1e-11);
            near(v.equity_pv, terminal.equity_pv, 1e-11);
            assert_eq!(v.retained_coupon_pv, 0.);
        }
    }
}

#[test]
fn signed_log_carry_keeps_a_real_conversion_gain_separate_from_a_cash_tie() {
    let claim =
        DatedConvertible::new(bond(100., 100., 0., 0), 1., european(), vec![], vec![]).unwrap();
    let spread = curve(0.08);
    for growth in [-8e-17, 0., 8e-17] {
        let mut equity = eq(0., 0., 0.);
        equity.carry =
            EquityDiscountCurve::from_log_discounts(d(0), days(), vec![(d(730), growth)]).unwrap();
        let m = market(&equity, &spread, 100., &[]);
        let v = claim.price(dates(0, 0), &m, 2).unwrap();
        if growth > 0. {
            // exp(growth) rounds to 1, but 100 exp(growth) rounds up.
            assert_eq!(v.equity_pv, 100_f64.next_up());
            assert_eq!(v.cash_pv, 0.);
        } else {
            assert_eq!(v.equity_pv, 0.);
            near(v.cash_pv, 100. * (-0.16_f64).exp(), 1e-12);
        }
    }
}

#[test]
fn exact_terminal_conversion_does_not_need_unreachable_truncated_stock_nodes() {
    let claim =
        DatedConvertible::new(bond(100., 100., 0., 0), 1., european(), vec![], vec![]).unwrap();
    let spread = curve(0.08);
    let equity = eq(0.03, 0., 5.);
    let m = market(&equity, &spread, 100., &[]);
    let v = claim.price(dates(0, 0), &m, 32).unwrap();
    let fine = claim.price(dates(0, 0), &m, 4096).unwrap();
    near(fine.cash_pv, v.cash_pv, 1e-12);
    near(fine.equity_pv, v.equity_pv, 1e-12);
}

#[test]
fn irrevocable_notice_stops_at_redemption_and_ignores_later_exercise() {
    let spread = curve(0.08);
    let equity = eq(0.03, 0., 5.);
    let m = market(&equity, &spread, 100., &[]);
    let called = ConvertibleDates {
        called_notice: Some(d(0)),
        ..dates(0, 0)
    };
    for conversion_on_call in [false, true] {
        let known = ConvertibleCall {
            conversion_on_call,
            ..call(0, 30, 87.)
        };
        let claim = DatedConvertible::new(
            bond(100., 100., 0., 0),
            1.,
            european(),
            vec![known, call(680, 727, 80.)],
            vec![],
        )
        .unwrap();
        let fine = claim.price(called, &m, 4096).unwrap();
        let compact = claim.price(called, &m, 32).unwrap();
        near(fine.cash_pv, compact.cash_pv, 1e-12);
        near(fine.equity_pv, compact.equity_pv, 1e-12);
        if conversion_on_call {
            assert!(fine.equity_pv > 0.);
        } else {
            near(fine.cash_pv, 87. * (-0.11_f64 * 30. / 365.).exp(), 1e-12);
            assert_eq!(fine.equity_pv, 0.);
        }
    }
}
