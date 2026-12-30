mod common;

use common::{d, near};
use ql_ad::{Dual2, Real};
use ql_curves::{Compounding as C, FlatForwardCurve, InterestRate};
use ql_instruments::{DatedBondPrice as P, DatedFixedBond, DatedFixedCoupon, DatedPrincipal};
use ql_models::HullWhite1F;
use ql_rates::{
    BondCallPut, BondNoticeState as State, CallableBondMarket, CallableOasConvention,
    CallableOasError, CouponAtRedemption, DatedCallableBond, HwSwaptionGrid,
};
use ql_time::{Date, DayCounter as Dc, Frequency};
fn principal(date: Date) -> DatedPrincipal {
    DatedPrincipal {
        payment_date: date,
        face_repaid: 100.,
        amount: 100.,
    }
}
fn zero(start: Date, end: Date) -> DatedFixedBond {
    DatedFixedBond::try_new(start, vec![], vec![principal(end)]).unwrap()
}
fn market<T: Real>(e: Date, set: Date, sigma: T) -> CallableBondMarket<'static, T> {
    CallableBondMarket {
        as_of: e,
        settlement: set,
        model: HullWhite1F {
            a: T::from_f64(0.05),
            sigma,
        },
        model_clock: &Dc::Act365Fixed,
        curve_clock: &Dc::Act365Fixed,
        grid: HwSwaptionGrid {
            std_devs: 8.,
            points: 201,
        },
    }
}
#[test]
fn mixed_clocks_forward_quote_and_implicit_hessian_against_single_cash() {
    type D = Dual2<2>;
    let reference = d(2023, 11, 24);
    let e = d(2024, 5, 30);
    let set = d(2024, 6, 3);
    let h = d(2029, 12, 18);
    let mut m = market(e, set, D::zero());
    m.curve_clock = &Dc::Act360;
    let b = DatedCallableBond::new(zero(reference, h), vec![]).unwrap();
    let r = D::variable(0.048, 0);
    let curve = FlatForwardCurve::new(reference, r);
    let p = D::variable(83.21, 1);
    for start in [reference, set] {
        for comp in [
            C::Simple,
            C::Compounded(Frequency::Quarterly),
            C::Continuous,
        ] {
            let cv = CallableOasConvention {
                quote_start: start,
                quote_clock: &Dc::Thirty360Euro,
                compounding: comp,
            };
            let tq = Dc::Thirty360Euro.year_fraction(start, h, None, None);
            let ty = Dc::Act365Fixed.year_fraction(start, h, None, None);
            let tp = Dc::Act365Fixed.year_fraction(set, h, None, None);
            let ta = Dc::Act360.year_fraction(start, h, None, None);
            let tb = Dc::Act360.year_fraction(set, h, None, None);
            let factor = (p / 100.).ln() + r * tb;
            let s = -factor / tp;
            let expected = match comp {
                C::Simple => ((r * ta + s * ty).exp() - (r * ta).exp()) / tq,
                C::Continuous => s * (ty / tq),
                _ => {
                    let n = tq * 4.;
                    (((r * ta + s * ty) / n).exp() - ((r * ta) / n).exp()) * 4.
                }
            };
            let q = cv
                .implied(&b, m, &curve, P::Dirty(p), [-0.10, 0.20])
                .unwrap();
            near(q.val, expected.val, 1e-14);
            for i in 0..2 {
                near(q.d1[i], expected.d1[i], 2e-13);
                for j in 0..2 {
                    near(q.d2[i][j], expected.d2[i][j], 1e-12)
                }
            }
            near(
                cv.price(&b, m, &curve, q).unwrap().dirty_per_100.val,
                p.val,
                1e-12,
            );
            let z = cv.model_spread(m, &curve, h, D::from_f64(1e-22)).unwrap();
            near(cv.quoted_spread(m, &curve, h, z).unwrap().val, 1e-22, 1e-37);
        }
    }
}
fn book<T: Real>(rights: bool) -> DatedCallableBond<T> {
    let e = d(2024, 5, 15);
    let ds = [
        d(2023, 5, 15),
        d(2023, 11, 15),
        e,
        d(2024, 11, 15),
        d(2025, 5, 15),
        d(2025, 11, 17),
        d(2026, 5, 15),
        d(2026, 11, 16),
        d(2027, 5, 17),
        d(2027, 11, 15),
        d(2028, 5, 15),
        d(2028, 11, 15),
        d(2029, 5, 15),
    ];
    let cs = ds
        .windows(2)
        .map(|w| DatedFixedCoupon {
            accrual_start: w[0],
            accrual_end: w[1],
            reference_start: w[0],
            reference_end: w[1],
            payment_date: w[1],
            ex_coupon_date: None,
            notional: 100.,
            rate: InterestRate::try_new(0.052, Dc::Act365Fixed, C::Simple).unwrap(),
        })
        .collect();
    let b = DatedFixedBond::try_new(ds[0], cs, vec![principal(ds[12])]).unwrap();
    let rs = if rights {
        [
            (ds[6], Some(P::Clean(T::from_f64(101.))), None),
            (ds[9], None, Some(P::Dirty(T::from_f64(99.)))),
        ]
        .map(|(date, call, put)| BondCallPut {
            notice: date,
            redemption: date,
            call,
            put,
            state: State::Open,
            coupon: CouponAtRedemption::PaidSeparately,
        })
        .to_vec()
    } else {
        vec![]
    };
    DatedCallableBond::new(b, rs).unwrap()
}
#[test]
fn native_quantlib_compound_quotes_two_sided_risk_and_settlement_carry() {
    let e = d(2024, 5, 15);
    let yc = FlatForwardCurve::new(e, 0.047);
    let conv = |comp| CallableOasConvention {
        quote_start: e,
        quote_clock: &Dc::Act365Fixed,
        compounding: comp,
    };
    // Compiled 250-step QL trees (settlement=curve reference). Straight bond
    // risk is a separate cash-flow identity; issuer + holder price has lattice error.
    for (comp, s, px, dur, cx) in [
        (
            C::Simple,
            0.00337044131267118,
            100.432032556198,
            3.47454372700428,
            26.4500160226199,
        ),
        (
            C::Compounded(Frequency::Semiannual),
            0.00419572398693679,
            100.06224498831,
            4.35615633616795,
            22.4658581739373,
        ),
        (
            C::Continuous,
            0.0043,
            100.015625593862,
            4.46895399834164,
            21.4104612516292,
        ),
    ] {
        let c = conv(comp);
        let b = book(false);
        let m = market(e, e, 0.012);
        near(
            c.model_spread(m, &yc, b.maturity(), 0.0043).unwrap(),
            s,
            1e-15,
        );
        near(
            c.price(&b, m, &yc, 0.0043).unwrap().clean_per_100,
            px,
            2e-12,
        );
        near(
            c.implied(&b, m, &yc, P::Clean(px), [-0.1, 0.1]).unwrap(),
            0.0043,
            1e-14,
        );
        let risk = c.effective_risk(&b, m, &yc, 0.0043, 1e-4).unwrap();
        near(risk.quoted_oas_duration, dur, 2e-9);
        near(risk.quoted_oas_convexity, cx, 3e-6);
        if comp == C::Simple {
            assert!(risk.frozen_model_spread_curve_duration - risk.quoted_oas_duration > 0.9)
        }
    }
    let b = book(true);
    let m = market(e, e, 0.012);
    let c = conv(C::Simple);
    let base = c.price(&b, m, &yc, 0.).unwrap().clean_per_100;
    near(
        c.price(&b, m, &yc, 0.0043).unwrap().clean_per_100,
        99.7273845794667,
        0.004,
    );
    assert_eq!(c.price(&b, m, &yc, 0.).unwrap().clean_per_100, base);
    let q = c
        .implied(&b, m, &yc, P::Clean(99.7273845794667), [-0.1, 0.1])
        .unwrap();
    near(q, 0.0043, 2e-5);

    // Unlike the vendor's reference-NPV OAS helper, settlement dirty price is
    // divided by its risk-free DF and spread runs only from settlement.
    let set = d(2024, 5, 29);
    let m = market(e, set, 0.012);
    let b = book(false);
    let px = c.price(&b, m, &yc, 0.0043).unwrap();
    let t = Dc::Act365Fixed.year_fraction(e, set, None, None);
    near(
        px.clean_per_100,
        100.432032556198 * (0.05037044131267118 * t).exp() - px.accrued_per_100,
        2e-12,
    );
    near(
        c.implied(&b, m, &yc, P::Dirty(px.dirty_per_100), [-0.1, 0.1])
            .unwrap(),
        0.0043,
        1e-14,
    );
}
#[test]
fn deterministic_flat_and_exercise_kink_are_not_smooth_identified_roots() {
    let e = d(2024, 5, 15);
    let set = d(2024, 8, 30);
    let r = d(2024, 8, 31);
    let h = d(2026, 5, 15);
    let yc = FlatForwardCurve::new(e, 0.);
    let conv = CallableOasConvention {
        quote_start: e,
        quote_clock: &Dc::Act365Fixed,
        compounding: C::Continuous,
    };
    let right = |state, redemption| BondCallPut {
        notice: e,
        redemption,
        call: Some(P::Dirty(100.)),
        put: None,
        coupon: CouponAtRedemption::PaidSeparately,
        state,
    };
    let b = DatedCallableBond::new(zero(e, h), vec![right(State::Called, r)]).unwrap();
    let mut m = market(e, set, 0.);
    m.model_clock = &Dc::Thirty360Euro;
    let p = conv.price(&b, m, &yc, 0.).unwrap().dirty_per_100;
    assert!(matches!(
        conv.implied(&b, m, &yc, P::Dirty(p), [-0.1, 0.1]),
        Err(CallableOasError::Unidentified)
    ));
    let b = DatedCallableBond::new(zero(e, h), vec![right(State::Open, r)]).unwrap();
    let m = market(e, e, 0.);
    assert!(matches!(
        conv.implied(&b, m, &yc, P::Dirty(100.), [-0.1, 0.1]),
        Err(CallableOasError::ExerciseKink)
    ));
    for p in [0., -1., f64::NAN, 1e20] {
        assert!(conv.implied(&b, m, &yc, P::Dirty(p), [-0.1, 0.1]).is_err())
    }
    for comp in [
        C::Compounded(Frequency::Once),
        C::SimpleThenCompounded(Frequency::Semiannual),
    ] {
        assert!(
            CallableOasConvention {
                compounding: comp,
                ..conv
            }
            .price(&b, m, &yc, 0.)
            .is_err()
        );
    }
    assert!(
        CallableOasConvention {
            compounding: C::Simple,
            ..conv
        }
        .price(&b, m, &yc, -1.)
        .is_err()
    );
}

#[test]
fn stochastic_redemption_strike_and_forecast_shock_reprice_the_inverse() {
    use ql_ad::Dual;
    fn inverse<T: Real>(k: T, r: T) -> T {
        let e = d(2024, 5, 15);
        let set = e.add_days(7);
        let h = e.add_days(1460);
        let right = BondCallPut {
            notice: e.add_days(270),
            redemption: e.add_days(750),
            call: Some(P::Dirty(k)),
            put: None,
            coupon: CouponAtRedemption::PaidSeparately,
            state: State::Open,
        };
        let b = DatedCallableBond::new(zero(e, h), vec![right]).unwrap();
        let cv = CallableOasConvention {
            quote_start: set,
            quote_clock: &Dc::Act360,
            compounding: C::Compounded(Frequency::Semiannual),
        };
        let m = market(e, set, T::from_f64(0.018));
        cv.implied(
            &b,
            m,
            &FlatForwardCurve::new(e, r),
            P::Dirty(T::from_f64(88.)),
            [-0.08, 0.08],
        )
        .unwrap()
    }
    let ad = inverse(Dual::<2>::variable(92., 0), Dual::variable(0.03, 1));
    near(
        ad.d[0],
        (inverse(92.00001, 0.03) - inverse(91.99999, 0.03)) / 2e-5,
        1e-10,
    );
    near(
        ad.d[1],
        (inverse(92., 0.0300001) - inverse(92., 0.0299999)) / 2e-7,
        1e-8,
    );
    assert!(ad.d[0] > 0. && ad.d[1] < 0.);
}

#[test]
fn negative_clean_quote_with_positive_dirty_price_is_identifiable() {
    let a = d(2024, 1, 2);
    let s = d(2024, 7, 2);
    let r = d(2024, 12, 31);
    let coupon = DatedFixedCoupon {
        accrual_start: a,
        accrual_end: r,
        reference_start: a,
        reference_end: r,
        payment_date: r,
        ex_coupon_date: None,
        notional: 100.,
        rate: InterestRate::try_new(0.2, Dc::Act365Fixed, C::Simple).unwrap(),
    };
    let b = DatedFixedBond::try_new(a, vec![coupon], vec![principal(r)]).unwrap();
    let k = BondCallPut {
        notice: s,
        redemption: s.add_days(30),
        call: Some(P::Dirty(3.)),
        put: None,
        coupon: CouponAtRedemption::IncludedInPrice,
        state: State::Called,
    };
    let b = DatedCallableBond::new(b, vec![k]).unwrap();
    let m = CallableBondMarket {
        as_of: s,
        settlement: s,
        model: HullWhite1F {
            a: 0.05,
            sigma: 0.01,
        },
        model_clock: &Dc::Act365Fixed,
        curve_clock: &Dc::Act365Fixed,
        grid: HwSwaptionGrid::default(),
    };
    let cv = CallableOasConvention {
        quote_start: s,
        quote_clock: &Dc::Act365Fixed,
        compounding: C::Continuous,
    };
    let curve = FlatForwardCurve::new(s, 0.03);
    let v = cv.price(&b, m, &curve, 0.0045).unwrap();
    assert!(v.clean_per_100 < 0. && v.dirty_per_100 > 0.);
    near(
        cv.implied(&b, m, &curve, P::Clean(v.clean_per_100), [-0.10, 0.20])
            .unwrap(),
        0.0045,
        5e-13,
    );
}

#[test]
fn failed_oas_calls_and_successful_root_trials_preserve_the_callers_tape() {
    use ql_ad::{TapeScope, TapeVar};
    let start = d(2024, 1, 1);
    let end = d(2026, 1, 1);
    let guard = TapeScope::guard();
    let rate = TapeScope::with_active(|t| t.input(0.03));
    let target = TapeScope::with_active(|t| t.input(95.));
    let b = DatedCallableBond::new(zero(start, end), vec![]).unwrap();
    let c = FlatForwardCurve::new(start, rate);
    let m = market(start, start, TapeVar::zero());
    let cv = CallableOasConvention {
        quote_start: start,
        quote_clock: &Dc::Act365Fixed,
        compounding: C::Simple,
    };
    TapeScope::set_mark();
    let snapshot = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let initial = snapshot();
    assert!(cv.model_spread(m, &c, end, TapeVar::from_f64(-2.)).is_err());
    assert_eq!(snapshot(), initial);
    assert!(cv.implied(&b, m, &c, P::Dirty(target), [0.1, 0.2]).is_err());
    assert_eq!(snapshot(), initial);
    // A wide and a short search leave the same live implicit quote.
    let wide = TapeScope::probe(|| {
        cv.implied(&b, m, &c, P::Dirty(target), [-0.5, 0.9])
            .unwrap();
        snapshot()
    });
    assert_eq!(snapshot(), initial);
    let quote = cv
        .implied(&b, m, &c, P::Dirty(target), [-0.01, 0.03])
        .unwrap();
    assert_eq!(snapshot(), wide);
    let tau = Dc::Act365Fixed.year_fraction(start, end, None, None);
    let mut tape = guard.stop().unwrap();
    let adj = tape.gradient_from(quote);
    near(adj.gradient(rate), -(0.03 * tau).exp(), 2e-14);
    near(adj.gradient(target), -100. / (95. * 95. * tau), 2e-15);
    tape.clear();
}

#[test]
fn an_include_last_clock_starts_at_zero_on_the_valuation_date() {
    let at = d(2025, 2, 12);
    let end = at.add_days(359);
    let curve = FlatForwardCurve::new(at, 0.);
    let b = DatedCallableBond::new(zero(at, end), vec![]).unwrap();
    let mut m = market(at, at, 0.);
    m.model_clock = &Dc::Act360IncludeLast;
    let cv = CallableOasConvention {
        quote_start: at,
        quote_clock: m.model_clock,
        compounding: C::Continuous,
    };
    near(cv.model_spread(m, &curve, end, 0.03).unwrap(), 0.03, 1e-16);
    near(
        b.price(m, &curve, 0.03).unwrap().dirty_per_100,
        100. * (-0.03f64).exp(),
        1e-13,
    );
}
