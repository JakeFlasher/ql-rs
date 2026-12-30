use ql_curves::{Compounding, FlatForwardCurve, InterestRate};
use ql_instruments::{
    DatedFixedBond, DatedFixedCoupon, DatedPrincipal, DatedTreasuryFuture, TreasuryDeliverable,
};
use ql_math::gaussian_envelope::GaussianEnvelopeOptions;
use ql_rates::{
    DatedGsrModel, PreparedTreasuryQuality, TreasuryQualityError,
    TreasuryQualityMeasure::{CashAccount, DeliveryForward},
};
use ql_time::{Date, DayCounter};

const DC: DayCounter = DayCounter::Act365Fixed;
fn on(n: i32) -> Date {
    Date::from_days(n)
}
fn day(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}
fn cash_bond(face: f64, flows: &[(i32, f64)]) -> DatedFixedBond {
    DatedFixedBond::try_new(
        on(0),
        vec![],
        flows
            .iter()
            .map(|(t, c)| DatedPrincipal {
                payment_date: on(*t),
                face_repaid: face / flows.len() as f64,
                amount: *c,
            })
            .collect(),
    )
    .unwrap()
}
fn issue(
    bond_id: u32,
    bond: DatedFixedBond,
    conversion_factor: f64,
    delivery: Date,
) -> TreasuryDeliverable {
    TreasuryDeliverable {
        bond_id,
        bond,
        conversion_factor,
        delivery_dates: vec![delivery],
    }
}
fn zcb() -> DatedTreasuryFuture {
    DatedTreasuryFuture::new(
        on(0),
        100000.,
        vec![
            issue(88, cash_bond(240., &[(730, 240.)]), 0.965, on(365)),
            issue(2, cash_bond(100., &[(2920, 100.)]), 0.782, on(365)),
        ],
    )
    .unwrap()
}
fn model(sigma: f64) -> DatedGsrModel {
    DatedGsrModel::constant(on(0), DC, 0.13, sigma, 30.).unwrap()
}
fn options() -> GaussianEnvelopeOptions {
    GaussianEnvelopeOptions {
        abs_tolerance: 2e-8,
        max_intervals: 32768,
    }
}
fn near(a: f64, b: f64, e: f64) {
    assert!(
        (a - b).abs() <= e,
        "{a:.17e} vs {b:.17e}, tolerance {e:.3e}"
    );
}

#[test]
fn the_cash_and_delivery_measures_do_not_give_the_same_stochastic_one_day_index() {
    let contract = zcb();
    let g = model(0.027);
    let curve = FlatForwardCurve::new(on(-15), 0.035);
    // Closed-form truncated lognormals; the cash-measure values also match
    // independently integrated QuantLib HullWhiteProcess / discountBond.
    for (theta, measure, mean, price) in [
        (
            365,
            CashAccount,
            [100.03266735883558, 99.942_761_752_153_1],
            96.29164781762849,
        ),
        (
            365,
            DeliveryForward,
            [100.06273743601725, 100.09009440433097],
            96.37722818295764,
        ),
        (
            292,
            CashAccount,
            [100.03399999534157, 99.94928753783639],
            96.729_723_714_665_4,
        ),
        (
            292,
            DeliveryForward,
            [100.06273743601725, 100.09009440433097],
            96.81188724501008,
        ),
    ] {
        let p =
            PreparedTreasuryQuality::new(&contract, &g, &curve, &DC, on(theta), on(365), measure)
                .unwrap();
        assert_eq!(p.bond_ids(), [88, 2]);
        assert_eq!(p.conversion_factors(), [0.965, 0.782]);
        assert_eq!(p.notice(), on(theta));
        assert_eq!(p.delivery(), on(365));
        assert_eq!(p.contract_face(), 100000.);
        near(p.delivery_discount(), (-0.035f64).exp(), 2e-16);
        let q = p.price(options()).unwrap();
        assert_eq!(q.measure, measure);
        assert_eq!(q.bond_ids, p.bond_ids());
        for (x, y) in q.envelope.means.iter().zip(mean) {
            near(*x, y, 1e-12);
        }
        near(q.envelope.value, price, q.envelope.error_bound + 2e-12);
        near(
            q.envelope.quality_discount,
            mean[0].min(mean[1]) - price,
            q.envelope.error_bound + 2e-12,
        );
        assert!(q.envelope.quality_discount > 3.);
    }
}

// QL FixedRateBond schedule with separately resolved ex-dates on a null calendar.
fn coupon_bond(
    issue: Date,
    maturity: Date,
    months: i32,
    c: f64,
    face: f64,
    ex_days: i32,
) -> DatedFixedBond {
    let rate = InterestRate::try_new(c, DC, Compounding::Simple).unwrap();
    let mut coupons = Vec::new();
    let mut start = issue;
    while start < maturity {
        let end = start.add_months(months, false).min(maturity);
        coupons.push(DatedFixedCoupon {
            accrual_start: start,
            accrual_end: end,
            reference_start: start,
            reference_end: end,
            payment_date: end,
            ex_coupon_date: Some(on(end.days() - ex_days)),
            notional: face,
            rate: rate.clone(),
        });
        start = end;
    }
    DatedFixedBond::try_new(
        issue,
        coupons,
        vec![DatedPrincipal {
            payment_date: maturity,
            face_repaid: face,
            amount: face,
        }],
    )
    .unwrap()
}

#[test]
fn actual_coupon_bonds_keep_signed_accruals_and_the_buyer_does_not_get_an_ex_coupon() {
    let now = day(2025, 1, 2);
    let d = day(2026, 1, 2);
    let a = coupon_bond(day(2024, 1, 6), day(2028, 1, 6), 6, 0.032, 240., 7);
    let b = coupon_bond(day(2024, 4, 4), day(2032, 4, 4), 12, 0.038, 100., 10);
    near(a.accrued_per_100(d).unwrap(), -0.035068493150691715, 3e-14);
    near(b.accrued_per_100(d).unwrap(), 2.8421917808219233, 3e-14);
    // An explicitly ineligible third issue has a different delivery date.
    let other = issue(7, a.clone(), 0.05, on(d.days() + 1));
    let con = DatedTreasuryFuture::new(
        now,
        100000.,
        vec![issue(4, a, 0.97, d), other, issue(3, b, 0.91, d)],
    )
    .unwrap();
    let curve = FlatForwardCurve::new(now, 0.035);
    let g = DatedGsrModel::constant(now, DC, 0.13, 0.027, 30.).unwrap();
    for (notice, ma, mb, price) in [
        (
            d,
            102.37987139458053,
            111.17922148177128,
            102.19173636764475,
        ),
        (
            on(now.days() + 292),
            102.38238754179375,
            111.18547144752414,
            102.27736161476042,
        ),
    ] {
        let p =
            PreparedTreasuryQuality::new(&con, &g, &curve, &DC, notice, d, CashAccount).unwrap();
        assert_eq!(p.bond_ids(), [4, 3]);
        assert!(p.profiles()[0].constant > 0.);
        let q = p.price(options()).unwrap();
        near(q.envelope.means[0], ma, 9e-13);
        near(q.envelope.means[1], mb, 9e-13);
        near(q.envelope.value, price, q.envelope.error_bound + 1e-12);
    }
}

#[test]
fn genuinely_two_switching_cash_portfolios_are_not_a_jamshidian_single_crossing() {
    // Under the D-forward measure these are 2u+u^3 and 3u^2 (u=e^-z).
    // First bond wins only on the interior strip -ln(2)<z<0.
    let con = DatedTreasuryFuture::new(
        on(0),
        100.,
        vec![
            issue(
                1,
                cash_bond(100., &[(730, 2. * 0.5f64.exp()), (1460, 4.5f64.exp())]),
                1.,
                on(365),
            ),
            issue(2, cash_bond(100., &[(1095, 3. * 2f64.exp())]), 1., on(365)),
        ],
    )
    .unwrap();
    let g = DatedGsrModel::constant(on(0), DC, 0., 1., 12.).unwrap();
    let p = PreparedTreasuryQuality::new(
        &con,
        &g,
        &FlatForwardCurve::new(on(0), 0.),
        &DC,
        on(365),
        on(365),
        DeliveryForward,
    )
    .unwrap();
    let costs = |z: f64| {
        p.profiles()
            .iter()
            .map(|x| {
                x.terms
                    .iter()
                    .map(|&(m, h)| m * (-0.5 * h * h - h * z).exp())
                    .sum::<f64>()
                    + x.constant
            })
            .collect::<Vec<_>>()
    };
    for (z, winner) in [(-1., 1), (-0.4, 0), (0.5, 1)] {
        let v = costs(z);
        assert!(v[winner] < v[1 - winner]);
    }
    let q = p.price(options()).unwrap();
    near(
        q.envelope.value,
        22.106250038794543,
        q.envelope.error_bound + 3e-14,
    );
}

#[test]
fn degenerate_state_and_late_numeraire_do_not_invent_optional_value() {
    let f = zcb();
    let c = FlatForwardCurve::new(on(0), 0.035);
    let eval = |g: &DatedGsrModel, theta, measure| {
        PreparedTreasuryQuality::new(&f, g, &c, &DC, theta, on(365), measure).unwrap()
    };
    for (s, theta) in [(0., on(365)), (0.02, on(0))] {
        let p = eval(&model(s), theta, CashAccount);
        assert!(
            p.profiles()
                .iter()
                .all(|i| i.terms.iter().all(|&(_, a)| a == 0.))
        );
        let v = p.price(options()).unwrap();
        near(v.envelope.value, 100.06273743601725, 4e-13);
        assert_eq!(v.envelope.quality_discount, 0.);
    }
    // A single eligible issue has convexity but no delivery selection,
    // even when a later date's eligible basket would be larger.
    let one = DatedTreasuryFuture::new(on(0), 100., vec![f.deliverables()[0].clone()]).unwrap();
    let value = |measure| {
        PreparedTreasuryQuality::new(&one, &model(0.027), &c, &DC, on(365), on(365), measure)
            .unwrap()
            .price(options())
            .unwrap()
            .envelope
    };
    let cash = value(CashAccount);
    let forward = value(DeliveryForward);
    assert_eq!(cash.quality_discount, 0.);
    assert_eq!(forward.quality_discount, 0.);
    near(cash.value, 100.03266735883558, 4e-13);
    assert!(cash.value < forward.value);
    // A very small nonzero volatility is still a nonzero state standard deviation.
    let p = eval(&model(1e-200), on(365), CashAccount);
    assert!(p.profiles()[0].terms[0].1 > 0.);
    let m = model(0.027);
    let a = eval(&m, on(250), CashAccount);
    let alternate = eval(
        &m.with_forward_measure_time(5.).unwrap(),
        on(250),
        CashAccount,
    );
    for (a, b) in a.profiles().iter().zip(alternate.profiles()) {
        assert_eq!(a.terms, b.terms);
    }
}

#[test]
fn invalid_eligibility_dates_clock_and_delivered_cash_are_distinguished() {
    let f = zcb();
    let g = model(0.02);
    let c = FlatForwardCurve::new(on(0), 0.035);
    let eval = |d, th, con: &DatedTreasuryFuture| {
        PreparedTreasuryQuality::new(con, &g, &c, &DC, th, d, CashAccount)
    };
    assert!(matches!(
        eval(on(360), on(270), &f),
        Err(TreasuryQualityError::NoEligibleIssues)
    ));
    assert!(matches!(
        eval(on(365), on(366), &f),
        Err(TreasuryQualityError::InvalidDates)
    ));
    assert!(matches!(
        eval(on(365), on(-1), &f),
        Err(TreasuryQualityError::InvalidDates)
    ));
    let invalid = DatedTreasuryFuture::new(
        on(0),
        100.,
        vec![issue(9, cash_bond(100., &[(550, 0.)]), 1., on(365))],
    )
    .unwrap();
    assert!(matches!(
        eval(on(365), on(1), &invalid),
        Err(TreasuryQualityError::InvalidCash)
    ));
    let zero = interest_with_bad_coupon(0.);
    let neg = interest_with_bad_coupon(-0.02);
    let a = DatedTreasuryFuture::new(on(0), 100., vec![issue(1, zero, 1., on(365))]).unwrap();
    let b = DatedTreasuryFuture::new(on(0), 100., vec![issue(1, neg, 1., on(365))]).unwrap();
    assert_eq!(
        eval(on(365), on(15), &a).unwrap().profiles()[0].terms.len(),
        1
    );
    assert!(matches!(
        eval(on(365), on(15), &b),
        Err(TreasuryQualityError::InvalidCash)
    ));
    let late = FlatForwardCurve::new(on(1), 0.);
    assert!(matches!(
        PreparedTreasuryQuality::new(&f, &g, &late, &DC, on(10), on(365), CashAccount),
        Err(TreasuryQualityError::Discount(_))
    ));
}
fn interest_with_bad_coupon(k: f64) -> DatedFixedBond {
    DatedFixedBond::try_new(
        on(0),
        vec![DatedFixedCoupon {
            accrual_start: on(0),
            accrual_end: on(550),
            reference_start: on(0),
            reference_end: on(550),
            payment_date: on(550),
            ex_coupon_date: None,
            notional: 100.,
            rate: InterestRate::try_new(k, DC, Compounding::Simple).unwrap(),
        }],
        vec![DatedPrincipal {
            payment_date: on(550),
            face_repaid: 100.,
            amount: 100.,
        }],
    )
    .unwrap()
}

#[test]
fn piecewise_profiles_reproduce_raw_conditional_bond_ratios_on_independent_clocks() {
    // The chosen standardized numeraire time is deliberately not the delivery date.
    let g = DatedGsrModel::new(
        on(0),
        DC,
        vec![on(90), on(580)],
        vec![0.012, 0.038, 0.02],
        vec![-0.01, 0.13, 0.07],
        15.,
    )
    .unwrap();
    let f = zcb();
    let c = FlatForwardCurve::new(on(-60), 0.041);
    let market_clock = DayCounter::Act360;
    let th = 240. / 365.;
    let df = |d: i32| (-0.041 * f64::from(d) / 360.).exp();
    for measure in [CashAccount, DeliveryForward] {
        let p = PreparedTreasuryQuality::new(&f, &g, &c, &market_clock, on(240), on(365), measure)
            .unwrap();
        near(p.delivery_discount(), df(365), 2e-16);
        // Independent high-precision HJM integrals of (nu_pay - nu_D)^2
        // and nu_D * (nu_pay - nu_D), split at volatility/reversion changes.
        let expected = [
            (0.021980617252663216, 99.37774883325653, 99.40753535471956),
            (0.12483921377259823, 95.42900292455761, 95.59156780721028),
        ];
        for (profile, (alpha, m_cash, m_d)) in p.profiles().iter().zip(expected) {
            near(
                profile.terms[0].0,
                if measure == CashAccount { m_cash } else { m_d },
                1e-12,
            );
            near(profile.terms[0].1, alpha, 3e-15);
        }
        let v = g.state_variance(th);
        let mu = if measure == CashAccount {
            g.expectation_rn(0., 0., th)
        } else {
            -g.g_factor(th, 1.) * v
        };
        for z in [-2.7, 0., 1.4] {
            let raw = mu + v.sqrt() * z;
            let unit = g.zerobond(df(240), df(365), th, 1., raw);
            for (i, pay) in [730, 2920].into_iter().enumerate() {
                let leg = 100. * g.zerobond(df(240), df(pay), th, f64::from(pay) / 365., raw)
                    / unit
                    / p.conversion_factors()[i];
                let profile = &p.profiles()[i];
                let x = profile.constant
                    + profile
                        .terms
                        .iter()
                        .map(|(m, a)| m * (-0.5 * a * a - a * z).exp())
                        .sum::<f64>();
                near(leg, x, 1e-12);
            }
        }
    }
}

#[test]
fn incompatible_discounts_at_a_collapsed_model_maturity_are_not_silently_substituted() {
    // Under this model clock Jan 30 == Jan 31, but the market's Act/365 forward bond is not par.
    let f = DatedTreasuryFuture::new(
        on(0),
        100.,
        vec![issue(1, cash_bond(100., &[(30, 100.)]), 1., on(29))],
    )
    .unwrap();
    let g = DatedGsrModel::constant(on(0), DayCounter::Thirty360Euro, 0.1, 0.01, 2.).unwrap();
    let p = |r| {
        PreparedTreasuryQuality::new(
            &f,
            &g,
            &FlatForwardCurve::new(on(0), r),
            &DC,
            on(15),
            on(29),
            CashAccount,
        )
    };
    assert!(matches!(p(0.03), Err(TreasuryQualityError::Numerical)));
    assert_eq!(p(0.).unwrap().profiles()[0].terms, [(100., 0.)]);
}

#[test]
fn an_underflowing_decay_cannot_silently_remove_a_positive_cash_loading() {
    let f = DatedTreasuryFuture::new(
        on(0),
        100.,
        vec![issue(1, cash_bond(100., &[(1095, 100.)]), 1., on(730))],
    )
    .unwrap();
    let g = DatedGsrModel::new(
        on(0),
        DC,
        vec![on(365), on(730)],
        vec![0.02; 3],
        vec![0., 844., -700.],
        10.,
    )
    .unwrap();
    let result = PreparedTreasuryQuality::new(
        &f,
        &g,
        &FlatForwardCurve::new(on(0), 0.),
        &DC,
        on(365),
        on(730),
        DeliveryForward,
    );
    // exp(-844) rounds to zero, but exp(-844)*expm1(700)/700 is nonzero.
    // The existing model cannot supply this factor; an unqualified zero is incorrect.
    assert!(matches!(result, Err(TreasuryQualityError::Numerical)));
}

#[test]
fn physical_consideration_does_not_round_trip_through_an_adjusted_quote() {
    let b = cash_bond(100., &[(730, 123.45)]);
    let f = DatedTreasuryFuture::new(
        on(0),
        100000.,
        vec![
            issue(31, b.clone(), 0.8929, on(365)),
            issue(6, b, 1.1, on(365)),
        ],
    )
    .unwrap();
    let p = PreparedTreasuryQuality::new(
        &f,
        &model(0.),
        &FlatForwardCurve::new(on(0), 0.),
        &DC,
        on(365),
        on(365),
        DeliveryForward,
    )
    .unwrap();
    assert_eq!(p.nominal_profiles()[0], p.nominal_profiles()[1]);
    let principal = p.nominal_profiles()[0].terms[0].0;
    assert_eq!(principal, 123.45);
    assert_ne!(p.profiles()[0].terms[0].0 * 0.8929, principal);
}

#[test]
fn fractional_price_bound_includes_face_conversion_before_selection() {
    let contract = DatedTreasuryFuture::new(
        on(0),
        100.,
        vec![issue(1, cash_bond(3., &[(730, 1.)]), 1., on(365))],
    )
    .unwrap();
    for sigma in [0., 0.015] {
        let p = PreparedTreasuryQuality::new(
            &contract,
            &model(sigma),
            &FlatForwardCurve::new(on(0), 0.),
            &DC,
            on(365),
            on(365),
            DeliveryForward,
        )
        .unwrap();
        assert_eq!(p.profiles()[0].terms.len(), 1);
        let q = p.price(options()).unwrap().envelope;
        assert_eq!(q.value, 100. / 3.);
        let error = q.value.mul_add(3., -100.).abs() / 3.;
        assert!(error > 0. && error <= q.error_bound);
        let tight = GaussianEnvelopeOptions {
            abs_tolerance: error * 0.1,
            ..options()
        };
        assert!(matches!(
            p.price(tight),
            Err(TreasuryQualityError::Envelope(
                ql_math::GaussianEnvelopeError::Numerical
            ))
        ));
        assert!(p.fair_physical_forward(tight).is_err());
    }
}
