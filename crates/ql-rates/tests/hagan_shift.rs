mod common;

use common::{Curve, d, near};
use ql_ad::{Dual, Real};
use ql_curves::FixedCouponPeriod;
use ql_rates::{HaganShiftError, HaganShiftMapping};
use ql_time::{Date, DayCounter as Dc, Thirty360Convention};
fn curve<T>(r: T) -> Curve<T> {
    Curve::new(d(2024, 1, 15), r, 0.0016)
}
fn period(s: Date, e: Date, pay: Date, alpha: f64) -> FixedCouponPeriod {
    FixedCouponPeriod {
        accrual_start: s,
        accrual_end: e,
        reference_start: s,
        reference_end: e,
        payment_date: pay,
        fraction: alpha,
    }
}
fn stub<T: Real>(a: T, forward: T) -> HaganShiftMapping<T> {
    let dates = [
        d(2025, 6, 16),
        d(2025, 8, 18),
        d(2026, 2, 16),
        d(2026, 8, 17),
        d(2027, 2, 16),
        d(2027, 8, 16),
    ];
    let dc = Dc::Thirty360(Thirty360Convention::BondBasis);
    let leg = dates
        .windows(2)
        .map(|w| period(w[0], w[1], w[1], dc.year_fraction(w[0], w[1], None, None)))
        .collect::<Vec<_>>();
    HaganShiftMapping::new(
        dates[0],
        d(2025, 11, 4),
        &leg,
        &curve(forward),
        &Dc::Act360,
        &dc,
        a,
    )
    .unwrap()
}

#[test]
fn dated_shifted_annuity_and_rate_derivatives_match_native_and_removable_limit() {
    // 26-month CMS index, 6-month 30/360 fixed coupons with an initial stub.
    // Direct GFunctionWithShifts (49db970) away from zero; 65-digit scalar
    // repricing at the removable limit, where the upstream R*Z form is unstable.
    for (a, k, want) in [
        (
            0.,
            0.,
            [
                0.46507833381414955,
                0.43565466899540984,
                0.01578698453336037,
            ],
        ),
        (
            0.03,
            0.,
            [0.46507401502783996, 0.435930111412139, 0.008875092135069267],
        ),
        (
            0.32,
            -0.04,
            [0.4476613075323601, 0.4373516435239164, -0.05389700037679468],
        ),
        (
            0.03,
            0.05,
            [
                0.4868766871740147,
                0.43608012151973575,
                -0.0027238454468792255,
            ],
        ),
    ] {
        let (g, g1, g2) = stub(a, 0.017).value_derivatives(k).unwrap();
        for (x, y) in [g, g1, g2].into_iter().zip(want) {
            near(x, y, 5e-12);
        }
    }
}
#[test]
fn rate_curve_and_shape_risks_survive_the_implicit_solve() {
    type J = Dual<3>;
    let k = 0.025;
    let a = 0.07;
    let f = 0.017;
    let (g, g1, g2) = stub(J::variable(a, 2), J::variable(f, 1))
        .value_derivatives(J::variable(k, 0))
        .unwrap();
    near(g.d[0], g1.val, 1e-13);
    near(g1.d[0], g2.val, 1e-13);
    let get = |mr, r, k| {
        let (x, y, z) = stub(mr, r).value_derivatives(k).unwrap();
        [x, y, z]
    };
    let eps = 1e-5;
    for (j, (lo, hi)) in [
        (get(a, f, k - eps), get(a, f, k + eps)),
        (get(a, f - eps, k), get(a, f + eps, k)),
        (get(a - eps, f, k), get(a + eps, f, k)),
    ]
    .into_iter()
    .enumerate()
    {
        for (i, x) in [g, g1, g2].iter().enumerate() {
            near(x.d[j], (hi[i] - lo[i]) / (2. * eps), 2e-8);
        }
    }
    let g0 = stub(J::variable(0., 2), J::from_value(f))
        .value_derivatives(J::from_value(k))
        .unwrap()
        .0;
    let right =
        (-3. * get(0., f, k)[0] + 4. * get(eps, f, k)[0] - get(2. * eps, f, k)[0]) / (2. * eps);
    near(g0.d[2], right, 2e-8);
}

#[test]
fn one_cashflow_exact_limit_domain_and_input_checks() {
    let (s, e) = (d(2025, 1, 15), d(2026, 1, 15));
    let p = period(s, e, e, 0.5);
    let f = curve(-0.031);
    let make = |pay, leg: &[FixedCouponPeriod], a| {
        HaganShiftMapping::new(s, pay, leg, &f, &Dc::Act365Fixed, &Dc::Act360, a)
    };
    // Payment at start: G=1/alpha+R, all the way to the open rate boundary.
    let one = make(s, &[p], 0.).unwrap();
    for r in [-1.999999999999, -0.4, 0., 10000.] {
        let (g, g1, g2) = one.value_derivatives(r).unwrap();
        near(g, 2. + r, 2e-12);
        assert_eq!((g1, g2), (1., 0.));
    }
    assert_eq!(one.value_derivatives(-2.), Err(HaganShiftError::RateDomain));
    let early = make(s.add_days(-3), &[p], 0.17)
        .unwrap()
        .value_derivatives(-0.02)
        .unwrap();
    assert!(early.0 > 0. && early.1 > 1.);
    assert!(make(s, &[], 0.1).is_err());
    assert!(make(s, &[p], -0.1).is_err());
    let mut invalid = p;
    invalid.fraction = 0.;
    assert!(make(s, &[invalid], 0.1).is_err());
    // Two positive coupons paid on the same terminal date share its lower bound.
    let mid = d(2025, 7, 15);
    let leg = [period(s, mid, e, 0.5), period(mid, e, e, 0.5)];
    assert_eq!(
        make(s, &leg, 0.1).unwrap().value_derivatives(-1.),
        Err(HaganShiftError::RateDomain)
    );
}

#[test]
fn saturated_shifts_remain_monotone_in_payment_time() {
    let s = d(2025, 1, 15);
    let leg =
        [0, 365, 730].map(|i| period(s.add_days(i), s.add_days(i + 365), s.add_days(i + 365), 1.));
    let dc = Dc::Act365Fixed;
    let curve = ql_curves::FlatForwardCurve::new(s, 0.);
    // At 75/year the first omitted exponential is below 3e-33.
    // All three shifted discounts coincide to machine precision.
    let map = HaganShiftMapping::new(s, s, &leg, &curve, &dc, &dc, 75.).unwrap();
    let (g, d, dd) = map.value_derivatives(0.01).unwrap();
    near(g, 1. / 3. + 0.01, 1e-14);
    near(d, 1., 1e-14);
    near(dd, 0., 1e-14);
}

#[test]
fn common_payment_date_removes_all_rate_and_shift_risk() {
    type D = ql_ad::Dual2<3>;
    let s = d(2025, 1, 15);
    let m = s.add_days(180);
    let e = s.add_days(365);
    let dc = Dc::Act365Fixed;
    // At a common payment date Hagan (A.15) reduces to G = 1/(alpha D),
    // with D the initial forward discount and alpha the total accrual.
    for y in [0., 0.02, 699.] {
        let curve = ql_curves::FlatForwardCurve::new(s, D::variable(y, 1));
        for leg in [
            vec![period(s, e, e, 1.)],
            vec![period(s, m, e, 0.5), period(m, e, e, 0.5)],
        ] {
            let map =
                HaganShiftMapping::new(s, e, &leg, &curve, &dc, &dc, D::variable(0.03, 2)).unwrap();
            let (g, d, dd) = map.value_derivatives(D::variable(-1. + 1e-12, 0)).unwrap();
            for v in [g.val, g.d1[1], g.d2[1][1]] {
                near(v / y.exp(), 1., 1e-13);
            }
            for i in [0, 2] {
                assert_eq!(g.d1[i], 0.);
                assert_eq!(g.d2[i], [0.; 3]);
            }
            for v in [d, dd] {
                assert_eq!(v.val, 0.);
                assert!(!v.has_nonzero_derivative_lanes());
            }
            assert_eq!(
                map.value_derivatives(D::from_value(-1.)),
                Err(HaganShiftError::RateDomain)
            );
        }
    }
}

#[test]
fn lower_bound_rate_and_curve_jets_match_the_two_coupon_identity() {
    type D = ql_ad::Dual2<2>;
    let s = d(2025, 1, 15);
    let mid = s.add_days(365);
    let end = s.add_days(730);
    let dc = Dc::Act365Fixed;
    let leg = [period(s, mid, mid, 1.), period(mid, end, end, 1.)];
    let curve = ql_curves::FlatForwardCurve::new(s, D::variable(0.02, 1));
    for (pay, t) in [(mid, 1_f64), (end, 2.)] {
        let map = HaganShiftMapping::new(s, pay, &leg, &curve, &dc, &dc, D::zero()).unwrap();
        // z=1+R. The exact mapping is exp(t*y) z^(2-t)/(1+z).
        for z in [1e-3, 1e-11, f64::EPSILON] {
            let (g, d, dd) = map.value_derivatives(D::variable(z - 1., 0)).unwrap();
            let z = 1. + (z - 1.);
            let a = (0.02 * t).exp();
            let b = if t == 1. { a } else { -a };
            let expected = [
                a * z.powf(2. - t) / (1. + z),
                b / (1. + z).powi(2),
                -2. * b / (1. + z).powi(3),
                6. * b / (1. + z).powi(4),
                -24. * b / (1. + z).powi(5),
            ];
            for (p, r) in [g, d, dd].into_iter().zip(expected.windows(3)) {
                for (value, want) in [
                    (p.val, r[0]),
                    (p.d1[0], r[1]),
                    (p.d1[1], t * r[0]),
                    (p.d2[0][0], r[2]),
                    (p.d2[0][1], t * r[1]),
                    (p.d2[1][1], t * t * r[0]),
                ] {
                    assert!(
                        (value / want - 1.).abs() < 5e-12,
                        "t={t} z={z:e} {value:e} vs {want:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn parallel_two_period_inverse_stays_regular_close_to_its_lower_bound() {
    let start = d(2025, 1, 15);
    let mid = d(2026, 1, 15);
    let end = d(2027, 1, 15);
    let f = ql_curves::FlatForwardCurve::new(start, 0.);
    let m = HaganShiftMapping::new(
        start,
        start,
        &[period(start, mid, mid, 1.), period(mid, end, end, 1.)],
        &f,
        &Dc::Act365Fixed,
        &Dc::Act365Fixed,
        0.,
    )
    .unwrap();
    // q=1, h=(1,2): R=exp(x)-1, G=(1+R)^2/(2+R).
    for r in [-1. + 1e-11, -0.003, 0., 1e6] {
        let (g, g1, g2) = m.value_derivatives(r).unwrap();
        let z = 1. + r;
        for (actual, expected) in [
            (g, z * z / (1. + z)),
            (g1, z * (2. + z) / (1. + z).powi(2)),
            (g2, 2. / (1. + z).powi(3)),
        ] {
            near(actual / expected, 1., 1e-11);
        }
    }
    assert_eq!(m.value_derivatives(-1.), Err(HaganShiftError::RateDomain));

    // TapeScope rollback on error in HaganShiftMapping::new and value_derivatives.
    use ql_ad::{Real, TapeScope, TapeVar};
    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.input(0.02));
    let mr_tv = TapeScope::with_active(|t| t.input(0.05));
    let f_tv = ql_curves::FlatForwardCurve::new(start, r_tv);
    let m_tv = HaganShiftMapping::new(
        start,
        start,
        &[period(start, mid, mid, 1.), period(mid, end, end, 1.)],
        &f_tv,
        &Dc::Act365Fixed,
        &Dc::Act365Fixed,
        mr_tv,
    )
    .unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        m_tv.value_derivatives(TapeVar::from_f64(-1.0)),
        Err(HaganShiftError::RateDomain)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}
