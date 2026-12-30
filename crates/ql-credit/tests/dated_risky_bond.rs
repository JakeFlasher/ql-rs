use ql_ad::{Dual2, Real};
use ql_credit::*;
use ql_curves::{Compounding, DiscountCurve, FlatForwardCurve, InterestRate};
use ql_instruments::{DatedFixedBond, DatedFixedCoupon, DatedPrincipal};
use ql_time::{Date, DayCounter};
fn origin() -> Date {
    Date::from_ymd(2024, 5, 15).unwrap()
}
fn zero(m: f64, cash: f64) -> DatedFixedBond {
    DatedFixedBond::try_new(
        origin(),
        vec![],
        vec![DatedPrincipal {
            payment_date: origin().add_days((m * 365.) as i32),
            face_repaid: 100.,
            amount: cash,
        }],
    )
    .unwrap()
}
fn flat<T: Real>(r: T) -> IsdaDiscount<T> {
    IsdaDiscount::Flat(FlatForwardCurve::new(origin(), r))
}
fn near(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() <= t, "{a} vs {b}; tol={t}");
}
#[test]
fn forward_contract_ex_and_recovery_of_outstanding_face_not_cash() {
    let d = origin();
    let dates = [d, d.add_days(365), d.add_days(730)];
    let mut cf = vec![];
    let mut principal = vec![];
    for (i, ab) in dates.windows(2).enumerate() {
        cf.push(DatedFixedCoupon {
            accrual_start: ab[0],
            accrual_end: ab[1],
            reference_start: ab[0],
            reference_end: ab[1],
            ex_coupon_date: Some(ab[1].add_days(-8)),
            payment_date: ab[1],
            notional: [100., 60.][i],
            rate: InterestRate::try_new(0.07, DayCounter::Act365Fixed, Compounding::Simple)
                .unwrap(),
        });
        principal.push(DatedPrincipal {
            payment_date: ab[1],
            face_repaid: [40., 60.][i],
            amount: 1.03 * [40., 60.][i],
        });
    }
    let b = DatedFixedBond::try_new(d, cf, principal).unwrap();
    let r = 0.045;
    let h = 0.08;
    let rr = 0.4;
    let hc = SurvivalProbabilityCurve::new(d, vec![4.], vec![h]);
    for days in [0, 140, 356, 357, 365, 670] {
        let s = d.add_days(days);
        let v = price_dated_frp_bond(&b, s, &flat(r), &hc, rr).unwrap();
        let u = days as f64 / 365.;
        let a = 1f64.max(u);
        let y = |t: f64| (-(r + h) * t).exp();
        let first = if days < 365 {
            41.2 + if days < 357 { 7. } else { 0. }
        } else {
            0.
        };
        let promise = first * y(1.) + (61.8 + 4.2) * y(2.);
        let rec = h / (r + h) * rr * (100. * (y(u) - y(a)) + 60. * (y(a) - y(2.)));
        near(v.promised_pv, promise, 5e-14);
        near(v.recovery_pv, rec, 2e-14);
        near(v.conditional_dirty_cash, (promise + rec) / y(u), 8e-14);
        near(
            v.clean_per_100,
            v.conditional_dirty_cash / (if days < 365 { 100. } else { 60. }) * 100.
                - b.accrued_per_100(s).unwrap(),
            5e-14,
        );
    }
    assert!(price_dated_frp_bond(&b, dates[2], &flat(r), &hc, rr).is_err());
}
#[test]
fn shaped_curve_knots_and_seeded_zero_hazard() {
    let b = zero(3., 103.);
    let d = origin();
    let s = d.add_days(73);
    let dc = IsdaDiscount::LogLinear(
        DiscountCurve::try_new(d, vec![0.5, 1.5, 3.], vec![0.99, 0.91, 0.89]).unwrap(),
    );
    let hc = SurvivalProbabilityCurve::new(d, vec![1., 2., 3.], vec![0.23, 0.004, 0.11]);
    let v = price_dated_frp_bond(&b, s, &dc, &hc, 0.4).unwrap();
    let mut rec = 0.;
    // Independent Simpson quadrature in forward calendar time; knots explicitly included.
    for ab in [0.2, 0.5, 1., 1.5, 2., 3.].windows(2) {
        for i in 0..256 {
            let step = (ab[1] - ab[0]) / 256.;
            let m = ab[0] + (i as f64 + 0.5) * step;
            let f = |t: f64| dc.discount_factor(t) * hc.survival_probability(t);
            rec += step
                * (40. * hc.hazard_rate(m))
                * (f(m - step * 0.5) + 4. * f(m) + f(m + step * 0.5))
                / 6.;
        }
    }
    near(v.recovery_pv, rec, 3e-13);
    let d2 = Dual2::<1>::variable(0., 0);
    let v = price_dated_frp_bond(
        &b,
        d,
        &flat(Dual2::zero()),
        &SurvivalProbabilityCurve::new(d, vec![3.], vec![d2]),
        Dual2::from_value(0.4),
    )
    .unwrap();
    near(v.dirty_per_100.val, 103., 0.);
    near(v.dirty_per_100.d1[0], -3. * 63., 2e-13);
    near(v.dirty_per_100.d2[0][0], 9. * 63., 3e-12);
}
#[test]
fn conditional_value_survives_tiny_delivery_and_deep_hazard_calibration() {
    type D = Dual2<1>;
    let d = origin();
    let b = zero(2., 100.);
    let end = d.add_days(365);
    let hc = SurvivalProbabilityCurve::new(
        d,
        vec![1., 2.],
        vec![D::variable(706., 0), D::from_value(0.02)],
    );
    let v =
        price_dated_frp_bond(&b, end, &flat(D::from_value(0.03)), &hc, D::from_value(0.4)).unwrap();
    near(
        v.clean_per_100.val,
        100. * ((-0.05f64).exp() + 0.4 * 0.02 / 0.05 * (-(-0.05f64).exp_m1())),
        2e-14,
    );
    assert_eq!(v.clean_per_100.d1[0], 0.);
    near(v.pv_at_reference.d1[0] / v.pv_at_reference.val, -1., 2e-14);
    let b = zero(1., 100.);
    let q = 100. * (-600f64).exp() * (D::one() + D::variable(0., 0));
    let quote = DatedFrpBenchmark {
        bond: &b,
        delivery: d,
        clean_per_100: q,
        hazard_bracket: (100., 700.),
    };
    let h = bootstrap_dated_frp(&flat(D::zero()), D::zero(), &[quote])
        .unwrap()
        .hazard_rates[0];
    near(h.val, 600., 3e-13);
    near(h.d1[0], -1., 4e-13);
    near(h.d2[0][0], 1., 5e-13);
    let quote = DatedFrpBenchmark {
        clean_per_100: D::variable(100., 0),
        hazard_bracket: (0., 1.),
        ..quote
    };
    assert_eq!(
        bootstrap_dated_frp(&flat(D::zero()), D::zero(), &[quote]).unwrap_err(),
        FrpBondError::BoundaryRisk
    );
}
#[test]
fn one_year_zero_coupon_hazard_is_the_negative_log_of_clean_price() {
    use ql_ad::Jet1;
    let q = Jet1::<Dual2<1>>::variable(Dual2::variable(0.9, 0));
    let quote = DatedFrpBenchmark {
        bond: &zero(1., 100.),
        delivery: origin(),
        clean_per_100: q * 100.,
        hazard_bracket: (0., 1.),
    };
    let h = bootstrap_dated_frp(&flat(Jet1::zero()), Jet1::zero(), &[quote])
        .unwrap()
        .hazard_rates[0];
    near(h.dv.val, -1. / 0.9, 1e-14);
    near(h.dv.d1[0], 1. / 0.9_f64.powi(2), 1e-14);
    near(h.dv.d2[0][0], -2. / 0.9_f64.powi(3), 1e-13);
}

#[test]
fn triangular_clean_price_ladder_reinserts_and_transports_mixed_risk() {
    type D = Dual2<2>;
    let bonds = [zero(1., 100.), zero(3., 103.)];
    let d = origin();
    let z = flat(0.04);
    let hc = SurvivalProbabilityCurve::new(d, vec![1., 3.], vec![0.025, 0.084]);
    let base = bonds.each_ref().map(|b| {
        price_dated_frp_bond(b, d, &z, &hc, 0.4)
            .unwrap()
            .clean_per_100
    });
    fn fit<T: Real>(b: &[DatedFixedBond; 2], q: [T; 2], r: T) -> SurvivalProbabilityCurve<T> {
        let qs = [0, 1].map(|i| DatedFrpBenchmark {
            bond: &b[i],
            delivery: origin(),
            clean_per_100: q[i],
            hazard_bracket: (0., 1.),
        });
        bootstrap_dated_frp(&flat(r), T::from_f64(0.4), &qs).unwrap()
    }
    let p = [D::variable(base[0], 0), D::from_value(base[1])];
    let r = D::variable(0.04, 1);
    let h = fit(&bonds, p, r);
    for i in 0..2 {
        near(h.hazard_rates[i].val, hc.hazard_rates[i], 2e-15);
        let gap = price_dated_frp_bond(&bonds[i], d, &flat(r), &h, D::from_value(0.4))
            .unwrap()
            .clean_per_100
            - p[i];
        for k in 0..2 {
            near(gap.d1[k], 0., 1e-13);
            for value in gap.d2[k] {
                near(value, 0., 4e-13);
            }
        }
    }
    let f = |a, rr| fit(&bonds, [base[0] + a, base[1]], 0.04 + rr).hazard_rates[1];
    let eps = 1e-4;
    let eq = 0.002;
    near(
        h.hazard_rates[1].d2[0][1],
        (f(eq, eps) - f(eq, -eps) - f(-eq, eps) + f(-eq, -eps)) / (4. * eq * eps),
        2e-8,
    );
    let dup = DatedFrpBenchmark {
        bond: &bonds[0],
        delivery: d,
        clean_per_100: base[0],
        hazard_bracket: (0., 1.),
    };
    assert!(bootstrap_dated_frp(&z, 0.4, &[dup, dup]).is_err());
    assert_eq!(
        bootstrap_dated_frp(
            &z,
            0.4,
            &[DatedFrpBenchmark {
                clean_per_100: 200.,
                ..dup
            }]
        )
        .unwrap_err(),
        FrpBondError::Unidentified
    );
}

#[test]
fn face_value_scaling_and_offsetting_rates_preserve_analytic_bond_cash_and_risk() {
    type J = Dual2<1>;
    let d = origin();
    let z = J::from_value;
    let price = |face, rate, h, recovery| {
        let bond = DatedFixedBond::try_new(
            d,
            vec![],
            vec![DatedPrincipal {
                payment_date: d.add_days(365),
                face_repaid: face,
                amount: face,
            }],
        )
        .unwrap();
        let curve = SurvivalProbabilityCurve::new(d, vec![1.], vec![J::variable(h, 0)]);
        price_dated_frp_bond(&bond, d, &flat(z(rate)), &curve, z(recovery)).unwrap()
    };
    // A one-year bullet pays F exp(-(r+h)), with first and second hazard
    // derivatives equal to its negative and its value, in either display unit.
    // With no funding and full recovery, the principal is paid either
    // at default or maturity. Hazard cannot move the combined price.
    for h in [1e-16, 0.02, 3., 50., 706., 800.] {
        let v = price(1e300, 0., h, 1.);
        assert_eq!(v.recovery_pv.d1[0], v.promised_pv.val);
        assert_eq!(v.recovery_pv.d2[0][0], -v.promised_pv.val);
        assert_eq!(v.dirty_per_100.d1[0], 0.);
        assert_eq!(v.dirty_per_100.d2[0][0], 0.);
    }
    // At r = −h the small funding correction remains. Differentiate
    // 100 × (1 − r × integral_0^1 exp(−(r+h)t) dt) at fixed r.
    let v = price(100., -1e-200, 1e-200, 1.);
    for value in [v.dirty_per_100, v.pv_at_reference] {
        near(value.d1[0], -5e-199, 1e-213);
        near(value.d2[0][0], 1e-198 / 3., 1e-213);
    }
    let v = price(1e300, 0., 800., 0.);
    let expected = 3.667874584177687e-48;
    near(v.promised_pv.val, expected, 2e-62);
    near(v.promised_pv.d1[0], -expected, 2e-62);
    near(v.promised_pv.d2[0][0], expected, 2e-62);
    assert_eq!(v.dirty_per_100.val, 0.);

    for (face, r, h) in [(1e-300, 0., 100.), (1e8, -700., 800.)] {
        let v = price(face, r, h, 0.);
        let expected = 100. * (-100f64).exp();
        near(v.dirty_per_100.val, expected, 2e-56);
        near(v.dirty_per_100.d1[0], -expected, 2e-56);
        near(v.dirty_per_100.d2[0][0], expected, 2e-56);
    }

    // Immediate recovery integrates F R h exp(-(r+h)t) over [0,1].
    let v = price(1e300, 0., 1e-200, 1e-200).recovery_pv;
    near(v.val, 1e-100, 2e-115);
    near(v.d1[0], 1e100, 2e85);
    near(v.d2[0][0], -1e100, 2e85);
    let v = price(100., -800., 800., 0.4).recovery_pv;
    near(v.val, 32000., 1e-11);
    near(v.d1[0], 40. * (1. - 400.), 1e-11);
    near(v.d2[0][0], 40. * (800. / 3. - 1.), 1e-11);
    near(price(100., 800., 800., 0.4).recovery_pv.val, 20., 1e-14);
}
