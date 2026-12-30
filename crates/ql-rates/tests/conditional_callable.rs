mod common;

use common::near;
use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_curves::{Compounding, FlatForwardCurve, InterestRate};
use ql_instruments::{DatedBondPrice as P, DatedFixedBond, DatedFixedCoupon, DatedPrincipal};
use ql_models::HullWhite1F;
use ql_rates::{
    BondCallPut, BondNoticeState, CallableBondMarket, CallableBondRollback as Mode,
    CallableOasConvention, CouponAtRedemption, DatedCallableBond, HwSwaptionGrid,
};
use ql_time::{Date, DayCounter as Dc, Frequency};
use ql_vol::black76_price;
fn dates() -> [Date; 5] {
    let e = Date::from_ymd(2024, 5, 15).unwrap();
    [
        e,
        e.add_days(7),
        e.add_days(270),
        e.add_days(750),
        e.add_days(1460),
    ]
}
fn market<T: Real>(vol: T, n: usize) -> CallableBondMarket<'static, T> {
    let [e, set, ..] = dates();
    CallableBondMarket {
        as_of: e,
        settlement: set,
        model: HullWhite1F {
            a: T::from_f64(0.05),
            sigma: vol,
        },
        model_clock: &Dc::Act365Fixed,
        curve_clock: &Dc::Act365Fixed,
        grid: HwSwaptionGrid {
            points: n,
            std_devs: 8.,
        },
    }
}
fn right<T: Real>(
    notice: Date,
    redemption: Date,
    call: Option<T>,
    put: Option<T>,
) -> BondCallPut<T> {
    BondCallPut {
        notice,
        redemption,
        call: call.map(P::Dirty),
        put: put.map(P::Dirty),
        state: BondNoticeState::Open,
        coupon: CouponAtRedemption::PaidSeparately,
    }
}
fn bond<T: Real>(
    call: Option<T>,
    put: Option<T>,
    redemption_cash: f64,
    net_negative: bool,
) -> DatedCallableBond<T> {
    let [e, _, n, r, h] = dates();
    let flows = vec![
        DatedPrincipal {
            payment_date: r,
            face_repaid: 25.,
            amount: redemption_cash,
        },
        DatedPrincipal {
            payment_date: h,
            face_repaid: 75.,
            amount: 75.,
        },
    ];
    let cp = r.add_days(180);
    let coupons = if net_negative {
        vec![DatedFixedCoupon {
            accrual_start: r,
            accrual_end: cp,
            reference_start: r,
            reference_end: cp,
            payment_date: cp,
            notional: 75.,
            rate: InterestRate::try_new(-0.04, Dc::Act365Fixed, Compounding::Simple).unwrap(),
            ex_coupon_date: None,
        }]
    } else {
        vec![]
    };
    DatedCallableBond::new(
        DatedFixedBond::try_new(e, coupons, flows).unwrap(),
        vec![right(n, r, call, put)],
    )
    .unwrap()
}
#[test]
fn same_day_sinking_cash_simultaneous_bounds_and_their_true_hessian() {
    type D = Dual2<3>;
    let sigma = D::variable(0.025, 0);
    let r = D::variable(0.03, 1);
    let call = D::variable(98., 2);
    let put = D::from_value(90.);
    let [e, ..] = dates();
    let yc = FlatForwardCurve::new(e, r);
    let m = market(sigma, 3);
    let b = bond(Some(call), Some(put), 26., false);
    let v = b.price(m, &yc, D::from_value(0.002)).unwrap();
    let t = 270. / 365.;
    let u = 750. / 365.;
    let h = 4.;
    let ts = 7. / 365.;
    let dp = |x: f64| (-(r + 0.002) * (x - ts)).exp();
    let std = sigma
        * ((-(-2. * 0.05f64 * t).exp_m1()) / (2. * 0.05)).sqrt()
        * (m.model.b_factor(t, h) - m.model.b_factor(t, u));
    let f = dp(h) / dp(u) * 75.;
    let y = dp(h) * 75. + dp(u) * 26. - black76_price(f, call - 26., std, D::one(), dp(u), true)
        + black76_price(f, put - 26., std, D::one(), dp(u), false);
    near(v.dirty_per_100.val, y.val, 1e-12);
    for i in 0..3 {
        near(v.dirty_per_100.d1[i], y.d1[i], 9e-11);
        for j in 0..3 {
            near(v.dirty_per_100.d2[i][j], y.d2[i][j], 2e-8)
        }
    }
    let guard = TapeScope::guard_with_hessian();
    let vol = TapeScope::with_active(|g| g.input(sigma.val));
    let c = TapeVar::from_f64;
    let reverse = bond(Some(c(call.val)), Some(c(put.val)), 26., false)
        .price(
            market(vol, 3),
            &FlatForwardCurve::new(e, c(r.val)),
            c(0.002),
        )
        .unwrap()
        .dirty_per_100;
    let (_, grad, hess) = guard
        .stop()
        .unwrap()
        .value_grad_and_hessian(&reverse, &[vol]);
    near(reverse.val(), y.val, 1e-12);
    near(grad[0], y.d1[0], 9e-11);
    near(hess[0][0], y.d2[0][0], 2e-8);
    near(
        b.price(market(sigma, 401), &yc, D::from_value(0.002))
            .unwrap()
            .dirty_per_100
            .val,
        y.val,
        1e-12,
    );
    // Exactly zero net strike does not create a spurious boundary or lose
    // issuer-strike risk: the strictly positive later principal is surrendered.
    let hard = bond(Some(D::variable(26., 2)), None, 26., false)
        .price(m, &yc, D::from_value(0.002))
        .unwrap();
    near(hard.dirty_per_100.val, 26. * dp(u).val, 1e-13);
    near(hard.dirty_per_100.d1[2], dp(u).val, 1e-13);
    let pin = bond(Some(call), Some(call), 26., false)
        .price(m, &yc, D::from_value(0.002))
        .unwrap();
    near(pin.dirty_per_100.val, (call * dp(u)).val, 1e-13);
}
#[test]
fn simultaneous_rights_at_one_recorded_quote_pay_the_discounted_strike() {
    let guard = TapeScope::guard_with_hessian();
    let [call, independent, vol] =
        TapeScope::with_active(|t| [98., 98., 0.025].map(|x| t.input(x)));
    let c = TapeVar::from_f64;
    let [e, ..] = dates();
    let yc = FlatForwardCurve::new(e, c(0.03));
    let m = market(vol, 3);
    let moving = bond(Some(call), Some(independent), 26., false);
    let before = TapeScope::with_active(|g| g.len());
    assert!(matches!(
        moving.price(m, &yc, c(0.002)),
        Err(ql_rates::DatedCallableBondError::InvalidTerms)
    ));
    assert_eq!(before, TapeScope::with_active(|g| g.len()));
    let pv = bond(Some(call), Some(call), 26., false)
        .price(m, &yc, c(0.002))
        .unwrap()
        .dirty_per_100;
    let df = (-0.032_f64 * 743. / 365.).exp();
    near(pv.val(), 98. * df, 1e-12);
    near(
        guard.stop().unwrap().gradient_from(pv).gradient(call),
        df,
        1e-12,
    );
}

#[test]
fn mixed_later_signs_retain_generic_grid_instead_of_forcing_one_boundary() {
    let [e, ..] = dates();
    let m = market(0.024, 23);
    let yc = FlatForwardCurve::new(e, 0.035);
    let b = bond(Some(98.), Some(90.), 26., true);
    assert_eq!(
        b.price_with_mode(m, &yc, 0.003, Mode::ConditionalFinal)
            .unwrap(),
        b.price_with_mode(m, &yc, 0.003, Mode::Grid).unwrap()
    );
    let v = b.price(m, &yc, 0.003).unwrap().dirty_per_100;
    // Direct integration of signed principal, negative coupon and both
    // redemption bounds, including both decision crossings.
    near(v, 87.1592286399672, 4e-4);
    near(
        b.price(market(0.024, 401), &yc, 0.003)
            .unwrap()
            .dirty_per_100,
        87.1592286399672,
        7e-6,
    );
}
#[test]
fn one_basis_point_oas_and_curve_curvatures_vs_direct_delayed_redemption_exchange() {
    let [e, set, n, r, h] = dates();
    let z = DatedFixedBond::try_new(
        e,
        vec![],
        vec![DatedPrincipal {
            payment_date: h,
            face_repaid: 100.,
            amount: 100.,
        }],
    )
    .unwrap();
    let b = DatedCallableBond::new(z, vec![right(n, r, Some(92.), None)]).unwrap();
    let cv = CallableOasConvention {
        quote_start: set,
        quote_clock: &Dc::Act360,
        compounding: Compounding::Compounded(Frequency::Semiannual),
    };
    let m = market(0.018, 101);
    let yc = FlatForwardCurve::new(e, 0.03);
    let risk = cv.effective_risk(&b, m, &yc, 0.005, 0.0001).unwrap();
    // Independent Gaussian exchange formula on separately bumped, dirty settlement units.
    near(risk.quoted_oas_convexity, -39.940482, 0.0002);
    near(risk.frozen_model_spread_curve_convexity, -41.492156, 0.0002);
    let q = |z| {
        b.price_with_mode(m, &yc, cv.model_spread(m, &yc, h, z).unwrap(), Mode::Grid)
            .unwrap()
            .dirty_per_100
    };
    let mid = q(0.005);
    let cx = ((q(0.0051) - mid) + (q(0.0049) - mid)) / mid / 1e-8;
    assert!((cx - risk.quoted_oas_convexity).abs() > 40.);
}

fn twice<T: Real>(e: Date) -> DatedCallableBond<T> {
    let last = bond(None, Some(T::from_f64(94.)), 26., false);
    DatedCallableBond::new(
        last.bond().clone(),
        vec![
            right(
                e.add_days(120),
                e.add_days(450),
                Some(T::from_f64(95.)),
                None,
            ),
            last.rights()[0],
        ],
    )
    .unwrap()
}
#[test]
fn conditional_put_value_feeds_the_earlier_issuer_decision_on_shocked_markets() {
    let [e, ..] = dates();
    let b = twice(e);
    // Independent direct normal integral split at both moving exercise fronts.
    // At (3% rate, zero spread) the last boundary is 1.0997713184, earlier −0.1900097359.
    for (spread, r, target) in [
        (0., 0.03, 90.40565681578562),
        (0.003, 0.03, 89.75517454496243),
        (0.003, 0.038, 87.90146487321528),
    ] {
        let yc = FlatForwardCurve::new(e, r);
        let m = market(0.025, 801);
        near(
            b.price(m, &yc, spread).unwrap().dirty_per_100,
            target,
            1.0e-4,
        );
    }
    let yc = FlatForwardCurve::new(e, 0.03);
    let m = market(0.025, 401);
    let eval = |s| b.price(m, &yc, s).unwrap().dirty_per_100;
    let base = eval(0.003);
    let h = 1e-4;
    let (lo, hi) = (eval(0.003 - h), eval(0.003 + h));
    // Compare option curvature under a changing first exercise decision, not
    // the curvature of a path with exercise frozen to the nearest grid node.
    near((lo - hi) / (2. * h * base), 2.4757650953296926, 2.5e-5);
    near(
        ((lo - base) + (hi - base)) / (h * h * base),
        -36.7377251466486,
        0.009,
    );
    type J = Dual2<1>;
    let ad = twice::<J>(e)
        .price(
            market(J::from_value(0.025), 401),
            &FlatForwardCurve::new(e, J::from_value(0.03)),
            J::variable(0.003, 0),
        )
        .unwrap()
        .dirty_per_100;
    near(-ad.d1[0] / base, 2.4757650953296926, 3e-5);
    near(ad.d2[0][0] / base, -36.7377251466486, 0.009);
}

#[test]
fn tiny_positive_vol_multi_cash_keeps_strike_delta_and_curvature() {
    // As sigma tends to zero at par the basket minus redemption is locally
    // Gaussian, with dispersion equal to the sum of the PV-weighted load gaps.
    type D = Dual2<1>;
    let [e, _, n, r, h] = dates();
    let late = e.add_days(1030);
    let b = DatedFixedBond::try_new(
        e,
        vec![],
        vec![
            DatedPrincipal {
                payment_date: late,
                face_repaid: 30.,
                amount: 30.,
            },
            DatedPrincipal {
                payment_date: h,
                face_repaid: 70.,
                amount: 70.,
            },
        ],
    )
    .unwrap();
    let k = D::variable(100., 0);
    let yc = FlatForwardCurve::new(e, D::zero());
    let b = DatedCallableBond::new(b, vec![right(n, r, Some(k), None)]).unwrap();
    let m = market(D::from_value(1e-22), 3);
    let v = b.price(m, &yc, D::zero()).unwrap().dirty_per_100;
    let t = 270. / 365.;
    let dr = m.model.b_factor(t, 750. / 365.);
    let mass = m.model.sigma.val
        * ((-(-0.1f64 * t).exp_m1()) / 0.1).sqrt()
        * (30. * (m.model.b_factor(t, 1030. / 365.) - dr).val
            + 70. * (m.model.b_factor(t, 4.) - dr).val);
    near(v.d1[0], 0.5, 3e-14);
    near(v.d2[0][0] * mass, -1. / std::f64::consts::TAU.sqrt(), 3e-13);
}

#[test]
fn the_first_grid_notice_has_no_price_jump_as_the_call_crosses_parity() {
    let [at, _, n, r, h] = dates();
    let yc = FlatForwardCurve::new(at, 0.03);
    let forward = 100. * (-0.03_f64 * ((h - r) as f64 / 365.)).exp();
    let z = DatedFixedBond::try_new(
        at,
        vec![],
        vec![DatedPrincipal {
            payment_date: h,
            face_repaid: 100.,
            amount: 100.,
        }],
    )
    .unwrap();
    // A second right forces rollback through the first grid notice.
    for mode in [Mode::Grid, Mode::SplitExerciseCells, Mode::ConditionalFinal] {
        let q = |x| {
            let events = vec![
                right(n, r, Some(x), None),
                right(h.add_days(-3), h, None, Some(0.7)),
            ];
            DatedCallableBond::new(z.clone(), events)
                .unwrap()
                .price_with_mode(market(0.02, 101), &yc, 0., mode)
                .unwrap()
                .currency_npv
        };
        let diff = q(forward + 1e-8) - q(forward - 1e-8);
        assert!((0. ..=2e-8).contains(&diff), "{mode:?} moved by {diff}");
        let k = 1e-19;
        near(
            q(k),
            k * (-0.03_f64 * ((r - at) as f64 / 365.)).exp(),
            2e-32,
        );
    }
}
