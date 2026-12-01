use ql_ad::{Dual, Real};
use ql_curves::{Compounding, DiscountCurve, FlatForwardCurve, InterestRate, YieldTermStructure};
use ql_instruments::{DatedBondPrice as Price, DatedFixedBond, DatedFixedCoupon, DatedPrincipal};
use ql_models::HullWhite1F;
use ql_rates::{
    BondCallPut, BondNoticeState as State, CallableBondMarket, CouponAtRedemption as Coupon,
    DatedCallableBond, DatedCallableBondError, HwSwaptionGrid,
};
use ql_time::{Date, DayCounter as Dc};
use ql_vol::black76_price;

fn d(y: i32, m: u8, k: u8) -> Date {
    Date::from_ymd(y, m, k).unwrap()
}
fn eval() -> Date {
    d(2024, 5, 15)
}
fn par(date: Date, face: f64, paid: f64) -> DatedPrincipal {
    DatedPrincipal {
        payment_date: date,
        face_repaid: face,
        amount: paid,
    }
}
fn fixed(a: Date, b: Date, notional: f64, rate: f64, ex: Option<Date>) -> DatedFixedCoupon {
    DatedFixedCoupon {
        accrual_start: a,
        accrual_end: b,
        reference_start: a,
        reference_end: b,
        payment_date: b,
        ex_coupon_date: ex,
        notional,
        rate: InterestRate::try_new(rate, Dc::Act365Fixed, Compounding::Simple).unwrap(),
    }
}
fn market<T: Real>(settlement: Date, sigma: T, n: usize) -> CallableBondMarket<'static, T> {
    CallableBondMarket {
        as_of: eval(),
        settlement,
        model: HullWhite1F {
            a: T::from_f64(0.05),
            sigma,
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
    n: Date,
    r: Date,
    call: Option<Price<T>>,
    put: Option<Price<T>>,
    state: State,
) -> BondCallPut<T> {
    BondCallPut {
        notice: n,
        redemption: r,
        call,
        put,
        coupon: Coupon::PaidSeparately,
        state,
    }
}
fn near(x: f64, y: f64, e: f64) {
    assert!((x - y).abs() < e, "{x} vs {y} tol {e}")
}
fn curve<T: Real>(shift: T) -> DiscountCurve<T> {
    let ts = [1., 1000. / 365., 4000. / 365.];
    DiscountCurve::new(
        eval(),
        ts.to_vec(),
        ts.into_iter()
            .zip([0.962, 0.892, 0.591])
            .map(|(t, f)| (-shift * t).exp() * f)
            .collect(),
    )
}
fn book<T: Real>(rights: usize, offset: i32, delayed: bool) -> DatedCallableBond<T> {
    let ds = [
        d(2023, 5, 15),
        d(2023, 11, 15),
        eval(),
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
    let b = DatedFixedBond::try_new(
        ds[0],
        ds.windows(2)
            .map(|x| fixed(x[0], x[1], 100., 0.052, None))
            .collect(),
        vec![par(ds[12], 100., 100.)],
    )
    .unwrap();
    let mut opts = vec![];
    if rights & 1 != 0 {
        let r = ds[6].add_days(-offset);
        opts.push(right(
            if delayed { r.add_days(-120) } else { r },
            r,
            Some(Price::Clean(T::from_f64(101.))),
            None,
            State::Open,
        ))
    }
    if rights & 2 != 0 {
        let r = ds[9].add_days(-offset);
        opts.push(right(
            if delayed { r.add_days(-65) } else { r },
            r,
            None,
            Some(Price::Dirty(T::from_f64(99.))),
            State::Open,
        ))
    }
    DatedCallableBond::new(b, opts).unwrap()
}
#[test]
fn later_redemption_zero_coupon_has_exchange_option_at_notice_not_at_payment() {
    let e = eval();
    let set = e.add_days(7);
    let (n, r, h) = (e.add_days(270), e.add_days(750), e.add_days(1460));
    let b = DatedFixedBond::try_new(e, vec![], vec![par(h, 100., 100.)]).unwrap();
    let yc = curve(0.);
    let sigma = 0.018;
    let s = 0.003;
    let m = market(set, sigma, 801);
    let tm = |d| Dc::Act365Fixed.year_fraction(e, d, None, None);
    let df = |d| yc.discount_factor(tm(d)) * (-s * (tm(d) - tm(set))).exp();
    // An option to exchange a maturity bond for a bond payable at redemption,
    // under the redemption-date forward measure. Scalar Black reduction independent of the grid.
    let dev = sigma
        * ((-(-2. * 0.05 * tm(n)).exp_m1()) / (2. * 0.05)).sqrt()
        * (m.model.b_factor(tm(n), tm(h)) - m.model.b_factor(tm(n), tm(r)));
    let k = 92.;
    let straight = 100. * df(h);
    let f = straight / df(r);
    for call in [true, false] {
        let kprice = Some(Price::Dirty(k));
        let o = right(
            n,
            r,
            if call { kprice } else { None },
            if call { None } else { kprice },
            State::Open,
        );
        let a = DatedCallableBond::new(b.clone(), vec![o])
            .unwrap()
            .price(m, &yc, s)
            .unwrap();
        let option = black76_price(f, k, dev, 1., df(r), call);
        near(
            a.currency_npv,
            straight + if call { -option } else { option },
            8e-5,
        );
        near(
            a.dirty_per_100,
            a.currency_npv / yc.discount_factor(tm(set)),
            1e-12,
        );
    }
}
#[test]
fn detached_coupon_principal_at_redemption_and_already_decided_cash() {
    let e = eval();
    let (issue, r, h) = (e.add_days(-30), e.add_days(60), e.add_days(425));
    let ex = e.add_days(3);
    let b = DatedFixedBond::try_new(
        issue,
        vec![
            fixed(issue, r, 1000., 0.05, Some(ex)),
            fixed(r, h, 600., 0.06, None),
        ],
        vec![par(r, 400., 407.), par(h, 600., 600.)],
    )
    .unwrap();
    let (face, accrued) = b.redemption_basis(r).unwrap();
    assert_eq!((face, accrued), (1000., 0.));
    let (f, indenture) = b.redemption_basis(ex).unwrap();
    assert_eq!(f, 1000.);
    assert!(indenture > 0. && b.accrued_per_100(ex).unwrap() < 0.);
    let yc = FlatForwardCurve::new(e, 0.03);
    let a = DatedCallableBond::new(
        b.clone(),
        vec![right(e, r, Some(Price::Clean(101.)), None, State::Called)],
    )
    .unwrap();
    let coupon = b.cashflows()[0].amount;
    for (set, owns) in [(e, true), (ex, false)] {
        let p = a.price(market(set, 0.015, 81), &yc, 0.).unwrap();
        near(
            p.currency_npv,
            (1010. + if owns { coupon } else { 0. }) * (-0.03_f64 * 60. / 365.).exp(),
            2e-12,
        );
    }
    let mut k = right(e, r, Some(Price::Dirty(101.)), None, State::Called);
    k.coupon = Coupon::IncludedInPrice;
    // Ex-date already vested before redemption, irrespective of on-date coupon treatment.
    let p = DatedCallableBond::new(b.clone(), vec![k])
        .unwrap()
        .price(market(e, 0.015, 81), &yc, 0.)
        .unwrap();
    near(
        p.currency_npv,
        (1010. + coupon) * (-0.03_f64 * 60. / 365.).exp(),
        1e-12,
    );
    k.notice = e.add_days(-1);
    k.state = State::Open;
    assert!(matches!(
        DatedCallableBond::new(b, vec![k])
            .unwrap()
            .price(market(e, 0.015, 81), &yc, 0.),
        Err(DatedCallableBondError::UnresolvedNotice(_))
    ));
}
#[test]
fn competing_rights_and_curve_and_spread_risk_reprice_without_cached_state() {
    let e = eval();
    let set = e.add_days(2);
    let v = |r, s, vol| {
        book(3, 15, false)
            .price(market(set, vol, 401), &curve(r), s)
            .unwrap()
            .clean_per_100
    };
    let p0 = v(0., 0., 0.012);
    let p1 = v(0., 0.003, 0.012);
    // Independent Gaussian integral: conditional truncated exponential moments
    // at the second right, then optimal exercise across the first notice.
    near(p0, 101.38717552837973, 0.0002);
    near(p1, 100.43436990632124, 0.0002);
    let grid = book(3, 15, false)
        .price_with_mode(
            market(set, 0.012, 201),
            &curve(0.),
            0.003,
            ql_rates::CallableBondRollback::Grid,
        )
        .unwrap();
    near(grid.clean_per_100, 100.43436990632124, 0.001);

    let delayed = book::<f64>(3, 15, true)
        .price(market(set, 0.012, 401), &curve(0.), 0.003)
        .unwrap();
    near(delayed.clean_per_100, 100.56135271833192, 0.0004);

    assert!(p1 < p0);
    assert_eq!(p0, v(0., 0., 0.012));
    let ad = book::<Dual<3>>(3, 15, false)
        .price(
            market(set, Dual::variable(0.012, 2), 401),
            &curve(Dual::variable(0., 0)),
            Dual::variable(0.003, 1),
        )
        .unwrap()
        .clean_per_100;
    for (i, &risk) in ad.d.iter().enumerate() {
        let x = [0., 0.003, 0.012];
        let mut l = x;
        let mut u = x;
        let h = 1e-6;
        l[i] -= h;
        u[i] += h;
        near(
            risk,
            (v(u[0], u[1], u[2]) - v(l[0], l[1], l[2])) / (2. * h),
            2e-5 + 3e-7 * risk.abs(),
        );
    }
    let straight = book::<f64>(0, 0, false)
        .price(market(set, 0., 3), &curve(0.), 0.)
        .unwrap();
    let call = book::<f64>(1, 15, false)
        .price(market(set, 0., 3), &curve(0.), 0.)
        .unwrap();
    let put = book::<f64>(2, 15, false)
        .price(market(set, 0., 3), &curve(0.), 0.)
        .unwrap();
    assert!(
        call.currency_npv <= straight.currency_npv && put.currency_npv >= straight.currency_npv
    );
}
