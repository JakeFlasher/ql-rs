use ql_ad::Dual;
use ql_curves::{
    DiscountCurve, FixingBasis, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex,
};
use ql_instruments::{
    OvernightAveraging, OvernightConvention, OvernightCoupon, OvernightCouponError,
    OvernightLocalBounds as Bounds,
    OvernightLocalProjection::{DeterministicForwards, KnownOnly},
    OvernightMarket,
};
use ql_time::{Date, DayCounter as Dc};
use std::sync::Arc;

fn d(m: u8, day: u8) -> Date {
    Date::from_ymd(2024, m, day).unwrap()
}
fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b}");
}
fn coupon(idx: &Arc<RateIndex>, conv: OvernightConvention) -> OvernightCoupon {
    OvernightCoupon::resolve(idx.clone(), d(7, 1), d(7, 12), d(7, 15), Dc::Act360, conv).unwrap()
}

#[test]
fn an_anchor_is_reused_with_each_interest_weight_after_it_is_published() {
    let index = Arc::new(RateIndex::sofr());
    let c = coupon(
        &index,
        OvernightConvention {
            lockout_days: 2,
            ..Default::default()
        },
    );
    let (anchor, pubdate) = (d(7, 9), d(7, 10));
    let print = IndexFixings::try_new(
        &index,
        [1, 2, 3, 5, 8, 9]
            .map(|day| (d(7, day), if day == 9 { 0.20 } else { 0.01 }))
            .to_vec(),
    )
    .unwrap();
    let inaccessible = FlatForwardCurve::new(d(8, 1), 0.04);
    let m = OvernightMarket {
        as_of: anchor,
        history: &print,
        forward: &inaccessible,
        policy: Default::default(),
        curve_clock: &Dc::Act360,
    };
    let px = |m: &OvernightMarket<'_, FlatForwardCurve>| {
        c.local_bounded_value(m, 1e6, 1.2, 0.003, Bounds::Cap(0.05), KnownOnly)
    };
    let x = px(&m).unwrap();
    assert!(x.all_known);
    assert_eq!(
        c.value_with_status(&m, 1e6, 1.2, 0.003).unwrap(),
        (x.plain, true)
    );
    near(x.bounded_amount, 858.53613989, 1e-7);
    let today = OvernightMarket {
        policy: FixingPolicy {
            basis: FixingBasis::PublicationDate,
            ..Default::default()
        },
        ..m
    };
    assert_eq!(
        px(&today),
        Err(OvernightCouponError::UnresolvedLocalReset(anchor))
    );
    let published = OvernightMarket {
        as_of: pubdate,
        ..today
    };
    assert_eq!(px(&published).unwrap(), x);
    // A missing mandatory past print is not a forecastable future reset.
    let empty = IndexFixings::empty(&index);
    assert!(matches!(
        px(&OvernightMarket {
            history: &empty,
            ..published
        }),
        Err(OvernightCouponError::Index(_))
    ));
}

#[test]
fn deterministic_nonflat_forwards_and_daily_spreads_are_clipped_jointly() {
    let idx = Arc::new(RateIndex::sofr());
    let h = IndexFixings::empty(&idx);
    let now = d(6, 21);
    let mut df = 1.;
    let mut dfs = vec![];
    let mut ts = vec![];
    for (w, rate) in [now, d(7, 3), d(7, 8), d(7, 22)]
        .windows(2)
        .zip([0.01, 0.12, 0.01])
    {
        df *= (-rate * f64::from(w[1] - w[0]) / 360.).exp();
        dfs.push(df);
        ts.push(f64::from(w[1] - now) / 360.);
    }
    let yc = DiscountCurve::new(now, ts, dfs);
    let m = OvernightMarket {
        as_of: now,
        policy: Default::default(),
        forward: &yc,
        history: &h,
        curve_clock: &Dc::Act360,
    };
    // C++ direct products of the dated deposits; its zero-vol local midpoint
    // proxy gives 1926.46 and 1528.87 respectively instead of the caps below.
    for (inside, g, s, cap, collar) in [
        (false, 1.2, 0.003, 1125.29448010, 1525.68072572),
        (true, 1., 0.015, 1111.59096409, 1195.01171588),
    ] {
        let c = coupon(
            &idx,
            OvernightConvention {
                daily_spread: inside,
                ..Default::default()
            },
        );
        let (raw, known) = c.value_with_status(&m, 1e6, g, s).unwrap();
        assert!(!known);
        let pv = |bounds| {
            c.local_bounded_value(&m, 1e6, g, s, bounds, DeterministicForwards)
                .unwrap()
        };
        let caplet = pv(Bounds::Cap(0.05));
        assert!(!caplet.all_known);
        near(raw.amount, caplet.plain.amount, 1e-8);
        near(caplet.bounded_amount, cap, 1e-7);
        let both = pv(Bounds::Collar {
            floor: 0.03,
            cap: 0.05,
        });
        near(both.bounded_amount, collar, 1e-7);
        let additive = caplet.bounded_amount + pv(Bounds::Floor(0.03)).bounded_amount - raw.amount;
        assert!((additive - both.bounded_amount).abs() > 0.01);
        assert!(
            c.local_bounded_value(
                &m,
                1.,
                g,
                s,
                Bounds::Collar {
                    floor: 0.051,
                    cap: 0.05
                },
                DeterministicForwards
            )
            .is_err()
        );
        assert_eq!(
            c.local_bounded_value(&m, 1., g, s, Bounds::Cap(-400.), DeterministicForwards),
            Err(OvernightCouponError::InvalidGrowth)
        );
    }
}

#[test]
fn realized_arithmetic_clips_reset_units_then_applies_signed_gearing_and_accrual() {
    let idx = Arc::new(RateIndex::sofr());
    // The five-day computation strip pays against a longer future accrual.
    let c = OvernightCoupon::resolve_with_periods(
        idx.clone(),
        d(7, 8),
        d(7, 22),
        d(7, 24),
        Dc::Act365Fixed,
        OvernightConvention {
            averaging: OvernightAveraging::Arithmetic,
            ..Default::default()
        },
        None,
        Some((d(7, 1), d(7, 6))),
    )
    .unwrap();
    let h = IndexFixings::try_new(
        &idx,
        [(1, 0.01), (2, 0.06), (3, 0.08), (5, 0.01)]
            .map(|(day, r)| (d(7, day), r))
            .to_vec(),
    )
    .unwrap();
    type J = Dual<2>;
    let k = J::variable(0.05, 0);
    let s = J::variable(0.003, 1);
    let f = FlatForwardCurve::new(d(8, 1), J::from_value(0.3));
    let m = OvernightMarket {
        as_of: d(7, 8),
        policy: Default::default(),
        history: &h,
        forward: &f,
        curve_clock: &Dc::Act360,
    };
    let x = c
        .local_bounded_value(
            &m,
            1e6,
            J::from_value(-1.2),
            s,
            Bounds::Collar {
                floor: J::from_value(0.03),
                cap: k,
            },
            KnownOnly,
        )
        .unwrap();
    let avg = (2. * 0.03 + 3. * 0.05) / 5.;
    let nominal_accrual = 1e6 * 14. / 365.;
    assert!(x.all_known);
    near(x.bounded_rate.val, -1.2 * avg + 0.003, 1e-14);
    near(
        x.bounded_amount.val,
        nominal_accrual * (-1.2 * avg + 0.003),
        1e-10,
    );
    near(
        x.bounded_amount.d[0],
        nominal_accrual * (-1.2 * 3. / 5.),
        1e-9,
    );
    near(x.bounded_amount.d[1], nominal_accrual, 1e-9);
}
