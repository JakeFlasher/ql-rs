use ql_ad::Dual;
use ql_curves::{DiscountCurve, FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::{IndexMarket, OvernightAveraging, OvernightConvention, OvernightCoupon};
use ql_rates::{
    OptionletModel, RfrMidpointError, RfrMidpointStrike as Strike, RfrMidpointValue,
    price_local_rfr_midpoint,
};
use ql_time::{Date, DayCounter as Dc};
use std::sync::Arc;
fn d(m: u8, n: u8) -> Date {
    Date::from_ymd(2024, m, n).unwrap()
}
fn near(a: f64, b: f64, e: f64) {
    assert!((a - b).abs() <= e, "{a} vs {b}");
}
fn coupon(idx: &Arc<RateIndex>, conv: OvernightConvention) -> OvernightCoupon {
    OvernightCoupon::resolve(idx.clone(), d(7, 1), d(7, 12), d(7, 12), Dc::Act360, conv).unwrap()
}
type Jet = Dual<2>;
fn grid(now: Date, comp: bool, norm: bool, mult: f64, call: bool, g: f64) -> RfrMidpointValue<Jet> {
    let idx = Arc::new(RateIndex::sofr());
    let c = coupon(
        &idx,
        OvernightConvention {
            averaging: if comp {
                OvernightAveraging::Compounded
            } else {
                OvernightAveraging::Arithmetic
            },
            ..Default::default()
        },
    );
    let print = IndexFixings::try_new(
        &idx,
        [1, 2, 3, 5, 8, 9, 10, 11]
            .into_iter()
            .enumerate()
            .filter_map(|(i, j)| {
                (d(7, j) < now).then_some((d(7, j), if i % 2 == 0 { 0.01 } else { 0.09 }))
            })
            .collect(),
    )
    .unwrap();
    let j = Jet::from_value;
    let curve = FlatForwardCurve::new(now, Jet::variable(0.045, 1));
    let m = IndexMarket {
        as_of: now,
        history: &print,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &Dc::Act360,
    };
    let k = if call { 0.05 } else { 0.03 };
    let expiry = if now < d(7, 1) {
        15.5 / 365.
    } else {
        2. / 365.
    };
    let model = if norm {
        OptionletModel::Normal
    } else {
        OptionletModel::ShiftedLognormal { shift: j(0.02) }
    };
    price_local_rfr_midpoint(
        &c,
        &m,
        1e6,
        j(g),
        j(0.002),
        if call {
            Strike::Cap(j(k))
        } else {
            Strike::Floor(j(k))
        },
        model,
        now,
        &Dc::Act365Fixed,
        |t, strike| {
            assert!(now <= d(7, 8));
            near(t, expiry, 1e-15);
            assert_eq!(strike.val, k);
            Ok(Jet::variable(
                if norm { 0.012 * mult } else { 0.25 * mult },
                0,
            ))
        },
    )
    .unwrap()
}
#[test]
fn one_sided_midpoint_and_vega_match_compiled_cpp() {
    for (now, comp, covered) in [
        (d(6, 21), true, 1711.5193380491164),
        (d(7, 8), true, 1428.438170738255),
        (d(7, 15), true, 1228.2028556404691),
        (d(7, 8), false, 1427.8152793220647),
    ] {
        let v = grid(now, comp, true, 1., true, 1.2);
        near(v.covered_amount.val, covered, 1e-7);
        if now < d(7, 1) {
            near(
                v.naked_amount.d[0],
                (0.731367721584794 - 0.7219877754317777) / 0.000024,
                0.005,
            );
            assert!(v.naked_amount.d[1] > 0.);
        } else if now > d(7, 12) {
            assert_eq!(v.midpoint_time, None);
            assert_eq!(v.covered_amount.d, [0.; 2]);
        }
        // Long local cap remains positive even when it raises the negative-geared covered coupon.
        let neg = grid(now, comp, true, 1., true, -1.2);
        near(neg.naked_amount.val, v.naked_amount.val, 1e-8);
        near(
            neg.covered_amount.val - neg.plain.amount.val,
            neg.naked_amount.val,
            1e-8,
        );
    }
    near(
        grid(d(6, 21), true, false, 1., false, 1.2).naked_amount.val,
        3.4921397756540153e-6,
        1e-8,
    );
}
#[test]
fn zero_vol_midpoint_on_a_nonflat_curve_is_not_pathwise_daily_clipping() {
    let idx = Arc::new(RateIndex::sofr());
    let c = coupon(
        &idx,
        OvernightConvention {
            daily_spread: true,
            ..Default::default()
        },
    );
    let now = d(6, 21);
    let mut df = 1.;
    let mut ts = vec![];
    let mut dfs = vec![];
    for (w, r) in [now, d(7, 3), d(7, 8), d(7, 22)]
        .windows(2)
        .zip([0.01, 0.12, 0.01])
    {
        df *= (-r * f64::from(w[1] - w[0]) / 360.).exp();
        dfs.push(df);
        ts.push(f64::from(w[1] - now) / 360.);
    }
    let curve = DiscountCurve::new(now, ts, dfs);
    let h = IndexFixings::empty(&idx);
    let m = IndexMarket {
        as_of: now,
        history: &h,
        policy: Default::default(),
        forward: &curve,
        curve_clock: &Dc::Act360,
    };
    let p = |gear| {
        price_local_rfr_midpoint(
            &c,
            &m,
            1e6,
            gear,
            0.015,
            Strike::Cap(0.05),
            OptionletModel::Normal,
            now,
            &Dc::Act365Fixed,
            |_, k| {
                near(k, 0.035, 1e-15);
                Ok(0.)
            },
        )
    };
    let v = p(1.).unwrap();
    near(v.covered_amount, 1528.87404824, 1e-7);
    near(v.plain.amount, 2294.09018353, 1e-7);
    let exact = c
        .local_bounded_value(
            &m,
            1e6,
            1.,
            0.015,
            ql_instruments::OvernightLocalBounds::Cap(0.05),
            ql_instruments::OvernightLocalProjection::DeterministicForwards,
        )
        .unwrap();
    near(exact.bounded_amount, 1111.59096409, 1e-7);
    assert!(matches!(p(-1.), Err(RfrMidpointError::InvalidGearing)));
}

#[test]
fn misaligned_future_lockout_is_unsupported_but_its_realized_anchor_is_exact() {
    let idx = Arc::new(RateIndex::sofr());
    let c = coupon(
        &idx,
        OvernightConvention {
            lockout_days: 2,
            ..Default::default()
        },
    );
    let h = IndexFixings::try_new(
        &idx,
        [1, 2, 3, 5, 8, 9]
            .map(|j| (d(7, j), if j == 9 { 0.20 } else { 0.01 }))
            .to_vec(),
    )
    .unwrap();
    let curve = FlatForwardCurve::new(d(8, 1), 0.04);
    let price = |now| {
        price_local_rfr_midpoint(
            &c,
            &IndexMarket {
                as_of: now,
                policy: Default::default(),
                history: &h,
                forward: &curve,
                curve_clock: &Dc::Act360,
            },
            1e6,
            1.2,
            0.003,
            Strike::Cap(0.05),
            OptionletModel::Normal,
            now,
            &Dc::Act365Fixed,
            |_, _| panic!("no proxy vol"),
        )
    };
    assert!(matches!(
        price(d(6, 21)),
        Err(RfrMidpointError::UnsupportedWindow)
    ));
    let known = price(d(7, 9)).unwrap();
    assert_eq!(known.midpoint_time, None);
    near(known.covered_amount, 858.53613989, 1e-7);
}
