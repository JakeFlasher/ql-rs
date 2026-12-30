mod common;

use common::near;
use ql_ad::{ArenaTape, Dual, Real, TapeScope, TapeVar};
use ql_curves::{
    DiscountCurve, FixingBasis, FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex,
    TodayFixing,
};
use ql_instruments::{
    IndexMarket, OvernightAveraging, OvernightConvention, OvernightCoupon, OvernightLocalBounds,
    OvernightLocalProjection,
};
use ql_rates::{
    OptionletError, OptionletModel, RfrMidpointError, RfrMidpointStrike as Strike,
    RfrMidpointValue, price_local_rfr_midpoint,
};
use ql_time::{Date, DayCounter as Dc};
use std::sync::Arc;
fn d(m: u8, n: u8) -> Date {
    Date::from_ymd(2024, m, n).unwrap()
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
fn lockout_live_midpoint_and_realized_anchor_are_supported() {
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
    let curve_live = FlatForwardCurve::new(d(6, 21), 0.04);
    let live = price_local_rfr_midpoint(
        &c,
        &IndexMarket {
            as_of: d(6, 21),
            policy: Default::default(),
            history: &h,
            forward: &curve_live,
            curve_clock: &Dc::Act360,
        },
        1e6,
        1.2,
        0.003,
        Strike::Cap(0.05),
        OptionletModel::Normal,
        d(6, 21),
        &Dc::Act365Fixed,
        |t, k| {
            // Unresolved observations run [2024-07-01, 2024-07-10] (locked out at Jul 9..10).
            near(t, 0.5 * (10.0 + 19.0) / 365.0, 1e-15);
            near(k, 0.05, 1e-15);
            Ok(0.012)
        },
    )
    .unwrap();
    assert!(live.naked_amount > 0.0);
    near(live.midpoint_time.unwrap(), 14.5 / 365.0, 1e-15);
    near(
        live.plain.amount - live.covered_amount,
        live.naked_amount,
        1e-10,
    );

    // Realized lockout anchor (as_of = 2024-07-09) remains exact without querying vol or curve.
    let curve_past = FlatForwardCurve::new(d(8, 1), 0.04);
    let known = price_local_rfr_midpoint(
        &c,
        &IndexMarket {
            as_of: d(7, 9),
            policy: Default::default(),
            history: &h,
            forward: &curve_past,
            curve_clock: &Dc::Act360,
        },
        1e6,
        1.2,
        0.003,
        Strike::Cap(0.05),
        OptionletModel::Normal,
        d(7, 9),
        &Dc::Act365Fixed,
        |_, _| panic!("no proxy vol"),
    )
    .unwrap();
    assert_eq!(known.midpoint_time, None);
    near(known.covered_amount, 858.53613989, 1e-7);

    // Incompatible coupon vs index day counter still returns UnsupportedWindow.
    let bad_dc_coupon = OvernightCoupon::resolve(
        idx.clone(),
        d(7, 1),
        d(7, 12),
        d(7, 12),
        Dc::Act365Fixed,
        OvernightConvention::default(),
    )
    .unwrap();
    let err = price_local_rfr_midpoint(
        &bad_dc_coupon,
        &IndexMarket {
            as_of: d(6, 21),
            policy: Default::default(),
            history: &h,
            forward: &curve_live,
            curve_clock: &Dc::Act360,
        },
        1e6,
        1.0,
        0.0,
        Strike::Cap(0.05),
        OptionletModel::Normal,
        d(6, 21),
        &Dc::Act365Fixed,
        |_, _| Ok(0.01),
    );
    assert!(matches!(err, Err(RfrMidpointError::UnsupportedWindow)));
}

#[test]
fn lookback_shift_lockout_late_fixing_zero_vol_parity_and_tape_rollback() {
    let idx = Arc::new(RateIndex::sofr());
    let empty = IndexFixings::empty(&idx);
    let now = d(6, 21);

    // 1. When weights coincide (Tue Jul 9 -> Fri Jul 12 with 1B lookback: every reset has 1-day
    //    weight on both interest and observation windows), lookback without shift and lookback
    //    with observation shift produce identical results at both vol = 0 and vol > 0.
    let lb_no_shift = OvernightCoupon::resolve(
        idx.clone(),
        d(7, 9),
        d(7, 12),
        d(7, 12),
        Dc::Act360,
        OvernightConvention {
            lookback_days: Some(1),
            observation_shift: false,
            ..Default::default()
        },
    )
    .unwrap();
    let lb_shifted = OvernightCoupon::resolve(
        idx.clone(),
        d(7, 9),
        d(7, 12),
        d(7, 12),
        Dc::Act360,
        OvernightConvention {
            lookback_days: Some(1),
            observation_shift: true,
            ..Default::default()
        },
    )
    .unwrap();
    let curve_flat = FlatForwardCurve::new(now, 0.055_f64);
    let mkt_flat = IndexMarket {
        as_of: now,
        history: &empty,
        policy: Default::default(),
        forward: &curve_flat,
        curve_clock: &Dc::Act360,
    };
    for &vol in &[0.0_f64, 0.015] {
        let v_no = price_local_rfr_midpoint(
            &lb_no_shift,
            &mkt_flat,
            1e6,
            1.0,
            0.002,
            Strike::Cap(0.05),
            OptionletModel::Normal,
            now,
            &Dc::Act365Fixed,
            |_, _| Ok(vol),
        )
        .unwrap();
        let v_sh = price_local_rfr_midpoint(
            &lb_shifted,
            &mkt_flat,
            1e6,
            1.0,
            0.002,
            Strike::Cap(0.05),
            OptionletModel::Normal,
            now,
            &Dc::Act365Fixed,
            |_, _| Ok(vol),
        )
        .unwrap();
        near(
            v_no.midpoint_time.unwrap(),
            v_sh.midpoint_time.unwrap(),
            1e-15,
        );
        near(v_no.covered_amount, v_sh.covered_amount, 1e-12);
        near(v_no.naked_amount, v_sh.naked_amount, 1e-12);
    }

    // 2. Across a weekend/holiday (Jul 1..Jul 12 with 2B lookback, where observation shift has
    //    compounding_fraction = 13/360 != accrual_fraction = 11/360), all three conventions
    //    (lookback no-shift, lookback with shift, lockout) price cleanly and match
    //    OvernightLocalBounds(DeterministicForwards) on a flat curve at zero vol.
    let convs = [
        OvernightConvention {
            lookback_days: Some(2),
            observation_shift: false,
            ..Default::default()
        },
        OvernightConvention {
            lookback_days: Some(2),
            observation_shift: true,
            ..Default::default()
        },
        OvernightConvention {
            lockout_days: 2,
            ..Default::default()
        },
        OvernightConvention {
            lookback_days: Some(2),
            observation_shift: true,
            lockout_days: 2,
            ..Default::default()
        },
    ];
    for conv in convs {
        let c = coupon(&idx, conv);
        // OTM cap (r = 0.055 < k = 0.07) at vol = 0 matches DeterministicForwards identically.
        let otm = price_local_rfr_midpoint(
            &c,
            &mkt_flat,
            1e6,
            1.0,
            0.002,
            Strike::Cap(0.07),
            OptionletModel::Normal,
            now,
            &Dc::Act365Fixed,
            |_, _| Ok(0.0),
        )
        .unwrap();
        let det_otm = c
            .local_bounded_value(
                &mkt_flat,
                1e6,
                1.0,
                0.002,
                OvernightLocalBounds::Cap(0.07),
                OvernightLocalProjection::DeterministicForwards,
            )
            .unwrap();
        near(otm.covered_amount, det_otm.bounded_amount, 1e-12);
        near(otm.naked_amount, 0.0, 1e-14);

        // ITM cap (r = 0.055 > k = 0.04) at vol = 0 matches DeterministicForwards closely
        // (differing only by O(r^2 * dt) continuous-vs-simple daily compounding on weekends).
        let itm = price_local_rfr_midpoint(
            &c,
            &mkt_flat,
            1e6,
            1.0,
            0.002,
            Strike::Cap(0.04),
            OptionletModel::Normal,
            now,
            &Dc::Act365Fixed,
            |_, _| Ok(0.0),
        )
        .unwrap();
        let det_itm = c
            .local_bounded_value(
                &mkt_flat,
                1e6,
                1.0,
                0.002,
                OvernightLocalBounds::Cap(0.04),
                OvernightLocalProjection::DeterministicForwards,
            )
            .unwrap();
        near(itm.covered_rate, det_itm.bounded_rate, 2e-5);
        near(itm.covered_amount, det_itm.bounded_amount, 0.35);

        // Positive vol strictly increases option value over zero vol.
        let live_vol = price_local_rfr_midpoint(
            &c,
            &mkt_flat,
            1e6,
            1.0,
            0.002,
            Strike::Cap(0.055),
            OptionletModel::Normal,
            now,
            &Dc::Act365Fixed,
            |_, _| Ok(0.012),
        )
        .unwrap();
        assert!(live_vol.naked_amount > 0.0 && live_vol.covered_amount < live_vol.plain.amount);
    }

    // 3. Late-published fixing under PublicationDate policy (Jul 5 publishes on Jul 8 == as_of
    //    but is not yet in history while Jul 1..3 are published).
    let pub_policy = FixingPolicy {
        basis: FixingBasis::PublicationDate,
        today: TodayFixing::UseIfKnown,
    };
    let partial_h = IndexFixings::try_new(
        &idx,
        vec![(d(7, 1), 0.03), (d(7, 2), 0.07), (d(7, 3), 0.03)],
    )
    .unwrap();
    let curve_jul5 = FlatForwardCurve::new(d(7, 5), 0.045_f64);
    let mkt_late = IndexMarket {
        as_of: d(7, 8),
        history: &partial_h,
        policy: pub_policy,
        forward: &curve_jul5,
        curve_clock: &Dc::Act360,
    };
    let std_coupon = coupon(&idx, OvernightConvention::default());
    let late_val = price_local_rfr_midpoint(
        &std_coupon,
        &mkt_late,
        1e6,
        1.0,
        0.0,
        Strike::Cap(0.05),
        OptionletModel::Normal,
        d(7, 8),
        &Dc::Act365Fixed,
        |t, _| {
            // Unresolved window [Jul 5, Jul 12] relative to vol_ref Jul 8: 0.5*(-3 + 4)/365 = 0.5/365.
            near(t, 0.5 / 365.0, 1e-15);
            Ok(0.012)
        },
    )
    .unwrap();
    assert!(late_val.covered_amount.is_finite() && late_val.naked_amount > 0.0);

    // Last-day unpublished fixing on maturity date (Jul 11 publishes on Jul 12 == as_of):
    // obs window [Jul 11, Jul 12] straddles vol_ref = Jul 12, giving mid = 0.0 (deterministic intrinsic).
    let almost_all_h = IndexFixings::try_new(
        &idx,
        vec![
            (d(7, 1), 0.03),
            (d(7, 2), 0.07),
            (d(7, 3), 0.03),
            (d(7, 5), 0.07),
            (d(7, 8), 0.03),
            (d(7, 9), 0.07),
            (d(7, 10), 0.03),
        ],
    )
    .unwrap();
    let curve_jul11 = FlatForwardCurve::new(d(7, 11), 0.06_f64);
    let mkt_last_late = IndexMarket {
        as_of: d(7, 12),
        history: &almost_all_h,
        policy: pub_policy,
        forward: &curve_jul11,
        curve_clock: &Dc::Act360,
    };
    let last_late = price_local_rfr_midpoint(
        &std_coupon,
        &mkt_last_late,
        1e6,
        1.0,
        0.0,
        Strike::Cap(0.05),
        OptionletModel::Normal,
        d(7, 12),
        &Dc::Act365Fixed,
        |_, _| panic!("mid == 0.0 should not query annual_vol"),
    )
    .unwrap();
    assert_eq!(last_late.midpoint_time, Some(0.0));
    let det_last_late = std_coupon
        .local_bounded_value(
            &mkt_last_late,
            1e6,
            1.0,
            0.0,
            OvernightLocalBounds::Cap(0.05),
            OvernightLocalProjection::DeterministicForwards,
        )
        .unwrap();
    near(last_late.covered_rate, det_last_late.bounded_rate, 1e-5);

    // Partially-fixed 5B lookback coupon (as_of = Jul 1 with Jun 24..28 realized, Jul 1..3 unfixed).
    let hist_jun = IndexFixings::try_new(
        &idx,
        [24, 25, 26, 27, 28]
            .into_iter()
            .enumerate()
            .map(|(i, day)| (d(6, day), if i % 2 == 0 { 0.03 } else { 0.07 }))
            .collect(),
    )
    .unwrap();
    let curve_jul1 = FlatForwardCurve::new(d(7, 1), 0.045_f64);
    let mkt_lb_partial = IndexMarket {
        as_of: d(7, 1),
        history: &hist_jun,
        policy: FixingPolicy {
            basis: FixingBasis::FixingDate,
            today: TodayFixing::Forecast,
        },
        forward: &curve_jul1,
        curve_clock: &Dc::Act360,
    };
    for obs_shift in [false, true] {
        let c_lb = coupon(
            &idx,
            OvernightConvention {
                lookback_days: Some(5),
                observation_shift: obs_shift,
                ..Default::default()
            },
        );
        let v_lb = price_local_rfr_midpoint(
            &c_lb,
            &mkt_lb_partial,
            1e6,
            1.0,
            0.0,
            Strike::Cap(0.05),
            OptionletModel::Normal,
            d(7, 1),
            &Dc::Act365Fixed,
            |t, _| {
                // Unresolved observations [Jul 1, Jul 5] -> mid = 2/365.
                near(t, 2.0 / 365.0, 1e-15);
                Ok(0.012)
            },
        )
        .unwrap();
        assert!(v_lb.covered_amount.is_finite() && v_lb.naked_amount > 0.0);
    }

    // 4. TapeScope::rollback_on_err leaks zero ArenaTape ops on error paths.
    let guard = TapeScope::guard();
    let r_tv = TapeScope::with_active(|t| t.input(0.045));
    let k_tv = TapeScope::with_active(|t| t.input(0.05));
    let g_tv = TapeScope::with_active(|t| t.input(1.0));
    let s_tv = TapeScope::with_active(|t| t.input(0.002));
    let curve_tv = FlatForwardCurve::new(now, r_tv);
    let mkt_tv = IndexMarket {
        as_of: now,
        history: &empty,
        policy: Default::default(),
        forward: &curve_tv,
        curve_clock: &Dc::Act360,
    };
    let len_before = TapeScope::with_active(|t| t.len());
    let err_neg_vol = price_local_rfr_midpoint(
        &std_coupon,
        &mkt_tv,
        1e6,
        g_tv,
        s_tv,
        Strike::Cap(k_tv),
        OptionletModel::Normal,
        now,
        &Dc::Act365Fixed,
        |_, _| Ok(TapeVar::from_f64(-0.10)),
    );
    assert!(matches!(
        err_neg_vol,
        Err(RfrMidpointError::Optionlet(OptionletError::InvalidInput))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let err_cb = price_local_rfr_midpoint(
        &std_coupon,
        &mkt_tv,
        1e6,
        g_tv,
        s_tv,
        Strike::Cap(k_tv),
        OptionletModel::Normal,
        now,
        &Dc::Act365Fixed,
        |_, _| Err(OptionletError::InvalidInput),
    );
    assert!(matches!(
        err_cb,
        Err(RfrMidpointError::Optionlet(OptionletError::InvalidInput))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    let mut tape: ArenaTape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn realized_daily_cap_and_its_risk_are_independent_of_the_external_spread() {
    let index = Arc::new(RateIndex::sofr());
    let first = d(7, 11);
    let at = d(7, 12);
    let c = OvernightCoupon::resolve(index.clone(), first, at, at, Dc::Act360, Default::default())
        .unwrap();
    let h = IndexFixings::try_new(&index, vec![(first, 0.09)]).unwrap();
    let f = FlatForwardCurve::new(at, Jet::zero());
    let m = IndexMarket {
        as_of: at,
        history: &h,
        policy: Default::default(),
        forward: &f,
        curve_clock: &Dc::Act360,
    };
    let value = |s| {
        price_local_rfr_midpoint(
            &c,
            &m,
            360.,
            Jet::from_value(-1.25),
            Jet::variable(s, 1),
            Strike::Cap(Jet::variable(0.03, 0)),
            OptionletModel::Normal,
            at,
            &Dc::Act360,
            |_, _| panic!("published"),
        )
        .unwrap()
    };
    let ordinary = value(0.);
    let large = value(1e15);
    near(ordinary.naked_amount.val, 0.075, 1e-16);
    assert_eq!(
        large.naked_amount.into_parts(),
        ordinary.naked_amount.into_parts()
    );
    assert_eq!(large.naked_amount.d, [-1.25, 0.]);
}
