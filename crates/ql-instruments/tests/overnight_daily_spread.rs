use ql_ad::{Dual2, Real};
use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex};
use ql_instruments::{
    DailySpreadAccrual, IndexMarket, OvernightAveraging, OvernightConvention, OvernightCoupon,
    OvernightCouponError as E,
};
use ql_time::{Date, DayCounter};
use std::sync::Arc;
fn d(n: i32) -> Date {
    Date::from_ymd(2024, 6, 3).unwrap().add_days(n)
} // Monday
fn close(x: f64, y: f64, e: f64) {
    assert!((x - y).abs() <= e, "{x:.17e} vs {y:.17e}, tol {e:e}");
}
fn rel(x: f64, y: f64, e: f64) {
    close(x, y, e * y.abs());
}
fn fixed<T: Real>(rates: &[f64], forward: T) -> DailySpreadAccrual<T> {
    let ix = Arc::new(RateIndex::estr());
    let mut at = d(0);
    let mut fix = vec![];
    for &r in rates {
        fix.push((at, r));
        at = ix
            .fixing_calendar()
            .try_adjust(at.add_days(1), ql_time::BusinessDayConvention::Following)
            .unwrap();
    }
    let h = IndexFixings::try_new(&ix, fix).unwrap();
    let curve = FlatForwardCurve::new(at, forward);
    let market = IndexMarket {
        as_of: at,
        history: &h,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    OvernightCoupon::resolve(
        ix,
        d(0),
        at,
        at,
        DayCounter::Act365Fixed,
        OvernightConvention {
            daily_spread: true,
            ..Default::default()
        },
    )
    .unwrap()
    .daily_spread_accrual(&market)
    .unwrap()
}
#[test]
fn three_daily_gross_factors_have_their_own_spread_jet_not_a_plain_annuity() {
    type J = Dual2<1>;
    let rates = [0.04, -0.01, 0.12];
    let s = 0.015;
    let c = fixed(&rates, J::from_value(0.));
    let (v, g, h) = c.cash_jet(J::new(s, 0)).unwrap();
    let w = 1. / 360.;
    let scale = 360. / 365.;
    let x = rates.map(|r| w * (r + s));
    let pair = x[0] * x[1] + x[0] * x[2] + x[1] * x[2];
    let sum = x.iter().sum::<f64>();
    let expected = scale * (sum + pair + x.iter().product::<f64>());
    let first = scale * w * (3. + 2. * sum + pair);
    let second = scale * w * w * (6. + 2. * sum);
    let third = 6. * scale * w * w * w;
    rel(c.value_at(s).unwrap(), expected, 8e-16);
    assert_eq!(c.value_at(s).unwrap(), v.val);
    for (got, want) in [
        (g.val, first),
        (h.val, second),
        (v.d1[0], first),
        (v.d2[0][0], second),
        (g.d2[0][0], third),
        (h.d1[0], third),
    ] {
        rel(got, want, 9e-16);
    }
    assert_eq!(h.d2[0][0], 0.);
    for shift in [-0.08, 0.0001, 1e-22] {
        let change = c.cash_change(J::new(s, 0), shift).unwrap();
        rel(
            change.val,
            shift * (first + 0.5 * shift * second + shift * shift * third / 6.),
            1e-15,
        );
        rel(change.d1[0], shift * (second + 0.5 * shift * third), 1e-15);
        rel(change.d2[0][0], shift * third, 1e-15);
    }
    assert_eq!(s + 1e-22, s);
    let remote = 0.51;
    let diff = c.cash_difference_at(s, remote).unwrap();
    close(
        diff,
        c.value_at(remote).unwrap() - c.value_at(s).unwrap(),
        9e-18,
    );
}

#[test]
fn cancellation_tiny_returns_and_true_positive_factor_boundaries() {
    let r = 1e-16;
    let equal = fixed(&[r, -r], 0.);
    let w = 1. / 360.;
    let expected = -(360. / 365.) * (r * w) * (r * w);
    // Each 1±r/360 rounds to one; even log1p(±r/360) sum to zero.
    rel(equal.value_at(0.).unwrap(), expected, 8e-16);
    assert_eq!(equal.cash_jet(0.).unwrap().0, equal.value_at(0.).unwrap());
    let one = fixed(&[1e308], 0.);
    let floor = one.lower_bound();
    assert_eq!(floor, (-1e308f64).next_down());
    assert_eq!(one.value_at(floor), Err(E::InvalidGrowth));
    assert_eq!(one.value_at(-1e308), Ok(0.));
    rel(
        one.cash_difference_at(-1e308, 1e308).unwrap(),
        2. * (1e308 / 365.),
        2e-15,
    );
    assert_eq!(one.cash_jet(1e308).unwrap().2, 0.);
    // Exact binary64 r=-360 and w=1/360: the first live positive
    // factor is 1.45648e−33, far below the precision of computing r*w first.
    let centered = fixed(&[-360.], 0.);
    let first = 1.3739009929736312e-14_f64;
    assert_eq!(centered.lower_bound(), first.next_down());
    assert!(centered.value_at(first).is_ok());
    let neg = fixed(&[-1000.], 0.);
    assert_eq!(neg.value_at(0.), Err(E::InvalidGrowth));
    assert!(neg.value_at(641.).unwrap() < 0.);
    assert!(neg.value_at(neg.lower_bound()).is_err());
    assert!(neg.value_at(neg.lower_bound().next_up()).is_ok());
    let tight = fixed(&[0.], Dual2::<1>::from_value(0.));
    let near = tight.lower_bound().next_up();
    let (a, b, h) = tight.cash_jet(Dual2::new(near, 0)).unwrap();
    rel(a.d1[0], 1. / 365., 1e-15);
    rel(b.val, 1. / 365., 1e-15);
    assert_eq!(h.val, 0.);
    assert_eq!(
        tight.cash_change(Dual2::new(near, 0), -0.01),
        Err(E::InvalidGrowth)
    );
    assert_eq!(one.cash_difference_at(f64::NAN, 0.), Err(E::InvalidValue));
}

#[test]
fn holiday_lockout_projection_preserves_held_and_forward_lanes() {
    type J = Dual2<1>;
    let ix = Arc::new(RateIndex::sofr());
    let start = Date::from_ymd(2024, 7, 4).unwrap();
    let end = Date::from_ymd(2024, 7, 21).unwrap();
    let at = Date::from_ymd(2024, 7, 8).unwrap();
    let hist = IndexFixings::try_new(
        &ix,
        (0..13)
            .map(|k| start.add_days(k - 8))
            .filter(|&v| v < at && ix.fixing_calendar().is_business_day(v))
            .map(|v| (v, 0.0441))
            .collect(),
    )
    .unwrap();
    let fc = FlatForwardCurve::new(at, J::new(0.0314, 0));
    let market = IndexMarket {
        as_of: at,
        history: &hist,
        forward: &fc,
        policy: FixingPolicy::default(),
        curve_clock: &DayCounter::Act365Fixed,
    };
    let coupon = OvernightCoupon::resolve(
        ix.clone(),
        start,
        end,
        end.add_days(3),
        DayCounter::Act365Fixed,
        OvernightConvention {
            daily_spread: true,
            lookback_days: Some(2),
            observation_shift: true,
            lockout_days: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let proj = coupon.daily_spread_accrual(&market).unwrap();
    let s = J::from_value(0.0055);
    let base = coupon.value(&market, 1., J::from_value(1.), s).unwrap();
    let (amount, _, _) = proj.cash_jet(s).unwrap();
    close(amount.val, base.amount.val, 2e-16);
    close(amount.d1[0], base.amount.d1[0], 2e-15);
    close(amount.d2[0][0], base.amount.d2[0][0], 3e-15);
    let change = proj.cash_change(s, 0.0001).unwrap();
    let bp = coupon
        .value(&market, 1., J::from_value(1.), s + 0.0001)
        .unwrap()
        .amount;
    close(change.val, bp.val - base.amount.val, 3e-16);
    close(change.d1[0], bp.d1[0] - base.amount.d1[0], 3e-16);
    assert_eq!(
        coupon.resets().last().unwrap().observation.fixing_date,
        coupon.resets()[coupon.resets().len() - 2]
            .observation
            .fixing_date
    );
    let missing = IndexFixings::empty(&ix);
    let m = IndexMarket {
        history: &missing,
        ..market
    };
    assert!(coupon.daily_spread_accrual(&m).is_err());
    let plain = OvernightCoupon::resolve(
        ix,
        start,
        end,
        end.add_days(3),
        DayCounter::Act360,
        OvernightConvention {
            averaging: OvernightAveraging::Arithmetic,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        plain.daily_spread_accrual(&m).unwrap_err(),
        E::InvalidConvention
    );
}

#[test]
fn scaled_prefix_products_return_to_finite_cash_and_risk() {
    // The true prefix product is 2^1152 before the last 48 factors bring
    // it back near one. Multiplying raw doubles poisons ordinary PV and Greeks.
    let ix = RateIndex::estr();
    let mut at = d(0);
    let (mut rates, mut w) = (vec![], vec![]);
    for j in 0..96 {
        let next = ix
            .fixing_calendar()
            .try_adjust(at.add_days(1), ql_time::BusinessDayConvention::Following)
            .unwrap();
        let weight = f64::from(next.days() - at.days()) / 360.;
        let factor = if j < 48 {
            2f64.powi(24)
        } else {
            2f64.powi(-24)
        };
        rates.push((factor - 1.) / weight);
        w.push(weight);
        at = next;
    }
    let base: Vec<f64> = rates
        .iter()
        .zip(&w)
        .map(|(&r, &w)| r.mul_add(w, 1.))
        .collect();
    let ratio: Vec<_> = base.iter().zip(&w).map(|(&x, &w)| w / x).collect();
    // Independent pairing of large and small factors has no runaway prefix.
    let p = base[..48]
        .iter()
        .zip(&base[48..])
        .map(|(a, b)| a * b)
        .product::<f64>();
    let (mut sum, mut pair) = (0., 0.);
    for x in ratio {
        pair += x * sum;
        sum += x;
    }
    let c = fixed(&rates, Dual2::<1>::from_value(0.));
    let (v, g, h) = c.cash_jet(Dual2::new(0., 0)).unwrap();
    let scale = 360. / 365.;
    close(v.val, scale * (p - 1.), 3e-14);
    rel(g.val, scale * p * sum, 2e-14);
    rel(v.d1[0], g.val, 2e-14);
    rel(v.d2[0][0], h.val, 2e-14);
    rel(h.val, 2. * scale * p * pair, 2e-14);
    rel(
        c.cash_change(Dual2::new(0., 0), 1e-22).unwrap().val,
        1e-22 * g.val,
        2e-14,
    );

    let one = fixed(&[1e308], 0.);
    rel(one.cash_change(0., -1e308).unwrap(), -1e308 / 365., 2e-15);
}

#[test]
fn individually_subnormal_daily_growths_do_not_erase_a_live_coupon() {
    let c = fixed(&[0.; 96], 0.);
    let ix = RateIndex::estr();
    let mut end = d(0);
    for _ in 0..96 {
        end = ix
            .fixing_calendar()
            .try_adjust(end.add_days(1), ql_time::BusinessDayConvention::Following)
            .unwrap();
    }
    let s = 1e-321;
    let v = s * (f64::from(end.days() - d(0).days()) / 365.);
    assert!(v > 0.);
    assert_eq!(c.value_at(s), Ok(v));
    assert_eq!(c.cash_jet(s).unwrap().0, v);
}

#[test]
fn the_weighted_two_reset_inverse_preserves_mixed_risk_at_zero() {
    use ql_instruments::implied_daily_spread;
    type J = Dual2<2>;
    // Cash(s)=k*(2*w*s+w²*s²); equation df*Cash(s)=target.
    // The target has a unit risk even when its value is exactly zero.
    let c = fixed(&[0., 0.], J::from_value(0.));
    let df = 0.973;
    let s = implied_daily_spread(&[(J::new(df, 1), c)], J::new(0., 0))
        .unwrap()
        .unwrap();
    let w = 1. / 360.;
    let k = (2. / 365.) / (2. / 360.);
    let p = 2. * k * w;
    let pp = 2. * k * w * w;
    assert_eq!(s.val, 0.);
    rel(s.d1[0], 1. / (df * p), 3e-15);
    assert_eq!(s.d1[1], 0.);
    rel(s.d2[0][0], -pp / (p * (df * p).powi(2)), 4e-15);
    rel(s.d2[0][1], -1. / (df * df * p), 4e-15);
    rel(s.d2[1][0], s.d2[0][1], 1e-15);
    assert_eq!(s.d2[1][1], 0.);
}

#[test]
fn strict_growth_roots_scale_and_omit_unidentified_or_unattainable_cases() {
    use ql_instruments::implied_daily_spread as solve;
    assert_eq!(solve::<f64>(&[], 0.), Ok(None));
    assert_eq!(solve::<f64>(&[], f64::NAN), Err(E::InvalidValue));
    let c = fixed(&[0.021, -0.014], 0.);
    for weight in [1e-300, 0.75, 1e280] {
        let target = weight * c.value_at(0.017).unwrap();
        close(
            solve(&[(weight, c.clone())], target).unwrap().unwrap(),
            0.017,
            2e-14,
        );
    }
    for w in [0., -1., f64::NAN, f64::INFINITY] {
        assert_eq!(solve(&[(w, c.clone())], 0.), Err(E::InvalidValue));
    }
    assert_eq!(solve(&[(1., fixed(&[1e308], 0.))], 0.), Ok(Some(-1e308)));
    let ill = fixed(&[-1000.], 0.);
    assert!(ill.lower_bound() > 0.);
    close(
        solve(&[(1., ill.clone())], 0.).unwrap().unwrap(),
        1000.,
        1e-13,
    );
    // All unit-gross factors have to be strictly positive; a zero gross
    // target isn't a root even when the smallest admissible cash rounds to it.
    assert_eq!(solve(&[(1., ill)], -(1. / 365.) / (1. / 360.)), Ok(None));
}

#[test]
fn overnight_daily_spread_cdi_and_ibor_tape_rollback_on_err_zero_leak() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_curves::SwapValuationDates;
    use ql_instruments::{
        DatedCdiSwap, IborCoupon, IborCouponConvention, OvernightLocalBounds,
        OvernightLocalProjection, SwapType, implied_daily_spread,
    };
    use ql_time::Period;

    let guard = TapeScope::guard();

    // 1. DailySpreadAccrual::cash_jet, cash_change, and implied_daily_spread (Err and Ok(None)).
    let fwd_tv = TapeScope::with_active(|t| t.input(0.03));
    let accrual = fixed(&[0.02, -0.01, -400.0], fwd_tv);
    let bad_s = TapeScope::with_active(|t| t.input(-10.0));
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(accrual.cash_jet(bad_s), Err(E::InvalidGrowth));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let ok_s = TapeScope::with_active(|t| t.input(50.0));
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(accrual.cash_change(ok_s, -100.0), Err(E::InvalidGrowth));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // implied_daily_spread returning Ok(None) after recording TapeVar ops must also roll back.
    let w_tv = TapeScope::with_active(|t| t.input(1.0));
    let ill = fixed(&[-1000.0], fwd_tv);
    let tgt_unattainable = TapeScope::with_active(|t| t.input(-(1.0 / 365.0) / (1.0 / 360.0)));
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        implied_daily_spread(&[(w_tv, ill)], tgt_unattainable),
        Ok(None)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2. OvernightCoupon::value_with_status, local_bounded_value, accrued_amount, daily_spread_accrual.
    let ix = Arc::new(RateIndex::estr());
    let start = d(0);
    let end = d(7);
    let cpn = OvernightCoupon::resolve(
        ix.clone(),
        start,
        end,
        end,
        DayCounter::Act365Fixed,
        OvernightConvention {
            daily_spread: true,
            ..Default::default()
        },
    )
    .unwrap();
    // Curve reference date sits in the middle of the coupon resets -> earlier resets succeed in
    // TapeVar, later reset fails or vice versa; use a curve with negative rate causing InvalidGrowth.
    let h_empty = IndexFixings::empty(&ix);
    let curve_ok = FlatForwardCurve::new(start, fwd_tv);
    let mkt = IndexMarket {
        as_of: start,
        history: &h_empty,
        policy: FixingPolicy::default(),
        forward: &curve_ok,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let bad_spread = TapeScope::with_active(|t| t.input(-1000.0));
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        cpn.value_with_status(&mkt, 1e6, TapeVar::from_f64(1.0), bad_spread),
        Err(E::InvalidGrowth)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    assert_eq!(
        cpn.accrued_amount(d(4), &mkt, 1e6, TapeVar::from_f64(1.0), bad_spread),
        Err(E::InvalidGrowth)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    let cpn_ext = OvernightCoupon::resolve(
        ix.clone(),
        start,
        end,
        end,
        DayCounter::Act365Fixed,
        OvernightConvention::default(),
    )
    .unwrap();
    let bounds = OvernightLocalBounds::Collar {
        floor: TapeScope::with_active(|t| t.input(0.01)),
        cap: TapeScope::with_active(|t| t.input(0.05)),
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        cpn_ext
            .local_bounded_value(
                &mkt,
                1e6,
                TapeVar::from_f64(1.0),
                TapeVar::from_f64(0.0),
                bounds,
                OvernightLocalProjection::KnownOnly,
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // daily_spread_accrual failing mid-loop when historical fixing is missing for a later past date.
    let mid_as_of = d(3);
    let h_partial = IndexFixings::try_new(&ix, vec![(d(0), 0.03)]).unwrap();
    let mkt_partial = IndexMarket {
        as_of: mid_as_of,
        history: &h_partial,
        policy: FixingPolicy::default(),
        forward: &curve_ok,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let before = TapeScope::with_active(|t| t.len());
    assert!(cpn.daily_spread_accrual(&mkt_partial).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 3. DatedCdiSwap::price failing mid-loop on missing historical fixing after recording df & lf ops.
    let cdi = Arc::new(RateIndex::cdi());
    let cdi_swap = DatedCdiSwap::new(SwapType::Payer, 1e6, start, d(14), d(14)).unwrap();
    let h_cdi = IndexFixings::try_new(&cdi, vec![(d(0), 0.105)]).unwrap();
    let curve_cdi = FlatForwardCurve::new(d(0), TapeScope::with_active(|t| t.input(0.105)));
    let mkt_cdi = IndexMarket {
        as_of: d(4),
        history: &h_cdi,
        policy: FixingPolicy::default(),
        forward: &curve_cdi,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let fixed_cdi = TapeScope::with_active(|t| t.input(0.10));
    let part_cdi = TapeScope::with_active(|t| t.input(1.0));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        cdi_swap
            .price(
                &mkt_cdi,
                &curve_cdi,
                &DayCounter::Act365Fixed,
                SwapValuationDates::at(d(4)),
                fixed_cdi,
                part_cdi,
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 4. IborCoupon::value_with_timing & accrued_amount_with_timing failing on overflow/non-finite.
    let ibor = Arc::new(RateIndex::euribor(Period::Months(3)).unwrap());
    let ibor_cpn = IborCoupon::resolve(
        ibor.clone(),
        d(10),
        d(100),
        d(100),
        DayCounter::Act360,
        None,
        IborCouponConvention::default(),
    )
    .unwrap();
    let h_ibor = IndexFixings::empty(&ibor);
    let mkt_ibor = IndexMarket {
        as_of: start,
        history: &h_ibor,
        policy: FixingPolicy::default(),
        forward: &curve_ok,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let huge_gearing = TapeScope::with_active(|t| t.input(1e308));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        ibor_cpn
            .value_with_timing(&mkt_ibor, 1e6, huge_gearing, TapeVar::from_f64(0.0), None)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        ibor_cpn
            .accrued_amount_with_timing(
                d(50),
                &mkt_ibor,
                1e6,
                huge_gearing,
                TapeVar::from_f64(0.0),
                None,
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}
