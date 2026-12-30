use ql_ad::{Dual, Real};
use ql_curves::{
    FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, RateIndexError, TodayFixing,
    YieldTermStructure,
};
use ql_instruments::{
    OvernightAveraging, OvernightConvention, OvernightCoupon, OvernightCouponError, OvernightMarket,
};
use ql_time::{Date, DayCounter, Period};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
fn date(n: i32) -> Date {
    Date::from_ymd(n / 10000, ((n / 100) % 100) as u8, (n % 100) as u8).unwrap()
}
fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a:.15} vs {b:.15}");
}
fn history(
    idx: &RateIndex,
    today: Date,
    bump: f64,
    include_today: bool,
    skip: Option<Date>,
) -> IndexFixings {
    let start = date(20240610);
    let end = if include_today {
        today.add_days(1)
    } else {
        today
    };
    let values = (start.days()..end.days())
        .map(Date::from_days)
        .filter(|&d| idx.fixing_calendar().is_business_day(d) && skip != Some(d))
        .map(|d| (d, 0.015 + 0.0025 * ((d - start) % 10) as f64 + bump))
        .collect();
    IndexFixings::try_new(idx, values).unwrap()
}
fn coupon(index: Arc<RateIndex>, c: OvernightConvention) -> OvernightCoupon {
    OvernightCoupon::resolve(
        index,
        date(20240701),
        date(20240712),
        date(20240716),
        DayCounter::Act360,
        c,
    )
    .unwrap()
}

#[test]
fn sofr_history_projection_and_accrual_match_cpp() {
    // deb55dc OvernightIndexedCoupon: Jul 4 holiday, ACT/360 at both curves.
    let idx = Arc::new(RateIndex::sofr());
    let c = OvernightConvention::default();
    let cases = [
        (
            c,
            [1437.056857028373, 1019.866966130145, 811.343403269537],
            497.2904649742322,
        ),
        (
            OvernightConvention {
                lookback_days: Some(2),
                ..c
            },
            [1437.033400316023, 901.7097098116705, 853.0487599792018],
            490.3522430088297,
        ),
        (
            OvernightConvention {
                lookback_days: Some(2),
                observation_shift: true,
                ..c
            },
            [1437.228904000256, 984.0863031250257, 942.9013604225307],
            606.0988100230893,
        ),
        (
            OvernightConvention {
                lockout_days: 2,
                ..c
            },
            [1437.056857028595, 1019.866966130367, 929.4856939046518],
            497.2904649742322,
        ),
        (
            OvernightConvention {
                daily_spread: true,
                ..c
            },
            [1437.129307397811, 1019.918560172917, 811.3834139655829],
            497.3030278840884,
        ),
        (
            OvernightConvention {
                averaging: OvernightAveraging::Arithmetic,
                ..c
            },
            [1436.259561958408, 1019.47569574638, 811.1111111111111],
            497.2222222222222,
        ),
    ];
    for (conv, amt, partial) in cases {
        let coupon = coupon(idx.clone(), conv);
        for (i, d) in [20240621, 20240708, 20240715].into_iter().enumerate() {
            let as_of = date(d);
            let history = history(&idx, as_of, 0., false, None);
            let curve = FlatForwardCurve::new(as_of, 0.045);
            let m = OvernightMarket {
                as_of,
                history: &history,
                forward: &curve,
                curve_clock: &DayCounter::Act360,
                policy: FixingPolicy::default(),
            };
            let v = coupon.value(&m, 1e6, 1., 0.002).unwrap();
            close(v.amount, amt[i], 2e-8);
            close(v.rate, v.amount / (1e6 * 11. / 360.), 1e-15);
            close(
                coupon.accrued_amount(as_of, &m, 1e6, 1., 0.002).unwrap(),
                [0., partial, amt[2]][i],
                2e-8,
            );
        }
    }
    let shifted = coupon(
        idx.clone(),
        OvernightConvention {
            lookback_days: Some(2),
            observation_shift: true,
            ..c
        },
    );
    assert_eq!(
        shifted
            .resets()
            .iter()
            .map(|p| p.weight_end - p.weight_start)
            .collect::<Vec<_>>(),
        [1, 3, 1, 1, 2, 3, 1, 1]
    );
    let locked = coupon(
        idx,
        OvernightConvention {
            lockout_days: 2,
            ..c
        },
    );
    assert_eq!(locked.latest_observation_maturity(), date(20240710));
    assert_eq!(
        locked.resets()[5].observation,
        locked.resets()[7].observation
    );
}

#[test]
fn missing_today_and_history_are_not_interchangeable() {
    let idx = Arc::new(RateIndex::sofr());
    let c = coupon(idx.clone(), Default::default());
    let t = date(20240708);
    let curve = FlatForwardCurve::new(t, 0.045);
    let pv = |history: &IndexFixings, today| {
        c.value(
            &OvernightMarket {
                as_of: t,
                forward: &curve,
                curve_clock: &DayCounter::Act360,
                history,
                policy: FixingPolicy {
                    today,
                    ..Default::default()
                },
            },
            1e6,
            1.,
            0.002,
        )
        .map(|v| v.amount)
    };
    let empty = IndexFixings::empty(&idx);
    assert!(
        matches!(pv(&empty,TodayFixing::Forecast),Err(OvernightCouponError::Index(RateIndexError::MissingFixing(d))) if d==date(20240701))
    );
    let no_today = history(&idx, t, 0., false, None);
    let avail = history(&idx, t, 0., true, None);
    assert!(
        matches!(pv(&no_today,TodayFixing::Require),Err(OvernightCouponError::Index(RateIndexError::MissingFixing(d))) if d==t)
    );
    close(
        pv(&avail, TodayFixing::Require).unwrap(),
        992.0582122405091,
        2e-8,
    );
    close(
        pv(&avail, TodayFixing::Forecast).unwrap(),
        1019.866966130145,
        2e-8,
    );
    close(
        pv(
            &history(&idx, t, 0.01, false, None),
            TodayFixing::UseIfKnown,
        )
        .unwrap(),
        1214.482004451111,
        2e-8,
    );
    assert!(
        pv(
            &history(&idx, t, 0., true, Some(date(20240703))),
            TodayFixing::UseIfKnown
        )
        .is_err()
    );
}

struct CountingCurve(Date, AtomicUsize);
impl YieldTermStructure<f64> for CountingCurve {
    fn reference_date(&self) -> Date {
        self.0
    }
    fn discount_factor(&self, t: f64) -> f64 {
        self.1.fetch_add(1, Ordering::Relaxed);
        (-0.045 * t).exp()
    }
    fn zero_rate(&self, _: f64) -> f64 {
        0.045
    }
    fn instantaneous_forward(&self, _: f64) -> f64 {
        0.045
    }
}
#[test]
fn telescope_aligned_future_dates_but_not_daily_spread_or_arithmetic() {
    let ix = Arc::new(RateIndex::sofr());
    let d = date(20240621);
    let h = IndexFixings::empty(&ix);
    let f = CountingCurve(d, AtomicUsize::new(0));
    let market = OvernightMarket {
        as_of: d,
        history: &h,
        forward: &f,
        curve_clock: &DayCounter::Act360,
        policy: Default::default(),
    };
    let default = OvernightConvention::default();
    for (conv, expected, min, max) in [
        (
            default,
            (0.045_f64 * 74. / 360.).exp_m1() * 1e6 + 0.002 * 74. / 360. * 1e6,
            2,
            2,
        ),
        (
            OvernightConvention {
                lockout_days: 2,
                ..default
            },
            9704.024575569265,
            4,
            4,
        ),
        (
            OvernightConvention {
                daily_spread: true,
                lockout_days: 2,
                ..default
            },
            9707.828534681883,
            100,
            104,
        ),
        (
            OvernightConvention {
                averaging: OvernightAveraging::Arithmetic,
                ..default
            },
            9662.220602007581,
            104,
            104,
        ),
    ] {
        let c = OvernightCoupon::resolve(
            ix.clone(),
            date(20240701),
            date(20240913),
            date(20240917),
            DayCounter::Act360,
            conv,
        )
        .unwrap();
        f.1.store(0, Ordering::Relaxed);
        close(
            c.value(&market, 1e6, 1., 0.002).unwrap().amount,
            expected,
            2e-8,
        );
        let num = f.1.load(Ordering::Relaxed);
        assert!(
            (min..=max).contains(&num),
            "{num} curve lookups, expected [{min},{max}]"
        );
    }
    // Through July 4 only one of two calendar days on the July 3 fixing
    // accrues. The C++ arithmetic projected path instead includes both days.
    let a = coupon(
        ix.clone(),
        OvernightConvention {
            averaging: OvernightAveraging::Arithmetic,
            ..default
        },
    );
    close(
        a.accrued_amount(date(20240704), &market, 1e6, 1., 0.)
            .unwrap(),
        375.0312519532617,
        5e-9,
    );
    let c = coupon(ix, default);
    close(
        c.accrued_amount(date(20240704), &market, 1e6, 1., 0.)
            .unwrap(),
        375.0781367202194,
        5e-9,
    );
}

#[test]
fn daily_spread_and_forward_greeks_on_different_clocks() {
    let idx = Arc::new(RateIndex::sofr());
    let d = date(20240708);
    let h = history(&idx, d, 0., false, None);
    let c = coupon(
        idx,
        OvernightConvention {
            daily_spread: true,
            observation_shift: true,
            lookback_days: Some(2),
            ..Default::default()
        },
    );
    let price = |rate: f64, spread: f64| {
        let curve = FlatForwardCurve::new(d, rate);
        let m = OvernightMarket {
            as_of: d,
            history: &h,
            forward: &curve,
            curve_clock: &DayCounter::Act365Fixed,
            policy: Default::default(),
        };
        c.value(&m, 1e6, 1.4, spread).unwrap().amount
    };
    let curve = FlatForwardCurve::new(d, Dual::<2>::variable(0.045, 0));
    let m = OvernightMarket {
        as_of: d,
        history: &h,
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
        policy: Default::default(),
    };
    let y = c
        .value(&m, 1e6, Dual::one() * 1.4, Dual::variable(0., 1))
        .unwrap();
    let bump = 1e-5;
    close(
        y.amount.d[0],
        (price(0.045 + bump, 0.) - price(0.045 - bump, 0.)) / (2. * bump),
        1e-5,
    );
    close(
        y.amount.d[1],
        (price(0.045, bump) - price(0.045, -bump)) / (2. * bump),
        1e-5,
    );
    close(y.amount.val, price(0.045, 0.), 1e-10);
}

#[test]
fn holiday_computation_boundary_and_invalid_contracts() {
    let idx = Arc::new(RateIndex::sofr());
    let conv = OvernightConvention::default();
    let accrual_start = date(20250421);
    let accrual_end = date(20260421);
    let today = date(20250416);
    let c = OvernightCoupon::resolve_with_periods(
        idx.clone(),
        accrual_start,
        accrual_end,
        accrual_end,
        DayCounter::Act360,
        conv,
        None,
        Some((date(20250418), date(20260420))),
    )
    .unwrap();
    let h = IndexFixings::empty(&idx);
    let curve = FlatForwardCurve::new(today, 0.04);
    let m = OvernightMarket {
        as_of: today,
        history: &h,
        forward: &curve,
        curve_clock: &DayCounter::Act360,
        policy: Default::default(),
    };
    let daily = (0.04_f64 / 360.).exp_m1();
    let four = (0.04_f64 * 4. / 360.).exp_m1();
    let expected = ((1. + four * 0.75) * (1. + daily) - 1.) / 4. * 1e7;
    close(
        c.accrued_amount(date(20250422), &m, 1e7, 1., 0.).unwrap(),
        expected,
        1e-8,
    );
    assert_eq!(c.resets()[0].observation.fixing_date, date(20250417));
    assert!(
        OvernightCoupon::resolve(
            idx.clone(),
            accrual_start,
            accrual_end,
            accrual_start,
            DayCounter::Act360,
            conv
        )
        .is_err()
    );
    assert!(
        OvernightCoupon::resolve(
            idx.clone(),
            accrual_start,
            accrual_end,
            accrual_end,
            DayCounter::Act360,
            OvernightConvention {
                averaging: OvernightAveraging::Arithmetic,
                lockout_days: 2,
                ..conv
            }
        )
        .is_err()
    );
    let h = history(&idx, date(20240715), -1000., false, None);
    let con = coupon(idx, conv);
    let m = OvernightMarket {
        as_of: date(20240715),
        history: &h,
        ..m
    };
    assert_eq!(
        con.value(&m, 1000., 1., 0.),
        Err(OvernightCouponError::InvalidGrowth)
    );
}

#[test]
fn published_fixing_can_bridge_to_spot_dated_forward_curve() {
    use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex};
    use ql_instruments::{OvernightConvention, OvernightCoupon, OvernightMarket};
    use ql_time::{Date, DayCounter};
    use std::sync::Arc;
    let idx = Arc::new(RateIndex::sofr());
    let asof = Date::from_ymd(2024, 6, 18).unwrap();
    let origin = Date::from_ymd(2024, 6, 20).unwrap();
    let end = origin.add_days(1);
    let c = OvernightCoupon::resolve(
        idx.clone(),
        asof,
        end,
        end,
        DayCounter::Act360,
        OvernightConvention::default(),
    )
    .unwrap();
    let old = IndexFixings::try_new(&idx, vec![(asof, 0.03)]).unwrap();
    let curve = FlatForwardCurve::new(origin, 0.04);
    let m = OvernightMarket {
        as_of: asof,
        history: &old,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let actual = c.value(&m, 1., 1., 0.).unwrap().amount;
    let expected = (0.03_f64 * 2. / 360.).ln_1p() + 0.04 / 365.;
    assert!((actual - expected.exp_m1()).abs() < 2e-15);
    let empty = IndexFixings::empty(&idx);
    assert!(
        c.value(
            &OvernightMarket {
                history: &empty,
                ..m
            },
            1.,
            1.,
            0.
        )
        .is_err()
    );
}

#[test]
fn arithmetic_in_advance_uses_computation_weights_then_contractual_accrual() {
    let idx = Arc::new(RateIndex::sofr());
    let (start, end) = (date(20240701), date(20240731));
    let dc = DayCounter::Act360;
    let forward = FlatForwardCurve::new(end, 0.04);
    let obs = [20240617, 20240618, 20240620, 20240621].map(date);
    // The June 19 holiday and the weekend give weights 1, 2, 1, 3 days.
    for rates in [[0.03; 4], [0.02, 0.04, 0.025, 0.035]] {
        let h = IndexFixings::try_new(&idx, obs.into_iter().zip(rates).collect()).unwrap();
        let m = OvernightMarket {
            as_of: end,
            history: &h,
            policy: Default::default(),
            forward: &forward,
            curve_clock: &dc,
        };
        let c = OvernightCoupon::resolve_with_periods(
            idx.clone(),
            start,
            end,
            end,
            dc.clone(),
            OvernightConvention {
                averaging: OvernightAveraging::Arithmetic,
                ..Default::default()
            },
            None,
            Some((date(20240617), date(20240624))),
        )
        .unwrap();
        let avg = (rates[0] + 2. * rates[1] + rates[2] + 3. * rates[3]) / 7.;
        close(c.value(&m, 1e6, 1., 0.).unwrap().rate, avg, 1e-15);
        for days in [1, 15, 30] {
            close(
                c.accrued_amount(start.add_days(days), &m, 1e6, 1., 0.)
                    .unwrap(),
                1e6 * avg * f64::from(days) / 360.,
                1e-10,
            );
        }
    }
    // With an overlapping window the query ends inside the July 3–5 deposit.
    // Only one day of its fixing enters both the arithmetic sum and its divisor.
    let entries = [
        (20240628, 0.02),
        (20240701, 0.04),
        (20240702, 0.04),
        (20240703, 0.06),
        (20240705, 0.04),
    ];
    let h = IndexFixings::try_new(&idx, entries.map(|(i, r)| (date(i), r)).to_vec()).unwrap();
    let m = OvernightMarket {
        as_of: end,
        history: &h,
        policy: Default::default(),
        forward: &forward,
        curve_clock: &dc,
    };
    let c = OvernightCoupon::resolve_with_periods(
        idx,
        start,
        end,
        end,
        dc.clone(),
        OvernightConvention {
            averaging: OvernightAveraging::Arithmetic,
            ..Default::default()
        },
        None,
        Some((date(20240628), date(20240708))),
    )
    .unwrap();
    let partial_mean = (3. * 0.02 + 0.04 + 0.04 + 0.06) / 6.;
    close(
        c.accrued_amount(date(20240704), &m, 1e6, 1., 0.).unwrap(),
        1e6 * partial_mean * 3. / 360.,
        1e-10,
    );
}

#[test]
fn a_zero_partial_coupon_fraction_needs_no_fixing_but_validates_terms() {
    let idx = Arc::new(RateIndex::sofr());
    let start = date(20240228);
    let end = date(20240301);
    let coupon = OvernightCoupon::resolve(
        idx.clone(),
        start,
        end,
        end,
        DayCounter::Act365NoLeap,
        Default::default(),
    )
    .unwrap();
    let hist = IndexFixings::empty(&idx);
    let f = FlatForwardCurve::new(end, 0.05);
    let m = OvernightMarket {
        as_of: end,
        history: &hist,
        policy: Default::default(),
        forward: &f,
        curve_clock: &DayCounter::Act365Fixed,
    };
    assert_eq!(
        coupon.accrued_amount(date(20240229), &m, 1e6, 1., 0.),
        Ok(0.)
    );
    assert!(
        coupon
            .accrued_amount(date(20240229), &m, f64::NAN, 1., 0.)
            .is_err()
    );
    let wrong = IndexFixings::empty(&RateIndex::estr());
    assert_eq!(
        coupon.accrued_amount(
            date(20240229),
            &OvernightMarket {
                history: &wrong,
                ..m
            },
            1e6,
            1.,
            0.
        ),
        Err(OvernightCouponError::Index(RateIndexError::WrongHistory))
    );
    let full = IndexFixings::try_new(&idx, vec![(start, 0.04), (date(20240229), 0.04)]).unwrap();
    close(
        coupon
            .value(
                &OvernightMarket {
                    history: &full,
                    ..m
                },
                1e6,
                1.,
                0.,
            )
            .unwrap()
            .amount,
        109.59512937597,
        3e-11,
    );
}

#[test]
fn new_york_fed_sofr_publication_and_weekend_index_example() {
    use ql_curves::FixingBasis;
    use ql_instruments::{OvernightLocalBounds, OvernightLocalProjection};
    // New York Fed, Additional Information About Reference Rates, SOFR Index example.
    let index = Arc::new(RateIndex::sofr());
    let start = date(20180402);
    let prints = [0.018, 0.0183, 0.0174, 0.0175, 0.0175];
    let history = IndexFixings::try_new(
        &index,
        prints
            .into_iter()
            .enumerate()
            .map(|(i, r)| (start.add_days(i as i32), r))
            .collect(),
    )
    .unwrap();
    let inaccessible = FlatForwardCurve::new(date(20180410), 0.);
    for (days, expected_e8) in [
        (1, 100005000),
        (2, 100010084),
        (3, 100014917),
        (4, 100019779),
        (7, 100034365),
    ] {
        let end = start.add_days(days);
        let coupon = OvernightCoupon::resolve(
            index.clone(),
            start,
            end,
            end,
            DayCounter::Act365Fixed,
            Default::default(),
        )
        .unwrap();
        let value = |as_of| {
            let market = OvernightMarket {
                as_of,
                history: &history,
                forward: &inaccessible,
                curve_clock: &DayCounter::Act365Fixed,
                policy: FixingPolicy {
                    basis: FixingBasis::PublicationDate,
                    today: TodayFixing::Require,
                },
            };
            coupon.local_bounded_value(
                &market,
                1e6,
                -2.,
                0.003,
                OvernightLocalBounds::Cap(1.),
                OvernightLocalProjection::KnownOnly,
            )
        };
        let v = value(end).unwrap();
        let r = v.plain.effective_index_rate;
        let n = f64::from(days);
        assert!(v.all_known);
        assert_eq!(((1. + r * n / 360.) * 1e8).round(), f64::from(expected_e8));
        close(v.bounded_amount, 1e6 * (-2. * r + 0.003) * n / 365., 1e-12);
        if days == 7 {
            let friday = date(20180406);
            assert_eq!(
                value(friday),
                Err(OvernightCouponError::UnresolvedLocalReset(friday))
            );
        }
    }
}

#[test]
fn signed_arithmetic_cash_keeps_the_middle_fixing_and_small_external_spread() {
    let i = Arc::new(RateIndex::estr());
    let start = date(20240603);
    let end = date(20240606);
    let rates = [0.04, 1e-20, -0.04];
    let h = IndexFixings::try_new(
        &i,
        rates
            .into_iter()
            .enumerate()
            .map(|(k, r)| (start.add_days(k as i32), r))
            .collect(),
    )
    .unwrap();
    let f = FlatForwardCurve::new(end, 0.);
    let m = OvernightMarket {
        as_of: end,
        history: &h,
        forward: &f,
        curve_clock: &DayCounter::Act365Fixed,
        policy: Default::default(),
    };
    let coupon = OvernightCoupon::resolve(
        i,
        start,
        end,
        end,
        DayCounter::Act360,
        OvernightConvention {
            averaging: OvernightAveraging::Arithmetic,
            ..Default::default()
        },
    )
    .unwrap();
    let v = coupon.value(&m, 1e6, -2., 0.).unwrap();
    close(v.amount, -2. * rates[1] * 1e6 / 360., 1e-31);
    let tiny = f64::from_bits(1);
    let expected = tiny * (1e300 * 3. / 360.);
    close(
        coupon.accrued_amount(end, &m, 1e300, 0., tiny).unwrap(),
        expected,
        1e-40,
    );
    close(
        coupon.value(&m, 1e300, 0., tiny).unwrap().amount,
        expected,
        1e-40,
    );
}

#[test]
fn shifted_hibor_growth_skips_the_missing_august_fixing() {
    let index = Arc::new(RateIndex::hibor(Period::Days(1)).unwrap());
    let today = date(20250801);
    let shifted = |start, end| {
        OvernightCoupon::resolve(
            index.clone(),
            start,
            end,
            end,
            DayCounter::Act365Fixed,
            OvernightConvention {
                lookback_days: Some(1),
                observation_shift: true,
                ..Default::default()
            },
        )
        .unwrap()
    };
    // Aug 5 was a settlement day without a fixing. The two deposits run
    // Aug 4–5 and Aug 6–7, with three days in the annualization interval.
    let c = shifted(date(20250806), date(20250808));
    assert_eq!(c.projected_growth_dates(today), None);
    assert_eq!(
        shifted(date(20250807), date(20250811)).projected_growth_dates(today),
        Some((date(20250806), date(20250808)))
    );
    let history = IndexFixings::empty(&index);
    let curve = FlatForwardCurve::new(today, Dual::<1>::variable(0.05, 0));
    let market = OvernightMarket {
        as_of: today,
        history: &history,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let value = c.value(&market, 1e6, Dual::one(), Dual::zero()).unwrap();
    let held = 2. / 365_f64;
    let units = 1e6 * 2. / 3.;
    close(value.amount.val, units * (0.05 * held).exp_m1(), 1e-9);
    close(value.amount.d[0], units * held * (0.05 * held).exp(), 1e-9);
}

#[test]
fn prepared_resets_replay_market_prices_and_greeks_without_curve_lookups() {
    let today = date(20240703);
    let default = OvernightConvention::default();
    for index in [RateIndex::sofr(), RateIndex::cdi()] {
        let index = Arc::new(index);
        let history = history(&index, today, 0., true, None);
        let f = CountingCurve(date(20240621), AtomicUsize::new(0));
        let market = OvernightMarket {
            as_of: today,
            history: &history,
            forward: &f,
            curve_clock: &DayCounter::Act365Fixed,
            policy: Default::default(),
        };
        for convention in [
            default,
            OvernightConvention {
                lockout_days: 2,
                ..default
            },
            OvernightConvention {
                lookback_days: Some(2),
                observation_shift: true,
                ..default
            },
            OvernightConvention {
                daily_spread: true,
                lockout_days: 2,
                ..default
            },
            OvernightConvention {
                averaging: OvernightAveraging::Arithmetic,
                ..default
            },
        ] {
            let c = coupon(index.clone(), convention);
            f.1.store(0, Ordering::Relaxed);
            let plan = c
                .prepare_projection(&market, |a, b| -> Result<_, OvernightCouponError> {
                    Ok(ql_curves::forecast_log_growth(
                        a,
                        b,
                        &f,
                        market.curve_clock,
                    )?)
                })
                .unwrap();
            let lookups = f.1.load(Ordering::Relaxed);
            let expected = c.value(&market, 1e6, 1.3, 0.002).unwrap();
            assert_eq!(f.1.load(Ordering::Relaxed), 2 * lookups);
            let actual = plan.value(1e6, 1.3, 0.002, |v| v).unwrap();
            assert_eq!(actual, expected);
            let mark = plan
                .value(
                    1e6,
                    Dual::<1>::from_value(1.3),
                    Dual::variable(0.002, 0),
                    Dual::from_value,
                )
                .unwrap();
            assert_eq!(f.1.load(Ordering::Relaxed), 2 * lookups);
            let amount = |s: f64| c.value(&market, 1e6, 1.3, s).unwrap().amount;
            let central = (amount(0.00201) - amount(0.00199)) / 2e-5;
            close(mark.amount.d[0], central, 1e-5);
        }
    }
}
