use ql_ad::{Dual, Dual2};
use ql_curves::{FixingPolicy, FlatForwardCurve, IndexFixings, RateIndex, RateIndexError};
use ql_instruments::{
    BondIncomeKind, BondIncomeSource, DatedFloatingBondError, DatedFloatingRateBond,
    FloatingBondPayments, IborCouponConvention, IborCouponForecast, IndexMarket,
    OvernightConvention, OvernightCouponError,
};
use ql_time::{BitsetCalendar, BusinessDayConvention as B, Date, DayCounter, Period, Schedule};
use std::sync::Arc;
fn d(y: i32, m: u8, k: u8) -> Date {
    Date::from_ymd(y, m, k).unwrap()
}
fn close(a: f64, b: f64, e: f64) {
    assert!((a - b).abs() <= e, "{a:.17e} vs {b:.17e}, tol {e:e}");
}
fn schedule(ds: &[Date], cal: &Arc<BitsetCalendar>) -> Schedule {
    Schedule {
        dates: ds.iter().copied().collect(),
        is_regular: (1..ds.len()).map(|_| true).collect(),
        convention: B::Unadjusted,
        end_of_month: false,
        calendar: cal.clone(),
    }
}
#[test]
fn invalid_daily_spread_after_forecasting_restores_the_tape() {
    use ql_ad::TapeScope;
    let _guard = TapeScope::guard();
    let date = d(2024, 6, 3);
    let index = Arc::new(RateIndex::estr());
    let calendar = Arc::new(BitsetCalendar::target());
    let bond = DatedFloatingRateBond::from_overnight_schedule(
        None,
        &schedule(&[date, date.add_days(1)], &calendar),
        Period::Days(1),
        index.clone(),
        DayCounter::Act360,
        &[100.],
        &[1.],
        &[-500.],
        OvernightConvention {
            daily_spread: true,
            ..Default::default()
        },
        FloatingBondPayments::par(&calendar, B::Following),
    )
    .unwrap();
    let rate = TapeScope::with_active(|t| t.input(0.04));
    let curve = FlatForwardCurve::new(date, rate);
    let market = IndexMarket {
        as_of: date,
        history: &IndexFixings::empty(&index),
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        bond.income_source(&market).cash_at(0),
        Err(DatedFloatingBondError::Overnight(
            OvernightCouponError::InvalidGrowth
        ))
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn amortizing_note_handles_are_stable_across_cash_dates_and_separate_bond_forward_risk() {
    let cal = Arc::new(BitsetCalendar::target());
    let i = Arc::new(RateIndex::euribor(Period::Months(6)).unwrap());
    let st = d(2023, 12, 17);
    let t = d(2024, 6, 3);
    let dates = [
        st,
        d(2024, 6, 17),
        d(2024, 12, 17),
        d(2025, 6, 17),
        d(2025, 12, 17),
    ];
    let b = DatedFloatingRateBond::from_ibor_schedule(
        Some(st),
        &schedule(&dates, &cal),
        Period::Months(6),
        i.clone(),
        DayCounter::Act360,
        &[240., 240., 180., 180.],
        &[0.82],
        &[-0.0013],
        IborCouponConvention {
            forecast: IborCouponForecast::Indexed,
            ..Default::default()
        },
        FloatingBondPayments {
            calendar: &cal,
            convention: B::Following,
            payment_lag_days: 0,
            ex_coupon_days: Some((&cal, 7)),
            redemptions_per_100: &[99., 103.],
        },
    )
    .unwrap();
    let fi = d(2023, 12, 14);
    let h = IndexFixings::try_new(
        &i,
        vec![(fi, 0.043 + f64::from(fi.days() - t.days()) * 0.000016)],
    )
    .unwrap();
    let curve = FlatForwardCurve::new(t, Dual2::<1>::new(0.045, 0));
    let market = IndexMarket {
        as_of: t,
        history: &h,
        policy: FixingPolicy::default(),
        forward: &curve,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let mut src = b.income_source(&market);
    let rows = src.cash_dates();
    assert_eq!(rows.len(), 6);
    assert_eq!(
        rows[1].kind,
        BondIncomeKind::Coupon {
            accrual_end: dates[2],
            ex_coupon_date: Some(d(2024, 12, 6))
        }
    );
    assert_eq!(rows[4].payment_date, dates[2]);
    assert_eq!(rows[4].kind, BondIncomeKind::Principal { face_repaid: 60. });
    assert_eq!(src.valuation_date(), Some(t));
    assert_eq!(src.nominal_per_real(t).unwrap(), None);
    assert_eq!(src.outstanding_face(dates[2]).unwrap(), 180.);
    close(src.cash_at(4).unwrap().amount.val, 59.4, 1e-14);
    close(src.cash_at(5).unwrap().amount.val, 185.4, 4e-14);
    assert_eq!(src.cash_at(4).unwrap().coupon_bps.val, 0.);
    assert!(src.cash_at(6).is_err());
    assert_eq!(src.cash_at(0).unwrap().amount.d1[0], 0.);
    let live = src.cash_at(1).unwrap();
    close(live.amount.val, 4.331998665697757, 4e-14);
    assert!(live.amount.d1[0] > 0.);
    close(live.coupon_bps.val, 240. * 183. / 360. * 1e-4, 2e-17);
    assert_eq!(live.coupon_bps.d1[0], 0.);
    assert!(src.accrued_per_100(d(2024, 6, 12)).unwrap().val < 0.);
}

#[test]
fn daily_spread_bump_is_inside_compounding_and_retains_signed_gearing() {
    let t = d(2024, 6, 7);
    let ds = [d(2024, 6, 3), d(2024, 6, 6)];
    let cal = Arc::new(BitsetCalendar::target());
    let ix = Arc::new(RateIndex::estr());
    let rates = [0.01, 0.03, 0.02];
    let h = IndexFixings::try_new(
        &ix,
        rates
            .iter()
            .enumerate()
            .map(|(i, &r)| (ds[0].add_days(i as i32), r))
            .collect(),
    )
    .unwrap();
    let empty = IndexFixings::empty(&ix);
    let fc = FlatForwardCurve::new(t, 0.02);
    let s = 0.017;
    let n = 120.;
    for daily_spread in [false, true] {
        for g in [-1.25, 0., 1.4] {
            let b = DatedFloatingRateBond::from_overnight_schedule(
                Some(ds[0]),
                &schedule(&ds, &cal),
                Period::Days(3),
                ix.clone(),
                DayCounter::Act360,
                &[n],
                &[g],
                &[s],
                OvernightConvention {
                    daily_spread,
                    ..Default::default()
                },
                FloatingBondPayments::par(&cal, B::Following),
            )
            .unwrap();
            let m = IndexMarket {
                as_of: t,
                history: if g == 0. { &empty } else { &h },
                policy: FixingPolicy::default(),
                forward: &fc,
                curve_clock: &DayCounter::Act365Fixed,
            };
            let mark = b.income_source(&m).cash_at(0).unwrap();
            let accrued = |spread: f64| {
                rates
                    .iter()
                    .map(|r| ((r + spread) / 360.).ln_1p())
                    .sum::<f64>()
                    .exp_m1()
            };
            let cash = |spread: f64| {
                if daily_spread {
                    n * g * accrued(spread)
                } else {
                    n * g * accrued(0.) + n * 3. / 360. * spread
                }
            };
            close(mark.amount, cash(s), 4e-15);
            close(mark.coupon_bps, cash(s + 1e-4) - cash(s), 3e-16);
            if daily_spread && g < 0. {
                assert!(mark.coupon_bps < 0.);
            }
        }
    }
}

#[test]
fn daily_spread_income_handles_large_spreads_extreme_prefix_products_and_ad_risk() {
    let cal = Arc::new(BitsetCalendar::target());
    let ix = Arc::new(RateIndex::estr());

    // 1. Huge spread where `spread + 1e-4 == spread` in binary64, plus large
    // multi-day spread without subtraction cancellation.
    let one_day = [d(2024, 6, 3), d(2024, 6, 4)];
    let huge_s = 1e13_f64;
    assert_eq!(huge_s + 1e-4, huge_s);
    let b_huge = DatedFloatingRateBond::from_overnight_schedule(
        Some(one_day[0]),
        &schedule(&one_day, &cal),
        Period::Days(1),
        ix.clone(),
        DayCounter::Act360,
        &[150.],
        &[-1.2],
        &[huge_s],
        OvernightConvention {
            daily_spread: true,
            ..Default::default()
        },
        FloatingBondPayments::par(&cal, B::Following),
    )
    .unwrap();
    let h_one = IndexFixings::try_new(&ix, vec![(one_day[0], 0.025)]).unwrap();
    let fc_flat = FlatForwardCurve::new(d(2024, 6, 5), 0.02);
    let m_one = IndexMarket {
        as_of: d(2024, 6, 5),
        history: &h_one,
        policy: FixingPolicy::default(),
        forward: &fc_flat,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let mark_huge = b_huge.income_source(&m_one).cash_at(0).unwrap();
    close(
        mark_huge.amount,
        150. * (-1.2) * (0.025 + huge_s) / 360.,
        1e-4,
    );
    close(mark_huge.coupon_bps, 150. * (-1.2) * 1e-4 / 360., 1e-19);

    let two_days = [d(2024, 6, 3), d(2024, 6, 5)];
    let big_s = 1e7_f64;
    let b_big = DatedFloatingRateBond::from_overnight_schedule(
        Some(two_days[0]),
        &schedule(&two_days, &cal),
        Period::Days(2),
        ix.clone(),
        DayCounter::Act360,
        &[100.],
        &[1.5],
        &[big_s],
        OvernightConvention {
            daily_spread: true,
            ..Default::default()
        },
        FloatingBondPayments::par(&cal, B::Following),
    )
    .unwrap();
    let h_two =
        IndexFixings::try_new(&ix, vec![(d(2024, 6, 3), 0.01), (d(2024, 6, 4), 0.03)]).unwrap();
    let m_two = IndexMarket {
        as_of: d(2024, 6, 6),
        history: &h_two,
        policy: FixingPolicy::default(),
        forward: &fc_flat,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let mark_big = b_big.income_source(&m_two).cash_at(0).unwrap();
    let w = 1. / 360.;
    let f1 = (0.01 + big_s).mul_add(w, 1.);
    let f2 = (0.03 + big_s + 1e-4).mul_add(w, 1.);
    let exact_bps = 100. * 1.5 * (1e-4 * w) * (f1 + f2);
    assert!((mark_big.coupon_bps - exact_bps).abs() <= 1e-13 * exact_bps.abs());

    // 2. Balanced extreme prefix product (2^1152 followed by 2^-1152).
    let start = d(2024, 1, 2);
    let mut cur = start;
    let mut fixings = Vec::with_capacity(96);
    let mut weights = Vec::with_capacity(96);
    for j in 0..96 {
        let next = ix
            .fixing_calendar()
            .try_adjust(cur.add_days(1), B::Following)
            .unwrap();
        let weight = f64::from(next.days() - cur.days()) / 360.;
        let factor = if j < 48 {
            2f64.powi(24)
        } else {
            2f64.powi(-24)
        };
        fixings.push((cur, (factor - 1.) / weight));
        weights.push(weight);
        cur = next;
    }
    let end = cur;
    let b_ext = DatedFloatingRateBond::from_overnight_schedule(
        Some(start),
        &schedule(&[start, end], &cal),
        Period::Days(end.days() - start.days()),
        ix.clone(),
        DayCounter::Act365Fixed,
        &[100.],
        &[1.25],
        &[0.],
        OvernightConvention {
            daily_spread: true,
            ..Default::default()
        },
        FloatingBondPayments::par(&cal, B::Following),
    )
    .unwrap();
    let h_ext = IndexFixings::try_new(&ix, fixings.clone()).unwrap();
    let fc_ext = FlatForwardCurve::new(end.add_days(5), 0.02);
    let m_ext = IndexMarket {
        as_of: end.add_days(5),
        history: &h_ext,
        policy: FixingPolicy::default(),
        forward: &fc_ext,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let mark_ext = b_ext.income_source(&m_ext).cash_at(0).unwrap();
    let base_factors: Vec<f64> = fixings
        .iter()
        .zip(&weights)
        .map(|(&(_, r), &wt)| r.mul_add(wt, 1.))
        .collect();
    let paired_prod: f64 = base_factors[..48]
        .iter()
        .zip(&base_factors[48..])
        .map(|(a, b)| a * b)
        .product();
    let paired_bumped: f64 = (0..48)
        .map(|j| {
            let (fh, fl) = (base_factors[j], base_factors[j + 48]);
            let (dwh, dwl) = (1e-4 * weights[j], 1e-4 * weights[j + 48]);
            (fh * fl + fh * dwl) + (dwh * fl + dwh * dwl)
        })
        .product();
    let scale = 360. / 365.;
    close(
        mark_ext.amount,
        100. * 1.25 * scale * (paired_prod - 1.),
        4e-12,
    );
    let ref_bps = 100. * 1.25 * scale * (paired_bumped - paired_prod);
    assert!((mark_ext.coupon_bps - ref_bps).abs() <= 1e-12 * ref_bps.abs());

    // 3. Dual & Dual2 AD derivatives on forecast daily-spread FRN + wrong-history guard.
    let as_of = d(2024, 6, 3);
    let fwd_ds = [d(2024, 6, 5), d(2024, 6, 10)];
    let b_ad = DatedFloatingRateBond::from_overnight_schedule(
        Some(as_of),
        &schedule(&fwd_ds, &cal),
        Period::Days(5),
        ix.clone(),
        DayCounter::Act360,
        &[200.],
        &[0.85],
        &[0.012],
        OvernightConvention {
            daily_spread: true,
            ..Default::default()
        },
        FloatingBondPayments::par(&cal, B::Following),
    )
    .unwrap();
    let empty_estr = IndexFixings::empty(&ix);
    let wrong_hist = IndexFixings::empty(&RateIndex::sofr());
    let r0 = 0.035;
    let fc_d1 = FlatForwardCurve::new(as_of, Dual::<1>::variable(r0, 0));
    let m_wrong = IndexMarket {
        as_of,
        history: &wrong_hist,
        policy: FixingPolicy::default(),
        forward: &fc_d1,
        curve_clock: &DayCounter::Act365Fixed,
    };
    assert_eq!(
        b_ad.income_source(&m_wrong).cash_at(0).unwrap_err(),
        DatedFloatingBondError::Overnight(OvernightCouponError::Index(
            RateIndexError::WrongHistory
        ))
    );

    let m_d1 = IndexMarket {
        as_of,
        history: &empty_estr,
        policy: FixingPolicy::default(),
        forward: &fc_d1,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let mark_d1 = b_ad.income_source(&m_d1).cash_at(0).unwrap();

    let fc_d2 = FlatForwardCurve::new(as_of, Dual2::<1>::new(r0, 0));
    let m_d2 = IndexMarket {
        as_of,
        history: &empty_estr,
        policy: FixingPolicy::default(),
        forward: &fc_d2,
        curve_clock: &DayCounter::Act365Fixed,
    };
    let mark_d2 = b_ad.income_source(&m_d2).cash_at(0).unwrap();

    close(mark_d1.amount.val, mark_d2.amount.val, 1e-15);
    close(mark_d1.amount.d[0], mark_d2.amount.d1[0], 1e-15);
    close(mark_d1.coupon_bps.val, mark_d2.coupon_bps.val, 1e-16);
    close(mark_d1.coupon_bps.d[0], mark_d2.coupon_bps.d1[0], 1e-16);

    let eval_scalar = |rate: f64| {
        let fc = FlatForwardCurve::new(as_of, rate);
        let m = IndexMarket {
            as_of,
            history: &empty_estr,
            policy: FixingPolicy::default(),
            forward: &fc,
            curve_clock: &DayCounter::Act365Fixed,
        };
        b_ad.income_source(&m).cash_at(0).unwrap()
    };
    let eps1 = 1e-5;
    let lo1 = eval_scalar(r0 - eps1);
    let mid = eval_scalar(r0);
    let hi1 = eval_scalar(r0 + eps1);
    close(mark_d2.amount.val, mid.amount, 1e-15);
    close(mark_d2.coupon_bps.val, mid.coupon_bps, 1e-16);
    close(
        mark_d2.amount.d1[0],
        (hi1.amount - lo1.amount) / (2. * eps1),
        1e-9,
    );
    close(
        mark_d2.coupon_bps.d1[0],
        (hi1.coupon_bps - lo1.coupon_bps) / (2. * eps1),
        1e-11,
    );
    let eps2 = 1e-3;
    let lo2 = eval_scalar(r0 - eps2);
    let hi2 = eval_scalar(r0 + eps2);
    close(
        mark_d2.amount.d2[0][0],
        (lo2.amount - 2. * mid.amount + hi2.amount) / (eps2 * eps2),
        1e-6,
    );
    close(
        mark_d2.coupon_bps.d2[0][0],
        (lo2.coupon_bps - 2. * mid.coupon_bps + hi2.coupon_bps) / (eps2 * eps2),
        1e-8,
    );
}
