use ql_time::{Date, DayCounter, Frequency, TimeError};

fn d(ymd: i32) -> Date {
    Date::from_ymd(ymd / 10000, (ymd / 100 % 100) as u8, (ymd % 100) as u8).unwrap()
}

#[test]
fn reference_coupons_match_quantlib_isma_without_a_schedule() {
    // QuantLib deb55dc: regular, first/last stubs and distinct month-end rolls.
    for (a, b, rs, re, expected) in [
        (20240101, 20240701, 20240101, 20240701, 0.5),
        (20020815, 20030715, 20030115, 20030715, 0.9157608695652174),
        (20000130, 20000630, 20000130, 20000730, 0.4175824175824176),
        (20250312, 20250530, 20250228, 20250331, 0.2150537634408602),
        (20241218, 20250526, 20250531, 20250630, 0.4310035842293906),
    ] {
        let dc = DayCounter::ActActIsma;
        let x = dc.year_fraction(d(a), d(b), Some(d(rs)), Some(d(re)));
        assert!((x - expected).abs() < 1e-14, "{a}..{b} = {x}");
        assert_eq!(dc.year_fraction(d(b), d(a), Some(d(rs)), Some(d(re))), -x);
    }
}

#[test]
fn very_short_inferred_tenors_take_a_year_from_the_accrual_start() {
    for (start, denominator) in [(20230701, 366.0), (20240701, 365.0)] {
        let a = d(start);
        let b = a.add_days(3);
        for refs in [(None, None), (Some(a), Some(b))] {
            assert_eq!(
                DayCounter::ActActIsma.year_fraction(a, b, refs.0, refs.1),
                3.0 / denominator
            );
        }
    }
    for (start, end) in [
        (20250601, 20250301),
        (20240101, 20250101),
        (20250301, 20250601),
    ] {
        assert!(
            DayCounter::ActActIsma
                .year_fraction(d(20250201), d(20250701), Some(d(start)), Some(d(end)))
                .is_nan()
        );
    }
}

#[test]
fn distant_quasi_coupon_grid_is_bounded_in_both_directions() {
    let a = Date::from_ymd(-500_000, 1, 1).unwrap();
    let b = Date::from_ymd(500_000, 1, 1).unwrap();
    // Annual synchronized reference grid; querying a tiny slice far from the
    // anchor must not lose digits by differencing two large cumulative sums.
    for (start, end) in [(a, a.add_months(12, false)), (b, b.add_months(12, false))] {
        assert_eq!(
            DayCounter::ActActIsma.year_fraction(a, b, Some(start), Some(end)),
            1e6
        );
    }
    assert_eq!(
        DayCounter::ActActIsma.year_fraction(
            a,
            a.add_days(3),
            Some(b),
            Some(b.add_months(12, false))
        ),
        3.0 / 366.0
    );
}

#[test]
fn icma_long_coupons_use_the_days_in_each_determination_period() {
    let dc = DayCounter::ActActIcma {
        frequency: Frequency::Semiannual,
    };
    let (start, end) = (d(20250101), d(20250701));
    let fraction = |a, b| dc.year_fraction(d(a), d(b), Some(start), Some(end));
    // ICMA Primary Market Handbook A5 1.3. The surrounding halves have
    // 184 days each, but the explicit reference half has 181.
    for (a, b, expected) in [
        (20241201, 20250701, 31. / 368. + 0.5),
        (20250101, 20250901, 0.5 + 62. / 368.),
        (20241201, 20250901, 0.5 + 93. / 368.),
        (20241201, 20241210, 9. / 368.),
        (20250801, 20250901, 31. / 368.),
        (20240701, 20260701, 2.),
    ] {
        assert!((fraction(a, b) - expected).abs() < 1e-15, "{a}..{b}");
        assert_eq!(fraction(b, a), -fraction(a, b));
    }
    assert!(
        dc.try_year_fraction(start, end, Some(end), Some(start))
            .is_err()
    );
    // February clips the civil roll day. Either adjacent reference
    // coupon identifies the same January 31 to April 30 monthly grid.
    let monthly = DayCounter::ActActIcma {
        frequency: Frequency::Monthly,
    };
    for (rs, re) in [(20250131, 20250228), (20250228, 20250331)] {
        assert_eq!(
            monthly.year_fraction(d(20250131), d(20250430), Some(d(rs)), Some(d(re))),
            0.25
        );
    }
    // ISDA, The Actual/Actual Day Count Fraction (1999), pp. 6–7.
    // The notional payment after February 29 is May 31, 92 days later.
    let quarterly = DayCounter::ActActIcma {
        frequency: Frequency::Quarterly,
    };
    let accrued =
        |rs, re| quarterly.year_fraction(d(19991130), d(20000430), Some(d(rs)), Some(d(re)));
    assert_eq!(accrued(19991130, 20000229), 0.25 + 61. / 368.);
    assert_eq!(accrued(20000229, 20000531), 0.25 + 61. / 368.);
    // A clipped February alone does not establish a month-end convention.
    assert_eq!(
        monthly.year_fraction(
            d(20250130),
            d(20250330),
            Some(d(20250130)),
            Some(d(20250228))
        ),
        2. / 12.,
    );
}

#[test]
fn icma_inferred_period_must_fit_the_date_range() {
    let start = Date::MAX.add_days(-1);
    for (frequency, days) in [
        (Frequency::Weekly, 7),
        (Frequency::Monthly, 30),
        (Frequency::Annual, 365),
    ] {
        let dc = DayCounter::ActActIcma { frequency };
        assert!(matches!(
            dc.try_year_fraction(start, Date::MAX, None, None),
            Err(TimeError::InvalidDayCount(_))
        ));
        // An explicitly supplied reference period can still end on the last day.
        let reference = Date::MAX.add_days(-days);
        let expected = 1. / f64::from(days * frequency.periods_per_year());
        assert_eq!(
            dc.try_year_fraction(start, Date::MAX, Some(reference), Some(Date::MAX)),
            Ok(expected)
        );
    }
}

#[test]
fn act_act_icma_splits_multi_coupon_intervals_without_reference_dates() {
    let yf_semi = DayCounter::ActActIcma {
        frequency: Frequency::Semiannual,
    }
    .year_fraction(d(20250101), d(20260101), None, None);
    assert!((yf_semi - 1.0).abs() < 1e-15, "yf_semi={yf_semi}");

    let yf_qtr = DayCounter::ActActIcma {
        frequency: Frequency::Quarterly,
    }
    .year_fraction(d(20250101), d(20260101), None, None);
    assert!((yf_qtr - 1.0).abs() < 1e-15, "yf_qtr={yf_qtr}");

    let yf_mon = DayCounter::ActActIcma {
        frequency: Frequency::Monthly,
    }
    .year_fraction(d(20250101), d(20250401), None, None);
    assert!((yf_mon - 0.25).abs() < 1e-15, "yf_mon={yf_mon}");

    // End-of-month and leap-day multi-coupon rolls anchor quasi-coupons at accrual start.
    for (frequency, start, end, expected) in [
        (Frequency::Semiannual, 20240831, 20250831, 1.0),
        (Frequency::Quarterly, 20250131, 20260131, 1.0),
        (Frequency::Monthly, 20250131, 20260131, 1.0),
        (Frequency::Annual, 20240229, 20280229, 4.0),
    ] {
        let yf = DayCounter::ActActIcma { frequency }.year_fraction(d(start), d(end), None, None);
        assert!(
            (yf - expected).abs() < 1e-15,
            "{frequency:?} ({start}, {end}) = {yf}, expected {expected}"
        );
    }
}
