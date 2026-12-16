use ql_time::{Date, DayCounter};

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
fn act_act_icma_splits_multi_coupon_intervals_without_reference_dates() {
    use ql_time::Frequency;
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
