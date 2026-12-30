use ql_time::{
    BitsetCalendar, Date, DayCounter, Period, Thirty360Convention, TimeError, year_fraction_to_date,
};
use std::sync::Arc;

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

#[test]
fn act360_act364_act36525_act366_and_include_last_day() {
    let dates = [
        d(2002, 2, 1),
        d(2002, 2, 4),
        d(2003, 5, 16),
        d(2003, 12, 17),
        d(2004, 12, 17),
        d(2005, 12, 19),
        d(2006, 1, 2),
        d(2006, 3, 13),
        d(2006, 5, 15),
        d(2006, 3, 17),
        d(2006, 5, 15),
        d(2006, 7, 26),
        d(2007, 6, 28),
        d(2009, 9, 16),
        d(2016, 7, 26),
    ];

    let expected_366 = [
        0.00819672131147541,
        1.27322404371585,
        0.587431693989071,
        1.0,
        1.00273224043716,
        0.0382513661202186,
        0.191256830601093,
        0.172131147540984,
        -0.16120218579235,
        0.16120218579235,
        0.19672131147541,
        0.920765027322404,
        2.21584699453552,
        6.84426229508197,
    ];
    let expected_36525 = [
        0.0082135523613963,
        1.27583846680356,
        0.588637919233402,
        1.00205338809035,
        1.00479123887748,
        0.0383299110198494,
        0.191649555099247,
        0.172484599589322,
        -0.161533196440794,
        0.161533196440794,
        0.197125256673511,
        0.922655715263518,
        2.22039698836413,
        6.85831622176591,
    ];

    for (i, w) in dates.windows(2).enumerate() {
        let yf_366 = DayCounter::Act366.year_fraction(w[0], w[1], None, None);
        let yf_36525 = DayCounter::Act36525.year_fraction(w[0], w[1], None, None);
        assert!((yf_366 - expected_366[i]).abs() < 1e-12);
        assert!((yf_36525 - expected_36525[i]).abs() < 1e-12);
    }

    let today = d(2022, 1, 12);
    for &end in &dates[6..] {
        let end = end.add_days(365 * 20);
        let t365 = DayCounter::Act365Fixed.year_fraction(today, end, None, None);
        let t364 = DayCounter::Act364.year_fraction(today, end, None, None);
        let t360_inc = DayCounter::actual_360(true).year_fraction(today, end, None, None);
        let t36525_inc = DayCounter::actual_36525(true).year_fraction(today, end, None, None);
        let t366_inc = DayCounter::actual_366(true).year_fraction(today, end, None, None);

        assert!((t365 * 365.0 / 364.0 - t364).abs() < 1e-14);
        assert!((t365 * 365.0 / 360.0 - (t360_inc * 360.0 - 1.0) / 360.0).abs() < 1e-14);
        assert!((t365 * 365.0 / 365.25 - (t36525_inc * 365.25 - 1.0) / 365.25).abs() < 1e-14);
        assert!((t365 * 365.0 / 366.0 - (t366_inc * 366.0 - 1.0) / 366.0).abs() < 1e-14);
    }

    // Equal endpoints with include_last_day == true count 1 day.
    assert_eq!(DayCounter::Act360IncludeLast.day_count(today, today), 1);
    assert!(
        (DayCounter::Act360IncludeLast.year_fraction(today, today, None, None) - 1.0 / 360.0).abs()
            < 1e-15
    );
}

#[test]
fn act365_canadian_reference_periods_and_validation() {
    let dc = DayCounter::Act365FixedCanadian;
    let same = d(2024, 3, 1);
    assert_eq!(dc.year_fraction(same, same, None, None), 0.0);
    assert_eq!(dc.try_year_fraction(same, same, None, None).unwrap(), 0.0);

    // Valid Canadian bond reference-period cases verified against C++ QuantLib.
    let cases = [
        (
            d(2024, 3, 1),
            d(2024, 9, 1),
            d(2024, 3, 1),
            d(2024, 9, 1),
            0.5,
        ),
        (
            d(2024, 3, 1),
            d(2024, 8, 31),
            d(2024, 3, 1),
            d(2024, 9, 1),
            0.497_260_273_972_602_75,
        ),
        (
            d(2024, 3, 1),
            d(2024, 5, 15),
            d(2024, 3, 1),
            d(2024, 9, 1),
            0.205_479_452_054_794_5,
        ),
        (
            d(2023, 1, 1),
            d(2023, 7, 1),
            d(2023, 1, 1),
            d(2023, 7, 1),
            0.495_890_410_958_904_1,
        ),
        (
            d(2024, 1, 1),
            d(2024, 4, 1),
            d(2024, 1, 1),
            d(2024, 4, 1),
            0.25,
        ),
        (
            d(2024, 1, 1),
            d(2025, 1, 1),
            d(2024, 1, 1),
            d(2025, 1, 1),
            1.0,
        ),
    ];
    for (a, b, rs, re, want) in cases {
        let got = dc.try_year_fraction(a, b, Some(rs), Some(re)).unwrap();
        assert!(
            (got - want).abs() < 1e-15,
            "{a}..{b}: got {got}, want {want}"
        );
        assert_eq!(dc.year_fraction(a, b, Some(rs), Some(re)), got);
        assert_eq!(
            dc.try_year_fraction(b, a, Some(rs), Some(re)).unwrap(),
            -got
        );
    }

    // Missing, sub-month, and >1Y reference periods fail cleanly.
    assert!(
        dc.year_fraction(d(2018, 9, 10), d(2019, 9, 10), None, None)
            .is_nan()
    );
    assert!(
        dc.try_year_fraction(d(2018, 9, 10), d(2019, 9, 10), None, None)
            .is_err()
    );
    assert!(
        dc.try_year_fraction(
            d(2018, 9, 10),
            d(2018, 9, 12),
            Some(d(2018, 9, 10)),
            Some(d(2018, 9, 15))
        )
        .is_err()
    );
    assert!(
        dc.try_year_fraction(
            d(2025, 1, 8),
            d(2027, 1, 8),
            Some(d(2025, 1, 8)),
            Some(d(2027, 1, 8))
        )
        .is_err()
    );
}

#[test]
fn thirty365_one_and_simple_day_counters() {
    let t365 = DayCounter::Thirty365;
    for (a, b, want_days) in [
        (d(2011, 6, 17), d(2012, 12, 30), 553),
        (d(2025, 3, 31), d(2025, 4, 30), 30),
        (d(2024, 9, 30), d(2025, 3, 31), 180),
        (d(2025, 3, 30), d(2025, 3, 31), 0),
    ] {
        assert_eq!(t365.day_count(a, b), want_days);
        assert!(
            (t365.year_fraction(a, b, None, None) - f64::from(want_days) / 365.0).abs() < 1e-14
        );
    }

    let one = DayCounter::OneDayCounter;
    let x = d(2024, 5, 10);
    assert_eq!(one.day_count(x, x), 1);
    assert_eq!(one.year_fraction(x, x, None, None), 1.0);
    assert_eq!(one.day_count(x, x.add_days(90)), 1);
    assert_eq!(one.year_fraction(x, x.add_days(90), None, None), 1.0);
    assert_eq!(one.day_count(x.add_days(1), x), -1);
    assert_eq!(one.year_fraction(x.add_days(1), x, None, None), -1.0);

    let simple = DayCounter::SimpleDayCounter;
    let first = d(2002, 1, 1);
    let last = d(2005, 12, 31);
    for s in first.days()..=last.days() {
        let start = Date::from_days(s);
        for (p, want) in [
            (Period::Months(3), 0.25),
            (Period::Months(6), 0.5),
            (Period::Years(1), 1.0),
        ] {
            let end = start.add_period(p, false);
            let yf = simple.year_fraction(start, end, None, None);
            assert!(
                (yf - want).abs() < 1e-12,
                "{start} -> {end}: {yf} != {want}"
            );
        }
    }
    // Non-matching interior dates fall back to 30/360 Bond Basis.
    let a = d(2024, 3, 10);
    let b = d(2024, 6, 25);
    assert_eq!(
        simple.day_count(a, b),
        DayCounter::Thirty360(Thirty360Convention::BondBasis).day_count(a, b)
    );
    assert_eq!(
        simple.year_fraction(a, b, None, None),
        DayCounter::Thirty360(Thirty360Convention::BondBasis).year_fraction(a, b, None, None)
    );
}

#[test]
fn fixed_basis_inversion_and_business_time_cover_the_full_serial_range() {
    let min = Date::from_days(i32::MIN);
    let max = Date::MAX;
    let business = DayCounter::Business252(Arc::new(BitsetCalendar::null_calendar()));
    assert_eq!(business.day_count(min, max), i32::MAX);
    assert_eq!(
        business.year_fraction(min, max, None, None),
        f64::from(u32::MAX) / 252.0
    );
    assert_eq!(
        business.year_fraction(max, min, None, None),
        -f64::from(u32::MAX) / 252.0
    );

    for dc in [
        business,
        DayCounter::Act360,
        DayCounter::Act360IncludeLast,
        DayCounter::Act364,
        DayCounter::Act365Fixed,
        DayCounter::Act36525,
        DayCounter::Act36525IncludeLast,
        DayCounter::Act366,
        DayCounter::Act366IncludeLast,
    ] {
        for (start, end) in [(min, max), (max, min), (max, max), (min, min)] {
            let t = dc.year_fraction(start, end, None, None);
            assert_eq!(dc.year_fraction_to_date(start, t), Ok(end), "t={t}");
        }
    }
    // Neither the rough calendar estimate nor a search by full years has to fit.
    for (from, days) in [(max.add_days(-2), 1.5), (min.add_days(2), -1.5)] {
        let expected = if days > 0.0 { max } else { min };
        assert_eq!(
            DayCounter::Act365Fixed.year_fraction_to_date(from, days / 365.0),
            Ok(expected)
        );
    }
}

#[test]
fn business_time_inverse_handles_long_closures_and_unattainable_dates() {
    let start = d(1900, 1, 1);
    let mut cal = BitsetCalendar::with_weekend_mask("sparse", 0x7f);
    cal.remove_holiday(d(2000, 1, 1)).unwrap();
    cal.remove_holiday(d(2100, 1, 1)).unwrap();
    let dc = DayCounter::Business252(Arc::new(cal));
    for (from, to) in [(start, d(2100, 1, 1)), (d(2100, 1, 1), start)] {
        let t = dc.year_fraction(from, to, None, None);
        let inverse = dc.year_fraction_to_date(from, t).unwrap();
        assert_eq!(dc.year_fraction(from, inverse, None, None), t);
    }
    assert_eq!(
        dc.year_fraction_to_date(start, 3.0 / 252.0),
        Err(TimeError::OutOfRange)
    );
}

#[test]
fn year_fraction_to_date_bulk_roundtrip_rounding_and_errors() {
    let brazil = Arc::new(BitsetCalendar::brazil_settlement());
    let dcs = [
        DayCounter::Act365Fixed,
        DayCounter::Act365Leap,
        DayCounter::Act365NoLeap,
        DayCounter::Act360,
        DayCounter::Act360IncludeLast,
        DayCounter::Act36525,
        DayCounter::Act36525IncludeLast,
        DayCounter::Act364,
        DayCounter::Act366,
        DayCounter::Act366IncludeLast,
        DayCounter::ActActIsda,
        DayCounter::ActActIsma,
        DayCounter::ActActAfb,
        DayCounter::Business252(brazil),
        DayCounter::Thirty360(Thirty360Convention::Us),
        DayCounter::Thirty360(Thirty360Convention::BondBasis),
        DayCounter::Thirty360(Thirty360Convention::European),
        DayCounter::Thirty360(Thirty360Convention::Italian),
        DayCounter::Thirty360(Thirty360Convention::Isda { termination: None }),
        DayCounter::Thirty360(Thirty360Convention::Nasd),
        DayCounter::Thirty365,
        DayCounter::SimpleDayCounter,
    ];

    for dc in &dcs {
        for i in (-360..730).step_by(7) {
            let today = d(2020, 1, 1).add_days(i);
            let target = today.add_days(i);
            let t = dc.year_fraction(today, target, None, None);
            let inv = dc.year_fraction_to_date(today, t).unwrap();
            let t_new = dc.year_fraction(today, inv, None, None);
            assert!(
                (t - t_new).abs() <= 42.0 * f64::EPSILON * t.abs().max(1.0),
                "{dc:?} {today} -> {target} (inv={inv}): {t} vs {t_new}"
            );
        }
    }

    // Rounding to nearest civil date on fractional day offsets.
    for (dc, t, expected) in [
        (DayCounter::Act365Fixed, 1.5 / 365.0, 2),
        (DayCounter::Act360, -6.5 / 360.0, -7),
        (DayCounter::Act360, 6.5 / 360.0, 7),
    ] {
        assert_eq!(
            dc.year_fraction_to_date(Date::EPOCH, t),
            Ok(Date::from_days(expected))
        );
    }

    let d1 = d(2023, 2, 1);
    let d2 = d(2124, 2, 17);
    for dc in [
        DayCounter::Thirty360(Thirty360Convention::Us),
        DayCounter::Act360IncludeLast,
    ] {
        let t = dc.year_fraction(d1, d2, None, None);
        for step in 0..=20 {
            let offset = f64::from(step) * 0.05;
            let inv = year_fraction_to_date(&dc, d1, t + offset / 360.0).unwrap();
            let expected = if offset < 0.4999 { d2 } else { d2.add_days(1) };
            assert_eq!(inv, expected, "{dc:?} offset={offset}");
        }
    }

    // Fallible boundary checks.
    assert!(matches!(
        year_fraction_to_date(&DayCounter::Act365Fixed, d1, f64::NAN),
        Err(TimeError::InvalidDayCount(_))
    ));
    assert!(matches!(
        year_fraction_to_date(&DayCounter::Act365Fixed, d1, 1e15),
        Err(TimeError::OutOfRange)
    ));
    assert!(matches!(
        year_fraction_to_date(&DayCounter::OneDayCounter, d1, 2.0),
        Err(TimeError::InvalidDayCount(_))
    ));
    assert!(matches!(
        year_fraction_to_date(&DayCounter::Act365FixedCanadian, d1, 0.5),
        Err(TimeError::InvalidDayCount(_))
    ));
}

#[test]
fn act365_leap_feb29_bounds_monotonicity_and_roundtrip() {
    let dc = DayCounter::Act365Leap;

    // ISDA 2006 §4.16(i) / ICMA half-open (a, b] inclusion of Feb 29.
    let cases = [
        (d(2024, 2, 28), d(2024, 2, 29), 1.0 / 366.0),
        (d(2024, 2, 29), d(2024, 3, 1), 1.0 / 365.0),
        (d(2023, 2, 28), d(2024, 2, 28), 365.0 / 365.0),
        (d(2023, 2, 28), d(2024, 2, 29), 366.0 / 366.0),
        (d(2023, 2, 28), d(2024, 3, 1), 367.0 / 366.0),
        (d(2023, 2, 28), d(2024, 3, 2), 368.0 / 366.0),
        (d(2024, 2, 29), d(2025, 2, 28), 365.0 / 365.0),
        (d(2024, 2, 29), d(2025, 3, 1), 366.0 / 365.0),
    ];
    for (a, b, expected) in cases {
        let got = dc.year_fraction(a, b, None, None);
        assert!(
            (got - expected).abs() <= 1e-15,
            "{a}..{b}: got {got:.17}, expected {expected:.17}"
        );
        assert_eq!(dc.year_fraction(b, a, None, None), -got);
    }

    // Monotonicity and year_fraction_to_date round-trip across leap boundaries.
    for (start, end) in [
        (d(2023, 2, 28), d(2024, 3, 2)),
        (d(2024, 2, 29), d(2025, 3, 1)),
        (d(2024, 2, 28), d(2024, 2, 29)),
        (d(2024, 2, 29), d(2024, 3, 1)),
    ] {
        let mut prev = 0.0;
        for serial in start.days()..=end.days() {
            let cur = Date::from_days(serial);
            let t = dc.year_fraction(start, cur, None, None);
            assert!(
                t >= prev,
                "Act365Leap decreased at {start}..{cur}: {t:.17} < {prev:.17}"
            );
            prev = t;
            let inv = dc.year_fraction_to_date(start, t).unwrap();
            let t_inv = dc.year_fraction(start, inv, None, None);
            assert!(
                (t - t_inv).abs() <= 42.0 * f64::EPSILON * t.abs().max(1.0),
                "Act365Leap roundtrip {start}..{cur} (inv={inv}): {t:.17} vs {t_inv:.17}"
            );
        }
    }

    // Exact single-day inversion on both sides of Feb 29.
    for (start, end) in [
        (d(2024, 2, 28), d(2024, 2, 29)),
        (d(2024, 2, 29), d(2024, 3, 1)),
    ] {
        let t = dc.year_fraction(start, end, None, None);
        assert_eq!(dc.year_fraction_to_date(start, t), Ok(end));
        let t_rev = dc.year_fraction(end, start, None, None);
        assert_eq!(dc.year_fraction_to_date(end, t_rev), Ok(start));
    }
}

#[test]
fn multi_year_act365_leap_inverse_checks_both_divisors() {
    let dc = DayCounter::Act365Leap;
    for (from, to) in [
        (d(2000, 2, 29), d(2004, 2, 29)),
        (d(2020, 2, 28), d(2016, 2, 26)),
        (d(2021, 1, 1), d(2024, 2, 29)),
        (d(2097, 2, 28), d(2104, 3, 1)),
    ] {
        let t = dc.year_fraction(from, to, None, None);
        // Crossing the first leap day can decrease a multi-year fraction.
        // Both candidate dates are reachable, but just one reproduces t.
        assert_eq!(dc.year_fraction_to_date(from, t), Ok(to));
        for offset in [-1e-8, 1e-8] {
            assert_eq!(dc.year_fraction_to_date(from, t + offset), Ok(to));
        }
    }
    // Both dates map to one year. Preserve the existing directional tie.
    assert_eq!(
        dc.year_fraction_to_date(d(2023, 2, 28), 1.),
        Ok(d(2024, 2, 28))
    );
}

#[test]
fn inverse_of_a_reachable_date_can_bracket_at_a_serial_limit() {
    for dc in [
        DayCounter::ActActIsda,
        DayCounter::Act365Leap,
        DayCounter::ActActIsma,
        DayCounter::Act365NoLeap,
        DayCounter::ActActAfb,
        DayCounter::SimpleDayCounter,
        DayCounter::Thirty360(Thirty360Convention::Us),
        DayCounter::Thirty365,
    ] {
        for (edge, step) in [(Date::MAX, -1), (Date::from_days(i32::MIN), 1)] {
            for span in [35, 100_000, 1_000_000] {
                let from = edge.add_days(step * span);
                let t = dc.year_fraction(from, edge, None, None);
                let recovered = dc.year_fraction_to_date(from, t).unwrap();
                assert_eq!(
                    dc.year_fraction(from, recovered, None, None),
                    t,
                    "{dc:?}, {from} -> {edge}"
                );
            }
        }
    }
}
