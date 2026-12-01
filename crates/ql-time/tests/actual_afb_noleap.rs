use ql_time::{Date, DayCounter};

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

#[test]
fn afb_counts_anniversaries_backwards_and_leap_day_in_residual() {
    let dc = DayCounter::ActActAfb;
    for (a, b, years) in [
        // QuantLib's published AFB examples, with exact residual numerators.
        (d(2003, 11, 1), d(2004, 5, 1), 182.0 / 366.0),
        (d(1999, 7, 1), d(2000, 7, 1), 1.0),
        (d(2000, 1, 30), d(2000, 6, 30), 152.0 / 366.0),
        // Count back from Feb 28, 2021 to Feb 29, 2020, not Feb 28.
        (d(2020, 2, 28), d(2021, 2, 28), 1.0 + 1.0 / 365.0),
        (d(2020, 2, 29), d(2021, 2, 28), 1.0),
        (d(2019, 3, 1), d(2020, 2, 28), 364.0 / 365.0),
        (d(2020, 2, 29), d(2020, 3, 1), 1.0 / 366.0),
    ] {
        assert_eq!(dc.year_fraction(a, b, None, None), years);
        assert_eq!(dc.year_fraction(b, a, None, None), -years);
        assert_eq!(dc.day_count(a, b), b - a);
    }
}

#[test]
fn noleap_excludes_leap_day_even_at_end_of_interval() {
    let dc = DayCounter::Act365NoLeap;
    for (a, b, days) in [
        (d(2000, 2, 28), d(2000, 2, 29), 0),
        (d(2000, 2, 29), d(2000, 3, 1), 1),
        (d(2000, 2, 28), d(2000, 3, 1), 1),
        (d(2000, 2, 29), d(2100, 2, 28), 36500),
        (d(2096, 3, 1), d(2100, 3, 1), 1460),
    ] {
        assert_eq!(dc.day_count(a, b), days);
        assert_eq!(dc.day_count(b, a), -days);
        assert_eq!(dc.year_fraction(a, b, None, None), f64::from(days) / 365.0);
    }
}

#[test]
fn negative_gregorian_eras_and_full_serial_span() {
    // Gregorian eras are exactly 146097 days, including before March of year zero.
    for (y, m, day) in [(-400, 2, 29), (-399, 3, 1), (-1, 12, 31), (0, 2, 29)] {
        let x = d(y, m, day);
        assert_eq!(x.ymd(), (y, m, day));
        assert_eq!(x.add_days(146097), d(y + 400, m, day));
    }
    let a = Date::from_days(i32::MIN);
    let b = Date::from_days(i32::MAX);
    for serial in [a, a.add_days(251), b] {
        let (y, m, n) = serial.ymd();
        assert_eq!(d(y, m, n), serial);
    }
    for dc in [DayCounter::ActActAfb, DayCounter::Act365NoLeap] {
        let years = dc.year_fraction(a, b, None, None);
        assert!((11_750_000.0..11_770_000.0).contains(&years));
        assert_eq!(dc.year_fraction(b, a, None, None), -years);
        assert_eq!(dc.day_count(a, b), i32::MAX);
        assert_eq!(dc.day_count(b, a), i32::MIN);
    }
}
