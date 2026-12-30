use ql_time::{Date, Frequency, Period, TimeError};

#[test]
fn negative_month_overflow_saturates_at_the_serial_limit() {
    let first = Date::from_days(i32::MIN);
    for (date, months) in [
        (first, -1),
        (first.add_days(10), -1),
        (Date::EPOCH, i32::MIN),
    ] {
        assert_eq!(date.add_months(months, false), first);
        for tenor in [
            Period::Months(months),
            Period::Years(months),
            Period::Frequency(months, Frequency::Quarterly),
        ] {
            assert_eq!(date.try_add_period(tenor, true), Err(TimeError::OutOfRange));
            assert_eq!(date.add_period(tenor, true), first);
        }
    }
    let july = first.add_days(30);
    assert_eq!(july.try_add_period(Period::Months(-1), false), Ok(first));
    assert_eq!(Date::MAX.add_months(1, false), Date::MAX);
}

#[test]
fn complete_gregorian_cycles_repeat_across_the_signed_epoch() {
    // The century years 1700, 1800 and 1900 have 28 days in February.
    // 1600, 0 and 2000 have 29. Each cycle contains exactly 20,871 weeks.
    let first = Date::from_ymd(1600, 1, 1).unwrap();
    for offset in 0..146_097 {
        let date = first.add_days(offset);
        let (y, m, d) = date.ymd();
        for cycle in [-5, -4, 1] {
            let shifted = date.add_days(cycle * 146_097);
            assert_eq!(shifted.ymd(), (y + 400 * cycle, m, d));
            assert_eq!(Date::from_ymd(y + 400 * cycle, m, d), Ok(shifted));
            assert_eq!(shifted.weekday(), date.weekday());
        }
    }
    for year in [-400, 0, 1600, 2000] {
        let leap = Date::from_ymd(year, 2, 29).unwrap();
        assert_eq!(leap.add_months(12, false).ymd(), (year + 1, 2, 28));
        assert_eq!(leap.add_months(-1, true).ymd(), (year, 1, 31));
    }
    for year in [-100, 1700, 1800, 1900, 2100] {
        assert_eq!(
            Date::from_ymd(year, 2, 29),
            Err(TimeError::InvalidDate(year, 2, 29))
        );
    }
}
