use ql_time::{
    BitsetCalendar, BusinessDayConvention::Unadjusted, Date, DayCounter, IsmaSchedule, Period,
    Schedule, ScheduleBuilder, TimeError,
};
use std::sync::Arc;
fn d(y: i32, m: u8, k: u8) -> Date {
    Date::from_ymd(y, m, k).unwrap()
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-15, "{a} vs {b}");
}
#[test]
fn quasi_periods_cover_mixed_first_and_last_stubs() {
    // QuantLib testActualActualWithLongFirstAndShortLastCoupon.
    let dates = [
        d(2024, 12, 6),
        d(2025, 6, 15),
        d(2025, 12, 15),
        d(2026, 6, 15),
        d(2026, 10, 15),
    ];
    let sched = Schedule {
        dates: dates.into_iter().collect(),
        is_regular: [false, true, true, false].into_iter().collect(),
        calendar: Arc::new(BitsetCalendar::weekend_only()),
        convention: Unadjusted,
        end_of_month: false,
    };
    let dc = DayCounter::try_isma_schedule(&sched, Period::Months(6)).unwrap();
    let DayCounter::ActActIsmaSchedule(q) = &dc else {
        unreachable!()
    };
    assert_eq!(
        q.reference_dates(),
        &[
            d(2024, 6, 15),
            d(2024, 12, 15),
            dates[1],
            dates[2],
            dates[3],
            d(2026, 12, 15)
        ]
    );
    let odd_first = 0.5 + 9. / (2. * 183.);
    let odd_last = 1. / 3.;
    close(dc.year_fraction(dates[0], dates[1], None, None), odd_first);
    close(dc.year_fraction(dates[3], dates[4], None, None), odd_last);
    // Caller-supplied reference dates must not override the schedule.
    close(
        dc.year_fraction(dates[4], dates[0], Some(dates[2]), Some(dates[3])),
        -(odd_first + 1. + odd_last),
    );
    let outside = d(2027, 1, 1);
    assert!(dc.year_fraction(dates[3], outside, None, None).is_nan());
    assert_eq!(dc.year_fraction(outside, outside, None, None), 0.);
}
#[test]
fn sub_month_period_uses_overlap_start_anniversary() {
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let start = d(2020, 2, 27);
    let s = ScheduleBuilder::new(start, d(2020, 3, 12), Period::Weeks(1), cal)
        .convention(Unadjusted)
        .try_build()
        .unwrap();
    let dc = DayCounter::try_isma_schedule(&s, Period::Weeks(1)).unwrap();
    close(
        dc.year_fraction(start, d(2020, 3, 5), None, None),
        7. / 366.,
    );
    close(
        dc.year_fraction(d(2020, 2, 29), d(2020, 3, 5), None, None),
        5. / 365.,
    );
    close(
        dc.year_fraction(start, d(2020, 3, 12), None, None),
        7. / 366. + 7. / 365.,
    );
}
#[test]
fn inverse_stays_within_the_quasi_coupon_dates() {
    let start = d(2024, 1, 1);
    let end = d(2024, 7, 1);
    let dc = DayCounter::ActActIsmaSchedule(IsmaSchedule::try_from(vec![start, end]).unwrap());
    // A half year is 182 days here. A 365.25-day estimate overshoots both ends.
    for (from, to, direction) in [(start, end, 1), (end, start, -1)] {
        let sign = f64::from(direction);
        assert_eq!(dc.year_fraction_to_date(from, sign * 0.5), Ok(to));
        assert_eq!(
            dc.year_fraction_to_date(from, sign * 1.5 / 364.),
            Ok(from.add_days(2 * direction))
        );
        assert!(matches!(
            dc.year_fraction_to_date(from, sign * 0.51),
            Err(TimeError::InvalidDayCount(_))
        ));
    }
}
#[test]
fn invalid_dates_and_undefined_frequency_are_not_repaired() {
    let t = d(2026, 1, 1);
    assert!(IsmaSchedule::try_from(vec![t, t]).is_err());
    let s = ScheduleBuilder::new(
        t,
        d(2028, 1, 1),
        Period::Years(1),
        Arc::new(BitsetCalendar::weekend_only()),
    )
    .convention(Unadjusted)
    .try_build()
    .unwrap();
    assert!(DayCounter::try_isma_schedule(&s, Period::Years(0)).is_err());
    let mut malformed = s;
    malformed.is_regular.clear();
    assert!(DayCounter::try_isma_schedule(&malformed, Period::Years(1)).is_err());
    let dc = DayCounter::ActActIsmaSchedule(
        IsmaSchedule::try_from(vec![t, d(2029, 1, 1), d(2030, 1, 1)]).unwrap(),
    );
    assert!(dc.year_fraction(t, d(2027, 1, 1), None, None).is_nan());
    close(
        dc.year_fraction(d(2029, 1, 1), d(2030, 1, 1), None, None),
        1.,
    );
}
