use ql_time::{
    BitsetCalendar, BusinessDayConvention, BusinessDayConvention::Unadjusted, Date,
    DateGenerationRule, DayCounter, IsmaSchedule, Period, Schedule, ScheduleBuilder, TimeError,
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
fn quarterly_schedule_covers_three_period_first_or_last_coupon() {
    let start = d(2025, 1, 3);
    let end = d(2026, 1, 3);
    let tenor = Period::Months(3);
    let builder = ScheduleBuilder::new(start, end, tenor, Arc::new(BitsetCalendar::weekend_only()))
        .convention(Unadjusted);
    for schedule in [
        builder
            .clone()
            .first_date(Some(d(2025, 10, 3)))
            .rule(DateGenerationRule::Forward),
        builder
            .next_to_last_date(Some(d(2025, 4, 3)))
            .rule(DateGenerationRule::Backward),
    ] {
        let schedule = schedule.try_build().unwrap();
        let dc = DayCounter::try_isma_schedule(&schedule, tenor).unwrap();
        close(dc.try_year_fraction(start, end, None, None).unwrap(), 1.);
        close(dc.year_fraction(end, start, None, None), -1.);
        assert_eq!(dc.year_fraction_to_date(start, 0.75), Ok(d(2025, 10, 3)));
        assert_eq!(dc.year_fraction_to_date(end, -0.75), Ok(d(2025, 4, 3)));
    }
}

#[test]
fn long_stubs_on_both_sides_keep_calendar_month_ends() {
    let start = d(2023, 12, 10);
    let end = d(2025, 8, 15);
    let s = Schedule {
        dates: [start, d(2024, 9, 30), d(2024, 12, 31), end]
            .into_iter()
            .collect(),
        is_regular: [false, true, false].into_iter().collect(),
        calendar: Arc::new(BitsetCalendar::weekend_only()),
        convention: Unadjusted,
        end_of_month: true,
    };
    let q = IsmaSchedule::from_schedule(&s, Period::Months(3)).unwrap();
    let dates: Vec<_> = (0..=8)
        .map(|k| d(2023, 9, 30).add_months(3 * k, true))
        .collect();
    assert_eq!(q.reference_dates(), dates);
    let dc = DayCounter::ActActIsmaSchedule(q);
    close(
        dc.year_fraction(start, end, None, None),
        21. / 368. + 1.5 + 46. / 368.,
    );
}

#[test]
fn quasi_coupons_must_progress_and_stay_within_schedule_limits() {
    let mut calendar = BitsetCalendar::weekend_only();
    for day in 3..10 {
        calendar.add_holiday(d(2025, 1, day)).unwrap();
    }
    let mut s = Schedule {
        dates: [d(2025, 1, 2), d(2025, 1, 10), d(2025, 1, 17)]
            .into_iter()
            .collect(),
        is_regular: [false, true].into_iter().collect(),
        calendar: Arc::new(calendar),
        convention: BusinessDayConvention::Following,
        end_of_month: false,
    };
    // The January 3 notional roll adjusts back onto its January 10 anchor.
    let weeks = Period::Weeks(1);
    assert!(matches!(
        IsmaSchedule::from_schedule(&s, weeks),
        Err(TimeError::InvalidSchedule(_))
    ));
    s.convention = Unadjusted;
    // One million weekly periods plus the last scheduled week.
    s.dates[0] = s.dates[1].add_days(-7_000_000);
    assert!(matches!(
        IsmaSchedule::from_schedule(&s, weeks),
        Err(TimeError::InvalidSchedule(_))
    ));

    // Without an interior date a single double-length stub has one shared midpoint.
    s.dates = [d(2025, 1, 3), d(2025, 7, 3)].into_iter().collect();
    s.is_regular = [false].into_iter().collect();
    let tenor = Period::Months(3);
    let q = IsmaSchedule::from_schedule(&s, tenor).unwrap();
    assert_eq!(
        q.reference_dates(),
        &[s.dates[0], d(2025, 4, 3), s.dates[1]]
    );
    s.dates[1] = d(2025, 10, 3);
    assert!(matches!(
        IsmaSchedule::from_schedule(&s, tenor),
        Err(TimeError::InvalidSchedule(_))
    ));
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
