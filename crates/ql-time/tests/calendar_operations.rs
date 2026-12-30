use ql_time::{
    BitsetCalendar as Calendar, BusinessDayConvention::*, Date, Frequency, Period, TimeError,
};

fn date(y: i32, m: u8, d: u8) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}

#[test]
fn civil_tenors_never_shorten_a_contract_at_a_serial_limit() {
    let start = date(2024, 3, 28);
    assert_eq!(
        start.try_add_period(Period::Days(2), false),
        Ok(date(2024, 3, 30))
    );
    let leap_end = date(2024, 2, 29);
    assert_eq!(
        leap_end.try_add_period(Period::Months(1), true),
        Ok(date(2024, 3, 31))
    );
    assert_eq!(
        leap_end.try_add_period(Period::Months(1), false),
        Ok(date(2024, 3, 29))
    );
    for (boundary, sign) in [(Date::MAX, 1), (Date(i32::MIN), -1)] {
        let from = boundary.add_days(-sign);
        assert_eq!(from.try_add_period(Period::Days(sign), false), Ok(boundary));
        for tenor in [
            Period::Days(2 * sign),
            Period::Weeks(sign),
            Period::Years(i32::MAX * sign),
            Period::Frequency(sign, Frequency::Quarterly),
        ] {
            assert_eq!(
                from.try_add_period(tenor, false),
                Err(TimeError::OutOfRange)
            );
        }
        assert_eq!(from.add_period(Period::Weeks(sign), false), boundary);
    }
}

#[test]
fn offsets_follow_the_period_unit_not_just_the_final_adjustment() {
    let c = Calendar::target();
    let thursday = date(2024, 3, 28);
    // Good Friday and Easter Monday are TARGET closures.
    assert_eq!(
        c.try_advance(thursday, Period::Days(2), Unadjusted, false)
            .unwrap(),
        date(2024, 4, 3)
    );
    assert_eq!(
        c.try_advance(date(2024, 4, 2), Period::Days(-1), Following, true)
            .unwrap(),
        thursday
    );
    assert_eq!(
        c.try_advance(date(2024, 3, 29), Period::Weeks(1), Following, true)
            .unwrap(),
        date(2024, 4, 5)
    );
    assert_eq!(
        c.try_advance(date(2024, 3, 29), Period::Days(0), Preceding, true)
            .unwrap(),
        thursday
    );

    let jan29 = date(2021, 1, 29);
    assert!(c.try_is_end_of_month(jan29).unwrap());
    assert!(c.try_is_end_of_month(date(2021, 1, 30)).unwrap());
    assert_eq!(
        c.try_end_of_month(date(2021, 2, 14)).unwrap(),
        date(2021, 2, 26)
    );
    assert_eq!(
        c.try_advance(jan29, Period::Months(1), Following, true)
            .unwrap(),
        date(2021, 2, 26)
    );
    assert_eq!(
        c.try_advance(jan29, Period::Months(1), Following, false)
            .unwrap(),
        date(2021, 3, 1)
    );
    assert_eq!(
        c.try_advance(
            jan29,
            Period::Frequency(1, Frequency::Quarterly),
            Unadjusted,
            true
        )
        .unwrap(),
        date(2021, 4, 29)
    );
    assert_eq!(
        c.try_advance(date(2020, 2, 29), Period::Years(1), Unadjusted, true)
            .unwrap(),
        date(2021, 2, 28)
    );
    // Legacy civil addition is unchanged.
    assert_eq!(
        c.advance(jan29, Period::Days(1), Unadjusted, false),
        date(2021, 1, 30)
    );
}

#[test]
fn joint_calendars_nearest_ties_and_entitlement_endpoints() {
    let ny = Calendar::us_nyse();
    let target = Calendar::target();
    let day = date(2025, 1, 9);
    // Carter's funeral is an NYSE closure, and the following business day wins the tie.
    assert_eq!(ny.adjust(day, Nearest), date(2025, 1, 10));
    assert!(!ny.join_holidays(&target, "both open").is_business_day(day));
    assert!(
        ny.join_business_days(&target, "either open")
            .is_business_day(day)
    );
    let fri = date(2025, 1, 10);
    let sat = fri.add_days(1);
    assert_eq!(ny.business_days_between_with(fri, sat, true, false), 1);
    assert_eq!(ny.business_days_between_with(sat, fri, true, false), 0);
    assert_eq!(ny.business_days_between_with(sat, fri, false, true), -1);
    assert_eq!(ny.business_days_between(sat, fri), -1);
    for left in [false, true] {
        for right in [false, true] {
            assert_eq!(
                ny.business_days_between_with(fri, fri, left, right),
                i64::from(left && right)
            );
            assert_eq!(ny.business_days_between_with(sat, sat, left, right), 0);
        }
    }
}

#[test]
fn rank_select_respects_sparse_word_boundaries_and_range_limits() {
    let start = Calendar::START;
    let mut mask = [false; 140];
    for i in [0, 63, 64, 67, 129] {
        mask[i] = true;
    }
    let sparse =
        Calendar::from_business_day_mask("sparse", start, start.add_days(139), &mask).unwrap();
    for (origin, offset, want) in [(1, 2, 64), (62, 3, 67), (128, -3, 63), (129, -4, 0)] {
        assert_eq!(
            sparse
                .try_advance(
                    start.add_days(origin),
                    Period::Days(offset),
                    Preceding,
                    false
                )
                .unwrap(),
            start.add_days(want)
        );
    }
    assert!(sparse.try_end_of_month(date(2001, 2, 12)).is_err());

    let c = Calendar::weekend_only();
    let min = Date::from_days(i32::MIN);
    let max = Date::MAX;
    assert_eq!(
        c.try_advance(max, Period::Days(1), Unadjusted, false),
        Err(TimeError::OutOfRange)
    );
    assert_eq!(
        c.try_advance(min, Period::Days(-1), Unadjusted, false),
        Err(TimeError::OutOfRange)
    );
    assert_eq!(
        c.try_advance(max, Period::Years(i32::MAX), Unadjusted, false),
        Err(TimeError::OutOfRange)
    );
    let total_days = i64::from(u32::MAX) + 1;
    let tail: i64 = (0..total_days % 7)
        .map(|i| i64::from(c.is_business_day(min.add_days(i as i32))))
        .sum();
    let expected = 5 * (total_days / 7) + tail;
    assert_eq!(c.business_days_between_with(min, max, true, true), expected);
    assert_eq!(
        c.business_days_between_with(max, min, true, true),
        -expected
    );
    assert_eq!(c.business_days_between(min, max), i32::MAX);
    let d = c
        .try_advance(max, Period::Days(i32::MIN), Following, false)
        .unwrap();
    assert!(c.is_business_day(d));
    assert_eq!(
        c.business_days_between_with(d, max, true, false),
        -i64::from(i32::MIN)
    );
}
