use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DateGenerationRule as R, Frequency, Period,
    ScheduleBuilder, TimeError,
};
use std::sync::Arc;

fn d(ymd: i32) -> Date {
    Date::from_ymd(ymd / 10000, (ymd / 100 % 100) as u8, (ymd % 100) as u8).unwrap()
}

fn check(b: ScheduleBuilder, dates: &[i32], flags: &[bool]) {
    let s = b.try_build().unwrap();
    assert_eq!(s.dates(), dates.iter().copied().map(d).collect::<Vec<_>>());
    assert_eq!(s.is_regular(), flags);
}

fn builder(start: i32, end: i32, months: i32, rule: R) -> ScheduleBuilder {
    ScheduleBuilder::new(
        d(start),
        d(end),
        Period::Months(months),
        Arc::new(BitsetCalendar::target()),
    )
    .rule(rule)
    .convention(B::Unadjusted)
}

#[test]
fn seed_rolls_and_stub_boundaries() {
    let monthly = [
        20210131, 20210228, 20210331, 20210430, 20210531, 20210630, 20210731,
    ];
    for r in [R::Forward, R::Backward] {
        check(builder(20210131, 20210731, 1, r), &monthly, &[true; 6]);
    }
    check(
        builder(20260115, 20271231, 6, R::Backward)
            .end_of_month(true)
            .first_date(Some(d(20260719))),
        &[20260115, 20260719, 20261231, 20270630, 20271231],
        &[false, false, true, true],
    );
    check(
        builder(20260131, 20271215, 6, R::Forward)
            .end_of_month(true)
            .next_to_last_date(Some(d(20270712))),
        &[20260131, 20260731, 20270131, 20270712, 20271215],
        &[true, true, false, false],
    );
    // Business month end at Jan 29: roll the intermediate civil ends *then* adjust.
    check(
        builder(20210129, 20210731, 1, R::Forward)
            .end_of_month(true)
            .convention(B::Following),
        &[
            20210129, 20210301, 20210331, 20210430, 20210531, 20210630, 20210802,
        ],
        &[true; 6],
    );
}

#[test]
fn standard_dates_and_distinct_wednesday_endpoint_rules() {
    let rolled = |r| builder(20210408, 20211011, 3, r);
    check(
        rolled(R::ThirdWednesday),
        &[20210408, 20210721, 20211011],
        &[true, false],
    );
    check(
        rolled(R::ThirdWednesdayInclusive),
        &[20210421, 20210721, 20211020],
        &[true, true],
    );
    check(
        rolled(R::Twentieth),
        &[20210408, 20210420, 20210720, 20211020],
        &[false, true, true],
    );
    check(
        rolled(R::TwentiethImm),
        &[20210408, 20210620, 20210920, 20211220],
        &[false, true, true],
    );
    assert!(
        rolled(R::ThirdWednesday)
            .first_date(Some(d(20210420)))
            .try_build()
            .is_err()
    );
    assert!(
        rolled(R::TwentiethImm)
            .end_of_month(true)
            .try_build()
            .is_err()
    );
    assert!(
        rolled(R::Twentieth)
            .first_date(Some(d(20210520)))
            .try_build()
            .is_err()
    );
}

#[test]
fn adjusted_collisions_keep_endpoint_and_regular_flags() {
    // Saturday's explicit first boundary rolls back onto the Friday start.
    // The remaining short period still needs a nominal monthly reference.
    for rule in [R::Forward, R::Backward] {
        check(
            builder(20250103, 20250122, 1, rule)
                .first_date(Some(d(20250104)))
                .convention(B::Preceding),
            &[20250103, 20250122],
            &[false],
        );
    }
    // The EOM roll of May 2020 (June 1) coincides with unadjusted termination.
    check(
        builder(20200131, 20200601, 1, R::Forward)
            .convention(B::Following)
            .termination_convention(B::Unadjusted)
            .end_of_month(true),
        &[20200131, 20200302, 20200331, 20200430, 20200601],
        &[true; 4],
    );
    let daily = ScheduleBuilder::new(
        d(20120117),
        d(20120124),
        Period::Days(1),
        Arc::new(BitsetCalendar::target()),
    )
    .convention(B::Preceding);
    check(
        daily,
        &[20120117, 20120118, 20120119, 20120120, 20120123, 20120124],
        &[true; 5],
    );
}

#[test]
fn termination_roll_is_applied_only_to_the_contractual_end() {
    // Sunday is a valid unadjusted boundary even though its following roll
    // coincides with Monday's final payment.
    for rule in [R::Forward, R::Backward] {
        check(
            builder(20250105, 20250106, 1, rule).termination_convention(B::Following),
            &[20250105, 20250106],
            &[false],
        );
        check(
            builder(20250103, 20250104, 1, rule)
                .convention(B::Preceding)
                .termination_convention(B::Unadjusted),
            &[20250103, 20250104],
            &[false],
        );
    }
    check(
        builder(20250102, 20250203, 1, R::Forward).termination_convention(B::Following),
        &[20250102, 20250202, 20250203],
        &[true, false],
    );
    check(
        builder(20250430, 20250602, 1, R::Forward)
            .end_of_month(true)
            .termination_convention(B::Following),
        &[20250430, 20250531, 20250602],
        &[true, false],
    );
    let daily = |rule, end| {
        ScheduleBuilder::new(
            d(20250102),
            d(end),
            Period::Days(1),
            Arc::new(BitsetCalendar::weekend_only()),
        )
        .rule(rule)
    };
    for rule in [R::Forward, R::Backward] {
        check(
            daily(rule, 20250104)
                .convention(B::Preceding)
                .termination_convention(B::Unadjusted),
            &[20250102, 20250103, 20250104],
            &[true, true],
        );
        // The Sunday termination rolls across both Saturday and Friday.
        check(
            daily(rule, 20250105)
                .convention(B::Unadjusted)
                .termination_convention(B::Preceding),
            &[20250102, 20250103],
            &[true],
        );
    }
    // A genuinely coincident interior roll is still collapsed.
    check(
        builder(20250102, 20250203, 1, R::Forward)
            .convention(B::Following)
            .termination_convention(B::Unadjusted),
        &[20250102, 20250203],
        &[true],
    );
}

#[test]
fn zero_and_unrepresentable_schedules() {
    let cal = Arc::new(BitsetCalendar::weekend_only());
    let zero = |end| {
        ScheduleBuilder::new(
            d(20240101),
            d(end),
            Period::Frequency(1, Frequency::Once),
            cal.clone(),
        )
        .rule(R::Zero)
    };
    check(zero(20250101), &[20240101, 20250101], &[true]);
    check(zero(20240101), &[20240101], &[]);
    // Different contractual endpoints adjusting onto one day have no valid interval.
    assert!(
        builder(20210130, 20210131, 1, R::Forward)
            .convention(B::Following)
            .try_build()
            .is_err()
    );
    assert!(matches!(
        ScheduleBuilder::new(
            Date::from_days(i32::MIN),
            Date::from_days(i32::MAX),
            Period::Days(1),
            cal,
        )
        .try_build(),
        Err(TimeError::InvalidSchedule(_))
    ));
}

#[test]
fn stub_at_natural_or_opposite_endpoint() {
    let start = d(20240510);
    let end = d(20250720);
    for rule in [R::Forward, R::Backward] {
        let base = builder(20240510, 20250720, 6, rule);
        assert_eq!(
            base.clone()
                .first_date(Some(start))
                .next_to_last_date(Some(end))
                .try_build(),
            base.clone().try_build()
        );
        check(
            base.clone().first_date(Some(end)),
            &[20240510, 20250720],
            &[false],
        );
        check(
            base.next_to_last_date(Some(start)),
            &[20240510, 20250720],
            &[false],
        );
    }
}

#[test]
fn forward_regular_final_period_and_business_eom_backward_are_regular() {
    // Forward with both first_date and next_to_last_date where [next_to_last, end] is exact 6M.
    check(
        builder(20240115, 20250415, 6, R::Forward)
            .first_date(Some(d(20240415)))
            .next_to_last_date(Some(d(20241015))),
        &[20240115, 20240415, 20241015, 20250415],
        &[false, true, true],
    );
    // 1-period Backward EOM where termination is last business day of month (2024-08-31 is Sat).
    for rule in [R::Backward, R::Forward] {
        check(
            builder(20240531, 20240830, 3, rule)
                .end_of_month(true)
                .convention(B::ModifiedFollowing),
            &[20240531, 20240830],
            &[true],
        );
    }
    // Both endpoints are business EOM (2024-08-30 Fri and 2024-11-29 Fri).
    for rule in [R::Backward, R::Forward] {
        check(
            builder(20240830, 20241129, 3, rule)
                .end_of_month(true)
                .convention(B::ModifiedFollowing),
            &[20240830, 20241129],
            &[true],
        );
    }
}
