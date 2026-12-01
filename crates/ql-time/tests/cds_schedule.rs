use ql_time::{
    BitsetCalendar, BusinessDayConvention as B, Date, DateGenerationRule as R, Period, Schedule,
    ScheduleBuilder, cds_maturity,
};
use std::sync::Arc;

fn d(v: i32) -> Date {
    Date::from_ymd(v / 10000, (v / 100 % 100) as u8, (v % 100) as u8).unwrap()
}
fn schedule(start: i32, end: i32, rule: R, termination: B) -> Schedule {
    ScheduleBuilder::new(
        d(start),
        d(end),
        Period::Months(3),
        Arc::new(BitsetCalendar::weekend_only()),
    )
    .convention(B::Following)
    .termination_convention(termination)
    .rule(rule)
    .try_build()
    .unwrap()
}

#[test]
fn modern_cds_keeps_unpaid_period_and_unadjusted_maturity() {
    // Both weekend start dates precede the adjusted June 22 coupon.
    for rule in [R::Cds, R::Cds2015] {
        for start in [20090620, 20090621] {
            let s = schedule(start, 20091220, rule, B::Following);
            assert_eq!(
                s.dates(),
                &[d(20090320), d(20090622), d(20090921), d(20091220)]
            );
            assert_eq!(s.is_regular(), &[true, true, true]);
        }
        let s = schedule(20090622, 20091219, rule, B::Following);
        assert_eq!(s.dates(), &[d(20090622), d(20090921), d(20091220)]);
        assert_eq!(s.is_regular(), &[true, true]);
    }
}

#[test]
fn old_cds_front_stub_uses_natural_days_and_start_does_not_roll() {
    // Dec 20, 2015 is a Sunday; the 30-day test uses the 20th, not the 21st.
    let short = schedule(20151120, 20160620, R::OldCds, B::Following);
    assert_eq!(
        short.dates(),
        &[d(20151120), d(20151221), d(20160321), d(20160620)]
    );
    assert_eq!(short.is_regular(), &[false, true, true]);
    let long = schedule(20151121, 20160620, R::OldCds, B::Following);
    assert_eq!(long.dates(), &[d(20151121), d(20160321), d(20160620)]);
    assert_eq!(long.is_regular(), &[false, true]);
    let rolled_end = schedule(20151120, 20160320, R::OldCds, B::Following);
    assert_eq!(rolled_end.dates().last(), Some(&d(20160321)));
}

#[test]
fn standardized_maturities_change_on_the_unadjusted_roll() {
    for (trade, rule, tenor, expected) in [
        (20161212, R::Cds2015, 60, Some(20211220)),
        (20170319, R::Cds2015, 60, Some(20211220)),
        (20170320, R::Cds2015, 60, Some(20220620)),
        (20170301, R::Cds, 60, Some(20220320)),
        (20170301, R::OldCds, 60, Some(20220320)),
        (20170319, R::Cds2015, 0, None),
        (20170320, R::Cds2015, 0, Some(20170620)),
        (20170620, R::Cds2015, 0, None),
        (20170620, R::Cds, 0, Some(20170920)),
    ] {
        assert_eq!(
            cds_maturity(d(trade), Period::Months(tenor), rule).unwrap(),
            expected.map(d)
        );
    }
    for (rule, p) in [
        (R::OldCds, Period::Months(0)),
        (R::Forward, Period::Years(1)),
        (R::Cds, Period::Months(2)),
        (R::Cds2015, Period::Days(90)),
        (R::Cds2015, Period::Years(-1)),
    ] {
        assert!(cds_maturity(d(20170320), p, rule).is_err());
    }
    assert!(cds_maturity(Date::MAX, Period::Years(i32::MAX), R::Cds).is_err());
}

#[test]
fn cds_rejects_incompatible_stubs_and_eom() {
    for rule in [R::OldCds, R::Cds, R::Cds2015] {
        let s = ScheduleBuilder::new(
            d(20150101),
            d(20211220),
            Period::Months(3),
            Arc::new(BitsetCalendar::weekend_only()),
        )
        .rule(rule);
        assert!(s.clone().first_date(Some(d(20150320))).try_build().is_err());
        assert!(
            s.clone()
                .next_to_last_date(Some(d(20210920)))
                .try_build()
                .is_err()
        );
        assert!(s.end_of_month(true).try_build().is_err());
    }
}
