use ql_curves::{RateIndex, RateIndexError};
use ql_time::{BitsetCalendar, Date, Period};

fn d(year: i32, month: u8, day: u8) -> Date {
    Date::from_ymd(year, month, day).unwrap()
}

#[test]
fn hibor_skips_missing_weather_prints_but_overnight_deposits_can_still_mature() {
    // HKMA daily HIBOR fixing series and HKAB Typhoon Guidelines §4.2.
    // HKEX severe-weather trading started on 23 September 2024.
    let market = BitsetCalendar::hong_kong_hkex();
    let overnight = RateIndex::hibor(Period::Days(1)).unwrap();
    let term = RateIndex::hibor(Period::Months(1)).unwrap();
    for (prior, missing, next) in [
        (d(2023, 9, 7), d(2023, 9, 8), d(2023, 9, 11)),
        (d(2024, 9, 5), d(2024, 9, 6), d(2024, 9, 9)),
        (d(2025, 8, 4), d(2025, 8, 5), d(2025, 8, 6)),
        (d(2025, 9, 5), d(2025, 9, 8), d(2025, 9, 9)),
        (d(2025, 9, 23), d(2025, 9, 24), d(2025, 9, 25)),
    ] {
        assert_eq!(market.is_business_day(missing), missing.year() == 2025);
        assert_eq!(overnight.resolve(prior).unwrap().maturity_date, missing);
        for index in [&overnight, &term] {
            assert_eq!(
                index.resolve(missing),
                Err(RateIndexError::InvalidFixingDate(missing))
            );
            assert_eq!(index.fixing_date(missing).unwrap(), next);
            assert_eq!(index.publication_date(next).unwrap(), next);
            assert_eq!(index.value_date(next).unwrap(), next);
        }
    }
    assert_eq!(
        term.resolve(d(2025, 8, 8)).unwrap().maturity_date,
        d(2025, 9, 8)
    );
}

#[test]
fn hibor_short_tenors_follow_across_month_end_and_month_tenors_preserve_eom() {
    // HKAB Specifications of HKD HIBOR, p. 2, maturity and non-business days.
    for (weeks, day) in [(1, 23), (2, 16)] {
        let index = RateIndex::hibor(Period::Weeks(weeks)).unwrap();
        let cash = index.resolve(d(2018, 3, day)).unwrap();
        assert_eq!(cash.maturity_date, d(2018, 4, 3));
    }
    let month = RateIndex::hibor(Period::Months(1)).unwrap();
    for (start, end) in [
        (d(2025, 2, 28), d(2025, 3, 31)),
        (d(2025, 2, 27), d(2025, 3, 27)),
        (d(2025, 4, 30), d(2025, 5, 30)),
    ] {
        let deposit = month.resolve(start).unwrap();
        assert_eq!(deposit.maturity_date, end);
        assert_eq!(
            deposit.year_fraction,
            f64::from(end.days() - start.days()) / 365.
        );
    }
}
