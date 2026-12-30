use ql_curves::{RateIndex, RateIndexError};
use ql_time::{BitsetCalendar, Date, EuropeanMarket, Period};

fn d(year: i32, month: u8, day: u8) -> Date {
    Date::from_ymd(year, month, day).unwrap()
}

#[test]
fn pribor_uses_czech_banking_days_during_prague_exchange_closures() {
    // CNB reported fixings on all three dates. The PSE was closed.
    let pse = BitsetCalendar::european(EuropeanMarket::PragueExchange);
    let overnight = RateIndex::pribor(Period::Days(1)).unwrap();
    for day in [d(2004, 1, 2), d(2004, 12, 31), d(2025, 12, 31)] {
        assert!(!pse.is_business_day(day));
        let obs = overnight.resolve(day).unwrap();
        assert_eq!(obs.publication_date, day);
        assert_eq!(obs.value_date, day);
    }
    let term = RateIndex::pribor(Period::Months(3)).unwrap();
    let deposit = term.resolve(d(2025, 12, 29)).unwrap();
    assert_eq!(deposit.value_date, d(2025, 12, 31));
    assert_eq!(deposit.maturity_date, d(2026, 3, 31));
    assert_eq!(
        term.fixing_date(deposit.value_date).unwrap(),
        deposit.fixing_date
    );
    assert_eq!(
        overnight.resolve(d(2026, 12, 31)).unwrap().maturity_date,
        d(2027, 1, 4)
    );
}

#[test]
fn bubor_observes_viber_working_saturdays_and_relocated_weekdays() {
    // MNB BUBOR fixing regulation, Hungarian banking day and Article 3.
    let overnight = RateIndex::bubor(Period::Days(1)).unwrap();
    let term = RateIndex::bubor(Period::Months(3)).unwrap();
    for (thursday, saturday, monday) in [
        (d(2024, 8, 1), d(2024, 8, 3), d(2024, 8, 5)),
        (d(2025, 5, 15), d(2025, 5, 17), d(2025, 5, 19)),
        (d(2026, 1, 8), d(2026, 1, 10), d(2026, 1, 12)),
    ] {
        assert_eq!(term.value_date(thursday).unwrap(), saturday);
        assert_eq!(term.fixing_date(saturday).unwrap(), thursday);
        let obs = overnight.resolve(saturday).unwrap();
        assert_eq!(obs.publication_date, saturday);
        assert_eq!(obs.maturity_date, monday);
        assert_eq!(obs.year_fraction, 2.0 / 360.0);
    }
    for day in [
        d(2024, 8, 19),
        d(2025, 5, 2),
        d(2026, 1, 2),
        d(2026, 12, 12), // revised VIBER calendar dated November 16
        d(2027, 12, 24),
    ] {
        assert_eq!(
            term.resolve(day),
            Err(RateIndexError::InvalidFixingDate(day))
        );
    }
}

#[test]
fn robor_uses_statutory_holidays_and_can_fix_while_the_exchange_is_closed() {
    let bvb = BitsetCalendar::european(EuropeanMarket::BucharestExchange);
    let overnight = RateIndex::robor(Period::Days(1)).unwrap();
    // Romanian Labour Code art. 139. These holidays were added in stages.
    for (open, closed) in [
        (d(2008, 8, 15), d(2011, 8, 15)),
        (d(2011, 11, 30), d(2012, 11, 30)),
        (d(2014, 1, 24), d(2017, 1, 24)),
    ] {
        assert_eq!(overnight.resolve(open).unwrap().value_date, open);
        assert_eq!(
            overnight.resolve(closed),
            Err(RateIndexError::InvalidFixingDate(closed))
        );
    }
    let eve = d(2024, 12, 24);
    assert!(!bvb.is_business_day(eve));
    assert_eq!(
        overnight.resolve(eve).unwrap().maturity_date,
        d(2024, 12, 27)
    );
}
