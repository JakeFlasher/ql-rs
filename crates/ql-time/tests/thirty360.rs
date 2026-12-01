use ql_time::{Date, DayCounter, Thirty360Convention as C};

fn date((y, m, d): (i32, u8, u8)) -> Date {
    Date::from_ymd(y, m, d).unwrap()
}

#[test]
fn ordered_endpoint_and_maturity_adjustments() {
    // Integer numerators from QuantLib Thirty360, rev. deb55dc.
    for (from, to, at_maturity, expected) in [
        (
            (2007, 2, 28),
            (2007, 8, 31),
            false,
            [180, 183, 182, 180, 183, 180],
        ),
        (
            (2007, 8, 31),
            (2007, 2, 28),
            false,
            [-182, -182, -182, -180, -182, -180],
        ),
        (
            (2012, 2, 28),
            (2012, 3, 31),
            false,
            [33, 33, 32, 30, 33, 32],
        ),
        (
            (2011, 8, 31),
            (2012, 2, 29),
            false,
            [179, 179, 179, 180, 179, 180],
        ),
        (
            (2011, 8, 31),
            (2012, 2, 29),
            true,
            [179, 179, 179, 180, 179, 179],
        ),
        ((2012, 2, 29), (2012, 2, 29), true, [0, 0, 0, 0, 0, -1]),
        (
            (2012, 2, 29),
            (2013, 2, 28),
            false,
            [360, 359, 359, 360, 359, 360],
        ),
        ((2013, 12, 29), (2013, 12, 31), false, [2, 2, 1, 1, 2, 1]),
    ] {
        let (a, b) = (date(from), date(to));
        let conventions = [
            C::Us,
            C::BondBasis,
            C::European,
            C::Italian,
            C::Nasd,
            C::Isda {
                termination: at_maturity.then_some(b),
            },
        ];
        for (c, days) in conventions.into_iter().zip(expected) {
            let dc = DayCounter::Thirty360(c);
            assert_eq!(dc.day_count(a, b), days, "{c:?}, {from:?} -> {to:?}");
            assert_eq!(dc.year_fraction(a, b, None, None), f64::from(days) / 360.0);
        }
    }
}

#[test]
fn legacy_count_is_elapsed_and_fraction_is_signed() {
    let a = date((2007, 2, 28));
    let b = date((2007, 8, 31));
    for (dc, adjusted) in [
        (DayCounter::Thirty360Us, 180),
        (DayCounter::Thirty360Euro, 182),
        (DayCounter::Thirty360Isda, 180),
    ] {
        assert_eq!(dc.day_count(a, b), 184);
        assert_eq!(dc.day_count(b, a), -184);
        assert_eq!(
            dc.year_fraction(a, b, None, None),
            f64::from(adjusted) / 360.0
        );
        assert_eq!(
            dc.year_fraction(b, a, None, None),
            -f64::from(adjusted) / 360.0
        );
    }
}

#[test]
fn only_the_narrow_count_saturates() {
    let (a, b) = (Date::from_days(i32::MIN), Date::from_days(i32::MAX));
    let dc = DayCounter::Thirty360(C::European);
    let wide = C::European.day_count(a, b);
    assert!(wide > i64::from(i32::MAX));
    assert_eq!(dc.day_count(a, b), i32::MAX);
    assert_eq!(dc.day_count(b, a), i32::MIN);
    assert_eq!(dc.year_fraction(a, b, None, None), wide as f64 / 360.0);
    assert_eq!(dc.year_fraction(b, a, None, None), -(wide as f64) / 360.0);
    assert_eq!(
        DayCounter::Thirty360Euro.year_fraction(a, b, None, None),
        f64::from(i32::MAX) / 360.0
    );
}
