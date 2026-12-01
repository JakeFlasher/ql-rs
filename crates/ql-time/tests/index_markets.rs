use ql_time::{BitsetCalendar as C, BusinessDayConvention::Following, Date, Period};

fn d(n: i32) -> Date {
    Date::from_ymd(n / 10000, (n / 100 % 100) as u8, (n % 100) as u8).unwrap()
}

#[test]
fn japanese_holiday_regimes_and_swiss_deposit_maturities() {
    let japan = C::japan();
    for (ymd, open) in [
        (19840504, true),
        (19880504, false), // Golden Week's bridging holiday
        (19990111, true),
        (19990115, false),
        (20000110, false), // Coming of Age Day
        (20080923, false),
        (20090922, false), // equinox and the intervening Tuesday
        (20190430, false),
        (20191022, false), // abdication and enthronement
        (20210809, false),
        (20211011, true), // moved Mountain Day and Sports Day
    ] {
        assert_eq!(japan.is_business_day(d(ymd)), open, "{ymd}");
    }
    let swiss = C::switzerland();
    for (ymd, open) in [(20240509, false), (20240520, false), (20210802, true)] {
        assert_eq!(swiss.is_business_day(d(ymd)), open, "{ymd}");
    }
    // TONA and SARON have different maturity dates for the same July 21 fixing.
    for (cal, maturity) in [(&japan, 20210726), (&swiss, 20210722)] {
        assert_eq!(
            cal.try_advance(d(20210721), Period::Days(1), Following, false)
                .unwrap(),
            d(maturity)
        );
    }
}

#[test]
fn federal_reserve_and_historical_libor_observance() {
    let (fedwire, libor, sofr) = (C::us_federal_reserve(), C::us_libor_impact(), C::us_sofr());
    for (ymd, fed, libor_day, sofr_day) in [
        (19820118, true, true, true),
        (19830117, false, false, false), // MLK before/after
        (20220415, true, true, false),   // Good Friday
        (20211231, true, false, true),   // Saturday New Year
        (20210705, false, true, false),  // Sunday Independence Day
        (20150703, true, true, false),   // Saturday Independence Day
        (20231110, true, false, true),   // Saturday Veterans Day
        (20220620, false, false, false),
    ] {
        let x = d(ymd);
        assert_eq!(
            (
                fedwire.is_business_day(x),
                libor.is_business_day(x),
                sofr.is_business_day(x)
            ),
            (fed, libor_day, sofr_day),
            "{ymd}"
        );
    }
    let london = C::uk_settlement();
    let joint = london.join_holidays(&libor, "USD LIBOR");
    for fix in [20140702, 20140703] {
        let settlement = london
            .try_advance(d(fix), Period::Days(2), Following, false)
            .unwrap();
        assert_eq!(
            joint.try_adjust(settlement, Following).unwrap(),
            d(20140707)
        );
    }
}
#[test]
fn taiwan_stock_exchange_closures_include_settlement_only_days() {
    let c = C::taiwan_tsec();
    for (ymd, open) in [
        (20020208, true),
        (20020211, false),
        (20250929, false),
        (20271025, false),
        (20270201, true),
        (20270202, false),
        (20270203, false),
        (20270210, false),
        (20270211, true),
        (20270301, false),
        (20270406, false),
        (20270609, false),
        (20270915, false),
        (20271231, false),
    ] {
        assert_eq!(c.is_business_day(d(ymd)), open, "{ymd}");
    }
    assert_eq!(
        c.try_advance(d(20270201), Period::Days(1), Following, false)
            .unwrap(),
        d(20270211)
    );
}
