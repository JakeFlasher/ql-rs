//! IMM, ASX, and ECB date and futures-code cycle utilities (`ql/time/{imm,asx,ecb}`).

use crate::{Date, TimeError, Weekday};

const ALL_CYCLE_CODES: &[u8; 12] = b"FGHJKMNQUVXZ";
const MAIN_CYCLE_CODES: &[u8; 4] = b"HMUZ";

fn weekday_index_mon0(w: Weekday) -> i32 {
    match w {
        Weekday::Monday => 0,
        Weekday::Tuesday => 1,
        Weekday::Wednesday => 2,
        Weekday::Thursday => 3,
        Weekday::Friday => 4,
        Weekday::Saturday => 5,
        Weekday::Sunday => 6,
    }
}

fn nth_weekday_of_month(year: i32, month: u8, target: Weekday, nth: u8) -> Result<Date, TimeError> {
    let first = Date::from_ymd(year, month, 1)?;
    let offset = (weekday_index_mon0(target) - weekday_index_mon0(first.weekday())).rem_euclid(7);
    let day = 1 + offset + 7 * (i32::from(nth) - 1);
    Date::from_ymd(year, month, day as u8)
}

fn is_two_char_cycle_code(code: &str, main_cycle: bool) -> bool {
    let bytes = code.as_bytes();
    if bytes.len() != 2 || !bytes[1].is_ascii_digit() {
        return false;
    }
    let letter = bytes[0].to_ascii_uppercase();
    if main_cycle {
        MAIN_CYCLE_CODES.contains(&letter)
    } else {
        ALL_CYCLE_CODES.contains(&letter)
    }
}

fn parse_two_char_cycle_code(code: &str, err_msg: &'static str) -> Result<(u8, i32), TimeError> {
    if !is_two_char_cycle_code(code, false) {
        return Err(TimeError::InvalidCode(err_msg));
    }
    let bytes = code.as_bytes();
    let letter = bytes[0].to_ascii_uppercase();
    let month = ALL_CYCLE_CODES
        .iter()
        .position(|&c| c == letter)
        .map(|idx| (idx + 1) as u8)
        .ok_or(TimeError::InvalidCode(err_msg))?;
    let year_digit = i32::from(bytes[1] - b'0');
    Ok((month, year_digit))
}

fn format_two_char_cycle_code(date: Date) -> String {
    let (_, m, _) = date.ymd();
    let month_char = ALL_CYCLE_CODES[usize::from(m - 1)] as char;
    let year_digit = char::from(b'0' + (date.year().rem_euclid(10) as u8));
    let mut out = String::with_capacity(2);
    out.push(month_char);
    out.push(year_digit);
    out
}

fn next_cycle_date(
    date: Date,
    main_cycle: bool,
    target_weekday: Weekday,
    nth: u8,
) -> Result<Date, TimeError> {
    let (y, mut m, _) = date.ymd();
    if main_cycle {
        m = ((m - 1) / 3 + 1) * 3;
    }
    let candidate = nth_weekday_of_month(y, m, target_weekday, nth)?;
    if candidate > date {
        return Ok(candidate);
    }
    let step: i64 = if main_cycle { 3 } else { 1 };
    let next_idx = i64::from(y) * 12 + i64::from(m) - 1 + step;
    let ny = i32::try_from(next_idx.div_euclid(12)).map_err(|_| TimeError::OutOfRange)?;
    let nm = (next_idx.rem_euclid(12) + 1) as u8;
    nth_weekday_of_month(ny, nm, target_weekday, nth)
}

fn resolve_decade_cycle_date(
    code: &str,
    reference_date: Date,
    target_weekday: Weekday,
    nth: u8,
    err_msg: &'static str,
) -> Result<Date, TimeError> {
    let (month, digit) = parse_two_char_cycle_code(code, err_msg)?;
    let ref_year = reference_date.year();
    let decade_base = ref_year
        .checked_sub(ref_year.rem_euclid(10))
        .ok_or(TimeError::OutOfRange)?;
    let year = decade_base
        .checked_add(digit)
        .ok_or(TimeError::OutOfRange)?;
    let candidate = nth_weekday_of_month(year, month, target_weekday, nth)?;
    if candidate >= reference_date {
        Ok(candidate)
    } else {
        let next_decade_year = year.checked_add(10).ok_or(TimeError::OutOfRange)?;
        nth_weekday_of_month(next_decade_year, month, target_weekday, nth)
    }
}

/// International Money Market (IMM) 3rd-Wednesday dates and futures codes.
pub mod imm {
    use super::{
        Date, TimeError, Weekday, format_two_char_cycle_code, is_two_char_cycle_code,
        next_cycle_date, resolve_decade_cycle_date,
    };

    pub fn is_imm_date(date: Date, main_cycle: bool) -> bool {
        let (_, m, d) = date.ymd();
        date.weekday() == Weekday::Wednesday
            && (15..=21).contains(&d)
            && (!main_cycle || matches!(m, 3 | 6 | 9 | 12))
    }

    pub fn is_imm_code(code: &str, main_cycle: bool) -> bool {
        is_two_char_cycle_code(code, main_cycle)
    }

    pub fn imm_code(date: Date) -> Result<String, TimeError> {
        if !is_imm_date(date, false) {
            return Err(TimeError::InvalidCode("date is not an IMM date"));
        }
        Ok(format_two_char_cycle_code(date))
    }

    pub fn imm_date(code: &str, reference_date: Date) -> Result<Date, TimeError> {
        resolve_decade_cycle_date(
            code,
            reference_date,
            Weekday::Wednesday,
            3,
            "invalid IMM code",
        )
    }

    pub fn next_imm_date(date: Date, main_cycle: bool) -> Result<Date, TimeError> {
        next_cycle_date(date, main_cycle, Weekday::Wednesday, 3)
    }

    pub fn next_imm_date_from_code(
        code: &str,
        main_cycle: bool,
        reference_date: Date,
    ) -> Result<Date, TimeError> {
        let d = imm_date(code, reference_date)?;
        next_imm_date(d, main_cycle)
    }

    pub fn next_imm_code(date: Date, main_cycle: bool) -> Result<String, TimeError> {
        imm_code(next_imm_date(date, main_cycle)?)
    }

    pub fn next_imm_code_from_code(
        code: &str,
        main_cycle: bool,
        reference_date: Date,
    ) -> Result<String, TimeError> {
        imm_code(next_imm_date_from_code(code, main_cycle, reference_date)?)
    }
}

/// Australian Securities Exchange (ASX) 2nd-Friday dates and futures codes.
pub mod asx {
    use super::{
        Date, TimeError, Weekday, format_two_char_cycle_code, is_two_char_cycle_code,
        next_cycle_date, nth_weekday_of_month, resolve_decade_cycle_date,
    };

    pub fn is_asx_date(date: Date, main_cycle: bool) -> bool {
        let (_, m, d) = date.ymd();
        date.weekday() == Weekday::Friday
            && (8..=14).contains(&d)
            && (!main_cycle || matches!(m, 3 | 6 | 9 | 12))
    }

    pub fn is_asx_code(code: &str, main_cycle: bool) -> bool {
        is_two_char_cycle_code(code, main_cycle)
    }

    pub fn asx_code(date: Date) -> Result<String, TimeError> {
        if !is_asx_date(date, false) {
            return Err(TimeError::InvalidCode("date is not an ASX date"));
        }
        Ok(format_two_char_cycle_code(date))
    }

    pub fn asx_date_ym(year: i32, month: u8) -> Result<Date, TimeError> {
        nth_weekday_of_month(year, month, Weekday::Friday, 2)
    }

    pub fn asx_date(code: &str, reference_date: Date) -> Result<Date, TimeError> {
        resolve_decade_cycle_date(code, reference_date, Weekday::Friday, 2, "invalid ASX code")
    }

    pub fn next_asx_date(date: Date, main_cycle: bool) -> Result<Date, TimeError> {
        next_cycle_date(date, main_cycle, Weekday::Friday, 2)
    }

    pub fn next_asx_date_from_code(
        code: &str,
        main_cycle: bool,
        reference_date: Date,
    ) -> Result<Date, TimeError> {
        let d = asx_date(code, reference_date)?;
        next_asx_date(d, main_cycle)
    }

    pub fn next_asx_code(date: Date, main_cycle: bool) -> Result<String, TimeError> {
        asx_code(next_asx_date(date, main_cycle)?)
    }

    pub fn next_asx_code_from_code(
        code: &str,
        main_cycle: bool,
        reference_date: Date,
    ) -> Result<String, TimeError> {
        asx_code(next_asx_date_from_code(code, main_cycle, reference_date)?)
    }
}

/// European Central Bank (ECB) reserve maintenance period start dates and `MMMYY` codes.
pub mod ecb {
    use crate::{Date, TimeError};

    const MONTH_CODES: [&str; 12] = [
        "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
    ];

    // QuantLib serial numbers use the 1899-12-30 Excel/Lotus epoch (1970-01-01 == 25_569).
    const fn ql(serial: i32) -> Date {
        Date::from_days(serial - 25_569)
    }

    #[rustfmt::skip]
    const KNOWN_DATES: [Date; 232] = [
        // 2005
        ql(38371), ql(38391), ql(38420), ql(38455), ql(38483), ql(38511),
        ql(38546), ql(38574), ql(38602), ql(38637), ql(38665), ql(38692),
        // 2006
        ql(38735), ql(38756), ql(38784), ql(38819), ql(38847), ql(38883),
        ql(38910), ql(38938), ql(38966), ql(39001), ql(39029), ql(39064),
        // 2007
        ql(39099), ql(39127), ql(39155), ql(39190), ql(39217), ql(39246),
        ql(39274), ql(39302), ql(39337), ql(39365), ql(39400), ql(39428),
        // 2008
        ql(39463), ql(39491), ql(39519), ql(39554), ql(39582), ql(39610),
        ql(39638), ql(39673), ql(39701), ql(39729), ql(39764), ql(39792),
        // 2009
        ql(39834), ql(39855), ql(39883), ql(39911), ql(39946), ql(39974),
        ql(40002), ql(40037), ql(40065), ql(40100), ql(40128), ql(40155),
        // 2010
        ql(40198), ql(40219), ql(40247), ql(40282), ql(40310), ql(40345),
        ql(40373), ql(40401), ql(40429), ql(40464), ql(40492), ql(40520),
        // 2011
        ql(40562), ql(40583), ql(40611), ql(40646), ql(40674), ql(40709),
        ql(40737), ql(40765), ql(40800), ql(40828), ql(40856), ql(40891),
        // 2012
        ql(40926), ql(40954), ql(40982), ql(41010), ql(41038), ql(41073),
        ql(41101), ql(41129), ql(41164), ql(41192), ql(41227), ql(41255),
        // 2013
        ql(41290), ql(41318), ql(41346), ql(41374), ql(41402), ql(41437),
        ql(41465), ql(41493), ql(41528), ql(41556), ql(41591), ql(41619),
        // 2014
        ql(41654), ql(41682), ql(41710), ql(41738), ql(41773), ql(41801),
        ql(41829), ql(41864), ql(41892), ql(41920), ql(41955), ql(41983),
        // 2015
        ql(42032), ql(42074), ql(42116), ql(42165), ql(42207), ql(42256),
        ql(42305), ql(42347),
        // 2016
        ql(42396), ql(42445), ql(42487), ql(42529), ql(42578), ql(42627),
        ql(42669), ql(42718),
        // 2017
        ql(42760), ql(42809), ql(42858), ql(42900), ql(42942), ql(42991),
        ql(43040), ql(43089),
        // 2018
        ql(43131), ql(43167), ql(43216), ql(43265), ql(43307), ql(43356),
        ql(43398), ql(43447),
        // 2019
        ql(43495), ql(43537), ql(43572), ql(43628), ql(43677), ql(43726),
        ql(43768), ql(43817),
        // 2020
        ql(43859), ql(43908), ql(43957), ql(43992), ql(44034), ql(44090),
        ql(44139), ql(44181),
        // 2021
        ql(44223), ql(44272), ql(44314), ql(44363), ql(44405), ql(44454),
        ql(44503), ql(44552),
        // 2022
        ql(44601), ql(44636), ql(44671), ql(44727), ql(44769), ql(44818),
        ql(44867), ql(44916),
        // 2023
        ql(44965), ql(45007), ql(45056), ql(45098), ql(45140), ql(45189),
        ql(45231), ql(45280),
        // 2024
        ql(45322), ql(45364), ql(45399), ql(45455), ql(45497), ql(45553),
        ql(45588), ql(45644),
        // 2025
        ql(45693), ql(45728), ql(45770), ql(45819), ql(45868), ql(45917),
        ql(45966), ql(46014),
        // 2026
        ql(46064), ql(46106), ql(46148), ql(46190), ql(46232), ql(46281),
        ql(46330), ql(46379),
        // 2027
        ql(46428), ql(46470), ql(46513), ql(46554), ql(46596), ql(46645),
        ql(46694), ql(46743),
        // 2028
        ql(46792), ql(46841), ql(46883), ql(46918), ql(46960), ql(47009),
        ql(47044), ql(47100),
    ];

    fn parse_month_prefix(bytes: &[u8]) -> Option<u8> {
        let upper = [
            bytes[0].to_ascii_uppercase(),
            bytes[1].to_ascii_uppercase(),
            bytes[2].to_ascii_uppercase(),
        ];
        MONTH_CODES
            .iter()
            .position(|m| m.as_bytes() == upper)
            .map(|i| (i + 1) as u8)
    }

    fn parse_ecb_code_parts(code: &str) -> Result<(u8, i32), TimeError> {
        let bytes = code.as_bytes();
        if bytes.len() != 5 || !bytes[3].is_ascii_digit() || !bytes[4].is_ascii_digit() {
            return Err(TimeError::InvalidCode("invalid ECB code"));
        }
        let month =
            parse_month_prefix(&bytes[..3]).ok_or(TimeError::InvalidCode("invalid ECB code"))?;
        let yy = i32::from(bytes[3] - b'0') * 10 + i32::from(bytes[4] - b'0');
        Ok((month, yy))
    }

    pub const fn ecb_known_dates() -> &'static [Date] {
        &KNOWN_DATES
    }

    pub fn is_ecb_code(code: &str) -> bool {
        parse_ecb_code_parts(code).is_ok()
    }

    fn slice_is_date(dates: &[Date], date: Date) -> bool {
        dates.binary_search(&date).is_ok()
    }

    fn slice_next_date(dates: &[Date], date: Date) -> Result<Date, TimeError> {
        slice_next_dates(dates, date).map(|s| s[0])
    }

    fn slice_next_dates(dates: &[Date], date: Date) -> Result<&[Date], TimeError> {
        let idx = dates.partition_point(|&d| d <= date);
        if idx >= dates.len() {
            Err(TimeError::OutOfRange)
        } else {
            Ok(&dates[idx..])
        }
    }

    pub fn is_ecb_date(date: Date) -> bool {
        slice_is_date(&KNOWN_DATES, date)
    }

    pub fn next_ecb_date(date: Date) -> Result<Date, TimeError> {
        slice_next_date(&KNOWN_DATES, date)
    }

    pub fn next_ecb_dates(date: Date) -> Result<&'static [Date], TimeError> {
        slice_next_dates(&KNOWN_DATES, date)
    }

    pub fn ecb_date_ym(year: i32, month: u8) -> Result<Date, TimeError> {
        let first = Date::from_ymd(year, month, 1)?;
        next_ecb_date(first.add_days(-1))
    }

    pub fn ecb_date(code: &str, reference_date: Date) -> Result<Date, TimeError> {
        let (month, yy) = parse_ecb_code_parts(code)?;
        let ref_year = reference_date.year();
        let century = ref_year
            .checked_sub(ref_year.rem_euclid(100))
            .ok_or(TimeError::OutOfRange)?;
        let year = century.checked_add(yy).ok_or(TimeError::OutOfRange)?;
        ecb_date_ym(year, month)
    }

    pub fn ecb_code(date: Date) -> Result<String, TimeError> {
        if !is_ecb_date(date) {
            return Err(TimeError::InvalidCode(
                "date is not an ECB maintenance date",
            ));
        }
        let (y, m, _) = date.ymd();
        Ok(format!(
            "{}{:02}",
            MONTH_CODES[usize::from(m - 1)],
            y.rem_euclid(100)
        ))
    }

    pub fn next_ecb_date_from_code(code: &str, reference_date: Date) -> Result<Date, TimeError> {
        next_ecb_date(ecb_date(code, reference_date)?)
    }

    pub fn next_ecb_code(date: Date) -> Result<String, TimeError> {
        ecb_code(next_ecb_date(date)?)
    }

    pub fn next_ecb_code_from_code(code: &str) -> Result<String, TimeError> {
        let (month, yy) = parse_ecb_code_parts(code)?;
        let (next_m, next_yy) = if month == 12 {
            (1usize, (yy + 1) % 100)
        } else {
            (usize::from(month) + 1, yy)
        };
        Ok(format!("{}{:02}", MONTH_CODES[next_m - 1], next_yy))
    }

    /// Value-owned ECB maintenance schedule supporting local `add_date` / `remove_date`
    /// overrides without mutating global process state.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub struct EcbSchedule {
        dates: Vec<Date>,
    }

    impl Default for EcbSchedule {
        fn default() -> Self {
            Self::known()
        }
    }

    impl EcbSchedule {
        pub fn known() -> Self {
            Self {
                dates: KNOWN_DATES.to_vec(),
            }
        }

        pub fn dates(&self) -> &[Date] {
            &self.dates
        }

        pub fn add_date(&mut self, date: Date) {
            if let Err(idx) = self.dates.binary_search(&date) {
                self.dates.insert(idx, date);
            }
        }

        pub fn remove_date(&mut self, date: Date) -> bool {
            if let Ok(idx) = self.dates.binary_search(&date) {
                self.dates.remove(idx);
                true
            } else {
                false
            }
        }

        pub fn is_ecb_date(&self, date: Date) -> bool {
            slice_is_date(&self.dates, date)
        }

        pub fn next_date(&self, date: Date) -> Result<Date, TimeError> {
            slice_next_date(&self.dates, date)
        }

        pub fn next_dates(&self, date: Date) -> Result<&[Date], TimeError> {
            slice_next_dates(&self.dates, date)
        }
    }
}

pub use asx::{
    asx_code, asx_date, asx_date_ym, is_asx_code, is_asx_date, next_asx_code,
    next_asx_code_from_code, next_asx_date, next_asx_date_from_code,
};
pub use ecb::{
    EcbSchedule, ecb_code, ecb_date, ecb_date_ym, ecb_known_dates, is_ecb_code, is_ecb_date,
    next_ecb_code, next_ecb_code_from_code, next_ecb_date, next_ecb_date_from_code, next_ecb_dates,
};
pub use imm::{
    imm_code, imm_date as imm_date_from_code, is_imm_code, is_imm_date, next_imm_code,
    next_imm_code_from_code, next_imm_date, next_imm_date_from_code,
};
