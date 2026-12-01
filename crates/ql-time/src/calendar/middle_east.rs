use super::{
    BitsetCalendar, Date, END_DAY, START_DAY, WEEKEND_MASK_SAT_SUN, Weekday, easter_sunday,
    weekday_bit,
};
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IsraelMarket {
    Settlement,
    Tase,
    Shir,
    Telbor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SaudiArabiaMarket {
    Tadawul,
}

// Published Jewish holiday anchor dates (MMDD) for 2000..=2050.
#[rustfmt::skip]
const ISRAEL_PURIM_2000_2050: [u16; 51] = [
    321, 309, 226, 318, 307, 325, 314, 304, 321, 310, // 2000–2009
    228, 320, 308, 224, 316, 305, 324, 312, 301, 321, // 2010–2019
    310, 226, 317, 307, 324, 314, 303, 323, 312, 301, // 2020–2029
    319, 309, 226, 315, 305, 325, 313, 301, 321, 310, // 2030–2039
    228, 317, 306, 326, 313, 303, 322, 312, 228, 318, // 2040–2049
    308, // 2050
];

#[rustfmt::skip]
const ISRAEL_PASSOVER_2000_2050: [u16; 51] = [
    420, 408, 328, 417, 406, 424, 413, 403, 420, 409, // 2000–2009
    330, 419, 407, 326, 415, 404, 423, 411, 331, 420, // 2010–2019
    409, 328, 416, 406, 423, 413, 402, 422, 411, 331, // 2020–2029
    418, 408, 327, 414, 404, 424, 412, 331, 420, 409, // 2030–2039
    329, 416, 405, 425, 412, 402, 421, 411, 329, 417, // 2040–2049
    407, // 2050
];

#[rustfmt::skip]
const ISRAEL_INDEPENDENCE_2000_2050: [u16; 51] = [
    510, 426, 417, 507, 427, 512, 503, 424, 508, 429, // 2000–2009
    420, 510, 426, 416, 506, 423, 512, 502, 419, 509, // 2010–2019
    429, 415, 505, 426, 514, 501, 422, 512, 502, 419, // 2020–2029
    508, 429, 415, 504, 425, 515, 501, 421, 510, 428, // 2030–2039
    418, 507, 424, 514, 503, 420, 510, 501, 416, 506, // 2040–2049
    427, // 2050
];

#[rustfmt::skip]
const ISRAEL_SHAVUOT_2000_2050: [u16; 51] = [
    609, 528, 517, 606, 526, 613, 602, 523, 609, 529, // 2000–2009
    519, 608, 527, 515, 604, 524, 612, 531, 520, 609, // 2010–2019
    529, 517, 605, 526, 612, 602, 522, 611, 531, 520, // 2020–2029
    607, 528, 516, 603, 524, 613, 601, 520, 609, 529, // 2030–2039
    518, 605, 525, 614, 601, 522, 610, 531, 518, 606, // 2040–2049
    527, // 2050
];

#[rustfmt::skip]
const ISRAEL_FAST_DAY_2000_2050: [u16; 51] = [
    810, 729, 718, 807, 727, 814, 803, 724, 810, 730, // 2000–2009
    720, 809, 729, 716, 805, 726, 814, 801, 722, 811, // 2010–2019
    730, 718, 807, 727, 813, 803, 723, 812, 801, 722, // 2020–2029
    808, 729, 718, 804, 725, 814, 803, 721, 810, 731, // 2030–2039
    719, 806, 727, 816, 802, 723, 812, 801, 719, 808, // 2040–2049
    728, // 2050
];

#[rustfmt::skip]
const ISRAEL_NEW_YEAR_2000_2050: [u16; 51] = [
    930,  917, 907, 927, 916, 1004, 923, 913, 930, 919, // 2000–2009
    909,  929, 917, 905, 925, 914,  1003, 921, 910, 930, // 2010–2019
    919,  907, 926, 916, 1003, 923, 912, 1002, 921, 910, // 2020–2029
    928,  918, 906, 924, 914, 1004, 922, 910, 930, 919, // 2030–2039
    908,  926, 915, 1005, 922, 912, 1001, 921, 908, 927, // 2040–2049
    917, // 2050
];

type Ymd = (i32, u8, u8);
type YmdRange = (Ymd, Ymd);

// Tadawul Eid al-Adha and Eid al-Fitr inclusive Gregorian holiday windows.
#[rustfmt::skip]
const TADAWUL_EID_AL_ADHA: [YmdRange; 33] = [
    ((1998, 4, 6),   (1998, 4, 11)),
    ((1999, 3, 26),  (1999, 3, 31)),
    ((2000, 3, 15),  (2000, 3, 20)),
    ((2001, 3, 4),   (2001, 3, 9)),
    ((2002, 2, 22),  (2002, 2, 27)),
    ((2003, 2, 11),  (2003, 2, 16)),
    ((2004, 1, 31),  (2004, 2, 5)),
    ((2005, 1, 20),  (2005, 1, 25)),
    ((2006, 1, 9),   (2006, 1, 14)),
    ((2006, 12, 30), (2007, 1, 4)),
    ((2007, 12, 19), (2007, 12, 24)),
    ((2008, 12, 7),  (2008, 12, 12)),
    ((2009, 11, 26), (2009, 12, 1)),
    ((2010, 11, 15), (2010, 11, 20)),
    ((2011, 11, 5),  (2011, 11, 10)),
    ((2012, 10, 25), (2012, 11, 3)),
    ((2013, 10, 11), (2013, 10, 19)),
    ((2014, 10, 3),  (2014, 10, 11)),
    ((2015, 9, 22),  (2015, 9, 27)),
    ((2016, 9, 10),  (2016, 9, 15)),
    ((2017, 8, 31),  (2017, 9, 5)),
    ((2018, 8, 22),  (2018, 8, 27)),
    ((2019, 8, 11),  (2019, 8, 16)),
    ((2020, 7, 30),  (2020, 8, 4)),
    ((2021, 7, 19),  (2021, 7, 24)),
    ((2022, 7, 9),   (2022, 7, 14)),
    ((2023, 6, 23),  (2023, 7, 1)),
    ((2024, 6, 14),  (2024, 6, 22)),
    ((2025, 6, 5),   (2025, 6, 10)),
    ((2026, 5, 22),  (2026, 5, 30)),
    ((2027, 5, 16),  (2027, 5, 20)),
    ((2028, 5, 3),   (2028, 5, 9)),
    ((2029, 4, 22),  (2029, 4, 26)),
];

#[rustfmt::skip]
const TADAWUL_EID_AL_FITR: [YmdRange; 29] = [
    ((2001, 12, 15), (2001, 12, 20)),
    ((2002, 12, 4),  (2002, 12, 9)),
    ((2003, 11, 24), (2003, 11, 29)),
    ((2004, 11, 12), (2004, 11, 17)),
    ((2005, 11, 2),  (2005, 11, 7)),
    ((2006, 10, 22), (2006, 10, 27)),
    ((2007, 10, 11), (2007, 10, 16)),
    ((2008, 9, 29),  (2008, 10, 4)),
    ((2009, 9, 19),  (2009, 9, 24)),
    ((2010, 9, 9),   (2010, 9, 14)),
    ((2011, 8, 29),  (2011, 9, 3)),
    ((2012, 8, 16),  (2012, 8, 24)),
    ((2013, 8, 6),   (2013, 8, 12)),
    ((2014, 7, 25),  (2014, 8, 3)),
    ((2015, 7, 18),  (2015, 7, 21)),
    ((2016, 7, 5),   (2016, 7, 10)),
    ((2017, 6, 24),  (2017, 6, 29)),
    ((2018, 6, 14),  (2018, 6, 19)),
    ((2019, 6, 3),   (2019, 6, 8)),
    ((2020, 5, 23),  (2020, 5, 28)),
    ((2021, 5, 12),  (2021, 5, 17)),
    ((2022, 5, 1),   (2022, 5, 6)),
    ((2023, 4, 17),  (2023, 4, 25)),
    ((2024, 4, 4),   (2024, 4, 14)),
    ((2025, 3, 27),  (2025, 4, 2)),
    ((2026, 3, 17),  (2026, 3, 23)),
    ((2027, 3, 7),   (2027, 3, 11)),
    ((2028, 2, 27),  (2028, 3, 2)),
    ((2029, 2, 12),  (2029, 2, 18)),
];

fn anchor_date(year: i32, md: u16) -> Date {
    Date::from_ymd(year, (md / 100) as u8, (md % 100) as u8).expect("valid tabulated date")
}

fn close_range(c: &mut BitsetCalendar, start: Ymd, end: Ymd) {
    let lo = Date::from_ymd(start.0, start.1, start.2).expect("valid range start");
    let hi = Date::from_ymd(end.0, end.1, end.2).expect("valid range end");
    for day in lo.days()..=hi.days() {
        c.set(Date::from_days(day), false);
    }
}

impl BitsetCalendar {
    pub fn israel(market: IsraelMarket) -> Self {
        match market {
            IsraelMarket::Settlement | IsraelMarket::Tase => Self::israel_tase(),
            IsraelMarket::Telbor => Self::israel_telbor(),
            IsraelMarket::Shir => Self::israel_shir(),
        }
    }

    pub fn israel_settlement() -> Self {
        Self::israel_tase()
    }

    /// Tel Aviv Stock Exchange (TASE) calendar: Friday/Saturday weekend prior to
    /// 2026-01-05, transitioning to Saturday/Sunday weekend from 2026-01-05 onward.
    pub fn israel_tase() -> Self {
        let mut c = Self::new("Tel Aviv stock exchange");
        c.weekend_mask = WEEKEND_MASK_SAT_SUN;
        let switch = Date::from_ymd(2026, 1, 5).expect("valid switch date");
        for day in START_DAY..=END_DAY {
            let d = Date::from_days(day);
            let weekend = if d >= switch {
                matches!(d.weekday(), Weekday::Saturday | Weekday::Sunday)
            } else {
                matches!(d.weekday(), Weekday::Friday | Weekday::Saturday)
            };
            if !weekend {
                c.set(d, true);
            }
        }
        for i in 0..51 {
            let y = 2000 + i as i32;
            let purim = anchor_date(y, ISRAEL_PURIM_2000_2050[i]);
            let passover = anchor_date(y, ISRAEL_PASSOVER_2000_2050[i]);
            let indep = anchor_date(y, ISRAEL_INDEPENDENCE_2000_2050[i]);
            let shavuot = anchor_date(y, ISRAEL_SHAVUOT_2000_2050[i]);
            let fast = anchor_date(y, ISRAEL_FAST_DAY_2000_2050[i]);
            let rosh = anchor_date(y, ISRAEL_NEW_YEAR_2000_2050[i]);

            c.set(purim, false);
            let passover_eve = passover.add_days(-1);
            if passover_eve.year() <= 2020 {
                c.set(passover_eve, false);
            }
            c.set(passover, false);
            c.set(passover.add_days(5), false);
            c.set(passover.add_days(6), false);

            c.set(indep.add_days(-1), false); // Memorial Day
            c.set(indep, false);

            let shavuot_eve = shavuot.add_days(-1);
            if shavuot_eve.year() <= 2020 {
                c.set(shavuot_eve, false);
            }
            c.set(shavuot, false);
            c.set(fast, false);

            let rosh_eve = rosh.add_days(-1);
            if rosh_eve.year() <= 2019 {
                c.set(rosh_eve, false);
            }
            for offset in [0, 1, 8, 9, 13, 14, 20, 21] {
                c.set(rosh.add_days(offset), false);
            }
        }
        c
    }

    pub fn israel_telbor() -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("Telbor fixing calendar");
        for y in Self::START.year()..=Self::END.year() {
            c.add_fixed(y, 1, 1);
            c.add_fixed(y, 12, 25);
            if y >= 2000 && y != 2020 {
                c.add_fixed(y, 12, 26);
            }
            if y != 2002 && y != 2012 {
                c.last_weekday(y, 5, Weekday::Monday);
            }
        }
        for i in 0..51 {
            let y = 2000 + i as i32;
            let purim = anchor_date(y, ISRAEL_PURIM_2000_2050[i]);
            let passover = anchor_date(y, ISRAEL_PASSOVER_2000_2050[i]);
            let indep = anchor_date(y, ISRAEL_INDEPENDENCE_2000_2050[i]);
            let shavuot = anchor_date(y, ISRAEL_SHAVUOT_2000_2050[i]);
            let fast = anchor_date(y, ISRAEL_FAST_DAY_2000_2050[i]);
            let rosh = anchor_date(y, ISRAEL_NEW_YEAR_2000_2050[i]);

            c.set(purim, false);
            c.set(purim.add_days(1), false);
            c.set(passover.add_days(-1), false);
            c.set(passover, false);
            c.set(passover.add_days(6), false);
            c.set(indep, false);
            c.set(shavuot, false);
            c.set(fast, false);
            for offset in [0, 1, 9, 14, 21] {
                c.set(rosh.add_days(offset), false);
            }
        }
        for (y, m, d) in [
            (2019, 4, 9),
            (2019, 4, 22),
            (2019, 5, 27),
            (2019, 9, 17),
            (2020, 3, 2),
            (2020, 4, 10),
            (2020, 4, 13),
            (2020, 5, 8),
            (2020, 5, 25),
        ] {
            c.add_fixed(y, m, d);
        }
        c
    }

    pub fn israel_shir() -> Self {
        let mut c = Self::weekend_only();
        c.name = Arc::from("SHIR fixing calendar");
        for y in Self::START.year()..=Self::END.year() {
            c.add_fixed(y, 1, 1);
            c.set(easter_sunday(y).add_days(-2), false); // Good Friday
            if y != 2022 {
                c.last_weekday(y, 5, Weekday::Monday);
            }
            c.add_fixed(y, 12, 25);
            c.add_fixed(y, 12, 26);
        }
        for i in 0..51 {
            let y = 2000 + i as i32;
            let purim = anchor_date(y, ISRAEL_PURIM_2000_2050[i]);
            let passover = anchor_date(y, ISRAEL_PASSOVER_2000_2050[i]);
            let indep = anchor_date(y, ISRAEL_INDEPENDENCE_2000_2050[i]);
            let shavuot = anchor_date(y, ISRAEL_SHAVUOT_2000_2050[i]);
            let fast = anchor_date(y, ISRAEL_FAST_DAY_2000_2050[i]);
            let rosh = anchor_date(y, ISRAEL_NEW_YEAR_2000_2050[i]);

            c.set(purim, false);
            c.set(purim.add_days(1), false);
            c.set(passover.add_days(-1), false);
            c.set(passover, false);
            c.set(passover.add_days(6), false);
            c.set(indep, false);
            c.set(shavuot, false);
            c.set(fast, false);
            for offset in [-1, 0, 1, 8, 9, 14, 21] {
                c.set(rosh.add_days(offset), false);
            }
        }
        for (y, m, d) in [
            (2022, 6, 3),
            (2022, 11, 1),
            (2023, 1, 2),
            (2023, 4, 10),
            (2024, 2, 27),
        ] {
            c.add_fixed(y, m, d);
        }
        c
    }

    pub fn saudi_arabia(market: SaudiArabiaMarket) -> Self {
        match market {
            SaudiArabiaMarket::Tadawul => Self::saudi_arabia_tadawul(),
        }
    }

    /// Saudi Exchange (Tadawul) calendar: Thursday/Friday weekend through 2013-06-28,
    /// Friday/Saturday weekend from 2013-06-29 onward, plus National Day, Founding Day,
    /// and published Eid al-Fitr / Eid al-Adha closures.
    pub fn saudi_arabia_tadawul() -> Self {
        let fri_sat = weekday_bit(Weekday::Friday) | weekday_bit(Weekday::Saturday);
        let mut c = Self::new("Tadawul");
        c.weekend_mask = fri_sat;
        let switch = Date::from_ymd(2013, 6, 29).expect("valid switch date");
        for day in START_DAY..=END_DAY {
            let d = Date::from_days(day);
            let weekend = if d < switch {
                matches!(d.weekday(), Weekday::Thursday | Weekday::Friday)
            } else {
                matches!(d.weekday(), Weekday::Friday | Weekday::Saturday)
            };
            if !weekend {
                c.set(d, true);
            }
        }
        for y in Self::START.year()..=Self::END.year() {
            c.add_fixed(y, 9, 23); // National Day
            if y >= 2022 {
                // Founding Day (Feb 22, moved to Sunday when on Fri/Sat).
                let feb22 = Date::from_ymd(y, 2, 22).expect("valid date");
                c.set(feb22, false);
                match feb22.weekday() {
                    Weekday::Friday => c.set(feb22.add_days(2), false),
                    Weekday::Saturday => c.set(feb22.add_days(1), false),
                    _ => {}
                }
            }
        }
        c.add_fixed(2011, 2, 26);
        c.add_fixed(2011, 3, 19);
        for &(start, end) in &TADAWUL_EID_AL_ADHA {
            close_range(&mut c, start, end);
        }
        for &(start, end) in &TADAWUL_EID_AL_FITR {
            close_range(&mut c, start, end);
        }
        c
    }
}
