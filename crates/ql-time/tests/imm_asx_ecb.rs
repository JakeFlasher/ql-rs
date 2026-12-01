use ql_time::{
    Date, EcbSchedule, TimeError, asx, ecb, ecb_code, ecb_date, ecb_date_ym, ecb_known_dates, imm,
    imm_code, imm_date, imm_date_from_code, is_asx_code, is_asx_date, is_ecb_code, is_ecb_date,
    is_imm_code, is_imm_date, next_asx_code, next_asx_code_from_code, next_asx_date,
    next_asx_date_from_code, next_ecb_code, next_ecb_code_from_code, next_ecb_date, next_ecb_dates,
    next_imm_code, next_imm_code_from_code, next_imm_date, next_imm_date_from_code,
};

fn d(y: i32, m: u8, day: u8) -> Date {
    Date::from_ymd(y, m, day).unwrap()
}

const CODES_40: [&str; 48] = [
    "F0", "G0", "H0", "J0", "K0", "M0", "N0", "Q0", "U0", "V0", "X0", "Z0", "F1", "G1", "H1", "J1",
    "K1", "M1", "N1", "Q1", "U1", "V1", "X1", "Z1", "F2", "G2", "H2", "J2", "K2", "M2", "N2", "Q2",
    "U2", "V2", "X2", "Z2", "F3", "G3", "H3", "J3", "K3", "M3", "N3", "Q3", "U3", "V3", "X3", "Z3",
];

#[test]
fn imm_and_asx_cycles_roundtrip_and_match_quantlib() {
    // Preserve legacy `imm_date(year, month)` alongside `imm::imm_date(code, ref)`.
    assert_eq!(imm_date(2013, 3).unwrap(), d(2013, 3, 20));
    assert_eq!(imm::imm_date("H3", d(2010, 1, 1)).unwrap(), d(2013, 3, 20));
    assert_eq!(
        imm_date_from_code("h3", d(2010, 1, 1)).unwrap(),
        d(2013, 3, 20)
    );
    assert_eq!(imm_code(d(2013, 3, 20)).unwrap(), "H3");

    assert!(is_imm_code("H3", true));
    assert!(!is_imm_code("F3", true));
    assert!(is_imm_code("F3", false));
    assert!(!is_imm_code("A3", false));
    assert!(!is_imm_code("H23", false));

    assert!(is_asx_code("M5", true));
    assert!(!is_asx_code("F5", true));
    assert!(is_asx_code("F5", false));

    // ASX specific cases from QuantLib test-suite/dates.cpp.
    let jan12_2024 = d(2024, 1, 12);
    assert!(is_asx_date(jan12_2024, false));
    assert!(!is_asx_date(jan12_2024, true));
    assert_eq!(
        next_asx_date_from_code("F2", false, d(2000, 1, 1)).unwrap(),
        d(2002, 2, 8)
    );
    assert_eq!(
        next_asx_date_from_code("K3", true, d(2014, 1, 1)).unwrap(),
        d(2023, 6, 9)
    );
    assert_eq!(next_asx_code(d(2024, 1, 1), false).unwrap(), "F4");
    assert_eq!(next_asx_code(d(2024, 1, 15), false).unwrap(), "G4");
    assert_eq!(next_asx_code(d(2024, 1, 15), true).unwrap(), "H4");
    assert_eq!(
        next_asx_code_from_code("F4", false, d(2020, 1, 1)).unwrap(),
        "G4"
    );
    assert_eq!(
        next_asx_code_from_code("Z4", true, d(2020, 1, 1)).unwrap(),
        "H5"
    );

    // IMM code stepping.
    assert_eq!(next_imm_code(d(2024, 3, 20), true).unwrap(), "M4");
    assert_eq!(
        next_imm_code_from_code("Z4", true, d(2020, 1, 1)).unwrap(),
        "H5"
    );
    assert_eq!(
        next_imm_date_from_code("H4", false, d(2020, 1, 1)).unwrap(),
        d(2024, 4, 17)
    );

    // Exhaustive daily check across 2000..=2040 matching C++ QuantLib hash.
    let mut h_ia = 14695981039346656037u64;
    for s in d(2000, 1, 1).days()..=d(2040, 12, 31).days() {
        let dt = Date::from_days(s);
        let ni_all = next_imm_date(dt, false).unwrap();
        let ni_main = next_imm_date(dt, true).unwrap();
        let na_all = next_asx_date(dt, false).unwrap();
        let na_main = next_asx_date(dt, true).unwrap();

        assert!(ni_all > dt && is_imm_date(ni_all, false) && ni_all <= ni_main);
        assert!(na_all > dt && is_asx_date(na_all, false) && na_all <= na_main);
        assert_eq!(
            imm::imm_date(&imm_code(ni_all).unwrap(), dt).unwrap(),
            ni_all
        );
        assert_eq!(
            asx::asx_date(&asx::asx_code(na_all).unwrap(), dt).unwrap(),
            na_all
        );

        if s % 31 == 0 {
            for code in CODES_40 {
                assert!(imm::imm_date(code, dt).unwrap() >= dt);
                assert!(asx::asx_date(code, dt).unwrap() >= dt);
            }
        }

        let pack = u64::from(is_imm_date(dt, false))
            | (u64::from(is_imm_date(dt, true)) << 1)
            | (u64::from(is_asx_date(dt, false)) << 2)
            | (u64::from(is_asx_date(dt, true)) << 3)
            | (u64::from(ni_all.days() as u32) << 4)
            | (u64::from(ni_main.days() as u32) << 20)
            | (u64::from(na_all.days() as u32) << 36)
            | (u64::from((na_main.days() as u32) & 0xfff) << 52);
        h_ia = (h_ia ^ pack).wrapping_mul(1099511628211);
    }
    assert_eq!(h_ia, 7725813299902838649);

    assert!(matches!(
        imm_code(d(2024, 3, 21)),
        Err(TimeError::InvalidCode(_))
    ));
    assert!(matches!(
        asx::asx_code(d(2024, 3, 20)),
        Err(TimeError::InvalidCode(_))
    ));
}

#[test]
fn ecb_known_dates_codes_and_schedule_overrides() {
    for valid in ["JAN00", "FEB78", "mar58", "aPr99"] {
        assert!(is_ecb_code(valid), "{valid} should be valid");
    }
    for invalid in ["", "JUNE99", "JUN1999", "JUNE", "JUNE1999", "1999"] {
        assert!(!is_ecb_code(invalid), "{invalid} should be invalid");
    }

    let known = ecb_known_dates();
    assert_eq!(known.len(), 232);
    assert_eq!(next_ecb_dates(Date::MIN).unwrap().len(), known.len());

    let mut h_ecb = 14695981039346656037u64;
    let mut prev = Date::MIN;
    for &dt in known {
        assert!(is_ecb_date(dt));
        assert!(!is_ecb_date(dt.add_days(-1)));
        assert_eq!(next_ecb_date(dt.add_days(-1)).unwrap(), dt);
        assert_eq!(next_ecb_date(prev).unwrap(), dt);
        prev = dt;
        h_ecb = (h_ecb ^ u64::from(dt.days() as u32)).wrapping_mul(1099511628211);
    }
    assert_eq!(h_ecb, 6034110429134158492);
    assert_eq!(
        next_ecb_date(*known.last().unwrap()),
        Err(TimeError::OutOfRange)
    );

    // ECB 2025..=2028 indicative maintenance period starts.
    let expected_2025_2028 = [
        d(2025, 2, 5),
        d(2025, 3, 12),
        d(2025, 4, 23),
        d(2025, 6, 11),
        d(2025, 7, 30),
        d(2025, 9, 17),
        d(2025, 11, 5),
        d(2025, 12, 23),
        d(2026, 2, 11),
        d(2026, 3, 25),
        d(2026, 5, 6),
        d(2026, 6, 17),
        d(2026, 7, 29),
        d(2026, 9, 16),
        d(2026, 11, 4),
        d(2026, 12, 23),
        d(2027, 2, 10),
        d(2027, 3, 24),
        d(2027, 5, 6),
        d(2027, 6, 16),
        d(2027, 7, 28),
        d(2027, 9, 15),
        d(2027, 11, 3),
        d(2027, 12, 22),
        d(2028, 2, 9),
        d(2028, 3, 29),
        d(2028, 5, 10),
        d(2028, 6, 14),
        d(2028, 7, 26),
        d(2028, 9, 13),
        d(2028, 10, 18),
        d(2028, 12, 13),
    ];
    let mut cursor = d(2024, 12, 18);
    for want in expected_2025_2028 {
        let got = next_ecb_date(cursor).unwrap();
        assert_eq!(got, want);
        cursor = got;
    }

    let ref2000 = d(2000, 1, 1);
    for (code, want) in [
        ("JAN05", d(2005, 1, 19)),
        ("FEB06", d(2006, 2, 8)),
        ("MAR07", d(2007, 3, 14)),
        ("APR08", d(2008, 4, 16)),
        ("JUN09", d(2009, 6, 10)),
        ("JUL10", d(2010, 7, 14)),
        ("AUG11", d(2011, 8, 10)),
        ("SEP12", d(2012, 9, 12)),
        ("OCT13", d(2013, 10, 9)),
        ("NOV14", d(2014, 11, 12)),
        ("DEC15", d(2015, 12, 9)),
    ] {
        assert_eq!(ecb_date(code, ref2000).unwrap(), want);
        assert_eq!(ecb::ecb_date(code, ref2000).unwrap(), want);
    }
    assert_eq!(ecb_date_ym(2005, 1).unwrap(), d(2005, 1, 19));

    assert_eq!(ecb_code(d(2006, 1, 18)).unwrap(), "JAN06");
    assert_eq!(ecb_code(d(2010, 3, 10)).unwrap(), "MAR10");
    assert_eq!(ecb_code(d(2017, 11, 1)).unwrap(), "NOV17");
    assert_eq!(next_ecb_code(d(2006, 1, 18)).unwrap(), "FEB06");

    assert_eq!(next_ecb_code_from_code("JAN06").unwrap(), "FEB06");
    assert_eq!(next_ecb_code_from_code("FeB10").unwrap(), "MAR10");
    assert_eq!(next_ecb_code_from_code("OCT17").unwrap(), "NOV17");
    assert_eq!(next_ecb_code_from_code("dEC17").unwrap(), "JAN18");
    assert_eq!(next_ecb_code_from_code("dec99").unwrap(), "JAN00");

    // Value-owned EcbSchedule add/remove overrides.
    let mut sched = EcbSchedule::known();
    let first = known[0];
    assert!(sched.remove_date(first));
    assert!(!sched.is_ecb_date(first));
    sched.add_date(first);
    assert!(sched.is_ecb_date(first));
}
