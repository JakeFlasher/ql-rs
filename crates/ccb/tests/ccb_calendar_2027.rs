use ccb::{CalendarHorizonPolicy as Policy, ChinaExchangeCalendar as Calendar, Date, Venue};

fn date(month: u8, day: u8) -> Date {
    Date::from_ymd(2027, month, day).unwrap()
}

#[test]
fn released_mainland_2027_matches_both_exchanges_and_excludes_makeup_weekends() {
    // SSE 〔2026〕4229 and SZSE 〔2026〕492, both issued 23 December 2026.
    // https://www.sse.com.cn/disclosure/announcement/general/c/c_20261223_10841920.shtml
    // https://www.szse.cn/English/services/trading/calendar/index.html
    let closed = [
        101, 205, 208, 209, 210, 211, 212, 405, 503, 504, 505, 609, 915, 1001, 1004, 1005, 1006,
        1007,
    ];
    for venue in [Venue::Sse, Venue::Szse] {
        let current = Calendar::released_for_date(venue, date(2, 5)).unwrap();
        let strict = Calendar::for_horizon(venue, 2005, 2027, Policy::StrictReleasedOnly).unwrap();
        let projected = Calendar::for_horizon(
            venue,
            2027,
            2035,
            Policy::StatutoryProjectedHoliday { max_year: 2035 },
        )
        .unwrap();
        let provisional = Calendar::for_horizon(
            venue,
            2027,
            2035,
            Policy::ProvisionalWeekdayBeyondReleased { max_year: 2035 },
        )
        .unwrap();
        assert_eq!(current.version, strict.version);
        assert_eq!(strict.version.source, "released-embedded");
        assert_eq!(
            strict.version.release_date,
            Date::from_ymd(2026, 12, 23).unwrap()
        );
        for cal in [current, strict, projected, provisional] {
            let copy = Calendar::from_version(cal.version.clone()).unwrap();
            for offset in 0..365 {
                let d = date(1, 1).add_days(offset);
                let md = u16::from(d.month()) * 100 + u16::from(d.day());
                let open = !d.is_weekend() && !closed.contains(&md);
                assert_eq!(cal.is_business_day(d).unwrap(), open, "{venue:?} {d}");
                assert_eq!(copy.is_business_day(d).unwrap(), open, "{venue:?} {d}");
            }
            assert_eq!(
                cal.advance_business_days(date(2, 4), 1).unwrap(),
                date(2, 15)
            );
        }
        assert!(Calendar::for_horizon(venue, 2005, 2028, Policy::StrictReleasedOnly).is_err());
        assert!(Calendar::released_for_date(venue, Date::from_ymd(2028, 1, 1).unwrap()).is_err());
    }
}

#[test]
fn archived_v1_calendar_ids_retain_their_2027_masks() {
    for venue in [Venue::Sse, Venue::Szse] {
        for (policy, label, projected) in [
            (
                Policy::ProvisionalWeekdayBeyondReleased { max_year: 2035 },
                "provisional-weekday",
                false,
            ),
            (
                Policy::StatutoryProjectedHoliday { max_year: 2035 },
                "statutory-projected",
                true,
            ),
        ] {
            let updated = Calendar::for_horizon(venue, 2026, 2035, policy).unwrap();
            assert_eq!(updated.version.revision, 2);
            assert!(updated.version.id.ends_with("-v2"));
            let mut version = updated.version.clone();
            version.id = format!("cn-exchange-2026-2035-{label}-v1");
            version.revision = 1;
            version.release_date = Date::from_ymd(2026, 12, 31).unwrap();
            let archived = Calendar::from_version(version).unwrap();
            let mut d = updated.version.valid_from;
            while d <= updated.version.valid_to {
                let was_open = if d.year() == 2027 {
                    let holiday = matches!(
                        (d.month(), d.day()),
                        (1, 1..=3)
                            | (2, 6..=12)
                            | (4, 4..=6)
                            | (5, 1..=5)
                            | (6, 9..=11)
                            | (9, 15..=17)
                            | (10, 1..=7)
                    );
                    !d.is_weekend() && !(projected && holiday)
                } else {
                    updated.is_business_day(d).unwrap()
                };
                assert_eq!(
                    archived.is_business_day(d).unwrap(),
                    was_open,
                    "{label} {d}"
                );
                d = d.add_days(1);
            }
            // A profile entirely beyond the release had no mask change.
            let after = Calendar::for_horizon(venue, 2028, 2035, policy).unwrap();
            assert!(after.version.id.ends_with("-v1"));
        }
    }
    assert!(Calendar::for_horizon(Venue::Cibm, 2027, 2027, Policy::StrictReleasedOnly).is_err());
    assert!(
        Calendar::sse_2005_2026()
            .unwrap()
            .is_business_day(date(1, 1))
            .is_err()
    );
}
