use crate::contract::Venue;
use crate::errors::CbContractError;
use ql_time::{BitsetCalendar, BusinessDayConvention, Date, Period};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarVersion {
    pub id: String,
    pub venue: Venue,
    pub valid_from: Date,
    pub valid_to: Date,
    pub release_date: Date,
    pub revision: u32,
    #[serde(default)]
    pub source: String,
}

impl CalendarVersion {
    pub fn validate(&self) -> Result<(), CbContractError> {
        if self.id.is_empty()
            || self.valid_from > self.valid_to
            || self.release_date > self.valid_to
            || self.valid_from < BitsetCalendar::START
            || self.valid_to > BitsetCalendar::END
        {
            return Err(CbContractError::Calendar(
                "invalid calendar version metadata".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TradingSession {
    pub open_minute: u16,
    pub close_minute: u16,
    pub lunch_start_minute: Option<u16>,
    pub lunch_end_minute: Option<u16>,
    pub settlement_lag_days: u32,
}

impl Default for TradingSession {
    fn default() -> Self {
        Self {
            open_minute: 9 * 60 + 30,
            close_minute: 15 * 60,
            lunch_start_minute: Some(11 * 60 + 30),
            lunch_end_minute: Some(13 * 60),
            settlement_lag_days: 0,
        }
    }
}

impl TradingSession {
    pub fn sse_default() -> Self {
        Self::default()
    }

    pub fn szse_default() -> Self {
        Self::default()
    }

    pub fn validate(&self) -> Result<(), CbContractError> {
        if self.lunch_start_minute.is_some() != self.lunch_end_minute.is_some() {
            return Err(CbContractError::Calendar(
                "trading session lunch break requires both start and end".into(),
            ));
        }
        if self.open_minute >= self.close_minute
            || self.close_minute > 24 * 60
            || self
                .lunch_start_minute
                .zip(self.lunch_end_minute)
                .is_some_and(|(start, end)| {
                    start < self.open_minute || start >= end || end > self.close_minute
                })
        {
            return Err(CbContractError::Calendar(
                "trading session intervals are invalid".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ChinaExchangeCalendar {
    pub version: CalendarVersion,
    pub session: TradingSession,
    calendar: BitsetCalendar,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CalendarHorizonPolicy {
    StrictReleasedOnly,
    /// Scenario closures, not released exchange schedules; supported through 2035.
    StatutoryProjectedHoliday {
        max_year: i32,
    },
    ProvisionalWeekdayBeyondReleased {
        max_year: i32,
    },
}

impl ChinaExchangeCalendar {
    pub fn from_version(version: CalendarVersion) -> Result<Self, CbContractError> {
        version.validate()?;
        // Built-in identifiers describe a full mask, not merely a holiday year.
        let profile = if version.id.starts_with("CN-") {
            let prefix = format!("CN-{}-", version.venue.code());
            let years = version
                .id
                .strip_prefix(&prefix)
                .and_then(|s| s.strip_suffix("-v1"));
            match years {
                Some("2024") => Some(Self::exchange_2024(version.venue)?),
                Some("2026") => Some(Self::exchange_2026(version.venue)?),
                Some("2012-2026") => Some(Self::exchange_2012_2026(version.venue)?),
                Some("2005-2026") => Some(Self::exchange_2005_2026(version.venue)?),
                _ => {
                    return Err(CbContractError::Calendar(
                        "unknown built-in calendar profile".into(),
                    ));
                }
            }
        } else if version.id.starts_with("cn-exchange-") {
            let parts: Vec<_> = version.id.split('-').collect();
            let start = parts.get(2).and_then(|s| s.parse::<i32>().ok());
            let end = parts.get(3).and_then(|s| s.parse::<i32>().ok());
            let (Some(start), Some(end)) = (start, end) else {
                return Err(CbContractError::Calendar("invalid horizon profile".into()));
            };
            let policy = if version.id.ends_with("-released-v1") {
                CalendarHorizonPolicy::StrictReleasedOnly
            } else if version.id.ends_with("-provisional-weekday-v1") {
                CalendarHorizonPolicy::ProvisionalWeekdayBeyondReleased { max_year: end }
            } else if version.id.ends_with("-statutory-projected-v1") {
                CalendarHorizonPolicy::StatutoryProjectedHoliday { max_year: end }
            } else {
                return Err(CbContractError::Calendar("unknown horizon profile".into()));
            };
            let built = Self::for_horizon(version.venue, start, end, policy)?;
            if built.version.id != version.id {
                return Err(CbContractError::Calendar(
                    "inconsistent horizon profile".into(),
                ));
            }
            Some(built)
        } else if matches!(version.id.as_str(), "sse-2024" | "szse-2024") {
            let venue = if version.id == "sse-2024" {
                Venue::Sse
            } else {
                Venue::Szse
            };
            if version.venue != venue {
                return Err(CbContractError::Calendar("calendar venue mismatch".into()));
            }
            Some(Self::exchange_2024(venue)?)
        } else {
            None
        };
        if let Some(mut built) = profile {
            if built.version.valid_from != version.valid_from
                || built.version.valid_to != version.valid_to
            {
                return Err(CbContractError::Calendar(
                    "calendar profile range mismatch".into(),
                ));
            }
            built.version = version;
            return Ok(built);
        }
        let session = TradingSession::default();
        session.validate()?;
        let mut mask =
            Vec::with_capacity((version.valid_to.days() - version.valid_from.days() + 1) as usize);
        let mut date = version.valid_from;
        while date <= version.valid_to {
            let mut business = !date.is_weekend();
            if holiday(date, &version.venue) {
                business = false;
            }
            // Released exchange profiles are reproducible; custom/raw versions
            // retain the historical civil-calendar makeup-workday convention.
            if working_weekend(date, &version.venue) {
                business = true;
            }
            mask.push(business);
            date = date.add_days(1);
        }
        let calendar = BitsetCalendar::from_business_day_mask(
            format!("{}-{}", version.venue.code(), version.id),
            version.valid_from,
            version.valid_to,
            &mask,
        )
        .map_err(|e| CbContractError::Calendar(e.to_string()))?;
        Ok(Self {
            version,
            session,
            calendar,
        })
    }

    /// Build a calendar from an explicitly released holiday/working-weekend
    /// snapshot. The mask is data-driven; no weekday or holiday inference is
    /// performed beyond the ordinary Monday-Friday baseline.
    pub fn from_released_snapshot(
        version: CalendarVersion,
        holidays: &[Date],
        working_weekends: &[Date],
    ) -> Result<Self, CbContractError> {
        Self::from_released_snapshot_with_session(
            version,
            holidays,
            working_weekends,
            TradingSession::default(),
        )
    }

    pub fn from_released_snapshot_with_session(
        version: CalendarVersion,
        holidays: &[Date],
        working_weekends: &[Date],
        session: TradingSession,
    ) -> Result<Self, CbContractError> {
        version.validate()?;
        session.validate()?;
        if holidays
            .iter()
            .any(|date| *date < version.valid_from || *date > version.valid_to)
            || working_weekends
                .iter()
                .any(|date| *date < version.valid_from || *date > version.valid_to)
        {
            return Err(CbContractError::Calendar(
                "released calendar overrides must be covered and non-overlapping".into(),
            ));
        }
        if holidays.iter().any(|date| working_weekends.contains(date)) {
            return Err(CbContractError::Calendar(
                "holiday and working-weekend sets overlap".into(),
            ));
        }
        let start_days = version.valid_from.days();
        let day_count = (version.valid_to.days() - start_days + 1) as usize;
        let mut mask = (0..day_count)
            .map(|offset| !Date::from_days(start_days + offset as i32).is_weekend())
            .collect::<Vec<_>>();
        for date in holidays {
            mask[(date.days() - start_days) as usize] = false;
        }
        for date in working_weekends {
            mask[(date.days() - start_days) as usize] = true;
        }
        let calendar = BitsetCalendar::from_business_day_mask(
            format!("{}-{}", version.venue.code(), version.id),
            version.valid_from,
            version.valid_to,
            &mask,
        )
        .map_err(|e| CbContractError::Calendar(e.to_string()))?;
        Ok(Self {
            version,
            session,
            calendar,
        })
    }

    pub fn sse_2024() -> Result<Self, CbContractError> {
        Self::exchange_2024(Venue::Sse)
    }

    pub fn szse_2024() -> Result<Self, CbContractError> {
        Self::exchange_2024(Venue::Szse)
    }

    pub fn sse_2026() -> Result<Self, CbContractError> {
        Self::exchange_2026(Venue::Sse)
    }

    pub fn szse_2026() -> Result<Self, CbContractError> {
        Self::exchange_2026(Venue::Szse)
    }

    /// Released SSE trading-day snapshot covering all currently released
    /// mainland exchange calendars.  Saturday/Sunday makeup workdays are
    /// intentionally not restored: SSE/SZSE never trade on weekends.
    pub fn sse_2012_2026() -> Result<Self, CbContractError> {
        Self::exchange_2012_2026(Venue::Sse)
    }

    pub fn szse_2012_2026() -> Result<Self, CbContractError> {
        Self::exchange_2012_2026(Venue::Szse)
    }

    /// Released mainland exchange trading-day snapshot covering 2005 through
    /// 2026.  The pre-2012 rows are retained explicitly because historical
    /// convertible-bond contracts in that period must resolve against the
    /// exchange's actual weekday closures rather than a modern holiday
    /// approximation.
    pub fn sse_2005_2026() -> Result<Self, CbContractError> {
        Self::exchange_2005_2026(Venue::Sse)
    }

    pub fn szse_2005_2026() -> Result<Self, CbContractError> {
        Self::exchange_2005_2026(Venue::Szse)
    }

    pub fn sse_2005_2035() -> Result<Self, CbContractError> {
        Self::for_horizon(
            Venue::Sse,
            2005,
            2035,
            CalendarHorizonPolicy::StatutoryProjectedHoliday { max_year: 2035 },
        )
    }

    pub fn szse_2005_2035() -> Result<Self, CbContractError> {
        Self::for_horizon(
            Venue::Szse,
            2005,
            2035,
            CalendarHorizonPolicy::StatutoryProjectedHoliday { max_year: 2035 },
        )
    }

    fn exchange_2024(venue: Venue) -> Result<Self, CbContractError> {
        let session = match venue {
            Venue::Sse => TradingSession::sse_default(),
            Venue::Szse => TradingSession::szse_default(),
            Venue::Cibm => TradingSession::default(),
        };
        let version = CalendarVersion {
            id: format!("CN-{}-2024-v1", venue.code()),
            venue,
            valid_from: Date::from_ymd(2024, 1, 1)
                .map_err(|e| CbContractError::Calendar(e.to_string()))?,
            valid_to: Date::from_ymd(2025, 12, 31)
                .map_err(|e| CbContractError::Calendar(e.to_string()))?,
            release_date: Date::from_ymd(2024, 1, 1)
                .map_err(|e| CbContractError::Calendar(e.to_string()))?,
            revision: 1,
            source: "released-embedded".into(),
        };
        let holidays = released_holidays_2012_2026()
            .into_iter()
            .filter(|date| *date >= version.valid_from && *date <= version.valid_to)
            .collect::<Vec<_>>();
        Self::from_released_snapshot_with_session(version, &holidays, &[], session)
    }

    fn exchange_2026(venue: Venue) -> Result<Self, CbContractError> {
        let session = match venue {
            Venue::Sse => TradingSession::sse_default(),
            Venue::Szse => TradingSession::szse_default(),
            Venue::Cibm => TradingSession::default(),
        };
        Self::from_released_snapshot_with_session(
            CalendarVersion {
                id: format!("CN-{}-2026-v1", venue.code()),
                venue,
                valid_from: Date::from_ymd(2026, 1, 1)
                    .map_err(|e| CbContractError::Calendar(e.to_string()))?,
                valid_to: Date::from_ymd(2026, 12, 31)
                    .map_err(|e| CbContractError::Calendar(e.to_string()))?,
                release_date: Date::from_ymd(2025, 12, 24)
                    .map_err(|e| CbContractError::Calendar(e.to_string()))?,
                revision: 1,
                source: "released-embedded".into(),
            },
            &[
                Date::from_ymd(2026, 1, 1).expect("calendar date"),
                Date::from_ymd(2026, 1, 2).expect("calendar date"),
                Date::from_ymd(2026, 2, 16).expect("calendar date"),
                Date::from_ymd(2026, 2, 17).expect("calendar date"),
                Date::from_ymd(2026, 2, 18).expect("calendar date"),
                Date::from_ymd(2026, 2, 19).expect("calendar date"),
                Date::from_ymd(2026, 2, 20).expect("calendar date"),
                Date::from_ymd(2026, 2, 23).expect("calendar date"),
                Date::from_ymd(2026, 4, 6).expect("calendar date"),
                Date::from_ymd(2026, 5, 1).expect("calendar date"),
                Date::from_ymd(2026, 5, 4).expect("calendar date"),
                Date::from_ymd(2026, 5, 5).expect("calendar date"),
                Date::from_ymd(2026, 6, 19).expect("calendar date"),
                Date::from_ymd(2026, 9, 25).expect("calendar date"),
                Date::from_ymd(2026, 10, 1).expect("calendar date"),
                Date::from_ymd(2026, 10, 2).expect("calendar date"),
                Date::from_ymd(2026, 10, 5).expect("calendar date"),
                Date::from_ymd(2026, 10, 6).expect("calendar date"),
                Date::from_ymd(2026, 10, 7).expect("calendar date"),
            ],
            &[],
            session,
        )
    }

    fn exchange_2012_2026(venue: Venue) -> Result<Self, CbContractError> {
        let session = match venue {
            Venue::Sse => TradingSession::sse_default(),
            Venue::Szse => TradingSession::szse_default(),
            Venue::Cibm => TradingSession::default(),
        };
        Self::from_released_snapshot_with_session(
            CalendarVersion {
                id: format!("CN-{}-2012-2026-v1", venue.code()),
                venue,
                valid_from: Date::from_ymd(2012, 1, 1)
                    .map_err(|e| CbContractError::Calendar(e.to_string()))?,
                valid_to: Date::from_ymd(2026, 12, 31)
                    .map_err(|e| CbContractError::Calendar(e.to_string()))?,
                release_date: Date::from_ymd(2026, 12, 31)
                    .map_err(|e| CbContractError::Calendar(e.to_string()))?,
                revision: 1,
                source: "released-embedded".into(),
            },
            &released_holidays_2012_2026(),
            &[],
            session,
        )
    }

    pub fn exchange_2005_2026(venue: Venue) -> Result<Self, CbContractError> {
        let session = match venue {
            Venue::Sse => TradingSession::sse_default(),
            Venue::Szse => TradingSession::szse_default(),
            Venue::Cibm => TradingSession::default(),
        };
        Self::from_released_snapshot_with_session(
            CalendarVersion {
                id: format!("CN-{}-2005-2026-v1", venue.code()),
                venue,
                valid_from: Date::from_ymd(2005, 1, 1)
                    .map_err(|e| CbContractError::Calendar(e.to_string()))?,
                valid_to: Date::from_ymd(2026, 12, 31)
                    .map_err(|e| CbContractError::Calendar(e.to_string()))?,
                release_date: Date::from_ymd(2026, 12, 31)
                    .map_err(|e| CbContractError::Calendar(e.to_string()))?,
                revision: 1,
                source: "released-embedded".into(),
            },
            &released_holidays_2005_2026(),
            &[],
            session,
        )
    }

    pub fn for_horizon(
        venue: Venue,
        start_year: i32,
        end_year: i32,
        policy: CalendarHorizonPolicy,
    ) -> Result<Self, CbContractError> {
        if start_year > end_year || start_year < 2005 {
            return Err(CbContractError::Calendar(
                "calendar horizon must start in 2005 or later".into(),
            ));
        }
        let max_year = match policy {
            CalendarHorizonPolicy::StrictReleasedOnly => 2026,
            CalendarHorizonPolicy::StatutoryProjectedHoliday { max_year } => {
                if !(2026..=2035).contains(&max_year) || end_year > max_year {
                    return Err(CbContractError::Calendar(
                        "projected statutory calendar supports horizons through 2035".into(),
                    ));
                }
                max_year
            }
            CalendarHorizonPolicy::ProvisionalWeekdayBeyondReleased { max_year } => {
                if max_year < 2026 || end_year > max_year {
                    return Err(CbContractError::Calendar(
                        "provisional calendar horizon exceeds max_year".into(),
                    ));
                }
                max_year
            }
        };
        if end_year > max_year {
            return Err(CbContractError::Calendar(
                "calendar horizon is outside released coverage".into(),
            ));
        }
        let start = Date::from_ymd(start_year, 1, 1)
            .map_err(|e| CbContractError::Calendar(e.to_string()))?;
        let end = Date::from_ymd(end_year, 12, 31)
            .map_err(|e| CbContractError::Calendar(e.to_string()))?;
        let provisional = end_year > 2026;
        let mut holidays = released_holidays_2005_2026()
            .into_iter()
            .filter(|date| *date >= start && *date <= end)
            .collect::<Vec<_>>();
        let projected = provisional
            && matches!(
                policy,
                CalendarHorizonPolicy::StatutoryProjectedHoliday { .. }
            );
        if projected {
            holidays.extend(
                projected_holidays_2027_2035()
                    .into_iter()
                    .filter(|date| *date >= start && *date <= end),
            );
        }
        holidays.sort();
        holidays.dedup();
        let id = if projected {
            format!("cn-exchange-{start_year}-{end_year}-statutory-projected-v1")
        } else if provisional {
            format!("cn-exchange-{start_year}-{end_year}-provisional-weekday-v1")
        } else {
            format!("cn-exchange-{start_year}-{end_year}-released-v1")
        };
        Self::from_released_snapshot(
            CalendarVersion {
                id,
                venue,
                valid_from: start,
                valid_to: end,
                release_date: if provisional {
                    Date::from_ymd(2026, 12, 31)
                        .map_err(|e| CbContractError::Calendar(e.to_string()))?
                } else {
                    end
                },
                revision: 1,
                source: if projected {
                    "statutory-projected-not-released".into()
                } else if provisional {
                    "provisional-weekday".into()
                } else {
                    "released-embedded".into()
                },
            },
            &holidays,
            &[],
        )
    }

    /// Select the released embedded snapshot covering a date. No future
    /// holiday schedule is guessed when the repository lacks a released
    /// snapshot.
    pub fn released_for_date(venue: Venue, date: Date) -> Result<Self, CbContractError> {
        match venue {
            Venue::Sse if (2005..=2026).contains(&date.year()) => Self::sse_2005_2026(),
            Venue::Szse if (2005..=2026).contains(&date.year()) => Self::szse_2005_2026(),
            _ => Err(CbContractError::Calendar(format!(
                "no released China exchange calendar snapshot covers {}",
                date.year()
            ))),
        }
    }

    pub fn is_business_day(&self, date: Date) -> Result<bool, CbContractError> {
        if date < self.version.valid_from || date > self.version.valid_to {
            return Err(CbContractError::Calendar(format!(
                "date {date:?} is outside calendar version {}",
                self.version.id
            )));
        }
        Ok(self.calendar.is_business_day(date))
    }

    pub fn adjust(
        &self,
        date: Date,
        convention: BusinessDayConvention,
    ) -> Result<Date, CbContractError> {
        self.is_business_day(date)?;
        let adjusted = self.calendar.adjust(date, convention);
        if adjusted < self.version.valid_from || adjusted > self.version.valid_to {
            return Err(CbContractError::Calendar(
                "adjustment leaves covered calendar range".into(),
            ));
        }
        Ok(adjusted)
    }

    pub fn advance_business_days(&self, date: Date, days: u32) -> Result<Date, CbContractError> {
        self.is_business_day(date)?;
        let mut remaining = days;
        let mut current = date;
        while remaining > 0 {
            current = current.add_days(1);
            if self.is_business_day(current)? {
                remaining -= 1;
            }
        }
        Ok(current)
    }

    pub fn settlement_date(&self, trade_date: Date) -> Result<Date, CbContractError> {
        let date = self.adjust(trade_date, BusinessDayConvention::Following)?;
        self.advance_business_days(date, self.session.settlement_lag_days)
    }

    /// Validate an exchange-only schedule without changing legacy civil calendars.
    /// Weekend openings (including civil makeup workdays) are not exchange sessions.
    pub fn validate_exchange_only_v16(&self) -> Result<(), CbContractError> {
        self.version.validate()?;
        self.session.validate()?;
        let mut date = self.version.valid_from;
        while date <= self.version.valid_to {
            if date.is_weekend() && self.is_business_day(date)? {
                return Err(CbContractError::Calendar(
                    "civil weekend is not an exchange session".into(),
                ));
            }
            date = date.add_days(1);
        }
        Ok(())
    }

    pub fn advance_months(&self, date: Date, months: i32) -> Result<Date, CbContractError> {
        let candidate = date.add_period(Period::Months(months), false);
        self.adjust(candidate, BusinessDayConvention::Following)
    }
}

fn known_holiday(date: Date) -> bool {
    const DATES: &[(i32, u8, u8)] = &[
        (2024, 1, 1),
        (2024, 2, 9),
        (2024, 2, 12),
        (2024, 2, 13),
        (2024, 2, 14),
        (2024, 2, 15),
        (2024, 2, 16),
        (2024, 2, 17),
        (2024, 4, 4),
        (2024, 4, 5),
        (2024, 4, 6),
        (2024, 5, 1),
        (2024, 5, 2),
        (2024, 5, 3),
        (2024, 5, 4),
        (2024, 5, 5),
        (2024, 6, 8),
        (2024, 6, 9),
        (2024, 6, 10),
        (2024, 9, 15),
        (2024, 9, 16),
        (2024, 9, 17),
        (2024, 10, 1),
        (2024, 10, 2),
        (2024, 10, 3),
        (2024, 10, 4),
        (2024, 10, 5),
        (2024, 10, 6),
        (2024, 10, 7),
        (2025, 1, 1),
        (2025, 1, 28),
        (2025, 1, 29),
        (2025, 1, 30),
        (2025, 1, 31),
        (2025, 2, 1),
        (2025, 2, 3),
        (2025, 2, 4),
        (2025, 4, 4),
        (2025, 5, 1),
        (2025, 5, 2),
        (2025, 5, 3),
        (2025, 5, 5),
        (2025, 5, 31),
        (2025, 6, 1),
        (2025, 6, 2),
        (2025, 10, 1),
        (2025, 10, 2),
        (2025, 10, 3),
        (2025, 10, 4),
        (2025, 10, 5),
        (2025, 10, 6),
        (2025, 10, 7),
        (2025, 10, 8),
    ];
    DATES
        .binary_search(&(date.year(), date.month(), date.day()))
        .is_ok()
}

fn working_weekend(date: Date, _venue: &Venue) -> bool {
    const DATES: &[(i32, u8, u8)] = &[
        (2024, 2, 4),
        (2024, 2, 18),
        (2024, 4, 7),
        (2024, 4, 28),
        (2024, 5, 11),
        (2024, 9, 14),
        (2024, 9, 29),
        (2024, 10, 12),
        (2025, 1, 26),
        (2025, 2, 8),
        (2025, 4, 6),
        (2025, 4, 27),
        (2025, 9, 28),
        (2025, 10, 11),
    ];
    DATES
        .binary_search(&(date.year(), date.month(), date.day()))
        .is_ok()
}

fn holiday(date: Date, _venue: &Venue) -> bool {
    known_holiday(date)
}

fn released_holidays_2005_2026() -> Vec<Date> {
    // Exact weekday closures in the SSE/SZSE exchange snapshot for
    // 2005-01-01 through 2011-12-31.  Weekends are deliberately omitted:
    // `from_released_snapshot` already marks every Saturday/Sunday closed.
    const EARLY_WEEKDAY_CLOSURES: &[(i32, u8, u8)] = &[
        (2005, 1, 3),
        (2005, 2, 7),
        (2005, 2, 8),
        (2005, 2, 9),
        (2005, 2, 10),
        (2005, 2, 11),
        (2005, 2, 14),
        (2005, 2, 15),
        (2005, 5, 2),
        (2005, 5, 3),
        (2005, 5, 4),
        (2005, 5, 5),
        (2005, 5, 6),
        (2005, 10, 3),
        (2005, 10, 4),
        (2005, 10, 5),
        (2005, 10, 6),
        (2005, 10, 7),
        (2006, 1, 2),
        (2006, 1, 3),
        (2006, 1, 26),
        (2006, 1, 27),
        (2006, 1, 30),
        (2006, 1, 31),
        (2006, 2, 1),
        (2006, 2, 2),
        (2006, 2, 3),
        (2006, 5, 1),
        (2006, 5, 2),
        (2006, 5, 3),
        (2006, 5, 4),
        (2006, 5, 5),
        (2006, 10, 2),
        (2006, 10, 3),
        (2006, 10, 4),
        (2006, 10, 5),
        (2006, 10, 6),
        (2007, 1, 1),
        (2007, 1, 2),
        (2007, 1, 3),
        (2007, 2, 19),
        (2007, 2, 20),
        (2007, 2, 21),
        (2007, 2, 22),
        (2007, 2, 23),
        (2007, 5, 1),
        (2007, 5, 2),
        (2007, 5, 3),
        (2007, 5, 4),
        (2007, 5, 7),
        (2007, 10, 1),
        (2007, 10, 2),
        (2007, 10, 3),
        (2007, 10, 4),
        (2007, 10, 5),
        (2007, 12, 31),
        (2008, 1, 1),
        (2008, 2, 6),
        (2008, 2, 7),
        (2008, 2, 8),
        (2008, 2, 11),
        (2008, 2, 12),
        (2008, 4, 4),
        (2008, 5, 1),
        (2008, 5, 2),
        (2008, 6, 9),
        (2008, 9, 15),
        (2008, 9, 29),
        (2008, 9, 30),
        (2008, 10, 1),
        (2008, 10, 2),
        (2008, 10, 3),
        (2009, 1, 1),
        (2009, 1, 2),
        (2009, 1, 26),
        (2009, 1, 27),
        (2009, 1, 28),
        (2009, 1, 29),
        (2009, 1, 30),
        (2009, 4, 6),
        (2009, 5, 1),
        (2009, 5, 28),
        (2009, 5, 29),
        (2009, 10, 1),
        (2009, 10, 2),
        (2009, 10, 5),
        (2009, 10, 6),
        (2009, 10, 7),
        (2009, 10, 8),
        (2010, 1, 1),
        (2010, 2, 15),
        (2010, 2, 16),
        (2010, 2, 17),
        (2010, 2, 18),
        (2010, 2, 19),
        (2010, 4, 5),
        (2010, 5, 3),
        (2010, 6, 14),
        (2010, 6, 15),
        (2010, 6, 16),
        (2010, 9, 22),
        (2010, 9, 23),
        (2010, 9, 24),
        (2010, 10, 1),
        (2010, 10, 4),
        (2010, 10, 5),
        (2010, 10, 6),
        (2010, 10, 7),
        (2011, 1, 3),
        (2011, 2, 2),
        (2011, 2, 3),
        (2011, 2, 4),
        (2011, 2, 7),
        (2011, 2, 8),
        (2011, 4, 4),
        (2011, 4, 5),
        (2011, 5, 2),
        (2011, 6, 6),
        (2011, 9, 12),
        (2011, 10, 3),
        (2011, 10, 4),
        (2011, 10, 5),
        (2011, 10, 6),
        (2011, 10, 7),
    ];
    // The exchange snapshots publish holiday windows rather than restoring
    // the administrative weekend make-up days.  Keeping the windows as date
    // ranges makes the released coverage auditable and deterministic.
    const WINDOWS: &[(i32, u8, u8, u8, u8)] = &[
        (2012, 1, 1, 1, 3),
        (2012, 1, 22, 1, 28),
        (2012, 4, 2, 4, 4),
        (2012, 4, 29, 5, 1),
        (2012, 6, 22, 6, 24),
        (2012, 9, 30, 10, 1),
        (2012, 10, 1, 10, 7),
        (2013, 1, 1, 1, 3),
        (2013, 2, 9, 2, 15),
        (2013, 4, 4, 4, 6),
        (2013, 4, 29, 5, 1),
        (2013, 6, 10, 6, 12),
        (2013, 9, 19, 9, 21),
        (2013, 10, 1, 10, 7),
        (2014, 1, 1, 1, 1),
        (2014, 1, 31, 2, 6),
        (2014, 4, 5, 4, 7),
        (2014, 5, 1, 5, 3),
        (2014, 5, 31, 6, 2),
        (2014, 9, 6, 9, 8),
        (2014, 10, 1, 10, 7),
        (2015, 1, 1, 1, 3),
        (2015, 2, 18, 2, 24),
        (2015, 4, 4, 4, 6),
        (2015, 5, 1, 5, 3),
        (2015, 6, 20, 6, 22),
        (2015, 9, 3, 9, 5),
        (2015, 9, 26, 9, 27),
        (2015, 10, 1, 10, 7),
        (2016, 1, 1, 1, 1),
        (2016, 2, 7, 2, 13),
        (2016, 4, 2, 4, 4),
        (2016, 5, 1, 5, 2),
        (2016, 6, 9, 6, 11),
        (2016, 9, 15, 9, 17),
        (2016, 10, 1, 10, 7),
        (2017, 1, 1, 1, 2),
        (2017, 1, 27, 2, 2),
        (2017, 4, 2, 4, 4),
        (2017, 4, 29, 5, 1),
        (2017, 5, 28, 5, 30),
        (2017, 10, 1, 10, 8),
        (2018, 1, 1, 1, 1),
        (2018, 2, 15, 2, 21),
        (2018, 4, 5, 4, 7),
        (2018, 4, 29, 5, 1),
        (2018, 6, 16, 6, 18),
        (2018, 9, 22, 9, 24),
        (2018, 10, 1, 10, 7),
        (2018, 12, 30, 12, 31),
        (2019, 1, 1, 1, 1),
        (2019, 2, 4, 2, 10),
        (2019, 4, 5, 4, 7),
        (2019, 5, 1, 5, 4),
        (2019, 6, 7, 6, 9),
        (2019, 9, 13, 9, 15),
        (2019, 10, 1, 10, 7),
        (2020, 1, 1, 1, 1),
        (2020, 1, 24, 1, 31),
        (2020, 4, 4, 4, 6),
        (2020, 5, 1, 5, 5),
        (2020, 6, 25, 6, 27),
        (2020, 10, 1, 10, 8),
        (2021, 1, 1, 1, 1),
        (2021, 2, 11, 2, 17),
        (2021, 4, 3, 4, 5),
        (2021, 5, 1, 5, 5),
        (2021, 6, 12, 6, 14),
        (2021, 9, 19, 9, 21),
        (2021, 10, 1, 10, 7),
        (2022, 1, 1, 1, 3),
        (2022, 1, 31, 2, 6),
        (2022, 4, 3, 4, 5),
        (2022, 4, 30, 5, 4),
        (2022, 6, 3, 6, 5),
        (2022, 9, 10, 9, 12),
        (2022, 10, 1, 10, 7),
        (2023, 1, 1, 1, 2),
        (2023, 1, 21, 1, 27),
        (2023, 4, 5, 4, 5),
        (2023, 4, 29, 5, 3),
        (2023, 6, 22, 6, 24),
        (2023, 9, 29, 10, 6),
        (2023, 10, 1, 10, 6),
        (2024, 1, 1, 1, 1),
        (2024, 2, 9, 2, 17),
        (2024, 4, 4, 4, 6),
        (2024, 5, 1, 5, 5),
        (2024, 6, 8, 6, 10),
        (2024, 9, 15, 9, 17),
        (2024, 10, 1, 10, 7),
        (2025, 1, 1, 1, 1),
        (2025, 1, 28, 2, 4),
        (2025, 4, 4, 4, 6),
        (2025, 5, 1, 5, 5),
        (2025, 5, 31, 6, 2),
        (2025, 10, 1, 10, 8),
        (2026, 1, 1, 1, 2),
        (2026, 2, 15, 2, 23),
        (2026, 4, 4, 4, 6),
        (2026, 5, 1, 5, 5),
        (2026, 6, 19, 6, 21),
        (2026, 9, 25, 9, 27),
        (2026, 10, 1, 10, 7),
    ];
    let mut dates = Vec::with_capacity(560);
    for &(year, month, day) in EARLY_WEEKDAY_CLOSURES {
        if let Ok(date) = Date::from_ymd(year, month, day) {
            dates.push(date);
        }
    }
    for &(year, start_month, start_day, end_month, end_day) in WINDOWS {
        let Ok(mut date) = Date::from_ymd(year, start_month, start_day) else {
            continue;
        };
        let Ok(end) = Date::from_ymd(year, end_month, end_day) else {
            continue;
        };
        while date <= end {
            dates.push(date);
            date = date.add_days(1);
        }
    }
    dates.sort();
    dates.dedup();
    dates
}

fn released_holidays_2012_2026() -> Vec<Date> {
    released_holidays_2005_2026()
        .into_iter()
        .filter(|date| date.year() >= 2012)
        .collect()
}

// Lunar anchors: HKO Gregorian-Lunar tables, https://www.hko.gov.hk/en/gts/time/conversion.htm.
// Scenario windows start on lunar New Year (7 days), Dragon Boat and Mid-Autumn
// (3 days each). They intentionally do not predict official makeup schedules.
fn projected_holidays_2027_2035() -> Vec<Date> {
    let anchors = [
        (2027, (2, 6), (6, 9), (9, 15)),
        (2028, (1, 26), (5, 28), (10, 3)),
        (2029, (2, 13), (6, 16), (9, 22)),
        (2030, (2, 3), (6, 5), (9, 12)),
        (2031, (1, 23), (6, 24), (10, 1)),
        (2032, (2, 11), (6, 12), (9, 19)),
        (2033, (1, 31), (6, 1), (9, 8)),
        (2034, (2, 19), (6, 20), (9, 27)),
        (2035, (2, 8), (6, 10), (9, 16)),
    ];
    let mut holidays = Vec::new();
    for (year, spring, dragon, autumn) in anchors {
        for ((month, day), length) in [
            ((1, 1), 3),
            (spring, 7),
            ((4, 4), 3),
            ((5, 1), 5),
            (dragon, 3),
            (autumn, 3),
            ((10, 1), 7),
        ] {
            let start = Date::from_ymd(year, month, day).expect("projected holiday anchor");
            holidays.extend((0..length).map(|offset| start.add_days(offset)));
        }
    }
    holidays
}
