use crate::{BitsetCalendar, BusinessDayConvention, Date, Frequency, Period, TimeError};
use smallvec::SmallVec;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DateGenerationRule {
    Backward,
    Forward,
    Zero,
    ThirdWednesday,
    Twentieth,
    TwentiethImm,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    pub dates: SmallVec<[Date; 64]>,
    pub is_regular: SmallVec<[bool; 64]>,
    pub convention: BusinessDayConvention,
    pub calendar: Arc<BitsetCalendar>,
    pub end_of_month: bool,
}
impl Schedule {
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }
    pub fn is_regular(&self) -> &[bool] {
        &self.is_regular
    }
    pub fn len(&self) -> usize {
        self.dates.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dates.is_empty()
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScheduleBuilder {
    effective_date: Date,
    termination_date: Date,
    tenor: Period,
    calendar: Arc<BitsetCalendar>,
    convention: BusinessDayConvention,
    termination_convention: Option<BusinessDayConvention>,
    rule: DateGenerationRule,
    end_of_month: bool,
    first_date: Option<Date>,
    next_to_last_date: Option<Date>,
}
impl ScheduleBuilder {
    pub fn new(
        effective_date: Date,
        termination_date: Date,
        tenor: Period,
        calendar: Arc<BitsetCalendar>,
    ) -> Self {
        Self {
            effective_date,
            termination_date,
            tenor,
            calendar,
            convention: BusinessDayConvention::Following,
            termination_convention: None,
            rule: DateGenerationRule::Backward,
            end_of_month: false,
            first_date: None,
            next_to_last_date: None,
        }
    }
    pub fn convention(mut self, x: BusinessDayConvention) -> Self {
        self.convention = x;
        self
    }
    pub fn termination_convention(mut self, x: BusinessDayConvention) -> Self {
        self.termination_convention = Some(x);
        self
    }
    pub fn rule(mut self, x: DateGenerationRule) -> Self {
        self.rule = x;
        self
    }
    pub fn date_generation_rule(self, x: DateGenerationRule) -> Self {
        self.rule(x)
    }
    pub fn end_of_month(mut self, x: bool) -> Self {
        self.end_of_month = x;
        self
    }
    pub fn first_date(mut self, x: Option<Date>) -> Self {
        self.first_date = x;
        self
    }
    pub fn next_to_last_date(mut self, x: Option<Date>) -> Self {
        self.next_to_last_date = x;
        self
    }
    pub fn try_build(self) -> Result<Schedule, TimeError> {
        let once_zero = self.rule == DateGenerationRule::Zero
            && matches!(self.tenor, Period::Frequency(_, Frequency::Once));
        let invalid_tenor = match self.tenor {
            Period::Days(v) | Period::Weeks(v) | Period::Months(v) | Period::Years(v) => v <= 0,
            Period::Frequency(v, f) => {
                !once_zero && (v <= 0 || matches!(f, Frequency::NoFrequency | Frequency::Once))
            }
        };
        if invalid_tenor {
            return Err(TimeError::InvalidSchedule("tenor must be positive"));
        }
        if self.effective_date > self.termination_date {
            return Err(TimeError::InvalidSchedule(
                "effective date must not be after termination date",
            ));
        }
        if self
            .first_date
            .is_some_and(|x| x <= self.effective_date || x >= self.termination_date)
        {
            return Err(TimeError::InvalidSchedule(
                "first date is outside the schedule",
            ));
        }
        if self
            .next_to_last_date
            .is_some_and(|x| x <= self.effective_date || x >= self.termination_date)
        {
            return Err(TimeError::InvalidSchedule(
                "next-to-last date is outside the schedule",
            ));
        }
        if let (Some(first), Some(last)) = (self.first_date, self.next_to_last_date)
            && first > last
        {
            return Err(TimeError::InvalidSchedule(
                "first date follows next-to-last date",
            ));
        }
        let mut raw: SmallVec<[Date; 64]> = SmallVec::new();
        match self.rule {
            DateGenerationRule::Zero => {
                raw.push(self.effective_date);
                raw.push(self.termination_date);
            }
            DateGenerationRule::Forward
            | DateGenerationRule::ThirdWednesday
            | DateGenerationRule::Twentieth
            | DateGenerationRule::TwentiethImm => {
                raw.push(self.effective_date);
                let mut cursor = self.effective_date;
                if let Some(x) = self.first_date
                    && x > self.effective_date
                {
                    raw.push(x);
                    cursor = x;
                }
                loop {
                    let n = cursor.add_period(scale_period(self.tenor, 1), self.end_of_month);
                    if n >= self.termination_date {
                        break;
                    }
                    // A zero (or otherwise non-advancing) tenor cannot
                    // generate a schedule.  Without this guard the loop
                    // would run forever because `scale_period` keeps
                    // producing the effective date (e.g. `Period::Days(0)`
                    // or `Frequency::NoFrequency`).
                    if n <= raw.last().copied().unwrap_or(self.effective_date) {
                        break;
                    }
                    if raw.last().copied() != Some(n) {
                        raw.push(n);
                    }
                    cursor = n;
                }
                if let Some(x) = self.next_to_last_date
                    && x > raw.last().copied().unwrap_or(self.effective_date)
                    && x < self.termination_date
                {
                    raw.push(x);
                }
                raw.push(self.termination_date);
            }
            DateGenerationRule::Backward => {
                let mut rev: SmallVec<[Date; 64]> = SmallVec::new();
                rev.push(self.termination_date);
                let mut cursor = self.termination_date;
                if let Some(x) = self.next_to_last_date
                    && x < self.termination_date
                {
                    rev.push(x);
                    cursor = x;
                }
                loop {
                    let p = cursor.add_period(scale_period(self.tenor, -1), self.end_of_month);
                    if p <= self.effective_date {
                        break;
                    }
                    // Guard against a non-advancing tenor for the backward
                    // generation rule as well; otherwise a zero tenor makes
                    // this loop non-terminating.
                    if p >= rev.last().copied().unwrap_or(self.termination_date) {
                        break;
                    }
                    if rev.last().copied() != Some(p) {
                        rev.push(p);
                    }
                    cursor = p;
                }
                if let Some(x) = self.first_date
                    && x > self.effective_date
                    && x < self.termination_date
                {
                    rev.push(x);
                }
                rev.push(self.effective_date);
                rev.reverse();
                raw = rev;
            }
        }
        // Explicit stub dates can be supplied together with a backward
        // generation rule.  Normalize them before adjustment so the returned
        // schedule is strictly chronological and contains no duplicate node.
        raw.sort_unstable();
        raw.dedup();
        let mut adjusted: SmallVec<[Date; 64]> = SmallVec::with_capacity(raw.len());
        for (i, d) in raw.iter().enumerate() {
            let conv = if i + 1 == raw.len() {
                self.termination_convention.unwrap_or(self.convention)
            } else {
                self.convention
            };
            let mut x = *d;
            match self.rule {
                DateGenerationRule::ThirdWednesday => {
                    let (year, month, _) = d.ymd();
                    if let Ok(im) = crate::imm_date(year, month) {
                        x = im;
                    }
                }
                DateGenerationRule::Twentieth => {
                    let (year, month, _) = d.ymd();
                    if let Ok(z) = Date::from_ymd(year, month, 20) {
                        x = z;
                    }
                }
                DateGenerationRule::TwentiethImm => {
                    // IMM regular nodes are anchored to the next quarterly
                    // CDS twentieth.  Keep the effective/termination dates
                    // and explicitly supplied stubs untouched.
                    let explicit_stub = i == 0
                        || i + 1 == raw.len()
                        || self.first_date == Some(*d)
                        || self.next_to_last_date == Some(*d);
                    if !explicit_stub {
                        let (mut year, month, _) = d.ymd();
                        let mut candidate = None;
                        for qmonth in [3_u8, 6, 9, 12] {
                            if qmonth >= month
                                && let Ok(z) = crate::cds_date(year, qmonth)
                                && z >= *d
                            {
                                candidate = Some(z);
                                break;
                            }
                        }
                        if candidate.is_none() {
                            year = year.saturating_add(1);
                            candidate = crate::cds_date(year, 3).ok();
                        }
                        if let Some(z) = candidate {
                            x = z;
                        }
                    }
                }
                _ => {}
            }
            adjusted.push(self.calendar.adjust(x, conv));
        }
        let mut raw_regular: SmallVec<[bool; 64]> =
            SmallVec::with_capacity(raw.len().saturating_sub(1));
        for i in 0..raw.len().saturating_sub(1) {
            raw_regular.push(raw[i].add_period(self.tenor, self.end_of_month) == raw[i + 1]);
        }
        let mut dates: SmallVec<[Date; 64]> = SmallVec::with_capacity(adjusted.len());
        let mut is_regular: SmallVec<[bool; 64]> = SmallVec::with_capacity(raw_regular.len());
        let mut group_last = 0usize;
        for (i, date) in adjusted.iter().copied().enumerate() {
            if dates.is_empty() {
                dates.push(date);
                group_last = i;
                continue;
            }
            if dates.last().copied() == Some(date) {
                group_last = i;
                continue;
            }
            is_regular.push(raw_regular[group_last]);
            dates.push(date);
            group_last = i;
        }
        Ok(Schedule {
            dates,
            is_regular,
            convention: self.convention,
            calendar: self.calendar,
            end_of_month: self.end_of_month,
        })
    }
    pub fn build(self) -> Schedule {
        self.try_build().expect("valid schedule")
    }
}
fn scale_period(p: Period, n: i32) -> Period {
    match p {
        Period::Days(v) => Period::Days(v.saturating_mul(n)),
        Period::Weeks(v) => Period::Weeks(v.saturating_mul(n)),
        Period::Months(v) => Period::Months(v.saturating_mul(n)),
        Period::Years(v) => Period::Years(v.saturating_mul(n)),
        Period::Frequency(v, f) => Period::Frequency(v.saturating_mul(n), f),
    }
}
impl From<Frequency> for Period {
    fn from(f: Frequency) -> Self {
        match f {
            Frequency::Annual => Self::Years(1),
            Frequency::Semiannual | Frequency::Biannual => Self::Months(6),
            Frequency::Quarterly => Self::Months(3),
            Frequency::EveryFourthMonth => Self::Months(4),
            Frequency::Bimonthly => Self::Months(2),
            Frequency::Monthly => Self::Months(1),
            Frequency::Weekly => Self::Weeks(1),
            Frequency::Daily => Self::Days(1),
            Frequency::Once | Frequency::NoFrequency => Self::Years(1),
        }
    }
}
