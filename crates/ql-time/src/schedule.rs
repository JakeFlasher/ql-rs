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
    ThirdWednesdayInclusive,
    /// Pre-Big-Bang CDS, with a minimum 30-calendar-day first stub.
    OldCds,
    Cds,
    Cds2015,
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
    /// Fixed-leg reference periods roll the irregular endpoint using the schedule EOM rule.
    pub fn coupon_reference_periods(&self, tenor: Period) -> Result<Vec<(Date, Date)>, TimeError> {
        let backward = match tenor {
            Period::Days(n) if n > 0 => Period::Days(-n),
            Period::Weeks(n) if n > 0 => Period::Weeks(-n),
            Period::Months(n) if n > 0 => Period::Months(-n),
            Period::Years(n) if n > 0 => Period::Years(-n),
            Period::Frequency(n, f)
                if n > 0 && !matches!(f, Frequency::Once | Frequency::NoFrequency) =>
            {
                Period::Frequency(-n, f)
            }
            _ => return Err(TimeError::InvalidSchedule("invalid reference tenor")),
        };
        self.reference_periods(false, |d, first| {
            self.calendar.try_advance(
                d,
                if first { backward } else { tenor },
                self.convention,
                self.end_of_month,
            )
        })
    }
    /// Term and overnight floating legs roll by a civil tenor and then adjust,
    /// without forcing EOM. A single irregular coupon rolls both endpoints.
    pub fn floating_coupon_reference_periods(
        &self,
        tenor: Period,
        adjustment: BusinessDayConvention,
    ) -> Result<Vec<(Date, Date)>, TimeError> {
        let step = Step::from_period(tenor, DateGenerationRule::Forward)?;
        self.reference_periods(true, |d, first| {
            let raw = step
                .at(d, if first { -1 } else { 1 }, false)
                .ok_or(TimeError::OutOfRange)?;
            self.calendar.try_adjust(raw, adjustment)
        })
    }
    fn reference_periods(
        &self,
        both: bool,
        roll: impl Fn(Date, bool) -> Result<Date, TimeError>,
    ) -> Result<Vec<(Date, Date)>, TimeError> {
        let dates = self.dates();
        if dates.len() < 2
            || self.is_regular.len() != dates.len() - 1
            || dates.windows(2).any(|w| w[0] >= w[1])
        {
            return Err(TimeError::InvalidSchedule("invalid accrual schedule"));
        }
        dates
            .windows(2)
            .enumerate()
            .map(|(i, w)| {
                let stub = !self.is_regular[i];
                let first = stub && i == 0;
                let last = stub && i + 2 == dates.len() && (both || !first);
                let rs = if first { roll(w[1], true)? } else { w[0] };
                let re = if last { roll(w[0], false)? } else { w[1] };
                if rs >= re {
                    return Err(TimeError::InvalidSchedule("invalid reference dates"));
                }
                Ok((rs, re))
            })
            .collect()
    }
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
    /// A relative maturity is a civil tenor from effective date. Date rolls
    /// and business-day convention are applied when the schedule is built.
    pub fn from_tenor(
        effective_date: Date,
        maturity_tenor: Period,
        payment_tenor: Period,
        calendar: Arc<BitsetCalendar>,
    ) -> Result<Self, TimeError> {
        let end = Step::from_period(maturity_tenor, DateGenerationRule::Forward)?
            .at(effective_date, 1, false)
            .ok_or(TimeError::OutOfRange)?;
        Ok(Self::new(effective_date, end, payment_tenor, calendar))
    }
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
        use DateGenerationRule::*;
        let (start, end) = (self.effective_date, self.termination_date);
        let modern_cds = matches!(self.rule, Cds | Cds2015);
        if start == end && (modern_cds || self.rule == OldCds) {
            return Err(TimeError::InvalidSchedule("zero-length CDS schedule"));
        }
        if start > end {
            return Err(TimeError::InvalidSchedule(
                "effective date follows termination",
            ));
        }
        let step = Step::from_period(self.tenor, self.rule)?;
        let eom = self.end_of_month && matches!(step, Step::Months(m) if m > 0);
        if eom && !matches!(self.rule, Forward | Backward) {
            return Err(TimeError::InvalidSchedule(
                "end-of-month incompatible with rule",
            ));
        }
        // A stub coincident with its natural endpoint is absent. A stub at
        // the opposite endpoint explicitly requests a single coupon.
        let first = self.first_date.filter(|&d| d != start);
        let last = self.next_to_last_date.filter(|&d| d != end);
        for stub in [first, last].into_iter().flatten() {
            if stub < start || stub > end {
                return Err(TimeError::InvalidSchedule("stub outside schedule"));
            }
            match self.rule {
                Forward | Backward => {}
                ThirdWednesday | ThirdWednesdayInclusive
                    if stub == Date::imm_date(stub.year(), stub.month())? => {}
                _ => return Err(TimeError::InvalidSchedule("stub incompatible with rule")),
            }
        }
        if matches!((first, last), (Some(a), Some(b)) if a > b) {
            return Err(TimeError::InvalidSchedule(
                "first date follows next-to-last date",
            ));
        }
        let convention = self.convention;
        let term = self.termination_convention.unwrap_or(convention);
        let adjust = |d, c| self.calendar.try_adjust(d, c);
        let mut dates = SmallVec::<[Date; 64]>::new();
        let mut regular = SmallVec::<[bool; 64]>::new();
        if start == end {
            // Preserve the zero-length contract: one date, no coupon periods.
            dates.push(adjust(end, term)?);
        } else {
            let backward = self.rule == Backward;
            let twentieth = matches!(self.rule, Twentieth | TwentiethImm | OldCds | Cds | Cds2015);
            let (origin, finish, seed_stub, exit_stub, direction) = if backward {
                (end, start, last, first, -1)
            } else {
                (start, end, first, last, 1)
            };
            let mut seed = if modern_cds {
                let prev = previous_cds_twentieth(start)?;
                // If the previous coupon has not paid yet, retain its accrual period.
                if adjust(prev, convention)? > start {
                    dates.push(shift_months_checked(prev, -3)?);
                    regular.push(true);
                }
                prev
            } else {
                origin
            };
            dates.push(seed);
            if self.rule == Zero {
                dates.push(end);
                regular.push(true);
            } else {
                let is_regular_step = |from: Date, to: Date, dir: i64| -> Result<bool, TimeError> {
                    let snap = eom && self.calendar.try_is_end_of_month(from)?;
                    let Some(expected) = step.at(from, dir, snap) else {
                        return Ok(false);
                    };
                    if expected == to {
                        return Ok(true);
                    }
                    Ok(snap
                        && (expected.year(), expected.month()) == (to.year(), to.month())
                        && self.calendar.try_is_end_of_month(to)?)
                };
                if let Some(d) = seed_stub {
                    dates.push(d);
                    regular.push(is_regular_step(origin, d, direction)?);
                    seed = d;
                } else if twentieth {
                    let mut next = next_twentieth(start, self.rule)?;
                    if self.rule == OldCds && next - start < 30 {
                        next = shift_months_checked(next, 3)?;
                    }
                    if next != start {
                        dates.push(next);
                        regular.push(modern_cds);
                        seed = next;
                    }
                }
                let stop = exit_stub.unwrap_or(finish);
                let seed_eom = eom && self.calendar.try_is_end_of_month(seed)?;
                // Every regular roll uses the same seed. Rolling Jan 31 from Feb 28
                // instead would permanently drift to the 28th.
                let count = step.periods_between(seed, stop);
                if count > 1_000_000 {
                    return Err(TimeError::InvalidSchedule(
                        "schedule exceeds one million periods",
                    ));
                }
                for k in 1..=count + 1 {
                    let Some(d) = step.at(seed, direction * k, seed_eom) else {
                        break;
                    };
                    if seed_eom
                        && (d.year(), d.month()) == (stop.year(), stop.month())
                        && self.calendar.try_is_end_of_month(stop)?
                    {
                        if adjust(*dates.last().unwrap(), convention)? != adjust(stop, convention)?
                        {
                            dates.push(stop);
                            regular.push(true);
                        }
                        break;
                    }
                    if if backward { d < stop } else { d > stop } {
                        break;
                    }
                    if adjust(*dates.last().unwrap(), convention)? != adjust(d, convention)? {
                        dates.push(d);
                        regular.push(true);
                    }
                }
                if let Some(d) = exit_stub {
                    let prev = *dates.last().unwrap();
                    if adjust(prev, convention)? != adjust(d, convention)? {
                        dates.push(d);
                        regular.push(is_regular_step(prev, d, direction)?);
                    }
                }
                let finish_conv = if backward { convention } else { term };
                let prev = *dates.last().unwrap();
                if adjust(prev, finish_conv)? != adjust(finish, finish_conv)? {
                    let d = if twentieth {
                        next_twentieth(finish, self.rule)?
                    } else {
                        finish
                    };
                    dates.push(d);
                    regular.push(twentieth || is_regular_step(prev, d, direction)?);
                }
                if backward {
                    dates.reverse();
                    regular.reverse();
                }
            }
            if dates.len() < 2 {
                return Err(TimeError::InvalidSchedule(
                    "adjusted schedule has no periods",
                ));
            }
            let month_ends = eom && self.calendar.try_is_end_of_month(seed)?;
            let last_index = dates.len() - 1;
            for (i, d) in dates.iter_mut().enumerate() {
                let inner = i > 0 && i < last_index;
                if self.rule == ThirdWednesdayInclusive || (self.rule == ThirdWednesday && inner) {
                    *d = Date::imm_date(d.year(), d.month())?;
                } else if month_ends && inner && Some(*d) != first && Some(*d) != last {
                    let (y, m, _) = d.ymd();
                    *d = Date::from_ymd(y, m, crate::days_in_month(y, m))?;
                }
                if !(i == 0 && self.rule == OldCds || i == last_index && modern_cds) {
                    *d = adjust(*d, if i == last_index { term } else { convention })?;
                }
            }
            // A roll can coincide with, or run past, an endpoint. Keep the
            // contractual endpoint and flag a truncated adjacent period as a stub.
            if dates[last_index - 1] >= dates[last_index] && dates.len() > 2 {
                regular[last_index - 2] = dates[last_index - 1] == dates[last_index];
                dates.remove(last_index - 1);
                regular.pop();
            }
            if dates.len() > 2 && dates[1] <= dates[0] {
                regular[1] = dates[1] == dates[0];
                dates.remove(1);
                regular.remove(0);
            }
            if dates.windows(2).any(|w| w[0] >= w[1]) {
                return Err(TimeError::InvalidSchedule(
                    "adjusted dates not strictly increasing",
                ));
            }
        }
        Ok(Schedule {
            dates,
            is_regular: regular,
            convention,
            calendar: self.calendar,
            end_of_month: eom,
        })
    }
    pub fn build(self) -> Schedule {
        self.try_build().expect("valid schedule")
    }
}
#[derive(Clone, Copy)]
enum Step {
    Days(i64),
    Months(i64),
}

impl Step {
    fn from_period(p: Period, rule: DateGenerationRule) -> Result<Self, TimeError> {
        let step = match p {
            Period::Days(n) => Self::Days(i64::from(n)),
            Period::Weeks(n) => Self::Days(i64::from(n) * 7),
            Period::Months(n) => Self::Months(i64::from(n)),
            Period::Years(n) => Self::Months(i64::from(n) * 12),
            Period::Frequency(n, Frequency::Weekly) => Self::Days(i64::from(n) * 7),
            Period::Frequency(n, Frequency::Daily) => Self::Days(i64::from(n)),
            Period::Frequency(_, Frequency::Once) if rule == DateGenerationRule::Zero => {
                Self::Days(0)
            }
            Period::Frequency(_, Frequency::NoFrequency | Frequency::Once) => {
                return Err(TimeError::InvalidSchedule("invalid schedule frequency"));
            }
            Period::Frequency(n, f) => Self::Months(i64::from(n) * i64::from(f.months())),
        };
        let (Self::Days(n) | Self::Months(n)) = step;
        if n < 0 || (n == 0 && rule != DateGenerationRule::Zero) {
            return Err(TimeError::InvalidSchedule("tenor must be positive"));
        }
        Ok(step)
    }

    fn month_index(d: Date) -> i64 {
        let (y, m, _) = d.ymd();
        i64::from(y) * 12 + i64::from(m) - 1
    }

    fn periods_between(self, a: Date, b: Date) -> i64 {
        match self {
            Self::Days(n) => (i64::from(a.days()) - i64::from(b.days())).abs() / n,
            Self::Months(n) => (Self::month_index(a) - Self::month_index(b)).abs() / n,
        }
    }

    fn at(self, seed: Date, k: i64, snap_eom: bool) -> Option<Date> {
        match self {
            Self::Days(n) => i32::try_from(i64::from(seed.days()) + n * k)
                .ok()
                .map(Date::from_days),
            Self::Months(n) => {
                let i = Self::month_index(seed) + n * k;
                let y = i32::try_from(i.div_euclid(12)).ok()?;
                let m = (i.rem_euclid(12) + 1) as u8;
                let days = crate::days_in_month(y, m);
                let day = if snap_eom { days } else { seed.day().min(days) };
                Date::from_ymd(y, m, day).ok()
            }
        }
    }
}

fn next_twentieth(date: Date, rule: DateGenerationRule) -> Result<Date, TimeError> {
    let (y, m, d) = date.ymd();
    let mut i = i64::from(y) * 12 + i64::from(m) - 1 + i64::from(d > 20);
    if rule != DateGenerationRule::Twentieth {
        i += (2 - i.rem_euclid(3)).rem_euclid(3);
    }
    Date::from_ymd(i.div_euclid(12) as i32, (i.rem_euclid(12) + 1) as u8, 20)
}
fn previous_cds_twentieth(date: Date) -> Result<Date, TimeError> {
    let i = Step::month_index(date) - i64::from(date.day() < 20);
    let i = i - (i + 1).rem_euclid(3);
    Date::from_ymd(i.div_euclid(12) as i32, (i.rem_euclid(12) + 1) as u8, 20)
}

fn shift_months_checked(date: Date, months: i64) -> Result<Date, TimeError> {
    Step::Months(months)
        .at(date, 1, false)
        .ok_or(TimeError::OutOfRange)
}

/// Unadjusted standardized CDS maturity; not the final adjusted premium payment date.
/// A CDS2015 zero-tenor contract has no live maturity in the June/December
/// anchor windows and returns `Ok(None)`. OldCDS does not define zero tenor.
pub fn cds_maturity(
    trade_date: Date,
    tenor: Period,
    rule: DateGenerationRule,
) -> Result<Option<Date>, TimeError> {
    use DateGenerationRule::{Cds, Cds2015, OldCds};
    if !matches!(rule, Cds | Cds2015 | OldCds) {
        return Err(TimeError::InvalidSchedule("not a CDS rule"));
    }
    let months = match tenor {
        Period::Years(n) => 12 * i64::from(n),
        Period::Months(n) => i64::from(n),
        Period::Frequency(n, f) if f.months() > 0 => i64::from(n) * i64::from(f.months()),
        _ => {
            return Err(TimeError::InvalidSchedule(
                "CDS maturity tenor must be in months or years",
            ));
        }
    };
    if months < 0 || months % 3 != 0 || (months == 0 && rule == OldCds) {
        return Err(TimeError::InvalidSchedule("invalid CDS maturity tenor"));
    }
    let anchor = previous_cds_twentieth(trade_date)?;
    let skip_quarter = rule == Cds2015 && matches!(anchor.month(), 6 | 12);
    if skip_quarter && months == 0 {
        Ok(None)
    } else {
        shift_months_checked(anchor, months + if skip_quarter { 0 } else { 3 }).map(Some)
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
