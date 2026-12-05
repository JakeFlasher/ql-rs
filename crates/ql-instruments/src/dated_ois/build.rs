//! Trade-date construction of a dated OIS. Settlement, accrual rolls and coupon
//! payment calendars are independent conventions.

use super::{DatedOisError, DatedOisSwap, DatedOisTerms};
use ql_curves::Compounding;
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DateGenerationRule, Frequency, Period,
    Schedule, ScheduleBuilder, TimeError,
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OisMaturity {
    Tenor(Period),
    /// Contractual termination, before each leg's termination adjustment.
    Date(Date),
}

#[derive(Clone, Debug)]
pub struct OisScheduleRules {
    pub calendar: Arc<BitsetCalendar>,
    pub convention: Bdc,
    pub termination_convention: Bdc,
    pub rule: DateGenerationRule,
    pub first_date: Option<Date>,
    pub next_to_last_date: Option<Date>,
    pub end_of_month: Option<bool>,
}

impl OisScheduleRules {
    pub fn new(calendar: Arc<BitsetCalendar>) -> Self {
        Self {
            calendar,
            convention: Bdc::ModifiedFollowing,
            termination_convention: Bdc::ModifiedFollowing,
            rule: DateGenerationRule::Backward,
            first_date: None,
            next_to_last_date: None,
            end_of_month: None,
        }
    }

    fn schedule(
        &self,
        start: Date,
        end: Date,
        tenor: &mut Period,
        eom: bool,
    ) -> Result<Schedule, DatedOisError> {
        let once = matches!(*tenor, Period::Frequency(n, Frequency::Once) if n >= 0);
        let zero = once || self.rule == DateGenerationRule::Zero;
        if !once
            && !tenor
                .compare_length(Period::Days(0))
                .is_some_and(|o| o.is_gt())
        {
            return Err(DatedOisError::InvalidTerms);
        }
        let rule = if zero {
            DateGenerationRule::Zero
        } else {
            self.rule
        };
        let schedule = ScheduleBuilder::new(start, end, *tenor, self.calendar.clone())
            .convention(self.convention)
            .termination_convention(self.termination_convention)
            .rule(rule)
            .first_date(self.first_date)
            .next_to_last_date(self.next_to_last_date)
            .end_of_month(eom && !zero)
            .try_build()?;
        if zero {
            // A single regular coupon references its actual adjusted interval,
            // not a fictitious recurring anniversary.
            let days =
                i64::from(schedule.dates()[1].days()) - i64::from(schedule.dates()[0].days());
            *tenor = Period::Days(i32::try_from(days).map_err(|_| TimeError::OutOfRange)?);
        }
        Ok(schedule)
    }
}

/// Currency is an explicit uppercase three-letter code, not inferred from the
/// index's name, fixing lag or publication lag. The supplied calendar governs
/// both accrual schedules unless replaced; payments are set in `DatedOisTerms`.
#[derive(Clone, Debug)]
pub struct OisSwapBuilder {
    pub reference_date: Date,
    pub currency: [u8; 3],
    pub maturity: OisMaturity,
    pub settlement_days: Option<u32>,
    /// Defaults to the overnight accrual calendar.
    pub settlement_calendar: Option<Arc<BitsetCalendar>>,
    /// Overrides spot and forward start; mutually exclusive with settlement_days.
    pub effective_date: Option<Date>,
    pub forward_start: Period,
    pub fixed: OisScheduleRules,
    pub overnight: OisScheduleRules,
    /// Fixed-leg coupon compounding convention (defaults to [`Compounding::Simple`]).
    pub fixed_compounding: Compounding,
    /// With no EOM overrides all three rolls infer EOM from effective date on the
    /// overnight calendar. Otherwise unspecified leg flags are false and the
    /// unspecified maturity flag follows the overnight leg.
    pub maturity_end_of_month: Option<bool>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BuiltOisSwap {
    /// Contractual start before the distinct legs' conventions.
    pub effective_date: Date,
    /// Contractual termination before the legs' conventions, not last cash date.
    pub termination_date: Date,
    pub fixed_schedule: Schedule,
    pub overnight_schedule: Schedule,
    pub swap: DatedOisSwap,
}

impl OisSwapBuilder {
    pub fn new(
        reference_date: Date,
        currency: [u8; 3],
        maturity: OisMaturity,
        calendar: Arc<BitsetCalendar>,
    ) -> Self {
        Self {
            reference_date,
            currency,
            maturity,
            settlement_days: None,
            settlement_calendar: None,
            effective_date: None,
            forward_start: Period::Days(0),
            fixed: OisScheduleRules::new(calendar.clone()),
            overnight: OisScheduleRules::new(calendar),
            fixed_compounding: Compounding::Simple,
            maturity_end_of_month: None,
        }
    }

    pub fn with_fixed_compounding(mut self, fixed_compounding: Compounding) -> Self {
        self.fixed_compounding = fixed_compounding;
        self
    }

    /// Build both accrual schedules and resolve the same trade used by
    /// `DatedOisSwap::price` and the dated OIS curve helper.
    pub fn build(self, mut terms: DatedOisTerms<'_>) -> Result<BuiltOisSwap, DatedOisError> {
        if !self.currency.iter().all(u8::is_ascii_uppercase)
            || (self.effective_date.is_some() && self.settlement_days.is_some())
        {
            return Err(DatedOisError::InvalidTerms);
        }
        let cal = &self.overnight.calendar;
        let start = if let Some(date) = self.effective_date {
            date
        } else {
            let days = self.settlement_days.unwrap_or(match &self.currency {
                b"GBP" => 0,
                b"CAD" => 1,
                _ => 2,
            });
            let lag = i32::try_from(days).map_err(|_| DatedOisError::InvalidTerms)?;
            let spot = self
                .settlement_calendar
                .as_ref()
                .unwrap_or(cal)
                .try_advance(
                    self.reference_date,
                    Period::Days(lag),
                    Bdc::Following,
                    false,
                )?;
            // A forward start is a civil offset, NOT another business-day lag.
            let raw = civil_add(spot, self.forward_start, cal)?;
            cal.try_adjust(
                raw,
                if raw < spot {
                    Bdc::Preceding
                } else {
                    Bdc::Following
                },
            )?
        };
        let auto = self.fixed.end_of_month.is_none()
            && self.overnight.end_of_month.is_none()
            && self.maturity_end_of_month.is_none();
        let inferred = auto && cal.try_is_end_of_month(start)?;
        let fixed_eom = self.fixed.end_of_month.unwrap_or(inferred);
        let overnight_eom = self.overnight.end_of_month.unwrap_or(inferred);
        let end = match self.maturity {
            OisMaturity::Date(date) => date,
            OisMaturity::Tenor(p) => {
                let raw = civil_add(start, p, cal)?;
                if p.months() > 0
                    && self.maturity_end_of_month.unwrap_or(overnight_eom)
                    && (inferred || cal.try_is_end_of_month(start)?)
                {
                    cal.try_end_of_month(raw)?
                } else {
                    raw
                }
            }
        };
        if end <= start {
            return Err(DatedOisError::InvalidTerms);
        }
        let fixed_schedule = self
            .fixed
            .schedule(start, end, &mut terms.fixed_tenor, fixed_eom)?;
        let overnight_schedule =
            self.overnight
                .schedule(start, end, &mut terms.overnight_tenor, overnight_eom)?;
        let swap = DatedOisSwap::from_schedules_with_compounding(
            &fixed_schedule,
            &overnight_schedule,
            terms,
            self.fixed_compounding,
        )?;
        Ok(BuiltOisSwap {
            effective_date: start,
            termination_date: end,
            fixed_schedule,
            overnight_schedule,
            swap,
        })
    }
}

/// Checked civil day/week/month/year arithmetic. Only day units have a
/// different (business-day) meaning in Calendar::try_advance.
fn civil_add(d: Date, p: Period, cal: &BitsetCalendar) -> Result<Date, TimeError> {
    match p {
        Period::Days(n) | Period::Frequency(n, Frequency::Daily) => d
            .days()
            .checked_add(n)
            .map(Date::from_days)
            .ok_or(TimeError::OutOfRange),
        Period::Frequency(_, Frequency::Once | Frequency::NoFrequency) => Err(
            TimeError::InvalidSchedule("a civil offset needs a dated period"),
        ),
        _ => cal.try_advance(d, p, Bdc::Unadjusted, false),
    }
}
