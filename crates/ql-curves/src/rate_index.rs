//! Dated interbank and overnight observations. Forecast time is measured by the
//! forwarding curve's clock; the simple deposit accrues on the index's clock.
use crate::curves::{YieldTermStructure, curve_time};
use ql_ad::{Real, TapeScope};
use ql_time::{
    BitsetCalendar, BusinessDayConvention as Bdc, Date, DayCounter, Period, TimeError, Weekday,
};
use std::sync::Arc;
use thiserror::Error;

mod presets;
pub use presets::BmaIndex;

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum RateIndexError {
    #[error("invalid index convention")]
    InvalidConvention,
    #[error("not a valid fixing day: {0:?}")]
    InvalidFixingDate(Date),
    #[error("duplicate fixing date: {0:?}")]
    DuplicateFixing(Date),
    #[error("non-finite historical fixing")]
    InvalidFixing,
    #[error("fixing history belongs to another index")]
    WrongHistory,
    #[error("required historical fixing missing on {0:?}")]
    MissingFixing(Date),
    #[error("index accrual must be finite and positive")]
    InvalidAccrual,
    #[error("curve date, discount factor, or projected index rate is invalid")]
    InvalidProjection,
    #[error(transparent)]
    Calendar(#[from] TimeError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FixingBasis {
    /// QuantLib fixing-date semantics.
    #[default]
    FixingDate,
    /// Use the index's stated business-day publication lag.
    PublicationDate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TodayFixing {
    #[default]
    UseIfKnown,
    Require,
    Forecast,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FixingPolicy {
    pub basis: FixingBasis,
    pub today: TodayFixing,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexObservation {
    pub fixing_date: Date,
    pub publication_date: Date,
    pub value_date: Date,
    pub maturity_date: Date,
    pub year_fraction: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum IndexKind {
    #[default]
    Standard,
    /// Annualized compound rate `(D0 / D1)^(1 / alpha) - 1`, used by BRL CDI on Business/252.
    ExponentialAnnual,
    /// SIFMA / BMA Municipal Swap Index: weekly Wednesday fixing (or first open day after a
    /// holiday Wednesday), 1-business-day value lag, maturity 1 business day after next Wednesday.
    Bma,
}

pub(crate) fn previous_wednesday(d: Date) -> Result<Date, TimeError> {
    let back = match d.weekday() {
        Weekday::Wednesday => 0,
        Weekday::Thursday => 1,
        Weekday::Friday => 2,
        Weekday::Saturday => 3,
        Weekday::Sunday => 4,
        Weekday::Monday => 5,
        Weekday::Tuesday => 6,
    };
    d.days()
        .checked_sub(back)
        .map(Date::from_days)
        .ok_or(TimeError::OutOfRange)
}

pub(crate) fn next_wednesday(d: Date) -> Result<Date, TimeError> {
    let shifted = d
        .days()
        .checked_add(7)
        .map(Date::from_days)
        .ok_or(TimeError::OutOfRange)?;
    previous_wednesday(shifted)
}

/// An immutable fixing convention. Two-calendar indices advance the spot lag
/// on the fixing calendar before adjusting the result on the joint calendar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RateIndex {
    pub(crate) name: String,
    pub(crate) tenor: Period,
    pub(crate) fixing: Arc<BitsetCalendar>,
    pub(crate) joint: Option<Arc<BitsetCalendar>>,
    pub(crate) fixing_days: u32,
    pub(crate) publication_days: u32,
    pub(crate) convention: Bdc,
    pub(crate) eom: bool,
    pub(crate) dc: DayCounter,
    pub(crate) kind: IndexKind,
}

impl RateIndex {
    /// Custom overnight convention (including spot-lagged overnight deposits).
    pub fn overnight(
        name: impl Into<String>,
        calendar: Arc<BitsetCalendar>,
        fixing_days: u32,
        publication_days: u32,
        dc: DayCounter,
    ) -> Result<Self, RateIndexError> {
        let name = name.into();
        if name.trim().is_empty()
            || fixing_days > i32::MAX as u32
            || publication_days > i32::MAX as u32
        {
            return Err(RateIndexError::InvalidConvention);
        }
        Ok(Self {
            name,
            tenor: Period::Days(1),
            fixing: calendar,
            joint: None,
            fixing_days,
            publication_days,
            convention: Bdc::Following,
            eom: false,
            dc,
            kind: IndexKind::Standard,
        })
    }

    pub(crate) fn named_on(
        name: &str,
        cal: BitsetCalendar,
        publication_days: u32,
        dc: DayCounter,
    ) -> Self {
        Self::overnight(name, Arc::new(cal), 0, publication_days, dc)
            .expect("valid overnight convention")
    }
    pub fn sofr() -> Self {
        Self::named_on("SOFR", BitsetCalendar::us_sofr(), 1, DayCounter::Act360)
    }
    pub fn fed_funds() -> Self {
        Self::named_on(
            "FedFunds",
            BitsetCalendar::us_federal_reserve(),
            1,
            DayCounter::Act360,
        )
    }
    pub fn estr() -> Self {
        Self::named_on("ESTR", BitsetCalendar::target(), 1, DayCounter::Act360)
    }
    pub fn sonia() -> Self {
        Self::named_on(
            "SONIA",
            BitsetCalendar::uk_settlement(),
            1,
            DayCounter::Act365Fixed,
        )
    }
    pub fn saron() -> Self {
        Self::named_on(
            "SARON",
            BitsetCalendar::switzerland(),
            0,
            DayCounter::Act360,
        )
    }
    pub fn tona() -> Self {
        Self::named_on("TONA", BitsetCalendar::japan(), 1, DayCounter::Act365Fixed)
    }

    /// Custom term index. The deposit's tenor and adjustment convention belong
    /// to the index, not the forwarding curve. Use `overnight` for one-day deposits.
    pub fn ibor(
        name: impl Into<String>,
        tenor: Period,
        fixing_calendar: Arc<BitsetCalendar>,
        fixing_days: u32,
        convention: Bdc,
        end_of_month: bool,
        dc: DayCounter,
    ) -> Result<Self, RateIndexError> {
        let tenor = match tenor {
            Period::Days(n) if n > 1 => tenor,
            Period::Months(n) if n > 0 && n % 12 == 0 => Period::Years(n / 12),
            Period::Weeks(n) | Period::Months(n) | Period::Years(n) if n > 0 => tenor,
            _ => return Err(RateIndexError::InvalidConvention),
        };
        let mut index = Self::overnight(name, fixing_calendar, fixing_days, 0, dc)?;
        index.tenor = tenor;
        index.convention = convention;
        index.eom = end_of_month;
        Ok(index)
    }

    pub(crate) fn term(
        name: &str,
        tenor: Period,
        fixing: BitsetCalendar,
    ) -> Result<Self, RateIndexError> {
        let (convention, eom) = match tenor {
            Period::Weeks(_) => (Bdc::Following, false),
            Period::Months(_) | Period::Years(_) => (Bdc::ModifiedFollowing, true),
            _ => return Err(RateIndexError::InvalidConvention),
        };
        Self::ibor(
            name,
            tenor,
            Arc::new(fixing),
            2,
            convention,
            eom,
            DayCounter::Act360,
        )
    }

    /// Keep the fixing lag on the fixing calendar but require the value
    /// date and maturity roll to be open in both markets.
    pub fn with_financial_center(mut self, other: &BitsetCalendar) -> Result<Self, RateIndexError> {
        if self.is_overnight() || self.kind == IndexKind::Bma {
            return Err(RateIndexError::InvalidConvention);
        }
        let label = format!("{} + {}", self.fixing.name(), other.name());
        self.joint = Some(Arc::new(self.fixing.join_holidays(other, &label)));
        Ok(self)
    }

    /// Week, month or year EURIBOR deposit.
    pub fn euribor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::term("EURIBOR", tenor, BitsetCalendar::target())
    }

    /// Historical USD LIBOR: advance two London business days, then adjust
    /// onto a date open both in London and in the US LiborImpact market.
    pub fn usd_libor(tenor: Period) -> Result<Self, RateIndexError> {
        Self::term("USD-LIBOR", tenor, BitsetCalendar::uk_settlement())?
            .with_financial_center(&BitsetCalendar::us_libor_impact())
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn tenor(&self) -> Period {
        self.tenor
    }
    pub fn is_overnight(&self) -> bool {
        self.tenor == Period::Days(1)
    }
    /// True for fixings quoted as effective annual yields (BRL CDI), rather
    /// than simple deposit rates. This follows the index upon rebinding.
    pub fn is_annual_effective(&self) -> bool {
        self.kind == IndexKind::ExponentialAnnual
    }
    pub fn day_counter(&self) -> &DayCounter {
        &self.dc
    }
    pub fn fixing_calendar(&self) -> &BitsetCalendar {
        &self.fixing
    }
    pub fn business_day_convention(&self) -> Bdc {
        self.convention
    }
    pub fn end_of_month(&self) -> bool {
        self.eom
    }
    pub fn fixing_days(&self) -> u32 {
        self.fixing_days
    }

    pub fn is_valid_fixing_date(&self, d: Date) -> bool {
        if !self.fixing.is_business_day(d) {
            return false;
        }
        if self.kind == IndexKind::Bma {
            let Ok(wed) = previous_wednesday(d) else {
                return false;
            };
            return self.fixing.business_days_between(wed, d) == 0;
        }
        true
    }

    fn check_fixing(&self, d: Date) -> Result<(), RateIndexError> {
        if !self.is_valid_fixing_date(d) {
            return Err(RateIndexError::InvalidFixingDate(d));
        }
        Ok(())
    }

    pub fn publication_date(&self, fixing: Date) -> Result<Date, RateIndexError> {
        self.check_fixing(fixing)?;
        Ok(self.fixing.try_advance(
            fixing,
            Period::Days(self.publication_days as i32),
            Bdc::Following,
            false,
        )?)
    }

    /// Backwards fixing-calendar lag. For joint-market indices this is not
    /// necessarily the unique fixing that would generate `value`.
    pub fn fixing_date(&self, value: Date) -> Result<Date, RateIndexError> {
        Ok(self.fixing.try_advance(
            value,
            Period::Days(-(self.fixing_days as i32)),
            Bdc::Following,
            false,
        )?)
    }
    pub fn value_date(&self, fixing: Date) -> Result<Date, RateIndexError> {
        self.check_fixing(fixing)?;
        let d = self.fixing.try_advance(
            fixing,
            Period::Days(self.fixing_days as i32),
            Bdc::Following,
            false,
        )?;
        Ok(if let Some(c) = &self.joint {
            c.try_adjust(d, Bdc::Following)?
        } else {
            d
        })
    }
    pub fn maturity_date(&self, value: Date) -> Result<Date, RateIndexError> {
        if self.kind == IndexKind::Bma {
            let fixing_date = self.fixing.try_advance(
                value,
                Period::Days(-(self.fixing_days as i32)),
                Bdc::Following,
                false,
            )?;
            let next_wed = next_wednesday(fixing_date)?;
            return Ok(self.fixing.try_advance(
                next_wed,
                Period::Days(self.fixing_days as i32),
                Bdc::Following,
                false,
            )?);
        }
        Ok(self.joint.as_ref().unwrap_or(&self.fixing).try_advance(
            value,
            self.tenor,
            self.convention,
            self.eom,
        )?)
    }
    pub fn resolve(&self, fixing: Date) -> Result<IndexObservation, RateIndexError> {
        let value = self.value_date(fixing)?;
        let maturity = self.maturity_date(value)?;
        let alpha = self.dc.year_fraction(value, maturity, None, None);
        if !(alpha.is_finite() && alpha > 0. && maturity > value) {
            return Err(RateIndexError::InvalidAccrual);
        }
        Ok(IndexObservation {
            fixing_date: fixing,
            publication_date: self.publication_date(fixing)?,
            value_date: value,
            maturity_date: maturity,
            year_fraction: alpha,
        })
    }

    /// Return a historical observation, or None when this policy requires a
    /// forecast. A later rate already stored in the supplied history is ignored.
    pub fn historical_fixing(
        &self,
        fixing: Date,
        as_of: Date,
        policy: FixingPolicy,
        history: &IndexFixings,
    ) -> Result<Option<f64>, RateIndexError> {
        if self != &history.index {
            return Err(RateIndexError::WrongHistory);
        }
        let event = match policy.basis {
            FixingBasis::FixingDate => {
                self.check_fixing(fixing)?;
                fixing
            }
            FixingBasis::PublicationDate => self.publication_date(fixing)?,
        };
        if event > as_of || event == as_of && policy.today == TodayFixing::Forecast {
            return Ok(None);
        }
        let known = history
            .data
            .binary_search_by_key(&fixing, |&(d, _)| d)
            .ok()
            .map(|i| history.data[i].1);
        if known.is_none() && (event < as_of || policy.today == TodayFixing::Require) {
            return Err(RateIndexError::MissingFixing(fixing));
        }
        Ok(known)
    }

    /// The curve can only forecast a deposit starting on or after its reference date.
    pub fn forecast_fixing<T: Real>(
        &self,
        fixing: Date,
        curve: &(impl YieldTermStructure<T> + ?Sized),
        curve_clock: &DayCounter,
    ) -> Result<T, RateIndexError> {
        TapeScope::rollback_on_err(|| {
            let o = self.resolve(fixing)?;
            let growth = forecast_log_growth(o.value_date, o.maturity_date, curve, curve_clock)?;
            self.fixing_from_log_growth(growth, o.year_fraction)
        })
    }

    /// Convert a deposit's log discount ratio to the index quotation.
    /// The fraction is on the index clock, including Business/252 for CDI.
    pub fn fixing_from_log_growth<T: Real>(
        &self,
        growth: T,
        year_fraction: f64,
    ) -> Result<T, RateIndexError> {
        TapeScope::rollback_on_err(|| {
            if !year_fraction.is_finite() || year_fraction <= 0. {
                return Err(RateIndexError::InvalidAccrual);
            }
            if !growth.all_lanes_finite() {
                return Err(RateIndexError::InvalidProjection);
            }
            let rate = match self.kind {
                IndexKind::Standard | IndexKind::Bma => growth.exp_m1() / year_fraction,
                IndexKind::ExponentialAnnual => (growth / year_fraction).exp_m1(),
            };
            rate.all_lanes_finite()
                .then_some(rate)
                .ok_or(RateIndexError::InvalidProjection)
        })
    }

    pub fn fixing<T: Real>(
        &self,
        fixing: Date,
        as_of: Date,
        policy: FixingPolicy,
        history: &IndexFixings,
        curve: &(impl YieldTermStructure<T> + ?Sized),
        curve_clock: &DayCounter,
    ) -> Result<T, RateIndexError> {
        TapeScope::rollback_on_err(|| {
            if let Some(x) = self.historical_fixing(fixing, as_of, policy, history)? {
                return Ok(T::from_f64(x));
            }
            // The forwarding curve may start at spot settlement. Its domain
            // applies to the underlying deposit, not the history cut-off date.
            self.forecast_fixing(fixing, curve, curve_clock)
        })
    }
}

/// Forward log growth over an aligned deposit interval, `ln(D(start)/D(end))`.
/// The explicit day counter is the curve's time basis, not the deposit accrual convention.
pub fn forecast_log_growth<T: Real>(
    start: Date,
    end: Date,
    curve: &(impl YieldTermStructure<T> + ?Sized),
    curve_clock: &DayCounter,
) -> Result<T, RateIndexError> {
    TapeScope::rollback_on_err(|| {
        let origin = curve.reference_date();
        let a = curve_time(curve_clock, origin, start);
        let b = curve_time(curve_clock, origin, end);
        if start < origin
            || end < start
            || !a.is_finite()
            || !b.is_finite()
            || !(0.0..=b).contains(&a)
        {
            return Err(RateIndexError::InvalidProjection);
        }
        let d0 = curve.discount_factor(a);
        let d1 = curve.discount_factor(b);
        if !d0.all_lanes_finite() || !d1.all_lanes_finite() || d0.val() <= 0. || d1.val() <= 0. {
            return Err(RateIndexError::InvalidProjection);
        }
        let g = crate::log_discount_ratio(curve, a, d0, b, d1);
        g.all_lanes_finite()
            .then_some(g)
            .ok_or(RateIndexError::InvalidProjection)
    })
}

/// Immutable, validated fixing-date observations for a single index and tenor.
#[derive(Clone, Debug, PartialEq)]
pub struct IndexFixings {
    index: RateIndex,
    data: Vec<(Date, f64)>,
}
impl IndexFixings {
    /// Index and tenor whose observations are stored in this snapshot.
    pub fn index(&self) -> &RateIndex {
        &self.index
    }
    pub fn empty(index: &RateIndex) -> Self {
        Self {
            index: index.clone(),
            data: vec![],
        }
    }
    pub fn try_new(
        index: &RateIndex,
        mut observations: Vec<(Date, f64)>,
    ) -> Result<Self, RateIndexError> {
        for &(d, x) in &observations {
            index.check_fixing(d)?;
            if !x.is_finite() {
                return Err(RateIndexError::InvalidFixing);
            }
        }
        observations.sort_by_key(|p| p.0);
        if let Some(w) = observations.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(RateIndexError::DuplicateFixing(w[0].0));
        }
        Ok(Self {
            index: index.clone(),
            data: observations,
        })
    }
}
