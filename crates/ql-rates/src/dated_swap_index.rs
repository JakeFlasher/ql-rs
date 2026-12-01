//! Dated market swap-index fixings. Swap tenor identifies the quoted index;
//! the fixed and floating payment frequencies are independent conventions.
use ql_ad::Real;
use ql_curves::{RateIndex, SwapPayment, SwapValuationDates, TodayFixing, YieldTermStructure};
use ql_instruments::{
    DatedIborError, DatedIborSwap, DatedIborSwapTerms, IborCouponConvention, IborCouponForecast,
    IndexMarket, SwapType,
};
use ql_time::{
    BitsetCalendar, BusinessDayConvention, Date, DayCounter, Period, ScheduleBuilder, TimeError,
};
use std::sync::Arc;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq)]
pub struct DatedSwapIndexTerms {
    pub family_name: String,
    /// Configured family tenor, also used for the short/long index cutoff in a cube.
    pub tenor: Period,
    pub fixing_days: u32,
    pub fixing_calendar: Arc<BitsetCalendar>,
    pub fixed_leg_tenor: Period,
    pub fixed_leg_convention: BusinessDayConvention,
    pub fixed_leg_clock: DayCounter,
    pub ibor_index: Arc<RateIndex>,
    pub forecast: IborCouponForecast,
}
#[derive(Debug, Error, PartialEq)]
pub enum SwapIndexError {
    #[error("invalid swap-index family, rate or month tenor")]
    InvalidTerms,
    #[error("not a swap-index fixing day: {0}")]
    InvalidFixingDate(Date),
    #[error("duplicate {months}-month swap-index fixing on {fixing}")]
    DuplicateFixing { months: i32, fixing: Date },
    #[error("missing {months}-month swap-index fixing on {fixing}")]
    MissingFixing { months: i32, fixing: Date },
    #[error("swap index has no identifiable fixed annuity")]
    NoParRate,
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Underlying(#[from] DatedIborError),
}
fn months(p: Period) -> Result<i32, SwapIndexError> {
    match p {
        Period::Months(n) => Some(n),
        Period::Years(n) => n.checked_mul(12),
        Period::Frequency(n, f) => n.checked_mul(f.months()),
        _ => None,
    }
    .filter(|n| *n > 0)
    .ok_or(SwapIndexError::InvalidTerms)
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedSwapIndex {
    terms: DatedSwapIndexTerms,
    float_calendar: Arc<BitsetCalendar>,
    fixings: Vec<((i32, Date), f64)>,
}
impl DatedSwapIndex {
    /// Fixings belong to this family and are keyed by exact tenor and fixing date.
    /// In particular `Years(1)` and `Months(12)` identify the same rate.
    pub fn new(
        mut terms: DatedSwapIndexTerms,
        fixings: Vec<(Period, Date, f64)>,
    ) -> Result<Self, SwapIndexError> {
        if terms.family_name.trim().is_empty()
            || terms.ibor_index.is_overnight()
            || terms.fixing_days > i32::MAX as u32
        {
            return Err(SwapIndexError::InvalidTerms);
        }
        terms.tenor = Period::Months(months(terms.tenor)?);
        terms.fixed_leg_tenor = Period::Months(months(terms.fixed_leg_tenor)?);
        let mut data = Vec::with_capacity(fixings.len());
        for (p, d, r) in fixings {
            if !terms.fixing_calendar.is_business_day(d) {
                return Err(SwapIndexError::InvalidFixingDate(d));
            }
            if !r.is_finite() {
                return Err(SwapIndexError::InvalidTerms);
            }
            data.push(((months(p)?, d), r));
        }
        data.sort_by_key(|x| x.0);
        if let Some(pair) = data.windows(2).find(|w| w[0].0 == w[1].0) {
            let (months, fixing) = pair[0].0;
            return Err(SwapIndexError::DuplicateFixing { months, fixing });
        }
        let float_calendar = Arc::new(terms.ibor_index.fixing_calendar().clone());
        Ok(Self {
            terms,
            float_calendar,
            fixings: data,
        })
    }
    pub fn terms(&self) -> &DatedSwapIndexTerms {
        &self.terms
    }
    pub fn tenor(&self) -> Period {
        self.terms.tenor
    }
    pub fn fixing_calendar(&self) -> &BitsetCalendar {
        &self.terms.fixing_calendar
    }
    pub fn family_name(&self) -> &str {
        &self.terms.family_name
    }
    /// Rebuild the market index's own zero-spread underlying, not the trade being valued.
    /// Both schedules roll backwards without EOM; the float IBOR index retains its own deposit rules.
    pub fn underlying_swap(
        &self,
        fixing: Date,
        tenor: Period,
    ) -> Result<DatedIborSwap, SwapIndexError> {
        let months = months(tenor)?;
        let t = &self.terms;
        let cal = &t.fixing_calendar;
        if !cal.is_business_day(fixing) {
            return Err(SwapIndexError::InvalidFixingDate(fixing));
        }
        let start = cal.try_advance(
            fixing,
            Period::Days(t.fixing_days as i32),
            BusinessDayConvention::Following,
            false,
        )?;
        let end = cal.try_advance(
            start,
            Period::Months(months),
            BusinessDayConvention::Unadjusted,
            false,
        )?;
        let roll = t.ibor_index.business_day_convention();
        let fixed = ScheduleBuilder::new(start, end, t.fixed_leg_tenor, cal.clone())
            .convention(t.fixed_leg_convention)
            .try_build()?;
        let floating = ScheduleBuilder::new(
            start,
            end,
            t.ibor_index.tenor(),
            self.float_calendar.clone(),
        )
        .convention(roll)
        .try_build()?;
        Ok(DatedIborSwap::from_schedules(
            &fixed,
            &floating,
            DatedIborSwapTerms {
                side: SwapType::Payer,
                notional: 1.,
                index: t.ibor_index.clone(),
                fixed_tenor: t.fixed_leg_tenor,
                float_tenor: t.ibor_index.tenor(),
                fixed_clock: t.fixed_leg_clock.clone(),
                float_clock: t.ibor_index.day_counter().clone(),
                fixed_payment: SwapPayment {
                    calendar: cal,
                    convention: roll,
                    lag_business_days: 0,
                },
                float_payment: SwapPayment {
                    calendar: &self.float_calendar,
                    convention: roll,
                    lag_business_days: 0,
                },
                coupon_convention: IborCouponConvention {
                    forecast: t.forecast,
                    ..Default::default()
                },
            },
        )?)
    }
}
pub struct DatedSwapIndexMarket<'a, T: Real = f64> {
    pub index: &'a DatedSwapIndex,
    pub ibor: IndexMarket<'a, dyn YieldTermStructure<T> + 'a>,
    pub discount: &'a dyn YieldTermStructure<T>,
    pub discount_clock: &'a DayCounter,
    /// Today's swap-index print policy; the IBOR coupon retains its own fixing policy.
    pub today: TodayFixing,
}
impl<T: Real> DatedSwapIndexMarket<'_, T> {
    pub fn rate(&self, fixing: Date, tenor: Period) -> Result<T, SwapIndexError> {
        let n = months(tenor)?;
        if !self.index.terms.fixing_calendar.is_business_day(fixing) {
            return Err(SwapIndexError::InvalidFixingDate(fixing));
        }
        let as_of = self.ibor.as_of;
        if fixing < as_of || fixing == as_of && self.today != TodayFixing::Forecast {
            if let Ok(i) = self
                .index
                .fixings
                .binary_search_by_key(&(n, fixing), |x| x.0)
            {
                return Ok(T::from_f64(self.index.fixings[i].1));
            }
            if fixing < as_of || self.today == TodayFixing::Require {
                return Err(SwapIndexError::MissingFixing { months: n, fixing });
            }
        }
        let swap = self.index.underlying_swap(fixing, tenor)?;
        swap.price(
            &self.ibor,
            self.discount,
            self.discount_clock,
            SwapValuationDates::at(as_of.max(self.discount.reference_date())),
            T::zero(),
            T::one(),
            T::zero(),
        )?
        .fair_fixed_rate
        .ok_or(SwapIndexError::NoParRate)
    }
}
