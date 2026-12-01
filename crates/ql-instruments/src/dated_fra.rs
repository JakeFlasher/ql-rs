//! Advance-settled, simple-interest term forward rate agreements (ISDA settlement).
//! No payment-in-arrears, AFMA, undiscounted settlement, or timing convexity adjustment.
use crate::IndexMarket;
use ql_ad::{Dual, Real};
use ql_curves::{
    DiscountCurve, RateIndex, RateIndexError, SingleCurveHelper, YieldTermStructure,
    forecast_log_growth,
};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, TimeError};
use std::{any::Any, sync::Arc};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FraForecast {
    /// Observe the term index, including entitled historical fixings.
    Indexed,
    /// Project over the contractual value/maturity interval, even after fixing.
    Par,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FraSide {
    Long,
    Short,
}

#[derive(Debug, Clone, PartialEq, Error)]
pub enum DatedFraError {
    #[error("invalid FRA dates, index or accrual")]
    InvalidPeriod,
    #[error("invalid FRA input, discount factor or settlement result")]
    InvalidValue,
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Index(#[from] RateIndexError),
}

#[derive(Debug, Clone, PartialEq)]
pub struct DatedFra {
    index: Arc<RateIndex>,
    mode: FraForecast,
    value: Date,
    maturity: Date,
    fixing: Date,
    accrual: f64,
    projection_start: Date,
    projection_end: Date,
    projection_accrual: f64,
}

impl DatedFra {
    pub fn indexed(index: Arc<RateIndex>, value: Date) -> Result<Self, DatedFraError> {
        let maturity = index.maturity_date(value)?;
        Self::new(index, value, maturity, FraForecast::Indexed)
    }

    /// Explicit maturity selects par projection, not a short index fixing.
    pub fn par(index: Arc<RateIndex>, value: Date, maturity: Date) -> Result<Self, DatedFraError> {
        Self::new(index, value, maturity, FraForecast::Par)
    }

    fn new(
        index: Arc<RateIndex>,
        value: Date,
        maturity: Date,
        mode: FraForecast,
    ) -> Result<Self, DatedFraError> {
        let maturity = index
            .fixing_calendar()
            .try_adjust(maturity, index.business_day_convention())?;
        Self::resolved(index, value, maturity, mode)
    }

    fn resolved(
        index: Arc<RateIndex>,
        value: Date,
        maturity: Date,
        mode: FraForecast,
    ) -> Result<Self, DatedFraError> {
        if index.is_overnight() || maturity <= value {
            return Err(DatedFraError::InvalidPeriod);
        }
        let fixing = index.fixing_date(value)?;
        let accrual = index
            .day_counter()
            .year_fraction(value, maturity, None, None);
        if !accrual.is_finite() || accrual <= 0. {
            return Err(DatedFraError::InvalidPeriod);
        }
        let (projection_start, projection_end, projection_accrual) = match mode {
            FraForecast::Indexed => {
                let o = index.resolve(fixing)?;
                (o.value_date, o.maturity_date, o.year_fraction)
            }
            FraForecast::Par => (value, maturity, accrual),
        };
        Ok(Self {
            index,
            mode,
            value,
            maturity,
            fixing,
            accrual,
            projection_start,
            projection_end,
            projection_accrual,
        })
    }
    pub fn value_date(&self) -> Date {
        self.value
    }
    pub fn maturity_date(&self) -> Date {
        self.maturity
    }
    pub fn fixing_date(&self) -> Date {
        self.fixing
    }
    pub fn accrual_fraction(&self) -> f64 {
        self.accrual
    }

    fn projection<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        curve: &C,
        clock: &DayCounter,
    ) -> Result<(T, T), DatedFraError> {
        let g = forecast_log_growth(self.projection_start, self.projection_end, curve, clock)?;
        Ok((checked(g.exp_m1() / self.projection_accrual)?, g))
    }

    fn rate_and_growth<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, C>,
    ) -> Result<(T, T), DatedFraError> {
        let tau = T::from_f64(self.accrual);
        if self.mode == FraForecast::Indexed
            && let Some(f) = self.index.historical_fixing(
                self.fixing,
                market.as_of,
                market.policy,
                market.history,
            )?
        {
            let f = T::from_f64(f);
            return Ok((f, f.mul_add(tau, T::one())));
        }
        let (f, g) = self.projection(market.forward, market.curve_clock)?;
        // 1 + tau*F = (alpha - tau + tau*exp(g))/alpha. Preserve a tiny
        // positive growth factor when expm1(g) has rounded to -1.
        let growth = if g.val() < -std::f64::consts::LN_2 {
            let a = self.projection_accrual;
            g.exp().mul_add(
                T::from_f64(self.accrual / a),
                T::from_f64((a - self.accrual) / a),
            )
        } else {
            f.mul_add(tau, T::one())
        };
        Ok((f, growth))
    }

    /// An indexed trade consumes available observations; a par trade intentionally
    /// ignores history. This inspector does not zero out on settlement.
    pub fn forward_rate<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, C>,
    ) -> Result<T, DatedFraError> {
        Ok(self.rate_and_growth(market)?.0)
    }

    /// Hypothetical cash payment on the value date, before discounting.
    pub fn settlement_amount<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        side: FraSide,
        notional: f64,
        strike: T,
        market: &IndexMarket<'_, C>,
    ) -> Result<T, DatedFraError> {
        validate_trade(notional, strike)?;
        let (forward, growth) = self.rate_and_growth(market)?;
        if !growth.all_lanes_finite() || growth.val() <= 0. {
            return Err(DatedFraError::InvalidValue);
        }
        let tau = T::from_f64(self.accrual);
        let unit = if growth.val() < 0.5 {
            T::one() - strike.mul_add(tau, T::one()) / growth
        } else {
            (forward - strike) * (tau / growth)
        };
        checked(
            unit * (if side == FraSide::Long {
                notional
            } else {
                -notional
            }),
        )
    }

    /// Cash PV on the discount curve's reference date. The as-of date controls
    /// entitlement separately. Paid trades require no historical fixing to return zero.
    #[allow(clippy::too_many_arguments)]
    pub fn npv<T: Real, C: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        side: FraSide,
        notional: f64,
        strike: T,
        market: &IndexMarket<'_, C>,
        discount: &D,
        discount_clock: &DayCounter,
        include_settlement: bool,
    ) -> Result<T, DatedFraError> {
        validate_trade(notional, strike)?;
        if self.value < market.as_of || (self.value == market.as_of && !include_settlement) {
            return Ok(T::zero());
        }
        let t = discount_clock.year_fraction(discount.reference_date(), self.value, None, None);
        if self.value < discount.reference_date() || !t.is_finite() || t < 0. {
            return Err(DatedFraError::InvalidPeriod);
        }
        let df = checked(discount.discount_factor(t))?;
        if df.val() <= 0. {
            return Err(DatedFraError::InvalidValue);
        }
        checked(self.settlement_amount(side, notional, strike, market)? * df)
    }
}

fn checked<T: Real>(v: T) -> Result<T, DatedFraError> {
    v.all_lanes_finite()
        .then_some(v)
        .ok_or(DatedFraError::InvalidValue)
}
fn validate_trade<T: Real>(notional: f64, strike: T) -> Result<(), DatedFraError> {
    if !notional.is_finite() || notional <= 0. || !strike.all_lanes_finite() {
        Err(DatedFraError::InvalidValue)
    } else {
        Ok(())
    }
}

/// A forward-only calibration equation; a stored historical fixing is never a market quote.
#[derive(Debug, Clone, PartialEq)]
pub struct DatedFraRateHelper {
    fra: DatedFra,
    clock: DayCounter,
    quote: f64,
}
impl DatedFraRateHelper {
    pub fn dated(
        index: Arc<RateIndex>,
        value: Date,
        maturity: Date,
        mode: FraForecast,
        clock: DayCounter,
        quote: f64,
    ) -> Result<Self, DatedFraError> {
        if !quote.is_finite() {
            return Err(DatedFraError::InvalidValue);
        }
        // Unlike the FRA instrument's constructor, FraRateHelper's explicitly
        // dated overload treats the supplied maturity date as already resolved.
        Ok(Self {
            fra: DatedFra::resolved(index, value, maturity, mode)?,
            clock,
            quote,
        })
    }
    /// Start and end are independently rolled from the same spot date, so a short
    /// end-of-month displacement does not shift every subsequent accrual boundary.
    pub fn months(
        index: Arc<RateIndex>,
        as_of: Date,
        months_to_start: u32,
        mode: FraForecast,
        clock: DayCounter,
        quote: f64,
    ) -> Result<Self, DatedFraError> {
        let months = i32::try_from(months_to_start).map_err(|_| DatedFraError::InvalidPeriod)?;
        let tenor = match index.tenor() {
            Period::Months(n) => n,
            Period::Years(n) => n.checked_mul(12).ok_or(DatedFraError::InvalidPeriod)?,
            Period::Frequency(n, f) => n
                .checked_mul(f.months())
                .ok_or(DatedFraError::InvalidPeriod)?,
            _ => 0,
        };
        if tenor <= 0 {
            return Err(DatedFraError::InvalidPeriod);
        }
        let cal = index.fixing_calendar();
        let spot = cal.try_advance(
            as_of,
            Period::Days(index.fixing_days() as i32),
            BusinessDayConvention::Following,
            false,
        )?;
        let roll = |n| {
            cal.try_advance(
                spot,
                Period::Months(n),
                index.business_day_convention(),
                index.end_of_month(),
            )
        };
        let value = roll(months)?;
        let maturity = roll(
            months
                .checked_add(tenor)
                .ok_or(DatedFraError::InvalidPeriod)?,
        )?;
        Self::dated(index, value, maturity, mode, clock, quote)
    }
    /// Quarterly IMM offsets counted strictly after spot; offset zero means
    /// spot itself. Adjust each resulting date on the index's fixing calendar.
    pub fn imm_offsets(
        index: Arc<RateIndex>,
        as_of: Date,
        start_offset: u32,
        end_offset: u32,
        mode: FraForecast,
        clock: DayCounter,
        quote: f64,
    ) -> Result<Self, DatedFraError> {
        if end_offset <= start_offset {
            return Err(DatedFraError::InvalidPeriod);
        }
        let cal = index.fixing_calendar();
        let fol = BusinessDayConvention::Following;
        let spot = cal.try_advance(as_of, Period::Days(index.fixing_days() as i32), fol, false)?;
        let imm = |n: u32| -> Result<Date, DatedFraError> {
            if n == 0 {
                return Ok(spot);
            }
            let (y, m, _) = spot.ymd();
            let quarter_month = m.div_ceil(3) * 3;
            let first = Date::imm_date(y, quarter_month)?;
            let steps = i64::from(n - 1) + i64::from(first <= spot);
            let month = i64::from(y) * 12 + i64::from(quarter_month) - 1 + 3 * steps;
            let y = i32::try_from(month.div_euclid(12)).map_err(|_| TimeError::OutOfRange)?;
            let d = Date::imm_date(y, (month.rem_euclid(12) + 1) as u8)?;
            Ok(cal.try_adjust(d, fol)?)
        };
        let a = imm(start_offset)?;
        let b = imm(end_offset)?;
        Self::dated(index, a, b, mode, clock, quote)
    }
    pub fn earliest_date(&self) -> Date {
        self.fra.value
    }
    pub fn maturity_date(&self) -> Date {
        self.fra.maturity
    }
    /// Last curve date actually used. Under a two-calendar index the fixing's
    /// deposit can extend beyond index.maturity_date(contractual value date).
    pub fn latest_relevant_date(&self) -> Date {
        self.fra.projection_end
    }
    pub fn implied_quote<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedFraError> {
        Ok(self.fra.projection(curve, &self.clock)?.0)
    }
    pub fn residual<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedFraError> {
        checked(self.implied_quote(curve)? - self.quote)
    }
}
impl SingleCurveHelper for DatedFraRateHelper {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn pillar_time(&self, reference: Date) -> f64 {
        self.clock
            .year_fraction(reference, self.latest_relevant_date(), None, None)
    }
    fn quote_value(&self) -> f64 {
        self.quote
    }
    fn residual_curve(&self, curve: &DiscountCurve<f64>) -> f64 {
        self.residual(curve).unwrap_or(f64::NAN)
    }
    fn residual_curve_dual(&self, curve: &DiscountCurve<Dual<1>>) -> Dual<1> {
        self.residual(curve)
            .unwrap_or_else(|_| Dual::from_value(f64::NAN))
    }
}
