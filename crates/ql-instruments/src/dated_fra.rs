//! Advance-settled, simple-interest term forward rate agreements (ISDA settlement).
//! No payment-in-arrears, AFMA, undiscounted settlement, or timing convexity adjustment.
use crate::IndexMarket;
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_curves::{RateIndex, RateIndexError, YieldTermStructure, forecast_log_growth};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, TimeError};
use std::sync::Arc;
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

    fn rate_and_log_growth<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, C>,
    ) -> Result<(T, Option<T>), DatedFraError> {
        if self.mode == FraForecast::Indexed
            && let Some(f) = self.index.historical_fixing(
                self.fixing,
                market.as_of,
                market.policy,
                market.history,
            )?
        {
            return Ok((T::from_f64(f), None));
        }
        let (f, g) = self.projection(market.forward, market.curve_clock)?;
        Ok((f, Some(g)))
    }

    /// An indexed trade consumes available observations; a par trade intentionally
    /// ignores history. This inspector does not zero out on settlement.
    pub fn forward_rate<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, C>,
    ) -> Result<T, DatedFraError> {
        ql_ad::TapeScope::rollback_on_err(|| Ok(self.rate_and_log_growth(market)?.0))
    }

    /// Hypothetical cash payment on the value date, before discounting.
    pub fn settlement_amount<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        side: FraSide,
        notional: f64,
        strike: T,
        market: &IndexMarket<'_, C>,
    ) -> Result<T, DatedFraError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            validate_trade(notional, strike)?;
            self.discounted_payment(side, notional, strike, market, T::one())
        })
    }

    fn discounted_payment<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        side: FraSide,
        notional: f64,
        strike: T,
        market: &IndexMarket<'_, C>,
        discount: T,
    ) -> Result<T, DatedFraError> {
        let (forward, log_growth) = self.rate_and_log_growth(market)?;
        let signed = if side == FraSide::Long {
            notional
        } else {
            -notional
        };
        let tau = self.accrual;
        let alpha = self.projection_accrual;
        let face = Wide::from_f64(signed);
        let complement = |weight: Wide, factor: T| {
            T::sum_products(&[
                (face, [discount, T::one(), T::one()]),
                (-weight, [discount, factor, T::one()]),
                (-weight * tau, [discount, factor, strike]),
            ])
        };
        if let Some(g) = log_growth
            && tau == alpha
            && g.val().abs() > std::f64::consts::LN_2
        {
            // N * (1 - (1 + tau*K) exp(-g)). Keep the tail and its
            // sensitivity even when the quoted forward loses the full factor.
            let weight = face * ql_math::scaled_math::scaled_exp(-Wide::from_f64(g.val()));
            let active = (T::from_f64(g.val()) - g).exp();
            return checked(complement(weight, active));
        }
        // A two-calendar deposit can have a different accrual from the FRA.
        let growth = if let Some(g) = log_growth
            && g.val() < -std::f64::consts::LN_2
        {
            g.exp()
                .mul_add(T::from_f64(tau / alpha), T::from_f64((alpha - tau) / alpha))
        } else {
            forward.mul_add(T::from_f64(tau), T::one())
        };
        if !growth.all_lanes_finite() || growth.val() <= 0. {
            return Err(DatedFraError::InvalidValue);
        }
        let gap = (forward.val() - strike.val()).abs();
        if (1e-60..=1e60).contains(&notional)
            && (1e-60..=1e60).contains(&discount.val())
            && (0.5..=2.).contains(&growth.val())
            && gap >= 1e-60
            && gap * tau <= 0.5 * growth.val()
        {
            return checked((forward - strike) * (T::from_f64(tau) / growth) * signed * discount);
        }
        // Put the binary scale of the denominator into the notional. Its
        // reciprocal may overflow even for a finite payment and sensitivity.
        let scale = Wide::from_f64(1.).scale_exp2(-Wide::from_f64(growth.val()).exp2);
        let inv = T::one() / T::sum_products(&[(scale, [growth])]);
        let weight = face * scale;
        let cash = if (growth.val() < 0.5 && growth.val() != forward.val().mul_add(tau, 1.))
            || gap * tau > 0.5 * growth.val()
        {
            complement(weight, inv)
        } else {
            let coefficient = weight * tau;
            T::sum_products(&[
                (coefficient, [discount, inv, forward]),
                (-coefficient, [discount, inv, strike]),
            ])
        };
        checked(cash)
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
        ql_ad::TapeScope::rollback_on_err(|| {
            validate_trade(notional, strike)?;
            if self.value < market.as_of || (self.value == market.as_of && !include_settlement) {
                return Ok(T::zero());
            }
            let t = ql_curves::curve_time(discount_clock, discount.reference_date(), self.value);
            if self.value < discount.reference_date() || !t.is_finite() || t < 0. {
                return Err(DatedFraError::InvalidPeriod);
            }
            let df = checked(discount.discount_factor(t))?;
            if df.val() <= 0. {
                return Err(DatedFraError::InvalidValue);
            }
            self.discounted_payment(side, notional, strike, market, df)
        })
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
        ql_ad::TapeScope::rollback_on_err(|| Ok(self.fra.projection(curve, &self.clock)?.0))
    }
    pub fn residual<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedFraError> {
        ql_ad::TapeScope::rollback_on_err(|| checked(self.implied_quote(curve)? - self.quote))
    }
}
crate::dated_swap_helper::impl_single_curve_helper!(
    DatedFraRateHelper,
    clock: clock,
    pillar: |s| s.latest_relevant_date()
);
