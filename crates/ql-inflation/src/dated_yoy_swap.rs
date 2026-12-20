//! Fixed versus year-on-year inflation swaps with independent accrual and payment schedules.
use crate::{
    CpiInterpolation, DatedCpiError, DatedYoyError, InflationSwapSide, MonthlyCpiIndex, YoyHistory,
    YoyObservation,
};
use ql_ad::{Real, TapeScope};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, SwapPayment, SwapValuationDates, YieldTermStructure,
};
use ql_time::{Date, DayCounter, Period, Schedule, TimeError};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum YoySwapIndex {
    Ratio(MonthlyCpiIndex),
    Quoted(MonthlyCpiIndex),
}
impl YoySwapIndex {
    pub fn accepts(&self, h: YoyHistory<'_>) -> bool {
        match (self, h) {
            (Self::Ratio(i), YoyHistory::Ratio(h)) => i == h.index(),
            (Self::Quoted(i), YoyHistory::Quoted(h)) => i == h.index(),
            _ => false,
        }
    }
    pub fn cpi_index(&self) -> &MonthlyCpiIndex {
        match self {
            Self::Ratio(i) | Self::Quoted(i) => i,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_coupons<C, E>(
        &self,
        schedule: &Schedule,
        tenor: Period,
        clock: &DayCounter,
        payment: SwapPayment<'_>,
        lag: u32,
        interpolation: CpiInterpolation,
        invalid_terms: E,
        mut build: impl FnMut(Date, Date, DatedYoyCoupon) -> Result<C, E>,
    ) -> Result<Vec<C>, E>
    where
        E: From<TimeError> + From<DatedCashflowError> + From<DatedYoyError> + From<DatedCpiError>,
    {
        let refs = schedule.floating_coupon_reference_periods(tenor, schedule.convention)?;
        let mut coupons = Vec::with_capacity(refs.len());
        for (w, (a, b)) in schedule.dates().windows(2).zip(refs) {
            let (start, end) = (w[0], w[1]);
            let payment_date = payment.pay(end)?;
            let accrual_fraction = clock.year_fraction(start, end, Some(a), Some(b));
            if payment_date <= start || !accrual_fraction.is_finite() || accrual_fraction <= 0. {
                return Err(invalid_terms);
            }
            let observation = YoyObservation::resolve(end, lag, interpolation)?;
            if observation.latest_month() > self.cpi_index().availability_month(payment_date)? {
                return Err(invalid_terms);
            }
            let coupon = DatedYoyCoupon {
                payment_date,
                accrual_fraction,
                observation,
            };
            coupons.push(build(start, end, coupon)?);
        }
        Ok(coupons)
    }
}
pub struct DatedYoySwapTerms<'a> {
    pub index: YoySwapIndex,
    pub side: InflationSwapSide,
    pub notional: f64,
    pub fixed_tenor: Period,
    pub yoy_tenor: Period,
    pub fixed_clock: DayCounter,
    pub yoy_clock: DayCounter,
    pub fixed_payment: SwapPayment<'a>,
    pub yoy_payment: SwapPayment<'a>,
    pub observation_lag_months: u32,
    pub interpolation: CpiInterpolation,
}
#[derive(Debug, Error)]
pub enum DatedYoySwapError {
    #[error("invalid YoY swap terms or mismatched fixing source")]
    InvalidTerms,
    #[error("unrepresentable YoY swap value or date")]
    InvalidValue,
    #[error(transparent)]
    Observation(#[from] DatedYoyError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
    #[error(transparent)]
    Calendar(#[from] TimeError),
}
impl From<DatedCpiError> for DatedYoySwapError {
    fn from(error: DatedCpiError) -> Self {
        Self::Observation(error.into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedYoyCoupon {
    pub payment_date: Date,
    pub accrual_fraction: f64,
    pub observation: YoyObservation,
}
#[derive(Clone, Debug)]
pub struct DatedYoySwap {
    interpolation: CpiInterpolation,
    side: InflationSwapSide,
    index: YoySwapIndex,
    notional: f64,
    fixed: Vec<(Date, f64)>,
    yoy: Vec<DatedYoyCoupon>,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedYoySwapValue<T: Real = f64> {
    pub npv: T,
    pub fixed_leg_npv: T,
    pub yoy_leg_npv: T,
    pub fixed_annuity: T,
    pub yoy_annuity: T,
    pub fair_fixed_rate: Option<T>,
    pub fair_spread: Option<T>,
}
impl DatedYoySwap {
    pub fn from_schedules(
        fixed: &Schedule,
        yoy: &Schedule,
        t: DatedYoySwapTerms<'_>,
    ) -> Result<Self, DatedYoySwapError> {
        if !t.notional.is_finite() || t.notional <= 0. {
            return Err(DatedYoySwapError::InvalidTerms);
        }
        let fixed = t
            .fixed_payment
            .fixed_periods(fixed, t.fixed_tenor, &t.fixed_clock)?;
        let flows = t.index.resolve_coupons(
            yoy,
            t.yoy_tenor,
            &t.yoy_clock,
            t.yoy_payment,
            t.observation_lag_months,
            t.interpolation,
            DatedYoySwapError::InvalidTerms,
            |_, _, coupon| Ok(coupon),
        )?;
        Ok(Self {
            interpolation: t.interpolation,
            side: t.side,
            index: t.index,
            notional: t.notional,
            fixed,
            yoy: flows,
        })
    }
    pub fn interpolation(&self) -> CpiInterpolation {
        self.interpolation
    }
    pub fn yoy_leg(&self) -> &[DatedYoyCoupon] {
        &self.yoy
    }
    /// The main callback supplies YoY rates, not CPI levels. The optional CPI
    /// projection is used only if the historical-ratio interpolation rule
    /// needs a supplemental level that has not yet been published.
    #[allow(clippy::too_many_arguments)]
    pub fn price<
        T: Real,
        D: YieldTermStructure<T> + ?Sized,
        E: From<DatedYoySwapError> + From<DatedYoyError>,
    >(
        &self,
        as_of: Date,
        history: YoyHistory<'_>,
        discount: &D,
        clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        spread: T,
        mut forecast_yoy: impl FnMut(Date) -> Result<T, E>,
        mut forecast_cpi: Option<&mut dyn FnMut(Date) -> Result<T, E>>,
    ) -> Result<DatedYoySwapValue<T>, E> {
        TapeScope::rollback_on_err(|| {
            if !dates.valid(as_of, discount.reference_date())
                || !fixed_rate.all_lanes_finite()
                || !spread.all_lanes_finite()
            {
                return Err(DatedYoySwapError::InvalidTerms.into());
            }
            let disc = CashflowDiscount::new(discount, clock, dates.npv_date)
                .map_err(DatedYoySwapError::from)?;
            let fa = disc
                .fixed_annuity(&self.fixed, self.notional, dates)
                .map_err(DatedYoySwapError::from)?;
            let mut ya = T::zero();
            let mut projected = T::zero();
            for c in &self.yoy {
                if !dates.entitled(c.payment_date) {
                    continue;
                }
                if !self.index.accepts(history) {
                    return Err(DatedYoySwapError::InvalidTerms.into());
                }
                let df = disc.at(c.payment_date).map_err(DatedYoySwapError::from)?;
                let a = df * c.accrual_fraction * self.notional;
                let r = match &mut forecast_cpi {
                    None => c.observation.rate(as_of, history, &mut forecast_yoy)?,
                    Some(f) => c.observation.rate_with_cpi_forecast(
                        as_of,
                        history,
                        &mut forecast_yoy,
                        &mut **f,
                    )?,
                };
                ya += a;
                projected = r.mul_add(a, projected);
            }
            let fixed = fa * fixed_rate;
            let yy = spread.mul_add(ya, projected);
            let sign = if self.side == InflationSwapSide::PayFixed {
                1.
            } else {
                -1.
            };
            let npv = (yy - fixed) * sign;
            let fair_fixed_rate = (fa.val() > 0.).then(|| yy / fa);
            let fair_spread = (ya.val() > 0.).then(|| (fixed - projected) / ya);
            if ![fa, ya, fixed, yy, npv]
                .iter()
                .all(|v| v.all_lanes_finite())
                || fair_fixed_rate.is_some_and(|v| !v.all_lanes_finite())
                || fair_spread.is_some_and(|v| !v.all_lanes_finite())
            {
                return Err(DatedYoySwapError::InvalidValue.into());
            }
            Ok(DatedYoySwapValue {
                npv,
                fixed_leg_npv: fixed * (-sign),
                yoy_leg_npv: yy * sign,
                fixed_annuity: fa,
                yoy_annuity: ya,
                fair_fixed_rate,
                fair_spread,
            })
        })
    }
}
