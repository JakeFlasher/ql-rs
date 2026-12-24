//! Growth-only zero-coupon inflation swap on two dated CPI observations.
//! The annual fixed rate compounds over the unadjusted contract dates.
use crate::{CpiInterpolation, CpiObservation, DatedCpiError, MonthlyCpiHistory, MonthlyCpiIndex};
use ql_ad::{Real, TapeScope};
use ql_curves::{CashflowDiscount, DatedCashflowError, SwapValuationDates, YieldTermStructure};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZciisSide {
    PayFixed,
    PayInflation,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedZciisTerms {
    pub side: ZciisSide,
    pub notional: f64,
    pub start: Date,
    pub maturity: Date,
    /// Independently adjusted contractual payment dates.
    pub fixed_payment: Date,
    pub inflation_payment: Date,
    pub day_counter: DayCounter,
    pub observation_lag_months: u32,
    pub interpolation: CpiInterpolation,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedZciis {
    index: MonthlyCpiIndex,
    interpolation: CpiInterpolation,
    side: ZciisSide,
    notional: f64,
    start: CpiObservation,
    end: CpiObservation,
    fixed_payment: Date,
    inflation_payment: Date,
    years: f64,
}

#[derive(Debug, Error, PartialEq)]
pub enum DatedZciisError {
    #[error("invalid ZCIIS dates, notional, fixed rate, or observation lag")]
    InvalidTerms,
    #[error("unrepresentable ZCIIS valuation")]
    InvalidValue,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedZciisValue<T: Real = f64> {
    pub npv: T,
    /// Both legs carry the trade's sign.
    pub fixed_leg_npv: T,
    pub inflation_leg_npv: T,
    /// Change in fixed-leg PV for an exact +1bp move in the annual fixed rate.
    pub fixed_leg_bps: T,
    /// Break-even rate for the entitled payments, not an undiscounted CPI yield.
    pub fair_fixed_rate: Option<T>,
    /// No CPI lookup is made once the inflation payment is no longer entitled.
    pub start_cpi: Option<T>,
    pub end_cpi: Option<T>,
}

impl DatedZciis {
    pub fn resolve(index: MonthlyCpiIndex, t: DatedZciisTerms) -> Result<Self, DatedZciisError> {
        if !t.notional.is_finite()
            || t.notional <= 0.
            || t.start >= t.maturity
            || t.fixed_payment <= t.start
            || t.inflation_payment <= t.start
            || t.observation_lag_months
                .checked_sub(u32::from(t.interpolation == CpiInterpolation::Linear))
                .is_none_or(|lag| lag < index.availability_lag_months())
        {
            return Err(DatedZciisError::InvalidTerms);
        }
        let years = t.day_counter.year_fraction(t.start, t.maturity, None, None);
        if !years.is_finite() || years <= 0. {
            return Err(DatedZciisError::InvalidTerms);
        }
        let end = CpiObservation::resolve(t.maturity, t.observation_lag_months, t.interpolation)?;
        if end.latest_month() > index.availability_month(t.inflation_payment)? {
            return Err(DatedZciisError::InvalidTerms);
        }
        Ok(Self {
            interpolation: t.interpolation,
            index,
            side: t.side,
            notional: t.notional,
            start: CpiObservation::resolve(t.start, t.observation_lag_months, t.interpolation)?,
            end,
            fixed_payment: t.fixed_payment,
            inflation_payment: t.inflation_payment,
            years,
        })
    }
    pub fn index(&self) -> &MonthlyCpiIndex {
        &self.index
    }
    pub fn interpolation(&self) -> CpiInterpolation {
        self.interpolation
    }
    pub fn start_observation(&self) -> CpiObservation {
        self.start
    }
    pub fn end_observation(&self) -> CpiObservation {
        self.end
    }
    pub fn fixed_payment(&self) -> Date {
        self.fixed_payment
    }
    pub fn inflation_payment(&self) -> Date {
        self.inflation_payment
    }
    pub fn year_fraction(&self) -> f64 {
        self.years
    }

    /// The caller supplies projected monthly CPI levels, not growth rates.
    /// Historical levels remain frozen and expiry is determined per leg.
    #[allow(clippy::too_many_arguments)]
    pub fn price<
        T: Real,
        D: YieldTermStructure<T> + ?Sized,
        E: From<DatedZciisError> + From<DatedCpiError>,
    >(
        &self,
        as_of: Date,
        history: &MonthlyCpiHistory,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        mut forecast: impl FnMut(Date) -> Result<T, E>,
    ) -> Result<DatedZciisValue<T>, E> {
        self.price_with_inflation_ratio(as_of, discount, discount_clock, dates, fixed_rate, || {
            let start = self
                .start
                .level(&self.index, as_of, history, &mut forecast)?;
            let end = self.end.level(&self.index, as_of, history, forecast)?;
            Ok((start, end, end / start))
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn price_with_inflation_ratio<
        T: Real,
        D: YieldTermStructure<T> + ?Sized,
        E: From<DatedZciisError> + From<DatedCpiError>,
    >(
        &self,
        as_of: Date,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        eval_inflation: impl FnOnce() -> Result<(T, T, T), E>,
    ) -> Result<DatedZciisValue<T>, E> {
        TapeScope::rollback_on_err(|| {
            if !fixed_rate.all_lanes_finite()
                || fixed_rate.val() <= -1.
                || !dates.valid(as_of, discount.reference_date())
            {
                return Err(DatedZciisError::InvalidTerms.into());
            }
            let inflation = dates.entitled(self.inflation_payment);
            let fixed = dates.entitled(self.fixed_payment);
            let mut v = DatedZciisValue {
                npv: T::zero(),
                fixed_leg_npv: T::zero(),
                inflation_leg_npv: T::zero(),
                fixed_leg_bps: T::zero(),
                fair_fixed_rate: None,
                start_cpi: None,
                end_cpi: None,
            };
            if !inflation && !fixed {
                return Ok(v);
            }
            let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)
                .map_err(DatedZciisError::from)?;
            let sign = match self.side {
                ZciisSide::PayFixed => 1.,
                ZciisSide::PayInflation => -1.,
            };
            let mut infl_growth_pv = T::zero();
            let mut inflation_df = T::zero();
            let mut infl_ratio: Option<T> = None;
            if inflation {
                let (start, end, ratio) = eval_inflation()?;
                if ![start, end, ratio]
                    .iter()
                    .all(|x| x.all_lanes_finite() && x.val() > 0.)
                {
                    return Err(DatedZciisError::InvalidValue.into());
                }
                let p = df
                    .at(self.inflation_payment)
                    .map_err(DatedZciisError::from)?;
                inflation_df = p;
                infl_growth_pv = (ratio - T::one()) * p;
                v.inflation_leg_npv = infl_growth_pv * (sign * self.notional);
                v.start_cpi = Some(start);
                v.end_cpi = Some(end);
                infl_ratio = Some(ratio);
            }
            if fixed {
                let p = df.at(self.fixed_payment).map_err(DatedZciisError::from)?;
                let scale = p * (-sign * self.notional);
                v.fixed_leg_npv = (fixed_rate.ln_1p() * self.years).exp_m1() * scale;
                // Use the bumped compounded level and 1-exp(-delta) to avoid
                // cancellation between nearly equal compounded cash amounts.
                let bump = T::from_f64(1e-4);
                let step = (bump / (T::one() + fixed_rate)).ln_1p() * self.years;
                v.fixed_leg_bps =
                    ((fixed_rate + bump).ln_1p() * self.years).exp() * (-(-step).exp_m1()) * scale;
                let growth = infl_growth_pv / p;
                if !growth.all_lanes_finite() {
                    return Err(DatedZciisError::InvalidValue.into());
                }
                let log_level = if growth.val() > -0.5 {
                    Some(growth.ln_1p())
                } else if let Some(ratio) = infl_ratio {
                    // In severe deflation, 1 + (ratio - 1) can round to zero.
                    if self.fixed_payment == self.inflation_payment {
                        Some(ratio.ln())
                    } else {
                        let level = (p - inflation_df + inflation_df * ratio) / p;
                        (level.val() > 0.).then(|| level.ln())
                    }
                } else {
                    None
                };
                if let Some(log_level) = log_level {
                    let k = (log_level / self.years).exp_m1();
                    if !k.all_lanes_finite() {
                        return Err(DatedZciisError::InvalidValue.into());
                    }
                    if k.val() > -1. {
                        v.fair_fixed_rate = Some(k);
                    }
                }
            }
            v.npv = v.fixed_leg_npv + v.inflation_leg_npv;
            if ![v.npv, v.fixed_leg_npv, v.inflation_leg_npv, v.fixed_leg_bps]
                .iter()
                .all(|n| n.all_lanes_finite())
            {
                return Err(DatedZciisError::InvalidValue.into());
            }
            Ok(v)
        })
    }
}
