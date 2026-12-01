//! Dated fixed versus overnight-indexed swaps. Rates and spreads are annual decimal rates.
mod helper;
pub use helper::DatedOisRateHelper;

use crate::{
    OvernightConvention, OvernightCoupon, OvernightCouponError, OvernightMarket, SwapType,
};
use ql_ad::Real;
use ql_curves::{RateIndex, YieldTermStructure};
use ql_time::{Date, DayCounter, Period, Schedule, TimeError};
use std::sync::Arc;
use thiserror::Error;

use ql_curves::{CashflowDiscount, DatedCashflowError};
pub use ql_curves::{SwapPayment as OisPayment, SwapValuationDates as OisValuationDates};
pub struct DatedOisTerms<'a> {
    pub side: SwapType,
    pub notional: f64,
    pub index: Arc<RateIndex>,
    pub fixed_tenor: Period,
    pub overnight_tenor: Period,
    pub fixed_clock: DayCounter,
    pub overnight_clock: DayCounter,
    pub fixed_payment: OisPayment<'a>,
    pub overnight_payment: OisPayment<'a>,
    pub overnight_convention: OvernightConvention,
}
#[derive(Debug, Error, PartialEq)]
pub enum DatedOisError {
    #[error("invalid OIS dates, coupon terms or notional")]
    InvalidTerms,
    #[error("invalid discount factor or nonfinite OIS value")]
    InvalidValue,
    #[error("overnight spread root not identified in the positive-growth domain")]
    NoParSpread,
    #[error(transparent)]
    Calendar(#[from] TimeError),
    #[error(transparent)]
    Coupon(#[from] OvernightCouponError),
}

impl From<DatedCashflowError> for DatedOisError {
    fn from(error: DatedCashflowError) -> Self {
        match error {
            DatedCashflowError::Terms => Self::InvalidTerms,
            DatedCashflowError::Value => Self::InvalidValue,
            DatedCashflowError::Calendar(e) => Self::Calendar(e),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedOisSwap {
    side: SwapType,
    notional: f64,
    fixed: Vec<ql_curves::FixedCouponPeriod>,
    overnight: Vec<OvernightCoupon>,
    daily_spread: bool,
    latest: Date,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedOisValue<T: Real = f64> {
    pub fixed_leg_npv: T,
    pub overnight_leg_npv: T,
    pub npv: T,
    /// Positive (unsigned) discounted accrual amount per unit of fixed rate.
    pub fixed_annuity: T,
    pub fair_fixed_rate: Option<T>,
    /// Exact par spread when applied outside the average; daily compounded
    /// spread is nonlinear and does not have a spread-BPS inversion.
    pub fair_external_spread: Option<T>,
}
impl DatedOisSwap {
    pub fn from_schedules(
        fixed: &Schedule,
        overnight: &Schedule,
        terms: DatedOisTerms<'_>,
    ) -> Result<Self, DatedOisError> {
        if !terms.notional.is_finite() || terms.notional <= 0. {
            return Err(DatedOisError::InvalidTerms);
        }
        let fixed_flows =
            terms
                .fixed_payment
                .fixed_accruals(fixed, terms.fixed_tenor, &terms.fixed_clock)?;
        let overnight_periods = overnight.floating_coupon_reference_periods(
            terms.overnight_tenor,
            terms.overnight_payment.convention,
        )?;
        let mut latest = fixed_flows
            .iter()
            .map(|p| p.payment_date)
            .chain(fixed.dates().last().copied())
            .chain(overnight.dates().last().copied())
            .max()
            .ok_or(DatedOisError::InvalidTerms)?;
        let mut coupons = Vec::with_capacity(overnight_periods.len());
        for (w, reference) in overnight.dates().windows(2).zip(overnight_periods) {
            let pay = terms.overnight_payment.pay(w[1])?;
            let c = OvernightCoupon::resolve_with_periods(
                terms.index.clone(),
                w[0],
                w[1],
                pay,
                terms.overnight_clock.clone(),
                terms.overnight_convention,
                Some(reference),
                None,
            )?;
            latest = latest.max(pay).max(c.latest_observation_maturity());
            coupons.push(c);
        }
        Ok(Self {
            side: terms.side,
            notional: terms.notional,
            fixed: fixed_flows,
            overnight: coupons,
            daily_spread: terms.overnight_convention.daily_spread,
            latest,
        })
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }
    pub fn overnight_leg(&self) -> &[OvernightCoupon] {
        &self.overnight
    }

    /// Value at the NPV date using the settlement date solely for entitlement.
    /// Settled coupons need no historical observations.
    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: OisValuationDates,
        fixed_rate: T,
        gearing: T,
        spread: T,
    ) -> Result<DatedOisValue<T>, DatedOisError> {
        if !dates.valid(market.as_of, discount.reference_date())
            || ![fixed_rate, gearing, spread]
                .iter()
                .all(|v| v.all_lanes_finite())
        {
            return Err(DatedOisError::InvalidTerms);
        }
        let discounting = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
        let fixed_annuity = discounting.fixed_annuity_on(
            self.fixed.iter().map(|p| (p.payment_date, p.fraction)),
            self.notional,
            dates,
        )?;
        let mut floating = T::zero();
        let mut spread_annuity = T::zero();
        let mut floating_without_spread = T::zero();
        for c in self.overnight_leg() {
            if dates.entitled(c.payment_date())
                && c.ex_coupon_date().is_none_or(|d| d > dates.settlement)
            {
                let d = discounting.at(c.payment_date())?;
                if gearing.val() != 0. || gearing.has_nonzero_derivative_lanes() {
                    let coupon = c.value(market, self.notional, gearing, spread)?;
                    floating += coupon.amount * d;
                    if !self.daily_spread {
                        // The fair external spread is independent of the trial spread.
                        floating_without_spread += ((gearing * coupon.effective_index_rate)
                            * c.accrual_fraction()
                            * self.notional)
                            * d;
                    }
                } else {
                    let amount = if self.daily_spread {
                        T::zero()
                    } else {
                        spread * (c.accrual_fraction() * self.notional)
                    };
                    floating += amount * d;
                }
                spread_annuity += d * c.accrual_fraction() * self.notional;
            }
        }
        let sign = if self.side == SwapType::Payer {
            1.
        } else {
            -1.
        };
        let fixed_cash = fixed_rate * fixed_annuity;
        let fair_fixed_rate = (fixed_annuity.val() > 0.).then(|| floating / fixed_annuity);
        let fair_external_spread = (!self.daily_spread && spread_annuity.val() > 0.)
            .then(|| (fixed_cash - floating_without_spread) / spread_annuity);
        let npv = (floating - fixed_cash) * sign;
        if ![npv, fixed_cash, floating, fixed_annuity, spread_annuity]
            .iter()
            .all(|v| v.all_lanes_finite())
            || fair_fixed_rate.is_some_and(|v| !v.all_lanes_finite())
            || fair_external_spread.is_some_and(|v| !v.all_lanes_finite())
        {
            return Err(DatedOisError::InvalidValue);
        }
        Ok(DatedOisValue {
            fixed_leg_npv: fixed_cash * (-sign),
            overnight_leg_npv: floating * sign,
            npv,
            fixed_annuity,
            fair_fixed_rate,
            fair_external_spread,
        })
    }

    /// Parallel overnight spread that reprices the swap to zero. For spread
    /// compounded into each daily fixing, solve the nonlinear cash equation;
    /// dividing NPV by the spread BPS would give only a local approximation.
    pub fn par_spread<F: YieldTermStructure<f64> + ?Sized, D: YieldTermStructure<f64> + ?Sized>(
        &self,
        market: &OvernightMarket<'_, F>,
        discount: &D,
        clock: &DayCounter,
        dates: OisValuationDates,
        fixed_rate: f64,
        gearing: f64,
    ) -> Result<f64, DatedOisError> {
        let value = |s| self.price(market, discount, clock, dates, fixed_rate, gearing, s);
        let zero = value(0.)?;
        if !self.daily_spread {
            return zero.fair_external_spread.ok_or(DatedOisError::NoParSpread);
        }
        if gearing == 0.
            || !self.overnight.iter().any(|c| {
                c.payment_date() > dates.settlement
                    || (dates.include_settlement_payments && c.payment_date() == dates.settlement)
            })
        {
            return Err(DatedOisError::NoParSpread);
        }
        if zero.npv == 0. {
            return Ok(0.);
        }
        // In the positive-factor domain the daily product is strictly
        // increasing in spread. Retain the feasible end of every interval.
        let side = if self.side == SwapType::Payer {
            1.
        } else {
            -1.
        };
        let mut trial = 0.01 * (-side * gearing.signum() * zero.npv.signum());
        let mut good = 0.;
        let mut bad = None;
        for _ in 0..1150 {
            if !trial.is_finite() || trial == good {
                break;
            }
            match value(trial) {
                Ok(v) if v.npv == 0. => return Ok(trial),
                Ok(v) if v.npv.is_sign_positive() != zero.npv.is_sign_positive() => {
                    let root = ql_math::brent_solve(
                        |s| value(s).map_or(f64::NAN, |v| v.npv),
                        good.min(trial),
                        good.max(trial),
                        0.,
                        150,
                    )
                    .map_err(|_| DatedOisError::NoParSpread)?;
                    let checked = value(root)?;
                    let scale = zero
                        .fixed_leg_npv
                        .abs()
                        .max(zero.overnight_leg_npv.abs())
                        .max(checked.overnight_leg_npv.abs());
                    return if checked.npv.abs() <= 1e-12 * scale {
                        Ok(root)
                    } else {
                        Err(DatedOisError::NoParSpread)
                    };
                }
                Ok(_) => good = trial,
                Err(
                    DatedOisError::InvalidValue
                    | DatedOisError::Coupon(
                        OvernightCouponError::InvalidValue | OvernightCouponError::InvalidGrowth,
                    ),
                ) => bad = Some(trial),
                Err(e) => return Err(e),
            }
            trial = bad.map_or(2. * trial, |stop| good + 0.5 * (stop - good));
        }
        Err(DatedOisError::NoParSpread)
    }
}
