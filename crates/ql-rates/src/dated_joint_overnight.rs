//! A covered coupon with bounds on individual daily resets. Marginals are
//! specified under the payment measure; a projection curve is not a joint law.
use crate::{
    LocalRfrExposure, LocalRfrFixing, LocalRfrJointError, LocalRfrJointModel,
    local_rfr_joint_excess,
};
use ql_curves::{IndexObservation, RateIndexError, YieldTermStructure};
use ql_instruments::{
    CashflowDiscount, DatedCashflowError, IndexMarket, OvernightAveraging, OvernightCoupon,
    OvernightCouponError, SwapValuationDates,
};
use ql_time::{Date, DayCounter};
use thiserror::Error;

#[derive(Debug, PartialEq, Error)]
pub enum JointOvernightError {
    #[error("joint daily collar requires a compounded overnight coupon and finite terms")]
    InvalidTerms,
    #[error("missing payment-measure marginal for fixing on {0:?}")]
    MissingMarginal(Date),
    #[error("invalid relative discount date or unrepresentable coupon cash")]
    InvalidValue,
    #[error(transparent)]
    Index(#[from] RateIndexError),
    #[error(transparent)]
    Coupon(#[from] OvernightCouponError),
    #[error(transparent)]
    Distribution(#[from] LocalRfrJointError),
    #[error(transparent)]
    Discount(#[from] DatedCashflowError),
}

#[derive(Debug, Clone)]
pub struct DatedJointOvernightCoupon {
    coupon: OvernightCoupon,
    notional: f64,
    gearing: f64,
    spread: f64,
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointOvernightCash {
    pub rate: f64,
    pub amount: f64,
    /// True when the payoff needed no forecast observation. A zero-variance
    /// marginal is still a forecast, unlike a contractually constant payoff.
    pub all_known: bool,
}
impl DatedJointOvernightCoupon {
    pub fn new(
        coupon: OvernightCoupon,
        notional: f64,
        gearing: f64,
        spread: f64,
    ) -> Result<Self, JointOvernightError> {
        if coupon.convention().averaging != OvernightAveraging::Compounded
            || !notional.is_finite()
            || notional <= 0.
            || !gearing.is_finite()
            || !spread.is_finite()
        {
            return Err(JointOvernightError::InvalidTerms);
        }
        Ok(Self {
            coupon,
            notional,
            gearing,
            spread,
        })
    }
    /// The lookup supplies (mean fixing, total standard deviation) once per
    /// unresolved fixing date, never for stored observations. Units and the
    /// law of the distinct anchors are those of `LocalRfrJointModel`.
    pub fn cash<C: ?Sized>(
        &self,
        market: &IndexMarket<'_, C>,
        mut model: LocalRfrJointModel,
        mut lookup: impl FnMut(IndexObservation) -> Option<(f64, f64)>,
    ) -> Result<JointOvernightCash, JointOvernightError> {
        let coupon = &self.coupon;
        let inside = coupon.convention().daily_spread;
        if !model.floor.is_finite() || !model.cap.is_finite() || model.floor > model.cap {
            return Err(LocalRfrJointError::InvalidInput.into());
        }
        if self.gearing == 0. {
            return self.cash_from_growth(0., true);
        }
        if model.floor == model.cap {
            let mut log_growth = 0.;
            for r in coupon.resets() {
                let x = r.weight * model.floor;
                if !x.is_finite() || x <= -1. {
                    return Err(JointOvernightError::InvalidTerms);
                }
                log_growth += x.ln_1p();
            }
            return self.cash_from_growth(log_growth.exp_m1(), true);
        }
        let mut scale = 0f64;
        if inside {
            // 1+w*(s+clip(r,L-s,U-s)) = (1+w*s)*(1+w/(1+w*s)*clip(r,L-s,U-s)).
            model.floor -= self.spread;
            model.cap -= self.spread;
        }
        let mut exposures = Vec::with_capacity(coupon.resets().len());
        let mut previous = None;
        let mut all_known = true;
        for reset in coupon.resets() {
            let obs = reset.observation;
            let fixing = if let Some((_, law)) = previous.filter(|(d, _)| *d == obs.fixing_date) {
                law
            } else {
                let law = match coupon.index().historical_fixing(
                    obs.fixing_date,
                    market.as_of,
                    market.policy,
                    market.history,
                )? {
                    Some(h) => LocalRfrFixing::Known(h),
                    // A future shifted-lognormal fixing can never lie below its
                    // support. Historical observations are not constrained by it.
                    None if matches!(model.marginal, crate::OptionletModel::ShiftedLognormal{shift}
                        if shift.is_finite() && shift>=0. && model.cap <= -shift) =>
                    {
                        LocalRfrFixing::Known(model.cap)
                    }
                    None => {
                        let (mean, total_std_dev) = lookup(obs)
                            .ok_or(JointOvernightError::MissingMarginal(obs.fixing_date))?;
                        all_known = false;
                        LocalRfrFixing::Future {
                            mean,
                            total_std_dev,
                        }
                    }
                };
                previous = Some((obs.fixing_date, law));
                law
            };
            let mut weight = reset.weight;
            if inside {
                let x = weight * self.spread;
                if !x.is_finite() || x <= -1. {
                    return Err(JointOvernightError::InvalidTerms);
                }
                scale += x.ln_1p();
                weight /= 1. + x;
            }
            exposures.push(LocalRfrExposure {
                fixing_date: obs.fixing_date,
                weight,
                fixing,
            });
        }
        let excess = local_rfr_joint_excess(&exposures, model)?;
        let growth = if inside {
            scale.exp().mul_add(excess, scale.exp_m1())
        } else {
            excess
        };
        self.cash_from_growth(growth, all_known)
    }
    fn cash_from_growth(
        &self,
        growth: f64,
        all_known: bool,
    ) -> Result<JointOvernightCash, JointOvernightError> {
        let rate = self.gearing.mul_add(
            growth / self.coupon.compounding_fraction()?,
            if self.coupon.convention().daily_spread {
                0.
            } else {
                self.spread
            },
        );
        let amount = rate * self.coupon.accrual_fraction() * self.notional;
        if !rate.is_finite() || !amount.is_finite() {
            return Err(JointOvernightError::InvalidValue);
        }
        Ok(JointOvernightCash {
            rate,
            amount,
            all_known,
        })
    }
    /// Cash discounted to the NPV date, provided the settlement holder owns it.
    pub fn npv<C: ?Sized, D: YieldTermStructure<f64> + ?Sized>(
        &self,
        market: &IndexMarket<'_, C>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        model: LocalRfrJointModel,
        lookup: impl FnMut(IndexObservation) -> Option<(f64, f64)>,
    ) -> Result<f64, JointOvernightError> {
        if !dates.valid(market.as_of, discount.reference_date()) {
            return Err(JointOvernightError::InvalidValue);
        }
        let pay = self.coupon.payment_date();
        if !dates.entitled(pay)
            || self
                .coupon
                .ex_coupon_date()
                .is_some_and(|ex| ex <= dates.settlement)
        {
            return Ok(0.);
        }
        let cash = self.cash(market, model, lookup)?;
        let value =
            CashflowDiscount::new(discount, discount_clock, dates.npv_date)?.at(pay)? * cash.amount;
        value
            .is_finite()
            .then_some(value)
            .ok_or(JointOvernightError::InvalidValue)
    }
}
