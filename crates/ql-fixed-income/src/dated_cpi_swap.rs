//! Real-rate CPI coupons and indexed capital against IBOR plus spread.
//! Settlement uses final CPI prints, not provisional payments with a true-up.
use crate::{CpiBondPrincipal, dated_cpi_bond::CpiReading};
use ql_ad::{Real, TapeScope};
use ql_curves::{
    CashflowDiscount, DatedCashflowError, FixedCouponPeriod, RateIndex, SwapPayment,
    SwapValuationDates, YieldTermStructure,
};
use ql_inflation::{
    CpiInterpolation, CpiObservation, DatedCpiError, MonthlyCpiHistory, MonthlyCpiIndex,
};
use ql_instruments::{
    DatedIborError, IborCoupon, IborCouponConvention, IborCouponError, IndexMarket,
};
use ql_time::{Date, DayCounter, Period, Schedule};
use std::sync::Arc;
use thiserror::Error;

/// The swap side names the **floating** leg.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CpiSwapSide {
    PayFloating,
    ReceiveFloating,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CpiSwapBase<T: Real = f64> {
    Level(T),
    /// Contractual observation date before lagging; the same index ratio
    /// base is used for every coupon and for the capital exchange.
    Observe(Date),
}
#[derive(Clone, Debug, PartialEq)]
pub struct CpiSwapTerms {
    pub side: CpiSwapSide,
    pub cpi_notional: f64,
    pub ibor_notional: f64,
    pub principal: CpiBondPrincipal,
    pub index: MonthlyCpiIndex,
    pub observation_lag_months: u32,
    pub interpolation: CpiInterpolation,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CpiSwapPrincipalDates {
    pub cpi_observation: Date,
    pub cpi_payment: Date,
    pub ibor_payment: Date,
}
#[derive(Clone, Debug)]
pub struct CpiSwapSchedules<'a> {
    pub real_tenor: Period,
    pub real_clock: DayCounter,
    pub real_payment: SwapPayment<'a>,
    pub ibor_tenor: Period,
    pub ibor_clock: DayCounter,
    pub ibor_payment: SwapPayment<'a>,
    pub ibor_index: Arc<RateIndex>,
    pub ibor_convention: IborCouponConvention,
}
#[derive(Debug, Error, PartialEq)]
pub enum DatedCpiSwapError {
    #[error("invalid CPI swap terms or settlement dates")]
    InvalidTerms,
    #[error("CPI observation is not available by its contractual payment")]
    UnpublishedAtPayment,
    #[error("unrepresentable CPI swap value")]
    InvalidValue,
    #[error(transparent)]
    Cpi(#[from] DatedCpiError),
    #[error(transparent)]
    Cash(#[from] DatedCashflowError),
    #[error(transparent)]
    Coupon(#[from] IborCouponError),
    #[error(transparent)]
    IborLeg(#[from] DatedIborError),
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedCpiSwap {
    terms: CpiSwapTerms,
    real: Vec<(FixedCouponPeriod, CpiObservation)>,
    ibor: Vec<IborCoupon>,
    capital: CpiSwapPrincipalDates,
    end: CpiObservation,
    first_cpi_payment: Date,
}

/// Leg/constituent PVs and exact +1bp PV changes carry the trade sign;
/// annuities are unsigned PVs per unit annual coupon/spread. NPV nets nearby
/// principal amounts before rounding, so it need not equal a sum of rounded legs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedCpiSwapValue<T: Real = f64> {
    pub npv: T,
    pub cpi_leg_npv: T,
    pub floating_leg_npv: T,
    pub cpi_coupon_pv: T,
    pub cpi_principal_pv: T,
    pub floating_coupon_pv: T,
    pub floating_principal_pv: T,
    pub real_annuity: T,
    pub floating_annuity: T,
    pub cpi_leg_bps: T,
    pub floating_leg_bps: T,
    pub fair_real_rate: Option<T>,
    pub fair_spread: Option<T>,
    pub base_cpi: Option<T>,
}

impl<T: Real> Default for DatedCpiSwapValue<T> {
    fn default() -> Self {
        Self {
            npv: T::zero(),
            cpi_leg_npv: T::zero(),
            floating_leg_npv: T::zero(),
            cpi_coupon_pv: T::zero(),
            cpi_principal_pv: T::zero(),
            floating_coupon_pv: T::zero(),
            floating_principal_pv: T::zero(),
            real_annuity: T::zero(),
            floating_annuity: T::zero(),
            cpi_leg_bps: T::zero(),
            floating_leg_bps: T::zero(),
            fair_real_rate: None,
            fair_spread: None,
            base_cpi: None,
        }
    }
}

impl DatedCpiSwap {
    pub fn from_legs(
        terms: CpiSwapTerms,
        real: Vec<FixedCouponPeriod>,
        ibor: Vec<IborCoupon>,
        principal_dates: CpiSwapPrincipalDates,
    ) -> Result<Self, DatedCpiSwapError> {
        if !(terms.cpi_notional.is_finite()
            && terms.cpi_notional > 0.
            && terms.ibor_notional.is_finite()
            && terms.ibor_notional > 0.)
            || real
                .last()
                .is_some_and(|p| principal_dates.cpi_payment <= p.accrual_start)
            || ibor
                .last()
                .is_some_and(|c| principal_dates.ibor_payment <= c.accrual_start())
            || real
                .windows(2)
                .any(|w| w[0].accrual_end > w[1].accrual_start)
            || real.iter().any(|p| {
                p.accrual_start >= p.accrual_end
                    || p.payment_date <= p.accrual_start
                    || p.reference_start >= p.reference_end
                    || !(p.fraction.is_finite() && p.fraction > 0.)
                    || p.accrual_end > principal_dates.cpi_observation
            })
            || ibor
                .windows(2)
                .any(|w| w[0].accrual_end() > w[1].accrual_start() || w[0].index() != w[1].index())
        {
            return Err(DatedCpiSwapError::InvalidTerms);
        }
        let obs = |reference, payment| {
            let o = CpiObservation::resolve(
                reference,
                terms.observation_lag_months,
                terms.interpolation,
            )?;
            if o.latest_month() > terms.index.availability_month(payment)? {
                return Err(DatedCpiSwapError::UnpublishedAtPayment);
            }
            Ok(o)
        };
        let end = obs(principal_dates.cpi_observation, principal_dates.cpi_payment)?;
        let first_cpi_payment = real
            .iter()
            .fold(principal_dates.cpi_payment, |d, p| d.min(p.payment_date));
        let real = real
            .into_iter()
            .map(|p| Ok((p, obs(p.accrual_end, p.payment_date)?)))
            .collect::<Result<_, DatedCpiSwapError>>()?;
        Ok(Self {
            terms,
            real,
            ibor,
            capital: principal_dates,
            end,
            first_cpi_payment,
        })
    }

    /// Accrual dates come from the schedules. Payment adjustments never shift
    /// the dates used for CPI observation. A one-date leg pays only capital.
    pub fn from_schedules(
        terms: CpiSwapTerms,
        real: &Schedule,
        ibor: &Schedule,
        details: CpiSwapSchedules<'_>,
    ) -> Result<Self, DatedCpiSwapError> {
        let cpi_observation = *real.dates().last().ok_or(DatedCpiSwapError::InvalidTerms)?;
        let float_end = *ibor.dates().last().ok_or(DatedCpiSwapError::InvalidTerms)?;
        let dates = CpiSwapPrincipalDates {
            cpi_observation,
            cpi_payment: details.real_payment.pay(cpi_observation)?,
            ibor_payment: details.ibor_payment.pay(float_end)?,
        };
        let fixed = if real.len() == 1 && real.is_regular().is_empty() {
            Vec::new()
        } else {
            details
                .real_payment
                .fixed_accruals(real, details.real_tenor, &details.real_clock)?
        };
        let float = ql_instruments::resolve_ibor_leg(
            ibor,
            details.ibor_tenor,
            &details.ibor_clock,
            details.ibor_payment,
            details.ibor_index,
            details.ibor_convention,
        )?;
        Self::from_legs(terms, fixed, float, dates)
    }

    pub fn terms(&self) -> &CpiSwapTerms {
        &self.terms
    }
    pub fn real_leg(&self) -> &[(FixedCouponPeriod, CpiObservation)] {
        &self.real
    }
    pub fn floating_leg(&self) -> &[IborCoupon] {
        &self.ibor
    }
    pub fn principal_dates(&self) -> CpiSwapPrincipalDates {
        self.capital
    }

    /// Projection of a future base uses the ratio of projected index levels;
    /// no stochastic ratio/convexity model is implied. Entitled real coupons
    /// need their CPI even at a zero coupon rate to report the fair rate.
    #[allow(clippy::too_many_arguments)]
    pub fn price<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
        E: From<DatedCpiSwapError> + From<DatedCpiError>,
    >(
        &self,
        base: CpiSwapBase<T>,
        real_rate: T,
        spread: T,
        ibor_market: &IndexMarket<'_, F>,
        cpi_history: &MonthlyCpiHistory,
        mut forecast: impl FnMut(Date) -> Result<T, E>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
    ) -> Result<DatedCpiSwapValue<T>, E> {
        TapeScope::rollback_on_err(|| {
            use DatedCpiSwapError as PriceError;
            let t = ibor_market.as_of;
            if !dates.valid(t, discount.reference_date())
                || !real_rate.all_lanes_finite()
                || !spread.all_lanes_finite()
            {
                return Err(PriceError::InvalidTerms.into());
            }
            let base_obs = match base {
                CpiSwapBase::Level(v) if !(v.all_lanes_finite() && v.val() > 0.) => {
                    return Err(PriceError::InvalidTerms.into());
                }
                CpiSwapBase::Level(_) => None,
                CpiSwapBase::Observe(d) => {
                    if d > self
                        .real
                        .first()
                        .map_or(self.capital.cpi_observation, |p| p.0.accrual_end)
                    {
                        return Err(PriceError::InvalidTerms.into());
                    }
                    let o = CpiObservation::resolve(
                        d,
                        self.terms.observation_lag_months,
                        self.terms.interpolation,
                    )?;
                    if o.latest_month()
                        > self
                            .terms
                            .index
                            .availability_month(self.first_cpi_payment)?
                    {
                        return Err(PriceError::UnpublishedAtPayment.into());
                    }
                    Some(o)
                }
            };
            let (nc, nf) = (self.terms.cpi_notional, self.terms.ibor_notional);
            let full = self.terms.principal == CpiBondPrincipal::Full;
            let float_capital = if full { nf } else { nf - nc };
            let cr = dates.entitled(self.capital.cpi_payment);
            let fr = dates.entitled(self.capital.ibor_payment) && float_capital != 0.;
            let real_live = cr
                || self
                    .real
                    .iter()
                    .any(|(p, _)| dates.entitled(p.payment_date));
            let live_float =
                |c: &IborCoupon| dates.entitled_coupon(c.payment_date(), c.ex_coupon_date());
            let mut out = DatedCpiSwapValue::default();
            if !(real_live || fr || self.ibor.iter().any(live_float)) {
                return Ok(out);
            }
            let df = CashflowDiscount::new(discount, discount_clock, dates.npv_date)
                .map_err(PriceError::from)?;
            let at = |d| df.at(d).map_err(PriceError::from);
            let mut level = |obs, date| {
                CpiReading::observe(obs, date, &self.terms.index, t, cpi_history, &mut forecast)
            };
            let mut cpi_df = T::zero();
            let mut growth = T::zero();
            let mut near_base = false;
            if real_live {
                let b = match (base, base_obs) {
                    (CpiSwapBase::Level(v), _) => CpiReading::stated(v),
                    (CpiSwapBase::Observe(date), Some(o)) => level(o, date)?,
                    _ => unreachable!(),
                };
                out.base_cpi = Some(b.level);
                let mut last = None;
                for (p, o) in self
                    .real
                    .iter()
                    .filter(|(p, _)| dates.entitled(p.payment_date))
                {
                    let index = if base_obs == Some(*o) {
                        b
                    } else {
                        level(*o, p.accrual_end)?
                    };
                    out.real_annuity +=
                        (index.level / b.level) * (at(p.payment_date)? * p.fraction * nc);
                    last = Some((*o, index));
                }
                if cr {
                    let v = match last {
                        Some((o, v)) if o == self.end => v,
                        _ if base_obs == Some(self.end) => b,
                        _ => level(self.end, self.capital.cpi_observation)?,
                    };
                    cpi_df = at(self.capital.cpi_payment)?;
                    growth = v.growth(b) * (cpi_df * nc);
                    near_base = (v.level.val() - b.level.val()).abs() <= 0.5 * b.level.val();
                    out.cpi_principal_pv = if full {
                        (v.level / b.level) * (cpi_df * nc)
                    } else {
                        growth
                    };
                }
            }
            let mut float_base = T::zero();
            for c in self.ibor.iter().filter(|c| live_float(c)) {
                let unit = at(c.payment_date())? * c.accrual_fraction() * nf;
                let fixing = c
                    .value(ibor_market, 1., T::one(), T::zero())
                    .map_err(PriceError::from)?
                    .adjusted_fixing;
                float_base = fixing.mul_add(unit, float_base);
                out.floating_annuity += unit;
            }
            let ff = if fr && cr && self.capital.cpi_payment == self.capital.ibor_payment {
                cpi_df
            } else if fr {
                at(self.capital.ibor_payment)?
            } else {
                T::zero()
            };
            out.floating_principal_pv = ff * float_capital;
            // Two full dated principals can each round to the same value while
            // their net still contains a real index move or a small face mismatch.
            let net_capital = if full && cr && fr && near_base && (nf - nc).abs() <= 0.5 * nc {
                growth + (cpi_df - ff) * nc - ff * (nf - nc)
            } else {
                out.cpi_principal_pv - out.floating_principal_pv
            };
            out.cpi_coupon_pv = real_rate * out.real_annuity;
            out.floating_coupon_pv = spread.mul_add(out.floating_annuity, float_base);
            let sign = if self.terms.side == CpiSwapSide::PayFloating {
                1.
            } else {
                -1.
            };
            out.npv =
                (real_rate.mul_add(out.real_annuity, net_capital) - out.floating_coupon_pv) * sign;
            out.fair_real_rate = (out.real_annuity.val() > 0.)
                .then(|| (out.floating_coupon_pv - net_capital) / out.real_annuity);
            out.fair_spread = (out.floating_annuity.val() > 0.)
                .then(|| (out.cpi_coupon_pv + net_capital - float_base) / out.floating_annuity);
            out.cpi_coupon_pv = out.cpi_coupon_pv * sign;
            out.cpi_principal_pv = out.cpi_principal_pv * sign;
            out.floating_coupon_pv = out.floating_coupon_pv * (-sign);
            out.floating_principal_pv = out.floating_principal_pv * (-sign);
            out.cpi_leg_npv = out.cpi_coupon_pv + out.cpi_principal_pv;
            out.floating_leg_npv = out.floating_coupon_pv + out.floating_principal_pv;
            out.cpi_leg_bps = out.real_annuity * (sign * 1e-4);
            out.floating_leg_bps = out.floating_annuity * (-sign * 1e-4);
            if [
                out.npv,
                out.real_annuity,
                out.floating_annuity,
                out.cpi_leg_npv,
                out.floating_leg_npv,
            ]
            .iter()
            .any(|v| !v.all_lanes_finite())
                || out.fair_real_rate.is_some_and(|v| !v.all_lanes_finite())
                || out.fair_spread.is_some_and(|v| !v.all_lanes_finite())
            {
                return Err(PriceError::InvalidValue.into());
            }
            Ok(out)
        })
    }
}
