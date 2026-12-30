//! Sub-period multiple-resets IBOR coupons/swaps and zero-coupon swaps
//! (`ql/cashflows/multipleresetscoupon.cpp`, `ql/instruments/multipleresetsswap.cpp`,
//! `ql/instruments/zerocouponswap.cpp`).

use super::DatedSwapVariantError;
use crate::dated_swap_helper::{discounted_accrual, net_coupon_cash};
use crate::{DailySpreadAccrual, overnight_coupon::scaled_cash};
use crate::{
    IndexMarket, OvernightConvention, OvernightCoupon, SwapPayment, SwapType, SwapValuationDates,
};
use ql_ad::{Real, ScaledJetCoeff as Wide};
use ql_curves::{
    CashflowDiscount, Compounding, FixedCouponPeriod, FixingPolicy, IndexFixings, InterestRate,
    RateIndex, RateIndexError, YieldTermStructure,
};
use ql_math::sample_moments::OrderedSum;
use ql_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, Frequency, Period, Schedule,
    ScheduleBuilder, TimeError,
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SubPeriodMethod {
    #[default]
    Compounding,
    Averaging,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubPeriodReset {
    pub fixing_date: Date,
    pub start_date: Date,
    pub end_date: Date,
    pub dt: f64,
    pub deposit_maturity: Date,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultipleResetsCouponValue<T: Real = f64> {
    pub sub_period_rate: T,
    pub rate: T,
    pub amount: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MultipleResetsCoupon {
    index: Arc<RateIndex>,
    start: Date,
    end: Date,
    payment: Date,
    ex_coupon: Option<Date>,
    coupon_dc: DayCounter,
    reference: (Date, Date),
    accrual: f64,
    resets: Vec<SubPeriodReset>,
    latest_maturity: Date,
}

enum ResetAccrual<T: Real> {
    Average { base: T, weight: f64 },
    Compound(DailySpreadAccrual<T>),
}

impl MultipleResetsCoupon {
    pub fn resolve(
        index: Arc<RateIndex>,
        reset_schedule: &Schedule,
        payment: Date,
        coupon_dc: Option<DayCounter>,
        reference: Option<(Date, Date)>,
        fixing_days: Option<u32>,
    ) -> Result<Self, DatedSwapVariantError> {
        Self::resolve_from_dates(
            index,
            reset_schedule.dates(),
            payment,
            coupon_dc,
            reference,
            fixing_days,
        )
    }

    pub fn resolve_from_dates(
        index: Arc<RateIndex>,
        value_dates: &[Date],
        payment: Date,
        coupon_dc: Option<DayCounter>,
        reference: Option<(Date, Date)>,
        fixing_days: Option<u32>,
    ) -> Result<Self, DatedSwapVariantError> {
        if index.is_overnight() {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        if value_dates.len() < 2 || value_dates.windows(2).any(|w| w[0] >= w[1]) {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let start = value_dates[0];
        let end = *value_dates.last().unwrap();
        let reference = reference.unwrap_or((start, end));
        if payment <= start || reference.0 >= reference.1 {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let coupon_dc = coupon_dc.unwrap_or_else(|| index.day_counter().clone());
        let accrual = coupon_dc.year_fraction(start, end, Some(reference.0), Some(reference.1));
        if !accrual.is_finite() || accrual <= 0.0 {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let lag = i32::try_from(fixing_days.unwrap_or(index.fixing_days()))
            .map_err(|_| DatedSwapVariantError::InvalidTerms)?;
        let cal = index.fixing_calendar();
        let n = value_dates.len() - 1;
        let mut resets = Vec::with_capacity(n);
        let mut latest_maturity = payment.max(end);
        for w in value_dates.windows(2) {
            let fixing_date = if lag == 0 {
                w[0]
            } else {
                cal.try_advance(
                    w[0],
                    Period::Days(-lag),
                    BusinessDayConvention::Preceding,
                    false,
                )?
            };
            if fixing_date > payment {
                return Err(DatedSwapVariantError::InvalidTerms);
            }
            let obs = index.resolve(fixing_date)?;
            let dt = index.day_counter().year_fraction(w[0], w[1], None, None);
            if !dt.is_finite() || dt <= 0.0 {
                return Err(DatedSwapVariantError::InvalidTerms);
            }
            latest_maturity = latest_maturity.max(obs.maturity_date);
            resets.push(SubPeriodReset {
                fixing_date,
                start_date: w[0],
                end_date: w[1],
                dt,
                deposit_maturity: obs.maturity_date,
            });
        }
        Ok(Self {
            index,
            start,
            end,
            payment,
            ex_coupon: None,
            coupon_dc,
            reference,
            accrual,
            resets,
            latest_maturity,
        })
    }

    pub fn with_ex_coupon_date(mut self, date: Date) -> Result<Self, DatedSwapVariantError> {
        if date > self.payment {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        self.ex_coupon = Some(date);
        Ok(self)
    }

    pub fn index(&self) -> &RateIndex {
        &self.index
    }
    pub fn accrual_start(&self) -> Date {
        self.start
    }
    pub fn accrual_end(&self) -> Date {
        self.end
    }
    pub fn payment_date(&self) -> Date {
        self.payment
    }
    pub fn ex_coupon_date(&self) -> Option<Date> {
        self.ex_coupon
    }
    pub fn accrual_fraction(&self) -> f64 {
        self.accrual
    }
    pub fn resets(&self) -> &[SubPeriodReset] {
        &self.resets
    }
    pub fn fixing_date(&self) -> Date {
        self.resets.last().expect("non-empty resets").fixing_date
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest_maturity
    }

    fn evaluate<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, C>,
        method: SubPeriodMethod,
        notional: f64,
        gearing: T,
        rate_spread: T,
        coupon_spread: T,
    ) -> Result<(MultipleResetsCouponValue<T>, ResetAccrual<T>), DatedSwapVariantError> {
        if self.index.as_ref() != market.history.index() {
            return Err(RateIndexError::WrongHistory.into());
        }
        let fixing = |r: &SubPeriodReset| {
            self.index.fixing(
                r.fixing_date,
                market.as_of,
                market.policy,
                market.history,
                market.forward,
                market.curve_clock,
            )
        };
        let (gain, equation) = match method {
            SubPeriodMethod::Averaging => {
                let mut value = OrderedSum::default();
                let mut base = OrderedSum::default();
                let mut weight = 0.;
                for r in &self.resets {
                    let f = fixing(r)?;
                    value.add((f + rate_spread) * r.dt);
                    base.add(f * r.dt);
                    weight += r.dt;
                }
                (
                    value.value(),
                    ResetAccrual::Average {
                        base: base.value(),
                        weight,
                    },
                )
            }
            SubPeriodMethod::Compounding => {
                let periods = self
                    .resets
                    .iter()
                    .map(|r| Ok((fixing(r)?, r.dt)))
                    .collect::<Result<Vec<_>, RateIndexError>>()?;
                let active = rate_spread.has_nonzero_derivative_lanes()
                    || periods
                        .iter()
                        .any(|(f, _)| f.has_nonzero_derivative_lanes());
                let accrual = DailySpreadAccrual::from_simple_resets(periods);
                let value = if active {
                    accrual.cash_jet(rate_spread).map(|v| v.0)
                } else {
                    accrual.value_at(rate_spread.val()).map(T::from_f64)
                }
                .map_err(|_| DatedSwapVariantError::InvalidValue)?;
                (value, ResetAccrual::Compound(accrual))
            }
        };
        let sub_period_rate = gain / self.accrual;
        let rate = gearing.mul_add(sub_period_rate, coupon_spread);
        let amount = scaled_cash(rate, self.accrual, notional);
        if ![sub_period_rate, rate, amount]
            .iter()
            .all(|v| v.all_lanes_finite())
        {
            return Err(DatedSwapVariantError::InvalidValue);
        }
        Ok((
            MultipleResetsCouponValue {
                sub_period_rate,
                rate,
                amount,
            },
            equation,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn value<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, C>,
        method: SubPeriodMethod,
        notional: f64,
        gearing: T,
        rate_spread: T,
        coupon_spread: T,
    ) -> Result<MultipleResetsCouponValue<T>, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !notional.is_finite()
                || notional < 0.0
                || ![gearing, rate_spread, coupon_spread]
                    .iter()
                    .all(|v| v.all_lanes_finite())
            {
                return Err(DatedSwapVariantError::InvalidTerms);
            }
            self.evaluate(
                market,
                method,
                notional,
                gearing,
                rate_spread,
                coupon_spread,
            )
            .map(|v| v.0)
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn accrued_amount<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        date: Date,
        market: &IndexMarket<'_, C>,
        method: SubPeriodMethod,
        notional: f64,
        gearing: T,
        rate_spread: T,
        coupon_spread: T,
    ) -> Result<T, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let Some(fraction) = ql_curves::ex_coupon_accrual_fraction(
                date,
                self.start,
                self.end,
                self.payment,
                self.ex_coupon,
                &self.coupon_dc,
                self.reference,
            )
            .map_err(|_| DatedSwapVariantError::InvalidTerms)?
            else {
                return Ok(T::zero());
            };
            if !rate_spread.all_lanes_finite() {
                return Err(DatedSwapVariantError::InvalidTerms);
            }
            super::accrued_cash(
                fraction,
                notional,
                gearing,
                coupon_spread,
                self.index.as_ref() == market.history.index(),
                || {
                    self.evaluate(market, method, 0., gearing, rate_spread, coupon_spread)
                        .map(|v| v.0.rate)
                },
            )
        })
    }
}

pub struct DatedMultipleResetsTerms<'a> {
    pub side: SwapType,
    pub notional: f64,
    pub index: Arc<RateIndex>,
    pub fixed_tenor: Period,
    pub fixed_clock: DayCounter,
    pub float_clock: Option<DayCounter>,
    pub fixed_payment: SwapPayment<'a>,
    pub float_payment: SwapPayment<'a>,
    pub fixing_days: Option<u32>,
    pub method: SubPeriodMethod,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedMultipleResetsValue<T: Real = f64> {
    pub npv: T,
    pub fixed_leg_npv: T,
    pub floating_leg_npv: T,
    pub fixed_annuity: T,
    pub floating_annuity: T,
    pub fair_fixed_rate: Option<T>,
    /// Exact par `rate_spread` added to each sub-period fixing that prices the swap to zero NPV.
    pub fair_spread: Option<T>,
    /// Linear par external `coupon_spread` (`FixedVsFloatingSwap::fairSpread` BPS approximation).
    pub fair_coupon_spread: Option<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedMultipleResetsSwap {
    side: SwapType,
    notional: f64,
    method: SubPeriodMethod,
    resets_per_coupon: usize,
    fixed: Vec<FixedCouponPeriod>,
    floating: Vec<MultipleResetsCoupon>,
    latest: Date,
}

impl DatedMultipleResetsSwap {
    pub fn from_schedules(
        fixed: &Schedule,
        full_reset_schedule: &Schedule,
        resets_per_coupon: usize,
        terms: DatedMultipleResetsTerms<'_>,
    ) -> Result<Self, DatedSwapVariantError> {
        let reset_dates = full_reset_schedule.dates();
        if !terms.notional.is_finite()
            || terms.notional <= 0.0
            || resets_per_coupon == 0
            || reset_dates.len() < 2
            || !(reset_dates.len() - 1).is_multiple_of(resets_per_coupon)
        {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let fixed_flows =
            terms
                .fixed_payment
                .fixed_accruals(fixed, terms.fixed_tenor, &terms.fixed_clock)?;
        let n_coupons = (reset_dates.len() - 1) / resets_per_coupon;
        let mut latest = fixed
            .dates()
            .last()
            .copied()
            .into_iter()
            .chain(reset_dates.last().copied())
            .chain(fixed_flows.iter().map(|p| p.payment_date))
            .max()
            .ok_or(DatedSwapVariantError::InvalidTerms)?;

        let mut floating = Vec::with_capacity(n_coupons);
        for i in 0..n_coupons {
            let sub_slice = &reset_dates[i * resets_per_coupon..=(i + 1) * resets_per_coupon];
            let end = *sub_slice.last().unwrap();
            let pay = terms.float_payment.pay(end)?;
            let c = MultipleResetsCoupon::resolve_from_dates(
                Arc::clone(&terms.index),
                sub_slice,
                pay,
                terms.float_clock.clone(),
                Some((sub_slice[0], end)),
                terms.fixing_days,
            )?;
            latest = latest.max(pay).max(c.latest_relevant_date());
            floating.push(c);
        }
        Ok(Self {
            side: terms.side,
            notional: terms.notional,
            method: terms.method,
            resets_per_coupon,
            fixed: fixed_flows,
            floating,
            latest,
        })
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn method(&self) -> SubPeriodMethod {
        self.method
    }
    pub fn resets_per_coupon(&self) -> usize {
        self.resets_per_coupon
    }
    pub fn fixed_leg(&self) -> &[FixedCouponPeriod] {
        &self.fixed
    }
    pub fn floating_leg(&self) -> &[MultipleResetsCoupon] {
        &self.floating
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }

    /// Standard `QuantLib::MultipleResetsSwap` valuation (`gearing = 1`, `coupon_spread = 0`,
    /// `spread` applied as sub-period `rate_spread`).
    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        rate_spread: T,
    ) -> Result<DatedMultipleResetsValue<T>, DatedSwapVariantError> {
        self.price_full(
            market,
            discount,
            discount_clock,
            dates,
            fixed_rate,
            T::one(),
            rate_spread,
            T::zero(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_full<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        gearing: T,
        rate_spread: T,
        coupon_spread: T,
    ) -> Result<DatedMultipleResetsValue<T>, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.price_full_inner(
                market,
                discount,
                discount_clock,
                dates,
                fixed_rate,
                gearing,
                rate_spread,
                coupon_spread,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn price_full_inner<
        T: Real,
        F: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        gearing: T,
        rate_spread: T,
        coupon_spread: T,
    ) -> Result<DatedMultipleResetsValue<T>, DatedSwapVariantError> {
        if !dates.valid(market.as_of, discount.reference_date())
            || ![fixed_rate, gearing, rate_spread, coupon_spread]
                .iter()
                .all(|v| v.all_lanes_finite())
        {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
        let fixed_annuity = disc.fixed_annuity_on(
            self.fixed.iter().map(|p| (p.payment_date, p.fraction)),
            self.notional,
            dates,
        )?;
        let fixed_cash = fixed_annuity * fixed_rate;

        let mut floating_annuity = T::zero();
        let mut float_cash = T::zero();
        let mut float_without_coupon_spread = T::zero();
        let mut periods = Vec::new();
        let mut average_base = OrderedSum::default();
        let mut average_weight = T::zero();

        for c in &self.floating {
            if dates.entitled_coupon(c.payment_date(), c.ex_coupon_date()) {
                let df = disc.at(c.payment_date())?;
                let pv01 = discounted_accrual(df, c.accrual_fraction(), self.notional);
                floating_annuity += pv01;
                if gearing.val() != 0.0 || gearing.has_nonzero_derivative_lanes() {
                    let (val, accrual) = c.evaluate(
                        market,
                        self.method,
                        self.notional,
                        gearing,
                        rate_spread,
                        coupon_spread,
                    )?;
                    float_cash += val.amount * df;
                    float_without_coupon_spread += (gearing * val.sub_period_rate) * pv01;
                    match accrual {
                        ResetAccrual::Average { base, weight } => {
                            average_base.add(df * base);
                            average_weight += df * weight;
                        }
                        ResetAccrual::Compound(c) => periods.push((df, c)),
                    }
                } else {
                    float_cash += coupon_spread * pv01;
                }
            }
        }

        let sign = if self.side == SwapType::Payer {
            1.0
        } else {
            -1.0
        };
        let npv = net_coupon_cash(
            (float_without_coupon_spread, coupon_spread, floating_annuity),
            (T::zero(), fixed_rate, fixed_annuity),
        ) * sign;
        let fair_fixed_rate = (fixed_annuity.val() > 0.0).then(|| float_cash / fixed_annuity);
        let fair_coupon_spread = (floating_annuity.val() > 0.0)
            .then(|| (fixed_cash - float_without_coupon_spread) / floating_annuity);

        let fair_spread =
            if gearing.val() == 0. || (periods.is_empty() && average_weight.val() == 0.) {
                None
            } else {
                // Express the signed target in unit-notional, unit-gearing cash.
                let scale = Wide::from_f64(1.) / self.notional;
                let target = T::sum_products(&[
                    (scale, [fixed_rate, fixed_annuity]),
                    (-scale, [coupon_spread, floating_annuity]),
                ]) / gearing;
                Some(match self.method {
                    SubPeriodMethod::Averaging => (target - average_base.value()) / average_weight,
                    SubPeriodMethod::Compounding => crate::implied_daily_spread(&periods, target)
                        .map_err(|_| DatedSwapVariantError::InvalidValue)?
                        .ok_or(DatedSwapVariantError::NoParSpread)?,
                })
            };

        if ![npv, fixed_cash, float_cash, fixed_annuity, floating_annuity]
            .iter()
            .all(|v| v.all_lanes_finite())
            || fair_fixed_rate.is_some_and(|v| !v.all_lanes_finite())
            || fair_coupon_spread.is_some_and(|v| !v.all_lanes_finite())
            || fair_spread.is_some_and(|v| !v.all_lanes_finite())
        {
            return Err(DatedSwapVariantError::InvalidValue);
        }

        Ok(DatedMultipleResetsValue {
            npv,
            fixed_leg_npv: fixed_cash * (-sign),
            floating_leg_npv: float_cash * sign,
            fixed_annuity,
            floating_annuity,
            fair_fixed_rate,
            fair_spread,
            fair_coupon_spread,
        })
    }
}

/// Single-curve calibration helper wrapping [`DatedMultipleResetsSwap`]
/// (`ql/termstructures/yield/multipleresetsswaphelper.cpp`).
#[derive(Clone)]
pub struct DatedMultipleResetsSwapRateHelper {
    swap: DatedMultipleResetsSwap,
    as_of: Date,
    history: IndexFixings,
    policy: FixingPolicy,
    projection_clock: DayCounter,
    rate_spread: f64,
    coupon_spread: f64,
    quote: f64,
    discount: Option<(Arc<dyn YieldTermStructure<f64>>, DayCounter)>,
}

impl DatedMultipleResetsSwapRateHelper {
    pub fn try_new(
        swap: DatedMultipleResetsSwap,
        as_of: Date,
        history: IndexFixings,
        policy: FixingPolicy,
        projection_clock: DayCounter,
        rate_spread: f64,
        quote: f64,
    ) -> Result<Self, DatedSwapVariantError> {
        if !rate_spread.is_finite() || !quote.is_finite() {
            return Err(DatedSwapVariantError::InvalidValue);
        }
        if swap.floating_leg().is_empty()
            || swap.floating_leg()[0].index() != history.index()
            || !swap.fixed.iter().any(|p| p.payment_date > as_of)
        {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        Ok(Self {
            swap,
            as_of,
            history,
            policy,
            projection_clock,
            rate_spread,
            coupon_spread: 0.0,
            quote,
            discount: None,
        })
    }

    /// Construct a spot-starting helper matching `QuantLib::MultipleResetsSwapRateHelper`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_tenor(
        as_of: Date,
        settlement_days: u32,
        tenor: Period,
        quote: f64,
        index: Arc<RateIndex>,
        resets_per_coupon: usize,
        history: IndexFixings,
        policy: FixingPolicy,
        projection_clock: DayCounter,
        method: SubPeriodMethod,
        rate_spread: f64,
        fixed_frequency: Option<Frequency>,
        fixed_day_count: Option<DayCounter>,
        fixed_convention: BusinessDayConvention,
    ) -> Result<Self, DatedSwapVariantError> {
        if index.is_overnight() || resets_per_coupon == 0 {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let cal = Arc::new(index.fixing_calendar().clone());
        let lag =
            i32::try_from(settlement_days).map_err(|_| DatedSwapVariantError::InvalidTerms)?;
        let adjusted_ref = cal.try_adjust(as_of, BusinessDayConvention::Following)?;
        let start_date = if lag == 0 {
            adjusted_ref
        } else {
            cal.try_advance(
                adjusted_ref,
                Period::Days(lag),
                BusinessDayConvention::Following,
                false,
            )?
        };
        let end_date = match tenor {
            Period::Days(n) | Period::Frequency(n, Frequency::Daily) => start_date
                .days()
                .checked_add(n)
                .map(Date::from_days)
                .ok_or(TimeError::OutOfRange)?,
            Period::Frequency(_, Frequency::Once | Frequency::NoFrequency) => {
                return Err(DatedSwapVariantError::InvalidTerms);
            }
            _ => cal.try_advance(start_date, tenor, BusinessDayConvention::Unadjusted, false)?,
        };
        if end_date <= start_date {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let reset_tenor = index.tenor();
        let fixed_tenor = match fixed_frequency {
            Some(f) if !matches!(f, Frequency::NoFrequency) => Period::Frequency(1, f),
            _ => {
                let n = i32::try_from(resets_per_coupon)
                    .map_err(|_| DatedSwapVariantError::InvalidTerms)?;
                match reset_tenor {
                    Period::Days(d) => Period::Days(
                        d.checked_mul(n)
                            .ok_or(DatedSwapVariantError::InvalidTerms)?,
                    ),
                    Period::Weeks(w) => Period::Weeks(
                        w.checked_mul(n)
                            .ok_or(DatedSwapVariantError::InvalidTerms)?,
                    ),
                    Period::Months(m) => Period::Months(
                        m.checked_mul(n)
                            .ok_or(DatedSwapVariantError::InvalidTerms)?,
                    ),
                    Period::Years(y) => Period::Years(
                        y.checked_mul(n)
                            .ok_or(DatedSwapVariantError::InvalidTerms)?,
                    ),
                    Period::Frequency(k, freq) => Period::Frequency(
                        k.checked_mul(n)
                            .ok_or(DatedSwapVariantError::InvalidTerms)?,
                        freq,
                    ),
                }
            }
        };
        let fixed_schedule = ScheduleBuilder::new(start_date, end_date, fixed_tenor, cal.clone())
            .convention(fixed_convention)
            .termination_convention(fixed_convention)
            .rule(DateGenerationRule::Backward)
            .end_of_month(false)
            .try_build()?;
        let float_bdc = index.business_day_convention();
        let full_reset_schedule =
            ScheduleBuilder::new(start_date, end_date, reset_tenor, cal.clone())
                .convention(float_bdc)
                .termination_convention(float_bdc)
                .rule(DateGenerationRule::Backward)
                .end_of_month(false)
                .try_build()?;
        let fixed_clock = fixed_day_count.unwrap_or_else(|| index.day_counter().clone());
        let fixed_payment = SwapPayment {
            calendar: &cal,
            convention: fixed_convention,
            lag_business_days: 0,
        };
        let float_payment = SwapPayment {
            calendar: &cal,
            convention: float_bdc,
            lag_business_days: 0,
        };
        let swap = DatedMultipleResetsSwap::from_schedules(
            &fixed_schedule,
            &full_reset_schedule,
            resets_per_coupon,
            DatedMultipleResetsTerms {
                side: SwapType::Payer,
                notional: 100.0,
                index,
                fixed_tenor,
                fixed_clock,
                float_clock: None,
                fixed_payment,
                float_payment,
                fixing_days: None,
                method,
            },
        )?;
        Self::try_new(
            swap,
            as_of,
            history,
            policy,
            projection_clock,
            rate_spread,
            quote,
        )
    }

    pub fn with_coupon_spread(mut self, coupon_spread: f64) -> Result<Self, DatedSwapVariantError> {
        if !coupon_spread.is_finite() {
            return Err(DatedSwapVariantError::InvalidValue);
        }
        self.coupon_spread = coupon_spread;
        Ok(self)
    }

    crate::dated_swap_helper::fixed_quote_methods!(
        DatedMultipleResetsSwap,
        DatedSwapVariantError,
        price_full,
        |h, T| T::from_f64(h.rate_spread),
        T::from_f64(h.coupon_spread),
    );
}

crate::dated_swap_helper::impl_single_curve_helper!(
    DatedMultipleResetsSwapRateHelper,
    clock: projection_clock,
    pillar: |s| s.latest_relevant_date()
);

// ============================================================================
// DatedZeroCouponSwap
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
pub enum ZeroCouponFixedLeg<T: Real = f64> {
    /// Known lump-sum fixed payment on `payment_date`.
    FixedPayment(T),
    /// Annually compounded fixed rate `N * ((1 + r)^T - 1)` measured on `day_counter`.
    CompoundedRate { rate: T, day_counter: DayCounter },
}

#[derive(Clone, Debug, PartialEq)]
pub enum ZeroCouponFloatingLeg {
    Ibor(MultipleResetsCoupon),
    Overnight(OvernightCoupon),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedZeroCouponSwapValue<T: Real = f64> {
    pub npv: T,
    pub fixed_leg_npv: T,
    pub floating_leg_npv: T,
    pub fixed_payment: T,
    pub floating_payment: T,
    pub fair_fixed_payment: Option<T>,
    pub fair_fixed_rate: Option<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedZeroCouponSwap {
    side: SwapType,
    base_nominal: f64,
    start_date: Date,
    maturity_date: Date,
    payment_date: Date,
    floating: ZeroCouponFloatingLeg,
}

impl DatedZeroCouponSwap {
    /// Construct a zero-coupon swap over a term IBOR index (`ql/instruments/zerocouponswap.cpp`).
    pub fn from_ibor(
        side: SwapType,
        base_nominal: f64,
        start_date: Date,
        maturity_date: Date,
        index: Arc<RateIndex>,
        payment: SwapPayment<'_>,
    ) -> Result<Self, DatedSwapVariantError> {
        if !base_nominal.is_finite() || base_nominal <= 0.0 || start_date >= maturity_date {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        if index.is_overnight() {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let payment_date = payment.pay(maturity_date)?;
        let schedule = ScheduleBuilder::new(
            start_date,
            maturity_date,
            index.tenor(),
            Arc::new(index.fixing_calendar().clone()),
        )
        .convention(index.business_day_convention())
        .termination_convention(index.business_day_convention())
        .rule(DateGenerationRule::Backward)
        .end_of_month(index.end_of_month())
        .try_build()?;
        let coupon =
            MultipleResetsCoupon::resolve(index, &schedule, payment_date, None, None, None)?;
        Ok(Self {
            side,
            base_nominal,
            start_date,
            maturity_date,
            payment_date,
            floating: ZeroCouponFloatingLeg::Ibor(coupon),
        })
    }

    /// Construct a zero-coupon swap over an overnight RFR index.
    pub fn from_overnight(
        side: SwapType,
        base_nominal: f64,
        start_date: Date,
        maturity_date: Date,
        index: Arc<RateIndex>,
        overnight_convention: OvernightConvention,
        payment: SwapPayment<'_>,
    ) -> Result<Self, DatedSwapVariantError> {
        if !base_nominal.is_finite() || base_nominal <= 0.0 || start_date >= maturity_date {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        if !index.is_overnight() {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let payment_date = payment.pay(maturity_date)?;
        let coupon_dc = index.day_counter().clone();
        let coupon = OvernightCoupon::resolve(
            index,
            start_date,
            maturity_date,
            payment_date,
            coupon_dc,
            overnight_convention,
        )?;
        Ok(Self {
            side,
            base_nominal,
            start_date,
            maturity_date,
            payment_date,
            floating: ZeroCouponFloatingLeg::Overnight(coupon),
        })
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn base_nominal(&self) -> f64 {
        self.base_nominal
    }
    pub fn start_date(&self) -> Date {
        self.start_date
    }
    pub fn maturity_date(&self) -> Date {
        self.maturity_date
    }
    pub fn payment_date(&self) -> Date {
        self.payment_date
    }
    pub fn floating_leg(&self) -> &ZeroCouponFloatingLeg {
        &self.floating
    }
    pub fn latest_relevant_date(&self) -> Date {
        match &self.floating {
            ZeroCouponFloatingLeg::Ibor(c) => c.latest_relevant_date(),
            ZeroCouponFloatingLeg::Overnight(c) => {
                self.payment_date.max(c.latest_observation_maturity())
            }
        }
    }

    /// Contractual undiscounted fixed payment for `ZeroCouponFixedLeg`.
    pub fn fixed_payment_amount<T: Real>(
        &self,
        fixed: &ZeroCouponFixedLeg<T>,
    ) -> Result<T, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let amt = match fixed {
                ZeroCouponFixedLeg::FixedPayment(p) => *p,
                ZeroCouponFixedLeg::CompoundedRate { rate, day_counter } => {
                    let tau =
                        day_counter.year_fraction(self.start_date, self.maturity_date, None, None);
                    if !tau.is_finite() {
                        return Err(ql_curves::InterestRateError::NonFinite.into());
                    }
                    if tau < 0. {
                        return Err(ql_curves::InterestRateError::InvalidPeriod.into());
                    }
                    crate::dated_ois::fixed_cash(
                        *rate,
                        tau,
                        self.base_nominal,
                        day_counter,
                        Compounding::Compounded(Frequency::Annual),
                    )?
                }
            };
            amt.all_lanes_finite()
                .then_some(amt)
                .ok_or(DatedSwapVariantError::InvalidValue)
        })
    }

    /// Price the zero-coupon swap. If `fair_rate_day_counter` is omitted and `fixed` is
    /// `CompoundedRate`, its `day_counter` is used to compute `fair_fixed_rate`.
    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed: &ZeroCouponFixedLeg<T>,
        fair_rate_day_counter: Option<&DayCounter>,
    ) -> Result<DatedZeroCouponSwapValue<T>, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !dates.valid(market.as_of, discount.reference_date()) {
                return Err(DatedSwapVariantError::InvalidTerms);
            }
            let fixed_payment = self.fixed_payment_amount(fixed)?;
            if !dates.entitled(self.payment_date) {
                return Ok(DatedZeroCouponSwapValue {
                    npv: T::zero(),
                    fixed_leg_npv: T::zero(),
                    floating_leg_npv: T::zero(),
                    fixed_payment,
                    floating_payment: T::zero(),
                    fair_fixed_payment: None,
                    fair_fixed_rate: None,
                });
            }
            let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
            let df = disc.at(self.payment_date)?;
            let floating_payment = match &self.floating {
                ZeroCouponFloatingLeg::Ibor(c) => {
                    c.value(
                        market,
                        SubPeriodMethod::Compounding,
                        self.base_nominal,
                        T::one(),
                        T::zero(),
                        T::zero(),
                    )?
                    .amount
                }
                ZeroCouponFloatingLeg::Overnight(c) => {
                    c.value(market, self.base_nominal, T::one(), T::zero())?
                        .amount
                }
            };
            let sign = if self.side == SwapType::Payer {
                1.0
            } else {
                -1.0
            };
            let fixed_leg_npv = fixed_payment * df * (-sign);
            let floating_leg_npv = floating_payment * df * sign;
            let npv = (floating_payment - fixed_payment) * df * sign;

            let rate_dc = fair_rate_day_counter.or(match fixed {
                ZeroCouponFixedLeg::CompoundedRate { day_counter, .. } => Some(day_counter),
                ZeroCouponFixedLeg::FixedPayment(_) => None,
            });
            let fair_fixed_rate = match rate_dc {
                Some(dc) => {
                    let gain = floating_payment / self.base_nominal;
                    let annual = Compounding::Compounded(Frequency::Annual);
                    if gain.val() <= -1. {
                        None
                    } else if gain.val().abs() < 0.5 {
                        let tau = dc.year_fraction(self.start_date, self.maturity_date, None, None);
                        if tau == 0. && gain.val() != 0. {
                            return Err(ql_curves::InterestRateError::InvalidPeriod.into());
                        }
                        let rate = if tau > 0. { gain / tau } else { T::zero() };
                        let simple = InterestRate::try_new(rate, dc.clone(), Compounding::Simple)?;
                        Some(simple.equivalent_rate(annual, T::from_f64(tau))?.rate())
                    } else {
                        Some(
                            InterestRate::implied_rate_between(
                                gain + 1.,
                                dc.clone(),
                                annual,
                                self.start_date,
                                self.maturity_date,
                                None,
                            )?
                            .rate(),
                        )
                    }
                }
                None => None,
            };

            if ![
                npv,
                fixed_leg_npv,
                floating_leg_npv,
                fixed_payment,
                floating_payment,
            ]
            .iter()
            .all(|v| v.all_lanes_finite())
                || fair_fixed_rate.is_some_and(|v| !v.all_lanes_finite())
            {
                return Err(DatedSwapVariantError::InvalidValue);
            }

            Ok(DatedZeroCouponSwapValue {
                npv,
                fixed_leg_npv,
                floating_leg_npv,
                fixed_payment,
                floating_payment,
                fair_fixed_payment: Some(floating_payment),
                fair_fixed_rate,
            })
        })
    }
}
