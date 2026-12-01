//! Arithmetic-average OIS with optional Katsumi–Takada convexity adjustment,
//! `AverageBmaCoupon`, and `DatedBmaSwap` (`ql/cashflows/overnightindexedcouponpricer.cpp`,
//! `ql/cashflows/averagebmacoupon.cpp`, `ql/instruments/bmaswap.cpp`).

use super::DatedSwapVariantError;
use crate::{
    IborCoupon, IborCouponConvention, IndexMarket, OvernightAveraging, OvernightConvention,
    OvernightCoupon, SwapPayment, SwapType, SwapValuationDates,
};
use ql_ad::Real;
use ql_curves::{
    BmaIndex, CashflowDiscount, FixedCouponPeriod, IndexObservation, RateIndex, RateIndexError,
    YieldTermStructure, forecast_log_growth,
};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, Schedule, TimeError};
use std::sync::Arc;

// ============================================================================
// 1. DatedArithmeticAverageOis (with Katsumi–Takada convexity adjustment)
// ============================================================================

/// Hull–White / Katsumi–Takada (2011) convexity parameters for arithmetic-averaged overnight legs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KatsumiTakadaConvexity<T: Real = f64> {
    pub mean_reversion: T,
    pub volatility: T,
    /// If `true`, uses Katsumi–Takada's telescopic log-discount approximation (`byApprox = true`);
    /// if `false`, applies the exact Hull–White payment-delay factor per daily overnight reset.
    pub telescopic_approximation: bool,
}

impl<T: Real> KatsumiTakadaConvexity<T> {
    pub fn validate(&self) -> Result<(), DatedSwapVariantError> {
        if !self.mean_reversion.all_lanes_finite()
            || !self.volatility.all_lanes_finite()
            || self.mean_reversion.val() < 0.0
            || self.volatility.val() < 0.0
        {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        Ok(())
    }
}

/// Smooth `(1 - exp(-x)) / x` avoiding `0/0` as `x -> 0`.
#[inline]
fn one_minus_exp_over_x<T: Real>(x: T) -> T {
    if x.val().abs() < 1e-4 {
        let x2 = x * x;
        T::one() - x * 0.5 + x2 * (1.0 / 6.0) - (x2 * x) * (1.0 / 24.0) + (x2 * x2) * (1.0 / 120.0)
    } else {
        -(-x).exp_m1() / x
    }
}

/// Overflow-safe log convexity factor for a single overnight reset `[t1, t2]` paid at `te`:
/// `0.5 * vol^2 / a^3 * (1 - exp(-2 a t1)) * (exp(-a (t2 - t1)) - exp(-a (te - t1))) * (exp(-a (t2 - t1)) - 1)`.
#[inline]
fn hw_reset_log_convexity<T: Real>(a: T, vol: T, t1: f64, t2: f64, te: f64) -> T {
    if t1 <= 0.0 || te <= t2 || t2 <= t1 {
        return T::zero();
    }
    let dt = t2 - t1;
    let de = te - t1;
    let x1 = a * (2.0 * t1);
    let xd = a * dt;
    let xe = a * de;
    // Factor 1: (1 - exp(-2 a t1)) / a = 2 t1 * one_minus_exp_over_x(2 a t1)
    let f1 = one_minus_exp_over_x(x1) * (2.0 * t1);
    // Factor 2: (exp(-a dt) - exp(-a de)) / a = exp(-a dt) * (de - dt) * one_minus_exp_over_x(a (de - dt))
    let f2 = (-xd).exp() * one_minus_exp_over_x(xe - xd) * (de - dt);
    // Factor 3: (exp(-a dt) - 1) / a = -dt * one_minus_exp_over_x(a dt)
    let f3 = -one_minus_exp_over_x(xd) * dt;
    (vol * vol * 0.5) * f1 * f2 * f3
}

/// Katsumi–Takada `convAdj1(ts, te)` with smooth `a -> 0+` limit `0.5 * vol^2 * ts * (te - ts)^2`.
#[inline]
fn kt_conv_adj1<T: Real>(a: T, vol: T, ts: f64, te: f64) -> T {
    let delta = te - ts;
    if ts <= 0.0 || delta <= 0.0 {
        return T::zero();
    }
    let f_ts = one_minus_exp_over_x(a * (2.0 * ts)) * (2.0 * ts);
    let f_d = one_minus_exp_over_x(a * delta) * delta;
    (vol * vol * 0.25) * f_ts * f_d * f_d
}

/// Katsumi–Takada `convAdj2(ts, te)` with smooth `a -> 0+` limit `vol^2 * (te - ts)^3 / 6`.
#[inline]
fn kt_conv_adj2<T: Real>(a: T, vol: T, ts: f64, te: f64) -> T {
    let delta = te - ts;
    if delta <= 0.0 {
        return T::zero();
    }
    let x = a * delta;
    if x.val().abs() < 0.05 {
        let x2 = x * x;
        let x4 = x2 * x2;
        let series = T::from_f64(1.0 / 6.0) - x * 0.125 + x2 * (7.0 / 120.0)
            - (x2 * x) * (1.0 / 48.0)
            + x4 * (31.0 / 5040.0)
            - (x4 * x) * (1.0 / 640.0)
            + (x4 * x2) * (127.0 / 362_880.0)
            - (x4 * x2 * x) * (17.0 / 241_920.0);
        (vol * vol) * (delta * delta * delta) * series
    } else {
        let em1 = -(-x).exp_m1();
        let em2 = -(-x * 2.0).exp_m1();
        let bracket = T::from_f64(delta) - (em1 * em1) / a - em2 / (a * 2.0);
        (vol * vol * 0.5) * bracket / (a * a)
    }
}

fn arithmetic_coupon_index_rate<T: Real, C: YieldTermStructure<T> + ?Sized>(
    coupon: &OvernightCoupon,
    market: &IndexMarket<'_, C>,
    convexity: Option<KatsumiTakadaConvexity<T>>,
) -> Result<T, DatedSwapVariantError> {
    if coupon.index() != market.history.index() {
        return Err(RateIndexError::WrongHistory.into());
    }
    if let Some(c) = convexity {
        c.validate()?;
    }
    let resets = coupon.resets();
    let n = resets.len();
    let index = coupon.index();

    // Consume the historical prefix matching QuantLib's ArithmeticAveragedOvernightIndexedCouponPricer.
    let mut i = 0;
    let mut accumulated = T::zero();
    while i < n {
        let obs = resets[i].observation;
        if let Some(h) =
            index.historical_fixing(obs.fixing_date, market.as_of, market.policy, market.history)?
        {
            accumulated += T::from_f64(h * resets[i].weight);
            i += 1;
        } else {
            break;
        }
    }

    if i < n {
        let ref_date = market.forward.reference_date();
        let te_date = resets[n - 1].observation.maturity_date;
        let te = market
            .curve_clock
            .year_fraction(ref_date, te_date, None, None);
        if te_date < ref_date || !te.is_finite() || te < 0.0 {
            return Err(RateIndexError::InvalidProjection.into());
        }

        if let Some(kt) = convexity.filter(|c| c.telescopic_approximation) {
            let ts_date = resets[i].observation.value_date;
            let ts = market
                .curve_clock
                .year_fraction(ref_date, ts_date, None, None);
            if ts_date < ref_date || !ts.is_finite() || ts < 0.0 {
                return Err(RateIndexError::InvalidProjection.into());
            }
            let log_growth =
                forecast_log_growth(ts_date, te_date, market.forward, market.curve_clock)?;
            accumulated += log_growth
                - kt_conv_adj1(kt.mean_reversion, kt.volatility, ts, te)
                - kt_conv_adj2(kt.mean_reversion, kt.volatility, ts, te);
        } else {
            let mut last_rate: Option<(Date, T)> = None;
            while i < n {
                let r = &resets[i];
                let obs = r.observation;
                let f = if let Some(h) = index.historical_fixing(
                    obs.fixing_date,
                    market.as_of,
                    market.policy,
                    market.history,
                )? {
                    T::from_f64(h)
                } else if let Some((_, prev)) = last_rate.filter(|(d, _)| *d == obs.fixing_date) {
                    prev
                } else {
                    index.forecast_fixing(obs.fixing_date, market.forward, market.curve_clock)?
                };
                last_rate = Some((obs.fixing_date, f));

                if let Some(kt) = convexity {
                    let t1 = market
                        .curve_clock
                        .year_fraction(ref_date, obs.value_date, None, None);
                    let t2 =
                        market
                            .curve_clock
                            .year_fraction(ref_date, obs.maturity_date, None, None);
                    if obs.value_date < ref_date || !t1.is_finite() || !t2.is_finite() {
                        return Err(RateIndexError::InvalidProjection.into());
                    }
                    let log_adj =
                        hw_reset_log_convexity(kt.mean_reversion, kt.volatility, t1, t2, te);
                    let conv_adj = log_adj.exp();
                    accumulated += conv_adj.mul_add(f * r.weight, log_adj.exp_m1());
                } else {
                    accumulated += f * r.weight;
                }
                i += 1;
            }
        }
    }

    let rate = accumulated / coupon.accrual_fraction();
    rate.all_lanes_finite()
        .then_some(rate)
        .ok_or(DatedSwapVariantError::InvalidValue)
}

pub struct DatedArithmeticAverageOisTerms<'a> {
    pub side: SwapType,
    pub notional: f64,
    pub index: Arc<RateIndex>,
    pub fixed_tenor: Period,
    pub overnight_tenor: Period,
    pub fixed_clock: DayCounter,
    pub overnight_clock: DayCounter,
    pub fixed_payment: SwapPayment<'a>,
    pub overnight_payment: SwapPayment<'a>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedArithmeticAverageOisValue<T: Real = f64> {
    pub npv: T,
    pub fixed_leg_npv: T,
    pub overnight_leg_npv: T,
    pub fixed_annuity: T,
    pub overnight_annuity: T,
    pub fair_fixed_rate: Option<T>,
    pub fair_overnight_spread: Option<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedArithmeticAverageOis {
    side: SwapType,
    notional: f64,
    fixed: Vec<FixedCouponPeriod>,
    overnight: Vec<OvernightCoupon>,
    latest: Date,
}

impl DatedArithmeticAverageOis {
    pub fn from_schedules(
        fixed: &Schedule,
        overnight: &Schedule,
        terms: DatedArithmeticAverageOisTerms<'_>,
    ) -> Result<Self, DatedSwapVariantError> {
        if !terms.notional.is_finite() || terms.notional <= 0.0 || !terms.index.is_overnight() {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let fixed_flows =
            terms
                .fixed_payment
                .fixed_accruals(fixed, terms.fixed_tenor, &terms.fixed_clock)?;
        let on_refs = overnight.floating_coupon_reference_periods(
            terms.overnight_tenor,
            terms.overnight_payment.convention,
        )?;
        let convention = OvernightConvention {
            averaging: OvernightAveraging::Arithmetic,
            lookback_days: None,
            lockout_days: 0,
            observation_shift: false,
            daily_spread: false,
        };
        let mut latest = fixed_flows
            .iter()
            .map(|p| p.payment_date)
            .chain(fixed.dates().last().copied())
            .chain(overnight.dates().last().copied())
            .max()
            .ok_or(DatedSwapVariantError::InvalidTerms)?;

        let mut coupons = Vec::with_capacity(on_refs.len());
        for (w, reference) in overnight.dates().windows(2).zip(on_refs) {
            let pay = terms.overnight_payment.pay(w[1])?;
            let c = OvernightCoupon::resolve_with_periods(
                Arc::clone(&terms.index),
                w[0],
                w[1],
                pay,
                terms.overnight_clock.clone(),
                convention,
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
            latest,
        })
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn fixed_leg(&self) -> &[FixedCouponPeriod] {
        &self.fixed
    }
    pub fn overnight_leg(&self) -> &[OvernightCoupon] {
        &self.overnight
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price<T: Real, F: YieldTermStructure<T> + ?Sized, D: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        fixed_rate: T,
        gearing: T,
        spread: T,
        convexity: Option<KatsumiTakadaConvexity<T>>,
    ) -> Result<DatedArithmeticAverageOisValue<T>, DatedSwapVariantError> {
        if !dates.valid(market.as_of, discount.reference_date())
            || ![fixed_rate, gearing, spread]
                .iter()
                .all(|v| v.all_lanes_finite())
        {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        if let Some(c) = convexity {
            c.validate()?;
        }
        let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;
        let fixed_annuity = disc.fixed_annuity_on(
            self.fixed.iter().map(|p| (p.payment_date, p.fraction)),
            self.notional,
            dates,
        )?;
        let mut overnight_annuity = T::zero();
        let mut on_base = T::zero();
        for c in &self.overnight {
            if dates.entitled(c.payment_date())
                && c.ex_coupon_date().is_none_or(|d| d > dates.settlement)
            {
                let df = disc.at(c.payment_date())?;
                let pv01 = df * c.accrual_fraction() * self.notional;
                if gearing.val() != 0.0 || gearing.has_nonzero_derivative_lanes() {
                    let avg_rate = arithmetic_coupon_index_rate(c, market, convexity)?;
                    on_base += (gearing * avg_rate) * pv01;
                }
                overnight_annuity += pv01;
            }
        }
        let fixed_cash = fixed_annuity * fixed_rate;
        let overnight_cash = on_base + overnight_annuity * spread;
        let sign = if self.side == SwapType::Payer {
            1.0
        } else {
            -1.0
        };
        let npv = (overnight_cash - fixed_cash) * sign;
        let fair_fixed_rate = (fixed_annuity.val() > 0.0).then(|| overnight_cash / fixed_annuity);
        let fair_overnight_spread =
            (overnight_annuity.val() > 0.0).then(|| (fixed_cash - on_base) / overnight_annuity);

        if ![
            npv,
            fixed_cash,
            overnight_cash,
            fixed_annuity,
            overnight_annuity,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
            || fair_fixed_rate.is_some_and(|v| !v.all_lanes_finite())
            || fair_overnight_spread.is_some_and(|v| !v.all_lanes_finite())
        {
            return Err(DatedSwapVariantError::InvalidValue);
        }

        Ok(DatedArithmeticAverageOisValue {
            npv,
            fixed_leg_npv: fixed_cash * (-sign),
            overnight_leg_npv: overnight_cash * sign,
            fixed_annuity,
            overnight_annuity,
            fair_fixed_rate,
            fair_overnight_spread,
        })
    }
}

// ============================================================================
// 2. AverageBmaCoupon & DatedBmaSwap
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BmaReset {
    pub fixing_date: Date,
    pub active_start: Date,
    pub active_end: Date,
    pub days: i32,
    pub observation: IndexObservation,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AverageBmaCouponValue<T: Real = f64> {
    pub average_bma_rate: T,
    pub rate: T,
    pub amount: T,
}

/// Day-weighted weekly BMA / SIFMA municipal swap coupon (`ql/cashflows/averagebmacoupon.cpp`).
#[derive(Clone, Debug, PartialEq)]
pub struct AverageBmaCoupon {
    index: BmaIndex,
    start: Date,
    end: Date,
    payment: Date,
    ex_coupon: Option<Date>,
    coupon_dc: DayCounter,
    reference: (Date, Date),
    accrual: f64,
    total_days: i32,
    fixing_dates: Vec<Date>,
    resets: Vec<BmaReset>,
    latest_maturity: Date,
}

impl AverageBmaCoupon {
    pub fn resolve(
        index: BmaIndex,
        start: Date,
        end: Date,
        payment: Date,
        coupon_dc: DayCounter,
        reference: Option<(Date, Date)>,
    ) -> Result<Self, DatedSwapVariantError> {
        let reference = reference.unwrap_or((start, end));
        if start >= end || payment < end || reference.0 >= reference.1 {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let accrual = coupon_dc.year_fraction(start, end, Some(reference.0), Some(reference.1));
        if !accrual.is_finite() || accrual <= 0.0 {
            return Err(DatedSwapVariantError::InvalidTerms);
        }

        let cal = index.fixing_calendar();
        let fixing_lag =
            i32::try_from(index.fixing_days()).map_err(|_| DatedSwapVariantError::InvalidTerms)?;
        let mut fixing_start = cal.try_advance(
            start,
            Period::Days(-fixing_lag),
            BusinessDayConvention::Preceding,
            false,
        )?;
        let step_prev_valid = |mut d: Date| -> Result<Date, DatedSwapVariantError> {
            while !index.is_valid_fixing_date(d) {
                d = Date::from_days(d.days().checked_sub(1).ok_or(TimeError::OutOfRange)?);
                if d <= Date::MIN {
                    return Err(DatedSwapVariantError::InvalidTerms);
                }
            }
            Ok(d)
        };
        fixing_start = step_prev_valid(fixing_start)?;
        while index.value_date(fixing_start)? > start {
            let prev = Date::from_days(
                fixing_start
                    .days()
                    .checked_sub(1)
                    .ok_or(TimeError::OutOfRange)?,
            );
            fixing_start = step_prev_valid(prev)?;
        }

        let fixing_schedule = index.fixing_schedule(fixing_start, end)?;
        let fixing_dates = fixing_schedule.dates().to_vec();
        if fixing_dates.len() < 2
            || index.value_date(fixing_dates[0])? > start
            || index.value_date(*fixing_dates.last().unwrap())? < end
        {
            return Err(DatedSwapVariantError::InvalidTerms);
        }

        let mut d1 = start;
        let mut days = 0_i32;
        let mut resets = Vec::new();
        let mut latest_maturity = payment;
        for w in fixing_dates.windows(2) {
            let value_date = index.value_date(w[0])?;
            let next_value_date = index.value_date(w[1])?;
            if w[0] >= end || value_date >= end {
                break;
            }
            if w[1] < start || next_value_date <= start {
                continue;
            }
            let d2 = next_value_date.min(end);
            let span_days = d2.days() - d1.days();
            if span_days <= 0 {
                return Err(DatedSwapVariantError::InvalidTerms);
            }
            let obs = index.resolve(w[0])?;
            latest_maturity = latest_maturity.max(obs.maturity_date);
            resets.push(BmaReset {
                fixing_date: w[0],
                active_start: d1,
                active_end: d2,
                days: span_days,
                observation: obs,
            });
            days += span_days;
            d1 = d2;
        }
        let expected_days = end.days() - start.days();
        if days != expected_days || resets.is_empty() {
            return Err(DatedSwapVariantError::InvalidTerms);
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
            total_days: expected_days,
            fixing_dates,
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

    pub fn index(&self) -> &BmaIndex {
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
    pub fn fixing_dates(&self) -> &[Date] {
        &self.fixing_dates
    }
    pub fn resets(&self) -> &[BmaReset] {
        &self.resets
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest_maturity
    }

    pub fn average_rate<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, C>,
    ) -> Result<T, DatedSwapVariantError> {
        if self.index.as_rate_index() != market.history.index() {
            return Err(RateIndexError::WrongHistory.into());
        }
        let mut weighted_sum = T::zero();
        for r in &self.resets {
            let f = self.index.fixing(
                r.fixing_date,
                market.as_of,
                market.policy,
                market.history,
                market.forward,
                market.curve_clock,
            )?;
            weighted_sum += f * (r.days as f64);
        }
        let avg = weighted_sum / (self.total_days as f64);
        avg.all_lanes_finite()
            .then_some(avg)
            .ok_or(DatedSwapVariantError::InvalidValue)
    }

    pub fn value<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<AverageBmaCouponValue<T>, DatedSwapVariantError> {
        if !notional.is_finite()
            || notional < 0.0
            || !gearing.all_lanes_finite()
            || !spread.all_lanes_finite()
            || gearing.val() == 0.0
        {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let average_bma_rate = self.average_rate(market)?;
        let rate = gearing.mul_add(average_bma_rate, spread);
        let amount = rate * self.accrual * notional;
        if !rate.all_lanes_finite() || !amount.all_lanes_finite() {
            return Err(DatedSwapVariantError::InvalidValue);
        }
        Ok(AverageBmaCouponValue {
            average_bma_rate,
            rate,
            amount,
        })
    }

    pub fn accrued_amount<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        date: Date,
        market: &IndexMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<T, DatedSwapVariantError> {
        if date <= self.start || date > self.payment {
            return Ok(T::zero());
        }
        let yf = |a, b| {
            self.coupon_dc
                .year_fraction(a, b, Some(self.reference.0), Some(self.reference.1))
        };
        let fraction = if self.ex_coupon.is_some_and(|ex| ex <= date) {
            if date >= self.end {
                0.0
            } else {
                -yf(date, self.end)
            }
        } else {
            yf(self.start, date.min(self.end))
        };
        if !fraction.is_finite() {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        if fraction == 0.0 {
            return Ok(T::zero());
        }
        let val = self.value(market, notional, gearing, spread)?;
        let out = val.rate * fraction * notional;
        out.all_lanes_finite()
            .then_some(out)
            .ok_or(DatedSwapVariantError::InvalidValue)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum BmaFundingCoupon {
    Ibor(IborCoupon),
    Overnight(OvernightCoupon),
}

impl BmaFundingCoupon {
    pub fn payment_date(&self) -> Date {
        match self {
            Self::Ibor(c) => c.payment_date(),
            Self::Overnight(c) => c.payment_date(),
        }
    }
    pub fn ex_coupon_date(&self) -> Option<Date> {
        match self {
            Self::Ibor(c) => c.ex_coupon_date(),
            Self::Overnight(c) => c.ex_coupon_date(),
        }
    }
    pub fn accrual_fraction(&self) -> f64 {
        match self {
            Self::Ibor(c) => c.accrual_fraction(),
            Self::Overnight(c) => c.accrual_fraction(),
        }
    }
}

pub struct DatedBmaSwapTerms<'a> {
    /// `Payer` pays the BMA leg and receives the IBOR/Overnight funding leg (`QuantLib::BMASwap`).
    pub side: SwapType,
    pub notional: f64,
    pub bma_index: BmaIndex,
    pub funding_index: Arc<RateIndex>,
    pub bma_tenor: Period,
    pub funding_tenor: Period,
    pub bma_clock: DayCounter,
    pub funding_clock: DayCounter,
    pub bma_payment: SwapPayment<'a>,
    pub funding_payment: SwapPayment<'a>,
    pub ibor_convention: IborCouponConvention,
    pub overnight_convention: OvernightConvention,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedBmaSwapValue<T: Real = f64> {
    pub npv: T,
    pub bma_leg_npv: T,
    pub funding_leg_npv: T,
    pub bma_annuity: T,
    pub funding_annuity: T,
    /// Par `bma_gearing` on the BMA leg (holding `bma_spread` and funding leg fixed).
    pub fair_bma_fraction: Option<T>,
    /// Par `bma_spread` on the BMA leg (holding `bma_gearing` and funding leg fixed).
    pub fair_bma_spread: Option<T>,
    /// Par `funding_gearing` on the IBOR/Overnight leg (`QuantLib::BMASwap::fairLiborFraction`).
    pub fair_funding_fraction: Option<T>,
    /// Par external `funding_spread` on the IBOR/Overnight leg (`QuantLib::BMASwap::fairLiborSpread`).
    pub fair_funding_spread: Option<T>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedBmaSwap {
    side: SwapType,
    notional: f64,
    bma_leg: Vec<AverageBmaCoupon>,
    funding_leg: Vec<BmaFundingCoupon>,
    daily_funding_spread: bool,
    latest: Date,
}

impl DatedBmaSwap {
    pub fn from_schedules(
        bma_schedule: &Schedule,
        funding_schedule: &Schedule,
        terms: DatedBmaSwapTerms<'_>,
    ) -> Result<Self, DatedSwapVariantError> {
        if !terms.notional.is_finite() || terms.notional <= 0.0 {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let bma_refs = bma_schedule
            .floating_coupon_reference_periods(terms.bma_tenor, terms.bma_payment.convention)?;
        let fund_refs = funding_schedule.floating_coupon_reference_periods(
            terms.funding_tenor,
            terms.funding_payment.convention,
        )?;
        let mut latest = bma_schedule
            .dates()
            .last()
            .copied()
            .into_iter()
            .chain(funding_schedule.dates().last().copied())
            .max()
            .ok_or(DatedSwapVariantError::InvalidTerms)?;

        let mut bma_leg = Vec::with_capacity(bma_refs.len());
        for (w, rr) in bma_schedule.dates().windows(2).zip(bma_refs) {
            let pay = terms.bma_payment.pay(w[1])?;
            let c = AverageBmaCoupon::resolve(
                terms.bma_index.clone(),
                w[0],
                w[1],
                pay,
                terms.bma_clock.clone(),
                Some(rr),
            )?;
            latest = latest.max(pay).max(c.latest_relevant_date());
            bma_leg.push(c);
        }

        let is_on = terms.funding_index.is_overnight();
        let mut funding_leg = Vec::with_capacity(fund_refs.len());
        for (w, rr) in funding_schedule.dates().windows(2).zip(fund_refs) {
            let pay = terms.funding_payment.pay(w[1])?;
            if is_on {
                let c = OvernightCoupon::resolve_with_periods(
                    Arc::clone(&terms.funding_index),
                    w[0],
                    w[1],
                    pay,
                    terms.funding_clock.clone(),
                    terms.overnight_convention,
                    Some(rr),
                    None,
                )?;
                latest = latest.max(pay).max(c.latest_observation_maturity());
                funding_leg.push(BmaFundingCoupon::Overnight(c));
            } else {
                let c = IborCoupon::resolve(
                    Arc::clone(&terms.funding_index),
                    w[0],
                    w[1],
                    pay,
                    terms.funding_clock.clone(),
                    Some(rr),
                    terms.ibor_convention,
                )?;
                latest = latest.max(pay).max(c.fixing_end_date());
                funding_leg.push(BmaFundingCoupon::Ibor(c));
            }
        }

        Ok(Self {
            side: terms.side,
            notional: terms.notional,
            bma_leg,
            funding_leg,
            daily_funding_spread: is_on && terms.overnight_convention.daily_spread,
            latest,
        })
    }

    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn notional(&self) -> f64 {
        self.notional
    }
    pub fn bma_leg(&self) -> &[AverageBmaCoupon] {
        &self.bma_leg
    }
    pub fn funding_leg(&self) -> &[BmaFundingCoupon] {
        &self.funding_leg
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }

    /// Standard `QuantLib::BMASwap` valuation (`bma_gearing = 1`, `bma_spread = 0`,
    /// funding leg paying `funding_gearing * rate + funding_spread`).
    #[allow(clippy::too_many_arguments)]
    pub fn price<
        T: Real,
        FB: YieldTermStructure<T> + ?Sized,
        FF: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        bma_market: &IndexMarket<'_, FB>,
        funding_market: &IndexMarket<'_, FF>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        funding_gearing: T,
        funding_spread: T,
    ) -> Result<DatedBmaSwapValue<T>, DatedSwapVariantError> {
        self.price_full(
            bma_market,
            funding_market,
            discount,
            discount_clock,
            dates,
            T::one(),
            T::zero(),
            funding_gearing,
            funding_spread,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn price_full<
        T: Real,
        FB: YieldTermStructure<T> + ?Sized,
        FF: YieldTermStructure<T> + ?Sized,
        D: YieldTermStructure<T> + ?Sized,
    >(
        &self,
        bma_market: &IndexMarket<'_, FB>,
        funding_market: &IndexMarket<'_, FF>,
        discount: &D,
        discount_clock: &DayCounter,
        dates: SwapValuationDates,
        bma_gearing: T,
        bma_spread: T,
        funding_gearing: T,
        funding_spread: T,
    ) -> Result<DatedBmaSwapValue<T>, DatedSwapVariantError> {
        if !dates.valid(bma_market.as_of, discount.reference_date())
            || !dates.valid(funding_market.as_of, discount.reference_date())
            || ![bma_gearing, bma_spread, funding_gearing, funding_spread]
                .iter()
                .all(|v| v.all_lanes_finite())
        {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let disc = CashflowDiscount::new(discount, discount_clock, dates.npv_date)?;

        let mut bma_annuity = T::zero();
        let mut bma_pure = T::zero();
        let mut bma_evaluated = false;
        for c in &self.bma_leg {
            if dates.entitled(c.payment_date())
                && c.ex_coupon_date().is_none_or(|d| d > dates.settlement)
            {
                let df = disc.at(c.payment_date())?;
                let pv01 = df * c.accrual_fraction() * self.notional;
                bma_annuity += pv01;
                let avg = c.average_rate(bma_market)?;
                bma_pure += avg * pv01;
                bma_evaluated = true;
            }
        }
        let bma_cash = bma_gearing * bma_pure + bma_spread * bma_annuity;

        let mut funding_annuity = T::zero();
        let mut funding_pure = T::zero();
        let mut funding_cash = T::zero();
        for c in &self.funding_leg {
            if dates.entitled(c.payment_date())
                && c.ex_coupon_date().is_none_or(|d| d > dates.settlement)
            {
                let df = disc.at(c.payment_date())?;
                let pv01 = df * c.accrual_fraction() * self.notional;
                funding_annuity += pv01;
                match c {
                    BmaFundingCoupon::Ibor(ic) => {
                        let (_, adjusted) = ic.fixings(funding_market, || None)?;
                        funding_pure += adjusted * pv01;
                        funding_cash += funding_gearing.mul_add(adjusted, funding_spread) * pv01;
                    }
                    BmaFundingCoupon::Overnight(oc) => {
                        let val = oc.value(
                            funding_market,
                            self.notional,
                            funding_gearing,
                            funding_spread,
                        )?;
                        funding_cash += val.amount * df;
                        if !self.daily_funding_spread {
                            funding_pure += val.effective_index_rate * pv01;
                        }
                    }
                }
            }
        }

        // In QuantLib::BMASwap, Payer pays BMA (-1) and receives funding (+1).
        let sign = if self.side == SwapType::Payer {
            1.0
        } else {
            -1.0
        };
        let bma_leg_npv = bma_cash * (-sign);
        let funding_leg_npv = funding_cash * sign;
        let npv = (funding_cash - bma_cash) * sign;

        let fair_bma_fraction = (bma_evaluated && bma_pure.val() != 0.0)
            .then(|| (funding_cash - bma_spread * bma_annuity) / bma_pure);
        let fair_bma_spread = (bma_annuity.val() > 0.0)
            .then(|| (funding_cash - bma_gearing * bma_pure) / bma_annuity);
        let fair_funding_fraction = (!self.daily_funding_spread && funding_pure.val() != 0.0)
            .then(|| (bma_cash - funding_spread * funding_annuity) / funding_pure);
        let fair_funding_spread = (!self.daily_funding_spread && funding_annuity.val() > 0.0)
            .then(|| (bma_cash - funding_gearing * funding_pure) / funding_annuity);

        if ![
            npv,
            bma_leg_npv,
            funding_leg_npv,
            bma_annuity,
            funding_annuity,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
            || fair_bma_fraction.is_some_and(|v| !v.all_lanes_finite())
            || fair_bma_spread.is_some_and(|v| !v.all_lanes_finite())
            || fair_funding_fraction.is_some_and(|v| !v.all_lanes_finite())
            || fair_funding_spread.is_some_and(|v| !v.all_lanes_finite())
        {
            return Err(DatedSwapVariantError::InvalidValue);
        }

        Ok(DatedBmaSwapValue {
            npv,
            bma_leg_npv,
            funding_leg_npv,
            bma_annuity,
            funding_annuity,
            fair_bma_fraction,
            fair_bma_spread,
            fair_funding_fraction,
            fair_funding_spread,
        })
    }
}
