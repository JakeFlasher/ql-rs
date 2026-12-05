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
    BmaIndex, CashflowDiscount, FixedCouponPeriod, FixingPolicy, FlatForwardCurve, FrozenDiscount,
    IndexFixings, IndexObservation, RateIndex, RateIndexError, YieldTermStructure,
    forecast_log_growth,
};
use ql_time::{BusinessDayConvention, Date, DayCounter, Period, Schedule, TimeError, Weekday};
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
    // Factor 1: (1 - exp(-2 a t1)) / a = 2 t1 * decay_ratio(2 a t1)
    let f1 = ql_math::ou_moments::decay_ratio(x1) * (2.0 * t1);
    // Factor 2: (exp(-a dt) - exp(-a de)) / a = exp(-a dt) * (de - dt) * decay_ratio(a (de - dt))
    let f2 = (-xd).exp() * ql_math::ou_moments::decay_ratio(xe - xd) * (de - dt);
    // Factor 3: (exp(-a dt) - 1) / a = -dt * decay_ratio(a dt)
    let f3 = -ql_math::ou_moments::decay_ratio(xd) * dt;
    (vol * vol * 0.5) * f1 * f2 * f3
}

/// Katsumi–Takada `convAdj1(ts, te)` with smooth `a -> 0+` limit `0.5 * vol^2 * ts * (te - ts)^2`.
#[inline]
fn kt_conv_adj1<T: Real>(a: T, vol: T, ts: f64, te: f64) -> T {
    let delta = te - ts;
    if ts <= 0.0 || delta <= 0.0 {
        return T::zero();
    }
    let f_ts = ql_math::ou_moments::decay_ratio(a * (2.0 * ts)) * (2.0 * ts);
    let f_d = ql_math::ou_moments::decay_ratio(a * delta) * delta;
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
        ql_ad::TapeScope::rollback_on_err(|| {
            self.price_inner(
                market,
                discount,
                discount_clock,
                dates,
                fixed_rate,
                gearing,
                spread,
                convexity,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn price_inner<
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

/// Single-curve calibration helper wrapping [`DatedArithmeticAverageOis`] with optional
/// [`KatsumiTakadaConvexity`] and optional exogenous collateral discount curve.
#[derive(Clone)]
pub struct DatedArithmeticOisRateHelper {
    swap: DatedArithmeticAverageOis,
    as_of: Date,
    history: IndexFixings,
    policy: FixingPolicy,
    projection_clock: DayCounter,
    spread: f64,
    convexity: Option<KatsumiTakadaConvexity<f64>>,
    quote: f64,
    discount: Option<(Arc<dyn YieldTermStructure<f64>>, DayCounter)>,
}

impl DatedArithmeticOisRateHelper {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        swap: DatedArithmeticAverageOis,
        as_of: Date,
        history: IndexFixings,
        policy: FixingPolicy,
        projection_clock: DayCounter,
        spread: f64,
        convexity: Option<KatsumiTakadaConvexity<f64>>,
        quote: f64,
    ) -> Result<Self, DatedSwapVariantError> {
        if !spread.is_finite() || !quote.is_finite() {
            return Err(DatedSwapVariantError::InvalidValue);
        }
        if let Some(c) = convexity {
            c.validate()?;
        }
        if swap.overnight_leg().is_empty()
            || swap.overnight_leg()[0].index() != history.index()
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
            spread,
            convexity,
            quote,
            discount: None,
        })
    }

    /// Discount cashflows on an exogenous curve and clock instead of the trial curve.
    pub fn with_discount_curve(
        mut self,
        curve: Arc<dyn YieldTermStructure<f64>>,
        clock: DayCounter,
    ) -> Result<Self, DatedSwapVariantError> {
        if !self
            .swap
            .fixed
            .iter()
            .any(|p| p.payment_date > curve.reference_date())
        {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        self.discount = Some((curve, clock));
        Ok(self)
    }

    pub fn with_convexity(
        mut self,
        convexity: Option<KatsumiTakadaConvexity<f64>>,
    ) -> Result<Self, DatedSwapVariantError> {
        if let Some(c) = convexity {
            c.validate()?;
        }
        self.convexity = convexity;
        Ok(self)
    }

    pub fn with_quote(mut self, quote: f64) -> Result<Self, DatedSwapVariantError> {
        if !quote.is_finite() {
            return Err(DatedSwapVariantError::InvalidValue);
        }
        self.quote = quote;
        Ok(self)
    }

    pub fn swap(&self) -> &DatedArithmeticAverageOis {
        &self.swap
    }

    pub fn as_of(&self) -> Date {
        self.as_of
    }

    pub fn quote(&self) -> f64 {
        self.quote
    }

    pub fn latest_relevant_date(&self) -> Date {
        self.swap.latest_relevant_date()
    }

    pub fn implied_quote<T: Real>(
        &self,
        trial: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let market = IndexMarket {
                as_of: self.as_of,
                history: &self.history,
                policy: self.policy,
                forward: trial,
                curve_clock: &self.projection_clock,
            };
            let external;
            let (discount, dc): (&dyn YieldTermStructure<T>, &DayCounter) = match &self.discount {
                Some((curve, clock)) => {
                    external = FrozenDiscount(curve.as_ref());
                    (&external, clock)
                }
                None => (trial, &self.projection_clock),
            };
            let settlement = self.as_of.max(discount.reference_date());
            let npv_date = self
                .swap
                .fixed
                .iter()
                .map(|p| p.payment_date)
                .find(|&pay| pay > settlement)
                .ok_or(DatedSwapVariantError::InvalidTerms)?;
            let kt = self.convexity.map(|c| KatsumiTakadaConvexity {
                mean_reversion: T::from_f64(c.mean_reversion),
                volatility: T::from_f64(c.volatility),
                telescopic_approximation: c.telescopic_approximation,
            });
            self.swap
                .price(
                    &market,
                    discount,
                    dc,
                    SwapValuationDates {
                        npv_date,
                        ..SwapValuationDates::at(settlement)
                    },
                    T::zero(),
                    T::one(),
                    T::from_f64(self.spread),
                    kt,
                )?
                .fair_fixed_rate
                .ok_or(DatedSwapVariantError::InvalidTerms)
        })
    }

    pub fn residual<T: Real>(
        &self,
        curve: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let x = self.implied_quote(curve)? - self.quote;
            x.all_lanes_finite()
                .then_some(x)
                .ok_or(DatedSwapVariantError::InvalidValue)
        })
    }
}

crate::dated_swap_helper::impl_single_curve_helper!(
    DatedArithmeticOisRateHelper,
    clock: projection_clock,
    pillar: |s| s.latest_relevant_date()
);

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
        ql_ad::TapeScope::rollback_on_err(|| {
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
        })
    }

    pub fn value<T: Real, C: YieldTermStructure<T> + ?Sized>(
        &self,
        market: &IndexMarket<'_, C>,
        notional: f64,
        gearing: T,
        spread: T,
    ) -> Result<AverageBmaCouponValue<T>, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            if !notional.is_finite()
                || notional < 0.0
                || !gearing.all_lanes_finite()
                || !spread.all_lanes_finite()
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
        ql_ad::TapeScope::rollback_on_err(|| {
            let Some(fraction) = crate::dated_swap_helper::ex_coupon_accrual_fraction(
                date,
                self.start,
                self.end,
                self.payment,
                self.ex_coupon,
                &self.coupon_dc,
                self.reference,
            )
            .map_err(|()| DatedSwapVariantError::InvalidTerms)?
            else {
                return Ok(T::zero());
            };
            let val = self.value(market, notional, gearing, spread)?;
            let out = val.rate * fraction * notional;
            out.all_lanes_finite()
                .then_some(out)
                .ok_or(DatedSwapVariantError::InvalidValue)
        })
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
        ql_ad::TapeScope::rollback_on_err(|| {
            self.price_full_inner(
                bma_market,
                funding_market,
                discount,
                discount_clock,
                dates,
                bma_gearing,
                bma_spread,
                funding_gearing,
                funding_spread,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn price_full_inner<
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

/// Terminal pillar convention for calibrating a BMA/SIFMA projection curve from
/// [`DatedBmaSwapRateHelper`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BmaPillarConvention {
    /// Source-compatible `QuantLib::BMASwapRateHelper` pillar: value date of the first
    /// Wednesday strictly after the adjusted swap maturity date.
    #[default]
    LatestRelevantDate,
    /// Deposit maturity date of the last unfixed (forecast) weekly BMA observation on
    /// an entitled coupon.
    LastActiveObservationMaturity,
}

/// Single-curve calibration helper binding a resolved [`DatedBmaSwap`] to an observed
/// funding-fraction quote `q` (`bma_gearing = 1, bma_spread = 0, funding_spread = 0`).
///
/// Unless overridden via [`Self::with_discount_curve`], discounting uses the funding
/// projection curve and clock, matching `QuantLib::BMASwapRateHelper`.
#[derive(Clone)]
pub struct DatedBmaSwapRateHelper {
    swap: DatedBmaSwap,
    as_of: Date,
    bma_history: IndexFixings,
    bma_policy: FixingPolicy,
    bma_projection_clock: DayCounter,
    funding_history: IndexFixings,
    funding_policy: FixingPolicy,
    funding_forward: Arc<dyn YieldTermStructure<f64>>,
    funding_clock: DayCounter,
    discount: Option<(Arc<dyn YieldTermStructure<f64>>, DayCounter)>,
    pillar_convention: BmaPillarConvention,
    pillar_date: Date,
    quote: f64,
}

impl DatedBmaSwapRateHelper {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        swap: DatedBmaSwap,
        as_of: Date,
        bma_history: IndexFixings,
        bma_policy: FixingPolicy,
        bma_projection_clock: DayCounter,
        funding_history: IndexFixings,
        funding_policy: FixingPolicy,
        funding_forward: Arc<dyn YieldTermStructure<f64>>,
        funding_clock: DayCounter,
        pillar_convention: BmaPillarConvention,
        quote: f64,
    ) -> Result<Self, DatedSwapVariantError> {
        let mut helper = Self {
            swap,
            as_of,
            bma_history,
            bma_policy,
            bma_projection_clock,
            funding_history,
            funding_policy,
            funding_forward,
            funding_clock,
            discount: None,
            pillar_convention,
            pillar_date: as_of,
            quote,
        };
        helper.validate_and_resolve_pillar()?;
        Ok(helper)
    }

    /// Discount cashflows on an independent collateral/discount curve instead of the
    /// funding projection curve.
    pub fn with_discount_curve(
        mut self,
        curve: Arc<dyn YieldTermStructure<f64>>,
        clock: DayCounter,
    ) -> Result<Self, DatedSwapVariantError> {
        self.discount = Some((curve, clock));
        self.validate_and_resolve_pillar()?;
        Ok(self)
    }

    /// Select an explicit [`BmaPillarConvention`] and recompute the pillar date.
    pub fn with_pillar_convention(
        mut self,
        convention: BmaPillarConvention,
    ) -> Result<Self, DatedSwapVariantError> {
        self.pillar_convention = convention;
        self.validate_and_resolve_pillar()?;
        Ok(self)
    }

    /// Return a copy bound to a new finite funding-fraction `quote`.
    pub fn with_quote(mut self, quote: f64) -> Result<Self, DatedSwapVariantError> {
        if !quote.is_finite() {
            return Err(DatedSwapVariantError::InvalidValue);
        }
        self.quote = quote;
        Ok(self)
    }

    fn discount_curve_and_clock(&self) -> (&dyn YieldTermStructure<f64>, &DayCounter) {
        match &self.discount {
            Some((curve, clock)) => (curve.as_ref(), clock),
            None => (self.funding_forward.as_ref(), &self.funding_clock),
        }
    }

    fn validate_and_resolve_pillar(&mut self) -> Result<(), DatedSwapVariantError> {
        if !self.quote.is_finite() {
            return Err(DatedSwapVariantError::InvalidValue);
        }
        if self.swap.daily_funding_spread
            || self.swap.bma_leg.is_empty()
            || self.swap.funding_leg.is_empty()
        {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        let bma_index = self.swap.bma_leg[0].index();
        if bma_index.as_rate_index() != self.bma_history.index() {
            return Err(RateIndexError::WrongHistory.into());
        }
        let funding_index = match &self.swap.funding_leg[0] {
            BmaFundingCoupon::Ibor(ic) => ic.index(),
            BmaFundingCoupon::Overnight(oc) => oc.index(),
        };
        if funding_index != self.funding_history.index() {
            return Err(RateIndexError::WrongHistory.into());
        }

        let (disc_curve, disc_clock) = self.discount_curve_and_clock();
        let settlement = self.as_of.max(disc_curve.reference_date());
        let dates = SwapValuationDates::at(settlement);

        let mut min_active_value: Option<Date> = None;
        let mut last_active_maturity: Option<Date> = None;
        for coupon in &self.swap.bma_leg {
            if dates.entitled(coupon.payment_date())
                && coupon
                    .ex_coupon_date()
                    .is_none_or(|ex| ex > dates.settlement)
            {
                for r in coupon.resets() {
                    if coupon
                        .index()
                        .historical_fixing(
                            r.fixing_date,
                            self.as_of,
                            self.bma_policy,
                            &self.bma_history,
                        )?
                        .is_none()
                    {
                        min_active_value =
                            Some(min_active_value.map_or(r.observation.value_date, |prev| {
                                prev.min(r.observation.value_date)
                            }));
                        last_active_maturity = Some(
                            last_active_maturity.map_or(r.observation.maturity_date, |prev| {
                                prev.max(r.observation.maturity_date)
                            }),
                        );
                    }
                }
            }
        }
        let last_active = last_active_maturity.ok_or(DatedSwapVariantError::InvalidTerms)?;
        let first_active_value = min_active_value.ok_or(DatedSwapVariantError::InvalidTerms)?;

        // Verify that the funding leg and discounting produce a well-defined, non-zero
        // funding denominator at settlement.
        let probe_bma = FlatForwardCurve::with_day_counter(
            first_active_value.min(self.as_of),
            0.02,
            self.bma_projection_clock.clone(),
        );
        let probe_bma_mkt = IndexMarket {
            as_of: self.as_of,
            history: &self.bma_history,
            policy: self.bma_policy,
            forward: &probe_bma,
            curve_clock: &self.bma_projection_clock,
        };
        let funding_mkt = IndexMarket {
            as_of: self.as_of,
            history: &self.funding_history,
            policy: self.funding_policy,
            forward: self.funding_forward.as_ref(),
            curve_clock: &self.funding_clock,
        };
        let probe_val = self.swap.price(
            &probe_bma_mkt,
            &funding_mkt,
            disc_curve,
            disc_clock,
            dates,
            1.0,
            0.0,
        )?;
        if probe_val
            .fair_funding_fraction
            .is_none_or(|f| !f.is_finite())
        {
            return Err(DatedSwapVariantError::InvalidTerms);
        }

        let pillar_date = match self.pillar_convention {
            BmaPillarConvention::LastActiveObservationMaturity => last_active,
            BmaPillarConvention::LatestRelevantDate => {
                let swap_maturity = self
                    .swap
                    .bma_leg
                    .iter()
                    .map(|c| c.payment_date())
                    .chain(self.swap.funding_leg.iter().map(|c| c.payment_date()))
                    .max()
                    .ok_or(DatedSwapVariantError::InvalidTerms)?;
                let cal = bma_index.fixing_calendar();
                let d = cal.try_adjust(swap_maturity, BusinessDayConvention::Following)?;
                let add_days = match d.weekday() {
                    Weekday::Sunday => 3,
                    Weekday::Monday => 2,
                    Weekday::Tuesday => 1,
                    Weekday::Wednesday => 7,
                    Weekday::Thursday => 6,
                    Weekday::Friday => 5,
                    Weekday::Saturday => 4,
                };
                let next_wed = Date::from_days(
                    d.days()
                        .checked_add(add_days)
                        .ok_or(TimeError::OutOfRange)?,
                );
                let next_fixing = cal.try_adjust(next_wed, BusinessDayConvention::Following)?;
                bma_index.value_date(next_fixing)?.max(last_active)
            }
        };
        if pillar_date <= self.as_of {
            return Err(DatedSwapVariantError::InvalidTerms);
        }
        self.pillar_date = pillar_date;
        Ok(())
    }

    pub fn swap(&self) -> &DatedBmaSwap {
        &self.swap
    }

    pub fn as_of(&self) -> Date {
        self.as_of
    }

    pub fn quote(&self) -> f64 {
        self.quote
    }

    pub fn pillar_convention(&self) -> BmaPillarConvention {
        self.pillar_convention
    }

    pub fn pillar_date(&self) -> Date {
        self.pillar_date
    }

    pub fn latest_relevant_date(&self) -> Date {
        self.pillar_date
    }

    /// Price the bound [`DatedBmaSwap`] on `bma_forward` under this helper's frozen
    /// funding projection and collateral/discount curves.
    pub fn price_swap<T: Real>(
        &self,
        bma_forward: &(impl YieldTermStructure<T> + ?Sized),
        funding_gearing: T,
        funding_spread: T,
    ) -> Result<DatedBmaSwapValue<T>, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let (disc_ref_curve, disc_clock) = self.discount_curve_and_clock();
            let settlement = self.as_of.max(disc_ref_curve.reference_date());
            let frozen_funding = FrozenDiscount(self.funding_forward.as_ref());
            let frozen_disc = FrozenDiscount(disc_ref_curve);
            let bma_market = IndexMarket {
                as_of: self.as_of,
                history: &self.bma_history,
                policy: self.bma_policy,
                forward: bma_forward,
                curve_clock: &self.bma_projection_clock,
            };
            let funding_market = IndexMarket {
                as_of: self.as_of,
                history: &self.funding_history,
                policy: self.funding_policy,
                forward: &frozen_funding,
                curve_clock: &self.funding_clock,
            };
            self.swap.price(
                &bma_market,
                &funding_market,
                &frozen_disc,
                disc_clock,
                SwapValuationDates::at(settlement),
                funding_gearing,
                funding_spread,
            )
        })
    }

    pub fn implied_quote<T: Real>(
        &self,
        trial: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let val = self.price_swap(trial, T::one(), T::zero())?;
            let fair = val
                .fair_funding_fraction
                .ok_or(DatedSwapVariantError::InvalidTerms)?;
            fair.all_lanes_finite()
                .then_some(fair)
                .ok_or(DatedSwapVariantError::InvalidValue)
        })
    }

    pub fn residual<T: Real>(
        &self,
        trial: &impl YieldTermStructure<T>,
    ) -> Result<T, DatedSwapVariantError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let diff = self.implied_quote(trial)? - self.quote;
            diff.all_lanes_finite()
                .then_some(diff)
                .ok_or(DatedSwapVariantError::InvalidValue)
        })
    }
}

crate::dated_swap_helper::impl_single_curve_helper!(
    DatedBmaSwapRateHelper,
    clock: bma_projection_clock,
    pillar: |s| s.pillar_date
);
