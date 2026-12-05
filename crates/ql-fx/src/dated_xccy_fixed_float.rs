//! Constant-notional cross-currency fixed-vs-floating swap and CSA discount-curve helper
//! (`ql/instruments/constnotionalcrosscurrencyfixedvsfloatingswap.cpp`,
//! `ql/experimental/termstructures/crosscurrencyratehelpers.cpp`).

use crate::dated_xccy::coupon::{Coupon, LegValue};
use crate::dated_xccy::positive;
use crate::{
    DatedXccyError, DatedXccyMarket, FxPair, XccyBasisError, XccyCouponConvention, XccyLeg,
    XccyProjection, XccyQuoteSchedule,
};
use ql_ad::{Dual, Dual2, Real};
use ql_curves::{
    CashflowDiscount, DiscountCurve, FixedCouponPeriod, FrozenDiscount, RateIndex,
    SingleCurveHelper, SingleCurveJet2Evaluator, SwapPayment, SwapValuationDates,
    YieldTermStructure,
};
use ql_instruments::{IborCouponConvention, IndexMarket, SwapType};
use ql_time::{Date, DayCounter, Frequency, Period, Schedule};
use std::{any::Any, sync::Arc};

pub struct DatedFixedXccyLegTerms<'a> {
    pub notional: f64,
    pub tenor: Period,
    pub accrual_clock: DayCounter,
    pub coupon_payment: SwapPayment<'a>,
    pub principal_payment: SwapPayment<'a>,
}

pub struct DatedFloatXccyLegTerms<'a, C = IborCouponConvention> {
    pub notional: f64,
    pub index: Arc<RateIndex>,
    pub tenor: Period,
    pub accrual_clock: DayCounter,
    pub coupon_convention: C,
    pub coupon_payment: SwapPayment<'a>,
    pub principal_payment: SwapPayment<'a>,
    pub gearing: f64,
}

pub struct DatedFixedVsFloatXccyTerms<'a, C = IborCouponConvention> {
    pub pair: FxPair,
    /// `Payer` pays the fixed leg and receives the floating leg; `Receiver` receives
    /// the fixed leg and pays the floating leg (`QuantLib::ConstNotionalCrossCurrencyFixedVsFloatingSwap`).
    pub side: SwapType,
    /// Currency leg (`Base` or `Quote` of `pair`) on which the fixed leg is denominated;
    /// the floating leg is denominated in the opposite currency of `pair`.
    pub fixed_leg: XccyLeg,
    pub fixed: DatedFixedXccyLegTerms<'a>,
    pub floating: DatedFloatXccyLegTerms<'a, C>,
}

/// Market inputs for valuing a [`DatedFixedVsFloatXccySwap`]. Only the floating leg
/// requires an [`IndexMarket`]; both CSA discount curves reflect the common collateral.
pub struct DatedFixedVsFloatXccyMarket<'a, T: Real = f64> {
    pub float_rates: IndexMarket<'a, dyn YieldTermStructure<T> + 'a>,
    pub base_discount: &'a dyn YieldTermStructure<T>,
    pub base_discount_clock: &'a DayCounter,
    pub quote_discount: &'a dyn YieldTermStructure<T>,
    pub quote_discount_clock: &'a DayCounter,
    /// Quote currency per unit of base currency, delivered on `spot_date`.
    pub spot: T,
    pub spot_date: Date,
}

impl<'a, T: Real> DatedFixedVsFloatXccyMarket<'a, T> {
    pub fn from_xccy_market(market: &'a DatedXccyMarket<'a, T>, fixed_leg: XccyLeg) -> Self {
        let float_rates = match fixed_leg {
            XccyLeg::Base => IndexMarket {
                as_of: market.quote_rates.as_of,
                history: market.quote_rates.history,
                policy: market.quote_rates.policy,
                forward: market.quote_rates.forward,
                curve_clock: market.quote_rates.curve_clock,
            },
            XccyLeg::Quote => IndexMarket {
                as_of: market.base_rates.as_of,
                history: market.base_rates.history,
                policy: market.base_rates.policy,
                forward: market.base_rates.forward,
                curve_clock: market.base_rates.curve_clock,
            },
        };
        Self {
            float_rates,
            base_discount: market.base_discount,
            base_discount_clock: market.base_discount_clock,
            quote_discount: market.quote_discount,
            quote_discount_clock: market.quote_discount_clock,
            spot: market.spot,
            spot_date: market.spot_date,
        }
    }

    fn fx(&self, date: Date) -> Result<T, DatedXccyError> {
        if !self.spot.all_lanes_finite()
            || self.spot.val() <= 0.0
            || self.spot_date < self.float_rates.as_of
        {
            return Err(DatedXccyError::InvalidMarket);
        }
        if date == self.spot_date {
            return Ok(self.spot);
        }
        let b =
            CashflowDiscount::new(self.base_discount, self.base_discount_clock, self.spot_date)?
                .at(date)?;
        let q = CashflowDiscount::new(
            self.quote_discount,
            self.quote_discount_clock,
            self.spot_date,
        )?
        .at(date)?;
        positive(self.spot * (b / q))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DatedFixedVsFloatXccyValue<T: Real = f64> {
    /// Total swap NPV in `quote` currency at `dates.npv_date`.
    pub npv: T,
    /// Total swap NPV in `base` currency at `dates.npv_date`.
    pub npv_base: T,
    /// Signed fixed-leg PV (including notional exchanges) in the fixed leg's native currency.
    pub fixed_leg_native: T,
    /// Signed floating-leg PV (including notional exchanges) in the floating leg's native currency.
    pub floating_leg_native: T,
    /// Signed fixed-leg PV converted to `quote` currency at `dates.npv_date`.
    pub fixed_leg_pv_quote: T,
    /// Signed floating-leg PV converted to `quote` currency at `dates.npv_date`.
    pub floating_leg_pv_quote: T,
    /// Signed fixed-leg PV converted to `base` currency at `dates.npv_date`.
    pub fixed_leg_pv_base: T,
    /// Signed floating-leg PV converted to `base` currency at `dates.npv_date`.
    pub floating_leg_pv_base: T,
    /// Unsigned discounted fixed-leg accrual per unit annual rate in the fixed leg's native currency.
    pub fixed_annuity_native: T,
    /// Unsigned discounted floating-leg accrual per unit external spread in the floating leg's native currency.
    pub floating_annuity_native: T,
    pub fair_fixed_rate: Option<T>,
    pub fair_floating_spread: Option<T>,
}

impl<T: Real> DatedFixedVsFloatXccyValue<T> {
    /// Total swap NPV in the requested `Base` or `Quote` currency of `pair`.
    pub fn npv_in(&self, currency_leg: XccyLeg) -> T {
        match currency_leg {
            XccyLeg::Base => self.npv_base,
            XccyLeg::Quote => self.npv,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct FixedXccyLeg {
    notional: f64,
    coupons: Vec<FixedCouponPeriod>,
    initial: Date,
    final_date: Date,
}

#[derive(Clone, Debug, PartialEq)]
struct FloatXccyLeg {
    notional: f64,
    coupons: Vec<Coupon>,
    initial: Date,
    final_date: Date,
    gearing: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DatedFixedVsFloatXccySwap {
    pair: FxPair,
    side: SwapType,
    fixed_leg_side: XccyLeg,
    fixed: FixedXccyLeg,
    floating: FloatXccyLeg,
    start: Date,
    end: Date,
    last_pay: Date,
    latest: Date,
}

impl DatedFixedVsFloatXccySwap {
    pub fn from_schedules(
        fixed_schedule: &Schedule,
        float_schedule: &Schedule,
        terms: DatedFixedVsFloatXccyTerms<'_>,
    ) -> Result<Self, DatedXccyError> {
        Self::from_mixed_schedules(fixed_schedule, float_schedule, terms)
    }

    pub fn from_mixed_schedules<C: Into<XccyCouponConvention>>(
        fixed_schedule: &Schedule,
        float_schedule: &Schedule,
        terms: DatedFixedVsFloatXccyTerms<'_, C>,
    ) -> Result<Self, DatedXccyError> {
        if fixed_schedule.len() < 2
            || float_schedule.len() < 2
            || !terms.fixed.notional.is_finite()
            || terms.fixed.notional <= 0.0
            || !terms.floating.notional.is_finite()
            || terms.floating.notional <= 0.0
            || !terms.floating.gearing.is_finite()
        {
            return Err(DatedXccyError::InvalidTerms);
        }
        let start = fixed_schedule.dates()[0].min(float_schedule.dates()[0]);
        let end = fixed_schedule.dates()[fixed_schedule.len() - 1]
            .max(float_schedule.dates()[float_schedule.len() - 1]);

        let fixed_coupons = terms.fixed.coupon_payment.fixed_accruals(
            fixed_schedule,
            terms.fixed.tenor,
            &terms.fixed.accrual_clock,
        )?;
        let fixed = FixedXccyLeg {
            notional: terms.fixed.notional,
            coupons: fixed_coupons,
            initial: terms.fixed.principal_payment.pay(start)?,
            final_date: terms.fixed.principal_payment.pay(end)?,
        };

        let float_conv = terms.floating.coupon_convention.into();
        let float_bdc = match float_conv {
            XccyCouponConvention::Ibor(_) => float_schedule.convention,
            XccyCouponConvention::Overnight(_) => terms.floating.coupon_payment.convention,
        };
        let float_refs =
            float_schedule.floating_coupon_reference_periods(terms.floating.tenor, float_bdc)?;
        let float_coupons = float_schedule
            .dates()
            .windows(2)
            .zip(float_refs)
            .map(|(w, r)| {
                Coupon::resolve(
                    terms.floating.index.clone(),
                    w,
                    terms.floating.coupon_payment.pay(w[1])?,
                    terms.floating.accrual_clock.clone(),
                    float_conv,
                    r,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let floating = FloatXccyLeg {
            notional: terms.floating.notional,
            coupons: float_coupons,
            initial: terms.floating.principal_payment.pay(start)?,
            final_date: terms.floating.principal_payment.pay(end)?,
            gearing: terms.floating.gearing,
        };

        let mut last_pay = fixed
            .final_date
            .max(floating.final_date)
            .max(fixed.initial)
            .max(floating.initial);
        let mut latest = end;
        for p in &fixed.coupons {
            last_pay = last_pay.max(p.payment_date);
        }
        for c in &floating.coupons {
            last_pay = last_pay.max(c.payment_date());
            latest = latest.max(c.end_projection());
        }

        Ok(Self {
            pair: terms.pair,
            side: terms.side,
            fixed_leg_side: terms.fixed_leg,
            fixed,
            floating,
            start,
            end,
            last_pay,
            latest: latest.max(last_pay),
        })
    }

    pub fn pair(&self) -> &FxPair {
        &self.pair
    }
    pub fn side(&self) -> SwapType {
        self.side
    }
    pub fn fixed_leg_currency(&self) -> XccyLeg {
        self.fixed_leg_side
    }
    pub fn floating_leg_currency(&self) -> XccyLeg {
        match self.fixed_leg_side {
            XccyLeg::Base => XccyLeg::Quote,
            XccyLeg::Quote => XccyLeg::Base,
        }
    }
    pub fn fixed_notional(&self) -> f64 {
        self.fixed.notional
    }
    pub fn floating_notional(&self) -> f64 {
        self.floating.notional
    }
    pub fn fixed_coupons(&self) -> &[FixedCouponPeriod] {
        &self.fixed.coupons
    }
    pub fn effective_date(&self) -> Date {
        self.start
    }
    pub fn maturity_date(&self) -> Date {
        self.end
    }
    pub fn last_payment_date(&self) -> Date {
        self.last_pay
    }
    pub fn latest_relevant_date(&self) -> Date {
        self.latest
    }

    /// Booked PV in `quote` currency, without solving for replacement rates/spreads.
    pub fn npv<T: Real>(
        &self,
        market: &DatedFixedVsFloatXccyMarket<'_, T>,
        dates: SwapValuationDates,
        fixed_rate: T,
        floating_spread: T,
    ) -> Result<T, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            Ok(self
                .evaluate(market, dates, fixed_rate, floating_spread, false)?
                .npv)
        })
    }

    pub fn price<T: Real>(
        &self,
        market: &DatedFixedVsFloatXccyMarket<'_, T>,
        dates: SwapValuationDates,
        fixed_rate: T,
        floating_spread: T,
    ) -> Result<DatedFixedVsFloatXccyValue<T>, DatedXccyError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            self.evaluate(market, dates, fixed_rate, floating_spread, true)
        })
    }

    fn evaluate<T: Real>(
        &self,
        market: &DatedFixedVsFloatXccyMarket<'_, T>,
        dates: SwapValuationDates,
        fixed_rate: T,
        floating_spread: T,
        with_quotes: bool,
    ) -> Result<DatedFixedVsFloatXccyValue<T>, DatedXccyError> {
        let as_of = market.float_rates.as_of;
        if !dates.valid(as_of, market.base_discount.reference_date())
            || !dates.valid(as_of, market.quote_discount.reference_date())
            || !fixed_rate.all_lanes_finite()
            || !floating_spread.all_lanes_finite()
        {
            return Err(DatedXccyError::InvalidMarket);
        }

        let (fix_disc_curve, fix_disc_clock, flt_disc_curve, flt_disc_clock) =
            match self.fixed_leg_side {
                XccyLeg::Base => (
                    market.base_discount,
                    market.base_discount_clock,
                    market.quote_discount,
                    market.quote_discount_clock,
                ),
                XccyLeg::Quote => (
                    market.quote_discount,
                    market.quote_discount_clock,
                    market.base_discount,
                    market.base_discount_clock,
                ),
            };

        let fixed_sign = if self.side == SwapType::Payer {
            -1.0
        } else {
            1.0
        };
        let float_sign = -fixed_sign;

        // 1. Fixed leg (in its native currency)
        let mut fix_df = None;
        let mut fix_discount = |pay: Date| -> Result<T, DatedXccyError> {
            if fix_df.is_none() {
                fix_df = Some(CashflowDiscount::new(
                    fix_disc_curve,
                    fix_disc_clock,
                    dates.npv_date,
                )?);
            }
            Ok(fix_df.as_ref().unwrap().at(pay)?)
        };
        let mut fixed_principal_unsigned = T::zero();
        if dates.entitled(self.fixed.initial) {
            fixed_principal_unsigned -= fix_discount(self.fixed.initial)? * self.fixed.notional;
        }
        let mut fixed_annuity_native = T::zero();
        for p in &self.fixed.coupons {
            if !p.fraction.is_finite() || p.fraction < 0.0 {
                return Err(DatedXccyError::InvalidTerms);
            }
            if dates.entitled(p.payment_date) {
                fixed_annuity_native +=
                    fix_discount(p.payment_date)? * (p.fraction * self.fixed.notional);
            }
        }
        if dates.entitled(self.fixed.final_date) {
            fixed_principal_unsigned += fix_discount(self.fixed.final_date)? * self.fixed.notional;
        }
        let fixed_leg_native =
            (fixed_principal_unsigned + fixed_rate * fixed_annuity_native) * fixed_sign;

        // 2. Floating leg (in its native currency)
        let mut flt_df = None;
        let mut flt_discount = |pay: Date| -> Result<T, DatedXccyError> {
            if flt_df.is_none() {
                flt_df = Some(CashflowDiscount::new(
                    flt_disc_curve,
                    flt_disc_clock,
                    dates.npv_date,
                )?);
            }
            Ok(flt_df.as_ref().unwrap().at(pay)?)
        };
        let mut flt_net = T::zero();
        let mut flt_annuity = T::zero();
        let mut flt_inner = Vec::new();
        if dates.entitled(self.floating.initial) {
            flt_net -= flt_discount(self.floating.initial)? * self.floating.notional;
        }
        for c in &self.floating.coupons {
            if dates.entitled(c.payment_date())
                && !c.ex_coupon_date().is_some_and(|ex| ex <= dates.settlement)
            {
                let p = flt_discount(c.payment_date())?;
                if let Coupon::Overnight(on) = c
                    && on.convention().daily_spread
                {
                    if self.floating.gearing != 0.0 {
                        flt_inner.push((on, p * (self.floating.notional * float_sign)));
                    }
                } else {
                    flt_net += p
                        * (c.zero_spread(&market.float_rates, self.floating.gearing)?
                            * self.floating.notional);
                    flt_annuity += p * (self.floating.notional * c.accrual_fraction());
                }
            }
        }
        if dates.entitled(self.floating.final_date) {
            flt_net += flt_discount(self.floating.final_date)? * self.floating.notional;
        }
        let flt_lv = LegValue {
            base: flt_net * float_sign,
            annuity: flt_annuity * float_sign,
            inner: flt_inner,
            gearing: self.floating.gearing,
            has_cash: flt_df.is_some(),
        };
        let floating_leg_native = flt_lv.pv(&market.float_rates, floating_spread)?;
        let floating_annuity_native = flt_annuity;

        // 3. Convert between base and quote currencies at `dates.npv_date`
        let has_any_cash = fix_df.is_some() || flt_df.is_some();
        let fx = if has_any_cash {
            market.fx(dates.npv_date)?
        } else {
            T::one()
        };

        let (fixed_leg_pv_quote, fixed_leg_pv_base, floating_leg_pv_quote, floating_leg_pv_base) =
            match self.fixed_leg_side {
                XccyLeg::Base => (
                    fixed_leg_native * fx,
                    fixed_leg_native,
                    floating_leg_native,
                    floating_leg_native / fx,
                ),
                XccyLeg::Quote => (
                    fixed_leg_native,
                    fixed_leg_native / fx,
                    floating_leg_native * fx,
                    floating_leg_native,
                ),
            };
        let npv = fixed_leg_pv_quote + floating_leg_pv_quote;
        let npv_base = fixed_leg_pv_base + floating_leg_pv_base;

        let (fair_fixed_rate, fair_floating_spread) = if with_quotes {
            let other_in_fixed_ccy = match self.fixed_leg_side {
                XccyLeg::Base => floating_leg_pv_base,
                XccyLeg::Quote => floating_leg_pv_quote,
            };
            let fair_fix = (fixed_annuity_native.val() > 0.0).then(|| {
                -(fixed_principal_unsigned + other_in_fixed_ccy * fixed_sign) / fixed_annuity_native
            });
            let flt_fx_to_quote = match self.fixed_leg_side {
                XccyLeg::Base => T::one(),
                XccyLeg::Quote => fx,
            };
            let fair_flt = flt_lv.fair(
                &market.float_rates,
                floating_spread,
                fixed_leg_pv_quote,
                flt_fx_to_quote,
            )?;
            (fair_fix, fair_flt)
        } else {
            (None, None)
        };

        if ![
            npv,
            npv_base,
            fixed_leg_native,
            floating_leg_native,
            fixed_leg_pv_quote,
            floating_leg_pv_quote,
            fixed_leg_pv_base,
            floating_leg_pv_base,
            fixed_annuity_native,
            floating_annuity_native,
        ]
        .iter()
        .all(|v| v.all_lanes_finite())
            || fair_fixed_rate.is_some_and(|v| !v.all_lanes_finite())
            || fair_floating_spread.is_some_and(|v| !v.all_lanes_finite())
        {
            return Err(DatedXccyError::InvalidValue);
        }

        Ok(DatedFixedVsFloatXccyValue {
            npv,
            npv_base,
            fixed_leg_native,
            floating_leg_native,
            fixed_leg_pv_quote,
            floating_leg_pv_quote,
            fixed_leg_pv_base,
            floating_leg_pv_base,
            fixed_annuity_native,
            floating_annuity_native,
            fair_fixed_rate,
            fair_floating_spread,
        })
    }
}

/// Market environment for [`DatedFixedVsFloatXccyRateHelper`].
///
/// Calibrates the CSA discount curve opposite `collateral_leg` from fixed-rate cross-currency
/// swap quotes, holding the floating index projection curve (`float_projection`) and
/// `collateral_curve` fixed.
#[derive(Clone)]
pub struct XccyFixedVsFloatMarket {
    pub as_of: Date,
    pub float_projection: XccyProjection,
    pub collateral_leg: XccyLeg,
    pub collateral_curve: Arc<dyn YieldTermStructure<f64>>,
    pub collateral_clock: DayCounter,
    pub trial_clock: DayCounter,
    /// Quote currency per unit of base currency, delivered on `spot_date`.
    pub spot: f64,
    pub spot_date: Date,
}

impl XccyFixedVsFloatMarket {
    /// Par cross-currency helper market (`spot = 1.0`, `spot_date = as_of`) matching
    /// `QuantLib::ConstNotionalCrossCurrencySwapRateHelper`.
    pub fn par(
        as_of: Date,
        float_projection: XccyProjection,
        collateral_leg: XccyLeg,
        collateral_curve: Arc<dyn YieldTermStructure<f64>>,
        collateral_clock: DayCounter,
        trial_clock: DayCounter,
    ) -> Self {
        Self {
            as_of,
            float_projection,
            collateral_leg,
            collateral_curve,
            collateral_clock,
            trial_clock,
            spot: 1.0,
            spot_date: as_of,
        }
    }
}

/// Single-curve CSA discount-curve helper wrapping [`DatedFixedVsFloatXccySwap`]
/// (`QuantLib::ConstNotionalCrossCurrencySwapRateHelper`).
#[derive(Clone)]
pub struct DatedFixedVsFloatXccyRateHelper {
    swap: DatedFixedVsFloatXccySwap,
    market: Arc<XccyFixedVsFloatMarket>,
    floating_spread: f64,
    quote: f64,
}

impl DatedFixedVsFloatXccyRateHelper {
    pub fn new(
        swap: DatedFixedVsFloatXccySwap,
        market: Arc<XccyFixedVsFloatMarket>,
        floating_spread: f64,
        quote: f64,
    ) -> Result<Self, XccyBasisError> {
        if !quote.is_finite()
            || !floating_spread.is_finite()
            || !market.spot.is_finite()
            || market.spot <= 0.0
            || market.spot_date < market.as_of.max(market.collateral_curve.reference_date())
        {
            return Err(XccyBasisError::InvalidMarket);
        }
        if swap.floating.coupons[0].index() != market.float_projection.history.index() {
            return Err(XccyBasisError::InvalidMarket);
        }
        let min_settlement = market.as_of.max(market.collateral_curve.reference_date());
        if swap.last_payment_date() < min_settlement
            || !swap
                .fixed
                .coupons
                .iter()
                .any(|p| p.payment_date >= min_settlement)
        {
            return Err(XccyBasisError::NoBasis);
        }
        Ok(Self {
            swap,
            market,
            floating_spread,
            quote,
        })
    }

    /// Spot-starting IBOR fixed-vs-floating cross-currency helper matching
    /// `QuantLib::ConstNotionalCrossCurrencySwapRateHelper`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_tenor(
        pair: FxPair,
        fixed_leg: XccyLeg,
        tenor: Period,
        schedule: &XccyQuoteSchedule,
        fixed_frequency: Frequency,
        fixed_day_count: DayCounter,
        float_index: Arc<RateIndex>,
        float_payment_frequency: Option<Frequency>,
        coupon_convention: IborCouponConvention,
        payment_lag: u32,
        market: Arc<XccyFixedVsFloatMarket>,
        quote: f64,
    ) -> Result<Self, XccyBasisError> {
        Self::from_mixed_tenor(
            pair,
            fixed_leg,
            tenor,
            schedule,
            fixed_frequency,
            fixed_day_count,
            float_index,
            float_payment_frequency,
            coupon_convention,
            payment_lag,
            market,
            quote,
        )
    }

    /// Spot-starting IBOR or compounded/averaged overnight fixed-vs-floating cross-currency helper.
    #[allow(clippy::too_many_arguments)]
    pub fn from_mixed_tenor<C: Into<XccyCouponConvention>>(
        pair: FxPair,
        fixed_leg: XccyLeg,
        tenor: Period,
        schedule: &XccyQuoteSchedule,
        fixed_frequency: Frequency,
        fixed_day_count: DayCounter,
        float_index: Arc<RateIndex>,
        float_payment_frequency: Option<Frequency>,
        coupon_convention: C,
        payment_lag: u32,
        market: Arc<XccyFixedVsFloatMarket>,
        quote: f64,
    ) -> Result<Self, XccyBasisError> {
        if matches!(fixed_frequency, Frequency::NoFrequency | Frequency::Once) {
            return Err(XccyBasisError::InvalidMarket);
        }
        let fixed_tenor = Period::Frequency(1, fixed_frequency);
        let float_tenor = match float_payment_frequency {
            Some(f) if f != Frequency::NoFrequency => {
                if f == Frequency::Once {
                    return Err(XccyBasisError::InvalidMarket);
                }
                Period::Frequency(1, f)
            }
            _ => {
                if float_index.is_overnight() {
                    return Err(XccyBasisError::InvalidMarket);
                }
                float_index.tenor()
            }
        };
        if tenor.compare_length(fixed_tenor).is_some_and(|o| o.is_lt())
            || tenor.compare_length(float_tenor).is_some_and(|o| o.is_lt())
        {
            return Err(XccyBasisError::InvalidMarket);
        }
        let fixed_sched = schedule.leg(market.as_of, tenor, fixed_tenor)?;
        let float_sched = schedule.leg(market.as_of, tenor, float_tenor)?;
        let coupon_pay = SwapPayment {
            calendar: &schedule.calendar,
            convention: schedule.convention,
            lag_business_days: payment_lag,
        };
        let principal_pay = SwapPayment {
            calendar: &schedule.calendar,
            convention: schedule.convention,
            lag_business_days: 0,
        };
        let float_clock = float_index.day_counter().clone();
        let swap = DatedFixedVsFloatXccySwap::from_mixed_schedules(
            &fixed_sched,
            &float_sched,
            DatedFixedVsFloatXccyTerms {
                pair,
                side: SwapType::Payer,
                fixed_leg,
                fixed: DatedFixedXccyLegTerms {
                    notional: 1.0,
                    tenor: fixed_tenor,
                    accrual_clock: fixed_day_count,
                    coupon_payment: coupon_pay,
                    principal_payment: principal_pay,
                },
                floating: DatedFloatXccyLegTerms {
                    notional: 1.0,
                    index: float_index,
                    tenor: float_tenor,
                    accrual_clock: float_clock,
                    coupon_convention,
                    coupon_payment: coupon_pay,
                    principal_payment: principal_pay,
                    gearing: 1.0,
                },
            },
        )?;
        Self::new(swap, market, 0.0, quote)
    }

    pub fn with_quote(mut self, quote: f64) -> Result<Self, XccyBasisError> {
        if !quote.is_finite() {
            return Err(XccyBasisError::InvalidMarket);
        }
        self.quote = quote;
        Ok(self)
    }

    pub fn swap(&self) -> &DatedFixedVsFloatXccySwap {
        &self.swap
    }

    pub fn quote(&self) -> f64 {
        self.quote
    }

    /// Latest CSA discount-curve pillar date (deposit maturities beyond final payment belong
    /// to the frozen floating-rate projection curve).
    pub fn latest_relevant_date(&self) -> Date {
        self.swap
            .last_payment_date()
            .max(self.swap.maturity_date())
            .max(self.market.spot_date)
    }

    pub fn implied_quote<T: Real>(
        &self,
        trial: &impl YieldTermStructure<T>,
    ) -> Result<T, XccyBasisError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let m = &self.market;
            let settlement = m
                .as_of
                .max(m.collateral_curve.reference_date())
                .max(trial.reference_date());
            if trial.reference_date() > m.spot_date || self.swap.last_payment_date() < settlement {
                return Err(XccyBasisError::InvalidMarket);
            }
            let flt_fwd = FrozenDiscount(m.float_projection.forward.as_ref());
            let collateral = FrozenDiscount(m.collateral_curve.as_ref());
            let (base_disc, quote_disc, base_dc, quote_dc): (
                &dyn YieldTermStructure<T>,
                &dyn YieldTermStructure<T>,
                _,
                _,
            ) = match m.collateral_leg {
                XccyLeg::Base => (&collateral, trial, &m.collateral_clock, &m.trial_clock),
                XccyLeg::Quote => (trial, &collateral, &m.trial_clock, &m.collateral_clock),
            };
            let market = DatedFixedVsFloatXccyMarket {
                float_rates: IndexMarket {
                    as_of: m.as_of,
                    history: &m.float_projection.history,
                    policy: m.float_projection.policy,
                    forward: &flt_fwd,
                    curve_clock: &m.float_projection.clock,
                },
                base_discount: base_disc,
                base_discount_clock: base_dc,
                quote_discount: quote_disc,
                quote_discount_clock: quote_dc,
                spot: T::from_f64(m.spot),
                spot_date: m.spot_date,
            };
            let value = self.swap.price(
                &market,
                SwapValuationDates {
                    settlement,
                    npv_date: m.spot_date,
                    include_settlement_payments: true,
                },
                T::zero(),
                T::from_f64(self.floating_spread),
            )?;
            value.fair_fixed_rate.ok_or(XccyBasisError::NoBasis)
        })
    }

    pub fn residual<T: Real>(
        &self,
        trial: &impl YieldTermStructure<T>,
    ) -> Result<T, XccyBasisError> {
        ql_ad::TapeScope::rollback_on_err(|| {
            let diff = self.implied_quote(trial)? - self.quote;
            diff.all_lanes_finite()
                .then_some(diff)
                .ok_or(XccyBasisError::InvalidMarket)
        })
    }
}

impl SingleCurveHelper for DatedFixedVsFloatXccyRateHelper {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn pillar_time(&self, reference_date: Date) -> f64 {
        self.market.trial_clock.year_fraction(
            reference_date,
            self.latest_relevant_date(),
            None,
            None,
        )
    }
    fn quote_value(&self) -> f64 {
        self.quote
    }
    fn residual_curve(&self, c: &DiscountCurve<f64>) -> f64 {
        self.residual(c).unwrap_or(f64::NAN)
    }
    fn residual_curve_dual(&self, c: &DiscountCurve<Dual<1>>) -> Dual<1> {
        self.residual(c)
            .unwrap_or_else(|_| Dual::from_value(f64::NAN))
    }
    fn residual_curve_jet2(
        &self,
        c: &DiscountCurve<Dual2<2>>,
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        let out = match self.implied_quote(c) {
            Ok(imp) => {
                let diff = imp - quote;
                if diff.all_lanes_finite() {
                    diff
                } else {
                    Dual2::from_value(f64::NAN)
                }
            }
            Err(_) => Dual2::from_value(f64::NAN),
        };
        Some(out)
    }
    fn boxed_jet2_evaluator(&self) -> Option<SingleCurveJet2Evaluator> {
        let this = self.clone();
        Some(Arc::new(move |curve, quote| {
            <Self as SingleCurveHelper>::residual_curve_jet2(&this, curve, quote)
                .unwrap_or_else(|| Dual2::from_value(f64::NAN))
        }))
    }
    fn residual_yts(&self, c: &dyn YieldTermStructure<f64>) -> Option<f64> {
        Some(self.residual(&c).unwrap_or(f64::NAN))
    }
    fn residual_yts_dual(&self, c: &dyn YieldTermStructure<Dual<1>>) -> Option<Dual<1>> {
        Some(
            self.residual(&c)
                .unwrap_or_else(|_| Dual::from_value(f64::NAN)),
        )
    }
    fn residual_yts_jet2(
        &self,
        c: &dyn YieldTermStructure<Dual2<2>>,
        quote: Dual2<2>,
    ) -> Option<Dual2<2>> {
        let out = match self.implied_quote(&c) {
            Ok(imp) => {
                let diff = imp - quote;
                if diff.all_lanes_finite() {
                    diff
                } else {
                    Dual2::from_value(f64::NAN)
                }
            }
            Err(_) => Dual2::from_value(f64::NAN),
        };
        Some(out)
    }
    fn boxed_yts_jet2_evaluator(&self) -> Option<ql_curves::SingleCurveYtsJet2Evaluator> {
        let this = self.clone();
        Some(Arc::new(move |curve, quote| {
            <Self as SingleCurveHelper>::residual_yts_jet2(&this, curve, quote)
                .unwrap_or_else(|| Dual2::from_value(f64::NAN))
        }))
    }
}
